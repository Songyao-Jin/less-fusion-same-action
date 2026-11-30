#!/usr/bin/env python
"""Convert raw LIBERO demonstrations (HDF5) into the LeRobot + latent layout that LingBot-VA trains on.

This is the converter behind the paper's LIBERO Spatial / Object / Goal datasets, for which no LeRobot version is
released. Its recipe was fixed by reproducing the released `libero-long-lerobot` from the raw LIBERO-10 files: over all
500 episodes the parquet actions / states and the text embeddings match exactly and the latents match to bf16 precision
(cosine >= 0.9999), so the same recipe is trusted for the other three suites.

Per episode and camera:
    raw frames (128 x 128, the LIBERO resolution) -> vertical flip ([::-1]; the orientation of the released videos)
      -> mp4 through the ffmpeg CLI: libx264, crf 23, default preset, yuv420p, 60 fps
         (the released latents were computed from the DECODED mp4 frames, so the mp4 round trip is part of the recipe)
      -> decode -> /255*2-1 -> AutoencoderKLWan._encode -> posterior mean -> (mu - latents_mean) / latents_std
      -> flattened to (F*8*8, 48) bf16, encoding V = ((T-1)//4)*4+1 of the T frames, F = (V-1)//4+1 latent frames
    text_emb : UMT5 encoder output for the task language, real tokens kept, zero padded to (512, 4096) bf16
    action   : the 7-dim HDF5 actions, float32, unchanged;  observation.state : concat(ee_states, gripper_states), 8-dim
Episode order is the LIBERO benchmark order (task 0 first, 50 demos each, demo_0, demo_1, ... numerically); task_index
is the benchmark index (for libero_10 the labels of the released dataset, so that conversion reproduces it exactly).
norm_stat is not part of a dataset (the training config carries it); empty_emb.pt and the feature spec of info.json are
taken from the released libero-long-lerobot (--reference).

usage:
  CUDA_VISIBLE_DEVICES=0 python wan_va/dataset/libero_hdf5_to_lerobot.py --suite libero_spatial [--download] \
      --hdf5-root /data/libero_raw_hdf5 --out /data/libero_spatial-lerobot \
      --model /ckpt/lingbot-va-base --reference /data/libero-long-lerobot [--ffmpeg ffmpeg] [--max-episodes N]
  --download fetches <suite>/*.hdf5 of the HF dataset yifengzhu-hf/LIBERO-datasets into --hdf5-root first.
Needs the training environment (torch, diffusers, transformers, the wan_va package) plus h5py, pandas + pyarrow,
opencv-python and an ffmpeg CLI with libx264. The paper's datasets were made with ffmpeg 7.1.1 (libavcodec 61); other
ffmpeg versions encode slightly differently and move the latents at the 1e-2 level.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))   # repo root -> `import wan_va`

CAMS = ("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb")
HDF5_OBS = {"observation.images.agentview_rgb": "agentview_rgb", "observation.images.eye_in_hand_rgb": "eye_in_hand_rgb"}
FPS, CRF, DEMOS_PER_TASK, MAX_TEXT_TOKENS = 60, 23, 50, 512
HF_REPO = "yifengzhu-hf/LIBERO-datasets"

# Task languages in LIBERO benchmark order: benchmark.get_benchmark_dict()[suite]().get_task(i).language, i = 0..9.
LANGUAGES = {
    "libero_spatial": [
        "pick up the black bowl between the plate and the ramekin and place it on the plate",
        "pick up the black bowl next to the ramekin and place it on the plate",
        "pick up the black bowl from table center and place it on the plate",
        "pick up the black bowl on the cookie box and place it on the plate",
        "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
        "pick up the black bowl on the ramekin and place it on the plate",
        "pick up the black bowl next to the cookie box and place it on the plate",
        "pick up the black bowl on the stove and place it on the plate",
        "pick up the black bowl next to the plate and place it on the plate",
        "pick up the black bowl on the wooden cabinet and place it on the plate",
    ],
    "libero_object": [
        "pick up the alphabet soup and place it in the basket",
        "pick up the cream cheese and place it in the basket",
        "pick up the salad dressing and place it in the basket",
        "pick up the bbq sauce and place it in the basket",
        "pick up the ketchup and place it in the basket",
        "pick up the tomato sauce and place it in the basket",
        "pick up the butter and place it in the basket",
        "pick up the milk and place it in the basket",
        "pick up the chocolate pudding and place it in the basket",
        "pick up the orange juice and place it in the basket",
    ],
    "libero_goal": [
        "open the middle drawer of the cabinet",
        "put the bowl on the stove",
        "put the wine bottle on top of the cabinet",
        "open the top drawer and put the bowl inside",
        "put the bowl on top of the cabinet",
        "push the plate to the front of the stove",
        "put the cream cheese in the bowl",
        "turn on the stove",
        "put the bowl on the plate",
        "put the wine bottle on the rack",
    ],
    "libero_10": [   # = LIBERO-Long
        "put both the alphabet soup and the tomato sauce in the basket",
        "put both the cream cheese box and the butter in the basket",
        "turn on the stove and put the moka pot on it",
        "put the black bowl in the bottom drawer of the cabinet and close it",
        "put the white mug on the left plate and put the yellow and white mug on the right plate",
        "pick up the book and place it in the back compartment of the caddy",
        "put the white mug on the plate and put the chocolate pudding to the right of the plate",
        "put both the alphabet soup and the cream cheese box in the basket",
        "put both moka pots on the stove",
        "put the yellow and white mug in the microwave and close it",
    ],
}
# task_index written for benchmark task i. The released libero-long-lerobot labels its tasks in its own order; using
# those labels makes a libero_10 conversion reproduce the released dataset, tasks.jsonl included.
TASK_INDEX = {"libero_10": [1, 9, 7, 6, 8, 5, 2, 4, 0, 3]}


def task_index(suite, i):
    return TASK_INDEX.get(suite, list(range(10)))[i]


def match_file(lang, files):
    """HDF5 file of a task: the language (spaces -> underscores) is a substring of the file name."""
    key = lang.lower().replace(" ", "_")
    cand = [f for f in files if key in os.path.basename(f).lower()]
    if len(cand) == 1:
        return cand[0]
    toks = set(lang.lower().split())   # fallback: largest word overlap with the file stem
    scored = sorted(files, key=lambda f: -len(toks & set(os.path.basename(f).lower().replace("_demo.hdf5", "").split("_"))))
    print(f"  note: no unique substring match for '{lang}' ({len(cand)} candidates); using word overlap -> {os.path.basename(scored[0])}")
    return scored[0]


def numeric_demo_keys(h5):
    return sorted(h5["data"].keys(), key=lambda k: int(k.split("_")[1]))


def video_num_frames(n):
    return ((n - 1) // 4) * 4 + 1


def ffmpeg_version(ffmpeg):
    out = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"cannot run {ffmpeg}: {out.stderr.strip()[-200:]}")
    line = out.stdout.splitlines()[0]
    if "version 7.1" not in line:
        print(f"WARNING: {line!r}; the paper's datasets used ffmpeg 7.1.1 (libx264), another version changes the latents slightly")
    return line


def encode_mp4(ffmpeg, frames_rgb, out_path):
    import cv2
    d = tempfile.mkdtemp()
    try:
        for i, fr in enumerate(frames_rgb):
            cv2.imwrite(f"{d}/f{i:05d}.png", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        r = subprocess.run([ffmpeg, "-y", "-framerate", str(FPS), "-i", f"{d}/f%05d.png",
                            "-c:v", "libx264", "-crf", str(CRF), "-pix_fmt", "yuv420p", out_path], capture_output=True)
        if r.returncode:
            raise RuntimeError(f"ffmpeg failed: {r.stderr.decode()[-400:]}")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def decode_mp4(path):
    import cv2
    import numpy as np
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames)


class Encoders:
    """Wan2.2 VAE + UMT5 of the released checkpoint (lingbot-va-base), as the server loads them."""

    def __init__(self, model_dir, device):
        import torch
        from wan_va.modules.utils import load_text_encoder, load_tokenizer, load_vae
        self.torch, self.device, self.dtype = torch, device, torch.bfloat16
        self.vae = load_vae(os.path.join(model_dir, "vae"), torch_dtype=self.dtype, torch_device=device)
        self.text_encoder = load_text_encoder(os.path.join(model_dir, "text_encoder"), torch_dtype=self.dtype, torch_device=device)
        self.tokenizer = load_tokenizer(os.path.join(model_dir, "tokenizer"))
        self.latents_mean = torch.tensor(self.vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        self.latents_std = torch.tensor(self.vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)

    def latent(self, frames_rgb, V):
        """(F*h*w, C) bf16 normalized latent of the first V frames, plus (F, h, w)."""
        torch = self.torch
        x = torch.from_numpy(frames_rgb[:V]).float().permute(3, 0, 1, 2).unsqueeze(0)   # (1, 3, V, H, W)
        x = (x / 255.0 * 2.0 - 1.0).to(self.device).to(self.dtype)
        with torch.no_grad():
            enc = self.vae._encode(x)
        mu, _ = torch.chunk(enc, 2, dim=1)
        mu = (mu - self.latents_mean) / self.latents_std
        _, C, F, h, w = mu.shape
        return mu[0].permute(1, 2, 3, 0).reshape(F * h * w, C).to(self.dtype).cpu(), F, h, w

    def text(self, prompt):
        """(512, 4096) bf16: UMT5 output for the real tokens, zero elsewhere."""
        torch = self.torch
        ti = self.tokenizer([prompt], padding="max_length", max_length=MAX_TEXT_TOKENS, truncation=True,
                            add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
        n = int(ti.attention_mask.gt(0).sum(dim=1)[0])
        with torch.no_grad():
            emb = self.text_encoder(ti.input_ids.to(self.device), ti.attention_mask.to(self.device)).last_hidden_state
        out = torch.zeros(MAX_TEXT_TOKENS, emb.shape[2], dtype=self.dtype, device=emb.device)
        out[:n] = emb[0][:n].to(self.dtype)
        return out.cpu()


def column_stats(arr):
    import numpy as np
    a = np.asarray(arr, dtype=np.float64)
    a = a[:, None] if a.ndim == 1 else a
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(),
            "std": a.std(0).tolist(), "count": [int(a.shape[0])]}


def image_stats(frames_uint8):
    import numpy as np
    a = (np.asarray(frames_uint8, dtype=np.float64) / 255.0).transpose(0, 3, 1, 2)   # (T, 3, H, W)
    red = (0, 2, 3)
    return {k: getattr(a, k)(red).reshape(3, 1, 1).tolist() for k in ("min", "max", "mean", "std")} | {"count": [int(a.shape[0])]}


def download(suite, hdf5_root):
    from huggingface_hub import snapshot_download
    print(f"downloading {HF_REPO}:{suite}/*.hdf5 -> {hdf5_root}")
    snapshot_download(repo_id=HF_REPO, repo_type="dataset", allow_patterns=f"{suite}/*.hdf5", local_dir=hdf5_root, max_workers=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(__doc__.split("\n\n")[1:]))
    ap.add_argument("--suite", required=True, choices=sorted(LANGUAGES))
    ap.add_argument("--hdf5-root", required=True, help="directory holding <suite>/*.hdf5 (the HF dataset layout)")
    ap.add_argument("--out", required=True, help="output dataset directory")
    ap.add_argument("--model", required=True, help="released checkpoint dir with vae/, text_encoder/, tokenizer/ (lingbot-va-base)")
    ap.add_argument("--reference", required=True, help="released libero-long-lerobot dir: info.json features and empty_emb.pt are reused")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--download", action="store_true", help="fetch the suite's HDF5 files from HF into --hdf5-root first")
    ap.add_argument("--max-episodes", type=int, default=None, help="convert only the first N episodes (smoke test)")
    args = ap.parse_args()

    import h5py
    import numpy as np
    import pandas as pd
    import torch

    suite, langs = args.suite, LANGUAGES[args.suite]
    if args.download:
        download(suite, args.hdf5_root)
    files = sorted(glob.glob(os.path.join(args.hdf5_root, suite, "*.hdf5")))
    if len(files) != 10:
        sys.exit(f"{suite}: expected 10 HDF5 files under {os.path.join(args.hdf5_root, suite)}, found {len(files)}")
    print("ffmpeg:", ffmpeg_version(args.ffmpeg))
    enc = Encoders(args.model, args.device)

    plan, task_files = [], {}
    for i, lang in enumerate(langs):
        f = match_file(lang, files)
        task_files[i] = f
        with h5py.File(f, "r") as h5:
            demos = numeric_demo_keys(h5)[:DEMOS_PER_TASK]
        for d in demos:
            plan.append((len(plan), i, d, f))
    assert len(set(task_files.values())) == 10, "two tasks matched the same HDF5 file"
    for i in range(10):
        print(f"  task {i} (task_index {task_index(suite, i)}): {langs[i][:60]:60s} <- {os.path.basename(task_files[i])}")
    if args.max_episodes:
        plan = plan[:args.max_episodes]
    print(f"converting {len(plan)} episodes of {suite} -> {args.out}")

    out = args.out
    for cam in CAMS:
        os.makedirs(os.path.join(out, "latents", "chunk-000", cam), exist_ok=True)
        os.makedirs(os.path.join(out, "videos", "chunk-000", cam), exist_ok=True)
    os.makedirs(os.path.join(out, "data", "chunk-000"), exist_ok=True)
    os.makedirs(os.path.join(out, "meta"), exist_ok=True)

    episodes, stats, global_index, total_frames = [], [], 0, 0
    for gep, i, demo, path in plan:
        lang = langs[i]
        with h5py.File(path, "r") as h5:
            g = h5["data"][demo]
            action = g["actions"][()].astype(np.float32)                                              # (T, 7)
            state = np.concatenate([g["obs"]["ee_states"][()], g["obs"]["gripper_states"][()]], -1).astype(np.float32)   # (T, 8)
            images = {cam: g["obs"][HDF5_OBS[cam]][()] for cam in CAMS}                                # (T, 128, 128, 3) uint8
        T = action.shape[0]
        V = video_num_frames(T)
        text_emb = enc.text(lang)
        for cam in CAMS:
            frames = np.ascontiguousarray(images[cam][:, ::-1])          # vertical flip
            mp4 = os.path.join(out, "videos", "chunk-000", cam, f"episode_{gep:06d}.mp4")
            encode_mp4(args.ffmpeg, frames, mp4)
            lat, F, h, w = enc.latent(decode_mp4(mp4), V)
            torch.save({"latent": lat, "latent_num_frames": F, "latent_height": h, "latent_width": w,
                        "video_num_frames": V, "video_height": frames.shape[1], "video_width": frames.shape[2],
                        "text_emb": text_emb, "text": lang, "frame_ids": np.arange(V, dtype=np.int64),
                        "start_frame": 0, "end_frame": T, "fps": FPS, "ori_fps": FPS},
                       os.path.join(out, "latents", "chunk-000", cam, f"episode_{gep:06d}_0_{T}.pth"))
        df = pd.DataFrame({"observation.state": list(state), "action": list(action),
                           "timestamp": (np.arange(T) / FPS).astype(np.float32),
                           "frame_index": np.arange(T, dtype=np.int64),
                           "episode_index": np.full(T, gep, dtype=np.int64),
                           "index": np.arange(global_index, global_index + T, dtype=np.int64),
                           "task_index": np.full(T, task_index(suite, i), dtype=np.int64)})
        df.to_parquet(os.path.join(out, "data", "chunk-000", f"episode_{gep:06d}.parquet"), index=False)
        global_index += T
        total_frames += T
        episodes.append({"episode_index": gep, "tasks": [lang], "length": T,
                         "action_config": [{"start_frame": 0, "end_frame": T, "action_text": lang, "skill": ""}]})
        ep_stats = {k: column_stats(df[k].to_numpy()) for k in ("episode_index", "index", "frame_index", "task_index", "timestamp")}
        ep_stats["action"], ep_stats["observation.state"] = column_stats(action), column_stats(state)
        for cam in CAMS:
            ep_stats[cam] = image_stats(np.ascontiguousarray(images[cam][:, ::-1]))
        stats.append({"episode_index": gep, "stats": ep_stats})
        if gep % 20 == 0 or gep == len(plan) - 1:
            print(f"  episode {gep:3d}/{len(plan) - 1}  task {i} {demo}  T={T} V={V} latent={tuple(lat.shape)}")

    info = json.load(open(os.path.join(args.reference, "meta", "info.json")))
    info.update(total_episodes=len(plan), total_frames=int(total_frames), total_videos=len(plan) * len(CAMS),
                total_tasks=len({i for _, i, _, _ in plan}), splits={"train": f"0:{len(plan)}"})
    json.dump(info, open(os.path.join(out, "meta", "info.json"), "w"), indent=4)
    with open(os.path.join(out, "meta", "tasks.jsonl"), "w") as f:
        for ti, lang in sorted((task_index(suite, i), lang) for i, lang in enumerate(langs)):
            f.write(json.dumps({"task_index": ti, "task": lang}) + "\n")
    with open(os.path.join(out, "meta", "episodes.jsonl"), "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in episodes)
    with open(os.path.join(out, "meta", "episodes_stats.jsonl"), "w") as f:
        f.writelines(json.dumps(s) + "\n" for s in stats)
    ref_emb = os.path.join(args.reference, "empty_emb.pt")
    if os.path.exists(ref_emb):
        shutil.copy(ref_emb, os.path.join(out, "empty_emb.pt"))
    else:   # the released file is the encoding of the empty prompt (one real token)
        torch.save(enc.text(""), os.path.join(out, "empty_emb.pt"))
    print(f"done: {len(plan)} episodes, {total_frames} frames -> {out}")


if __name__ == "__main__":
    main()
