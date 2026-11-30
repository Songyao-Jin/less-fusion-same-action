#!/usr/bin/env python3
"""Convert the HF `lerobot/libero` dataset (LeRobot v3.0) into Motus' native layout.

Output (read unchanged by data/robotwin2/robotwin_agilex_dataset.RobotWinTaskDataset
with `state_action_split: 8`):

    <output_root>/clean/<suite>__<idx02>_<slug>/
        videos/<episode_index>.mp4     384x320 canvas (agentview over wrist, see libero_common)
        qpos/<episode_index>.pt        float32 [T, 15] = [state_t (8) | action_{t-1} (7)]
        metas/<episode_index>.txt      ONE line: TEXT_PREFIX + task language
        umt5_wan/<episode_index>.pt    [tensor[L, 4096] bf16]   (list of length 1)
    <output_root>/manifest.json        per-task / per-episode bookkeeping for the gates

Why native layout instead of the repo's LeRobot loader: data/lerobot/lerobot_dataset.py
is pinned to LeRobot v2.1 (episodes.jsonl, per-episode mp4, hard-coded camera keys);
`lerobot/libero` is v3.0 with file-chunked parquet/mp4 and different camera keys.

Facts about the source:
    * 1693 episodes / 273,465 frames / 40 tasks (spatial, object, goal, 10; no_noops),
      every frame is one 20 Hz control step; `fps: 10` is only a label,
    * videos/observation.images.image{,2}/chunk-XXX/file-YYY.mp4 concatenate many
      episodes; meta/episodes/*.parquet gives each episode's (file, from_ts, to_ts),
    * observation.state [8] = eef_pos + axis-angle + gripper_qpos, action [7] = OSC delta
      + gripper in {-1, +1} (+1 close), frames already in the OpenVLA orientation.

Usage:
    python data/libero/libero_converter.py \
        --dataset-root /path/to/huggingface/lerobot/lerobot/libero \
        --output-root  /path/to/libero_processed \
        --wan-path     pretrained_models/Wan2.2-TI2V-5B \
        --workers 16
    # smoke: --limit-episodes 6 ; T5 only: --t5-only ; no T5: --skip-t5
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from libero_common import (  # noqa: E402
    ACTION_DIM,
    CAM_SIZE,
    QPOS_DIM,
    STATE_DIM,
    build_canvas,
    make_instruction,
    make_qpos_rows,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("libero_converter")

CAM_AGENT = "observation.images.image"
CAM_WRIST = "observation.images.image2"
SPLIT_NAME = "clean"


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------

def slugify(text: str, max_len: int = 60) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:max_len].rstrip("_")


def load_task_map(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def task_dir_name(task_map: dict, language: str) -> str:
    entry = task_map.get(language)
    if entry is None:
        # tolerate trailing punctuation / whitespace differences
        norm = {k.strip().rstrip(".").lower(): v for k, v in task_map.items()}
        entry = norm.get(language.strip().rstrip(".").lower())
    if entry is None:
        raise KeyError(f"task language not in LIBERO benchmark map: {language!r}")
    return f"{entry['suite']}__{entry['task_idx']:02d}_{slugify(language)}", entry


def read_meta(dataset_root: Path):
    import pandas as pd

    info = json.load(open(dataset_root / "meta" / "info.json"))
    assert info["codebase_version"].startswith("v3"), info["codebase_version"]
    fps = float(info["fps"])
    tasks = pd.read_parquet(dataset_root / "meta" / "tasks.parquet")
    # tasks.parquet: index = language, column task_index
    task_by_index = {int(r.task_index): str(lang) for lang, r in tasks.iterrows()}
    ep_files = sorted((dataset_root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    episodes = pd.concat([pd.read_parquet(p) for p in ep_files], ignore_index=True)
    episodes = episodes.sort_values("episode_index").reset_index(drop=True)
    data_files = sorted((dataset_root / "data").glob("chunk-*/*.parquet"))
    cols = ["episode_index", "frame_index", "timestamp", "task_index", "observation.state", "action"]
    data = pd.concat([pd.read_parquet(p, columns=cols) for p in data_files], ignore_index=True)
    data = data.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    return info, fps, task_by_index, episodes, data


# ---------------------------------------------------------------------------
# video decoding (PyAV; AV1 via libdav1d)
# ---------------------------------------------------------------------------

def decode_file(path: Path, fps: float) -> dict[int, np.ndarray]:
    """Decode a whole file-chunked mp4 -> {frame_index: uint8 HWC RGB}."""
    import av

    frames: dict[int, np.ndarray] = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = float(stream.time_base)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise RuntimeError(f"frame without pts in {path}")
            idx = int(round(frame.pts * tb * fps))
            frames[idx] = frame.to_ndarray(format="rgb24")
    return frames


def episode_frames(frames: dict[int, np.ndarray], from_ts: float, to_ts: float, fps: float, length: int) -> np.ndarray:
    start = int(round(from_ts * fps))
    stop = int(round(to_ts * fps))
    idxs = list(range(start, stop))
    if len(idxs) != length:
        raise RuntimeError(f"timestamp window [{from_ts},{to_ts}) -> {len(idxs)} frames but episode length {length}")
    missing = [i for i in idxs if i not in frames]
    if missing:
        raise RuntimeError(f"missing decoded frames {missing[:5]}... in window [{start},{stop})")
    return np.stack([frames[i] for i in idxs], axis=0)


# ---------------------------------------------------------------------------
# per-file worker
# ---------------------------------------------------------------------------

def write_video(path: Path, canvases: np.ndarray, fps: float) -> None:
    """cv2 mp4v like the RoboTwin converter (data/robotwin2/.../robotwin_converter.py:342).
    Frames are RGB -> convert to BGR for VideoWriter so decord reads true RGB back."""
    import cv2

    h, w = canvases.shape[1:3]
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open VideoWriter for {path}")
    try:
        for fr in canvases:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _work(job: dict) -> list[dict]:
    """job: one (agent_file, wrist_file) pair with its list of episodes."""
    import torch

    fps = job["fps"]
    agent = decode_file(Path(job["agent_file"]), fps)
    wrist = decode_file(Path(job["wrist_file"]), fps)
    out_rows = []
    for ep in job["episodes"]:
        t0 = time.time()
        T = int(ep["length"])
        a = episode_frames(agent, ep["agent_from"], ep["agent_to"], fps, T)
        w = episode_frames(wrist, ep["wrist_from"], ep["wrist_to"], fps, T)
        if a.shape[1:3] != (CAM_SIZE, CAM_SIZE) or w.shape[1:3] != (CAM_SIZE, CAM_SIZE):
            raise RuntimeError(f"unexpected camera size {a.shape} / {w.shape}")
        canvases = np.stack([build_canvas(a[i], w[i]) for i in range(T)], axis=0)

        state = np.asarray(ep["state"], dtype=np.float32)
        action = np.asarray(ep["action"], dtype=np.float32)
        qpos = make_qpos_rows(state, action)
        assert qpos.shape == (T, QPOS_DIM), qpos.shape

        task_dir = Path(job["output_root"]) / SPLIT_NAME / ep["task_dir"]
        name = str(int(ep["episode_index"]))
        write_video(task_dir / "videos" / f"{name}.mp4", canvases, job["video_fps"])
        (task_dir / "qpos").mkdir(parents=True, exist_ok=True)
        torch.save(torch.from_numpy(qpos), task_dir / "qpos" / f"{name}.pt")
        (task_dir / "metas").mkdir(parents=True, exist_ok=True)
        with open(task_dir / "metas" / f"{name}.txt", "w", encoding="utf-8") as f:
            f.write(ep["instruction"] + "\n")
        out_rows.append({
            "episode_index": int(ep["episode_index"]),
            "task_dir": ep["task_dir"],
            "task_language": ep["task_language"],
            "length": T,
            "gripper_min": float(action[:, 6].min()),
            "gripper_max": float(action[:, 6].max()),
            "action_absmax": [float(x) for x in np.abs(action).max(axis=0)],
            "seconds": round(time.time() - t0, 2),
        })
    return out_rows


# ---------------------------------------------------------------------------
# T5 (Wan umt5-xxl) embeddings: 40 unique instructions -> one file per episode
# ---------------------------------------------------------------------------

def run_t5(output_root: Path, wan_path: Path, device: str, overwrite: bool) -> None:
    import torch

    bak = _REPO / "bak"
    if str(bak) not in sys.path:
        sys.path.insert(0, str(bak))
    from wan.modules.t5 import T5EncoderModel  # noqa: E402

    metas = sorted((output_root / SPLIT_NAME).glob("*/metas/*.txt"))
    if not metas:
        raise RuntimeError(f"no metas under {output_root / SPLIT_NAME}")
    texts = {}
    for m in metas:
        line = open(m, encoding="utf-8").read().strip()
        if not line:
            raise RuntimeError(f"empty meta {m}")
        texts[m] = line
    unique = sorted(set(texts.values()))
    logger.info(f"T5: {len(metas)} metas, {len(unique)} unique instructions, device={device}")

    torch.cuda.set_device(torch.device(device))
    enc = T5EncoderModel(
        text_len=512, dtype=torch.bfloat16, device=torch.device(device),
        checkpoint_path=str(wan_path / "models_t5_umt5-xxl-enc-bf16.pth"),
        tokenizer_path=str(wan_path / "google" / "umt5-xxl"),
    )
    emb_by_text = {}
    with torch.no_grad():
        for i in range(0, len(unique), 8):
            batch = unique[i:i + 8]
            outs = enc(batch, torch.device(device))          # list of [L, 4096] (unpadded)
            for t, o in zip(batch, outs):
                emb_by_text[t] = o.detach().to("cpu")
    n_written = 0
    for m, t in texts.items():
        out = m.parents[1] / "umt5_wan" / (m.stem + ".pt")
        if out.exists() and not overwrite:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save([emb_by_text[t].clone()], out)          # list of length 1, like RoboTwin's list of 100
        n_written += 1
    lens = {t: int(e.shape[0]) for t, e in emb_by_text.items()}
    logger.info(f"T5 done: wrote {n_written} files; token lengths min={min(lens.values())} max={max(lens.values())}")


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def build_jobs(dataset_root: Path, output_root: Path, task_map: dict, fps: float, episodes, data, task_by_index,
               limit_episodes: int | None, video_fps: float) -> tuple[list[dict], dict]:
    info = json.load(open(dataset_root / "meta" / "info.json"))
    video_path_tmpl = info["video_path"]

    def vpath(key, chunk, file):
        return dataset_root / video_path_tmpl.format(video_key=key, chunk_index=int(chunk), file_index=int(file))

    grouped = data.groupby("episode_index", sort=True)
    by_file: dict[tuple[str, str], list[dict]] = defaultdict(list)
    task_counts: dict[str, int] = defaultdict(int)
    n = 0
    for _, row in episodes.iterrows():
        ep_idx = int(row["episode_index"])
        if limit_episodes is not None and n >= limit_episodes:
            break
        g = grouped.get_group(ep_idx)
        T = int(row["length"])
        if len(g) != T:
            raise RuntimeError(f"episode {ep_idx}: parquet rows {len(g)} != length {T}")
        if not np.array_equal(g["frame_index"].to_numpy(), np.arange(T)):
            raise RuntimeError(f"episode {ep_idx}: frame_index not contiguous")
        task_indices = set(int(x) for x in g["task_index"].unique())
        if len(task_indices) != 1:
            raise RuntimeError(f"episode {ep_idx}: multiple task_index {task_indices}")
        language = task_by_index[task_indices.pop()]
        tdir, _entry = task_dir_name(task_map, language)
        state = np.stack(g["observation.state"].to_numpy()).astype(np.float32)
        action = np.stack(g["action"].to_numpy()).astype(np.float32)
        assert state.shape == (T, STATE_DIM) and action.shape == (T, ACTION_DIM), (state.shape, action.shape)
        agent_file = vpath(CAM_AGENT, row[f"videos/{CAM_AGENT}/chunk_index"], row[f"videos/{CAM_AGENT}/file_index"])
        wrist_file = vpath(CAM_WRIST, row[f"videos/{CAM_WRIST}/chunk_index"], row[f"videos/{CAM_WRIST}/file_index"])
        by_file[(str(agent_file), str(wrist_file))].append({
            "episode_index": ep_idx, "length": T, "task_dir": tdir, "task_language": language,
            "instruction": make_instruction(language),
            "agent_from": float(row[f"videos/{CAM_AGENT}/from_timestamp"]),
            "agent_to": float(row[f"videos/{CAM_AGENT}/to_timestamp"]),
            "wrist_from": float(row[f"videos/{CAM_WRIST}/from_timestamp"]),
            "wrist_to": float(row[f"videos/{CAM_WRIST}/to_timestamp"]),
            "state": state.tolist(), "action": action.tolist(),
        })
        task_counts[tdir] += 1
        n += 1
    jobs = [
        {"agent_file": af, "wrist_file": wf, "episodes": eps, "fps": fps, "video_fps": video_fps,
         "output_root": str(output_root)}
        for (af, wf), eps in sorted(by_file.items())
    ]
    return jobs, dict(task_counts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", required=True, type=Path)
    ap.add_argument("--output-root", required=True, type=Path)
    ap.add_argument("--task-map", type=Path, default=_HERE / "libero_task_map.json")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--video-fps", type=float, default=20.0, help="fps label written into the mp4 (frames = 20 Hz control steps)")
    ap.add_argument("--limit-episodes", type=int, default=None, help="smoke: only the first N episodes")
    ap.add_argument("--wan-path", type=Path, default=None, help="Wan2.2-TI2V-5B dir (umt5 + tokenizer) for T5 embeddings")
    ap.add_argument("--t5-device", default="cuda:0")
    ap.add_argument("--t5-only", action="store_true")
    ap.add_argument("--skip-t5", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = args.output_root
    if not args.t5_only:
        task_map = load_task_map(args.task_map)
        info, fps, task_by_index, episodes, data = read_meta(args.dataset_root)
        logger.info(f"dataset: {len(episodes)} episodes, {len(data)} frames, fps label {fps}, tasks {len(task_by_index)}")
        jobs, task_counts = build_jobs(args.dataset_root, out, task_map, fps, episodes, data, task_by_index,
                                       args.limit_episodes, args.video_fps)
        n_eps = sum(len(j["episodes"]) for j in jobs)
        logger.info(f"{len(jobs)} video-file jobs, {n_eps} episodes, {len(task_counts)} task dirs")
        (out / SPLIT_NAME).mkdir(parents=True, exist_ok=True)
        rows: list[dict] = []
        t0 = time.time()
        if args.workers <= 1:
            for j in jobs:
                rows.extend(_work(j))
                logger.info(f"done {len(rows)}/{n_eps} episodes ({time.time() - t0:.0f}s)")
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=min(args.workers, len(jobs))) as pool:
                for r in pool.imap_unordered(_work, jobs):
                    rows.extend(r)
                    logger.info(f"done {len(rows)}/{n_eps} episodes ({time.time() - t0:.0f}s)")
        rows.sort(key=lambda r: r["episode_index"])
        lengths = [r["length"] for r in rows]
        manifest = {
            "dataset_root": str(args.dataset_root), "output_root": str(out), "split": SPLIT_NAME,
            "fps_label": fps, "video_fps": args.video_fps, "canvas_hw": [384, 320],
            "state_dim": STATE_DIM, "action_dim": ACTION_DIM, "qpos_dim": QPOS_DIM,
            "qpos_layout": "[state_t | action_{t-1}] (row 0 repeats action_0)",
            "num_episodes": len(rows), "num_frames": int(sum(lengths)),
            "length_min": int(min(lengths)), "length_max": int(max(lengths)), "length_mean": float(np.mean(lengths)),
            "num_short_episodes_lt_33": int(sum(1 for L in lengths if L < 33)),
            "gripper_min": float(min(r["gripper_min"] for r in rows)),
            "gripper_max": float(max(r["gripper_max"] for r in rows)),
            "task_counts": task_counts,
            "episodes": rows,
        }
        with open(out / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=1)
        logger.info(f"manifest written: {len(rows)} episodes, {manifest['num_frames']} frames, "
                    f"lengths {manifest['length_min']}..{manifest['length_max']} (mean {manifest['length_mean']:.1f}), "
                    f"short(<33)={manifest['num_short_episodes_lt_33']}, gripper [{manifest['gripper_min']}, {manifest['gripper_max']}]")

    if not args.skip_t5:
        if args.wan_path is None:
            raise SystemExit("--wan-path is required for T5 embeddings (or pass --skip-t5)")
        run_t5(out, args.wan_path, args.t5_device, args.overwrite)


if __name__ == "__main__":
    main()
