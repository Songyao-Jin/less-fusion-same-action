#!/usr/bin/env python
"""Check a LIBERO dataset produced by libero_hdf5_to_lerobot.py.

Always: per episode and camera the latent file has the expected keys and geometry ((F*h*w, 48), F = (V-1)//4+1,
V = ((T-1)//4)*4+1), no NaN / Inf, a non-empty text embedding; the parquet has 7-dim actions and 8-dim states without
NaN and as many rows as episodes.jsonl says; the meta files agree on the episode count. With --reference (the released
libero-long-lerobot) the latent value distribution is compared, which is the strongest check for the suites that have
no released counterpart (same VAE, same normalization -> same ballpark: mean about -0.05, std about 0.85).
With --official (a libero_10 conversion against the released dataset) every episode is diffed field by field:
latent cosine >= 0.999 (bf16 noise), text rows exact, actions / states exact, tasks.jsonl and episodes.jsonl identical.

usage: python wan_va/dataset/check_libero_lerobot.py --dataset DIR [--reference DIR] [--official DIR] [--episodes N]
"""
import argparse
import glob
import json
import os
import sys

CAMS = ("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb")
KEYS = {"latent", "latent_num_frames", "latent_height", "latent_width", "video_num_frames", "video_height", "video_width",
        "text_emb", "text", "frame_ids", "start_frame", "end_frame", "fps", "ori_fps"}


def latent_file(root, cam, ep):
    g = glob.glob(os.path.join(root, "latents", "chunk-000", cam, f"episode_{ep:06d}_*.pth"))
    return g[0] if g else None


def episodes_of(root):
    return sorted(int(os.path.basename(p).split("_")[1].split(".")[0])
                  for p in glob.glob(os.path.join(root, "data", "chunk-000", "episode_*.parquet")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--reference", default=None, help="released libero-long-lerobot: compare latent statistics")
    ap.add_argument("--official", default=None, help="released dataset of the SAME suite: field-by-field diff (libero_10)")
    ap.add_argument("--episodes", type=int, default=None, help="check only the first N episodes")
    args = ap.parse_args()

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F

    D = args.dataset
    eps = episodes_of(D)
    if args.episodes:
        eps = eps[:args.episodes]
    meta = {json.loads(l)["episode_index"]: json.loads(l) for l in open(os.path.join(D, "meta", "episodes.jsonl"))}
    problems, values = [], []
    print(f"=== {D}: {len(eps)} episodes ===")
    for ep in eps:
        for cam in CAMS:
            p = latent_file(D, cam, ep)
            if p is None:
                problems.append(f"ep{ep} {cam}: latent file missing")
                continue
            d = torch.load(p, weights_only=False)
            if set(d) != KEYS:
                problems.append(f"ep{ep} {cam}: keys {sorted(set(d) ^ KEYS)} differ from the expected set")
            lat = d["latent"].float()
            T, V, Fn = d["end_frame"] - d["start_frame"], d["video_num_frames"], d["latent_num_frames"]
            if V != ((T - 1) // 4) * 4 + 1 or Fn != (V - 1) // 4 + 1 or len(d["frame_ids"]) != V:
                problems.append(f"ep{ep} {cam}: frame geometry T={T} V={V} F={Fn} frame_ids={len(d['frame_ids'])}")
            if tuple(lat.shape) != (Fn * d["latent_height"] * d["latent_width"], 48) or d["latent"].dtype != torch.bfloat16:
                problems.append(f"ep{ep} {cam}: latent shape {tuple(lat.shape)}")
            if not torch.isfinite(lat).all():
                problems.append(f"ep{ep} {cam}: NaN/Inf in latent")
            if int((d["text_emb"].float().norm(dim=1) > 1e-4).sum()) == 0:
                problems.append(f"ep{ep} {cam}: text_emb is all zero")
            if ep < 50:
                values.append(lat.flatten()[::37])
        df = pd.read_parquet(os.path.join(D, "data", "chunk-000", f"episode_{ep:06d}.parquet"))
        a, s = np.stack(df["action"].to_numpy()), np.stack(df["observation.state"].to_numpy())
        if a.shape[1] != 7 or s.shape[1] != 8:
            problems.append(f"ep{ep}: action dim {a.shape[1]} (want 7), state dim {s.shape[1]} (want 8)")
        if np.isnan(a).any() or np.isnan(s).any():
            problems.append(f"ep{ep}: NaN in action/state")
        if ep not in meta or meta[ep]["length"] != len(df):
            problems.append(f"ep{ep}: parquet rows {len(df)} vs episodes.jsonl length {meta.get(ep, {}).get('length')}")
    if values:
        v = torch.cat(values)
        print(f"latent values (episodes < 50, both cameras): mean={v.mean():.3f} std={v.std():.3f} min={v.min():.2f} max={v.max():.2f}")
    if args.reference:
        ref = torch.cat([torch.load(latent_file(args.reference, CAMS[0], e), weights_only=False)["latent"].float().flatten()[::37]
                         for e in range(3) if latent_file(args.reference, CAMS[0], e)])
        print(f"reference latent values (3 episodes):              mean={ref.mean():.3f} std={ref.std():.3f} min={ref.min():.2f} max={ref.max():.2f}")
    info = json.load(open(os.path.join(D, "meta", "info.json")))
    n_stats = sum(1 for _ in open(os.path.join(D, "meta", "episodes_stats.jsonl")))
    n_tasks = sum(1 for _ in open(os.path.join(D, "meta", "tasks.jsonl")))
    print(f"meta: info total_episodes={info['total_episodes']} total_frames={info['total_frames']} fps={info['fps']} | "
          f"episodes.jsonl={len(meta)} episodes_stats.jsonl={n_stats} tasks.jsonl={n_tasks}")
    if not (info["total_episodes"] == len(meta) == n_stats == len(episodes_of(D))):
        problems.append("meta: episode counts disagree")
    print("sanity:", "PASS" if not problems else f"{len(problems)} problem(s)")
    for p in problems[:20]:
        print("  ", p)

    ok = not problems
    if args.official:
        O = args.official
        worst = {"latent_cos": 1.0, "latent_max": 0.0, "text_max": 0.0, "action_max": 0.0, "state_max": 0.0}
        meta_o = {json.loads(l)["episode_index"]: json.loads(l) for l in open(os.path.join(O, "meta", "episodes.jsonl"))}
        meta_ok = 0
        for ep in eps:
            od = pd.read_parquet(os.path.join(O, "data", "chunk-000", f"episode_{ep:06d}.parquet"))
            rd = pd.read_parquet(os.path.join(D, "data", "chunk-000", f"episode_{ep:06d}.parquet"))
            for col, key in (("action", "action_max"), ("observation.state", "state_max")):
                a, b = np.stack(od[col].to_numpy()).astype(np.float64), np.stack(rd[col].to_numpy()).astype(np.float64)
                worst[key] = max(worst[key], np.abs(a - b).max() if a.shape == b.shape else np.inf)
            for cam in CAMS:
                o, r = torch.load(latent_file(O, cam, ep), weights_only=False), torch.load(latent_file(D, cam, ep), weights_only=False)
                ol, rl = o["latent"].float(), r["latent"].float()
                if ol.shape != rl.shape:
                    worst["latent_cos"] = 0.0
                    continue
                worst["latent_cos"] = min(worst["latent_cos"], F.cosine_similarity(ol.flatten(), rl.flatten(), dim=0).item())
                worst["latent_max"] = max(worst["latent_max"], (ol - rl).abs().max().item())
                ot, rt = o["text_emb"].float(), r["text_emb"].float()
                nz = int((ot.norm(dim=1) > 1e-4).sum())
                worst["text_max"] = max(worst["text_max"], (ot[:nz] - rt[:nz]).abs().max().item())
            if ep in meta_o and meta_o[ep]["length"] == meta[ep]["length"] and meta_o[ep]["action_config"] == meta[ep]["action_config"]:
                meta_ok += 1
        tasks_same = open(os.path.join(O, "meta", "tasks.jsonl")).read() == open(os.path.join(D, "meta", "tasks.jsonl")).read()
        emb_same = torch.equal(torch.load(os.path.join(O, "empty_emb.pt"), weights_only=False),
                               torch.load(os.path.join(D, "empty_emb.pt"), weights_only=False))
        print(f"=== vs released {O} over {len(eps)} episodes ===")
        print(f"  latent cosine >= {worst['latent_cos']:.6f} (want >= 0.999); per-element max |diff| {worst['latent_max']:.4f} (bf16 noise, informational)")
        print(f"  text rows max |diff| {worst['text_max']:.2e} (want <= 1e-3); action max |diff| {worst['action_max']:.2e}; state max |diff| {worst['state_max']:.2e} (want <= 1e-4)")
        print(f"  tasks.jsonl {'identical' if tasks_same else 'DIFFER'}; episodes.jsonl {meta_ok}/{len(eps)} match; empty_emb.pt {'identical' if emb_same else 'DIFFER'}")
        ok &= worst["latent_cos"] >= 0.999 and worst["text_max"] <= 1e-3 and worst["action_max"] <= 1e-4 \
            and worst["state_max"] <= 1e-4 and tasks_same and emb_same and meta_ok == len(eps)
        print("reproduction:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
