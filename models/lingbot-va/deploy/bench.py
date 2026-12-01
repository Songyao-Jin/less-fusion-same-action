#!/usr/bin/env python
"""Deployment bench for LingBot-VA under early-layer fusion: the fusion mask vs the structural KV-cache cut.

In-process, no websocket, no simulator. Drives VA_Server exactly as the RoboTwin client does: _reset(prompt), chunk 0
_infer(first observation), then per chunk _compute_kv_cache(key frames, state) + _infer. Observations are seeded
synthetic frames under the config's camera keys and image size; the noise is seeded.

Sides (same process, one after the other, the model freed in between):
  mask    the checkpoint as evaluated in the paper: layer_cutoff from transformer/config.json, additive -inf on the
          history slots of layers >= cutoff, full KV pools
  struct  the same checkpoint with structural_cut=True (LINGBOT_STRUCTURAL_CUT=1 at the server): no KV pool for layers
          >= cutoff and cache-writing passes stopped there
  struct_full   structural_cut with cache-writing passes running all blocks (isolates the early-stop saving)
Every side after the first REPLAYS the first side's VAE encodes and prompt embeddings (shared weights, so the replay
only removes their non-determinism) and is teacher-forced with its previous-chunk actions, so per-chunk action /
latent differences isolate the transformer path. Reported per chunk: latency (kv-cache prime + infer), pool bytes,
observed attention key lengths per layer, peak memory.

    python deploy/bench.py --ckpt <early-half checkpoint dir> --config robotwin --out-dir <dir> --tag lc15
    python deploy/bench.py --ckpt ... --sides mask,struct --math-sdpa --chunks 8      # equivalence setting

The checkpoint directory holds transformer/ (with layer_cutoff in its config.json), vae/, text_encoder/, tokenizer/.
Bit-identical actions are expected for the first chunks; from the chunk where the key length first exceeds 2048 the
two sides differ by one bf16 ulp (SDPA reduction order of a masked full-length key set vs the shorter structural key
set), which the autoregressive video loop then carries along. Latency of a single rollout varies by a few per cent
between repeats (Python-side cache bookkeeping); report several repeats. For latency and memory numbers run one side
per process (--sides mask, then --sides struct): a side that follows another in the same process sees the first
side's allocations in its peak, and the math kernel of --math-sdpa is not the production kernel.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "wan_va"))

import wan_va_server as WS  # noqa: E402
from configs import VA_CONFIGS  # noqa: E402

INSTRUCTION = "Use the left arm to open the medium-sized rectangular microwave with textured top."


def log(*a):
    print(*a, flush=True)


def mib(x):
    return x / 2**20


def make_obs(rng, h, w, cam_keys):
    """One observation as the server's _encode_obs reads it: an HxWx3 uint8 frame per camera key."""
    return {k: rng.randint(0, 256, (h, w, 3), dtype=np.uint8) for k in cam_keys}


def build_server(ckpt: str, structural: bool, out_dir: str, config_name: str):
    cfg = copy.deepcopy(VA_CONFIGS[config_name])
    cfg.wan22_pretrained_model_name_or_path = ckpt
    cfg.local_rank = 0
    cfg.save_root = out_dir
    cfg.save_debug_pt = False
    # T5-XXL (~11 GB bf16) is only used at _reset; keeping it resident does not fit next to the transformer on a 48 GB card.
    # Offload VAE and T5 at load, then move only the VAEs back to the GPU after the prompt is encoded (run_side).
    cfg.enable_offload = True
    cfg.structural_cut = structural
    t0 = time.time()
    srv = WS.VA_Server(cfg)
    t_load = time.time() - t0
    tr = srv.transformer
    log(f"[build] {'struct' if structural else 'mask'}: layer_cutoff={tr.config.get('layer_cutoff')} structural_cut={tr.structural_cut} "
        f"blocks={len(tr.blocks)} load {t_load:.0f}s")
    return srv, cfg


class KeyLenProbe:
    """Max key length seen per self-attention layer, and for masked layers the number of unmasked keys."""

    def __init__(self, transformer):
        self.klen = {}
        self.eff = {}
        for i, blk in enumerate(transformer.blocks):
            a = blk.attn1
            op = a.attn_op

            def mk(i, op):
                def w(q, k, v, attn_mask=None):
                    self.klen[i] = max(self.klen.get(i, 0), int(k.shape[1]))
                    if attn_mask is not None:
                        self.eff[i] = max(self.eff.get(i, 0), int((attn_mask[0, 0, 0] > -1e30).sum()))
                        return op(q, k, v, attn_mask=attn_mask)
                    return op(q, k, v)
                return w
            a.attn_op = mk(i, op)

    def reset(self):
        self.klen.clear()
        self.eff.clear()


def pool_stats(transformer, cache_name="pos"):
    n = b = 0
    for blk in transformer.blocks:
        c = blk.attn1.attn_caches.get(cache_name) if blk.attn1.attn_caches is not None else None
        if c is None or c.get("k") is None:
            continue
        n += 1
        b += c["k"].numel() * c["k"].element_size() + c["v"].numel() * c["v"].element_size()
    return {"pools": n, "bytes": b}


def timed(fn):
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); e0.record()
    out = fn()
    e1.record(); torch.cuda.synchronize()
    return out, e0.elapsed_time(e1)


@torch.no_grad()
def run_side(args, structural: bool, replay=None, skip_write=True):
    # VA_Server.infer (the production entry point) is @torch.no_grad(); calling _compute_kv_cache / _infer directly
    # without it leaves the streaming VAE's feat_cache graph-attached and every chunk's encoder activations alive.
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    srv, cfg = build_server(args.ckpt, structural, args.out_dir, args.config)
    resident = torch.cuda.memory_allocated() - base
    if structural:
        srv.transformer.structural_skip_cache_write = bool(skip_write)
        log(f"[build] structural_skip_cache_write={srv.transformer.structural_skip_cache_write}")
    write_ev = []
    orig_fwd = srv.transformer.forward

    def fwd(*a, **kw):
        if kw.get("update_cache") != 2:
            return orig_fwd(*a, **kw)
        e0 = torch.cuda.Event(enable_timing=True); e0.record()
        out = orig_fwd(*a, **kw)
        e1 = torch.cuda.Event(enable_timing=True); e1.record()
        write_ev.append((e0, e1))
        return out
    srv.transformer.forward = fwd
    rec = {"enc": [], "prompt": None, "state": []}
    if replay is not None:
        it = iter(replay["enc"])
        srv._encode_obs = lambda obs: next(it).to(srv.device)  # noqa: SLF001
        pe, ne = replay["prompt"]
        srv.encode_prompt = lambda **kw: (pe.to(srv.device) if pe is not None else None, ne.to(srv.device) if ne is not None else None)
    else:
        orig_enc = srv._encode_obs  # noqa: SLF001

        def enc(obs):
            out = orig_enc(obs)
            rec["enc"].append(out.detach().cpu())
            return out
        srv._encode_obs = enc  # noqa: SLF001
    torch.manual_seed(args.seed)
    srv._reset(INSTRUCTION)  # noqa: SLF001
    srv.text_encoder.to("cpu")
    srv.streaming_vae.vae.to(srv.device)
    if srv.streaming_vae_half is not None:
        srv.streaming_vae_half.vae.to(srv.device)
    torch.cuda.empty_cache()
    if replay is None:
        rec["prompt"] = (srv.prompt_embeds.detach().cpu() if srv.prompt_embeds is not None else None,
                         srv.negative_prompt_embeds.detach().cpu() if srv.negative_prompt_embeds is not None else None)
    probe = KeyLenProbe(srv.transformer)
    rng = np.random.RandomState(args.seed)
    K = args.chunks
    # The VAE compresses time 4x, so a chunk of frame_chunk_size latent frames takes 4 * frame_chunk_size raw frames;
    # the first chunk takes 4 fewer because the initial observation is its first latent frame (RoboTwin: 4 then 8,
    # LIBERO: 12 then 16).
    per_chunk = 4 * cfg.frame_chunk_size
    h, w = args.height or cfg.height, args.width or cfg.width
    obs_seq = [make_obs(rng, h, w, list(cfg.obs_cam_keys)) for _ in range(per_chunk * K + 2)]

    chunks = []
    torch.manual_seed(args.seed * 1000)
    (action, latents), t_inf = timed(lambda: srv._infer(dict(obs=obs_seq[0]), frame_st_id=srv.frame_st_id))  # noqa: SLF001
    chunks.append({"i": 0, "kv_ms": 0.0, "write_ms": 0.0, "inf_ms": t_inf, "action": np.asarray(action),
                   "latent": latents.detach().float().cpu(), "klen": dict(probe.klen), "eff": dict(probe.eff)})
    log(f"[chunk 0] infer {t_inf:.0f} ms  action {np.asarray(action).shape}")
    oi = 1
    for c in range(1, K + 1):
        nkf = per_chunk - (4 if c == 1 else 0)
        key_frames = obs_seq[oi:oi + nkf]
        oi += nkf
        probe.reset()
        # teacher forcing: a replay side primes its cache with the FIRST side's previous-chunk actions
        state_in = replay["state"][c - 1] if replay is not None else action
        if replay is None:
            rec["state"].append(np.asarray(action).copy())
        write_ev.clear()
        _, t_kv = timed(lambda: srv._compute_kv_cache(dict(obs=key_frames, state=state_in)))  # noqa: SLF001
        t_write = sum(e0.elapsed_time(e1) for e0, e1 in write_ev)
        torch.manual_seed(args.seed * 1000 + c)
        (action, latents), t_inf = timed(lambda: srv._infer(dict(obs=key_frames), frame_st_id=srv.frame_st_id))  # noqa: SLF001
        ps = pool_stats(srv.transformer)
        chunks.append({"i": c, "kv_ms": t_kv, "write_ms": t_write, "inf_ms": t_inf, "action": np.asarray(action),
                       "latent": latents.detach().float().cpu(), "klen": dict(probe.klen), "eff": dict(probe.eff),
                       "pool_bytes": ps["bytes"], "pools": ps["pools"],
                       "mem_alloc": torch.cuda.memory_allocated(), "mem_peak": torch.cuda.max_memory_allocated()})
        if c in (1, 2, 5, 10, 15, 20, 25, 30, 36, 40) or c == K:
            cut = srv.transformer.config.get("layer_cutoff") or 0
            k_lo = max((v for i, v in probe.klen.items() if i < cut), default=0)
            k_hi = max((v for i, v in probe.klen.items() if i >= cut), default=0)
            e_hi = max((v for i, v in probe.eff.items() if i >= cut), default=None)
            log(f"[chunk {c:2d}] kv {t_kv:.0f} ms (cache-write passes {t_write:.0f}) + infer {t_inf:.0f} ms = {t_kv + t_inf:.0f} ms | "
                f"alloc {mib(chunks[-1]['mem_alloc']):.0f} peak {mib(chunks[-1]['mem_peak']):.0f} MiB | pools {ps['pools']} = {mib(ps['bytes']):.0f} MiB | "
                f"key len layers<cut max={k_lo}  layers>=cut max={k_hi}" + (f" (unmasked={e_hi})" if e_hi is not None else ""))
    peak = torch.cuda.max_memory_allocated() - base
    out = {"structural": structural, "resident": resident, "peak": peak, "chunks": chunks, "rec": rec,
           "final_pool": pool_stats(srv.transformer), "n_blocks": len(srv.transformer.blocks),
           "layer_cutoff": srv.transformer.config.get("layer_cutoff")}
    del srv, probe
    gc.collect()
    torch.cuda.empty_cache()
    return out


def summarize(tag, r):
    ch = r["chunks"]
    tot = lambda c: c["kv_ms"] + c["inf_ms"]  # noqa: E731
    steady = [tot(c) for c in ch if c["i"] >= 36] or [tot(c) for c in ch[-3:]]
    sel = [c for c in ch if c["i"] >= 36] or [ch[-1]]
    row = {"tag": tag, "resident_MiB": mib(r["resident"]), "peak_MiB": mib(r["peak"]),
           "pools": r["final_pool"]["pools"], "pool_MiB": mib(r["final_pool"]["bytes"]),
           "chunk0_ms": tot(ch[0]), "chunk1_ms": tot(ch[1]) if len(ch) > 1 else None,
           "chunk10_ms": next((tot(c) for c in ch if c["i"] == 10), None),
           "steady_ms_median": statistics.median(steady), "steady_ms_mean": statistics.mean(steady),
           "kv_ms_steady": statistics.mean(c["kv_ms"] for c in sel), "write_ms_steady": statistics.mean(c["write_ms"] for c in sel),
           "inf_ms_steady": statistics.mean(c["inf_ms"] for c in sel),
           "chunks": [{k: v for k, v in c.items() if isinstance(v, (int, float))} for c in ch]}
    last = ch[-1]
    cut = r["layer_cutoff"] or 0
    row["klen_below_cut"] = max((v for i, v in last["klen"].items() if i < cut), default=None)
    row["klen_at_or_above_cut"] = max((v for i, v in last["klen"].items() if i >= cut), default=None)
    row["eff_keys_at_or_above_cut"] = max((v for i, v in last["eff"].items() if i >= cut), default=None)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint dir with transformer/ (layer_cutoff set) + vae/ + text_encoder/ + tokenizer/")
    ap.add_argument("--config", default="robotwin", help="server config: robotwin | libero (camera keys, chunk sizes and image size come from it)")
    ap.add_argument("--sides", default="mask,struct", help="comma list of mask | struct | struct_full, run in this order")
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--height", type=int, default=0, help="raw frame height (0 = the config's height)")
    ap.add_argument("--width", type=int, default=0, help="raw frame width (0 = the config's width)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--math-sdpa", action="store_true", help="pin SDPA to the math kernel on every side (equivalence runs, not timing)")
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.math_sdpa:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        log("[sdpa ] math kernel only on every side (equivalence mode, not for timing)")
    sides = [s for s in args.sides.split(",") if s]
    assert set(sides) <= {"mask", "struct", "struct_full"}, sides
    results = {}
    first = first_name = None
    for s in sides:
        r = run_side(args, s != "mask", replay=first["rec"] if first else None, skip_write=(s != "struct_full"))
        results[s] = summarize(f"{args.tag}_{s}", r)
        log("[row  ] " + json.dumps({k: v for k, v in results[s].items() if k != "chunks"}))
        if first is None:
            first, first_name = r, s
            continue
        da = [float(np.abs(a["action"] - b["action"]).max()) for a, b in zip(first["chunks"], r["chunks"])]
        dl = [float((a["latent"] - b["latent"]).abs().max()) for a, b in zip(first["chunks"], r["chunks"])]
        key = "equiv" if (first_name, s) == ("mask", "struct") else f"equiv_{s}_vs_{first_name}"
        results[key] = {"action_maxabs_per_chunk": da, "latent_maxabs_per_chunk": dl, "action_maxabs": max(da), "latent_maxabs": max(dl),
                        "action_scale": float(np.abs(first["chunks"][-1]["action"]).max()),
                        "exact_chunks": sum(1 for d in da if d == 0.0)}
        log(f"[equiv] {s} vs {first_name} (replayed VAE / T5, same noise, teacher-forced state): action max|d| over {len(da)} chunks = {max(da):.3e} "
            f"(action scale {results[key]['action_scale']:.3f}, {results[key]['exact_chunks']} chunks bit-identical); latent max|d| = {max(dl):.3e}; "
            f"per-chunk action d: " + " ".join(f"{d:.1e}" for d in da[:12]) + (" ..." if len(da) > 12 else ""))
    Path(args.out_dir, f"{args.tag or 'bench'}.json").write_text(json.dumps(results, indent=1))
    log(f"[out  ] {Path(args.out_dir, (args.tag or 'bench') + '.json')}")


if __name__ == "__main__":
    main()
