#!/usr/bin/env python
"""Equivalence gates for the InternVLA-A1 deployment under early-layer fusion (one GPU, no simulator).

Two processes running the same model differ in the prefill cache by ~5e-2 and in the actions by ~1e-3 (vision tower /
cuDNN algorithm drift), far above what these gates need, so both sides of every comparison run in ONE process and the
embedder outputs (embed_prefix / embed_middle) recorded on the first side are REPLAYED into the second. The sides share
those embedder weights, so the replay only removes embedder non-determinism and isolates the transformer stacks.

  gate A  --ckpt         full-depth build: act_expert.forward vs the structural Act loop of QwenA1.denoise_step
                         (QwenA1._force_act_layer_loop), same prefill. Expected bit-identical.
  gate B  --ckpt         full-depth build + evaluation mask (early fusion, N = --layers) vs the same checkpoint built
                         with backbone_num_layers = N. Und/Gen cache layers 0..N-1 and the actions must agree.
  gate C  --truncated    the directory written by deploy/truncate_checkpoint.py vs the in-memory truncation of gate B.
                         Same weights, same graph: expected bit-identical.

    python deploy/check_equivalence.py --ckpt <full early-half ckpt> --layers 14 --truncated <truncated ckpt> --dtype float32

fp32 with deterministic cuDNN/TF32 flags is the strict setting; bfloat16 shows the deployed precision.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402
import a1_eval_utils as U  # noqa: E402  (put on sys.path by bench)
from lerobot.policies.InternVLA_A1_3B import fusion_mask as FM  # noqa: E402


def det_flags():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class EmbedReplay:
    """Record embed_prefix / embed_middle outputs on one model; replay them into another."""

    NAMES = ("embed_prefix", "embed_middle")

    def __init__(self, model):
        self.model = model
        self.rec = {n: [] for n in self.NAMES}
        self.play = None
        self.i = {n: 0 for n in self.NAMES}
        for name in self.NAMES:
            setattr(model, name, self._make(name, getattr(model, name)))

    def _make(self, name, orig):
        def f(*a, **kw):
            if self.play is not None:
                out = self.play[name][self.i[name]]
                self.i[name] += 1
                return out
            out = orig(*a, **kw)
            self.rec[name].append(tuple(t.detach().clone() for t in out))
            return out
        return f

    def reset_record(self):
        self.rec = {n: [] for n in self.NAMES}

    def start_replay(self, rec):
        self.play = rec
        self.i = {n: 0 for n in self.NAMES}

    def stop_replay(self):
        self.play = None


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max())


def run_once(policy, inputs):
    with torch.no_grad():
        actions, _ = policy.predict_action_chunk(inputs, decode_image=False)
    torch.cuda.synchronize()
    return actions.detach().float().cpu()


def cmp_cache(ca, cb, n, atol):
    worst, exact = 0.0, True
    for i in range(n):
        worst = max(worst, maxdiff(ca[i][0], cb[i][0]), maxdiff(ca[i][1], cb[i][1]))
        exact = exact and torch.equal(ca[i][0], cb[i][0]) and torch.equal(ca[i][1], cb[i][1])
    return worst, exact, worst <= atol


def release():
    """Call after the caller has dropped its own references (a helper cannot delete its caller's locals)."""
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="full checkpoint (the paper's early-half arm, or any A1 checkpoint)")
    ap.add_argument("--layers", type=int, default=14, help="N of early-layer fusion (14 = early-half)")
    ap.add_argument("--truncated", default="", help="directory written by deploy/truncate_checkpoint.py --layers N (gate C)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--atol", type=float, default=1e-4, help="actions tolerance for gate B")
    ap.add_argument("--cache-atol", type=float, default=1e-6, help="cache tolerance for gates A / B")
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--stats-key", default="aloha")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-det", action="store_true", help="leave cuDNN / TF32 at their defaults")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if not args.no_det:
        det_flags()
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    N = args.layers
    report = {"dtype": args.dtype, "layers": N, "deterministic_flags": not args.no_det}
    ok_all = True
    ck = U.resolve_ckpt_dir(args.ckpt)

    def build(ckpt, n):
        p, cfg, _ = B.build_policy(ckpt, n, dtype)
        return p.cuda().to(dtype).eval(), cfg

    def noise_for(cfg):
        g = torch.Generator(device="cuda").manual_seed(args.seed)
        return torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, dtype=torch.float32, device="cuda")

    # ------------------------------------------------------------------ gate A: HF path vs structural loop
    A, cfg = build(ck, 0)
    if int(getattr(cfg, "backbone_num_layers", 0) or 0):
        sys.exit(f"--ckpt must be the full checkpoint (this one has backbone_num_layers={cfg.backbone_num_layers}); "
                 "pass the truncated one as --truncated")
    NL = len(A.model.qwen3_vl_with_expert.act_expert.layers)
    rep = EmbedReplay(A.model)
    probe = B.Probe(A, noise_for(cfg))
    inputs, _ = B.make_batch(ck, cfg, dtype, B.INSTRUCTION, args.seed, args.height, args.width, stats_key=args.stats_key)

    a1 = run_once(A, inputs); c1 = B.cache_tensors(probe.pkv, NL); e1 = {n: rep.rec[n][0] for n in rep.NAMES}
    rep.reset_record(); probe.reset()
    a2 = run_once(A, inputs); c2 = B.cache_tensors(probe.pkv, NL); e2 = {n: rep.rec[n][0] for n in rep.NAMES}
    emb_d = {n: max(maxdiff(x, y) for x, y in zip(e1[n], e2[n])) for n in rep.NAMES}
    cw, cexact, _ = cmp_cache(c1, c2, NL, args.cache_atol)
    report["repeat"] = {"embed_maxdiff": emb_d, "cache_maxdiff": cw, "cache_exact": cexact, "actions_maxdiff": maxdiff(a1, a2)}
    print(f"[repeat] same build twice in one process: embed d={emb_d} cache d={cw:.2e} exact={cexact} actions d={maxdiff(a1, a2):.2e}", flush=True)

    rep.start_replay({n: [e1[n]] for n in rep.NAMES}); probe.reset()
    A.model._force_act_layer_loop = True  # noqa: SLF001
    a3 = run_once(A, inputs); c3 = B.cache_tensors(probe.pkv, NL)
    A.model._force_act_layer_loop = False  # noqa: SLF001
    rep.stop_replay()
    cw, cexact, cok = cmp_cache(c1, c3, NL, args.cache_atol)
    ad = maxdiff(a1, a3); aok = ad <= args.atol
    report["gateA_loop_vs_hf"] = {"cache_maxdiff": cw, "cache_exact": cexact, "actions_maxdiff": ad, "actions_exact": bool(torch.equal(a1, a3)), "ok": bool(cok and aok)}
    ok_all &= cok and aok
    print(f"[gate A] structural Act loop vs act_expert.forward (same prefill): cache d={cw:.2e} exact={cexact} | "
          f"actions max|d|={ad:.3e} exact={torch.equal(a1, a3)} -> {'OK' if (cok and aok) else 'FAIL'}", flush=True)

    # ------------------------------------------------------------------ gate B: mask(N) vs backbone_num_layers=N
    install = FM.install_eval_mask(A, FM.FusionSpec("early", N), log=print)
    rep.reset_record(); probe.reset()
    a_ref = run_once(A, inputs)
    lengths = FM.check_sequence_lengths(install)
    c_ref = B.cache_tensors(probe.pkv, NL)
    e_ref = {n: [rep.rec[n][0]] for n in rep.NAMES}
    csA = B.cache_stats(probe.pkv)
    print(f"[ref   ] masked full-depth: lengths {lengths}, cache layers={csA['layers']} bytes={B.mib(csA['bytes']):.1f} MiB", flush=True)
    FM.uninstall_eval_mask(A, install)
    A = probe = rep = install = None
    release()

    S, cfgS = build(ck, N)
    accS = B.accounting(S, ck)
    repS = EmbedReplay(S.model)
    probeS = B.Probe(S, noise_for(cfgS))
    b_own = run_once(S, inputs)
    e_own = {n: repS.rec[n][0] for n in repS.NAMES}
    emb_d = {n: max(maxdiff(x, y) for x, y in zip(e_own[n], e_ref[n][0])) for n in repS.NAMES}
    repS.start_replay(e_ref); probeS.reset()
    a_struct = run_once(S, inputs)
    repS.stop_replay()
    c_struct = B.cache_tensors(probeS.pkv, N)
    csS = B.cache_stats(probeS.pkv)
    cw, cexact, cok = cmp_cache(c_ref, c_struct, N, args.cache_atol)
    ad = maxdiff(a_ref, a_struct); aok = ad <= args.atol
    depth_ok = csS["layers"] == N and accS["depth"] == {"und": N, "gen": N, "act": NL}
    report["gateB_struct_vs_masked"] = {
        "layers": N, "depth": accS["depth"], "dropped_layers": accS["dropped_layers_by_expert"], "dropped_tensors": accS["dropped_tensors"],
        "dropped_numel": accS["dropped_numel"], "missing_keys": accS["missing_keys"], "embed_own_vs_ref_maxdiff": emb_d,
        "cache_layers": [csA["layers"], csS["layers"]], "cache_bytes": [csA["bytes"], csS["bytes"]],
        "cache_maxdiff_0_to_N": cw, "cache_exact": cexact, "actions_maxdiff_replayed": ad, "actions_maxdiff_own_embedders": maxdiff(a_ref, b_own),
        "ok": bool(cok and aok and depth_ok and not accS["missing_keys"]),
    }
    ok_all &= cok and aok and depth_ok and not accS["missing_keys"]
    print(f"[gate B] backbone_num_layers={N} vs mask(N={N}), replayed prefill: cache[0:{N}] d={cw:.2e} exact={cexact} | "
          f"actions max|d|={ad:.3e} <= {args.atol} -> {'OK' if aok else 'FAIL'} | (own embedders: {maxdiff(a_ref, b_own):.3e}) | "
          f"cache layers {csA['layers']}->{csS['layers']} bytes {B.mib(csA['bytes']):.1f}->{B.mib(csS['bytes']):.1f} MiB", flush=True)
    print(f"[gate B] dropped layers={accS['dropped_layers_by_expert']} tensors={accS['dropped_tensors']} params={accS['dropped_numel']/1e6:.1f}M "
          f"missing={accS['missing_keys']}", flush=True)

    # ------------------------------------------------------------------ gate C: truncated file vs in-memory truncation
    if args.truncated:
        probeS.reset()
        repS.start_replay(e_ref)
        a_mem = run_once(S, inputs)
        repS.stop_replay()
        S = probeS = repS = None
        release()
        tk = U.resolve_ckpt_dir(args.truncated)
        T, cfgT = build(tk, 0)
        accT = B.accounting(T, tk)
        repT = EmbedReplay(T.model)
        probeT = B.Probe(T, noise_for(cfgT))
        repT.start_replay(e_ref)
        a_file = run_once(T, inputs)
        repT.stop_replay()
        exact = bool(torch.equal(a_mem, a_file))
        file_ok = exact and accT["depth"] == {"und": N, "gen": N, "act": NL} and not accT["missing_keys"] and accT["dropped_tensors"] == 0
        report["gateC_truncated_file"] = {"depth": accT["depth"], "ckpt_tensors": accT["ckpt_tensors"], "dropped_tensors": accT["dropped_tensors"],
                                          "missing_keys": accT["missing_keys"], "actions_maxdiff": maxdiff(a_mem, a_file), "actions_exact": exact, "ok": file_ok}
        ok_all &= file_ok
        print(f"[gate C] truncated checkpoint {tk.name}: depth {accT['depth']}, {accT['ckpt_tensors']} tensors, not loaded {accT['dropped_tensors']}, "
              f"missing {accT['missing_keys']} | actions vs in-memory truncation max|d|={maxdiff(a_mem, a_file):.3e} exact={exact} -> {'OK' if file_ok else 'FAIL'}", flush=True)

    report["ALL_OK"] = bool(ok_all)
    print(f"[done  ] ALL_OK={bool(ok_all)}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
