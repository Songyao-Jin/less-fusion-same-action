#!/usr/bin/env python
"""Deployment bench and equivalence gates for pi0.5 (openpi PyTorch) under early-layer fusion.

Builds the policy the way scripts/serve_policy.py does (policy_config.create_trained_policy on a training config),
feeds an observation shaped like the RoboTwin client (3 cameras of 480x640, uint8 CHW, 14-dim state, prompt; --obs libero
for the LIBERO client's two 224x224 cameras and 8-dim state, the default with a LIBERO config) and reports
accounting / memory / KV cache / latency split into the conditioning stage (SigLIP + language embedding + prefix pass)
and the denoising stage. The PaliGemma text depth comes from the checkpoint (structural_prune.json, written by
deploy/truncate_checkpoint.py) or from --prefix-layers on a full checkpoint.

    python deploy/bench.py --ckpt <full ckpt>                                        # dense
    python deploy/bench.py --ckpt <full ckpt> --prefix-layers 9                      # early-half, deployed
    python deploy/bench.py --ckpt <truncated ckpt>                                   # same, from the truncated file
    python deploy/bench.py --mode equiv --ckpt <full ckpt> --layers 9 [--truncated <truncated ckpt>] --dtype float32

--mode equiv runs the gates in one process, with the prefix embedding (SigLIP + language) recorded on one side and
REPLAYED into the other so that only the transformer stacks are compared:
  gate A  full-depth build: the HF expert path vs the structural expert loop of PI0Pytorch.denoise_step (bit-identical)
  gate B  full-depth build under the early-fusion mask (N layers) vs prefix_num_layers = N (cache layers 0..N-1, actions)
  gate C  the truncated checkpoint directory vs the in-memory truncation of gate B (bit-identical)
The config is --config (pi05_robotwin_cotrain for the RoboTwin arms, pi05_libero for LIBERO).
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch

from openpi.models_pytorch import fusion_mask
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

_ST_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I8": 1, "U8": 1, "BOOL": 1, "F64": 8}
INSTRUCTION = "Use the left arm to open the medium-sized rectangular microwave with textured top."


def log(*a):
    print(*a, flush=True)


def mib(x):
    return x / 2**20


def det_flags():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# ----------------------------------------------------------------------------- build
def build_policy(ckpt: str, prefix_layers: int, dtype: str, config_name: str):
    cfg = _config.get_config(config_name)
    if prefix_layers > 0:
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, prefix_num_layers=int(prefix_layers)))
    t0 = time.time()
    policy = _policy_config.create_trained_policy(cfg, ckpt, pytorch_device="cuda")
    t_load = time.time() - t0
    model = policy._model  # noqa: SLF001
    # eager: the serve path wraps sample_actions in torch.compile; the gates and the main timing rows run eager
    model.sample_actions = PI0Pytorch.sample_actions.__get__(model)
    policy._sample_actions = model.sample_actions  # noqa: SLF001
    if dtype == "float32":
        model.float()
    else:
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")   # the serve precision (mixed)
    model.eval()
    torch.set_float32_matmul_precision("highest" if dtype == "float32" else "high")
    return policy, model, cfg, t_load


def accounting(model, ckpt: str) -> dict:
    """Checkpoint header vs the model's state_dict. Tied parameters (embed_tokens <-> lm_head) are stored once, so a
    model key is covered when a key sharing its storage is in the file."""
    from safetensors import safe_open

    sd = model.state_dict()
    model_keys = set(sd)
    ckpt_t = {}
    with safe_open(str(Path(ckpt) / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            sl = f.get_slice(k)
            shape = tuple(sl.get_shape())
            n = int(np.prod(shape)) if shape else 1
            ckpt_t[k] = (n, n * _ST_BYTES[sl.get_dtype()])
    dropped = sorted(set(ckpt_t) - model_keys)
    ptr: dict[int, list[str]] = {}
    for k, t in sd.items():
        ptr.setdefault(t.data_ptr(), []).append(k)
    missing = sorted(k for k in model_keys - set(ckpt_t) if not any(o in ckpt_t for o in ptr[sd[k].data_ptr()]))
    layers = sorted({int(k.split(".language_model.layers.")[1].split(".")[0]) for k in dropped if ".language_model.layers." in k})
    other = [k for k in dropped if ".language_model.layers." not in k]
    pwe = model.paligemma_with_expert
    # The action expert is a GemmaForCausalLM whose lm_head is never used (the actions come from action_out_proj);
    # its untied head (257152 x 1024) sits in the checkpoint and in memory but does no work, so it is reported on
    # its own and left out of the parameter counts.
    lm_head = getattr(pwe.gemma_expert, "lm_head", None)
    expert_lm_head = lm_head.weight.numel() if lm_head is not None and getattr(lm_head, "weight", None) is not None else 0
    params = {
        "paligemma_text": sum(p.numel() for p in pwe.paligemma.language_model.parameters()),
        "siglip+proj": sum(p.numel() for n, p in pwe.paligemma.named_parameters() if "language_model" not in n),
        "expert": sum(p.numel() for p in pwe.gemma_expert.model.parameters()),
        "expert_lm_head_unused": expert_lm_head,
        "total": sum(p.numel() for p in model.parameters()) - expert_lm_head,
    }
    return {
        "depth": {"prefix": len(pwe.paligemma.language_model.layers), "expert": len(pwe.gemma_expert.model.layers)},
        "params": params,
        "ckpt_tensors": len(ckpt_t), "ckpt_bytes_total": sum(b for _, b in ckpt_t.values()),
        "dropped_tensors": len(dropped), "dropped_numel": sum(ckpt_t[k][0] for k in dropped),
        "dropped_bytes_on_disk": sum(ckpt_t[k][1] for k in dropped),
        "dropped_prefix_layers": layers, "dropped_other_keys": other, "missing_keys": missing,
    }


# ----------------------------------------------------------------------------- inputs / hooks
def obs_kind(args) -> str:
    return args.obs or ("libero" if "libero" in args.config else "robotwin")


def obs_size(args) -> tuple[int, int]:
    """(height, width) of the synthetic frames: what each client sends unless overridden."""
    if args.height and args.width:
        return args.height, args.width
    return (224, 224) if obs_kind(args) == "libero" else (480, 640)


def make_obs(seed: int, height: int, width: int, kind: str = "robotwin"):
    rng = np.random.RandomState(seed)
    if kind == "libero":   # examples/libero/main.py: HWC uint8 base and wrist images, 8-dim state
        def cam():
            return rng.randint(0, 256, (height, width, 3), dtype=np.uint8)
        return {"observation/image": cam(), "observation/wrist_image": cam(), "observation/state": np.zeros(8, dtype=np.float32),
                "prompt": INSTRUCTION}

    def cam():   # robotwin/policy_pi05_ws: CHW uint8 cameras, 14-dim state
        return np.transpose(rng.randint(0, 256, (height, width, 3), dtype=np.uint8), (2, 0, 1))
    return {"state": np.zeros(14, dtype=np.float32),
            "images": {"cam_high": cam(), "cam_left_wrist": cam(), "cam_right_wrist": cam()}, "prompt": INSTRUCTION}


class Hooks:
    """Prefill timing + cache capture (paligemma_with_expert.forward) and embed_prefix record / replay."""

    def __init__(self, model):
        self.model = model
        self.pkv = None
        self.prefill_events = []
        self.rec = []
        self.record = True
        self.play = None
        self.lengths = {}
        pwe = model.paligemma_with_expert
        orig_fwd = pwe.forward

        def fwd(*a, **kw):
            ie = kw.get("inputs_embeds")
            is_prefill = ie is not None and ie[1] is None
            if is_prefill:
                e0 = torch.cuda.Event(enable_timing=True); e0.record()
            out = orig_fwd(*a, **kw)
            if is_prefill:
                e1 = torch.cuda.Event(enable_timing=True); e1.record()
                self.prefill_events.append((e0, e1))
                self.pkv = out[1]
            return out
        pwe.forward = fwd

        orig_ep = model.embed_prefix

        def embed_prefix(*a, **kw):
            if self.play is not None:
                out = self.play
            else:
                out = orig_ep(*a, **kw)
                if self.record:
                    self.rec.append(tuple(t.detach().clone() for t in out))
            self.lengths["L_prefix"] = int(out[1].shape[1])
            return out
        model.embed_prefix = embed_prefix

        orig_es = model.embed_suffix

        def embed_suffix(*a, **kw):
            out = orig_es(*a, **kw)
            self.lengths["L_suffix"] = int(out[1].shape[1])
            return out
        model.embed_suffix = embed_suffix
        self._orig = (pwe, orig_fwd, orig_ep, orig_es)

    def restore(self):
        pwe, orig_fwd, orig_ep, orig_es = self._orig
        pwe.forward = orig_fwd
        self.model.embed_prefix = orig_ep
        self.model.embed_suffix = orig_es

    def reset(self):
        self.pkv = None
        self.prefill_events.clear()
        self.rec.clear()

    def prefill_ms(self):
        return sum(a.elapsed_time(b) for a, b in self.prefill_events)


def clone_outputs(obj):
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(clone_outputs(x) for x in obj)
    if isinstance(obj, list):
        return [clone_outputs(x) for x in obj]
    return obj


class StageTimer:
    """CUDA-event timing of PI0Pytorch._sample_condition (SigLIP + language embedding + prefix pass) and
    PI0Pytorch._sample_denoise (the Euler loop)."""

    def __init__(self, model, clone_cond_outputs=False):
        self.events = []
        cond_fn, den_fn = model._sample_condition, model._sample_denoise  # noqa: SLF001

        def timed(name, fn):
            def w(*a, **kw):
                e0 = torch.cuda.Event(enable_timing=True); e0.record()
                out = fn(*a, **kw)
                e1 = torch.cuda.Event(enable_timing=True); e1.record()
                self.events.append((name, e0, e1))
                if name == "cond" and clone_cond_outputs:
                    out = clone_outputs(out)
                return out
            return w
        model._sample_condition = timed("cond", cond_fn)  # noqa: SLF001
        model._sample_denoise = timed("den", den_fn)  # noqa: SLF001

    def reset(self):
        self.events.clear()

    def ms(self, name):
        return sum(e0.elapsed_time(e1) for n, e0, e1 in self.events if n == name)


def cache_kv(pkv, i):
    return pkv[i][0], pkv[i][1]


def cache_stats(pkv):
    n = len(pkv)
    tot = 0
    lens = []
    for i in range(n):
        k, v = cache_kv(pkv, i)
        tot += k.numel() * k.element_size() + v.numel() * v.element_size()
        lens.append(int(k.shape[-2]))
    k0, _ = cache_kv(pkv, 0)
    return {"layers": n, "tokens_per_layer": lens[0], "tokens_all_same": len(set(lens)) <= 1, "bytes": tot,
            "shape_per_layer_k": list(k0.shape), "dtype": str(k0.dtype)}


def cache_tensors(pkv, n):
    return [(cache_kv(pkv, i)[0].detach().float().cpu(), cache_kv(pkv, i)[1].detach().float().cpu()) for i in range(n)]


def infer(policy, obs, noise):
    with torch.no_grad():
        out = policy.infer(obs, noise=noise)
    torch.cuda.synchronize()
    return torch.as_tensor(np.asarray(out["actions"], dtype=np.float32))


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max())


def cmp_cache(ca, cb, n):
    worst, exact = 0.0, True
    for i in range(n):
        worst = max(worst, maxdiff(ca[i][0], cb[i][0]), maxdiff(ca[i][1], cb[i][1]))
        exact = exact and torch.equal(ca[i][0], cb[i][0]) and torch.equal(ca[i][1], cb[i][1])
    return worst, exact


# ----------------------------------------------------------------------------- bench
def run_bench(args):
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    fusion_mask.set_spec(fusion_mask.FusionSpec(mode="early", fusion_layers=args.reference_cutoff) if args.reference_cutoff
                         else fusion_mask.FusionSpec())
    policy, model, cfg, t_load = build_policy(args.ckpt, args.prefix_layers, args.dtype, args.config)
    if args.matmul_precision:
        torch.set_float32_matmul_precision(args.matmul_precision)
    if args.force_loop:
        model._force_expert_layer_loop = True  # noqa: SLF001
    acc = accounting(model, args.ckpt)
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated() - base_alloc
    log(f"[build] depth prefix/expert = {acc['depth']}  load {t_load:.1f}s  {fusion_mask.get_spec().describe()}")
    log(f"[acct ] params text={acc['params']['paligemma_text']/1e6:.1f}M siglip+proj={acc['params']['siglip+proj']/1e6:.1f}M "
        f"expert={acc['params']['expert']/1e6:.1f}M total={acc['params']['total']/1e6:.1f}M "
        f"(+{acc['params']['expert_lm_head_unused']/1e6:.0f}M unused expert lm_head in the file, not counted)")
    log(f"[acct ] ckpt tensors={acc['ckpt_tensors']} ({mib(acc['ckpt_bytes_total']):.0f} MiB); not loaded: {acc['dropped_tensors']} tensors, "
        f"{acc['dropped_numel']/1e6:.1f}M params, {mib(acc['dropped_bytes_on_disk']):.0f} MiB; prefix layers={acc['dropped_prefix_layers']} "
        f"other={acc['dropped_other_keys'][:3]} missing={acc['missing_keys'][:3]}")
    log(f"[mem  ] resident after load ({args.dtype}): {mib(resident):.0f} MiB")

    hooks = Hooks(model)
    obs = make_obs(args.seed, *obs_size(args), obs_kind(args))
    noise = np.random.RandomState(args.seed).randn(cfg.model.action_horizon, cfg.model.action_dim).astype(np.float32)
    actions = infer(policy, obs, noise)
    log(f"[len  ] {hooks.lengths}  (prefix = 3 x 256 image tokens + prompt / state tokens, suffix = {cfg.model.action_horizon})")
    cs = cache_stats(hooks.pkv)
    log(f"[cache] layers={cs['layers']} tokens/layer={cs['tokens_per_layer']} K shape={cs['shape_per_layer_k']} dtype={cs['dtype']} bytes={mib(cs['bytes']):.1f} MiB")
    log(f"[act  ] shape={tuple(actions.shape)} mean={actions.mean():.5f} std={actions.std():.5f}")

    equiv = {}
    if args.save_actions:
        torch.save({"actions": actions, "cache": cache_tensors(hooks.pkv, cs["layers"]), "meta": vars(args)}, args.save_actions)
        log(f"[save ] -> {args.save_actions}")
    if args.compare_actions:
        ref = torch.load(args.compare_actions)
        d = maxdiff(actions, ref["actions"])
        n = min(len(ref["cache"]), cs["layers"])
        cw, cex = cmp_cache(cache_tensors(hooks.pkv, n), ref["cache"], n)
        equiv = {"actions_max_abs": d, "cache_layers": n, "cache_max_abs": cw, "cache_exact": cex}
        log(f"[equiv] vs {args.compare_actions}: actions max|d|={d:.3e}  cache[0:{n}] max|d|={cw:.3e} exact={cex}")

    import torch._dynamo.utils as _dyn  # noqa: PLC0415
    stage = None
    comp = {"mode": args.compile, "compile_mode": None if args.compile == "none" else args.compile_mode}
    if args.compile == "none":
        stage = StageTimer(model)
    else:
        ref_actions = infer(policy, obs, noise)
        hooks.restore()
        _dyn.counters.clear()
        if args.compile == "whole":
            model.sample_actions = torch.compile(PI0Pytorch.sample_actions.__get__(model), mode=args.compile_mode)
            policy._sample_actions = model.sample_actions  # noqa: SLF001
        else:
            model._sample_condition = torch.compile(PI0Pytorch._sample_condition.__get__(model), mode=args.compile_mode)  # noqa: SLF001
            model._sample_denoise = torch.compile(PI0Pytorch._sample_denoise.__get__(model), mode=args.compile_mode)  # noqa: SLF001
            stage = StageTimer(model, clone_cond_outputs=True)
        t0 = time.time()
        comp_actions = infer(policy, obs, noise)
        comp["first_call_s"] = time.time() - t0
        comp["actions_vs_eager_max_abs"] = maxdiff(comp_actions, ref_actions)
        comp["graph_breaks"] = int(sum(_dyn.counters["graph_break"].values()))
        comp["unique_graphs"] = int(_dyn.counters["stats"]["unique_graphs"])
        log(f"[compile] {args.compile}: first call {comp['first_call_s']:.0f}s | graphs {comp['unique_graphs']} | "
            f"graph breaks {comp['graph_breaks']} | actions vs eager max|d|={comp['actions_vs_eager_max_abs']:.3e}")
    mode_str = "eager" if args.compile == "none" else f"compiled {args.compile} {args.compile_mode}"
    hooks.record = False
    with torch.no_grad():
        for _ in range(args.warmup):
            hooks.reset(); stage and stage.reset(); policy.infer(obs, noise=noise)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        graphs_before = int(_dyn.counters["stats"]["unique_graphs"])
        totals, prefills, conds, dens = [], [], [], []
        for _ in range(args.iters):
            hooks.reset(); stage and stage.reset()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); e0.record()
            policy.infer(obs, noise=noise)
            e1.record(); torch.cuda.synchronize()
            totals.append(e0.elapsed_time(e1)); prefills.append(hooks.prefill_ms())
            if stage is not None:
                conds.append(stage.ms("cond")); dens.append(stage.ms("den"))
        peak = torch.cuda.max_memory_allocated() - base_alloc
        comp["recompiles_during_timing"] = int(_dyn.counters["stats"]["unique_graphs"]) - graphs_before

    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
    lat = {"total_ms": {"p50": q(totals, .5), "p90": q(totals, .9), "mean": statistics.mean(totals), "std": statistics.pstdev(totals)},
           "iters": args.iters, "warmup": args.warmup}
    if args.compile == "none":
        lat["backbone_prefill_ms"] = {"p50": q(prefills, .5), "p90": q(prefills, .9)}
    if conds:
        lat["cond_ms"] = {"p50": q(conds, .5), "p90": q(conds, .9), "mean": statistics.mean(conds)}
        lat["denoise_stage_ms"] = {"p50": q(dens, .5), "p90": q(dens, .9), "mean": statistics.mean(dens)}
    cond_s = f"cond {lat['cond_ms']['p50']:.1f} + denoise {lat['denoise_stage_ms']['p50']:.1f}" if conds else "stages n/a"
    bb_s = f" | prefix pass {lat['backbone_prefill_ms']['p50']:.1f}" if "backbone_prefill_ms" in lat else ""
    log(f"[lat  ] total p50={lat['total_ms']['p50']:.1f} p90={lat['total_ms']['p90']:.1f} (std {lat['total_ms']['std']:.1f}) ms | "
        f"{cond_s}{bb_s} | steps=10 ({mode_str}, matmul {torch.get_float32_matmul_precision()}) | recompiles {comp['recompiles_during_timing']}")
    log(f"[mem  ] peak allocated during inference: {mib(peak):.0f} MiB")
    a = acc["params"]
    row = "| " + " | ".join([args.tag or f"N={acc['depth']['prefix']}", args.dtype, args.compile,
                             f"{a['paligemma_text']/1e6:.0f}/{a['siglip+proj']/1e6:.0f}/{a['expert']/1e6:.0f}/{a['total']/1e6:.0f}M",
                             f"{mib(resident):.0f}", f"{mib(peak):.0f}", f"{cs['layers']}x{cs['tokens_per_layer']} = {mib(cs['bytes']):.1f}",
                             f"{lat['cond_ms']['p50']:.1f}" if conds else "-", f"{lat['denoise_stage_ms']['p50']:.1f}" if conds else "-",
                             f"{lat['total_ms']['p50']:.1f} / {lat['total_ms']['p90']:.1f}"]) + " |"
    log(row)
    if args.out:
        Path(args.out).write_text(json.dumps({"tag": args.tag, "args": vars(args), "gpu": torch.cuda.get_device_name(0),
                                              "torch": torch.__version__, "matmul_precision": torch.get_float32_matmul_precision(),
                                              "lengths": hooks.lengths, "accounting": {k: v for k, v in acc.items() if k != "dropped_other_keys"},
                                              "memory": {"resident": resident, "peak": peak}, "cache": cs, "latency": lat, "compile": comp,
                                              "equivalence": equiv, "row": row}, indent=1))
        log(f"[out  ] {args.out}")


# ----------------------------------------------------------------------------- equivalence gates
def _cuda_free():
    gc.collect()
    torch.cuda.empty_cache()


def run_equiv(args):
    """Each side lives in its own function so the model is released on return (two fp32 pi0.5 models do not fit
    together on a 48 GB card)."""
    det_flags()
    N = args.layers
    report = {"dtype": args.dtype, "layers": N}
    if args.truncated:
        marker = Path(args.truncated) / "structural_prune.json"
        n_file = int(json.loads(marker.read_text()).get("prefix_num_layers", 0)) if marker.exists() else 0
        if n_file != N:
            sys.exit(f"--truncated {args.truncated} was written with prefix_num_layers={n_file}, but --layers is {N}")
    obs = make_obs(args.seed, *obs_size(args), obs_kind(args))
    cpu = lambda ts: tuple(t.detach().cpu() for t in ts)  # noqa: E731

    def side_gate_a(ck):
        fusion_mask.set_spec(fusion_mask.FusionSpec())
        policy, model, cfg, _ = build_policy(ck, 0, args.dtype, args.config)
        noise = np.random.RandomState(args.seed).randn(cfg.model.action_horizon, cfg.model.action_dim).astype(np.float32)
        h = Hooks(model)
        a1 = infer(policy, obs, noise); c1 = cache_tensors(h.pkv, len(h.pkv)); e1 = h.rec[0]
        h.reset(); a2 = infer(policy, obs, noise); c2 = cache_tensors(h.pkv, len(h.pkv)); e2 = h.rec[0]
        emb_d = max(maxdiff(x, y) for x, y in zip(e1, e2)); cw, cex = cmp_cache(c1, c2, len(c1))
        log(f"[repeat] same build twice: embed_prefix d={emb_d:.2e} cache d={cw:.2e} exact={cex} actions d={maxdiff(a1, a2):.2e}  lengths={h.lengths}")
        h.play = e1; h.reset(); model._force_expert_layer_loop = True  # noqa: SLF001
        a3 = infer(policy, obs, noise); c3 = cache_tensors(h.pkv, len(h.pkv))
        cw2, cex2 = cmp_cache(c1, c3, len(c1)); ad = maxdiff(a1, a3); aok = ad <= args.atol
        log(f"[gate A] structural expert loop vs HF expert path (same prefill): cache d={cw2:.2e} exact={cex2} | "
            f"actions max|d|={ad:.3e} exact={torch.equal(a1, a3)} -> {'OK' if aok else 'FAIL'}")
        return {"repeat": {"embed": emb_d, "cache": cw, "cache_exact": cex, "actions": maxdiff(a1, a2)},
                "gateA": {"cache_exact": cex2, "actions_maxdiff": ad, "actions_exact": bool(torch.equal(a1, a3)), "ok": bool(aok)}}, noise

    def side_ref(ck, noise):
        fusion_mask.set_spec(fusion_mask.FusionSpec(mode="early", fusion_layers=N))
        A, mA, _, _ = build_policy(ck, 0, args.dtype, args.config)
        hA = Hooks(mA)
        a_ref = infer(A, obs, noise); c_ref = cache_tensors(hA.pkv, len(hA.pkv)); e_ref = cpu(hA.rec[0]); csA = cache_stats(hA.pkv)
        log(f"[ref   ] masked full-depth ({fusion_mask.get_spec().describe()[:60]}...): cache layers={csA['layers']} bytes={mib(csA['bytes']):.1f} MiB")
        return a_ref, c_ref, e_ref, csA

    def side_struct(ck, noise, a_ref, c_ref, e_ref, csA, prefix_layers, label):
        fusion_mask.set_spec(fusion_mask.FusionSpec())
        S, mS, _, _ = build_policy(ck, prefix_layers, args.dtype, args.config)
        accS = accounting(mS, ck)
        hS = Hooks(mS)
        b_own = infer(S, obs, noise); e_own = cpu(hS.rec[0])
        emb_d = max(maxdiff(x, y) for x, y in zip(e_own, e_ref))
        hS.play = tuple(t.cuda() for t in e_ref); hS.reset()
        a_st = infer(S, obs, noise); c_st = cache_tensors(hS.pkv, len(hS.pkv)); hS.play = None
        csS = cache_stats(hS.pkv)
        cw, cex = cmp_cache(c_ref, c_st, N); ad = maxdiff(a_ref, a_st); aok = ad <= args.atol
        log(f"[emb   ] {label}: own embed_prefix vs the reference's: d={emb_d:.2e}")
        log(f"[{label}] prefix_num_layers={N} vs mask(N={N}), replayed prefix: cache[0:{N}] d={cw:.2e} exact={cex} | "
            f"actions max|d|={ad:.3e} <= {args.atol} -> {'OK' if aok else 'FAIL'} | (own embedder: {maxdiff(a_ref, b_own):.3e}) | "
            f"cache layers {csA['layers']}->{csS['layers']} bytes {mib(csA['bytes']):.1f}->{mib(csS['bytes']):.1f} MiB")
        log(f"[{label}] depth={accS['depth']} dropped prefix layers={accS['dropped_prefix_layers']} tensors={accS['dropped_tensors']} "
            f"params={accS['dropped_numel']/1e6:.1f}M other_dropped={accS['dropped_other_keys']} missing={accS['missing_keys']}")
        depth_ok = csS["layers"] == N and accS["depth"]["prefix"] == N and not accS["dropped_other_keys"] and not accS["missing_keys"]
        return ({"cache_exact": cex, "cache_maxdiff": cw, "actions_maxdiff": ad, "depth": accS["depth"],
                 "dropped_prefix_layers": accS["dropped_prefix_layers"], "dropped_tensors": accS["dropped_tensors"],
                 "missing_keys": accS["missing_keys"], "cache_layers": [csA["layers"], csS["layers"]], "cache_bytes": [csA["bytes"], csS["bytes"]],
                 "ok": bool(aok and depth_ok)}, a_st)

    r, noise = side_gate_a(args.ckpt); report.update(r); _cuda_free()
    ok_all = report["gateA"]["ok"]
    a_ref, c_ref, e_ref, csA = side_ref(args.ckpt, noise); _cuda_free()
    rB, a_mem = side_struct(args.ckpt, noise, a_ref, c_ref, e_ref, csA, N, "gate B"); report["gateB"] = rB; _cuda_free()
    ok_all = ok_all and rB["ok"]
    if args.truncated:
        rC, a_file = side_struct(args.truncated, noise, a_ref, c_ref, e_ref, csA, 0, "gate C"); _cuda_free()
        exact = bool(torch.equal(a_mem, a_file))
        rC["actions_vs_in_memory_maxdiff"] = maxdiff(a_mem, a_file)
        rC["actions_vs_in_memory_exact"] = exact
        rC["ok"] = bool(rC["ok"] and exact and rC["dropped_tensors"] == 0)
        log(f"[gate C] truncated checkpoint vs in-memory truncation: actions max|d|={maxdiff(a_mem, a_file):.3e} exact={exact}; "
            f"tensors not loaded from the truncated file: {rC['dropped_tensors']} -> {'OK' if rC['ok'] else 'FAIL'}")
        report["gateC"] = rC
        ok_all = ok_all and rC["ok"]
    report["ALL_OK"] = bool(ok_all)
    log(f"[done  ] ALL_OK={bool(ok_all)}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    sys.exit(0 if ok_all else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["bench", "equiv"], default="bench")
    ap.add_argument("--ckpt", required=True, help="PyTorch checkpoint directory (full, or truncated by deploy/truncate_checkpoint.py)")
    ap.add_argument("--config", default="pi05_robotwin_cotrain", help="training config name (pi05_robotwin_cotrain | pi05_libero)")
    ap.add_argument("--prefix-layers", type=int, default=0, help="bench: build a full checkpoint with this PaliGemma text depth")
    ap.add_argument("--layers", type=int, default=9, help="equiv: N of early-layer fusion (9 = early-half)")
    ap.add_argument("--truncated", default="", help="equiv: directory written by deploy/truncate_checkpoint.py --layers N (gate C)")
    ap.add_argument("--reference-cutoff", type=int, default=0, help="bench: serve a full-depth build under the early-fusion mask with N layers")
    ap.add_argument("--force-loop", action="store_true", help="bench: route a full-depth build through the structural expert loop")
    ap.add_argument("--compile", default="none", choices=["none", "whole", "stages"],
                    help="whole = torch.compile(sample_actions) as the serve path does; stages = the two stages compiled separately")
    ap.add_argument("--compile-mode", default="max-autotune")
    ap.add_argument("--matmul-precision", default="", choices=["", "highest", "high"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--obs", default="", choices=["", "robotwin", "libero"], help="observation layout (default: from --config)")
    ap.add_argument("--height", type=int, default=0, help="frame height (default: 480 for robotwin, 224 for libero)")
    ap.add_argument("--width", type=int, default=0, help="frame width (default: 640 for robotwin, 224 for libero)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--atol", type=float, default=1e-4)
    ap.add_argument("--save-actions", default="")
    ap.add_argument("--compare-actions", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.mode == "equiv":
        run_equiv(args)
    else:
        run_bench(args)


if __name__ == "__main__":
    main()
