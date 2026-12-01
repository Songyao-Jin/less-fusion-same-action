#!/usr/bin/env python
"""Deployment bench for InternVLA-A1 under early-layer fusion: accounting, memory, latency and action dumps.

Simulator-free (no SAPIEN). Builds the policy at a chosen Und/Gen depth (QwenA1Config.backbone_num_layers, read from
the checkpoint's config.json or set with --backbone-layers on a full checkpoint), feeds a synthetic batch shaped like
evaluation/RoboTwin/inference_full_eval.py (3 cameras x 2 frames, resize 224, one instruction, the checkpoint's state
dimension) and reports

  * accounting  -- checkpoint tensors not loaded by this build (dropped Und/Gen layers), parameters per expert
  * memory      -- resident weights after .cuda(), peak allocated over one inference, KV-cache bytes after the prefill
  * latency     -- CUDA-event p50 / p90 of predict_action_chunk, split into the conditioning stage (vision tower +
                   Und prefill + Cosmos + Gen prefill) and the denoising stage
  * equivalence -- --save-actions dumps the actions (+ the cache of the first layers) under a fixed noise;
                   --compare-actions reports max |delta| against such a dump

Reference under the fusion mask: --reference-cutoff N installs the evaluation mask (fusion_mask.install_eval_mask,
early fusion with N layers) on a full-depth build. --force-loop sends a full-depth build through the structural Act
loop of QwenA1.denoise_step so the loop can be checked against act_expert.forward. deploy/check_equivalence.py runs
these comparisons in one process; this script is the timing / memory tool:

    python deploy/bench.py --ckpt <full ckpt> --dtype bfloat16                        # dense
    python deploy/bench.py --ckpt <full ckpt> --dtype bfloat16 --backbone-layers 14   # early-half, deployed
    python deploy/bench.py --ckpt <truncated ckpt> --dtype bfloat16                   # same, from the truncated file
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evaluation" / "common"))
import a1_eval_utils as U  # noqa: E402

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.utils import load_json  # noqa: E402
from lerobot.policies.InternVLA_A1_3B import fusion_mask as FM  # noqa: E402
from lerobot.policies.InternVLA_A1_3B.modeling_internvla_a1 import QwenA1Config, QwenA1Policy, cache_layer_kv  # noqa: E402
from lerobot.utils.constants import OBS_IMAGES  # noqa: E402

_ST_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I8": 1, "U8": 1, "BOOL": 1, "F64": 8}
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
INSTRUCTION = "Use the left arm to open the medium-sized rectangular microwave with textured top."


def log(*a):
    print(*a, flush=True)


def mib(x):
    return x / 2**20


# --------------------------------------------------------------------------- build
def build_policy(ckpt_dir: Path, backbone_layers: int, dtype: torch.dtype):
    """Construct + load on the CPU (so GPU residency is measurable); the caller moves the policy."""
    config = PreTrainedConfig.from_pretrained(ckpt_dir)
    assert isinstance(config, QwenA1Config), type(config)
    config.device = "cpu"
    in_file = int(getattr(config, "backbone_num_layers", 0) or 0)
    if backbone_layers > 0:
        if in_file and in_file != backbone_layers:
            sys.exit(f"{ckpt_dir} is a truncated checkpoint with backbone_num_layers={in_file}; --backbone-layers {backbone_layers} conflicts")
        config.backbone_num_layers = int(backbone_layers)
    t0 = time.time()
    policy = QwenA1Policy.from_pretrained(config=config, pretrained_name_or_path=ckpt_dir)
    t_load = time.time() - t0
    policy.eval()
    return policy, config, t_load


def expert_of(key: str) -> str:
    for e in ("und_expert", "gen_expert", "act_expert"):
        if f".{e}." in key or key.startswith(e + "."):
            return e
    return "other"


def accounting(policy, ckpt_dir: Path) -> dict:
    """Checkpoint header vs the model's state_dict (nothing is loaded here). Tied parameters are stored once, so a
    model key is covered when a key sharing its storage is in the file."""
    from safetensors import safe_open

    state = policy.state_dict()
    model_keys = set(state)
    ckpt = {}
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            sl = f.get_slice(k)
            shape = tuple(sl.get_shape())
            n = int(np.prod(shape)) if shape else 1
            ckpt[k] = (n, n * _ST_BYTES[sl.get_dtype()])
    ckpt_keys = set(ckpt)
    dropped = sorted(ckpt_keys - model_keys)
    by_storage: dict[int, list[str]] = {}
    for k, t in state.items():
        by_storage.setdefault(t.data_ptr(), []).append(k)
    missing = sorted(k for k in model_keys - ckpt_keys if not any(a in ckpt_keys for a in by_storage[state[k].data_ptr()]))

    per_expert_layers: dict[str, set] = {}
    dropped_numel = dropped_bytes = 0
    for k in dropped:
        n, b = ckpt[k]
        dropped_numel += n
        dropped_bytes += b
        m = _LAYER_RE.search(k)
        per_expert_layers.setdefault(expert_of(k), set()).add(int(m.group(1)) if m else -1)

    qe = policy.model.qwen3_vl_with_expert
    params = {
        "und": sum(p.numel() for p in qe.und_expert.parameters()),
        "gen": sum(p.numel() for p in qe.gen_expert.parameters()),
        "act": sum(p.numel() for p in qe.act_expert.parameters()),
        "total": sum(p.numel() for p in policy.parameters()),
    }
    return {
        "depth": {"und": len(qe.und_expert.language_model.layers), "gen": len(qe.gen_expert.layers), "act": len(qe.act_expert.layers)},
        "params": params,
        "param_bytes_at_model_dtype": sum(p.numel() * p.element_size() for p in policy.parameters()),
        "ckpt_tensors": len(ckpt_keys),
        "ckpt_bytes_total": sum(b for _, b in ckpt.values()),
        "dropped_tensors": len(dropped),
        "dropped_numel": dropped_numel,
        "dropped_bytes_on_disk": dropped_bytes,
        "dropped_layers_by_expert": {e: sorted(v) for e, v in per_expert_layers.items()},
        "dropped_keys": dropped,
        "missing_keys": missing,
    }


# --------------------------------------------------------------------------- inputs
def make_batch(ckpt_dir: Path, config, dtype: torch.dtype, instruction: str, seed: int, height: int, width: int,
               stats_key: str = "aloha", resize: int = 224):
    """Mirror of the RoboTwin harness' per-step input construction, with synthetic frames."""
    stats = load_json(ckpt_dir / "stats.json")[stats_key]
    input_transforms, _, _ = U.build_transforms_from_stats(stats, resize, num_cams=3)
    state_dim = len(stats["observation.state"]["mean"])

    g = torch.Generator().manual_seed(seed)

    def frames():
        f = [torch.randint(0, 256, (height, width, 3), generator=g, dtype=torch.uint8) for _ in range(2)]
        return torch.stack([x.cuda().to(dtype) / 255.0 for x in f], dim=0)

    sample = {
        f"{OBS_IMAGES}.image0": frames(),
        f"{OBS_IMAGES}.image1": frames(),
        f"{OBS_IMAGES}.image2": frames(),
        "observation.state": torch.zeros(state_dim, dtype=torch.float32).cuda(),
        "task": instruction,
    }
    for key in list(sample):
        if OBS_IMAGES in key and "mask" not in key:
            sample[key] = sample[key].permute(0, 3, 1, 2)
    sample = input_transforms(sample)

    inputs = {}
    for key in sample:
        if key == "task":
            inputs[key] = [sample[key]]
        elif sample[key].dtype == torch.int64:
            inputs[key] = sample[key][None].cuda()
        else:
            inputs[key] = sample[key][None].cuda().to(dtype=dtype)
    for i in range(3):
        inputs[f"{OBS_IMAGES}.image{i}_mask"] = torch.tensor([True]).cuda()
    return inputs, state_dim


# --------------------------------------------------------------------------- hooks
class Probe:
    """Fixed noise + prefill timing + cache capture through instance-attribute wrappers."""

    def __init__(self, policy, noise: torch.Tensor):
        self.policy = policy
        self.noise = noise
        self.prefill_events: list[tuple] = []
        self.pkv = None
        model = policy.model
        qe = model.qwen3_vl_with_expert

        orig_sa = model.sample_actions

        def sample_actions(*a, **kw):
            kw.setdefault("noise", self.noise.clone())
            return orig_sa(*a, **kw)
        model.sample_actions = sample_actions

        orig_fwd = qe.forward

        def forward(*a, **kw):
            ie = kw.get("inputs_embeds")
            is_prefill = ie is not None and ie[2] is None
            if is_prefill:
                e0 = torch.cuda.Event(enable_timing=True); e0.record()
            out = orig_fwd(*a, **kw)
            if is_prefill:
                e1 = torch.cuda.Event(enable_timing=True); e1.record()
                self.prefill_events.append((e0, e1))
                if ie[1] is not None:   # the Gen prefill returns the completed Und+Gen cache
                    self.pkv = out[1]
            return out
        qe.forward = forward
        self._orig = (model, orig_sa, qe, orig_fwd)

    def restore(self):
        model, orig_sa, qe, orig_fwd = self._orig
        model.sample_actions = orig_sa
        qe.forward = orig_fwd

    def reset(self):
        self.prefill_events.clear()
        self.pkv = None

    def prefill_ms(self) -> float:
        return sum(e0.elapsed_time(e1) for e0, e1 in self.prefill_events)


def clone_outputs(obj):
    """Clone every tensor in a stage output (tensors, tuples / lists, HF Cache objects)."""
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(clone_outputs(x) for x in obj)
    if isinstance(obj, list):
        return [clone_outputs(x) for x in obj]
    layers = getattr(obj, "layers", None)
    if layers is not None:   # transformers >= 4.56 Cache: .layers[i].keys / .values
        for layer in layers:
            for name in ("keys", "values"):
                t = getattr(layer, name, None)
                if isinstance(t, torch.Tensor):
                    setattr(layer, name, t.clone())
        return obj
    if getattr(obj, "key_cache", None) is not None:   # older DynamicCache
        obj.key_cache = [t.clone() for t in obj.key_cache]
        obj.value_cache = [t.clone() for t in obj.value_cache]
        return obj
    return obj


class StageTimer:
    """CUDA-event timing of QwenA1._sample_condition (vision tower + Und prefill + Cosmos + Gen prefill) and
    QwenA1._sample_denoise (the Euler loop over the Act expert)."""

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
                    out = clone_outputs(out)   # separately compiled stages may reuse CUDA-graph memory
                return out
            return w
        model._sample_condition = timed("cond", cond_fn)  # noqa: SLF001
        model._sample_denoise = timed("den", den_fn)  # noqa: SLF001

    def reset(self):
        self.events.clear()

    def ms(self, name) -> float:
        return sum(e0.elapsed_time(e1) for n, e0, e1 in self.events if n == name)


def cache_stats(pkv) -> dict:
    layers = getattr(pkv, "layers", None)
    kv = [(l.keys, l.values) for l in layers] if layers is not None else list(zip(pkv.key_cache, pkv.value_cache))
    tot = 0
    lens = []
    for k, v in kv:
        tot += k.numel() * k.element_size() + v.numel() * v.element_size()
        lens.append(int(k.shape[-2]))
    return {"layers": len(kv), "tokens_per_layer": lens[0] if lens else 0, "tokens_all_same": len(set(lens)) <= 1,
            "bytes": tot, "shape_per_layer_k": list(kv[0][0].shape) if kv else None, "dtype": str(kv[0][0].dtype) if kv else None}


def cache_tensors(pkv, n: int):
    out = []
    for i in range(n):
        k, v = cache_layer_kv(pkv, i)
        out.append((k.detach().float().cpu(), v.detach().float().cpu()))
    return out


def observed_lengths(lengths: FM.SequenceLengths) -> dict:
    return {k: int(v) for k, v in lengths.as_dict().items()}


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint directory (full, or truncated by deploy/truncate_checkpoint.py)")
    ap.add_argument("--backbone-layers", type=int, default=0, help="build a full checkpoint with this Und/Gen depth (0 = as in config.json)")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    ap.add_argument("--reference-cutoff", type=int, default=0,
                    help="install the evaluation mask of early fusion with N layers on a full-depth build (the reference)")
    ap.add_argument("--force-loop", action="store_true", help="route a full-depth build through the structural Act loop")
    ap.add_argument("--expect-lengths", default="", help="L_und,L_gen,L_act the synthetic batch must produce (gate), e.g. 246,96,51")
    ap.add_argument("--instruction", default=INSTRUCTION)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--stats-key", default="aloha", help="stats.json block used by the harness (aloha = RoboTwin)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--save-actions", default="")
    ap.add_argument("--compare-actions", default="")
    ap.add_argument("--atol", type=float, default=1e-3)
    ap.add_argument("--cache-atol", type=float, default=1e-6)
    ap.add_argument("--out", default="", help="write the full report as JSON")
    ap.add_argument("--tag", default="")
    ap.add_argument("--compile", default="none", choices=["none", "whole", "stages"],
                    help="whole = torch.compile(sample_actions) as QwenA1Config.compile_model does; stages = the two stages compiled separately")
    ap.add_argument("--compile-mode", default="max-autotune")
    ap.add_argument("--matmul-precision", default="", choices=["", "highest", "high"])
    args = ap.parse_args()

    ckpt_dir = U.resolve_ckpt_dir(args.ckpt)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    if args.reference_cutoff and args.backbone_layers:
        sys.exit("--reference-cutoff is a full-depth (masked) reference; do not combine it with --backbone-layers")

    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    policy, config, t_load = build_policy(ckpt_dir, args.backbone_layers, dtype)
    acc = accounting(policy, ckpt_dir)
    log(f"[build] depth und/gen/act = {acc['depth']}  load {t_load:.1f}s")
    log(f"[acct ] params und={acc['params']['und']/1e6:.1f}M gen={acc['params']['gen']/1e6:.1f}M "
        f"act={acc['params']['act']/1e6:.1f}M total={acc['params']['total']/1e6:.1f}M")
    log(f"[acct ] ckpt tensors={acc['ckpt_tensors']} ({mib(acc['ckpt_bytes_total']):.0f} MiB); not loaded: {acc['dropped_tensors']} tensors, "
        f"{acc['dropped_numel']/1e6:.1f}M params, {mib(acc['dropped_bytes_on_disk']):.0f} MiB on disk; layers={acc['dropped_layers_by_expert']}")
    if acc["missing_keys"]:
        log(f"[acct ] WARNING missing_keys ({len(acc['missing_keys'])}): {acc['missing_keys'][:8]}")

    torch.cuda.synchronize()
    base_alloc = torch.cuda.memory_allocated()
    policy = policy.cuda().to(dtype).eval()
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated() - base_alloc
    log(f"[mem  ] resident after .cuda().to({args.dtype}): {mib(resident):.0f} MiB")
    if args.matmul_precision:
        torch.set_float32_matmul_precision(args.matmul_precision)
    if args.force_loop:
        policy.model._force_act_layer_loop = True  # noqa: SLF001
        log("[mode ] forced structural Act loop on a full-depth build")

    if args.reference_cutoff:
        install = FM.install_eval_mask(policy, FM.FusionSpec("early", args.reference_cutoff), log=log)
        lengths = install.lengths
    else:
        install = FM.install_eval_mask(policy, FM.FusionSpec(), log=log)   # dense flag: reports a truncated build, installs nothing
        lengths = install.lengths if install.structural_layers is not None else FM.SequenceLengths()
        if install.structural_layers is None:
            FM.capture_sequence_lengths(policy.model, lengths)

    inputs, state_dim = make_batch(ckpt_dir, config, dtype, args.instruction, args.seed, args.height, args.width, stats_key=args.stats_key)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    noise = torch.randn((1, config.chunk_size, config.max_action_dim), generator=gen, dtype=torch.float32, device="cuda")
    probe = Probe(policy, noise)

    with torch.no_grad():
        actions, _ = policy.predict_action_chunk(inputs, decode_image=False)
    torch.cuda.synchronize()
    observed = observed_lengths(lengths)
    if args.expect_lengths:
        expected = dict(zip(("L_und", "L_gen", "L_act"), (int(x) for x in args.expect_lengths.split(","))))
        if observed != expected:
            sys.exit(f"[gate ] observed lengths {observed} != expected {expected}: the synthetic input is not representative")
    log(f"[len  ] sequence lengths {observed}")
    cs = cache_stats(probe.pkv)
    log(f"[cache] layers={cs['layers']} tokens/layer={cs['tokens_per_layer']} K shape={cs['shape_per_layer_k']} dtype={cs['dtype']} bytes={mib(cs['bytes']):.1f} MiB")
    actions_f = actions.detach().float().cpu()
    log(f"[act  ] shape={tuple(actions_f.shape)} mean={actions_f.mean():.5f} std={actions_f.std():.5f}")

    n_cache_cmp = min(cs["layers"], args.reference_cutoff or cs["layers"])
    equiv = {}
    if args.save_actions:
        torch.save({"actions": actions_f, "cache": cache_tensors(probe.pkv, n_cache_cmp),
                    "meta": {"backbone_layers": acc["depth"]["und"], "reference_cutoff": args.reference_cutoff,
                             "force_loop": args.force_loop, "dtype": args.dtype, "ckpt": str(ckpt_dir)}}, args.save_actions)
        log(f"[save ] actions + cache[0:{n_cache_cmp}] -> {args.save_actions}")
    if args.compare_actions:
        ref = torch.load(args.compare_actions)
        d = (actions_f - ref["actions"]).abs()
        ok = torch.allclose(actions_f, ref["actions"], atol=args.atol, rtol=0)
        equiv.update(actions_max_abs=float(d.max()), actions_mean_abs=float(d.mean()), actions_allclose=bool(ok), atol=args.atol)
        log(f"[equiv] actions vs {args.compare_actions}: max|d|={d.max():.3e} mean|d|={d.mean():.3e} allclose(atol={args.atol}) = {ok}   (ref meta: {ref['meta']})")
        n = min(len(ref["cache"]), cs["layers"])
        mine = cache_tensors(probe.pkv, n)
        worst = 0.0
        for i in range(n):
            worst = max(worst, (mine[i][0] - ref["cache"][i][0]).abs().max().item(), (mine[i][1] - ref["cache"][i][1]).abs().max().item())
        cok = worst <= args.cache_atol
        equiv.update(cache_layers_compared=n, cache_max_abs=worst, cache_allclose=bool(cok), cache_atol=args.cache_atol)
        log(f"[equiv] cache K/V layers 0..{n-1}: max|d|={worst:.3e} allclose(atol={args.cache_atol}) = {cok}")

    # ---- execution mode: eager (stage timer) or torch.compile'd ----
    import torch._dynamo.utils as _dyn  # noqa: PLC0415
    model = policy.model

    def run_once():
        with torch.no_grad():
            a, _ = policy.predict_action_chunk(inputs, decode_image=False)
        torch.cuda.synchronize()
        return a.detach().float().cpu()

    stage = None
    comp = {"mode": args.compile, "compile_mode": None if args.compile == "none" else args.compile_mode}
    if args.compile == "none":
        stage = StageTimer(model)
    else:
        run_once()
        ref_actions = run_once()   # the Cosmos encoder re-optimises after its first call
        probe.restore()
        _dyn.counters.clear()
        if args.compile == "whole":
            sa = torch.compile(type(model).sample_actions.__get__(model), mode=args.compile_mode)
        else:
            model._sample_condition = torch.compile(type(model)._sample_condition.__get__(model), mode=args.compile_mode)  # noqa: SLF001
            model._sample_denoise = torch.compile(type(model)._sample_denoise.__get__(model), mode=args.compile_mode)  # noqa: SLF001
            stage = StageTimer(model, clone_cond_outputs=True)
            sa = type(model).sample_actions.__get__(model)

        def sample_actions_fixed_noise(*a, **kw):
            kw.setdefault("noise", noise.clone())
            return sa(*a, **kw)
        model.sample_actions = sample_actions_fixed_noise
        t0 = time.time()
        comp_actions = run_once()
        comp["first_call_s"] = time.time() - t0
        comp["actions_vs_eager_max_abs"] = float((comp_actions - ref_actions).abs().max())
        comp["graph_breaks"] = int(sum(_dyn.counters["graph_break"].values()))
        comp["unique_graphs"] = int(_dyn.counters["stats"]["unique_graphs"])
        log(f"[compile] {args.compile}: first call {comp['first_call_s']:.0f}s | graphs {comp['unique_graphs']} | "
            f"graph breaks {comp['graph_breaks']} | actions vs eager max|d|={comp['actions_vs_eager_max_abs']:.3e}")
    mode_str = "eager" if args.compile == "none" else f"compiled {args.compile} {args.compile_mode}"

    with torch.no_grad():
        for _ in range(args.warmup):
            probe.reset(); stage and stage.reset(); policy.predict_action_chunk(inputs, decode_image=False)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        graphs_before = int(_dyn.counters["stats"]["unique_graphs"])
        totals, prefills, conds, dens = [], [], [], []
        for _ in range(args.iters):
            probe.reset(); stage and stage.reset()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); e0.record()
            policy.predict_action_chunk(inputs, decode_image=False)
            e1.record(); torch.cuda.synchronize()
            totals.append(e0.elapsed_time(e1)); prefills.append(probe.prefill_ms())
            if stage is not None:
                conds.append(stage.ms("cond")); dens.append(stage.ms("den"))
        peak = torch.cuda.max_memory_allocated() - base_alloc
        peak_reserved = torch.cuda.max_memory_reserved()
        comp["recompiles_during_timing"] = int(_dyn.counters["stats"]["unique_graphs"]) - graphs_before

    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
    lat = {"iters": args.iters, "warmup": args.warmup,
           "total_ms": {"p50": q(totals, .5), "p90": q(totals, .9), "mean": statistics.mean(totals), "std": statistics.pstdev(totals), "min": min(totals)}}
    if args.compile == "none":
        lat["prefill_ms"] = {"p50": q(prefills, .5), "p90": q(prefills, .9), "mean": statistics.mean(prefills)}
    if conds:
        lat["cond_ms"] = {"p50": q(conds, .5), "p90": q(conds, .9), "mean": statistics.mean(conds)}
        lat["denoise_stage_ms"] = {"p50": q(dens, .5), "p90": q(dens, .9), "mean": statistics.mean(dens)}
    cond_s = f"cond {lat['cond_ms']['p50']:.1f} + denoise {lat['denoise_stage_ms']['p50']:.1f}" if conds else "stages n/a"
    bb_s = f" | Und+Gen prefill {lat['prefill_ms']['p50']:.1f}" if "prefill_ms" in lat else ""
    log(f"[lat  ] total p50={lat['total_ms']['p50']:.1f} p90={lat['total_ms']['p90']:.1f} (std {lat['total_ms']['std']:.1f}) ms | {cond_s}{bb_s} | "
        f"steps={config.num_inference_steps} ({mode_str}, matmul {torch.get_float32_matmul_precision()}) | recompiles {comp['recompiles_during_timing']}")
    log(f"[mem  ] peak allocated during inference: {mib(peak):.0f} MiB (reserved {mib(peak_reserved):.0f} MiB)")

    result = {
        "tag": args.tag, "ckpt": str(ckpt_dir), "depth": acc["depth"], "reference_cutoff": args.reference_cutoff,
        "force_loop": args.force_loop, "dtype": args.dtype, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "num_inference_steps": config.num_inference_steps, "chunk_size": config.chunk_size, "state_dim": state_dim,
        "lengths": observed, "instruction": args.instruction,
        "accounting": {k: v for k, v in acc.items() if k not in ("dropped_keys", "missing_keys")},
        "dropped_keys": acc["dropped_keys"], "missing_keys": acc["missing_keys"],
        "memory": {"resident_weights_bytes": resident, "peak_allocated_bytes": peak, "peak_reserved_bytes": peak_reserved},
        "cache": cs, "latency": lat, "equivalence": equiv, "compile": comp,
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))
        log(f"[out  ] {args.out}")
    a = acc["params"]
    log("| " + " | ".join([
        args.tag or f"N={acc['depth']['und']}", args.dtype, args.compile,
        f"{a['und']/1e6:.0f}/{a['gen']/1e6:.0f}/{a['act']/1e6:.0f}/{a['total']/1e6:.0f}M",
        f"{mib(resident):.0f}", f"{mib(peak):.0f}", f"{cs['layers']}x{cs['tokens_per_layer']} = {mib(cs['bytes']):.1f}",
        f"{lat['cond_ms']['p50']:.1f}" if conds else "-", f"{lat['denoise_stage_ms']['p50']:.1f}" if conds else "-",
        f"{lat['total_ms']['p50']:.1f} / {lat['total_ms']['p90']:.1f}",
    ]) + " |")


if __name__ == "__main__":
    main()
