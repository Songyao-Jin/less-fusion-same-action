"""Sparsified expert connectivity for InternVLA-A1 ("Less Fusion, Same Action").

InternVLA-A1 fuses three experts with one layer-aligned joint attention: at layer L the Act expert's queries read the
Und (Qwen3-VL), Gen and Act keys of layer L, the Gen queries read the Und and Gen keys, and Und queries read only Und
keys. That is five (query expert, key expert) blocks per layer, 140 over the 28 layers, 84 of them cross-expert.

Fusion patterns (the paper's vocabulary; the code keeps the five per-layer "skip" arrays of the original runs):
    dense   nothing removed.
    early   fusion_layers = N: layers >= N remove Act->Und, Act->Gen and Gen->Und, i.e. every cross-expert block;
            layers < N keep the native attention. N = 14 is the paper's early-half fusion (42 of 140 blocks removed).
    random  seed (default 42): 42 of the 84 Act blocks, at most two per layer so every Act row keeps a block, and one
            of the two Gen blocks in every layer: 70 of 140 blocks removed (retention ratio 0.5). Drawn from a private
            random.Random(seed), so every DDP rank and the evaluation build the same mask; a different seed is a
            different mask.

The mask is applied at forward time by `_patched_eager_attention_forward`, which `patch_eager_attention()` installs
in place of transformers' eager Qwen3-VL attention. It honours two optional attributes of a self-attention module:
    _attn_score_modifier(scores, module)             pre-softmax  (training: one joint [B, H, L, L] matrix per layer)
    _attn_weight_modifier(probs, module, values)     post-softmax (evaluation: one forward per expert over the KV cache)
Masking a key block before the softmax and zeroing it after the softmax with renormalisation are the same operation;
training uses the former (no clone of the attention matrix), evaluation the latter. The sequence layout (L_und, L_gen,
L_act) is read from the model's own embedding calls (`SequenceLengths`), so no external metadata is needed.

A checkpoint carries its pattern. The trainer records `fusion` / `fusion_layers` / `random_seed` (QwenA1Config) in the
config.json of every checkpoint; the harnesses read them by default (`--args.fusion auto`, `resolve_eval_spec`). An
explicit flag is optional and must agree with the record (`same_pattern`), otherwise loading is refused. A checkpoint
written before the fields existed has no record and is evaluated as before: dense by default, or under the flags given.

Deployment checkpoints (deploy/truncate_checkpoint.py) keep only the first N Und and Gen layers and carry
`backbone_num_layers = N` plus the record `fusion = early, fusion_layers = N` in their config.json: early-layer fusion
with N layers is then built into the model (QwenA1.denoise_step) and `install_eval_mask` installs nothing. Such a
checkpoint is evaluated without flags; `early` with fusion_layers = N is accepted as the same thing, dense and random
are refused (a pre-record deployment checkpoint still takes the dense flag).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import random
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
from transformers.models.qwen3_vl import modeling_qwen3_vl as _qwen3_module

MODES = ("dense", "early", "random")
EXPERTS = ("und", "gen", "act")


@dataclasses.dataclass(frozen=True)
class FusionSpec:
    mode: str = "dense"
    fusion_layers: int = 14
    seed: int = 42

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"fusion must be one of {MODES}, got {self.mode!r} (a typo would silently evaluate dense)")
        if self.fusion_layers < 0:
            raise ValueError(f"fusion_layers must be >= 0, got {self.fusion_layers}")

    @property
    def active(self) -> bool:
        return self.mode != "dense"

    def describe(self) -> str:
        if self.mode == "early":
            return f"early (layers >= {self.fusion_layers} without cross-expert attention)"
        if self.mode == "random":
            return f"random (seed {self.seed})"
        return "dense (native attention)"


def same_pattern(a: FusionSpec, b: FusionSpec) -> bool:
    """Same mask, not dataclass equality: dense ignores both parameters, early ignores the seed, random the layers."""
    if a.mode != b.mode:
        return False
    if a.mode == "early":
        return a.fusion_layers == b.fusion_layers
    if a.mode == "random":
        return a.seed == b.seed
    return True


# ---------------------------------------------------------------------------------------------------------------------
# Mask construction: five per-layer boolean arrays, True = that key block is removed for that query expert
# ---------------------------------------------------------------------------------------------------------------------

def build_skip_arrays(spec: FusionSpec, num_layers: int) -> dict[str, list[bool]]:
    """skip_und / skip_gen / skip_act: Act queries lose the Und / Gen / Act keys of that layer.
    skip_und_for_gen / skip_gen_for_gen: Gen queries lose the Und / Gen keys of that layer."""
    NL = num_layers
    if spec.mode == "dense":
        z = [False] * NL
        return dict(skip_und=list(z), skip_gen=list(z), skip_act=list(z), skip_und_for_gen=list(z), skip_gen_for_gen=list(z))

    if spec.mode == "early":
        if not (0 <= spec.fusion_layers <= NL):
            raise ValueError(f"fusion_layers={spec.fusion_layers} out of range [0, {NL}]")
        cut = [L >= spec.fusion_layers for L in range(NL)]
        skip = dict(skip_und=list(cut), skip_gen=list(cut), skip_act=[False] * NL,
                    skip_und_for_gen=list(cut), skip_gen_for_gen=[False] * NL)
    else:
        # random: 50% of the 3*NL Act blocks (42 of 84 for NL = 28) with at most two removed per layer, and exactly
        # one of the two Gen blocks per layer. A private RNG keyed on the seed only: never torch / global RNG, which
        # set_seed perturbs per rank.
        n_act_remove = (3 * NL) // 2
        rng = random.Random(spec.seed)
        act_pairs = [(L, r) for L in range(NL) for r in (0, 1, 2)]
        rng.shuffle(act_pairs)
        per_layer = [0] * NL
        chosen: set[tuple[int, int]] = set()
        for L, r in act_pairs:
            if len(chosen) == n_act_remove:
                break
            if per_layer[L] < 2:
                chosen.add((L, r))
                per_layer[L] += 1
        if len(chosen) != n_act_remove:
            raise RuntimeError(f"random sampling removed {len(chosen)} != {n_act_remove} Act blocks")
        skip = dict(skip_und=[(L, 0) in chosen for L in range(NL)],
                    skip_gen=[(L, 1) in chosen for L in range(NL)],
                    skip_act=[(L, 2) in chosen for L in range(NL)],
                    skip_und_for_gen=[False] * NL, skip_gen_for_gen=[False] * NL)
        for L in range(NL):
            if rng.random() < 0.5:
                skip["skip_und_for_gen"][L] = True
            else:
                skip["skip_gen_for_gen"][L] = True

    for L in range(NL):   # every query row keeps at least one key block, so no softmax row is all -inf
        if skip["skip_und"][L] and skip["skip_gen"][L] and skip["skip_act"][L]:
            raise RuntimeError(f"layer {L}: all three Act blocks removed")
        if skip["skip_und_for_gen"][L] and skip["skip_gen_for_gen"][L]:
            raise RuntimeError(f"layer {L}: both Gen blocks removed")
    return skip


def removed_blocks(skip: dict[str, list[bool]]) -> dict[str, int]:
    NL = len(skip["skip_und"])
    act = sum(skip["skip_und"]) + sum(skip["skip_gen"]) + sum(skip["skip_act"])
    gen = sum(skip["skip_und_for_gen"]) + sum(skip["skip_gen_for_gen"])
    cross = sum(skip["skip_und"]) + sum(skip["skip_gen"]) + sum(skip["skip_und_for_gen"])
    return dict(act=act, act_total=3 * NL, gen=gen, gen_total=2 * NL, cross=cross, cross_total=3 * NL,
                total=act + gen, total_blocks=5 * NL)


def describe_skip(spec: FusionSpec, skip: dict[str, list[bool]]) -> str:
    b = removed_blocks(skip)
    return (f"[fusion] {spec.describe()}: removed {b['total']}/{b['total_blocks']} blocks "
            f"(Act queries {b['act']}/{b['act_total']}: und={sum(skip['skip_und'])} gen={sum(skip['skip_gen'])} "
            f"act={sum(skip['skip_act'])}; Gen queries {b['gen']}/{b['gen_total']}: und={sum(skip['skip_und_for_gen'])} "
            f"gen={sum(skip['skip_gen_for_gen'])}; cross-expert {b['cross']}/{b['cross_total']})")


# ---------------------------------------------------------------------------------------------------------------------
# Sequence layout, read from the model's embedding calls
# ---------------------------------------------------------------------------------------------------------------------

class SequenceLengths:
    """Token counts of the three segments, filled in by `capture_sequence_lengths` on every forward."""

    def __init__(self):
        self.L_und: Optional[int] = None
        self.L_gen: Optional[int] = None
        self.L_act: Optional[int] = None

    def as_dict(self) -> dict:
        return {"L_und": self.L_und, "L_gen": self.L_gen, "L_act": self.L_act}

    def ready(self) -> bool:
        return self.L_und is not None and self.L_gen is not None


def capture_sequence_lengths(model, lengths: SequenceLengths) -> None:
    """Wrap QwenA1.embed_prefix / embed_middle / embed_suffix so that the pad-mask lengths they return are recorded.
    The embeddings are computed before the attention layers run, in training and in sample_actions alike."""
    for name, attr in (("embed_prefix", "L_und"), ("embed_middle", "L_gen"), ("embed_suffix", "L_act")):
        original = getattr(model, name)
        if getattr(original, "_records_sequence_length", False):
            continue

        def wrapped(*args, _original=original, _attr=attr, **kwargs):
            result = _original(*args, **kwargs)
            setattr(lengths, _attr, int(result[1].shape[1]))   # result = (embeddings, pad_masks, attention_masks)
            return result

        wrapped = functools.wraps(original)(wrapped)
        wrapped._records_sequence_length = True
        setattr(model, name, wrapped)


# ---------------------------------------------------------------------------------------------------------------------
# The attention kernel that applies the modifiers
# ---------------------------------------------------------------------------------------------------------------------

_original_eager_attention_forward = _qwen3_module.eager_attention_forward


def _patched_eager_attention_forward(module: nn.Module, query, key, value, attention_mask, scaling: float,
                                     dropout: float = 0.0, **kwargs):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import repeat_kv

    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    score_modifier = getattr(module, "_attn_score_modifier", None)   # pre-softmax (training)
    if score_modifier is not None:
        attn_weights = score_modifier(attn_weights, module)

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)

    weight_modifier = getattr(module, "_attn_weight_modifier", None)  # post-softmax (evaluation)
    if weight_modifier is not None:
        attn_weights = weight_modifier(attn_weights, module, value_states)

    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def patch_eager_attention() -> None:
    _qwen3_module.eager_attention_forward = _patched_eager_attention_forward


def unpatch_eager_attention() -> None:
    _qwen3_module.eager_attention_forward = _original_eager_attention_forward


def tag_layers(layers) -> None:
    for idx, layer in enumerate(layers):
        layer.self_attn._layer_idx = idx


# ---------------------------------------------------------------------------------------------------------------------
# Modifiers
# ---------------------------------------------------------------------------------------------------------------------

def make_training_score_modifier(lengths: SequenceLengths, skip: dict[str, list[bool]]) -> Callable:
    """Pre-softmax modifier for the joint training attention [B, H, L_total, L_total], L_total = L_und + L_gen + L_act.
    Act query rows [L_und+L_gen:] lose the und / gen / act columns flagged for the layer; Gen query rows
    [L_und:L_und+L_gen] lose the und / gen columns flagged for the layer; Und rows are untouched. The boolean masks are
    built once per (L_und, L_gen, L_total, device) and reused."""
    num_layers = len(skip["skip_und"])
    has_act = [skip["skip_und"][i] or skip["skip_gen"][i] or skip["skip_act"][i] for i in range(num_layers)]
    has_gen = [skip["skip_und_for_gen"][i] or skip["skip_gen_for_gen"][i] for i in range(num_layers)]
    cache: dict[str, Any] = {"key": None, "masks": None}

    def build(L_und: int, L_gen: int, L_total: int, device):
        masks: list[Optional[torch.Tensor]] = [None] * num_layers
        for i in range(num_layers):
            if not (has_act[i] or has_gen[i]):
                continue
            m = torch.zeros(1, 1, L_total, L_total, device=device, dtype=torch.bool)
            if skip["skip_und"][i]:
                m[:, :, L_und + L_gen:, :L_und] = True
            if skip["skip_gen"][i]:
                m[:, :, L_und + L_gen:, L_und:L_und + L_gen] = True
            if skip["skip_act"][i]:
                m[:, :, L_und + L_gen:, L_und + L_gen:] = True
            if skip["skip_und_for_gen"][i]:
                m[:, :, L_und:L_und + L_gen, :L_und] = True
            if skip["skip_gen_for_gen"][i]:
                m[:, :, L_und:L_und + L_gen, L_und:L_und + L_gen] = True
            masks[i] = m
        cache["key"], cache["masks"] = (L_und, L_gen, L_total, device), masks

    def modifier(scores: torch.Tensor, module) -> torch.Tensor:
        layer_idx = module._layer_idx
        if not (has_act[layer_idx] or has_gen[layer_idx]):
            return scores
        if not lengths.ready():
            raise RuntimeError(
                "[fusion] the training mask is installed but the sequence lengths were not captured: "
                "embed_prefix / embed_middle / embed_suffix did not run before this attention call"
            )
        L_total = scores.shape[-1]
        if cache["key"] != (lengths.L_und, lengths.L_gen, L_total, scores.device):
            build(lengths.L_und, lengths.L_gen, L_total, scores.device)
        mask = cache["masks"][layer_idx]
        return scores if mask is None else scores.masked_fill(mask, float("-inf"))

    return modifier


def make_act_weight_modifier(lengths: SequenceLengths, skip: dict[str, list[bool]]) -> Callable:
    """Post-softmax modifier for the Act expert's own forward (evaluation): probabilities [B, H, L_act, L_total] over
    the cached Und and Gen keys plus the Act keys. Removed blocks are zeroed and each row renormalised."""

    def modifier(attn_weights: torch.Tensor, module, value_states=None) -> torch.Tensor:
        idx = module._layer_idx
        s_und, s_gen, s_act = skip["skip_und"][idx], skip["skip_gen"][idx], skip["skip_act"][idx]
        if not (s_und or s_gen or s_act):
            return attn_weights
        L_und, L_gen, L_act = lengths.L_und, lengths.L_gen, lengths.L_act
        if attn_weights.shape[-1] != L_und + L_gen + L_act:
            raise RuntimeError(f"Act attention over {attn_weights.shape[-1]} keys but the recorded layout is "
                               f"{lengths.as_dict()}: the mask columns would be misaligned")
        modified = attn_weights.clone()
        if s_und:
            modified[:, :, :, :L_und] = 0
        if s_gen:
            modified[:, :, :, L_und:L_und + L_gen] = 0
        if s_act:
            modified[:, :, :, L_und + L_gen:] = 0
        modified = modified / (modified.sum(dim=-1, keepdim=True) + 1e-9)
        return modified.to(attn_weights.dtype)

    return modifier


def make_gen_weight_modifier(lengths: SequenceLengths, skip: dict[str, list[bool]]) -> Callable:
    """Post-softmax modifier for the Gen expert's forward (evaluation): probabilities [B, H, L_gen, L_und + L_gen]
    (the Gen expert runs before the Act expert, so its KV holds no Act keys)."""

    def modifier(attn_weights: torch.Tensor, module, value_states=None) -> torch.Tensor:
        idx = module._layer_idx
        s_und, s_gen = skip["skip_und_for_gen"][idx], skip["skip_gen_for_gen"][idx]
        if not (s_und or s_gen):
            return attn_weights
        L_und, L_gen = lengths.L_und, lengths.L_gen
        if attn_weights.shape[-1] != L_und + L_gen:
            raise RuntimeError(f"Gen attention over {attn_weights.shape[-1]} keys but the recorded layout is "
                               f"{lengths.as_dict()}: the mask columns would be misaligned")
        modified = attn_weights.clone()
        if s_und:
            modified[:, :, :, :L_und] = 0
        if s_gen:
            modified[:, :, :, L_und:L_und + L_gen] = 0
        modified = modified / (modified.sum(dim=-1, keepdim=True) + 1e-9)
        return modified.to(attn_weights.dtype)

    return modifier


# ---------------------------------------------------------------------------------------------------------------------
# Install / uninstall
# ---------------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class TrainingInstall:
    spec: FusionSpec
    num_layers: int
    skip: dict
    lengths: SequenceLengths


@dataclasses.dataclass
class EvalInstall:
    spec: FusionSpec
    num_layers: int
    lengths: SequenceLengths
    skip: Optional[dict] = None
    act_modifier: Optional[Callable] = None
    gen_modifier: Optional[Callable] = None
    structural_layers: Optional[int] = None   # deployment checkpoint: Und/Gen depth, the fusion is in the model


def install_training_mask(policy, spec: FusionSpec, log: Callable[[str], Any] = print) -> TrainingInstall:
    """Training: the joint attention of layer L runs through the Und expert's attention module of layer L, so the
    pre-softmax modifier is attached there. Call before the policy is wrapped for DDP."""
    model = policy.model
    layers = model.qwen3_vl_with_expert.und_expert.language_model.layers
    num_layers = len(layers)
    skip = build_skip_arrays(spec, num_layers)
    lengths = SequenceLengths()
    if spec.active:
        patch_eager_attention()
        tag_layers(layers)
        capture_sequence_lengths(model, lengths)
        modifier = make_training_score_modifier(lengths, skip)
        for layer in layers:
            layer.self_attn._attn_score_modifier = modifier
    log(describe_skip(spec, skip))
    policy._fusion_training_spec = spec   # QwenA1Policy.forward checks it against config.fusion (the record stays true)
    return TrainingInstall(spec=spec, num_layers=num_layers, skip=skip, lengths=lengths)


def _refuse_for_deployment(spec: FusionSpec, n_backbone: int, num_layers: Optional[int] = None) -> None:
    if spec.mode == "random" or (spec.mode == "early" and spec.fusion_layers != n_backbone):
        depth = f" of {num_layers}" if num_layers else ""
        raise ValueError(
            f"the checkpoint keeps only {n_backbone}{depth} Und/Gen layers (early-layer fusion with "
            f"N = {n_backbone} is built into the model) and cannot be evaluated under {spec.describe()}: drop the fusion "
            f"flag (the default auto reads the checkpoint), or pass early with fusion_layers = {n_backbone}"
        )


def backbone_layers_of(ckpt_dir) -> int:
    """backbone_num_layers recorded in <ckpt_dir>/config.json: 0 for a full checkpoint, N for a deployment checkpoint."""
    path = os.path.join(str(ckpt_dir), "config.json")
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return int(json.load(f).get("backbone_num_layers", 0) or 0)


def check_spec_for_checkpoint(spec: FusionSpec, ckpt_dir) -> int:
    """Before loading: refuse a pattern a deployment checkpoint cannot be evaluated under. Returns its depth (0 = full)."""
    n_backbone = backbone_layers_of(ckpt_dir)
    if n_backbone:
        _refuse_for_deployment(spec, n_backbone)
    return n_backbone


# ---------------------------------------------------------------------------------------------------------------------
# Checkpoint metadata: the pattern recorded in config.json (QwenA1Config.fusion / fusion_layers / random_seed)
# ---------------------------------------------------------------------------------------------------------------------

FUSION_META_KEYS = ("fusion", "fusion_layers", "random_seed")


def fusion_fields_of_mapping(cfg: Optional[dict], where: str = "config.json") -> Optional[FusionSpec]:
    """The pattern recorded in a raw config mapping; None when the `fusion` key is absent (a checkpoint written before
    the fields existed). Raw JSON on purpose: a draccus-loaded config fills the defaults and hides the absence."""
    if not cfg or "fusion" not in cfg:
        return None
    try:
        mode, layers, seed = cfg["fusion"], cfg.get("fusion_layers"), cfg.get("random_seed")
        # The parameter the mode uses is required (a default would silently be another mask); the other is ignored.
        if mode == "early" and not isinstance(layers, int):
            raise ValueError(f"early-layer fusion needs an integer fusion_layers, got {layers!r}")
        if mode == "random" and not isinstance(seed, int):
            raise ValueError(f"a random mask needs an integer random_seed, got {seed!r}")
        return FusionSpec(str(mode), layers if isinstance(layers, int) else 14, seed if isinstance(seed, int) else 42)
    except (TypeError, ValueError) as e:
        record = ", ".join(f"{k}={cfg.get(k)!r}" for k in FUSION_META_KEYS)
        raise ValueError(f"{where}: unusable fusion record ({record}): {e}") from e


def fusion_fields_of(ckpt_dir) -> Optional[FusionSpec]:
    """The pattern recorded in <ckpt_dir>/config.json, or None when the checkpoint carries no record."""
    path = os.path.join(str(ckpt_dir), "config.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return fusion_fields_of_mapping(json.load(f), where=path)


def resolve_eval_spec(requested: Optional[FusionSpec], ckpt_dir) -> tuple[FusionSpec, str]:
    """The pattern to evaluate <ckpt_dir> under. `requested` is None for `--args.fusion auto`.

    Returns (spec, source) with source in {"checkpoint", "flags", "default"}:
      * the checkpoint carries a record: auto -> the record; an explicit flag must be the same pattern (then the record
        is returned, so the parameters the mode does not use come from the checkpoint), otherwise ValueError;
      * no record: the flags as given, or dense by default (exactly the behaviour before the record existed).
    Ends with check_spec_for_checkpoint, so a deployment checkpoint still refuses random / another N.
    """
    recorded = fusion_fields_of(ckpt_dir)
    n_backbone = backbone_layers_of(ckpt_dir)
    if recorded is not None and n_backbone and not (recorded.mode == "early" and recorded.fusion_layers == n_backbone):
        raise ValueError(
            f"{os.path.join(str(ckpt_dir), 'config.json')} records {recorded.describe()} with backbone_num_layers={n_backbone}: "
            f"a truncated checkpoint is early-layer fusion with N = {n_backbone} (deploy/truncate_checkpoint.py records exactly that)"
        )
    if recorded is not None:
        if requested is None:
            spec, source = recorded, "checkpoint"
        elif same_pattern(requested, recorded):
            spec, source = recorded, "flags"
        else:
            raise ValueError(
                f"{os.path.join(str(ckpt_dir), 'config.json')} records {recorded.describe()} but the command line asks for "
                f"{requested.describe()}: drop the fusion flag (auto evaluates the recorded pattern) or pass the recorded one"
            )
    elif requested is not None:
        spec, source = requested, "flags"
    else:
        spec, source = FusionSpec(), "default"
    check_spec_for_checkpoint(spec, ckpt_dir)
    return spec, source


def install_eval_mask(policy, spec: FusionSpec, log: Callable[[str], Any] = print) -> EvalInstall:
    """Evaluation: each expert runs its own forward (sample_actions), so the post-softmax modifiers are attached to
    the Act and Gen experts' attention modules."""
    experts = policy.model.qwen3_vl_with_expert
    num_layers = len(experts.act_expert.layers)
    n_backbone = len(experts.gen_expert.layers)
    if n_backbone < num_layers:
        # Deployment checkpoint (QwenA1Config.backbone_num_layers): Und/Gen keep layers 0..n_backbone-1 and Act layers
        # >= n_backbone attend only the action tokens, i.e. early-layer fusion with N = n_backbone is structural.
        _refuse_for_deployment(spec, n_backbone, num_layers)
        install = EvalInstall(spec=FusionSpec("early", n_backbone), num_layers=num_layers, lengths=SequenceLengths(),
                              structural_layers=n_backbone)
        capture_sequence_lengths(policy.model, install.lengths)   # recorded for run_meta.json only
        log(f"[fusion] deployment checkpoint: Und/Gen keep {n_backbone} of {num_layers} layers, Act layers >= "
            f"{n_backbone} attend only the action tokens; early-layer fusion with N = {n_backbone} is structural, no mask installed")
        return install
    install = EvalInstall(spec=spec, num_layers=num_layers, lengths=SequenceLengths())
    if not spec.active:
        log("[fusion] dense: native attention, no mask installed")
        return install
    skip = build_skip_arrays(spec, num_layers)
    patch_eager_attention()
    capture_sequence_lengths(policy.model, install.lengths)
    tag_layers(experts.act_expert.layers)
    tag_layers(experts.gen_expert.layers)
    install.skip = skip
    install.act_modifier = make_act_weight_modifier(install.lengths, skip)
    install.gen_modifier = make_gen_weight_modifier(install.lengths, skip)
    for layer in experts.act_expert.layers:
        layer.self_attn._attn_weight_modifier = install.act_modifier
    for layer in experts.gen_expert.layers:
        layer.self_attn._attn_weight_modifier = install.gen_modifier
    log(describe_skip(spec, skip))
    return install


def uninstall_eval_mask(policy, install: EvalInstall) -> None:
    if not install.spec.active or install.structural_layers is not None:
        return
    experts = policy.model.qwen3_vl_with_expert
    for layer in list(experts.act_expert.layers) + list(experts.gen_expert.layers):
        if hasattr(layer.self_attn, "_attn_weight_modifier"):
            del layer.self_attn._attn_weight_modifier


def check_sequence_lengths(install: EvalInstall) -> dict:
    """After the first forward: the layout the modifiers used. Raises if nothing was recorded (the mask then never ran)."""
    d = install.lengths.as_dict()
    if any(v is None for v in d.values()):
        raise RuntimeError(f"no sequence lengths recorded yet ({d}); run one forward first")
    return d


def fusion_meta_fields(install, source: Optional[str] = None) -> dict:
    """The fusion-related keys of a run's run_meta.json. `source`: where the pattern came from (resolve_eval_spec)."""
    spec = install.spec
    fields: dict[str, Any] = {
        "fusion": spec.mode,
        "fusion_layers": spec.fusion_layers if spec.mode == "early" else None,
        "random_seed": spec.seed if spec.mode == "random" else None,
        "num_layers": install.num_layers,
    }
    if source is not None:
        fields["fusion_source"] = source   # "checkpoint" (config.json record) | "flags" | "default"
    if getattr(install, "structural_layers", None) is not None:
        fields["structural_backbone_layers"] = install.structural_layers   # deployment checkpoint, no mask installed
    if spec.active and install.skip is not None:
        fields["removed_blocks"] = removed_blocks(install.skip)
        fields.update({k: [int(b) for b in v] for k, v in install.skip.items()})
    fields["sequence_lengths"] = install.lengths.as_dict()   # None until the first forward
    return fields
