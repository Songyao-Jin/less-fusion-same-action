"""Expert-connectivity sparsification masks for the pi0 / pi0.5 action expert ("Less Fusion, Same Action").

pi0.5 is a two-expert Mixture-of-Transformers: the Und expert (openpi's *prefix*: image, language and
discretised-state tokens) and the Action expert (openpi's *suffix*: the noisy action tokens). At every layer
an Action query natively reads two key blocks:
    "cross"  : keys [0, prefix_len)                        -> the Und expert (cross-expert block)
    "within" : keys [prefix_len, prefix_len + suffix_len)  -> the other action tokens (within-expert block)
Und queries only ever read Und keys, so the Und stream is never sparsified.

The fusion pattern is selected with environment variables at training time, and a checkpoint carries its pattern:
scripts/train_pytorch.py writes it to `fusion.json` next to model.safetensors, and serving
(policies/policy_config.create_trained_policy) reads it back by default, so no variables are needed to serve a
checkpoint trained with this code. The variables are optional at serving time and must agree with the record
(`resolve_checkpoint_spec`), otherwise loading is refused; a checkpoint without `fusion.json` (upstream releases, older
runs) is served under the variables as before, dense by default. The mask is applied at forward time, not baked into
the weights.

    PI05_FUSION          dense | early | random   (default: dense = the native connectivity)
    PI05_FUSION_LAYERS   int, default 9 (early only). The first N layers keep the native connectivity; layers >= N
                         keep only within-expert attention (Action -> Action). N = 9 of 18 is the paper's
                         early-half fusion.
    PI05_RANDOM_SEED     int, default 42 (random only). In EVERY layer exactly one of the two key blocks is removed
                         at random, i.e. half of the Action expert's native blocks (retention ratio 0.5). A "within"
                         cut removes the whole action block including the diagonal (the row keeps its cross block,
                         so no query row is ever empty). Change the seed to draw a different mask: the budget is
                         seed-independent, the cross/within split is not (seed 42: 12 cross / 6 within).
    PI05_NUM_LAYERS      int, default 18 (depth of the Gemma-300M action expert).

Unused Und layers: Action layer l reads Und layer l, and the Und expert carries no loss of its own, so every Und
layer deeper than the last layer whose cross block survives is unused at inference and receives no gradient
(`FusionSpec.unused_und_layers`). Early fusion with N layers leaves Und layers >= N unused, which is what allows
the Und stack to be truncated at deployment; a random mask may also leave a trailing run of unused layers
(seed 42: none, seed 7: layers 14-17).

The returned mask is bool [L, B, Q, K] (one slice per layer) and is consumed by
PaliGemmaWithExpertModel.forward (training, joint path) and the patched GemmaModel.forward
(inference, KV-cache path), which index it with layer_idx.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import os
import pathlib

import numpy as np
import torch

_MODES = ("dense", "early", "random")
FUSION_JSON = "fusion.json"                 # written next to model.safetensors by scripts/train_pytorch.py
FUSION_FORMAT = "less-fusion/fusion-v1"


@dataclasses.dataclass(frozen=True)
class FusionSpec:
    mode: str = "dense"
    fusion_layers: int = 9
    seed: int = 42
    num_layers: int = 18

    def __post_init__(self):
        if self.mode not in _MODES:
            raise ValueError(f"PI05_FUSION must be one of {_MODES}, got {self.mode!r}")
        if not 0 <= self.fusion_layers <= self.num_layers:
            raise ValueError(f"fusion_layers must be in [0, {self.num_layers}], got {self.fusion_layers}")

    @property
    def active(self) -> bool:
        return self.mode != "dense"

    @functools.cached_property
    def removed_blocks(self) -> dict[int, str]:
        """layer_idx -> key block removed from the Action queries in that layer ("cross" or "within")."""
        if self.mode == "dense":
            return {}
        if self.mode == "early":
            return {layer: "cross" for layer in range(self.fusion_layers, self.num_layers)}
        # random: every layer removes exactly one of its two blocks -> retention ratio 0.5
        rng = np.random.RandomState(self.seed)
        blocks = [str(x) for x in rng.choice(["cross", "within"], size=self.num_layers)]
        return dict(enumerate(blocks))

    @property
    def unused_und_layers(self) -> int:
        """Und layers deeper than the deepest layer whose cross block survives: unused at inference, no gradient."""
        n = 0
        for layer in range(self.num_layers - 1, -1, -1):
            if self.removed_blocks.get(layer) != "cross":
                break
            n += 1
        return n

    def describe(self) -> str:
        if not self.active:
            return "FusionSpec(mode=dense)"
        return (
            f"FusionSpec(mode={self.mode}, fusion_layers={self.fusion_layers}, seed={self.seed}, "
            f"num_layers={self.num_layers}, removed_blocks={self.removed_blocks}, "
            f"unused_und_layers={self.unused_und_layers})"
        )


def spec_from_env(base: FusionSpec | None = None) -> FusionSpec:
    """The spec described by the PI05_FUSION* variables; a variable that is not set takes its value from `base`
    (default: the module defaults), so a comparison with a checkpoint's record only involves the variables actually set."""
    d = base or FusionSpec()
    return FusionSpec(
        mode=os.environ.get("PI05_FUSION", d.mode).strip().lower(),
        fusion_layers=int(os.environ.get("PI05_FUSION_LAYERS", d.fusion_layers)),
        seed=int(os.environ.get("PI05_RANDOM_SEED", d.seed)),
        num_layers=int(os.environ.get("PI05_NUM_LAYERS", d.num_layers)),
    )


def env_is_explicit() -> bool:
    """True when the pattern was given on the command line (PI05_FUSION set), as opposed to the module defaults."""
    return "PI05_FUSION" in os.environ


_SPEC: FusionSpec | None = None
_SPEC_SOURCE: str | None = None   # "env" (get_spec) | "caller" (set_spec) | "checkpoint" (resolve_*): who set _SPEC


def get_spec() -> FusionSpec:
    """Process-wide spec, read once from the environment (logged on first use) unless a resolver or a caller set it."""
    global _SPEC, _SPEC_SOURCE  # noqa: PLW0603
    if _SPEC is None:
        _SPEC, _SPEC_SOURCE = spec_from_env(), "env"
        logging.info("[fusion] %s (PI05_FUSION* / defaults)", _SPEC.describe())
        if _SPEC.mode == "random" and "PI05_RANDOM_SEED" not in os.environ:
            # A random mask is only reproducible with its own seed: serving a checkpoint under a
            # different seed silently applies the WRONG mask.
            logging.warning(
                "[fusion] mode=random with no PI05_RANDOM_SEED in the environment; using the default seed %d. "
                "Set it explicitly to match the seed the checkpoint was TRAINED with.",
                _SPEC.seed,
            )
    return _SPEC


def set_spec(spec: FusionSpec | None, source: str = "caller") -> None:
    """Override the process-wide spec (tests / notebooks / deploy/bench.py). None -> re-read env on next use.
    A caller-pinned spec is never replaced by a checkpoint's record (resolve_checkpoint_spec only logs the record)."""
    global _SPEC, _SPEC_SOURCE  # noqa: PLW0603
    _SPEC, _SPEC_SOURCE = spec, (None if spec is None else source)


def spec_source() -> str | None:
    return _SPEC_SOURCE


# ---------------------------------------------------------------------------------------------------------------------
# Checkpoint metadata: fusion.json next to model.safetensors
# ---------------------------------------------------------------------------------------------------------------------


def same_pattern(a: FusionSpec, b: FusionSpec) -> bool:
    """Same mask, not dataclass equality: dense ignores layers and seed, early ignores the seed, random the layers."""
    if a.mode != b.mode or a.num_layers != b.num_layers:
        return False
    if a.mode == "early":
        return a.fusion_layers == b.fusion_layers
    if a.mode == "random":
        return a.seed == b.seed
    return True


def spec_to_dict(spec: FusionSpec, note: str = "") -> dict:
    """The fusion.json content; the parameter a mode does not use is null."""
    return {
        "fusion": spec.mode,
        "fusion_layers": spec.fusion_layers if spec.mode == "early" else None,
        "random_seed": spec.seed if spec.mode == "random" else None,
        "num_layers": spec.num_layers,
        "format": FUSION_FORMAT,
        "note": note,
    }


def read_fusion_json(ckpt_dir) -> FusionSpec | None:
    """The pattern recorded in <ckpt_dir>/fusion.json, or None when the checkpoint carries no record."""
    path = pathlib.Path(ckpt_dir) / FUSION_JSON
    if not path.is_file():
        return None
    d = json.loads(path.read_text())
    try:
        fusion_layers = d.get("fusion_layers")
        seed = d.get("random_seed")
        return FusionSpec(
            mode=str(d["fusion"]).strip().lower(),
            fusion_layers=int(fusion_layers) if fusion_layers is not None else 9,
            seed=int(seed) if seed is not None else 42,
            num_layers=int(d.get("num_layers") or 18),
        )
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"malformed {path}: {e}") from e


def write_fusion_json(ckpt_dir, spec: FusionSpec, note: str = "") -> pathlib.Path:
    path = pathlib.Path(ckpt_dir) / FUSION_JSON
    path.write_text(json.dumps(spec_to_dict(spec, note), indent=2) + "\n")
    return path


def resolve_checkpoint_spec(ckpt_dir) -> tuple[FusionSpec, str]:
    """Serving / evaluation: fix the process-wide spec for the checkpoint in <ckpt_dir>. Returns (spec, source).

      * a caller-pinned spec (set_spec) wins; the record, if any, is only logged;
      * the checkpoint carries fusion.json: with no PI05_FUSION in the environment the record is used; with the
        variables set they must describe the same pattern (same_pattern), otherwise ValueError;
      * no fusion.json: the variables / defaults, exactly as before the record existed.
    """
    global _SPEC, _SPEC_SOURCE  # noqa: PLW0603
    recorded = read_fusion_json(ckpt_dir)
    if _SPEC is not None and _SPEC_SOURCE == "caller":
        if recorded is not None and not same_pattern(_SPEC, recorded):
            logging.info("[fusion] caller-pinned %s; %s records %s (ignored)", _SPEC.describe(), FUSION_JSON, recorded.describe())
        return _SPEC, "caller"
    if recorded is None:
        if _SPEC_SOURCE == "checkpoint":
            set_spec(None)   # a previous checkpoint's record must not leak into this one
        return get_spec(), "env"
    if env_is_explicit():
        requested = spec_from_env(base=recorded)
        if not same_pattern(requested, recorded):
            raise ValueError(
                f"PI05_FUSION* describe {requested.describe()} but {pathlib.Path(ckpt_dir) / FUSION_JSON} records "
                f"{recorded.describe()}: unset PI05_FUSION* to serve the checkpoint under its own pattern, or set the recorded one"
            )
        set_spec(recorded, "checkpoint")
        logging.info("[fusion] %s (from %s; PI05_FUSION* agree)", recorded.describe(), FUSION_JSON)
    else:
        set_spec(recorded, "checkpoint")
        logging.info("[fusion] %s (from %s)", recorded.describe(), FUSION_JSON)
    return recorded, "checkpoint"


def resolve_train_spec(*, resume_dir=None, init_dir=None) -> tuple[FusionSpec, str]:
    """Training: fix the process-wide spec. Returns (spec, source).

      * resuming a run whose checkpoint carries fusion.json: the record (PI05_FUSION* set to another pattern -> ValueError:
        a run keeps its pattern);
      * otherwise an explicit PI05_FUSION wins (a sparse arm trained from a dense init is the normal recipe);
      * otherwise the record of the init checkpoint (pytorch_weight_path) is inherited; otherwise dense.
    Fails fast on a mistyped variable (FusionSpec validates).
    """
    resumed = read_fusion_json(resume_dir) if resume_dir else None
    if resumed is not None:
        if env_is_explicit() and not same_pattern(spec_from_env(base=resumed), resumed):
            raise ValueError(
                f"PI05_FUSION* describe {spec_from_env(base=resumed).describe()} but the resumed checkpoint "
                f"{resume_dir} records {resumed.describe()}: a run keeps its pattern (unset the variables)"
            )
        set_spec(resumed, "checkpoint")
        logging.info("[fusion] %s (resumed checkpoint %s)", resumed.describe(), resume_dir)
        return resumed, "resumed checkpoint"
    if resume_dir is not None or env_is_explicit():
        set_spec(None)
        return get_spec(), "PI05_FUSION*"   # an old resumed run without the record, or the launcher's explicit arm
    init = read_fusion_json(init_dir) if init_dir else None
    if init is not None:
        set_spec(init, "checkpoint")
        logging.info("[fusion] %s (inherited from %s/%s)", init.describe(), init_dir, FUSION_JSON)
        return init, "init checkpoint"
    set_spec(None)
    return get_spec(), "default"


def apply_fusion_mask(
    att_2d: torch.Tensor, prefix_len: int, suffix_len: int, spec: FusionSpec | None = None
) -> torch.Tensor:
    """Expand a bool attention mask into per-layer masks with the removed blocks masked out.

    Args:
        att_2d: bool [B, Q, K].  K == prefix_len + suffix_len.  The LAST `suffix_len` query rows are the
            Action (suffix) queries: Q == K in the training path, Q == suffix_len in denoise_step.
        prefix_len / suffix_len: token counts of the Und (prefix) and Action (suffix) segments along the key axis.
        spec: fusion spec; defaults to the process-wide spec from the environment.

    Returns:
        att_2d itself (unchanged object) under dense fusion, else bool [L, B, Q, K].
    """
    if spec is None:
        spec = get_spec()
    if not spec.active:
        return att_2d
    if att_2d.ndim != 3:
        raise ValueError(f"expected [B, Q, K], got {tuple(att_2d.shape)}")
    bsz, q_len, k_len = att_2d.shape
    if k_len != prefix_len + suffix_len:
        raise ValueError(f"K={k_len} != prefix_len({prefix_len}) + suffix_len({suffix_len})")
    if q_len < suffix_len:
        raise ValueError(f"Q={q_len} < suffix_len={suffix_len}")
    q0 = q_len - suffix_len
    out = att_2d.unsqueeze(0).repeat(spec.num_layers, 1, 1, 1)
    for layer, block in spec.removed_blocks.items():
        if block == "cross":
            out[layer, :, q0:, :prefix_len] = False
        elif block == "within":
            out[layer, :, q0:, prefix_len:] = False  # whole action block incl. diagonal
        else:
            raise ValueError(block)
    return out
