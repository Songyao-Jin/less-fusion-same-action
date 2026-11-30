"""Expert-connectivity sparsification masks for the pi0 / pi0.5 action expert ("Less Fusion, Same Action").

pi0.5 is a two-expert Mixture-of-Transformers: the Und expert (openpi's *prefix*: image, language and
discretised-state tokens) and the Action expert (openpi's *suffix*: the noisy action tokens). At every layer
an Action query natively reads two key blocks:
    "cross"  : keys [0, prefix_len)                        -> the Und expert (cross-expert block)
    "within" : keys [prefix_len, prefix_len + suffix_len)  -> the other action tokens (within-expert block)
Und queries only ever read Und keys, so the Und stream is never sparsified.

The fusion pattern is read from environment variables so that training (scripts/train_pytorch.py) and serving
(scripts/serve_policy.py) apply the *identical* mask without any config plumbing. The mask is applied at forward
time and is NOT baked into the weights: serve a checkpoint with the same variables it was trained with.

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
import logging
import os

import numpy as np
import torch

_MODES = ("dense", "early", "random")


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


def spec_from_env() -> FusionSpec:
    return FusionSpec(
        mode=os.environ.get("PI05_FUSION", "dense").strip().lower(),
        fusion_layers=int(os.environ.get("PI05_FUSION_LAYERS", "9")),
        seed=int(os.environ.get("PI05_RANDOM_SEED", "42")),
        num_layers=int(os.environ.get("PI05_NUM_LAYERS", "18")),
    )


_SPEC: FusionSpec | None = None


def get_spec() -> FusionSpec:
    """Process-wide spec, read once from the environment (logged on first use)."""
    global _SPEC  # noqa: PLW0603
    if _SPEC is None:
        _SPEC = spec_from_env()
        logging.info("[fusion] %s", _SPEC.describe())
        if _SPEC.mode == "random" and "PI05_RANDOM_SEED" not in os.environ:
            # A random mask is only reproducible with its own seed: serving a checkpoint under a
            # different seed silently applies the WRONG mask.
            logging.warning(
                "[fusion] mode=random with no PI05_RANDOM_SEED in the environment; using the default seed %d. "
                "Set it explicitly to match the seed the checkpoint was TRAINED with.",
                _SPEC.seed,
            )
    return _SPEC


def set_spec(spec: FusionSpec | None) -> None:
    """Override the process-wide spec (tests / notebooks). None -> re-read env on next use."""
    global _SPEC  # noqa: PLW0603
    _SPEC = spec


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
