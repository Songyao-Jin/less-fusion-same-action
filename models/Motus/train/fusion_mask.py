"""Expert-connectivity sparsification for Motus' trimodal joint self-attention ("Less Fusion, Same Action").

Every WAN block fuses three experts in one joint self-attention: Video (queries Qv, keys V), Action (Qa, A)
and Und (Qu, U). Per layer that is a 3 x 3 grid of (query expert, key expert) blocks: the diagonal blocks are
within-expert attention, the six off-diagonal blocks are cross-expert attention.

The mask is a pre-softmax `masked_fill(-inf)` applied by the eager attention path in
`bak/wan/modules/attention.py`, which looks for `_attn_score_modifier` on the WanSelfAttention module it is
given. `install_fusion_mask` attaches one shared closure to all 30 blocks; per-layer behaviour is routed via
`module._layer_idx`. Training and evaluation install the identical closure: the mask is applied at forward time
and is NOT stored in the checkpoint, so evaluate with the settings the checkpoint was trained with.

Patterns:
  early  (fusion_layers=N): the first N layers keep the native connectivity; layers >= N keep only the
         within-expert blocks (Qv->V, Qa->A, Qu->U). N = 15 of 30 is the paper's early-half fusion.
  random (random_seed): for every query expert, 45 of its 90 (layer, key expert) blocks are removed at
         random (retention ratio 0.5), at most 2 per layer so every query row keeps at least one block.
         Within- and cross-expert blocks both take part in the draw. Deterministic from the seed alone
         (`random.Random(seed)`, no torch RNG), so every rank and the evaluation build the same mask.
  random_cross (random_seed): the cross-only random control of the paper's Appendix F.2: for every query
         expert, 30 of its 60 cross-expert blocks are removed at random over all 30 layers (90 blocks in
         total, the cross-expert budget of early-half fusion); within-expert blocks are never removed.
"""

from __future__ import annotations

import logging
import random
from typing import Dict, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sequence layout of the joint attention (Motus, finetune mode)
#   L_v: num_video_frames(8) -> 360 video tokens after WAN patch/embed
#   L_a: chunk_size(16) + 1 state + 4 register tokens = 21 (RoboTwin); 37 for LIBERO's 32-action chunk
#   L_u: variable, depends on the VLM input length; recovered inside the modifier as L_total - L_v - L_a
# ---------------------------------------------------------------------------
L_V_DEFAULT = 360
L_A_DEFAULT = 21
NUM_LAYERS = 30
NUM_REGISTERS = 4   # models/motus.py: finetune mode always adds 4 register tokens

MODES = ("dense", "early", "random", "random_cross")


def layout_from_config(common) -> Tuple[int, int]:
    """Derive (L_v, L_a) from a Motus `common` config block (dict or OmegaConf).

    Mirrors models/motus.py exactly, so a config change can never silently desynchronise the mask
    from the sequence:
      L_v = (1 + F//4) * (H//32) * (W//32)   (one token per latent cell)
      L_a = F*ratio + 1 state + 4 registers  (finetune mode)

    RoboTwin (F=8, ratio=2, 384x320) -> (360, 21).
    LIBERO   (F=8, ratio=4, 384x320) -> (360, 37).
    Passing the RoboTwin default L_a=21 to a LIBERO model would classify the last 16 action tokens as
    Und keys: the mask would misalign silently. Always derive the layout from the run's config.
    """
    F = int(common["num_video_frames"])
    ratio = int(common["video_action_freq_ratio"])
    H = int(common["video_height"])
    W = int(common["video_width"])
    if F % 4 or H % 32 or W % 32:
        raise ValueError(
            f"video geometry must satisfy F%4==0, H%32==0, W%32==0; got F={F} H={H} W={W}."
        )
    L_v = (1 + F // 4) * (H // 32) * (W // 32)
    L_a = F * ratio + 1 + NUM_REGISTERS
    return L_v, L_a


Q_EXPERTS = ("Qv", "Qa", "Qu")
K_MODES = ("V", "A", "U")

# Each query expert's own key block (the diagonal). Never removed by early fusion, so every query row keeps
# at least one attendable block (no all -inf row, no NaN at softmax).
SELF_REGION = {"Qv": "V", "Qa": "A", "Qu": "U"}

# random: removed blocks per query expert = half of its 90 (layer, key expert) blocks.
RANDOM_COUNTS = {"Qv": 45, "Qa": 45, "Qu": 45}
# random_cross: removed CROSS-expert blocks per query expert = half of its 60, i.e. 90 in total = the cross-expert
# budget of early-half fusion (15 layers x 6 cross-expert blocks).
RANDOM_CROSS_COUNTS = {"Qv": 30, "Qa": 30, "Qu": 30}


# ---------------------------------------------------------------------------
# Mask construction: {(layer_idx, q_expert, k_mode): bool}, True = removed
# ---------------------------------------------------------------------------

def build_early_cell_mask(fusion_layers: int) -> Dict[Tuple[int, str, str], bool]:
    """Early-layer fusion: layers >= fusion_layers keep only the within-expert block of every query expert."""
    if not (0 <= fusion_layers <= NUM_LAYERS):
        raise ValueError(f"fusion_layers={fusion_layers} out of range [0, {NUM_LAYERS}].")
    cell: Dict[Tuple[int, str, str], bool] = {}
    for L in range(NUM_LAYERS):
        for q in Q_EXPERTS:
            for k in K_MODES:
                cell[(L, q, k)] = (L >= fusion_layers) and (k != SELF_REGION[q])
    return cell


def build_random_cell_mask(seed: int,
                           counts: Dict[str, int] = None) -> Dict[Tuple[int, str, str], bool]:
    """Random sparsification: remove `counts[q]` of each query expert's 90 blocks at random, at most 2 per
    (layer, q) row so every row keeps >= 1 attendable block.

    Deterministic: a single `random.Random(seed)` consumed in the fixed Q_EXPERTS order (Qv, Qa, Qu).
    """
    counts = counts if counts is not None else RANDOM_COUNTS
    missing = [q for q in Q_EXPERTS if q not in counts]
    if missing:
        raise ValueError(f"random counts missing experts {missing}; need {Q_EXPERTS}.")
    cap = 2 * NUM_LAYERS  # max removable per expert (<=2 per row keeps >=1)
    rng = random.Random(seed)
    cell: Dict[Tuple[int, str, str], bool] = {
        (L, q, k): False for L in range(NUM_LAYERS) for q in Q_EXPERTS for k in K_MODES
    }
    for q in Q_EXPERTS:
        n_target = int(counts[q])
        if not (0 <= n_target <= cap):
            raise ValueError(
                f"random count for {q}={n_target} out of range [0, {cap}]."
            )
        pairs = [(L, k) for L in range(NUM_LAYERS) for k in K_MODES]
        rng.shuffle(pairs)
        per_row = {L: 0 for L in range(NUM_LAYERS)}
        chosen = 0
        for (L, k) in pairs:
            if chosen == n_target:
                break
            if per_row[L] < 2:  # keep >= 1 block per (layer, q) row
                cell[(L, q, k)] = True
                per_row[L] += 1
                chosen += 1
        if chosen != n_target:
            raise RuntimeError(
                f"random {q}: removed {chosen} != target {n_target} (capacity {cap})."
            )
    return cell


def build_random_cross_cell_mask(seed: int,
                                 counts: Dict[str, int] = None) -> Dict[Tuple[int, str, str], bool]:
    """Cross-only random sparsification (Appendix F.2): remove `counts[q]` of each query expert's 60 cross-expert
    blocks at random, sampled over all layers; the within-expert block is never removed, so every row keeps it.

    Deterministic: a single `random.Random(seed)` consumed in the fixed Q_EXPERTS order (Qv, Qa, Qu).
    """
    counts = counts if counts is not None else RANDOM_CROSS_COUNTS
    missing = [q for q in Q_EXPERTS if q not in counts]
    if missing:
        raise ValueError(f"random_cross counts missing experts {missing}; need {Q_EXPERTS}.")
    rng = random.Random(seed)
    cell: Dict[Tuple[int, str, str], bool] = {
        (L, q, k): False for L in range(NUM_LAYERS) for q in Q_EXPERTS for k in K_MODES
    }
    for q in Q_EXPERTS:
        n_target = int(counts[q])
        cands = [(L, k) for L in range(NUM_LAYERS) for k in K_MODES if k != SELF_REGION[q]]   # the 60 cross blocks
        if not (0 <= n_target <= len(cands)):
            raise ValueError(f"random_cross count for {q}={n_target} out of range [0, {len(cands)}].")
        rng.shuffle(cands)
        for (L, k) in cands[:n_target]:
            cell[(L, q, k)] = True
    return cell


def build_cell_mask(mode: str, fusion_layers: int = 15, random_seed: int = 42) -> Dict[Tuple[int, str, str], bool]:
    if mode == "early":
        return build_early_cell_mask(fusion_layers)
    if mode == "random":
        return build_random_cell_mask(random_seed)
    if mode == "random_cross":
        return build_random_cross_cell_mask(random_seed)
    raise ValueError(f"mode must be 'early', 'random' or 'random_cross' (dense installs nothing), got {mode!r}")


# ---------------------------------------------------------------------------
# Modifier closure (the actual hook function)
# ---------------------------------------------------------------------------

def make_modifier(cell_mask: Dict[Tuple[int, str, str], bool],
                  L_v: int = L_V_DEFAULT,
                  L_a: int = L_A_DEFAULT):
    """Build a `modifier(scores, module) -> scores` closure.

    Performance:
      - Precomputes `has_any[layer]` for a hot-path early exit on untouched layers.
      - Lazy cache keyed by `(layer_idx, L_total, device)` -> bool [L_total, L_total].
      - Mask built via 9 slice assignments (3 query row ranges x 3 key col ranges).
    """
    has_any = [
        any(cell_mask[(L, q, k)] for q in Q_EXPERTS for k in K_MODES)
        for L in range(NUM_LAYERS)
    ]

    cache: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}
    logged = {"layout": False}

    def _build_mask(layer_idx: int, L_total: int, device: torch.device) -> torch.Tensor:
        L_u = L_total - L_v - L_a
        # Runtime safety: catch sequence-layout drift before it produces a silently misaligned mask.
        # A wrong L_a (e.g. RoboTwin's 21 on a LIBERO model) usually leaves L_u positive, so `L_u > 0`
        # alone does not catch it -- the band + the log line do.
        assert 16 <= L_u <= 4096, (
            f"Inferred L_u={L_u} outside the plausible VLM-token band [16, 4096] "
            f"(L_total={L_total}, L_v={L_v}, L_a={L_a}). Either the sequence layout "
            f"changed or L_v/L_a were not derived from this run's config "
            f"(use fusion_mask.layout_from_config)."
        )
        if not logged["layout"]:
            logger.info(
                f"[fusion] sequence layout observed: L_total={L_total} = "
                f"L_v {L_v} + L_a {L_a} + L_u {L_u}"
            )
            logged["layout"] = True
        m = torch.zeros(L_total, L_total, dtype=torch.bool, device=device)
        rows = {
            "Qv": (0, L_v),
            "Qa": (L_v, L_v + L_a),
            "Qu": (L_v + L_a, L_total),
        }
        cols = {
            "V": (0, L_v),
            "A": (L_v, L_v + L_a),
            "U": (L_v + L_a, L_total),
        }
        for q, (r0, r1) in rows.items():
            for k, (c0, c1) in cols.items():
                if cell_mask[(layer_idx, q, k)]:
                    m[r0:r1, c0:c1] = True
        return m

    def modifier(scores: torch.Tensor, module) -> torch.Tensor:
        # scores: [B, Nq, Lq, Lk], dtype bf16
        L_total = scores.shape[-1]
        # Record on EVERY layer (including untouched ones) so a caller can verify the assumed layout
        # post-hoc even when the early layers remove nothing.
        module._observed_L_total = L_total
        layer_idx = module._layer_idx
        if not has_any[layer_idx]:
            return scores
        device = scores.device
        key = (layer_idx, L_total, device)
        m = cache.get(key)
        if m is None:
            m = _build_mask(layer_idx, L_total, device)
            cache[key] = m
        # Broadcast [Lq, Lk] -> [1, 1, Lq, Lk] for [B, Nq, Lq, Lk] scores.
        return scores.masked_fill(m[None, None, :, :], float("-inf"))

    return modifier


# ---------------------------------------------------------------------------
# Install on the model
# ---------------------------------------------------------------------------

def install_fusion_mask(model: nn.Module,
                        mode: str,
                        fusion_layers: int = 15,
                        random_seed: int = 42,
                        L_v: int = L_V_DEFAULT,
                        L_a: int = L_A_DEFAULT,
                        is_main_process: bool = True) -> None:
    """Install the sparsification mask on every WAN block's trimodal self-attention.

    mode: "early" (uses fusion_layers), "random" or "random_cross" (both use random_seed); "dense" is a no-op.

    Path assumption: `model.video_model.wan_model.blocks` is a ModuleList of NUM_LAYERS WanAttentionBlocks,
    each carrying `.self_attn` (WanSelfAttention). Must be called on the *bare* model, before
    `accelerator.prepare(...)`: DeepSpeed ZeRO-1 does not rebuild submodules, so the attributes set here
    survive `prepare`. ZeRO-3 is not supported by this approach.

    The eager attention path only fires when the MOTUS_FUSION_MASK environment variable is set; callers set
    it right after installing (attention.py reads it lazily at call time).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "dense":
        if is_main_process:
            logger.info("[fusion] mode=dense: native connectivity, no mask installed")
        return

    cell_mask = build_cell_mask(mode, fusion_layers=fusion_layers, random_seed=random_seed)
    modifier = make_modifier(cell_mask, L_v=L_v, L_a=L_a)

    blocks = model.video_model.wan_model.blocks
    if len(blocks) != NUM_LAYERS:
        raise RuntimeError(
            f"Expected {NUM_LAYERS} WAN blocks, got {len(blocks)}. "
            f"Update NUM_LAYERS in fusion_mask.py if the model architecture changed."
        )
    for i, blk in enumerate(blocks):
        blk.self_attn._layer_idx = i
        blk.self_attn._attn_score_modifier = modifier

    if is_main_process:
        desc = f"early(fusion_layers={fusion_layers})" if mode == "early" else f"{mode}(seed={random_seed})"
        logger.info(f"[fusion] mode={desc} L_v={L_v} L_a={L_a} layers={NUM_LAYERS}")
        log_report(cell_mask)


def log_report(cell_mask: Dict[Tuple[int, str, str], bool]) -> None:
    """Log the removed blocks: per-expert counts and one line per layer."""
    per_expert = {
        q: sum(1 for L in range(NUM_LAYERS) for k in K_MODES if cell_mask[(L, q, k)])
        for q in Q_EXPERTS
    }
    total = sum(per_expert.values())
    logger.info(
        f"[fusion] removed {total}/{NUM_LAYERS * len(Q_EXPERTS) * len(K_MODES)} blocks "
        f"(per query expert: " + ", ".join(f"{q}={per_expert[q]}/{NUM_LAYERS * len(K_MODES)}"
                                           for q in Q_EXPERTS) + ")."
    )
    for L in range(NUM_LAYERS):
        parts = [
            f"{q}->{','.join(k for k in K_MODES if cell_mask[(L, q, k)]) or '-'}"
            for q in Q_EXPERTS
        ]
        if any(cell_mask[(L, q, k)] for q in Q_EXPERTS for k in K_MODES):
            logger.info(f"  L{L:2d}: removed {' | '.join(parts)}")
