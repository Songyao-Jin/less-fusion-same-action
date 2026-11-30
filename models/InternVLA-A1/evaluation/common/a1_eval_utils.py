#!/usr/bin/env python
"""Simulator-agnostic pieces of the InternVLA-A1 evaluation: policy loading, the input / output transform chain and
the (config, task) pair parser, shared by evaluation/RoboTwin/inference_full_eval.py and
evaluation/LIBERO/inference_libero_eval.py. Nothing here imports a simulator; the harnesses put this directory on
sys.path and `from a1_eval_utils import ...`. The fusion mask itself lives in
lerobot.policies.InternVLA_A1_3B.fusion_mask.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import torch
from huggingface_hub import snapshot_download

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.utils import load_json
from lerobot.transforms.core import (
    NormalizeTransformFn,
    ResizeImagesWithPadFn,
    UnNormalizeTransformFn,
    RemapImageKeyTransformFn,
    compose,
)
from lerobot.utils.constants import OBS_IMAGES

ROOT_PATH = Path(__file__).resolve().parents[2]


def resolve_ckpt_dir(ckpt_path: Union[str, Path]) -> Path:
    """A local checkpoint directory, or a HuggingFace repo id downloaded into the HF cache."""
    ckpt_str = str(ckpt_path)
    local_dir = Path(ckpt_str).expanduser()
    if local_dir.exists():
        return local_dir.resolve()
    return Path(snapshot_download(repo_id=ckpt_str))


def build_transforms_from_stats(stats: dict, resize_size: int, num_cams: int = 3):
    """Eval-side input transform chain + action un-normaliser from a stats block (``stats.json[stats_key]``).

    Returns ``(input_transforms, unnormalize_fn, action_stats)``. ``num_cams`` is the number of REAL camera slots the
    caller fills (``image0..image{num_cams-1}``); with fewer than 3 the identity remap lets ``RemapImageKeyTransformFn``
    synthesize the missing slots exactly as training does (``ones_like(image0)`` + ``mask=False``) before the Qwen
    processor sees them.
    """
    from lerobot.policies.InternVLA_A1_3B.transform_internvla_a1 import Qwen3_VLProcessorTransformFn

    stat_keys = ["min", "max", "mean", "std"]
    state_stat = {"observation.state": {k: np.asarray(stats["observation.state"][k]) for k in stat_keys}}
    action_concat = {k: np.asarray(stats["action"][k]) for k in stat_keys}
    unnormalize_fn = UnNormalizeTransformFn(selected_keys=["action"], mode="mean_std", norm_stats={"action": action_concat})

    image_keys = [f"{OBS_IMAGES}.image{i}" for i in range(num_cams)]
    input_transforms = compose(
        [
            ResizeImagesWithPadFn(height=resize_size, width=resize_size),
            RemapImageKeyTransformFn(mapping={k: k for k in image_keys}),
            Qwen3_VLProcessorTransformFn(),
            NormalizeTransformFn(selected_keys=["observation.state"], norm_stats=state_stat),
        ]
    )
    return input_transforms, unnormalize_fn, action_concat


def build_policy_and_transforms(ckpt_path: Union[str, Path], stats_key: str, resize_size: int, dtype: torch.dtype,
                                num_cams: int = 3):
    """Load the policy and build its input / output transforms."""
    from lerobot.policies.InternVLA_A1_3B.modeling_internvla_a1 import QwenA1Config, QwenA1Policy

    ckpt_dir = resolve_ckpt_dir(ckpt_path)
    config = PreTrainedConfig.from_pretrained(ckpt_dir)
    if not isinstance(config, QwenA1Config):
        raise ValueError(f"Expected QwenA1Config, got {type(config)}")
    policy = QwenA1Policy.from_pretrained(config=config, pretrained_name_or_path=ckpt_dir)
    policy.cuda().to(dtype).eval()

    stats = load_json(ckpt_dir / "stats.json")[stats_key]
    input_transforms, unnormalize_fn, _ = build_transforms_from_stats(stats, resize_size, num_cams=num_cams)
    return policy, input_transforms, unnormalize_fn


ROBOTWIN_CONFIG_ALIASES = {
    "clean": "demo_clean",
    "rand": "demo_randomized",
    "randomized": "demo_randomized",
    "demo_clean": "demo_clean",
    "demo_randomized": "demo_randomized",
}


def parse_task_pairs(s: str, aliases: dict = ROBOTWIN_CONFIG_ALIASES) -> list[tuple[str, int]]:
    """Parse "clean:0,clean:1,rand:5" into [(config, task_idx), ...]."""
    out: list[tuple[str, int]] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"task_pairs token missing ':' (got '{tok}')")
        cfg, idx_s = tok.split(":", 1)
        cfg = cfg.strip().lower()
        if cfg not in aliases:
            raise ValueError(f"unknown task_config '{cfg}' (allowed: {sorted(aliases)})")
        out.append((aliases[cfg], int(idx_s.strip())))
    return out
