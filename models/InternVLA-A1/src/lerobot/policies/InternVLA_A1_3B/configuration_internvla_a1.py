#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import Sequence

from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import OBS_IMAGES
from lerobot.transforms.core import *
from lerobot.policies.InternVLA_A1_3B.transform_internvla_a1 import Qwen3_VLProcessorTransformFn, UnifyQwenA1InputsTransformFn

# Fusion patterns of "Less Fusion, Same Action" (= fusion_mask.MODES; not imported here because fusion_mask needs torch).
FUSION_MODES = ("dense", "early", "random")


@DatasetConfig.register_subclass("qwena1")
@dataclass
class QwenA1DatasetConfig(DatasetConfig):
    height: int = 224
    width: int = 224
    max_state_dim: int = 32
    max_action_dim: int = 32

    data_transforms: TransformGroup = field(
        default_factory=lambda: TransformGroup(
            inputs=[
                DeltaActionTransformFn(), 
                ResizeImagesWithPadFn(
                    height=QwenA1DatasetConfig.height, 
                    width=QwenA1DatasetConfig.width, 
                ),  # ✅
                RemapImageKeyTransformFn(),  # ✅
                Qwen3_VLProcessorTransformFn(), 
                NormalizeTransformFn(),
                ComposeFieldsTransform(),
                PadStateAndActionTransformFn(
                    max_state_dim=QwenA1DatasetConfig.max_state_dim, 
                    max_action_dim=QwenA1DatasetConfig.max_action_dim, 
                ),  # ✅
                UnifyQwenA1InputsTransformFn(), 
            ],
            outputs=[]
        )
    )

    def __post_init__(self):
        super().__post_init__()
        inputs = list(self.data_transforms.inputs)
        has_delta = any(isinstance(t, DeltaActionTransformFn) for t in inputs)
        if self.action_mode == "delta":
            if not has_delta:  # add DeltaActionTransformFn
                inputs = [DeltaActionTransformFn(), *inputs]
                self.data_transforms = replace(self.data_transforms, inputs=inputs)
        else:  # self.action_mode == "abs"
            if has_delta:  # remove DeltaActionTransformFn
                inputs = [t for t in inputs if not isinstance(t, DeltaActionTransformFn)]
                self.data_transforms = replace(self.data_transforms, inputs=inputs)


@PreTrainedConfig.register_subclass("qwena1")
@dataclass
class QwenA1Config(PreTrainedConfig):
    qwen3_vl_variant: str = "qwen3_vl_2b"
    action_expert_variant: str = "qwen3_600m"
    dtype: str = "bfloat16"  # Options: "bfloat16", "float32"

    n_obs_steps: int = 1
    chunk_size: int = 50  # Number of action steps to predict, in openpi called "action_horizon"
    n_action_steps: int = 50  # Number of action steps to execute

    # Shorter state and action vectors will be padded to these dimensions
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Flow matching parameters: see openpi `PI0Pytorch`
    num_inference_steps: int = 10  # Number of denoising steps during inference
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    image_resolution: tuple[int, int] = (224, 224)  # see openpi `preprocessing_pytorch.py`

    # Add empty images. Used to add empty cameras when no image features are present.
    empty_cameras: int = 0

    # Normalization
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )

    # Training settings
    gradient_checkpointing: bool = False  # Enable gradient checkpointing for memory optimization
    compile_model: bool = False  # Whether to use torch.compile for model optimization
    compile_mode: str = "max-autotune"  # Torch compile mode
    device: str | None = None  # Device to use for the model (None = auto-detect)

    # Optimizer settings: see openpi `AdamW``
    optimizer_lr: float = 2.5e-5  # see openpi `CosineDecaySchedule: peak_lr`
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    # Scheduler settings: see openpi `CosineDecaySchedule`
    # Note: These will auto-scale if --steps < scheduler_decay_steps
    # For example, --steps=3000 will scale warmup to 100 and decay to 3000
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    tokenizer_max_length: int = 48  # see openpi `__post_init__`

    freeze_vision_encoder: bool = False
    train_expert_only: bool = False
    train_vlm_only: bool = False

    scale_factor: int = 8  # param for pixel shuffle / unshuffle
    lambda_gen: float = 0.01

    # Deployment under early-layer fusion ("Less Fusion, Same Action", Sec. 5): build the Und and Gen experts with only
    # this many layers (0 = full depth, the default). Under early fusion with N layers, Act layers >= N read no Und or
    # Gen keys and Gen layers >= N read no Und keys; Und has no loss of its own and the Gen output is only used to
    # decode images, so Und and Gen layers >= N are dead at action inference. With backbone_num_layers = N they are
    # never instantiated, never loaded (deploy/truncate_checkpoint.py removes them from the checkpoint) and their KV
    # cache is never allocated. The Act expert keeps its full depth: its layers >= N run plain self-attention over the
    # action tokens in QwenA1.denoise_step, which is exactly what the fusion mask reduced them to, so a truncated
    # checkpoint is evaluated WITHOUT a fusion mask. Inference only: the joint training forward raises.
    backbone_num_layers: int = 0

    # The fusion pattern the checkpoint was trained under ("Less Fusion, Same Action"): recorded in config.json by the
    # trainer (lerobot_train_with_fusion_mask.py) and read back by the evaluation harnesses, so a checkpoint carries its
    # own pattern. fusion: dense | early | random. Only the parameter the mode uses matters: fusion_layers for early
    # (layers >= fusion_layers lose cross-expert attention), random_seed for random (seed of the mask); dense uses
    # neither. A config.json written before these fields existed loads with the defaults, i.e. dense; the harnesses
    # tell the two apart by reading the raw file (fusion_mask.fusion_fields_of).
    fusion: str = "dense"
    fusion_layers: int = 14
    random_seed: int = 42

    def __post_init__(self):
        super().__post_init__()

        # Validate configuration
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )

        if self.dtype not in ["bfloat16", "float32"]:
            raise ValueError(f"Invalid dtype: {self.dtype}")

        if self.backbone_num_layers < 0:
            raise ValueError(f"backbone_num_layers must be >= 0, got {self.backbone_num_layers}")

        self.validate_fusion()

    def validate_fusion(self) -> None:
        """The fusion record must be a valid pattern and must describe a deployment checkpoint. Also called by the
        trainer after it assigns the fields (a dataclass does not re-validate on assignment)."""
        if self.fusion not in FUSION_MODES:
            raise ValueError(f"fusion must be one of {FUSION_MODES}, got {self.fusion!r}")
        if self.fusion_layers < 0:
            raise ValueError(f"fusion_layers must be >= 0, got {self.fusion_layers}")
        n = self.backbone_num_layers
        if n > 0 and (self.fusion == "random" or (self.fusion == "early" and self.fusion_layers != n)):
            raise ValueError(
                f"backbone_num_layers={n} builds early-layer fusion with N = {n} into the model; fusion={self.fusion!r} "
                f"fusion_layers={self.fusion_layers} cannot describe it (allowed: early with fusion_layers = {n}, or dense "
                f"for a deployment checkpoint written before the fusion fields existed)"
            )

    def validate_features(self) -> None:
        """Validate and set up input/output features."""
        for i in range(self.empty_cameras):
            key = f"{OBS_IMAGES}.empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, *self.image_resolution),  # Use configured image resolution
            )
            self.input_features[key] = empty_camera

        if "observation.state" not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.max_state_dim,),  # Padded to max_state_dim
            )
            self.input_features["observation.state"] = state_feature

        if "action" not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.max_action_dim,),  # Padded to max_action_dim
            )
            self.output_features["action"] = action_feature

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None

    @property
    def image_delta_indices(self) -> list | None: 
        return [-15, 0, 15]