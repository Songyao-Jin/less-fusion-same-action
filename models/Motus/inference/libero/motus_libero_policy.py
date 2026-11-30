"""Motus policy wrapper for LIBERO (in-process, no websocket).

Mirrors inference/robotwin/Motus/deploy_policy.MotusPolicy (same model code path:
inference/robotwin/Motus/{models,bak} are put FIRST on sys.path exactly like
deploy_policy.py does, so the sampler is the one every RoboTwin eval used) but
with the LIBERO I/O contract from data/libero/libero_common.py:

  * observation -> canvas:  agentview / wrist (live robosuite frames) -> rotate 180
    (sim_to_dataset_orient) -> build_canvas -> [1, 3, 384, 320] in [0, 1]
  * state: the raw 8-dim LIBERO state, NOT normalized (training used raw values)
  * text: TEXT_PREFIX + task language -> T5 (cached per instruction) + Qwen3-VL
  * output: [chunk, 7] raw actions; the caller sign-binarizes the gripper and
    executes `replan_steps` of them.

VLM prompt construction: training builds the Qwen3-VL inputs with
utils.vlm_utils.preprocess_vlm_messages (image first, then text,
add_generation_prompt=True). deploy_policy.py uses a slightly different template
(text first, add_generation_prompt=False). Default here is the TRAINING one
(`vlm_prompt_style="train"`); pass "deploy" to reproduce the RoboTwin eval wrapper.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml
from PIL import Image

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
_ROBOTWIN_POLICY_DIR = _REPO / "inference" / "robotwin" / "Motus"
# Same resolution order as deploy_policy.py: the eval copy of models/ + bak/ first.
for _p in (str(_ROBOTWIN_POLICY_DIR), str(_ROBOTWIN_POLICY_DIR / "models"), str(_ROBOTWIN_POLICY_DIR / "bak"), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, str(_REPO / "data" / "libero"))

from models.motus import Motus, MotusConfig  # noqa: E402  (inference/robotwin/Motus/models)
from wan.modules.t5 import T5EncoderModel  # noqa: E402  (inference/robotwin/Motus/bak)
from transformers import AutoProcessor  # noqa: E402

from libero_common import (  # noqa: E402
    ACTION_DIM,
    CANVAS_HW,
    STATE_DIM,
    build_canvas,
    make_instruction,
    sim_to_dataset_orient,
)

logger = logging.getLogger(__name__)


class MotusLiberoPolicy:
    def __init__(
        self,
        checkpoint_path: str,
        config_path: str,
        wan_path: str,
        vlm_path: str,
        device: str = "cuda",
        num_inference_steps: Optional[int] = None,
        vlm_prompt_style: str = "train",
        t5_device: Optional[str] = None,
    ):
        self.device = device
        self.checkpoint_path = str(checkpoint_path)
        self.wan_path = str(wan_path)
        self.vlm_path = str(vlm_path)
        self.vlm_prompt_style = vlm_prompt_style
        with open(config_path) as f:
            self.config_dict = yaml.safe_load(f)
        common = self.config_dict["common"]
        if int(common["state_dim"]) != STATE_DIM or int(common["action_dim"]) != ACTION_DIM:
            raise ValueError(f"config dims {common['state_dim']}/{common['action_dim']} != LIBERO {STATE_DIM}/{ACTION_DIM}")
        if (int(common["video_height"]), int(common["video_width"])) != CANVAS_HW:
            raise ValueError(f"config canvas {common['video_height']}x{common['video_width']} != {CANVAS_HW}")
        self.chunk_size = int(common["num_video_frames"]) * int(common["video_action_freq_ratio"])
        self.num_inference_steps = int(
            num_inference_steps if num_inference_steps is not None
            else self.config_dict["model"]["inference"]["num_inference_timesteps"]
        )

        self.model = self._load_model()

        t5_device = t5_device or os.environ.get("MOTUS_T5_DEVICE", device)
        self.t5_device = t5_device
        self.t5_encoder = T5EncoderModel(
            text_len=512, dtype=torch.bfloat16, device=t5_device,
            checkpoint_path=os.path.join(self.wan_path, "models_t5_umt5-xxl-enc-bf16.pth"),
            tokenizer_path=os.path.join(self.wan_path, "google", "umt5-xxl"),
        )
        self.vlm_processor = AutoProcessor.from_pretrained(self.vlm_path, trust_remote_code=True)
        self._t5_cache: Dict[str, List[torch.Tensor]] = {}
        self.num_forwards = 0
        logger.info(f"MotusLiberoPolicy ready: chunk={self.chunk_size} steps={self.num_inference_steps} "
                    f"vlm_prompt_style={vlm_prompt_style} t5_device={t5_device}")

    # ---- model -------------------------------------------------------------
    def _create_model_config(self) -> MotusConfig:
        common = self.config_dict["common"]
        model_cfg = self.config_dict["model"]
        return MotusConfig(
            wan_checkpoint_path=self.wan_path,
            vae_path=os.path.join(self.wan_path, "Wan2.2_VAE.pth"),
            wan_config_path=self.wan_path,
            video_precision="bfloat16",
            vlm_checkpoint_path=self.vlm_path,
            und_expert_hidden_size=int(model_cfg["und_expert"]["hidden_size"]),
            und_expert_ffn_dim_multiplier=int(model_cfg["und_expert"]["ffn_dim_multiplier"]),
            und_expert_norm_eps=float(model_cfg["und_expert"]["norm_eps"]),
            und_layers_to_extract=None,
            vlm_adapter_input_dim=int(model_cfg["und_expert"]["vlm"]["input_dim"]),
            vlm_adapter_projector_type=str(model_cfg["und_expert"]["vlm"]["projector_type"]),
            num_layers=30,
            action_state_dim=int(common["state_dim"]),
            action_dim=int(common["action_dim"]),
            action_expert_dim=int(model_cfg["action_expert"]["hidden_size"]),
            action_expert_ffn_dim_multiplier=int(model_cfg["action_expert"]["ffn_dim_multiplier"]),
            action_expert_norm_eps=1e-6,   # as upstream's deploy_policy.py (the training configs use 1e-5; numerically negligible)
            global_downsample_rate=int(common["global_downsample_rate"]),
            video_action_freq_ratio=int(common["video_action_freq_ratio"]),
            num_video_frames=int(common["num_video_frames"]),
            video_loss_weight=1.0,
            action_loss_weight=1.0,
            batch_size=1,
            video_height=int(common["video_height"]),
            video_width=int(common["video_width"]),
            load_pretrained_backbones=False,
            training_mode="finetune",
        )

    def _load_model(self) -> Motus:
        logger.info("Initializing Motus (no pretrained backbones) and loading checkpoint")
        model = Motus(self._create_model_config()).to(self.device)
        model.load_checkpoint(self.checkpoint_path, strict=False)
        model.eval()
        return model

    # ---- inputs ------------------------------------------------------------
    @staticmethod
    def canvas_from_sim(agentview_sim: np.ndarray, wrist_sim: np.ndarray) -> np.ndarray:
        """Live robosuite frames (uint8 HWC) -> dataset-orientation canvas uint8 [384, 320, 3]."""
        return build_canvas(sim_to_dataset_orient(agentview_sim), sim_to_dataset_orient(wrist_sim))

    def _t5(self, instruction: str) -> List[torch.Tensor]:
        emb = self._t5_cache.get(instruction)
        if emb is None:
            with torch.no_grad():
                out = self.t5_encoder([instruction], torch.device(self.t5_device))
            emb = [t.to(self.device) for t in out]
            self._t5_cache[instruction] = emb
        return emb

    def _vlm_inputs(self, instruction: str, canvas_u8: np.ndarray) -> dict:
        image = Image.fromarray(canvas_u8, mode="RGB")
        if self.vlm_prompt_style == "train":
            from utils.vlm_utils import preprocess_vlm_messages  # repo-level utils (training path)

            enc = preprocess_vlm_messages(instruction, image, self.vlm_processor)
        elif self.vlm_prompt_style == "deploy":
            messages = [{"role": "user", "content": [{"type": "text", "text": instruction}, {"type": "image", "image": image}]}]
            text = self.vlm_processor.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)
            enc = self.vlm_processor(text=[text], images=[image], return_tensors="pt")
        else:
            raise ValueError(f"unknown vlm_prompt_style {self.vlm_prompt_style!r}")
        out = {
            "input_ids": enc["input_ids"].to(self.device),
            "attention_mask": enc["attention_mask"].to(self.device),
            "pixel_values": enc["pixel_values"].to(self.device),
            "image_grid_thw": enc["image_grid_thw"].to(self.device) if enc.get("image_grid_thw", None) is not None else None,
        }
        return out

    # ---- API ---------------------------------------------------------------
    def reset(self) -> None:
        pass  # stateless between steps (no history); T5 cache persists across episodes on purpose

    @torch.no_grad()
    def predict(self, agentview_sim: np.ndarray, wrist_sim: np.ndarray, state8: np.ndarray, task_language: str):
        """Returns (actions [chunk, 7] float32 raw, canvas uint8 [384, 320, 3], predicted_frames or None)."""
        canvas = self.canvas_from_sim(agentview_sim, wrist_sim)
        frame = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(self.device)  # [1,3,384,320]
        state = torch.from_numpy(np.asarray(state8, dtype=np.float32)).reshape(1, STATE_DIM).to(self.device)
        instruction = make_instruction(task_language)
        t5 = self._t5(instruction)
        vlm_inputs = self._vlm_inputs(instruction, canvas)
        predicted_frames, predicted_actions = self.model.inference_step(
            first_frame=frame, state=state, num_inference_steps=self.num_inference_steps,
            language_embeddings=t5, vlm_inputs=[vlm_inputs],
        )
        self.num_forwards += 1
        actions = predicted_actions.squeeze(0).float().cpu().numpy().astype(np.float32)
        if actions.shape != (self.chunk_size, ACTION_DIM):
            raise RuntimeError(f"unexpected action chunk shape {actions.shape}, expected {(self.chunk_size, ACTION_DIM)}")
        return actions, canvas, predicted_frames
