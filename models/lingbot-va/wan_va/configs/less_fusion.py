"""Configs for the paper's LingBot-VA arms ("Less Fusion, Same Action") on RoboTwin 2.0 and LIBERO.

Everything that changes between runs comes from environment variables, so one training config and one evaluation
config per benchmark serve every (fusion pattern, dataset, initial checkpoint) combination without editing the
upstream config files. The upstream configs are untouched; these deep-copy them and override a few fields.

Fusion pattern (training only; the model writes layer_cutoff / pruning_mode / random_seed into
<checkpoint>/transformer/config.json and restores them from there at evaluation, so evaluation needs no variables):
    LINGBOT_FUSION        dense | early | random                                   (default dense = native attention)
    LINGBOT_FUSION_LAYERS early: layers [0, N) keep the native attention, layers >= N attend only inside their own
                          (chunk, expert) block. Default 15 of 30 = early-half fusion.    -> layer_cutoff = N
    LINGBOT_RANDOM_SEED   random: seed of the per-layer expert mask (default 42; a different seed is a different
                          mask).                                                 -> pruning_mode = 'random', random_seed
Training:
    LINGBOT_DATASET       LeRobot dataset root with latents/ and empty_emb.pt                               (required)
    LINGBOT_INIT          checkpoint dir whose transformer/ provides the initial weights                    (required)
    LINGBOT_STEPS, LINGBOT_GRAD_ACCUM, LINGBOT_SAVE_INTERVAL   recipe overrides (defaults: the paper's recipe)
    LINGBOT_RESUME_FROM   <save_root>/checkpoints/checkpoint_step_N holding training_state.pt: weights, optimizer,
                          lr schedule and step are restored (see train.py)
    LINGBOT_WANDB=1       enable wandb (then WANDB_API_KEY / WANDB_BASE_URL / WANDB_TEAM_NAME / WANDB_PROJECT as upstream)
Evaluation:
    LINGBOT_EVAL_CKPT     checkpoint dir with transformer/ + vae/ + text_encoder/ + tokenizer/                (required)
    LINGBOT_STRUCTURAL_CUT=1  deployment under early-layer fusion: an early (layer_cutoff) checkpoint is served without
                          the KV pools of layers >= layer_cutoff and with cache-writing passes stopped there (the same
                          actions as the mask, see README.md "Deployment under early-layer fusion"); refused for dense
                          and random checkpoints
"""
import copy
import os

from easydict import EasyDict

from .va_libero_cfg import va_libero_cfg
from .va_libero_train_cfg import va_libero_train_cfg
from .va_robotwin_cfg import va_robotwin_cfg
from .va_robotwin_train_cfg import va_robotwin_train_cfg

FUSION_MODES = ("dense", "early", "random")


def _env_int(name, default):
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    try:
        return int(value)
    except ValueError as e:
        raise ValueError(f"{name} must be an integer, got {value!r}") from e


def fusion_fields():
    """layer_cutoff / pruning_mode / random_seed (the model's config keys) for the pattern named by the environment."""
    mode = os.environ.get("LINGBOT_FUSION", "dense").strip().lower()
    if mode not in FUSION_MODES:
        raise ValueError(f"LINGBOT_FUSION must be one of {FUSION_MODES}, got {mode!r}")
    return dict(
        layer_cutoff=_env_int("LINGBOT_FUSION_LAYERS", 15) if mode == "early" else None,
        pruning_mode="random" if mode == "random" else "none",
        random_seed=_env_int("LINGBOT_RANDOM_SEED", 42),
    )


def _train_cfg(base, name, grad_accum, num_steps, save_interval):
    cfg = EasyDict(copy.deepcopy(dict(base)))
    cfg.__name__ = name
    cfg.dataset_path = os.environ.get("LINGBOT_DATASET", cfg.dataset_path)
    cfg.empty_emb_path = os.path.join(cfg.dataset_path, "empty_emb.pt")
    cfg.wan22_pretrained_model_name_or_path = os.environ.get("LINGBOT_INIT", cfg.wan22_pretrained_model_name_or_path)
    cfg.gradient_accumulation_steps = _env_int("LINGBOT_GRAD_ACCUM", grad_accum)
    cfg.num_steps = _env_int("LINGBOT_STEPS", num_steps)          # optimizer updates (train.py counts steps per update)
    cfg.save_interval = _env_int("LINGBOT_SAVE_INTERVAL", save_interval)
    cfg.enable_wandb = os.environ.get("LINGBOT_WANDB", "0") == "1"
    cfg.resume_from = os.environ.get("LINGBOT_RESUME_FROM") or None
    cfg.keep_last_optim_states = 2   # training_state.pt (optimizer state, tens of GB) only for the two newest checkpoints
    cfg.update(fusion_fields())
    return cfg


def _eval_cfg(base, name):
    cfg = EasyDict(copy.deepcopy(dict(base)))
    cfg.__name__ = name
    ckpt = os.environ.get("LINGBOT_EVAL_CKPT")
    if ckpt:
        cfg.wan22_pretrained_model_name_or_path = ckpt
    cfg.save_debug_pt = False   # no per-chunk latent / action / observation .pt dumps (tens of GB over a full evaluation)
    cfg.structural_cut = os.environ.get("LINGBOT_STRUCTURAL_CUT", "0") == "1"
    return cfg


# RoboTwin 2.0: 50k optimizer updates, effective batch 64 = 8 GPUs x batch 1 x 8 accumulation steps.
robotwin_fusion_train_cfg = _train_cfg(va_robotwin_train_cfg, 'Config: VA robotwin train (less fusion)',
                                       grad_accum=8, num_steps=50000, save_interval=2500)
# LIBERO: 5k optimizer updates, effective batch 120 = 8 GPUs x batch 1 x 15 accumulation steps.
libero_fusion_train_cfg = _train_cfg(va_libero_train_cfg, 'Config: VA libero train (less fusion)',
                                     grad_accum=15, num_steps=5000, save_interval=1000)
robotwin_fusion_eval_cfg = _eval_cfg(va_robotwin_cfg, 'Config: VA robotwin eval (less fusion)')
libero_fusion_eval_cfg = _eval_cfg(va_libero_cfg, 'Config: VA libero eval (less fusion)')
