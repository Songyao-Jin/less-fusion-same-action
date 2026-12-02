import dataclasses
import json
import logging
import os
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms
import openpi.shared.normalize as _normalize

try:  # pulls in robocasa (GR00T data utils); only the RoboCasa/GR00T data configs need it
    import openpi.groot_utils.groot_openpi_dataset as _groot_openpi_dataset
except ImportError:
    _groot_openpi_dataset = None


def _apply_structural_prune(train_config: _config.TrainConfig, checkpoint_dir, is_pytorch: bool) -> _config.TrainConfig:
    """Deployment under early-layer fusion (Pi0Config.prefix_num_layers, PyTorch only). A truncated PyTorch checkpoint
    (deploy/truncate_checkpoint.py) carries structural_prune.json = {"prefix_num_layers": N} next to model.safetensors;
    PI05_PREFIX_LAYERS=N requests the same build from a full checkpoint. Both must agree with each other and with a
    value already set on the config."""
    marker = pathlib.Path(checkpoint_dir) / "structural_prune.json"
    n_file = int(json.loads(marker.read_text()).get("prefix_num_layers", 0)) if marker.exists() else 0
    n_env = int(os.environ.get("PI05_PREFIX_LAYERS", "0") or 0)
    n_cfg = int(getattr(train_config.model, "prefix_num_layers", 0) or 0)
    requested = {n for n in (n_file, n_env, n_cfg) if n > 0}
    if len(requested) > 1:
        raise ValueError(
            f"conflicting prefix depths: structural_prune.json={n_file}, PI05_PREFIX_LAYERS={n_env}, config={n_cfg}"
        )
    if requested and not is_pytorch:
        raise ValueError("prefix_num_layers (deployment under early-layer fusion) is implemented for PyTorch checkpoints only")
    if not requested or n_cfg:
        return train_config
    if not hasattr(train_config.model, "prefix_num_layers"):
        raise ValueError(f"prefix_num_layers is a Pi0Config field; the model config is {type(train_config.model).__name__}")
    n = requested.pop()
    logging.info("[deploy] prefix_num_layers=%d from %s", n, "structural_prune.json" if n_file else "PI05_PREFIX_LAYERS")
    return dataclasses.replace(train_config, model=dataclasses.replace(train_config.model, prefix_num_layers=n))


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
) -> _policy.Policy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. If not provided, the default
            kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
        pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda", "cuda:0").
                      If None and is_pytorch=True, will use "cuda" if available, otherwise "cpu".

    Note:
        The function automatically detects whether the model is PyTorch-based by checking for the
        presence of "model.safensors" in the checkpoint directory.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))

    # Check if this is a PyTorch model by looking for model.safetensors
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)
    train_config = _apply_structural_prune(train_config, checkpoint_dir, is_pytorch)
    fusion_spec = None
    if is_pytorch:
        # The checkpoint carries its fusion pattern (fusion.json, written by scripts/train_pytorch.py): resolve it before
        # the model is built, so PI0Pytorch sees the recorded pattern (PI05_FUSION* are optional and must agree).
        from openpi.models_pytorch import fusion_mask as _fusion_mask   # lazy: the JAX path stays torch-free

        fusion_spec, fusion_source = _fusion_mask.resolve_checkpoint_spec(checkpoint_dir)
        _fusion_mask.check_prefix_against_spec(
            fusion_spec, fusion_source, int(getattr(train_config.model, "prefix_num_layers", 0) or 0), f"{checkpoint_dir}/"
        )
    elif (pathlib.Path(checkpoint_dir) / "fusion.json").exists():
        logging.info("[fusion] fusion.json ignored: the fusion mask is implemented for PyTorch checkpoints only")

    logging.info("Loading model...")
    if is_pytorch:
        model = train_config.model.load_pytorch(train_config, weight_path)
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
        # Pin the resolved pattern on this model: a later create_trained_policy in the same process (another checkpoint,
        # another record) must not change the mask this policy runs under.
        model._fusion_spec = fusion_spec
    else:
        model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        
        # Soroush: change this code to load norm stats from files instead
        if data_config.asset_id is None:
            # norm stats are assumed to be located in checkpoint assets folder
            norm_stats = _normalize.load(checkpoint_dir / "assets")
            logging.info(f"Loaded norm stats from {str(checkpoint_dir / 'assets')}")
            # data_dirs = data_config.data_dirs
            # if len(data_dirs) == 1:
            #     d = data_dirs[0]
            #     norm_stats = _groot_openpi_dataset._load_norm_stats_from_groot_dataset(d)
            #     logging.info(f"Loaded norm stats from local data dir: {d}")
            # else:
            #     norm_stats = _groot_openpi_dataset._load_norm_stats_from_groot_mixture_dataset(data_dirs)
            #     logging.info(f"Loaded combined norm stats from {len(data_dirs)} data dirs")
        else:
            norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    # Determine the device to use for PyTorch models
    if is_pytorch and pytorch_device is None:
        try:
            import torch

            pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            pytorch_device = "cpu"

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        is_pytorch=is_pytorch,
        pytorch_device=pytorch_device if is_pytorch else None,
    )
