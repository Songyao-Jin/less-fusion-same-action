#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
"""lerobot_train.py plus the forward-time fusion mask of "Less Fusion, Same Action".

Usage: the arguments of lerobot_train.py, preceded by
    [--fusion {auto,dense,early,random}] [--fusion_layers N] [--random_seed S]
which are consumed here before draccus parses the rest. The mask is installed on the policy right after it is
created and before DDP wrapping (lerobot.policies.InternVLA_A1_3B.fusion_mask.install_training_mask); everything
else is lerobot_train.py. --fusion dense trains like lerobot_train.py (the only other difference is the PYTORCH_CUDA_ALLOC_CONF default set below).

The pattern is recorded in every checkpoint (QwenA1Config.fusion / fusion_layers / random_seed in config.json and
train_config.json), so a checkpoint carries its own pattern:
  * --fusion auto (default) inherits the record of the checkpoint the run starts from (--policy.pretrained_path /
    --policy.path), dense when it has none; on --resume it is the record of the run being resumed.
  * an explicit --fusion wins when a new run starts from an init checkpoint (training the early arm from a dense init is
    the normal recipe) and must agree with the record on --resume (a different pattern is refused).
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# Every rank keeps a CUDA context on GPU 0, so GPU 0 has less headroom than the other GPUs; under the mask the default
# allocator could fall into a per-step cudaFree/cudaMalloc cycle there that stalled all ranks. expandable_segments
# removes that failure mode. It has to be set before the caching allocator initialises; an explicit value wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from contextlib import nullcontext
from pprint import pformat
from typing import Any

import torch
import multiprocessing as mp
from accelerate import Accelerator
from accelerate.utils import send_to_device
from termcolor import colored
from torch.optim import Optimizer

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.sampler import MultiLeRobotWeightedSampler
from lerobot.datasets.utils import cycle
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.InternVLA_A1_3B.fusion_mask import FusionSpec, fusion_fields_of_mapping, install_training_mask, same_pattern
from lerobot.policies.factory import make_policy
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.rl.wandb_utils import WandBLogger
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker, format_time
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    get_step_identifier,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.utils.utils import (
    format_big_number,
    has_method,
    init_logging,
    gather_object, 
)


def update_policy(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    batch: Any,
    optimizer: Optimizer,
    grad_clip_norm: float,
    accelerator: Accelerator,
    lr_scheduler=None,
    lock=None,
) -> tuple[MetricsTracker, dict]:
    """
    Performs a single training step to update the policy's weights.

    This function executes the forward and backward passes, clips gradients, and steps the optimizer and
    learning rate scheduler. Accelerator handles mixed-precision training automatically.

    Args:
        train_metrics: A MetricsTracker instance to record training statistics.
        policy: The policy model to be trained.
        batch: A batch of training data.
        optimizer: The optimizer used to update the policy's parameters.
        grad_clip_norm: The maximum norm for gradient clipping.
        accelerator: The Accelerator instance for distributed training and mixed precision.
        lr_scheduler: An optional learning rate scheduler.
        lock: An optional lock for thread-safe optimizer updates.

    Returns:
        A tuple containing:
        - The updated MetricsTracker with new statistics for this step.
        - A dictionary of outputs from the policy's forward pass, for logging purposes.
    """
    start_time = time.perf_counter()
    policy.train()

    # Let accelerator handle mixed precision
    with accelerator.autocast():
        loss, output_dict = policy.forward(batch)

    # Use accelerator's backward method
    accelerator.backward(loss)

    # Clip gradients if specified
    if grad_clip_norm > 0:
        grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), float("inf"), error_if_nonfinite=False
        )

    # Optimizer step
    with lock if lock is not None else nullcontext():
        optimizer.step()

    optimizer.zero_grad()

    # Step through pytorch scheduler at every batch instead of epoch
    if lr_scheduler is not None:
        lr_scheduler.step()

    # Update internal buffers if policy has update method
    if has_method(accelerator.unwrap_model(policy, keep_fp32_wrapper=True), "update"):
        accelerator.unwrap_model(policy, keep_fp32_wrapper=True).update()

    train_metrics.loss = loss.item()
    if "loss_action" in output_dict:
        train_metrics.loss_action = output_dict["loss_action"]
    if "loss_gen" in output_dict:
        train_metrics.loss_gen = output_dict["loss_gen"]
    train_metrics.grad_norm = grad_norm.item()
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time
    return train_metrics, output_dict


@parser.wrap()
def train(cfg: TrainPipelineConfig, accelerator: Accelerator | None = None):
    """
    Main function to train a policy.

    This function orchestrates the entire training pipeline, including:
    - Setting up logging, seeding, and device configuration.
    - Creating the dataset, evaluation environment (if applicable), policy, and optimizer.
    - Handling resumption from a checkpoint.
    - Running the main training loop, which involves fetching data batches and calling `update_policy`.
    - Periodically logging metrics, saving model checkpoints, and evaluating the policy.
    - Pushing the final trained model to the Hugging Face Hub if configured.

    Args:
        cfg: A `TrainPipelineConfig` object containing all training configurations.
        accelerator: Optional Accelerator instance. If None, one will be created automatically.
    """
    # mp.set_start_method("spawn", force=True)
    cfg.validate()

    # Create Accelerator if not provided
    # It will automatically detect if running in distributed mode or single-process mode
    # We set step_scheduler_with_optimizer=False to prevent accelerate from adjusting the lr_scheduler steps based on the num_processes
    # We set find_unused_parameters=True to handle models with conditional computation
    if accelerator is None:
        from accelerate.utils import DistributedDataParallelKwargs

        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        accelerator = Accelerator(step_scheduler_with_optimizer=False, kwargs_handlers=[ddp_kwargs])

    init_logging(accelerator=accelerator)

    # Determine if this is the main process (for logging and checkpointing)
    # When using accelerate, only the main process should log to avoid duplicate outputs
    is_main_process = accelerator.is_main_process

    # ---- Fusion pattern: decided here and written into cfg.policy, which every checkpoint's config.json is saved from ----
    fusion_spec = apply_fusion_args(cfg, _fusion_args, log=logging.info if is_main_process else (lambda _msg: None))

    # Only log on main process
    if is_main_process:
        logging.info(pformat(cfg.to_dict()))

    # Initialize wandb only on main process
    if cfg.wandb.enable and cfg.wandb.project and is_main_process:
        wandb_logger = WandBLogger(cfg)
    else:
        wandb_logger = None
        if is_main_process:
            logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    if cfg.seed is not None:
        set_seed(cfg.seed, accelerator=accelerator)

    # Use accelerator's device
    device = accelerator.device
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # Dataset loading synchronization: main process downloads first to avoid race conditions
    if is_main_process:
        logging.info("Creating dataset")
        dataset, data_stats = make_dataset(cfg)
    
    accelerator.wait_for_everyone()

    # Now all other processes can safely load the dataset
    if not is_main_process:
        dataset, data_stats = make_dataset(cfg)
    
    accelerator.wait_for_everyone()

    if accelerator.num_processes>1:
        all_data_stats = gather_object(data_stats, accelerator)
    else:
        all_data_stats = [data_stats]

    if is_main_process:
        merged_data_stats = {}
        for rank_stats in all_data_stats:
            merged_data_stats.update(rank_stats)
        data_stats = merged_data_stats
    else:
        data_stats = None

    if is_main_process:
        logging.info("Creating policy")
    policy = make_policy(
        cfg=cfg.policy,
    )

    # ---- Fusion mask: installed on the unwrapped policy, before DDP ----
    install_training_mask(policy, fusion_spec, log=logging.info if is_main_process else (lambda _msg: None))

    # Wait for all processes to finish policy creation before continuing
    accelerator.wait_for_everyone()

    if is_main_process:
        logging.info("Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)

    step = 0  # number of policy updates (forward + backward + optim)

    if cfg.resume:
        step, optimizer, lr_scheduler = load_training_state(cfg.checkpoint_path, optimizer, lr_scheduler)
    
    if cfg.dataset.dist_loading and accelerator.num_processes<=1:
        raise ValueError("dist_loading is not supported when num_processes is 1")

    if cfg.dataset.dist_loading:
        num_frames = sum(gather_object(dataset.num_frames, accelerator))
        num_episodes = sum(gather_object(dataset.num_episodes, accelerator))
    else:
        num_frames = dataset.num_frames
        num_episodes = dataset.num_episodes
    num_processes = accelerator.num_processes
    effective_bs = cfg.batch_size * num_processes

    if is_main_process:
        logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")
        logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
        logging.info(f"\033[91m\033[1mnum_frames={num_frames} ({format_big_number(num_frames)})\033[0m")
        logging.info(f"\033[91m\033[1mnum_episodes={num_episodes} ({format_big_number(num_episodes)})\033[0m")
        logging.info(f"Effective batch size: {cfg.batch_size} x {num_processes} = {effective_bs}")
        logging.info(f"policy info:\n{policy}")

    # create dataloader for offline training
    if not cfg.dataset.streaming and hasattr(dataset, "dataset_weights") and dataset.dataset_weights is not None:
        shuffle = False
        sampler = MultiLeRobotWeightedSampler(dataset=dataset)
        num_workers = cfg.num_workers
        prefetch_factor = 2 if cfg.num_workers > 0 else None
    elif cfg.dataset.streaming:
        shuffle = False
        sampler = None
        num_workers = 1
        prefetch_factor = 4
    else:
        shuffle = True
        sampler = None
        num_workers = cfg.num_workers
        prefetch_factor = 2 if cfg.num_workers > 0 else None

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=num_workers, 
        batch_size=cfg.batch_size,
        shuffle=shuffle and not cfg.dataset.streaming,
        sampler=sampler,
        pin_memory=device.type == "cuda",
        drop_last=False,
        prefetch_factor=prefetch_factor,
    )

    # Prepare everything with accelerator
    accelerator.wait_for_everyone()
    if cfg.dataset.dist_loading:
        policy, optimizer, lr_scheduler = accelerator.prepare(
            policy, optimizer, lr_scheduler
        )
    else:
        policy, optimizer, dataloader, lr_scheduler = accelerator.prepare(
            policy, optimizer, dataloader, lr_scheduler
        )
    dl_iter = cycle(dataloader)

    policy.train()

    if cfg.policy.type in ["a1", "qwena1"]:
        train_metrics = {
            "loss": AverageMeter("loss", ":.3f"),
            "loss_action": AverageMeter("loss_action", ":.3f"),
            "loss_gen": AverageMeter("loss_gen", ":.3f"),
            "grad_norm": AverageMeter("grdn", ":.3f"),
            "lr": AverageMeter("lr", ":0.1e"),
            "update_s": AverageMeter("updt_s", ":.3f"),
            "dataloading_s": AverageMeter("data_s", ":.3f"),
        }
    else:
        train_metrics = {
            "loss": AverageMeter("loss", ":.3f"),
            "grad_norm": AverageMeter("grdn", ":.3f"),
            "lr": AverageMeter("lr", ":0.1e"),
            "update_s": AverageMeter("updt_s", ":.3f"),
            "dataloading_s": AverageMeter("data_s", ":.3f"),
        }
        

    # Use effective batch size for proper epoch calculation in distributed training
    effective_batch_size = cfg.batch_size * accelerator.num_processes
    train_tracker = MetricsTracker(
        effective_batch_size,
        num_frames,
        num_episodes,
        train_metrics,
        initial_step=step,
        accelerator=accelerator,
    )

    if is_main_process:
        logging.info("Start offline training on a fixed dataset")
        training_start_time = time.perf_counter()
    
    for _ in range(step, cfg.steps):
        start_time = time.perf_counter()
        batch = next(dl_iter)
        if cfg.dataset.dist_loading:
            batch = send_to_device(batch, accelerator.device, non_blocking=True)
        train_tracker.dataloading_s = time.perf_counter() - start_time

        train_tracker, output_dict = update_policy(
            train_tracker,
            policy,
            batch,
            optimizer,
            cfg.optimizer.grad_clip_norm,
            accelerator=accelerator,
            lr_scheduler=lr_scheduler,
        )

        # Note: eval and checkpoint happens *after* the `step`th training update has completed, so we
        # increment `step` here.
        step += 1
        train_tracker.step()
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0 and is_main_process
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps

        if is_log_step:
            avg_update_time = train_tracker.update_s.avg if hasattr(train_tracker.update_s, 'avg') else train_tracker.update_s.val
            steps_per_second = 1.0 / avg_update_time if avg_update_time > 0 else 0
            
            elapsed_time = time.perf_counter() - training_start_time if training_start_time else 0
            remaining_steps = cfg.steps - step
            estimated_remaining_time = remaining_steps * avg_update_time if avg_update_time > 0 else 0
            
            elapsed_str = format_time(elapsed_time)
            remaining_str = format_time(estimated_remaining_time)

            logging.info(f" \033[92m\033[1m{elapsed_str} << {remaining_str}\033[0m | \033[96m\033[1m{steps_per_second:.2f} iters/s\033[0m | {train_tracker}")
            if wandb_logger:
                wandb_log_dict = train_tracker.to_dict()
                if output_dict:
                    wandb_log_dict.update(output_dict)
                wandb_logger.log_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        if cfg.save_checkpoint and is_saving_step:
            if is_main_process:
                logging.info(f"Checkpoint policy after step {step}")
                checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
                logging.info(colored("Checkpoint saved at:", "cyan", attrs=["bold"]) + f" {checkpoint_dir}")
                save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=step,
                    cfg=cfg,
                    policy=accelerator.unwrap_model(policy),
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    data_stats=data_stats, 
                )
                update_last_checkpoint(checkpoint_dir)
                if wandb_logger:
                    wandb_logger.log_policy(checkpoint_dir)

            accelerator.wait_for_everyone()

    if is_main_process:
        logging.info("End of training")

        if cfg.policy.push_to_hub:
            unwrapped_policy = accelerator.unwrap_model(policy)
            unwrapped_policy.push_model_to_hub(cfg)

    # Properly clean up the distributed process group
    accelerator.wait_for_everyone()
    accelerator.end_training()


# Set by main() before train() runs (draccus owns the remaining command line).
_fusion_args: argparse.Namespace = argparse.Namespace(fusion="auto", fusion_layers=None, random_seed=None)

# The record is QwenA1Config's own fields, so draccus would also accept them as --policy.* overrides; the wrapper owns
# the pattern (install + record in one place), so those are refused in favour of --fusion.
FUSION_OVERRIDES = ("--policy.fusion", "--policy.fusion_layers", "--policy.random_seed")


def parse_fusion_args(argv=None) -> argparse.Namespace:
    """Take --fusion / --fusion_layers / --random_seed out of sys.argv; draccus parses what remains."""
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--fusion", default="auto", choices=["auto", "dense", "early", "random"],
                   help="auto: the record of the checkpoint the run starts from (dense if none)")
    p.add_argument("--fusion_layers", type=int, default=None, help="early: layers >= N lose cross-expert attention (default 14)")
    p.add_argument("--random_seed", type=int, default=None, help="random: seed of the mask (default 42)")
    args, remaining = p.parse_known_args(argv)
    if argv is None:
        sys.argv = [sys.argv[0]] + remaining
    return args


def _checkpoint_config(path_or_repo) -> tuple[dict | None, str]:
    """Raw config.json of a local pretrained_model dir or of a Hub repo id (only config.json is downloaded). The policy
    loader never reads it when --policy.pretrained_path is used (make_policy passes cfg.policy as the config)."""
    p = Path(str(path_or_repo)).expanduser()
    if p.is_dir():
        f = p / "config.json"
        return (json.loads(f.read_text()) if f.exists() else None), str(f)
    try:
        from huggingface_hub import hf_hub_download

        f = hf_hub_download(repo_id=str(path_or_repo), filename="config.json")   # lock-protected: safe on every rank
    except Exception as e:  # offline and not cached, or not a repo id (make_policy reports the latter itself)
        return None, f"{path_or_repo} (config.json not readable: {type(e).__name__})"
    return json.loads(Path(f).read_text()), f"{path_or_repo}/config.json"


def apply_fusion_args(cfg, fargs: argparse.Namespace, log=print, argv=None) -> FusionSpec:
    """Decide the run's pattern, write it into cfg.policy (= policy.config, saved into every checkpoint) and return it.

    Priority: an explicit --fusion; else the record of the checkpoint the run starts from (cfg.policy.pretrained_path,
    i.e. the resumed checkpoint on --resume, the init checkpoint otherwise); else dense. On --resume an explicit pattern
    must agree with the record (same run); from an init checkpoint the explicit pattern wins (new run).
    """
    pol = cfg.policy
    if not hasattr(pol, "validate_fusion"):
        raise ValueError(f"the fusion mask is implemented for --policy.type=qwena1 only (got {type(pol).__name__})")
    argv = sys.argv[1:] if argv is None else argv
    overrides = [a for a in argv if a.split("=", 1)[0] in FUSION_OVERRIDES]
    if overrides:
        raise ValueError(f"give the pattern with --fusion / --fusion_layers / --random_seed, not {overrides}")
    explicit = fargs.fusion != "auto"
    if not explicit and (fargs.fusion_layers is not None or fargs.random_seed is not None):
        raise ValueError("--fusion_layers / --random_seed are only read with an explicit --fusion early / random")
    requested = None
    if explicit:
        if fargs.fusion != "early" and fargs.fusion_layers is not None:
            log(f"[fusion] note: --fusion_layers is not used by --fusion {fargs.fusion}")
        if fargs.fusion != "random" and fargs.random_seed is not None:
            log(f"[fusion] note: --random_seed is not used by --fusion {fargs.fusion}")
        layers = fargs.fusion_layers if (fargs.fusion == "early" and fargs.fusion_layers is not None) else 14
        seed = fargs.random_seed if (fargs.fusion == "random" and fargs.random_seed is not None) else 42
        requested = FusionSpec(fargs.fusion, layers, seed)

    if pol.pretrained_path:
        init_cfg, where = _checkpoint_config(pol.pretrained_path)
        if init_cfg is None and "not readable" in where:
            if requested is None and not cfg.resume:
                # auto must not fall back to dense when the record is merely unreachable (offline, no cache, a transient
                # Hub error): every rank would decide on its own, and a sparse init would silently be trained dense.
                raise ValueError(f"[fusion] {where}: --fusion auto needs the init checkpoint's record; pass --fusion "
                                 f"explicitly or make its config.json reachable (network / Hugging Face cache)")
            log(f"[fusion] WARNING: {where}; the record of the init checkpoint is not used")
        recorded = fusion_fields_of_mapping(init_cfg, where) if init_cfg else None
    else:
        recorded, where = None, "no init checkpoint"

    if cfg.resume:
        if recorded is None:
            if requested is None:
                raise ValueError(
                    f"[fusion] resuming a run whose checkpoint has no fusion record ({where}, written before the fields "
                    f"existed): pass --fusion explicitly (the pattern the run was started with) so the resumed checkpoints record it"
                )
            spec, source = requested, "--fusion (the resumed checkpoint has no record)"
        else:
            if requested is not None and not same_pattern(requested, recorded):
                raise ValueError(
                    f"[fusion] resume mismatch: {where} records {recorded.describe()} but --fusion asks for "
                    f"{requested.describe()}; a run keeps its pattern (drop --fusion, or start a new run from this checkpoint)"
                )
            spec, source = recorded, f"resumed run ({where})"
    elif requested is not None:
        spec, source = requested, "--fusion"
        if recorded is not None and not same_pattern(requested, recorded):
            log(f"[fusion] init {where} records {recorded.describe()}; this run trains under {requested.describe()}")
    elif recorded is not None:
        spec, source = recorded, f"inherited from {where}"
    else:
        spec, source = FusionSpec(pol.fusion, pol.fusion_layers, pol.random_seed), f"defaults ({where} has no record)"

    pol.fusion, pol.fusion_layers, pol.random_seed = spec.mode, spec.fusion_layers, spec.seed
    pol.validate_fusion()   # a dataclass does not re-validate on assignment
    log(f"[fusion] {spec.describe()} ({source}); recorded in config.json / train_config.json of every checkpoint")
    return spec


def main():
    global _fusion_args
    _fusion_args = parse_fusion_args()
    register_third_party_plugins()
    train()


if __name__ == "__main__":
    main()
