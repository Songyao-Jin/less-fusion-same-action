#!/usr/bin/env python
"""RoboTwin 2.0 evaluation of InternVLA-A1 under a fusion pattern ("Less Fusion, Same Action").

Loads the policy once, re-applies the fusion mask the checkpoint was trained with and iterates over (task_config,
task_idx) pairs with the rollout protocol of evaluation/RoboTwin/inference.py (100 episodes per task by default,
instruction_type unseen, 30 of the 50 predicted actions executed per chunk). Results go to results.jsonl (one line per
pair, resumable), crashed pairs to errors.jsonl (retried on resume), the aggregate to summary.json. Run from
third_party/RoboTwin, as eval_pool.sh does.

The pattern comes from the checkpoint: --args.fusion auto (default) reads the fusion / fusion_layers / random_seed
record of its config.json (lerobot.policies.InternVLA_A1_3B.fusion_mask.resolve_eval_spec). An explicit
--args.fusion dense | early | random is optional and must agree with the record; a checkpoint without the record (written
before the fields existed) is evaluated dense by default or under the flags given. A deployment checkpoint
(deploy/truncate_checkpoint.py; backbone_num_layers in its config.json) needs no flag: the early-layer fusion is built
into the model and no mask is installed.
"""
import json
import sys
import os
import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import imageio
import numpy as np
import torch
import tyro

# ---------------------------------------------------------------------------
# Reuse from the standard inference script (it imports the RoboTwin world: run inside third_party/RoboTwin)
# ---------------------------------------------------------------------------
from inference import (
    TASK_NAMES,
    build_task_args,
    class_decorator,
)

from envs.utils.create_actor import UnStableError
from generate_episode_instructions import generate_episode_descriptions
from lerobot.utils.constants import OBS_IMAGES

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_eval_results import aggregate_and_write  # noqa: E402

_COMMON_DIR = str(Path(__file__).resolve().parents[2] / "evaluation" / "common")
if _COMMON_DIR not in sys.path:
    sys.path.insert(0, _COMMON_DIR)
from a1_eval_utils import (  # noqa: E402
    build_policy_and_transforms,
    parse_task_pairs,
    resolve_ckpt_dir,
)
from lerobot.policies.InternVLA_A1_3B.fusion_mask import (  # noqa: E402
    FusionSpec,
    fusion_meta_fields,
    install_eval_mask,
    resolve_eval_spec,
    uninstall_eval_mask,
)


@dataclass
class InferenceArgs:
    """Configuration for the full RoboTwin evaluation."""

    # ---- Checkpoint & fusion pattern ----
    ckpt_path: str = ""
    fusion: str = "auto"           # auto: the pattern recorded in the checkpoint's config.json (dense if it has none);
                                   # dense | early | random: optional explicit pattern, must agree with the record
    fusion_layers: int = 14        # early (explicit only): layers >= fusion_layers lose cross-expert attention
    random_seed: int = 42          # random (explicit only): seed of the mask

    # ---- Task selection ----
    task_configs: tuple[str, ...] = ("demo_clean", "demo_randomized")
    task_indices: tuple[int, ...] = tuple(range(len(TASK_NAMES)))
    test_num: int = 100
    # Explicit (config, idx) pairs, comma-separated, e.g. "clean:0,clean:1,rand:5" (clean/rand expand to
    # demo_clean/demo_randomized). When non-empty, overrides task_configs x task_indices.
    task_pairs: str = ""

    # ---- Output ----
    output_root: Path = Path("evaluation/RoboTwin/output")
    run_tag: str = ""

    # ---- Resume: reuse this run directory and skip (task_config, task_idx) pairs already in results.jsonl ----
    resume_dir: str = ""

    # ---- Rollout knobs (the protocol of evaluation/RoboTwin/inference.py) ----
    instruction_type: str = "unseen"
    seed: int = 0
    stats_key: str = "aloha"
    resize_size: int = 224
    image_history_interval: int = 15
    action_mode: str = "delta"
    dtype: str = "float32"
    fps: int = 30
    decode_image_flag: bool = False
    debug: bool = False
    log_level: str = "WARNING"
    infer_horizon: int = 30
    action_horizon_size: int = 50
    robot_type: tuple[int, ...] = (6, 1, 6, 1)


# ---------------------------------------------------------------------------
# Per-task rollout loop (the rollout protocol of evaluation/RoboTwin/inference.py)
# ---------------------------------------------------------------------------

def run_task_rollouts(
    args: InferenceArgs,
    policy,
    input_transforms,
    unnormalize_fn,
    task_config: str,
    task_idx: int,
    video_dir: Path,
    dtype: torch.dtype,
) -> tuple[int, int]:
    """Run `test_num` rollouts for a single (task_config, task_idx).

    Returns (suc, test_num_actual). Videos are written into video_dir.
    """
    task_name = TASK_NAMES[task_idx]
    task_args = build_task_args(task_config, task_name)
    TASK_ENV = class_decorator(task_args["task_name"])

    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0
    expert_check = True

    now_id = 0
    succ_seed = 0
    seed = args.seed
    st_seed = 100000 * (1 + seed)
    now_seed = st_seed
    test_num = args.test_num
    clear_cache_freq = task_args["clear_cache_freq"]
    task_args["eval_mode"] = True
    succ_seeds = list(range(st_seed, st_seed * 2))

    video_dir.mkdir(parents=True, exist_ok=True)

    while succ_seed < test_num:
        render_freq = task_args["render_freq"]
        task_args["render_freq"] = 0

        if expert_check:
            try:
                TASK_ENV.setup_demo(
                    now_ep_num=now_id,
                    seed=succ_seeds[now_seed - st_seed],
                    is_test=True,
                    **task_args,
                )
                episode_info = TASK_ENV.play_once()
                TASK_ENV.close_env()
            except (UnStableError, Exception):
                TASK_ENV.close_env()
                now_seed += 1
                task_args["render_freq"] = render_freq
                continue

        if (not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success()):
            succ_seed += 1
        else:
            now_seed += 1
            task_args["render_freq"] = render_freq
            continue

        task_args["render_freq"] = render_freq

        TASK_ENV.setup_demo(
            now_ep_num=now_id,
            seed=succ_seeds[now_seed - st_seed],
            is_test=True,
            **task_args,
        )
        episode_info_list = [episode_info["info"]]
        results = generate_episode_descriptions(task_name, episode_info_list, test_num)
        instruction = np.random.choice(results[0][args.instruction_type])
        TASK_ENV.set_instruction(instruction=instruction)

        succ = False
        policy.reset()
        action_plan: deque = deque([], maxlen=args.action_horizon_size)
        replay_images: list = []
        head_color_list: list = []
        left_wrist_color_list: list = []
        right_wrist_color_list: list = []
        image_history_interval = args.image_history_interval
        action_dim = sum(args.robot_type)
        left_gripper_idx = sum(args.robot_type[0:2]) - 1
        right_gripper_idx = sum(args.robot_type[0:4]) - 1

        while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
            observation = TASK_ENV.get_obs()
            img = observation["observation"]["head_camera"]["rgb"]
            replay_images.append(img.copy())

            if len(action_plan) <= image_history_interval:
                left_wrist_img = observation["observation"]["left_camera"]["rgb"]
                right_wrist_img = observation["observation"]["right_camera"]["rgb"]

                head_color_list.append(
                    torch.as_tensor(img).contiguous().cuda().to(dtype) / 255.0
                )
                left_wrist_color_list.append(
                    torch.as_tensor(left_wrist_img).contiguous().cuda().to(dtype) / 255.0
                )
                right_wrist_color_list.append(
                    torch.as_tensor(right_wrist_img).contiguous().cuda().to(dtype) / 255.0
                )

                while len(head_color_list) > image_history_interval + 1:
                    head_color_list.pop(0)
                    left_wrist_color_list.pop(0)
                    right_wrist_color_list.pop(0)

                past_idx = max(len(head_color_list) - image_history_interval - 1, 0)
                image_head_with_history = torch.stack(
                    [head_color_list[past_idx], head_color_list[-1]], dim=0
                )
                image_hand_left_with_history = torch.stack(
                    [left_wrist_color_list[past_idx], left_wrist_color_list[-1]], dim=0
                )
                image_hand_right_with_history = torch.stack(
                    [right_wrist_color_list[past_idx], right_wrist_color_list[-1]], dim=0
                )

            if not action_plan:
                init_action = (
                    torch.as_tensor(observation["joint_action"]["vector"][None])
                    .contiguous()
                    .cuda()
                )
                state = torch.from_numpy(observation["joint_action"]["vector"]).float().cuda()
                task = TASK_ENV.get_instruction()

                sample = {
                    f"{OBS_IMAGES}.image0": image_head_with_history,
                    f"{OBS_IMAGES}.image1": image_hand_left_with_history,
                    f"{OBS_IMAGES}.image2": image_hand_right_with_history,
                    "observation.state": state,
                    "task": task,
                }
                for key in sample.keys():
                    if OBS_IMAGES in key and "mask" not in key:
                        image = sample[key].permute(0, 3, 1, 2)
                        sample[key] = image

                sample = input_transforms(sample)

                inputs = {}
                for key in sample.keys():
                    if key == "task":
                        inputs[key] = [sample[key]]
                    elif sample[key].dtype == torch.int64:
                        inputs[key] = sample[key][None].cuda()
                    else:
                        inputs[key] = sample[key][None].cuda().to(dtype=dtype)

                inputs.update({
                    f"{OBS_IMAGES}.image0_mask": torch.tensor([True]).cuda(),
                    f"{OBS_IMAGES}.image1_mask": torch.tensor([True]).cuda(),
                    f"{OBS_IMAGES}.image2_mask": torch.tensor([True]).cuda(),
                })

                def _forward():
                    with torch.no_grad():
                        return policy.predict_action_chunk(
                            inputs, decode_image=args.decode_image_flag
                        )

                action_pred, _ = _forward()

                action_pred = action_pred[0, : args.infer_horizon, :action_dim]
                action_pred = unnormalize_fn({"action": action_pred})["action"]

                if args.action_mode == "delta":
                    init_action[:, left_gripper_idx] = 0.0
                    init_action[:, right_gripper_idx] = 0.0
                    action_pred += init_action
                action_plan.extend(action_pred.cpu().numpy())

            action = action_plan.popleft()
            action[left_gripper_idx] = 0 if action[left_gripper_idx] < 0.5 else 1
            action[right_gripper_idx] = 0 if action[right_gripper_idx] < 0.5 else 1
            TASK_ENV.take_action(action, action_type="qpos")

            if TASK_ENV.eval_success:
                succ = True
                break

        if succ:
            TASK_ENV.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        suffix = "success" if succ else "failure"
        imageio.mimwrite(
            video_dir / f"{suffix}_{succ_seed}.mp4",
            replay_images,
            fps=args.fps,
        )

        now_id += 1
        TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()

        TASK_ENV.test_num += 1

        print(
            f"\033[93m{task_name}\033[0m |  "
            f"\033[92m{task_config}\033[0m \033[0m\n"
            f"Success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => "
            f"\033[95m{round(TASK_ENV.suc / TASK_ENV.test_num * 100, 1)}%\033[0m, "
            f"current seed: \033[90m{now_seed}\033[0m\n"
        )
        now_seed += 1

    return TASK_ENV.suc, TASK_ENV.test_num


# ---------------------------------------------------------------------------
# Main entry: load policy once, loop over tasks
# ---------------------------------------------------------------------------

def main(args: InferenceArgs):
    log_level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
    }
    log_level = log_level_map.get(args.log_level.upper(), logging.INFO)
    if args.debug:
        log_level = logging.DEBUG
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        force=True,
    )
    logging.getLogger("curobo").setLevel(logging.WARNING)

    if not args.ckpt_path:
        raise ValueError("Must provide --args.ckpt_path")
    ckpt_dir = resolve_ckpt_dir(args.ckpt_path)
    requested = None if args.fusion == "auto" else FusionSpec(args.fusion, args.fusion_layers, args.random_seed)  # typo fails fast
    spec, fusion_source = resolve_eval_spec(requested, ckpt_dir)   # record vs flags; a deployment checkpoint refuses random / other N
    print(f"[fusion] {spec.describe()} (source: {fusion_source}; --args.fusion {args.fusion})", flush=True)
    if requested is None and (args.fusion_layers != 14 or args.random_seed != 42):
        print("[fusion] note: --args.fusion_layers / --args.random_seed are only read with an explicit --args.fusion", flush=True)

    # ---- Run directory (fresh or resumed) ----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    done_keys: set[tuple[str, int]] = set()
    if args.resume_dir:
        run_dir = Path(args.resume_dir).resolve()
        if not run_dir.is_dir():
            raise ValueError(f"--args.resume_dir does not exist: {run_dir}")
        results_path = run_dir / "results.jsonl"
        summary_path = run_dir / "summary.json"
        if results_path.exists():
            with open(results_path) as rf:
                for ln_no, line in enumerate(rf, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError as e:
                        print(f"WARN: skipping corrupt line {ln_no} in {results_path}: {e}")
                        continue
                    if entry.get("error") or int(entry.get("test_num", 0)) <= 0:
                        continue   # a crashed pair recorded by an older version: retry it
                    done_keys.add((entry["task_config"], int(entry["task_idx"])))
        print(f"RESUME: reusing {run_dir} ({len(done_keys)} entries already done)")
    else:
        run_name = f"eval_full_{timestamp}"
        if args.run_tag:
            run_name += f"_{args.run_tag}"
        run_dir = args.output_root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        results_path = run_dir / "results.jsonl"
        summary_path = run_dir / "summary.json"
    print(f"Run directory: {run_dir}")

    # ---- Load policy once ----
    print("=" * 80)
    print(f"Loading policy from {args.ckpt_path}")
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    policy, input_transforms, unnormalize_fn = build_policy_and_transforms(
        args.ckpt_path, args.stats_key, args.resize_size, dtype
    )

    # ---- Install the fusion mask once (pattern resolved above from the checkpoint's record / the flags) ----
    install = install_eval_mask(policy, spec)
    print("=" * 80)

    # ---- Meta file (for reproducibility) ----
    meta = {
        "meta_version": 4,
        "timestamp": timestamp,
        "ckpt_path": str(args.ckpt_path),
        "fusion_flag": args.fusion,
        "task_configs": list(args.task_configs),
        "task_indices": list(args.task_indices),
        "test_num": args.test_num,
        "instruction_type": args.instruction_type,
        "seed": args.seed,
        "infer_horizon": args.infer_horizon,
        "action_horizon_size": args.action_horizon_size,
    }
    meta.update(fusion_meta_fields(install, source=fusion_source))
    meta_name = f"run_meta_resume_{timestamp}.json" if args.resume_dir else "run_meta.json"
    with open(run_dir / meta_name, "w") as f:
        json.dump(meta, f, indent=2)

    # ---- Iterate ----
    if args.task_pairs:
        iter_pairs = parse_task_pairs(args.task_pairs)
    else:
        iter_pairs = [(c, i) for c in args.task_configs for i in args.task_indices]
    total_jobs = len(iter_pairs)
    job_i = 0
    errors_path = run_dir / "errors.jsonl"
    with open(results_path, "a", buffering=1) as results_f, open(errors_path, "a", buffering=1) as errors_f:
        for task_config, task_idx in iter_pairs:
            job_i += 1
            task_name = TASK_NAMES[task_idx]
            print("\n" + "#" * 80)
            print(f"[{job_i}/{total_jobs}] task_config={task_config}  task_idx={task_idx}  task_name={task_name}")
            print("#" * 80)

            if (task_config, task_idx) in done_keys:
                print(f"  [skip] ({task_config}, {task_idx}) already in results.jsonl")
                continue

            task_video_dir = run_dir / task_config / f"{task_idx:02d}_{task_name}"

            # On resume, a task directory left by a killed worker is moved aside so the rerun starts clean.
            if args.resume_dir and task_video_dir.exists() and any(task_video_dir.iterdir()):
                orphan_dir = task_video_dir.parent / f"{task_video_dir.name}_orphan_{timestamp}"
                task_video_dir.rename(orphan_dir)
                print(f"  [orphan] moved {task_video_dir.name}/ -> {orphan_dir.name}/")

            try:
                suc, n = run_task_rollouts(
                    args, policy, input_transforms, unnormalize_fn,
                    task_config, task_idx, task_video_dir, dtype,
                )
                entry = {
                    "task_config": task_config,
                    "task_idx": task_idx,
                    "task_name": task_name,
                    "suc": int(suc),
                    "test_num": int(n),
                    "success_rate": (suc / n) if n > 0 else 0.0,
                }
            except Exception as e:
                # A crashed pair goes to errors.jsonl, not results.jsonl: it must not count as done (resume retries it)
                # and must not enter the averages.
                logging.exception(f"Rollout crashed for {task_config}/{task_name}: {e}")
                errors_f.write(json.dumps({
                    "task_config": task_config,
                    "task_idx": task_idx,
                    "task_name": task_name,
                    "error": str(e),
                    "timestamp": timestamp,
                }) + "\n")
                continue

            results_f.write(json.dumps(entry) + "\n")
            results_f.flush()

    # ---- Cleanup hooks ----
    uninstall_eval_mask(policy, install)

    # ---- Aggregate ----
    print("\n" + "=" * 80)
    print("Aggregating results...")
    aggregate_and_write(results_path, summary_path)
    print(f"Summary written to {summary_path}")
    print(f"All outputs under {run_dir}")


if __name__ == "__main__":
    tyro.cli(main)
