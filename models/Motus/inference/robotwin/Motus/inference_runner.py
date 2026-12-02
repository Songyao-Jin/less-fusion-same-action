"""
Multi-pair Motus eval runner.

Replaces RoboTwin's per-process `script/eval_policy.py` for the eval_pool_v2
flow. One invocation of this script:
  - Loads MotusPolicy (5B+2B = ~30GB to GPU) ONCE
  - Runs N (task_config, task_name) pairs sequentially against that single
    policy, recreating TASK_ENV per pair
  - Atomically appends one line to <output_dir>/results.jsonl per task
    (success_rate / suc / test_num) so eval_pool_v2.sh's resume mechanism
    can skip already-done pairs on restart
  - Installs the expert-connectivity mask the checkpoint was trained with on the loaded policy,
    exactly as training did: the pattern is read from the checkpoint's fusion.json (--fusion auto,
    the default); explicit --fusion flags are optional and must agree with it

Avoids re-loading model per task: critical for 100-task runs where each
load is 1-3 minutes (would otherwise be 1-5 hours of pure model loading).

CLI:
  python inference_runner.py \\
      --task-pairs demo_clean:adjust_bottle,demo_randomized:adjust_bottle \\
      --output-dir /path/to/eval_pool_v2_motus_TS_TAG/run \\
      --robotwin-root /path/to/RoboTwin \\
      --checkpoint /path/to/Motus_robotwin2 \\
      --wan-path /path/to/Wan2.2-TI2V-5B \\
      --vlm-path /path/to/Qwen3-VL-2B-Instruct \\
      --test-num 100 \\
      --seed 42 \\
      [--fusion auto (default: the checkpoint's fusion.json) | --fusion early --fusion_layers 15 | --fusion random --random_seed 42 | --fusion random_cross --random_seed 42]

Behaviour:
  - Skips any (task_config, task_name) already present in <output_dir>/results.jsonl
  - Per-pair log goes to <output_dir>/<task_config>/<task_name>.log (stdout
    redirected to that file via Python; stderr too)
  - Videos (if eval_video_log: true in task yml) land in
    <output_dir>/<task_config>/<task_name>/{success,failure}_{N}.mp4
    (written by run_motus_rollout via imageio, the {success,failure}_<k>.mp4 naming;
     RoboTwin's script/eval_policy.py is NOT used — see run_motus_rollout)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Set

import imageio
import numpy as np
import yaml


# ---------------------------------------------------------------- sys.path setup
# This runs from $ROBOTWIN_ROOT (eval_pool_v2.sh does `cd $ROBOTWIN_ROOT`),
# mimicking the env eval_policy.py expects.

POLICY_DIR = Path(__file__).resolve().parent   # <RoboTwin>/policy/Motus (this directory, copied or symlinked)
sys.path.insert(0, str(POLICY_DIR))
sys.path.insert(0, str(POLICY_DIR / "models"))


# ============================================================ CLI parsing
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task-pairs", required=True,
                   help="Comma-separated config:task list, e.g. demo_clean:adjust_bottle,demo_randomized:click_bell")
    p.add_argument("--output-dir", required=True, help="Run dir (will contain results.jsonl etc.)")
    p.add_argument("--robotwin-root", required=True, help="RoboTwin checkout root for task configs")
    p.add_argument("--checkpoint", required=True, help="MotusPolicy checkpoint dir")
    p.add_argument("--wan-path", required=True)
    p.add_argument("--vlm-path", required=True)
    p.add_argument("--test-num", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--instruction-type", default="unseen",
                   help="Instruction sampling pool (passed to RoboTwin generate_episode_descriptions). "
                        "Matches Motus's deploy_policy.yml default.")
    p.add_argument("--policy-name", default="Motus")
    # Expert-connectivity sparsification at eval: the pattern the checkpoint was trained with. auto (default) reads
    # the checkpoint's fusion.json (dense for a checkpoint without the record); an explicit mode is optional and must
    # agree with the record. Same flags as train/train.py.
    p.add_argument("--fusion", type=str, default="auto", choices=["auto", "dense", "early", "random", "random_cross"])
    p.add_argument("--fusion_layers", type=int, default=None, help="early: layers >= this keep only within-expert attention (record or 15)")
    p.add_argument("--random_seed", type=int, default=None, help="random / random_cross: seed of the mask (record or 42)")
    return p.parse_args()


def parse_pairs(s: str) -> List[Tuple[str, str]]:
    pairs = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Bad pair token (need config:task): {tok!r}")
        cfg, name = tok.split(":", 1)
        pairs.append((cfg.strip(), name.strip()))
    return pairs


# ============================================================ Resume support

def read_done_set(results_jsonl: Path) -> Set[Tuple[str, str]]:
    """Read results.jsonl and return set of (task_config, task_name) already
    successfully completed. Errored entries (with "error" field) are NOT
    treated as done — user can re-run them by deleting the line, or they
    will be re-attempted automatically since we only skip clean completions.
    """
    done: Set[Tuple[str, str]] = set()
    if not results_jsonl.exists():
        return done
    with results_jsonl.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if "error" in rec:
                # errored attempt: re-run on resume
                continue
            cfg = rec.get("task_config")
            name = rec.get("task_name")
            if cfg and name:
                done.add((cfg, name))
    return done


def append_result(results_jsonl: Path, record: Dict[str, Any]) -> None:
    """Atomically append a single JSON line to results.jsonl.
    Multiple workers may write concurrently; we rely on POSIX append-mode
    write atomicity for lines smaller than PIPE_BUF (~4KB), which is fine
    for our small records."""
    line = json.dumps(record, ensure_ascii=False)
    with results_jsonl.open("a") as f:
        f.write(line + "\n")


# ============================================================ Motus-owned rollout

def run_motus_rollout(
    *,
    task_name: str,
    TASK_ENV,
    args: Dict[str, Any],
    policy_instance,
    st_seed: int,
    test_num: int,
    instruction_type: str,
    video_dir: Optional[Path],
    fps: int,
    generate_episode_descriptions,
    UnStableError,
    reset_model,
    encode_obs,
) -> int:
    """Run `test_num` evaluation episodes for one task and return TASK_ENV.suc.

    This is a faithful reimplementation of RoboTwin's `script/eval_policy.py`
    `eval_policy()` loop (script/eval_policy.py) so that RoboTwin can
    stay pristine and all Motus eval customisation lives in this repo.

    Differences from RoboTwin eval_policy() (all intentional):
      * No TASK_SEED_BLACKLIST (that was a local RoboTwin hack; H100 SAPIEN
        hangs are handled by excluding the task from tasks_all.txt instead).
      * Policy is driven inline (reset_model + set_instruction / update_obs /
        get_action) instead of via RoboTwin's eval_function_decorator +
        deploy_policy.eval wrapper — same call sequence, no decorator.
      * mp4 is written with imageio.mimwrite using the {success,failure}_<k>.mp4 naming
        (`success_{succ_seed}.mp4` / `failure_{succ_seed}.mp4`, fps=10).
        One frame is captured per sub-action (dense cadence, like the old
        RoboTwin ffmpeg path) so playback is smooth, not jumpy.
        We NEVER set args["eval_video_save_dir"], so TASK_ENV.eval_video_path
        stays None and RoboTwin's eval_video_ffmpeg coupling (_base_task.py
        :1484/:1660) is never touched — this is what makes an inline rollout
        possible (by design).
      * Seed scheme is RoboTwin's original: setup_demo(seed=now_seed) with
        now_seed starting at st_seed = 100000*(1+seed), advanced by 1 on
        expert-fail and after each completed episode. (Kept identical so the
        numbers stay comparable across runs.)

    The expert_check phase (setup_demo + play_once + check_success, skip the
    seed if the scripted expert can't solve it) is kept exactly as RoboTwin.
    """
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")

    expert_check = True
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0

    now_id = 0
    succ_seed = 0
    now_seed = st_seed
    clear_cache_freq = args["clear_cache_freq"]

    args["eval_mode"] = True

    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)

    # Give up the pair after too many consecutive setup/expert errors (e.g. CUDA OOM when a tenant
    # grabs the GPU): RoboTwin's original loop would retry forever. The pair is recorded as an error
    # by run_one_pair and is re-run on the next resume.
    max_consec_errors = int(os.environ.get("MOTUS_MAX_CONSECUTIVE_ERRORS", "20"))
    consec_errors = 0

    while succ_seed < test_num:
        render_freq = args["render_freq"]
        args["render_freq"] = 0

        if expert_check:
            try:
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                episode_info = TASK_ENV.play_once()
                TASK_ENV.close_env()
            except UnStableError as e:
                TASK_ENV.close_env()
                now_seed += 1
                args["render_freq"] = render_freq
                continue
            except Exception as e:
                # Keep the traceback (one of the original RoboTwin local mods):
                # silent expert failures made it impossible to tell a genuine
                # unsolvable seed from a real bug.
                stack_trace = traceback.format_exc()
                print(" ------------- ERROR -------------")
                print("Error type:", type(e).__name__)
                print("Error msg: ", e)
                print(stack_trace)
                print(" ---------------------------------")
                TASK_ENV.close_env()
                now_seed += 1
                args["render_freq"] = render_freq
                print("error occurs !")
                consec_errors += 1
                if consec_errors >= max_consec_errors:
                    raise RuntimeError(
                        f"{consec_errors} consecutive setup/expert errors (last: {type(e).__name__}: {e}); "
                        "giving up this pair (MOTUS_MAX_CONSECUTIVE_ERRORS)") from e
                continue

        if (not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success()):
            succ_seed += 1
            consec_errors = 0
        else:
            now_seed += 1
            args["render_freq"] = render_freq
            continue

        args["render_freq"] = render_freq

        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
        episode_info_list = [episode_info["info"]]
        results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)
        instruction = np.random.choice(results[0][instruction_type])
        TASK_ENV.set_instruction(instruction=instruction)  # set language instruction

        succ = False
        replay_images: List[Any] = []
        reset_model(policy_instance)
        while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
            observation = TASK_ENV.get_obs()

            # Inline copy of deploy_policy.eval(): set instruction, push obs,
            # get an action chunk, then step each sub-action. Kept the inner
            # TASK_ENV.get_obs() before take_action so the env stepping is
            # bit-for-bit the same sequence as the old deploy_policy.eval
            # path (determinism parity across runs).
            obs = encode_obs(observation)
            policy_instance.set_instruction(TASK_ENV.get_instruction())
            policy_instance.update_obs(obs)
            actions = policy_instance.get_action()  # the fusion mask (if any) is applied inside the model

            for action in actions:
                # Capture one frame per sub-action (dense cadence, matching the
                # old RoboTwin ffmpeg path): grab the obs that take_action will
                # act from, so the mp4 shows every intermediate pose, not just
                # one frame per get_action() chunk. ~16x more frames -> smooth
                # video. Costs ~16x more renders/episode but does not affect
                # success rate / seed sequence (frames are read-only copies).
                step_obs = TASK_ENV.get_obs()
                if video_dir is not None:
                    replay_images.append(
                        step_obs["observation"]["head_camera"]["rgb"].copy()
                    )
                TASK_ENV.take_action(action, action_type="qpos")
                if TASK_ENV.eval_success:
                    succ = True
                    break
            if TASK_ENV.eval_success:
                succ = True
                break

        # Write the mp4 with the {success,failure}_<k>.mp4 naming. imageio is used instead of
        # RoboTwin's ffmpeg-subprocess pipe; failures here degrade to "no
        # video" rather than aborting the episode.
        if video_dir is not None and replay_images:
            suffix = "success" if succ else "failure"
            out_path = video_dir / f"{suffix}_{succ_seed}.mp4"
            try:
                imageio.mimwrite(str(out_path), replay_images, fps=fps)
            except Exception as e:
                print(f"[warn] could not write mp4 {out_path.name}: {e}")

        if succ:
            TASK_ENV.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        now_id += 1
        TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()

        TASK_ENV.test_num += 1

        print(
            f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
            f"Success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/TASK_ENV.test_num*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
        )
        now_seed += 1

    return TASK_ENV.suc


# ============================================================ Main per-task driver

def run_one_pair(
    task_config: str,
    task_name: str,
    *,
    robotwin_root: Path,
    output_dir: Path,
    checkpoint: str,
    wan_path: str,
    vlm_path: str,
    test_num: int,
    seed: int,
    instruction_type: str,
    policy_name: str,
    policy_instance,                 # pre-loaded MotusPolicy (reused across pairs)
) -> Dict[str, Any]:
    """Run eval for one (task_config, task_name). Returns a dict to be appended
    to results.jsonl (may include "error" if it failed)."""
    import importlib

    # Lazy-loaded pieces (kept inside function to confine import errors).
    # NOTE: from script.eval_policy we import ONLY the pristine helpers
    # (get_camera_config / get_embodiment_config). We deliberately do NOT
    # import eval_policy() — Motus owns its own rollout (run_motus_rollout
    # below) so RoboTwin's script/eval_policy.py can stay pristine and all
    # eval customisation travels with the Motus repo (mirrors how
    # only class_decorator is borrowed from RoboTwin's inference script).
    from envs import CONFIGS_PATH
    from envs.utils.create_actor import UnStableError
    from script.eval_policy import get_camera_config, get_embodiment_config  # pristine helpers
    from generate_episode_instructions import generate_episode_descriptions
    from deploy_policy import reset_model, encode_obs  # Motus-owned obs/reset

    # Per-pair output paths
    per_cfg_dir = output_dir / task_config
    per_cfg_dir.mkdir(parents=True, exist_ok=True)
    per_task_video_dir = per_cfg_dir / task_name
    log_file = per_cfg_dir / f"{task_name}.log"

    # Auto-orphan stale partial outputs from a prior interrupted run. If we
    # reach this point it means (cfg, name) is NOT in results.jsonl's done set
    # (read_done_set filtered the pending list); any existing video dir / log
    # for this task therefore belongs to a previous attempt that died before
    # writing its results entry. Rename rather than delete so the user can
    # inspect partial videos if needed.
    ts_orphan = datetime.now().strftime("%Y%m%d_%H%M%S")
    if per_task_video_dir.exists() and any(per_task_video_dir.iterdir()):
        orphan_video = per_task_video_dir.parent / f"{per_task_video_dir.name}_orphan_{ts_orphan}"
        per_task_video_dir.rename(orphan_video)
        # Print BEFORE we redirect stdout into log_file, so it goes to the
        # worker batch log (visible to the operator running eval_pool_v2.sh).
        print(f"[runner] {task_config}:{task_name}: orphaned partial video dir -> {orphan_video.name}/")
    if log_file.exists() and log_file.stat().st_size > 0:
        orphan_log = log_file.parent / f"{log_file.stem}_orphan_{ts_orphan}.log"
        log_file.rename(orphan_log)
        print(f"[runner] {task_config}:{task_name}: orphaned partial log -> {orphan_log.name}")

    # Per-task log redirect (everything inside this block goes to file).
    # - encoding="utf-8": non-ASCII chars (em-dash etc.) don't crash via locale.
    # - buffering=1 (line buffering): each print is flushed immediately, so
    #   if the worker hangs (e.g. SAPIEN renderer freeze on H100) we can still
    #   see the most recent "Success rate / current seed / [skip]" message in
    #   the log. Without line buffering, the last few prints stay in the
    #   Python file-object buffer and disappear when we SIGKILL the worker.
    with log_file.open("a", encoding="utf-8", buffering=1) as logf, redirect_stdout(logf), redirect_stderr(logf):
        print(f"\n{'='*60}")
        print(f"[runner] starting {task_config}:{task_name} at {datetime.now().isoformat()}")
        print(f"{'='*60}")

        # Load task yml
        task_yml_path = robotwin_root / "task_config" / f"{task_config}.yml"
        with task_yml_path.open() as f:
            args = yaml.safe_load(f)

        args["task_name"] = task_name
        args["task_config"] = task_config
        args["ckpt_setting"] = checkpoint
        args["policy_name"] = policy_name

        # Embodiment + camera setup (mirror eval_policy.main)
        embodiment_type = args.get("embodiment")
        embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")
        with open(embodiment_config_path) as f:
            _embodiment_types = yaml.safe_load(f)

        def _get_embodiment_file(et):
            return _embodiment_types[et]["file_path"]

        camera_cfg_path = os.path.join(CONFIGS_PATH, "_camera_config.yml")
        with open(camera_cfg_path) as f:
            _camera_config = yaml.safe_load(f)

        head_camera_type = args["camera"]["head_camera_type"]
        args["head_camera_h"] = _camera_config[head_camera_type]["h"]
        args["head_camera_w"] = _camera_config[head_camera_type]["w"]

        if len(embodiment_type) == 1:
            args["left_robot_file"] = _get_embodiment_file(embodiment_type[0])
            args["right_robot_file"] = _get_embodiment_file(embodiment_type[0])
            args["dual_arm_embodied"] = True
        elif len(embodiment_type) == 3:
            args["left_robot_file"] = _get_embodiment_file(embodiment_type[0])
            args["right_robot_file"] = _get_embodiment_file(embodiment_type[1])
            args["embodiment_dis"] = embodiment_type[2]
            args["dual_arm_embodied"] = False
        else:
            raise ValueError("embodiment items should be 1 or 3")

        args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
        args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

        # Video output. run_motus_rollout writes mp4 itself via imageio, so
        # we deliberately do NOT set args["eval_video_save_dir"]: that would
        # make TASK_ENV.eval_video_path non-None and RoboTwin's take_action
        # would then dereference self.eval_video_ffmpeg (never created here),
        # crashing every step (by design). video_dir=None => no video.
        if args.get("eval_video_log"):
            per_task_video_dir.mkdir(parents=True, exist_ok=True)
            video_dir = per_task_video_dir
        else:
            video_dir = None

        # Build TASK_ENV
        envs_module = importlib.import_module(f"envs.{task_name}")
        TASK_ENV = getattr(envs_module, task_name)()

        # st_seed mirrors RoboTwin eval_policy.main's formula (kept identical
        # so seed sequences stay comparable across runs)
        st_seed = 100000 * (1 + seed)

        # Run Motus's own rollout loop (RoboTwin eval_policy stays pristine)
        t0 = time.time()
        try:
            suc = run_motus_rollout(
                task_name=task_name,
                TASK_ENV=TASK_ENV,
                args=args,
                policy_instance=policy_instance,
                st_seed=st_seed,
                test_num=test_num,
                instruction_type=instruction_type,
                video_dir=video_dir,
                fps=10,
                generate_episode_descriptions=generate_episode_descriptions,
                UnStableError=UnStableError,
                reset_model=reset_model,
                encode_obs=encode_obs,
            )
            dt = time.time() - t0
            print(f"[runner] {task_config}:{task_name} done in {dt:.1f}s -- suc={suc}/{test_num}")

            return {
                "task_config": task_config,
                "task_name": task_name,
                "suc": int(suc),
                "test_num": int(test_num),
                "success_rate": float(suc) / float(test_num) if test_num > 0 else 0.0,
                "timestamp": datetime.now().isoformat(),
                "wall_seconds": dt,
            }
        except Exception as e:
            tb = traceback.format_exc()
            print(f"[runner] {task_config}:{task_name} FAILED: {type(e).__name__}: {e}")
            print(tb)
            return {
                "task_config": task_config,
                "task_name": task_name,
                "test_num": int(test_num),
                "error": f"{type(e).__name__}: {e}",
                "traceback": tb,
                "timestamp": datetime.now().isoformat(),
            }


# ============================================================ Entry point

def main():
    args = parse_args()
    # imported before the RoboTwin directories go first on sys.path below
    from fusion_mask import describe_fusion, install_fusion_mask, layout_from_config, resolve_fusion
    pairs = parse_pairs(args.task_pairs)

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    robotwin_root = Path(args.robotwin_root).resolve()

    # cd to RoboTwin root: eval_policy.py uses relative paths like ./task_config
    os.chdir(robotwin_root)
    sys.path.insert(0, str(robotwin_root))
    sys.path.insert(0, str(robotwin_root / "script"))
    sys.path.insert(0, str(robotwin_root / "policy"))

    # The fusion pattern, resolved against the checkpoint's fusion.json before the slow model load; after the chdir,
    # because MotusPolicy opens a relative --checkpoint from here as well.
    fusion_mode, fusion_layers, fusion_seed, fusion_source = resolve_fusion(
        args.fusion, args.fusion_layers, args.random_seed, args.checkpoint)
    print(f"[runner] fusion: {describe_fusion(fusion_mode, fusion_layers, fusion_seed)} ({fusion_source})")

    # ---------------------------- skip already-done pairs
    results_jsonl = output_dir / "results.jsonl"
    done = read_done_set(results_jsonl)
    pending = [(c, t) for (c, t) in pairs if (c, t) not in done]
    skipped = [(c, t) for (c, t) in pairs if (c, t) in done]
    if skipped:
        print(f"[runner] skipping {len(skipped)} already-done pairs: {skipped}")
    if not pending:
        print(f"[runner] all {len(pairs)} pairs already done; nothing to do")
        return 0

    # ---------------------------- import + load Motus policy ONCE
    # run_motus_rollout drives the policy inline (set_instruction / update_obs
    # / get_action), so we only need MotusPolicy itself — no RoboTwin
    # eval_function_decorator, no get_model wrapper (which would re-load the
    # 30GB checkpoint on every call).
    from deploy_policy import MotusPolicy

    print(f"[runner] loading MotusPolicy from {args.checkpoint} ...")
    t0 = time.time()
    policy = MotusPolicy(
        checkpoint_path=args.checkpoint,
        wan_path=args.wan_path,
        vlm_path=args.vlm_path,
        config_path=str(POLICY_DIR / "utils" / "robotwin.yml"),
        device="cuda",
        log_dir=str(output_dir),
        task_name=pairs[0][1] if pairs else None,
    )
    print(f"[runner] MotusPolicy loaded in {time.time()-t0:.1f}s")

    # ---------------------------- expert-connectivity mask (after model load)
    # Same wiring as train/train.py: install on policy.model (the raw Motus instance) and set
    # MOTUS_FUSION_MASK so attention.py routes the joint self-attention through the eager path.
    if fusion_mode != "dense":
        L_v, L_a = layout_from_config(policy.config_dict["common"])
        install_fusion_mask(policy.model, mode=fusion_mode, fusion_layers=fusion_layers,
                            random_seed=fusion_seed, L_v=L_v, L_a=L_a, is_main_process=True)
        os.environ["MOTUS_FUSION_MASK"] = "1"
        print(f"[runner] fusion mask installed: {describe_fusion(fusion_mode, fusion_layers, fusion_seed)} ({fusion_source}) "
              f"L_v={L_v} L_a={L_a}; MOTUS_FUSION_MASK=1")

    # Disable the per-inference frame-grid PNG dump (deploy_policy.py:81 hardcodes
    # save_images=True). For a 100-task full eval that's ~75 GB of pure debug
    # images we never look at; harmless to switch off and doesn't affect
    # eval.
    policy.save_images = False

    # ---------------------------- run each pending pair
    for i, (cfg, name) in enumerate(pending):
        print(f"\n[runner] === pair {i+1}/{len(pending)}: {cfg} : {name} ===")
        record = run_one_pair(
            cfg, name,
            robotwin_root=robotwin_root,
            output_dir=output_dir,
            checkpoint=args.checkpoint,
            wan_path=args.wan_path,
            vlm_path=args.vlm_path,
            test_num=args.test_num,
            seed=args.seed,
            instruction_type=args.instruction_type,
            policy_name=args.policy_name,
            policy_instance=policy,
        )

        # always append result (even errors, so resume can see them with "error")
        append_result(results_jsonl, record)

        if i == 0 and fusion_mode != "dense" and "error" not in record:
            # The mask lives in the forward pass: make sure the hook actually fired.
            seen = {getattr(b.self_attn, "_observed_L_total", None) for b in policy.model.video_model.wan_model.blocks}
            seen.discard(None)
            if not seen:
                raise RuntimeError("[runner] the fusion-mask hook never fired: MOTUS_FUSION_MASK not honoured "
                                   "or the joint attention path changed")
            print(f"[runner] fusion-mask hook fired; observed L_total={sorted(seen)}")

    print(f"\n[runner] all {len(pending)} pairs processed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
