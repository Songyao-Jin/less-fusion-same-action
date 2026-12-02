#!/usr/bin/env python
"""LIBERO evaluation for InternVLA-A1 under a fusion pattern ("Less Fusion, Same Action").

In-process port of the InternVLA-A1.5 LIBERO protocol (evaluation/LIBERO of
Sage-PhysicalAI/InternVLA-A-series), driven the same way as
evaluation/RoboTwin/inference_full_eval.py:

  * loads the policy ONCE, iterates over (suite, task_idx) pairs,
  * re-applies the fusion pattern the checkpoint was trained with: --args.fusion auto (default) reads the
    fusion / fusion_layers / random_seed record of its config.json (fusion_mask.resolve_eval_spec); an explicit
    --args.fusion dense | early | random is optional and must agree with the record; a checkpoint without the
    record is evaluated dense by default or under the flags given (a deployment checkpoint with
    backbone_num_layers in its config.json needs no flag: the fusion is built into the model),
  * writes results.jsonl / errors.jsonl / summary.json / run_meta*.json.

Protocol (A1.5 parity unless noted):
  * suites libero_spatial / libero_object / libero_goal / libero_10,
    max steps 220 / 280 / 300 / 520, 10 dummy steps ([0]*6+[-1]) first,
  * OffScreenRenderEnv at 256x256, env.seed(seed) once per task, seed 7,
  * 50 episodes per task = the 50 LIBERO init states in order,
  * success == the `done` flag returned by env.step (LIBERO overrides it with
    _check_success), episode ends at the first success,
  * agentview + eye-in-hand images rotated 180 deg ([::-1, ::-1]),
    state = eef_pos(3) + quat2axisangle(eef_quat)(3) + gripper_qpos(2),
  * chunk of 50 actions, execute `replan_steps` (8) then re-plan,
  * gripper: this dataset (lerobot/libero) stores the raw robosuite +-1 action,
    so the policy output is SIGN-binarized (`+1` close / `-1` open). The A1.5
    client's `<0.5 -> +1` rule is for {0,1}-encoded datasets and would invert
    the gripper here -- `--args.gripper_rule auto` picks from the stats.

A1 specifics (must match training, see evaluation/RoboTwin/inference.py):
  * each camera slot carries TWO frames [past(~15 env steps ago), current];
    the future slot is training-only,
  * the third (empty) camera slot is synthesized by the transform chain
    (ones_like + mask=False) BEFORE the Qwen processor, never overridden after,
  * action_dim comes from the stats (7), not from config.output_features (32).

Outputs:
  <output_root>/eval_libero_<timestamp>[_<tag>]/
    |-- results.jsonl        one line per (suite, task_idx)
    |-- errors.jsonl         crashed pairs (NOT in results.jsonl -> resume retries them)
    |-- summary.json         per-suite means + overall mean (aggregate_eval_results)
    |-- run_meta.json        (or run_meta_resume_<ts>.json)
    `-- <suite>/NN_<task_name>/{success,failure}_<k>.mp4
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import traceback
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import imageio
import numpy as np
import torch

ROOT_PATH = Path(__file__).resolve().parents[2]
for _p in (
    ROOT_PATH / "evaluation" / "common",
    ROOT_PATH / "evaluation" / "RoboTwin",  # only for aggregate_eval_results; never `import inference`
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from a1_eval_utils import (  # noqa: E402
    build_policy_and_transforms,
    parse_task_pairs,
    resolve_ckpt_dir,
)
from lerobot.policies.InternVLA_A1_3B.fusion_mask import (  # noqa: E402
    FusionSpec,
    check_sequence_lengths,
    fusion_meta_fields,
    install_eval_mask,
    resolve_eval_spec,
    uninstall_eval_mask,
)
from aggregate_eval_results import aggregate_and_write  # noqa: E402
from lerobot.datasets.utils import load_json  # noqa: E402
from lerobot.utils.constants import OBS_IMAGES  # noqa: E402

# LIBERO / MuJoCo (headless GL backends; can be overridden before launching).
# Imported lazily (see _libero()) so the input-construction helpers above can be
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def _libero():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    return benchmark, get_libero_path, OffScreenRenderEnv


# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
LIBERO_CONFIG_ALIASES = {
    "spatial": "libero_spatial",
    "object": "libero_object",
    "goal": "libero_goal",
    "10": "libero_10",
    "long": "libero_10",
    "libero_long": "libero_10",
    "90": "libero_90",
    **{s: s for s in MAX_STEPS},
}
DUMMY_ACTION = [0.0] * 6 + [-1.0]
CAM0 = f"{OBS_IMAGES}.image0"   # agentview
CAM1 = f"{OBS_IMAGES}.image1"   # eye-in-hand (wrist)
ROBOSUITE_HORIZON = 1000        # robosuite raises on stepping a terminated episode


@dataclass
class InferenceArgs:
    """Configuration for the LIBERO evaluation."""

    # ---- Checkpoint & fusion pattern (names mirror inference_full_eval.InferenceArgs) ----
    ckpt_path: str = ""
    fusion: str = "auto"           # auto: the pattern recorded in the checkpoint's config.json (dense if it has none);
                                   # dense | early | random: optional explicit pattern, must agree with the record
    fusion_layers: int = 14        # early (explicit only): layers >= fusion_layers lose cross-expert attention
    random_seed: int = 42          # random (explicit only): seed of the mask

    # ---- Task selection ----
    task_configs: tuple[str, ...] = SUITES      # suite names
    task_indices: tuple[int, ...] = tuple(range(10))
    test_num: int = 50
    # Explicit "suite:idx" pairs, e.g. "spatial:0,goal:3,long:9" (overrides the
    # cartesian product above; aliases spatial/object/goal/10/long accepted).
    task_pairs: str = ""

    # ---- Output / resume ----
    output_root: Path = Path("evaluation/LIBERO/output")
    run_tag: str = ""
    resume_dir: str = ""

    # ---- Protocol knobs ----
    seed: int = 7
    torch_seed: int = -1
    num_steps_wait: int = 10
    replan_steps: int = 8
    image_history_interval: int = 15
    max_steps_override: int = 0      # >0 overrides MAX_STEPS for every suite
    camera_size: int = 256
    resize_size: int = 224
    stats_key: str = "panda"
    dtype: str = "float32"
    image_orient: str = "rot180"     # rot180 | vflip | hflip | none
    gripper_rule: str = "auto"       # auto | signed | unit | none
    clip_to_stats: bool = True

    # ---- Misc ----
    save_videos: bool = True
    fps: int = 10
    decode_image_flag: bool = False
    debug: bool = False
    log_level: str = "WARNING"


# ---------------------------------------------------------------------------
# Observation helpers
# ---------------------------------------------------------------------------

def quat2axisangle(quat) -> np.ndarray:
    """robosuite.utils.transform_utils.quat2axisangle (xyzw), as used by LIBERO's
    create_dataset.py for `ee_states` and by the A1.5 LIBERO client."""
    q = np.asarray(quat, dtype=np.float64).reshape(-1).copy()
    if q.shape[0] != 4:
        raise ValueError(f"Expected quaternion of length 4, got {q.shape}")
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def libero_state_from_obs(obs: dict) -> np.ndarray:
    """8-dim state = eef_pos(3) + axis-angle(3) + gripper_qpos(2), float32."""
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1)
    eef_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32).reshape(-1)
    gripper_qpos = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)
    if eef_pos.shape[0] != 3 or eef_quat.shape[0] != 4 or gripper_qpos.shape[0] != 2:
        raise ValueError(
            f"unexpected obs dims: eef_pos {eef_pos.shape}, eef_quat {eef_quat.shape}, "
            f"gripper_qpos {gripper_qpos.shape}"
        )
    return np.concatenate([eef_pos, quat2axisangle(eef_quat), gripper_qpos]).astype(np.float32)


def orient_frame(img: np.ndarray, mode: str) -> np.ndarray:
    """Bring a live-sim frame into the dataset's orientation. Always returns a
    C-contiguous uint8 HWC array (torch.as_tensor rejects negative strides)."""
    arr = np.asarray(img, dtype=np.uint8)
    if mode == "rot180":
        arr = arr[::-1, ::-1]
    elif mode == "vflip":
        arr = arr[::-1]
    elif mode == "hflip":
        arr = arr[:, ::-1]
    elif mode != "none":
        raise ValueError(f"unknown image_orient {mode!r}")
    return np.ascontiguousarray(arr)


class FrameHistory:
    """Per-camera ring buffer so each policy call sees (past, current) frames.

    push() once per env step after the wait phase. past = the frame
    `interval` steps back, clamped to the oldest frame -> at the first policy
    call past == current, exactly like training (dataset index -15 is clamped
    to the episode start) and like the RoboTwin harness.
    """

    def __init__(self, cams: tuple[str, ...], interval: int):
        self.interval = int(interval)
        self.bufs = {c: deque(maxlen=self.interval + 1) for c in cams}

    def clear(self) -> None:
        for b in self.bufs.values():
            b.clear()

    def push(self, cur_by_cam: dict[str, np.ndarray]) -> None:
        for c, img in cur_by_cam.items():
            self.bufs[c].append(img)

    def pair(self, cam: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.bufs[cam]
        past_idx = max(len(b) - self.interval - 1, 0)
        return b[past_idx], b[-1]


# ---------------------------------------------------------------------------
# Policy I/O (mirrors evaluation/RoboTwin/inference.py:381-408 on the policy side)
# ---------------------------------------------------------------------------

def build_inputs(
    frames_by_cam: dict[str, tuple[np.ndarray, np.ndarray]],
    state: np.ndarray,
    task: str,
    input_transforms,
    dtype: torch.dtype,
    device: str = "cuda",
) -> dict:
    """frames_by_cam: {slot_key: (past_u8_hwc, cur_u8_hwc)} for the REAL cameras
    only (image0/image1). The transform chain (identity remap over num_cams=2)
    creates the empty third slot (ones_like + mask=False) before the processor.
    """
    sample: dict = {}
    for cam_key, (past, cur) in frames_by_cam.items():
        stacked = torch.stack(
            [torch.as_tensor(past), torch.as_tensor(cur)], dim=0
        ).contiguous().to(device).to(dtype) / 255.0            # [2, H, W, 3] in [0, 1]
        sample[cam_key] = stacked.permute(0, 3, 1, 2)          # [2, 3, H, W]
    sample["observation.state"] = torch.from_numpy(np.asarray(state, dtype=np.float32)).to(device)
    sample["task"] = task

    sample = input_transforms(sample)

    inputs: dict = {}
    for key, val in sample.items():
        if key == "task":
            inputs[key] = [val]
        elif isinstance(val, torch.Tensor) and val.dtype == torch.bool:
            inputs[key] = val[None].to(device)                 # masks stay bool (RoboTwin re-sets them; we must not)
        elif isinstance(val, torch.Tensor) and val.dtype == torch.int64:
            inputs[key] = val[None].to(device)
        elif isinstance(val, torch.Tensor):
            inputs[key] = val[None].to(device).to(dtype=dtype)
        else:
            inputs[key] = val
    return inputs


def resolve_gripper_rule(rule: str, action_stats: dict) -> str:
    """auto -> 'signed' when the dataset stores +-1 gripper actions (lerobot/libero),
    'unit' when it stores {0,1} (OpenVLA-standardized / IPEC) -- decided from stats."""
    gmin = float(action_stats["min"][6])
    gmax = float(action_stats["max"][6])
    if rule == "auto":
        rule = "signed" if gmin < 0.0 else "unit"
    if rule == "signed" and not (math.isclose(gmin, -1.0, abs_tol=1e-3) and math.isclose(gmax, 1.0, abs_tol=1e-3)):
        raise ValueError(
            f"gripper_rule=signed expects action[6] in {{-1,+1}} but stats say min={gmin}, max={gmax}"
        )
    if rule == "unit" and not (math.isclose(gmin, 0.0, abs_tol=1e-3) and math.isclose(gmax, 1.0, abs_tol=1e-3)):
        raise ValueError(
            f"gripper_rule=unit expects action[6] in [0,1] but stats say min={gmin}, max={gmax}"
        )
    return rule


def postprocess_chunk(
    action_pred: torch.Tensor,
    unnormalize_fn,
    action_stats: dict,
    action_dim: int,
    gripper_rule: str,
    clip: bool,
) -> np.ndarray:
    """[1, chunk, 32] normalized -> (chunk, action_dim) env actions."""
    x = action_pred[0, :, :action_dim]
    x = unnormalize_fn({"action": x})["action"]
    a = x.detach().float().cpu().numpy().astype(np.float32)
    if clip:
        lo = np.asarray(action_stats["min"], dtype=np.float32)[:action_dim]
        hi = np.asarray(action_stats["max"], dtype=np.float32)[:action_dim]
        a = np.clip(a, lo, hi)
    if gripper_rule == "signed":
        a[:, 6] = np.where(a[:, 6] > 0.0, 1.0, -1.0)
    elif gripper_rule == "unit":
        # OpenVLA RLDS convention: 0 = close, 1 = open; LIBERO env: +1 close / -1 open.
        a[:, 6] = np.where(a[:, 6] < 0.5, 1.0, -1.0)
    elif gripper_rule != "none":
        raise ValueError(f"unknown gripper_rule {gripper_rule!r}")
    return a.astype(np.float32)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def make_env(suite: str, task_idx: int, camera_size: int, seed: int, retries: int = 5):
    """Returns (env, task, init_states). env.seed(seed) is applied once here."""
    benchmark, get_libero_path, OffScreenRenderEnv = _libero()
    task_suite = benchmark.get_benchmark_dict()[suite]()
    task = task_suite.get_task(task_idx)
    init_states = task_suite.get_task_init_states(task_idx)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            env = OffScreenRenderEnv(
                bddl_file_name=bddl, camera_heights=camera_size, camera_widths=camera_size
            )
            env.seed(seed)
            return env, task, init_states
        except Exception as e:  # robosuite RandomizationError etc.
            last_err = e
            logging.warning(f"make_env({suite}, {task_idx}) attempt {attempt + 1}/{retries} failed: {e}")
    raise RuntimeError(f"could not build env for {suite}/{task_idx}: {last_err}")


class LiberoEpisodeRunner:
    def __init__(self, policy, input_transforms, unnormalize_fn, action_stats, action_dim,
                 args: InferenceArgs, dtype: torch.dtype, gripper_rule: str, install=None):
        self.policy = policy
        self.input_transforms = input_transforms
        self.unnormalize_fn = unnormalize_fn
        self.action_stats = action_stats
        self.action_dim = action_dim
        self.args = args
        self.dtype = dtype
        self.gripper_rule = gripper_rule
        self.install = install
        self.history = FrameHistory((CAM0, CAM1), args.image_history_interval)
        self.num_forwards = 0
        self.lengths_checked = False

    def _observe(self, obs: dict) -> dict[str, np.ndarray]:
        return {
            CAM0: orient_frame(obs["agentview_image"], self.args.image_orient),
            CAM1: orient_frame(obs["robot0_eye_in_hand_image"], self.args.image_orient),
        }

    def _plan(self, obs: dict, task_language: str) -> np.ndarray:
        frames = {c: self.history.pair(c) for c in (CAM0, CAM1)}
        state = libero_state_from_obs(obs)
        inputs = build_inputs(frames, state, task_language, self.input_transforms, self.dtype)
        with torch.no_grad():
            action_pred, _ = self.policy.predict_action_chunk(
                inputs, decode_image=self.args.decode_image_flag
            )
        self.num_forwards += 1
        if (not self.lengths_checked) and self.install is not None and self.install.spec.active:
            observed = check_sequence_lengths(self.install)
            what = "sequence layout (deployment checkpoint, no mask)" if self.install.structural_layers else "sequence layout seen by the mask"
            print(f"[fusion] {what}: {observed}", flush=True)
            self.lengths_checked = True
        chunk = postprocess_chunk(
            action_pred, self.unnormalize_fn, self.action_stats, self.action_dim,
            self.gripper_rule, self.args.clip_to_stats,
        )
        return chunk[: self.args.replan_steps]

    def run_episode(self, env, init_state, task_language: str, max_steps: int,
                    video_path: Path | None) -> bool:
        args = self.args
        env.reset()
        obs = env.set_init_state(init_state)
        self.policy.reset()
        self.history.clear()
        plan: deque = deque()
        replay: list[np.ndarray] = []
        done = False

        for t in range(max_steps + args.num_steps_wait):
            if t < args.num_steps_wait:
                obs, _, done, _ = env.step(DUMMY_ACTION)
                if video_path is not None:
                    replay.append(orient_frame(obs["agentview_image"], args.image_orient))
                continue

            cur = self._observe(obs)
            self.history.push(cur)
            if not plan:
                plan.extend(self._plan(obs, task_language))
            action = plan.popleft()
            obs, _, done, _ = env.step(action.tolist())
            if video_path is not None:
                replay.append(orient_frame(obs["agentview_image"], args.image_orient))
            if done:
                break

        success = bool(done)
        if video_path is not None and replay:
            imageio.mimwrite(video_path, replay, fps=args.fps)
        return success


def run_task_pair(runner: LiberoEpisodeRunner, suite: str, task_idx: int, video_dir: Path,
                  args: InferenceArgs) -> tuple[int, int, str, str]:
    """Returns (suc, n, task.name, task.language)."""
    max_steps = args.max_steps_override if args.max_steps_override > 0 else MAX_STEPS[suite]
    assert max_steps + args.num_steps_wait < ROBOSUITE_HORIZON, (
        f"max_steps + num_steps_wait = {max_steps + args.num_steps_wait} must stay below the "
        f"robosuite horizon ({ROBOSUITE_HORIZON})"
    )
    env, task, init_states = make_env(suite, task_idx, args.camera_size, args.seed)
    n = min(args.test_num, len(init_states))
    suc = 0
    if args.save_videos:
        video_dir.mkdir(parents=True, exist_ok=True)
    try:
        for k in range(n):
            vp = (video_dir / f"episode_{k:02d}.mp4") if args.save_videos else None
            ok = runner.run_episode(env, init_states[k], task.language, max_steps, vp)
            suc += int(ok)
            if vp is not None:
                vp.rename(video_dir / f"{'success' if ok else 'failure'}_{k:02d}.mp4")
            verdict = "\033[92mSuccess\033[0m" if ok else "\033[91mFail\033[0m"
            print(
                f"\033[93m{task.name}\033[0m | \033[92m{suite}\033[0m | episode {k + 1}/{n}: "
                f"{verdict} | "
                f"running \033[96m{suc}/{k + 1}\033[0m => \033[95m{round(suc / (k + 1) * 100, 1)}%\033[0m",
                flush=True,
            )
    finally:
        try:
            env.close()
        except Exception as e:  # pragma: no cover
            logging.warning(f"env.close() failed: {e}")
    return suc, n, task.name, task.language


# ---------------------------------------------------------------------------
# Main entry: load policy once, loop over (suite, task_idx)
# ---------------------------------------------------------------------------

def _read_done_keys(results_path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not results_path.exists():
        return done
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
            # Legacy crash entries (error / test_num 0) must not count as done.
            if entry.get("error") or int(entry.get("test_num", 0)) <= 0:
                continue
            done.add((entry["task_config"], int(entry["task_idx"])))
    return done


def main(args: InferenceArgs):
    log_level_map = {
        "DEBUG": logging.DEBUG, "INFO": logging.INFO,
        "WARNING": logging.WARNING, "ERROR": logging.ERROR,
    }
    log_level = log_level_map.get(args.log_level.upper(), logging.INFO)
    if args.debug:
        log_level = logging.DEBUG
    logging.basicConfig(
        level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", force=True
    )

    if not args.ckpt_path:
        raise ValueError("Must provide --args.ckpt_path")
    for s in args.task_configs:
        if s not in MAX_STEPS:
            raise ValueError(f"unknown suite {s!r} in task_configs (allowed: {sorted(MAX_STEPS)})")

    ckpt_dir = resolve_ckpt_dir(args.ckpt_path)
    requested = None if args.fusion == "auto" else FusionSpec(args.fusion, args.fusion_layers, args.random_seed)  # typo fails fast
    spec, fusion_source = resolve_eval_spec(requested, ckpt_dir)   # record vs flags, before the slow policy load
    print(f"[fusion] {spec.describe()} (source: {fusion_source}; --args.fusion {args.fusion})", flush=True)
    if requested is None and (args.fusion_layers != 14 or args.random_seed != 42):
        print("[fusion] note: --args.fusion_layers / --args.random_seed are only read with an explicit --args.fusion", flush=True)

    # ---- Run directory (fresh or resumed) ----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.resume_dir:
        run_dir = Path(args.resume_dir).resolve()
        if not run_dir.is_dir():
            raise ValueError(f"--args.resume_dir does not exist: {run_dir}")
    else:
        run_name = f"eval_libero_{timestamp}"
        if args.run_tag:
            run_name += f"_{args.run_tag}"
        run_dir = args.output_root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.jsonl"
    errors_path = run_dir / "errors.jsonl"
    summary_path = run_dir / "summary.json"
    done_keys = _read_done_keys(results_path) if args.resume_dir else set()
    if args.resume_dir:
        print(f"RESUME: reusing {run_dir} ({len(done_keys)} entries already done)")
    print(f"Run directory: {run_dir}")

    # ---- Seeds ----
    np.random.seed(args.seed)
    if args.torch_seed >= 0:
        torch.manual_seed(args.torch_seed)

    # ---- Load policy once (2 real cameras -> the chain synthesizes the 3rd slot) ----
    print("=" * 80)
    print(f"Loading policy from {args.ckpt_path}")
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    policy, input_transforms, unnormalize_fn = build_policy_and_transforms(
        args.ckpt_path, args.stats_key, args.resize_size, dtype, num_cams=2
    )
    stats = load_json(ckpt_dir / "stats.json")[args.stats_key]
    action_stats = {k: np.asarray(stats["action"][k], dtype=np.float32) for k in ("min", "max", "mean", "std")}
    action_dim = int(action_stats["mean"].shape[0])
    state_dim = int(np.asarray(stats["observation.state"]["mean"]).shape[0])
    cfg_action_dim = int(policy.config.output_features["action"].shape[0])
    if action_dim != 7 or state_dim != 8:
        raise ValueError(
            f"stats[{args.stats_key}] has action dim {action_dim} / state dim {state_dim}; "
            f"LIBERO expects 7 / 8 (config.output_features action dim is {cfg_action_dim} = padded)."
        )
    gripper_rule = resolve_gripper_rule(args.gripper_rule, action_stats)
    print(f"stats_key={args.stats_key} action_dim={action_dim} (config padded dim {cfg_action_dim}) "
          f"state_dim={state_dim} gripper_rule={gripper_rule} "
          f"(action[6] min={float(action_stats['min'][6])}, max={float(action_stats['max'][6])}) "
          f"clip_to_stats={args.clip_to_stats} image_orient={args.image_orient} "
          f"replan_steps={args.replan_steps} history_interval={args.image_history_interval}")

    # ---- Install the fusion mask once (same code path as inference_full_eval) ----
    install = install_eval_mask(policy, spec)
    print("=" * 80)

    # ---- Meta file (for reproducibility) ----
    meta = {
        "meta_version": 4,
        "benchmark": "libero",
        "timestamp": timestamp,
        "ckpt_path": str(args.ckpt_path),
        "fusion_flag": args.fusion,
        "stats_key": args.stats_key,
        "task_configs": list(args.task_configs),
        "task_indices": list(args.task_indices),
        "test_num": args.test_num,
        "seed": args.seed,
        "torch_seed": args.torch_seed,
        "max_steps": {s: (args.max_steps_override if args.max_steps_override > 0 else MAX_STEPS[s])
                      for s in args.task_configs},
        "num_steps_wait": args.num_steps_wait,
        "replan_steps": args.replan_steps,
        "image_history_interval": args.image_history_interval,
        "camera_size": args.camera_size,
        "resize_size": args.resize_size,
        "image_orient": args.image_orient,
        "gripper_rule": gripper_rule,
        "clip_to_stats": args.clip_to_stats,
        "action_dim": action_dim,
        "state_dim": state_dim,
        "dtype": args.dtype,
        "libero_bddl_root": str(_libero()[1]("bddl_files")),
    }
    meta.update(fusion_meta_fields(install, source=fusion_source))
    meta_name = f"run_meta_resume_{timestamp}.json" if args.resume_dir else "run_meta.json"
    with open(run_dir / meta_name, "w") as f:
        json.dump(meta, f, indent=2)

    runner = LiberoEpisodeRunner(
        policy, input_transforms, unnormalize_fn, action_stats, action_dim, args, dtype,
        gripper_rule, install=install,
    )

    # ---- Iterate ----
    if args.task_pairs:
        iter_pairs = parse_task_pairs(args.task_pairs, LIBERO_CONFIG_ALIASES)
    else:
        iter_pairs = [(c, i) for c in args.task_configs for i in args.task_indices]
    total_jobs = len(iter_pairs)
    job_i = 0
    with open(results_path, "a", buffering=1) as results_f:
        for suite, task_idx in iter_pairs:
            job_i += 1
            print("\n" + "#" * 80)
            print(f"[{job_i}/{total_jobs}] suite={suite}  task_idx={task_idx}")
            print("#" * 80)

            if (suite, task_idx) in done_keys:
                print(f"  [skip] ({suite}, {task_idx}) already in results.jsonl")
                continue

            # Video dir is named after the task; resolve the name up-front for the
            # orphan-rename, then pass it to run_task_pair.
            task_name = _libero()[0].get_benchmark_dict()[suite]().get_task(task_idx).name
            task_video_dir = run_dir / suite / f"{task_idx:02d}_{task_name}"
            if args.resume_dir and task_video_dir.exists() and any(task_video_dir.iterdir()):
                orphan_dir = task_video_dir.parent / f"{task_video_dir.name}_orphan_{timestamp}"
                task_video_dir.rename(orphan_dir)
                print(f"  [orphan] moved {task_video_dir.name}/ -> {orphan_dir.name}/")

            try:
                suc, n, task_name, task_language = run_task_pair(runner, suite, task_idx, task_video_dir, args)
            except Exception as e:
                logging.exception(f"Rollout crashed for {suite}/{task_idx}: {e}")
                with open(errors_path, "a", buffering=1) as ef:
                    ef.write(json.dumps({
                        "task_config": suite,
                        "task_idx": task_idx,
                        "task_name": task_name,
                        "error": str(e),
                        "traceback": traceback.format_exc(),
                        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                    }) + "\n")
                continue

            entry = {
                "task_config": suite,
                "task_idx": task_idx,
                "task_name": task_name,
                "task_language": task_language,
                "suc": int(suc),
                "test_num": int(n),
                "success_rate": (suc / n) if n > 0 else 0.0,
            }
            results_f.write(json.dumps(entry) + "\n")
            results_f.flush()

    # ---- Cleanup hooks ----
    uninstall_eval_mask(policy, install)

    # ---- Aggregate ----
    print("\n" + "=" * 80)
    print("Aggregating results...")
    aggregate_and_write(results_path, summary_path)
    print(f"Summary written to {summary_path}")
    if errors_path.exists():
        print(f"WARNING: some pairs crashed, see {errors_path} (resume will retry them)")
    print(f"All outputs under {run_dir}")


if __name__ == "__main__":
    import tyro  # CLI only; keeps the helpers importable in envs without tyro (e.g. the training env)

    tyro.cli(main)
