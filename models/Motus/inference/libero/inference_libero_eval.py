#!/usr/bin/env python
"""LIBERO evaluation for Motus (in-process; the same protocol as the InternVLA-A1 evaluator of this repository).

Protocol (OpenVLA-OFT / InternVLA-A1.5 parity):
  * suites libero_spatial / libero_object / libero_goal / libero_10,
    max steps 220 / 280 / 300 / 520, 10 dummy steps ([0]*6+[-1]) first,
  * OffScreenRenderEnv 256x256, env.seed(seed) once per task, seed 7,
  * 50 episodes per task = the LIBERO init states in order,
  * success == the `done` flag of env.step (LIBERO sets it from _check_success),
  * live frames rotated 180 deg into the dataset orientation, then the Motus
    canvas is built exactly like the converter (inference/libero/motus_libero_policy.py),
  * state = eef_pos(3) + quat2axisangle(eef_quat)(3) + gripper_qpos(2), raw,
  * Motus predicts a 32-action chunk; execute `replan_steps` (default 8) then re-plan,
  * gripper sign-binarized (+1 close / -1 open) -- lerobot/libero stores raw +-1.

Outputs (same schema as the InternVLA-A1 evaluator):
  <output_root>/eval_libero_<timestamp>[_<tag>]/
    results.jsonl, errors.jsonl, summary.json, run_meta*.json, <suite>/NN_<task>/{success,failure}_kk.mp4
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
from typing import Optional

import imageio
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_HERE), str(_REPO), str(_REPO / "data" / "libero")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aggregate_eval_results import aggregate_and_write  # noqa: E402
from libero_common import ACTION_DIM, STATE_DIM, binarize_gripper  # noqa: E402

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def _libero():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    return benchmark, get_libero_path, OffScreenRenderEnv


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
LIBERO_CONFIG_ALIASES = {
    "spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal",
    "10": "libero_10", "long": "libero_10", "libero_long": "libero_10", "90": "libero_90",
    **{s: s for s in MAX_STEPS},
}
DUMMY_ACTION = [0.0] * 6 + [-1.0]
ROBOSUITE_HORIZON = 1000


@dataclass
class InferenceArgs:
    # ---- model ----
    ckpt_path: str = ""                      # .../checkpoint_step_N/pytorch_model (dir with mp_rank_00_model_states.pt)
    config_path: str = str(_REPO / "configs" / "libero.yaml")
    wan_path: str = ""
    vlm_path: str = ""
    num_inference_steps: int = 10
    vlm_prompt_style: str = "train"          # train | deploy (see motus_libero_policy)
    # ---- task selection ----
    task_configs: tuple[str, ...] = SUITES
    task_indices: tuple[int, ...] = tuple(range(10))
    test_num: int = 50
    task_pairs: str = ""                     # "spatial:0,goal:3" overrides the product above
    # ---- output / resume ----
    output_root: Path = Path("inference/libero/output")
    run_tag: str = ""
    resume_dir: str = ""
    # ---- protocol ----
    seed: int = 7
    torch_seed: int = -1
    num_steps_wait: int = 10
    replan_steps: int = 8
    max_steps_override: int = 0
    camera_size: int = 256
    gripper_rule: str = "signed"             # signed | none
    # ---- expert-connectivity sparsification: the pattern the checkpoint was trained with ----
    # A sparse checkpoint evaluated without its mask is a DIFFERENT model: it scores like a damaged model and the
    # comparison is void. The checkpoint carries its pattern (pytorch_model/fusion.json, written by train/train.py):
    # auto reads it (dense for a checkpoint without the record); an explicit mode is optional and must agree with it.
    fusion: str = "auto"                     # auto | dense | early | random | random_cross
    fusion_layers: Optional[int] = None      # early: layers >= fusion_layers keep only within-expert attention (record or 15)
    random_seed: Optional[int] = None        # random / random_cross: seed of the mask (record or 42)
    # ---- misc ----
    save_videos: bool = True
    save_pred_frames: int = 0                # >0: dump the first N predicted-video grids per task (debug)
    fps: int = 20
    log_level: str = "WARNING"


# ---------------------------------------------------------------------------
def quat2axisangle(quat) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(-1).copy()
    if q.shape[0] != 4:
        raise ValueError(f"Expected quaternion of length 4, got {q.shape}")
    q[3] = min(1.0, max(-1.0, q[3]))
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def libero_state_from_obs(obs: dict) -> np.ndarray:
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1)
    eef_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32).reshape(-1)
    gripper_qpos = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)
    if eef_pos.shape[0] != 3 or eef_quat.shape[0] != 4 or gripper_qpos.shape[0] != 2:
        raise ValueError(f"unexpected obs dims {eef_pos.shape} {eef_quat.shape} {gripper_qpos.shape}")
    s = np.concatenate([eef_pos, quat2axisangle(eef_quat), gripper_qpos]).astype(np.float32)
    assert s.shape == (STATE_DIM,)
    return s


def install_fusion(policy, args) -> dict:
    """Install on the eval model the expert-connectivity mask the checkpoint was trained with.

    The pattern comes from the checkpoint's fusion.json by default (--args.fusion auto); explicit flags are optional
    and must agree with it; a checkpoint without the record takes the flags as given, dense by default. Dense is a
    no-op (prints "Fusion: dense"), so dense evaluation is unchanged. Returns the run_meta fields.
    """
    # fusion_mask.py: the eval copy under inference/robotwin/Motus/ is first on sys.path
    # (motus_libero_policy put it there); it is byte-identical to train/fusion_mask.py.
    import fusion_mask
    from fusion_mask import describe_fusion, install_fusion_mask, layout_from_config, resolve_fusion

    mode, layers, seed, source = resolve_fusion(args.fusion, args.fusion_layers, args.random_seed, args.ckpt_path)
    if mode == "dense":
        print(f"Fusion: dense (native connectivity, no mask; {source})")
        return {"fusion": "dense", "fusion_source": source}

    flog = logging.getLogger("fusion_mask")   # the mask report is logger.info
    flog.setLevel(logging.INFO)
    if not flog.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(message)s"))
        flog.addHandler(h)
    flog.propagate = False

    L_v, L_a = layout_from_config(policy.config_dict["common"])
    install_fusion_mask(policy.model, mode=mode, fusion_layers=layers, random_seed=seed, L_v=L_v, L_a=L_a, is_main_process=True)
    # attention.py reads MOTUS_FUSION_MASK lazily at call time: setting it here (after the model is
    # built) still routes the trimodal joint self-attention to the eager path.
    os.environ["MOTUS_FUSION_MASK"] = "1"
    print(f"Fusion: {describe_fusion(mode, layers, seed)} ({source})  L_v={L_v} L_a={L_a}  module={fusion_mask.__file__}")
    return {"fusion": mode, "fusion_layers": layers, "random_seed": seed, "fusion_source": source,
            "fusion_L_v": L_v, "fusion_L_a": L_a}


def fusion_length_check(policy, fusion_meta: dict) -> None:
    """After the first forward: confirm the mask's assumed layout matches the sequence the model
    actually built (L_total - L_v - L_a must be a sane L_u), and that the hook fired at all."""
    if fusion_meta.get("fusion", "dense") == "dense":
        return
    blocks = policy.model.video_model.wan_model.blocks
    seen = {getattr(b.self_attn, "_observed_L_total", None) for b in blocks}
    seen.discard(None)
    if not seen:
        raise RuntimeError("[length-check] FAILED: the fusion-mask hook never fired -- "
                           "MOTUS_FUSION_MASK not honoured or the joint attention path changed.")
    L_v, L_a = fusion_meta["fusion_L_v"], fusion_meta["fusion_L_a"]
    for L_total in sorted(seen):
        print(f"[length-check] L_total={L_total} = L_v {L_v} + L_a {L_a} + L_u {L_total - L_v - L_a}")


def parse_task_pairs(s: str) -> list[tuple[str, int]]:
    pairs = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        cfg, idx = tok.split(":")
        cfg = LIBERO_CONFIG_ALIASES.get(cfg.strip(), cfg.strip())
        if cfg not in MAX_STEPS:
            raise ValueError(f"unknown suite {cfg!r} in --task_pairs")
        pairs.append((cfg, int(idx)))
    return pairs


def make_env(suite: str, task_idx: int, camera_size: int, seed: int, retries: int = 5):
    benchmark, get_libero_path, OffScreenRenderEnv = _libero()
    task_suite = benchmark.get_benchmark_dict()[suite]()
    task = task_suite.get_task(task_idx)
    init_states = task_suite.get_task_init_states(task_idx)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    last = None
    for attempt in range(retries):
        try:
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=camera_size, camera_widths=camera_size)
            env.seed(seed)
            return env, task, init_states
        except Exception as e:
            last = e
            logging.warning(f"make_env({suite}, {task_idx}) attempt {attempt + 1}/{retries} failed: {e}")
    raise RuntimeError(f"could not build env for {suite}/{task_idx}: {last}")


class LiberoEpisodeRunner:
    def __init__(self, policy, args: InferenceArgs):
        self.policy = policy
        self.args = args
        self.pred_dumps = 0

    def _plan(self, obs: dict, task_language: str, dump_dir: Path | None) -> np.ndarray:
        state = libero_state_from_obs(obs)
        actions, canvas, pred_frames = self.policy.predict(
            obs["agentview_image"], obs["robot0_eye_in_hand_image"], state, task_language
        )
        if dump_dir is not None and self.args.save_pred_frames > 0 and self.pred_dumps < self.args.save_pred_frames:
            try:
                dump_dir.mkdir(parents=True, exist_ok=True)
                imageio.imwrite(dump_dir / f"canvas_{self.pred_dumps:03d}.png", canvas)
                if pred_frames is not None:
                    pf = pred_frames
                    if pf.dim() == 5 and pf.shape[1] == 3:   # [B, C, T, H, W] -> [T, H, W, C]
                        pf = pf[0].permute(1, 2, 3, 0)
                    elif pf.dim() == 5:
                        pf = pf[0].permute(0, 2, 3, 1)
                    pf = (pf.float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                    imageio.imwrite(dump_dir / f"pred_{self.pred_dumps:03d}.png", np.concatenate(list(pf), axis=1))
                self.pred_dumps += 1
            except Exception as e:  # pragma: no cover
                logging.warning(f"pred-frame dump failed: {e}")
        if self.args.gripper_rule == "signed":
            actions = binarize_gripper(actions)
        elif self.args.gripper_rule != "none":
            raise ValueError(f"unknown gripper_rule {self.args.gripper_rule!r}")
        return actions[: self.args.replan_steps]

    def run_episode(self, env, init_state, task_language: str, max_steps: int, video_path: Path | None,
                    dump_dir: Path | None) -> bool:
        args = self.args
        env.reset()
        obs = env.set_init_state(init_state)
        self.policy.reset()
        plan: deque = deque()
        replay: list[np.ndarray] = []
        done = False
        for t in range(max_steps + args.num_steps_wait):
            if t < args.num_steps_wait:
                obs, _, done, _ = env.step(DUMMY_ACTION)
                if video_path is not None:
                    replay.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
                continue
            if not plan:
                plan.extend(self._plan(obs, task_language, dump_dir))
            action = plan.popleft()
            obs, _, done, _ = env.step(action.tolist())
            if video_path is not None:
                replay.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
            if done:
                break
        if video_path is not None and replay:
            imageio.mimwrite(video_path, replay, fps=args.fps)
        return bool(done)


def run_task_pair(runner: LiberoEpisodeRunner, suite: str, task_idx: int, video_dir: Path, args: InferenceArgs):
    max_steps = args.max_steps_override if args.max_steps_override > 0 else MAX_STEPS[suite]
    assert max_steps + args.num_steps_wait < ROBOSUITE_HORIZON
    env, task, init_states = make_env(suite, task_idx, args.camera_size, args.seed)
    n = min(args.test_num, len(init_states))
    suc = 0
    if args.save_videos or args.save_pred_frames > 0:
        video_dir.mkdir(parents=True, exist_ok=True)
    runner.pred_dumps = 0
    try:
        for k in range(n):
            vp = (video_dir / f"episode_{k:02d}.mp4") if args.save_videos else None
            ok = runner.run_episode(env, init_states[k], task.language, max_steps, vp,
                                    video_dir / "pred_frames" if args.save_pred_frames > 0 else None)
            suc += int(ok)
            if vp is not None:
                vp.rename(video_dir / f"{'success' if ok else 'failure'}_{k:02d}.mp4")
            verdict = "\033[92mSuccess\033[0m" if ok else "\033[91mFail\033[0m"
            print(f"\033[93m{task.name}\033[0m | \033[92m{suite}\033[0m | episode {k + 1}/{n}: {verdict} | "
                  f"running \033[96m{suc}/{k + 1}\033[0m => \033[95m{round(suc / (k + 1) * 100, 1)}%\033[0m", flush=True)
    finally:
        try:
            env.close()
        except Exception as e:  # pragma: no cover
            logging.warning(f"env.close() failed: {e}")
    return suc, n, task.name, task.language


def _read_done_keys(results_path: Path) -> set[tuple[str, int]]:
    done = set()
    if not results_path.exists():
        return done
    with open(results_path) as rf:
        for ln, line in enumerate(rf, 1):
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError as err:
                print(f"WARN: corrupt line {ln} in {results_path}: {err}")
                continue
            if e.get("error") or int(e.get("test_num", 0)) <= 0:
                continue
            done.add((e["task_config"], int(e["task_idx"])))
    return done


def main(args: InferenceArgs):
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.WARNING),
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", force=True)
    if not args.ckpt_path or not args.wan_path or not args.vlm_path:
        raise ValueError("--args.ckpt_path, --args.wan_path and --args.vlm_path are required")
    for s in args.task_configs:
        if s not in MAX_STEPS:
            raise ValueError(f"unknown suite {s!r}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.resume_dir:
        run_dir = Path(args.resume_dir).resolve()
        if not run_dir.is_dir():
            raise ValueError(f"--args.resume_dir does not exist: {run_dir}")
    else:
        run_dir = Path(args.output_root) / (f"eval_libero_{timestamp}" + (f"_{args.run_tag}" if args.run_tag else ""))
        run_dir.mkdir(parents=True, exist_ok=True)
    results_path, errors_path, summary_path = run_dir / "results.jsonl", run_dir / "errors.jsonl", run_dir / "summary.json"
    done_keys = _read_done_keys(results_path) if args.resume_dir else set()
    if args.resume_dir:
        print(f"RESUME: reusing {run_dir} ({len(done_keys)} entries already done)")
    print(f"Run directory: {run_dir}")

    np.random.seed(args.seed)
    if args.torch_seed >= 0:
        torch.manual_seed(args.torch_seed)

    print("=" * 80)
    print(f"Loading Motus from {args.ckpt_path}")
    from motus_libero_policy import MotusLiberoPolicy  # after sys.path setup
    from fusion_mask import resolve_fusion
    resolve_fusion(args.fusion, args.fusion_layers, args.random_seed, args.ckpt_path)   # a record / flag conflict fails before the slow load

    policy = MotusLiberoPolicy(
        checkpoint_path=args.ckpt_path, config_path=args.config_path, wan_path=args.wan_path, vlm_path=args.vlm_path,
        num_inference_steps=args.num_inference_steps, vlm_prompt_style=args.vlm_prompt_style,
    )
    fusion_meta = install_fusion(policy, args)
    print(f"Motus LIBERO policy: chunk={policy.chunk_size} replan_steps={args.replan_steps} "
          f"denoise_steps={policy.num_inference_steps} gripper_rule={args.gripper_rule} "
          f"vlm_prompt_style={args.vlm_prompt_style} MOTUS_FUSION_MASK={os.environ.get('MOTUS_FUSION_MASK', '')!r}")
    print("=" * 80)

    meta = {
        "meta_version": 1, "benchmark": "libero", "model": "motus", "timestamp": timestamp,
        "ckpt_path": str(args.ckpt_path), "config_path": str(args.config_path),
        "task_configs": list(args.task_configs), "task_indices": list(args.task_indices), "test_num": args.test_num,
        "seed": args.seed, "torch_seed": args.torch_seed,
        "max_steps": {s: (args.max_steps_override if args.max_steps_override > 0 else MAX_STEPS[s]) for s in args.task_configs},
        "num_steps_wait": args.num_steps_wait, "replan_steps": args.replan_steps, "chunk_size": policy.chunk_size,
        "num_inference_steps": policy.num_inference_steps, "camera_size": args.camera_size, "canvas_hw": [384, 320],
        "image_orient": "rot180", "gripper_rule": args.gripper_rule, "vlm_prompt_style": args.vlm_prompt_style,
        "action_dim": ACTION_DIM, "state_dim": STATE_DIM,
        "libero_bddl_root": str(_libero()[1]("bddl_files")),
        "MOTUS_FUSION_MASK": os.environ.get("MOTUS_FUSION_MASK", ""),
        **fusion_meta,
    }
    with open(run_dir / (f"run_meta_resume_{timestamp}.json" if args.resume_dir else "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    runner = LiberoEpisodeRunner(policy, args)
    iter_pairs = parse_task_pairs(args.task_pairs) if args.task_pairs else \
        [(c, i) for c in args.task_configs for i in args.task_indices]
    with open(results_path, "a", buffering=1) as results_f:
        for job_i, (suite, task_idx) in enumerate(iter_pairs, 1):
            print("\n" + "#" * 80 + f"\n[{job_i}/{len(iter_pairs)}] suite={suite}  task_idx={task_idx}\n" + "#" * 80)
            if (suite, task_idx) in done_keys:
                print(f"  [skip] ({suite}, {task_idx}) already in results.jsonl")
                continue
            task_name = _libero()[0].get_benchmark_dict()[suite]().get_task(task_idx).name
            task_video_dir = run_dir / suite / f"{task_idx:02d}_{task_name}"
            if args.resume_dir and task_video_dir.exists() and any(task_video_dir.iterdir()):
                orphan = task_video_dir.parent / f"{task_video_dir.name}_orphan_{timestamp}"
                task_video_dir.rename(orphan)
                print(f"  [orphan] moved {task_video_dir.name}/ -> {orphan.name}/")
            try:
                suc, n, task_name, task_language = run_task_pair(runner, suite, task_idx, task_video_dir, args)
            except Exception as e:
                logging.exception(f"Rollout crashed for {suite}/{task_idx}: {e}")
                with open(errors_path, "a", buffering=1) as ef:
                    ef.write(json.dumps({"task_config": suite, "task_idx": task_idx, "task_name": task_name,
                                         "error": str(e), "traceback": traceback.format_exc(),
                                         "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S")}) + "\n")
                continue
            results_f.write(json.dumps({
                "task_config": suite, "task_idx": task_idx, "task_name": task_name, "task_language": task_language,
                "suc": int(suc), "test_num": int(n), "success_rate": (suc / n) if n else 0.0,
            }) + "\n")
            results_f.flush()
            if job_i == 1:
                fusion_length_check(policy, fusion_meta)

    print("\n" + "=" * 80 + "\nAggregating results...")
    aggregate_and_write(results_path, summary_path)
    print(f"Summary written to {summary_path}")
    if errors_path.exists():
        print(f"WARNING: some pairs crashed, see {errors_path} (resume will retry them)")
    print(f"All outputs under {run_dir}")


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
