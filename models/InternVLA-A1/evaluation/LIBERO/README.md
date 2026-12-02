# LIBERO evaluation for InternVLA-A1

In-process port of the InternVLA-A1.5 LIBERO protocol, wired to this fork's policy loading and to the forward-time
fusion mask (`lerobot.policies.InternVLA_A1_3B.fusion_mask`, shared with the RoboTwin evaluation).

## Data / training

* Dataset: `lerobot/libero` (LeRobot v3.0, `robot_type=panda`, the four LIBERO suites `no_noops`, 1693 episodes,
  256x256). Place it at `${HF_HOME}/lerobot/lerobot/libero`. The `panda` mapping of
  `src/lerobot/transforms/constants.py` fits it: `observation.images.image -> image0` (agentview),
  `observation.images.image2 -> image1` (wrist); the third camera slot is synthesized (`ones_like`, mask=False).
* Actions are LIBERO's OSC deltas with a **signed** gripper (`+1` close / `-1` open), so train with
  `--dataset.action_mode=abs` (no subtract-state) and the dataset's own `meta/stats.json`
  (`use_external_stats=false`); `delta` would crash (state 8 vs action 7).
* Launcher: `scripts/less_fusion/train_libero.sh` (dense / early / random).

## Eval protocol (A1.5 parity)

| item | value |
|---|---|
| suites / max steps | spatial 220, object 280, goal 300, libero_10 520 |
| episodes per task | 50 = the LIBERO init states, in order |
| dummy steps | 10 x `[0]*6+[-1]` before the policy acts |
| render | `OffScreenRenderEnv` 256x256, `env.seed` once per task |
| success | the `done` flag of `env.step` (LIBERO sets it from `_check_success`) |
| images | agentview + eye-in-hand, rotated 180 deg (`[::-1, ::-1]`), resized 224 (pad) |
| state | `eef_pos(3) + quat2axisangle(eef_quat)(3) + gripper_qpos(2)` |
| chunk | 50 predicted, `replan_steps=8` executed, then re-plan |
| history | each camera slot = `[frame 15 env steps ago, current]` (clamped at episode start) |
| gripper | sign-binarized (`gripper_rule=auto` reads the stats; A1.5's `<0.5` rule is for {0,1} datasets and would invert it here) |
| action_dim | from `stats.json["panda"]` (7), NOT `config.output_features` (32 = padded) |
| actions | clipped to the dataset's min / max (`clip_to_stats=True`) |

## Running

Environment: the training environment plus LIBERO (`Lifelong-Robot-Learning/LIBERO`, with robosuite and MuJoCo EGL
rendering); `LIBERO_ROOT` is added to `PYTHONPATH` by the pool.

```bash
# single worker (debug)
PYTHONPATH=/path/to/LIBERO MUJOCO_GL=egl python evaluation/LIBERO/inference_libero_eval.py \
    --args.ckpt_path outputs/qwena1/<run>/checkpoints/050000/pretrained_model \
    --args.task_pairs spatial:0,goal:3 --args.test_num 5

# the paper's protocol: 4 suites x 10 tasks x 50 episodes, 8 GPUs x 2 workers
LIBERO_ROOT=/path/to/LIBERO GPUS="0 1 2 3 4 5 6 7" PER_GPU=2 SUITES=all \
    bash evaluation/LIBERO/eval_pool_libero.sh new \
         --ckpt outputs/qwena1/<run>/checkpoints/050000/pretrained_model --test-num 50 --tag random_50k --yes
```

The pattern comes from the checkpoint: `--args.fusion auto` / `--fusion auto` (the defaults) read the
`fusion` / `fusion_layers` / `random_seed` record of its `config.json`. An explicit `--args.fusion` / `--fusion` is
optional and must agree with the record; a checkpoint written before the record existed is evaluated dense by default
or under the flags given. The worker logs `[fusion] ...` with the removed blocks and the source of the pattern at
start-up and, after the first forward, the sequence layout the mask used; the pool's `run_meta.json` records the
flags and the checkpoint's record. The pool needs bash ≥ 5.1.

Outputs: `<output_root>/eval_pool_libero_<ts>_<tag>/run_meta.json` (the pool's settings) and, under `run/`,
`results.jsonl` (one line per task), `errors.jsonl` (crashed tasks, retried on `resume`), `summary.json` (per-suite
means and the overall mean), one `run_meta_resume_<ts>.json` per worker and the videos
`<suite>/NN_<task>/{success,failure}_<k>.mp4`.
