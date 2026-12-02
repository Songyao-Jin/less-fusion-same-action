# robotwin — π0.5 on RoboTwin 2.0

- Training config: `pi05_robotwin_cotrain` in `src/openpi/training/config.py` (mirrors RoboTwin's official
  `policy/pi05` `pi05_aloha_full_base`: pi05_base init, full finetune, 3 cameras, task-string prompts).
  Data: the LeRobot v2.1 RoboTwin 2.0 set (27,500 episodes = 50 tasks x (50 clean + 500 randomized)),
  placed at `$HF_LEROBOT_HOME/robotwin2.0`. Launcher: `scripts/less_fusion/train_robotwin.sh`.
- Evaluation: RoboTwin's own harness (`script/eval_policy.py`, 100 episodes per task x config) through
  `policy_pi05_ws/`, a copy of RoboTwin's `policy/pi05` glue whose model class talks to an openpi websocket
  server (`scripts/serve_policy.py --policy.config=pi05_robotwin_cotrain`; the fusion pattern comes from the
  checkpoint's `fusion.json`, the `PI05_FUSION*` variables are optional and must agree with it) instead of loading
  JAX in-process. Copy the directory to `<RoboTwin>/policy/pi05_ws/`
  and run `bash policy/pi05_ws/eval.sh <task> <demo_clean|demo_randomized> <tag> <seed> <gpu> <port>`.
- `pi0_step: 15` in `deploy_policy.yml`: 15 of the 50 predicted actions are executed per inference (paper protocol).
