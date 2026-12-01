# π0.5 (openpi) with sparsified expert connectivity

The π0.5 code of *Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot
Policy Models*: the PyTorch training and serving path of openpi with the paper's expert-connectivity masks.

| Upstream | Commit | Benchmarks | License | Delta |
|---|---|---|---|---|
| [robocasa-benchmark/openpi](https://github.com/robocasa-benchmark/openpi), a fork of [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | [`5a6beda`](https://github.com/robocasa-benchmark/openpi/commit/5a6beda9ff99da30b4e1b59320f6a32971d7c397) | RoboTwin 2.0, LIBERO | Apache 2.0 (upstream `LICENSE`, unchanged; our changes under the same license) | [`patches/openpi.patch`](../../patches/openpi.patch) |

Everything not listed under *What was added* is upstream code, kept with its documentation (`README_upstream.md`,
`docs/`, `examples/`).

## What was added

| Where | What |
|---|---|
| `src/openpi/models_pytorch/fusion_mask.py` | The sparsification mask (Dense / Early-layer fusion / Random), configured by the `PI05_FUSION*` environment variables and applied by the same code in training and serving |
| `src/openpi/models_pytorch/pi0_pytorch.py`, `src/openpi/models_pytorch/gemma_pytorch.py`, `src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py` | Per-layer attention masks in the training (joint) and inference (KV-cache) paths |
| `scripts/train_pytorch.py` | fp32 master weights + bf16 autocast (`OPENPI_AMP`), EMA (`OPENPI_EMA`, `OPENPI_EMA_DECAY`), gradient accumulation (`OPENPI_GRAD_ACCUM`), fused AdamW (`OPENPI_ADAMW_FUSED`), `OPENPI_RANK8_TWEAKS` (TF32 matmuls, cudnn.benchmark and DDP static_graph at 8 ranks), a multi-rank overwrite fix, fail-fast check of the fusion variables |
| `scripts/serve_policy.py` | Fail-fast check of the fusion variables |
| `src/openpi/training/config.py` | `pi05_robotwin_cotrain` config; quantile normalization restored for the pi05 configs; RoboCasa imports made optional |
| `src/openpi/policies/policy_config.py`, `src/openpi/serving/websocket_policy_server.py` | RoboCasa / GR00T data utilities imported only when available; no server-side websocket keepalive pings (the first request's `torch.compile` autotune exceeds the ping timeout and would drop the client) |
| `robotwin/` | RoboTwin 2.0 evaluation adapter (`policy_pi05_ws`, a websocket client policy for RoboTwin's harness) |
| `scripts/less_fusion/` | Training launchers for the paper's arms |
| `tests/fusion_mask_check.py` | Mask unit tests and a GPU integration check |

## Fusion patterns: paper ↔ code

π0.5 has two experts: **Und** (image, language and state tokens; openpi's *prefix*) and **Action** (openpi's
*suffix*). Und queries only read Und keys, so sparsification acts on the Action expert's 18 layers × 2 key blocks
(*cross* = Und keys, *within* = Action keys).

| Paper | `PI05_FUSION` | Parameters | Removed blocks |
|---|---|---|---|
| Dense | `dense` (default) | – | none |
| Early-layer fusion, N layers | `early` | `PI05_FUSION_LAYERS=N` | cross block of layers N–17 |
| Early-half fusion (N = 9, the paper's setting) | `early` | `PI05_FUSION_LAYERS=9` | cross block of layers 9–17 |
| Random (ρ = 0.5) | `random` | `PI05_RANDOM_SEED=<seed>` | one of the two blocks in every layer, drawn from the seed |

The mask is applied at forward time and is not stored in the checkpoint: serve and evaluate a checkpoint with the
same variables it was trained with. Training and serving log `[fusion] FusionSpec(...)` at start-up and fail on a
mistyped variable. A different seed is a different random mask.

## Setup

The PyTorch path of openpi needs, on top of the upstream installation (`uv sync`, see `README_upstream.md`):

1. `transformers==4.53.2` with the patched Gemma / PaliGemma / SigLIP modules copied over the installed package
   (the model refuses to build without them):
   ```bash
   cp -r src/openpi/models_pytorch/transformers_replace/* $(python -c "import transformers, os; print(os.path.dirname(transformers.__file__))")/
   ```
2. The released JAX checkpoints, `gs://openpi-assets/checkpoints/pi05_base` (RoboTwin) and
   `gs://openpi-assets/checkpoints/pi05_libero` (LIBERO), converted to PyTorch:
   ```bash
   JAX_PLATFORMS=cpu python examples/convert_jax_model_to_pytorch.py \
       --checkpoint_dir <jax checkpoint dir> --config_name pi05_robotwin_cotrain --output_path <pytorch weights dir>
   ```
   `--config_name pi05_libero` for the LIBERO checkpoint. The default `--precision bfloat16` is what the paper used;
   with `OPENPI_AMP=1` the trainer keeps fp32 master copies of the weights.

## Training

### Data

- **RoboTwin 2.0**: the LeRobot v2.1 conversion of the 27,500-episode RoboTwin 2.0 demonstration set (50 tasks ×
  (50 clean + 500 randomized) episodes; on Hugging Face as
  [`yuanty/robotwin2.0-fastwam`](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam)), placed at
  `$HF_LEROBOT_HOME/robotwin2.0`, followed by the normalization statistics of the config (quantile normalization):
  ```bash
  python scripts/compute_norm_stats.py --config-name pi05_robotwin_cotrain   # -> assets/pi05_robotwin_cotrain/robotwin2.0/
  ```
- **LIBERO**: `physical-intelligence/libero` as in the upstream `pi05_libero` config; the released checkpoint already
  carries its normalization statistics.

### RoboTwin 2.0

The Dense reference is `pi05_base` fine-tuned for 200k steps; the sparse arms start from the Dense reference's weights
(optimizer and schedule restart) and train for another 200k steps under their mask. Global batch 128, lr 5e-5 constant
after a 2k-step warm-up, AdamW (0.9, 0.95) with weight decay 1e-10 and gradient clipping 1.0, fp32 master weights +
bf16 autocast, no EMA, 8 GPUs. The `pi05_robotwin_cotrain` config's own defaults are the RoboTwin leaderboard
protocol; the launcher passes the paper's values as flags.

```bash
INIT=<pi05_base pytorch weights dir>                               bash scripts/less_fusion/train_robotwin.sh dense  pi05_robotwin_dense
INIT=checkpoints/pi05_robotwin_cotrain/pi05_robotwin_dense/200000  bash scripts/less_fusion/train_robotwin.sh early  pi05_robotwin_early9
INIT=checkpoints/pi05_robotwin_cotrain/pi05_robotwin_dense/200000  bash scripts/less_fusion/train_robotwin.sh random pi05_robotwin_random
```

### LIBERO

Dense is the released `pi05_libero` checkpoint evaluated as is. The sparse arms start from it and run 30k steps of the
unchanged `pi05_libero` config: global batch 256, lr 5e-5 constant after a 10k-step warm-up, EMA 0.999, fp32 master
weights + bf16 autocast, 8 GPUs with `OPENPI_RANK8_TWEAKS=1`.

```bash
INIT=<pi05_libero pytorch weights dir>  bash scripts/less_fusion/train_libero.sh early  pi05_libero_early9
INIT=<pi05_libero pytorch weights dir>  bash scripts/less_fusion/train_libero.sh random pi05_libero_random
```

### Checkpoints

Both launchers take 8 GPUs and one micro-batch per step on 141 GB cards; on smaller cards raise `OPENPI_GRAD_ACCUM`
(same global batch, smaller micro-batches). Checkpoints land in `checkpoints/<config>/<exp_name>/<step>/` (weights,
optimizer state and `assets/` with the normalization statistics; about 40 GB each, 55 GB with the EMA copy) every
`SAVE_INTERVAL` steps (default 5000); `RESUME=1` continues a run. The launcher headers list the remaining variables.

## Evaluation

Start a policy server with the arm's variables, then run the benchmark client against it:

```bash
PI05_FUSION=early PI05_FUSION_LAYERS=9 python scripts/serve_policy.py --port 8000 \
    policy:checkpoint --policy.config=pi05_robotwin_cotrain --policy.dir=checkpoints/pi05_robotwin_cotrain/<exp_name>/<step>
```

- **RoboTwin 2.0**: see `robotwin/README.md` (adapter `policy_pi05_ws`; 100 episodes per task and setting; 15 of the
  50 predicted actions executed per inference).
- **LIBERO**: upstream `examples/libero/main.py` per suite with `--args.num-trials-per-task 50`, against a server
  started with `--policy.config=pi05_libero` (LIBERO is the submodule `third_party/libero`; see
  `examples/libero/README.md`).

## Tests

`python tests/fusion_mask_check.py --skip-integration` runs the mask-construction checks on CPU; with
`--ckpt <pytorch weights dir>` on a GPU it also verifies that the masks change the model outputs (no silent no-op) and
that the N = 18 mask is bit-identical to Dense.
