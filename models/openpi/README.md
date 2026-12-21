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
| `src/openpi/models_pytorch/fusion_mask.py` | The sparsification mask (Dense / Early-layer fusion / Random), selected by the `PI05_FUSION*` environment variables at training time, recorded in the checkpoint's `fusion.json` and read back from there at serving time; applied by the same code in training and serving |
| `src/openpi/models_pytorch/pi0_pytorch.py`, `src/openpi/models_pytorch/gemma_pytorch.py`, `src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py` | Per-layer attention masks in the training (joint) and inference (KV-cache) paths |
| `scripts/train_pytorch.py` | fp32 master weights + bf16 autocast (`OPENPI_AMP`), EMA (`OPENPI_EMA`, `OPENPI_EMA_DECAY`), gradient accumulation (`OPENPI_GRAD_ACCUM`), fused AdamW (`OPENPI_ADAMW_FUSED`), `OPENPI_RANK8_TWEAKS` (TF32 matmuls, cudnn.benchmark and DDP static_graph at 8 ranks), a multi-rank overwrite fix, the fusion pattern resolved at start-up (explicit variables, else the resumed / init checkpoint's `fusion.json`) and written to every checkpoint's `fusion.json` |
| `scripts/serve_policy.py`, `src/openpi/policies/policy_config.py` | Fail-fast check of the fusion variables; `create_trained_policy` reads the checkpoint's `fusion.json` and checks the variables against it |
| `src/openpi/training/config.py` | `pi05_robotwin_cotrain` config; quantile normalization restored for the pi05 configs; RoboCasa imports made optional |
| `src/openpi/policies/policy_config.py`, `src/openpi/serving/websocket_policy_server.py` | RoboCasa / GR00T data utilities imported only when available; no server-side websocket keepalive pings (the first request's `torch.compile` autotune exceeds the ping timeout and would drop the client) |
| `robotwin/` | RoboTwin 2.0 evaluation adapter (`policy_pi05_ws`, a websocket client policy for RoboTwin's harness) |
| `scripts/less_fusion/` | Training launchers for the paper's arms |
| `tests/fusion_mask_check.py`, `tests/fusion_metadata_check.py` | Mask unit tests and a GPU integration check; checks of the `fusion.json` record (round trip, resolution against the variables) |
| `src/openpi/models/pi0_config.py` (`prefix_num_layers`), `src/openpi/models/model.py`, `src/openpi/models_pytorch/pi0_pytorch.py`, `src/openpi/models_pytorch/gemma_pytorch.py`, `src/openpi/policies/policy_config.py` | Deployment under early-layer fusion: the PaliGemma text stack built with N layers, the action expert at full depth with its layers ≥ N attending only the action tokens (`PI0Pytorch._expert_tower_structural`); the depth is read from the checkpoint's `structural_prune.json` or `PI05_PREFIX_LAYERS`; `sample_actions` split into a conditioning and a denoising stage |
| `deploy/truncate_checkpoint.py`, `deploy/bench.py`, `tests/truncate_checkpoint_check.py` | Deployment checkpoint (pure Python), latency / memory bench and the equivalence gates against the masked full model |

## Fusion patterns: paper ↔ code

π0.5 has two experts: **Und** (image, language and state tokens; openpi's *prefix*) and **Action** (openpi's
*suffix*). Und queries only read Und keys, so sparsification acts on the Action expert's 18 layers × 2 key blocks
(*cross* = Und keys, *within* = Action keys).

| Paper | `PI05_FUSION` | Parameters | Removed blocks |
|---|---|---|---|
| Dense | `dense` (what a run inherits when its init checkpoint has no record) | – | none |
| Early-layer fusion, N layers | `early` | `PI05_FUSION_LAYERS=N` | cross block of layers N–17 |
| Early-half fusion (N = 9, the paper's setting) | `early` | `PI05_FUSION_LAYERS=9` | cross block of layers 9–17 |
| Random (ρ = 0.5) | `random` | `PI05_RANDOM_SEED=<seed>` | one of the two blocks in every layer, drawn from the seed |

The variables select the pattern at training time. **A checkpoint carries its pattern:**

- **Training writes it:** `scripts/train_pytorch.py` writes `fusion.json` next to `model.safetensors` in every checkpoint.
- **Loading reads it by default:** `create_trained_policy`, hence `scripts/serve_policy.py`, serves a checkpoint without
  any variable and pins the resolved pattern on the loaded model.
- **The variables are optional.** Any `PI05_FUSION*` variable that is set must agree with the record, or loading is
  refused; this holds for serving and for `--resume`.
- **A checkpoint without `fusion.json`** (the upstream releases, older runs) is served as before: the variables as
  given, dense by default.
- **`--resume`:** the resumed checkpoint's record decides; variables describing another pattern are refused.
- **A new run from a checkpoint** (`--pytorch-weight-path`): the variables that are set win and the others come from the
  starting checkpoint's record; with none set, the run inherits its pattern, dense if it has none. The launchers always
  set the pattern.

The mask itself is applied at forward time. Training and serving log `[fusion] FusionSpec(...)` with the source of the
pattern at start-up and fail on a mistyped variable. A different seed is a different random mask.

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
(optimizer and schedule restart) and train for another 200k steps under their mask. Global batch 128, lr 5e-5 after a
2k-step warm-up with cosine decay to 5e-6 over the 200k steps (the early-layer-fusion arm uses 1e-5 constant after the
warm-up), AdamW (0.9, 0.95) with weight decay 1e-10 and gradient clipping 1.0, fp32 master weights + bf16 autocast, no
EMA, 8 GPUs. The `pi05_robotwin_cotrain` config's own defaults are the RoboTwin leaderboard protocol; the launcher
passes these values as flags.

```bash
INIT=<pi05_base pytorch weights dir>                               bash scripts/less_fusion/train_robotwin.sh dense  pi05_robotwin_dense
INIT=checkpoints/pi05_robotwin_cotrain/pi05_robotwin_dense/200000  bash scripts/less_fusion/train_robotwin.sh early  pi05_robotwin_early9
INIT=checkpoints/pi05_robotwin_cotrain/pi05_robotwin_dense/200000  bash scripts/less_fusion/train_robotwin.sh random pi05_robotwin_random
```

The Dense reference is released as
[`Songyao-Jin/less-fusion-pi05-robotwin-dense`](https://huggingface.co/Songyao-Jin/less-fusion-pi05-robotwin-dense): download it
(`huggingface_hub.snapshot_download`) and pass that directory as `INIT` to train the sparse arms without the dense run.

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
optimizer state, `assets/` with the normalization statistics and `fusion.json` with the run's fusion pattern; about
40 GB each, 55 GB with the EMA copy) every `SAVE_INTERVAL` steps (default 5000); `RESUME=1` continues a run. The
launcher headers list the remaining variables.

## Evaluation

Start a policy server on the checkpoint, then run the benchmark client against it. The server reads the pattern from
the checkpoint's `fusion.json`; a checkpoint written before the record existed takes the arm's variables
(`PI05_FUSION=early PI05_FUSION_LAYERS=9 python scripts/serve_policy.py ...`), which are otherwise optional and must
agree with the record:

```bash
python scripts/serve_policy.py --port 8000 \
    policy:checkpoint --policy.config=pi05_robotwin_cotrain --policy.dir=checkpoints/pi05_robotwin_cotrain/<exp_name>/<step>
```

- **RoboTwin 2.0**: see `robotwin/README.md` (adapter `policy_pi05_ws`; 100 episodes per task and setting; 10 of the
  50 predicted actions executed per inference).
- **LIBERO**: upstream `examples/libero/main.py` per suite with `--args.num-trials-per-task 50`, against a server
  started with `--policy.config=pi05_libero` (LIBERO is the submodule `third_party/libero`; see
  `examples/libero/README.md`).

## Deployment under early-layer fusion

Under early-layer fusion with N layers the action expert stops reading the Und expert at layers ≥ N, and the Und
expert carries no loss of its own, so the PaliGemma text layers ≥ N are never used at inference. A deployment
checkpoint drops them: `Pi0Config.prefix_num_layers = N` builds the text stack with N layers and keeps the action
expert at full depth, whose layers ≥ N attend only the action tokens (`PI0Pytorch._expert_tower_structural`). SigLIP,
the language embedding and the expert are untouched. Such a checkpoint is served without the fusion variables: its
depth is read from `structural_prune.json` next to `model.safetensors` (`PI05_PREFIX_LAYERS=N` requests the same build
from a full checkpoint) and its `fusion.json` records early-layer fusion with N layers.

```bash
# write the deployment checkpoint: PaliGemma text layers >= 9 removed, structural_prune.json and fusion.json (early / 9)
# written (pure Python; the source must record early-layer fusion with N = 9, or carry no record)
python deploy/truncate_checkpoint.py checkpoints/pi05_robotwin_cotrain/<exp_name>/200000 ckpts/early9_deploy --layers 9

# serve it like any checkpoint, without PI05_FUSION*
python scripts/serve_policy.py --port 8000 policy:checkpoint --policy.config=pi05_robotwin_cotrain --policy.dir=ckpts/early9_deploy

# equivalence gates on one GPU: the structural expert loop against the HF expert path, the truncated build against the
# full build under the mask (cache layers 0..N-1 and actions), the truncated file against the in-memory truncation
python deploy/bench.py --mode equiv --ckpt <full early-half checkpoint> --config pi05_robotwin_cotrain --layers 9 \
    --truncated ckpts/early9_deploy --dtype float32

# latency, memory and KV cache (the setting of the paper's deployment table: one GPU, eager PyTorch, batch size 1)
python deploy/bench.py --ckpt <full checkpoint> --config pi05_robotwin_cotrain                  # dense
python deploy/bench.py --ckpt ckpts/early9_deploy --config pi05_robotwin_cotrain                # early-half, deployed
```

The full checkpoint stays the one to fine-tune or to serve under the mask; the deployment checkpoint is inference only
(the joint training forward refuses it). `--config` is `pi05_libero` for the LIBERO arms.

## Tests

`python tests/truncate_checkpoint_check.py` checks the checkpoint truncation on CPU (no torch needed).
`python tests/fusion_metadata_check.py` checks the `fusion.json` record on CPU (torch needed): round trip, resolution
against the variables at serving and training time, the truncation script's record.
`python tests/fusion_mask_check.py --skip-integration` runs the mask-construction checks on CPU; with
`--ckpt <pytorch weights dir>` on a GPU it also verifies that the masks change the model outputs (no silent no-op) and
that the N = 18 mask is bit-identical to Dense.
