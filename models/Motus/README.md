# Motus with sparsified expert connectivity

The Motus code of *Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot
Policy Models*: the upstream trainer and evaluators with the paper's expert-connectivity masks.

| Upstream | Commit | Benchmarks | License | Delta |
|---|---|---|---|---|
| [thu-ml/Motus](https://github.com/thu-ml/Motus) | [`f771216`](https://github.com/thu-ml/Motus/commit/f771216802b8a1601599422f12088bee3c068c14) | RoboTwin 2.0, LIBERO | Apache 2.0 (upstream `LICENSE`, unchanged; our changes under the same license) | [`patches/Motus.patch`](../../patches/Motus.patch) |

Everything not listed under *What was added* is upstream code. Installation, the pretrained checkpoints (`Motus`,
`Motus_robotwin2`, Wan2.2-TI2V-5B, Qwen3-VL-2B-Instruct) and the RoboTwin data pipeline follow the upstream
documentation (`TRAINING.md`, `INFERENCE.md`, `DATA_FORMAT.md` and the upstream README, kept as `README_upstream.md`).

## What was added

| Where | What |
|---|---|
| `train/fusion_mask.py` (identical copy in `inference/robotwin/Motus/fusion_mask.py`) | The sparsification mask (early-layer / random / cross-only random): a pre-softmax score mask installed on the 30 joint self-attention blocks, by the same code in training and evaluation; the checkpoint's fusion record (`fusion.json`: write, read, resolve against the flags) |
| `bak/wan/modules/attention.py`, `bak/wan/modules/model.py` (both copies) | An eager attention path that applies the mask when `MOTUS_FUSION_MASK=1`; the joint self-attention hands its module to the hook |
| `train/train.py` | `--fusion / --fusion_layers / --random_seed` (default `auto`: the record of the checkpoint the run starts from), the pattern written to every checkpoint's `pytorch_model/fusion.json`; steps counted in optimizer updates with gradient accumulation (`accelerator.accumulate`, counter kept in step with DeepSpeed across epochs), so `max_steps` and the intervals are optimizer updates; gradient clipping only outside DeepSpeed; a collective final save; `finetune.filter_action_io` |
| `models/motus.py` | `load_pretrain_weights(filter_action_io=False)` keeps the trained action encoder / decoder when starting from a Stage-3 checkpoint |
| `configs/robotwin_{early,random}.yaml`, `configs/libero{,_early,_random,_random_cross}.yaml` | The paper's arms (and the cross-only random control of Appendix F.2) |
| `data/libero/`, `data/robotwin2/` | LIBERO converter (HF `lerobot/libero` → Motus layout) with a `state_action_split` dataset option; a multi-GPU T5 fix in the RoboTwin converter, whose `config.yml` now writes the T5 embeddings the dataset requires (`enable_t5_embeddings: true`) |
| `inference/robotwin/Motus/` | RoboTwin 2.0 evaluation pool (`eval_pool_v2.sh`, `inference_runner.py`, `aggregate_results.py`; replaces upstream's `auto_eval.sh` / `eval.sh`) that loads the policy once per worker and installs the mask read from the checkpoint's `fusion.json` (`paths_config.yml` can pin it explicitly); T5 can stay on the CPU |
| `inference/libero/` | LIBERO evaluation (`inference_libero_eval.py`, `eval_pool_libero.sh`) |
| `scripts/less_fusion/` | Training launchers for the paper's arms |
| `train/test_fusion_mask.py` | Mask unit tests (four pinned reference masks: random and cross-only random, seeds 42 and 7) and the fusion-record helpers |

## Fusion patterns: paper ↔ code

Motus fuses three experts (Video, Action, Und) in one joint self-attention per layer: a 3 × 3 grid of
(query expert, key expert) blocks, 270 blocks over the 30 layers. The three diagonal blocks of a layer are
within-expert attention, the six off-diagonal ones are cross-expert attention.

| Paper | Flags | Removed blocks |
|---|---|---|
| Dense | `--fusion dense` (what a run inherits when its init checkpoint has no record) | none |
| Early-layer fusion, N layers | `--fusion early --fusion_layers N` | the 6 cross-expert blocks of layers N–29 |
| Early-half fusion (N = 15, the paper's setting) | `--fusion early --fusion_layers 15` | the same blocks of layers 15–29 (90 blocks) |
| Random (ρ = 0.5) | `--fusion random --random_seed <seed>` | 45 of each query expert's 90 blocks, at most 2 of the 3 key blocks of any (layer, query expert) row so no row is empty (135 blocks) |
| Cross-only Random (Appendix F.2, Table 22) | `--fusion random_cross --random_seed <seed>` | 30 of each query expert's 60 cross-expert blocks, sampled over all layers; within-expert blocks never removed (90 blocks, the budget of early-half fusion) |

The flags select the pattern at training time (`train/train.py`). **A checkpoint carries its pattern:**

- **Training writes it:** `fusion.json` next to the weights, `checkpoint_step_N/pytorch_model/fusion.json`, written
  before them.
- **Loading reads it by default (`auto`):** both evaluators, `inference/robotwin/Motus/inference_runner.py` through
  `paths_config.yml` and `inference/libero/inference_libero_eval.py` through `--args.fusion`.
- **The flags are optional.** If they are given anyway, they must describe the recorded pattern, or loading is refused;
  this holds for evaluation and for resuming.
- **A checkpoint without `fusion.json`** (the upstream releases, older runs) is evaluated as before: the flags as given,
  dense by default.
- **Resuming** (`resume.checkpoint_path`): the resumed checkpoint's record decides; a `--fusion` for another pattern is
  refused.
- **A new run from a checkpoint** (`finetune.checkpoint_path`): an explicit `--fusion` wins; without one, the run
  inherits the starting checkpoint's pattern, dense if it has none. The launchers always pass `--fusion`.

The mask itself lives in the forward pass. A different seed is a different random mask.

## Training

### Data

- **RoboTwin 2.0**: the upstream pipeline (`DATA_FORMAT.md`, `data/robotwin2/`), run with
  `data/robotwin2/robotwin_data_convert/config.yml` as shipped here so that the UMT5 embeddings are written.
- **LIBERO**: `python data/libero/libero_converter.py --dataset-root ... --output-root ... --wan-path ...` converts
  HF `lerobot/libero` into the Motus layout (needs `av`, `pandas` and `opencv-python` in addition to the training
  environment).

### Recipe

Effective batch 256 on 8 GPUs (micro-batch × accumulation × 8), AdamW (0.9, 0.95) with weight decay 0.01, lr 5e-5
with a 200-step warm-up and a near-constant schedule, bf16 with fp32 master weights (DeepSpeed ZeRO-1,
`configs/zero1.json`), no gradient clipping. `max_steps`, `save_interval`, `warmup_steps` and `cycle_length` count
optimizer updates. Checkpoints are written to `checkpoints/<config>/<run_name>/checkpoint_step_N/pytorch_model/`,
which is the directory the evaluators and `finetune.checkpoint_path` take; it holds the DeepSpeed model states and
`fusion.json`, the run's fusion pattern. The configs assume 8 GPUs; on fewer GPUs raise `gradient_accumulation_steps`
to keep the effective batch at 256.

### RoboTwin 2.0

Dense is the released `Motus_robotwin2` checkpoint evaluated as is. The sparse arms start from its weights and run
40k optimizer updates under their mask. Set `dataset_dir` and the model paths in the config, then:

```bash
bash scripts/less_fusion/train_robotwin.sh early  robotwin_early15
bash scripts/less_fusion/train_robotwin.sh random robotwin_random
```

### LIBERO

Train the dense reference (30k updates from the released Stage-2 `Motus`), then the sparse arms from its 15k
checkpoint (15k updates): set `finetune.checkpoint_path` in `configs/libero_early.yaml` and
`configs/libero_random.yaml` to `checkpoints/libero/libero_dense/checkpoint_step_15000/pytorch_model` for the run
names below.

```bash
bash scripts/less_fusion/train_libero.sh dense  libero_dense
bash scripts/less_fusion/train_libero.sh early  libero_early15
bash scripts/less_fusion/train_libero.sh random libero_random
bash scripts/less_fusion/train_libero.sh random_cross libero_random_cross   # the cross-only control of Appendix F.2 (Table 22)
```

The 15k dense checkpoint is released as
[`Songyao-Jin/less-fusion-motus-libero-dense`](https://huggingface.co/Songyao-Jin/less-fusion-motus-libero-dense): download it and
set `finetune.checkpoint_path` to `<download>/pytorch_model` to train the sparse arms without the dense run. The cross-only
random arm of Table 22 is released as
[`Songyao-Jin/less-fusion-motus-libero-random-cross`](https://huggingface.co/Songyao-Jin/less-fusion-motus-libero-random-cross).
Both repos carry `pytorch_model/fusion.json`, so the evaluators pick the pattern up themselves
(`--args.fusion random_cross --args.random_seed 42` is accepted as the same thing).

## Evaluation

Both evaluators print the installed mask and check after the first evaluated task that the hook fired with the
expected sequence layout.

### RoboTwin 2.0

Install `inference/robotwin/Motus/requirements.txt` into the RoboTwin environment and fill in
`inference/robotwin/Motus/paths_config.yml`: RoboTwin checkout, environment, checkpoint and model paths
(`t5_device: cpu` keeps ~11 GB of GPU memory free). The `fusion*` fields default to `auto`, the pattern recorded in the
checkpoint's `fusion.json`; a checkpoint without the record (the upstream `Motus_robotwin2`, older runs) takes them as
given, dense by default. Then, from this directory:

```bash
bash inference/robotwin/Motus/eval_pool_v2.sh
```

The runner adds this repository to the path itself; nothing is copied into the RoboTwin checkout. 100 episodes per
task and setting (`demo_clean`, `demo_randomized`); resumable; `aggregate_results.py` writes `summary.json`.

### LIBERO

The environment holds LIBERO (with robosuite), `tyro` and `imageio[ffmpeg]` on top of the training dependencies.
50 episodes per task; the in-process evaluator is `inference/libero/inference_libero_eval.py`:

```bash
MOTUS_LIBERO_ENV=<env> GPUS="0 1 2 3" bash inference/libero/eval_pool_libero.sh new \
    --ckpt <checkpoint_step_N/pytorch_model> --tag <tag>
```

The evaluator reads the arm's pattern from the checkpoint's `fusion.json`. `--extra-args` may still carry it
explicitly (`--args.fusion early --args.fusion_layers 15`, `--args.fusion random --args.random_seed 42`,
`--args.fusion random_cross --args.random_seed 42`), which is checked against the record; a checkpoint written before the
record existed needs it.

## Tests

`python train/test_fusion_mask.py` (CPU): mask construction for both benchmarks' sequence layouts, the random and
cross-only random mask construction (four pinned reference masks), NaN safety, the `fusion.json` record (round trip,
lookup, resolution against the flags), and that the evaluation copy of the module is identical.
