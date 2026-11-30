# Motus with sparsified expert connectivity

This directory holds the Motus code used in *Less Fusion, Same Action: Revisiting Redundant Connectivity in
Mixture-of-Transformer based Robot Policy Models*. It is [Motus](https://github.com/motus-robotics/Motus) at
commit `f771216` plus the changes listed below; everything else is upstream code. Installation, the pretrained
checkpoints (`Motus`, `Motus_robotwin2`, Wan2.2-TI2V-5B, Qwen3-VL-2B-Instruct) and the RoboTwin data pipeline
follow the upstream documentation (`TRAINING.md`, `INFERENCE.md`, `DATA_FORMAT.md` and the upstream README, kept as
`README_upstream.md`). The exact delta against upstream is `../../patches/Motus.patch`.

## What was added

| Where | What |
|---|---|
| `train/fusion_mask.py` (identical copy in `inference/robotwin/Motus/`) | The sparsification mask (early-layer / random): a pre-softmax score mask installed on the 30 joint self-attention blocks, by the same code in training and evaluation |
| `bak/wan/modules/attention.py`, `bak/wan/modules/model.py` (both copies) | An eager attention path that applies the mask when `MOTUS_FUSION_MASK=1`; the joint self-attention hands its module to the hook |
| `train/train.py` | `--fusion / --fusion_layers / --random_seed`; steps counted in optimizer updates with gradient accumulation (`accelerator.accumulate`), so `max_steps` and the intervals are optimizer updates; a collective final save; `finetune.filter_action_io` |
| `models/motus.py` | `load_pretrain_weights(filter_action_io=False)` keeps the trained action encoder / decoder when starting from a Stage-3 checkpoint |
| `configs/robotwin_{early,random}.yaml`, `configs/libero{,_early,_random}.yaml` | The paper's arms |
| `data/libero/`, `data/robotwin2/` | LIBERO converter (HF `lerobot/libero` → Motus layout) with a `state_action_split` dataset option; a multi-GPU T5 fix in the RoboTwin converter |
| `inference/robotwin/Motus/` | RoboTwin 2.0 evaluation pool (`eval_pool_v2.sh`, `inference_runner.py`, `aggregate_results.py`) that loads the policy once per worker and installs the mask; `paths_config.yml` carries the fusion settings; T5 can stay on CPU |
| `inference/libero/` | LIBERO evaluation (`inference_libero_eval.py`, `eval_pool_libero.sh`) |
| `scripts/less_fusion/` | Training launchers for the paper's arms |
| `train/test_fusion_mask.py` | Mask unit tests, including the masks the paper's random arms used |

## Fusion patterns: paper ↔ code

Motus fuses three experts (Video, Action, Und) in one joint self-attention per layer: a 3 × 3 grid of
(query expert, key expert) blocks, 270 blocks over the 30 layers. The three diagonal blocks of a layer are
within-expert attention, the six off-diagonal ones are cross-expert attention.

| Paper | Flags | Removed blocks |
|---|---|---|
| Dense | `--fusion dense` (default) | none |
| Early-half fusion (N = 15) | `--fusion early --fusion_layers 15` | the 6 cross-expert blocks of layers 15–29 (90 blocks) |
| Early-layer fusion, N layers | `--fusion early --fusion_layers N` | the cross-expert blocks of layers N–29 |
| Random (ρ = 0.5) | `--fusion random --random_seed <seed>` (default 42) | 45 of each query expert's 90 blocks, at most 2 per layer (135 blocks) |

The same flags go to training (`train/train.py`) and to evaluation (`inference_runner.py` through
`paths_config.yml`, `inference_libero_eval.py` through `--args.fusion ...`). The mask lives in the forward
pass, not in the checkpoint: evaluate a checkpoint with the settings it was trained with. A different seed
is a different random mask.

## Training

**RoboTwin 2.0.** Dense is the released `Motus_robotwin2` checkpoint evaluated as is. The sparse arms start
from its weights and run 40k optimizer updates under their mask (effective batch 256, lr 5e-5 near-constant,
warm-up 200). Set `dataset_dir` and the model paths in the config, then:

```bash
bash scripts/less_fusion/train_robotwin.sh early  robotwin_early15
bash scripts/less_fusion/train_robotwin.sh random robotwin_random
```

**LIBERO.** Convert the data with `python data/libero/libero_converter.py --dataset-root ... --output-root ...
--wan-path ...`, train the dense reference (30k updates from the released Stage-2 `Motus`), then the sparse
arms from its 15k checkpoint (15k updates; `finetune.checkpoint_path` in `configs/libero_early.yaml` /
`configs/libero_random.yaml`):

```bash
bash scripts/less_fusion/train_libero.sh dense  libero_dense
bash scripts/less_fusion/train_libero.sh early  libero_early15
bash scripts/less_fusion/train_libero.sh random libero_random
```

The configs assume 8 GPUs; on fewer GPUs raise `gradient_accumulation_steps` to keep the effective batch at 256.

## Evaluation

- RoboTwin 2.0: fill in `inference/robotwin/Motus/paths_config.yml` (RoboTwin checkout, environment,
  checkpoint and model paths, and the `fusion*` fields of the checkpoint), then
  `bash inference/robotwin/Motus/eval_pool_v2.sh`. 100 episodes per task and setting (`demo_clean`,
  `demo_randomized`); `aggregate_results.py` writes `summary.json`.
- LIBERO: `MOTUS_LIBERO_ENV=<env> GPUS="0 1 2 3" bash inference/libero/eval_pool_libero.sh new
  --ckpt <checkpoint_step_N/pytorch_model> --tag <tag> --extra-args "--args.fusion early --args.fusion_layers 15"`.
  50 episodes per task; the in-process evaluator is `inference/libero/inference_libero_eval.py`.

Both evaluators print the installed mask and check after the first forward pass that the hook fired with
the expected sequence layout.

## Tests

`python train/test_fusion_mask.py` (CPU): mask construction for both benchmarks' sequence layouts, the random
mask construction, NaN safety, and that the evaluation copy of the module is identical.
