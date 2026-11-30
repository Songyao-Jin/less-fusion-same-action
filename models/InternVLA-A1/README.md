# InternVLA-A1 with sparsified expert connectivity

This directory holds the InternVLA-A1 code used in *Less Fusion, Same Action: Revisiting Redundant Connectivity in
Mixture-of-Transformer based Robot Policy Models*. It is [InternVLA-A1](https://github.com/Sage-PhysicalAI/InternVLA-A-series)
at commit `a370759` plus the changes listed below; everything else is upstream code, kept with its documentation
(`README_upstream.md`, `tutorials/`, `evaluation/RoboTwin/README.md`). The exact delta against upstream is
`../../patches/InternVLA-A1.patch`.

**License.** Upstream InternVLA-A1 is released under CC BY-NC-SA 4.0 (`LICENSE`; non-commercial, share-alike). The
changes in this directory and the fine-tuned InternVLA-A1 checkpoints we release are therefore under CC BY-NC-SA 4.0 as
well, unlike the other model directories of this repository.

## What was added

| Where | What |
|---|---|
| `src/lerobot/policies/InternVLA_A1_3B/fusion_mask.py` | The sparsification mask: `FusionSpec`, the per-layer block masks of the early-layer and random patterns, an eager attention kernel that applies them (pre-softmax in training, post-softmax in evaluation), and the install functions used by the trainer and the evaluation harnesses |
| `src/lerobot/scripts/lerobot_train_with_fusion_mask.py` | `lerobot_train.py` with `--fusion / --fusion_layers / --random_seed` and the mask installed on the policy before DDP wrapping |
| `src/lerobot/policies/InternVLA_A1_3B/modeling_internvla_a1.py` | `sample_actions` derives the Gen tokens' position ids from the pad masks like training's `forward` does; with a masked camera slot (the synthesized third camera of two-camera data such as LIBERO) the old `arange` shifted the Act expert's RoPE positions at inference |
| `evaluation/RoboTwin/inference_full_eval.py`, `eval_pool.sh`, `aggregate_eval_results.py` | RoboTwin 2.0 evaluation: one policy load per worker, 50 tasks × clean / randomized, resumable pool |
| `evaluation/LIBERO/inference_libero_eval.py`, `eval_pool_libero.sh`, `README.md` | LIBERO evaluation (A1.5 protocol) for the two-camera LIBERO data |
| `evaluation/common/a1_eval_utils.py` | Policy loading and transforms shared by the two harnesses |
| `scripts/less_fusion/` | Training launchers for the paper's arms |
| `tests/test_fusion_mask.py` | CPU checks of the masks and of the training / evaluation equivalence |

## Fusion patterns: paper ↔ code

InternVLA-A1 fuses three experts, **Und** (Qwen3-VL), **Gen** and **Act**, in one layer-aligned joint attention: at
layer *L* the Act queries read the Und, Gen and Act keys of layer *L*, the Gen queries read the Und and Gen keys, Und
queries read only Und keys. Per layer that is five (query expert, key expert) blocks, 140 over the 28 layers, 84 of
them cross-expert.

| Paper | Flags | Removed blocks |
|---|---|---|
| Dense | `--fusion dense` (default) | none |
| Early-half fusion (N = 14) | `--fusion early --fusion_layers 14` | Act→Und, Act→Gen and Gen→Und of layers 14–27 (42 blocks) |
| Early-layer fusion, N layers | `--fusion early --fusion_layers N` | the same blocks of layers N–27 |
| Random (ρ = 0.5) | `--fusion random --random_seed <seed>` (default 42) | 42 of the 84 Act blocks, at most two per layer, plus one of the two Gen blocks in every layer (70 blocks) |

The same flags go to training (`lerobot_train_with_fusion_mask.py`) and evaluation (`--args.fusion ...` in the
harnesses, `--fusion ...` in the pools). The mask is applied at forward time, not stored in the checkpoint: evaluate a
checkpoint under the pattern it was trained with. Training masks the removed key blocks before the softmax of the
joint attention; evaluation, which runs one forward per expert over the KV cache, zeroes them after the softmax and
renormalises. The two are the same operation (`tests/test_fusion_mask.py` checks it). Trainer and harnesses log
`[fusion] ...` with the removed block counts, and the harnesses write them to `run_meta.json`. A different seed is a
different random mask.

## Training

Installation follows `tutorials/installation.md`. Both launchers wrap `accelerate launch`; `dense` runs the upstream
`lerobot_train.py`, `early` / `random` run `lerobot_train_with_fusion_mask.py`.

**RoboTwin 2.0** (paper Table 2). Dense is the released `InternRobotics/InternVLA-A1-3B-RoboTwin` checkpoint evaluated
as is. The sparse arms start from its weights and run 200k optimizer steps under their mask: 8 GPUs × batch 16 = 128,
lr 5e-5 → 5e-6 (cosine over the 200k steps, 2k warm-up), seed 42, delta actions normalised with the external
`aloha/delta` stats. Data: `hxma/RoboTwin-LeRobot-v3.0` and the aggregated stats, prepared as in
`tutorials/finetune_internvla_a1_with_robotwin.md`.

```bash
HF_HOME=/path/to/hf bash scripts/less_fusion/train_robotwin.sh early
HF_HOME=/path/to/hf bash scripts/less_fusion/train_robotwin.sh random
```

**LIBERO** (paper Table 3). Data: `lerobot/libero` (LeRobot v3.0, the four suites; absolute actions, the dataset's own
stats, see `evaluation/LIBERO/README.md`). The dense reference runs 100k steps from `InternRobotics/InternVLA-A1-3B`
with the same optimizer settings; the paper's Dense is its 40k checkpoint. The sparse arms start from that 40k
checkpoint's weights with a fresh 100k schedule and were stopped after 60k steps; the paper evaluates their 50k
checkpoint.

```bash
HF_HOME=/path/to/hf bash scripts/less_fusion/train_libero.sh dense
HF_HOME=/path/to/hf PRETRAINED_PATH=outputs/qwena1/<dense run>/checkpoints/040000/pretrained_model \
    bash scripts/less_fusion/train_libero.sh early
HF_HOME=/path/to/hf PRETRAINED_PATH=outputs/qwena1/<dense run>/checkpoints/040000/pretrained_model \
    bash scripts/less_fusion/train_libero.sh random
```

Checkpoints land in `outputs/qwena1/<run>/checkpoints/<step>/pretrained_model`; `STEPS`, `SAVE_FREQ`, `FUSION_LAYERS`,
`RANDOM_SEED` and `PRETRAINED_PATH` are environment variables of the launchers.

## Evaluation

**RoboTwin 2.0.** Install RoboTwin 2.0 (the submodule `third_party/RoboTwin`) with its assets as described in
`evaluation/RoboTwin/README.md`. The pool runs one resident policy per worker and refills GPU
slots as tasks finish; the paper's protocol is 50 tasks × 100 episodes under both `demo_clean` and `demo_randomized`:

```bash
GPUS="0 1 2 3 4 5 6 7" PER_GPU=2 CONFIGS=both bash evaluation/RoboTwin/eval_pool.sh new \
    --ckpt outputs/qwena1/<run>/checkpoints/200000/pretrained_model --fusion early --fusion-layers 14 \
    --test-num 100 --tag early14 --yes
```

**LIBERO.** Install LIBERO (`Lifelong-Robot-Learning/LIBERO`) in the same environment; 4 suites × 10 tasks × 50
episodes with the A1.5 protocol (`evaluation/LIBERO/README.md`):

```bash
LIBERO_ROOT=/path/to/LIBERO GPUS="0 1 2 3 4 5 6 7" PER_GPU=2 SUITES=all bash evaluation/LIBERO/eval_pool_libero.sh new \
    --ckpt outputs/qwena1/<run>/checkpoints/050000/pretrained_model --fusion random --test-num 50 --tag random --yes
```

Both pools write `run/results.jsonl` (one line per task, resumable with `resume <run dir>`) and `run/summary.json`
(per-setting and overall means).

## Tests

```bash
python tests/test_fusion_mask.py   # CPU: block masks of both patterns, the seed-42 arrays, training == evaluation masking, the patched kernel
```
