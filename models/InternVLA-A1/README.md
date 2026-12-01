# InternVLA-A1 with sparsified expert connectivity

The InternVLA-A1 code of *Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based
Robot Policy Models*: the upstream training and evaluation stack with the paper's expert-connectivity masks.

| Upstream | Commit | Benchmarks | License | Delta |
|---|---|---|---|---|
| [Sage-PhysicalAI/InternVLA-A-series](https://github.com/Sage-PhysicalAI/InternVLA-A-series) (formerly InternRobotics/InternVLA-A1; the A1 code is on its `InternVLA-A1` branch, `master` is A1.5) | [`a370759`](https://github.com/Sage-PhysicalAI/InternVLA-A-series/commit/a3707592607575aac35355ecf010264f666a700b) | RoboTwin 2.0, LIBERO | CC BY-NC-SA 4.0 (see below) | [`patches/InternVLA-A1.patch`](../../patches/InternVLA-A1.patch) |

Everything not listed under *What was added* is upstream code, kept with its documentation (`README_upstream.md`,
`tutorials/`, `evaluation/RoboTwin/README.md`).

**License.** Upstream InternVLA-A1 is released under CC BY-NC-SA 4.0 (`LICENSE`; non-commercial, share-alike). The
changes in this directory and the fine-tuned InternVLA-A1 checkpoints we release are therefore under CC BY-NC-SA 4.0 as
well, unlike the other model directories of this repository.

## What was added

| Where | What |
|---|---|
| `src/lerobot/policies/InternVLA_A1_3B/fusion_mask.py` | The sparsification mask: `FusionSpec`, the per-layer block masks of the early-layer and random patterns, an eager attention kernel that applies them (pre-softmax in training, post-softmax in evaluation), and the install functions used by the trainer and the evaluation harnesses |
| `src/lerobot/scripts/lerobot_train_with_fusion_mask.py` | `lerobot_train.py` with `--fusion / --fusion_layers / --random_seed` and the mask installed on the policy before DDP wrapping |
| `src/lerobot/policies/InternVLA_A1_3B/modeling_internvla_a1.py` | `sample_actions` derives the Gen tokens' position ids from the pad masks like training's `forward` does; with a masked camera slot (the synthesized third camera of two-camera data such as LIBERO) the old `arange` shifted the Act expert's RoPE positions at inference |
| `evaluation/RoboTwin/inference_full_eval.py`, `evaluation/RoboTwin/eval_pool.sh`, `evaluation/RoboTwin/aggregate_eval_results.py` | RoboTwin 2.0 evaluation: one policy load per worker, 50 tasks × clean / randomized, resumable pool |
| `evaluation/LIBERO/inference_libero_eval.py`, `evaluation/LIBERO/eval_pool_libero.sh`, `evaluation/LIBERO/README.md` | LIBERO evaluation (InternVLA-A1.5 protocol) for the two-camera LIBERO data |
| `evaluation/common/a1_eval_utils.py` | Policy loading and transforms shared by the two harnesses |
| `scripts/less_fusion/` | Training launchers for the paper's arms |
| `tests/test_fusion_mask.py` | CPU checks of the masks and of the training / evaluation equivalence |
| `src/lerobot/policies/InternVLA_A1_3B/configuration_internvla_a1.py`, `modeling_internvla_a1.py` (`backbone_num_layers`) | Deployment under early-layer fusion: Und and Gen built with N layers, the Act expert at full depth with its layers ≥ N attending only the action tokens (`QwenA1._act_tower_structural`); `sample_actions` split into a conditioning and a denoising stage; the loader refuses a build with parameters missing from the file |
| `deploy/truncate_checkpoint.py`, `deploy/check_equivalence.py`, `deploy/bench.py`, `tests/test_truncate_checkpoint.py` | Deployment checkpoint (pure Python), equivalence gates against the masked full model, latency / memory bench |

## Fusion patterns: paper ↔ code

InternVLA-A1 fuses three experts, **Und** (Qwen3-VL), **Gen** and **Act**, in one layer-aligned joint attention: at
layer *L* the Act queries read the Und, Gen and Act keys of layer *L*, the Gen queries read the Und and Gen keys, Und
queries read only Und keys. Per layer that is five (query expert, key expert) blocks, 140 over the 28 layers, 84 of
them cross-expert.

| Paper | Flags | Removed blocks |
|---|---|---|
| Dense | `--fusion dense` (default) | none |
| Early-layer fusion, N layers | `--fusion early --fusion_layers N` | Act→Und, Act→Gen and Gen→Und of layers N–27 |
| Early-half fusion (N = 14, the paper's setting) | `--fusion early --fusion_layers 14` | the same blocks of layers 14–27 (42 blocks) |
| Random (ρ = 0.5) | `--fusion random --random_seed <seed>` | 42 of the 84 Act blocks, at most two per layer, plus one of the two Gen blocks in every layer (70 blocks) |

The same flags go to training (`lerobot_train_with_fusion_mask.py`) and evaluation (`--args.fusion ...` in the
harnesses, `--fusion ...` in the pools). The mask is applied at forward time, not stored in the checkpoint: evaluate a
checkpoint under the pattern it was trained with. Training masks the removed key blocks before the softmax of the
joint attention; evaluation, which runs one forward per expert over the KV cache, zeroes them after the softmax and
renormalises. The two are the same operation (`tests/test_fusion_mask.py` checks it). Trainer and harnesses log
`[fusion] ...` with the removed block counts, and the pools record the pattern in `run_meta.json`. A different seed
is a different random mask.

## Training

Installation follows `tutorials/installation.md`. Both launchers wrap `accelerate launch`; `dense` runs the upstream
`lerobot_train.py`, `early` / `random` run `lerobot_train_with_fusion_mask.py`. Common recipe (paper Tables 12/13):
8 GPUs × batch 16 = 128, AdamW (0.9, 0.95) with weight decay 0.01 and gradient clipping 1.0, lr 5e-5 → 5e-6 (cosine
over the schedule, 2k warm-up), bf16 weights, seed 42 for data order and noise.

### Data

- **RoboTwin 2.0**: `hxma/RoboTwin-LeRobot-v3.0` and the aggregated `aloha/delta` statistics, prepared as in
  `tutorials/finetune_internvla_a1_with_robotwin.md`, with the dataset tree at `$HF_HOME/lerobot/robotwin/` (the
  launcher discovers the 100 task repos there) and the statistics at `$HF_HOME/lerobot/stats/aloha/delta/stats.json`.
- **LIBERO**: `lerobot/libero` (LeRobot v3.0, the four suites; absolute actions, the dataset's own statistics, see
  `evaluation/LIBERO/README.md`):
  ```bash
  hf download lerobot/libero --repo-type dataset --local-dir $HF_HOME/lerobot/lerobot/libero
  ```

### RoboTwin 2.0

Dense is the released `InternRobotics/InternVLA-A1-3B-RoboTwin` checkpoint evaluated as is. The sparse arms start from
its weights and run 200k optimizer steps under their mask with delta actions normalised by the external `aloha/delta`
statistics:

```bash
HF_HOME=/path/to/hf bash scripts/less_fusion/train_robotwin.sh early
HF_HOME=/path/to/hf bash scripts/less_fusion/train_robotwin.sh random
```

### LIBERO

The dense reference runs 100k steps from `InternRobotics/InternVLA-A1-3B`; the paper's Dense is its 40k checkpoint.
The sparse arms start from that 40k checkpoint's weights with a fresh 100k schedule; the paper evaluates their 50k
checkpoint (the runs were stopped after 60k steps, `STEPS=60000` below keeps the same schedule and stops there).

```bash
HF_HOME=/path/to/hf bash scripts/less_fusion/train_libero.sh dense
HF_HOME=/path/to/hf PRETRAINED_PATH=outputs/qwena1/<dense run>/checkpoints/040000/pretrained_model STEPS=60000 \
    bash scripts/less_fusion/train_libero.sh early
HF_HOME=/path/to/hf PRETRAINED_PATH=outputs/qwena1/<dense run>/checkpoints/040000/pretrained_model STEPS=60000 \
    bash scripts/less_fusion/train_libero.sh random
```

The dense 40k checkpoint is released as
[`Songyao-Jin/less-fusion-internvla-a1-libero-dense`](https://huggingface.co/Songyao-Jin/less-fusion-internvla-a1-libero-dense);
`PRETRAINED_PATH=Songyao-Jin/less-fusion-internvla-a1-libero-dense` starts the sparse arms from it without the dense run.

### Checkpoints

Checkpoints land in `outputs/qwena1/<run>/checkpoints/<step>/pretrained_model`; `STEPS`, `SAVE_FREQ`, `FUSION_LAYERS`,
`RANDOM_SEED` and `PRETRAINED_PATH` are environment variables of the launchers.

## Evaluation

Both pools run one resident policy per worker, refill GPU slots as tasks finish and need bash ≥ 5.1. A run directory
holds:

- `run_meta.json`: the pool's settings, including the fusion pattern
- `run/results.jsonl`: one line per task; `run/errors.jsonl`: crashed tasks, retried by `resume <run dir>`
- `run/summary.json`: per-setting and overall means
- `run/<setting>/NN_<task>/{success,failure}_<k>.mp4`: the rollout videos

### RoboTwin 2.0

Install RoboTwin 2.0 (the submodule `third_party/RoboTwin`) with its assets as described in
`evaluation/RoboTwin/README.md`. The paper's protocol is 50 tasks × 100 episodes under both `demo_clean` and
`demo_randomized`; `--ckpt` takes a checkpoint directory or a Hugging Face repo id:

```bash
# the released Dense checkpoint
GPUS="0 1 2 3 4 5 6 7" PER_GPU=2 CONFIGS=both bash evaluation/RoboTwin/eval_pool.sh new \
    --ckpt InternRobotics/InternVLA-A1-3B-RoboTwin --fusion dense --test-num 100 --tag dense --yes
# a fine-tuned sparse arm, evaluated under its training pattern
GPUS="0 1 2 3 4 5 6 7" PER_GPU=2 CONFIGS=both bash evaluation/RoboTwin/eval_pool.sh new \
    --ckpt outputs/qwena1/<run>/checkpoints/200000/pretrained_model --fusion early --fusion-layers 14 \
    --test-num 100 --tag early14 --yes
```

### LIBERO

Install LIBERO (`Lifelong-Robot-Learning/LIBERO`) in the same environment; 4 suites × 10 tasks × 50 episodes with the
InternVLA-A1.5 protocol (`evaluation/LIBERO/README.md`):

```bash
LIBERO_ROOT=/path/to/LIBERO GPUS="0 1 2 3 4 5 6 7" PER_GPU=2 SUITES=all bash evaluation/LIBERO/eval_pool_libero.sh new \
    --ckpt outputs/qwena1/<run>/checkpoints/050000/pretrained_model --fusion random --test-num 50 --tag random --yes
```

## Deployment under early-layer fusion

Under early-layer fusion with N layers the Act expert reads no Und or Gen keys at layers ≥ N and the Gen output only
serves image decoding, so Und and Gen layers ≥ N are never used at action inference. A deployment checkpoint drops
them: `QwenA1Config.backbone_num_layers = N` builds Und and Gen with N layers and keeps the Act expert at full depth,
whose layers ≥ N attend only the action tokens (`QwenA1._act_tower_structural`). Such a checkpoint needs no mask and
no flags: the harnesses read the field from `config.json` and evaluate it with the default `--fusion dense`
(`--fusion early --fusion-layers N` is accepted as the same thing; a random mask is refused).

```bash
# write the deployment checkpoint: Und/Gen layers >= 14 removed, backbone_num_layers = 14 in config.json (pure Python)
python deploy/truncate_checkpoint.py outputs/qwena1/<run>/checkpoints/200000/pretrained_model ckpts/early14_deploy --layers 14

# evaluate it like any checkpoint, without --fusion
GPUS="0 1 2 3 4 5 6 7" PER_GPU=2 CONFIGS=both bash evaluation/RoboTwin/eval_pool.sh new \
    --ckpt ckpts/early14_deploy --test-num 100 --tag early14_deploy --yes

# equivalence gates on one GPU, no simulator: the structural Act loop against act_expert.forward, the truncated build
# against the full build under the mask (cache layers 0..N-1 and actions), the truncated file against the in-memory truncation
python deploy/check_equivalence.py --ckpt <full early-half checkpoint> --layers 14 --truncated ckpts/early14_deploy --dtype float32

# latency, memory and KV cache (the setting of the paper's deployment table: one GPU, eager PyTorch, batch size 1)
python deploy/bench.py --ckpt <full checkpoint>                    # dense
python deploy/bench.py --ckpt ckpts/early14_deploy                 # early-half, deployed
```

The full checkpoint stays the one to fine-tune, to evaluate under the mask or to decode images with
(`decode_image` needs the full Gen tower and is refused on a truncated build); the deployment checkpoint is inference
only (the joint training forward refuses it). N is not tied to 14: a checkpoint trained with another `--fusion_layers`
is truncated at its own N. The RoboTwin pool passes `--ckpt` to workers that change directory, so give it an absolute
path or a Hugging Face repo id.

## Tests

```bash
python tests/test_truncate_checkpoint.py   # CPU, no torch needed: the checkpoint truncation (kept tensors byte for byte, dropped layers, config.json)
python tests/test_fusion_mask.py   # CPU, inside the training environment: block masks of both patterns (two pinned reference arrays), training == evaluation masking, the patched kernel
```
