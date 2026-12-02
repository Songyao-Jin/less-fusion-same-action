# LingBot-VA with sparsified expert connectivity

The LingBot-VA code of *Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based
Robot Policy Models*: the upstream trainer, policy server and evaluation clients with the paper's expert-connectivity
masks.

| Upstream | Commit | Benchmarks | License | Delta |
|---|---|---|---|---|
| [Robbyant/lingbot-va](https://github.com/Robbyant/lingbot-va) | [`58c2ae5`](https://github.com/Robbyant/lingbot-va/commit/58c2ae5bac46bd8114065bea9d7d256eb67c16c3) | RoboTwin 2.0, LIBERO | Apache 2.0 (upstream `LICENSE.txt`, unchanged; our changes under the same license) | [`patches/lingbot-va.patch`](../../patches/lingbot-va.patch) |

Everything not listed under *What was added* is upstream code (the upstream paper PDF and teaser video are not
included). Installation, the released checkpoints (`lingbot-va-base`, `lingbot-va-posttrain-robotwin`,
`lingbot-va-posttrain-libero-long`), the released datasets and the dataset layout follow the upstream README at that
commit, kept here as `README_upstream.md`.

## What was added

| Where | What |
|---|---|
| `wan_va/modules/model.py` | The two fusion patterns in both attention paths: FlexAttention block masks for training (`layer_cutoff` restricts layers ≥ N to their own block; `pruning_mode='random'` builds one mask per layer from the keep table) and additive SDPA masks in the KV-cache inference path. `layer_cutoff`, `pruning_mode` and `random_seed` are model config fields, so they are written to `transformer/config.json` with every checkpoint and restored by `from_pretrained` at evaluation. |
| `wan_va/train.py` | Passes the three fields to the model and logs the pattern read back from the loaded model (`[fusion] ...`). Checkpoints additionally save `training_state.pt` (optimizer, learning-rate schedule, step) so an interrupted run resumes (`LINGBOT_RESUME_FROM`, refused under a different pattern than the checkpoint's); it is kept for the two newest checkpoints only. The action branch's unused text embedder is frozen. |
| `wan_va/wan_va_server.py`, `wan_va/utils/sever_utils.py` | Logs the restored pattern (`[fusion] ...`) and a `[server] listening` line the pools wait for; `save_debug_pt` switch for the per-chunk debug dumps (off in the evaluation configs) |
| `wan_va/configs/less_fusion.py` (registered in `wan_va/configs/__init__.py`) | The paper's configs, driven by environment variables: `robotwin_fusion_train`, `libero_fusion_train`, `robotwin_fusion_eval`, `libero_fusion_eval` |
| `wan_va/dataset/lerobot_latent_dataset.py` | Missing `get_safe_version` import |
| `wan_va/dataset/libero_hdf5_to_lerobot.py`, `wan_va/dataset/check_libero_lerobot.py` | Converter from the raw LIBERO HDF5 demonstrations to the LeRobot + latent layout (the paper's Spatial / Object / Goal datasets) and its checker |
| `evaluation/robotwin/eval_polict_client_openpi.py` | RoboTwin checkout taken from `ROBOTWIN_ROOT` |
| `scripts/less_fusion/` | Training launchers for the paper's arms and the two parallel evaluation pools |
| `tests/` | CPU checks (mask wiring, random keep table, config persistence) and two GPU regression tests |
| `wan_va/modules/model.py` (`structural_cut`), `wan_va/wan_va_server.py`, `wan_va/configs/less_fusion.py` (`LINGBOT_STRUCTURAL_CUT`) | Deployment under early-layer fusion: no KV-cache pools for layers ≥ `layer_cutoff` and cache-writing passes stopped there; a server option, the weights are unchanged |
| `deploy/bench.py`, `tests/test_structural_cut.py` | In-process bench of the fusion mask against the structural cut (per-chunk latency, pool bytes, key lengths, action / latent differences) and its CPU regression test |

## Fusion patterns: paper ↔ code

LingBot-VA runs its two experts, **video** and **action**, through one shared 30-layer Wan2.2 backbone and tells
them apart by an attention mask (the expert is the parity of a token's frame id: frame id = 2 × chunk index + expert).
Each layer therefore has four (query expert, key expert) blocks: two within-expert and two cross-expert, each
including that key expert's history from earlier chunks. The mask is applied at forward time and is not baked into
the weights.

| Paper | `LINGBOT_FUSION` | Parameters | Effect |
|---|---|---|---|
| Dense | `dense` (default) | – | native attention |
| Early-layer fusion, N layers | `early` | `LINGBOT_FUSION_LAYERS=N` | layers N–29: a token attends only the tokens of its own expert in its own chunk (no cross-expert attention, no earlier chunks); layers 0–(N−1) are untouched and still carry the history |
| Early-half fusion (N = 15, the paper's setting) | `early` | `LINGBOT_FUSION_LAYERS=15` | layers 15–29 as above |
| Random (ρ = 0.5) | `random` | `LINGBOT_RANDOM_SEED=<seed>` | in every layer each query expert keeps exactly one of the two key experts, drawn from the seed (60 of the 120 (layer, query expert, key expert) pairs); a query whose kept expert has no keys yet (first chunk) falls back to its own block |

In the model the fields keep upstream-style names: `layer_cutoff=N` for early-layer fusion, `pruning_mode='random'`
plus `random_seed` for the random pattern. They are stored in `transformer/config.json`, so **evaluation needs no
flags**: the server restores the pattern a checkpoint was trained with and logs it as `[fusion] layer_cutoff=...
pruning_mode=... random_seed=...`; the trainer logs the same line from the loaded model. Training takes the pattern
from the `LINGBOT_FUSION*` variables, dense when they are unset, and the launchers always set them: a new run does not
inherit the pattern of its starting checkpoint, and `LINGBOT_RESUME_FROM` checks the variables against the record of
the checkpoint it resumes, refusing another pattern. A different seed is a different random mask. The mask is applied in the FlexAttention path (training) and the torch SDPA path (the server
loads with `attn_mode='torch'`); the flash-attention path cannot apply it and warns.

## Training

Run every command below from this directory (`models/lingbot-va`) or pass absolute paths. Both launchers wrap the
upstream trainer (`python -m torch.distributed.run ... -m wan_va.train`) with the paper's configs. The trainer and
the server pass `attn_mode` explicitly (`flex` / `torch`), so the manual `config.json` edit described in the upstream
README is not needed here. Set `LINGBOT_WANDB=1` (and the `WANDB_*` variables of the upstream README) to log to
Weights & Biases.

### Data

- **RoboTwin 2.0**: the released `robotwin-clean-and-aug-lerobot` dataset (upstream README).
- **LIBERO-Long**: the released `libero-long-lerobot`.
- **LIBERO Spatial / Object / Goal**: converted from the raw LIBERO demonstrations (HF dataset
  `yifengzhu-hf/LIBERO-datasets`) with `wan_va/dataset/libero_hdf5_to_lerobot.py` into the layout of
  `libero-long-lerobot`: 60 fps 128 × 128 videos (libx264), Wan2.2 VAE latents normalized with the VAE's
  `latents_mean` / `latents_std`, UMT5 embeddings of the task language, the released `empty_emb.pt`. The recipe
  reproduces the released LIBERO-Long dataset from the raw LIBERO-10 files (actions, states and text exactly, latents
  to bf16 precision), which is what `wan_va/dataset/check_libero_lerobot.py --official` verifies; for the other suites
  it checks geometry, NaNs and the latent statistics against the released dataset. All suites use the LIBERO
  `norm_stat` of `wan_va/configs/va_libero_cfg.py` (carried by the config, not by the dataset).
  ```bash
  CUDA_VISIBLE_DEVICES=0 python wan_va/dataset/libero_hdf5_to_lerobot.py --suite libero_spatial --download \
      --hdf5-root /data/libero_raw_hdf5 --out /data/libero_spatial-lerobot --model /ckpt/lingbot-va-base --reference /data/libero-long-lerobot
  python wan_va/dataset/check_libero_lerobot.py --dataset /data/libero_spatial-lerobot --reference /data/libero-long-lerobot
  ```

### RoboTwin 2.0

Dense is the released `lingbot-va-posttrain-robotwin` checkpoint evaluated as is. The sparse arms start from its
weights and run 50k optimizer updates under their mask on `robotwin-clean-and-aug-lerobot`: effective batch 64 =
8 GPUs × batch 1 × 8 accumulation steps, AdamW with lr 1e-5 constant after 10 warm-up steps, betas (0.9, 0.95),
weight decay 0.1, gradient clipping 2.0, fp32 master weights with bf16 compute (FSDP2 mixed precision).

```bash
LINGBOT_DATASET=/data/robotwin-clean-and-aug-lerobot LINGBOT_INIT=/ckpt/lingbot-va-posttrain-robotwin \
  bash scripts/less_fusion/train_robotwin.sh early  runs/robotwin_early15
LINGBOT_DATASET=/data/robotwin-clean-and-aug-lerobot LINGBOT_INIT=/ckpt/lingbot-va-posttrain-robotwin \
  bash scripts/less_fusion/train_robotwin.sh random runs/robotwin_random
```

### LIBERO

One run per suite. Every run is 5k optimizer updates (effective batch 120 = 8 GPUs × batch 1 × 15 accumulation
steps, the same optimizer settings) and the **4k checkpoint** is evaluated. LIBERO-Long: Dense is the released
`lingbot-va-posttrain-libero-long` checkpoint, the sparse arms start from its weights on `libero-long-lerobot`.
Spatial / Object / Goal: the dense reference is trained from `lingbot-va-base` on the suite's data, and the sparse
arms start from that run's 4k checkpoint. The three dense references are released as
[`Songyao-Jin/less-fusion-lingbot-va-libero-{spatial,object,goal}-dense`](https://huggingface.co/collections/Songyao-Jin/less-fusion-same-action-6b0e85b186dd80488c05bb77):
download one and pass the directory (it holds `transformer/`) as `LINGBOT_INIT` to skip the dense run.

```bash
# Spatial, Object, Goal: dense reference, then the sparse arms from its 4k checkpoint
LINGBOT_DATASET=/data/libero_spatial-lerobot LINGBOT_INIT=/ckpt/lingbot-va-base \
  bash scripts/less_fusion/train_libero.sh dense  runs/libero_spatial_dense
LINGBOT_DATASET=/data/libero_spatial-lerobot LINGBOT_INIT=runs/libero_spatial_dense/checkpoints/checkpoint_step_4000 \
  bash scripts/less_fusion/train_libero.sh early  runs/libero_spatial_early15
LINGBOT_DATASET=/data/libero_spatial-lerobot LINGBOT_INIT=runs/libero_spatial_dense/checkpoints/checkpoint_step_4000 \
  bash scripts/less_fusion/train_libero.sh random runs/libero_spatial_random
# LIBERO-Long: the sparse arms from the released checkpoint
LINGBOT_DATASET=/data/libero-long-lerobot LINGBOT_INIT=/ckpt/lingbot-va-posttrain-libero-long \
  bash scripts/less_fusion/train_libero.sh early  runs/libero_long_early15
LINGBOT_DATASET=/data/libero-long-lerobot LINGBOT_INIT=/ckpt/lingbot-va-posttrain-libero-long \
  bash scripts/less_fusion/train_libero.sh random runs/libero_long_random
```

### Checkpoints and resuming

Checkpoints are written to `<save_root>/checkpoints/checkpoint_step_N/transformer/` (diffusers format, with the
fusion fields in its `config.json`). The two newest also hold `training_state.pt`; to continue an interrupted run, set
`LINGBOT_RESUME_FROM=<save_root>/checkpoints/checkpoint_step_N` with the same `save_root`, dataset, initial checkpoint
and `LINGBOT_FUSION*` variables (the trainer refuses a different pattern). The optimizer, learning-rate schedule and
step are restored and the saved epoch's data order is replayed from its beginning; the master weights are reloaded
from the bf16 checkpoint, so a resumed run is not bit-identical to an uninterrupted one. `LINGBOT_FUSION_LAYERS`
(early) and `LINGBOT_RANDOM_SEED` (random) select other patterns; `LINGBOT_STEPS`, `LINGBOT_GRAD_ACCUM` and
`LINGBOT_SAVE_INTERVAL` override the recipe.

## Evaluation

### Checkpoint layout

The evaluation server loads a checkpoint directory with `transformer/`, `vae/`, `text_encoder/` and `tokenizer/`; for
a trained checkpoint, link the three frozen parts from the released checkpoint:

```bash
mkdir eval_ckpt && ln -s $PWD/runs/libero_spatial_early15/checkpoints/checkpoint_step_4000/transformer eval_ckpt/transformer
for d in vae text_encoder tokenizer; do ln -s /ckpt/lingbot-va-posttrain-libero-long/$d eval_ckpt/$d; done
```

### Pools

The two pool scripts run the paper's protocol with one resident policy server per GPU and a pool of simulator
clients that refills a GPU as soon as its task finishes (upstream's `evaluation/` server and clients underneath). The
pattern comes from the checkpoint (`LINGBOT_FUSION*` is ignored here). Both pools are resumable, write
`RUN_INFO.txt` (checkpoint and fusion fields) next to the results and aggregate at the end.

```bash
# RoboTwin 2.0: 50 tasks x 100 episodes, clean and randomized settings (results under the RoboTwin checkout)
LINGBOT_EVAL_CKPT=eval_ckpt ROBOTWIN_ROOT=/path/to/RoboTwin                          bash scripts/less_fusion/eval_pool_robotwin.sh 100 0
LINGBOT_EVAL_CKPT=eval_ckpt ROBOTWIN_ROOT=/path/to/RoboTwin TASK_CONFIG=demo_randomized bash scripts/less_fusion/eval_pool_robotwin.sh 100 0
# LIBERO: 10 tasks x 50 episodes per suite (libero_spatial | libero_object | libero_goal | libero_10 = LIBERO-Long)
LINGBOT_EVAL_CKPT=eval_ckpt LIBERO_ROOT=/path/to/LIBERO bash scripts/less_fusion/eval_pool_libero.sh 50 libero_spatial
```

The RoboTwin and LIBERO environments are the upstream ones (`README_upstream.md`: RoboTwin 2.0 at `2eeec322` with the
listed requirement pins; LIBERO with MuJoCo EGL rendering). `GPUS`, `PY`, ports, output tags and the per-task client
time limit (`CLIENT_TIMEOUT`, RoboTwin) are environment variables (see the script headers); two LIBERO instances can
share a host with disjoint GPUs and ports.

## Deployment under early-layer fusion

Under early-layer fusion with N layers (`layer_cutoff = N`) the self-attention layers ≥ N attend only the current
chunk's own tokens, so their KV-cache pools, which hold the history of observed and generated frames and actions, are
never read. With `structural_cut` the server allocates no pool for those layers and stops the cache-writing passes
over observed frames and executed actions before them; the layers attend their own keys and values, the same key set the mask leaves
visible, so the actions are the same (up to one bf16 ulp of accumulation order once the history exceeds 2048 keys)
with half the historical KV cache and shorter cache-writing passes. The weights are unchanged: the released early-half
checkpoint serves both paths.

```bash
# the evaluation pools with the structural cut (an early checkpoint; refused for dense and random ones)
LINGBOT_STRUCTURAL_CUT=1 LINGBOT_EVAL_CKPT=eval_ckpt ROBOTWIN_ROOT=/path/to/RoboTwin bash scripts/less_fusion/eval_pool_robotwin.sh 100 0

# equivalence: the mask against the structural cut in one process (replayed VAE / T5, math SDPA kernel; one GPU, no simulator)
python deploy/bench.py --ckpt eval_ckpt --config robotwin --out-dir bench_out --tag early15_equiv --sides mask,struct --math-sdpa --chunks 8
# latency and memory: one side per process, production kernels, 40 chunks
python deploy/bench.py --ckpt eval_ckpt --config robotwin --out-dir bench_out --tag early15_mask --sides mask
python deploy/bench.py --ckpt eval_ckpt --config robotwin --out-dir bench_out --tag early15_struct --sides struct
```

## Tests

```bash
python tests/test_fusion_mask.py            # CPU: mask wiring, random keep table (two pinned reference tables), config persistence
python tests/test_structural_cut.py         # CPU: structural cut (deployment): pools only below the cutoff, early stop of cache-writing passes, cut layers run without a pool
python tests/test_layercut_perlayer.py      # GPU: layers < N bit-identical to dense, layers >= N changed
python tests/test_layercut_bitexact.py ...  # GPU: this code under the dense pattern == upstream code, bit for bit
                                            #      (run `modified` here and `original` in an upstream checkout, then `compare`; see its header)
```
