# π0.5 (openpi) with sparsified expert connectivity

This directory holds the π0.5 code used in *Less Fusion, Same Action: Revisiting Redundant Connectivity in
Mixture-of-Transformer based Robot Policy Models*. It is the PyTorch training/serving path of
[openpi](https://github.com/Physical-Intelligence/openpi) (Physical Intelligence), taken at commit `5a6beda` of
[robocasa-benchmark/openpi](https://github.com/robocasa-benchmark/openpi), plus the changes listed below; everything
else is upstream code. Installation, checkpoint download and data preparation follow the upstream documentation
(`README_upstream.md`, `docs/`, `examples/libero/`). The exact delta against upstream is `../../patches/openpi.patch`.

## What was added

| Where | What |
|---|---|
| `src/openpi/models_pytorch/fusion_mask.py` | The sparsification mask (Dense / Early-layer fusion / Random), configured by `PI05_FUSION*` environment variables and applied by the same code in training and serving |
| `pi0_pytorch.py`, `gemma_pytorch.py`, `transformers_replace/.../modeling_gemma.py` | Per-layer attention masks in the training (joint) and inference (KV-cache) paths |
| `scripts/train_pytorch.py` | fp32 master weights + bf16 autocast (`OPENPI_AMP`), EMA (`OPENPI_EMA`), gradient accumulation (`OPENPI_GRAD_ACCUM`), fused AdamW (`OPENPI_ADAMW_FUSED`), `OPENPI_RANK8_TWEAKS`, a multi-rank overwrite fix |
| `src/openpi/training/config.py` | `pi05_robotwin_cotrain` config; quantile normalization restored for the pi05 configs; RoboCasa imports made optional |
| `src/openpi/policies/policy_config.py`, `src/openpi/serving/websocket_policy_server.py` | RoboCasa / GR00T data utilities imported only when available; no server-side websocket keepalive pings (the first request's `torch.compile` autotune exceeds the ping timeout and would drop the client) |
| `robotwin/` | RoboTwin 2.0 evaluation adapter (websocket client policy) |
| `scripts/less_fusion/` | Training launchers for the paper's arms |
| `tests/fusion_mask_check.py` | Mask unit tests and a GPU integration check |

## Fusion patterns: paper ↔ code

π0.5 has two experts: **Und** (image, language and state tokens; openpi's *prefix*) and **Action** (openpi's
*suffix*). Und queries only read Und keys, so sparsification acts on the Action expert's 18 layers × 2 key blocks
(*cross* = Und keys, *within* = Action keys).

| Paper | `PI05_FUSION` | Parameters | Removed blocks |
|---|---|---|---|
| Dense | `dense` (default) | – | none |
| Early-half fusion (N = 9) | `early` | `PI05_FUSION_LAYERS=9` | cross block of layers 9–17 |
| Early-layer fusion, N layers | `early` | `PI05_FUSION_LAYERS=N` | cross block of layers N–17 |
| Random (ρ = 0.5) | `random` | `PI05_RANDOM_SEED` (default 42) | one of the two blocks in every layer, drawn from the seed |

The mask is applied at forward time and is not stored in the checkpoint: serve and evaluate a checkpoint with the
same variables it was trained with (the server logs `[fusion] FusionSpec(...)` at its first request). A different
seed is a different random mask.

## Training

**RoboTwin 2.0.** The Dense reference is `pi05_base` (JAX → PyTorch with `examples/convert_jax_model_to_pytorch.py`)
fine-tuned on the 27,500-episode RoboTwin 2.0 LeRobot dataset for 200k steps. The sparse arms start from the Dense
reference's weights (optimizer and schedule restart) and are fine-tuned for another 200k steps under their mask.
Recipe: global batch 128, lr 5e-5 constant after a 2k-step warm-up, AdamW (0.9, 0.95), fp32 master weights + bf16
autocast, no EMA.

```bash
INIT=<pi05_base_pytorch>                 bash scripts/less_fusion/train_robotwin.sh dense  pi05_robotwin_dense
INIT=<pi05_robotwin_dense/200000>        bash scripts/less_fusion/train_robotwin.sh early  pi05_robotwin_early9
INIT=<pi05_robotwin_dense/200000>        bash scripts/less_fusion/train_robotwin.sh random pi05_robotwin_random
```

**LIBERO.** Dense is the released `pi05_libero` checkpoint evaluated as is. The sparse arms start from that
checkpoint (converted to PyTorch) and run 30k steps of the unchanged `pi05_libero` config: global batch 256, lr 5e-5
constant after a 10k-step warm-up, EMA 0.999, fp32 master weights + bf16 autocast.

```bash
INIT=<pi05_libero_pytorch>                 bash scripts/less_fusion/train_libero.sh early  pi05_libero_early9
INIT=<pi05_libero_pytorch>                 bash scripts/less_fusion/train_libero.sh random pi05_libero_random
```

Both launchers take 8 GPUs; on 80 GB cards set `OPENPI_GRAD_ACCUM=2` (same global batch, half the micro-batch).

## Evaluation

Start a policy server with the arm's variables, then run the benchmark client against it:

```bash
PI05_FUSION=early PI05_FUSION_LAYERS=9 python scripts/serve_policy.py --port 8000 \
    policy:checkpoint --policy.config=pi05_robotwin_cotrain --policy.dir=<checkpoint>
```

- RoboTwin 2.0: see `robotwin/README.md` (adapter `policy_pi05_ws`; 100 episodes per task and setting; 15 of the 50
  predicted actions executed per inference).
- LIBERO: upstream `examples/libero/main.py` per suite with `--args.num-trials-per-task 50`, against a server started
  with `--policy.config=pi05_libero` (LIBERO is the submodule `third_party/libero`; see `examples/libero/README.md`).

## Tests

`python tests/fusion_mask_check.py --skip-integration` runs the mask-construction checks on CPU; with
`--ckpt <checkpoint>` on a GPU it also verifies that the masks change the model outputs (no silent no-op) and that
the N = 18 mask is bit-identical to Dense.
