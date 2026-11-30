<h1 align="center">Less Fusion, Same Action</h1>
<h3 align="center">Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot Policy Models</h3>

<p align="center">
Songyao Jin, Kun Zhou, Xinyue Wang, Lukun He, Jinglin Cao, Lingjun Mao, Wenpeng Xu, Fan Feng, Biwei Huang<br>
University of California San Diego &nbsp;·&nbsp; Aether AI
</p>

<p align="center">
<a href="https://arxiv.org/abs/2611.37247">arXiv</a>
</p>

<p align="center"><img src="assets/figure1.png" width="100%" alt="Overview"></p>

## Overview

An empirical study of expert connectivity redundancy and efficient deployment in Mixture-of-Transformers (MoT) robot
policies. MoT policies let their expert streams (vision-language understanding, video or image generation, action)
exchange information through joint attention in every layer. We sparsify this connectivity while fine-tuning
pretrained policies and find most of it redundant: random masks that keep half of each expert's attention blocks, and
*early-half fusion*, which keeps cross-expert attention only in the first half of the layers, stay close to the dense
policies on RoboTwin 2.0 and LIBERO. Early-half fusion also lets the unused conditioning layers and the historical KV
cache be dropped at deployment, which reduces loaded parameters, GPU memory and per-chunk latency.

<p align="center"><img src="assets/rollout_handover_block.gif" width="100%" alt="InternVLA-A1 on RoboTwin 2.0 handover_block: Dense, Random, Early-half"></p>
<p align="center"><img src="assets/rollout_stack_blocks_three.gif" width="100%" alt="InternVLA-A1 on RoboTwin 2.0 stack_blocks_three: Dense, Random, Early-half"></p>
<p align="center"><em>InternVLA-A1 on RoboTwin 2.0 (<code>handover_block</code>, <code>stack_blocks_three</code>): the dense policy, the policy
fine-tuned with a random mask keeping half of the attention blocks, and the policy with early-half fusion, each rolled out
from the same initial scene (head camera, real time). Source videos: <code>assets/rollouts/</code>.</em></p>

This repository contains the fine-tuning and evaluation code of the four policies in the paper. Each policy is a
complete copy of its upstream repository at a pinned commit plus the changes made for the paper; the same changes are
also available as unified diffs in `patches/`.

## Supported Models

| Policy | Directory | Upstream | Benchmarks | Added for the paper |
|---|---|---|---|---|
| π0.5 | `models/openpi/` | [openpi](https://github.com/Physical-Intelligence/openpi) `5a6beda` | RoboTwin 2.0, LIBERO | fusion mask in the PyTorch model (training and KV-cache paths), PyTorch trainer additions (bf16 autocast, EMA, gradient accumulation), RoboTwin 2.0 config and evaluation adapter, launchers, tests |
| InternVLA-A1 | `models/InternVLA-A1/` | [InternVLA-A1](https://github.com/InternRobotics/InternVLA-A1) `a370759` | RoboTwin 2.0, LIBERO | fusion mask, masked trainer, RoboTwin 2.0 and LIBERO evaluation pools, launchers, tests |
| Motus | `models/Motus/` | [Motus](https://github.com/motus-robotics/Motus) `f771216` | RoboTwin 2.0, LIBERO | fusion mask in the joint attention, trainer flags and configs, LIBERO data converter and evaluator, RoboTwin 2.0 evaluation pool, launchers, tests |
| LingBot-VA | `models/lingbot-va/` | [LingBot-VA](https://github.com/Robbyant/lingbot-va) `58c2ae5` | RoboTwin 2.0, LIBERO | fusion masks in the FlexAttention (training) and KV-cache (inference) paths, configs, LIBERO data converter, evaluation pools, launchers, tests |

Each `models/<policy>/README.md` lists the changed files, the training launchers, the evaluation pools and the tests.
The upstream documentation is kept alongside (`README_upstream.md` and the upstream docs) for installation and data
preparation. `patches/<policy>.patch` is the diff between the upstream commit and `models/<policy>/`.

<p align="center"><img src="assets/architecture_overview.png" width="100%" alt="The four Mixture-of-Transformers policies"></p>
<p align="center"><em>The four policies and their expert streams (Und = vision-language understanding, Gen / Video = visual
generation, Action), fused by joint attention in every layer.</em></p>

## Quick Start

```bash
git clone --recursive https://github.com/Songyao-Jin/less-fusion-same-action.git
# or clone without --recursive and fetch only the benchmark a policy needs:
git submodule update --init models/InternVLA-A1/third_party/RoboTwin   # RoboTwin 2.0 for InternVLA-A1
git submodule update --init models/openpi/third_party/libero            # LIBERO for openpi
```

The submodules are those of the upstream repositories at their pinned commits. The RoboTwin 2.0 evaluations of
π0.5, Motus and LingBot-VA use a RoboTwin checkout of your own, as upstream does. Install the environment of the
policy you want following its upstream documentation, then follow `models/<policy>/README.md`.

To rebuild a directory from upstream instead, check out the upstream commit and apply the patch:

```bash
git clone https://github.com/InternRobotics/InternVLA-A1 && cd InternVLA-A1 && git checkout a370759
patch -p1 < ../patches/InternVLA-A1.patch
```

## Training and Evaluation

The paper's three variants map to the same three settings in every code base. The mask is applied inside attention
at forward time and is not stored in the checkpoint: a checkpoint must be trained and evaluated under the same
pattern.

| | π0.5 | InternVLA-A1 | Motus | LingBot-VA |
|---|---|---|---|---|
| Layers / early-half N | 18 / 9 | 28 / 14 | 30 / 15 | 30 / 15 |
| Dense | `PI05_FUSION=dense` | `--fusion dense` | `--fusion dense` | `LINGBOT_FUSION=dense` |
| Early-half fusion | `PI05_FUSION=early PI05_FUSION_LAYERS=9` | `--fusion early --fusion_layers 14` | `--fusion early --fusion_layers 15` | `LINGBOT_FUSION=early LINGBOT_FUSION_LAYERS=15` |
| Random (ρ = 0.5) | `PI05_FUSION=random PI05_RANDOM_SEED=<seed>` | `--fusion random --random_seed <seed>` | `--fusion random --random_seed <seed>` | `LINGBOT_FUSION=random LINGBOT_RANDOM_SEED=<seed>` |

π0.5 and LingBot-VA are configured through environment variables because their upstream entry points (training
script, policy server) are reused unchanged; InternVLA-A1 and Motus take command-line flags. Early-layer fusion with
another N is `fusion_layers=N`; a different seed is a different random mask.

Every policy directory has the paper's training launchers in `scripts/less_fusion/` (one per benchmark, taking
`dense | early | random`) and the evaluation pools that run the benchmarks in parallel over GPUs:

| Policy | Training launchers | Evaluation |
|---|---|---|
| π0.5 | `scripts/less_fusion/train_{robotwin,libero}.sh` | `scripts/serve_policy.py` with the fusion variables; `robotwin/` adapter, `examples/libero/` |
| InternVLA-A1 | `scripts/less_fusion/train_{robotwin,libero}.sh` | `evaluation/RoboTwin/eval_pool.sh`, `evaluation/LIBERO/eval_pool_libero.sh` |
| Motus | `scripts/less_fusion/train_{robotwin,libero}.sh` | `inference/robotwin/Motus/eval_pool_v2.sh`, `inference/libero/eval_pool_libero.sh` |
| LingBot-VA | `scripts/less_fusion/train_{robotwin,libero}.sh` | `scripts/less_fusion/eval_pool_{robotwin,libero}.sh` |

## Main Results

Task-averaged success rates (0–100). RoboTwin 2.0: 50 tasks, 100 episodes per task, averaged over the clean and
domain-randomized settings; Random is the mean of three independently sampled masks. LIBERO: 10 tasks per suite, 50
episodes per task, averaged over the Spatial, Object, Goal and Long suites. Per-setting and per-suite numbers are in
the paper.

| Policy | RoboTwin Dense | RoboTwin Random | RoboTwin Early-half | LIBERO Dense | LIBERO Random | LIBERO Early-half |
|---|---|---|---|---|---|---|
| π0.5 | 80.35 | 80.21 | 78.60 | 96.75 | 97.25 | 96.55 |
| InternVLA-A1 | 88.66 | 87.07 | 87.69 | 94.45 | 93.85 | 91.10 |
| Motus | 86.56 | 87.09 | 85.49 | 96.85 | 96.10 | 96.15 |
| LingBot-VA | 91.19 | 87.36 | 92.55 | 97.25 | 94.30 | 97.00 |

## Efficient Deployment

<p align="center"><img src="assets/early_fusion_overview.png" width="100%" alt="Early-half fusion at deployment"></p>

With early-half fusion the upper layers of the conditioning experts are no longer read by the action expert, so
they can be dropped from the deployed model (the Und stack of π0.5, the Und and Gen stacks of InternVLA-A1), and
the upper layers of LingBot-VA's shared backbone no longer need the historical KV cache. Measured on a single
NVIDIA L40S with eager PyTorch at batch size 1 (Params = parameters loaded for inference; Latency = median time
per action chunk; Historical KV = persistent cross-chunk cache at a matched history length):

| Policy | Variant | Params (B) | Latency (ms) | Speedup | Peak memory (GiB) | Historical KV (GiB) |
|---|---|---|---|---|---|---|
| π0.5 | Dense | 3.62 | 338.4 | 1.00× | 13.76 | – |
| | Early-half | 2.63 | 260.1 | 1.30× | 10.05 | – |
| InternVLA-A1 | Dense | 3.22 | 351.0 | 1.00× | 12.25 | – |
| | Early-half | 2.30 | 310.5 | 1.13× | 8.78 | – |
| LingBot-VA | Dense | 5.79 | 7344 | 1.00× | 20.63 | 6.72 |
| | Early-half | 5.79 | 5187 | 1.42× | 17.26 | 3.36 |

<p align="center"><img src="assets/figure2_depth_sweep.png" width="55%" alt="InternVLA-A1 with N retained fusion layers"></p>
<p align="center"><em>InternVLA-A1 on RoboTwin 2.0 with early-layer fusion at N = 28 (dense), 14, 7 and 3 retained fusion layers:
success rate, and latency and loaded parameters / peak memory relative to the dense policy.</em></p>

## Citation

```bibtex
@article{jin2026lessfusion,
  title   = {Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot Policy Models},
  author  = {Jin, Songyao and Zhou, Kun and Wang, Xinyue and He, Lukun and Cao, Jinglin and Mao, Lingjun and Xu, Wenpeng and Feng, Fan and Huang, Biwei},
  journal = {arXiv preprint arXiv:2611.37247},
  year    = {2026}
}
```

## Acknowledgments

This repository builds on [openpi](https://github.com/Physical-Intelligence/openpi),
[InternVLA-A1](https://github.com/InternRobotics/InternVLA-A1), [Motus](https://github.com/motus-robotics/Motus) and
[LingBot-VA](https://github.com/Robbyant/lingbot-va), and evaluates on [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)
and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). We thank their authors for releasing their code,
checkpoints and benchmarks.

## License

Each directory keeps the license of its upstream repository: Apache 2.0 for openpi, Motus and LingBot-VA, and
CC BY-NC-SA 4.0 for InternVLA-A1. The changes in a directory are released under that directory's license.
