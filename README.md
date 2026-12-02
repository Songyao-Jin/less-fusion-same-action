<div align="center">

<h1><img src="assets/logo_compact.svg" alt="" height="36" align="absmiddle">&nbsp;Less Fusion, Same Action</h1>

**Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot Policy Models**

Songyao Jin, Kun Zhou, Xinyue Wang, Lukun He, Jinglin Cao, Lingjun Mao, Wenpeng Xu, Fan Feng, Biwei Huang

University of California San Diego &nbsp;·&nbsp; Aether AI

[![arXiv](https://img.shields.io/badge/arXiv-2611.37247-b31b1b.svg)](https://arxiv.org/abs/2611.37247)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://songyao-jin.github.io/less-fusion-same-action/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/collections/Songyao-Jin/less-fusion-same-action-6b0e85b186dd80488c05bb77)
[![Paper page](https://img.shields.io/badge/%F0%9F%A4%97%20Daily%20Papers-2611.37247-yellow)](https://huggingface.co/papers/2611.37247)
[![Papers with Code](https://img.shields.io/badge/Papers%20with%20Code-2611.37247-21cbce.svg)](https://paperswithcode.co/paper/2611.37247)

<a href="#abstract">Abstract</a> · <a href="#findings">Findings</a> · <a href="#rollouts">Rollouts</a> · <a href="#models">Models</a> · <a href="#checkpoints">Checkpoints</a> · <a href="#quick-start">Quick Start</a> · <a href="#training-and-evaluation">Training &amp; Evaluation</a> · <a href="#results">Results</a> · <a href="#deployment">Deployment</a> · <a href="#citation">Citation</a>

</div>

<div align="center">
  <img src="assets/figure1.png" alt="Overview" width="100%">
</div>

<a id="news"></a>

## 📰 News

- **2026.12** 🤗 Checkpoints released on Hugging Face: [collection](https://huggingface.co/collections/Songyao-Jin/less-fusion-same-action-6b0e85b186dd80488c05bb77).
- **2026.12** 🏆 The paper's results are indexed on [Papers with Code](https://paperswithcode.co/paper/2611.37247); the Motus cross-only random arm (Appendix F.2) ranks 4th on [LIBERO-Spatial](https://paperswithcode.co/benchmark/libero-spatial?task=robotics&eval=51632).
- **2026.11** 📄 Paper on [arXiv](https://arxiv.org/abs/2611.37247) · 💻 code for π0.5, InternVLA-A1, Motus and LingBot-VA released.

<a id="abstract"></a>

## 🧭 Abstract

<blockquote>
<p align="justify">
Mixture-of-Transformers (MoT) robot policies typically maintain dense expert connectivity across network depth, yet it remains unclear how much of this connectivity is actually necessary for downstream adaptation. We conduct a systematic empirical study of expert connectivity redundancy by sparsifying pretrained MoT policies during fine-tuning across multiple architectures and robot manipulation benchmarks. We find that substantial portions of dense expert connectivity can be removed while largely preserving downstream performance, and that different sparse masks with matched budgets achieve similar results, suggesting that no particular subset of expert connections is uniquely indispensable. Motivated by this flexibility, we introduce a structured pruning pattern that concentrates cross-expert connectivity in the early layers of the network. Using early-half fusion as a representative configuration, this design maintains comparable task success while enabling practical deployment simplifications, including truncation of unused conditioning layers and reduction of historical KV-cache storage in autoregressive policies. Deployment measurements further show reductions in loaded parameters, GPU memory, and per-chunk latency. Together, our results suggest that dense expert connectivity in pretrained MoT robot policies is substantially redundant, and that structured pruning provides a simple path toward more efficient deployment without training a new model from scratch.
</p>
</blockquote>

<a id="findings"></a>

## 🔍 Findings

- **Dense fusion is largely redundant.** Random masks that keep only half of each expert's attention blocks, applied
  during fine-tuning, stay within a few points of the dense policy on RoboTwin 2.0 and LIBERO across four MoT
  architectures.
- **No connection is indispensable.** Independently drawn masks with the same budget reach similar success rates while
  retaining very different sets of expert interactions: the budget matters, not which blocks survive.
- **Early-layer fusion turns redundancy into efficiency.** Concentrating cross-expert attention in the early layers
  keeps task success; the upper conditioning layers and the historical KV cache above the fusion depth are then unused
  and can be dropped at deployment, which cuts loaded parameters, GPU memory and per-chunk latency.

<a id="rollouts"></a>

## 🎬 Rollouts

InternVLA-A1 on RoboTwin 2.0, three policies from the same initial scene: dense, fine-tuned with a random mask that
keeps half of the attention blocks, and early-layer fusion in its early-half setting (cross-expert attention only
in the first half of the layers).

<table align="center">
<tr><td align="center"><img src="assets/rollout_handover_block.gif" width="100%"><br><em>handover_block</em></td></tr>
<tr><td align="center"><img src="assets/rollout_stack_blocks_three.gif" width="100%"><br><em>stack_blocks_three</em></td></tr>
</table>

<a id="models"></a>

## 🤖 Supported Models

| Policy | Code | Upstream | Commit | Benchmarks |
|---|---|---|---|---|
| π0.5 | [`models/openpi/`](models/openpi/) | [robocasa-benchmark/openpi](https://github.com/robocasa-benchmark/openpi), a fork of [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | [`5a6beda`](https://github.com/robocasa-benchmark/openpi/commit/5a6beda9ff99da30b4e1b59320f6a32971d7c397) | RoboTwin 2.0, LIBERO |
| InternVLA-A1 | [`models/InternVLA-A1/`](models/InternVLA-A1/) | [Sage-PhysicalAI/InternVLA-A-series](https://github.com/Sage-PhysicalAI/InternVLA-A-series), formerly InternRobotics/InternVLA-A1 | [`a370759`](https://github.com/Sage-PhysicalAI/InternVLA-A-series/commit/a3707592607575aac35355ecf010264f666a700b) | RoboTwin 2.0, LIBERO |
| Motus | [`models/Motus/`](models/Motus/) | [thu-ml/Motus](https://github.com/thu-ml/Motus) | [`f771216`](https://github.com/thu-ml/Motus/commit/f771216802b8a1601599422f12088bee3c068c14) | RoboTwin 2.0, LIBERO |
| LingBot-VA | [`models/lingbot-va/`](models/lingbot-va/) | [Robbyant/lingbot-va](https://github.com/Robbyant/lingbot-va) | [`58c2ae5`](https://github.com/Robbyant/lingbot-va/commit/58c2ae5bac46bd8114065bea9d7d256eb67c16c3) | RoboTwin 2.0, LIBERO |

Each policy directory is a complete copy of its upstream repository at the pinned commit plus the changes made for
the paper. `models/<policy>/README.md` lists the changes and how to train and evaluate; `patches/<policy>.patch` is
the same delta as a unified diff.

<div align="center">
  <img src="assets/architecture_overview.png" alt="The four Mixture-of-Transformers policies" width="100%">
  <br><em>The four policies and their expert streams (Und = vision-language understanding, Gen / Video = visual generation, Action), fused by joint attention in every layer.</em>
</div>

<a id="checkpoints"></a>

## 📦 Checkpoints

The released checkpoints are in the [Hugging Face collection](https://huggingface.co/collections/Songyao-Jin/less-fusion-same-action-6b0e85b186dd80488c05bb77); each repo has a model card with the training
recipe, the paper's numbers and the evaluation command.

**Deployed early-layer fusion** (Section 5 of the paper):

| Policy | Checkpoint | What it is |
|---|---|---|
| InternVLA-A1 × RoboTwin 2.0 | [🤗 less-fusion-internvla-a1-robotwin-early14-deploy](https://huggingface.co/Songyao-Jin/less-fusion-internvla-a1-robotwin-early14-deploy) | The early-half arm (N = 14) with Und / Gen truncated to 14 layers: 2.30B parameters, evaluated without any fusion flag. The full early-half weights are [🤗 less-fusion-internvla-a1-robotwin-early14](https://huggingface.co/Songyao-Jin/less-fusion-internvla-a1-robotwin-early14). |
| LingBot-VA × RoboTwin 2.0 | [🤗 less-fusion-lingbot-va-robotwin-early15](https://huggingface.co/Songyao-Jin/less-fusion-lingbot-va-robotwin-early15) | The early-half arm (N = 15). Serve it with `LINGBOT_STRUCTURAL_CUT=1` to drop the historical KV cache of layers ≥ 15; the weights are the same on both paths. |

**Dense starting points.** Upstream releases no dense model for four of the eight (policy, benchmark) pairs; ours fill
that gap, so the sparse arms can be trained from the paper's starting points without the dense fine-tuning:

| Policy × benchmark | Dense checkpoint |
|---|---|
| π0.5 × RoboTwin 2.0 | [🤗 less-fusion-pi05-robotwin-dense](https://huggingface.co/Songyao-Jin/less-fusion-pi05-robotwin-dense) |
| InternVLA-A1 × LIBERO | [🤗 less-fusion-internvla-a1-libero-dense](https://huggingface.co/Songyao-Jin/less-fusion-internvla-a1-libero-dense) |
| Motus × LIBERO | [🤗 less-fusion-motus-libero-dense](https://huggingface.co/Songyao-Jin/less-fusion-motus-libero-dense) |
| LingBot-VA × LIBERO | [🤗 Spatial](https://huggingface.co/Songyao-Jin/less-fusion-lingbot-va-libero-spatial-dense) · [🤗 Object](https://huggingface.co/Songyao-Jin/less-fusion-lingbot-va-libero-object-dense) · [🤗 Goal](https://huggingface.co/Songyao-Jin/less-fusion-lingbot-va-libero-goal-dense) |

For the other four pairs the dense model is the upstream release: `pi05_libero` (`gs://openpi-assets/checkpoints/pi05_libero`),
[InternVLA-A1-3B-RoboTwin](https://huggingface.co/InternRobotics/InternVLA-A1-3B-RoboTwin),
[Motus_robotwin2](https://huggingface.co/motus-robotics/Motus_robotwin2) and
[lingbot-va-posttrain-robotwin](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin)
([lingbot-va-posttrain-libero-long](https://huggingface.co/robbyant/lingbot-va-posttrain-libero-long) for LIBERO-Long).

**Control arm of Appendix F.2.** The cross-only random arm of Motus × LIBERO (Table 22) is
[🤗 less-fusion-motus-libero-random-cross](https://huggingface.co/Songyao-Jin/less-fusion-motus-libero-random-cross); its
`fusion.json` records the pattern (`random_cross`, seed 42), so the Motus evaluators pick it up without flags.

**Using a checkpoint**

- **Evaluate it without fusion flags.** Every released checkpoint records its fusion pattern and the evaluation code
  reads it ([the rule](#fusion-record)); a flag that disagrees with the record is refused. The deployment checkpoints
  carry their depth and their pattern in their own metadata.
- InternVLA-A1 loads by repo id (`--ckpt Songyao-Jin/<name>`). π0.5, Motus and LingBot-VA: download the repo and point the
  launcher at the directory.
- LingBot-VA repos hold `transformer/` only; link `vae/`, `text_encoder/` and `tokenizer/` from the upstream checkpoint
  next to it.

<a id="quick-start"></a>

## 🚀 Quick Start

```bash
git clone --recursive https://github.com/Songyao-Jin/less-fusion-same-action.git
```

Pick a policy and follow its README. Each directory is self-contained: the upstream installation and data
preparation docs are kept next to ours (`README_upstream.md`).

- π0.5: [`models/openpi/README.md`](models/openpi/README.md)
- InternVLA-A1: [`models/InternVLA-A1/README.md`](models/InternVLA-A1/README.md)
- Motus: [`models/Motus/README.md`](models/Motus/README.md)
- LingBot-VA: [`models/lingbot-va/README.md`](models/lingbot-va/README.md)

<details>
<summary>Repository layout, submodules and patches</summary>

```
less-fusion-same-action/
├── models/
│   ├── openpi/           π0.5 (the PyTorch path of openpi) + the paper's changes; deploy/ = deployment code (Section 5)
│   ├── InternVLA-A1/     idem
│   ├── Motus/
│   └── lingbot-va/       idem
├── patches/              one unified diff per policy against its upstream commit
└── assets/               figures and rollout videos
```

The submodules are those of the upstream repositories at their pinned commits. Without `--recursive`, fetch only the
benchmark a policy needs:

```bash
git submodule update --init models/InternVLA-A1/third_party/RoboTwin   # RoboTwin 2.0 for InternVLA-A1
git submodule update --init models/openpi/third_party/libero            # LIBERO for openpi
```

The RoboTwin 2.0 evaluations of π0.5, Motus and LingBot-VA use a RoboTwin checkout of your own, as upstream does.
To rebuild a policy directory from upstream instead of using the copy here:

```bash
git clone https://github.com/Sage-PhysicalAI/InternVLA-A-series InternVLA-A1 && cd InternVLA-A1 && git checkout a370759
patch -p1 < ../patches/InternVLA-A1.patch
```

</details>

<a id="training-and-evaluation"></a>

## 🛠️ Training and Evaluation

The paper's three variants are the same three settings in every code base: **Dense** (the native connectivity),
**Early-layer fusion** (cross-expert attention only in the first N layers; the paper's main setting keeps the first
half, *early-half fusion*) and **Random** (half of each expert's attention blocks, drawn from a seed):

| Policy | Layers | Dense | Early-layer fusion (early-half: N = ⌊layers / 2⌋) | Random (ρ = 0.5) |
|---|:-:|---|---|---|
| π0.5 | 18 | `PI05_FUSION=dense` | `PI05_FUSION=early PI05_FUSION_LAYERS=9` | `PI05_FUSION=random PI05_RANDOM_SEED=<seed>` |
| InternVLA-A1 | 28 | `--fusion dense` | `--fusion early --fusion_layers 14` | `--fusion random --random_seed <seed>` |
| Motus | 30 | `--fusion dense` | `--fusion early --fusion_layers 15` | `--fusion random --random_seed <seed>` (`random_cross`: the cross-only control of Appendix F.2) |
| LingBot-VA | 30 | `LINGBOT_FUSION=dense` | `LINGBOT_FUSION=early LINGBOT_FUSION_LAYERS=15` | `LINGBOT_FUSION=random LINGBOT_RANDOM_SEED=<seed>` |

These select the pattern **at training time**: π0.5 and LingBot-VA read it from environment variables, so their
upstream entry points keep their command lines; InternVLA-A1 and Motus take flags. Early-layer fusion with another N is
`fusion_layers=N`; a different seed is a different random mask.

<a id="fusion-record"></a>
**A checkpoint carries its pattern.** One rule for every checkpoint written by this code:

- **Training writes it.** Every saved checkpoint records the pattern it was trained under.
- **Loading reads it by default (`auto`).** Evaluating or serving a checkpoint needs no fusion flag.
- **The flags are optional.** If they are given anyway, they must describe the recorded pattern, or loading is refused.
  This holds whenever the checkpoint is used as itself: evaluation, serving and resuming its run.
- **Checkpoints without the record behave as before.** The upstream releases and checkpoints written before the record
  existed take the flags as given, dense by default.
- **Resuming a run:** the resumed checkpoint's record decides; a flag for another pattern is refused.
- **A new run from a checkpoint:** an explicit flag wins, since training a sparse arm from a dense checkpoint is the
  normal recipe; without one, the run inherits the starting checkpoint's pattern.

| Policy | Where the record lives | Fusion flags at evaluation |
|---|---|---|
| π0.5 | `fusion.json` next to `model.safetensors` | `PI05_FUSION*`, optional |
| InternVLA-A1 | `fusion`, `fusion_layers`, `random_seed` in `config.json` | `--fusion`, default `auto` |
| Motus | `fusion.json` next to the weights in `pytorch_model/` | `--fusion`, default `auto` |
| LingBot-VA | `layer_cutoff`, `pruning_mode`, `random_seed` in `transformer/config.json` | none |

LingBot-VA's trainer differs in the last two points: it always takes the pattern from the `LINGBOT_FUSION*` variables,
dense when they are unset, and its launchers always set them. A new run therefore does not inherit the starting
checkpoint's pattern, and a resume has to name the run's pattern, which the trainer checks against the record.

**Training.** Each policy directory has two launchers, `scripts/less_fusion/train_robotwin.sh` and
`scripts/less_fusion/train_libero.sh`, which take `early | random` and reproduce the paper's sparse arms with the
recipe of the policy's README (`dense` is accepted where the paper's dense reference was trained here rather than
taken from a released checkpoint).

**Evaluation.** The pools spread a benchmark over the GPUs of one host and resume on restart; π0.5 is evaluated
through its policy server. Paths are relative to the policy directory:

- **π0.5**: [`scripts/serve_policy.py`](models/openpi/scripts/serve_policy.py) (the pattern comes from the checkpoint's
  `fusion.json`; the fusion variables are needed only for a checkpoint without one), then the
  RoboTwin adapter [`robotwin/`](models/openpi/robotwin/) and the upstream LIBERO client [`examples/libero/`](models/openpi/examples/libero/)
- **InternVLA-A1**: [`evaluation/RoboTwin/eval_pool.sh`](models/InternVLA-A1/evaluation/RoboTwin/eval_pool.sh) ·
  [`evaluation/LIBERO/eval_pool_libero.sh`](models/InternVLA-A1/evaluation/LIBERO/eval_pool_libero.sh)
- **Motus**: [`inference/robotwin/Motus/eval_pool_v2.sh`](models/Motus/inference/robotwin/Motus/eval_pool_v2.sh) ·
  [`inference/libero/eval_pool_libero.sh`](models/Motus/inference/libero/eval_pool_libero.sh)
- **LingBot-VA**: [`scripts/less_fusion/eval_pool_robotwin.sh`](models/lingbot-va/scripts/less_fusion/eval_pool_robotwin.sh) ·
  [`scripts/less_fusion/eval_pool_libero.sh`](models/lingbot-va/scripts/less_fusion/eval_pool_libero.sh)

<a id="results"></a>

## 📊 Results

Three connectivity settings per policy, each sparse setting fine-tuned from the dense checkpoint with the dense recipe
and evaluated against it. **Random** removes half of every sparsified stream's native attention blocks at random and
probes how redundant the connectivity is; **early-layer fusion** keeps cross-expert attention only in the first N
layers and turns that redundancy into deployment savings. The two have different budgets (early-half fusion removes
cross-expert blocks only) and are compared with Dense, not with each other.

<div align="center">

| Policy | Sparsified streams | Random: blocks removed | Early-half N | Early-half: blocks removed |
|---|---|:-:|:-:|:-:|
| π0.5 | Action (Und reads only itself and is left unchanged) | 18 of 36 | 9 of 18 | 9 |
| InternVLA-A1 | Gen, Action (Und unchanged) | 70 of 140 | 14 of 28 | 42 |
| Motus | Und, Video, Action | 135 of 270 | 15 of 30 | 90 |
| LingBot-VA | Video, Action (early-half also drops the historical KV of layers ≥ N) | 60 of 120 | 15 of 30 | 30 |

</div>

**Random sparsification reveals redundancy.** Task-averaged success rates (%). RoboTwin 2.0: 50 tasks × 100
episodes, mean of the clean and domain-randomized settings, three independently drawn masks A, B, C per policy.
LIBERO: 4 suites × 10 tasks × 50 episodes, one mask reused across the suites.

<div align="center">

| Policy | RoboTwin Dense | Mask A | Mask B | Mask C | Mean | LIBERO Dense | Random |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| π0.5 | 80.35 | 79.78 | 79.83 | 81.02 | 80.21 | 96.75 | 97.25 |
| InternVLA-A1 | 88.66 | 87.64 | 87.24 | 86.33 | 87.07 | 94.45 | 93.85 |
| Motus | 86.56 | 87.74 | 87.03 | 86.50 | 87.09 | 96.85 | 96.10 |
| LingBot-VA | 91.19 | 87.06 | 87.70 | 87.33 | 87.36 | 97.25 | 94.30 |

</div>

The three masks of a policy keep different blocks yet span at most 1.3 points: the connections are interchangeable,
none of them is essential.

**Early-layer fusion exploits the redundancy** (early-half setting, N = ⌊L/2⌋):

<div align="center">

| Policy | RoboTwin Dense | Early-half | LIBERO Dense | Early-half |
|---|:-:|:-:|:-:|:-:|
| π0.5 | 80.35 | 78.60 | 96.75 | 96.55 |
| InternVLA-A1 | 88.66 | 87.69 | 94.45 | 91.10 |
| Motus | 86.56 | 85.49 | 96.85 | 96.15 |
| LingBot-VA | 91.19 | 92.55 | 97.25 | 97.00 |

</div>

Per-setting and per-suite numbers are in the paper and on the [project page](https://songyao-jin.github.io/less-fusion-same-action/).

<a id="deployment"></a>

## ⚡ Efficient Deployment

<div align="center">
  <img src="assets/early_fusion_overview.png" alt="Early-layer fusion at deployment" width="100%">
</div>

Above the fusion depth N the conditioning experts are never read by the action expert, so their upper layers are
dropped from the deployed model (for early-half fusion: half of the Und stack of π0.5, half of the Und and Gen stacks
of InternVLA-A1); in LingBot-VA the upper layers no longer need the historical KV cache. Measured for the early-half setting on one NVIDIA L40S, eager
PyTorch, batch size 1:

<div align="center">

| Policy | Variant | Params (B) | Latency (ms) | Speedup | Peak memory (GiB) | Historical KV (GiB) |
|---|---|:-:|:-:|:-:|:-:|:-:|
| π0.5 | Dense | 3.62 | 338.4 | 1.00× | 13.76 | – |
| | Early-half | 2.63 | 260.1 | 1.30× | 10.05 | – |
| InternVLA-A1 | Dense | 3.22 | 351.0 | 1.00× | 12.25 | – |
| | Early-half | 2.30 | 310.5 | 1.13× | 8.78 | – |
| LingBot-VA | Dense | 5.79 | 7344 | 1.00× | 20.63 | 6.72 |
| | Early-half | 5.79 | 5187 | 1.42× | 17.26 | 3.36 |

<img src="assets/figure2_depth_sweep.png" alt="InternVLA-A1 with N retained fusion layers" width="55%">
<br><em>InternVLA-A1 on RoboTwin 2.0 with N = 28 (dense), 14, 7 and 3 retained fusion layers: success rate, and latency and loaded parameters / peak memory relative to the dense policy.</em>

</div>

Params = parameters loaded for inference; latency = median time per action chunk; historical KV = persistent
cross-chunk cache at a matched history length.

The deployment code is in each policy's `deploy/` directory (Motus is not part of this table):

| Policy | Removed at deployment | Code |
|---|---|---|
| π0.5 | PaliGemma text layers ≥ N (`Pi0Config.prefix_num_layers`) | [`models/openpi/deploy/`](models/openpi/deploy/): `truncate_checkpoint.py` writes the deployment checkpoint, `bench.py` measures it and runs the equivalence gates |
| InternVLA-A1 | Und and Gen layers ≥ N (`QwenA1Config.backbone_num_layers`) | [`models/InternVLA-A1/deploy/`](models/InternVLA-A1/deploy/): `truncate_checkpoint.py`, `check_equivalence.py`, `bench.py` |
| LingBot-VA | The historical KV cache of layers ≥ N (`structural_cut`, `LINGBOT_STRUCTURAL_CUT=1` at the server; the weights are unchanged) | [`models/lingbot-va/deploy/`](models/lingbot-va/deploy/): `bench.py` |

A deployment checkpoint carries its depth and its pattern in its own metadata and is evaluated or served without any fusion flag; the
equivalence gates check that it produces the same actions as the full checkpoint under the mask (details in the
policy READMEs).

<a id="citation"></a>

## 📝 Citation

```bibtex
@article{jin2026lessfusion,
  title   = {Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot Policy Models},
  author  = {Jin, Songyao and Zhou, Kun and Wang, Xinyue and He, Lukun and Cao, Jinglin and Mao, Lingjun and Xu, Wenpeng and Feng, Fan and Huang, Biwei},
  journal = {arXiv preprint arXiv:2611.37247},
  year    = {2026}
}
```

## 🙏 Acknowledgments

This repository builds on [openpi](https://github.com/Physical-Intelligence/openpi),
[InternVLA-A1](https://github.com/Sage-PhysicalAI/InternVLA-A-series), [Motus](https://github.com/thu-ml/Motus) and
[LingBot-VA](https://github.com/Robbyant/lingbot-va), and evaluates on
[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
We thank their authors for releasing their code, checkpoints and benchmarks.

## ⚖️ License

Each directory keeps the license of its upstream repository: Apache 2.0 for openpi, Motus and LingBot-VA, and
CC BY-NC-SA 4.0 for InternVLA-A1. The changes in a directory are released under that directory's license.
