#!/bin/bash
# LingBot-VA x LIBERO (paper Table 3): train one arm of the paper with the libero_fusion_train config. Per suite:
#   Dense          : LIBERO-Long = the released robbyant/lingbot-va-posttrain-libero-long checkpoint, evaluated as is.
#                    Spatial / Object / Goal = this script with `dense` from robbyant/lingbot-va-base on the suite's data.
#   early / random : from the dense checkpoint's weights (Long: the released checkpoint; Spatial / Object / Goal: the
#                    dense run's 4k checkpoint) under the mask.
#   Recipe (all arms): 5k optimizer updates, effective batch 120 = 8 GPUs x batch 1 x 15 accumulation steps; AdamW
#   lr 1e-5, betas (0.9, 0.95), weight decay 0.1, 10 warm-up steps; the 4k checkpoint is evaluated.
# Data: LIBERO-Long = robbyant/libero-long-lerobot; the other suites were converted to the same LeRobot + latents layout
#       (upstream README, "Custom Dataset Preparation").
#
# usage: LINGBOT_DATASET=<dataset root> LINGBOT_INIT=<checkpoint dir> \
#        bash scripts/less_fusion/train_libero.sh <dense|early|random> <save_root> [gpus=0,1,2,3,4,5,6,7]
# env:   LINGBOT_FUSION_LAYERS (early, default 15), LINGBOT_RANDOM_SEED (random, default 42)
#        LINGBOT_STEPS (5000), LINGBOT_GRAD_ACCUM (15), LINGBOT_SAVE_INTERVAL (1000)
#        LINGBOT_RESUME_FROM=<save_root>/checkpoints/checkpoint_step_N  to continue an interrupted run
#        LINGBOT_WANDB=1 (+ WANDB_API_KEY / WANDB_BASE_URL / WANDB_TEAM_NAME / WANDB_PROJECT), MASTER_PORT, PYTHON
set -euo pipefail
FUSION=${1:?dense|early|random}; SAVE_ROOT=${2:?save_root}; GPUS=${3:-0,1,2,3,4,5,6,7}
: "${LINGBOT_DATASET:?set LINGBOT_DATASET=<LeRobot dataset root with latents/ and empty_emb.pt>}"
: "${LINGBOT_INIT:?set LINGBOT_INIT=<checkpoint dir whose transformer/ provides the initial weights>}"
for v in LINGBOT_DATASET LINGBOT_INIT LINGBOT_EVAL_CKPT LINGBOT_RESUME_FROM ROBOTWIN_ROOT LIBERO_ROOT; do   # absolute paths survive the cd below
    [ -n "${!v:-}" ] && [ -d "${!v}" ] && printf -v "$v" '%s' "$(cd "${!v}" && pwd)" && export "$v"
done
cd "$(dirname "$0")/../.."   # repo root
export LINGBOT_FUSION=$FUSION CUDA_VISIBLE_DEVICES=$GPUS TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l | tr -d ' ')
[ -f "$LINGBOT_INIT/transformer/config.json" ] || { echo "no transformer/config.json under LINGBOT_INIT=$LINGBOT_INIT"; exit 2; }
[ -f "$LINGBOT_DATASET/empty_emb.pt" ] || { echo "no empty_emb.pt under LINGBOT_DATASET=$LINGBOT_DATASET"; exit 2; }
echo "[$(date -u)] fusion=$FUSION layers=${LINGBOT_FUSION_LAYERS:-15} seed=${LINGBOT_RANDOM_SEED:-42} steps=${LINGBOT_STEPS:-5000} accum=${LINGBOT_GRAD_ACCUM:-15} gpus=$GPUS init=$LINGBOT_INIT dataset=$LINGBOT_DATASET save_root=$SAVE_ROOT resume=${LINGBOT_RESUME_FROM:-none}"
exec ${PYTHON:-python} -m torch.distributed.run --nproc_per_node="$NGPU" --master_port "${MASTER_PORT:-29501}" --local-ranks-filter 0 --tee 3 \
    -m wan_va.train --config-name libero_fusion_train --save-root "$SAVE_ROOT"
