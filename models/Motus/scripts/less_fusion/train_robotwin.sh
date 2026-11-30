#!/bin/bash
# Motus x RoboTwin 2.0: fine-tune one sparse arm from the released Stage-3 checkpoint (Motus_robotwin2).
# Recipe = that checkpoint's own fine-tuning stage (paper Table 12): 40k optimizer updates, effective batch 256
# (8 GPUs x micro-batch 4 x 8 accumulation), lr 5e-5 near-constant, warm-up 200, AdamW, bf16 with fp32 master
# weights (DeepSpeed ZeRO-1). The paper's Dense row is the released checkpoint evaluated as is.
#
# usage: bash scripts/less_fusion/train_robotwin.sh <early|random> <run_name> [gpus=0,1,2,3,4,5,6,7]
# env:   FUSION_LAYERS (early, default 15 = early-half fusion), RANDOM_SEED (random, default 42),
#        MASTER_PORT (default 29500), REPORT_TO (tensorboard|wandb), CUDA_HOME (DeepSpeed compiles its CUDA ops)
# before: set dataset_dir / pretrained model paths in configs/robotwin_early.yaml or configs/robotwin_random.yaml
set -euo pipefail
FUSION=${1:?early|random}; RUN=${2:?run_name}; GPUS=${3:-0,1,2,3,4,5,6,7}
cd "$(dirname "$0")/../.."   # repo root
export CUDA_VISIBLE_DEVICES=$GPUS; NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
export CUDA_HOME=${CUDA_HOME:-${CONDA_PREFIX:-/usr/local/cuda}}
export MOTUS_FUSION_MASK=1   # route the trimodal joint self-attention through the eager path so the mask is applied
case $FUSION in
  early)  CONFIG=configs/robotwin_early.yaml;  FLAGS="--fusion early --fusion_layers ${FUSION_LAYERS:-15}" ;;
  random) CONFIG=configs/robotwin_random.yaml; FLAGS="--fusion random --random_seed ${RANDOM_SEED:-42}" ;;
  *) echo "fusion must be early or random (got '$FUSION')"; exit 2 ;;
esac
[ "$NGPU" -eq 8 ] || echo "note: the configs assume 8 GPUs (micro-batch 4 x 8 accumulation x 8 = 256); adjust gradient_accumulation_steps for $NGPU GPUs"
echo "[$(date -u)] fusion=$FUSION run=$RUN config=$CONFIG gpus=$GPUS flags=$FLAGS"
exec torchrun --nnodes=1 --nproc_per_node="$NGPU" --node_rank=0 --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29500}" \
    train/train.py --deepspeed configs/zero1.json --config "$CONFIG" --run_name "$RUN" --report_to "${REPORT_TO:-tensorboard}" $FLAGS
