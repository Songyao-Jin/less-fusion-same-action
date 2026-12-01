#!/bin/bash
# Motus x LIBERO (paper Table 12): the dense reference and the two sparse arms.
#   dense  : 30k optimizer updates from the released Stage-2 Motus checkpoint (configs/libero.yaml; effective batch 256 =
#            8 GPUs x 16 x 2, lr 5e-5 near-constant, warm-up 200). The paper's Dense row is this run's 30k checkpoint.
#   early / random / random_cross : 15k optimizer updates from the dense run's 15k checkpoint, weights only
#            (configs/libero_{early,random,random_cross}.yaml: finetune.checkpoint_path -> <dense run>/checkpoint_step_15000/pytorch_model;
#            effective batch 256 = 8 GPUs x 8 x 4 because the eager joint attention needs the smaller micro-batch).
#            random_cross is the cross-only random control of Appendix F.2 (Table 22).
# Data: data/libero/libero_converter.py (HF lerobot/libero -> Motus layout), path in the configs' dataset_dir.
#
# usage: bash scripts/less_fusion/train_libero.sh <dense|early|random|random_cross> <run_name> [gpus=0,1,2,3,4,5,6,7]
# env:   FUSION_LAYERS (early, default 15), RANDOM_SEED (random / random_cross, default 42), MASTER_PORT, REPORT_TO, CUDA_HOME
set -euo pipefail
FUSION=${1:?dense|early|random|random_cross}; RUN=${2:?run_name}; GPUS=${3:-0,1,2,3,4,5,6,7}
cd "$(dirname "$0")/../.."   # repo root
export CUDA_VISIBLE_DEVICES=$GPUS; NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
export CUDA_HOME=${CUDA_HOME:-${CONDA_PREFIX:-/usr/local/cuda}}
case $FUSION in
  dense)  CONFIG=configs/libero.yaml;        FLAGS="--fusion dense" ;;
  early)  CONFIG=configs/libero_early.yaml;  FLAGS="--fusion early --fusion_layers ${FUSION_LAYERS:-15}"; export MOTUS_FUSION_MASK=1 ;;
  random) CONFIG=configs/libero_random.yaml; FLAGS="--fusion random --random_seed ${RANDOM_SEED:-42}";   export MOTUS_FUSION_MASK=1 ;;
  random_cross) CONFIG=configs/libero_random_cross.yaml; FLAGS="--fusion random_cross --random_seed ${RANDOM_SEED:-42}"; export MOTUS_FUSION_MASK=1 ;;
  *) echo "fusion must be dense, early, random or random_cross (got '$FUSION')"; exit 2 ;;
esac
[ "$NGPU" -eq 8 ] || echo "note: the configs assume 8 GPUs (effective batch 256); adjust gradient_accumulation_steps for $NGPU GPUs"
echo "[$(date -u)] fusion=$FUSION run=$RUN config=$CONFIG gpus=$GPUS flags=$FLAGS"
exec torchrun --nnodes=1 --nproc_per_node="$NGPU" --node_rank=0 --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29500}" \
    train/train.py --deepspeed configs/zero1.json --config "$CONFIG" --run_name "$RUN" --report_to "${REPORT_TO:-tensorboard}" $FLAGS
