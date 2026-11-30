#!/bin/bash
# pi0.5 x LIBERO: fine-tune one sparse arm (early-half or random) from the released pi05_libero checkpoint with the
# unchanged pi05_libero config = the paper's LIBERO recipe: 30k steps, global batch 256, lr 5e-5 constant after a 10k-step
# warm-up, EMA 0.999, fp32 master weights + bf16 autocast. The paper's Dense row is the released checkpoint evaluated as is.
#
# usage: INIT=<pi05_libero PyTorch weights dir> bash scripts/less_fusion/train_libero.sh <early|random> <exp_name> [steps=30000] [gpus=0,1,2,3,4,5,6,7]
# env:   INIT (required), HF_LEROBOT_HOME (holds physical-intelligence/libero), PI05_FUSION_LAYERS (default 9), PI05_RANDOM_SEED (random: seed of the mask),
#        OPENPI_GRAD_ACCUM (micro-batches per step: batch 256 = 8 GPUs x 32 x 1 on 141 GB cards; raise it on smaller cards),
#        OPENPI_RANK8_TWEAKS (default 1: TF32 matmuls, cudnn.benchmark and DDP static_graph at 8 ranks, as in the paper's LIBERO arms),
#        OPENPI_EMA_DECAY (default: the config's 0.999), SAVE_INTERVAL (default 5000; a checkpoint is ~55 GB with the EMA copy),
#        WANDB_FLAGS (default --no-wandb-enabled), OPENPI_NUM_WORKERS (default 16), PYTHON, RESUME=1
set -euo pipefail
FUSION=${1:?early|random}; EXP=${2:?exp_name}; STEPS=${3:-30000}; GPUS=${4:-0,1,2,3,4,5,6,7}
: "${INIT:?set INIT=<dir with model.safetensors>}"
cd "$(dirname "$0")/../.."   # openpi root
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
export PI05_FUSION=$FUSION PI05_FUSION_LAYERS=${PI05_FUSION_LAYERS:-9} PI05_RANDOM_SEED=${PI05_RANDOM_SEED:-42}
export CUDA_VISIBLE_DEVICES=$GPUS JAX_PLATFORMS=cpu TOKENIZERS_PARALLELISM=false
export OPENPI_AMP=1 OPENPI_EMA=1 OPENPI_ADAMW_FUSED=${OPENPI_ADAMW_FUSED:-1} OPENPI_GRAD_ACCUM=${OPENPI_GRAD_ACCUM:-1} OPENPI_RANK8_TWEAKS=${OPENPI_RANK8_TWEAKS:-1}
[ -f "$INIT/model.safetensors" ] || { echo "init weights missing: $INIT/model.safetensors"; exit 2; }
[ $((256 % (NGPU * OPENPI_GRAD_ACCUM))) -eq 0 ] || { echo "batch 256 is not divisible by gpus ($NGPU) x OPENPI_GRAD_ACCUM ($OPENPI_GRAD_ACCUM)"; exit 2; }
echo "[$(date -u)] fusion=$PI05_FUSION layers=$PI05_FUSION_LAYERS seed=$PI05_RANDOM_SEED exp=$EXP steps=$STEPS gpus=$GPUS init=$INIT accum=$OPENPI_GRAD_ACCUM"
exec ${PYTHON:-python} -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$NGPU scripts/train_pytorch.py pi05_libero \
  --exp-name "$EXP" --pytorch-weight-path "$INIT" \
  --num-train-steps $STEPS --save-interval ${SAVE_INTERVAL:-5000} --num-workers ${OPENPI_NUM_WORKERS:-16} \
  $( [ "${RESUME:-0}" = 1 ] && echo --resume || echo --overwrite ) ${WANDB_FLAGS:---no-wandb-enabled}
