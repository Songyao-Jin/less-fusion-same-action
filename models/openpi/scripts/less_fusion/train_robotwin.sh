#!/bin/bash
# pi0.5 x RoboTwin 2.0: train one arm of the paper with the pi05_robotwin_cotrain config.
#
#   Dense reference : FUSION=dense,         INIT = pi05_base converted to PyTorch (examples/convert_jax_model_to_pytorch.py)
#   Sparse arms     : FUSION=early|random,  INIT = <dense reference>/200000 (weights only; optimizer and schedule restart)
#
# Recipe: 200k steps, global batch 128, lr 5e-5 after a 2k-step warm-up with cosine decay to 5e-6 over the 200k steps
# (the early-layer-fusion arm uses 1e-5 constant after the warm-up), AdamW (0.9, 0.95), weight decay 1e-10, grad clip 1.0,
# fp32 master weights + bf16 autocast, no EMA. The config's own defaults are the RoboTwin leaderboard protocol; the flags
# passed below set this recipe.
#
# usage: INIT=<weights dir> bash scripts/less_fusion/train_robotwin.sh <dense|early|random> <exp_name> [steps=200000] [gpus=0,1,2,3,4,5,6,7]
# env:   INIT               (required) directory containing model.safetensors to start from
#        HF_LEROBOT_HOME    LeRobot root holding robotwin2.0/ (openpi default: ~/.cache/huggingface/lerobot)
#        PI05_FUSION_LAYERS early: number of layers that keep cross-expert attention (default 9 = early-half fusion)
#        PI05_RANDOM_SEED   random: seed of the mask; a different seed is a different mask
#        OPENPI_GRAD_ACCUM  micro-batches per optimizer step: batch 128 = 8 GPUs x 16 x 1 on 141 GB cards; raise it on smaller cards
#        OPENPI_RANK8_TWEAKS 0 here: no TF32 / cudnn.benchmark / DDP static_graph at 8 ranks, as in the paper's RoboTwin arms
#        PEAK_LR            learning rate reached after the warm-up (default 5e-5; 1e-5 for the early arm)
#        DECAY_LR           final learning rate of the cosine decay over the run (default 5e-6; the early arm defaults to
#                           DECAY_LR = PEAK_LR, i.e. constant after the warm-up)
#        SAVE_INTERVAL      checkpoint every N steps (default 5000; a checkpoint is ~40 GB); WANDB_FLAGS (default --no-wandb-enabled)
#        OPENPI_NUM_WORKERS dataloader workers per rank (default 8); PYTHON (default python); RESUME=1 to continue <exp_name>
set -euo pipefail
FUSION=${1:?dense|early|random}; EXP=${2:?exp_name}; STEPS=${3:-200000}; GPUS=${4:-0,1,2,3,4,5,6,7}
: "${INIT:?set INIT=<dir with model.safetensors>}"
cd "$(dirname "$0")/../.."   # openpi root
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
export PI05_FUSION=$FUSION PI05_FUSION_LAYERS=${PI05_FUSION_LAYERS:-9} PI05_RANDOM_SEED=${PI05_RANDOM_SEED:-42}
export CUDA_VISIBLE_DEVICES=$GPUS JAX_PLATFORMS=cpu TOKENIZERS_PARALLELISM=false
export OPENPI_AMP=1 OPENPI_EMA=0 OPENPI_RANK8_TWEAKS=0 OPENPI_ADAMW_FUSED=${OPENPI_ADAMW_FUSED:-1} OPENPI_GRAD_ACCUM=${OPENPI_GRAD_ACCUM:-1}
BATCH=128; WARMUP=2000
PEAK_LR=${PEAK_LR:-$([ "$FUSION" = early ] && echo 1e-5 || echo 5e-5)}   # early-layer fusion trains at 1e-5, the other arms at 5e-5
DECAY_LR=${DECAY_LR:-$([ "$FUSION" = early ] && echo $PEAK_LR || echo 5e-6)}   # decay_lr == peak_lr -> constant after the warm-up (early arm); otherwise cosine decay to 5e-6
[ -f "$INIT/model.safetensors" ] || { echo "init weights missing: $INIT/model.safetensors"; exit 2; }
[ $((BATCH % (NGPU * OPENPI_GRAD_ACCUM))) -eq 0 ] || { echo "batch $BATCH is not divisible by gpus ($NGPU) x OPENPI_GRAD_ACCUM ($OPENPI_GRAD_ACCUM)"; exit 2; }
echo "[$(date -u)] fusion=$PI05_FUSION layers=$PI05_FUSION_LAYERS seed=$PI05_RANDOM_SEED exp=$EXP steps=$STEPS gpus=$GPUS init=$INIT batch=$BATCH accum=$OPENPI_GRAD_ACCUM"
exec ${PYTHON:-python} -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$NGPU scripts/train_pytorch.py pi05_robotwin_cotrain \
  --exp-name "$EXP" --pytorch-weight-path "$INIT" --batch-size $BATCH \
  --lr-schedule.warmup-steps $WARMUP --lr-schedule.peak-lr $PEAK_LR --lr-schedule.decay-steps $STEPS --lr-schedule.decay-lr $DECAY_LR \
  --num-train-steps $STEPS --save-interval ${SAVE_INTERVAL:-5000} --num-workers ${OPENPI_NUM_WORKERS:-8} \
  $( [ "${RESUME:-0}" = 1 ] && echo --resume || echo --overwrite ) ${WANDB_FLAGS:---no-wandb-enabled}
