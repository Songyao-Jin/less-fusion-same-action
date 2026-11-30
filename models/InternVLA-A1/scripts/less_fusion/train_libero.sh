#!/bin/bash
# InternVLA-A1 x LIBERO (paper Table 3): train one arm of the paper on lerobot/libero (LeRobot v3.0, the four LIBERO
# suites, 1693 episodes, robot_type panda) at ${HF_HOME}/lerobot/lerobot/libero.
#   dense          : 100k optimizer steps from InternRobotics/InternVLA-A1-3B. The paper's Dense is its 40k checkpoint.
#   early / random : from the dense run's 40k checkpoint weights (PRETRAINED_PATH=<dense run>/checkpoints/040000/
#                    pretrained_model; weights only, optimizer and schedule start fresh) with the same 100k schedule.
#                    The paper evaluates the 50k checkpoint; the runs were stopped after 60k.
# Recipe (all arms): 8 GPUs x batch 16 = 128, lr 5e-5 -> 5e-6 (cosine over STEPS, 2k warm-up), bf16, seed 42, absolute
# actions with the dataset's own stats (stats key panda); checkpoints every 5k steps.
#
# usage: HF_HOME=<hf cache> [PRETRAINED_PATH=<init>] bash scripts/less_fusion/train_libero.sh <dense|early|random> [gpus=0,1,2,3,4,5,6,7]
# env:   PRETRAINED_PATH (InternRobotics/InternVLA-A1-3B; set it to the dense 40k checkpoint for early / random),
#        DATASET_REPO_ID (lerobot/libero), FUSION_LAYERS (14), RANDOM_SEED (42), STEPS (100000), SAVE_FREQ (5000),
#        BATCH_SIZE (16), MASTER_PORT (6379), OUTPUT_ROOT (outputs), WANDB_ENABLE (false), TAG
#        NCCL_NVLS_ENABLE=0 if an 8-rank NCCL init fails with "Cuda failure 401" on an NVSwitch host (NVLink P2P stays on)
set -euo pipefail
FUSION=${1:?dense|early|random}; GPUS=${2:-0,1,2,3,4,5,6,7}
: "${HF_HOME:?set HF_HOME=<hf cache holding lerobot/lerobot/libero>}"
cd "$(dirname "$0")/../.."   # repo root
export CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l | tr -d ' ')
PRETRAINED_PATH=${PRETRAINED_PATH:-InternRobotics/InternVLA-A1-3B}
DATASET_REPO_ID=${DATASET_REPO_ID:-lerobot/libero}
STEPS=${STEPS:-100000}; SAVE_FREQ=${SAVE_FREQ:-5000}; BATCH_SIZE=${BATCH_SIZE:-16}
FUSION_LAYERS=${FUSION_LAYERS:-14}; RANDOM_SEED=${RANDOM_SEED:-42}
[ -f "${HF_HOME}/lerobot/${DATASET_REPO_ID}/meta/info.json" ] || { echo "dataset not found at ${HF_HOME}/lerobot/${DATASET_REPO_ID}"; exit 2; }

case $FUSION in
  dense)  SCRIPT=src/lerobot/scripts/lerobot_train.py;             FLAGS=(); TAG=${TAG:-dense} ;;
  early)  SCRIPT=src/lerobot/scripts/lerobot_train_with_fusion_mask.py; FLAGS=(--fusion early --fusion_layers "$FUSION_LAYERS"); TAG=${TAG:-early$FUSION_LAYERS} ;;
  random) SCRIPT=src/lerobot/scripts/lerobot_train_with_fusion_mask.py; FLAGS=(--fusion random --random_seed "$RANDOM_SEED"); TAG=${TAG:-random} ;;
  *) echo "fusion must be dense, early or random (got '$FUSION')"; exit 2 ;;
esac
[ "$FUSION" = dense ] || [ "$PRETRAINED_PATH" != "InternRobotics/InternVLA-A1-3B" ] || \
    echo "note: the paper's sparse LIBERO arms start from the dense run's 40k checkpoint (PRETRAINED_PATH), not from the base model"
JOB_NAME="$(date +'%Y_%m_%d_%H_%M_%S')-qwena1-libero-abs-${TAG}-finetune"
OUTPUT_DIR=${OUTPUT_ROOT:-outputs}/qwena1/${JOB_NAME}
echo "[$(date -u)] fusion=$FUSION flags=${FLAGS[*]:-none} gpus=$GPUS (x$BATCH_SIZE = $((NGPU * BATCH_SIZE))) steps=$STEPS init=$PRETRAINED_PATH data=$DATASET_REPO_ID out=$OUTPUT_DIR"
exec accelerate launch $( [ "$NGPU" -gt 1 ] && echo --multi_gpu ) --num_processes="$NGPU" --num_machines=1 --machine_rank=0 \
    --main_process_ip=127.0.0.1 --main_process_port="${MASTER_PORT:-6379}" \
    "$SCRIPT" "${FLAGS[@]}" \
    --output_dir="$OUTPUT_DIR" --job_name="$JOB_NAME" --num_workers=12 \
    --policy.type=qwena1 --policy.repo_id=lerobot_lab/qwena1 --policy.pretrained_path="$PRETRAINED_PATH" \
    --policy.push_to_hub=false --policy.gradient_checkpointing=false --policy.dtype=bfloat16 \
    --policy.optimizer_lr=5.0e-5 --policy.scheduler_warmup_steps=2000 --policy.scheduler_decay_steps="$STEPS" \
    --policy.scheduler_decay_lr=5.0e-6 --policy.freeze_vision_encoder=false --policy.train_expert_only=false \
    --policy.train_vlm_only=false --policy.qwen3_vl_variant=qwen3_vl_28l --policy.action_expert_variant=qwen3_28l \
    --dataset.type=qwena1 --dataset.repo_id="$DATASET_REPO_ID" --dataset.action_mode=abs --dataset.use_external_stats=false \
    --seed=42 --batch_size="$BATCH_SIZE" --steps="$STEPS" --save_freq="$SAVE_FREQ" --log_freq=200 \
    --wandb.enable="${WANDB_ENABLE:-false}" --wandb.project=lerobot_lab_qwena1_libero --wandb.disable_artifact=true
