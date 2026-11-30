#!/bin/bash
# InternVLA-A1 x RoboTwin 2.0 (paper Table 2): train one arm of the paper.
#   Dense          : the released InternRobotics/InternVLA-A1-3B-RoboTwin checkpoint, evaluated as is (nothing to train;
#                    `dense` here runs the same recipe without a mask).
#   early / random : 200k optimizer steps from that checkpoint under the mask. 8 GPUs x batch 16 = 128, lr 5e-5 -> 5e-6
#                    (cosine over the 200k steps, 2k warm-up), AdamW of the upstream recipe, bf16, seed 42, delta actions
#                    normalised with the external aloha/delta stats (tutorials/finetune_internvla_a1_with_robotwin.md).
# Data: hxma/RoboTwin-LeRobot-v3.0, the 100 LeRobot repos under ${HF_HOME}/lerobot/robotwin/<task>/aloha-agilex*, and
#       the aggregated stats at ${HF_HOME}/lerobot/stats/aloha/delta/stats.json (upstream tutorial).
#
# usage: HF_HOME=<hf cache> bash scripts/less_fusion/train_robotwin.sh <dense|early|random> [gpus=0,1,2,3,4,5,6,7]
# env:   PRETRAINED_PATH (InternRobotics/InternVLA-A1-3B-RoboTwin), FUSION_LAYERS (14), RANDOM_SEED (42), STEPS (200000),
#        SAVE_FREQ (20000), BATCH_SIZE (16), MASTER_PORT (6379), OUTPUT_ROOT (outputs), WANDB_ENABLE (false), TAG
set -euo pipefail
FUSION=${1:?dense|early|random}; GPUS=${2:-0,1,2,3,4,5,6,7}
: "${HF_HOME:?set HF_HOME=<hf cache holding lerobot/robotwin and lerobot/stats/aloha/delta/stats.json>}"
cd "$(dirname "$0")/../.."   # repo root
export CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l | tr -d ' ')
PRETRAINED_PATH=${PRETRAINED_PATH:-InternRobotics/InternVLA-A1-3B-RoboTwin}
STEPS=${STEPS:-200000}; SAVE_FREQ=${SAVE_FREQ:-20000}; BATCH_SIZE=${BATCH_SIZE:-16}
FUSION_LAYERS=${FUSION_LAYERS:-14}; RANDOM_SEED=${RANDOM_SEED:-42}

# The 100 RoboTwin repos (50 tasks x {clean, randomized}), discovered the way the upstream launcher does.
DATASET_REPO_ID=$(find -L "${HF_HOME}/lerobot/robotwin" -mindepth 2 -maxdepth 2 -type d -name "aloha-agilex*" 2>/dev/null \
    | while read -r d; do [[ -d "$d/meta" && -d "$d/videos" ]] && echo "${d#"${HF_HOME}"/lerobot/}"; done | sort -u | tr '\n' ' ')
[ -n "$DATASET_REPO_ID" ] || { echo "no RoboTwin LeRobot repos under ${HF_HOME}/lerobot/robotwin"; exit 2; }
STATS=${HF_HOME}/lerobot/stats/aloha/delta/stats.json
[ -f "$STATS" ] || { echo "external stats missing: $STATS"; exit 2; }

case $FUSION in
  dense)  SCRIPT=src/lerobot/scripts/lerobot_train.py;             FLAGS=(); TAG=${TAG:-dense} ;;
  early)  SCRIPT=src/lerobot/scripts/lerobot_train_with_fusion_mask.py; FLAGS=(--fusion early --fusion_layers "$FUSION_LAYERS"); TAG=${TAG:-early$FUSION_LAYERS} ;;
  random) SCRIPT=src/lerobot/scripts/lerobot_train_with_fusion_mask.py; FLAGS=(--fusion random --random_seed "$RANDOM_SEED"); TAG=${TAG:-random} ;;
  *) echo "fusion must be dense, early or random (got '$FUSION')"; exit 2 ;;
esac
JOB_NAME="$(date +'%Y_%m_%d_%H_%M_%S')-qwena1-robotwin-delta-${TAG}-finetune"
OUTPUT_DIR=${OUTPUT_ROOT:-outputs}/qwena1/${JOB_NAME}
echo "[$(date -u)] fusion=$FUSION flags=${FLAGS[*]:-none} gpus=$GPUS (x$BATCH_SIZE = $((NGPU * BATCH_SIZE))) steps=$STEPS init=$PRETRAINED_PATH repos=$(echo $DATASET_REPO_ID | wc -w | tr -d ' ') out=$OUTPUT_DIR"
exec accelerate launch $( [ "$NGPU" -gt 1 ] && echo --multi_gpu ) --num_processes="$NGPU" --num_machines=1 --machine_rank=0 \
    --main_process_ip=127.0.0.1 --main_process_port="${MASTER_PORT:-6379}" \
    "$SCRIPT" "${FLAGS[@]}" \
    --output_dir="$OUTPUT_DIR" --job_name="$JOB_NAME" --num_workers=12 \
    --policy.type=qwena1 --policy.repo_id=lerobot_lab/qwena1 --policy.pretrained_path="$PRETRAINED_PATH" \
    --policy.push_to_hub=false --policy.gradient_checkpointing=false --policy.dtype=bfloat16 \
    --policy.optimizer_lr=5.0e-5 --policy.scheduler_warmup_steps=2000 --policy.scheduler_decay_steps="$STEPS" \
    --policy.scheduler_decay_lr=5.0e-6 --policy.freeze_vision_encoder=false --policy.train_expert_only=false \
    --policy.train_vlm_only=false --policy.qwen3_vl_variant=qwen3_vl_28l --policy.action_expert_variant=qwen3_28l \
    --dataset.type=qwena1 --dataset.repo_id="$DATASET_REPO_ID" --dataset.action_mode=delta \
    --dataset.use_external_stats=true --dataset.external_stats_path="$STATS" \
    --seed=42 --batch_size="$BATCH_SIZE" --steps="$STEPS" --save_freq="$SAVE_FREQ" --log_freq=200 \
    --wandb.enable="${WANDB_ENABLE:-false}" --wandb.project=lerobot_lab_qwena1 --wandb.disable_artifact=true
