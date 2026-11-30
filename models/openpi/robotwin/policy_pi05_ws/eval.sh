#!/bin/bash
# usage: bash policy/pi05_ws/eval.sh <task_name> <task_config> <ckpt_setting_tag> <seed> <gpu_id> <port> [host]
task_name=${1}; task_config=${2}; ckpt_setting=${3}; seed=${4}; gpu_id=${5}; port=${6}; host=${7:-127.0.0.1}
export CUDA_VISIBLE_DEVICES=${gpu_id}
unset __EGL_VENDOR_LIBRARY_DIRS   # let SAPIEN pick the system EGL vendor (a conda env may point this at Mesa)
cd "$(dirname "$0")/../.."   # RoboTwin root
PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py --config policy/pi05_ws/deploy_policy.yml \
    --overrides \
    --task_name ${task_name} \
    --task_config ${task_config} \
    --ckpt_setting ${ckpt_setting} \
    --seed ${seed} \
    --policy_name pi05_ws \
    --host ${host} \
    --port ${port}
