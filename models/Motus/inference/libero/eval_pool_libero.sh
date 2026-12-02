#!/usr/bin/env bash
# eval_pool_libero.sh -- multi-GPU pool for Motus LIBERO eval (one worker per GPU).
#
#   new    : GPUS="2 3 4 5" bash inference/libero/eval_pool_libero.sh new --ckpt <checkpoint_step_N/pytorch_model> \
#                 --tag baseline_10k [--test-num 50] [--suites "spatial object goal 10"] [--replan 8] [--no-videos] \
#                 [--extra-args "--args.vlm_prompt_style deploy"] [--yes]
#   resume : GPUS="2 3" bash inference/libero/eval_pool_libero.sh resume <run_dir>
#
# Unit of work = (suite, task_idx). The 40 pairs are dealt round-robin over the GPU list; every
# worker runs inference/libero/inference_libero_eval.py with --args.resume_dir <run_dir> so all
# workers append to ONE results.jsonl (line-buffered, <4 KB lines => atomic appends) and crashed
# pairs go to errors.jsonl (a later `resume` retries only the missing pairs). run_meta.json of the
# first worker documents the protocol; the pool writes pool_meta.json with the launch settings.
#
# Env: MOTUS_LIBERO_ENV (required: the Python env with LIBERO + the Motus deps), MOTUS_ROOT (repo),
#      WAN_PATH / VLM_PATH (default <repo>/pretrained_models/...), CONFIG (default configs/libero.yaml).
# Fusion pattern: the evaluator reads the checkpoint's pytorch_model/fusion.json (--args.fusion auto, its default);
# explicit flags in --extra-args ("--args.fusion early --args.fusion_layers 15") are optional and must agree with it.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOTUS_ROOT="${MOTUS_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
MOTUS_LIBERO_ENV="${MOTUS_LIBERO_ENV:?set MOTUS_LIBERO_ENV to the Python env (with LIBERO) used for evaluation}"
WAN_PATH="${WAN_PATH:-${MOTUS_ROOT}/pretrained_models/Wan2.2-TI2V-5B}"
VLM_PATH="${VLM_PATH:-${MOTUS_ROOT}/pretrained_models/Qwen3-VL-2B-Instruct}"
CONFIG="${CONFIG:-${MOTUS_ROOT}/configs/libero.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${MOTUS_ROOT}/inference/libero/output}"
GPUS_STR="${GPUS:-0 1 2 3 4 5 6 7}"
read -r -a GPU_LIST <<< "${GPUS_STR}"

SUBCMD="${1:-}"; shift || true
[[ "${SUBCMD}" == "new" || "${SUBCMD}" == "resume" ]] || { echo "usage: $0 new|resume ..."; exit 1; }

CKPT=""; TAG="untagged"; TEST_NUM=50; SUITES="spatial object goal 10"; REPLAN=8; VIDEO_ARG=""; EXTRA_ARGS=""; YES=0; RUN_DIR=""
if [[ "${SUBCMD}" == "resume" ]]; then
    RUN_DIR="${1:?run dir}"; shift || true
    RUN_DIR="$(cd "${RUN_DIR}" && pwd)"
    [[ -f "${RUN_DIR}/pool_meta.json" ]] || { echo "no pool_meta.json in ${RUN_DIR}"; exit 1; }
    CKPT=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['ckpt'])" "${RUN_DIR}/pool_meta.json")
    TEST_NUM=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['test_num'])" "${RUN_DIR}/pool_meta.json")
    SUITES=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['suites'])" "${RUN_DIR}/pool_meta.json")
    REPLAN=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['replan'])" "${RUN_DIR}/pool_meta.json")
    VIDEO_ARG=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['video_arg'])" "${RUN_DIR}/pool_meta.json")
    EXTRA_ARGS=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['extra_args'])" "${RUN_DIR}/pool_meta.json")
    YES=1
fi
while [[ $# -gt 0 ]]; do
    case "$1" in
        --ckpt) CKPT="$2"; shift 2 ;;
        --tag) TAG="$2"; shift 2 ;;
        --test-num) TEST_NUM="$2"; shift 2 ;;
        --suites) SUITES="$2"; shift 2 ;;
        --replan) REPLAN="$2"; shift 2 ;;
        --no-videos) VIDEO_ARG="--args.no-save_videos"; shift ;;
        --extra-args) EXTRA_ARGS="$2"; shift 2 ;;
        --yes|-y) YES=1; shift ;;
        *) echo "unknown arg $1"; exit 1 ;;
    esac
done
[[ -n "${CKPT}" ]] || { echo "--ckpt required"; exit 1; }
[[ -f "${CKPT}/mp_rank_00_model_states.pt" ]] || { echo "ckpt dir must contain mp_rank_00_model_states.pt: ${CKPT}"; exit 1; }

# pairs
PAIRS=()
for s in ${SUITES}; do for i in 0 1 2 3 4 5 6 7 8 9; do PAIRS+=("${s}:${i}"); done; done
if [[ "${SUBCMD}" == "new" ]]; then
    RUN_DIR="${OUTPUT_ROOT}/eval_pool_libero_$(date +%Y%m%d_%H%M%S)_${TAG}"
    mkdir -p "${RUN_DIR}/run"
    python3 - "${RUN_DIR}/pool_meta.json" "${CKPT}" "${TEST_NUM}" "${SUITES}" "${REPLAN}" "${VIDEO_ARG}" "${EXTRA_ARGS}" "${TAG}" <<'PY'
import json, sys, datetime
p, ckpt, tn, suites, replan, video_arg, extra, tag = sys.argv[1:9]
json.dump({"ckpt": ckpt, "test_num": int(tn), "suites": suites, "replan": int(replan), "video_arg": video_arg,
           "extra_args": extra, "tag": tag, "created": datetime.datetime.now().isoformat()}, open(p, "w"), indent=2)
PY
else
    # drop pairs already done
    DONE=$(python3 - "${RUN_DIR}/run/results.jsonl" <<'PY'
import json, sys, os
p = sys.argv[1]; done = set()
if os.path.exists(p):
    for line in open(p):
        line = line.strip()
        if not line: continue
        try: e = json.loads(line)
        except Exception: continue
        if e.get("error") or int(e.get("test_num", 0)) <= 0: continue
        done.add(f"{e['task_config']}:{e['task_idx']}")
print(" ".join(sorted(done)))
PY
)
    KEEP=()
    for p in "${PAIRS[@]}"; do
        full="${p}"; case "${p%%:*}" in spatial) full="libero_spatial:${p##*:}";; object) full="libero_object:${p##*:}";; goal) full="libero_goal:${p##*:}";; 10) full="libero_10:${p##*:}";; esac
        if [[ " ${DONE} " == *" ${full} "* ]]; then continue; fi
        KEEP+=("${p}")
    done
    PAIRS=("${KEEP[@]}")
fi
echo "RUN_DIR=${RUN_DIR}"
echo "PARENT=${RUN_DIR}"
echo "ckpt=${CKPT}  test_num=${TEST_NUM}  suites=[${SUITES}]  replan=${REPLAN}  gpus=[${GPUS_STR}]  pairs=${#PAIRS[@]}  extra=[${EXTRA_ARGS}] ${VIDEO_ARG}"
if [[ ${#PAIRS[@]} -eq 0 ]]; then echo "nothing to do"; exit 0; fi
if [[ ${YES} -ne 1 ]]; then read -r -p "launch? [y/N] " a; [[ "${a}" == "y" ]] || exit 0; fi

# deal pairs round-robin over GPUs
NG=${#GPU_LIST[@]}
declare -a ASSIGN
for k in "${!PAIRS[@]}"; do g=$(( k % NG )); ASSIGN[$g]="${ASSIGN[$g]:-}${ASSIGN[$g]:+,}${PAIRS[$k]}"; done

PIDS=()
trap 'echo "killing workers"; kill "${PIDS[@]}" 2>/dev/null || true; wait; exit 130' INT TERM
for g in "${!GPU_LIST[@]}"; do
    gpu="${GPU_LIST[$g]}"; pairs="${ASSIGN[$g]:-}"
    [[ -n "${pairs}" ]] || continue
    # slot index in the name: two workers placed on the SAME gpu in the same second
    # would otherwise share one log and interleave into nonsense.
    log="${RUN_DIR}/_worker_gpu${gpu}_w${g}_$(date +%H%M%S).log"
    echo "  gpu ${gpu}: ${pairs}  -> ${log}"
    (
        export PATH="${MOTUS_LIBERO_ENV}/bin:${PATH}"
        unset __EGL_VENDOR_LIBRARY_DIRS HF_HOME
        export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="${gpu}" CUDA_VISIBLE_DEVICES="${gpu}"
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
        cd "${MOTUS_ROOT}"
        # shellcheck disable=SC2086
        exec python inference/libero/inference_libero_eval.py \
            --args.ckpt_path "${CKPT}" --args.config_path "${CONFIG}" --args.wan_path "${WAN_PATH}" --args.vlm_path "${VLM_PATH}" \
            --args.task_pairs "${pairs}" --args.test_num "${TEST_NUM}" --args.replan_steps "${REPLAN}" \
            --args.output_root "${RUN_DIR}" --args.resume_dir "${RUN_DIR}/run" ${VIDEO_ARG} ${EXTRA_ARGS}
    ) > "${log}" 2>&1 &
    PIDS+=($!)
done
wait
echo "all workers finished; aggregating"
"${MOTUS_LIBERO_ENV}/bin/python" "${MOTUS_ROOT}/inference/libero/aggregate_eval_results.py" "${RUN_DIR}/run/results.jsonl" "${RUN_DIR}/run/summary.json" || true
n=$(grep -c '"success_rate"' "${RUN_DIR}/run/results.jsonl" 2>/dev/null || echo 0)
echo "done pairs: ${n}; errors: $( [[ -f ${RUN_DIR}/run/errors.jsonl ]] && wc -l < "${RUN_DIR}/run/errors.jsonl" || echo 0 )"
echo "PARENT=${RUN_DIR}"
