#!/usr/bin/env bash
###############################################################################
# eval_pool.sh -- per-task pool scheduler for the RoboTwin 2.0 evaluation of InternVLA-A1.
#
# Unit of work: a batch of K (task_config, task_idx) pairs. Each worker loads the policy once
# (evaluation/RoboTwin/inference_full_eval.py), runs its K pairs and exits; the pool refills the freed GPU slot with
# the next batch. All workers append to one shared run/results.jsonl; `resume` skips the pairs already in it.
#
# Subcommands:
#   new     start a fresh run (creates <output-root>/eval_pool_<ts>_<tag>/)
#   resume  resume an existing run dir (skips the pairs already done)
#
# Env vars:
#   GPUS     space-separated GPU ids                   (default: "0")
#   PER_GPU  concurrent workers per GPU                (default: 1; one fp32 A1-3B worker needs about 15 GB)
#   CONFIGS  clean | rand | both                       (new only, default: both = demo_clean + demo_randomized)
#   PY       python of the RoboTwin evaluation environment (default: python)
#
# Flags for 'new':
#   --ckpt PATH              checkpoint dir (.../checkpoints/<step>/pretrained_model) or HF repo id      (required)
#   --fusion MODE            auto (default) | dense | early | random. The checkpoint carries its pattern: auto evaluates
#                            the fusion / fusion_layers / random_seed recorded in its config.json (dense for a checkpoint
#                            written before the record existed). An explicit MODE is optional and is checked against
#                            the record: a different one is refused, since a masked checkpoint evaluated under another
#                            pattern silently gives a meaningless number.
#   --fusion-layers N        early (explicit only): layers >= N without cross-expert attention   (default: 14)
#   --random-seed S          random (explicit only): seed of the mask                            (default: 42)
#   --test-num INT           episodes per (task_config, task_idx)                    (default: 100)
#   --task-indices "0 1 .."  subset of the 50 task indices                           (default: all)
#   --tasks-per-worker K     pairs per worker process                                (default: 4)
#   --tag STR                suffix of the run dir name
#   --output-root PATH       default evaluation/RoboTwin/output
#   --yes, -y                skip the confirmation prompt
#
# Examples:
#   GPUS="0 1 2 3 4 5 6 7" PER_GPU=2 CONFIGS=both bash evaluation/RoboTwin/eval_pool.sh new \
#        --ckpt outputs/qwena1/<run>/checkpoints/200000/pretrained_model --test-num 100 --tag early14_200k --yes
#        (no --fusion: the pattern comes from the checkpoint's config.json; a checkpoint written before the record
#        existed takes --fusion early --fusion-layers 14 as before)
#   GPUS="0 1 2 3" bash evaluation/RoboTwin/eval_pool.sh resume evaluation/RoboTwin/output/eval_pool_<ts>_<tag>
#
# Workers run inside third_party/RoboTwin (the RoboTwin 2.0 checkout, see evaluation/RoboTwin/README.md).
###############################################################################

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEFAULT_OUTPUT_ROOT="${PROJ_ROOT}/evaluation/RoboTwin/output"
PY="${PY:-python}"

ALL_INDICES=()
for i in $(seq 0 49); do ALL_INDICES+=("$i"); done

# ---------------------------------------------------------------------------
# GPU/slot mapping (from env)
# ---------------------------------------------------------------------------
GPUS_STR="${GPUS:-0}"
PER_GPU="${PER_GPU:-1}"
read -r -a GPU_LIST <<< "${GPUS_STR}"
if [[ ${#GPU_LIST[@]} -eq 0 ]]; then
    echo "ERROR: GPUS env var is empty"; exit 1
fi
if ! [[ "${PER_GPU}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: PER_GPU must be a positive integer, got '${PER_GPU}'"; exit 1
fi
NUM_GPUS=${#GPU_LIST[@]}
POOL_SIZE=$(( NUM_GPUS * PER_GPU ))
SLOT_GPUS=()
for ((s=0; s<POOL_SIZE; s++)); do
    SLOT_GPUS+=("${GPU_LIST[$(( s % NUM_GPUS ))]}")
done
FREE_SLOTS=()
for ((s=0; s<POOL_SIZE; s++)); do
    FREE_SLOTS+=("${s}")
done

# ---------------------------------------------------------------------------
# Sub-command dispatch
# ---------------------------------------------------------------------------
SUBCMD="${1:-}"
if [[ -z "${SUBCMD}" ]]; then
    echo "ERROR: usage: bash eval_pool.sh new|resume [...]"; exit 1
fi
shift

CKPT=""
FUSION="auto"
FUSION_LAYERS="14"
RANDOM_SEED="42"
TEST_NUM="100"
TAG="untagged"
TASK_INDICES_STR=""
TASKS_PER_WORKER="4"
PARENT=""
ASSUME_YES=0

parse_new_flags() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --ckpt)          CKPT="$2"; [[ -d "$CKPT" ]] && CKPT="$(cd "$CKPT" && pwd)"; shift 2 ;;   # workers chdir: keep it absolute
            --fusion)
                FUSION="$2"
                case "$FUSION" in
                    auto|dense|early|random) ;;
                    *) echo "ERROR: --fusion must be auto|dense|early|random, got '$FUSION'"; exit 1 ;;
                esac
                shift 2 ;;
            --fusion-layers) FUSION_LAYERS="$2"; shift 2 ;;
            --random-seed)   RANDOM_SEED="$2"; shift 2 ;;
            --test-num)      TEST_NUM="$2"; shift 2 ;;
            --tag)           TAG="$2"; shift 2 ;;
            --task-indices)  TASK_INDICES_STR="$2"; shift 2 ;;
            --tasks-per-worker) TASKS_PER_WORKER="$2"; shift 2 ;;
            --output-root)   DEFAULT_OUTPUT_ROOT="$2"; shift 2 ;;
            --yes|-y)        ASSUME_YES=1; shift ;;
            *) echo "ERROR: unknown flag '$1' for 'new'"; exit 1 ;;
        esac
    done
}

parse_resume_args() {
    PARENT="${1:-}"
    if [[ -z "${PARENT}" || ! -d "${PARENT}" ]]; then
        echo "ERROR: usage: bash eval_pool.sh resume <parent_dir>"; exit 1
    fi
    PARENT="$(cd "${PARENT}" && pwd)"
    if [[ ! -f "${PARENT}/run_meta.json" || ! -d "${PARENT}/run" ]]; then
        echo "ERROR: ${PARENT} is not a pool run dir (run_meta.json / run/ missing)"; exit 1
    fi
    mkdir -p "${PARENT}/workers"
    shift
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --tasks-per-worker) TASKS_PER_WORKER="$2"; shift 2 ;;
            --yes|-y)     ASSUME_YES=1; shift ;;
            *) echo "ERROR: unknown flag '$1' for 'resume'"; exit 1 ;;
        esac
    done
}

resolve_configs() {
    local val="${1:-both}"
    case "${val,,}" in
        clean)            CONFIG_LIST=("demo_clean") ;;
        rand|randomized)  CONFIG_LIST=("demo_randomized") ;;
        both|"")          CONFIG_LIST=("demo_clean" "demo_randomized") ;;
        *) echo "ERROR: CONFIGS must be clean|rand|both, got '${val}'"; exit 1 ;;
    esac
}


check_fusion_record() {
    # The checkpoint carries its pattern (fusion / fusion_layers / random_seed in config.json). For a LOCAL checkpoint dir,
    # print the record and refuse an explicit --fusion that differs, before any run dir exists; a Hub repo id is resolved
    # by the workers (inference_*_eval.py does the same check after the download). No record (a checkpoint written before
    # the fields existed): the flags are taken as given, dense by default, exactly as before.
    [[ -f "${CKPT}/config.json" ]] || return 0
    python3 - "${CKPT}/config.json" "${FUSION}" "${FUSION_LAYERS}" "${RANDOM_SEED}" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1])); mode, layers, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
if "fusion" not in cfg:
    sys.exit(0)
rec = (cfg["fusion"], int(cfg.get("fusion_layers", 14)), int(cfg.get("random_seed", 42)))
print(f"[fusion] config.json records fusion={rec[0]} fusion_layers={rec[1]} random_seed={rec[2]}")
if mode == "auto":
    sys.exit(0)
same = mode == rec[0] and (mode != "early" or layers == rec[1]) and (mode != "random" or seed == rec[2])   # = fusion_mask.same_pattern
if not same:
    sys.exit(f"ERROR: --fusion {mode} (fusion_layers {layers}, random_seed {seed}) differs from the record above: "
             f"drop --fusion (the default auto evaluates the recorded pattern) or pass the recorded one")
PY
}

if [[ "${SUBCMD}" == "new" ]]; then
    parse_new_flags "$@"
    if [[ -z "${CKPT}" ]]; then
        echo "ERROR: --ckpt is required for 'new'"; exit 1
    fi
    check_fusion_record
    if [[ -z "${TASK_INDICES_STR}" ]]; then
        TASK_INDICES_STR="${ALL_INDICES[*]}"
    fi
    resolve_configs "${CONFIGS:-both}"

    TS="$(date +%Y%m%d_%H%M%S)"
    PARENT="${DEFAULT_OUTPUT_ROOT}/eval_pool_${TS}_${TAG}"
    mkdir -p "${PARENT}/run" "${PARENT}/workers"
    : > "${PARENT}/run/results.jsonl"
    : > "${PARENT}/pids.txt"

    python3 - "$PARENT" "$CKPT" "$FUSION" "$FUSION_LAYERS" "$RANDOM_SEED" "$TEST_NUM" \
        "${CONFIG_LIST[*]}" "${TASK_INDICES_STR}" "${TAG}" <<'PY'
import json, sys
import os
parent, ckpt, fusion, layers, seed, tn, cfgs, idxs, tag = sys.argv[1:10]
cfg_path = os.path.join(ckpt, "config.json")
record = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}   # a Hub repo id: nothing local, the workers resolve it
structural = int(record.get("backbone_num_layers", 0) or 0)
meta = {
    "meta_version": 4,
    "tag": tag,
    "ckpt_path": ckpt,
    "fusion": fusion,                 # as given: "auto" = the pattern recorded in the checkpoint's config.json
    "fusion_layers": int(layers),     # meaningful only with an explicit fusion
    "random_seed": int(seed),
    # the record of a LOCAL checkpoint (None: no record, or a Hub repo id); the workers' run_meta_resume_*.json carry the
    # resolved pattern and fusion_source
    "checkpoint_fusion": ({k: record.get(k) for k in ("fusion", "fusion_layers", "random_seed")} if "fusion" in record else None),
    "test_num": int(tn),
    "task_configs": cfgs.split(),
    "task_indices": [int(i) for i in idxs.split()],
    "structural_backbone_layers": structural or None,   # deployment checkpoint: early-layer fusion built in, no mask
}
if structural:
    print(f"[deploy] checkpoint keeps {structural} Und/Gen layers: early-layer fusion with N = {structural} is built in, no mask is installed")
with open(f"{parent}/run_meta.json", "w") as f:
    json.dump(meta, f, indent=2)
PY

elif [[ "${SUBCMD}" == "resume" ]]; then
    parse_resume_args "$@"
    eval "$(python3 - "$PARENT" <<'PY'
import json, sys, shlex
m = json.load(open(f"{sys.argv[1]}/run_meta.json"))
print(f"CKPT={shlex.quote(m['ckpt_path'])}")
print(f"FUSION={shlex.quote(str(m.get('fusion', 'dense')))}")
print(f"FUSION_LAYERS={shlex.quote(str(m.get('fusion_layers', 14)))}")
print(f"RANDOM_SEED={shlex.quote(str(m.get('random_seed', 42)))}")
print(f"TEST_NUM={shlex.quote(str(m['test_num']))}")
print(f"TAG={shlex.quote(m.get('tag','untagged'))}")
print(f"TASK_INDICES_STR={shlex.quote(' '.join(str(i) for i in m['task_indices']))}")
print(f"_CFGS={shlex.quote(' '.join(m['task_configs']))}")
PY
)"
    read -r -a CONFIG_LIST <<< "${_CFGS}"

    if [[ -f "${PARENT}/pids.txt" ]]; then
        ALIVE=0
        while read -r OLDPID; do
            [ -z "${OLDPID}" ] && continue
            if kill -0 "${OLDPID}" 2>/dev/null; then
                echo "  STILL ALIVE: pid=${OLDPID}"
                ALIVE=$((ALIVE+1))
            fi
        done < "${PARENT}/pids.txt"
        if [[ ${ALIVE} -gt 0 ]]; then
            echo "ERROR: ${ALIVE} old worker(s) still alive in ${PARENT}/pids.txt"
            exit 1
        fi
    fi
    : > "${PARENT}/pids.txt"
else
    echo "ERROR: unknown sub-command '${SUBCMD}' (use 'new' or 'resume')"
    exit 1
fi

if ! [[ "${TASKS_PER_WORKER}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --tasks-per-worker must be a positive integer, got '${TASKS_PER_WORKER}'"
    exit 1
fi

# ---------------------------------------------------------------------------
# Build the pair queue, subtract the pairs already in the shared results.jsonl
# ---------------------------------------------------------------------------
read -r -a TASK_INDICES <<< "${TASK_INDICES_STR}"
ALL_PAIRS=()
for cfg in "${CONFIG_LIST[@]}"; do
    for idx in "${TASK_INDICES[@]}"; do
        ALL_PAIRS+=("${cfg}:${idx}")
    done
done

DONE_FILE="${PARENT}/run/results.jsonl"
DONE_PAIRS_TMP="$(mktemp)"
trap 'rm -f "${DONE_PAIRS_TMP}"' EXIT
if [[ -s "${DONE_FILE}" ]]; then
    python3 - "${DONE_FILE}" > "${DONE_PAIRS_TMP}" <<'PY'
import json, sys
for ln in open(sys.argv[1]):
    ln = ln.strip()
    if not ln: continue
    try:
        d = json.loads(ln)
    except Exception:
        continue
    if d.get("error") or int(d.get("test_num", 0)) <= 0:
        continue   # crashed pairs are retried
    if "task_config" in d and "task_idx" in d:
        print(f"{d['task_config']}:{d['task_idx']}")
PY
fi

declare -A DONE_SET=()
while read -r p; do
    [[ -n "$p" ]] && DONE_SET["$p"]=1
done < "${DONE_PAIRS_TMP}"

PENDING=()
for p in "${ALL_PAIRS[@]}"; do
    [[ -n "${DONE_SET[$p]:-}" ]] && continue
    PENDING+=("$p")
done

BATCHES=()
i=0
N=${#PENDING[@]}
while (( i < N )); do
    end=$(( i + TASKS_PER_WORKER ))
    (( end > N )) && end=$N
    chunk=""
    for ((j=i; j<end; j++)); do
        if [[ -z "$chunk" ]]; then chunk="${PENDING[$j]}"; else chunk="${chunk},${PENDING[$j]}"; fi
    done
    BATCHES+=("$chunk")
    i=$end
done

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------
echo "================================================================================"
echo "  eval_pool (${SUBCMD})"
echo "================================================================================"
echo "PARENT       = ${PARENT}"
echo "TAG          = ${TAG}"
echo "CKPT         = ${CKPT}"
case "${FUSION}" in
    auto)   echo "FUSION       = auto (the pattern recorded in the checkpoint's config.json; dense for a checkpoint without the record)" ;;
    dense)  echo "FUSION       = dense (native attention)" ;;
    early)  echo "FUSION       = early (layers >= ${FUSION_LAYERS} without cross-expert attention)" ;;
    random) echo "FUSION       = random (seed ${RANDOM_SEED})" ;;
esac
echo "TEST_NUM     = ${TEST_NUM}"
echo "CONFIGS      = ${CONFIG_LIST[*]}"
echo "TASK_INDICES = ${TASK_INDICES_STR}"
echo "GPUS         = ${GPU_LIST[*]}"
echo "PER_GPU      = ${PER_GPU}"
echo "POOL_SIZE    = ${POOL_SIZE}  (slot->gpu: ${SLOT_GPUS[*]})"
echo "TASKS/WORKER = ${TASKS_PER_WORKER}"
echo "total pairs  = ${#ALL_PAIRS[@]}  (done=${#DONE_SET[@]}, pending=${#PENDING[@]})"
echo "num batches  = ${#BATCHES[@]}"
echo
echo "First 5 batches:"
for ((b=0; b<5 && b<${#BATCHES[@]}; b++)); do
    printf "  %2d. %s\n" "$b" "${BATCHES[$b]}"
done
echo "================================================================================"
echo

if [[ ${#BATCHES[@]} -eq 0 ]]; then
    echo "Queue empty -- nothing to do."
    exit 0
fi

if [[ ${ASSUME_YES} -eq 0 ]]; then
    if [[ -t 0 ]]; then
        read -r -p "Proceed and launch pool? [y/N] " REPLY
        case "${REPLY}" in y|Y|yes|YES) ;; *) echo "Aborted."; exit 1 ;; esac
    else
        echo "Non-interactive shell: pass --yes to skip the prompt."
        exit 1
    fi
fi

# ---------------------------------------------------------------------------
# Worker launcher (each worker in its own session / process group, so the trap can kill it alone)
# ---------------------------------------------------------------------------
declare -A PID_BATCH PID_SLOT PID_GPU
ACTIVE_PIDS=()
LAST_PID=""

launch_worker() {
    local PAIRS="$1"
    local GPU="$2"
    local SAFE_TAG
    SAFE_TAG="$(echo "${PAIRS}" | tr ',:' '__')"
    local WORKER_DIR="${PARENT}/workers/${SAFE_TAG}"
    mkdir -p "${WORKER_DIR}"

    setsid bash -c "
        cd $(printf '%q' "${PROJ_ROOT}/third_party/RoboTwin") || exit 1
        export CUDA_VISIBLE_DEVICES=$(printf '%q' "${GPU}")
        exec $(printf '%q' "${PY}") ../../evaluation/RoboTwin/inference_full_eval.py \
            --args.ckpt_path $(printf '%q' "${CKPT}") \
            --args.fusion $(printf '%q' "${FUSION}") \
            --args.fusion_layers $(printf '%q' "${FUSION_LAYERS}") \
            --args.random_seed $(printf '%q' "${RANDOM_SEED}") \
            --args.task_pairs $(printf '%q' "${PAIRS}") \
            --args.test_num $(printf '%q' "${TEST_NUM}") \
            --args.output_root $(printf '%q' "${PARENT}") \
            --args.resume_dir $(printf '%q' "${PARENT}/run")
    " >> "${WORKER_DIR}/worker.log" 2>&1 &
    LAST_PID=$!
    echo "${LAST_PID}" >> "${PARENT}/pids.txt"
}

launch_and_track() {
    local PAIRS="$1"
    if [[ ${#FREE_SLOTS[@]} -eq 0 ]]; then
        echo "[pool] ERROR: no free slot for batch '${PAIRS}'" >&2
        return 1
    fi
    local SLOT="${FREE_SLOTS[0]}"
    FREE_SLOTS=("${FREE_SLOTS[@]:1}")
    local GPU="${SLOT_GPUS[$SLOT]}"
    launch_worker "${PAIRS}" "${GPU}"
    PID_BATCH[${LAST_PID}]="${PAIRS}"
    PID_SLOT[${LAST_PID}]="${SLOT}"
    PID_GPU[${LAST_PID}]="${GPU}"
    ACTIVE_PIDS+=("${LAST_PID}")
    echo "[pool] launched batch '${PAIRS}'  pid=${LAST_PID}  gpu=${GPU}  slot=${SLOT}  active=${#ACTIVE_PIDS[@]}/${POOL_SIZE}"
}

POPPED_BATCH=""
pop_next() {
    POPPED_BATCH=""
    if [[ ${#BATCHES[@]} -eq 0 ]]; then return 1; fi
    POPPED_BATCH="${BATCHES[0]}"
    BATCHES=("${BATCHES[@]:1}")
    return 0
}

trap 'echo ""; echo "interrupted, killing pool..."; \
      for p in ${ACTIVE_PIDS[@]+"${ACTIVE_PIDS[@]}"}; do kill -TERM -- "-$p" 2>/dev/null || true; done; \
      sleep 3; \
      for p in ${ACTIVE_PIDS[@]+"${ACTIVE_PIDS[@]}"}; do kill -KILL -- "-$p" 2>/dev/null || true; done; \
      exit 130' INT TERM

while [[ ${#ACTIVE_PIDS[@]} -lt ${POOL_SIZE} && ${#BATCHES[@]} -gt 0 ]]; do
    pop_next || break
    launch_and_track "${POPPED_BATCH}"
    sleep 2
done

while [[ ${#ACTIVE_PIDS[@]} -gt 0 ]]; do
    DONE_PID=""
    if wait -n -p DONE_PID "${ACTIVE_PIDS[@]}"; then EXIT_RC=0; else EXIT_RC=$?; fi
    if [[ -z "${DONE_PID}" ]]; then
        echo "[pool] wait returned no pid (rc=${EXIT_RC}); breaking"
        break
    fi
    DONE_BATCH="${PID_BATCH[$DONE_PID]:-?}"
    DONE_SLOT="${PID_SLOT[$DONE_PID]:-?}"
    DONE_GPU="${PID_GPU[$DONE_PID]:-?}"
    if [[ ${EXIT_RC} -eq 0 ]]; then
        echo "[pool] batch '${DONE_BATCH}' (pid=${DONE_PID}, gpu=${DONE_GPU}, slot=${DONE_SLOT}) OK"
    else
        echo "[pool] WARN: batch '${DONE_BATCH}' (pid=${DONE_PID}, gpu=${DONE_GPU}, slot=${DONE_SLOT}) exited rc=${EXIT_RC}"
    fi
    NEW_ACTIVE=()
    for p in ${ACTIVE_PIDS[@]+"${ACTIVE_PIDS[@]}"}; do
        [[ "$p" != "${DONE_PID}" ]] && NEW_ACTIVE+=("$p")
    done
    ACTIVE_PIDS=(${NEW_ACTIVE[@]+"${NEW_ACTIVE[@]}"})
    [[ "${DONE_SLOT}" != "?" ]] && FREE_SLOTS+=("${DONE_SLOT}")
    unset "PID_BATCH[$DONE_PID]" "PID_SLOT[$DONE_PID]" "PID_GPU[$DONE_PID]"
    if [[ ${#BATCHES[@]} -gt 0 ]]; then
        pop_next
        launch_and_track "${POPPED_BATCH}"
        sleep 2
    fi
done

trap - INT TERM

echo
echo "[pool] all batches complete, queue drained"
"${PY}" "${PROJ_ROOT}/evaluation/RoboTwin/aggregate_eval_results.py" "${PARENT}/run/results.jsonl" "${PARENT}/run/summary.json" || true
echo "PARENT=${PARENT}"
echo "Results: ${PARENT}/run/results.jsonl   Summary: ${PARENT}/run/summary.json"
if [[ -s "${PARENT}/run/errors.jsonl" ]]; then
    echo "WARNING: crashed pairs recorded in ${PARENT}/run/errors.jsonl (run 'resume' to retry)"
fi
