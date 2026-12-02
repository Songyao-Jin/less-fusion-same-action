#!/bin/bash
# eval_pool_v2.sh — Motus pool-mode RoboTwin eval scheduler.
#
# Reads paths_config.yml for ALL configuration (no CLI args). Supports:
#   - task_config_mode: "clean" | "rand" | "both"
#   - resume from a prior run dir
#   - multi-GPU pool with N (config, task) pairs per worker (one MotusPolicy
#     load shared across pairs in a worker → avoids 30GB reload per task)
#   - expert-connectivity mask at eval (fusion / fusion_layers / random_seed in paths_config.yml)
#
# Usage:
#   bash eval_pool_v2.sh                          # uses paths_config.yml
#   bash eval_pool_v2.sh paths_config.<machine>.yml    # per-machine config
#   PATHS_CONFIG=paths_config.<machine>.yml bash eval_pool_v2.sh
#
# Config file resolution (first match wins):
#   1. $1 (first positional arg)
#   2. $PATHS_CONFIG env var
#   3. paths_config.yml (default — unchanged behaviour)
# A bare filename / relative path is resolved relative to this script's
# directory; an absolute path is used as-is. This lets each machine keep its
# own paths_config.<host>.yml in git without clobbering the others.
#
# Output:
#   <output_root>/eval_pool_v2_motus_<timestamp>_<tag>/
#     run/
#       paths_config_snapshot.yml
#       results.jsonl            (one line per completed task)
#       summary.json             (after aggregate_results.py)
#       demo_clean/<task>.log    (per-task stdout/stderr)
#       demo_randomized/<task>.log

# NOTE: do NOT use `set -u` — conda's activate.d scripts (e.g.
# activate-binutils_linux-64.sh) reference undefined env vars and would crash.
set -o pipefail

# ============================================================================
# Locate the paths config (default paths_config.yml, next to this script;
# overridable via $1 or $PATHS_CONFIG so each machine can keep its own copy).
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLICY_DIR="$SCRIPT_DIR"

# Resolve which config to load: $1 > $PATHS_CONFIG > paths_config.yml
CONFIG_ARG="${1:-${PATHS_CONFIG:-paths_config.yml}}"
case "$CONFIG_ARG" in
    /*) CONFIG_FILE="$CONFIG_ARG" ;;                       # absolute path: as-is
    *)  CONFIG_FILE="${POLICY_DIR}/${CONFIG_ARG}" ;;        # relative: next to script
esac

if [ ! -f "$CONFIG_FILE" ]; then
    if [ -n "$1" ]; then              src="positional arg '$1'"
    elif [ -n "$PATHS_CONFIG" ]; then src="\$PATHS_CONFIG='$PATHS_CONFIG'"
    else                              src="default 'paths_config.yml'"
    fi
    echo "Error: config file not found: $CONFIG_FILE (from $src)"
    exit 1
fi

echo "[eval_pool_v2] Loading configuration from: $CONFIG_FILE"

# Reusable YAML scalar getter (same idiom as auto_eval.sh).
# Reads from the file in $1, strips comments, optional quotes, surrounding whitespace.
yaml_get_from() {
    grep "^$2:" "$1" | sed 's/#.*//' | sed 's/.*: *"\?\([^"]*\)"\?.*/\1/' | tr -d '"' | xargs
}
yaml_list_from() {
    grep "^$2:" "$1" | sed 's/#.*//' | sed 's/.*: *\[\(.*\)\]/\1/' | tr -d ' '
}

# We need RESUME_DIR_CFG up front to decide whether a snapshot exists for
# RUN-LEVEL parameter loading. Read it from the live yml (snapshot itself
# doesn't carry it).
RESUME_DIR_CFG=$(yaml_get_from "$CONFIG_FILE" resume_dir)

# RUN-level config source: snapshot if resuming, else live yml.
# MACHINE-level params (paths, gpu_ids, output_root) always come from live yml
# so we can resume a run on a different machine.
if [ -n "$RESUME_DIR_CFG" ]; then
    SNAPSHOT_FILE="${RESUME_DIR_CFG}/run/paths_config_snapshot.yml"
    [ -f "$SNAPSHOT_FILE" ] || { echo "Error: resume requested but snapshot not found: $SNAPSHOT_FILE"; exit 1; }
    RUN_CFG_FILE="$SNAPSHOT_FILE"
    echo "[eval_pool_v2] RESUME mode: run-level params from $SNAPSHOT_FILE"
    echo "[eval_pool_v2]              machine params (paths, gpu_ids, output_root) from live $CONFIG_FILE"
else
    RUN_CFG_FILE="$CONFIG_FILE"
fi

# MACHINE-level (always from live yml)
ROBOTWIN_ROOT=$(yaml_get_from "$CONFIG_FILE" robotwin_root)
CONDA_ENV=$(yaml_get_from "$CONFIG_FILE" conda_env)
CHECKPOINT_PATH=$(yaml_get_from "$CONFIG_FILE" checkpoint_path)
WAN_PATH=$(yaml_get_from "$CONFIG_FILE" wan_path)
VLM_PATH=$(yaml_get_from "$CONFIG_FILE" vlm_path)
OUTPUT_ROOT_CFG=$(yaml_get_from "$CONFIG_FILE" output_root)

# RUN-level (from snapshot if resuming, else live yml)
SEED=$(yaml_get_from "$RUN_CFG_FILE" seed)
TASKS_FILE=$(yaml_get_from "$RUN_CFG_FILE" tasks_file)
TASK_CONFIG_MODE=$(yaml_get_from "$RUN_CFG_FILE" task_config_mode)
TEST_NUM=$(yaml_get_from "$RUN_CFG_FILE" test_num)
TASKS_PER_WORKER=$(yaml_get_from "$RUN_CFG_FILE" tasks_per_worker)
TAG=$(yaml_get_from "$RUN_CFG_FILE" tag)

# Expert-connectivity mask at eval (see train/fusion_mask.py): fusion "auto" (default) reads the checkpoint's
# pytorch_model/fusion.json; an explicit mode is optional and must agree with it. Read from the run snapshot like the
# other run-level settings. Under "auto" the pattern follows the checkpoint, and checkpoint_path is a machine-level
# setting read from the live yml: keep it pointing at the same checkpoint when resuming a run.
FUSION=$(yaml_get_from "$RUN_CFG_FILE" fusion)
FUSION_LAYERS=$(yaml_get_from "$RUN_CFG_FILE" fusion_layers)
RANDOM_SEED=$(yaml_get_from "$RUN_CFG_FILE" random_seed)

# Optional: force T5 encoder to a specific device (cpu) to save ~11GB of GPU
# memory on shared cards. Read into MOTUS_T5_DEVICE env var that
# deploy_policy.py picks up. Empty string -> falls through to default (GPU).
T5_DEVICE=$(yaml_get_from "$CONFIG_FILE" t5_device)

# Parse gpu_ids — special-case because it's a YAML list, not a scalar.
# Always from live yml (machine-level).
GPU_IDS_STR=$(yaml_list_from "$CONFIG_FILE" gpu_ids)
if [ -n "$GPU_IDS_STR" ] && [ "$GPU_IDS_STR" != "[]" ] && [ "$GPU_IDS_STR" != "" ]; then
    IFS=',' read -ra GPU_IDS <<< "$GPU_IDS_STR"
else
    GPU_IDS=()
fi

# Defaults
SEED=${SEED:-42}
TASKS_FILE=${TASKS_FILE:-tasks_all.txt}
TASK_CONFIG_MODE=${TASK_CONFIG_MODE:-rand}
TEST_NUM=${TEST_NUM:-100}
TASKS_PER_WORKER=${TASKS_PER_WORKER:-4}
TAG=${TAG:-}
FUSION=${FUSION:-auto}   # fusion_layers / random_seed stay empty unless the yml sets them (the runner then takes the record's values)
OUTPUT_ROOT=${OUTPUT_ROOT_CFG:-${POLICY_DIR}/output}
POLICY_NAME="Motus"

# ============================================================================
# Validation
# ============================================================================
for var_name in ROBOTWIN_ROOT CONDA_ENV CHECKPOINT_PATH WAN_PATH VLM_PATH; do
    if [ -z "${!var_name}" ]; then
        echo "Error: $var_name is empty in paths_config.yml"; exit 1
    fi
done
[ -d "$ROBOTWIN_ROOT" ]    || { echo "Error: ROBOTWIN_ROOT not found: $ROBOTWIN_ROOT"; exit 1; }
[ -d "$CHECKPOINT_PATH" ]  || { echo "Error: CHECKPOINT_PATH not found: $CHECKPOINT_PATH"; exit 1; }
[ -d "$WAN_PATH" ]         || { echo "Error: WAN_PATH not found: $WAN_PATH"; exit 1; }
[ -d "$VLM_PATH" ]         || { echo "Error: VLM_PATH not found: $VLM_PATH"; exit 1; }

case "$TASK_CONFIG_MODE" in
    clean|rand|both) ;;
    *) echo "Error: task_config_mode must be 'clean', 'rand', or 'both' (got $TASK_CONFIG_MODE)"; exit 1 ;;
esac

# ============================================================================
# Activate conda env
# ============================================================================
if ! command -v conda &> /dev/null; then
    echo "Error: conda not found in PATH"; exit 1
fi
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV" || { echo "Error: failed to activate $CONDA_ENV"; exit 1; }

cd "$ROBOTWIN_ROOT" || exit 1
export PYTHONPATH="${ROBOTWIN_ROOT}:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8

# ============================================================================
# Auto-detect GPUs if not specified
# ============================================================================
if [ ${#GPU_IDS[@]} -eq 0 ]; then
    if command -v nvidia-smi &> /dev/null; then
        mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
        echo "[eval_pool_v2] Auto-detected ${#GPU_IDS[@]} GPUs: ${GPU_IDS[*]}"
    else
        GPU_IDS=(0)
    fi
fi

# ============================================================================
# Resolve output dir (resume vs new)
# ============================================================================
if [ -n "$RESUME_DIR_CFG" ]; then
    OUT_DIR="$RESUME_DIR_CFG"
    [ -d "$OUT_DIR" ] || { echo "Error: resume_dir not found: $OUT_DIR"; exit 1; }
    [ -d "$OUT_DIR/run" ] || { echo "Error: $OUT_DIR/run not found (not a valid resume dir)"; exit 1; }
    echo "[eval_pool_v2] RESUMING from $OUT_DIR"
    # Auto-orphan worker batch logs from the prior run. New batches launched
    # below would otherwise overwrite them via the `> $batch_log` truncate
    # redirect. We rename rather than delete so the previous run's scheduling
    # trace stays available for debugging.
    ORPHAN_TS=$(date +%Y%m%d_%H%M%S)
    shopt -s nullglob
    for old_log in "$OUT_DIR/run/"_worker_batch*_gpu*.log; do
        # skip already-orphaned ones from earlier resumes
        case "$old_log" in *_orphan_*) continue ;; esac
        mv "$old_log" "${old_log%.log}_orphan_${ORPHAN_TS}.log"
        echo "[eval_pool_v2]   orphaned $(basename "$old_log") -> $(basename "${old_log%.log}_orphan_${ORPHAN_TS}.log")"
    done
    shopt -u nullglob
else
    TS=$(date +%Y%m%d_%H%M%S)
    TAG_SUFFIX=""
    [ -n "$TAG" ] && TAG_SUFFIX="_${TAG}"
    OUT_DIR="${OUTPUT_ROOT}/eval_pool_v2_motus_${TS}${TAG_SUFFIX}"
    mkdir -p "$OUT_DIR/run"
    echo "[eval_pool_v2] NEW run dir: $OUT_DIR"
    # Snapshot config (RUN-level params will be re-read from this on resume)
    cp "$CONFIG_FILE" "$OUT_DIR/run/paths_config_snapshot.yml"
fi
RUN_DIR="$OUT_DIR/run"
RESULTS_JSONL="$RUN_DIR/results.jsonl"
touch "$RESULTS_JSONL"

# ============================================================================
# Load tasks
# ============================================================================
TASKS_PATH="${POLICY_DIR}/${TASKS_FILE}"
[ -f "$TASKS_PATH" ] || { echo "Error: tasks file not found: $TASKS_PATH"; exit 1; }
mapfile -t TASKS < "$TASKS_PATH"
# strip blank lines
TASKS=( $(for t in "${TASKS[@]}"; do [ -n "$t" ] && echo "$t"; done) )
[ ${#TASKS[@]} -gt 0 ] || { echo "Error: no tasks found in $TASKS_PATH"; exit 1; }

# Build configs list from task_config_mode
CONFIGS=()
case "$TASK_CONFIG_MODE" in
    clean) CONFIGS=("demo_clean") ;;
    rand)  CONFIGS=("demo_randomized") ;;
    both)  CONFIGS=("demo_clean" "demo_randomized") ;;
esac

# ============================================================================
# Build pending pair queue (skip already-done in results.jsonl)
# ============================================================================
declare -A DONE_SET
if [ -s "$RESULTS_JSONL" ]; then
    # Extract (task_config, task_name) of successful entries (no 'error' field).
    # Single python call (faster + no per-line subprocess); separator is '|'
    # so bash key construction below matches exactly.
    while IFS= read -r key; do
        [ -n "$key" ] && DONE_SET["$key"]=1
    done < <(python - "$RESULTS_JSONL" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if "error" in rec:
            continue
        cfg = rec.get("task_config", "")
        name = rec.get("task_name", "")
        if cfg and name:
            print(f"{cfg}|{name}")
PY
)
fi

PENDING_PAIRS=()
for cfg in "${CONFIGS[@]}"; do
    for task in "${TASKS[@]}"; do
        key="${cfg}|${task}"
        if [ -z "${DONE_SET[$key]:-}" ]; then
            PENDING_PAIRS+=("${cfg}:${task}")
        fi
    done
done

TOTAL_PAIRS=$(( ${#CONFIGS[@]} * ${#TASKS[@]} ))
DONE_COUNT=$(( TOTAL_PAIRS - ${#PENDING_PAIRS[@]} ))

# ============================================================================
# Print configuration summary
# ============================================================================
echo ""
echo "================ eval_pool_v2 configuration ================"
echo "RoboTwin root      : $ROBOTWIN_ROOT"
echo "Policy dir         : $POLICY_DIR"
echo "Conda env          : $CONDA_ENV"
echo "Checkpoint         : $CHECKPOINT_PATH"
echo "WAN path           : $WAN_PATH"
echo "VLM path           : $VLM_PATH"
echo "Task config mode   : $TASK_CONFIG_MODE   ($(IFS=,; echo "${CONFIGS[*]}"))"
echo "Tasks file         : $TASKS_PATH   (${#TASKS[@]} tasks)"
echo "Test num per task  : $TEST_NUM"
echo "Tasks per worker   : $TASKS_PER_WORKER"
echo "GPUs               : ${GPU_IDS[*]}"
echo "Fusion             : $FUSION (fusion_layers=${FUSION_LAYERS:-from the checkpoint} random_seed=${RANDOM_SEED:-from the checkpoint})"
echo "Output dir         : $OUT_DIR"
echo "Pairs total        : $TOTAL_PAIRS"
echo "Pairs already done : $DONE_COUNT"
echo "Pairs pending      : ${#PENDING_PAIRS[@]}"
echo "============================================================"
echo ""

if [ ${#PENDING_PAIRS[@]} -eq 0 ]; then
    echo "[eval_pool_v2] All pairs already done."
    python "${POLICY_DIR}/aggregate_results.py" --run-dir "$RUN_DIR" 2>/dev/null || true
    exit 0
fi

# tasks_per_worker: "auto" -> ceil(pending / num_gpus), so each GPU runs exactly
# ONE worker that loads the model once and processes its full slice end-to-end.
# Avoids the failure mode where a worker dies after its batch and the launcher
# tries to spawn a fresh worker on a GPU whose free memory another process has since taken.
if [ "$TASKS_PER_WORKER" = "auto" ]; then
    N_PENDING=${#PENDING_PAIRS[@]}
    N_GPUS=${#GPU_IDS[@]}
    [ "$N_GPUS" -gt 0 ] || { echo "Error: tasks_per_worker=auto needs at least 1 GPU in gpu_ids"; exit 1; }
    TASKS_PER_WORKER=$(( (N_PENDING + N_GPUS - 1) / N_GPUS ))
    echo "[eval_pool_v2] tasks_per_worker=auto -> ceil($N_PENDING / $N_GPUS) = $TASKS_PER_WORKER pairs per worker (1 worker per GPU)"
fi

# ============================================================================
# Chunk pending pairs into batches of TASKS_PER_WORKER
# ============================================================================
BATCHES=()
i=0
while [ $i -lt ${#PENDING_PAIRS[@]} ]; do
    chunk=()
    j=0
    while [ $j -lt $TASKS_PER_WORKER ] && [ $((i + j)) -lt ${#PENDING_PAIRS[@]} ]; do
        chunk+=("${PENDING_PAIRS[$((i + j))]}")
        j=$((j + 1))
    done
    # Join chunk with commas
    batch_str=$(IFS=,; echo "${chunk[*]}")
    BATCHES+=("$batch_str")
    i=$((i + TASKS_PER_WORKER))
done
echo "[eval_pool_v2] Split into ${#BATCHES[@]} worker batches of up to $TASKS_PER_WORKER pairs each"

# ============================================================================
# GPU pool: maintain mapping gpu_id -> current_pid; wait -n for any to finish
# ============================================================================
declare -A GPU_PID
for gid in "${GPU_IDS[@]}"; do GPU_PID[$gid]=""; done

get_free_gpu() {
    while true; do
        for gid in "${GPU_IDS[@]}"; do
            pid="${GPU_PID[$gid]}"
            if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
                echo "$gid"; return 0
            fi
        done
        sleep 2
    done
}

# Expert-connectivity mask flags (inference_runner.py resolves the pattern against the checkpoint's fusion.json and
# installs the mask after loading the policy); the numeric flags are passed only when the yml sets them.
FUSION_FLAGS="--fusion $FUSION"
[[ -n "$FUSION_LAYERS" ]] && FUSION_FLAGS+=" --fusion_layers $FUSION_LAYERS"
[[ -n "$RANDOM_SEED" ]] && FUSION_FLAGS+=" --random_seed $RANDOM_SEED"

# ============================================================================
# Launch batches
# ============================================================================
echo ""
echo "[eval_pool_v2] launching batches across GPUs ${GPU_IDS[*]}"

PIDS=()
PID_TO_BATCH=()      # parallel to PIDS: human-friendly batch label
PID_TO_LOG=()        # parallel to PIDS: batch log path
for batch_idx in "${!BATCHES[@]}"; do
    batch="${BATCHES[$batch_idx]}"
    gid=$(get_free_gpu)
    batch_log="$RUN_DIR/_worker_batch${batch_idx}_gpu${gid}.log"

    echo "[eval_pool_v2] -> batch $((batch_idx+1))/${#BATCHES[@]} on GPU $gid: $batch"
    (
        export CUDA_VISIBLE_DEVICES="$gid"
        # Force line-buffered stdout/stderr so per-task logs (Success rate,
        # current seed, [skip] messages) flush immediately. Critical for
        # diagnosing SAPIEN hangs — without this, the last several prints
        # before a hang are stuck in Python stdout buffer and never written
        # to the task log, making it impossible to tell which seed froze.
        export PYTHONUNBUFFERED=1
        # expandable_segments=True lets PyTorch grow allocator segments instead of failing on fragmentation when
        # the GPU is shared with another process (Motus needs ~40 GB peak at load time). Inherit if already set.
        export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
        # T5 encoder device (cpu saves ~11 GB of GPU memory).
        if [ -n "$T5_DEVICE" ]; then
            export MOTUS_T5_DEVICE="$T5_DEVICE"
        fi
        python -u "${POLICY_DIR}/inference_runner.py" \
            --task-pairs "$batch" \
            --output-dir "$RUN_DIR" \
            --robotwin-root "$ROBOTWIN_ROOT" \
            --checkpoint "$CHECKPOINT_PATH" \
            --wan-path "$WAN_PATH" \
            --vlm-path "$VLM_PATH" \
            --test-num "$TEST_NUM" \
            --seed "$SEED" \
            --policy-name "$POLICY_NAME" \
            $FUSION_FLAGS \
            > "$batch_log" 2>&1
        echo "[batch $((batch_idx+1))] exit code $?" >> "$batch_log"
    ) &
    pid=$!
    GPU_PID[$gid]=$pid
    PIDS+=($pid)
    PID_TO_BATCH+=("batch$((batch_idx+1))/gpu${gid}")
    PID_TO_LOG+=("$batch_log")
    sleep 1
done

# Wait for all workers to finish, collecting per-PID exit codes.
echo "[eval_pool_v2] waiting for ${#PIDS[@]} worker processes ..."
N_OK=0
N_FAIL=0
FAIL_LABELS=()
for idx in "${!PIDS[@]}"; do
    pid="${PIDS[$idx]}"
    label="${PID_TO_BATCH[$idx]}"
    blog="${PID_TO_LOG[$idx]}"
    if wait "$pid"; then
        N_OK=$((N_OK + 1))
        echo "[eval_pool_v2]   [OK]   $label"
    else
        rc=$?
        N_FAIL=$((N_FAIL + 1))
        FAIL_LABELS+=("$label (rc=$rc, log: $blog)")
        echo "[eval_pool_v2]   [FAIL] $label exit=$rc  log=$blog"
    fi
done
echo "[eval_pool_v2] worker summary: $N_OK OK, $N_FAIL FAILED (of ${#PIDS[@]} total)"
if [ "$N_FAIL" -gt 0 ]; then
    echo "[eval_pool_v2] failed batches:"
    for fl in "${FAIL_LABELS[@]}"; do
        echo "    - $fl"
    done
    echo "[eval_pool_v2] Note: results.jsonl may still contain partial results from failed batches."
    echo "[eval_pool_v2] Re-run with resume_dir=\"$OUT_DIR\" to retry missing pairs."
fi

# ============================================================================
# Aggregate
# ============================================================================
echo ""
echo "[eval_pool_v2] all workers finished, aggregating results ..."
python "${POLICY_DIR}/aggregate_results.py" --run-dir "$RUN_DIR" || {
    echo "[eval_pool_v2] aggregate_results.py failed (non-fatal)"
}

echo ""
echo "[eval_pool_v2] DONE. Output at: $OUT_DIR"
