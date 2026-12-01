#!/bin/bash
# LingBot-VA x LIBERO evaluation pool (the paper's LIBERO numbers): one resident policy server per GPU
# (wan_va/wan_va_server.py, config libero_fusion_eval, checkpoint from LINGBOT_EVAL_CKPT) and a pool of LIBERO clients
# (evaluation/libero/client.py, one task each over websocket) that refills a GPU's slot as soon as its client exits.
# Each slot pins MuJoCo's EGL renderer to its own GPU (MUJOCO_EGL_DEVICE_ID; otherwise every renderer lands on GPU 0).
# Resumable: RESUME_DIR=<out dir> skips tasks that already hold test_num rollout videos.
#
# usage: LINGBOT_EVAL_CKPT=<checkpoint dir> LIBERO_ROOT=<LIBERO checkout> \
#        bash scripts/less_fusion/eval_pool_libero.sh [test_num=50] [benchmark=libero_10]
#        benchmark: libero_spatial | libero_object | libero_goal | libero_10 (= LIBERO-Long)
# env:   GPUS (default 0,1,2,3,4,5,6,7), PY (python of the environment running server and client; default python),
#        OUT_TAG (label of the output dir, default <benchmark>), TASK_LIST ("3 7": only these task indices, e.g. to
#        split a benchmark across hosts), START_PORT (29556), MASTER_PORT (29661), RESUME_DIR,
#        LINGBOT_STRUCTURAL_CUT=1 (deployment path of an early-layer fusion checkpoint: no KV pools for layers >= layer_cutoff)
# Two instances can share a host when they get disjoint GPUS, START_PORT/MASTER_PORT ranges and OUT_TAGs.
# The checkpoint dir needs transformer/ + vae/ + text_encoder/ + tokenizer/ (the last three can be symlinks to the released
# checkpoint). The fusion pattern is restored from transformer/config.json (layer_cutoff / pruning_mode / random_seed).
# Results: outputs/libero_<OUT_TAG>_<timestamp>/ with <benchmark>_<task>.json per task (succ_num / total_num / succ_rate),
# the rollout videos, and SUMMARY.txt (per-task and mean success rate).
set -o pipefail
: "${LINGBOT_EVAL_CKPT:?set LINGBOT_EVAL_CKPT=<checkpoint dir with transformer/ vae/ text_encoder/ tokenizer/>}"
: "${LIBERO_ROOT:?set LIBERO_ROOT=<LIBERO checkout (added to PYTHONPATH)>}"
export LINGBOT_EVAL_CKPT
for v in LINGBOT_DATASET LINGBOT_INIT LINGBOT_EVAL_CKPT LINGBOT_RESUME_FROM ROBOTWIN_ROOT LIBERO_ROOT; do   # absolute paths survive the cd below
    [ -n "${!v:-}" ] && [ -d "${!v}" ] && printf -v "$v" '%s' "$(cd "${!v}" && pwd)" && export "$v"
done
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO" || exit 1
PY=${PY:-python}
TEST_NUM=${1:-50}; BENCHMARK=${2:-libero_10}
IFS=', ' read -r -a GPUS <<< "${GPUS:-0,1,2,3,4,5,6,7}"
NUM_SERVERS=${#GPUS[@]}; POOL_SIZE=$NUM_SERVERS
CONFIG_NAME=libero_fusion_eval
OUT_TAG=${OUT_TAG:-$BENCHMARK}
START_PORT=${START_PORT:-29556}; MASTER_PORT=${MASTER_PORT:-29661}
NUM_TASKS=10   # every LIBERO suite has 10 tasks
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$REPO:$LIBERO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
[ -f "$LINGBOT_EVAL_CKPT/transformer/config.json" ] || { echo "no transformer/config.json under $LINGBOT_EVAL_CKPT"; exit 1; }
[ -d "$LIBERO_ROOT/libero" ] || { echo "no libero/ package under LIBERO_ROOT=$LIBERO_ROOT"; exit 1; }

if [ -n "${RESUME_DIR:-}" ]; then
    OUT_DIR=$(cd "$RESUME_DIR" 2>/dev/null && pwd); [ -d "$OUT_DIR" ] || { echo "RESUME_DIR not found: $RESUME_DIR"; exit 1; }; MODE=RESUME
else
    OUT_DIR="$REPO/outputs/libero_${OUT_TAG}_$(date +%Y%m%d_%H%M%S)"; MODE=FRESH
fi
mkdir -p "$OUT_DIR"
LOGDIR="logs/libero/${OUT_TAG}"; POOLDIR="$LOGDIR/pool"; mkdir -p "$POOLDIR"

task_mp4_count() {   # rollouts recorded for task index $1: outputs/<run>/<benchmark>/<idx>_<prompt>/<ep>_<done>.mp4
    local d cnt=0
    for d in "$OUT_DIR/$BENCHMARK/$1_"*/; do [ -d "$d" ] || continue; cnt=$(find "$d" -maxdepth 1 -type f -name '*.mp4' 2>/dev/null | wc -l | tr -d ' '); break; done
    echo "$cnt"
}
PENDING=()
for ((t=0; t<NUM_TASKS; t++)); do [ "$(task_mp4_count "$t")" -ge "$TEST_NUM" ] || PENDING+=("$t"); done
if [ -n "${TASK_LIST:-}" ]; then
    SUB=(); for t in $TASK_LIST; do for q in "${PENDING[@]}"; do [ "$q" = "$t" ] && SUB+=("$t"); done; done; PENDING=("${SUB[@]}")
fi
QUEUE=("${PENDING[@]}")
FUSION_INFO=$("$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print('layer_cutoff=%s pruning_mode=%s random_seed=%s' % (c.get('layer_cutoff'), c.get('pruning_mode','none'), c.get('random_seed')))" "$LINGBOT_EVAL_CKPT/transformer/config.json")
if [ "${LINGBOT_STRUCTURAL_CUT:-0}" = 1 ]; then
    "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c.get('layer_cutoff') is not None else 1)" "$LINGBOT_EVAL_CKPT/transformer/config.json" \
        || { echo "LINGBOT_STRUCTURAL_CUT=1 needs an early-layer fusion checkpoint (layer_cutoff in transformer/config.json); $LINGBOT_EVAL_CKPT has none"; exit 1; }
fi
{
    echo "=== RUN_INFO (LIBERO evaluation pool) ==="
    echo "time_start : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "mode       : $MODE"
    echo "checkpoint : $LINGBOT_EVAL_CKPT"
    echo "fusion     : $FUSION_INFO   (from transformer/config.json, restored by the server)"
    echo "structural_cut: ${LINGBOT_STRUCTURAL_CUT:-0}   (LINGBOT_STRUCTURAL_CUT; 1 = deployment path, KV pools only below layer_cutoff)"
    echo "benchmark  : $BENCHMARK   test_num: $TEST_NUM   pending tasks: ${PENDING[*]:-none}"
    echo "out_dir    : $OUT_DIR"
} | tee -a "$OUT_DIR/RUN_INFO.txt"

# --- refuse to start on top of a previous instance (shared hosts: never kill processes by pattern) ---
for i in $(seq 0 $((NUM_SERVERS-1))); do
    if pgrep -f "wan_va_server.py.*--port $((START_PORT + i))\b" >/dev/null 2>&1; then
        echo "a policy server already listens on port $((START_PORT + i)); stop it (or set START_PORT) first"; exit 1
    fi
done

# --- 1. one resident server per GPU, each in its own process group so torchrun and its worker die together ---
SERVER_PGIDS=()
stop_servers() { for pg in "${SERVER_PGIDS[@]}"; do kill -TERM -- "-$pg" 2>/dev/null; done; sleep 3; for pg in "${SERVER_PGIDS[@]}"; do kill -KILL -- "-$pg" 2>/dev/null; done; }
echo "[1] launching $NUM_SERVERS servers (config=$CONFIG_NAME, gpus=${GPUS[*]}, logs in $LOGDIR)..."
rm -f "$LOGDIR"/server_*.log
for ((i=0; i<NUM_SERVERS; i++)); do
    GPU=${GPUS[$i]}
    CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=$GPU setsid "$PY" -m torch.distributed.run --nproc_per_node 1 --master_port $((MASTER_PORT + i)) \
        wan_va/wan_va_server.py --config-name "$CONFIG_NAME" --save_root ./visualization/ --port $((START_PORT + i)) \
        > "$LOGDIR/server_${i}.log" 2>&1 &
    SERVER_PGIDS+=($!)
    sleep 3
done
server_alive() { kill -0 "${SERVER_PGIDS[$1]}" 2>/dev/null; }   # argument: slot index

# --- 2. wait until every server listens (up to 15 min) ---
echo "[2] waiting for the servers to load..."
for t in $(seq 1 180); do
    READY=$(grep -hE "\[server\] listening|server listening" "$LOGDIR"/server_*.log 2>/dev/null | wc -l | tr -d ' ')
    [ "$READY" -ge "$NUM_SERVERS" ] && break
    sleep 5
done
READY=$(grep -hE "\[server\] listening|server listening" "$LOGDIR"/server_*.log 2>/dev/null | wc -l | tr -d ' ')
if [ "$READY" -lt "$NUM_SERVERS" ]; then echo "only $READY/$NUM_SERVERS servers listening; see $LOGDIR/server_*.log"; stop_servers; exit 1; fi
echo "    all $NUM_SERVERS servers listening"

# --- 3. pool: slot s = GPU GPUS[s] = port START_PORT+s; a finished client frees its slot ---
declare -A PID_TASK PID_SLOT; ACTIVE_PIDS=(); FAILED_TASKS=(); FREE_SLOTS=()
for ((s=0; s<POOL_SIZE; s++)); do FREE_SLOTS+=("$s"); done
launch_worker() {    # $1 task index, $2 slot
    local TIDX=$1 SLOT=$2 GPU=${GPUS[$2]} PORT=$((START_PORT + $2))
    CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=$GPU PYTHONWARNINGS=ignore::UserWarning \
        setsid "$PY" evaluation/libero/client.py --libero-benchmark "$BENCHMARK" --port "$PORT" --test-num "$TEST_NUM" \
        --task-range "$TIDX" $((TIDX+1)) --out-dir "$OUT_DIR" >> "$POOLDIR/task_${TIDX}.log" 2>&1 &
    local pid=$!
    PID_TASK[$pid]=$TIDX; PID_SLOT[$pid]=$SLOT; ACTIVE_PIDS+=("$pid")
    echo "[pool] start task $TIDX  pid=$pid gpu=$GPU port=$PORT slot=$SLOT  active=${#ACTIVE_PIDS[@]}/$POOL_SIZE queued=${#QUEUE[@]}"
}
launch_next() {      # pop the queue onto the first free slot whose server is alive
    [ ${#QUEUE[@]} -eq 0 ] || [ ${#FREE_SLOTS[@]} -eq 0 ] && return 1
    local TIDX=${QUEUE[0]} SLOT=${FREE_SLOTS[0]}; QUEUE=("${QUEUE[@]:1}"); FREE_SLOTS=("${FREE_SLOTS[@]:1}")
    if ! server_alive "$SLOT"; then echo "[pool] server of slot $SLOT is dead; slot parked, task $TIDX requeued" >&2; QUEUE+=("$TIDX"); return 1; fi
    launch_worker "$TIDX" "$SLOT"
}
cleanup_and_exit() {
    echo; echo "[pool] interrupted: stopping clients and servers"
    for p in ${ACTIVE_PIDS[@]+"${ACTIVE_PIDS[@]}"}; do kill -TERM -- "-$p" 2>/dev/null; done; sleep 3
    for p in ${ACTIVE_PIDS[@]+"${ACTIVE_PIDS[@]}"}; do kill -KILL -- "-$p" 2>/dev/null; done
    stop_servers; exit 130
}
trap cleanup_and_exit INT TERM
echo "[3] filling the pool (${#QUEUE[@]} tasks)..."
while [ ${#ACTIVE_PIDS[@]} -lt "$POOL_SIZE" ] && [ ${#QUEUE[@]} -gt 0 ]; do launch_next || break; sleep 2; done
reap_one() {         # a client exited: record it, free its slot, refill from the queue
    local DONE_PID=$1 RC=$2 D_TASK D_SLOT NMP4
    D_TASK=${PID_TASK[$DONE_PID]:-?}; D_SLOT=${PID_SLOT[$DONE_PID]:-?}
    NMP4=$(task_mp4_count "$D_TASK")
    if [ "$RC" -eq 0 ] && [ "$NMP4" -ge "$TEST_NUM" ]; then echo "[pool] done task $D_TASK  rollouts=$NMP4/$TEST_NUM"
    else echo "[pool] INCOMPLETE task $D_TASK  rc=$RC rollouts=$NMP4/$TEST_NUM ($POOLDIR/task_${D_TASK}.log)"; FAILED_TASKS+=("$D_TASK"); fi
    NEW=(); for p in "${ACTIVE_PIDS[@]}"; do [ "$p" != "$DONE_PID" ] && NEW+=("$p"); done; ACTIVE_PIDS=(${NEW[@]+"${NEW[@]}"})
    unset "PID_TASK[$DONE_PID]" "PID_SLOT[$DONE_PID]"
    if server_alive "$D_SLOT"; then FREE_SLOTS+=("$D_SLOT"); else echo "[pool] server of slot $D_SLOT died; slot parked"; fi
    launch_next && sleep 2
}
if [ "${BASH_VERSINFO[0]}" -gt 5 ] || { [ "${BASH_VERSINFO[0]}" -eq 5 ] && [ "${BASH_VERSINFO[1]}" -ge 1 ]; }; then
    while [ ${#ACTIVE_PIDS[@]} -gt 0 ]; do           # bash >= 5.1: wait for ANY client
        DONE_PID=""; if wait -n -p DONE_PID "${ACTIVE_PIDS[@]}"; then RC=0; else RC=$?; fi
        if [ -z "$DONE_PID" ]; then                     # wait returned without a pid: look for the client that is gone
            for p in "${ACTIVE_PIDS[@]}"; do kill -0 "$p" 2>/dev/null || { DONE_PID=$p; wait "$p" 2>/dev/null; RC=$?; break; }; done
        fi
        if [ -n "$DONE_PID" ]; then reap_one "$DONE_PID" "$RC"; else sleep 2; fi
    done
else
    while [ ${#ACTIVE_PIDS[@]} -gt 0 ]; do           # older bash: poll
        for p in "${ACTIVE_PIDS[@]}"; do kill -0 "$p" 2>/dev/null || { wait "$p" 2>/dev/null; RC=$?; reap_one "$p" "$RC"; }; done
        sleep 5
    done
fi
trap - INT TERM
echo "[pool] finished; incomplete tasks (${#FAILED_TASKS[@]}): ${FAILED_TASKS[*]:-none}; still queued: ${#QUEUE[@]}"

# --- 4. aggregate the per-task json files ---
echo "[4] aggregating $BENCHMARK results from $OUT_DIR"
"$PY" - "$OUT_DIR" "$BENCHMARK" "$NUM_TASKS" <<'PYEOF' | tee "$OUT_DIR/SUMMARY.txt"
import json, os, sys
out_dir, bench, ntasks = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = []
for t in range(ntasks):
    p = os.path.join(out_dir, f"{bench}_{t}.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    rows.append((t, d.get("succ_rate"), d.get("succ_num"), d.get("total_num")))
print(f"=== {bench} per task ===")
for t, r, s, tot in rows:
    print(f"  task {t}: NO RESULT" if r is None else f"  task {t}: {r*100:6.2f}%  ({int(s)}/{int(tot)})")
valid = [r for _, r, _, _ in rows if r is not None]
if valid:
    print(f">>> mean over {len(valid)}/{ntasks} tasks = {sum(valid)/len(valid)*100:.2f}%")
PYEOF
for ((t=0; t<NUM_TASKS; t++)); do n=$(task_mp4_count "$t"); [ "$n" -lt "$TEST_NUM" ] && echo "    INCOMPLETE task $t: $n/$TEST_NUM (rerun with RESUME_DIR=$OUT_DIR)"; done
echo "[5] stopping servers"; stop_servers
echo "DONE: $OUT_DIR/SUMMARY.txt"
