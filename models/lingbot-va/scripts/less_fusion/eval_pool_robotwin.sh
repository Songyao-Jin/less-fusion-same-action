#!/bin/bash
# LingBot-VA x RoboTwin 2.0 evaluation pool (the paper's RoboTwin numbers): one resident policy server per GPU
# (wan_va/wan_va_server.py, config robotwin_fusion_eval, checkpoint from LINGBOT_EVAL_CKPT) and a pool of RoboTwin
# clients (evaluation/robotwin/eval_polict_client_openpi.py, one task each) that refills a GPU's slot as soon as its
# client exits, so the 50 tasks finish in roughly 50/8 rounds instead of waiting for the slowest task of each group.
# Resumable: pass the result dir as the third argument and tasks that already hold test_num rollout videos are skipped.
#
# usage: LINGBOT_EVAL_CKPT=<checkpoint dir> ROBOTWIN_ROOT=<RoboTwin 2.0 checkout> \
#        bash scripts/less_fusion/eval_pool_robotwin.sh [test_num=100] [seed=0] [resume_dir]
# env:   GPUS (default 0,1,2,3,4,5,6,7), TASK_CONFIG (demo_clean | demo_randomized, default demo_clean),
#        RESULT_PREFIX (default results_<TASK_CONFIG>), PY (python of the environment running server and client; default
#        python), START_PORT (29556), MASTER_PORT (29661), CLIENT_TIMEOUT (seconds per task, default 14400),
#        LINGBOT_STRUCTURAL_CUT=1 (deployment path of an early-layer fusion checkpoint: no KV pools for layers >= layer_cutoff)
# The checkpoint dir needs transformer/ + vae/ + text_encoder/ + tokenizer/ (the last three can be symlinks to the released
# checkpoint). The fusion pattern is restored from transformer/config.json (layer_cutoff / pruning_mode / random_seed).
# Results land under the RoboTwin checkout (the client chdirs there): <ROBOTWIN_ROOT>/<RESULT_PREFIX>_<timestamp>/ with
# RUN_INFO.txt (checkpoint + fusion fields) and SUMMARY.txt (evaluation/robotwin/calc_stat.py over all tasks).
set -o pipefail
: "${LINGBOT_EVAL_CKPT:?set LINGBOT_EVAL_CKPT=<checkpoint dir with transformer/ vae/ text_encoder/ tokenizer/>}"
: "${ROBOTWIN_ROOT:?set ROBOTWIN_ROOT=<RoboTwin 2.0 checkout>}"
export LINGBOT_EVAL_CKPT ROBOTWIN_ROOT
for v in LINGBOT_DATASET LINGBOT_INIT LINGBOT_EVAL_CKPT LINGBOT_RESUME_FROM ROBOTWIN_ROOT LIBERO_ROOT; do   # absolute paths survive the cd below
    [ -n "${!v:-}" ] && [ -d "${!v}" ] && printf -v "$v" '%s' "$(cd "${!v}" && pwd)" && export "$v"
done
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO" || exit 1
PY=${PY:-python}
TEST_NUM=${1:-100}; SEED=${2:-0}; RESUME_DIR=${3:-}
IFS=', ' read -r -a GPUS <<< "${GPUS:-0,1,2,3,4,5,6,7}"
NUM_SERVERS=${#GPUS[@]}; POOL_SIZE=$NUM_SERVERS
TASK_CONFIG=${TASK_CONFIG:-demo_clean}
RESULT_PREFIX=${RESULT_PREFIX:-results_${TASK_CONFIG}}
START_PORT=${START_PORT:-29556}; MASTER_PORT=${MASTER_PORT:-29661}
CONFIG_NAME=robotwin_fusion_eval
[ -f "$LINGBOT_EVAL_CKPT/transformer/config.json" ] || { echo "no transformer/config.json under $LINGBOT_EVAL_CKPT"; exit 1; }
[ -d "$ROBOTWIN_ROOT/policy" ] || { echo "no policy/ under ROBOTWIN_ROOT=$ROBOTWIN_ROOT"; exit 1; }

# --save_root is resolved inside the RoboTwin checkout (the client chdirs there), so the result dir lives under ROBOTWIN_ROOT.
if [ -z "$RESUME_DIR" ]; then
    SAVE_ROOT=./${RESULT_PREFIX}_$(date +%Y%m%d_%H%M%S); RESULT_DIR="$ROBOTWIN_ROOT/${SAVE_ROOT#./}"; RUN_MODE=FRESH
else
    SAVE_ROOT="./$(basename "$RESUME_DIR")"; RESULT_DIR="$ROBOTWIN_ROOT/$(basename "$RESUME_DIR")"; RUN_MODE=RESUME
    [ -d "$RESULT_DIR" ] || { echo "resume dir not found: $RESULT_DIR (given: $RESUME_DIR)"; exit 1; }
    echo "RESUME: tasks that already hold $TEST_NUM rollouts are skipped (use the same seed as the original run: $SEED)"
fi
mkdir -p "$RESULT_DIR" logs visualization
FUSION_INFO=$("$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print('layer_cutoff=%s pruning_mode=%s random_seed=%s' % (c.get('layer_cutoff'), c.get('pruning_mode','none'), c.get('random_seed')))" "$LINGBOT_EVAL_CKPT/transformer/config.json")
if [ "${LINGBOT_STRUCTURAL_CUT:-0}" = 1 ]; then
    "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); sys.exit(0 if c.get('layer_cutoff') is not None else 1)" "$LINGBOT_EVAL_CKPT/transformer/config.json" \
        || { echo "LINGBOT_STRUCTURAL_CUT=1 needs an early-layer fusion checkpoint (layer_cutoff in transformer/config.json); $LINGBOT_EVAL_CKPT has none"; exit 1; }
fi
{
    echo "=== RUN_INFO (RoboTwin 2.0 evaluation pool) ==="
    echo "time_start   : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "mode         : $RUN_MODE"
    echo "checkpoint   : $LINGBOT_EVAL_CKPT"
    echo "fusion       : $FUSION_INFO   (from transformer/config.json, restored by the server)"
    echo "structural_cut: ${LINGBOT_STRUCTURAL_CUT:-0}   (LINGBOT_STRUCTURAL_CUT; 1 = deployment path, KV pools only below layer_cutoff)"
    echo "task_config  : $TASK_CONFIG"
    echo "test_num     : $TEST_NUM"
    echo "rollout_seed : $SEED   (RoboTwin rollout seed, not the mask seed above)"
    echo "result_dir   : $RESULT_DIR"
} | tee "$RESULT_DIR/RUN_INFO.txt"

# --- refuse to start on top of a previous instance (shared hosts: never kill processes by pattern) ---
for i in $(seq 0 $((NUM_SERVERS-1))); do
    if pgrep -f "wan_va_server.py.*--port $((START_PORT + i))\b" >/dev/null 2>&1; then
        echo "a policy server already listens on port $((START_PORT + i)); stop it (or set START_PORT) first"; exit 1
    fi
done

# --- 1. one resident server per GPU, each in its own process group so torchrun and its worker die together ---
SERVER_PGIDS=()
stop_servers() { for pg in "${SERVER_PGIDS[@]}"; do kill -TERM -- "-$pg" 2>/dev/null; done; sleep 3; for pg in "${SERVER_PGIDS[@]}"; do kill -KILL -- "-$pg" 2>/dev/null; done; }
echo "[1] launching $NUM_SERVERS servers (config=$CONFIG_NAME, gpus=${GPUS[*]})..."
rm -f logs/server_*.log
for i in $(seq 0 $((NUM_SERVERS-1))); do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} setsid "$PY" -m torch.distributed.run --nproc_per_node 1 --master_port $((MASTER_PORT + i)) \
        wan_va/wan_va_server.py --config-name $CONFIG_NAME --save_root ./visualization/ --port $((START_PORT + i)) \
        > "logs/server_${i}.log" 2>&1 &
    SERVER_PGIDS+=($!)
    sleep 3
done
trap 'echo "interrupted"; stop_servers; exit 130' INT TERM

# --- 2. wait until every server listens (up to 15 min) ---
echo "[2] waiting for the servers to load..."
for t in $(seq 1 180); do
    READY=$(grep -hE "\[server\] listening|server listening" logs/server_*.log 2>/dev/null | wc -l | tr -d ' ')
    [ "$READY" -ge "$NUM_SERVERS" ] && break
    sleep 5
done
READY=$(grep -hE "\[server\] listening|server listening" logs/server_*.log 2>/dev/null | wc -l | tr -d ' ')
if [ "$READY" -lt "$NUM_SERVERS" ]; then echo "only $READY/$NUM_SERVERS servers listening; see logs/server_*.log"; stop_servers; exit 1; fi
echo "    all $NUM_SERVERS servers listening"

# --- 3. pool: 50 tasks over NUM_SERVERS slots (slot i = GPU i = port START_PORT+i); a finished client frees its slot ---
export LD_LIBRARY_PATH=/usr/lib64:/usr/lib:${LD_LIBRARY_PATH:-}   # as the upstream client launchers
TASKS=(
  stack_bowls_three handover_block hanging_mug scan_object lift_pot put_object_cabinet stack_blocks_three place_shoe
  adjust_bottle place_mouse_pad dump_bin_bigbin move_pillbottle_pad pick_dual_bottles shake_bottle place_fan turn_switch
  shake_bottle_horizontally place_container_plate rotate_qrcode place_object_stand put_bottles_dustbin move_stapler_pad place_burger_fries place_bread_basket
  pick_diverse_bottles open_microwave beat_block_hammer press_stapler click_bell move_playingcard_away open_laptop move_can_pot
  stack_bowls_two place_a2b_right stamp_seal place_object_basket handover_mic place_bread_skillet stack_blocks_two place_cans_plasticbox
  click_alarmclock blocks_ranking_size place_phone_stand place_can_basket place_object_scale place_a2b_left grab_roller place_dual_shoes
  place_empty_cup blocks_ranking_rgb
)
echo "[3] pool over ${#TASKS[@]} tasks, $POOL_SIZE slots"
POOL_TS=$(date +%Y%m%d_%H%M%S); QIDX=0; ACTIVE=0; NEXT_TASK=""
declare -A PID2PORT PID2TASK PORT_BUSY; FAILED_TASKS=()

task_mp4_count() {   # rollouts already recorded for a task (the client writes one <ep>_<True|False>.mp4 per episode)
    local n; n=$(find "$RESULT_DIR"/stseed-*/visualization/"$1"/ \( -name "*_True.mp4" -o -name "*_False.mp4" \) 2>/dev/null | wc -l | tr -d ' ')
    echo "${n:-0}"
}
pop_next() {         # sets NEXT_TASK to the next unfinished task (call directly, not in a subshell: it advances QIDX)
    NEXT_TASK=""
    while [ "$QIDX" -lt "${#TASKS[@]}" ]; do
        local cand=${TASKS[$QIDX]} n; QIDX=$((QIDX+1)); n=$(task_mp4_count "$cand")
        if [ "$n" -ge "$TEST_NUM" ]; then echo "    skip $cand: $n/$TEST_NUM rollouts already there"; continue; fi
        NEXT_TASK=$cand; return 0
    done
    return 1
}
launch_on_slot() {
    local slot=$1 task=$2 port=$((START_PORT + slot)) gpu=${GPUS[$slot]}
    [ "${PORT_BUSY[$port]:-0}" = 1 ] && { echo "    port $port is busy, refusing to start $task"; return 1; }
    CUDA_VISIBLE_DEVICES=$gpu PYTHONWARNINGS=ignore::UserWarning XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
        timeout -k 60 "${CLIENT_TIMEOUT:-14400}" "$PY" -m evaluation.robotwin.eval_polict_client_openpi --config policy/ACT/deploy_policy.yml \
        --overrides --task_name "$task" --task_config "$TASK_CONFIG" --train_config_name 0 \
        --model_name 0 --ckpt_setting 0 --seed "$SEED" --policy_name ACT --save_root "$SAVE_ROOT" \
        --video_guidance_scale 5 --action_guidance_scale 1 --test_num "$TEST_NUM" --port "$port" \
        > "logs/${task}_${POOL_TS}.log" 2>&1 &
    local pid=$!
    PID2PORT[$pid]=$port; PID2TASK[$pid]=$task; PORT_BUSY[$port]=1; ACTIVE=$((ACTIVE+1))
    echo "    start slot=$slot gpu=$gpu port=$port task=$task pid=$pid ($(date +%H:%M:%S))"
}
reap_one() {         # a client exited: free its slot, refill from the queue
    local dpid=$1 rc=$2 fport=${PID2PORT[$dpid]} ftask=${PID2TASK[$dpid]}
    local fslot=$((fport - START_PORT))
    unset "PID2PORT[$dpid]" "PID2TASK[$dpid]"; PORT_BUSY[$fport]=0; ACTIVE=$((ACTIVE-1))
    if [ "$rc" -eq 0 ]; then echo "    done  task=$ftask port=$fport ($(date +%H:%M:%S)) queued=$(( ${#TASKS[@]} - QIDX )) running=$ACTIVE"
    else echo "    FAIL  task=$ftask port=$fport rc=$rc (logs/${ftask}_${POOL_TS}.log)"; FAILED_TASKS+=("$ftask"); fi
    if pop_next; then launch_on_slot "$fslot" "$NEXT_TASK"; fi
}
for slot in $(seq 0 $((POOL_SIZE-1))); do pop_next || break; launch_on_slot "$slot" "$NEXT_TASK"; done
if [ "${BASH_VERSINFO[0]}" -gt 5 ] || { [ "${BASH_VERSINFO[0]}" -eq 5 ] && [ "${BASH_VERSINFO[1]}" -ge 1 ]; }; then
    while [ "$ACTIVE" -gt 0 ]; do           # bash >= 5.1: wait for ANY client
        DONE_PID=""; wait -n -p DONE_PID "${!PID2PORT[@]}"; rc=$?
        if [ -z "$DONE_PID" ] || [ -z "${PID2PORT[$DONE_PID]:-}" ]; then
            for p in "${!PID2PORT[@]}"; do kill -0 "$p" 2>/dev/null || { DONE_PID=$p; wait "$p" 2>/dev/null; rc=$?; break; }; done
        fi
        [ -n "${DONE_PID:-}" ] && [ -n "${PID2PORT[$DONE_PID]:-}" ] && reap_one "$DONE_PID" "$rc"
    done
else
    while [ "$ACTIVE" -gt 0 ]; do           # older bash: poll
        for p in "${!PID2PORT[@]}"; do kill -0 "$p" 2>/dev/null || { wait "$p" 2>/dev/null; reap_one "$p" "$?"; }; done
        sleep 5
    done
fi
echo "    pool finished; failed tasks (${#FAILED_TASKS[@]}): ${FAILED_TASKS[*]:-none}"

# --- 4. aggregate + completeness check ---
echo "[4] success rates (evaluation/robotwin/calc_stat.py over $RESULT_DIR)"
"$PY" evaluation/robotwin/calc_stat.py "$RESULT_DIR"/stseed-*/visualization 2>&1 | tee "$RESULT_DIR/SUMMARY.txt"
echo "[5] rollouts per task (expected $TEST_NUM):"
for d in "$RESULT_DIR"/stseed-*/visualization/*/; do
    [ -d "$d" ] || continue
    n=$(find "$d" \( -name "*_True.mp4" -o -name "*_False.mp4" \) 2>/dev/null | wc -l | tr -d ' ')
    [ "$n" -lt "$TEST_NUM" ] && echo "    INCOMPLETE $(basename "$d"): $n/$TEST_NUM (rerun with resume_dir=$RESULT_DIR)"
done
echo "[6] stopping servers"; trap - INT TERM; stop_servers
echo "DONE: $RESULT_DIR/SUMMARY.txt"
