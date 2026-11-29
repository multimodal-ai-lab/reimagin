#!/usr/bin/env bash
# Run one run_task.py job until every instance has a valid output.json.
#
# The job is restarted (with --skip-completed, so finished instances are kept)
# when it exits with incomplete instances, or when it makes no progress for
# STALL_TIMEOUT seconds (e.g. a hung API call or code kernel), up to MAX_PASSES
# passes. All arguments are passed through to agent/run_task.py:
#
#   scripts/run_with_retries.sh --task mmsi --prompt-type answer-directly \
#       --model gemini-3.1-pro-preview --num-workers 20 --run-idx 0 \
#       --output-dir ../outputs/paper/baselines/gemini-3.1-pro-preview/answer-directly
#
# Relative --output-dir paths are resolved from agent/, as with run_task.py.
set -uo pipefail
cd "$(dirname "$0")/../agent"

MAX_PASSES=${MAX_PASSES:-10}          # restarts before giving up
STALL_TIMEOUT=${STALL_TIMEOUT:-900}   # seconds without a new output.json -> restart
POLL_INTERVAL=${POLL_INTERVAL:-30}

OUT=""; TASK=""; RUN_IDX=""; prev=""
for a in "$@"; do
    case "$prev" in
        --output-dir) OUT="$a" ;;
        --task) TASK="$a" ;;
        --run-idx) RUN_IDX="$a" ;;
    esac
    prev="$a"
done
[ -n "$OUT" ] || { echo "[retries] --output-dir is required"; exit 2; }
# Watch only this job's own folder (run_task.py writes to <output-dir>/<task>[/run_<idx>]),
# so other jobs sharing the output dir do not mask a stall.
RUN_DIR="$OUT/$TASK${RUN_IDX:+/run_$RUN_IDX}"

count_outputs() { find "$RUN_DIR" -name output.json 2>/dev/null | wc -l; }

# Every process of this job inherits JOB_MARKER, including the Jupyter gateways
# and kernels its instances start.
JOB_MARKER="REIMAGIN_RETRY_JOB=$$-$(date +%s%N)"

# Jupyter gateways (or kernels) of this job still running after a pass.
marked_pids() {
    local pid
    for pid in $(pgrep -u "$(id -u)" -f "$1"); do
        tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qxF "$JOB_MARKER" && echo "$pid"
    done
}

# Stop the gateways/kernels left behind by crashed instances or a killed pass.
# Only this job's processes are matched, so other jobs' servers are untouched.
# SIGTERM lets a gateway shut down its kernels.
reap_orphans() {
    local pids
    pids=$(marked_pids kernelgateway)
    [ -n "$pids" ] && kill $pids 2>/dev/null && sleep 5 && kill -9 $pids 2>/dev/null
    pids=$(marked_pids ipykernel_launcher)
    [ -n "$pids" ] && kill -9 $pids 2>/dev/null
    return 0
}

for ((pass=1; pass<=MAX_PASSES; pass++)); do
    echo "[retries] pass $pass/$MAX_PASSES: run_task.py $*"
    # Own process group, so a hung job can be killed with its workers and kernels.
    setsid env "$JOB_MARKER" python run_task.py --skip-completed "$@" &
    PID=$!
    PGID=$(ps -o pgid= -p "$PID" 2>/dev/null | tr -d ' ')

    last=$(count_outputs); last_progress=$(date +%s); killed=false
    while kill -0 "$PID" 2>/dev/null; do
        sleep "$POLL_INTERVAL"
        now=$(date +%s); cur=$(count_outputs)
        if [ "$cur" -gt "$last" ]; then last=$cur; last_progress=$now; fi
        if (( now - last_progress >= STALL_TIMEOUT )); then
            echo "[retries] no new output for $((now - last_progress))s; killing process group $PGID"
            kill -- -"$PGID" 2>/dev/null; sleep 5; kill -9 -- -"$PGID" 2>/dev/null
            killed=true
            break
        fi
    done
    wait "$PID" 2>/dev/null; rc=$?
    reap_orphans

    if [ "$killed" = false ] && [ "$rc" -eq 0 ]; then
        echo "[retries] all instances completed."
        exit 0
    fi
    echo "[retries] pass $pass ended (exit $rc, killed=$killed); retrying incomplete instances."
done

echo "[retries] giving up after $MAX_PASSES passes; some instances are still incomplete."
exit 1
