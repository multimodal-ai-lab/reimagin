#!/usr/bin/env bash
# Score a run directory across the six datasets, applying the correct metric to
# each. Pass a directory that directly contains the per-task subdirectories,
# e.g. outputs/paper/reimagin/gemini-3.1-pro-preview
#
#   scripts/evaluate.sh outputs/paper/reimagin/gemini-3.1-pro-preview
#
# If a task directory holds run_0, run_1, ... (as written by the launchers),
# each run is scored separately and the mean ± SEM over runs is printed, as
# reported in the paper.
#
# Metrics:
#   blink_depth, mira_puzzle, mmsi, path_tracing_dashed → accuracy
#   spatial457_collision                                → collision accuracy
#   capture_occlusion                                   → sMAPE (lower is better)
set -uo pipefail
cd "$(dirname "$0")/../agent"

BASE="${1:?usage: evaluate.sh <output-dir containing per-task subdirectories>}"
# make BASE absolute so it is independent of the cd above
case "$BASE" in /*) : ;; *) BASE="$OLDPWD/$BASE" ;; esac

score() {  # score <task> <dir>
    case "$1" in
        spatial457_collision) python evaluate_spatial457.py --output-dir "$2" ;;
        capture_occlusion)    python evaluate_task_numerical_output.py --output-dir "$2" --metric smape ;;
        *)                    python evaluate_task.py --output-dir "$2" ;;
    esac
}

for TASK in blink_depth mira_puzzle capture_occlusion spatial457_collision mmsi path_tracing_dashed; do
    DIR="$BASE/$TASK"
    [ -d "$DIR" ] || continue
    echo "=== $TASK ==="
    RUNS=("$DIR"/run_*/)
    if [ -d "${RUNS[0]}" ]; then
        for RUN in "${RUNS[@]}"; do score "$TASK" "${RUN%/}"; done
        python - "$DIR" <<'PY'
import glob, json, os, statistics, sys
vals = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "run_*", "aggregate_accuracy.json"))):
    a = json.load(open(f))
    vals.append(a["smape"] if "smape" in a else a["accuracy"] * 100)
name = "sMAPE" if "capture_occlusion" in sys.argv[1] else "accuracy"
sem = statistics.stdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else 0.0
print(f"[{os.path.basename(sys.argv[1])}] {name} per run: " + ", ".join(f"{v:.1f}" for v in vals)
      + f"  ->  {statistics.mean(vals):.1f} ± {sem:.1f} (mean ± SEM, n={len(vals)})")
PY
    else
        score "$TASK" "$DIR"
    fi
done
