#!/usr/bin/env bash
# Test-time scaling on the MMSI (Spatial) task. Two tracks:
#
#   1. ReImaGin TTC — the self-verification prompt (reimagin-self-verify), which
#      generates 10 candidate images per step and selects the most faithful one.
#      3 runs, scored with scripts/evaluate.sh (mean ± SEM).
#
#   2. Baseline TTC — for each of 3 reps, sample K=20 solutions per question
#      with the No-Tools (answer-directly) and Visual Sketchpad baselines and
#      majority-vote over them. We report the mean ± SEM over the 3 reps.
#
# Prerequisites: conda env active, API keys exported, task data under ./tasks.
# (The visual-sketchpad track additionally needs the vision-expert servers.)
set -uo pipefail
cd "$(dirname "$0")/../agent"

# ─── Configuration ──────────────────────────────────────────────────
MODEL="gemini-3.1-pro-preview"
TASK="mmsi"                                 # Spatial
K=20                                        # sampled answers per question in each majority vote
NUM_REPS=3                                  # independent reps / self-verify runs (for error bars)
IMAGE_MODEL="gemini-3-pro-image-preview"    # self-verify track
OUTPUT_ROOT="../outputs/paper/ttc"
NUM_WORKERS=8
MAX_INSTANCES=""                            # empty = all instances
# ────────────────────────────────────────────────────────────────────

MSAFE=${MODEL//\//__}

# ── Track 1: ReImaGin TTC (self-verification prompt) ──
for ((r=0; r<NUM_REPS; r++)); do
    echo "######## ReImaGin TTC: reimagin-self-verify | $TASK | run_$r ########"
    python run_task.py \
        --task "$TASK" \
        --prompt-type reimagin-self-verify \
        --model "$MODEL" \
        --image-model "$IMAGE_MODEL" \
        --num-workers "$NUM_WORKERS" \
        --skip-completed \
        --run-idx "$r" \
        --output-dir "$OUTPUT_ROOT/$MSAFE/reimagin-self-verify" \
        ${MAX_INSTANCES:+--max-instances "$MAX_INSTANCES"}
done

# ── Track 2: Baseline TTC (NUM_REPS reps x majority vote over K samples) ──
for PROMPT in answer-directly visual-sketchpad; do
    BASE="$OUTPUT_ROOT/$MSAFE/baseline/$PROMPT"
    for ((rep=0; rep<NUM_REPS; rep++)); do
        OUT="$BASE/rep_$rep"
        echo "######## Baseline TTC: $PROMPT | $TASK | rep_$rep | K=$K ########"
        for ((r=0; r<K; r++)); do
            echo "--- sample run_$r ---"
            python run_task.py \
                --task "$TASK" \
                --prompt-type "$PROMPT" \
                --model "$MODEL" \
                --num-workers "$NUM_WORKERS" \
                --skip-completed \
                --run-idx "$r" \
                --output-dir "$OUT" \
                ${MAX_INSTANCES:+--max-instances "$MAX_INSTANCES"}
        done
        echo "--- rep_$rep: majority vote over K=$K samples ---"
        python aggregate_runs.py --task-dir "$OUT/$TASK" --num-runs "$K" --model "$MODEL"
        # writes $OUT/$TASK/aggregate_accuracy_majority.json
    done
    echo "--- $PROMPT: mean ± SEM over $NUM_REPS reps ---"
    python - "$BASE" "$TASK" "$NUM_REPS" <<'PY'
import json, math, statistics, sys
base, task, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
accs = [json.load(open(f"{base}/rep_{i}/{task}/aggregate_accuracy_majority.json"))["accuracy"] * 100
        for i in range(n)]
print("per-rep:", ", ".join(f"{a:.1f}" for a in accs))
sem = statistics.stdev(accs) / math.sqrt(n) if n > 1 else 0.0
print(f"mean ± SEM: {statistics.mean(accs):.1f} ± {sem:.1f}")
PY
done

echo "[ttc] done. Score the self-verify runs with: scripts/evaluate.sh $OUTPUT_ROOT/$MSAFE/reimagin-self-verify;"
echo "      baseline majority-vote accuracies are in $OUTPUT_ROOT/$MSAFE/baseline/*/rep_*/$TASK/aggregate_accuracy_majority.json"
