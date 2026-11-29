#!/usr/bin/env bash
# ReImaGin main runs: the reimagin prompt with the gemini-3-pro-image-preview
# image editor on all six datasets, for one or more MLLMs.
#
# Prerequisites: conda env active; export GEMINI_API_KEY (image generation) plus
# the key for each reasoning model you run. Task data extracted under ./tasks.
set -uo pipefail
cd "$(dirname "$0")/../agent"

# ─── Configuration ──────────────────────────────────────────────────
MODELS=("gemini-3.1-pro-preview")          # add "gpt-5" "qwen/qwen3.5-27b"
IMAGE_MODEL="gemini-3-pro-image-preview"
TASKS=(
    "blink_depth"           # Depth
    "mira_puzzle"           # Puzzle
    "capture_occlusion"     # Occluded counting
    "spatial457_collision"  # Collision
    "mmsi"                  # Spatial
    "path_tracing_dashed"   # Tracing
)
OUTPUT_ROOT="../outputs/paper/reimagin"
NUM_WORKERS=8
NUM_RUNS=3                                  # independent runs (paper: mean ± SEM over 3)
MAX_INSTANCES=""                            # empty = all instances
# ────────────────────────────────────────────────────────────────────

for MODEL in "${MODELS[@]}"; do
    MSAFE=${MODEL//\//__}
    for TASK in "${TASKS[@]}"; do
        for ((r=0; r<NUM_RUNS; r++)); do
            echo "=== [$MSAFE | reimagin | $IMAGE_MODEL | $TASK | run_$r] ==="
            python run_task.py \
                --task "$TASK" \
                --prompt-type reimagin \
                --model "$MODEL" \
                --image-model "$IMAGE_MODEL" \
                --num-workers "$NUM_WORKERS" \
                --skip-completed \
                --run-idx "$r" \
                --output-dir "$OUTPUT_ROOT/$MSAFE" \
                ${MAX_INSTANCES:+--max-instances "$MAX_INSTANCES"}
        done
    done
done
echo "[reimagin] done. Score with scripts/evaluate.sh or the commands in docs/EXPERIMENTS.md."
