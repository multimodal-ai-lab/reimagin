#!/usr/bin/env bash
# Baselines: "No Tools" (answer-directly) and "Visual Sketchpad" (specialist tools)
# on all six datasets, for one or more reasoning MLLMs.
#
# Prerequisites:
#   - conda env active (see README), API keys exported for the model(s) you run.
#   - For the visual-sketchpad rows only: the specialist vision-expert servers
#     (SOM / GroundingDINO / Depth-Anything) must be running and their addresses
#     set in agent/config.py or via SOM_ADDRESS / GROUNDING_DINO_ADDRESS /
#     DEPTH_ANYTHING_ADDRESS. See vision_experts/installation.md.
#   - Task data extracted under ./tasks (see README "Data").
set -uo pipefail
cd "$(dirname "$0")/../agent"

# ─── Configuration ──────────────────────────────────────────────────
MODELS=("gemini-3.1-pro-preview")          # add "gpt-5" "qwen/qwen3.5-27b"
PROMPTS=("answer-directly" "visual-sketchpad")
TASKS=(
    "blink_depth"           # Depth
    "mira_puzzle"           # Puzzle
    "capture_occlusion"     # Occluded counting
    "spatial457_collision"  # Collision
    "mmsi"                  # Spatial
    "path_tracing_dashed"   # Tracing
)
OUTPUT_ROOT="../outputs/paper/baselines"
NUM_WORKERS=8
NUM_RUNS=3                                  # independent runs (paper: mean ± SEM over 3)
MAX_INSTANCES=""                            # empty = all instances
# ────────────────────────────────────────────────────────────────────

for MODEL in "${MODELS[@]}"; do
    MSAFE=${MODEL//\//__}
    for PROMPT in "${PROMPTS[@]}"; do
        for TASK in "${TASKS[@]}"; do
            for ((r=0; r<NUM_RUNS; r++)); do
                echo "=== [$MSAFE | $PROMPT | $TASK | run_$r] ==="
                python run_task.py \
                    --task "$TASK" \
                    --prompt-type "$PROMPT" \
                    --model "$MODEL" \
                    --num-workers "$NUM_WORKERS" \
                    --skip-completed \
                    --run-idx "$r" \
                    --output-dir "$OUTPUT_ROOT/$MSAFE/$PROMPT" \
                    ${MAX_INSTANCES:+--max-instances "$MAX_INSTANCES"}
            done
        done
    done
done
echo "[baselines] done. Score with scripts/evaluate.sh or the commands in docs/EXPERIMENTS.md."
