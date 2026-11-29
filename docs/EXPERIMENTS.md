# Reproducing the ReImaGin experiments

All commands are run from the `agent/` directory (the launcher scripts in
`scripts/` do the `cd` for you). Results are written per task instance as
`output.json` + generated images, and scored by the evaluators in `agent/`.

## Setup

Activate the environment and export credentials (nothing is stored in the repo):

```bash
conda activate reimagin           # see README "Installation"

export GEMINI_API_KEY=...          # Gemini reasoning + image generation (required for ReImaGin)
export OPENAI_API_KEY=...          # optional: only for GPT-5 runs
export OPENROUTER_API_KEY=...      # optional: only for Qwen (qwen/qwen3.5-27b) runs
export FAL_API_KEY=...             # optional: only for the fal.ai image editors
```

Extract the task data under `./tasks` (see the README "Data" section).

## The evaluation matrix

| Axis | Values |
| --- | --- |
| **Reasoning MLLM** (`--model`) | `gemini-3.1-pro-preview`, `gpt-5`, `qwen/qwen3.5-27b` |
| **Approach** (`--prompt-type`) | `answer-directly` (No Tools), `visual-sketchpad` (specialist tools), `reimagin` (ReImaGin), `reimagin-self-verify` (ReImaGin TTC) |
| **Image editor** (`--image-model`) | `gemini-3-pro-image-preview`, `fal-ai/flux-2/edit`, `fal-ai/qwen-image-edit-2511` |
| **Dataset** (`--task`) | `blink_depth` (Depth), `mira_puzzle` (Puzzle), `capture_occlusion` (Occluded counting), `spatial457_collision` (Collision), `mmsi` (Spatial), `path_tracing_dashed` (Tracing) |

## One-shot launchers

```bash
scripts/baselines.sh          # No Tools + Visual Sketchpad, all datasets
scripts/reimagin.sh           # ReImaGin, all datasets
scripts/test_time_scaling.sh  # TTC on MMSI (self-verify + baseline majority vote)
scripts/evaluate.sh <dir>     # score a run directory across all datasets
```

Each launcher has a small config block at the top (models, tasks, workers,
`NUM_RUNS`, `MAX_INSTANCES`). Edit `MODELS=(...)` to sweep GPT-5 and Qwen.
The paper reports the mean ± SEM over 3 independent runs (`NUM_RUNS=3`); the
launchers write them to `<task>/run_0`, `run_1`, `run_2`.
Runs are resumable: `--skip-completed` skips instances that already have a valid
`output.json`. `run_task.py` exits non-zero if any instance is left without one;
`scripts/run_with_retries.sh <run_task.py args>` re-runs a job (with
`--skip-completed`) until every instance completes, restarting it if it stalls.

## Single-cell commands

**No Tools (answer-directly):**

```bash
python run_task.py --task mmsi --prompt-type answer-directly \
  --model gemini-3.1-pro-preview \
  --num-workers 8 --skip-completed --run-idx 0 \
  --output-dir ../outputs/paper/baselines/gemini-3.1-pro-preview/answer-directly
```

**Visual Sketchpad** (requires the vision-expert servers — see
`vision_experts/installation.md` — with addresses set in `agent/config.py` or
via `SOM_ADDRESS`/`GROUNDING_DINO_ADDRESS`/`DEPTH_ANYTHING_ADDRESS`):

```bash
python run_task.py --task mmsi --prompt-type visual-sketchpad \
  --model gemini-3.1-pro-preview \
  --num-workers 8 --skip-completed --run-idx 0 \
  --output-dir ../outputs/paper/baselines/gemini-3.1-pro-preview/visual-sketchpad
```

**ReImaGin:**

```bash
python run_task.py --task mmsi --prompt-type reimagin \
  --model gemini-3.1-pro-preview \
  --image-model gemini-3-pro-image-preview \
  --num-workers 8 --skip-completed --run-idx 0 \
  --output-dir ../outputs/paper/reimagin/gemini-3.1-pro-preview
```

Repeat with `--run-idx 1` and `--run-idx 2` for the 3 runs reported in the
paper. Change `--model` to `gpt-5` or `qwen/qwen3.5-27b` for the other two MLLMs
(set `OPENROUTER_API_KEY` for Qwen). Change `--image-model` to
`fal-ai/flux-2/edit` or `fal-ai/qwen-image-edit-2511` for the editor ablation
(set `FAL_API_KEY`).

## Test-time scaling (MMSI)

Two tracks, both on `mmsi` — see `scripts/test_time_scaling.sh`:

**1. ReImaGin TTC** — the self-verification prompt, which generates **10
candidate images per step** (`generate_image_with_selection`, `num_candidates=10`)
and lets the MLLM select the best:

```bash
for r in 0 1 2; do
  python run_task.py --task mmsi --prompt-type reimagin-self-verify \
    --model gemini-3.1-pro-preview \
    --image-model gemini-3-pro-image-preview \
    --num-workers 8 --skip-completed --run-idx "$r" \
    --output-dir ../outputs/paper/ttc/gemini-3.1-pro-preview/reimagin-self-verify
done
```

**2. Baseline TTC** — for each of 3 reps, sample `K=20` solutions per question
with No Tools and Visual Sketchpad and take a **majority vote over the 20
answers**. We report the mean ± SEM over the 3 reps:

```bash
OUT=../outputs/paper/ttc/gemini-3.1-pro-preview/baseline/visual-sketchpad
for rep in 0 1 2; do
  # sample K=20 runs (run_0 .. run_19)
  for r in $(seq 0 19); do
    python run_task.py --task mmsi --prompt-type visual-sketchpad \
      --model gemini-3.1-pro-preview --num-workers 8 --skip-completed \
      --run-idx "$r" --output-dir "$OUT/rep_$rep"
  done
  # majority vote over the 20 answers
  python aggregate_runs.py --task-dir "$OUT/rep_$rep/mmsi" --num-runs 20
  # writes $OUT/rep_$rep/mmsi/aggregate_accuracy_majority.json
done
```

## Evaluation

`scripts/evaluate.sh <dir>` scores every dataset under a run directory with the
right metric. If a task directory holds `run_0`, `run_1`, ..., each run is
scored separately and the mean ± SEM over runs is printed. The underlying
evaluators (run them on a single `run_*` directory):

```bash
# Accuracy — Depth, Puzzle, Spatial (MMSI), Tracing
python evaluate_task.py --output-dir ../outputs/paper/reimagin/gemini-3.1-pro-preview/blink_depth/run_0

# Collision accuracy
python evaluate_spatial457.py --output-dir ../outputs/paper/reimagin/gemini-3.1-pro-preview/spatial457_collision/run_0

# Occluded counting — sMAPE (lower is better)
python evaluate_task_numerical_output.py \
  --output-dir ../outputs/paper/reimagin/gemini-3.1-pro-preview/capture_occlusion/run_0 --metric smape
```

Ground truth is read from `tasks/<task>/processed/<instance>/request.json`, so
the extracted `tasks/` tree must be present when scoring.

## Inspecting trajectories

`record_viewer.ipynb` visualizes a saved `output.json` — the full reasoning
trace including generated images.
