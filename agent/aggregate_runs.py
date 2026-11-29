"""
aggregate_runs.py — aggregate K sampled runs into a single final answer by
majority vote.

Expected directory layout:
    <task_dir>/
        run_0/  <instance_a>/output.json  <instance_b>/output.json  ...
        run_1/  ...
        run_2/  ...

Majority vote takes the most common extracted answer across all K runs.

Usage:
    # majority vote over all run_* dirs found
    python aggregate_runs.py --task-dir outputs/model/mmsi

    # use only the first 20 runs
    python aggregate_runs.py --task-dir outputs/model/mmsi --num-runs 20
"""

import argparse
import json
import os
import re
import sys
from collections import Counter
from glob import glob

# Make sure the agent/ directory is on the path so local imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from evaluate_task import (
    extract_prediction_from_output,
    is_extraction_failed,
    load_ground_truth,
    normalize_answer,
    extract_task_from_output_dir,
)


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------

def _run_sort_key(path: str) -> int:
    m = re.search(r"run_(\d+)$", path)
    return int(m.group(1)) if m else 0


def find_run_dirs(task_dir: str) -> list:
    """Return sorted list of run_* subdirectories under task_dir."""
    dirs = [d for d in glob(os.path.join(task_dir, "run_*")) if os.path.isdir(d)]
    return sorted(dirs, key=_run_sort_key)


def find_instance_names(run_dirs: list) -> list:
    """Return instance names present in any run directory (a run may be missing instances)."""
    names = {
        os.path.basename(d.rstrip("/"))
        for run_dir in run_dirs
        for d in glob(os.path.join(run_dir, "*/"))
        if os.path.isdir(d)
    }
    return sorted(names)


# ---------------------------------------------------------------------------
# Majority voting
# ---------------------------------------------------------------------------

def majority_vote(predictions: list) -> str:
    """
    Return the most common valid prediction.
    Ties broken by first occurrence order.
    """
    valid = [p for p in predictions if p and not is_extraction_failed(p)]
    if not valid:
        # fall back to any non-empty prediction
        valid = [p for p in predictions if p]
    if not valid:
        return ""
    counter = Counter(normalize_answer(p) for p in valid)
    winner_norm = counter.most_common(1)[0][0]
    for p in valid:
        if normalize_answer(p) == winner_norm:
            return p
    return winner_norm


# ---------------------------------------------------------------------------
# Main aggregation logic
# ---------------------------------------------------------------------------

def aggregate_task(task_dir: str, num_runs: int = None, min_runs: int = 1) -> dict:
    """
    Aggregate results across K runs by majority vote and compute accuracy.

    Returns the aggregate result dict (also written to disk as
    aggregate_accuracy_majority.json under task_dir).
    """
    run_dirs = find_run_dirs(task_dir)
    if not run_dirs:
        print(f"[aggregate_runs] No run_* directories found in {task_dir}")
        return {}

    if num_runs is not None:
        run_dirs = run_dirs[:num_runs]

    if len(run_dirs) < min_runs:
        print(f"[aggregate_runs] Only {len(run_dirs)} run(s) available (need ≥{min_runs}) — skipping {task_dir}")
        return {}

    print(f"[aggregate_runs] Task dir : {task_dir}")
    print(f"[aggregate_runs] Runs used: {[os.path.basename(d) for d in run_dirs]}")

    instance_names = find_instance_names(run_dirs)
    if not instance_names:
        print("[aggregate_runs] No instance directories found.")
        return {}

    task_name = extract_task_from_output_dir(task_dir)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    tasks_root = os.path.join(repo_root, "tasks", task_name)

    total = 0
    correct = 0
    extraction_failed_count = 0
    extraction_failed_instances = []
    per_instance: dict = {}

    for instance_name in instance_names:
        print(f"  Processing {instance_name}...")

        gt = load_ground_truth(tasks_root, instance_name)
        if not gt:
            print(f"    Warning: no ground truth for {instance_name}, skipping.")
            continue

        preds = []
        for run_dir in run_dirs:
            output_path = os.path.join(run_dir, instance_name, "output.json")
            preds.append(extract_prediction_from_output(output_path) if os.path.exists(output_path) else "")
        final_pred = majority_vote(preds)

        failed = is_extraction_failed(final_pred)
        is_correct = int(normalize_answer(final_pred) == normalize_answer(gt))

        total += 1
        correct += is_correct
        if failed:
            extraction_failed_count += 1
            extraction_failed_instances.append(instance_name)

        per_instance[instance_name] = {
            "ground_truth": gt,
            "prediction": final_pred,
            "correct": bool(is_correct),
            "extraction_failed": failed,
            "all_predictions": preds,
            "vote_counts": dict(Counter(normalize_answer(p) for p in preds if p)),
        }

    if total == 0:
        print("[aggregate_runs] No evaluable instances found.")
        return {}

    result = {
        "strategy": "majority",
        "model": config.MODEL_NAME,
        "num_runs": len(run_dirs),
        "run_dirs": [os.path.basename(d) for d in run_dirs],
        "num_instances": total,
        "num_correct": correct,
        "accuracy": correct / total if total else 0,
        "num_extraction_failed": extraction_failed_count,
        "extraction_failed_instances": extraction_failed_instances,
        "per_instance": per_instance,
    }
    out_path = os.path.join(task_dir, "aggregate_accuracy_majority.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=4)

    print(
        f"\n[aggregate_runs] accuracy={correct/total:.4f} ({correct}/{total})  "
        f"extraction_failed={extraction_failed_count}  "
        f"saved → {out_path}"
    )
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Aggregate K sampled runs by majority vote.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--task-dir",
        type=str,
        required=True,
        help="Path to the task output directory containing run_* subdirs, "
             "e.g. outputs/gemini-3.1-pro-preview/mmsi",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=None,
        help="Use only the first N run_* directories (default: all found).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Model name recorded in the output metadata (the runs these samples "
            "come from). Accepts the same aliases as run_task.py."
        ),
    )
    parser.add_argument(
        "--min-runs",
        type=int,
        default=1,
        help="Minimum number of run_* dirs required to proceed (default: 1). "
             "Use e.g. 8 to skip tasks that haven't collected enough samples yet.",
    )
    args = parser.parse_args()

    # Record which model produced these runs in the output metadata.
    if args.model is not None:
        model_mapping = {
            "gemini-3-pro": "gemini-3-pro-preview",
            "gpt-5": "gpt-5",
            "qwen-72b": "qwen/qwen-2.5-72b-instruct",
        }
        config.MODEL_NAME = model_mapping.get(args.model, args.model)
        print(f"[aggregate_runs] Model label: {config.MODEL_NAME}")

    aggregate_task(args.task_dir, args.num_runs, args.min_runs)
