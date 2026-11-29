import os, sys, glob, argparse, json, subprocess, datetime, re, traceback
import config
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed


def save_git_state(output_dir: str):
    """Save the current git state (commit hash, branch, and full diff) to the output directory.
    
    This allows recovering the exact codebase state for any experiment run.
    The git info is saved to 'git_state.log' in the output directory.
    """
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "git_state.log")

    # Find the repo root (run_task.py lives in agent/, so go up one level)
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def _git(*cmd):
        try:
            result = subprocess.run(
                ["git"] + list(cmd),
                cwd=repo_dir,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return result.stdout.strip(), result.returncode
        except Exception as e:
            return f"(error: {e})", 1

    lines = []
    lines.append(f"Timestamp: {datetime.datetime.now().isoformat()}")

    # Current branch / HEAD
    branch, _ = _git("rev-parse", "--abbrev-ref", "HEAD")
    lines.append(f"Branch: {branch}")

    # Commit hash (full)
    commit_hash, _ = _git("rev-parse", "HEAD")
    lines.append(f"Commit: {commit_hash}")

    # Commit message (one-line)
    commit_msg, _ = _git("log", "-1", "--format=%s")
    lines.append(f"Commit message: {commit_msg}")

    # Uncommitted changes (staged + unstaged + untracked summary)
    status, _ = _git("status", "--short")
    lines.append(f"\n===== git status =====\n{status}")

    # Full diff of working tree (unstaged changes)
    diff_unstaged, _ = _git("diff")
    lines.append(f"\n===== git diff (unstaged) =====\n{diff_unstaged}")

    # Full diff of staged changes
    diff_staged, _ = _git("diff", "--staged")
    lines.append(f"\n===== git diff --staged =====\n{diff_staged}")

    with open(log_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Git state saved to {log_path}")


def is_task_instance_completed(task_instance: str, output_dir: str) -> bool:
    """Return True if the task instance already has a valid output.json in the output directory."""
    task_name = os.path.basename(task_instance.rstrip("/"))
    task_directory = os.path.join(output_dir, task_name)
    output_json_path = os.path.join(task_directory, "output.json")
    
    if not os.path.exists(output_json_path):
        return False
    
    # Try to read and parse the JSON file
    try:
        with open(output_json_path, 'r') as f:
            data = json.load(f)
        # Check if the JSON has an 'error' field - if so, treat as not completed
        if isinstance(data, dict) and 'error' in data:
            return False
        return True
    except (json.JSONDecodeError, IOError, OSError):
        # File exists but is corrupted or unreadable
        return False


def _natural_sort_key(path: str):
    """Natural sort key so paths with numbers are ordered numerically (e.g., 2 before 10)."""
    name = os.path.basename(path.rstrip("/"))
    parts = re.split(r"(\d+)", name)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def _run_single_task_instance(args):
    """
    Helper function to run a single task instance.
    Defined at module level so it is picklable for multiprocessing.
    """
    from main import run_agent
    task_instance, output_dir, task_type, task_name, skip_completed, previous_run_dir, prompt_type, run_idx, halt_on_api_failure, prompt_override = args

    if skip_completed and is_task_instance_completed(task_instance, output_dir):
        print(f"Skipping already completed task instance: {task_instance}")
        return

    print(f"Running task instance: {task_instance}")
    try:
        run_agent(task_instance, output_dir, task_type=task_type, task_name=task_name, previous_run_dir=previous_run_dir, prompt_type=prompt_type, prompt_override=prompt_override, run_idx=run_idx, halt_on_api_failure=halt_on_api_failure)
    except Exception:
        # One failing instance (e.g. a dropped Jupyter kernel connection) must not
        # take down the other workers; it is reported and retried on the next pass.
        print(f"[run_task] Task instance failed: {task_instance}\n{traceback.format_exc()}")


def run_task(
    task,
    output_dir,
    task_type="vision",
    task_name=None,
    num_workers=1,
    skip_completed=False,
    previous_run_dir=None,
    prompt_type="visual-sketchpad",
    max_instances=None,
    run_idx=None,
    halt_on_api_failure=True,
    prompt_override=None,
    instance_names=None,
):
    all_task_instances = sorted(
        glob.glob(
            f"../tasks/{task}/processed/*/" if task_type == "vision" else f"../tasks/{task}/*/"
        ),
        key=_natural_sort_key,
    )
    if instance_names is not None:
        wanted = set(instance_names)
        all_task_instances = [ti for ti in all_task_instances if os.path.basename(ti.rstrip("/")) in wanted]
        missing = wanted - {os.path.basename(ti.rstrip("/")) for ti in all_task_instances}
        if missing:
            raise ValueError(f"{len(missing)} listed instances not found under ../tasks/{task}: {sorted(missing)[:5]}")
    output_dir = os.path.join(output_dir, task)

    # Add run subdirectory if run_idx is provided
    if run_idx is not None:
        output_dir = os.path.join(output_dir, f"run_{run_idx}")

    # Save git state (commit + diff) so the exact codebase can be recovered
    save_git_state(output_dir)
    if prompt_override is not None:
        # Keep the instructions this run was given next to its outputs.
        with open(os.path.join(output_dir, "prompt_override.txt"), "w") as f:
            f.write(prompt_override)

    # Limit the candidate pool first so max_instances is a stable cap across reruns
    # (e.g., with max_instances=100, only the first 100 task IDs are ever considered).
    if max_instances is not None and max_instances > 0:
        all_task_instances = all_task_instances[:max_instances]

    # Decide which task instances to run based on skip_completed flag
    if skip_completed:
        task_instances_to_run = [
            ti for ti in all_task_instances if not is_task_instance_completed(ti, output_dir)
        ]
    else:
        task_instances_to_run = all_task_instances

    if not task_instances_to_run:
        if skip_completed:
            print(f"All task instances for '{task}' are already completed in '{output_dir}'.")
        else:
            print(f"No task instances found for '{task}'.")
        return 0

    if num_workers is None or num_workers < 1:
        num_workers = 1

    # Sequential execution (original behavior, minus the break)
    args_list = [
        (task_instance, output_dir, task_type, task_name, skip_completed, previous_run_dir, prompt_type, run_idx, halt_on_api_failure, prompt_override)
        for task_instance in task_instances_to_run
    ]
    if num_workers == 1:
        for args in tqdm(args_list):
            _run_single_task_instance(args)
    else:
        # Parallel execution using a process pool
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(_run_single_task_instance, args): args[0] for args in args_list}
            for future in tqdm(as_completed(futures), total=len(futures)):
                try:
                    future.result()
                except Exception as e:  # e.g. a worker process died
                    print(f"[run_task] Worker error on {futures[future]}: {e!r}")

    # Report instances that still lack a valid output.json.
    incomplete = [
        os.path.basename(ti.rstrip("/")) for ti in all_task_instances
        if not is_task_instance_completed(ti, output_dir)
    ]
    print(f"[run_task] {len(all_task_instances) - len(incomplete)}/{len(all_task_instances)} instances completed in '{output_dir}'.")
    if incomplete:
        print(f"[run_task] Incomplete ({len(incomplete)}): {', '.join(incomplete)}")
        print("[run_task] Re-run with --skip-completed to retry them.")
    return len(incomplete)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        type=str,
        choices=[
            "blink_depth",         # Depth
            "mira_puzzle",         # Puzzle
            "capture_occlusion",   # Occluded counting
            "spatial457_collision",# Collision
            "mmsi",                # Spatial
            "path_tracing_dashed", # Tracing
        ],
        help="The task name (one of the six ReImaGin evaluation datasets)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of parallel workers to use (default: 1, i.e., sequential execution)",
    )
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help="If set, skip task instances that already have an output.json in the output directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory where results will be saved (default: 'outputs')",
    )
    parser.add_argument(
        "--previous-run-dir",
        type=str,
        default=None,
        help="Directory from a previous run containing generated images to reuse. Should be at the task level (e.g., 'outputs/gpt-4o__gemini-3-pro-image-preview/blink_multiview').",
    )
    parser.add_argument(
        "--prompt-type",
        type=str,
        choices=["answer-directly", "visual-sketchpad", "reimagin", "reimagin-self-verify"],
        default="visual-sketchpad",
        help=(
            "Prompt / approach to use: 'answer-directly' (No Tools baseline), "
            "'visual-sketchpad' (specialist-tool baseline), 'reimagin' (ReImaGin), "
            "'reimagin-self-verify' (ReImaGin test-time scaling). Default: visual-sketchpad."
        ),
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Maximum number of task instances to run. If not set, all instances will be run.",
    )
    parser.add_argument(
        "--run-idx",
        type=int,
        default=None,
        help="Run index for organizing outputs. If set, outputs will be saved to output_dir/task_name/run_{run_idx}/ instead of output_dir/task_name/.",
    )
    parser.add_argument(
        "--continue-after-api-failure",
        action="store_true",
        help="If set, the agent will continue the task even when an API tool (e.g. generate_image) fails. "
             "By default, the task is halted on API failure and an error is written to output.json.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Override the MODEL_NAME in config.py. "
            "OpenAI examples: 'gpt-5', 'gpt-4o'. "
            "Gemini examples: 'gemini-3-pro' (alias for gemini-3-pro-preview). "
            "OpenRouter: pass 'provider/model-name' directly, e.g. "
            "'anthropic/claude-opus-4', 'meta-llama/llama-3.1-70b-instruct', "
            "or use a short alias like 'claude-opus-4', 'llama-70b'. "
            "Set OPENROUTER_API_KEY env var before using OpenRouter models."
        ),
    )
    parser.add_argument(
        "--image-model",
        type=str,
        default=None,
        help=(
            "Override the IMAGE_MODEL in config.py for image generation. "
            "Provider is inferred automatically from the model name. "
            "Gemini examples: 'gemini-3-pro-image-preview', 'gemini-3.1-flash-image-preview'. "
            "fal.ai examples: 'fal-ai/flux-2/edit', 'fal-ai/qwen-image-edit-2511'. "
            "Set FAL_API_KEY env var when using fal.ai models (pip install fal-client)."
        ),
    )
    parser.add_argument(
        "--prompt-override-file",
        type=str,
        default=None,
        help=(
            "Use the instructions in this file in place of the prompt type's prompt file. "
            "Requires --prompt-type reimagin."
        ),
    )
    parser.add_argument(
        "--instance-list",
        type=str,
        default=None,
        help="JSON list of instance names to run (default: all instances of the task).",
    )
    args = parser.parse_args()
    prompt_override = None
    if args.prompt_override_file is not None:
        if args.prompt_type != "reimagin":
            parser.error("--prompt-override-file requires --prompt-type reimagin")
        with open(args.prompt_override_file) as f:
            prompt_override = f.read()
    instance_names = None
    if args.instance_list is not None:
        with open(args.instance_list) as f:
            instance_names = json.load(f)

    # Override MODEL_NAME in config if --model is provided
    if args.model is not None:
        # Map short aliases to full model names.
        # OpenRouter models can also be passed directly as "provider/model-name"
        # (e.g. "anthropic/claude-opus-4") without needing an alias entry here.
        model_mapping = {
            # Gemini
            "gemini-3-pro": "gemini-3-pro-preview",
            # OpenAI
            "gpt-5": "gpt-5",
            "gpt-5.2": "gpt-5.2",
            # OpenRouter convenience aliases
            "claude-opus-4":       "anthropic/claude-opus-4",
            "claude-sonnet-4":     "anthropic/claude-sonnet-4-5",
            "llama-70b":           "meta-llama/llama-3.1-70b-instruct",
            "llama-8b":            "meta-llama/llama-3.1-8b-instruct",
            "qwen-72b":            "qwen/qwen-2.5-72b-instruct",
        }
        actual_model = model_mapping.get(args.model, args.model)
        config.MODEL_NAME = actual_model
        # Rebuild llm_config with the new model name
        config.llm_config = config._build_llm_config()
        # Make the resolved model available to tool runtime (e.g., selection model in tools.py)
        os.environ["VISUAL_SKETCHPAD_MODEL_NAME"] = actual_model
        print(f"Overriding MODEL_NAME to: {actual_model}")
    else:
        # Keep a single source of truth for downstream tool runtime.
        os.environ["VISUAL_SKETCHPAD_MODEL_NAME"] = config.MODEL_NAME

    # Override IMAGE_MODEL if --image-model is provided
    if args.image_model is not None:
        config.IMAGE_MODEL = args.image_model
        print(f"Overriding IMAGE_MODEL to: {args.image_model}")

    # All six ReImaGin evaluation datasets are vision tasks.
    task_type = "vision"
    task_name = None

    num_incomplete = run_task(
        args.task,
        args.output_dir,
        task_type=task_type,
        task_name=task_name,
        num_workers=args.num_workers,
        skip_completed=args.skip_completed,
        previous_run_dir=args.previous_run_dir,
        prompt_type=args.prompt_type,
        max_instances=args.max_instances,
        run_idx=args.run_idx,
        halt_on_api_failure=not args.continue_after_api_failure,
        prompt_override=prompt_override,
        instance_names=instance_names,
    )
    sys.exit(1 if num_incomplete else 0)
