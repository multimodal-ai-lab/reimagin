import argparse
import json
import os
import re
from glob import glob
from pathlib import Path


def extract_task_from_output_dir(output_dir: str) -> str:
    """
    Extract the task name from an output directory path.
    Handles paths with run subdirectories like:
    outputs/gemini-3.1-pro-preview/reimagin/mmsi/run_1 -> mmsi

    Args:
        output_dir: Path to the output directory

    Returns:
        The task name (directory name before any run_X subdirectory)
    """
    path = Path(output_dir)

    # Get all path components
    parts = path.parts

    # Traverse from right to left, skip run_X directories
    for i in range(len(parts) - 1, -1, -1):
        part = parts[i]
        # Skip if it matches run_X pattern (run followed by digits)
        if re.match(r'^run_\d+$', part):
            continue
        # Return the first non-run directory we encounter
        return part

    # Fallback: return the last part if no non-run directory found
    return path.name


def normalize_answer(answer: str) -> str:
    """
    Normalize an extracted answer to the expected format: (content) in lowercase.
    Handles cases where the answer is already in parentheses.
    """
    if not answer:
        return ""
    answer = answer.strip()
    # Remove any trailing punctuation
    answer = re.sub(r'[.,;!?]+$', '', answer)
    # If already in parentheses, extract the content
    paren_match = re.match(r'^\(([^)]+)\)$', answer)
    if paren_match:
        answer = paren_match.group(1).strip()
    # Normalize to lowercase and wrap in parentheses
    return f"({answer.lower()})"


def extract_answer_from_text(text: str) -> str:
    """
    Extract answer from text using multiple patterns.
    Priority order:
    1. "Answer": "X" patterns (case-insensitive, handles various quote styles)
    2. Answer: X patterns (with colon, case-insensitive)
    3. Answers in parentheses like "(Purple)", "(A)", etc.
    
    This function handles answers that are words, phrases, numbers, or single letters
    all wrapped in parentheses, and normalizes them to lowercase to match ground truth.
    """
    if not text:
        return ""
    
    # FIRST PRIORITY: Look for "Answer": "X" patterns (case-insensitive, robust to quote variations)
    # Handles: "Answer": "X", 'Answer': 'X', "answer": "X", Answer: "X", Answer: (X), etc.
    answer_key_patterns = [
        # JSON-style with quotes around both key and value: "Answer": "value" or 'Answer': 'value'
        r"['\"]Answer['\"]\s*:\s*['\"]([^'\"]+)['\"]",  # "Answer": "Purple" or 'Answer': 'Purple'
        # Answer: (value) - value already in parentheses
        r"Answer\s*:\s*\(([^)]+)\)",  # Answer: (Purple) or Answer: (Suv)
        # Without quotes around key: Answer: "value" or Answer: 'value'
        r"Answer\s*:\s*['\"]([^'\"]+)['\"]",  # Answer: "Purple" or Answer: 'Purple'
        # JSON-style with quotes around key only: "Answer": value or 'Answer': value
        r"['\"]Answer['\"]\s*:\s*([^\s,}\]]+)",  # "Answer": Purple or 'Answer': Purple
        # Without quotes at all: Answer: value (but not if value has parentheses)
        r"Answer\s*:\s*([^\s,}\](]+)",  # Answer: Purple (stops at parentheses)
        # Numeric answers: "Answer": 5 or Answer: 5
        r"['\"]?Answer['\"]?\s*:\s*(\d+)",  # "Answer": 5 or Answer: 5
    ]
    
    for pattern in answer_key_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            # Get the last match (most likely the final answer)
            extracted = matches[-1].strip()
            return normalize_answer(extracted)
    
    # SECOND PRIORITY: Look for answers already in parentheses like "(Purple)", "(A)", etc.
    # This pattern matches: ( followed by any content that doesn't include unmatched parentheses, then )
    # We look for patterns like "Answer: (Purple)" or "ANSWER: (Purple)" or just "(Purple)"
    answer_in_parens_patterns = [
        r"(?:Answer|ANSWER)[:\s]+\(([^)]+)\)",  # "Answer: (Purple)" or "ANSWER: (Purple)"
        r"\(([A-Z][^)]*)\)",                      # "(Purple)", "(Road bike)", "(A)" - capitalized
        r"\(([a-z][^)]*)\)",                      # "(purple)", "(small)" - lowercase
        r"\((\d+)\)",                             # "(2)", "(10)" - numbers
    ]
    
    for pattern in answer_in_parens_patterns:
        matches = re.findall(pattern, text)
        if matches:
            # Get the last match (most likely the final answer)
            extracted = matches[-1].strip()
            return normalize_answer(extracted)
    
    # Fallback: look for pattern like "(A)" or "(B)" etc. (single letters)
    matches = re.findall(r"\(([A-Z])\)", text)
    if matches:
        return normalize_answer(matches[-1])
    
    # Final fallback: return empty (extraction failed)
    return ""


def extract_prediction_from_output_fallback(file_content: str) -> str:
    """
    Fallback method to extract prediction from JSON file content using regex.
    This is used when JSON parsing fails, e.g., due to malformed base64 image data.
    Skips image blocks and only looks for text content.
    """
    # Strategy: Find all text blocks, prefer those in assistant messages
    # Look for patterns like: "type": "text", "text": "..." 
    # We'll search for text blocks that appear after "role": "assistant"
    
    # First, try to find text blocks in assistant messages
    # Pattern: look for assistant role, then find text blocks after it
    assistant_sections = list(re.finditer(r'"role"\s*:\s*"assistant"', file_content))
    
    if assistant_sections:
        # Get the last assistant section
        last_assistant_start = assistant_sections[-1].end()
        # Look for text blocks after this assistant role
        remaining_content = file_content[last_assistant_start:]
        # Find text blocks: "type": "text", "text": "..."
        text_pattern = r'"type"\s*:\s*"text"\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"'
        text_matches = re.findall(text_pattern, remaining_content, re.DOTALL)
        
        if text_matches:
            # Get the last text block from the last assistant message
            last_text = text_matches[-1]
            # Unescape JSON string (handle common escape sequences)
            text = last_text.replace('\\"', '"').replace('\\n', '\n').replace('\\t', '\t').replace('\\r', '\r').replace('\\\\', '\\')
            # Use improved extraction logic
            return extract_answer_from_text(text)
    
    # Fallback: just find any text blocks in the file
    text_pattern = r'"type"\s*:\s*"text"\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"'
    text_matches = re.findall(text_pattern, file_content, re.DOTALL)
    
    if text_matches:
        # Get the last text block
        last_text = text_matches[-1]
        text = last_text.replace('\\"', '"').replace('\\n', '\n').replace('\\t', '\t').replace('\\r', '\r').replace('\\\\', '\\')
        # Use improved extraction logic
        return extract_answer_from_text(text)
    
    return ""


def extract_prediction_from_output(output_path: str) -> str:
    """
    Extract the model's final choice from an output.json file produced by run_agent.

    Extraction strategy (in order):
    1. First tries JSON-based patterns like 'Answer': 'value' or "Answer": "value"
    2. Falls back to pattern matching for "(A)", "(B)", etc.
    3. Returns the full text as a final fallback
    
    Assumes the last assistant message contains a block of type "text" with the answer.
    
    If JSON parsing fails (e.g., due to malformed base64 image data), falls back
    to regex-based extraction that skips image blocks.
    """
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            messages = json.load(f)
    except json.JSONDecodeError as e:
        # JSON is malformed - try fallback method that extracts text using regex
        # This doesn't modify the file, just reads it and extracts text content
        print(f"Warning: JSON decode error in {output_path}, trying fallback extraction: {e}")
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                file_content = f.read()
            # Use regex fallback to extract text without parsing full JSON
            # This skips image blocks and only extracts text content
            result = extract_prediction_from_output_fallback(file_content)
            if result:
                print(f"  Fallback extraction succeeded for {os.path.basename(output_path)}")
            return result
        except Exception as fallback_error:
            print(f"  Fallback extraction also failed: {fallback_error}")
            return ""
    except IOError as e:
        # File can't be read - this will be treated as a failed extraction
        print(f"Warning: IO error reading {output_path}: {e}")
        return ""

    if not isinstance(messages, list) or not messages:
        return ""

    # Find the last assistant message
    last_assistant = None
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            last_assistant = msg
            break

    if not last_assistant:
        return ""

    content_blocks = last_assistant.get("content", [])
    for block in content_blocks:
        if block.get("type") == "text":
            text = block.get("text", "")
            # Use improved extraction logic that tries JSON-based patterns first,
            # then falls back to "(A)", "(B)" pattern matching
            result = extract_answer_from_text(text)
            if result:
                return result

    return ""


def is_extraction_failed(pred: str) -> bool:
    """
    Check if prediction extraction failed.
    
    Extraction is considered failed if:
    - pred is empty, OR
    - pred doesn't match expected format like "(purple)", "(A)", "(road bike)", "(2)", etc.
    
    For spatial457, answers can be:
    - Single letters: (a), (b), etc.
    - Words/phrases: (purple), (road bike), (small), etc.
    - Numbers: (2), (10), etc.
    All should be in lowercase parentheses.
    """
    if not pred:
        return True
    # Check if it matches the expected format: (content) where content is non-empty
    # and the whole thing is wrapped in parentheses
    return not bool(re.match(r"^\([^)]+\)$", pred))


def load_ground_truth(task_root: str, instance_name: str) -> str:
    """
    Load ground-truth answer for a given instance.

    For vision tasks like blink_depth, the ground truth is stored in
    tasks/<task_name>/processed/<instance_name>/request.json under the key 'answer'.
    """
    request_path = os.path.join(task_root, "processed", instance_name, "request.json")
    print(request_path)
    if not os.path.exists(request_path):
        print("FILE NOT FOUND: ", request_path)
        return ""
    try:
        with open(request_path, "r") as f:
            data = json.load(f)
        return data.get("answer", "").strip()
    except (json.JSONDecodeError, IOError) as e:
        print(f"Error reading {request_path}: {e}")
        return ""


def _instance_sort_key(instance_dir: str):
    """
    Sort instance directories by trailing numeric index (e.g., *_0, *_1, ...).
    Falls back to name-based ordering when no trailing number exists.
    """
    name = os.path.basename(instance_dir)
    match = re.search(r"_(\d+)$", name)
    if match:
        return (0, int(match.group(1)), name)
    return (1, name)


def evaluate_task(output_dir: str, evaluate_first_n: int = None) -> None:
    """
    Evaluate all instances in a given task output directory.

    Example:
        output_dir = agent/outputs/blink_depth

    This function:
      - Iterates over each instance subdirectory (e.g., val_Relative_Depth_1, ...).
      - Loads the model output from output.json and ground truth from the corresponding
        tasks directory.
      - Skips instances where prediction extraction fails (does not count them as failed).
      - Computes per-instance accuracy (0 or 1) and writes it as instance_accuracy.json
        inside each instance folder.
      - Aggregates overall accuracy over all evaluated instances and writes it as
        aggregate_accuracy.json in the task output_dir.
      - Prints the number of skipped samples at the end.
    """
    # Infer task name from the output directory name
    task_name = extract_task_from_output_dir(output_dir)
    # Find repo root relative to this script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))  # agent/
    repo_root = os.path.dirname(script_dir)  # VisualSketchpad/
    tasks_root = os.path.join(repo_root, "tasks", task_name)

    instance_dirs = sorted(
        (d for d in glob(os.path.join(output_dir, "*")) if os.path.isdir(d)),
        key=_instance_sort_key,
    )

    if evaluate_first_n is not None:
        instance_dirs = instance_dirs[:evaluate_first_n]

    if not instance_dirs:
        print(f"No instance directories found under {output_dir}")
        return

    total = 0
    correct = 0
    skipped_count = 0
    skipped_instances = []
    evaluated_instances = []
    per_instance_results = {}

    for inst_dir in instance_dirs:
        instance_name = os.path.basename(inst_dir)
        output_path = os.path.join(inst_dir, "output.json")
        if not os.path.exists(output_path):
            print(f"Warning: no output.json in {inst_dir}, skipping.")
            continue

        gt = load_ground_truth(tasks_root, instance_name)
        if gt == "":
            print(f"Warning: no ground truth found for {instance_name}, skipping.")
            continue

        pred = extract_prediction_from_output(output_path)
        extraction_failed = is_extraction_failed(pred)
        
        if extraction_failed:
            skipped_count += 1
            skipped_instances.append(instance_name)
            print(f"Warning: extraction failed for {instance_name} (prediction: {repr(pred)}), skipping.")
            continue
        
        is_correct = int(pred.lower() == gt.lower())
        total += 1
        correct += is_correct
        evaluated_instances.append(instance_name)

        per_instance_results[instance_name] = {
            "ground_truth": gt,
            "prediction": pred,
            "correct": bool(is_correct),
            "extraction_failed": False,
        }

        # Write per-instance accuracy file
        instance_result_path = os.path.join(inst_dir, "instance_accuracy.json")
        with open(instance_result_path, "w") as f:
            json.dump(per_instance_results[instance_name], f, indent=4)

    if total == 0:
        print(f"No evaluable instances found in {output_dir}")
        return

    aggregate = {
        "num_instances": total,
        "num_correct": correct,
        "accuracy": correct / total,
        "evaluated_instances": evaluated_instances,
        "num_skipped": skipped_count,
        "skipped_instances": skipped_instances,
    }

    aggregate_path = os.path.join(output_dir, "aggregate_accuracy.json")
    with open(aggregate_path, "w") as f:
        json.dump(aggregate, f, indent=4)

    print(
        f"Evaluated {total} instances in {output_dir}. "
        f"Accuracy: {aggregate['accuracy']:.4f} ({correct}/{total})"
    )
    
    if skipped_count > 0:
        print(f"\nSkipped {skipped_count} samples due to extraction failures.")
        print(f"Skipped instances: {', '.join(skipped_instances)}")
    else:
        print("\nAll predictions extracted successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="Compute per-instance and aggregate accuracy for a task output directory."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Path to the task output directory, e.g., agent/outputs/blink_depth",
    )
    parser.add_argument(
        "--evaluate-first-n",
        type=int,
        default=None,
        help="If set, only evaluate the first N instances (after sorting).",
    )
    args = parser.parse_args()

    if args.evaluate_first_n is not None and args.evaluate_first_n <= 0:
        raise ValueError("--evaluate-first-n must be a positive integer.")

    evaluate_task(args.output_dir, evaluate_first_n=args.evaluate_first_n)


if __name__ == "__main__":
    main()


