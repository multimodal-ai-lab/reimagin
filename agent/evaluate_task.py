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


def extract_answer_from_text(text: str) -> str:
    """
    Extract answer from text using multiple patterns.
    First tries JSON-based patterns (like 'Answer': 'value'), then falls back
    to pattern matching for "(A)", "(B)", etc.
    
    This function is based on the extraction logic from evaluate_gemini.py.
    """
    if not text:
        return ""
    
    # First, try JSON-based answer extraction patterns
    # These patterns look for structured answers like 'Answer': 'value' or "Answer": "value"
    json_patterns = [
        r"['\"]Answer['\"]:\s*['\"]([^'\"]+)['\"]",  # 'Answer': 'value' or "Answer": "value"
        r"Answer['\"]:\s*['\"]([^'\"]+)['\"]",        # Answer': 'value'
        r"['\"]Answer['\"]:\s*(\d+)",                  # 'Answer': 5 (for numeric answers)
        r'Answer\s*:\s*["\']([A-Za-z0-9]+)["\']',    # Answer: "BDCA" or Answer: 'BDCA'
    ]
    
    for pattern in json_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            extracted = match.group(1).strip()
            # If the extracted answer is a single letter, format it as "(X)"
            if re.match(r"^[A-Z]$", extracted, re.IGNORECASE):
                return f"({extracted.upper()})"
            return extracted
    
    # Look for plain "Answer: X" patterns (e.g., "Answer: A", "ANSWER: 4", "Answer: DBAC")
    answer_colon_patterns = [
        r"(?:ANSWER|Answer)\s*:\s*\(([A-Z]{2,})\)", # Answer: (CBDA) (multi-letter in parens)
        r"(?:ANSWER|Answer)\s*:\s*\(([A-Z])\)",      # Answer: (A) (single letter in parens)
        r"(?:ANSWER|Answer)\s*:\s*([A-Z]{2,})\b",    # Answer: DBAC (multi-letter sequence)
        r"(?:ANSWER|Answer)\s*:\s*([A-Z])\b",         # Answer: A  (single letter)
        r"(?:ANSWER|Answer)\s*:\s*(\d+)\b",            # Answer: 4  (number)
    ]
    for pattern in answer_colon_patterns:
        match = re.search(pattern, text)
        if match:
            extracted = match.group(1).strip()
            if re.match(r"^[A-Z]$", extracted, re.IGNORECASE):
                return f"({extracted.upper()})"
            return extracted

    # Look for "Choice X" patterns (e.g., "ANSWER: Choice 4" or "(Choice 4)")
    choice_patterns = [
        r"(?:ANSWER|Answer)\s*:\s*Choice\s+(\d+)",  # ANSWER: Choice 4 or Answer: Choice 4
        r"\(Choice\s+(\d+)\)",                        # (Choice 4)
        r"Choice\s+(\d+)",                            # Choice 4
    ]
    for pattern in choice_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            # Extract just the number
            return match.group(1)
    
    # Look for "the answer is X" prose patterns (e.g. "So the answer is B. TERMINATE")
    prose_patterns = [
        r"[Tt]he\s+answer\s+is\s+([A-Z])\b",   # "the answer is B"
        r"[Aa]nswer\s+is\s+([A-Z])\b",          # "answer is B"
    ]
    for pattern in prose_patterns:
        match = re.search(pattern, text)
        if match:
            return f"({match.group(1).upper()})"

    # Fallback: look for pattern like "(A)" or "(B)" etc.
    matches = re.findall(r"\(([A-Z])\)", text)
    if matches:
        return f"({matches[-1]})"
    
    # Final fallback: return the full text (stripped)
    return text.strip()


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


def normalize_answer(answer: str) -> str:
    """
    Remove surrounding parentheses from answer for comparison.
    E.g., "(A)" -> "A", "A" -> "A"
    """
    if answer.startswith("(") and answer.endswith(")"):
        return answer[1:-1]
    return answer


def is_extraction_failed(pred: str) -> bool:
    """
    Check if prediction extraction failed.
    
    Extraction is considered failed if:
    - pred is empty, OR
    - pred doesn't match expected format like "(A)", "(B)", "A", "B", "4", etc.
    """
    if not pred:
        return True
    # Check if it matches the expected format: (X) or X where X is a letter, multi-letter sequence, or number
    return not bool(re.match(r"^\(?([A-Z]+|\d+)\)?$", pred, re.IGNORECASE))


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
        raw = data.get("answer", "").strip()
        # If the stored answer contains embedded patterns like 'Answer: "BDCA"', extract cleanly
        extracted = extract_answer_from_text(raw)
        return extracted if extracted else raw
    except (json.JSONDecodeError, IOError) as e:
        print(f"Error reading {request_path}: {e}")
        return ""


def evaluate_task(output_dir: str) -> None:
    """
    Evaluate all instances in a given task output directory.

    Example:
        output_dir = agent/outputs/blink_depth

    This function:
      - Iterates over each instance subdirectory (e.g., val_Relative_Depth_1, ...).
      - Loads the model output from output.json and ground truth from the corresponding
        tasks directory.
      - Computes per-instance accuracy (0 or 1) and writes it as instance_accuracy.json
        inside each instance folder.
      - Aggregates overall accuracy over all evaluated instances and writes it as
        aggregate_accuracy.json in the task output_dir.
    """
    # Infer task name from the output directory name
    task_name = extract_task_from_output_dir(output_dir)
    # Find repo root relative to this script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))  # agent/
    repo_root = os.path.dirname(script_dir)  # VisualSketchpad/
    tasks_root = os.path.join(repo_root, "tasks", task_name)

    instance_dirs = sorted(
        d for d in glob(os.path.join(output_dir, "*")) if os.path.isdir(d)
    )

    if not instance_dirs:
        print(f"No instance directories found under {output_dir}")
        return

    total = 0
    correct = 0
    extraction_failed_count = 0
    extraction_failed_instances = []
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
            extraction_failed_count += 1
            extraction_failed_instances.append(instance_name)
            print(f"Warning: extraction failed for {instance_name} (prediction: {repr(pred)})")
        
        # Normalize answers by removing parentheses before comparison
        is_correct = int(normalize_answer(pred) == normalize_answer(gt))
        total += 1
        correct += is_correct

        per_instance_results[instance_name] = {
            "ground_truth": gt,
            "prediction": pred,
            "correct": bool(is_correct),
            "extraction_failed": extraction_failed,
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
        "num_extraction_failed": extraction_failed_count,
        "extraction_failed_instances": extraction_failed_instances,
    }

    aggregate_path = os.path.join(output_dir, "aggregate_accuracy.json")
    with open(aggregate_path, "w") as f:
        json.dump(aggregate, f, indent=4)

    print(
        f"Evaluated {total} instances in {output_dir}. "
        f"Accuracy: {aggregate['accuracy']:.4f} ({correct}/{total})"
    )
    
    if extraction_failed_count > 0:
        print(
            f"\nExtraction failures: {extraction_failed_count}/{total} instances "
            f"({extraction_failed_count/total*100:.1f}%)"
        )
        print(f"Failed instances: {', '.join(extraction_failed_instances)}")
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
    args = parser.parse_args()

    evaluate_task(args.output_dir)


if __name__ == "__main__":
    main()


