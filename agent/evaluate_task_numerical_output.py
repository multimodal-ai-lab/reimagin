import argparse
import json
import os
import re
from glob import glob
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt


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


def extract_number_from_text(text: str, return_found_flag: bool = False):
    """
    Extract a numerical answer from text using multiple strategies:
    1. Look for content inside \boxed{}
    2. Look for "ANSWER: X" or "Answer: X" patterns
    
    Returns the extracted number as float, or 0.0 if no number found using these strategies.
    If return_found_flag is True, returns (number, found) tuple where found is a boolean.
    """
    # Strategy 1: Look for \boxed{...}
    boxed_pattern = r'\\boxed\{([^}]+)\}'
    boxed_matches = re.findall(boxed_pattern, text)
    if boxed_matches:
        # Try to extract number from the boxed content
        boxed_content = boxed_matches[-1]  # Take the last boxed
        # Look for a number in the boxed content
        number_matches = re.findall(r'-?\d+\.?\d*', boxed_content)
        if number_matches:
            try:
                number = float(number_matches[-1])  # Take the last number
                if return_found_flag:
                    return (number, True)
                return number
            except ValueError:
                pass
    
    # Strategy 2: Look for "ANSWER: X" or "Answer: X" patterns
    # Case-insensitive match, allowing for newlines/whitespace around it
    answer_pattern = r'(?i)answer\s*:\s*([^\n\r]+)'
    answer_matches = re.findall(answer_pattern, text)
    if answer_matches:
        # Get the last answer match (in case there are multiple)
        answer_content = answer_matches[-1].strip()
        # Look for a number in the answer content
        # This will catch "8" from "8\nTERMINATE" or just "8"
        number_matches = re.findall(r'-?\d+\.?\d*', answer_content)
        if number_matches:
            try:
                number = float(number_matches[0])  # Take the first number (the answer before TERMINATE or other text)
                if return_found_flag:
                    return (number, True)
                return number
            except ValueError:
                pass
    
    # If no extraction strategy worked, return 0.0
    if return_found_flag:
        return (0.0, False)
    return 0.0


def extract_prediction_from_output_fallback(file_content: str) -> str:
    """
    Fallback method to extract prediction from JSON file content using regex.
    This is used when JSON parsing fails, e.g., due to malformed base64 image data.
    Skips image blocks and only looks for text content.
    """
    # Strategy: Find all text blocks, prefer those in assistant messages
    assistant_sections = list(re.finditer(r'"role"\s*:\s*"assistant"', file_content))
    
    if assistant_sections:
        # Get the last assistant section
        last_assistant_start = assistant_sections[-1].end()
        remaining_content = file_content[last_assistant_start:]
        # Find text blocks: "type": "text", "text": "..."
        text_pattern = r'"type"\s*:\s*"text"\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"'
        text_matches = re.findall(text_pattern, remaining_content, re.DOTALL)
        
        if text_matches:
            # Get the last text block from the last assistant message
            last_text = text_matches[-1]
            # Unescape JSON string
            text = last_text.replace('\\"', '"').replace('\\n', '\n').replace('\\t', '\t').replace('\\r', '\r').replace('\\\\', '\\')
            # Try to extract number
            number = extract_number_from_text(text)
            if number is not None:
                return str(number)
            return text.strip()
    
    # Fallback: just find any text blocks in the file
    text_pattern = r'"type"\s*:\s*"text"\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"'
    text_matches = re.findall(text_pattern, file_content, re.DOTALL)
    
    if text_matches:
        # Get the last text block
        last_text = text_matches[-1]
        text = last_text.replace('\\"', '"').replace('\\n', '\n').replace('\\t', '\t').replace('\\r', '\r').replace('\\\\', '\\')
        number = extract_number_from_text(text)
        if number is not None:
            return str(number)
        return text.strip()
    
    return ""


def extract_prediction_from_output(output_path: str, return_found_flag: bool = False):
    """
    Extract the model's numerical answer from an output.json file produced by run_agent.
    
    Looks for numbers in \boxed{} or parentheses.
    If no number is found using these strategies, returns 0.0.
    
    Returns the extracted number as float, or None if extraction fails (e.g., file errors).
    If return_found_flag is True, returns (number, found) tuple where found indicates if a number was actually found.
    """
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            messages = json.load(f)
    except json.JSONDecodeError as e:
        # JSON is malformed - try fallback method
        print(f"Warning: JSON decode error in {output_path}, trying fallback extraction: {e}")
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                file_content = f.read()
            result_str = extract_prediction_from_output_fallback(file_content)
            if result_str:
                try:
                    number = float(result_str)
                    print(f"  Fallback extraction succeeded for {os.path.basename(output_path)}: {number}")
                    if return_found_flag:
                        return (number, True)
                    return number
                except ValueError:
                    # Try to extract number from the string
                    if return_found_flag:
                        number, found = extract_number_from_text(result_str, return_found_flag=True)
                        if found:
                            print(f"  Fallback extraction succeeded for {os.path.basename(output_path)}: {number}")
                            return (number, found)
                        return (0.0, False)
                    else:
                        number = extract_number_from_text(result_str)
                        if number != 0.0:  # Only print if we found a non-zero number
                            print(f"  Fallback extraction succeeded for {os.path.basename(output_path)}: {number}")
                        return number
            if return_found_flag:
                return (None, False)
            return None
        except Exception as fallback_error:
            print(f"  Fallback extraction also failed: {fallback_error}")
            return None
    except IOError as e:
        print(f"Warning: IO error reading {output_path}: {e}")
        return None

    if not isinstance(messages, list) or not messages:
        return None

    # Find the last assistant message
    last_assistant = None
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            last_assistant = msg
            break

    if not last_assistant:
        return None

    content_blocks = last_assistant.get("content", [])
    for block in content_blocks:
        if block.get("type") == "text":
            text = block.get("text", "")
            if return_found_flag:
                number, found = extract_number_from_text(text, return_found_flag=True)
                if found:
                    return (number, found)
                # If not found in this block, continue to next block to see if another block has a number
            else:
                number = extract_number_from_text(text)
                # Only return if we found a non-zero number (indicating we actually found something)
                # For 0.0, we can't tell if it's the actual answer or default, so we continue checking
                if number != 0.0:
                    return number
    
    # No text blocks found or no number was found in any block
    if return_found_flag:
        return (0.0, False)
    # If return_found_flag is False, return 0.0 as default (can't distinguish from actual 0 answer)
    return 0.0


def parse_ground_truth(gt_str: str) -> float:
    """
    Parse ground truth answer string into a float.
    
    Handles numbers in parentheses like "(3)" or "(3.14)", as well as plain numbers.
    
    Returns the parsed number, or None if parsing fails.
    """
    if not gt_str:
        return None
    
    gt_str = gt_str.strip()
    
    # If the string is wrapped in parentheses, extract the content first
    # This handles cases like "(3)" or " (42) "
    if gt_str.startswith('(') and gt_str.endswith(')'):
        content = gt_str[1:-1].strip()
        try:
            return float(content)
        except ValueError:
            # If the content isn't a direct number, try extracting from it
            number = extract_number_from_text(content)
            if number is not None:
                return number
    
    # Try direct conversion
    try:
        return float(gt_str)
    except ValueError:
        pass
    
    # Try to extract number from string (similar to prediction extraction)
    # This handles cases like "answer: (3)" or other formats
    number = extract_number_from_text(gt_str)
    return number


def load_ground_truth(task_root: str, instance_name: str) -> float:
    """
    Load ground-truth numerical answer for a given instance.
    
    The ground truth is stored in tasks/<task_name>/processed/<instance_name>/request.json 
    under the key 'answer'.
    """
    request_path = os.path.join(task_root, "processed", instance_name, "request.json")
    if not os.path.exists(request_path):
        print(f"FILE NOT FOUND: {request_path}")
        return None
    try:
        with open(request_path, "r") as f:
            data = json.load(f)
        answer = data.get("answer", "")
        # Handle case where answer might be int, float, or string
        if isinstance(answer, (int, float)):
            answer_str = str(answer)
        else:
            answer_str = str(answer).strip() if answer else ""
        return parse_ground_truth(answer_str)
    except (json.JSONDecodeError, IOError) as e:
        print(f"Error reading {request_path}: {e}")
        return None


def compute_smape_term(actual: float, predicted: float) -> float:
    """
    Compute a single sMAPE term: |y_i - ŷ_i| / (|y_i| + |ŷ_i|)
    
    The result is capped at 100% (1.0) per term as per the definition.
    
    Args:
        actual: Actual value (y_i)
        predicted: Predicted value (ŷ_i)
    
    Returns:
        sMAPE term value (between 0 and 1.0, representing 0% to 100%)
    """
    numerator = abs(actual - predicted)
    denominator = abs(actual) + abs(predicted)
    
    if denominator == 0:
        # Both actual and predicted are 0, perfect match
        return 0.0
    
    term = numerator / denominator
    # Cap at 100% (1.0)
    return min(term, 1.0)


def evaluate_task(output_dir: str, metric: str = "absolute-error") -> None:
    """
    Evaluate all instances in a given task output directory with numerical answers.
    
    Computes error metrics between predictions and ground truth based on the selected metric.
    Supports three metrics:
    - 'absolute-error': Mean Absolute Error (MAE)
    - 'smape': Symmetric Mean Absolute Percentage Error, defined as:
        100 * (1/n) * Σ [ |y_i - ŷ_i| / (|y_i| + |ŷ_i|) ]
      where each term is capped at 100%
    - 'exact-match': Accuracy metric (1 if prediction exactly matches ground truth, 0 otherwise)
    
    Example:
        output_dir = agent/outputs/geometry
    
    This function:
      - Iterates over each instance subdirectory.
      - Loads the model output from output.json and ground truth from the corresponding
        tasks directory.
      - Computes per-instance error and writes it as instance_accuracy.json
        inside each instance folder.
      - Aggregates overall metrics (mean error, min, max) and writes it as
        aggregate_accuracy.json in the task output_dir.
    
    Args:
        output_dir: Path to the task output directory
        metric: Metric to use ('absolute-error', 'smape', or 'exact-match')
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
    skipped_count = 0
    skipped_instances = []  # Instances that were skipped (extraction failures, missing files, or no answer found)
    errors = []  # Will contain absolute errors or sMAPE terms depending on metric
    per_instance_results = {}

    for inst_dir in instance_dirs:
        instance_name = os.path.basename(inst_dir)
        output_path = os.path.join(inst_dir, "output.json")
        if not os.path.exists(output_path):
            print(f"Warning: no output.json in {inst_dir}, skipping.")
            skipped_count += 1
            skipped_instances.append(instance_name)
            continue

        gt = load_ground_truth(tasks_root, instance_name)
        if gt is None:
            print(f"Warning: no valid ground truth found for {instance_name}, skipping.")
            skipped_count += 1
            skipped_instances.append(instance_name)
            continue

        pred_result = extract_prediction_from_output(output_path, return_found_flag=True)
        
        if pred_result is None or (isinstance(pred_result, tuple) and pred_result[0] is None):
            pred = None
            pred_found = False
        elif isinstance(pred_result, tuple):
            pred, pred_found = pred_result
        else:
            # Backward compatibility (shouldn't happen with return_found_flag=True)
            pred = pred_result
            pred_found = True
        
        if pred is None:
            # Extraction failed - skip this instance entirely
            print(f"Warning: extraction failed for {instance_name}, skipping.")
            skipped_count += 1
            skipped_instances.append(instance_name)
            continue
        
        # Skip if 0.0 was assigned because no answer was found
        if pred == 0.0 and not pred_found:
            print(f"Warning: no answer found for {instance_name}, skipping (0.0 was assigned).")
            skipped_count += 1
            skipped_instances.append(instance_name)
            continue
        
        # Compute error/score based on selected metric
        if metric == "smape":
            error = compute_smape_term(gt, pred)
            error_key = "smape"
        elif metric == "exact-match":
            error = 1.0 if pred == gt else 0.0
            error_key = "correct"
        else:  # absolute-error
            error = abs(pred - gt)
            error_key = "absolute_error"
        
        errors.append(error)
        total += 1

        per_instance_results[instance_name] = {
            "ground_truth": gt,
            "prediction": pred,
            error_key: error,
            "extraction_failed": False,
        }

        # Write per-instance result file
        instance_result_path = os.path.join(inst_dir, "instance_accuracy.json")
        with open(instance_result_path, "w") as f:
            json.dump(per_instance_results[instance_name], f, indent=4)

    if total == 0:
        print(f"No evaluable instances found in {output_dir}")
        return

    # Compute aggregate statistics
    if metric == "smape":
        # sMAPE = 100 * mean of individual terms
        mean_error = (sum(errors) / len(errors) * 100) if errors else None
        min_error = (min(errors) * 100) if errors else None
        max_error = (max(errors) * 100) if errors else None
        metric_name = "sMAPE"
        metric_key = "smape"
    elif metric == "exact-match":
        # Accuracy is the mean of correct (1) / incorrect (0) values
        mean_error = (sum(errors) / len(errors)) if errors else None
        min_error = min(errors) if errors else None
        max_error = max(errors) if errors else None
        metric_name = "Accuracy"
        metric_key = "accuracy"
    else:  # absolute-error
        mean_error = sum(errors) / len(errors) if errors else None
        min_error = min(errors) if errors else None
        max_error = max(errors) if errors else None
        metric_name = "Mean Absolute Error"
        metric_key = "mean_absolute_error"
    
    aggregate = {
        "metric": metric,
        "num_instances": total,
        "num_skipped": skipped_count,
        "skipped_instances": skipped_instances,
    }
    
    if metric == "smape":
        aggregate.update({
            "smape": mean_error,
            "min_smape": min_error,
            "max_smape": max_error,
        })
    elif metric == "exact-match":
        aggregate.update({
            "accuracy": mean_error,
            "num_correct": int(sum(errors)) if errors else 0,
            "num_incorrect": total - int(sum(errors)) if errors else 0,
        })
    else:
        aggregate.update({
            "mean_absolute_error": mean_error,
            "min_absolute_error": min_error,
            "max_absolute_error": max_error,
        })

    aggregate_path = os.path.join(output_dir, "aggregate_accuracy.json")
    with open(aggregate_path, "w") as f:
        json.dump(aggregate, f, indent=4)

    # Create histogram of instance-specific metrics
    if errors:
        plt.figure(figsize=(10, 6))
        
        if metric == "smape":
            # Convert to percentages for display
            plot_values = [e * 100 for e in errors]
            xlabel = "sMAPE (%)"
            title = f"Distribution of sMAPE across {total} instances\nMean: {mean_error:.4f}%"
            bins = 'auto'
        elif metric == "exact-match":
            plot_values = errors
            xlabel = "Correct (1) / Incorrect (0)"
            title = f"Distribution of Exact Match across {total} instances\nAccuracy: {mean_error:.4f} ({int(sum(errors))}/{total})"
            # For exact-match, use discrete bins (0 and 1)
            bins = [-0.5, 0.5, 1.5]
        else:  # absolute-error
            plot_values = errors
            xlabel = "Absolute Error"
            title = f"Distribution of Absolute Error across {total} instances\nMean: {mean_error:.6f}"
            bins = 'auto'
        
        # Create histogram
        if metric == "exact-match":
            plt.hist(plot_values, bins=bins, edgecolor='black', alpha=0.7, rwidth=0.8)
            plt.xticks([0, 1], ['Incorrect (0)', 'Correct (1)'])
        else:
            plt.hist(plot_values, bins=bins, edgecolor='black', alpha=0.7)
        
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel("Number of Instances", fontsize=12)
        plt.title(title, fontsize=13, fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        
        # Save histogram
        histogram_path = os.path.join(output_dir, f"histogram_{metric.replace('-', '_')}.png")
        plt.savefig(histogram_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Histogram saved to: {histogram_path}")

    print(
        f"Evaluated {total} instances in {output_dir}."
    )
    
    if mean_error is not None:
        if metric == "smape":
            print(f"sMAPE: {mean_error:.6f}%")
            print(f"Min sMAPE: {min_error:.6f}%")
            print(f"Max sMAPE: {max_error:.6f}%")
        elif metric == "exact-match":
            num_correct = int(sum(errors)) if errors else 0
            print(f"Accuracy: {mean_error:.6f} ({num_correct}/{total})")
        else:
            print(f"Mean Absolute Error: {mean_error:.6f}")
            print(f"Min Absolute Error: {min_error:.6f}")
            print(f"Max Absolute Error: {max_error:.6f}")
    
    if skipped_count > 0:
        print(
            f"\nSkipped instances: {skipped_count} instances (not included in evaluation)"
        )
        print(f"Skipped instances: {', '.join(skipped_instances)}")


def main():
    parser = argparse.ArgumentParser(
        description="Compute per-instance and aggregate error metrics for numerical task outputs."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Path to the task output directory, e.g., agent/outputs/geometry",
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=["absolute-error", "smape", "exact-match"],
        default="absolute-error",
        help="Metric to use for evaluation: 'absolute-error' (mean absolute error), 'smape' (symmetric mean absolute percentage error), or 'exact-match' (accuracy: 1 if exact match, 0 otherwise)",
    )
    args = parser.parse_args()

    evaluate_task(args.output_dir, metric=args.metric)


if __name__ == "__main__":
    main()

