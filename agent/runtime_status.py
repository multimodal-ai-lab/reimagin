import json
import os
import tempfile
import time
import traceback
from collections import deque

try:
    from utils import sanitize_for_json
except ImportError:
    def sanitize_for_json(value):
        return repr(value), [{
            "path": "<root>",
            "kind": "repr_fallback",
            "type": type(value).__name__,
            "repr": repr(value),
        }]


STATUS_PATH_ENV = "SKETCHPAD_RUNTIME_STATUS_PATH"
EVENTS_PATH_ENV = "SKETCHPAD_RUNTIME_EVENTS_PATH"
DEFAULT_STATUS_BASENAME = "runtime_status.json"
DEFAULT_EVENTS_BASENAME = "runtime_events.jsonl"
DEFAULT_GENERATE_IMAGE_EVENTS_BASENAME = "generate_image_attempts.jsonl"
MAX_PREVIEW_CHARS = 400
MAX_COLLECTION_ITEMS = 20


def preview_text(value, max_chars=MAX_PREVIEW_CHARS):
    if value is None:
        return None
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _sanitize(value, depth=0):
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return preview_text(value)
    if depth >= 3:
        return preview_text(repr(value))
    if isinstance(value, dict):
        items = list(value.items())
        sanitized = {
            str(key): _sanitize(val, depth=depth + 1)
            for key, val in items[:MAX_COLLECTION_ITEMS]
        }
        if len(items) > MAX_COLLECTION_ITEMS:
            sanitized["__truncated_items__"] = len(items) - MAX_COLLECTION_ITEMS
        return sanitized
    if isinstance(value, (list, tuple)):
        values = [
            _sanitize(item, depth=depth + 1)
            for item in list(value)[:MAX_COLLECTION_ITEMS]
        ]
        if len(value) > MAX_COLLECTION_ITEMS:
            values.append({"__truncated_items__": len(value) - MAX_COLLECTION_ITEMS})
        return values
    return preview_text(repr(value))


def get_runtime_paths(task_directory=None):
    if task_directory:
        return {
            "status_path": os.path.join(task_directory, DEFAULT_STATUS_BASENAME),
            "events_path": os.path.join(task_directory, DEFAULT_EVENTS_BASENAME),
        }
    return {
        "status_path": os.getenv(STATUS_PATH_ENV),
        "events_path": os.getenv(EVENTS_PATH_ENV),
    }


def configure_runtime_status(task_directory=None, status_path=None, events_path=None):
    if task_directory:
        status_path = status_path or os.path.join(task_directory, DEFAULT_STATUS_BASENAME)
        events_path = events_path or os.path.join(task_directory, DEFAULT_EVENTS_BASENAME)
    elif status_path is None or events_path is None:
        resolved = get_runtime_paths()
        status_path = status_path or resolved["status_path"]
        events_path = events_path or resolved["events_path"]

    if status_path:
        os.makedirs(os.path.dirname(status_path), exist_ok=True)
        os.environ[STATUS_PATH_ENV] = status_path
    if events_path:
        os.makedirs(os.path.dirname(events_path), exist_ok=True)
        os.environ[EVENTS_PATH_ENV] = events_path
    return {
        "status_path": status_path,
        "events_path": events_path,
    }


def _write_json_atomic(path, payload):
    if not path:
        return
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".runtime_status.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            try:
                json.dump(payload, f, indent=2, sort_keys=True)
            except (TypeError, ValueError):
                serialization_traceback = traceback.format_exc()
                safe_payload, issues = sanitize_for_json(payload)
                f.seek(0)
                f.truncate()
                json.dump(safe_payload, f, indent=2, sort_keys=True, ensure_ascii=False)
        os.replace(tmp_path, path)
        if 'serialization_traceback' in locals():
            base, _ = os.path.splitext(path)
            debug_json_path = f"{base}.serialization_debug.json"
            debug_txt_path = f"{base}.serialization_error.txt"
            debug_payload = {
                "path": path,
                "error": serialization_traceback,
                "payload_type": f"{type(payload).__module__}.{type(payload).__qualname__}",
                "issue_count": len(issues),
                "issues": issues,
                "sanitized_output_written": True,
            }
            _write_json_atomic(debug_json_path, debug_payload)
            lines = [
                f"Serialization fallback triggered for: {path}",
                "",
                serialization_traceback.rstrip(),
                "",
                f"Sanitized output written to: {path}",
                f"Debug JSON written to: {debug_json_path}",
                f"Issue count: {len(issues)}",
                "",
                "Issues:",
            ]
            if issues:
                for issue in issues:
                    lines.append(
                        f"- {issue.get('path')}: {issue.get('kind')} "
                        f"[{issue.get('type')}] {issue.get('repr')}"
                    )
            else:
                lines.append("- No coercion issues were recorded during sanitization.")
            _write_text_atomic(debug_txt_path, "\n".join(lines) + "\n")
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def _write_text_atomic(path, text):
    if not path:
        return
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".runtime_status.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_path, path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def write_artifact(filename, payload=None, text=None):
    paths = get_runtime_paths()
    base_path = paths.get("status_path") or paths.get("events_path")
    if not base_path:
        return None
    artifact_dir = os.path.dirname(base_path)
    artifact_path = os.path.join(artifact_dir, filename)
    if payload is not None:
        _write_json_atomic(artifact_path, payload)
    else:
        _write_text_atomic(artifact_path, text or "")
    return artifact_path


def write_status(phase, **fields):
    path = get_runtime_paths()["status_path"]
    if not path:
        return None
    record = {
        "phase": phase,
        "updated_at": time.time(),
        "pid": os.getpid(),
    }
    record.update({key: _sanitize(value) for key, value in fields.items()})
    _write_json_atomic(path, record)
    return record


def append_event(event, **fields):
    path = get_runtime_paths()["events_path"]
    if not path:
        return None
    record = {
        "event": event,
        "timestamp": time.time(),
        "pid": os.getpid(),
    }
    record.update({key: _sanitize(value) for key, value in fields.items()})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def _tail_jsonl(path, max_events):
    if not path or not os.path.exists(path):
        return []
    lines = deque(maxlen=max_events)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:
                lines.append({"raw": preview_text(line)})
    return list(lines)


def read_status_snapshot(task_directory=None, max_events=20):
    paths = get_runtime_paths(task_directory=task_directory)
    status_path = paths["status_path"]
    events_path = paths["events_path"]

    status = None
    if status_path and os.path.exists(status_path):
        try:
            with open(status_path, "r", encoding="utf-8") as f:
                status = json.load(f)
        except Exception as exc:
            status = {"read_error": preview_text(exc)}

    recent_events = _tail_jsonl(events_path, max_events=max_events)

    generate_image_attempts_path = None
    recent_generate_image_events = []
    if task_directory:
        candidate = os.path.join(task_directory, DEFAULT_GENERATE_IMAGE_EVENTS_BASENAME)
        if os.path.exists(candidate):
            generate_image_attempts_path = candidate
            recent_generate_image_events = _tail_jsonl(
                candidate,
                max_events=min(max_events, 10),
            )

    if not any([status, recent_events, recent_generate_image_events]):
        return None

    return {
        "status_path": status_path,
        "events_path": events_path,
        "status": status,
        "recent_events": recent_events,
        "generate_image_attempts_log_path": generate_image_attempts_path,
        "recent_generate_image_events": recent_generate_image_events,
    }
