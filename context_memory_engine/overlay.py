# context_memory_engine/overlay.py
from __future__ import annotations
import os
import tempfile
from pathlib import Path
from typing import Optional, Any

TEXT_PATH_PI = "/home/rekall/Desktop/text.txt"
TEXT_PATH_LOCAL = "/Users/nehanmohammed/Desktop/text.txt"

def _text_path():
    if os.path.exists(os.path.dirname(TEXT_PATH_PI)):
        return Path(TEXT_PATH_PI)
    return Path(TEXT_PATH_LOCAL)


def _atomic_write_text(path, text):
    dir_ = path.parent
    dir_.mkdir(parents=True, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(dir=dir_, prefix=".text.", suffix=".txt")

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)  # atomic on POSIX
    except Exception:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        raise


_last: Optional[str] = None


def _deadline_is_none(v):
    if v is None:
        return True
    if isinstance(v, str) and v.strip().lower() in {"", "none", "null"}:
        return True
    return False


def _render_overlay_item(item):
    if isinstance(item, str):
        return item.strip() or None

    if isinstance(item, dict):
        if _deadline_is_none(item.get("deadline")):
            return None

        text = (item.get("text") or item.get("title") or item.get("name") or "").strip()
        if not text:
            return None
        return text
    s = str(item).strip()
    return s or None


def context_to_overlay(ctx, print_recording):
    parts: list[str] = []

    if ctx.get("summary"):
        parts.append(f"Notes:\n{ctx['summary']}")

    if ctx.get("notes2"):
        parts.append(f"\nMore Notes:\n{ctx['notes2']}")

    task_lines: list[str] = []
    for t in ctx.get("tasks", []) or []:
        rendered = _render_overlay_item(t)
        if rendered is not None:
            task_lines.append(f"- {rendered}")
    if task_lines:
        parts.append("\nTasks:")
        parts.extend(task_lines)

    event_lines: list[str] = []
    for e in ctx.get("events", []) or []:
        rendered = _render_overlay_item(e)
        if rendered is not None:
            event_lines.append(f"- {rendered}")
    if event_lines:
        parts.append("\nEvents:")
        parts.extend(event_lines)

    if print_recording:
        text = "Recording...\n -----------------------------\n"
    else:
        text = ""
    if parts:
        text += "".join(parts).strip()

    global _last
    if _last == text:
        return
    _last = text

    _atomic_write_text(_text_path(), text)


def clear_context_to_overlay():
    global _last
    _last = None
    _atomic_write_text(_text_path(), "")

def status_to_overlay(status):
    text = (status or "").strip()

    global _last
    if _last == text:
        return
    _last = text

    _atomic_write_text(_text_path(), text)
