# context_memory_engine/overlay.py
from __future__ import annotations
import os
import tempfile
from pathlib import Path
from typing import Optional

TEXT_PATH_PI = "/home/rekall/Desktop/text.txt"
TEXT_PATH_LOCAL = "/Users/nehanmohammed/Desktop/text.txt"


def _text_path() -> Path:
    """
    Prefer Pi path if its directory exists, otherwise local.
    Safe under multiprocessing and cross-platform.
    """
    if os.path.exists(os.path.dirname(TEXT_PATH_PI)):
        return Path(TEXT_PATH_PI)
    return Path(TEXT_PATH_LOCAL)

def _atomic_write_text(path: Path, text: str) -> None:
    dir_ = path.parent
    dir_.mkdir(parents=True, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(
        dir=dir_,
        prefix=".text.",
        suffix=".txt"
    )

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

def context_to_overlay(ctx: dict) -> None:
    """
    Write human-readable context to overlay text file.
    Only updates if content changed.
    """
    parts = []

    if ctx.get("summary"):
        parts.append(f"Notes:\n{ctx['summary']}")

    if ctx.get("notes2"):
        parts.append(f"\nMore Notes:\n{ctx['notes2']}")

    if ctx.get("tasks"):
        parts.append("\nTasks:")
        for t in ctx["tasks"]:
            parts.append(f"- {t}")

    if ctx.get("events"):
        parts.append("\nEvents:")
        for e in ctx["events"]:
            parts.append(f"- {e}")

    text = "\n".join(parts).strip()

    global _last
    if _last == text:
        return
    _last = text
    text = f"Recording ... \n ======================================== \n\n {text}"

    _atomic_write_text(_text_path(), text)


def clear_context_to_overlay() -> None:
    global _last
    out = {"notes": "", "notes2": "", "tasks": [], "events": []}
    _last = out
    _atomic_write_text(_text_path(), "")
