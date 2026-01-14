# context_memory_engine/overlay.py
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Optional, Dict, Any

from context_memory_engine.constants import JSON_FILE_PATH

_last: Optional[Dict[str, Any]] = None


def _atomic_write_json(path: str | Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)


def context_to_overlay(ctx: dict) -> None:
    out = {
        "notes": ctx.get("summary", ""),
        "notes2": ctx.get("notes2", ""),
        "tasks": ctx.get("tasks", []),
        "events": ctx.get("events", []),
    }

    global _last
    if _last == out:
        return
    _last = out

    _atomic_write_json(JSON_FILE_PATH, out)


def clear_context_to_overlay() -> None:
    global _last
    out = {"notes": "", "notes2": "", "tasks": [], "events": []}
    _last = out
    _atomic_write_json(JSON_FILE_PATH, out)
