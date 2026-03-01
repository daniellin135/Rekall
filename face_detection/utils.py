import os
import tempfile
from typing import Any, Dict, List, Optional

import cv2

# Pick prompt path based on environment (Pi vs local)
TEXT_PATH_PI = "/home/rekall/Desktop/text.txt"
TEXT_PATH_LOCAL = "/Users/nehanmohammed/Desktop/text.txt"

def text_path() -> str:
    # Prefer Pi path if its directory exists, otherwise local
    if os.path.exists(os.path.dirname(TEXT_PATH_PI)):
        return TEXT_PATH_PI
    return TEXT_PATH_LOCAL

def atomic_text_write(path: str, text: str) -> None:
    """
    Atomic overwrite (safe for readers).
    Writes to a temp file then os.replace.
    """
    dir_ = os.path.dirname(path) or "."
    os.makedirs(dir_, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(dir=dir_, prefix=".text.", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_path, path)  # atomic on POSIX
    except Exception:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        raise

# Enrollment prompt UI
def send_enroll_prompt() -> None:
    msg = "Would you like to enroll this unknown user? Press button if YES"
    atomic_text_write(text_path(), msg + "\n")
    # print(msg)

def clear_enroll_prompt() -> None:
    atomic_text_write(text_path(), "")

# Document status + QA overlay
def write_doc_status(msg: str) -> None:
    """
    Overwrites the text file with a short status like:
      "Reading document…"
    Use this while waiting for LLM.
    """
    if not msg:
        return
    atomic_text_write(text_path(), msg.strip() + "\n")

def write_qa_to_text_file(
    qa: List[Dict[str, Any]],
    max_qa: int = 5,
    empty_message: Optional[str] = "No questions found.",
) -> None:
    """
    Overwrites the same text file used by enroll prompts, but with QA only.
    Writes:
      Q1: ...
      A1: ...
      (blank line)
      Q2: ...
      A2: ...
    """
    if not qa:
        # If you *don't* want to overwrite when empty, set empty_message=None
        if empty_message is None:
            return
        atomic_text_write(text_path(), empty_message.strip() + "\n")
        return

    lines: List[str] = []
    n = 0

    for item in qa:
        if n >= max_qa:
            break

        q = (item.get("question") or "").strip()
        a = (item.get("answer") or "").strip()
        if not (q or a):
            continue

        # make it display-friendly (single-line)
        q = " ".join(q.split())
        a = " ".join(a.split())

        n += 1
        if q:
            lines.append(f"Q{n}: {q}")
        if a:
            lines.append(f"A{n}: {a}")
        lines.append("")

    out = "\n".join(lines).strip()
    if not out:
        out = (empty_message or "").strip()

    if out:
        atomic_text_write(text_path(), out + "\n")

# Image helpers
def crop_with_padding(frame, box, pad=0.35):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box

    # Ensure proper ordering
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))

    bw, bh = (x2 - x1), (y2 - y1)

    px = int(bw * pad)
    py = int(bh * pad)

    x1p = max(0, x1 - px)
    y1p = max(0, y1 - py)
    x2p = min(w, x2 + px)
    y2p = min(h, y2 + py)

    return frame[y1p:y2p, x1p:x2p]

def resize_max_edge(img, max_edge=320):
    if img is None or getattr(img, "size", 0) == 0:
        return img  # None or empty stays None/empty

    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_edge:
        return img

    scale = max_edge / float(s)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
