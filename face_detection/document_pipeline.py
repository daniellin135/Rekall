"""
document_pipeline.py

Updated: uses create_event(text, when_iso) for calendar scheduling.

What this gives you:
- Fast document detection + throttled OCR (PaddleOCR with Tesseract fallback)
- Cloud LLM extraction (Gemini default, Groq optional) with NON-BLOCKING calls so camera stays smooth
- Optional auto-scheduling to Google Calendar using create_event() (non-blocking)

Returns:
    {
      "text": <ocr_text>,
      "questions": [...],
      "structured_events": [...],  # from LLM
      "qa": [...],                 # from LLM
      "scheduled_events": [...],   # list of {text, when_iso, event_id or error}
      "llm_pending": bool
    }

Env vars:
  OCR_ENGINE=paddle|tesseract
  DOC_DEBUG=1
  DOC_DUMP_PADDLE=1

  LLM_PROVIDER=gemini|groq
  GEMINI_API_KEY=...
  GEMINI_MODEL=gemini-2.0-flash
  GROQ_API_KEY=...
  GROQ_MODEL=llama-3.1-70b-versatile

  DOC_AUTO_SCHEDULE=1
  DOC_TZ=America/Toronto
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import re
import json
import time
import hashlib
import threading
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, Future
import random

import cv2
import numpy as np
from time import perf_counter

from add_to_calendar.google_calendar import create_event
from face_detection.utils import write_doc_status, write_qa_to_text_file, clear_enroll_prompt

# Tesseract optional fallback
try:
    import pytesseract
except Exception:
    pytesseract = None

# HTTP client for cloud LLM
try:
    import requests
except Exception:
    requests = None


_PADDLE_OCR = None
_PADDLE_FAILED = False
_PADDLE_LOCK = threading.Lock()


# ============================================================
# Paddle init
# ============================================================

def _init_paddle() -> Optional[Any]:
    global _PADDLE_OCR, _PADDLE_FAILED
    if _PADDLE_OCR is not None:
        return _PADDLE_OCR
    if _PADDLE_FAILED:
        return None

    try:
        from paddleocr import PaddleOCR
        # IMPORTANT: your version doesn't support use_gpu= in constructor
        _PADDLE_OCR = PaddleOCR(use_angle_cls=True, lang="en")
        return _PADDLE_OCR
    except Exception as e:
        print(f"[doc] PaddleOCR init failed, will use tesseract. Reason: {e}")
        _PADDLE_FAILED = True
        _PADDLE_OCR = None
        return None


# ============================================================
# OCR preprocessing
# ============================================================

def preprocess_for_paddle(img_bgr: np.ndarray, max_side: int = 960) -> np.ndarray:
    """
    Light preprocessing for Paddle:
    - Resize down to max_side for speed
    - Contrast boost via CLAHE on L channel
    """
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    return out


def preprocess_for_tesseract(img_bgr: np.ndarray, max_side: int = 1200) -> np.ndarray:
    """
    Stronger preprocessing for Tesseract:
    - Resize (upscale if small, downscale if huge)
    - CLAHE, denoise, adaptive threshold
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    longest = max(h, w)
    if longest < 600:
        fx = 2.5
        gray = cv2.resize(gray, None, fx=fx, fy=fx, interpolation=cv2.INTER_CUBIC)
    elif longest > max_side:
        scale = max_side / float(longest)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gray = cv2.fastNlMeansDenoising(gray, h=15)

    th = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 10
    )
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
    return th


# ============================================================
# Robust Paddle result parsing (handles weird versions)
# ============================================================

def _try_float(x) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def _extract_text_conf(obj: Any, out: List[Tuple[str, float]], depth: int = 0, max_depth: int = 8):
    """
    Recursively walk arbitrary nested Paddle outputs and collect (text, conf).
    Works across many PaddleOCR return formats.
    """
    if obj is None or depth > max_depth:
        return

    if isinstance(obj, dict):
        for tk, sk in [
            ("text", "score"),
            ("text", "conf"),
            ("rec_text", "rec_score"),
            ("rec_texts", "rec_scores"),
            ("texts", "scores"),
        ]:
            if tk in obj and sk in obj:
                t = obj.get(tk)
                s = obj.get(sk)

                if isinstance(t, list) and isinstance(s, list):
                    for tt, ss in zip(t, s):
                        tt = (tt or "").strip()
                        fs = _try_float(ss)
                        if tt and fs is not None:
                            out.append((tt, fs))
                else:
                    tt = (t or "").strip() if isinstance(t, str) else ""
                    fs = _try_float(s)
                    if tt and fs is not None:
                        out.append((tt, fs))

        for v in obj.values():
            _extract_text_conf(v, out, depth + 1, max_depth)
        return

    if isinstance(obj, (list, tuple)):
        if len(obj) == 2 and isinstance(obj[0], str) and _try_float(obj[1]) is not None:
            out.append((obj[0].strip(), float(obj[1])))
            return

        if len(obj) == 2 and isinstance(obj[1], (list, tuple)) and len(obj[1]) == 2 and isinstance(obj[1][0], str):
            fs = _try_float(obj[1][1])
            if fs is not None:
                out.append((obj[1][0].strip(), float(fs)))
                return

        for it in obj:
            _extract_text_conf(it, out, depth + 1, max_depth)
        return


def _flatten_paddle_result(result: Any) -> List[Tuple[str, float]]:
    pairs: List[Tuple[str, float]] = []
    _extract_text_conf(result, pairs)

    seen = set()
    out: List[Tuple[str, float]] = []
    for t, c in pairs:
        t2 = (t or "").strip()
        if not t2:
            continue
        key = (t2, round(float(c), 4))
        if key in seen:
            continue
        seen.add(key)
        out.append((t2, float(c)))
    return out


# ============================================================
# OCR engines
# ============================================================

def ocr_with_paddle(img_bgr: np.ndarray, max_side: int) -> Tuple[str, Dict[str, Any], np.ndarray]:
    ocr = _init_paddle()
    if ocr is None:
        return "", {
            "engine": "paddle_unavailable",
            "word_count": 0,
            "avg_conf": 0.0,
            "sample_words": []
        }, img_bgr

    img_in = preprocess_for_paddle(img_bgr, max_side=max_side)

    # Some Paddle builds behave better with RGB
    img_rgb = cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB)
    img_rgb = np.ascontiguousarray(img_rgb, dtype=np.uint8)

    with _PADDLE_LOCK:
        result = ocr.ocr(img_rgb)  # no cls kwarg
    pairs = _flatten_paddle_result(result)

    if not pairs and os.getenv("DOC_DUMP_PADDLE", "0") == "1":
        try:
            with open("debug_paddle_result.txt", "w") as f:
                f.write(f"type(result)={type(result)}\n")
                f.write(repr(result)[:20000])
            print("[doc] Wrote debug_paddle_result.txt (raw OCR output)")
        except Exception as e:
            print(f"[doc] Failed to write debug_paddle_result.txt: {e}")

    lines: List[str] = []
    confs: List[float] = []
    words: List[str] = []

    for text, conf in pairs:
        lines.append(text)
        confs.append(conf)
        for w in text.split():
            if len(w) >= 2:
                words.append(w)

    avg_conf = float(np.mean(confs)) if confs else 0.0
    full_text = "\n".join(lines).strip()

    return full_text, {
        "engine": "paddle",
        "word_count": len(words),
        "avg_conf": avg_conf * 100.0,
        "sample_words": words[:12],
        "line_count": len(lines),
    }, img_in


def ocr_with_tesseract(img_bgr: np.ndarray) -> Tuple[str, Dict[str, Any], np.ndarray]:
    if pytesseract is None:
        return "", {"engine": "tesseract_unavailable", "word_count": 0, "avg_conf": 0.0, "sample_words": []}, img_bgr

    prep = preprocess_for_tesseract(img_bgr)

    config = "--oem 3 --psm 4 -l eng"
    data = pytesseract.image_to_data(prep, output_type=pytesseract.Output.DICT, config=config)

    words: List[str] = []
    confs: List[int] = []
    for w, c in zip(data.get("text", []), data.get("conf", [])):
        w = (w or "").strip()
        if len(w) >= 2:
            words.append(w)
        try:
            ci = int(float(c))
            if ci >= 0:
                confs.append(ci)
        except Exception:
            pass

    avg_conf = float(np.mean(confs)) if confs else 0.0
    text = pytesseract.image_to_string(prep, config=config).strip()

    return text, {
        "engine": "tesseract",
        "word_count": len(words),
        "avg_conf": avg_conf,
        "sample_words": words[:12],
    }, prep


# ============================================================
# Document detection + warp
# ============================================================

# def find_document_quad(frame_bgr: np.ndarray, min_area_ratio=0.12, epsilon_frac=0.02):
#     gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
#     blur = cv2.GaussianBlur(gray, (5, 5), 0)
#     edges = cv2.Canny(blur, 60, 180)
#     edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)

#     cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     if not cnts:
#         return None

#     h, w = gray.shape[:2]
#     area_thresh = (h * w) * min_area_ratio

#     best_quad = None
#     best_area = 0

#     for c in cnts:
#         area = cv2.contourArea(c)
#         if area < area_thresh:
#             continue
#         peri = cv2.arcLength(c, True)
#         approx = cv2.approxPolyDP(c, epsilon_frac * peri, True)
#         if len(approx) == 4 and cv2.isContourConvex(approx):
#             if area > best_area:
#                 best_area = area
#                 best_quad = approx

#     if best_quad is None:
#         c = max(cnts, key=cv2.contourArea)
#         if cv2.contourArea(c) < area_thresh:
#             return None
#         box = cv2.boxPoints(cv2.minAreaRect(c))
#         best_quad = box.reshape(-1, 1, 2).astype(int)

#     return best_quad

# def find_document_quad(frame_bgr: np.ndarray, min_area_ratio=0.12, epsilon_frac=0.02):
#     h0, w0 = frame_bgr.shape[:2]

#     # Downscale for speed
#     max_edge = 640
#     scale = 1.0
#     if max(h0, w0) > max_edge:
#         scale = max_edge / float(max(h0, w0))
#         frame_small = cv2.resize(frame_bgr, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
#     else:
#         frame_small = frame_bgr

#     gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
#     blur = cv2.GaussianBlur(gray, (5, 5), 0)
#     edges = cv2.Canny(blur, 60, 180)
#     edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)

#     cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     if not cnts:
#         return None

#     h, w = gray.shape[:2]
#     area_thresh = (h * w) * min_area_ratio

#     best_quad = None
#     best_area = 0

#     for c in cnts:
#         area = cv2.contourArea(c)
#         if area < area_thresh:
#             continue
#         peri = cv2.arcLength(c, True)
#         approx = cv2.approxPolyDP(c, epsilon_frac * peri, True)
#         if len(approx) == 4 and cv2.isContourConvex(approx):
#             if area > best_area:
#                 best_area = area
#                 best_quad = approx

#     if best_quad is None:
#         c = max(cnts, key=cv2.contourArea)
#         if cv2.contourArea(c) < area_thresh:
#             return None
#         box = cv2.boxPoints(cv2.minAreaRect(c))
#         best_quad = box.reshape(-1, 1, 2).astype(int)

#     # Map back to original coordinates
#     if scale != 1.0:
#         best_quad = (best_quad.astype(np.float32) / scale).astype(int)

#     return best_quad

def find_document_quad(frame_bgr: np.ndarray, min_area_ratio=0.05, epsilon_frac=0.02):
    h0, w0 = frame_bgr.shape[:2]

    # Downscale for speed (but not too small)
    max_edge = 960  # was 640
    scale = 1.0
    if max(h0, w0) > max_edge:
        scale = max_edge / float(max(h0, w0))
        frame_small = cv2.resize(frame_bgr, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
    else:
        frame_small = frame_bgr

    gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Boost contrast a bit (helps paper edges)
    gray = cv2.equalizeHist(gray)

    edges = cv2.Canny(gray, 30, 120)  # was 60,180

    # Stronger linking
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)

    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)  # was RETR_EXTERNAL
    if not cnts:
        return None

    h, w = gray.shape[:2]
    area_thresh = (h * w) * min_area_ratio

    best_quad = None
    best_area = 0

    for c in cnts:
        area = cv2.contourArea(c)
        if area < area_thresh:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, epsilon_frac * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            if area > best_area:
                best_area = area
                best_quad = approx

    if best_quad is None:
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < area_thresh:
            return None
        box = cv2.boxPoints(cv2.minAreaRect(c))
        best_quad = box.reshape(-1, 1, 2).astype(int)

    if scale != 1.0:
        best_quad = (best_quad.astype(np.float32) / scale).astype(int)

    return best_quad


def order_points(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype="float32")
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(diff)]
    ordered[3] = pts[np.argmax(diff)]
    return ordered


def four_point_warp(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)

    maxW = max(int(max(widthA, widthB)), 10)
    maxH = max(int(max(heightA, heightB)), 10)

    dst = np.array(
        [[0, 0], [maxW - 1, 0], [maxW - 1, maxH - 1], [0, maxH - 1]],
        dtype="float32",
    )

    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxW, maxH))


# ============================================================
# LLM extraction (Gemini default, Groq optional)
# ============================================================

def _strip_code_fences(s: str) -> str:
    s = (s or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _best_effort_json_load(s: str) -> Optional[dict]:
    s = _strip_code_fences(s)
    try:
        return json.loads(s)
    except Exception:
        pass

    # Try to find first JSON object/array inside text
    m = re.search(r"(\{.*\}|\[.*\])", s, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            return None
    return None


def _text_hash(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8", errors="ignore")).hexdigest()[:16]


def _sanitize_ocr_text(text: str) -> str:
    """
    OCR from a live camera often has noise lines like "4:154", "ET", random single chars.
    Keep lines that have at least some letters, and drop extremely short noise.
    """
    lines = [ln.strip() for ln in (text or "").splitlines()]
    keep: List[str] = []
    for ln in lines:
        if not ln:
            continue

        # Drop pure timestamp-ish lines like "4:1541" or "12:03"
        if re.fullmatch(r"\d{1,2}:\d{2,4}", ln):
            continue

        # Drop lines that are just punctuation / tiny fragments
        if len(ln) <= 2 and not re.search(r"[A-Za-z]", ln):
            continue

        # Drop lines with almost no letters (common OCR garbage)
        letters = len(re.findall(r"[A-Za-z]", ln))
        if letters == 0 and len(ln) <= 4:
            continue

        keep.append(ln)

    # Also collapse repeated spaces
    out = "\n".join(keep)
    out = re.sub(r"[ \t]+", " ", out).strip()
    return out


_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}

# Global cooldown (simple circuit breaker) so you don't spam Gemini when it's throttling
_GEMINI_COOLDOWN_UNTIL = 0.0
_GEMINI_COOLDOWN_LOCK = threading.Lock()

def _set_gemini_cooldown(seconds: float) -> None:
    global _GEMINI_COOLDOWN_UNTIL
    until = time.time() + max(0.0, seconds)
    with _GEMINI_COOLDOWN_LOCK:
        _GEMINI_COOLDOWN_UNTIL = max(_GEMINI_COOLDOWN_UNTIL, until)

def _gemini_in_cooldown() -> float:
    with _GEMINI_COOLDOWN_LOCK:
        return max(0.0, _GEMINI_COOLDOWN_UNTIL - time.time())

def _parse_retry_after(headers: dict) -> float:
    ra = (headers or {}).get("Retry-After")
    if not ra:
        return 0.0
    try:
        return float(ra)
    except Exception:
        return 0.0

def _post_with_retry(url: str, headers: dict, body: dict, timeout: float = 25.0) -> "requests.Response":
    """
    Truncated exponential backoff + jitter.
    Retries 429 and 5xx. Uses Retry-After if present.
    """
    if requests is None:
        raise RuntimeError("requests not installed. pip install requests")

    # If we recently got throttled, respect cooldown
    cd = _gemini_in_cooldown()
    if cd > 0:
        # Sleep a little, but don't stall forever (we keep it bounded)
        time.sleep(min(cd, 5.0))

    max_attempts = int(os.getenv("GEMINI_MAX_RETRIES", "6"))
    base_delay = float(os.getenv("GEMINI_RETRY_BASE_DELAY", "0.8"))   # seconds
    max_delay  = float(os.getenv("GEMINI_RETRY_MAX_DELAY", "12.0"))  # seconds

    last_exc = None

    for attempt in range(max_attempts):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout)

            if r.status_code < 400:
                return r

            if r.status_code not in _RETRYABLE_STATUS:
                # Non-retryable (auth errors, bad request, etc.)
                return r

            # Retryable: respect Retry-After; otherwise exponential backoff + jitter
            ra = _parse_retry_after(r.headers)
            if r.status_code == 429:
                # Set a cooldown to avoid immediate re-hit
                _set_gemini_cooldown(max(ra, 3.0))

            delay = ra if ra > 0 else min(max_delay, base_delay * (2 ** attempt))
            jitter = random.uniform(0.0, 0.30 * delay)
            time.sleep(delay + jitter)
            continue

        except Exception as e:
            last_exc = e
            # Network error: also backoff
            delay = min(max_delay, base_delay * (2 ** attempt))
            jitter = random.uniform(0.0, 0.30 * delay)
            time.sleep(delay + jitter)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Request failed after retries.")


def llm_extract_from_text(text: str) -> Dict[str, Any]:
    """
    Cloud LLM call. KEEP CHEAP: send only OCR text (small).
    Returns dict with keys: events, qa
    """
    provider = os.getenv("LLM_PROVIDER", "gemini").lower().strip()
    tz_name = os.getenv("DOC_TZ", "America/Toronto")
    now_local = time.strftime("%Y-%m-%d %H:%M", time.localtime())

    if requests is None:
        raise RuntimeError("requests not installed. pip install requests")

    # NOTE: We ask for when_iso specifically to work with create_event(text, when_iso)
    schema_hint = {
        "events": [
            {
                "title": "string",
                "when_iso": "YYYY-MM-DDTHH:MM:SS-05:00 (ISO with timezone offset)",
                "end_iso": "optional ISO",
                "location": "optional",
                "description": "optional"
            }
        ],
        "qa": [
            {
                "question": "string",
                "answer": "string",
                "confidence": 0.0
            }
        ]
    }

    prompt = f"""
You are extracting structured information from OCR text from a photo of a paper.

Current local date and time: {now_local}
Timezone: {tz_name}

Tasks:
1) Extract calendar events (including exams, meetings, deadlines, appointments).
2) For EVERY question found, you MUST include a corresponding entry in "qa".
If the answer is obvious, answer confidently.
If unsure, make a best guess and set confidence < 0.5.
DO NOT return an empty "qa" array if questions exist.

OCR CLEANUP RULES:
- The OCR text may contain typos or missing spaces.
- When extracting questions, you MUST correct obvious OCR mistakes in the question text:
  - spacing issues (e.g., "is5+10" -> "is 5 + 10")
  - common misspellings (e.g., "poipulation" -> "population", "minster" -> "minister")
  - duplicated punctuation (e.g., "have??" -> "have?")
  - missing spaces in words (e.g., "issky" -> "is sky")
- Do NOT change the meaning of the question.
- Do NOT change numbers, dates, or names unless it is clearly an OCR character error.
- Output the corrected version in the "question" field.

Rules:
- Output STRICT JSON only (no markdown, no commentary).
- Use this timezone for interpreting dates/times: {tz_name}
- IMPORTANT: For each event, produce "when_iso" as an ISO timestamp WITH timezone offset.
  Example: 2026-02-01T15:00:00-05:00
- If a time is missing, choose a reasonable default (09:00 local).
- If duration is unknown, you may include end_iso = when_iso + 60 minutes, but it's optional.

QA RULES (VERY IMPORTANT):
- Only include items in "qa" if the OCR text contains an explicit question mark "?".
- Do NOT invent questions.
- If there are no explicit questions, return "qa": [].
- If the question is general knowledge (e.g., countries, capitals, population rankings), answer confidently from world knowledge. 
Do not say 'unsure' unless the question is ambiguous.

Return JSON schema exactly like:
{json.dumps(schema_hint, indent=2)}

OCR TEXT:
{text}
""".strip()

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY env var")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        body = {"contents": [{"parts": [{"text": prompt}]}]}

        # r = requests.post(url, headers=headers, json=body, timeout=25)
        # if r.status_code >= 400:
        #     raise RuntimeError(f"Gemini error {r.status_code}: {r.text[:800]}")
        # data = r.json()

        r = _post_with_retry(url, headers=headers, body=body, timeout=25)

        if r.status_code >= 400:
            # Still failed after retries (or non-retryable)
            # If it's 429, keep cooldown longer so next doc doesn't insta-fail.
            if r.status_code == 429:
                _set_gemini_cooldown(8.0)
            raise RuntimeError(f"Gemini error {r.status_code}: {r.text[:800]}")

        data = r.json()

        txt = ""
        try:
            txt = data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            txt = json.dumps(data)[:1200]
        out = _best_effort_json_load(txt)
        if out is None:
            raise RuntimeError(f"Gemini returned non-JSON: {txt[:800]}")
        return out

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        model = os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile").strip()
        if not api_key:
            raise RuntimeError("Missing GROQ_API_KEY env var")

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        body = {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "Return STRICT JSON only. No markdown. No extra text."},
                {"role": "user", "content": prompt},
            ],
        }

        r = requests.post(url, headers=headers, json=body, timeout=25)
        if r.status_code >= 400:
            raise RuntimeError(f"Groq error {r.status_code}: {r.text[:800]}")
        data = r.json()
        txt = data["choices"][0]["message"]["content"]
        out = _best_effort_json_load(txt)
        if out is None:
            raise RuntimeError(f"Groq returned non-JSON: {txt[:800]}")
        return out

    raise RuntimeError(f"Unknown LLM_PROVIDER={provider} (use gemini or groq)")


# ============================================================
# Calendar scheduling via create_event(text, when_iso)
# ============================================================

def _event_key(text: str, when_iso: str) -> str:
    return hashlib.sha256(f"{text}|{when_iso}".encode("utf-8", errors="ignore")).hexdigest()[:16]


class _CalendarScheduler:
    """
    Non-blocking scheduler that:
    - de-dups events by (text, when_iso)
    - creates events in background threads so camera loop doesn't hitch
    """
    def __init__(self):
        self._seen = set()
        self._lock = threading.Lock()

    def schedule(self, events: List[dict]) -> List[Dict[str, Any]]:
        """
        Kicks off background creates. Returns a "scheduled_events" list with placeholders.
        Each item may later be updated (but we keep it simple: we return immediate "queued").
        """
        scheduled: List[Dict[str, Any]] = []

        for ev in events or []:
            title = (ev.get("title") or "Event").strip()
            when_iso = (ev.get("when_iso") or ev.get("start_iso") or "").strip()
            if not when_iso:
                # can't schedule without a timestamp
                scheduled.append({"text": title, "when_iso": "", "status": "skipped_missing_when"})
                continue

            key = _event_key(title, when_iso)
            with self._lock:
                if key in self._seen:
                    scheduled.append({"text": title, "when_iso": when_iso, "status": "dedup_skipped"})
                    continue
                self._seen.add(key)

            scheduled.append({"text": title, "when_iso": when_iso, "status": "queued"})

            def _worker(t=title, w=when_iso):
                try:
                    event_id = create_event(text=t, when_iso=w)
                    print(f"[doc][calendar] created event_id={event_id} title='{t}' when={w}")
                except Exception as e:
                    print(f"[doc][calendar] create_event failed for '{t}' @ {w}: {e}")

            threading.Thread(target=_worker, daemon=True).start()

        return scheduled


_CAL_SCHED = _CalendarScheduler()


# ============================================================
# Canonicalize OCR for stable hashing (prevents “Reading…” spam)
# ============================================================

def canonicalize_text_for_hash(text: str) -> str:
    """
    Build a stable representation that doesn't change with tiny OCR jitter.
    Only keep:
      - question lines (end with '?')
      - event-ish lines (exam/test/quiz/etc)
      - explicit month names
      - explicit times like 2:00
    """
    lines: List[str] = []

    for ln in (text or "").splitlines():
        ln = ln.lower().strip()

        if not ln:
            continue

        if ln.endswith("?"):
            lines.append(ln)
            continue

        if any(k in ln for k in ["exam", "test", "quiz", "assignment", "deadline", "due"]):
            lines.append(ln)
            continue

        if re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", ln):
            lines.append(ln)
            continue

        if re.search(r"\b\d{1,2}:\d{2}\b", ln):
            lines.append(ln)
            continue

    canon = "\n".join(sorted(set(lines)))
    canon = re.sub(r"\s+", " ", canon).strip()
    return canon


# ============================================================
# DocumentProcessor: throttled OCR + async LLM extraction
# ============================================================

class DocumentProcessor:
    """
    Overlay rules (your requested behavior):
    - Show "Reading document…" only when NEW doc text is detected
      (based on canonical hash, not raw OCR).
    - Once QA is written, keep QA displayed until doc text changes.
    - Do not re-write "Reading…" while QA is already showing for same doc.
    """

    def __init__(
        self,
        ocr_interval_secs: float = 2.0,      # reduce lag
        doc_stable_frames: int = 8,          # avoid OCR while moving
        paddle_max_side: int = 640,
        min_words: int = 10,
        min_avg_conf: float = 10.0,
        min_doc_area_ratio: float = 0.12,
        epsilon_frac: float = 0.02,
        doc_detect_hz: float = 15.0,
        _last_doc_detect_ts: float = 0.0,

        # LLM throttling
        llm_min_interval_secs: float = 8.0,
        llm_enabled: bool = True,
    ):
        self.ocr_interval_secs = ocr_interval_secs
        self.doc_stable_frames = doc_stable_frames
        self.paddle_max_side = paddle_max_side

        self.doc_detect_hz = doc_detect_hz
        self._last_doc_detect_ts = _last_doc_detect_ts

        self.min_words = min_words
        self.min_avg_conf = min_avg_conf

        self.min_doc_area_ratio = min_doc_area_ratio
        self.epsilon_frac = epsilon_frac

        self.llm_min_interval_secs = llm_min_interval_secs
        self.llm_enabled = llm_enabled
        self._llm_submitted = False
        self._llm_failed = False

        self._pending_file_msg: Optional[Any] = None   # can be str or qa list

        self._last_ocr_ts = 0.0
        self._doc_present_count = 0
        self._last_text: Optional[str] = None

        self._locked_quad = None        # holds the quad once locked
        self._doc_consumed = False     # True after LLM output is emitted

        # stable doc hash (canonical), not raw OCR
        self._doc_hash: Optional[str] = None

        # emission guard
        self._last_emitted_doc_hash: Optional[str] = None
        self._final_emitted = False

        # LLM state
        self._last_llm_ts = 0.0
        self._llm_future: Optional[Future] = None
        self._llm_input_hash: Optional[str] = None  # canonical hash used to submit
        self._last_llm_result: Optional[Dict[str, Any]] = None

        self._executor = ThreadPoolExecutor(max_workers=1)

        self.debug = True
        self.engine = os.getenv("OCR_ENGINE", "paddle").lower()

        # Default to gemini (free-ish) unless you set LLM_PROVIDER
        self.llm_provider = os.getenv("LLM_PROVIDER", "gemini").lower()

        self.auto_schedule = True

        # Overlay state
        self._overlay_doc_hash: Optional[str] = None   # which doc hash is currently displayed
        self._overlay_mode: str = "idle"               # "idle" | "reading" | "qa"

        if self.engine == "paddle":
            _init_paddle()

    def reset(self):
        self._last_text = None
        self._doc_present_count = 0

        self._doc_hash = None
        self._last_emitted_doc_hash = None
        self._final_emitted = False

        self._last_llm_ts = 0.0
        self._llm_future = None
        self._llm_input_hash = None
        self._last_llm_result = None

        self._overlay_doc_hash = None
        self._overlay_mode = "idle"
        self._pending_file_msg = None

    def _submit_llm_if_needed(self, clean_text: str, doc_hash: str) -> None:
        if not self.llm_enabled:
            return

        now = time.time()
        if (now - self._last_llm_ts) < self.llm_min_interval_secs:
            return

        if doc_hash == self._llm_input_hash:
            return

        # If a job is running, don't queue a new one (keeps camera smooth)
        if self._llm_future is not None and not self._llm_future.done():
            return

        self._last_llm_ts = now
        self._llm_input_hash = doc_hash

        self._llm_future = self._executor.submit(llm_extract_from_text, clean_text)

    def _poll_llm_result(self) -> Optional[Dict[str, Any]]:
        if self._llm_future is None:
            return None
        if not self._llm_future.done():
            return None

        try:
            res = self._llm_future.result()
            self._llm_failed = False

            # 🔍 DEBUG: print raw LLM JSON
            print("\n================ LLM RAW RESPONSE ================\n")
            print(json.dumps(res, indent=2))
            print("\n==================================================\n")

            if not isinstance(res, dict):
                return None

            # normalize keys
            res.setdefault("events", [])
            res.setdefault("qa", [])
            self._last_llm_result = res
            return res

        except Exception as e:
            msg = str(e)
            print(f"[doc] LLM extraction failed: {e}")

            if "Gemini error 429" in msg or "RESOURCE_EXHAUSTED" in msg:
                # transient: don't mark as final failure, allow resubmit
                self._llm_failed = False
                self._llm_submitted = False
                self._llm_input_hash = None
                return None

            self._llm_failed = True
            return None
        finally:
            self._llm_future = None

    def on_face_present(self):
        """
        Called when a face becomes visible.
        Forces document pipeline to unlock/reset.
        """
        if self._locked_quad is not None or self._doc_consumed:
            print("[doc] face appeared -> resetting document state")

        # write_doc_status(" ")
        print("clearing doc")
        self._locked_quad = None
        self._doc_present_count = 0
        self._doc_consumed = False
        self._final_emitted = False
        self._llm_submitted = False
        self._pending_file_msg = None


    def looks_like_paper(self, doc_img: np.ndarray) -> bool:
        """
        Heuristic: paper is bright and low-texture.
        """
        gray = cv2.cvtColor(doc_img, cv2.COLOR_BGR2GRAY)

        # 1) Brightness check
        mean_intensity = np.mean(gray)
        if mean_intensity < 100:   # paper is usually bright
            print("not bright, mean intensity is: ", mean_intensity)
            return False

        # 2) Texture check (Laplacian variance)
        texture = cv2.Laplacian(gray, cv2.CV_64F).var()
        if texture > 250:          # paper is smooth
            print("not smooth, texture is: ", texture)
            return False

        return True
    
    from typing import Any, Dict, List, Optional

    def process_document_pipeline(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Used for manual capture mode.
        Runs OCR + LLM synchronously and returns full result.
        """

        # t0 = perf_counter()
        # quad = find_document_quad(
        #     frame,
        #     min_area_ratio=self.min_doc_area_ratio,
        #     epsilon_frac=self.epsilon_frac
        # )

        # if quad is None:
        #     print("errir no doc")
        #     return {
        #         "error": "No document detected."
        #     }

        # doc_img = four_point_warp(frame, quad)
        t1 = perf_counter()  # detect+warp

        # TODO: add paper check?

        if self.engine == "paddle":
            text, metrics, _ = ocr_with_paddle(frame, max_side=self.paddle_max_side)
            if metrics.get("engine") == "paddle_unavailable":
                text, metrics, _ = ocr_with_tesseract(frame)
        else:
            text, metrics, _ = ocr_with_tesseract(frame)

        if self.debug:
            print(
                f"[doc] engine={metrics.get('engine')} "
                f"words={metrics.get('word_count', 0)} "
                f"avg_conf={metrics.get('avg_conf', 0.0):.1f}"
            )

        if metrics.get("word_count", 0) < self.min_words:
            print("no words")
            return {
                "error": "Text not clear enough."
            }

        clean_text = _sanitize_ocr_text(text)
        t2 = perf_counter()  # OCR
        if not clean_text:
            print("unreadble")
            return {
                "error": "No readable text found."
            }

        # Synchronous LLM call
        print("trying llm")
        try:
            llm_result = llm_extract_from_text(clean_text)
            print (llm_result)
        except Exception as e:
            print("lllm fail")
            return {
                "error": f"LLM failed: {str(e)}"
            }
        t3 = perf_counter()  # LLM

        scheduled_events = []
        if self.auto_schedule and llm_result.get("events"):
            scheduled_events = _CAL_SCHED.schedule(llm_result.get("events", []))

        qa = llm_result.get("qa", []) or []
        file_text = qa_to_file_text(qa, max_qa=5, empty_message="No questions found.")

        return {
            "text": clean_text,
            "questions": [ln for ln in clean_text.splitlines() if ln.strip().endswith("?")],
            "structured_events": llm_result.get("events", []),
            "qa": qa,
            "scheduled_events": scheduled_events,
            "llm_pending": False,
            "file": file_text,
            "timing_ms": {
                # "detect_warp": (t1-t0)*1000,
                "ocr": (t2-t1)*1000,
                "llm": (t3-t2)*1000,
                },
            "ocr_words": metrics["word_count"],
        }


    def process_document_pipeline_old(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        # ------------------------------------------------------------
        # 1) Poll async LLM result FIRST (non-blocking)
        # ------------------------------------------------------------
        llm_ready = self._poll_llm_result()

        # If LLM is still running and we have a pending UI message, send it once
        # if (self._llm_future is not None) and (not self._llm_future.done()):
        #     if self._pending_file_msg is not None:
        #         msg = self._pending_file_msg
        #         self._pending_file_msg = None   # only once
        #         return {
        #             "text": self._last_text or "",
        #             "questions": [],
        #             "structured_events": [],
        #             "qa": [],
        #             "scheduled_events": [],
        #             "llm_pending": True,
        #             "file": msg,
        #         }
        #     return None


        # LLM failed for this page -> show retry message
        if self._llm_failed and self._locked_quad is not None and not self._final_emitted:
            self._final_emitted = True
            self._doc_consumed = True

            # write_doc_status("Couldn't read this page.\nPlease try again.")
            print("Couldn't read this page.\nPlease try again.")
            print("[doc] LLM failed -> ask user to retry")

            return {
                "text": self._last_text or "",
                "questions": [],
                "structured_events": [],
                "qa": [],
                "scheduled_events": [],
                "llm_pending": False,
                "file": "Couldn't read this page.\nPlease try again.", 
            }

        if llm_ready is not None and self._last_text and not self._final_emitted:
            self._final_emitted = True
            self._doc_consumed = True

            scheduled_events: List[Dict[str, Any]] = []
            if self.auto_schedule and llm_ready.get("events"):
                try:
                    # Non-blocking scheduling (background threads)
                    scheduled_events = _CAL_SCHED.schedule(llm_ready.get("events", []))
                except Exception as e:
                    print(f"[doc] auto-schedule failed: {e}")


            # Write QA to overlay ONCE for this doc hash; keep it until doc changes
            # try:
                qa = llm_ready.get("qa", []) or []
            #     if qa:
            #         write_qa_to_text_file(qa, max_qa=5)
            #         self._overlay_mode = "qa"
            #     else:
            #         # no QA; clear reading overlay
            #         write_doc_status(" ")
            #         self._overlay_mode = "idle"
            # except Exception as e:
            #     print(f"[doc] overlay write failed: {e}")

            file_text = qa_to_file_text(qa, max_qa=5, empty_message="No questions found.")
            self._pending_file_msg = file_text  # string now

            return {
                "text": self._last_text,
                "questions": [ln for ln in self._last_text.splitlines() if ln.strip().endswith("?")],
                "structured_events": llm_ready.get("events", []),
                "qa": qa,
                "scheduled_events": scheduled_events,
                "llm_pending": False,
                "file": file_text,
            }

            # self._pending_file_msg = qa
            # print("QA is: ....." , qa)

            # return {
            #     "text": self._last_text,
            #     "questions": [ln for ln in self._last_text.splitlines() if ln.strip().endswith("?")],
            #     "structured_events": llm_ready.get("events", []),
            #     "qa": llm_ready.get("qa", []),
            #     "scheduled_events": scheduled_events,
            #     "llm_pending": False,
            #     "file": qa,
            # }

        # Guards
        if frame is None or frame.size == 0:
            return None
        
        now = time.time()
        if (now - self._last_doc_detect_ts) < (1.0 / self.doc_detect_hz):
            return None
        self._last_doc_detect_ts = now

        # ------------------------------------------------------------
        # 3) Detect document quad EVERY frame
        # ------------------------------------------------------------
        quad = find_document_quad(
            frame,
            min_area_ratio=self.min_doc_area_ratio,
            epsilon_frac=self.epsilon_frac
        )

        # print("im here after quas")

        if quad is None:
            print("quad is none")
            if self._locked_quad is not None:
                # Document fully removed → unlock for next page
                print("[doc] document left view, unlocking")
            self._locked_quad = None
            self._doc_present_count = 0
            self._doc_consumed = False
            self._final_emitted = False
            self._llm_submitted = False
            self._last_text = None
            return None

        self._doc_present_count += 1
        if self._doc_present_count < self.doc_stable_frames:
            if self.debug:
                print(f"[doc] less stable ({self._doc_present_count}/{self.doc_stable_frames})")
            return None
        
        # Lock quad on first stable detection
        if self._locked_quad is None:
            self._locked_quad = quad
            print("[doc] quad locked")

        # 3) Throttle OCR ONLY (after stability is achieved)
        now = time.time()
        if (now - self._last_ocr_ts) < self.ocr_interval_secs:
            return None
        self._last_ocr_ts = now

        # ------------------------------------------------------------
        # 9) Warp + OCR
        # ------------------------------------------------------------
        doc_img = four_point_warp(frame, self._locked_quad)
        if doc_img.shape[0] < 200 or doc_img.shape[1] < 200:
            doc_img = frame

        if not self.looks_like_paper(doc_img):
            if self.debug:
                print("[doc] quad rejected (not paper-like)")

            # FULL document reset (but doc-only)
            self._locked_quad = None
            self._doc_present_count = 0
            self._doc_consumed = False
            self._final_emitted = False
            self._llm_submitted = False
            self._last_text = None
            self._doc_hash = None

            # Clear UI feedback
            # write_doc_status(" ")
            print("clearing doc")

            return {
                "text": self._last_text or "",
                "questions": [],
                "structured_events": [],
                "qa": [],
                "scheduled_events": [],
                "llm_pending": False,
                "file": " ", 
            }

        # 5) OCR
        if self.engine == "paddle":
            text, metrics, _ = ocr_with_paddle(doc_img, max_side=self.paddle_max_side)
            if metrics.get("engine") == "paddle_unavailable":
                text, metrics, _ = ocr_with_tesseract(doc_img)
        else:
            text, metrics, _ = ocr_with_tesseract(doc_img)

        if self.debug:
            print(
                f"[doc] engine={metrics.get('engine')} "
                f"words={metrics.get('word_count', 0)} "
                f"avg_conf={metrics.get('avg_conf', 0.0):.1f}"
            )

        # if self.debug:
        #     cv2.imwrite("debug_doc_warp.jpg", doc_img)
        #     cv2.imwrite("debug_doc_ocr_input.jpg", debug_img)

        # 10) Quality gate
        if metrics.get("word_count", 0) < self.min_words:
            if self.debug:
                print("[doc] no text heuristic triggered")

            # FULL document reset
            self._locked_quad = None
            self._doc_present_count = 0
            self._doc_consumed = False
            self._final_emitted = False
            self._llm_submitted = False
            self._last_text = None
            self._doc_hash = None

            # Clear UI
            # write_doc_status("Did not find clear text, retrying... ")
            print("Couldn't read this page.\nPlease try again.")
            return {
                "text": self._last_text or "",
                "questions": [],
                "structured_events": [],
                "qa": [],
                "scheduled_events": [],
                "llm_pending": False,
                "file": "Did not find clear text, retrying... ", 
            }
        
        # If document already fully processed, do nothing until it disappears
        if self._doc_consumed:
            print("doc processed")
            return None
        
        # Indicate that doc is being processed
        # if not self._llm_submitted:
            # write_doc_status("Reading document…")
            # print("Reading document…")

        # 7) Sanitize OCR and skip repeats
        clean_text = _sanitize_ocr_text(text)
        if not clean_text:
            # FULL document reset
            self._locked_quad = None
            self._doc_present_count = 0
            self._doc_consumed = False
            self._final_emitted = False
            self._llm_submitted = False
            self._last_text = None
            self._doc_hash = None

            # Clear UI
            # write_doc_status("Did not find clear text, retrying... ")
            print("Couldn't read this page.\nPlease try again.")
            return {
                "text": self._last_text or "",
                "questions": [],
                "structured_events": [],
                "qa": [],
                "scheduled_events": [],
                "llm_pending": False,
                "file": "Did not find clear text, retrying... ", 
            }

        self._last_text = clean_text

        # 8) Start async LLM extraction (non-blocking)
        if self.llm_enabled and not self._llm_submitted:
            self._llm_submitted = True
            self._llm_future = self._executor.submit(llm_extract_from_text, clean_text)

            # queue a one-time UI update for the Pi
            self._pending_file_msg = "Reading document…"
            print("reading document")
            return {
                "text": self._last_text or "",
                "questions": [],
                "structured_events": [],
                "qa": [],
                "scheduled_events": [],
                "llm_pending": True,
                "file": self._pending_file_msg,
            }

        return None
    
def qa_to_file_text(
        qa: List[Dict[str, Any]],
        max_qa: int = 5,
        empty_message: Optional[str] = "No questions found.",
    ) -> Optional[str]:
        """
        Returns overlay text in the same format as write_qa_to_text_file():
        Q1: ...
        A1: ...
        (blank line)
        Q2: ...
        A2: ...
        """
        if not qa:
            if empty_message is None:
                return None
            return empty_message.strip()

        lines: List[str] = []
        n = 0

        for item in qa:
            if n >= max_qa:
                break

            q = (item.get("question") or "").strip()
            a = (item.get("answer") or "").strip()
            if not (q or a):
                continue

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

        return out if out else None