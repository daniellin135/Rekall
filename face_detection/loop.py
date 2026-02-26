# ./loop.py
"""
Cloud-recognition + local session runner (mic capture) version.

- Pi does: camera + detect + crop + send crop to cloud
- Cloud does: MTCNN + ArcFace + DB lookup (+ enroll/new views)
- When a stable user is recognized, we START a local start_session() process
  which records microphone audio and calls the Context Engine endpoints.
- Unknown faces trigger your existing enroll prompt logic; pressing 'y' enrolls
  a new user on the server, then starts a session for that new user.

DOC CLOUD VERSION (minimal change):
- When NO face is present, we periodically send a downsized JPEG frame to
  POST /doc_process on your server (OCR + LLM happens on server).
- This is non-blocking: done in a worker thread so the camera loop stays smooth.
"""

from __future__ import annotations

from face_detection.camera import get_camera_stream
from face_detection.detection import FaceDetector
from face_detection.cloud_client import CloudRecognizer
from face_detection.utils import crop_with_padding, send_enroll_prompt, clear_enroll_prompt, resize_max_edge, write_qa_to_text_file, write_doc_status
from context_memory_engine.start_session import start_session, _get_context, context_to_overlay, status_to_overlay

import cv2
import time
import uuid
import queue
import threading
import requests
import multiprocessing as mp
from collections import deque
from typing import Optional, Tuple
import os
import json

import csv
from datetime import datetime


# -----------------------
# Thresholds + smoothing
# -----------------------
ACCEPT_T = 0.40   # distance <= accept
REJECT_T = 0.50   # distance >= reject → definitely unknown

# Faster voting
VOTE_N = 5
VOTE_K = 2

UNKNOWN_THRESHOLD = 5
MISSING_THRESHOLD = 4

# Cloud request rate / encode
SEND_INTERVAL_S = 0.30     # try 0.30; 0.25 if your server is fast
CLOUD_TIMEOUT_S = 2.0
JPEG_QUALITY = 65          # 60–70 is a good range

# Resize before send (must match server fast-path or be reasonable)
CLOUD_FACE_SIZE = (112, 112)

# Face gating
MIN_FACE_FRAC = 0.10

# Optional: auto “new view” registration
AUTO_VIEW_ENABLED = True
AUTO_VIEW_MIN_INTERVAL_S = 5.0
AUTO_VIEW_CONF_BAND = (0.55, 0.80)

DETECT_HZ = 6.0             # 5–8 Hz recommended
DETECT_PERIOD = 1.0 / DETECT_HZ

# UI
SHOW_DEBUG_WINDOW = True

# # -----------------------
# # Threshold dataset collection
# # -----------------------
# COLLECT_THRESH = "1"
# THRESH_CSV_PATH = os.getenv("REKALL_THRESH_CSV", "threshold_trials.csv")

# GT_MODE_ENV = os.getenv("REKALL_GT_MODE", "")          # "known" / "unknown"
# TRUE_ID_ENV = os.getenv("REKALL_TRUE_ID", "")          # e.g., "user_0"
# # COLLECT_SECS = float(os.getenv("REKALL_COLLECT_SECS", "0") or 0)
# COLLECT_SECS = 100
# WARMUP_SECS = float(os.getenv("REKALL_WARMUP_SECS", "2.0"))

LAT_CSV_PATH = os.getenv("REKALL_LAT_CSV", "latency_log.csv")


# Server endpoints
RECOG_SERVER_BASE = "http://35.209.99.154:8000"
# RECOG_SERVER_BASE = "http://127.0.0.1:8000"

# Server authentication
DEVICE_TOKEN = os.environ["REKALL_DEVICE_TOKEN"]
AUTH_HEADERS = {"Authorization": f"Bearer {DEVICE_TOKEN}"}

# -----------------------
# Document -> cloud
# -----------------------
DOC_SERVER_URL = f"{RECOG_SERVER_BASE}/doc_process"
DOC_SEND_INTERVAL_S = 2.0       # send at most every 2 seconds
DOC_TIMEOUT_S = 20.0            # OCR+LLM may take time on server
DOC_JPEG_QUALITY = 55
DOC_MAX_EDGE = 720
DOC_MIN_NO_FACE_S = 0.8         # wait this long after face disappears before sending docs

# -----------------------
# Helpers
# -----------------------
def pick_largest_face(boxes):
    if not boxes:
        return None
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


def face_big_enough(box, frame_shape, min_frac=MIN_FACE_FRAC):
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = box
    return (x2 - x1) >= int(w * min_frac)


def flush_queue(q: queue.Queue):
    try:
        while True:
            q.get_nowait()
    except queue.Empty:
        pass

# def ensure_csv_header(path: str):
#     if os.path.exists(path) and os.path.getsize(path) > 0:
#         return
#     with open(path, "w", newline="") as f:
#         w = csv.writer(f)
#         w.writerow([
#             "ts_iso",
#             "session_id",
#             "ground_truth",   # known/unknown
#             "true_id",        # only for known
#             "pred_id",
#             "distance",
#             "confidence",
#             "correct",        # 1/0 (known and correct match)
#             "face_present",   # 1/0
#         ])

# def append_trial_row(path: str, row: dict):
#     with open(path, "a", newline="") as f:
#         w = csv.writer(f)
#         w.writerow([
#             row["ts_iso"],
#             row["session_id"],
#             row["ground_truth"],
#             row["true_id"],
#             row["pred_id"],
#             f"{row['distance']:.6f}",
#             f"{row['confidence']:.6f}",
#             row["correct"],
#             row["face_present"],
#         ])

def ensure_lat_header(path: str):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "ts_iso",
            "trial_id",
            "session_id",
            "stage",         # e.g., face_detect, cloud_recognize, overlay_update, doc_total, ...
            "location",      # edge/cloud/hybrid
            "duration_ms",
            "meta_json",
        ])

def log_lat(trial_id: str, session_id: str, stage: str, location: str, duration_ms: float, meta: dict | None = None):
    meta = meta or {}
    with open(LAT_CSV_PATH, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            datetime.utcnow().isoformat(),
            trial_id,
            session_id or "",
            stage,
            location,
            f"{duration_ms:.3f}",
            json.dumps(meta),
        ])

def encode_jpg(face_bgr, quality=80) -> Optional[bytes]:
    ok, jpg = cv2.imencode(".jpg", face_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return jpg.tobytes() if ok else None

def resize_max_edge_local(img, max_edge=720):
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_edge:
        return img
    s = max_edge / float(m)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def encode_jpg_frame(bgr, quality=55) -> Optional[bytes]:
    ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return jpg.tobytes() if ok else None

def enroll_on_server(face_bgr, person_id: Optional[str] = None, session_id: Optional[str] = None) -> Optional[str]:
    """
    POST /enroll to recognition server.
    If person_id is None, server should create new user (user_N).
    Returns assigned person_id or None.
    """
    jpg = encode_jpg(face_bgr, JPEG_QUALITY)
    if jpg is None:
        return None

    files = {"image": ("face.jpg", jpg, "image/jpeg")}
    data = {"device_id": "pi4", "session_id": session_id}
    if person_id is not None:
        data["person_id"] = person_id

    try:
        r = requests.post(f"{RECOG_SERVER_BASE}/enroll", files=files, data=data, headers=AUTH_HEADERS, timeout=2.0)
        r.raise_for_status()
        out = r.json()
        return out.get("person_id")
    except Exception as e:
        print(f"[enroll] failed: {e}")
        return None


def person_id_to_face_num(pid: str) -> Optional[int]:
    """
    Convert 'user_3' -> 3.
    If your context engine supports string IDs, you can delete this and pass pid directly.
    """
    try:
        if pid.startswith("user_"):
            return int(pid.split("_")[1])
        return int(pid)
    except Exception:
        return None

def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / float(area_a + area_b - inter + 1e-9)


def face_score(box, frame_shape, prev_box=None):
    """
    Higher = more likely the 'main' face.
    Mix: size (close) + center preference (where you're looking) + stability (matches previous).
    """
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    area_norm = (bw * bh) / float(w * h)

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    dx = (cx - 0.5 * w) / (0.5 * w)
    dy = (cy - 0.5 * h) / (0.5 * h)
    center_dist = (dx * dx + dy * dy) ** 0.5
    center_score = 1.0 - min(1.0, center_dist)  # 1 near center, 0 near edge

    stab = 0.0
    if prev_box is not None:
        stab = iou(prev_box, box)

    return 0.60 * area_norm + 0.30 * center_score + 0.10 * stab


def pick_primary_face(boxes, frame_shape, current_box, switch_streak,
                      switch_margin=1.15, switch_need=3, keep_iou=0.35):
    if not boxes:
        return None, 0

    # Best candidate by score
    scored = [(face_score(b, frame_shape, current_box), b) for b in boxes]
    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_box = scored[0]

    if current_box is None:
        return best_box, 0

    # Find which detection best matches the current box (same face)
    best_match = max(boxes, key=lambda b: iou(current_box, b))
    overlap = iou(current_box, best_match)

    if overlap < keep_iou:
        # current target probably gone -> switch immediately
        return best_box, 0

    # IMPORTANT: refresh coordinates to the newest detection for the same face
    refreshed_current = best_match

    cur_score = face_score(refreshed_current, frame_shape, refreshed_current)

    # Switch only if a different face is clearly better for several ticks
    if best_score >= cur_score * switch_margin and iou(best_box, refreshed_current) < 0.60:
        switch_streak += 1
        if switch_streak >= switch_need:
            return best_box, 0
        return refreshed_current, switch_streak

    return refreshed_current, 0


# -----------------------
# Identity smoothing logic
# -----------------------
class IdentitySmoother:
    def __init__(self):
        self.last_id = "Unknown"
        self.last_dist = None
        self.hist = deque(maxlen=VOTE_N)

        # fast-path thresholds (tune)
        self.fast_dist = 0.32
        self.fast_conf = 0.85

    def update(self, cand_id: str, dist: float, conf: float = 0.0) -> Tuple[str, float]:
        self.last_dist = dist

        # ---- FAST PATH: strong match -> immediate stable ----
        if cand_id != "Unknown" and (dist <= self.fast_dist or conf >= self.fast_conf):
            self.last_id = cand_id
            self.hist.clear()
            self.hist.append(cand_id)
            return cand_id, dist

        # ---- Normal hysteresis/threshold logic ----
        if cand_id != "Unknown" and dist <= ACCEPT_T:
            decided = cand_id
        elif dist >= REJECT_T:
            decided = "Unknown"
        else:
            decided = self.last_id  # ambiguous -> stick

        self.hist.append(decided)

        # vote
        counts = {}
        for x in self.hist:
            counts[x] = counts.get(x, 0) + 1
        best, cnt = max(counts.items(), key=lambda kv: kv[1])

        stable = best if cnt >= VOTE_K else "Unknown"
        self.last_id = stable
        return stable, dist


# -----------------------
# Face cloud worker thread
# -----------------------
def cloud_worker(stop_evt, in_q: queue.Queue, out_q: queue.Queue, cloud: CloudRecognizer):
    """
    in_q:  (session_id, crop_bgr)
    out_q: (session_id, person_id, distance, confidence)
    """
    while not stop_evt.is_set():
        try:
            item = in_q.get(timeout=0.1)
        except queue.Empty:
            continue

        if item is None:
            break

        session_id, crop = item

        t0 = time.perf_counter()
        resp = cloud.recognize(crop, session_id=session_id, device_id="pi4")
        t1 = time.perf_counter()

        # log pure client-side "cloud recognize call duration"
        log_lat(trial_id=session_id, session_id=session_id,
                stage="cloud_recognize_http", location="hybrid",
                duration_ms=(t1 - t0) * 1000.0,
                meta={})

        if resp is None:
            continue

        # if resp:
        #     meta = {
        #         "server_align_ms": resp.get("align_ms"),
        #         "server_embed_ms": resp.get("embed_ms"),
        #         "server_search_ms": resp.get("search_ms"),
        #     }
        #     log_lat(..., stage="cloud_server_breakdown", location="cloud", duration_ms=resp.get("server_total_ms", 0), meta=meta)

        pid = resp.get("person_id", "Unknown")
        dist = float(resp.get("distance", 1.0))
        conf = float(resp.get("confidence", 0.0))
        tim = resp.get("timing_ms", {})   # <-- add
        out_q.put((session_id, pid, dist, conf, tim))


# -----------------------
# Doc cloud worker thread
# -----------------------
def doc_worker(stop_evt, in_q: queue.Queue, out_q: queue.Queue):
    """
    in_q:  (req_id, frame_bgr)
    out_q: (req_id, result_dict)
    """
    while not stop_evt.is_set():
        try:
            item = in_q.get(timeout=0.1)
        except queue.Empty:
            continue

        if item is None:
            break

        req_id, frame = item
        try:
            frame2 = resize_max_edge_local(frame, DOC_MAX_EDGE)
            jpg = encode_jpg_frame(frame2, DOC_JPEG_QUALITY)
            if jpg is None:
                out_q.put((req_id, {"error": "encode_failed"}))
                continue

            files = {"image": ("doc.jpg", jpg, "image/jpeg")}

            t0 = time.perf_counter()
            r = requests.post(DOC_SERVER_URL, files=files, headers=AUTH_HEADERS, timeout=DOC_TIMEOUT_S)
            t1 = time.perf_counter()

            log_lat(trial_id=req_id, session_id="", stage="doc_http", location="hybrid",
                    duration_ms=(t1 - t0) * 1000.0,
                    meta={"status_code": r.status_code})

            r.raise_for_status()

            # Parse JSON
            payload = r.json()

            # Print / write whatever the server put in "file"
            file_field = payload.get("file", None)
            if file_field is not None:
                print("[doc][file]", file_field)
                write_doc_status(file_field)

            out_q.put((req_id, payload))
        except Exception as e:
            out_q.put((req_id, {"error": f"doc_request_failed: {str(e)}"}))

# # DOCUMENT LOCAL TEST
# from face_detection.document_pipeline import DocumentProcessor

# _doc_proc = DocumentProcessor(
#     ocr_interval_secs=0.8,
#     doc_stable_frames=1,     # IMPORTANT for worker mode
#     llm_min_interval_secs=6.0,
#     llm_enabled=True,
#     paddle_max_side=512,
#     min_doc_area_ratio=0.05, 
#     epsilon_frac=0.05,
# )

# def doc_worker(stop_evt, in_q: queue.Queue, out_q: queue.Queue):
#     """
#     in_q:  (req_id, frame_bgr)
#     out_q: (req_id, result_dict_or_none)
#     """
#     while not stop_evt.is_set():
#         try:
#             item = in_q.get(timeout=0.1)
#         except queue.Empty:
#             continue

#         if item is None:
#             break

#         req_id, frame = item

#         try:
#             res = _doc_proc.process_document_pipeline(frame)

#             file_field = None

#             if res is not None:
#                 file_field = res.get("file", None)
#             # if file_field is not None:
#             #     print("[doc][file]", file_field)
#             #     write_doc_status(file_field)
#             error = res.get("error", None)
#             print(error)

#             # Only write strings to the overlay
#             if isinstance(file_field, str) and file_field.strip():
#                 print("[doc][file]", file_field)
#                 write_doc_status(file_field)
#             elif file_field is not None and not isinstance(file_field, str):
#                 # debug: you can see when you're accidentally sending a list/dict
#                 print("[doc][file] (non-string ignored)", type(file_field), file_field)
#             elif error is not None:
#                 print(error)

#             # ALWAYS ACK so the main loop can clear pending_doc
#             out_q.put((req_id, res))

#         except Exception as e:
#             out_q.put((req_id, {"error": f"doc_local_failed: {str(e)}"}))


# -----------------------
# Session process control (local mic capture)
# -----------------------
def stop_active_session(active_session, stop_event):
    if active_session is not None and stop_event is not None:
        try:
            stop_event.set()
        except Exception:
            pass
        try:
            active_session.join(timeout=1.0)
        except Exception:
            pass
    return None, None


def start_new_session_for_pid(pid: str, t0_face_present, current_session_id):
    """
    Start a new start_session() process for this person_id.
    """
    face_num = person_id_to_face_num(pid)
    if face_num is None:
        print(f"[session] cannot parse face_id from '{pid}', not starting session.")
        return None, None
    
    trial_id = f"session_{face_num}_{int(time.time())}"
    t0 = time.perf_counter()
    ctx = _get_context(face_num)
    t1 = time.perf_counter()
    log_lat(trial_id, face_num, "get_context_http", "cloud", (t1 - t0) * 1000.0)

    has_any_context = bool(
        (ctx.get("summary") or "").strip()
        or (ctx.get("notes2") or "").strip()
        or (ctx.get("tasks") or [])
        or (ctx.get("events") or [])
    )

    t0 = time.perf_counter()
    if has_any_context:
        context_to_overlay(ctx, False)
        stage = "overlay_context_render"
    else:
        status_to_overlay("Recording...")
        stage = "overlay_status_render"
    t1 = time.perf_counter()
    log_lat(trial_id, face_num, stage, "edge", (t1 - t0) * 1000.0)

    t_end = time.perf_counter()
    if t0_face_present is not None:
        log_lat(current_session_id or trial_id, face_num,
                "face_present_to_first_overlay", "hybrid",
                (t_end - t0_face_present) * 1000.0)

    stop_event = mp.Event()
    proc = mp.Process(target=start_session, args=(face_num, stop_event, t0_face_present, current_session_id), daemon=True)
    proc.start()
    print(f"[session] started for {pid} (face_id={face_num})")
    return proc, stop_event


# -----------------------
# Main loop
# -----------------------
def run_face_loop():
    stream = get_camera_stream()
    detector = FaceDetector()

    cloud = CloudRecognizer(
        url=RECOG_SERVER_BASE,
        timeout_s=CLOUD_TIMEOUT_S,
        min_interval_s=SEND_INTERVAL_S,
        jpeg_quality=JPEG_QUALITY,
        face_size=CLOUD_FACE_SIZE,
        bearer_token=DEVICE_TOKEN,
    )

    # Async recognition plumbing (face)
    in_q = queue.Queue(maxsize=1)
    out_q = queue.Queue()
    cloud_stop = threading.Event()
    t = threading.Thread(target=cloud_worker, args=(cloud_stop, in_q, out_q, cloud), daemon=True)
    t.start()

    id_smoother = IdentitySmoother()

    last_faces = []
    no_face_count = 0
    last_detect_t = 0.0

    send_times = {}  # session_id -> perf_counter timestamp when we queued a crop
    doc_send_times = {}  # req_id -> perf_counter

    primary_box = None
    switch_streak = 0

    # Face presence session (camera-side)
    current_session_id = None
    pending_cloud = False
    pending_cloud_since = 0.0

    PENDING_DEADLINE_S = 1.2  # allow resend if cloud request is taking too long

    # Latest recognition numbers
    last_dist = 1.0
    last_conf = 0.0

    # -----------------------
    # Threshold dataset state
    # -----------------------
    # gt_mode = GT_MODE_ENV if GT_MODE_ENV in ("known", "unknown") else "unknown"
    # true_id = TRUE_ID_ENV if gt_mode == "known" else ""
    # log_enabled = True
    # collect_start_t = time.time()

    # if COLLECT_THRESH:
    #     ensure_csv_header(THRESH_CSV_PATH)
    #     print(f"[collect] Threshold dataset logging ON → {THRESH_CSV_PATH}")

    ensure_lat_header(LAT_CSV_PATH)
    print(f"[collect] Latency logging ON → {LAT_CSV_PATH}")

    # Unknown/enroll state
    enroll_prompt_sent = False
    consecutive_unknown = 0
    pending_unknown = False
    overlay_owner = "none"   # "none" | "doc" | "enroll"

    recent_crops = deque(maxlen=12)

    # Local mic session process state
    active_session = None
    stop_event = None
    last_session_user = None  # person_id string for which mic session is active

    # auto view
    last_auto_view_t = 0.0

    # clear file
    clear_enroll_prompt()
    if overlay_owner == "enroll":
        overlay_owner = "none"

    # -----------------------
    # DOC CLOUD plumbing
    # -----------------------
    doc_in_q = queue.Queue(maxsize=1)
    doc_out_q = queue.Queue()
    doc_stop = threading.Event()
    doc_t = threading.Thread(target=doc_worker, args=(doc_stop, doc_in_q, doc_out_q), daemon=True)
    doc_t.start()

    pending_doc = False
    pending_doc_id = None
    last_doc_send_t = 0.0
    no_face_since = None
    doc_req_counter = 0

    def reset_face_session():
        nonlocal overlay_owner
        nonlocal current_session_id, pending_cloud, last_dist, last_conf
        nonlocal enroll_prompt_sent, consecutive_unknown, pending_unknown, last_auto_view_t
        nonlocal active_session, stop_event, last_session_user
        nonlocal primary_box, switch_streak
        nonlocal pending_doc, pending_doc_id, no_face_since

        current_session_id = None
        pending_cloud = False
        last_dist, last_conf = 1.0, 0.0
        primary_box = None
        switch_streak = 0

        if enroll_prompt_sent:
            clear_enroll_prompt()
            if overlay_owner == "enroll":
                overlay_owner = "none"
        enroll_prompt_sent = False
        consecutive_unknown = 0
        pending_unknown = False

        last_auto_view_t = 0.0

        flush_queue(in_q)
        flush_queue(out_q)
        recent_crops.clear()

        # stop local mic session when face leaves
        active_session, stop_event = stop_active_session(active_session, stop_event)
        last_session_user = None

        # reset smoother so we don't “stick” identity across sessions
        id_smoother.last_id = "Unknown"
        id_smoother.hist.clear()

        # reset doc state
        pending_doc = False
        pending_doc_id = None
        no_face_since = None
        flush_queue(doc_in_q)
        flush_queue(doc_out_q)

    try:
        while True:
            ret, frame = stream.read()
            if not ret:
                break

            now = time.perf_counter()
            if (now - last_detect_t) >= DETECT_PERIOD:
                t0 = time.perf_counter()
                last_faces = detector.detect(frame)
                t1 = time.perf_counter()
                if len(last_faces) > 0:
                    log_lat(trial_id="frame", session_id=current_session_id or "",
                            stage="local_face_detect", location="edge",
                            duration_ms=(t1 - t0) * 1000.0,
                            meta={"num_faces": len(last_faces)})
                last_detect_t = now

            faces = last_faces

            # --- Drain face cloud results ---
            while True:
                try:
                    sid, pid, dist, conf, tim= out_q.get_nowait()
                except queue.Empty:
                    break

                t_recv = time.perf_counter()
                t_send = send_times.get(sid, None)

                if t_send is not None:
                    log_lat(trial_id=sid, session_id=sid,
                            stage="pi_send_to_recv", location="hybrid",
                            duration_ms=(t_recv - t_send) * 1000.0,
                            meta={"pid": pid, "dist": dist, "conf": conf})
                
                # tim = {"align":..., "embed":..., "search":..., "total":...}
                if isinstance(tim, dict) and tim:
                    log_lat(sid, "", "recog_align_server",  "cloud", float(tim.get("align", 0.0)),
                            meta={"pred_id": pid, "dist": dist, "conf": conf})
                    log_lat(sid, "", "recog_embed_server",  "cloud", float(tim.get("embed", 0.0)),
                            meta={"pred_id": pid, "dist": dist, "conf": conf})
                    log_lat(sid, "", "recog_search_server", "cloud", float(tim.get("search", 0.0)),
                            meta={"pred_id": pid, "dist": dist, "conf": conf})
                    log_lat(sid, "", "recog_total_server", "cloud", float(tim.get("total", 0.0)),
                            meta={"pred_id": pid, "dist": dist, "conf": conf})

                if sid != current_session_id:
                    continue

                pending_cloud = False
                last_dist, last_conf = dist, conf

                # ---- Threshold dataset logging (log raw server output) ----
                # if COLLECT_THRESH and log_enabled:
                #     ts_iso = datetime.utcnow().isoformat()

                #     # Determine ground truth state
                #     gt = gt_mode
                #     tid = true_id if gt == "known" else ""

                #     # Define correctness ONLY for known trials
                #     correct = 1 if (gt == "known" and pid == tid) else 0

                #     append_trial_row(THRESH_CSV_PATH, {
                #         "ts_iso": ts_iso,
                #         "session_id": sid,
                #         "ground_truth": gt,
                #         "true_id": tid,
                #         "pred_id": pid,
                #         "distance": dist,
                #         "confidence": conf,
                #         "correct": correct,
                #         "face_present": 1,  # this callback only happens when you sent a face crop
                #     })

                stable_id, _ = id_smoother.update(pid, dist, conf)

                if stable_id != "Unknown":
                    consecutive_unknown = 0
                    pending_unknown = False

                    if enroll_prompt_sent:
                        clear_enroll_prompt()
                        enroll_prompt_sent = False
                        if overlay_owner == "enroll":
                            overlay_owner = "none"

                    # Start/replace local mic session when stable user changes
                    if stable_id != last_session_user:
                        active_session, stop_event = stop_active_session(active_session, stop_event)
                        active_session, stop_event = start_new_session_for_pid(stable_id, t0_face_present, current_session_id)
                        last_session_user = stable_id

                    # Auto add “new view” (server-side) if match is plausible
                    if AUTO_VIEW_ENABLED and len(recent_crops) > 0:
                        now2 = time.time()
                        if (now2 - last_auto_view_t) >= AUTO_VIEW_MIN_INTERVAL_S:
                            lo, hi = AUTO_VIEW_CONF_BAND
                            if lo <= conf <= hi:
                                best_crop = recent_crops[-1]
                                enrolled = enroll_on_server(best_crop, person_id=stable_id, session_id=current_session_id)
                                if enrolled is not None:
                                    last_auto_view_t = now2
                                    print(f"[auto-view] added view for {stable_id} (conf={conf:.2f})")

                else:
                    # Unknown logic ONLY if a face is currently present
                    if faces and dist >= REJECT_T:
                        consecutive_unknown += 1
                        pending_unknown = True
                    else:
                        consecutive_unknown = 0
                        pending_unknown = False

                    if pending_unknown and consecutive_unknown >= UNKNOWN_THRESHOLD:
                        if not enroll_prompt_sent:
                            send_enroll_prompt()
                            enroll_prompt_sent = True
                            overlay_owner = "enroll"

                    # If user becomes unknown, stop session
                    if last_session_user is not None:
                        active_session, stop_event = stop_active_session(active_session, stop_event)
                        last_session_user = None

            # --- Drain doc cloud results ---
            while True:
                try:
                    rid, res = doc_out_q.get_nowait()
                except queue.Empty:
                    break

                if not pending_doc or rid != pending_doc_id:
                    continue

                pending_doc = False
                pending_doc_id = None

                # if nothing new this tick, just ignore
                if res is None:
                    continue

                if isinstance(res, dict) and res.get("error"):
                    print("[doc] error:", res["error"])
                    write_doc_status(res["error"])
                else:
                    print("\n[doc-cloud] structured output")
                    txt = res.get("text", "")
                    if txt:
                        print(txt[:800])
                    print("Events:", json.dumps(res.get("structured_events", []), indent=2))
                    print("QA:", json.dumps(res.get("qa", []), indent=2))
                    write_doc_status(res.get("file", None))
                    overlay_owner = "doc"
                
                t_display = time.perf_counter()
                t_press = doc_send_times.get(rid)
                print("the doc id we are trying to get is: ", rid)
                if t_press is not None:
                    press_to_display_ms = (t_display - t_press) * 1000.0
                tim = (res or {}).get("timing_ms", {})
                dw = tim.get("detect_warp")
                ocr = tim.get("ocr")
                llm = tim.get("llm")
                words = (res or {}).get("ocr_words")

                ok = (res is not None) and (not res.get("error"))

                # total (press → overlay updated)
                log_lat(trial_id=rid, session_id="", stage="doc_total_press_to_display", location="hybrid",
                        duration_ms=press_to_display_ms,
                        meta={"ok": ok, "words": words})

                # server-side stages (already measured on server)
                if dw is not None:
                    log_lat(trial_id=rid, session_id="", stage="doc_detect_warp", location="cloud",
                            duration_ms=float(dw), meta={"ok": ok})

                if ocr is not None:
                    log_lat(trial_id=rid, session_id="", stage="doc_ocr", location="cloud",
                            duration_ms=float(ocr), meta={"ok": ok, "words": words})

                if llm is not None:
                    log_lat(trial_id=rid, session_id="", stage="doc_llm", location="cloud",
                            duration_ms=float(llm), meta={"ok": ok})

            # --- Main per-frame logic ---
            if faces:
                if no_face_since is not None:
                    # _doc_proc.on_face_present() // LOCAL VERSION
                    if overlay_owner == "doc":
                        write_doc_status(" ")
                        # print("clearinggggggg")
                        overlay_owner = "none"

                no_face_since = None
                no_face_count = 0

                # box = pick_largest_face(faces)
                primary_box, switch_streak = pick_primary_face(
                    faces, frame.shape, primary_box, switch_streak,
                    switch_margin=1.15,
                    switch_need=3,
                    keep_iou=0.35
                )
                box = primary_box
                if box is None:
                    continue

                x1, y1, x2, y2 = map(int, box)

                if current_session_id is None:
                    current_session_id = str(uuid.uuid4())
                    t0_face_present = time.perf_counter()   # <-- THIS is “user entered frame”
                    pending_cloud = False
                    consecutive_unknown = 0
                    pending_unknown = False
                    if enroll_prompt_sent:
                        clear_enroll_prompt()
                        if overlay_owner == "enroll":
                            overlay_owner = "none"
                    enroll_prompt_sent = False
                    flush_queue(in_q)
                    flush_queue(out_q)
                    recent_crops.clear()

                    id_smoother.last_id = "Unknown"
                    id_smoother.hist.clear()

                crop = crop_with_padding(frame, [x1, y1, x2, y2], pad=0.25)
                crop = resize_max_edge(crop, 480)
                if crop.size != 0:
                    recent_crops.append(crop)

                # If cloud request is taking too long, allow re-send
                if pending_cloud and (time.time() - pending_cloud_since) > PENDING_DEADLINE_S:
                    pending_cloud = False

                # Trigger recognition
                if (
                    crop.size != 0
                    and (not pending_cloud)
                    and cloud.can_send()
                    and face_big_enough(box, frame.shape)
                ):
                    flush_queue(in_q)
                    try:
                        in_q.put_nowait((current_session_id, crop))
                        send_times[current_session_id] = time.perf_counter()
                        pending_cloud = True
                        pending_cloud_since = time.time()
                    except queue.Full:
                        pass

                # Debug draw
                if SHOW_DEBUG_WINDOW:
                    stable_label = id_smoother.last_id

                    if stable_label == "Unknown":
                        label = "Unknown"
                        color = (0, 255, 255)
                    else:
                        label = stable_label
                        color = (0, 255, 0)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    font = cv2.FONT_HERSHEY_SIMPLEX
                    scale = 0.7
                    thickness = 2
                    margin = 10

                    (text_w, text_h), _ = cv2.getTextSize(label, font, scale, thickness)

                    fx, fy = frame.shape[1], frame.shape[0]
                    text_x = fx - text_w - margin
                    text_y = margin + text_h

                    cv2.putText(frame, label, (text_x, text_y), font, scale, color, thickness)

            else:
                no_face_count += 1
                if no_face_count >= MISSING_THRESHOLD:
                    # Only reset face-related state if we were previously in a face session
                    if current_session_id is not None or primary_box is not None or last_session_user is not None:
                        reset_face_session()
                    no_face_count = 0

                if enroll_prompt_sent:
                    clear_enroll_prompt()
                    enroll_prompt_sent = False
                    if overlay_owner == "enroll":
                        overlay_owner = "none"

                if no_face_since is None:
                    no_face_since = time.time()
                    last_doc_send_t = time.time() - DOC_SEND_INTERVAL_S   # allow immediate send after 0.8s

                # -----------------------
                # DOC CLOUD send (rate-limited, non-blocking)
                # -----------------------
                pass 

            # if COLLECT_THRESH and COLLECT_SECS > 0:
            #     if (time.time() - collect_start_t) > (WARMUP_SECS + COLLECT_SECS):
            #         print("[collect] done")
            #         break
                
            # --- UI / key handling ---
            if SHOW_DEBUG_WINDOW:
                cv2.imshow("Rekall View", frame)
                key = cv2.waitKey(10) & 0xFF
            else:
                key = 0
                time.sleep(0.005)

            if key == ord('q'):
                clear_enroll_prompt()
                break

            # Press 'y' to enroll unknown / trigger doc detection
            if key == ord('y'):

                # Case 1: Enroll unknown face
                if pending_unknown and len(recent_crops) > 0:
                    best_crop = recent_crops[-1]
                    new_pid = enroll_on_server(best_crop, person_id=None, session_id=current_session_id)
                    print(f"[enroll] face")
                    if new_pid:
                        print(f"[enroll] enrolled as {new_pid}")

                        if enroll_prompt_sent:
                            clear_enroll_prompt()
                            enroll_prompt_sent = False
                            if overlay_owner == "enroll":
                                overlay_owner = "none"
                        consecutive_unknown = 0
                        pending_unknown = False

                        # Immediately start a local mic session for the new user
                        active_session, stop_event = stop_active_session(active_session, stop_event)
                        active_session, stop_event = start_new_session_for_pid(stable_id, t0_face_present, current_session_id)
                        last_session_user = new_pid

                        # Make smoother latch quickly
                        id_smoother.last_id = new_pid
                        id_smoother.hist.clear()
                        id_smoother.hist.append(new_pid)

                # Case 2: Manual document capture (NO FACE present)
                elif not faces:

                    print("[doc] manual capture triggered")

                    sharpest = None
                    best_score = 0.0

                    for _ in range(3):
                        ret2, f2 = stream.read()
                        if not ret2:
                            continue

                        gray = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
                        score = cv2.Laplacian(gray, cv2.CV_64F).var()

                        if score > best_score:
                            best_score = score
                            sharpest = f2.copy()

                        time.sleep(0.08)

                    if sharpest is not None and not pending_doc:
                        write_doc_status("Processing document...")
                        overlay_owner = "doc"
                        print("[doc] processing synchronously...")

                        doc_req_counter += 1
                        pending_doc_id = f"doc_{doc_req_counter}"

                        t_press = time.perf_counter()
                        doc_send_times[pending_doc_id] = t_press

                        flush_queue(doc_in_q)

                        try:
                            doc_in_q.put_nowait((pending_doc_id, sharpest))
                            pending_doc = True
                            print("[doc] queued to cloud worker")
                        except queue.Full:
                            pending_doc = False
                            pending_doc_id = None

    finally:
        cloud_stop.set()
        try:
            in_q.put_nowait(None)
        except Exception:
            pass

        doc_stop.set()
        try:
            doc_in_q.put_nowait(None)
        except Exception:
            pass

        active_session, stop_event = stop_active_session(active_session, stop_event)

        stream.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_face_loop()
