# recognition_server.py --> goes on server + put w600k_r50.onnx on server 
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import lmdb
import numpy as np
import hnswlib
import onnxruntime as ort
from PIL import Image
from flask import Flask, request, jsonify

from facenet_pytorch import MTCNN

# Config
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

MODEL_PATH = os.getenv("ARCFACE_ONNX", "w600k_r50.onnx")

DB_PATH = os.getenv("FACE_DB_LMDB", "face_db.lmdb")
IDX_PATH = os.getenv("FACE_INDEX", "faces.idx")

DIM = int(os.getenv("FACE_DIM", "512"))
MAX_ELEMENTS = int(os.getenv("FACE_MAX", "10000"))

# HNSW settings
HNSW_M = int(os.getenv("HNSW_M", "16"))
HNSW_EF_CONSTRUCTION = int(os.getenv("HNSW_EF_CONSTRUCTION", "200"))
HNSW_EF = int(os.getenv("HNSW_EF", "50"))

# Distance threshold for cosine space.
# For hnswlib cosine space: distances are in [0,2] roughly (1 - cosine similarity scaled)
# TODO: TUNE THIS IF NEEDED
ACCEPT_DISTANCE = float(os.getenv("ACCEPT_DISTANCE", "0.35"))

# App init
app = Flask(__name__)

# LMDB env
_env = lmdb.open(DB_PATH, map_size=1 << 30, subdir=False, lock=True, readahead=False, meminit=False)

def _txn(write: bool = False):
    return _env.begin(write=write)

# HNSW index
_index = hnswlib.Index(space="cosine", dim=DIM)
if Path(IDX_PATH).exists():
    _index.load_index(IDX_PATH)
else:
    _index.init_index(max_elements=MAX_ELEMENTS, ef_construction=HNSW_EF_CONSTRUCTION, M=HNSW_M)
_index.set_ef(HNSW_EF)

def save_index():
    _index.save_index(IDX_PATH)

# MTCNN - returns aligned face if image_size=112
mtcnn = MTCNN(image_size=112, margin=10, post_process=True, keep_all=False, device="cpu")

# ArcFace ONNX
sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name

def preprocess_arcface(face_bgr_112: np.ndarray) -> np.ndarray:
    """
    face_bgr_112: (112,112,3) BGR uint8
    returns: (1,3,112,112) float32
    """
    img = face_bgr_112.astype(np.float32)
    img = (img - 127.5) / 128.0
    img = np.transpose(img, (2, 0, 1))[None, ...]
    return img

def embed_face(face_bgr_112: np.ndarray) -> np.ndarray:
    inp = preprocess_arcface(face_bgr_112)
    emb = sess.run(None, {input_name: inp})[0][0]
    emb = emb / (np.linalg.norm(emb) + 1e-9)
    return emb.astype(np.float32)

def decode_image_from_request() -> Optional[np.ndarray]:
    """
    Expects multipart file field name 'image' (like the CloudRecognizer sends).
    Returns BGR image np.ndarray or None.
    """
    if "image" not in request.files:
        return None
    data = request.files["image"].read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

def mtcnn_align_112(bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    Runs MTCNN on the input image and returns a 112x112 aligned face as BGR uint8.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)

    face = mtcnn(pil)  # torch tensor CHW float in [0,1], size 3x112x112, or None
    if face is None:
        return None

    # Convert torch tensor -> numpy HWC uint8
    face = face.permute(1, 2, 0).cpu().numpy()  # 112x112x3 float [0,1]
    face = (face * 255.0).clip(0, 255).astype(np.uint8)
    face_bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
    return face_bgr

def query_embedding(emb: np.ndarray, k: int = 1) -> Optional[Tuple[str, float]]:
    """
    Returns (person_id, distance) or None if empty index.
    """
    count = _index.get_current_count()
    if count == 0:
        return None

    kq = min(k, count)
    _index.set_ef(max(HNSW_EF, kq))
    labels, distances = _index.knn_query(emb.reshape(1, -1), k=kq)

    best_lbl = int(labels[0][0])
    best_dist = float(distances[0][0])

    with _txn(write=False) as txn:
        raw = txn.get(str(best_lbl).encode())
        if raw is None:
            return ("Unknown", best_dist)
        return (raw.decode(), best_dist)

def enroll_embedding(person_id: str, emb: np.ndarray) -> int:
    """
    Adds embedding to HNSW and stores label->person_id in LMDB.
    Returns numeric label used.
    """
    idx = int(_index.get_current_count())
    _index.add_items(emb.reshape(1, -1), ids=np.array([idx], dtype=np.int64))
    save_index()
    with _txn(write=True) as txn:
        txn.put(str(idx).encode(), person_id.encode())
    return idx

# Routes
@app.route("/health", methods=["GET"])
def health():
    return "Recognition server alive", 200

@app.route("/recognize", methods=["POST"])
def recognize() -> Tuple[Dict[str, Any], int]:
    """
    Input: multipart form with 'image' and optional fields 'session_id', 'device_id'
    Output JSON: {"person_id": "..."/"Unknown", "confidence": float, "distance": float}
    """
    img = decode_image_from_request()
    if img is None:
        return {"error": "missing multipart field 'image'"}, 400

    face_112 = mtcnn_align_112(img)
    if face_112 is None:
        return {"person_id": "Unknown", "confidence": 0.0, "distance": 1.0}, 200

    emb = embed_face(face_112)
    res = query_embedding(emb, k=1)
    if res is None:
        return {"person_id": "Unknown", "confidence": 0.0, "distance": 1.0}, 200

    person_id, dist = res

    # Convert distance to a confidence value
    # Tune ACCEPT_DISTANCE
    if person_id == "Unknown":
        return {"person_id": "Unknown", "confidence": 0.0, "distance": dist}, 200

    is_match = dist <= ACCEPT_DISTANCE
    if not is_match:
        return {"person_id": "Unknown", "confidence": 0.0, "distance": dist}, 200

    # Confidence heuristic: closer distance -> higher confidence
    conf = float(max(0.0, min(1.0, 1.0 - (dist / max(ACCEPT_DISTANCE, 1e-6)))))
    return {"person_id": person_id, "confidence": conf, "distance": dist}, 200

@app.route("/enroll", methods=["POST"])
def enroll() -> Tuple[Dict[str, Any], int]:
    """
    If person_id provided: add a new view for that person_id.
    If person_id missing: auto-assign next user_N and enroll.
    Returns {"person_id": "..."}.
    """
    img = decode_image_from_request()
    if img is None:
        return {"error": "missing multipart field 'image'"}, 400

    face_112 = mtcnn_align_112(img)
    if face_112 is None:
        return {"error": "no face found"}, 400

    # If provided, use it, otherwise generate user_N
    person_id = request.form.get("person_id")
    if not person_id:
        with _txn(write=True) as txn:
            key = b"__next_user_id__"
            raw = txn.get(key)
            if raw is None:
                # initialize counter by scanning existing entries once
                max_n = -1
                cur = txn.cursor()
                for _, v in cur:
                    try:
                        s = v.decode()
                        if s.startswith("user_"):
                            n = int(s.split("_")[1])
                            max_n = max(max_n, n)
                    except Exception:
                        pass
                next_id = max_n + 1
            else:
                next_id = int(raw.decode())

            person_id = f"user_{next_id}"
            txn.put(key, str(next_id + 1).encode())

    emb = embed_face(face_112)
    label = enroll_embedding(person_id, emb)
    return {"ok": True, "person_id": person_id, "label": label}, 200


if __name__ == "__main__":
    print(f"[recognition] starting on {HOST}:{PORT}")
    print(f"[recognition] model={MODEL_PATH} db={DB_PATH} idx={IDX_PATH} accept_dist={ACCEPT_DISTANCE}")
    app.run(host=HOST, port=PORT)
