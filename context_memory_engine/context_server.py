# context_server.py
import os
from pathlib import Path
from typing import Any, Dict, Tuple
import io

import numpy as np
from flask import Flask, request

from context_memory_engine.context_engine import ContextEngine
from context_memory_engine.stt_backend import init_stt_backend
from context_memory_engine.summarization_backend import summarise_text

app = Flask(__name__)

db_path = Path(os.getenv("CTX_DB_PATH", "context.db"))
engine = ContextEngine(db_path)

stt = init_stt_backend(prefer_whisper=True)


@app.route("/health", methods=["GET"])
def health() -> Tuple[str, int]:
    return "Context-Engine alive", 200


@app.route("/transcribe", methods=["POST"])
def transcribe() -> Tuple[Dict[str, Any], int]:
    if "audio" not in request.files:
        return {"error": "audio file missing"}, 400

    rate_raw = request.form.get("rate", "")
    try:
        rate = int(rate_raw) if rate_raw else 16000
    except Exception:
        return {"error": "invalid 'rate' field"}, 400

    data = request.files["audio"].read()
    if not data:
        return {"error": "empty audio payload"}, 400

    pcm16 = None
    sr = rate

    # Prefer decoding as WAV/containers; fallback to raw PCM16
    try:
        import soundfile as sf
        audio, sr2 = sf.read(io.BytesIO(data), dtype="int16", always_2d=False)
        if isinstance(audio, np.ndarray) and audio.ndim == 2:
            audio = audio.mean(axis=1).astype(np.int16)
        pcm16 = np.asarray(audio, dtype=np.int16).reshape(-1)
        sr = int(sr2) if sr2 else rate
    except Exception:
        if len(data) % 2 != 0:
            return {"error": "audio must be WAV or raw 16-bit PCM (even number of bytes)"}, 400
        pcm16 = np.frombuffer(data, dtype=np.int16).reshape(-1)

    try:
        text = stt.transcribe(pcm16, sr)
    except Exception as e:
        return {"error": str(e)}, 500

    return {"text": (text or "").strip()}, 200


@app.route("/add_session", methods=["POST"])
def add_session() -> Tuple[Dict[str, Any], int]:
    data = request.get_json(force=True) or {}
    fid = data.get("face_id")
    text = data.get("text", "")

    if fid is None:
        return {"error": "face_id missing"}, 400

    try:
        ctx = engine.add_conversation_session(fid, text)
    except Exception as e:
        return {"error": str(e)}, 500

    return ctx, 200


@app.route("/context", methods=["POST"])
def get_context() -> Tuple[Dict[str, Any], int]:
    data = request.get_json(force=True) or {}
    fid = data.get("face_id")
    if fid is None:
        return {"error": "face_id missing"}, 400
    return engine.get_context(fid), 200


@app.route("/summarize", methods=["POST"])
def summarize() -> Tuple[Dict[str, Any], int]:
    txt = (request.get_json(force=True) or {}).get("text", "")
    return {"summary": summarise_text(txt)}, 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)))
