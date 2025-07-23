import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
from flask import Flask, request, jsonify

from context_memory_engine.context_engine import ContextEngine
from context_memory_engine.stt_backend import init_stt_backend
from context_memory_engine.summarization_backend import summarise_text

app = Flask(__name__)

db_path = Path(os.getenv("CTX_DB_PATH", "context.db"))
engine = ContextEngine(db_path=db_path)

stt = init_stt_backend(prefer_whisper=True)

@app.route("/health", methods=["GET"])
def health() -> tuple[str, int]:
    return "Context-Engine alive", 200


@app.route("/transcribe", methods=["POST"])
def transcribe() -> tuple[Dict[str, Any], int]:
    if "audio" not in request.files:
        return {"error": "audio file missing"}, 400

    try:
        rate = int(request.form["rate"])
    except Exception:
        return {"error": "invalid or missing 'rate' field"}, 400

    pcm_bytes = request.files["audio"].read()
    pcm16 = np.frombuffer(pcm_bytes, dtype=np.int16)

    try:
        text = stt.transcribe(pcm16, rate)
    except Exception as e:
        return {"error": str(e)}, 500

    return {"text": text}, 200


@app.route("/add_session", methods=["POST"])
def add_session() -> tuple[Dict[str, Any], int]:
    data = request.get_json(force=True)
    fid = data.get("face_id")
    text = data.get("text", "")
    if fid is None:
        return {"error": "face_id missing"}, 400

    ctx = engine.add_conversation_session(fid, text)
    return ctx, 200


@app.route("/context", methods=["POST"])
def get_context() -> tuple[Dict[str, Any], int]:
    data = request.get_json(force=True)
    fid = data.get("face_id")
    if fid is None:
        return {"error": "face_id missing"}, 400

    return engine.get_context(fid), 200

@app.route("/summarize", methods=["POST"])
def summarize() -> tuple[Dict[str, Any], int]:
    txt = request.get_json(force=True).get("text", "")
    return {"summary": summarise_text(txt)}, 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)))
