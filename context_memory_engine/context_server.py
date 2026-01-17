import os
from pathlib import Path
from typing import Any, Dict, Tuple
from flask import Flask, request

from context_memory_engine.context_engine import ContextEngine
from context_memory_engine.stt_backend import init_stt_backend
from context_memory_engine.summarization_backend import summarise_text

app = Flask(__name__)

db_path = Path(os.getenv("CTX_DB_PATH", "context.db"))
engine = ContextEngine(db_path)

API_KEY = os.getenv("CTX_API_KEY", "")

def _auth_ok(req) -> bool:
    if not API_KEY:
        return True  # allow if you haven't set a key yet (dev)
    return req.headers.get("X-API-Key", "") == API_KEY

@app.before_request
def require_auth():
    if request.path == "/health":
        return None
    if not _auth_ok(request):
        return {"error": "unauthorized"}, 401
    return None


@app.route("/health", methods=["GET"])
def health() -> Tuple[str, int]:
    return "Context-Engine alive", 200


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
