"""
Minimal long-term memory:
  • summary_recent   (last 2–3 sentence recap)
  • summary_long     (stable 1–3 sentence)
"""
from __future__ import annotations
import json, sqlite3
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from transformers import pipeline

from context_memory_engine.constants import BUFFER_LIMIT, ISO_FMT

# loading pre-trained transformer model for text summarization
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

def llm_summarise(prompt):
    result = summarizer(prompt, max_length=60, min_length=20, do_sample=False)
    return result[0]["summary_text"]

class ContextEngine:
    def __init__(self):
        # creates the db to store the face_id, and context
        self.db_path = Path("context.db")
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS person_ctx (
                   face_id TEXT PRIMARY KEY,
                   ctx_json TEXT NOT NULL
               )"""
        )
        self.conn.commit()
        self._buffers = defaultdict(lambda: deque(maxlen=BUFFER_LIMIT))

    def update_identity(self, face_id, fields):
        ctx = self._load(face_id)
        ident = ctx.setdefault("identity", {})
        ident.update(fields)
        if "first_seen" not in ident:
            ident["first_seen"] = datetime.now(timezone.utc).strftime(ISO_FMT)
        self._save(face_id, ctx)

    def buffer_sentence(self, face_id, sentence):
        self._buffers[face_id].append(sentence)

    def summarise_if_ready(self, face_id: str) -> None:
        buf = self._buffers[face_id]
        if len(buf) < BUFFER_LIMIT:
            return
        recent = self._summarise(list(buf))
        buf.clear()
        self._merge_recent(face_id, recent)
        self._merge_long(face_id)

    def get_context(self, face_id):
        return self._load(face_id)

    def close(self): 
        self.conn.close()

    def _load(self, fid):  
        row = self.conn.execute(
            "SELECT ctx_json FROM person_ctx WHERE face_id=?", (fid,)
        ).fetchone()
        return json.loads(row[0]) if row else {}

    def _save(self, fid, ctx):
        self.conn.execute(
            """INSERT INTO person_ctx(face_id, ctx_json)
               VALUES (?, ?)
               ON CONFLICT(face_id) DO UPDATE SET ctx_json=excluded.ctx_json""",
            (fid, json.dumps(ctx, ensure_ascii=False)),
        )
        self.conn.commit()

    def _summarise(self, sentences):
        return llm_summarise(sentences)

    def _merge_recent(self, fid, recent):
        ctx = self._load(fid)
        ctx["summary_recent"] = recent
        self._save(fid, ctx)

    def _merge_long(self, fid):
        ctx = self._load(fid)
        rec = ctx.get("summary_recent")
        long = ctx.get("summary_long", "")
        prompt = (long+rec)
        ctx["summary_long"] = llm_summarise(prompt)
        self._save(fid, ctx)
