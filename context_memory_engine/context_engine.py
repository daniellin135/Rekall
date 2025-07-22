from __future__ import annotations
import json, sqlite3
from datetime import datetime, timezone
from pathlib import Path
# from transformers import pipeline
import re

# from context_memory_engine.constants import ISO_FMT

# summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

def llm_summarise(prompt):
    input_length = len(prompt.split())
    max_length = max(14, input_length)  
    min_length = min(20, input_length) 
    # result = summarizer(prompt, max_length=max_length, min_length=min_length, do_sample=False)
    return result[0]["summary_text"]

class ContextEngine:
    def __init__(self):
        self.db_path = Path("context.db")
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS person_ctx (
                   face_id TEXT PRIMARY KEY,
                   ctx_json TEXT NOT NULL
               )"""
        )
        self.conn.commit()

    def buffer_sentence(self, face_id, sentence):
        ctx = self._load(face_id)
        # history = ctx.setdefault("history", [])
        # history.append(sentence)
        # ctx["history"] = history
        self._save(face_id, ctx)

    def summarize(self, face_id):
        ctx = self._load(face_id)
        history = ctx.get("history", [])
        # Add period if missing for each sentence
        sentences = [(s if re.search(r'[.!?]$', s) else s.strip() + '.') for s in history]
        # Summarize recent
        recent_utts = sentences
        ctx["summary_recent"] = llm_summarise(" ".join(recent_utts))
        # Summarize long
        ctx["summary_long"] = ""
        # ctx["summary_long"] = llm_summarise(" ".join(sentences))
        self._save(face_id, ctx)
        return {
            "summary_recent": ctx["summary_recent"],
            "summary_long": ctx["summary_long"],
        }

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
