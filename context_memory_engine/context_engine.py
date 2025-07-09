"""
Minimal long-term memory:
  • identity         (name / relationship / first_seen)
  • summary_recent   (last 2-3 sentence recap)
  • summary_long     (stable 1-3 sentence)
"""
from __future__ import annotations
import json, sqlite3
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List

from constants import BUFFER_LIMIT, ISO_FMT

#TODO: replace with OpenAI call
def llm_summarise(prompt: str) -> str:
    """Return first 200 chars (stub).  Swap with real LLM call."""
    return prompt[:200] + ("…" if len(prompt) > 200 else "")

class ContextEngine:
    def __init__(self, db_path: str | Path = "context.db") -> None:
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS person_ctx (
                   face_id TEXT PRIMARY KEY,
                   ctx_json TEXT NOT NULL
               )"""
        )
        self.conn.commit()
        self._buffers: Dict[str, deque[str]] = defaultdict(
            lambda: deque(maxlen=BUFFER_LIMIT)
        )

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
        prompt = ("Summarise in 2–3 sentences, focusing on follow-ups "
                  "or memorable details:\n\n" + "\n".join(sentences))
        return llm_summarise(prompt)

    def _merge_recent(self, fid, recent):
        ctx = self._load(fid)
        ctx["summary_recent"] = recent
        self._save(fid, ctx)

    def _merge_long(self, fid):
        ctx = self._load(fid)
        rec = ctx.get("summary_recent")
        long = ctx.get("summary_long", "")
        prompt = ("Merge the NEW summary with the OLD persona summary. "
                  "Keep ≤3 sentences about stable facts.\n\nOLD:\n"
                  f"{long}\n\nNEW:\n{rec}")
        ctx["summary_long"] = llm_summarise(prompt)
        self._save(fid, ctx)
