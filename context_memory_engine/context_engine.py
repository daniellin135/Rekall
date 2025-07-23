import json, sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List
import re

from context_memory_engine.summarization_backend import summarise_text

ISO_FMT = "%Y-%m-%dT%H:%M:%S%z"


class ContextEngine:
    def __init__(self, db_path: str | Path = "context.db"):
        self.db_path = Path(db_path)
        # self.conn = sqlite3.connect(self.db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._migrate()

    def _migrate(self):
        cur = self.conn.cursor()
        cur.execute(
            """CREATE TABLE IF NOT EXISTS person_ctx (
                   face_id TEXT PRIMARY KEY,
                   summary_long TEXT NOT NULL DEFAULT '',
                   summary_recent TEXT NOT NULL DEFAULT '',
                   sessions_json TEXT NOT NULL DEFAULT '[]'
               )"""
        )
        self.conn.commit()

        try:
            cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='person_ctx_legacy'")
        except Exception:
            pass  

    def _load_row(self, fid):
        row = self.conn.execute(
            "SELECT summary_long, summary_recent, sessions_json FROM person_ctx WHERE face_id=?",
            (fid,),
        ).fetchone()
        if not row:
            return {"summary_long": "", "summary_recent": "", "sessions_json": []}
        s_long, s_recent, sess_json = row
        try:
            sessions = json.loads(sess_json) if sess_json else []
        except Exception:
            sessions = []
        return {"summary_long": s_long or "", "summary_recent": s_recent or "", "sessions_json": sessions}

    def _save_row(self, fid, data):
        self.conn.execute(
            """INSERT INTO person_ctx(face_id, summary_long, summary_recent, sessions_json)
                   VALUES(?, ?, ?, ?)
                   ON CONFLICT(face_id) DO UPDATE SET
                       summary_long=excluded.summary_long,
                       summary_recent=excluded.summary_recent,
                       sessions_json=excluded.sessions_json""",
            (fid, data.get("summary_long", ""), data.get("summary_recent", ""), json.dumps(data.get("sessions_json", []), ensure_ascii=False)),
        )
        self.conn.commit()

    def add_conversation_session(self, fid, full_text):
        data = self._load_row(fid)
        prev_long = data["summary_long"]
        prev_recent = data["summary_recent"]

        # Promote: new_long = summarise(prev_long + " " + prev_recent)
        # promote_input = " ".join(x for x in [prev_long, prev_recent] if x.strip())
        # new_long = summarise_text(promote_input) if promote_input.strip() else prev_long
        promote_input = " ".join([prev_long, prev_recent]).strip()
        new_long = summarise_text(promote_input) if promote_input else prev_long

        new_recent = summarise_text(_normalize_text(full_text))

        sessions = data["sessions_json"]
        sessions.append({"ts": datetime.now(timezone.utc).strftime(ISO_FMT), "text": full_text})

        data.update({"summary_long": new_long, "summary_recent": new_recent, "sessions_json": sessions})
        self._save_row(fid, data)
        return {"summary_long": new_long, "summary_recent": new_recent}

    def get_context(self, fid: int) -> Dict[str, Any]:
        data = self._load_row(fid)
        return {
            "history": [data["summary_long"], data["summary_recent"]],
            "summary_long": data["summary_long"],
            "summary_recent": data["summary_recent"],
        }

    def close(self):
        self.conn.close()

_sentence_end_re = re.compile(r"[.!?]\s*$")

def _normalize_text(txt: str) -> str:
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    fixed = [(l if _sentence_end_re.search(l) else l + ".") for l in lines]
    return " ".join(fixed)
