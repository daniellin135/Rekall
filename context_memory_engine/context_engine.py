# context_memory_engine/context_engine.py
from __future__ import annotations

import json
import sqlite3
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Union, List
import os

from context_memory_engine.constants import ISO_FMT, BUFFER_LIMIT, FILLER_WORDS, SQLITE_WAL
from context_memory_engine.summarization_backend import llm_extract_summary_tasks_events

_sentence_end_re = re.compile(r"[.!?]\s*$")

MAX_BULLETS = 40


def _sentence_split(txt: str) -> list[str]:
    txt = (txt or "").strip()
    if not txt:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if s.strip()]


def _bullet_norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = s.replace("a.m.", "am").replace("p.m.", "pm")
    s = re.sub(r"\b(a\.m|p\.m)\b", lambda m: m.group(0).replace(".", ""), s)
    s = re.sub(r"[^a-z0-9\s:]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _dedupe_bullets_keep_recent(bullets: list[str], keep_last: int = MAX_BULLETS) -> list[str]:
    seen = set()
    out = []
    # traverse from newest to oldest so we keep recent ones
    for b in reversed(bullets):
        k = _bullet_norm(b)
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(b.strip())
        if len(out) >= keep_last:
            break
    return list(reversed(out))


def _ensure_bullet_prefix(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return s
    if s.startswith("- "):
        return s
    return s


def _normalize_text(txt: str) -> str:
    lines = [l.strip() for l in (txt or "").splitlines() if l.strip()]
    fixed = [(l if _sentence_end_re.search(l) else l + ".") for l in lines]
    return " ".join(fixed)


def _remove_filler_words(txt: str) -> str:
    if not (txt or "").strip():
        return txt or ""

    txt = re.sub(r"\byou\s+know\b", "", txt, flags=re.IGNORECASE)
    for w in (fw for fw in FILLER_WORDS if " " not in fw):
        txt = re.sub(rf"\b{re.escape(w)}\b", "", txt, flags=re.IGNORECASE)

    txt = re.sub(r"\s{2,}", " ", txt).strip()
    return txt


def _dedupe_items(items: list[dict], key: str = "text", keep_last: int = 50) -> list[dict]:
    seen = set()
    out = []
    for it in reversed(items):
        k = (it.get(key) or "").strip().lower()
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(it)
        if len(out) >= keep_last:
            break
    return list(reversed(out))


def _parse_bullets(summary: str) -> list[str]:
    out = []
    for line in (summary or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("-"):
            line = line.lstrip("-").strip()
        out.append(line)
    return out


def _render_bullets(bullets: list[str]) -> str:
    return "\n".join(f"- {b.strip()}" for b in bullets if b and b.strip())


def _merge_bullets(existing: list[str], new: list[str], max_bullets: int = 40) -> list[str]:
    """
    Simple dedupe + cap. Keeps order (existing first, then new).
    """
    seen = {_bullet_norm(b) for b in existing}
    merged = list(existing)
    for b in new:
        nb = _bullet_norm(b)
        if not nb or nb in seen:
            continue
        merged.append(b)
        seen.add(nb)

    if len(merged) > max_bullets:
        merged = merged[-max_bullets:]
    return merged


def _tz_name_from_now(now: datetime) -> str:
    """
    Best-effort timezone name to use in prompts. If we can't infer, default.
    """
    try:
        # tzname might be like 'EST' or None; prompt accepts either but we want IANA-like when possible.
        # If you set TZ in env, use that:
        env_tz = (os.getenv("DOC_TZ", "") or "").strip()
        if env_tz:
            return env_tz
    except Exception:
        pass
    return "America/Toronto"


class ContextEngine:
    def __init__(self, db_path: Union[str, Path] = "context.db"):
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

        if SQLITE_WAL:
            with self._lock:
                self.conn.execute("PRAGMA journal_mode=WAL;")
                self.conn.execute("PRAGMA synchronous=NORMAL;")

        self._migrate()

    def _migrate(self) -> None:
        with self._lock:
            cur = self.conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS person_ctx (
                    face_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL DEFAULT '',
                    sessions_json TEXT NOT NULL DEFAULT '[]',
                    tasks_json TEXT NOT NULL DEFAULT '[]',
                    events_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            self.conn.commit()

    def _load_row(self, fid: str) -> Dict[str, Any]:
        with self._lock:
            row = self.conn.execute(
                "SELECT summary, sessions_json, tasks_json, events_json FROM person_ctx WHERE face_id=?",
                (fid,),
            ).fetchone()

        if not row:
            return {"summary": "", "sessions_json": [], "tasks_json": [], "events_json": []}

        def _loads(s, fallback):
            try:
                obj = json.loads(s) if s else fallback
                return obj if isinstance(obj, list) else fallback
            except Exception:
                return fallback

        return {
            "summary": row["summary"] or "",
            "sessions_json": _loads(row["sessions_json"], []),
            "tasks_json": _loads(row["tasks_json"], []),
            "events_json": _loads(row["events_json"], []),
        }

    def _save_row(self, fid: str, data: Dict[str, Any]) -> None:
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO person_ctx(face_id, summary, sessions_json, tasks_json, events_json)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(face_id) DO UPDATE SET
                    summary=excluded.summary,
                    sessions_json=excluded.sessions_json,
                    tasks_json=excluded.tasks_json,
                    events_json=excluded.events_json
                """,
                (
                    fid,
                    data.get("summary", ""),
                    json.dumps(data.get("sessions_json", []), ensure_ascii=False),
                    json.dumps(data.get("tasks_json", []), ensure_ascii=False),
                    json.dumps(data.get("events_json", []), ensure_ascii=False),
                ),
            )
            self.conn.commit()

    def add_conversation_session(self, fid: Union[str, int], full_text: str) -> Dict[str, Any]:
        fid = str(fid)
        data = self._load_row(fid)

        cleaned = _remove_filler_words(_normalize_text(full_text))
        now = datetime.now().astimezone()
        tz_name = os.getenv("DOC_TZ", "America/Toronto")

        # --- NEW: One LLM call for summary bullets + tasks + events
        llm = llm_extract_summary_tasks_events(cleaned, now_local=now, tz_name=tz_name)

        # Convert Gemini schema -> stored schema (keep backwards compatible keys used by overlay/calendar)
        new_tasks: List[Dict[str, Any]] = []
        for t in (llm.get("tasks") or []):
            if not isinstance(t, dict):
                continue
            title = (t.get("title") or t.get("text") or t.get("name") or "").strip()
            if not title:
                continue
            new_tasks.append(
                {
                    "text": title,  # legacy key
                    "title": title,
                    "due": t.get("due_iso") or t.get("due") or t.get("deadline"),
                    "due_iso": t.get("due_iso"),
                    "priority": t.get("priority"),
                    "status": t.get("status"),
                    "notes": t.get("notes"),
                    "confidence": t.get("confidence"),
                    "evidence": t.get("evidence"),
                }
            )

        new_events: List[Dict[str, Any]] = []
        for e in (llm.get("events") or []):
            if not isinstance(e, dict):
                continue
            title = (e.get("title") or e.get("text") or e.get("name") or "").strip()
            if not title:
                continue
            new_events.append(
                {
                    "text": title,  # legacy key
                    "title": title,
                    "datetime": e.get("start_iso") or e.get("when_iso") or e.get("datetime"),
                    "start_iso": e.get("start_iso"),
                    "end_iso": e.get("end_iso"),
                    "location": e.get("location"),
                    "description": e.get("description"),
                    "confidence": e.get("confidence"),
                    "evidence": e.get("evidence"),
                }
            )

        # Merge + dedupe with existing
        tasks = _dedupe_items(list(data["tasks_json"]) + new_tasks, key="text", keep_last=50)
        events = _dedupe_items(list(data["events_json"]) + new_events, key="text", keep_last=50)

        # Merge bullets into stored summary (your summary is bullet-rendered string)
        prev_bullets = _parse_bullets(data.get("summary", ""))

        prio_bullets: list[str] = []
        for t in new_tasks:
            if t.get("text"):
                prio_bullets.append(t["text"])
        for e in new_events:
            if e.get("text"):
                prio_bullets.append(_ensure_bullet_prefix(e["text"]))

        llm_bullets = [b for b in (llm.get("summary_bullets") or []) if isinstance(b, str) and b.strip()]
        llm_bullets = [_ensure_bullet_prefix(b) for b in llm_bullets]

        merged_bullets = _merge_bullets(
            prev_bullets,
            prio_bullets + llm_bullets,
            max_bullets=40,
        )
        new_summary = _render_bullets(merged_bullets)

        # Save session text buffer
        sessions = list(data["sessions_json"])
        sessions.append({"ts": now.strftime(ISO_FMT), "text": cleaned})
        if BUFFER_LIMIT and len(sessions) > BUFFER_LIMIT:
            sessions = sessions[-BUFFER_LIMIT:]

        data.update(
            {
                "summary": new_summary,
                "sessions_json": sessions,
                "tasks_json": tasks,
                "events_json": events,
            }
        )
        self._save_row(fid, data)

        return {
            "summary": new_summary,
            "tasks": tasks,
            "events": events,
        }

    def get_context(self, fid: Union[str, int]) -> Dict[str, Any]:
        fid = str(fid)
        data = self._load_row(fid)
        return {
            "summary": data["summary"],
            "tasks": data["tasks_json"],
            "events": data["events_json"],
        }

    def close(self) -> None:
        with self._lock:
            self.conn.close()