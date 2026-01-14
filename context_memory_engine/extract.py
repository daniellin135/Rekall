# context_memory_engine/extract.py
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional
from datetime import datetime

import dateparser
from dateparser.search import search_dates

TASK_VERBS = r"(need to|plan to|want to|remember to|follow up|schedule|meet|call|email|text|submit|finish|send|buy|pay)"

TIME_HINTS = r"(today|tomorrow|next week|next month|monday|tuesday|wednesday|thursday|friday|saturday|sunday|\b\d{1,2}(:\d{2})?\s*(am|pm)\b)"

@dataclass
class Extraction:
    tasks: list[dict[str, Any]]
    events: list[dict[str, Any]]

def _settings_from_base(base: Optional[datetime]):
    base_local = base.astimezone() if base is not None else datetime.now().astimezone()
    tz = str(base_local.tzinfo)

    return {
        "PREFER_DATES_FROM": "future",
        "RETURN_AS_TIMEZONE_AWARE": True,
        "STRICT_PARSING": False,
        "RELATIVE_BASE": base_local,
        "TIMEZONE": tz,
        "TO_TIMEZONE": tz,
    }

def _extract_first_datetime(text: str, base: Optional[datetime]):
    txt = (text or "").strip()
    if not txt:
        return None

    base_local = base.astimezone() if base is not None else datetime.now().astimezone()

    time_re = re.compile(
        r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b|\b(\d{1,2}):(\d{2})\b",
        re.IGNORECASE,
    )
    m = time_re.search(txt)

    hour = minute = None
    if m:
        if m.group(1):  # 9(:mm)? am/pm
            h = int(m.group(1))
            mm = int(m.group(2) or 0)
            ap = (m.group(3) or "").lower()
            if ap == "pm" and h != 12:
                h += 12
            if ap == "am" and h == 12:
                h = 0
            hour, minute = h, mm
        else:  # 14:30
            hour, minute = int(m.group(4)), int(m.group(5))

    settings = _settings_from_base(base_local)
    try:
        hits = search_dates(txt, settings=settings, languages=["en"])
    except Exception:
        hits = None

    date_phrase = None
    dt = None

    if hits:
        date_phrase, dt = hits[0][0], hits[0][1]

    if dt is None:
        lower = txt.lower()
        for phrase in [
            "tomorrow", "today",
            "next week", "next month",
            "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        ]:
            if phrase in lower:
                date_phrase = phrase
                dt = dateparser.parse(
                    phrase,
                    settings=settings,
                    languages=["en"],
                )
                break

    if dt is None:
        return None

    if hour is not None:
        dt = dt.replace(hour=hour, minute=minute or 0, second=0, microsecond=0)
    else:
        dt = dt.replace(hour=9, minute=0, second=0, microsecond=0)

    return dt


def extract_tasks_events(text: str, now: Optional[datetime] = None):
    txt = (text or "").strip()
    if not txt:
        return Extraction(tasks=[], events=[])

    sents = re.split(r"(?<=[.!?])\s+", txt)

    tasks: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    for s in sents:
        s = s.strip()
        if not s:
            continue

        has_time_hint = bool(re.search(TIME_HINTS, s, re.IGNORECASE))
        dt = _extract_first_datetime(s, now) if has_time_hint else None

        if re.search(TASK_VERBS, s, re.IGNORECASE):
            tasks.append(
                {
                    "text": s,
                    "due": dt.isoformat() if dt else None,
                }
            )

        if dt is not None:
            events.append(
                {
                    "text": s,
                    "datetime": dt.isoformat(),
                }
            )

    return Extraction(tasks=tasks, events=events)
