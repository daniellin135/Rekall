# context_memory_engine/summarization_backend.py
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional
from context_memory_engine.constants import CTX_SUM_ENABLE, CTX_SUM_MODEL, CTX_SUM_MAX, CTX_SUM_MIN, GEMINI_API_KEY

# Chunking to keep prompts cheap if transcripts get long
_CHUNK_WORDS = int(os.getenv("CTX_SUM_CHUNK_WORDS", "350"))
_MAX_CHUNKS = int(os.getenv("CTX_SUM_MAX_CHUNKS", "6"))

_CLIENT = None  # lazy init genai client


def _get_genai_client():
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT

    from google import genai

    api_key = GEMINI_API_KEY
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY env var")

    _CLIENT = genai.Client(api_key=api_key)
    return _CLIENT


def _light_summarise(text: str) -> str:
    txt = re.sub(r"\s{2,}", " ", (text or "").strip())
    if not txt:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", txt)
    out = " ".join(parts[:2]).strip()
    if out and out[-1].isalnum():
        out += "."
    return out


def _chunk_words(txt: str, chunk_words: int) -> list[str]:
    words = txt.split()
    if len(words) <= chunk_words:
        return [txt]
    chunks: list[str] = []
    for i in range(0, len(words), chunk_words):
        chunk = " ".join(words[i:i + chunk_words]).strip()
        if chunk:
            chunks.append(chunk)
        if len(chunks) >= _MAX_CHUNKS:
            break
    return chunks


def _best_effort_json_load(s: str) -> Optional[dict]:
    """
    Try to parse JSON from model output even if it includes extra text.
    """
    if not s:
        return None
    s = s.strip()

    # Fast path
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Extract first {...} block
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        block = s[start:end + 1]
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


def llm_extract_summary_tasks_events(
    text: str,
    now_local: Optional[datetime] = None,
    tz_name: str = "America/Toronto",
) -> Dict[str, Any]:
    """
    One Gemini call: returns strict JSON with summary_bullets, tasks, events.
    Keeps prompt cheap by chunking long transcripts.
    """
    txt = re.sub(r"\s{2,}", " ", (text or "").strip())
    if not txt:
        return {"summary_bullets": [], "tasks": [], "events": []}

    if not CTX_SUM_ENABLE:
        # If disabled, do light summary only
        s = _light_summarise(txt)
        bullets = [b.strip() for b in re.split(r"(?<=[.!?])\s+", s) if b.strip()]
        return {"summary_bullets": bullets[:6], "tasks": [], "events": []}

    if now_local is None:
        now_local = datetime.now().astimezone()

    now_str = now_local.strftime("%Y-%m-%d %H:%M")

    schema_hint = {
        "summary_bullets": ["string (short bullet, <= 18 words)"],
        "tasks": [
            {
                "title": "string",
                "due_iso": "optional ISO with timezone offset, e.g. 2026-03-01T21:00:00-05:00",
                "priority": "optional low|medium|high",
                "status": "optional todo|in_progress|done",
                "notes": "optional",
                "confidence": 0.0,
                "evidence": "short quote from transcript (<= 15 words)",
            }
        ],
        "events": [
            {
                "title": "string",
                "start_iso": "ISO with timezone offset",
                "end_iso": "optional ISO",
                "location": "optional",
                "description": "optional",
                "confidence": 0.0,
                "evidence": "short quote from transcript (<= 15 words)",
            }
        ],
    }

    prompt = f"""
You are extracting structured memory from a conversation transcript.

Current local date and time: {now_str}
Timezone: {tz_name}

TASK A — Summary
- Produce 3–8 concise bullet points that reflect what was actually said.
- Focus on decisions, commitments, plans, and key facts.
- Do NOT add new information.

TASK B — Tasks
Extract actionable tasks ONLY when there is clear intent/commitment, e.g.:
- "I need to …", "I should …", "remind me to …", "I will …", "we have to …"
Rules:
- Do NOT invent tasks.
- If due date/time is implied (tomorrow/by Friday/next week), resolve it using {tz_name} and the current local date/time above.
- If due time is missing, default to 09:00 local.
- De-duplicate tasks that are the same.

TASK C — Calendar Events
Extract events ONLY if there is an explicit scheduled time/date OR a clearly implied meeting/exam/appointment/deadline.
Rules:
- Do NOT invent events.
- Interpret relative dates using the current local date/time above.
- If time is missing, default to 09:00 local.
- If end time unknown, omit end_iso (or set end_iso = start + 60 minutes).

CONFIDENCE + EVIDENCE
- For each task/event, set confidence:
  - 0.85–1.0 explicit
  - 0.5–0.84 strongly implied
  - < 0.5 ambiguous
- Always include an evidence quote (<= 15 words) from the transcript.

OUTPUT RULES
- Output STRICT JSON only (no markdown, no commentary).
- All timestamps MUST include timezone offset like: 2026-03-01T15:00:00-05:00
- summary_bullets max 8, tasks max 20, events max 20.

Return JSON schema exactly like:
{json.dumps(schema_hint, indent=2)}

TRANSCRIPT:
{txt}
""".strip()

    client = _get_genai_client()

    # If text is huge, chunk and merge: extract per chunk, then one final merge pass.
    chunks = _chunk_words(txt, _CHUNK_WORDS)

    def _call(p: str) -> Dict[str, Any]:
        resp = client.models.generate_content(model=CTX_SUM_MODEL, contents=p)
        out_txt = (getattr(resp, "text", "") or "").strip()
        obj = _best_effort_json_load(out_txt)
        if obj is None:
            raise RuntimeError(f"Gemini returned non-JSON: {out_txt[:500]}")
        return obj

    try:
        if len(chunks) == 1:
            obj = _call(prompt)
        else:
            partials: List[Dict[str, Any]] = []
            for ch in chunks:
                p2 = prompt.replace(txt, ch)
                partials.append(_call(p2))

            # Merge partial results locally (cheap) then ask Gemini to cleanly dedupe + normalize once.
            merged = {
                "summary_bullets": [],
                "tasks": [],
                "events": [],
            }
            for part in partials:
                merged["summary_bullets"].extend([b for b in (part.get("summary_bullets") or []) if isinstance(b, str)])
                merged["tasks"].extend([t for t in (part.get("tasks") or []) if isinstance(t, dict)])
                merged["events"].extend([e for e in (part.get("events") or []) if isinstance(e, dict)])

            merge_prompt = f"""
You will receive a JSON object with summary_bullets, tasks, events extracted from chunks.
Your job: deduplicate, fix obvious overlaps, and return STRICT JSON in the same schema.

Rules:
- Keep summary_bullets 3–8 bullets, concise, non-redundant.
- Keep tasks/events max 20 each.
- Do NOT invent anything new.
- Preserve ISO timestamps and timezone offsets.
- Prefer higher-confidence duplicates.

INPUT JSON:
{json.dumps(merged, ensure_ascii=False)}

Return STRICT JSON matching:
{json.dumps(schema_hint, indent=2)}
""".strip()

            obj = _call(merge_prompt)

    except Exception:
        # fallback: no tasks/events, just light summary
        s = _light_summarise(txt)
        bullets = [b.strip() for b in re.split(r"(?<=[.!?])\s+", s) if b.strip()]
        return {"summary_bullets": bullets[:6], "tasks": [], "events": []}

    # Normalize shape defensively
    summary_bullets = obj.get("summary_bullets") or []
    tasks = obj.get("tasks") or []
    events = obj.get("events") or []

    if not isinstance(summary_bullets, list):
        summary_bullets = []
    if not isinstance(tasks, list):
        tasks = []
    if not isinstance(events, list):
        events = []

    # Clamp
    summary_bullets = [b.strip() for b in summary_bullets if isinstance(b, str) and b.strip()][:8]
    tasks = [t for t in tasks if isinstance(t, dict)][:20]
    events = [e for e in events if isinstance(e, dict)][:20]

    return {"summary_bullets": summary_bullets, "tasks": tasks, "events": events}


def summarise_text(text: str, max_len: int = CTX_SUM_MAX, min_len: int = CTX_SUM_MIN) -> str:
    """
    Keep your /summarize endpoint working.
    We now summarize using the same extractor:
    - join summary_bullets into a readable string.
    """
    txt = re.sub(r"\s{2,}", " ", (text or "").strip())
    if not txt:
        return ""

    # If too short, keep existing light behavior
    if not CTX_SUM_ENABLE or len(txt.split()) < min_len:
        return _light_summarise(txt)

    res = llm_extract_summary_tasks_events(txt)
    bullets = res.get("summary_bullets") or []
    if not bullets:
        return _light_summarise(txt)

    # Convert bullets to 1–2 sentences-ish output for the endpoint
    # (You can also return "\n".join("- "+b) if you prefer)
    out = " ".join(bullets[:2]).strip()
    if out and out[-1].isalnum():
        out += "."
    return out