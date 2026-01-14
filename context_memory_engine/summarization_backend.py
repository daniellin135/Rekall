# context_memory_engine/summarization_backend.py
from __future__ import annotations
import os
import re
from typing import Callable, Optional, List

from context_memory_engine.constants import (
    CTX_SUM_ENABLE, CTX_SUM_MODEL, CTX_SUM_MAX, CTX_SUM_MIN
)

_PIPE: Optional[Callable[[str, int, int], str]] = None
_CHUNK_WORDS = int(os.getenv("CTX_SUM_CHUNK_WORDS", "350"))
_MAX_CHUNKS = int(os.getenv("CTX_SUM_MAX_CHUNKS", "6")) 


def _hf_summarizer():
    from transformers import pipeline
    pipe = pipeline("summarization", model=CTX_SUM_MODEL, tokenizer=CTX_SUM_MODEL)

    def _summ(text: str, max_len: int, min_len: int) -> str:
        res = pipe(text, max_length=max_len, min_length=min_len, do_sample=False)
        return res[0]["summary_text"].strip()

    return _summ


def _light_summarise(text: str):
    txt = re.sub(r"\s{2,}", " ", (text or "").strip())
    if not txt:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", txt)
    out = " ".join(parts[:2]).strip()
    if out and out[-1].isalnum():
        out += "."
    return out


def _chunk_words(txt: str, chunk_words: int):
    words = txt.split()
    if len(words) <= chunk_words:
        return [txt]
    chunks = []
    for i in range(0, len(words), chunk_words):
        chunk = " ".join(words[i:i + chunk_words]).strip()
        if chunk:
            chunks.append(chunk)
        if len(chunks) >= _MAX_CHUNKS:
            break
    return chunks


def summarise_text(text: str, max_len: int = CTX_SUM_MAX, min_len: int = CTX_SUM_MIN):
    txt = re.sub(r"\s{2,}", " ", (text or "").strip())
    if not txt:
        return ""

    if not CTX_SUM_ENABLE:
        return _light_summarise(txt)

    words = txt.split()
    if len(words) < min_len:
        return _light_summarise(txt)

    global _PIPE
    try:
        if _PIPE is None:
            _PIPE = _hf_summarizer()
        chunks = _chunk_words(txt, _CHUNK_WORDS)
        partials = []
        for ch in chunks:
            ch_words = ch.split()
            ch_max = min(max_len, max(32, len(ch_words)))
            ch_min = min(min_len, max(10, len(ch_words) // 6))
            partials.append(_PIPE(ch, ch_max, ch_min))

        merged = " ".join(partials).strip()
        merged = re.sub(r"\s{2,}", " ", merged)

        # One more pass if we chunked
        if len(chunks) > 1 and len(merged.split()) > min_len:
            m_words = merged.split()
            m_max = min(max_len, max(32, len(m_words)))
            m_min = min(min_len, max(10, len(m_words) // 6))
            merged = _PIPE(merged, m_max, m_min)

        summary = re.sub(r"\s{2,}", " ", (merged or "").strip())
    except Exception:
        return _light_summarise(txt)

    if summary and summary[-1].isalnum():
        summary += "."
    return summary
