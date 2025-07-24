import os
from typing import Callable
import re

_DEF_MAX = 150 
_DEF_MIN = 10
_MODEL_NAME = os.getenv("CTX_SUM_MODEL", "sshleifer/distilbart-cnn-12-6")
_PIPE: Callable[[str, int, int], str] | None = None

def _hf_summarizer():
    from transformers import pipeline

    pipe = pipeline("summarization", model=_MODEL_NAME, tokenizer=_MODEL_NAME)

    def _summ(text, max_len, min_len):
        res = pipe(text, max_length=max_len, min_length=min_len, do_sample=False)
        return res[0]["summary_text"].strip()

    return _summ

# def summarise_text(text, max_len = _DEF_MAX, min_len = _DEF_MIN):
#     global _PIPE
#     if _PIPE is None:
#         _PIPE = _hf_summarizer()

#     txt = text.strip()
#     if not txt:
#         return ""

#     words = txt.split()
#     if len(words) < min_len:
#         return txt  # too short to summarise

#     max_len = min(max_len, max(16, len(words)))
#     min_len = min(min_len, len(words))

#     try:
#         summary = _PIPE(txt, max_len, min_len)
#     except Exception as e:
#         print(f"[summarise_text] HF pipeline failed ({e}); returning head slice.")
#         return txt[:500] + ("…" if len(txt) > 500 else "")

#     if not summary.endswith(('.', '!', '?')):
#         tail_words = summary.split()[-3:]      
#         if len(tail_words) <= 3:              
#             summary = ' '.join(summary.split('.')[:-1]).strip() + '.'

#     if summary and summary[-1].isalnum():
#         summary += '.'

#     summary = re.sub(r'\s{2,}', ' ', summary)

#     return summary

# summarization_backend.py

def summarise_text(text, *_, **__):
    txt = (text or "").strip()
    if not txt:
        return ""

    txt = re.sub(r"\s{2,}", " ", txt)

    if txt and txt[-1].isalnum():
        txt += "."

    return txt

