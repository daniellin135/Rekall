from __future__ import annotations
import json, sqlite3
from datetime import datetime, timezone
from pathlib import Path
# from transformers import pipeline
import re
from context_memory_engine.constants import ISO_FMT, BUFFER_LIMIT
from collections import defaultdict, deque

# ── NEW: lazy on‐disk load of tokenizer + model ──
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

from pathlib import Path
from transformers import AutoModelForSeq2SeqLM, pipeline

# Make MODEL_DIR a Path so we can use "/" below:
MODEL_DIR = Path(
    "data/"
    "models--sshleifer--distilbart-cnn-12-6/"
    "snapshots/a4f8f3ea906ed274767e9906dbaede7531d660ff"
)
from tokenizers import ByteLevelBPETokenizer
from transformers import PreTrainedTokenizerFast, AutoModelForSeq2SeqLM, pipeline


def llm_summarise(prompt):
    # after you’ve corrected MODEL_DIR as above:
    bpe_tokenizer = ByteLevelBPETokenizer(
        str(MODEL_DIR / "vocab.json"),
        str(MODEL_DIR / "merges.txt"),
    )

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=bpe_tokenizer,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        mask_token="<mask>",
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )

    summarizer = pipeline(
        "summarization",
        model=model,
        tokenizer=tokenizer,
        framework="pt",
    )

    input_length = len(prompt.split())
    max_length = max(14, input_length)  
    min_length = min(20, input_length) 
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
    result = summarizer(prompt, max_length=max_length, min_length=min_length, do_sample=False)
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
