# audio capture → Google STT → preprocess → extract → ContextEngine → AR overlay

import json, signal, sys
from pathlib import Path
from typing import List

import numpy as np, sounddevice as sd, torch
from google.cloud import speech
from pyannote.audio import Pipeline as DiaPipeline
from scipy.spatial.distance import cosine
from speechbrain.pretrained import EncoderClassifier

from constants import ISO_FMT
from preprocess_text import preprocess_text
from extract_entities import extract_entities
from context_engine import ContextEngine
from overlay import context_to_overlay

RATE, CHANS, REC_SEC = 16_000, 1, 6

# self rejection
EMBEDDER = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
DIAR = DiaPipeline.from_pretrained("pyannote/speaker-diarization@2.1", use_auth_token=None)
VOICE_DB = Path("context.db")
THRESH = 0.75

def load_self_embed(fid):
    import sqlite3, json
    row = sqlite3.connect(VOICE_DB).execute(
        "SELECT embedding_json FROM voice_prints WHERE face_id=?", (fid,)
    ).fetchone()
    return json.loads(row[0]) if row else None

def reject_self(audio_bytes, fid):
    pcm = np.frombuffer(audio_bytes, dtype=np.int16)
    f32 = pcm.astype(np.float32) / 32768.0
    diar = DIAR({"waveform": f32, "sample_rate": RATE})
    self_emb = load_self_embed(fid)
    if self_emb is None:
        return audio_bytes
    keep: List[np.ndarray] = []
    self_emb = np.asarray(self_emb)
    for seg, _, _ in diar.itertracks(yield_label=True):
        s, e = int(seg.start*RATE), int(seg.end*RATE)
        chunk = f32[s:e]
        if chunk.size == 0:
            continue
        with torch.no_grad():
            emb = EMBEDDER.encode_batch(torch.from_numpy(chunk).unsqueeze(0)).squeeze().numpy()
        if cosine(emb, self_emb) > THRESH:
            keep.append(chunk)
    if not keep:
        return None
    return (np.concatenate(keep)*32768).astype(np.int16).tobytes()

# Google STT
STT = speech.SpeechClient()
def stt(bytes_):
    if not bytes_:
        return None
    res = STT.recognize(
        config=speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=RATE,
            language_code="en-US",
            enable_automatic_punctuation=True,
        ),
        audio=speech.RecognitionAudio(content=bytes_),
    )
    return res.results[0].alternatives[0].transcript if res.results else None

# face sub
def get_face_id():
    return "FACE-000"

# overlay sub
def overlay_context(payload):
    print("\n=== AR OVERLAY ===")
    print(json.dumps(payload, indent=2))
    print("==================\n")

def record_once():
    data = sd.rec(int(REC_SEC*RATE), samplerate=RATE, channels=CHANS,
                  dtype="int16", blocking=True)
    sd.wait()
    return data.tobytes()

def main():
    ctx = ContextEngine("context.db")

    def _exit(sig, frame):
        ctx.close(); sys.exit(0)
    signal.signal(signal.SIGINT, _exit)

    print("Ready.  Ctrl-C to quit.")
    while True:
        raw = record_once()
        fid = get_face_id()
        other = reject_self(raw, fid)
        if not other: continue
        text = stt(other)
        if not text: continue
        print("User ➜", text)

        clean = preprocess_text(text)
        parsed = extract_entities(clean)

        if parsed.get("identity"):
            ctx.update_identity(fid, parsed["identity"])

        ctx.buffer_sentence(fid, clean)
        ctx.summarise_if_ready(fid)

        payload = context_to_overlay(fid, ctx.get_context(fid))
        overlay_context(payload)

if __name__ == "__main__":
    main()
