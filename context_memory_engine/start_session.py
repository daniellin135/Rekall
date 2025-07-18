# audio capture → Google STT → preprocess → extract → ContextEngine → AR overlay

import json
import numpy as np
import sounddevice as sd
from google.cloud import speech

from preprocess_text import preprocess_text
from extract_entities import extract_entities
from context_engine import ContextEngine
from overlay import context_to_overlay

RATE, CHANS, REC_SEC = 16_000, 1, 6

# Google STT client
STT = speech.SpeechClient()

def stt(audio_bytes):
    if not audio_bytes:
        return None
    res = STT.recognize(
        config=speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=RATE,
            language_code="en-US",
            enable_automatic_punctuation=True,
        ),
        audio=speech.RecognitionAudio(content=audio_bytes),
    )
    return (
        res.results[0].alternatives[0].transcript
        if res.results
        else None
    )

def overlay_context(payload):
    # Render payload however your overlay system expects it
    json.dumps(payload, indent=2)

def record_once():
    data = sd.rec(
        int(REC_SEC * RATE),
        samplerate=RATE,
        channels=CHANS,
        dtype="int16",
        blocking=True
    )
    sd.wait()
    return data.tobytes()

def start_session(face_id):
    ctx = ContextEngine("context.db")

    while True:
        raw = record_once()
        text = stt(raw)
        if not text:
            continue

        print("User ➜", text)

        clean = preprocess_text(text)
        parsed = extract_entities(clean)

        if parsed.get("identity"):
            ctx.update_identity(face_id, parsed["identity"])

        ctx.buffer_sentence(face_id, clean)
        ctx.summarise_if_ready(face_id)

        payload = context_to_overlay(face_id, ctx.get_context(face_id))
        overlay_context(payload)

def end_session():
    return
