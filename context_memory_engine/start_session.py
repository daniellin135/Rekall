"""
Runs on the *local* device (Raspberry Pi / laptop).
Records audio, calls the cloud Context-Engine, updates the overlay.
"""

from __future__ import annotations
import json
import multiprocessing as mp
import os
import tempfile
import wave
from pathlib import Path

import numpy as np
import requests

from context_memory_engine.overlay import context_to_overlay, clear_context_to_overlay
from add_to_calendar.calendar_integration import add_calendar_event 

API_BASE = os.getenv("CTX_API_BASE", "http://34.132.6.54:5000")
RATE, CHANS, REC_SEC = 16000, 1, 6 

def _record_chunk(duration_s: float = REC_SEC) -> np.ndarray:
    import sounddevice as sd
    frames = sd.rec(int(duration_s * RATE), samplerate=RATE,
                    channels=CHANS, dtype="int16", blocking=True)
    sd.wait()
    return frames.copy()       

def _write_wav(path: Path, pcm16: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANS)
        wf.setsampwidth(2)       
        wf.setframerate(RATE)
        wf.writeframes(pcm16.tobytes())

def _upload_and_transcribe(pcm16: np.ndarray) -> str:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        _write_wav(Path(tmp.name), pcm16)

    try:
        with open(tmp.name, "rb") as fh:
            resp = requests.post(
                f"{API_BASE}/transcribe",
                files={"audio": fh},
                data={"rate": str(RATE)},
                timeout=120,
            )
        resp.raise_for_status()
        return resp.json()["text"].strip()
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _get_context(face_id: int) -> dict:
    resp = requests.post(f"{API_BASE}/context", json={"face_id": face_id}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _add_session(face_id, text):
    resp = requests.post(
        f"{API_BASE}/add_session", json={"face_id": face_id, "text": text}, timeout=30
    )
    resp.raise_for_status()
    return resp.json()

def start_session(face_id: int, stop_event: mp.Event):
    # print(f"=== Starting session for face_id={face_id} ===")

    context_to_overlay(_get_context(face_id))
    collected = []

    try:
        while not stop_event.is_set():
            chunk = _record_chunk()
            collected.append(chunk.reshape(-1))
            print(f"[record] captured chunk #{len(collected)}")

        clear_context_to_overlay()
        print(f"=== Ending session for face_id={face_id} ===")

        if not collected:
            print("[session] no audio captured.")
            return

        pcm = np.concatenate(collected).astype(np.int16)
        print(f"[session] total duration {(pcm.shape[0] // RATE):.1f}s")

        text = _upload_and_transcribe(pcm)
        # text = ""
        print("[transcript]", text or "<empty>")

        if text:
            add_calendar_event([text], face_id)

        new_ctx = _add_session(face_id, text)

        # context_to_overlay(new_ctx)

    finally:
        # print(f"=== Ending session for face_id={face_id} ===")
        a=0
