# start_session.py
"""
Runs on the *local* device (Raspberry Pi / laptop).
Records audio, calls the cloud Context-Engine, updates the overlay.
"""

from __future__ import annotations

import os
import numpy as np
import requests
import sounddevice as sd

from context_memory_engine.overlay import context_to_overlay, clear_context_to_overlay, status_to_overlay
from context_memory_engine.vad import VADSegmenter
from context_memory_engine.stt_backend import init_stt_backend
from context_memory_engine.constants import (
    VAD_AGGRESSIVENESS,
    VAD_FRAME_MS,
    VAD_MIN_SPEECH_MS,
    VAD_END_SILENCE_MS,
)

API_BASE = os.getenv("CTX_API_BASE", "http://35.209.99.154:5000")
# API_BASE = os.getenv("CTX_API_BASE", "http://127.0.0.1:5001")
API_KEY = os.getenv("CTX_API_KEY", "")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}

RATE, CHANS, REC_SEC = 48000, 1, 6

def _record_chunk(duration_s: float = REC_SEC):
    frames = sd.rec(
        int(duration_s * RATE),
        samplerate=RATE,
        channels=CHANS,
        dtype="int16",
        blocking=True,
    )
    sd.wait()
    return frames.copy()


def _get_context(face_id):
    resp = requests.post(
        f"{API_BASE}/context",
        json={"face_id": face_id},
        headers=HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def _add_session(face_id, text):
    resp = requests.post(
        f"{API_BASE}/add_session",
        json={"face_id": face_id, "text": text},
        headers=HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()

stt = init_stt_backend()    
def start_session(face_id, stop_event):
    """
    Records audio chunks until stop_event is set, runs VAD, transcribes all speech,
    and posts the transcript to the Context-Engine.
    Wearer speech filtering has been removed (we keep all detected speech).
    """

    print(f"=== Starting session for face_id={face_id} ===")

    vad = VADSegmenter(
        rate=RATE,
        aggressiveness=VAD_AGGRESSIVENESS,
        frame_ms=VAD_FRAME_MS,
        min_speech_ms=VAD_MIN_SPEECH_MS,
        end_silence_ms=VAD_END_SILENCE_MS,
    )

    # Show current context immediately
    ctx = _get_context(face_id)

    has_any_context = bool(
        (ctx.get("summary") or "").strip()
        or (ctx.get("notes2") or "").strip()
        or (ctx.get("tasks") or [])
        or (ctx.get("events") or [])
    )

    if has_any_context:
        context_to_overlay(ctx, True)
    else:
        status_to_overlay("Recording...")

    collected: list[np.ndarray] = []
    try:
        while not stop_event.is_set():
            chunk = _record_chunk()
            collected.append(chunk.reshape(-1))
            # print(f"[record] captured chunk #{len(collected)}")
        # clear_context_to_overlay()

        if not collected:
            # print("[session] no audio captured.")
            # clear_context_to_overlay()
            return

        pcm = np.concatenate(collected).astype(np.int16)
        # print(f"[session] total duration {(pcm.shape[0] / RATE):.1f}s")

        speech_segments = vad.split_speech(pcm)
        # print(f"[vad] found {len(speech_segments)} speech segments")

        if not speech_segments:
            # print("[session] no speech detected; skipping STT/session update.")
            # clear_context_to_overlay()
            return

        pcm_for_stt = np.concatenate(speech_segments).astype(np.int16)

        text = stt.transcribe(pcm_for_stt, RATE).strip()
        print("[transcript]", text or "<empty>")

        if not text:
            # clear_context_to_overlay()
            return

        new_ctx = _add_session(face_id, text)
        # clear_context_to_overlay()
        # context_to_overlay(new_ctx)

        # Calendar integration (optional)
        from add_to_calendar.google_calendar import create_event

        for e in new_ctx.get("events", []):
            when_iso = e.get("datetime")
            title = e.get("text")
            if when_iso and title:
                try:
                    event_id = create_event(title, when_iso)
                    print(f"[calendar] created event_id={event_id} for: {title}")
                except Exception as ex:
                    print(f"[calendar] failed to create event for '{title}': {ex}")

        for t in new_ctx.get("tasks", []):
            when_iso = t.get("due")
            title = t.get("text")
            if when_iso and title:
                try:
                    event_id = create_event("[TASK] " + title, when_iso)
                    print(f"[calendar] created task event_id={event_id} for: {title}")
                except Exception as ex:
                    print(f"[calendar] failed to create task event for '{title}': {ex}")

    finally:
        print(f"=== Ending session for face_id={face_id} ===")
