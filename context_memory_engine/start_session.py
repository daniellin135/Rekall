# start_session.py
"""
Runs on the *local* device (Raspberry Pi / laptop).
Records audio, calls the cloud Context-Engine, updates the overlay.
"""

from __future__ import annotations
import multiprocessing as mp
import os

import numpy as np
import requests
import sounddevice as sd

from context_memory_engine.overlay import context_to_overlay, clear_context_to_overlay
from context_memory_engine.vad import VADSegmenter
from context_memory_engine.speaker_filter import SpeakerFilter
from context_memory_engine.constants import (
    VAD_AGGRESSIVENESS, VAD_FRAME_MS, VAD_MIN_SPEECH_MS, VAD_END_SILENCE_MS,
    SPEAKER_SIM_THRESHOLD
)

from add_to_calendar.calendar_integration import add_calendar_event

API_BASE = os.getenv("CTX_API_BASE", "http://34.132.6.54:5000")
API_KEY = os.getenv("CTX_API_KEY", "")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}

RATE, CHANS, REC_SEC = 16000, 1, 6


def _record_chunk(duration_s: float = REC_SEC) -> np.ndarray:
    frames = sd.rec(
        int(duration_s * RATE),
        samplerate=RATE,
        channels=CHANS,
        dtype="int16",
        blocking=True,
    )
    sd.wait()
    return frames.copy()


def _upload_and_transcribe_raw_pcm(pcm16: np.ndarray) -> str:
    pcm16 = np.asarray(pcm16, dtype=np.int16).reshape(-1)
    resp = requests.post(
        f"{API_BASE}/transcribe",
        files={"audio": ("audio.pcm", pcm16.tobytes())},
        data={"rate": str(RATE)},
        timeout=120,
    )
    resp.raise_for_status()
    return (resp.json().get("text") or "").strip()


def _get_context(face_id: int) -> dict:
    resp = requests.post(f"{API_BASE}/context", json={"face_id": face_id}, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _add_session(face_id: int, text: str):
    resp = requests.post(f"{API_BASE}/add_session", json={"face_id": face_id, "text": text}, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def start_session(face_id, stop_event):
    stt = init_stt_backend() 
    print(f"=== Starting session for face_id={face_id} ===")

    vad = VADSegmenter(
        rate=RATE,
        aggressiveness=VAD_AGGRESSIVENESS,
        frame_ms=VAD_FRAME_MS,
        min_speech_ms=VAD_MIN_SPEECH_MS,
        end_silence_ms=VAD_END_SILENCE_MS,
    )

    spk = SpeakerFilter(
        rate=RATE,
        threshold=SPEAKER_SIM_THRESHOLD,
        enroll_path=os.getenv("WEARER_VOICEPRINT_PATH", "wearer_voiceprint.json"),
    )

    context_to_overlay(_get_context(face_id))

    collected: list[np.ndarray] = []
    try:
        while not stop_event.is_set():
            chunk = _record_chunk()
            collected.append(chunk.reshape(-1))
            print(f"[record] captured chunk #{len(collected)}")

        if not collected:
            print("[session] no audio captured.")
            clear_context_to_overlay()
            return

        pcm = np.concatenate(collected).astype(np.int16)
        print(f"[session] total duration {(pcm.shape[0] / RATE):.1f}s")

        speech_segments = vad.split_speech(pcm)
        print(f"[vad] found {len(speech_segments)} speech segments")

        kept: list[np.ndarray] = []
        dropped = 0
        for seg in speech_segments:
            if spk.is_wearer(seg):
                dropped += 1
                continue
            kept.append(seg)

        print(f"[speaker] kept={len(kept)} dropped_wearer={dropped}")

        if not kept:
            print("[session] no non-wearer speech detected; skipping STT/session update.")
            clear_context_to_overlay()
            return

        pcm_for_stt = np.concatenate(kept).astype(np.int16)

        text = stt.transcribe(pcm_for_stt, RATE).strip()
        print("[transcript]", text or "<empty>")

        if text:
            new_ctx = _add_session(face_id, text)
            context_to_overlay(new_ctx)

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

        else:
            clear_context_to_overlay()

    finally:
        print(f"=== Ending session for face_id={face_id} ===")
