# local_test_session.py
from __future__ import annotations

import os
import time
import numpy as np
import sounddevice as sd

from context_memory_engine.vad import VADSegmenter
from context_memory_engine.stt_backend import init_stt_backend
from context_memory_engine.context_engine import ContextEngine

RATE, CHANS = 16000, 1


def record(duration_s: float) -> np.ndarray:
    frames = sd.rec(
        int(duration_s * RATE),
        samplerate=RATE,
        channels=CHANS,
        dtype="int16",
        blocking=True,
    )
    sd.wait()
    return frames.reshape(-1).astype(np.int16)


def main():
    face_id = os.getenv("TEST_FACE_ID", "1")
    dur = float(os.getenv("TEST_DUR_SEC", "12"))

    print(f"\n[local_test] face_id={face_id} record={dur:.1f}s")
    print("Recording... Speak naturally. Include at least 2–3 sentences.")
    pcm = record(dur)

    # 1) VAD
    vad = VADSegmenter(
        rate=RATE,
        aggressiveness=int(os.getenv("VAD_AGGR", "2")),
        frame_ms=int(os.getenv("VAD_FRAME_MS", "20")),
        min_speech_ms=int(os.getenv("VAD_MIN_SPEECH_MS", "300")),
        end_silence_ms=int(os.getenv("VAD_END_SILENCE_MS", "600")),
    )
    segs = vad.split_speech(pcm)
    print(f"[vad] segments={len(segs)} total_audio_s={len(pcm)/RATE:.1f}")

    if not segs:
        print("\nNo speech detected by VAD. Try:")
        print("- speaking louder / closer to mic")
        print("- lowering aggressiveness: VAD_AGGR=1")
        print("- lowering min speech: VAD_MIN_SPEECH_MS=200")
        return

    pcm_for_stt = np.concatenate(segs).astype(np.int16)

    # 2) Local STT
    stt = init_stt_backend()
    t0 = time.time()
    text = (stt.transcribe(pcm_for_stt, RATE) or "").strip()
    dt = time.time() - t0

    print(f"\n[stt] seconds={dt:.2f}")
    print("TRANSCRIPT:")
    print(text if text else "<empty>")

    # 3) Context update locally
    db_path = os.getenv("CTX_DB_PATH", "context_local.db")
    engine = ContextEngine(db_path=db_path)

    if text:
        ctx = engine.add_conversation_session(face_id, text)
    else:
        ctx = engine.get_context(face_id)

    engine.close()

    print("\nSUMMARY:")
    print(ctx.get("summary", ""))

    print("\nTASKS (latest):")
    for t in (ctx.get("tasks", [])[-10:]):
        print("-", t)

    print("\nEVENTS (latest):")
    for e in (ctx.get("events", [])[-10:]):
        print("-", e)


if __name__ == "__main__":
    main()
