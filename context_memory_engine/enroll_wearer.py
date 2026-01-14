# enroll_wearer.py
from __future__ import annotations
import os
import numpy as np
import sounddevice as sd

from context_memory_engine.speaker_filter import SpeakerFilter

RATE, CHANS = 16000, 1
DUR_SEC = 10

def main():
    print(f"Recording {DUR_SEC}s for wearer enrollment... speak normally, alone.")
    frames = sd.rec(
        int(DUR_SEC * RATE),
        samplerate=RATE,
        channels=CHANS,
        dtype="int16",
        blocking=True,
    )
    pcm16 = frames.reshape(-1).astype(np.int16)

    spk = SpeakerFilter(
        rate=RATE,
        threshold=float(os.getenv("SPEAKER_SIM_THRESHOLD", "0.65")),
        enroll_path=os.getenv("WEARER_VOICEPRINT_PATH", "wearer_voiceprint.json"),
    )
    spk.enroll_wearer(pcm16)
    print(f"Saved wearer voiceprint -> {spk.enroll_path}")

if __name__ == "__main__":
    main()
