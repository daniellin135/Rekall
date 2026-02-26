# context_memory_engine/stt_backend.py
from __future__ import annotations
import os
import json
import numpy as np
from pathlib import Path
from functools import lru_cache

DEFAULT_VOSK_MODEL_PATH = str(
    Path(__file__).resolve().parents[1] / "vosk-model-small-en-us-0.15"
)
VOSK_MODEL_PATH = os.getenv("VOSK_MODEL_PATH", DEFAULT_VOSK_MODEL_PATH)

class STTBackend:
    def transcribe(self, pcm16: np.ndarray, rate: int) -> str:
        raise NotImplementedError

class VoskBackend(STTBackend):
    def __init__(self, model_path: str = VOSK_MODEL_PATH):
        from vosk import Model, KaldiRecognizer
        self._model = Model(model_path)              # <-- heavy: do once
        self._KaldiRecognizer = KaldiRecognizer

    def transcribe(self, pcm16: np.ndarray, rate: int) -> str:
        pcm16 = np.asarray(pcm16, dtype=np.int16).reshape(-1)
        rec = self._KaldiRecognizer(self._model, int(rate))  # cheap
        rec.AcceptWaveform(pcm16.tobytes())
        return (json.loads(rec.Result()).get("text", "") or "").strip()

@lru_cache(maxsize=1)
def init_stt_backend() -> STTBackend:
    # loads once per Python process, reused across sessions
    return VoskBackend()