from __future__ import annotations
import os
import numpy as np

VOSK_MODEL_PATH = os.getenv("VOSK_MODEL_PATH", "/opt/models/vosk-small")


class STTBackend:
    def transcribe(self, pcm16: np.ndarray, rate: int) -> str:
        raise NotImplementedError


class VoskBackend(STTBackend):
    def __init__(self, model_path: str = VOSK_MODEL_PATH):
        from vosk import Model, KaldiRecognizer
        self._model = Model(model_path)
        self._KaldiRecognizer = KaldiRecognizer

    def transcribe(self, pcm16: np.ndarray, rate: int) -> str:
        import json
        pcm16 = np.asarray(pcm16, dtype=np.int16).reshape(-1)
        rec = self._KaldiRecognizer(self._model, int(rate))
        rec.AcceptWaveform(pcm16.tobytes())
        return (json.loads(rec.Result()).get("text", "") or "").strip()


def init_stt_backend() -> STTBackend:
    return VoskBackend()
