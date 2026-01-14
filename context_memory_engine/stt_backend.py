# context_memory_engine/stt_backend.py
from __future__ import annotations
import os
from pathlib import Path
import numpy as np

WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")  
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8") 
WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "2"))

VOSK_DEFAULT_PATH = os.getenv("VOSK_MODEL_PATH", "/opt/models/vosk-small")


class STTBackend:
    def transcribe(self, pcm16: np.ndarray, rate: int) -> str:
        raise NotImplementedError


def _pick_device(device: str) -> str:
    device = (device or "auto").lower()
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class WhisperBackend(STTBackend):
    def __init__(self, model_size: str = WHISPER_MODEL_SIZE):
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise RuntimeError("faster-whisper not installed") from e

        device = _pick_device(WHISPER_DEVICE)

        compute_type = WHISPER_COMPUTE_TYPE
        if device == "cuda" and compute_type == "int8":
            compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "float16")

        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, pcm16: np.ndarray, rate: int) -> str:
        """
        Uses a temp WAV for maximum compatibility across faster-whisper versions.
        """
        import tempfile
        import soundfile as sf

        pcm16 = np.asarray(pcm16, dtype=np.int16).reshape(-1)

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
                sf.write(tmp_path, pcm16, rate, subtype="PCM_16", format="WAV")

            segments, _info = self._model.transcribe(
                tmp_path,
                beam_size=WHISPER_BEAM_SIZE,
                vad_filter=False, 
            )
            return " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip())
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)


class VoskBackend(STTBackend):
    def __init__(self):
        from vosk import Model, KaldiRecognizer
        self._model = Model(VOSK_DEFAULT_PATH)
        self._KaldiRecognizer = KaldiRecognizer

    def transcribe(self, pcm16: np.ndarray, rate: int) -> str:
        import json
        pcm16 = np.asarray(pcm16, dtype=np.int16).reshape(-1)
        rec = self._KaldiRecognizer(self._model, int(rate))
        rec.AcceptWaveform(pcm16.tobytes())
        return json.loads(rec.Result()).get("text", "") or ""


def init_stt_backend(prefer_whisper: bool = True) -> STTBackend:
    if prefer_whisper:
        try:
            return WhisperBackend()
        except Exception as e:
            print(f"[init_stt_backend] Whisper unavailable ({e}); falling back to Vosk.")
    return VoskBackend()
