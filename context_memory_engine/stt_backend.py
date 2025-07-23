import numpy as np

try:
    import os
    USE_OPENAI = bool(int(os.getenv("CTX_USE_OPENAI", "0")))
except Exception: 
    USE_OPENAI = False

WHISPER_MODEL_SIZE = "small" 
RATE, CHANS, REC_SEC = 16000, 1, 6 
VOSK_DEFAULT_PATH = os.getenv("VOSK_MODEL_PATH",
                              "/Users/thiendanbalsdon/.models/vosk-model-small-en-us-0.15")

class STTBackend:
    def transcribe(self, pcm16: np.ndarray, rate: int) -> str:  # mono int16
        raise NotImplementedError

class WhisperBackend(STTBackend):
    def __init__(self, model_size: str = WHISPER_MODEL_SIZE):
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise RuntimeError("faster-whisper not installed")
        self._model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(self, pcm16: np.ndarray, rate):
        import tempfile, soundfile as sf
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, pcm16.astype(np.int16), rate, subtype="PCM_16", format="WAV")
            segments, _info = self._model.transcribe(tmp.name, beam_size=1)
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip())


class VoskBackend(STTBackend):
    def __init__(self):
        from vosk import Model, KaldiRecognizer
        self._model = Model(VOSK_DEFAULT_PATH) 
        self._KaldiRecognizer = KaldiRecognizer

    def transcribe(self, pcm16: np.ndarray, rate: int) -> str:
        import json
        rec = self._KaldiRecognizer(self._model, rate)
        rec.AcceptWaveform(pcm16.tobytes())
        return json.loads(rec.Result()).get("text", "")


def init_stt_backend(prefer_whisper: bool = True) -> STTBackend:
    if prefer_whisper:
        try:
            return WhisperBackend()
        except Exception as e:
            print(f"[init_stt_backend] Whisper unavailable ({e}); falling back to Vosk.")
    return VoskBackend()