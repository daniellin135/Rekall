# context_memory_engine/speaker_filter.py
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class SpeakerFilter:
    """
    Enroll wearer voice once, then classify segments as wearer/non-wearer by cosine similarity.
    """
    rate: int = 16000
    threshold: float = 0.65
    enroll_path: str = "wearer_voiceprint.json"

    def __post_init__(self):
        self.enc = None
        self._wearer_emb = None
        self._try_load()

        try:
            from speechbrain.inference.speaker import EncoderClassifier
            self.enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
        except Exception as e:
            # Soft-fail: speaker filtering disabled
            print(f"[SpeakerFilter] disabled (speechbrain/torchaudio issue): {e}")
            self.enc = None

    def _emb(self, pcm16: np.ndarray) -> np.ndarray:
        if self.enc is None:
            raise RuntimeError("SpeakerFilter disabled (no encoder).")
        pcm16 = np.asarray(pcm16, dtype=np.int16).reshape(-1)
        wav = (pcm16.astype(np.float32) / 32768.0).astype(np.float32)
        wav = np.expand_dims(wav, axis=0)  # [1, T]
        emb = self.enc.encode_batch(wav).squeeze(0).detach().cpu().numpy().astype(np.float32)
        return emb

    @staticmethod
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        a = a / (np.linalg.norm(a) + 1e-9)
        b = b / (np.linalg.norm(b) + 1e-9)
        return float(np.dot(a, b))

    def enroll_wearer(self, pcm16: np.ndarray):
        if self.enc is None or self._wearer_emb is None:
            return False
        self._wearer_emb = self._emb(pcm16)
        self._save()

    def is_wearer(self, pcm16: np.ndarray) -> bool:
        if self._wearer_emb is None:
            return False
        emb = self._emb(pcm16)
        sim = self._cos(emb, self._wearer_emb)
        return sim >= self.threshold

    def _save(self) -> None:
        if self._wearer_emb is None:
            return
        Path(self.enroll_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.enroll_path, "w", encoding="utf-8") as f:
            json.dump({"emb": self._wearer_emb.tolist()}, f)

    def _try_load(self) -> None:
        p = Path(self.enroll_path)
        if not p.exists():
            return
        try:
            with open(p, "r", encoding="utf-8") as f:
                obj = json.load(f)
            emb = np.asarray(obj.get("emb", None), dtype=np.float32)
            if emb is not None and emb.size > 0:
                self._wearer_emb = emb
        except Exception:
            self._wearer_emb = None
