# context_memory_engine/vad.py
from __future__ import annotations
import numpy as np
import webrtcvad


class VADSegmenter:
    """
    Splits audio into speech segments using WebRTC VAD.
    Expects mono int16 PCM at 8000/16000/32000/48000 Hz.
    """

    def __init__(
        self,
        rate: int = 16000,
        aggressiveness: int = 2,
        frame_ms: int = 20,
        min_speech_ms: int = 300,
        end_silence_ms: int = 600,
    ):
        assert frame_ms in (10, 20, 30), "WebRTC VAD supports 10/20/30 ms frames"
        self.rate = int(rate)
        if self.rate not in (8000, 16000, 32000, 48000):
            raise ValueError("WebRTC VAD requires rate in {8000,16000,32000,48000}")

        self.vad = webrtcvad.Vad(int(aggressiveness))
        self.frame_ms = int(frame_ms)
        self.frame_len = int(self.rate * self.frame_ms / 1000)

        self.min_speech_frames = max(1, int(min_speech_ms / self.frame_ms))
        self.end_silence_frames = max(1, int(end_silence_ms / self.frame_ms))

    def split_speech(self, pcm16: np.ndarray) -> list[np.ndarray]:
        pcm16 = np.asarray(pcm16, dtype=np.int16).reshape(-1)
        n = len(pcm16)
        if n < self.frame_len:
            return []

        frames = []
        for i in range(0, n - self.frame_len + 1, self.frame_len):
            frames.append(pcm16[i:i + self.frame_len])

        segments: list[np.ndarray] = []
        buf: list[np.ndarray] = []
        speech_count = 0
        silence_count = 0
        in_speech = False

        for fr in frames:
            is_speech = self.vad.is_speech(fr.tobytes(), self.rate)

            if is_speech:
                buf.append(fr)
                speech_count += 1
                silence_count = 0
                if not in_speech and speech_count >= self.min_speech_frames:
                    in_speech = True
            else:
                if in_speech:
                    buf.append(fr)
                    silence_count += 1
                    if silence_count >= self.end_silence_frames:
                        segments.append(np.concatenate(buf).astype(np.int16))
                        buf = []
                        speech_count = 0
                        silence_count = 0
                        in_speech = False
                else:
                    buf = []
                    speech_count = 0
                    silence_count = 0

        if in_speech and buf:
            segments.append(np.concatenate(buf).astype(np.int16))

        return segments
