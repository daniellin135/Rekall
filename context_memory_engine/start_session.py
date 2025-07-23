import json
import numpy as np
import sounddevice as sd
import multiprocessing as mp
from pathlib import Path
import wave, tempfile

from context_memory_engine.stt_backend import init_stt_backend
from context_memory_engine.context_engine import ContextEngine
from context_memory_engine.overlay import context_to_overlay
from context_memory_engine.context_engine import ContextEngine
from context_memory_engine.overlay import context_to_overlay, clear_context_to_overlay
from add_to_calendar.calendar_integration import add_calendar_event

try:
    import os
    USE_OPENAI = bool(int(os.getenv("CTX_USE_OPENAI", "0")))
except Exception:  
    USE_OPENAI = False

WHISPER_MODEL_SIZE = "small"  

RATE, CHANS, REC_SEC = 16000, 1, 6 
_STT = init_stt_backend(prefer_whisper=True)

def _record_chunk(duration_s: float) -> np.ndarray:
    print("in record")
    frames = sd.rec(int(duration_s * RATE), samplerate=RATE, channels=CHANS, dtype="int16", blocking=True)
    print("got frames")
    sd.wait()
    print("after wait")
    return frames.copy()  # shape (samples,1)

def _write_wav(path: Path, pcm16: np.ndarray):
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(CHANS)
        wf.setsampwidth(2)  # int16
        wf.setframerate(RATE)
        wf.writeframes(pcm16.tobytes())

def start_session(face_id, stop_event: mp.Event):
    print(f"starting session for user: {face_id}")
    ctx = ContextEngine()

    tmpf = tempfile.NamedTemporaryFile(suffix=f"_face{face_id}.wav", delete=False)
    tmp_path = Path(tmpf.name)
    tmpf.close()  

    collected = []

    try:
        print("displaying context for user")
        context_to_overlay(ctx.get_context(face_id))
        while not stop_event.is_set():
            print("trying to record: ")
            print(sd.query_devices())
            chunk = _record_chunk(REC_SEC)
            
            print("RECORDED ")
            collected.append(chunk.reshape(-1)) 
            print("COLLECTED ")
            print("[record] captured chunk", len(collected))

            # if (len(collected) == 3):
            #     break

        clear_context_to_overlay()
        if not collected:
            print("[session] no audio captured.")
            return

        pcm = np.concatenate(collected).astype(np.int16)
        _write_wav(tmp_path, pcm)
        print(f"[session] wrote temp wav: {tmp_path} ({pcm.shape[0]/RATE:.1f}s)")

        # Transcribe full session
        text = _STT.transcribe(pcm, RATE).strip()
        print("[session transcript]", text)

        add_calendar_event(text, face_id)

        ctx.add_conversation_session(face_id, text)

        # import json, pprint, os
        # pprint.pprint(ctx.get_context(0))

    finally:
        ctx.close()
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        print(f"ending session for user: {face_id}")

# if __name__ == "__main__":
#     stop_evt = mp.Event()
#     start_session(0, stop_evt) 