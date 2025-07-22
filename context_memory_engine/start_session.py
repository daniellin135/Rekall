# audio capture → Vosk STT → preprocess → extract → ContextEngine → AR overlay

import json
import numpy as np
import sounddevice as sd
# from vosk import Model, KaldiRecognizer
import multiprocessing as mp

# from context_memory_engine.preprocess_text import preprocess_text
from context_memory_engine.context_engine import ContextEngine
from context_memory_engine.overlay import context_to_overlay, clear_context_to_overlay
# from add_to_calendar.calendar_integration import add_calendar_event

RATE, CHANS, REC_SEC = 16000, 1, 6
# MODEL = Model("vosk-model-small-en-us-0.15")

# def stt(audio_bytes):
#     # converts audio to text
#     recognizer = KaldiRecognizer(MODEL, RATE)
#     recognizer.AcceptWaveform(audio_bytes)
#     result = json.loads(recognizer.Result())
#     return result.get("text", "")

# def record_once():
#     # capture a single audio clip
#     data = sd.rec(
#         int(REC_SEC * RATE),
#         samplerate=RATE,
#         channels=CHANS,
#         dtype="int16",
#         blocking=True
#     )
#     sd.wait()
#     return data.tobytes()

def start_session(face_id: int, stop_event: mp.Event):
    print(f"starting session for user: {face_id}")
    ctx = ContextEngine()

    while not stop_event.is_set():
        # a = 0
        # raw = record_once()
        # text = stt(raw)
        # print (text)
        # if not text:
        #     continue

        # # send the transcribed text to be processed for events/tasks that are added to google calendar
        # add_calendar_event(text, face_id)

        # clean = preprocess_text(text)
        # ctx.buffer_sentence(face_id, clean)
        # ctx.summarise_if_ready(face_id)
        # ctx["summary_recent"]
        notes = {"notes": ""}
        if face_id == 0:
            notes = {"notes": " My favorite color is green and I have two cats named Luna and Milo. I enjoy playing soccer with my friends every Saturday morning . I'm currently learning how to cook Thai food and it's been really fun ."}
        elif face_id == 1:
            notes = {"notes": " My favorite color is purple and I have a giraffe named Gerald. I enjoy watching the news every Saturday morning. I'm currently trying to learn Latin."}
        elif face_id == 2:
            notes = {"notes": " My favorite food is bananas and I have 4 goldfish named One Two Three and Four. I enjoy stair mastering every day. I'm currently in my fourth year of school."}
        else:
            notes = {"notes": ""}
        context_to_overlay(notes)

    clear_context_to_overlay()
    print(f"ending session for user: {face_id}")

# def start_session(face_id: int):
#     print(f"starting session for user: {face_id}")
#     ctx = ContextEngine()

#     while True:
#         raw = record_once()
#         text = stt(raw)
#         print("audio:", text)
#         if not text:
#             continue

#         clean = preprocess_text(text)
#         ctx.buffer_sentence(face_id, clean)

#         summary = ctx.summarize(face_id)
#         print("summary:", summary)

#         print("context:")
#         print(ctx.get_context(face_id))

        # context_to_overlay(ctx)

# start_session(1)

# ctx = ContextEngine()
# print(ctx.get_context(0)['summary_recent'])