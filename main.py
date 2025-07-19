# import sounddevice as sd
# import queue
# import json
# from vosk import Model, KaldiRecognizer

# model = Model("vosk-model-small-en-us-0.15")
# rec = KaldiRecognizer(model, 16000)
# q = queue.Queue()

# def callback(indata, frames, time, status):
#     if status:
#         print(status)
#     q.put(bytes(indata))

# print("Say something!")
# with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
#                        channels=1, callback=callback):
#     while True:
#         data = q.get()
#         if rec.AcceptWaveform(data):
#             result = json.loads(rec.Result())
#             print("You said:", result.get("text", ""))
#         else:
#             partial = json.loads(rec.PartialResult())

from face_detection.loop import run_face_loop

if __name__ == "__main__":
    run_face_loop()
