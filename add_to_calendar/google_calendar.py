# context_memory_engine/constants.py

FILLER_WORDS = {"uh", "um", "you know", "so"}
BUFFER_LIMIT = 20
ISO_FMT = "%Y-%m-%dT%H:%M:%S%z"
JSON_FILE_PATH = "/home/rekall/Desktop/text.txt"

SQLITE_WAL = True

CTX_SUM_ENABLE = True
CTX_SUM_MODEL = "gemini-2.5-flash"
CTX_SUM_MAX = 150
CTX_SUM_MIN = 20

VAD_AGGRESSIVENESS = 2
VAD_FRAME_MS = 20
VAD_MIN_SPEECH_MS = 300
VAD_END_SILENCE_MS = 600

GEMINI_API_KEY = "AIzaSyB28jXf7jIa2p7R4plR_iuWr1FRIFjmy9A"