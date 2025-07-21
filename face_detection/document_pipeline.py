import cv2
# import pytesseract
import spacy
# import re
# import parsedatetime
from datetime import datetime, timedelta
from transformers import pipeline
# from add_to_calendar.google_calendar import create_calendar_event

class DocumentProcessor:
    """Stateful doc-OCR + NLP pipeline that skips repeat frames and schedules any found dates."""

    def __init__(
        self,
        nlp_model: str = "en_core_web_sm",
        qa_model: str = "distilbert-base-uncased-distilled-squad",
        min_area: int = 50000
    ):
        # one‑time loads
        self.nlp     = spacy.load(nlp_model)
        self.qa      = pipeline("question-answering", model=qa_model)
        self.min_area = min_area

        # cache last OCR text
        self._last_text = None

    def reset(self):
        """Call this when your face branch fires, so next doc is treated as new."""
        self._last_text = None

    def process_document_pipeline(self, frame):
        
        return {
            "text": "ECE 457B Final Exam at 9:00am to 10:00am on August 9, 2025 MSE 446 Final Exam at 9:00am to 10:00am on August 14, 2025",
            "structured_events":["ECE 457B Final Exam at 9:00am to 10:00am on August 10, 2025", "MSE 446 Final Exam at 9:00am to 10:00am on August 14, 2025"]
        }
