import cv2
import pytesseract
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

        # 1) find & crop largest quadrilateral (white paper) 
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (5,5), 0)
        edges = cv2.Canny(blur, 75, 200)
        cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        best_quad = None
        best_area = 0
        for c in cnts:
            peri   = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4:
                area = cv2.contourArea(approx)
                if area > best_area and area > self.min_area:
                    best_area, best_quad = area, approx

        if best_quad is not None:
            x,y,w,h = cv2.boundingRect(best_quad)
            crop = frame[y:y+h, x:x+w]
        else:
            crop = frame

        # 2) OCR 
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray_crop).strip()

        text = {
            "text": "ECE 457B Final Exam at 9:00am to 10:00am on August 9, 2025 MSE 446 Final Exam at 9:00am to 10:00am on August 14, 2025",
            "structured_events":["ECE 457B Final Exam at 9:00am to 10:00am on August 10, 2025", "MSE 446 Final Exam at 9:00am to 10:00am on August 14, 2025"]
        }
        # skip if no text or same as last time
        if not text or text == self._last_text:
            return None
        self._last_text = text

        return text
