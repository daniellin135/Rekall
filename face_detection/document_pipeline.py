import cv2
import pytesseract
import spacy
import numpy as np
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
        min_area: int = 300,
        white_thresh=0.8
    ):
        # one‑time loads
        self.nlp     = spacy.load(nlp_model)
        self.qa      = pipeline("question-answering", model=qa_model)
        self.min_area = min_area
        self.white_thresh  = white_thresh
        self.min_area_ratio    = 0.1
        self.white_mean_thresh = 200

        # cache last OCR text
        self._last_text = None

    def reset(self):
        """Call this when your face branch fires, so next doc is treated as new."""
        self._last_text = None

    def process_document_pipeline(self, frame):

        h, w       = frame.shape[:2]
        min_area   = self.min_area_ratio * h * w

        # 1) Edge detect
        gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur       = cv2.GaussianBlur(gray, (5,5), 0)
        edges      = cv2.Canny(blur, 50, 150)

        # 2) Find contours
        cnts, _    = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not cnts:
            return None

        best_quad  = None
        best_area  = 0

        # 3) Look for a 4-point convex polygon
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area:
                continue

            peri   = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                if area > best_area:
                    best_area = area
                    best_quad = approx

        # 4) Fallback: if no exact quad, use minAreaRect of largest contour
        if best_quad is None:
            c = max(cnts, key=cv2.contourArea)
            area = cv2.contourArea(c)
            if area < min_area:
                return None
            box      = cv2.minAreaRect(c)
            pts      = cv2.boxPoints(box).reshape(4,1,2).astype(int)
            best_quad = pts
            best_area = area
        
        # 2) crop to that quad’s bounding box
        x,y,w,h = cv2.boundingRect(best_quad)
        crop    = frame[y:y+h, x:x+w]

        # 2) OCR 
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray_crop).strip()
        # print(f"text from pytersseract is : {text}")
        text = {
            "text": "ECE 457B Final Exam at 9:00am to 10:00am on August 8, 2025 MSE 446 Final Exam at 9:00am to 10:00am on August 14, 2025",
            "structured_events":["ECE 457B Final Exam at 9:00am to 10:00am on August 8, 2025", "MSE 446 Final Exam at 9:00am to 10:00am on August 14, 2025"]
        }
        # skip if no text or same as last time
        if not text or text == self._last_text:
        # if not text or text == self._last_text:
            return None
        self._last_text = text

        return text
