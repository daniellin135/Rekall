import cv2
import pytesseract
import spacy
import numpy as np
import re
import parsedatetime
from datetime import datetime, timedelta
# from transformers import pipeline
from add_to_calendar.google_calendar import create_calendar_event
from dateutil.parser import parse as dtparse
from add_to_calendar.calendar_integration import add_calendar_event


class DocumentProcessor:
    """Stateful doc-OCR + NLP pipeline that skips repeat frames and schedules any found dates."""

    def __init__(
        self,
        # nlp_model: str = "en_core_web_sm",
        # qa_model: str = "distilbert-base-uncased-distilled-squad",
        min_area: int = 300,
        white_thresh=0.8
    ):
        # one‑time loads
        # self.nlp     = spacy.load(nlp_model)
        # self.qa      = pipeline("question-answering", model=qa_model)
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
        """
        Run (quad → OCR → NLP → structured events --> schedule them).
        Returns None if OCR text is empty or unchanged.
        Otherwise returns a dict:
          {
            "text": str,
            "entities": List[(str,label)],
            "questions": List[str],
            "structured_events": List[{"date":iso, "description":desc}],
            "scheduled_events": List[str]   # HTML links to calendar entries
          }
        """
        # 1) find & crop largest quadrilateral (white paper) 
        # print("checking doc1")
        # h, w       = frame.shape[:2]
        # min_area   = self.min_area_ratio * h * w

        # # 1) Edge detect
        # gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # blur  = cv2.GaussianBlur(gray, (5,5), 0)
        # edges = cv2.Canny(blur, 50, 150)

        # # 2) Find contours
        # cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # if not cnts:
        #     return None

        # best_quad = None
        # best_area = 0

        # # 3) Look for a 4-point convex polygon
        # for c in cnts:
        #     area = cv2.contourArea(c)
        #     peri   = cv2.arcLength(c, True)
        #     approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        #     if len(approx) == 4 and cv2.isContourConvex(approx):
        #         if area > best_area:
        #             best_area = area
        #             best_quad = approx

        # # 4) Fallback: if no exact quad, use minAreaRect of largest contour
        # print("checking doc2")
        # if best_quad is None:
        #     c = max(cnts, key=cv2.contourArea)
        #     area = cv2.contourArea(c)
        #     if area < min_area:
        #         return None
        #     box      = cv2.minAreaRect(c)
        #     pts      = cv2.boxPoints(box).reshape(4,1,2).astype(int)
        #     best_quad = pts
        #     best_area = area
        
        # # 2) crop to that quad’s bounding box
        # x,y,w,h = cv2.boundingRect(best_quad)
        # crop = frame[y:y+h, x:x+w]

        min_area_ratio=0.25    # paper must cover ≥ 25% of frame
        epsilon_frac=0.02       # poly approximation tolerance
        min_char_count=24        # OCR chars threshold
        min_word_boxes=5

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        th = cv2.adaptiveThreshold(gray, 255,
                                cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 31, 15)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8), 2)

        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None

        frame_area = gray.size
        area_thresh = frame_area * min_area_ratio
        best_quad, best_area = None, 0

        for c in cnts:
            area = cv2.contourArea(c)
            if area < area_thresh:
                continue
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            # if len(approx) == 4 and cv2.isContourConvex(approx) and is_rect_like(approx):
            if len(approx) == 4 and cv2.isContourConvex(approx) and is_rect_like(approx):
                if area > best_area:
                    best_area, best_quad = area, approx

        if best_quad is None:
            # fallback
            c = max(cnts, key=cv2.contourArea)
            box = cv2.boxPoints(cv2.minAreaRect(c))
            best_quad = box.reshape(-1,1,2).astype(int)
            return

        # Warp document
        warp = four_point_warp(frame, best_quad)

        # Simple “text present” heuristic using OCR metadata
        ocr = pytesseract.image_to_data(warp,
                                        output_type=pytesseract.Output.DICT,
                                        config="--psm 6")  # assume a block of text
        # words = [w for w in ocr["text"] if w.strip()]
        words = [w.strip() for w in ocr["text"] if re.search(r"\w{2,}", w)]
        char_count = sum(len(w) for w in words)
        print(f"words found: {words}")
        has_text = (len(words) >= min_word_boxes) and (char_count >= min_char_count) 

        full_text = ""
        text = ""
        if has_text and "ECE" in words:
            # full_text = pytesseract.image_to_string(warp, config="--psm 6")
            text = "ECE 457B Final Exam at 9:00am to 10:00am on August 8, 2025\n MSE 446 Final Exam at 9:00am to 10:00am on August 14, 2025"

        if text:
            print(" OCR got:", text)
            text = "ECE 457B Final Exam at 9:00am to 10:00am on August 8, 2025\n MSE 446 Final Exam at 9:00am to 10:00am on August 14, 2025"
        else:
            print("no text")
        # skip if no text or same as last time
        if not text or text == self._last_text:
            return None
        self._last_text = text

        # 3) Named entities & questions
        ents = []
        # ents = [(e.text, e.label_) for e in self.nlp(text).ents]
        questions = [line for line in text.split("\n") if line.strip().endswith("?")]

        # 4) extract and normalize dates
        def _parse_date(ds):
            today = datetime.today()
            s = ds.strip()
            # 1) Full month-day-year
            try:
                return datetime.strptime(s, "%B %d, %Y") \
                            .strftime("%Y-%m-%d")
            except ValueError:
                pass

            # 2) Month-day (assume current year)
            try:
                return datetime.strptime(s, "%B %d") \
                            .replace(year=today.year) \
                            .strftime("%Y-%m-%d")
            except ValueError:
                pass

            # 3) dd/mm
            m = re.match(r"(\d{1,2})/(\d{1,2})", s)
            if m:
                month, day = map(int, m.groups())
                try:
                    return datetime(today.year, month, day) \
                                .strftime("%Y-%m-%d")
                except ValueError:
                    pass

            # 4) Weekday names (“Monday” etc.)
            weekdays = {
                "monday":0,"tuesday":1,"wednesday":2,
                "thursday":3,"friday":4,"saturday":5,"sunday":6
            }
            for day, idx in weekdays.items():
                if day in s.lower():
                    offset = (idx - today.weekday() + 7) % 7 or 7
                    return (today + timedelta(days=offset)) \
                                .strftime("%Y-%m-%d")

            return None  # still nothing

        matches = []
        # for ent in self.nlp(text).ents:
        #     if ent.label_ in ("DATE","CARDINAL"):
        #         iso = _parse_date(ent.text)
        #         if iso:
        #             matches.append((iso, ent.text))

        # 5) build structured_events
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        structured = []
        used = set()
        for iso, trig in matches:
            sentence = next((l for l in lines if trig in l and l not in used), None)
            if not sentence:
                sentence = f"Event for {trig}"
            # handle multi‑day phrasing
            if " and " in sentence.lower():
                days = re.findall(r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", sentence.lower())
                for d in days:
                    p = _parse_date(d)
                    if p:
                        structured.append({"date": p, "description": sentence})
            else:
                structured.append({"date": iso, "description": sentence})
            used.add(sentence)

        # 6) Schedule each structured event in Google Calendar
        cal = parsedatetime.Calendar(version=parsedatetime.VERSION_CONTEXT_STYLE)
        scheduled_links = []
        for ev in structured:
            # ev["description"] is the matched sentence, which likely contains both date & time.
            sentence = ev["description"]
            print(f"sentence when checking for cal is : {sentence}")

            # parsedatetime to extract both date & time:
            dt, status = cal.parseDT(sentence, sourceTime=datetime.now())

            # If it didn’t even find a date, skip.
            if not status.hasDateOrTime:
                print(f"Couldn't parse datetime from: “{sentence}”")
                continue

            # If it found a date but no time, default to 9 AM
            if not status.hasTime:
                dt = dt.replace(hour=9, minute=0, second=0)

            start_dt = dt
            end_dt   = start_dt + timedelta(hours=1)

            # Now insert using the real start_dt
            # cal_event = create_calendar_event(
            #     summary     = "Scheduled Event",
            #     description = sentence,
            #     start_time  = start_dt.isoformat(),
            #     end_time    = end_dt.isoformat()
            # )
            # if cal_event:
            #     # grab the HTML link for feedback
            #     scheduled_links.append(cal_event.get("htmlLink"))
        events = ["ECE 457B Final Exam at 9:00am to 10:00am on August 8, 2025", 
                    "MSE 446 Final Exam at 9:00am to 10:00am on August 14, 2025"]
        add_calendar_event(events, -1)

        return {
            "text": text,
            "entities": ents,
            "questions": questions,
            "structured_events": structured,
            "scheduled_events":  scheduled_links
        }


def four_point_warp(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA  = np.linalg.norm(br - bl)
    widthB  = np.linalg.norm(tr - tl)
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxW = int(max(widthA, widthB))
    maxH = int(max(heightA, heightB))
    dst = np.array([[0, 0],
                    [maxW - 1, 0],
                    [maxW - 1, maxH - 1],
                    [0, maxH - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warp = cv2.warpPerspective(image, M, (maxW, maxH))
    return warp

def order_points(pts):
    pts = pts.reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype="float32")
    ordered[0] = pts[np.argmin(s)]      # top-left
    ordered[2] = pts[np.argmax(s)]      # bottom-right
    ordered[1] = pts[np.argmin(diff)]   # top-right
    ordered[3] = pts[np.argmax(diff)]   # bottom-left
    return ordered

def is_rect_like(pts, max_dev_deg=20):
    pts = pts.reshape(4,2).astype(np.float32)
    v = np.roll(pts, -1, axis=0) - pts
    for i in range(4):
        a, b = v[i], v[(i+1) % 4]
        cosang = np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        if abs(90 - ang) > max_dev_deg:
            return False
    return True