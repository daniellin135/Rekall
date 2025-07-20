# import cv2
# import pytesseract
# import spacy
# import re
# import json
# from transformers import pipeline
# from datetime import datetime, timedelta
# import time

# # # Load NLP tools
# nlp = spacy.load("en_core_web_sm")
# qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

# # # Start webcam
# # cap = cv2.VideoCapture(1)

# # def find_document_quad(frame, min_area=50000):
# #     """Return the 4‑point contour of the largest quadrilateral in the frame, or None."""
# #     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
# #     blur = cv2.GaussianBlur(gray, (5, 5), 0)
# #     edges = cv2.Canny(blur, 75, 200)

# #     cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
# #     best = None
# #     best_area = 0

# #     for c in cnts:
# #         peri = cv2.arcLength(c, True)
# #         approx = cv2.approxPolyDP(c, 0.02 * peri, True)
# #         if len(approx) == 4:
# #             area = cv2.contourArea(approx)
# #             if area > best_area and area > min_area:
# #                 best_area = area
# #                 best = approx

# #     return best  # either a 4×1×2 array or None

# # def crop_document(frame, quad):
# #     """Crop to the bounding rect of the quad (fast & simple)."""
# #     x, y, w, h = cv2.boundingRect(quad)
# #     return frame[y : y + h, x : x + w]

# # def process_frame(frame):
# #     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
# #     text = pytesseract.image_to_string(gray)
# #     return text.strip()

# # def extract_named_entities(text):
# #     doc = nlp(text)
# #     return [(ent.text, ent.label_) for ent in doc.ents]

# # def extract_questions(text):
# #     return [line.strip() for line in text.split("\n") if line.strip().endswith("?")]

# # def parse_date(date_str):
# #     today = datetime.today()
# #     date_str = date_str.lower().strip()

# #     weekdays = {
# #         "monday": 0, "tuesday": 1, "wednesday": 2,
# #         "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6
# #     }
# #     for day, index in weekdays.items():
# #         if day in date_str:
# #             days_ahead = (index - today.weekday() + 7) % 7
# #             days_ahead = 7 if days_ahead == 0 else days_ahead
# #             return (today + timedelta(days=days_ahead)).strftime("%Y-%m-%d")

# #     mmdd_match = re.match(r"(\d{1,2})/(\d{1,2})", date_str)
# #     if mmdd_match:
# #         month, day = map(int, mmdd_match.groups())
# #         try:
# #             parsed = datetime(today.year, month, day)
# #             return parsed.strftime("%Y-%m-%d")
# #         except:
# #             return None

# #     try:
# #         parsed = datetime.strptime(date_str, "%B %d").replace(year=today.year)
# #         return parsed.strftime("%Y-%m-%d")
# #     except:
# #         return None

# # def extract_dates(text):
# #     doc = nlp(text)
# #     dates = []
# #     for ent in doc.ents:
# #         if ent.label_ in ["DATE", "CARDINAL"]:
# #             parsed = parse_date(ent.text)
# #             if parsed:
# #                 dates.append((parsed, ent.text))
# #     return dates


# # def extract_times(text):
# #     # Extracts times like 10:30am, 2 PM, 14:00
# #     return re.findall(r'\b\d{1,2}:\d{2}\s*(?:am|pm)?\b|\b\d{1,2}\s*(?:am|pm)\b', text, re.IGNORECASE)


# # # ---------------------------
# # # Webcam text capture
# # # ---------------------------
# # print("📷 Starting webcam... Please hold still...")
# # time.sleep(3)  # ⏳ 3-second delay before capturing
# # print("📸 Capturing frame...")


# # text_data = ""
# # while True:
# #     ret, frame = cap.read()
# #     if not ret:
# #         break
# #     cv2.imshow("Document View", frame)
# #     key = cv2.waitKey(1)

# #     text_data = process_frame(frame)
# #     if len(text_data.split()) >= 5 or key == ord("q"):
# #         break

# # cap.release()
# # cv2.destroyAllWindows()

# # # ---------------------------
# # # Process text
# # # ---------------------------
# # print("\n📄 \033[1mExtracted Text\033[0m")
# # print(text_data)
# # times = extract_times(text_data)


# # entities = extract_named_entities(text_data)
# # questions = extract_questions(text_data)
# # calendar_matches = extract_dates(text_data)

# # # Split text into sentences to attach to dates
# # lines = [line.strip() for line in text_data.split("\n") if line.strip()]

# # # Match sentence to each calendar date
# # structured_events = []
# # used_lines = set()

# # for date, trigger_text in calendar_matches:
# #     best_match = ""
# #     for line in lines:
# #         if trigger_text in line and line not in used_lines:
# #             best_match = line
# #             used_lines.add(line)
# #             break

# #     # Fallback: if no good match
# #     if not best_match:
# #         best_match = f"Event for {trigger_text}"

# #     # Special handling: if line contains "and" and multiple days like "Mondays and Thursdays"
# #     if "and" in best_match and any(day in best_match.lower() for day in ["monday", "tuesday", "wednesday", "thursday", "friday"]):
# #         weekdays = re.findall(r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", best_match.lower())
# #         for weekday in weekdays:
# #             parsed = parse_date(weekday)
# #             if parsed:
# #                 structured_events.append({
# #                     "date": parsed,
# #                     "description": best_match
# #                 })
# #     else:
# #         structured_events.append({
# #             "date": date,
# #             "description": best_match
# #         })


# # # Print results
# # print("\n📅 \033[1mCalendar Dates\033[0m")
# # for ev in structured_events:
# #     print(f"- {ev['date']} ← {ev['description']}")

# # # Save JSON
# # output = {
# #     "events": structured_events,
# #     "questions": questions
# # }


# # with open("calendar_events.json", "w") as f:
# #     json.dump(output, f, indent=2)

# # print("\n✅ \033[1mSaved structured data to 'calendar_events.json'\033[0m")


# def process_document_pipeline(frame, min_area=50000):
#     """
#     1) find largest quadrilateral (white paper),
#     2) crop it,
#     3) OCR it,
#     4) extract entities, questions, dates,
#     5) build a list of structured events.
#     Returns: {
#       "text": str,
#       "entities": List[(str,label)],
#       "questions": List[str],
#       "dates": [(iso_date, original_text)],
#       "structured_events": [ { "date":iso, "description":desc }, ... ]
#     }
#     """
#     # 1) find & crop
#     gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     blur  = cv2.GaussianBlur(gray, (5,5), 0)
#     edges = cv2.Canny(blur, 75, 200)
#     cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

#     best_quad  = None
#     best_area  = 0
#     for c in cnts:
#         peri   = cv2.arcLength(c, True)
#         approx = cv2.approxPolyDP(c, 0.02 * peri, True)
#         if len(approx) == 4:
#             area = cv2.contourArea(approx)
#             if area > best_area and area > min_area:
#                 best_area  = area
#                 best_quad  = approx

#     if best_quad is not None:
#         x,y,w,h = cv2.boundingRect(best_quad)
#         doc_img  = frame[y:y+h, x:x+w]
#     else:
#         doc_img = frame  # fallback: OCR the whole frame

#     # 2) OCR
#     gray_crop = cv2.cvtColor(doc_img, cv2.COLOR_BGR2GRAY)
#     text = pytesseract.image_to_string(gray_crop).strip()

#     # 3) NLP helpers
#     def extract_named_entities(txt):
#         return [(ent.text, ent.label_) for ent in nlp(txt).ents]

#     def extract_questions(txt):
#         return [line for line in txt.split('\n') if line.strip().endswith('?')]

#     def parse_date(date_str):
#         today = datetime.today()
#         ds = date_str.lower().strip()
#         weekdays = {
#             "monday":0,"tuesday":1,"wednesday":2,"thursday":3,
#             "friday":4,"saturday":5,"sunday":6
#         }
#         for day, idx in weekdays.items():
#             if day in ds:
#                 d = (idx - today.weekday() + 7) % 7 or 7
#                 return (today + timedelta(days=d)).strftime("%Y-%m-%d")
#         m = re.match(r"(\d{1,2})/(\d{1,2})", ds)
#         if m:
#             month, day = map(int, m.groups())
#             try:
#                 return datetime(today.year, month, day).strftime("%Y-%m-%d")
#             except: pass
#         try:
#             return datetime.strptime(ds, "%B %d").replace(year=today.year).strftime("%Y-%m-%d")
#         except: return None

#     def extract_dates(txt):
#         out = []
#         for ent in nlp(txt).ents:
#             if ent.label_ in ["DATE","CARDINAL"]:
#                 parsed = parse_date(ent.text)
#                 if parsed:
#                     out.append((parsed, ent.text))
#         return out

#     # 4) build structured events
#     entities = extract_named_entities(text)
#     questions = extract_questions(text)
#     calendar_matches = extract_dates(text)
#     lines = [l.strip() for l in text.split('\n') if l.strip()]

#     structured = []
#     used = set()
#     for iso, trigger in calendar_matches:
#         # find a matching sentence
#         match = next((l for l in lines if trigger in l and l not in used), None)
#         if not match:
#             match = f"Event for {trigger}"
#         # handle e.g. "Mondays and Thursdays"
#         if " and " in match.lower():
#             days = re.findall(r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", match.lower())
#             for d in days:
#                 pd = parse_date(d)
#                 if pd:
#                     structured.append({"date": pd, "description": match})
#         else:
#             structured.append({"date": iso, "description": match})
#         if match in lines:
#             used.add(match)

#     return {
#         "text": text,
#         "entities": entities,
#         "questions": questions,
#         "dates": calendar_matches,
#         "structured_events": structured
#     }

import cv2
import pytesseract
import spacy
import re
import parsedatetime
from datetime import datetime, timedelta
from transformers import pipeline
from add_to_calendar.google_calendar import create_calendar_event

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

        # skip if no text or same as last time
        if not text or text == self._last_text:
            return None
        self._last_text = text

        # 3) Named entities & questions
        ents = [(e.text, e.label_) for e in self.nlp(text).ents]
        questions = [line for line in text.split("\n") if line.strip().endswith("?")]

        # 4) extract and normalize dates
        def _parse_date(ds):
            today = datetime.today()
            s = ds.lower().strip()
            weekdays = {
                "monday":0,"tuesday":1,"wednesday":2,
                "thursday":3,"friday":4,"saturday":5,"sunday":6
            }
            for day, idx in weekdays.items():
                if day in s:
                    d = (idx - today.weekday() + 7) % 7 or 7
                    return (today + timedelta(days=d)).strftime("%Y-%m-%d")
            m = re.match(r"(\d{1,2})/(\d{1,2})", s)
            if m:
                month, day = map(int, m.groups())
                try:
                    return datetime(today.year, month, day).strftime("%Y-%m-%d")
                except: pass
            try:
                return datetime.strptime(s, "%B %d").replace(year=today.year).strftime("%Y-%m-%d")
            except: return None

        matches = []
        for ent in self.nlp(text).ents:
            if ent.label_ in ("DATE","CARDINAL"):
                iso = _parse_date(ent.text)
                if iso:
                    matches.append((iso, ent.text))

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
            cal_event = create_calendar_event(
                summary     = "Scheduled Event",
                description = sentence,
                start_time  = start_dt,
                end_time    = end_dt
            )
            if cal_event:
                # grab the HTML link for feedback
                scheduled_links.append(cal_event.get("htmlLink"))

        return {
            "text": text,
            "entities": ents,
            "questions": questions,
            "structured_events": structured,
            "scheduled_events":  scheduled_links
        }
