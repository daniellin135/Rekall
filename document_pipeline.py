import cv2
import pytesseract
import spacy
import re
import json
from transformers import pipeline
from datetime import datetime, timedelta
import time

# Load NLP tools
nlp = spacy.load("en_core_web_sm")
qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

# Start webcam
cap = cv2.VideoCapture(0)

def process_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    text = pytesseract.image_to_string(gray)
    return text.strip()

def extract_named_entities(text):
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]

def extract_questions(text):
    return [line.strip() for line in text.split("\n") if line.strip().endswith("?")]

def parse_date(date_str):
    today = datetime.today()
    date_str = date_str.lower().strip()

    weekdays = {
        "monday": 0, "tuesday": 1, "wednesday": 2,
        "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6
    }
    for day, index in weekdays.items():
        if day in date_str:
            days_ahead = (index - today.weekday() + 7) % 7
            days_ahead = 7 if days_ahead == 0 else days_ahead
            return (today + timedelta(days=days_ahead)).strftime("%Y-%m-%d")

    mmdd_match = re.match(r"(\d{1,2})/(\d{1,2})", date_str)
    if mmdd_match:
        month, day = map(int, mmdd_match.groups())
        try:
            parsed = datetime(today.year, month, day)
            return parsed.strftime("%Y-%m-%d")
        except:
            return None

    try:
        parsed = datetime.strptime(date_str, "%B %d").replace(year=today.year)
        return parsed.strftime("%Y-%m-%d")
    except:
        return None

def extract_dates(text):
    doc = nlp(text)
    dates = []
    for ent in doc.ents:
        if ent.label_ in ["DATE", "CARDINAL"]:
            parsed = parse_date(ent.text)
            if parsed:
                dates.append((parsed, ent.text))
    return dates


def extract_times(text):
    # Extracts times like 10:30am, 2 PM, 14:00
    return re.findall(r'\b\d{1,2}:\d{2}\s*(?:am|pm)?\b|\b\d{1,2}\s*(?:am|pm)\b', text, re.IGNORECASE)


# ---------------------------
# Webcam text capture
# ---------------------------
print("📷 Starting webcam... Please hold still...")
time.sleep(3)  # ⏳ 3-second delay before capturing
print("📸 Capturing frame...")


text_data = ""
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Document View", frame)
    key = cv2.waitKey(1)

    text_data = process_frame(frame)
    if len(text_data.split()) >= 5 or key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# ---------------------------
# Process text
# ---------------------------
print("\n📄 \033[1mExtracted Text\033[0m")
print(text_data)
times = extract_times(text_data)


entities = extract_named_entities(text_data)
questions = extract_questions(text_data)
calendar_matches = extract_dates(text_data)

# Split text into sentences to attach to dates
lines = [line.strip() for line in text_data.split("\n") if line.strip()]

# Match sentence to each calendar date
structured_events = []
used_lines = set()

for date, trigger_text in calendar_matches:
    best_match = ""
    for line in lines:
        if trigger_text in line and line not in used_lines:
            best_match = line
            used_lines.add(line)
            break

    # Fallback: if no good match
    if not best_match:
        best_match = f"Event for {trigger_text}"

    # Special handling: if line contains "and" and multiple days like "Mondays and Thursdays"
    if "and" in best_match and any(day in best_match.lower() for day in ["monday", "tuesday", "wednesday", "thursday", "friday"]):
        weekdays = re.findall(r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", best_match.lower())
        for weekday in weekdays:
            parsed = parse_date(weekday)
            if parsed:
                structured_events.append({
                    "date": parsed,
                    "description": best_match
                })
    else:
        structured_events.append({
            "date": date,
            "description": best_match
        })


# Print results
print("\n📅 \033[1mCalendar Dates\033[0m")
for ev in structured_events:
    print(f"- {ev['date']} ← {ev['description']}")

# Save JSON
output = {
    "events": structured_events,
    "questions": questions
}


with open("calendar_events.json", "w") as f:
    json.dump(output, f, indent=2)

print("\n✅ \033[1mSaved structured data to 'calendar_events.json'\033[0m")

from calendar_integration import extract_event_from_text, EventQueue
import uuid

# Step 1: Create event queue
queue = EventQueue()
person_id = uuid.uuid4()

# Step 2: Feed structured events into your calendar logic
for ev in structured_events:
    full_text = ev['description']  # your extracted sentence
    event = extract_event_from_text(full_text, person_id)
    if event:
        success = queue.add_event(event)
        print(f"🟢 Queued: {event}" if success else f"🟡 Skipped (duplicate/overlap): {event}")
    else:
        print(f"🔴 No datetime found in: \"{full_text}\"")

# Step 3: Push confirmed events to calendar
print("\n📤 Confirming and pushing events to Google Calendar...")
confirmed = queue.confirm_and_push_events()
print(f"\n✅ {len(confirmed)} event(s) successfully created.")

