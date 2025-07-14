import cv2
import pytesseract
import spacy
from transformers import pipeline
import re
from dateutil.parser import parse as parse_date

# Load NLP models
nlp = spacy.load("en_core_web_sm")
qa_model = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

# Start webcam
cap = cv2.VideoCapture(0)

def print_section(title, content):
    print(f"\n\033[1m{title}\033[0m")
    if isinstance(content, list):
        if not content:
            print("None")
        else:
            for item in content:
                print(f"- {item}")
    else:
        print(content)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    text = pytesseract.image_to_string(gray).strip()

    if text:
        print_section("📄 Extracted Text", text)

        # Named Entities
        doc = nlp(text)
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        print_section("🏷️ Named Entities", [f"{ent[0]} ({ent[1]})" for ent in entities])

        # Questions
        questions = [line.strip() for line in text.split('\n') if '?' in line]
        print_section("❓ Detected Questions", questions)

        # Dates
        dates = []
        for word in text.split():
            try:
                parsed = parse_date(word, fuzzy=False)
                dates.append(str(parsed.date()))
            except:
                continue
        print_section("📅 Calendar Dates", dates)

        break

    # Show webcam
    cv2.imshow("Document View", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()