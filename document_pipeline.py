# document_pipeline.py

import cv2
import pytesseract
import spacy
from transformers import pipeline
import re
from dateutil.parser import parse as parse_date

# Load NLP models
nlp = spacy.load("en_core_web_sm")
qa_model = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

# Real-time OCR + Processing
def process_frame(frame):
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    text = pytesseract.image_to_string(gray)

    print("\n--- Extracted Text ---")
    print(text)

    # Named Entity Recognition
    doc = nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    print("\n--- Named Entities ---")
    print(entities)

    # Find questions
    questions = [line for line in text.split('\n') if '?' in line]
    print("\n--- Detected Questions ---")
    print(questions)

    # Try to answer questions
    for q in questions:
        answer = qa_model({'question': q, 'context': text})
        print(f"Q: {q}\nA: {answer['answer']}")

    # Parse and extract dates
    print("\n--- Calendar Dates ---")
    for ent_text, label in entities:
        if label == "DATE":
            try:
                dt = parse_date(ent_text, fuzzy=True)
                print(f"📅 Add to Calendar: {dt}")
            except:
                pass

# Run webcam
cap = cv2.VideoCapture(0)
print("📷 Starting webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    process_frame(frame)

    cv2.imshow("Document View", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
