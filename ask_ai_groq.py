import cv2
import pytesseract
from openai import OpenAI

# === Load and OCR image ===
image_path = "test_question.png"  # replace with your actual image path
img = cv2.imread(image_path)

if img is None:
    raise Exception(f"Could not load image at: {image_path}")

# Preprocess for better OCR
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (5, 5), 0)
custom_config = r'--oem 3 --psm 6'
extracted_text = pytesseract.image_to_string(gray, lang='eng', config=custom_config)

print("OCR Extracted Text:\n", extracted_text)

# === Extract questions ===
questions = [line.strip() for line in extracted_text.split("\n") if line.strip().endswith("?")]

if not questions:
    print("No questions found in image.")
else:
    # === Set up Groq (OpenAI-compatible) client ===
    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key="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"
    )

    # === Ask each question ===
    for q in questions:
        try:
            print(f"\nQuestion: {q}")
            response = client.chat.completions.create(
                model="llama3-70b-8192", 
                messages=[{"role": "user", "content": q}],
                temperature=0.7
            )
            print("AI says:", response.choices[0].message.content)
        except Exception as e:
            print(f"Error querying Groq: {e}")
