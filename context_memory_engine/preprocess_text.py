# Preprocess transcribed text (remove puncutation and noise, etc)

import string
import re
from context_memory_engine.constants import FILLER_WORDS

def preprocess_text (text):
    text = text.lower()

    text = text.translate(str.maketrans('', '', string.punctuation))    # Remove punctuation
    text = re.sub(r'[^a-z\s]', '', text)                                # Remove non-alphanumeric characters
    text = re.sub(r'\s+', ' ', text).strip()                            # Remove extra white space

    clean_text = ' '.join(word for word in text.split() if word not in FILLER_WORDS)
    
    return clean_text