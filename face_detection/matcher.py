import numpy as np

# Cosine similarity function to measure how similar 2 vectors are (to compare face embeddings)
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Common threshold for face similarity is 0.6
def match_embedding(embedding, known_faces, threshold = 0.6):
    for name, emb_list in known_faces.items():
        # Ensure we’re comparing to a list of embeddings
        if isinstance(emb_list, np.ndarray):
            emb_list = [emb_list]
        
        # If embedding matches any face in database (within the threshold), return the person's name
        for known_emb in emb_list:
            if cosine_similarity(embedding, known_emb) > threshold:
                return name
            
    return "Unknown"
