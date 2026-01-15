# import numpy as np

# # Cosine similarity function to measure how similar 2 vectors are (to compare face embeddings)
# def cosine_similarity(a, b):
#     return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# def is_consistent(emb, profile_embs, threshold=0.65):
#     similarities = [cosine_similarity(emb, e) for e in profile_embs]
#     return np.mean(similarities) > threshold

# # Common threshold for face similarity is 0.6
# def match_embedding(embedding, known_faces, threshold=0.65):
#     best_name = "Unknown"
#     best_score = threshold  # Must be above this to be accepted

#     for name, emb_list in known_faces.items():
#         # Ensure we’re comparing to a list of embeddings
#         if isinstance(emb_list, np.ndarray):
#             emb_list = [emb_list]

#         # If embedding matches any face in database (within the threshold), return the best match
#         # for known_emb in emb_list:
#         #     sim = cosine_similarity(embedding, known_emb)
#         mean_emb = np.mean(emb_list, axis=0)
#         mean_emb /= np.linalg.norm(mean_emb)  # re-normalize
#         sim = cosine_similarity(embedding, mean_emb)
#         if sim > best_score:
#             best_score = sim
#             best_name = name

#     return best_name







# face_detection/matcher.py
from .utils import query_embedding

# If you still need these elsewhere, leave them in; otherwise you can remove.
import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def is_consistent(emb, profile_embs, threshold=0.65):
    similarities = [cosine_similarity(emb, e) for e in profile_embs]
    return np.mean(similarities) > threshold

# Uses query_embedding() to do a k-NN lookup in the HNSW index.
# Returns the person_id if distance < threshold, else "Unknown".
def match_embedding(emb, threshold=0.25):
    # emb: (D,) np.ndarray
    # threshold: max L2 distance for a match
    results = query_embedding(emb, k=1)
    if not results:
        return "Unknown"

    person_id, dist = results[0]
    print(f"[Matcher] best label: {person_id}, distance: {dist:.3f}")

    return person_id if dist < threshold else "Unknown"


def match_embedding_with_hysteresis(emb, last_id, threshold_in=0.25, threshold_out=0.32):
    results = query_embedding(emb, k=1)
    if not results:
        return "Unknown"

    person_id, dist = results[0]

    if dist <= threshold_in:
        return person_id

    if dist >= threshold_out:
        return "Unknown"
    
    print(f"[Matcher] best label: {person_id}, distance: {dist:.3f}")

    # Ambiguous zone → stick with previous identity
    return last_id
