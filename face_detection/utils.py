import pickle
import os

def load_known_faces(path="face_detection/known_faces.pkl"):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return {}

def save_known_faces(known_faces, path="face_detection/known_faces.pkl"):
    with open(path, "wb") as f:
        pickle.dump(known_faces, f)
