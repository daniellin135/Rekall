from face_detection.camera import get_camera_stream
from face_detection.detection_mtcnn import FaceDetector
from face_detection.recognition import FaceEmbedder
from face_detection.matcher import match_embedding, cosine_similarity, is_consistent
from face_detection.utils import load_known_faces, save_known_faces
import numpy as np
import cv2

# Global state, stored as: 
"""
known_faces = {
    "user_0": [embedding1, embedding2, ...],
    "user_1": [embedding1, ...]
}
"""
known_faces = load_known_faces()
UNKNOWN_THRESHOLD = 5  # Must be unknown for 5 frames in a row

def run_face_loop():
    pending_emb = None
    pending_unknown = False
    consecutive_unknown_count = 0

    # Set up face detector and embedder
    stream = get_camera_stream(1)
    detector = FaceDetector()
    embedder = FaceEmbedder()

    while True:
        ret, frame = stream.read()
        if not ret:
            break

        faces = detector.detect(frame)
        # Iterate through bounding boxes for faces in current frame
        for box in faces:
            x1, y1, x2, y2 = map(int, box)
            if x1 >= x2 or y1 >= y2:
                continue

            # Crop the face in the frame for embedding
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # Get the embedding of the cropped face and store it in pending_emb for the option to enroll it
            emb = embedder.get_embedding(crop)
            name = match_embedding(emb, known_faces) # Try to match face to any saved faces

            if name == "Unknown":
                # pending_emb = emb
                # pending_unknown = True
                # print("Unknown face detected, press e to enroll:")
                # cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                # cv2.putText(frame, "Unknown", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                similarity_to_prev = cosine_similarity(emb, pending_emb) if pending_emb is not None else 0
                if pending_emb is None or similarity_to_prev > 0.9:
                    consecutive_unknown_count += 1
                else:
                    consecutive_unknown_count = 1  # New unknown face
                pending_emb = emb
                pending_unknown = True

                if consecutive_unknown_count >= UNKNOWN_THRESHOLD:
                    print(f"Unknown face detected for {UNKNOWN_THRESHOLD} frames. Press 'e' to enroll:")
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(frame, "Unknown", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            else:
                consecutive_unknown_count = 0
                pending_emb = None
                # Automatic new view registration
                # If face is recognized, but the embedding is slightly different (different angles), add it to list for future identification
                pending_unknown = False
                best_match = max(known_faces[name], key=lambda e: cosine_similarity(emb, e)) # Get the saved embedding that is the closest match to the current embedding
                similarity = cosine_similarity(emb, best_match)

                # Add embedding if it's a new view of the same person, but not completely mismatched
                if 0.75 < similarity < 0.85 and is_consistent(emb, known_faces[name]):
                # if 0.7 < similarity < 0.85:
                    known_faces[name].append(emb)
                    save_known_faces(known_faces)
                    print(f"Added new angle for {name}")

                # Draw a green box and label around the detected face
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Rekall Face Detection", frame)
        key = cv2.waitKey(10) & 0xFF

        # Keyboard input: q to quit, e to enroll
        if key == ord('q'):
            break
        elif key == ord('e') and pending_unknown and pending_emb is not None:
            # Enroll as new person with next ID
            existing_ids = [int(k.split("_")[1]) for k in known_faces if k.startswith("user_")]
            next_id = max(existing_ids, default=-1) + 1
            name = f"user_{next_id}"
            known_faces[name] = [pending_emb]
            save_known_faces(known_faces)
            print(f"Enrolled new person as: {name}")
            pending_unknown = False
            pending_emb = None

    # Clean up
    stream.release()
    cv2.destroyAllWindows()