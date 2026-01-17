# face_detection/detection.py
# Stub detector: Pi does NOT detect faces.
# Server (MTCNN) is the source of truth.

class FaceDetector:
    def __init__(self, min_conf=0.5):
        pass

    def detect(self, frame_bgr):
        """
        Return a single box covering the full frame.
        The server will do real face detection + alignment.
        """
        h, w = frame_bgr.shape[:2]
        return [[0, 0, w, h]]
