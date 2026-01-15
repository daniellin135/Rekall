# face_detection/detection.py
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
import os

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "models",
    "blaze_face_short_range.tflite"
)

class FaceDetector:
    def __init__(self, min_conf=0.5):
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            min_detection_confidence=min_conf
        )
        self.detector = vision.FaceDetector.create_from_options(options)

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )

        result = self.detector.detect(mp_image)

        boxes = []
        for det in result.detections:
            bbox = det.bounding_box
            x1 = int(bbox.origin_x)
            y1 = int(bbox.origin_y)
            x2 = int(bbox.origin_x + bbox.width)
            y2 = int(bbox.origin_y + bbox.height)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])

        return boxes
