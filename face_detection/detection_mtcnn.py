from facenet_pytorch import MTCNN
import torch

class FaceDetector:
    def __init__(self, device='cpu'):
        # Set up MTCNN to return all detected faces
        self.detector = MTCNN(keep_all=True, device=torch.device(device))

    # Return bounding boxes on detected faces
    def detect(self, frame):
        boxes, _ = self.detector.detect(frame)
        return boxes.tolist() if boxes is not None else []
