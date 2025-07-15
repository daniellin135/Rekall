# face_detection/recognition.py
import onnxruntime as ort
import numpy as np
import cv2

class FaceEmbedder:
    # Load the MobileFaceNet onnx model
    def __init__(self, model_path="face_detection/models/mobilefacenet.onnx"):
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name       # Get name of input tensor

    def get_embedding(self, face_img):
        img = cv2.resize(face_img, (112, 112)).astype(np.float32)    # MobileFaceNet expects input images of size 112x112 pixels
        img = (img - 127.5) / 128.0    # Scale pixel values from [0,255] to approx [-1,1]
        img = np.transpose(img, (2, 0, 1))[None] # Reorder dimensions 
        emb = self.session.run(None, {self.input_name: img})[0][0] # Run inference using the model, get output emebedding vector
        emb = emb / np.linalg.norm(emb)  # L2 normalization
        return emb
        # return self.session.run(None, {self.input_name: img})[0][0] # Send image to model, get output emebedding vector
