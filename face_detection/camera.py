import cv2
import time

# Get default camera (index = 0)
def get_camera_stream(index = 0):
    stream = cv2.VideoCapture(index)
    stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640) # Set width of video frame
    stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480) # Set height of video frame
    time.sleep(1)  # Let camera start
    for _ in range(10):  # Try for up to 2 seconds
        if stream.isOpened():
            return stream
        time.sleep(0.2)
    raise RuntimeError("Camera failed to open.")