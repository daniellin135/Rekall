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


# from picamera2 import Picamera2
# import cv2
# import time

# class PiCameraStream:
#     def __init__(self,
#                  resolution=(1280, 720),
#                  warmup_seconds=1.0):
#         self.picam2 = Picamera2()
#         # 1) Use the video pipeline: still-mode sharpening/NR, but at video framerate
#         cfg = self.picam2.create_video_configuration(
#             main={"size": resolution},
#             transform=Transform(hflip=1, vflip=1)   # <-- 180° rotate  
#         )
#         self.picam2.configure(cfg)
#         # 2) Start & warm up auto-exposure
#         self.picam2.start()
#         # 3) Give it a moment to settle (auto‑exposure, etc.)
#         time.sleep(warmup_seconds)

#     def read(self):
#         """Capture one frame. Returns (True, BGR_frame)."""
#         rgb = self.picam2.capture_array()               # H×W×3 RGB
#         bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)      # convert for OpenCV
#         return True, bgr

#     def release(self):
#         """Stop the camera and clean up."""
#         self.picam2.stop()
#         cv2.destroyAllWindows()

# def get_camera_stream(resolution=(1280, 720), warmup_seconds=1.0):
#     """
#     Returns a PiCameraStream using the video pipeline.
#     resolution: tuple(width, height) - lower for speed, higher for detail.
#     warmup_seconds: time for AE/AGC to settle.
#     """
#     return PiCameraStream(resolution, warmup_seconds)
