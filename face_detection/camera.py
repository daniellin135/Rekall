# import cv2
# import time

# # Get default camera (index = 0)
# def get_camera_stream(index = 0):
#     stream = cv2.VideoCapture(index)
#     stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640) # Set width of video frame
#     stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480) # Set height of video frame
#     time.sleep(1)  # Let camera start
#     for _ in range(10):  # Try for up to 2 seconds
#         if stream.isOpened():
#             return stream
#         time.sleep(0.2)
#     raise RuntimeError("Camera failed to open.")


from picamera2 import Picamera2
import cv2
import time

class PiCameraStream:
    def __init__(self, resolution=(2304, 1536), warmup_seconds=1.0):
        self.picam2 = Picamera2()
        # full-quality still pipeline
        cfg = self.picam2.create_still_configuration(
            main={"size": resolution}
        )
        self.picam2.configure(cfg)
        # 2) Start the camera pipeline
        self.picam2.start()
        # 3) Give it a moment to settle (auto‑exposure, etc.)
        time.sleep(warmup_seconds)

    def read(self):
        """Capture one frame. Returns (True, BGR_frame)."""
        rgb = self.picam2.capture_array()                  # still array
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)         # convert for OpenCV
        return True, bgr

    def release(self):
        """Stop the camera and clean up."""
        self.picam2.stop()
        cv2.destroyAllWindows()

def get_camera_stream(resolution=(2304, 1536), warmup_seconds=1.0):
    """
    Returns a PiCameraStream instance configured for full-quality still captures.
    resolution: tuple(width, height) - use your sensor's native resolution for
                the sharpest images.
    warmup_seconds: float - time to let AE/AGC settle before the first capture.
    """
    return PiCameraStream(resolution=resolution, warmup_seconds=warmup_seconds)
