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


import threading, time, cv2
from picamera2 import Picamera2

class PiCameraStream:
    def __init__(self,
                 resolution=(640, 480),
                 fps=5,
                 warmup_seconds=1.0):
        self.picam2 = Picamera2()
        self.fps = fps   # ← store it!
        # NULL preview config → no windows, but buffers recycled
        cfg = self.picam2.create_preview_configuration(
            main={"size": resolution},
            lores={"size": resolution},
            display="lores",
            buffer_count=2
        )
        self.picam2.configure(cfg)
        try:
            self.picam2.set_controls({"FrameRate": float(fps)})
        except Exception:
            pass
        self.picam2.start()
        time.sleep(warmup_seconds)

        # background grab thread
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        interval = 1.0 / self.fps
        while self.running:
            rgb = self.picam2.capture_array()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            with self.lock:
                self.frame = bgr
            time.sleep(interval)

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return True, self.frame.copy()

    def release(self):
        self.running = False
        self.thread.join()
        self.picam2.stop()

# helper factory to match your existing API
def get_camera_stream(resolution=(640, 480), fps=5, warmup_seconds=1.0):
    return PiCameraStream(resolution, fps, warmup_seconds)
