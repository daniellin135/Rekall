import cv2
import requests
import time
from typing import Optional, Dict, Any

class CloudRecognizer:
    def __init__(self, url: str, timeout_s: float = 2.0, min_interval_s: float = 0.7, jpeg_quality: int = 80):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.min_interval_s = min_interval_s
        self.jpeg_quality = int(jpeg_quality)
        self._last_send_t = 0.0

    def can_send(self) -> bool:
        return (time.time() - self._last_send_t) >= self.min_interval_s

    def recognize(self, face_bgr, session_id: str, device_id: str = "pi4") -> Optional[Dict[str, Any]]:
        if face_bgr is None or face_bgr.size == 0:
            return None

        ok, jpg = cv2.imencode(".jpg", face_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return None

        files = {"image": ("face.jpg", jpg.tobytes(), "image/jpeg")}
        data = {"session_id": session_id, "device_id": device_id}

        self._last_send_t = time.time()
        try:
            r = requests.post(f"{self.url}/recognize", files=files, data=data, timeout=self.timeout_s)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"[cloud] recognize failed: {e}")
            return None
