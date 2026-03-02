import cv2
import requests
import time
from typing import Optional, Dict, Any, Tuple

class CloudRecognizer:
    def __init__(self, url: str, timeout_s: float = 2.0, min_interval_s: float = 0.30, jpeg_quality: int = 65, face_size: Tuple[int, int] = (112, 112), bearer_token: Optional[str] = None,):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.min_interval_s = float(min_interval_s)
        self.jpeg_quality = int(jpeg_quality)
        self.face_size = tuple(face_size)
        self._last_send_t = 0.0

        # Keep-alive makes repeated POSTs noticeably faster
        self.session = requests.Session()

        # Attach auth header to every request automatically
        if bearer_token:
            self.session.headers.update({"Authorization": f"Bearer {bearer_token}"})

    def can_send(self) -> bool:
        return (time.time() - self._last_send_t) >= self.min_interval_s

    def _prep_face(self, face_bgr):
        if face_bgr is None or face_bgr.size == 0:
            return None
        # Resize to reduce upload + server preprocessing
        w, h = self.face_size
        return cv2.resize(face_bgr, (w, h), interpolation=cv2.INTER_AREA)

    def recognize(self, face_bgr, session_id: str, device_id: str = "pi4") -> Optional[Dict[str, Any]]:
        face_small = self._prep_face(face_bgr)
        if face_small is None:
            return None

        ok, jpg = cv2.imencode(".jpg", face_small, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return None

        files = {"image": ("face.jpg", jpg.tobytes(), "image/jpeg")}
        data = {"session_id": session_id, "device_id": device_id}

        try:
            r = self.session.post(f"{self.url}/recognize", files=files, data=data, timeout=self.timeout_s)
            r.raise_for_status()
            self._last_send_t = time.time()  # only throttle after the request finishes successfully
            return r.json()
        except Exception as e:
            print(f"Recognize failed, please try again")
            return None