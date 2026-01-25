# face_detection/detection.py
import cv2
import os

class FaceDetector:
    def __init__(self, min_conf=0.6):
        self.min_conf = float(min_conf)

        base = os.path.join(os.path.dirname(__file__), "models")
        proto = os.path.join(base, "deploy.prototxt")
        model = os.path.join(base, "res10_300x300_ssd_iter_140000_fp16.caffemodel")

        self.net = cv2.dnn.readNetFromCaffe(proto, model)

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame_bgr, scalefactor=1.0, size=(300, 300),
            mean=(104.0, 177.0, 123.0), swapRB=False, crop=False
        )
        self.net.setInput(blob)
        dets = self.net.forward()

        rects = []   # [x, y, width, height] for NMSBoxes
        confs = []
        for i in range(dets.shape[2]):
            conf = float(dets[0, 0, i, 2])
            if conf < self.min_conf:
                continue

            x1 = int(dets[0, 0, i, 3] * w)
            y1 = int(dets[0, 0, i, 4] * h)
            x2 = int(dets[0, 0, i, 5] * w)
            y2 = int(dets[0, 0, i, 6] * h)

            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w - 1, x2))
            y2 = max(0, min(h - 1, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            rects.append([x1, y1, x2 - x1, y2 - y1])
            confs.append(conf)

        if not rects:
            return []

        # NMS parameters:
        # - score_threshold: already filtered by min_conf; still required by API
        # - nms_threshold: overlap threshold (IoU-ish). 0.3–0.5 are common
        idxs = cv2.dnn.NMSBoxes(
            bboxes=rects,
            scores=confs,
            score_threshold=self.min_conf,
            nms_threshold=0.4,
        )

        boxes = []
        if len(idxs) > 0:
            for j in idxs.flatten():
                x, y, bw, bh = rects[j]
                boxes.append([x, y, x + bw, y + bh])

        return boxes
