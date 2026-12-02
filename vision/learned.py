"""Optional learned detector (Ultralytics YOLO). Install: ``uv sync --extra detector`` (pulls PyTorch).

Note: ultralytics depends on ``opencv-python``, which shares the ``cv2`` folder with our
``opencv-contrib-python``. If ``import cv2`` breaks after adding/removing this extra, run:
    uv sync --reinstall-package opencv-contrib-python
(or ``uv sync --extra detector --reinstall-package opencv-contrib-python``).

Segmentation models (``*-seg.pt``) give real contours (good orientation); detection
models give axis-aligned boxes (orientation unknown -> angle 0).
"""

from __future__ import annotations

import cv2
import numpy as np

from vision.detect import Detection, register_detector


class YoloDetector:
    def __init__(self, weights: str = "yolo11n-seg.pt", conf: float = 0.4, classes: list[str] | None = None):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError("YOLO needs: uv sync --extra detector") from e
        self.model = YOLO(weights)  # downloads the weights on first use (needs internet!)
        self.conf = conf
        self.classes = classes

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        res = self.model.predict(bgr, conf=self.conf, verbose=False)[0]
        names = res.names
        out = []
        for i in range(len(res.boxes)):
            label = names[int(res.boxes.cls[i])]
            if self.classes and label not in self.classes:
                continue
            if res.masks is not None:
                contour = res.masks.xy[i].astype(np.float32).reshape(-1, 1, 2)
            else:
                x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
                contour = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32).reshape(-1, 1, 2)
            (cx, cy), (w, h), ang = cv2.minAreaRect(contour)
            long_, short = (w, h) if w >= h else (h, w)
            angle = np.radians(ang) if w >= h else np.radians(ang + 90)
            out.append(Detection(label, (cx, cy), float(angle), (long_, short), float(cv2.contourArea(contour)),
                                 contour, float(res.boxes.conf[i])))
        return sorted(out, key=lambda d: -d.score)


register_detector("yolo", YoloDetector)
