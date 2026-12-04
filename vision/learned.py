"""Optional learned detector (Ultralytics YOLO). Install: ``uv sync --extra detector`` (pulls PyTorch).

Note: ultralytics depends on ``opencv-python``, which shares the ``cv2`` folder with our
``opencv-contrib-python``. If ``import cv2`` breaks after adding/removing this extra, run:
    uv sync --reinstall-package opencv-contrib-python
(or ``uv sync --extra detector --reinstall-package opencv-contrib-python``).

Segmentation models (``*-seg.pt``) give real contours (good orientation); detection
models give axis-aligned boxes (orientation unknown -> angle 0).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from vision.detect import Detection, register_detector
from vision.segments import refine_segments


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


# ----------------------------------------------------------------------------- YOLOE: open-vocabulary segmentation
MODELS = Path(__file__).resolve().parent / ".cache" / "models"  # gitignored; filled by scripts/fetch_assets.py
# label -> text prompts (synonyms help; NMS is class-agnostic so they don't give duplicates)
PROMPTS = {
    "coffee_cup": ["paper coffee cup", "cup"],
    "paper_plate": ["paper plate", "plate"],
    "paper_napkin": ["paper napkin", "napkin"],
    "onderleggertje": ["lace paper doily", "doily"],
}
# Opt-in 5-class prompt set including the coffee cup lid. Kept separate from PROMPTS so the
# pre-cached 4-class offline prompt embedding hash (`yoloe-26s-seg-pe-*.pt`) is never invalidated.
# Pre-cache online once with `YoloeSegmenter(prompts=PROMPTS_WITH_LID)` before switching offline.
PROMPTS_WITH_LID = {
    **PROMPTS,
    "lid": ["coffee cup lid", "plastic cup lid", "lid"],
}


class YoloeSegmenter:
    """Ultralytics YOLOE with text prompts -> per object (label, score, full-resolution bool mask).

    imgsz 640: clean masks (1280 clips masks to boxes on our photo) but lace doilies come out as "plate";
    vision.segments.refine_segments fixes such labels by colour.
    Weights and prompt embeddings are cached in vision/.cache/models: after one online run
    (``scripts/fetch_assets.py --yoloe``) it works offline. Changing PROMPTS needs internet once
    (downloads the 254 MB text encoder into a temp dir, then only the small embedding file is kept).
    """

    def __init__(self, weights: str = "yoloe-26s-seg.pt", prompts: dict[str, list[str]] | None = None,
                 conf: float = 0.35, imgsz: int = 640, device: str | None = None, roi=None):
        try:
            import torch
            from ultralytics import YOLOE
        except ImportError as e:
            raise ImportError("YOLOE needs: uv sync --extra detector") from e
        from vision.roi import parse_roi

        self.prompts = prompts or PROMPTS
        self.names = [p for ps in self.prompts.values() for p in ps]
        self.label_of = [lbl for lbl, ps in self.prompts.items() for _ in ps]
        MODELS.mkdir(parents=True, exist_ok=True)
        w = Path(weights) if Path(weights).exists() else MODELS / weights
        self.model = YOLOE(str(w))
        key = hashlib.md5("|".join(self.names).encode()).hexdigest()[:8]
        pe_file = MODELS / f"{w.stem}-pe-{key}.pt"
        if pe_file.exists():
            pe = torch.load(pe_file)
        else:
            import os
            import tempfile

            cwd = os.getcwd()
            with tempfile.TemporaryDirectory() as tmp:  # ultralytics drops the 254 MB text encoder in the cwd
                os.chdir(tmp)
                try:
                    pe = self.model.get_text_pe(self.names)
                finally:
                    os.chdir(cwd)
            torch.save(pe, pe_file)
        self.model.set_classes(self.names, pe)
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.roi = parse_roi(roi)

    def segment(self, bgr: np.ndarray, roi=None) -> list[tuple[str, float, np.ndarray]]:
        from vision.roi import parse_roi

        active_roi = self.roi if roi is None else parse_roi(roi)
        if active_roi is not None:
            infer_img, (ox, oy) = active_roi.crop(bgr)
        else:
            infer_img, ox, oy = bgr, 0, 0
        ch, cw = infer_img.shape[:2]
        r = self.model.predict(infer_img, conf=self.conf, imgsz=self.imgsz, agnostic_nms=True, retina_masks=True,
                               device=self.device, verbose=False)[0]
        if r.masks is None:
            return []
        out = []
        full_shape = bgr.shape[:2]
        for m, cls, sc in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            if m.shape != (ch, cw):
                m = cv2.resize(m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
            if active_roi is not None:
                full_m = np.zeros(full_shape, dtype=bool)
                full_m[oy:oy + ch, ox:ox + cw] = m
                m = full_m
            out.append((self.label_of[int(cls)], float(sc), m))
        if active_roi is not None:
            out = active_roi.filter_segments(out, full_shape)
        return refine_segments(bgr, out)


class SimSegmenter:
    """Segmenter for the simulated camera (``FairinoSimCamera``): the rendered scene's ground-truth shapes as
    ``(label, score, mask)``, run through the same refine_segments (spikes + colour rule) and ROI as YOLOE.
    Call ``segment`` on the image the camera just returned from ``read()``."""

    def __init__(self, cam, roi=None):
        from vision.roi import parse_roi

        self.cam, self.roi = cam, parse_roi(roi)

    def segment(self, bgr: np.ndarray, roi=None) -> list[tuple[str, float, np.ndarray]]:
        from vision.roi import parse_roi

        active_roi = self.roi if roi is None else parse_roi(roi)
        dets = list(getattr(self.cam, "last_detections", []))
        masks = []
        for d in dets:
            m = np.zeros(bgr.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.asarray(d.contour, np.int32).reshape(-1, 1, 2)], 1)
            masks.append(m > 0)
        out, above = [], np.zeros(bgr.shape[:2], bool)
        for d, m in reversed(list(zip(dets, masks))):  # dets are painted lowest-first: upper objects hide lower ones
            out.append((d.label, float(d.score), m & ~above))
            above |= m
        out.reverse()
        if active_roi is not None:
            out = active_roi.filter_segments(out, bgr.shape[:2])
        return refine_segments(bgr, out)


def make_segmenter(cam, **kw):
    """The right segmenter for a camera: ground truth for the simulated one, YOLOE for real cameras."""
    if getattr(cam, "is_fairino_sim", False):
        return SimSegmenter(cam, roi=kw.get("roi"))
    return YoloeSegmenter(**kw)
