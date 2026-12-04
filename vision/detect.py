"""Object detection on the table: colour/contour segmentation, plus a slot for learned detectors.

Every detector returns ``list[Detection]`` (pixel space). ``to_table()`` converts
a detection into metric table coordinates with a ``TableCalibration``.

Add a learned detector:  see vision/learned.py, then
    register_detector("yolo", YoloDetector)
    det = make_detector("yolo", weights="best.pt")
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# OpenCV HSV: H 0..179, S/V 0..255. Tune with scripts/vision_demo.py --tune
COLOR_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 100, 60), (8, 255, 255)), ((170, 100, 60), (179, 255, 255))],
    "orange": [((9, 120, 80), (19, 255, 255))],
    "yellow": [((20, 100, 80), (34, 255, 255))],
    "green": [((35, 80, 50), (85, 255, 255))],
    "blue": [((95, 100, 50), (130, 255, 255))],
    "purple": [((131, 60, 50), (169, 255, 255))],
    # "any": everything clearly coloured against a grey/white/wood-ish table
    "any": [((0, 90, 50), (179, 255, 255))],
}


@dataclass
class Detection:
    label: str
    center_px: tuple[float, float]
    angle_px: float  # rad, long axis in the image
    size_px: tuple[float, float]  # (long, short)
    area_px: float
    contour: np.ndarray = field(repr=False)
    score: float = 1.0
    # filled by to_table():
    xy: tuple[float, float] | None = None
    length: float | None = None  # long side [m]
    width: float | None = None  # short side [m]
    closing_yaw: float | None = None  # rad, direction ACROSS the short side (finger closing direction)
    # filled by vision/locate.py (RGB-D); the arm-facing type is vision.api.SeenObject
    height: float | None = None  # object top above the table [m]
    polygon: np.ndarray | None = field(default=None, repr=False)  # footprint hull, Nx2 robot-frame xy [m]
    area_m2: float | None = None
    circularity: float | None = None  # 4*pi*A/P^2 of the footprint hull (1 = circle)
    chroma: float | None = None  # median Lab colourfulness
    b_star: float | None = None  # median signed Lab b* (>0 warm kraft, <=0 cool/neutral white)
    lace: float | None = None  # eyelet-ring score (vision.segments.lace_score): >= 1 -> onderleggertje; flat-round only
    model_label: str | None = None  # label from the segmentation model before the depth check
    depth_coverage: float | None = None  # fraction of the mask with valid depth


class ColorDetector:
    def __init__(self, color: str = "any", ranges=None, min_area_px: int = 150, max_area_frac: float = 0.25,
                 exclude_mask: np.ndarray | None = None):
        self.label = color
        self.ranges = ranges or COLOR_RANGES[color]
        self.min_area_px = min_area_px
        self.max_area_frac = max_area_frac
        self.exclude_mask = exclude_mask

    def mask(self, bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.ranges:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        if self.exclude_mask is not None:
            m[self.exclude_mask > 0] = 0
        return m

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        m = self.mask(bgr)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_area = self.max_area_frac * m.shape[0] * m.shape[1]
        out = []
        for c in contours:
            a = cv2.contourArea(c)
            if a < self.min_area_px or a > max_area:
                continue
            (cx, cy), (w, h), ang = cv2.minAreaRect(c)
            long_, short = (w, h) if w >= h else (h, w)
            angle = np.radians(ang) if w >= h else np.radians(ang + 90)
            out.append(Detection(self.label, (cx, cy), float(angle), (long_, short), float(a), c))
        return sorted(out, key=lambda d: -d.area_px)


def to_table(det: Detection, calib, height: float = 0.0) -> Detection:
    """Fill det.xy / length / width / closing_yaw in the table (robot base) frame.

    The contour is mapped through the homography first, then fitted with a
    rectangle: correct under perspective, unlike fitting in pixels.
    ``height`` = object height (used for parallax correction if the calibration knows the camera pose).
    """
    pts = calib.pixel_to_table(det.contour.reshape(-1, 2).astype(np.float64))
    pts = calib.correct_parallax(pts, height)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
    long_, short = (w, h) if w >= h else (h, w)
    long_axis = np.radians(ang) if w >= h else np.radians(ang + 90)
    det.xy = (float(cx), float(cy))
    det.length, det.width = float(long_), float(short)
    det.closing_yaw = float(long_axis + np.pi / 2)  # close across the short side
    return det


# --------------------------------------------------------------------------- plug-in slot
DETECTORS: dict[str, type] = {"color": ColorDetector}


def register_detector(name: str, cls: type) -> None:
    DETECTORS[name] = cls


def make_detector(name: str = "color", **kw):
    if name == "yolo" and "yolo" not in DETECTORS:
        from vision.learned import YoloDetector  # noqa: F401  (registers itself)
    return DETECTORS[name](**kw)


def draw_detections(bgr: np.ndarray, dets: list[Detection]) -> np.ndarray:
    out = bgr.copy()
    for i, d in enumerate(dets):
        box = cv2.boxPoints(((d.center_px[0], d.center_px[1]), (d.size_px[0], d.size_px[1]), np.degrees(d.angle_px)))
        cv2.polylines(out, [box.astype(np.int32)], True, (0, 255, 255), 2)
        txt = f"{i}:{d.label}"
        if d.xy is not None:
            txt += f" ({d.xy[0]:.3f},{d.xy[1]:.3f}) w={d.width * 1000:.0f}mm"
        cv2.putText(out, txt, (int(d.center_px[0]) + 8, int(d.center_px[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        cv2.putText(out, txt, (int(d.center_px[0]) + 8, int(d.center_px[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out
