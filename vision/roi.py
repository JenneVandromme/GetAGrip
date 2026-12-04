"""Image-space Region of Interest (ROI) for object detection (never applied to hand/gesture tracking).

Supports normalized (0..1) or pixel rectangles/polygons and optional exclusion boxes so the
table workspace can be isolated from the robot base/rail, background people, and laptops.
Saved to ``vision/calib/roi.json`` (loaded automatically by real-camera object detection).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_ROI = Path(__file__).resolve().parent / "calib" / "roi.json"


def _to_px_pair(pt: tuple[float, float], w: int, h: int) -> tuple[int, int]:
    x, y = float(pt[0]), float(pt[1])
    px = int(round(x * w)) if abs(x) <= 1.0 else int(round(x))
    py = int(round(y * h)) if abs(y) <= 1.0 else int(round(y))
    return px, py


def _rect_to_px(rect: tuple[float, float, float, float], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = int(shape[0]), int(shape[1])
    x0, y0, x1, y1 = (float(v) for v in rect)
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0:
        px0, py0 = int(np.floor(x0 * w)), int(np.floor(y0 * h))
        px1, py1 = int(np.ceil(x1 * w)), int(np.ceil(y1 * h))
    else:
        px0, py0, px1, py1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    px0 = max(0, min(w - 1, px0))
    py0 = max(0, min(h - 1, py0))
    px1 = max(px0 + 1, min(w, px1))
    py1 = max(py0 + 1, min(h, py1))
    return px0, py0, px1, py1


@dataclass
class ImageROI:
    """Image-space ROI filter (normalized 0..1 coordinates preferred so it scales across resolutions)."""

    rect: tuple[float, float, float, float] | None = None  # (x0, y0, x1, y1)
    polygon: list[tuple[float, float]] | None = None
    exclude_rects: list[tuple[float, float, float, float]] = field(default_factory=list)
    note: str = ""

    def is_empty(self) -> bool:
        return self.rect is None and not self.polygon and not self.exclude_rects

    def bbox_px(self, shape: tuple[int, int]) -> tuple[int, int, int, int]:
        """Tight `(x0, y0, x1, y1)` pixel bounding box covering the active ROI."""
        h, w = int(shape[0]), int(shape[1])
        x0, y0, x1, y1 = (0, 0, w, h)
        if self.rect is not None:
            x0, y0, x1, y1 = _rect_to_px(self.rect, (h, w))
        if self.polygon:
            pts = np.array([_to_px_pair(p, w, h) for p in self.polygon], dtype=np.int32)
            px0 = max(0, int(pts[:, 0].min()))
            py0 = max(0, int(pts[:, 1].min()))
            px1 = min(w, int(pts[:, 0].max()) + 1)
            py1 = min(h, int(pts[:, 1].max()) + 1)
            if self.rect is not None:
                x0, y0 = max(x0, px0), max(y0, py0)
                x1, y1 = min(x1, px1), min(y1, py1)
            else:
                x0, y0, x1, y1 = px0, py0, px1, py1
            x1 = max(x0 + 1, min(w, x1))
            y1 = max(y0 + 1, min(h, y1))
        return x0, y0, x1, y1

    def mask(self, shape: tuple[int, int]) -> np.ndarray:
        """Boolean `(H, W)` mask where True = inside object detection ROI."""
        h, w = int(shape[0]), int(shape[1])
        m = np.ones((h, w), dtype=bool)
        if self.rect is not None:
            x0, y0, x1, y1 = _rect_to_px(self.rect, (h, w))
            rm = np.zeros((h, w), dtype=bool)
            rm[y0:y1, x0:x1] = True
            m &= rm
        if self.polygon:
            pts = np.array([_to_px_pair(p, w, h) for p in self.polygon], dtype=np.int32)
            pm = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(pm, [pts], 255)
            m &= pm > 0
        for er in self.exclude_rects:
            ex0, ey0, ex1, ey1 = _rect_to_px(er, (h, w))
            m[ey0:ey1, ex0:ex1] = False
        return m

    def crop(self, bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        """Crop `bgr` to `bbox_px` -> `(cropped_bgr, (x0, y0))`."""
        x0, y0, x1, y1 = self.bbox_px(bgr.shape[:2])
        return bgr[y0:y1, x0:x1], (x0, y0)

    def filter_segments(
        self,
        segs: list[tuple[str, float, np.ndarray]],
        shape: tuple[int, int],
        min_overlap: float = 0.5,
        min_pixels: int = 20,
    ) -> list[tuple[str, float, np.ndarray]]:
        """Drop detections mostly outside the ROI. Masks are NOT clipped: an object touching an exclusion zone keeps its
        true footprint (clipping shifted its centre/size and, for lace doilies, its colour statistics)."""
        if self.is_empty():
            return segs
        roi_mask = self.mask(shape)
        out: list[tuple[str, float, np.ndarray]] = []
        for lbl, sc, m in segs:
            total = int(m.sum())
            if total < min_pixels:
                continue
            clipped = m & roi_mask
            kept = int(clipped.sum())
            if kept < min_pixels or (kept / total) < min_overlap:
                continue
            out.append((lbl, sc, m))
        return out

    def draw(
        self,
        vis: np.ndarray,
        color: tuple[int, int, int] = (255, 190, 0),
        label: str = "OBJ ROI",
        mirrored: bool = False,
    ) -> np.ndarray:
        """Draw ROI boundary onto `vis` in-place (and return it)."""
        h, w = vis.shape[:2]
        if self.rect is not None:
            x0, y0, x1, y1 = _rect_to_px(self.rect, (h, w))
            if mirrored:
                x0, x1 = w - x1, w - x0
            cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), color, 2, cv2.LINE_AA)
            cv2.putText(vis, label, (x0 + 6, max(20, y0 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(vis, label, (x0 + 6, max(20, y0 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        if self.polygon:
            pts = np.array([_to_px_pair(p, w, h) for p in self.polygon], dtype=np.int32)
            if mirrored:
                pts[:, 0] = (w - 1) - pts[:, 0]
            cv2.polylines(vis, [pts], True, color, 2, cv2.LINE_AA)
        for er in self.exclude_rects:
            ex0, ey0, ex1, ey1 = _rect_to_px(er, (h, w))
            if mirrored:
                ex0, ex1 = w - ex1, w - ex0
            cv2.rectangle(vis, (ex0, ey0), (ex1 - 1, ey1 - 1), (0, 80, 255), 1, cv2.LINE_AA)
        return vis

    def to_dict(self) -> dict[str, Any]:
        return {
            "rect": list(self.rect) if self.rect is not None else None,
            "polygon": [list(p) for p in self.polygon] if self.polygon else None,
            "exclude_rects": [list(r) for r in self.exclude_rects],
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ImageROI":
        rect = tuple(float(v) for v in d["rect"]) if d.get("rect") is not None else None
        poly = [tuple(float(v) for v in p) for p in d["polygon"]] if d.get("polygon") else None
        exc = [tuple(float(v) for v in r) for r in d.get("exclude_rects", [])]
        return cls(rect=rect, polygon=poly, exclude_rects=exc, note=str(d.get("note", "")))

    def save(self, path: str | Path = DEFAULT_ROI) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return p

    @classmethod
    def load(cls, path: str | Path = DEFAULT_ROI) -> "ImageROI":
        return cls.from_dict(json.loads(Path(path).read_text()))


def hand_roi_box(obj_roi: ImageROI | None, shape: tuple[int, int], mirrored: bool = False
                 ) -> tuple[int, int, int, int] | None:
    """Pixel box where hands count: the object ROI's columns, from the top of the image down to the ROI's
    bottom edge (= the object ROI + everything straight above it). Exclusion boxes are ignored for hands.
    ``mirrored``: the image was flipped left/right (selfie view), so flip the box too."""
    if obj_roi is None or obj_roi.is_empty():
        return None
    w = int(shape[1])
    x0, _, x1, y1 = obj_roi.bbox_px(shape)
    if mirrored:
        x0, x1 = w - x1, w - x0
    return x0, 0, x1, y1


def load_optional_roi(path: str | Path = DEFAULT_ROI) -> ImageROI | None:
    p = Path(path)
    return ImageROI.load(p) if p.exists() else None


def parse_roi(spec: Any) -> ImageROI | None:
    """Convert None / False / ImageROI / path / 4-tuple into `ImageROI | None`."""
    if spec is None or spec is False or spec == "" or spec == "none":
        return None
    if isinstance(spec, ImageROI):
        return None if spec.is_empty() else spec
    if isinstance(spec, (str, Path)):
        p = Path(spec)
        if not p.exists():
            raise FileNotFoundError(f"ROI config not found: {p}")
        roi = ImageROI.load(p)
        return None if roi.is_empty() else roi
    if isinstance(spec, (list, tuple)) and len(spec) == 4:
        x0, y0, x1, y1 = (float(v) for v in spec)
        return ImageROI(rect=(x0, y0, x1, y1))
    raise ValueError(f"Unsupported ROI spec: {spec!r}")


def select_roi_interactive(
    bgr: np.ndarray,
    win: str = "Select Object ROI (drag box, ENTER/SPACE = save, c = cancel)",
) -> ImageROI | None:
    """Let the user drag a rectangle with the mouse and return a normalized `ImageROI` (or None if cancelled)."""
    h, w = bgr.shape[:2]
    x, y, rw, rh = cv2.selectROI(win, bgr, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(win)
    if rw < 10 or rh < 10:
        return None
    rect = (
        round(float(x) / w, 4),
        round(float(y) / h, 4),
        round(float(x + rw) / w, 4),
        round(float(y + rh) / h, 4),
    )
    return ImageROI(rect=rect, note="selected interactively")
