"""3D localisation of the challenge objects (paper plate, napkin, coffee cup, onderleggertje) with an RGB-D camera.

All objects are white/paper, so the colour detector in detect.py won't find them. Instead:

  depth + K + T_base_cam (calibrate_camera.py with zed:<host>)  -> robot-frame 3D point per pixel
  foreground = (height above table > min_height) | (colour differs from the EMPTY-TABLE background)
  blobs -> footprint (xy hull), centre, yaw, length/width, height -> label = nearest object prototype

Flat objects (napkin, onderleggertje) are only a few mm thick: below ZED depth noise, so they are found by
the colour difference against the background. Capture the background whenever the light or table changes.

    loc = Locator(TableCalibration.load(), Background.load())
    dets = loc.locate(bgr, depth_m, K)   # list[Detection] with xy, height, length, width, closing_yaw, polygon

Prototypes (vision/calib/objects.json) override the guessed defaults below; record them on site with
``scripts/locate_objects.py --enroll <label>`` with that one object alone on the table.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.detect import Detection

CALIB_DIR = Path(__file__).resolve().parent / "calib"
DEFAULT_BACKGROUND = CALIB_DIR / "background.npz"
DEFAULT_PROTOTYPES = CALIB_DIR / "objects.json"

# Measured real object dimensions (tasks/hard_code_per_object.py, ADR 2026-12-03-1511):
# cup top Ø 7.0 cm (area 0.0038 m²), kraft plate Ø 18.1 cm (0.0257 m²), napkin 19.7x10.3 cm (0.0203 m²),
# white doily Ø 18.8 cm (0.0278 m²). Enrol (`--enroll`) to override.
PROTOTYPES = {
    "coffee_cup": {"area": 0.0038, "aspect": 1.05, "circ": 0.88, "height": 0.11, "chroma": 4.0},
    "paper_plate": {"area": 0.0257, "aspect": 1.0, "circ": 0.90, "height": 0.02, "chroma": 25.0},
    "paper_napkin": {"area": 0.0203, "aspect": 1.91, "circ": 0.71, "height": 0.004, "chroma": 12.0},
    "onderleggertje": {"area": 0.0278, "aspect": 1.0, "circ": 0.90, "height": 0.002, "chroma": 2.0},
    "lid": {"area": 0.0044, "aspect": 1.02, "circ": 0.90, "height": 0.012, "chroma": 4.0},
}
# Physically plausible top height above the table [m] per label. A YOLOE label outside its range is replaced by the
# nearest prototype among the labels that fit (YOLOE calls lace doilies "plate" at 640 px; depth settles it).
HEIGHT_RANGE = {
    "coffee_cup": (0.05, 0.25),
    "paper_plate": (0.012, 0.06),
    "paper_napkin": (0.0, 0.03),
    "onderleggertje": (0.0, 0.012),
    "lid": (0.006, 0.030),
}
# Distance scales per feature (log area, aspect, circularity, height, chroma).
FEATURE_SCALE = np.array([0.35, 0.25, 0.06, 0.012, 6.0])


def features(d: Detection) -> np.ndarray:
    return np.array([np.log(d.area_m2), d.length / max(d.width, 1e-6), d.circularity, d.height, d.chroma])


def _vec(p: dict) -> np.ndarray:
    return np.array([np.log(p["area"]), p["aspect"], p["circ"], p["height"], p.get("chroma", 0.0)])


def load_prototypes(path: str | Path = DEFAULT_PROTOTYPES) -> dict:
    protos = dict(PROTOTYPES)
    if Path(path).exists():
        protos.update(json.loads(Path(path).read_text()))
    return protos


def enroll(label: str, dets_per_frame: list[list[Detection]], path: str | Path = DEFAULT_PROTOTYPES) -> dict:
    """Average the largest blob over several frames into the prototype for ``label``."""
    ds = [max(ds, key=lambda d: d.area_m2) for ds in dets_per_frame if ds]
    if not ds:
        raise RuntimeError("Nothing detected to enrol")
    p = {"area": float(np.median([d.area_m2 for d in ds])),
         "aspect": float(np.median([d.length / d.width for d in ds])),
         "circ": float(np.median([d.circularity for d in ds])),
         "height": float(np.median([d.height for d in ds])),
         "chroma": float(np.median([d.chroma for d in ds]))}
    saved = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    saved[label] = p
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(saved, indent=2))
    return p


@dataclass
class Background:
    lab: np.ndarray  # HxWx3 float32, median CIE-Lab of the empty table

    @classmethod
    def capture(cls, frames: list[np.ndarray]) -> "Background":
        labs = [cv2.cvtColor(cv2.GaussianBlur(f, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32) for f in frames]
        return cls(np.median(np.stack(labs), axis=0).astype(np.float32))

    def save(self, path: str | Path = DEFAULT_BACKGROUND) -> Path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, lab=self.lab)
        return Path(path)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_BACKGROUND) -> "Background":
        return cls(np.load(path)["lab"])


class Locator:
    def __init__(self, calib, background: Background | None = None, prototypes: dict | None = None,
                 workspace=((-0.8, 1.0), (-1.0, 0.8)), min_height: float = 0.008, max_height: float = 0.30,
                 color_thresh: float = 18.0, min_area_m2: float = 0.0015, segmenter=None):
        if calib.T_base_cam is None:
            raise ValueError("Calibration has no camera pose: run scripts/calibrate_camera.py --camera zed:<host> ...")
        self.T = np.asarray(calib.T_base_cam, float)
        self.table_z = calib.table_z
        self.bg = background
        self.protos = prototypes if prototypes is not None else load_prototypes()
        self.workspace, self.min_height, self.max_height = workspace, min_height, max_height
        self.color_thresh, self.min_area_m2 = color_thresh, min_area_m2
        self.segmenter = segmenter  # e.g. vision.learned.YoloeSegmenter: labels + instance masks (splits touching objects)

    def geometry(self, depth: np.ndarray, K) -> tuple[np.ndarray, np.ndarray]:
        """Per pixel: robot-frame xyz from depth (NaN if invalid), and xy where the ray hits the table plane."""
        h, w = depth.shape
        K = np.asarray(K, float)
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
        R, t = self.T[:3, :3], self.T[:3, 3]
        rays_b = rays @ R.T
        P = rays_b * depth[..., None] + t  # ZED depth = Z along the optical axis
        s = (self.table_z - t[2]) / rays_b[..., 2]
        plane_xy = (rays_b * s[..., None] + t)[..., :2]
        return P, plane_xy

    def foreground(self, lab, P, plane_xy) -> tuple[np.ndarray, np.ndarray]:
        hgt = P[..., 2] - self.table_z
        with np.errstate(invalid="ignore"):
            raised = (hgt > self.min_height) & (hgt < self.max_height)
        fg = raised.copy()
        if self.bg is not None:
            fg |= np.linalg.norm(lab - self.bg.lab, axis=-1) > self.color_thresh
        (x0, x1), (y0, y1) = self.workspace
        x, y = plane_xy[..., 0], plane_xy[..., 1]
        fg &= (x > x0) & (x < x1) & (y > y0) & (y < y1)
        fg &= ~(hgt >= self.max_height)  # the arm, people's hands, ...
        m = fg.astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        return m, hgt

    def blobs(self, bgr, lab, P, plane_xy, hgt) -> list[tuple[str | None, float, np.ndarray]]:
        """(label or None, score, bool mask) per object: from the segmentation model, else from the background diff."""
        (x0, x1), (y0, y1) = self.workspace
        x, y = plane_xy[..., 0], plane_xy[..., 1]
        in_ws = (x > x0) & (x < x1) & (y > y0) & (y < y1)
        if self.segmenter is not None:
            return [(lbl, sc, m & in_ws) for lbl, sc, m in self.segmenter.segment(bgr)]
        mask, _ = self.foreground(lab, P, plane_xy)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            if cv2.contourArea(c) >= 50:
                m = np.zeros(mask.shape, np.uint8)
                cv2.drawContours(m, [c], -1, 255, -1)
                out.append((None, 1.0, m > 0))
        return out

    def locate(self, bgr: np.ndarray, depth: np.ndarray, K) -> list[Detection]:
        P, plane_xy = self.geometry(depth, K)
        hgt = P[..., 2] - self.table_z
        lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        out = []
        for label, score, m in self.blobs(bgr, lab, P, plane_xy, hgt):
            d = self.measure(m, label, score, lab, P, plane_xy, hgt)
            if d is not None:
                out.append(d)
        return sorted(out, key=lambda d: -d.area_m2)

    def locate_multiframe(
        self,
        frames: list[tuple[np.ndarray, np.ndarray]],
        K,
        *,
        min_hits: int = 2,
        match_radius_m: float = 0.06,
    ) -> list[Detection]:
        """Run `locate()` across multiple `(bgr, depth)` frames and return temporally filtered detections."""
        from vision.tracker import TemporalObjectTracker

        if not frames:
            return []
        if len(frames) == 1:
            return self.locate(frames[0][0], frames[0][1], K)
        tracker = TemporalObjectTracker(
            match_radius_m=match_radius_m,
            min_hits=min(min_hits, len(frames)),
            max_misses=len(frames),
            window=len(frames),
        )
        for idx, (bgr, depth) in enumerate(frames):
            tracker.update(self.locate(bgr, depth, K), ts=float(idx))
        return tracker.confirmed_detections()

    def measure(self, m, label, score, lab, P, plane_xy, hgt) -> Detection | None:
        """Robot-frame footprint, centre, axes, height of one object mask."""
        m8 = m.astype(np.uint8) * 255
        contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        blob = cv2.erode(m8, np.ones((3, 3), np.uint8)) > 0  # drop flying pixels on the edge
        if blob.sum() < 30:
            return None
        h = hgt[blob]
        with np.errstate(invalid="ignore"):
            valid = np.isfinite(h) & (h > -0.02) & (h < self.max_height)
        h_top = float(np.clip(np.percentile(h[valid], 95), 0, None)) if valid.sum() > 20 else 0.0
        # xy per pixel: measured 3D point where depth is good, else the table-plane hit (flat objects)
        xy = plane_xy[blob].copy()
        raised = valid & (h > self.min_height)
        xy[raised] = P[blob][raised, :2]
        if h_top > self.min_height:  # drop table-plane points that are really the object's side seen at an angle
            keep = raised | ~np.isfinite(h)
            xy = xy[keep] if keep.sum() > 20 else xy
        hull = cv2.convexHull(xy.astype(np.float32))
        area = float(cv2.contourArea(hull))
        if area < self.min_area_m2:
            return None
        per = cv2.arcLength(hull, True)
        # centre: for tall objects use the top (cup rim), not the side wall
        top = xy if h_top < 0.03 else P[blob][valid & (h > 0.5 * h_top), :2]
        (cx, cy), _, _ = cv2.minAreaRect((top if len(top) > 20 else xy).astype(np.float32))
        _, (fw, fh), fang = cv2.minAreaRect(hull)
        long_, short = (fw, fh) if fw >= fh else (fh, fw)
        long_axis = np.radians(fang) if fw >= fh else np.radians(fang + 90)
        (pu, pv), (pw, ph), pang = cv2.minAreaRect(c)
        d = Detection(label or "object", (pu, pv), float(np.radians(pang)), (max(pw, ph), min(pw, ph)),
                      float(cv2.contourArea(c)), c, score)
        d.xy, d.length, d.width = (float(cx), float(cy)), float(long_), float(short)
        d.closing_yaw = float(long_axis + np.pi / 2)
        d.height, d.polygon = h_top, hull.reshape(-1, 2)
        d.chroma = float(np.median(np.linalg.norm(lab[blob][:, 1:] - 128, axis=1)))
        d.area_m2, d.circularity = area, float(4 * np.pi * area / per**2) if per > 0 else 0.0
        d.model_label, d.depth_coverage = label, float(valid.mean())
        lo, hi = HEIGHT_RANGE.get(label, (-1, 1)) if label else (-1, 1)
        depth_ok = d.depth_coverage > 0.5  # don't overrule the model on depth holes
        if label is None or (depth_ok and not lo <= h_top <= hi):
            ok = [k for k in self.protos if not (k in HEIGHT_RANGE and not HEIGHT_RANGE[k][0] <= h_top <= HEIGHT_RANGE[k][1])]
            self.classify(d, ok or None)
            if label is not None:
                d.score = score  # keep the model's detection score; SeenObject.relabelled flags the change
        return d

    def classify(self, d: Detection, labels: list[str] | None = None) -> None:
        f = features(d)
        dist = {k: float(np.linalg.norm((f - _vec(p)) / FEATURE_SCALE)) for k, p in self.protos.items()
                if labels is None or k in labels}
        d.label = min(dist, key=dist.get)
        d.score = float(np.exp(-0.5 * dist[d.label] ** 2))  # 1 = identical to the prototype


def draw(bgr: np.ndarray, dets: list[Detection]) -> np.ndarray:
    out = bgr.copy()
    for i, d in enumerate(dets):
        cv2.drawContours(out, [d.contour], -1, (0, 255, 255), 2)
        txt = f"{i}:{d.label} {d.score:.2f} ({d.xy[0]:.3f},{d.xy[1]:.3f}) h={d.height * 1000:.0f}mm"
        p = (int(d.center_px[0]) - 60, int(d.center_px[1]))
        cv2.putText(out, txt, p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, txt, p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out
