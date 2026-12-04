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
from vision.segments import FLAT_ROUND, classify_flat_round, mask_b_star, mask_chroma

CALIB_DIR = Path(__file__).resolve().parent / "calib"
DEFAULT_BACKGROUND = CALIB_DIR / "background.npz"
DEFAULT_PROTOTYPES = CALIB_DIR / "objects.json"

# Measured real object dimensions (tasks/hard_code_per_object.py, ADR 2026-12-03-1511):
# cup top Ø 7.0 cm (area 0.0038 m²), kraft plate Ø 18.1 cm (0.0257 m²), napkin 19.7x10.3 cm (0.0203 m²),
# white doily Ø 18.8 cm (0.0278 m²). Enrol (`--enroll`) to override.
PROTOTYPES = {
    "coffee_cup": {"area": 0.0038, "aspect": 1.05, "circ": 0.88, "height": 0.094, "chroma": 4.0},
    "paper_plate": {"area": 0.0257, "aspect": 1.0, "circ": 0.90, "height": 0.02, "chroma": 25.0},
    "paper_napkin": {"area": 0.0203, "aspect": 1.91, "circ": 0.71, "height": 0.004, "chroma": 12.0},
    "onderleggertje": {"area": 0.0278, "aspect": 1.0, "circ": 0.90, "height": 0.002, "chroma": 2.0},
    "lid": {"area": 0.0044, "aspect": 1.02, "circ": 0.90, "height": 0.012, "chroma": 4.0},
}
# Physically plausible top height above the table [m] per label. A YOLOE label outside its range is replaced by the
# nearest prototype among the labels that fit (YOLOE calls lace doilies "plate" at 640 px; depth settles it).
HEIGHT_RANGE = {
    "coffee_cup": (0.045, 0.18),
    "paper_plate": (0.0, 0.06),  # plate vs doily is decided by the doily's lace (vision.segments.lace_score), not height/colour
    "paper_napkin": (0.0, 0.03),
    "onderleggertje": (0.0, 0.06),
    "lid": (0.006, 0.030),
}
# Physically plausible table-plane footprint bounds per label: (min_area_m2, max_area_m2, min_short_m, max_long_m).
SIZE_RANGE = {
    "coffee_cup": (0.0015, 0.018, 0.035, 0.17),
    "paper_plate": (0.010, 0.075, 0.10, 0.32),
    "paper_napkin": (0.008, 0.095, 0.07, 0.42),
    "onderleggertje": (0.010, 0.085, 0.10, 0.34),
    "lid": (0.0018, 0.012, 0.04, 0.14),
}
# Apparent image-plane metric bounds used by depth-only filters (no table calibration needed):
# (min_area_m2, max_area_m2, min_max_dim_m, max_max_dim_m)
APPARENT_SIZE_RANGE = {
    "coffee_cup": (0.0020, 0.018, 0.055, 0.18),
    "paper_plate": (0.0050, 0.085, 0.09, 0.35),
    "paper_napkin": (0.0040, 0.095, 0.07, 0.42),
    "onderleggertje": (0.0050, 0.085, 0.09, 0.35),
    "lid": (0.0010, 0.012, 0.035, 0.14),
}
# Distance scales per feature (log area, aspect, circularity, height, chroma).
FEATURE_SCALE = np.array([0.35, 0.25, 0.06, 0.012, 6.0])


def fits_object_bounds(label: str, area_m2: float, length: float, width: float, height: float,
                       *, depth_ok: bool = True, allow_stacked_lid: bool = False) -> bool:
    """Return True if a measured blob is physically plausible for ``label``."""
    if depth_ok and label in HEIGHT_RANGE:
        lo, hi = HEIGHT_RANGE[label]
        if allow_stacked_lid and label == "lid":
            hi = 0.16  # lid sitting on top of a coffee cup (~0.10-0.13 m above table)
        if not (lo <= height <= hi):
            return False
    if label in SIZE_RANGE:
        min_a, max_a, min_w, max_l = SIZE_RANGE[label]
        if not (min_a <= area_m2 <= max_a and width >= min_w and length <= max_l):
            return False
    return True


def filter_segments_by_depth(
    segs: list[tuple[str, float, np.ndarray]],
    depth: np.ndarray | None,
    K,
    *,
    min_depth_m: float = 0.22,
    max_depth_m: float = 2.0,
) -> list[tuple[str, float, np.ndarray]]:
    """Filter raw segmentation masks by apparent metric size using depth + K (no table calibration required)."""
    if depth is None or K is None:
        return segs
    K_arr = np.asarray(K, float)
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    if fx <= 1.0 or fy <= 1.0:
        return segs
    out: list[tuple[str, float, np.ndarray]] = []
    for lbl, sc, mask in segs:
        ys, xs = np.where(mask)
        if xs.size < 20:
            continue
        vals = depth[mask]
        vals = vals[np.isfinite(vals) & (vals > 0.05) & (vals < 5.0)]
        if vals.size < 10:
            continue
        med_d = float(np.median(vals))
        if not (min_depth_m <= med_d <= max_depth_m):
            continue
        area_m2 = float(mask.sum()) * (med_d / fx) * (med_d / fy)
        w_m = float(xs.max() - xs.min() + 1) * med_d / fx
        h_m = float(ys.max() - ys.min() + 1) * med_d / fy
        max_dim = max(w_m, h_m)
        bounds = APPARENT_SIZE_RANGE.get(lbl)
        if bounds is not None:
            min_a, max_a, min_d, max_d = bounds
            if not (min_a <= area_m2 <= max_a and min_d <= max_dim <= max_d):
                continue
        out.append((lbl, sc, mask))
    return out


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
                 workspace=((-0.8, 1.0), (-1.0, 0.8)), min_height: float = 0.008, max_height: float = 0.20,
                 color_thresh: float = 18.0, min_area_m2: float = 0.0015, segmenter=None,
                 min_base_radius: float = 0.15, min_depth_coverage: float = 0.15, roi=None):
        if calib.T_base_cam is None:
            raise ValueError("Calibration has no camera pose: run scripts/calibrate_camera.py --camera zed:<host> ...")
        from vision.roi import parse_roi

        self.T = np.asarray(calib.T_base_cam, float)
        self.table_z = calib.table_z
        self.depth_scale = float(getattr(calib, "depth_scale", 1.0))
        self.depth_offset = float(getattr(calib, "depth_offset", 0.0))
        self.bg = background
        self.protos = prototypes if prototypes is not None else load_prototypes()
        self.workspace, self.min_height, self.max_height = workspace, min_height, max_height
        self.color_thresh, self.min_area_m2 = color_thresh, min_area_m2
        self.segmenter = segmenter  # e.g. vision.learned.YoloeSegmenter: labels + instance masks (splits touching objects)
        self.min_base_radius = float(min_base_radius)
        self.min_depth_coverage = float(min_depth_coverage)
        self.roi = parse_roi(roi)

    def _in_workspace(self, P, plane_xy) -> np.ndarray:
        (x0, x1), (y0, y1) = self.workspace
        px = np.where(np.isfinite(P[..., 0]), P[..., 0], plane_xy[..., 0])
        py = np.where(np.isfinite(P[..., 1]), P[..., 1], plane_xy[..., 1])
        in_ws = (px > x0) & (px < x1) & (py > y0) & (py < y1)
        if self.min_base_radius > 0:
            in_ws &= (px * px + py * py) >= (self.min_base_radius ** 2)
        return in_ws

    def geometry(self, depth: np.ndarray, K) -> tuple[np.ndarray, np.ndarray]:
        """Per pixel: robot-frame xyz from depth (NaN if invalid), and xy where the ray hits the table plane."""
        h, w = depth.shape
        depth = depth * self.depth_scale + self.depth_offset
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
        fg &= self._in_workspace(P, plane_xy)
        fg &= ~(hgt >= self.max_height)  # the arm, people's hands, ...
        if self.roi is not None:
            fg &= self.roi.mask(lab.shape[:2])
        m = fg.astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        return m, hgt

    def blobs(self, bgr, lab, P, plane_xy, hgt) -> list[tuple[str | None, float, np.ndarray]]:
        """(label or None, score, bool mask) per object: from the segmentation model, else from the background diff."""
        in_ws = self._in_workspace(P, plane_xy)
        if self.segmenter is not None:
            import inspect

            if self.roi is not None and "roi" in inspect.signature(self.segmenter.segment).parameters:
                segs = self.segmenter.segment(bgr, roi=self.roi)
            else:
                segs = self.segmenter.segment(bgr)
                if self.roi is not None:
                    segs = self.roi.filter_segments(segs, bgr.shape[:2])
            return [(lbl, sc, m & in_ws) for lbl, sc, m in segs]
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
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)  # unblurred: the lace is a fine pattern
        out = []
        for label, score, m in self.blobs(bgr, lab, P, plane_xy, hgt):
            d = self.measure(m, label, score, lab, P, plane_xy, hgt, gray=gray)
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

    def measure(self, m, label, score, lab, P, plane_xy, hgt, gray=None) -> Detection | None:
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
            finite = np.isfinite(h)
            if finite.sum() > 20:
                if float((h[finite] >= self.max_height).mean()) > 0.25:
                    return None  # tall object (robot arm, person, monitor)
                if float((h[finite] <= -0.04).mean()) > 0.40:
                    return None  # below the table surface
            valid = finite & (h > -0.02) & (h < self.max_height)
        depth_cov = float(valid.mean())
        if self.min_depth_coverage > 0 and np.isfinite(hgt).any() and depth_cov < self.min_depth_coverage:
            return None  # reject depth-blind close-range/specular clutter
        h_top = float(np.clip(np.percentile(h[valid], 95), 0, None)) if valid.sum() > 20 else 0.0
        # xy per pixel: separate tall vs flat handling so neither contaminates the other.
        if h_top >= 0.03:
            # Tall object (cup): build the footprint from the upper half (h > 0.5*h_top, matching centre) with a
            # radial MAD outlier trim so a few flying background-bleed depth pixels at h = 10-20 mm never stretch
            # the convex hull to 100-134 mm.
            top_mask = valid & (h > max(self.min_height, 0.5 * h_top))
            raised = valid & (h > self.min_height)
            pts = P[blob][top_mask if top_mask.sum() > 20 else raised, :2]
            if len(pts) > 20:
                med = np.median(pts, axis=0)
                r = np.linalg.norm(pts - med, axis=1)
                r_med = float(np.median(r))
                mad = float(np.median(np.abs(r - r_med)))
                keep = r <= max(r_med + 3.0 * 1.4826 * mad, r_med + 0.020)
                xy = pts[keep] if keep.sum() > 20 else pts
            else:
                xy = plane_xy[blob]
            top = xy
        else:
            # Flat object (plate, doily, napkin, lid): drop tall foreground occluder pixels (e.g. a cup rim >= 30 mm
            # overlapping a napkin mask, which otherwise pulls the hull 15 cm toward the cup). Only substitute P[..., :2]
            # on genuinely raised objects (h_top >= 12 mm, e.g. plate rims) so stereo depth noise doesn't stretch thin
            # sheets (napkin 4 mm, doily 2 mm) or jitter their yaw.
            xy = plane_xy[blob].copy()
            if h_top >= 0.012:
                pos = valid & (h > 0.006) & (h < 0.03)
                xy[pos] = P[blob][pos, :2]
            not_occl = ~(valid & (h >= 0.03))
            if not_occl.sum() > 20:
                xy = xy[not_occl]
            top = xy
        hull = cv2.convexHull(xy.astype(np.float32))
        area = float(cv2.contourArea(hull))
        if area < self.min_area_m2:
            return None
        per = cv2.arcLength(hull, True)
        (cx, cy), _, _ = cv2.minAreaRect((top if len(top) > 20 else xy).astype(np.float32))
        if h_top >= 0.045 and len(top) > 20:
            # Oblique camera only sees the camera-facing front wall/rim of a tall cup (back half is self-occluded),
            # biasing minAreaRect toward the camera by ~10-12 mm; compensate along +ray when extent along ray < 62 mm.
            cam_xy = np.asarray(self.T[:2, 3], dtype=float)
            ray = np.array([cx, cy], dtype=float) - cam_xy
            ray_norm = float(np.linalg.norm(ray))
            if ray_norm > 0.05:
                ray /= ray_norm
                perp = np.array([-ray[1], ray[0]], dtype=float)
                rel = top - cam_xy
                u_r = rel @ ray
                u_p = rel @ perp
                extent_r = float(u_r.max() - u_r.min())
                extent_p = float(u_p.max() - u_p.min())
                if 0.025 <= extent_r < 0.062 and extent_p >= 0.045:
                    shift_r = 0.5 * min(0.070 - extent_r, 0.024)
                    cx += float(shift_r * ray[0])
                    cy += float(shift_r * ray[1])
        (x0, x1), (y0, y1) = self.workspace
        if not (x0 < cx < x1 and y0 < cy < y1):
            return None
        if self.min_base_radius > 0 and float(np.hypot(cx, cy)) < self.min_base_radius:
            return None
        _, (fw, fh), fang = cv2.minAreaRect(hull)
        long_, short = (fw, fh) if fw >= fh else (fh, fw)
        long_axis = np.radians(fang) if fw >= fh else np.radians(fang + 90)
        (pu, pv), (pw, ph), pang = cv2.minAreaRect(c)
        d = Detection(label or "object", (pu, pv), float(np.radians(pang)), (max(pw, ph), min(pw, ph)),
                      float(cv2.contourArea(c)), c, score)
        d.xy, d.length, d.width = (float(cx), float(cy)), float(long_), float(short)
        d.closing_yaw = float(long_axis + np.pi / 2)
        d.height, d.polygon = h_top, hull.reshape(-1, 2)
        d.chroma = mask_chroma(lab, blob)
        d.b_star = mask_b_star(lab, blob)
        d.area_m2, d.circularity = area, float(4 * np.pi * area / per**2) if per > 0 else 0.0
        d.model_label, d.depth_coverage = label, depth_cov
        depth_ok = d.depth_coverage > 0.5  # don't overrule the model on depth holes
        if label is None:
            ok = [k for k in self.protos if fits_object_bounds(k, area, long_, short, h_top, depth_ok=depth_ok)]
            if not ok:
                return None
            self.classify(d, ok)
        elif not fits_object_bounds(label, area, long_, short, h_top, depth_ok=depth_ok, allow_stacked_lid=True):
            if not depth_ok:
                return None  # size mismatch with no reliable depth to disambiguate
            ok = [k for k in self.protos if fits_object_bounds(k, area, long_, short, h_top, depth_ok=True)]
            if not ok:
                return None
            self.classify(d, ok)
            d.score = score  # keep the model's detection score; SeenObject.relabelled flags the change
        if d.label in FLAT_ROUND:
            g = gray if gray is not None else np.clip(lab[..., 0], 0, 255).astype(np.uint8)
            d.label, d.lace = classify_flat_round(g, lab, m, label)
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
        if getattr(d, "chroma", None) is not None:  # sim detections carry no colour measurement
            txt += f" c={d.chroma:.0f}"
        if getattr(d, "lace", None) is not None:
            txt += f" lace={d.lace:.1f}"
        p = (int(d.center_px[0]) - 60, int(d.center_px[1]))
        cv2.putText(out, txt, p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, txt, p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out
