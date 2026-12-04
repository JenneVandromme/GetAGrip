"""Hand detection: MediaPipe Hand Landmarker (21 landmarks per hand), the same model as EatingDetection.

Runs on the CPU (no CUDA needed). Model file ``hand_landmarker.task`` (Google, float16) is cached in
``vision/.cache/models/`` by ``scripts/fetch_assets.py``; there are no downloads at runtime.

    from vision.hands import HandDetector, draw_hands
    det = HandDetector()                 # VIDEO mode: tracks between frames
    hands = det(bgr_image)               # list[Hand]
    vis = draw_hands(bgr_image, hands)

Handedness: MediaPipe assumes a MIRRORED (selfie) image. ``Hand.side`` is corrected for that, so it is
the person's own hand when the camera faces them and the image is not mirrored (pass ``mirrored=True``
if you flip the image yourself before detection).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np



@contextlib.contextmanager
def _quiet_native_stderr():
    """MediaPipe/LiteRT print INFO lines from C++ on model load/close: hide them (fd 2) for that moment.
    Errors still surface as Python exceptions. Set GETAGRIP_VERBOSE=1 to see them."""
    if os.environ.get("GETAGRIP_VERBOSE"):
        yield
        return
    import sys

    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)

MODELS = Path(__file__).resolve().parent / ".cache" / "models"
MODEL_FILE = MODELS / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/"
             "hand_landmarker.task")
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"  # = EatingDetection/models

# MediaPipe hand topology (21 landmarks): wrist 0, thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
               (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
TIPS = [4, 8, 12, 16, 20]


def fetch_model(verbose: bool = True) -> Path:
    """Download the model once (run scripts/fetch_assets.py while you have internet)."""
    if MODEL_FILE.exists():
        return MODEL_FILE
    MODELS.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"Downloading MediaPipe hand model into {MODEL_FILE} ...")
    tmp = MODEL_FILE.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != MODEL_SHA256 and verbose:
        print(f"  note: sha256 {digest[:12]}... differs from the EatingDetection copy (Google updated 'latest')")
    tmp.rename(MODEL_FILE)
    return MODEL_FILE


@dataclass
class Hand:
    points: np.ndarray  # (21, 2) pixel coordinates (x, y)
    z: np.ndarray  # (21,) MediaPipe relative depth (smaller = closer to the camera; wrist = 0)
    side: str  # "Left" / "Right": the person's hand (see module docstring)
    score: float  # handedness confidence
    world: np.ndarray | None  # (21, 3) metres, relative to the hand centre (MediaPipe's average-hand model)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        x0, y0 = self.points.min(axis=0)
        x1, y1 = self.points.max(axis=0)
        return int(x0), int(y0), int(x1), int(y1)

    @property
    def center(self) -> np.ndarray:
        return self.points[[0, 5, 9, 13, 17]].mean(axis=0)  # palm


class HandDetector:
    def __init__(self, num_hands: int = 2, min_confidence: float = 0.3, mirrored: bool = False,
                 model_path: str | Path | None = None, roi=None):
        """``roi``: the OBJECT ImageROI (vision/roi.py). Hands are then only searched (and kept) in that ROI's
        columns from the top of the image down to its bottom edge (``hand_roi_box``). None = whole image."""
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as e:
            raise ImportError("mediapipe is not installed: uv sync --extra hands") from e
        path = Path(model_path) if model_path else MODEL_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `uv run python scripts/fetch_assets.py` (needs internet)")
        self._mp = mp
        with _quiet_native_stderr():
            self._task = self._create(vision, BaseOptions, path, num_hands, min_confidence)
            self._task.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,  # first call logs too
                                                 data=np.zeros((64, 64, 3), np.uint8)), 0)
        self.mirrored = mirrored
        self.roi = roi
        self._t_last = 0

    def hand_box(self, shape) -> tuple[int, int, int, int] | None:
        from vision.roi import hand_roi_box
        return hand_roi_box(self.roi, shape, self.mirrored) if self.roi is not None else None

    @staticmethod
    def _create(vision, BaseOptions, path, num_hands, min_confidence):
        return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO, num_hands=num_hands,
            min_hand_detection_confidence=min_confidence, min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence))

    def __call__(self, bgr: np.ndarray, t: float | None = None) -> list[Hand]:
        h, w = bgr.shape[:2]
        ts = int((time.perf_counter() if t is None else t) * 1000)
        ts = max(ts, self._t_last + 1)  # VIDEO mode needs strictly increasing timestamps
        self._t_last = ts
        box = self.hand_box(bgr.shape[:2])
        ox, oy = 0, 0
        if box is not None:  # only look for hands in the hand ROI (crop), map points back to the full image
            ox, oy, x1, y1 = box
            bgr = bgr[oy:y1, ox:x1]
        ch, cw = bgr.shape[:2]
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        res = self._task.detect_for_video(img, ts)
        hands = []
        for k, lms in enumerate(res.hand_landmarks):
            pts = np.array([[p.x * cw + ox, p.y * ch + oy] for p in lms], dtype=np.float32)
            if box is not None:  # palm centre must be inside the hand ROI (landmarks may extrapolate outside)
                cx, cy = pts[[0, 5, 9, 13, 17]].mean(axis=0)
                if not (box[0] <= cx < box[2] and box[1] <= cy < box[3]):
                    continue
            z = np.array([p.z for p in lms], dtype=np.float32)
            side, score = "?", 0.0
            if res.handedness and k < len(res.handedness) and res.handedness[k]:
                cat = res.handedness[k][0]
                side, score = cat.category_name, float(cat.score)
                if not self.mirrored:  # MediaPipe labels as if the image were mirrored
                    side = {"Left": "Right", "Right": "Left"}.get(side, side)
            world = None
            if res.hand_world_landmarks and k < len(res.hand_world_landmarks):
                world = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[k]], dtype=np.float32)
            hands.append(Hand(pts, z, side, score, world))
        return hands

    def close(self) -> None:
        with _quiet_native_stderr():
            self._task.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


SIDE_COLORS = {"Left": (255, 140, 0), "Right": (0, 200, 255), "?": (200, 200, 200)}  # BGR


def sample_depth_m(depth: np.ndarray | None, uv, radius: int = 3) -> float | None:
    """Median valid depth [m] in a small patch around pixel ``uv`` (None if missing)."""
    if depth is None:
        return None
    h, w = depth.shape[:2]
    u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
    if not (0 <= u < w and 0 <= v < h):
        return None
    patch = depth[max(0, v - radius):min(h, v + radius + 1), max(0, u - radius):min(w, u + radius + 1)]
    vals = patch[np.isfinite(patch) & (patch > 0.05)]
    return float(np.median(vals)) if vals.size else None


def pixel_to_camera_3d(uv, depth: np.ndarray | None, K, radius: int = 3) -> np.ndarray | None:
    """Back-project pixel ``uv`` into camera-frame (x, y, z) [m] using aligned depth and intrinsics ``K``."""
    if K is None:
        return None
    d = sample_depth_m(depth, uv, radius=radius)
    if d is None:
        return None
    K = np.asarray(K, float)
    u, v = float(uv[0]), float(uv[1])
    return np.array([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], dtype=float)


def hand_camera_xyz(hand: Hand, depth: np.ndarray | None, K, index: int | None = None,
                    radius: int = 3) -> np.ndarray | None:
    """3D camera-frame coordinates [m] of ``hand.center`` (default) or landmark ``index`` (e.g. 8 = index tip)."""
    uv = hand.center if index is None else hand.points[index]
    return pixel_to_camera_3d(uv, depth, K, radius=radius)


def draw_hands(bgr: np.ndarray, hands: list[Hand], boxes: bool = True,
               depth: np.ndarray | None = None, K=None) -> np.ndarray:
    vis = bgr.copy()
    for hand in hands:
        col = SIDE_COLORS.get(hand.side, SIDE_COLORS["?"])
        p = hand.points.astype(int)
        for a, b in CONNECTIONS:
            cv2.line(vis, tuple(p[a]), tuple(p[b]), col, 2, cv2.LINE_AA)
        for i, q in enumerate(p):
            cv2.circle(vis, tuple(q), 5 if i in TIPS else 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(vis, tuple(q), 5 if i in TIPS else 3, col, 1, cv2.LINE_AA)
        xyz = hand_camera_xyz(hand, depth, K) if depth is not None else None
        d_txt = ""
        if xyz is not None:
            d_txt = f" ({xyz[0]:+.2f},{xyz[1]:+.2f},{xyz[2]:.2f}m)"
        elif depth is not None:
            d = sample_depth_m(depth, hand.center)
            if d is not None:
                d_txt = f" {d:.2f}m"
        if boxes:
            x0, y0, x1, y1 = hand.bbox
            cv2.rectangle(vis, (x0 - 10, y0 - 10), (x1 + 10, y1 + 10), col, 1)
            cv2.putText(vis, f"{hand.side} hand {hand.score:.2f}{d_txt}", (x0 - 10, max(15, y0 - 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    return vis
