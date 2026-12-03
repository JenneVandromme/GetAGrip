"""Fingertip in the camera image -> point on the table in the robot base frame (no depth needed).

Calibration = pairs of (index-fingertip pixel, robot TCP position) for fingertip touches ON THE TABLE.
Everything on the table lies in one plane, so pixel -> robot (x, y) is a homography (>= 4 pairs) and the
table height is a plane z = a x + b y + c fitted through the robot positions (>= 3 pairs). Use 6-9 points
spread over the area you want to reach: with >= 6 the leave-one-out error tells how good it really is.

The camera must not move after calibrating (and the same resolution must be used).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

DEFAULT_FILE = Path(__file__).resolve().parent / "calib" / "hand_point.json"  # vision/calib/*.json is gitignored


@dataclass
class HandPointCalibration:
    pixels: list[list[float]] = field(default_factory=list)  # [u, v] of the index fingertip
    robot_xyz: list[list[float]] = field(default_factory=list)  # TCP position [m] at the same spot
    camera: str = "zed-uvc"
    image_size: list[int] | None = None  # [w, h]
    created: str = ""

    # ---------------------------------------------------------------------------------- fitting
    @property
    def n(self) -> int:
        return len(self.pixels)

    def _H(self, idx=None) -> np.ndarray | None:
        idx = list(range(self.n)) if idx is None else idx
        if len(idx) < 4:
            return None
        px = np.asarray(self.pixels, np.float64)[idx]
        xy = np.asarray(self.robot_xyz, np.float64)[idx, :2]
        H, _ = cv2.findHomography(px, xy, 0)  # least squares over all points
        return H

    def _plane(self, idx=None) -> np.ndarray:
        """Coefficients (a, b, c) of the table plane z = a x + b y + c in the robot frame."""
        idx = list(range(self.n)) if idx is None else idx
        P = np.asarray(self.robot_xyz, np.float64)[idx]
        if len(P) < 3:
            return np.array([0.0, 0.0, float(P[:, 2].mean()) if len(P) else 0.0])
        A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
        return np.linalg.lstsq(A, P[:, 2], rcond=None)[0]

    @property
    def ready(self) -> bool:
        return self.n >= 4 and self._H() is not None

    def pixel_to_robot(self, uv, H=None, plane=None) -> np.ndarray:
        """Table point [m] in the robot base frame for a fingertip pixel (u, v)."""
        H = self._H() if H is None else H
        plane = self._plane() if plane is None else plane
        x, y = cv2.perspectiveTransform(np.asarray(uv, np.float64).reshape(1, 1, 2), H)[0, 0]
        return np.array([x, y, plane[0] * x + plane[1] * y + plane[2]])

    def errors_mm(self) -> dict:
        """Fit residuals and (with >= 6 points) leave-one-out errors, in mm (x, y only)."""
        out: dict = {"n": self.n}
        if not self.ready:
            return out
        P = np.asarray(self.robot_xyz)
        res = [np.linalg.norm(self.pixel_to_robot(p)[:2] - P[i, :2]) * 1000 for i, p in enumerate(self.pixels)]
        out["fit_rms"] = float(np.sqrt(np.mean(np.square(res))))
        out["fit_max"] = float(np.max(res))
        if self.n >= 6:
            loo = []
            for i in range(self.n):
                idx = [k for k in range(self.n) if k != i]
                H = self._H(idx)
                loo.append(np.linalg.norm(self.pixel_to_robot(self.pixels[i], H, self._plane(idx))[:2] - P[i, :2])
                           * 1000)
            out["loo_rms"] = float(np.sqrt(np.mean(np.square(loo))))
            out["loo_max"] = float(np.max(loo))
            out["loo_per_point"] = [float(e) for e in loo]
        return out

    # ------------------------------------------------------------------------------- workspace
    def inside(self, xy, margin_m: float = 0.05) -> bool:
        """Is (x, y) inside the calibrated area (convex hull of the points, grown by margin)?"""
        if self.n < 3:
            return False
        hull = cv2.convexHull(np.ascontiguousarray(np.asarray(self.robot_xyz, np.float32)[:, :2]))
        d = cv2.pointPolygonTest(hull, (float(xy[0]), float(xy[1])), True)  # > 0 inside, metres
        return d >= -margin_m

    # ----------------------------------------------------------------------------------- files
    def save(self, path: Path = DEFAULT_FILE) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"camera": self.camera, "image_size": self.image_size, "created": self.created or
                time.strftime("%Y-%m-%d %H:%M:%S"), "pixels": self.pixels, "robot_xyz": self.robot_xyz,
                "errors_mm": self.errors_mm()}
        if self.ready:
            data["homography_pixel_to_robot_xy"] = self._H().tolist()
            data["table_plane_abc"] = self._plane().tolist()
        path.write_text(json.dumps(data, indent=2) + "\n")
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_FILE) -> "HandPointCalibration":
        d = json.loads(Path(path).read_text())
        return cls(pixels=d["pixels"], robot_xyz=d["robot_xyz"], camera=d.get("camera", "zed-uvc"),
                   image_size=d.get("image_size"), created=d.get("created", ""))


class FingertipAverager:
    """Collect index-fingertip pixels over a short time and return a steady average (or None)."""

    def __init__(self, seconds: float = 0.5, max_std_px: float = 4.0):
        self.seconds, self.max_std_px = seconds, max_std_px
        self.samples: list[np.ndarray] = []
        self.t0: float | None = None

    def start(self):
        self.samples, self.t0 = [], time.perf_counter()

    @property
    def active(self) -> bool:
        return self.t0 is not None

    def add(self, uv) -> tuple[str, np.ndarray | None]:
        """Feed one sample (or None if no hand). Returns ("busy"|"done"|"unsteady"|"nohand", average)."""
        if self.t0 is None:
            return "idle", None
        if uv is not None:
            self.samples.append(np.asarray(uv, np.float64))
        if time.perf_counter() - self.t0 < self.seconds:
            return "busy", None
        self.t0 = None
        if len(self.samples) < 5:
            return "nohand", None
        S = np.array(self.samples)
        if S.std(axis=0).max() > self.max_std_px:
            return "unsteady", None
        return "done", S.mean(axis=0)


def pixel_to_robot_3d(uv, depth: np.ndarray | None, K, table_calib, patch_radius: int = 4) -> tuple[np.ndarray, bool]:
    """Map fingertip pixel ``uv`` to 3D robot base coordinates [m] using ZED depth + ``TableCalibration``.

    Returns ``(xyz_base, used_depth)``. When depth at ``uv`` is valid and ``table_calib.T_base_cam`` is set,
    projects the 3D fingertip directly (no table-plane parallax error). Otherwise intersects the pixel ray
    with the calibrated table plane (``table_z``).
    """
    from vision.hands import pixel_to_camera_3d

    T = None if getattr(table_calib, "T_base_cam", None) is None else np.asarray(table_calib.T_base_cam, float)
    if T is not None and K is not None:
        p_cam = pixel_to_camera_3d(uv, depth, K, radius=patch_radius)
        if p_cam is not None:
            return (T[:3, :3] @ p_cam + T[:3, 3]).astype(float), True
        K_arr = np.asarray(K, float)
        u, v = float(uv[0]), float(uv[1])
        ray_cam = np.array([(u - K_arr[0, 2]) / K_arr[0, 0], (v - K_arr[1, 2]) / K_arr[1, 1], 1.0], float)
        ray_base = T[:3, :3] @ ray_cam
        if abs(ray_base[2]) > 1e-6:
            s = (float(table_calib.table_z) - T[2, 3]) / ray_base[2]
            if s > 0:
                p_plane = ray_base * s + T[:3, 3]
                return np.array([p_plane[0], p_plane[1], float(table_calib.table_z)], float), False
    xy = table_calib.pixel_to_table(uv)[0]
    return np.array([float(xy[0]), float(xy[1]), float(table_calib.table_z)], float), False
