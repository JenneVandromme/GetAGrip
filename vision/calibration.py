"""Camera pixels -> table coordinates (robot base frame) with ArUco markers.

We assume a flat table and compute a HOMOGRAPHY from image pixels to table
(x, y) in metres. Works for any fixed camera (overhead or tilted), with no
intrinsics needed.

Procedure (real robot), see README "Vision calibration":
  1. Print the sheet: ``scripts/make_marker_sheet.py`` (check the 100 mm bar!).
  2. Tape it flat on the table, top edge AWAY from the robot.
  3. Tell us where the sheet is, in the robot base frame, one of two ways:
     a. measure the sheet origin (centre cross) and yaw: ``--sheet-origin X Y --sheet-yaw -90``
     b. touch-off: hand-guide the TCP onto each marker centre, ``--touch`` records them.
  4. ``scripts/calibrate_camera.py`` -> ``vision/calib/table.json``.
  5. Don't move the camera afterwards (or re-run step 4, takes seconds).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from vision.aruco_markers import dictionary

DEFAULT_CALIB = Path(__file__).resolve().parent / "calib" / "table.json"


@dataclass
class MarkerRef:
    center: tuple[float, float]  # robot base frame [m]
    corners: list[tuple[float, float]] | None = None  # TL, TR, BR, BL in robot frame (ArUco order)


def markers_from_sheet(layout: dict, origin_xy: tuple[float, float], yaw: float) -> dict[int, MarkerRef]:
    """Sheet layout JSON (from make_marker_sheet) + sheet pose in the robot frame -> marker refs."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rm = np.array([[c, -s], [s, c]])
    o = np.asarray(origin_xy, float)
    half = layout["marker_size_m"] / 2
    out = {}
    for mid, (mx, my) in layout["markers"].items():
        local = [(mx - half, my + half), (mx + half, my + half), (mx + half, my - half), (mx - half, my - half)]
        out[int(mid)] = MarkerRef(
            center=tuple(o + Rm @ [mx, my]),
            corners=[tuple(o + Rm @ np.array(p)) for p in local],
        )
    return out


def detect_markers(bgr: np.ndarray) -> dict[int, np.ndarray]:
    """{id: 4x2 pixel corners (TL, TR, BR, BL)}"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(dictionary(), params)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}


@dataclass
class TableCalibration:
    H: list  # 3x3, pixel -> table xy [m]
    image_size: tuple[int, int]  # (width, height)
    rms_error_mm: float
    n_points: int
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    table_z: float = 0.0
    # Optional, for parallax correction of tall objects (objects' top faces appear shifted):
    camera_xy: tuple[float, float] | None = None  # point on the table right below the camera [m]
    camera_height: float | None = None  # camera height above the table [m]
    # RGB-D cameras (ZED/RealSense): full camera pose, 4x4 camera frame -> robot base frame (from solvePnP).
    T_base_cam: list | None = None

    @property
    def Hm(self) -> np.ndarray:
        return np.asarray(self.H, float)

    def pixel_to_table(self, uv) -> np.ndarray:
        uv = np.asarray(uv, float).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(uv, self.Hm).reshape(-1, 2)

    def table_to_pixel(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(xy, np.linalg.inv(self.Hm)).reshape(-1, 2)

    def correct_parallax(self, xy, height: float) -> np.ndarray:
        """Map points seen at ``height`` above the table to their true xy (needs camera_xy/height)."""
        xy = np.asarray(xy, float)
        if self.camera_xy is None or not self.camera_height or height <= 0:
            return xy
        c = np.asarray(self.camera_xy)
        return c + (xy - c) * (self.camera_height - height) / self.camera_height

    def save(self, path: str | Path = DEFAULT_CALIB) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CALIB) -> "TableCalibration":
        d = json.loads(Path(path).read_text())
        return cls(**d)


def calibrate(bgr: np.ndarray, refs: dict[int, MarkerRef], use_corners: bool = True, **extra) -> TableCalibration:
    """Compute the pixel -> table homography from one image of the markers."""
    found = detect_markers(bgr)
    px, tb = [], []
    for mid, ref in refs.items():
        if mid not in found:
            continue
        if use_corners and ref.corners is not None:
            px += list(found[mid])
            tb += list(ref.corners)
        else:
            px.append(found[mid].mean(axis=0))
            tb.append(ref.center)
    if len(px) < 4:
        raise RuntimeError(
            f"Need >= 4 point correspondences, found markers {sorted(found)} (expected {sorted(refs)}). "
            "Check lighting, focus, and that the markers are fully visible."
        )
    px, tb = np.array(px, np.float64), np.array(tb, np.float64)
    H, _ = cv2.findHomography(px, tb, 0)
    pred = cv2.perspectiveTransform(px.reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((pred - tb) ** 2, axis=1)))) * 1000
    h, w = bgr.shape[:2]
    return TableCalibration(H=H.tolist(), image_size=(w, h), rms_error_mm=round(rms, 2), n_points=len(px), **extra)


def camera_pose_from_markers(bgr: np.ndarray, refs: dict[int, MarkerRef], K, table_z: float = 0.0):
    """solvePnP on the table markers -> (T_base_cam 4x4, reprojection RMS [px]). Assumes a rectified image (ZED)."""
    found = detect_markers(bgr)
    obj, img = [], []
    for mid, ref in refs.items():
        if mid not in found:
            continue
        if ref.corners is not None:
            obj += [(x, y, table_z) for x, y in ref.corners]
            img += list(found[mid])
        else:
            obj.append((*ref.center, table_z))
            img.append(found[mid].mean(axis=0))
    if len(obj) < 4:
        raise RuntimeError(f"Need >= 4 marker points for the camera pose, found markers {sorted(found)}")
    obj, img, K = np.array(obj, np.float64), np.array(img, np.float64), np.asarray(K, np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, None, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    T_cam_base = np.eye(4)
    T_cam_base[:3, :3] = cv2.Rodrigues(rvec)[0]
    T_cam_base[:3, 3] = tvec.ravel()
    return np.linalg.inv(T_cam_base), rms


def draw_markers(bgr: np.ndarray) -> np.ndarray:
    out = bgr.copy()
    for mid, c in detect_markers(bgr).items():
        cv2.polylines(out, [c.astype(np.int32)], True, (0, 255, 0), 2)
        cv2.putText(out, str(mid), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out
