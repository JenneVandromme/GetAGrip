"""Camera pixels -> table coordinates (robot base frame) with the team's ChArUco board.

Board: calib.io "5x7", checker 40 mm, marker 30 mm, ArUco DICT_4X4 (printed 200 x 280 mm).
Board ("page") frame, reading it with the calib.io text on the LEFT: origin = board centre, +X = right
(short side), +Y = up the page (long side), z up. Corner ids 0..23 start top-right and run down the
right-hand column (see the ids in vision/calib/table_check.png).

  scripts/calibrate_camera.py --camera zed                        robot frame := board frame (no robot)
  scripts/calibrate_camera.py --camera zed --board-origin X Y --board-yaw -90
  scripts/calibrate_camera.py --camera zed --corner 0 X Y --corner 23 X Y   (TCP touched on 2+ corners)

The result (homography + full camera pose T_base_cam from solvePnP) goes to vision/calib/table.json.
Don't move the camera afterwards (or re-run: takes seconds). The marker functions further down are the
older single-marker path, still used by the MuJoCo sim.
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
    # ZED depth correction so depth agrees with T_base_cam: depth_true = depth * depth_scale + depth_offset [m]
    # (scripts/fit_depth_scale.py fits it on the table plane)
    depth_scale: float = 1.0
    depth_offset: float = 0.0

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


# --------------------------------------------------------------------------- ChArUco board
# OpenCV sees the calib.io "5x7" board as 7 squares wide x 5 high, its origin at the page's top-right corner,
# its x running down the page and y running left (checked on a photo of the real board: all 24 corners).
BOARD_SQUARES, BOARD_SQUARE_M, BOARD_MARKER_M = (7, 5), 0.040, 0.030
BOARD_PAGE_SIZE = (0.20, 0.28)  # page frame X (short side) x Y (long side) [m]


def charuco_board():
    return cv2.aruco.CharucoBoard(BOARD_SQUARES, BOARD_SQUARE_M, BOARD_MARKER_M, dictionary())


def board_corners_page() -> np.ndarray:
    """(24, 2) interior corners by id, in the page frame (origin centre, +X right, +Y up) [m]."""
    obj = charuco_board().getChessboardCorners()
    w, h = BOARD_PAGE_SIZE
    return np.stack([w / 2 - obj[:, 1], h / 2 - obj[:, 0]], axis=1)


def board_to_robot(origin_xy=(0.0, 0.0), yaw: float = 0.0) -> np.ndarray:
    """(24, 2) corner positions in the robot frame for a board at ``origin_xy`` with its +X at angle ``yaw``."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(origin_xy, float) + board_corners_page() @ np.array([[c, s], [-s, c]])


def fit_board_pose(touched: dict[int, tuple[float, float]]) -> tuple[np.ndarray, float, float]:
    """Corner ids touched with the TCP -> (origin_xy, yaw, rms [m]) by a 2D rigid fit (>= 2 corners)."""
    if len(touched) < 2:
        raise ValueError("Need >= 2 touched corners")
    P = board_corners_page()[list(touched)]
    Q = np.array(list(touched.values()), float)
    pc, qc = P.mean(0), Q.mean(0)
    Hm = (P - pc).T @ (Q - qc)
    yaw = float(np.arctan2(Hm[0, 1] - Hm[1, 0], Hm[0, 0] + Hm[1, 1]))
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    origin = qc - R @ pc
    rms = float(np.sqrt(np.mean(np.sum((P @ R.T + origin - Q) ** 2, axis=1))))
    return origin, yaw, rms


def _marker_xy() -> dict[int, np.ndarray]:
    """{marker id: 4x2 corner positions on the board [m], board frame}."""
    b = charuco_board()
    return {int(i): np.asarray(o, np.float64)[:, :2] for i, o in zip(b.getIds().ravel(), b.getObjPoints())}


def complete_board(gray: np.ndarray, scale: float = 2000, margin: float = 0.03, min_contrast: float = 35) -> dict[int, np.ndarray]:
    """All 24 interior corners of a board seen at a shallow angle, where cv2's ChArUco interpolation finds only some.

    Fit a homography board -> image from the ArUco markers that ARE found (>= 3, RANSAC), warp the board to a top-down
    view, refine every predicted corner there (cornerSubPix) and keep it only if it is a real saddle (4 quadrants:
    two diagonal pairs of opposite polarity). Corners are mapped back to image pixels. {} if the board isn't there."""
    mxy = _marker_xy()
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary(), p).detectMarkers(gray)
    if ids is None:
        return {}
    pairs = [(mxy[int(i)], c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners) if int(i) in mxy]
    if len(pairs) < 3:
        return {}
    H, inl = cv2.findHomography(np.concatenate([a for a, _ in pairs]), np.concatenate([b for _, b in pairs]), cv2.RANSAC, 3.0)
    if H is None or inl.sum() < 12:  # >= 3 markers must agree
        return {}
    S = np.array([[scale, 0, margin * scale], [0, scale, margin * scale], [0, 0, 1.0]])  # board metres -> warp px
    M = S @ np.linalg.inv(H)  # image px -> warp px
    w, h = BOARD_SQUARES[0] * BOARD_SQUARE_M, BOARD_SQUARES[1] * BOARD_SQUARE_M
    warp = cv2.warpPerspective(gray, M, (int((w + 2 * margin) * scale), int((h + 2 * margin) * scale)), flags=cv2.INTER_CUBIC)
    obj = charuco_board().getChessboardCorners()[:, :2].astype(np.float64)
    pred = cv2.perspectiveTransform(obj.reshape(-1, 1, 2), S).reshape(-1, 2).astype(np.float32)
    sq = int(BOARD_SQUARE_M * scale)  # one square in warp px
    ref = pred.copy().reshape(-1, 1, 2)
    cv2.cornerSubPix(warp, ref, (sq // 5, sq // 5), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    ref, q, f, keep = ref.reshape(-1, 2), sq // 4, warp.astype(np.float32), {}
    for i, (a, b) in enumerate(zip(pred, ref)):
        x, y = int(round(b[0])), int(round(b[1]))
        if np.linalg.norm(a - b) > 0.2 * sq or min(x, y) < q + 2 or x + q + 2 >= warp.shape[1] or y + q + 2 >= warp.shape[0]:
            continue
        tl, tr = f[y - q:y - 2, x - q:x - 2].mean(), f[y - q:y - 2, x + 2:x + q].mean()
        bl, br = f[y + 2:y + q, x - q:x - 2].mean(), f[y + 2:y + q, x + 2:x + q].mean()
        d = abs((tl + br) / 2 - (tr + bl) / 2)
        if d >= min_contrast and abs(tl - br) <= 0.6 * d and abs(tr - bl) <= 0.6 * d:
            keep[i] = b
    if not keep:
        return {}
    pts = cv2.perspectiveTransform(np.array([keep[i] for i in sorted(keep)], np.float64).reshape(-1, 1, 2), np.linalg.inv(M))
    return {i: pt for i, pt in zip(sorted(keep), pts.reshape(-1, 2))}


def detect_board(bgr: np.ndarray) -> dict[int, np.ndarray]:
    """{corner id: subpixel (u, v)} of the ChArUco interior corners found in the image. What cv2 finds directly is kept;
    if corners are missing (board seen at a shallow angle) the rest comes from ``complete_board``."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    cc, ids, _, _ = cv2.aruco.CharucoDetector(charuco_board()).detectBoard(gray)
    found = {} if ids is None else {int(i): c for i, c in zip(ids.ravel(), cc.reshape(-1, 2).astype(np.float64))}
    if len(found) < len(charuco_board().getChessboardCorners()):
        for i, uv in complete_board(gray).items():
            found.setdefault(i, uv)
    return found


def pose_from_points(px, xyz, K) -> tuple[np.ndarray, float]:
    """solvePnP (planar, IPPE + LM) -> (T_base_cam 4x4, reprojection RMS [px]). Rectified image assumed (ZED)."""
    obj, img, K = np.asarray(xyz, np.float64), np.asarray(px, np.float64), np.asarray(K, np.float64)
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


def calibrate_board(bgr: np.ndarray, K=None, origin_xy=(0.0, 0.0), yaw: float = 0.0, table_z: float = 0.0,
                    min_corners: int = 6, found: dict | None = None) -> tuple[TableCalibration, dict]:
    """Board image -> TableCalibration (homography, + T_base_cam when K is given) and a report dict.
    ``found``: pre-detected {id: (u, v)} (e.g. averaged over frames); default = detect in ``bgr``."""
    found = detect_board(bgr) if found is None else found
    if len(found) < min_corners:
        raise RuntimeError(f"Found {len(found)} board corners (need >= {min_corners}). Whole board visible, flat, "
                           "not glare-washed? Markers seen: " + str(sorted(detect_markers(bgr))))
    ids = sorted(found)
    px = np.array([found[i] for i in ids])
    tb = board_to_robot(origin_xy, yaw)[ids]
    H, _ = cv2.findHomography(px, tb, 0)
    pred = cv2.perspectiveTransform(px.reshape(-1, 1, 2), H).reshape(-1, 2)
    rms_mm = float(np.sqrt(np.mean(np.sum((pred - tb) ** 2, axis=1)))) * 1000
    h, w = bgr.shape[:2]
    cal = TableCalibration(H=H.tolist(), image_size=(w, h), rms_error_mm=round(rms_mm, 2), n_points=len(ids),
                           table_z=table_z)
    report = {"corners": ids, "rms_mm": rms_mm, "robot_xy": board_to_robot(origin_xy, yaw), "table_z": table_z}
    if K is not None:
        T, rms_px = pose_from_points(px, np.c_[tb, np.full(len(tb), table_z)], K)
        cal.T_base_cam = T.tolist()
        report.update(T_base_cam=T, rms_px=rms_px)
    return cal, report


def draw_board(bgr: np.ndarray, report: dict | None = None, K=None) -> np.ndarray:
    """Detected corners (green dots + ids); with ``report`` (from calibrate_board) and K: all 24 corners
    re-projected through the solved camera pose (magenta crosses). They should sit on the green dots."""
    out = bgr.copy()
    for i, (u, v) in detect_board(bgr).items():
        cv2.circle(out, (int(u), int(v)), 4, (0, 255, 0), -1)
        cv2.putText(out, str(i), (int(u) + 5, int(v) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    if report is not None and K is not None and "T_base_cam" in report:
        xyz = np.c_[report["robot_xy"], np.full(len(report["robot_xy"]), report["table_z"])]
        T_cb = np.linalg.inv(report["T_base_cam"])
        pc = xyz @ T_cb[:3, :3].T + T_cb[:3, 3]
        uv = pc @ np.asarray(K, float).T
        for u, v in uv[:, :2] / uv[:, 2:]:
            cv2.drawMarker(out, (int(round(u)), int(round(v))), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
    return out


def draw_markers(bgr: np.ndarray) -> np.ndarray:
    out = bgr.copy()
    for mid, c in detect_markers(bgr).items():
        cv2.polylines(out, [c.astype(np.int32)], True, (0, 255, 0), 2)
        cv2.putText(out, str(mid), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out


# --------------------------------------------------------------------------- touch calibration (scripts/calibrate_touch.py)
def fit_rigid(P, Q) -> tuple[np.ndarray, float]:
    """Least-squares rigid transform T (4x4, no scale) with Q ~ T @ P for matching (n, 3) points (n >= 3, not on
    one line), and the RMS error [same unit as the points]."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, qc - R @ pc
    return T, float(np.sqrt(np.mean(np.sum((P @ R.T + T[:3, 3] - Q) ** 2, axis=1))))


def camera_pose_from_points(xyz, px, K) -> tuple[np.ndarray, float]:
    """3D points in the robot frame + their pixels -> (T_base_cam 4x4, reprojection RMS [px]). Any point layout
    (also several boards at different places/heights); rectified image assumed (ZED)."""
    obj, img, K = np.asarray(xyz, np.float64), np.asarray(px, np.float64), np.asarray(K, np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise RuntimeError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, None, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    T_cam_base = np.eye(4)
    T_cam_base[:3, :3], T_cam_base[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    return np.linalg.inv(T_cam_base), rms


def table_calibration_from_pose(T_base_cam, K, image_size, table_z: float = 0.0, rms_mm: float = 0.0,
                                n_points: int = 0) -> TableCalibration:
    """TableCalibration (what vision.api / locate_objects load) from a camera pose: the pixel -> table homography
    is the exact ray / plane (z = table_z) intersection, fitted on a pixel grid."""
    w, h = image_size
    K, T = np.asarray(K, float), np.asarray(T_base_cam, float)
    u, v = np.meshgrid(np.linspace(0.1 * w, 0.9 * w, 9), np.linspace(0.1 * h, 0.9 * h, 7))
    px = np.stack([u.ravel(), v.ravel()], 1)
    rays = np.c_[(px - K[:2, 2]) / [K[0, 0], K[1, 1]], np.ones(len(px))] @ T[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (table_z - T[2, 3]) / rays[:, 2]
    ok = s > 0  # ray hits the plane in front of the camera
    if ok.sum() < 4:
        raise RuntimeError("Camera does not look at the table plane: check table_z and the calibration.")
    H, _ = cv2.findHomography(px[ok], (rays[ok] * s[ok, None] + T[:3, 3])[:, :2], 0)
    return TableCalibration(H=H.tolist(), image_size=(int(w), int(h)), rms_error_mm=round(rms_mm, 2),
                            n_points=n_points, table_z=table_z, T_base_cam=T.tolist())
