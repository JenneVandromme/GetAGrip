"""Cameras behind one tiny interface: ``read() -> BGR uint8 image``.

    cam = open_camera("0")            # webcam / MacBook camera (OpenCV)
    cam = open_camera("realsense")    # Intel RealSense colour stream (needs pyrealsense2)
    cam = open_camera("zed")          # ZED on this laptop's USB (ZED SDK + NVIDIA GPU, docs/ZED.md)
    cam = open_camera("zed:<host>")   # ZED 2i served by zed_node/ on the Jetson (RGB + depth)
    cam = open_camera("sim", env=env) # rendered MuJoCo "overhead" camera
    cam = open_camera("replay:data/<session>")   # recorded ZED frames (scripts/record_zed.py), offline

macOS: the first time, allow camera access for your terminal / VS Code
(System Settings → Privacy & Security → Camera).
"""

from __future__ import annotations

import sys
import time

import cv2
import numpy as np


class Camera:
    def read(self) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class OpenCVCamera(Camera):
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, warmup_frames: int = 5):
        # DirectShow opens much faster than MSMF on Windows; AVFoundation is the macOS default.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera {index}. Try another index (--camera 1), close other apps using it, "
                "and on macOS grant camera permission to your terminal."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(warmup_frames):  # auto-exposure settles
            self.cap.read()

    def read(self) -> np.ndarray:
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Camera read failed")
        return frame

    def close(self) -> None:
        self.cap.release()


class RealSenseCamera(Camera):
    """Colour stream (+ aligned depth in metres via ``read_depth``)."""

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30, depth: bool = True):
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise ImportError("RealSense needs pyrealsense2: uv sync --extra realsense (Linux/Windows)") from e
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        if depth:
            cfg.enable_stream(rs.stream.depth, 848 if width > 640 else 640, 480, rs.format.z16, fps)
        profile = self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color) if depth else None
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale() if depth else None
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        self._last_depth = None
        for _ in range(15):
            self.pipe.wait_for_frames()
        time.sleep(0.1)

    def read(self) -> np.ndarray:
        frames = self.pipe.wait_for_frames()
        if self.align is not None:
            frames = self.align.process(frames)
            d = frames.get_depth_frame()
            self._last_depth = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale if d else None
        return np.asanyarray(frames.get_color_frame().get_data()).copy()

    def read_depth(self) -> np.ndarray | None:
        """Depth image [m] aligned to the last colour frame (None if depth disabled)."""
        return self._last_depth

    def close(self) -> None:
        self.pipe.stop()


class ZedCamera(Camera):
    """ZED 2i on a Jetson running ``zed_node/`` (for a ZED on this laptop's USB use LocalZedCamera).

    Same surface as RealSenseCamera: ``read()`` (BGR), ``read_depth()`` (metres, NaN = invalid), ``K``.
    """

    def __init__(self, host: str, port: int = 8554, timeout: float = 10.0):
        self.url = f"http://{host}:{port}/frame.npz"
        self.timeout = timeout
        self._last_depth = None
        self.K = None
        self.read()  # fail fast if the node is unreachable; also fills K

    def read(self) -> np.ndarray:
        import io
        import urllib.request

        with urllib.request.urlopen(self.url, timeout=self.timeout) as r:
            f = np.load(io.BytesIO(r.read()))
        d = f["depth"].astype(np.float32) / 1000.0
        d[d == 0] = np.nan
        self._last_depth, self.K = d, f["K"]
        self.stamp = float(f["ts"])  # capture time on the Jetson (unix seconds)
        return f["color"]

    def read_depth(self) -> np.ndarray | None:
        """Depth image [m] aligned to the last colour frame."""
        return self._last_depth


class LocalZedCamera(Camera):
    """ZED plugged into this laptop over USB (needs an NVIDIA GPU + the ZED SDK + ``uv sync --extra zed``).

    Same surface as ZedCamera: ``read()`` (left image, BGR), ``read_depth()`` (metres, NaN = invalid), ``K``.
    """

    def __init__(self, resolution: str = "HD720", depth_mode: str = "NEURAL", fps: int = 30):
        try:
            import pyzed.sl as sl
        except ImportError as e:
            raise ImportError("Local ZED needs the ZED SDK and pyzed: uv sync --extra zed (see docs/ZED.md)") from e
        self.sl = sl
        self.zed = sl.Camera()
        p = sl.InitParameters(
            camera_resolution=getattr(sl.RESOLUTION, resolution),
            depth_mode=getattr(sl.DEPTH_MODE, depth_mode),
            coordinate_units=sl.UNIT.METER,
            camera_fps=fps,
        )
        err = self.zed.open(p)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED open failed: {err} (USB 3 cable? `ZED_Diagnostic`?)")
        c = self.zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
        self.K = np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]])
        self._img, self._depth, self._last_depth = sl.Mat(), sl.Mat(), None
        self.read()

    def read(self) -> np.ndarray:
        sl = self.sl
        for _ in range(50):
            if self.zed.grab() == sl.ERROR_CODE.SUCCESS:
                break
        else:
            raise RuntimeError("ZED grab failed")
        self.zed.retrieve_image(self._img, sl.VIEW.LEFT)
        self.zed.retrieve_measure(self._depth, sl.MEASURE.DEPTH)
        self.stamp = self.zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds() / 1e9  # capture time, unix s
        d = self._depth.get_data().astype(np.float32)
        d[~np.isfinite(d)] = np.nan
        self._last_depth = d
        return self._img.get_data()[:, :, :3].copy()

    def read_depth(self) -> np.ndarray | None:
        """Depth image [m] aligned to the last colour frame."""
        return self._last_depth

    def close(self) -> None:
        self.zed.close()


class ZedUvcCamera(Camera):
    """ZED / ZED 2i as a plain USB (UVC) webcam: no ZED SDK, no CUDA, works on macOS.

    The ZED streams the left and right images side by side in one frame (e.g. 2560x720 for HD720).
    ``read()`` returns the LEFT image (BGR), ``read_pair()`` both. The images are NOT rectified and there
    is no depth (that needs the ZED SDK + an NVIDIA GPU: ``LocalZedCamera`` / ``zed:<host>``).
    ``index=None`` picks the first camera whose frame is at least 3x wider than high (side by side).
    """

    MODES = {"VGA": (672, 376), "HD720": (1280, 720), "HD1080": (1920, 1080), "2K": (2208, 1242)}

    def __init__(self, index: int | None = None, resolution: str = "HD720", fps: int = 30, warmup_frames: int = 5):
        w, h = self.MODES[resolution]
        indices = [index] if index is not None else range(6)
        self.cap = None
        for i in indices:
            cap = cv2.VideoCapture(i)
            if not cap.isOpened():
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2 * w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, fps)
            ok, frame = cap.read()
            if ok and frame is not None and frame.shape[1] >= 3 * frame.shape[0]:
                self.cap, self.index = cap, i
                break
            cap.release()
        if self.cap is None:
            raise RuntimeError("No ZED found as a USB camera (looked for a side-by-side frame at least 3x wider "
                               "than high). Is it plugged in, and does the terminal have camera permission?")
        for _ in range(warmup_frames):
            self.cap.read()

    def read_pair(self) -> tuple[np.ndarray, np.ndarray]:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("ZED (USB) frame grab failed")
        half = frame.shape[1] // 2
        return frame[:, :half], frame[:, half:]

    def read(self) -> np.ndarray:
        return self.read_pair()[0]

    def close(self) -> None:
        self.cap.release()


class SimCamera(Camera):
    def __init__(self, env, camera: str = "overhead", width: int = 1280, height: int = 960):
        self.env, self.camera, self.width, self.height = env, camera, width, height
        self.K = env.camera_intrinsics(camera, width, height)

    def read(self) -> np.ndarray:
        return self.env.render(self.camera, self.width, self.height)[:, :, ::-1].copy()


class FairinoSimCamera(Camera):
    """Synthetic overhead RGB-D camera over the Fairino simulated table (``sim/fairino/sim_objects.py``).

    Exposes ``read()``, ``read_depth()``, ``K``, ``stamp``, and ``last_detections`` without hardware or YOLOE weights.
    """

    is_fairino_sim = True

    def __init__(self, scene_path=None):
        from sim.fairino.sim_objects import SIM_CAM_K

        self.scene_path = scene_path
        self.K = SIM_CAM_K.copy()
        self._last_depth: np.ndarray | None = None
        self.last_detections = []
        self.stamp = time.time()

    def read(self) -> np.ndarray:
        from sim.fairino.sim_objects import load_sim_objects, render_sim_rgbd

        objs = load_sim_objects(self.scene_path) if self.scene_path is not None else None
        img, depth, dets = render_sim_rgbd(objs)
        self._last_depth = depth
        self.last_detections = dets
        self.stamp = time.time()
        return img

    def read_depth(self) -> np.ndarray | None:
        return self._last_depth


# --------------------------------------------------------------------------- recordings
# One frame = one .npz, same layout as zed_node's /frame.npz: color (H,W,3 BGR uint8), depth (H,W uint16 mm,
# 0 = invalid), K (3x3), ts (capture time, unix s). Written by scripts/record_zed.py.


def save_frame(path, color: np.ndarray, depth_m: np.ndarray | None, K, ts: float) -> None:
    d = np.zeros(color.shape[:2], np.uint16) if depth_m is None else \
        np.clip(np.rint(np.nan_to_num(depth_m * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)), 0, 65535).astype(np.uint16)
    np.savez_compressed(path, color=np.ascontiguousarray(color), depth=d, K=np.asarray(K, float), ts=float(ts))


def load_frame(path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """-> (color BGR, depth [m] NaN = invalid, K, ts)."""
    f = np.load(path)
    d = f["depth"].astype(np.float32) / 1000.0
    d[d == 0] = np.nan
    return f["color"], d, f["K"], float(f["ts"])


class ReplayCamera(Camera):
    """Recorded frames as a camera: ``open_camera("replay:<dir | file.npz | glob>")``. Cycles through the frames in name
    order; same surface as the live ZED (read, read_depth, K, stamp), so every vision script runs offline."""

    def __init__(self, path: str, loop: bool = True):
        from pathlib import Path

        import glob

        p = Path(path)
        if any(ch in path for ch in "*?["):
            self.files = [Path(f) for f in sorted(glob.glob(path))]
        else:
            self.files = sorted(p.glob("*.npz")) if p.is_dir() else [p]
        if not self.files:
            raise FileNotFoundError(f"No .npz frames in {path}")
        self.loop, self.i = loop, 0
        self.file = None
        self.read()
        self.i = 0  # the probe read above doesn't consume a frame

    def read(self) -> np.ndarray:
        if self.i >= len(self.files):
            if not self.loop:
                raise StopIteration("end of recording")
            self.i = 0
        self.file = self.files[self.i]
        self.i += 1
        color, self._last_depth, self.K, self.stamp = load_frame(self.file)
        return color

    def read_depth(self) -> np.ndarray | None:
        return self._last_depth


def supports_depth(cam) -> bool:
    """True when ``cam`` provides aligned depth (metres) and intrinsics ``K``."""
    return hasattr(cam, "read_depth") and getattr(cam, "K", None) is not None


def open_camera(spec: str = "0", env=None, **kw) -> Camera:
    if spec == "sim":
        if env is None:
            return FairinoSimCamera(**kw)
        return SimCamera(env, **kw)
    if spec == "realsense":
        return RealSenseCamera(**kw)
    if spec == "zed":
        return LocalZedCamera(**kw)
    if spec == "zed-uvc" or spec.startswith("zed-uvc:"):  # ZED as a USB webcam (left image, no SDK/CUDA)
        idx = spec.partition(":")[2]
        return ZedUvcCamera(int(idx) if idx else None, **kw)
    if spec.startswith("replay:"):
        return ReplayCamera(spec[len("replay:"):], **kw)
    if spec.startswith("zed:"):
        host, _, port = spec[4:].partition(":")
        return ZedCamera(host, int(port or 8554), **kw)
    return OpenCVCamera(int(spec), **kw)
