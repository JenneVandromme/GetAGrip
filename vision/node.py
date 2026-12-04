"""Persistent Perception Node: keeps Camera + YOLOE + MediaPipe Hands warm in one process.

Why this exists:
  - Previously, opening `--camera zed` locked USB in one script, `ObjectLocator` reloaded YOLOE
    weights on every `get_objects()` call, and gesture detection vs. object detection opened
    separate camera streams or windows.
  - `PerceptionNode` opens the camera ONCE, loads YOLOE (`ObjectLocator`) and MediaPipe
    (`HandDetector` + `PoseHold`) ONCE, displays a single unified HUD window (showing both
    3D object detections/footprints and hand gesture rings/pointing), and exposes:
      * RPC `vision/scan_objects`      -> grabs & stabilizes frames, publishes `vision/objects`, returns `[SeenObject.to_dict(), ...]`
      * RPC `vision/set_tracked_objects` -> updates tracked object poses/footprints + prompt shown on the HUD
      * Topic `vision/objects`         -> latest `[SeenObject.to_dict(), ...]`
      * Topic `vision/gestures`        -> held gesture events `{"pose": ..., "xy": [x, y] | None, "tip": [u, v], "ts": ...}`
      * Topic `vision/hands`           -> live hand state `{"palm_y": ..., "hand_size": ..., "pose": ..., "hover_xy": ..., "ts": ...}`
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ipc.bus import Bus, connect_bus
from vision.api import ObjectLocator, SeenObject, save_json

TOPIC_OBJECTS = "vision/objects"
TOPIC_GESTURES = "vision/gestures"
TOPIC_HANDS = "vision/hands"
TOPIC_TASK_OBJECTS = "task/tracked_objects"
TOPIC_TASK_PROMPT = "task/prompt"

SERVICE_SCAN_OBJECTS = "vision/scan_objects"
SERVICE_SET_TRACKED = "vision/set_tracked_objects"


class _LockedCameraProxy:
    """Thread-safe wrapper around an open camera so `ObjectLocator` and the live gesture loop can share it."""

    def __init__(self, cam: Any, lock: threading.Lock) -> None:
        self._cam = cam
        self._lock = lock

    @property
    def K(self):
        return getattr(self._cam, "K", None)

    @property
    def stamp(self):
        return getattr(self._cam, "stamp", None)

    @property
    def is_fairino_sim(self) -> bool:
        return bool(getattr(self._cam, "is_fairino_sim", False))

    @property
    def last_detections(self):
        return getattr(self._cam, "last_detections", [])

    def read(self):
        with self._lock:
            return self._cam.read()

    def read_depth(self):
        with self._lock:
            return self._cam.read_depth() if hasattr(self._cam, "read_depth") else None

    def close(self) -> None:
        with self._lock:
            self._cam.close()


class PerceptionNode:
    """Unified camera + object locator + hand gesture detector serving the IPC bus."""

    def __init__(
        self,
        bus: Bus,
        *,
        camera_spec: str = "zed",
        calib_path: str | Path | None = None,
        hand_calib_path: str | Path | None = None,
        seg: str = "yoloe",
        conf: float = 0.35,
        frames: int = 3,
        workspace: tuple[tuple[float, float], tuple[float, float]] = ((-0.8, 1.0), (-1.0, 0.8)),
        roi: Any = "auto",
        enable_objects: bool = True,
        enable_hands: bool = True,
        mirror: bool | None = None,
        hold_time: float = 0.8,
        show: bool = True,
        cam: Any = None,
        locator: Any = None,
        hand_det: Any = None,
        table_calib: Any = None,
        hand_calib: Any = None,
        live: bool = True,
        live_hz: float = 3.0,
    ) -> None:
        from vision.calibration import DEFAULT_CALIB as DEFAULT_TABLE_CALIB, TableCalibration
        from vision.camera import open_camera, supports_depth
        from vision.roi import load_optional_roi, parse_roi

        self.bus = bus
        self.camera_spec = camera_spec
        self.workspace = workspace
        self.frames = max(1, int(frames))
        self.show = show
        self.mirror = (not str(camera_spec).startswith("zed")) if mirror is None else bool(mirror)
        self._cam_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._own_cam = cam is None

        raw_cam = open_camera(camera_spec) if cam is None else cam
        self._is_sim_cam = bool(getattr(raw_cam, "is_fairino_sim", False))
        if mirror is None and self._is_sim_cam:
            self.mirror = False
        self.cam = _LockedCameraProxy(raw_cam, self._cam_lock)
        self._has_depth = supports_depth(raw_cam)
        if roi == "auto":
            self.roi = None if self._is_sim_cam else load_optional_roi()
        else:
            self.roi = parse_roi(roi)

        # Load table calibration and/or hand-point homography calibration
        self.table_calib = table_calib
        self.hand_calib = hand_calib
        if self._is_sim_cam and self.table_calib is None:
            from sim.fairino.sim_objects import SIM_CAM_H, SIM_CAM_W, default_table_z, sim_camera_extrinsics

            tz = default_table_z()
            self.table_calib = TableCalibration(
                H=np.eye(3).tolist(),
                image_size=(SIM_CAM_W, SIM_CAM_H),
                rms_error_mm=0.0,
                n_points=4,
                table_z=tz,
                T_base_cam=sim_camera_extrinsics(tz).tolist(),
            )
        if self.table_calib is None and self.hand_calib is None:
            t_path = Path(calib_path or DEFAULT_TABLE_CALIB)
            if t_path.exists():
                self.table_calib = TableCalibration.load(t_path)
            if hand_calib_path is not None:
                from vision.hand_point import HandPointCalibration

                self.hand_calib = HandPointCalibration.load(hand_calib_path)
            elif self.table_calib is None:
                from vision.hand_point import DEFAULT_FILE, HandPointCalibration

                if DEFAULT_FILE.exists():
                    self.hand_calib = HandPointCalibration.load(DEFAULT_FILE)

        # Keep ObjectLocator (and YOLOE weights) warm in memory (ROI applies to objects only, never hands/gestures)
        self.locator: ObjectLocator | None = locator
        if self.locator is None and enable_objects and self.table_calib is not None:
            seg_kw = {"conf": conf} if seg == "yoloe" else None
            self.locator = ObjectLocator(
                self.cam,
                calib=self.table_calib,
                seg=seg,
                seg_kw=seg_kw,
                frames=self.frames,
                workspace=self.workspace,
                roi=self.roi,
            )

        # Live view of what a scan would see: same ObjectLocator.detect + tracking, in the background at ~live_hz
        self._live = None
        self._live_dets: list = []
        self._live_frame: tuple | None = None
        self._live_stop = threading.Event()
        self._live_thread: threading.Thread | None = None
        if live and self.locator is not None and hasattr(self.locator, "detect"):
            from vision.live import LiveDetector

            self._live = LiveDetector(self.locator)
            self._live_period = 1.0 / max(float(live_hz), 0.2)
            self._live_thread = threading.Thread(target=self._live_loop, daemon=True, name="perception-live")
            self._live_thread.start()

        # Keep MediaPipe HandDetector + PoseHold warm in memory
        self.hand_det = hand_det
        self.hold = None
        if enable_hands:
            from vision.gestures import PoseHold

            self.hold = PoseHold(hold_time=hold_time)
            if self.hand_det is None:
                try:
                    from vision.hands import HandDetector

                    self.hand_det = HandDetector(num_hands=2, min_confidence=0.5, mirrored=self.mirror, roi=self.roi)
                except Exception as exc:
                    print(f"[perception_node] HandDetector unavailable ({exc}); continuing without hands.")
                    self.hand_det = None

        # Overlay state updated by scans or task state machine
        self._prompt = "Perception node active (s = scan objects, q = quit)"
        self._tracked_poses: dict[str, dict[str, Any]] = {}
        self._tracked_footprints: dict[str, np.ndarray] = {}
        self._tracked_table_z: float = float(getattr(self.table_calib, "table_z", 0.0) or 0.0)
        self._win = "GetAGrip Perception HUD (s: scan, r: roi, m: mirror, q: quit)"
        self._consecutive_read_errors = 0

        # Register bus services & subscriptions
        self.bus.register_service(SERVICE_SCAN_OBJECTS, self._rpc_scan_objects)
        self.bus.register_service(SERVICE_SET_TRACKED, self._rpc_set_tracked)
        self.bus.subscribe(TOPIC_TASK_OBJECTS, self._on_task_objects)
        self.bus.subscribe(TOPIC_TASK_PROMPT, self._on_task_prompt)

    def _live_loop(self) -> None:
        """Background detection on the newest frame (never blocks the HUD / gesture loop; errors don't kill it)."""
        last_err, seen = "", None
        while not self._live_stop.is_set():
            with self._state_lock:
                fr = self._live_frame
            if fr is None or fr is seen:
                self._live_stop.wait(0.05)
                continue
            seen = fr
            img, depth, K = fr
            t0 = time.monotonic()
            try:
                dets = self._live.update(img, depth, K)
                with self._state_lock:
                    self._live_dets = dets
            except Exception as exc:
                if str(exc) != last_err:
                    last_err = str(exc)
                    print(f"[perception_node] live detection error: {exc}")
            self._live_stop.wait(max(0.0, self._live_period - (time.monotonic() - t0)))

    def close(self) -> None:
        self._live_stop.set()
        if self.hand_det is not None and hasattr(self.hand_det, "close"):
            try:
                self.hand_det.close()
            except Exception:
                pass
        if self._own_cam:
            try:
                self.cam.close()
            except Exception:
                pass
        if self.show:
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:
                pass

    def __enter__(self) -> "PerceptionNode":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- RPC & Topic Handlers --------------------------------------------------------------
    def _on_task_prompt(self, data: Any) -> None:
        if isinstance(data, dict) and "prompt" in data:
            with self._state_lock:
                self._prompt = str(data["prompt"])
        elif isinstance(data, str):
            with self._state_lock:
                self._prompt = data

    def _on_task_objects(self, data: Any) -> None:
        if isinstance(data, dict):
            self._update_tracked(data)

    def _rpc_set_tracked(self, params: dict[str, Any] | None) -> dict[str, Any]:
        if isinstance(params, dict):
            self._update_tracked(params)
        return {"ok": True}

    def _update_tracked(self, data: dict[str, Any]) -> None:
        with self._state_lock:
            if "prompt" in data and data["prompt"] is not None:
                self._prompt = str(data["prompt"])
            if "table_z" in data and data["table_z"] is not None:
                self._tracked_table_z = float(data["table_z"])
            if "poses" in data and isinstance(data["poses"], dict):
                self._tracked_poses = dict(data["poses"])
            if "footprints" in data and isinstance(data["footprints"], dict):
                self._tracked_footprints = {
                    k: np.asarray(v, dtype=float).reshape(-1, 2)
                    for k, v in data["footprints"].items()
                }

    def scan_objects(self, frames: int | None = None, labels: tuple[str, ...] | None = None) -> list[SeenObject]:
        """Run object localization using the warm `ObjectLocator` and publish to `vision/objects`."""
        if self.locator is None:
            raise RuntimeError("ObjectLocator is not initialized on this perception node (check table calibration).")
        objs = self.locator.get_objects(labels=labels, frames=frames or self.frames)
        payload = [o.to_dict() for o in objs]
        self.bus.publish(TOPIC_OBJECTS, payload)
        try:
            save_json(objs)
        except Exception:
            pass

        # Update HUD overlay with freshly detected objects
        poses: dict[str, dict[str, Any]] = {}
        fps: dict[str, list[list[float]]] = {}
        for o in objs:
            if o.label not in poses:
                x, y, _ = o.position
                poses[o.label] = {"x": float(x), "y": float(y), "yaw": o.yaw}
                if len(o.footprint) >= 3:
                    fps[o.label] = o.footprint.tolist()
        self._update_tracked({
            "poses": poses,
            "footprints": fps,
            "table_z": float(objs[0].table_z) if objs else self._tracked_table_z,
        })
        return objs

    def _rpc_scan_objects(self, params: dict[str, Any] | None) -> list[dict[str, Any]]:
        params = params or {}
        frames = params.get("frames")
        labels = tuple(params["labels"]) if params.get("labels") else None
        objs = self.scan_objects(frames=frames, labels=labels)
        return [o.to_dict() for o in objs]

    # -- Coordinate Mapping & Frame Processing ---------------------------------------------
    def map_tip_to_table_xy(self, tip_uv, img_shape, depth=None) -> tuple[float, float] | None:
        """Convert (potentially mirrored) fingertip pixel coordinates into calibrated table XY [m]."""
        u, v = float(tip_uv[0]), float(tip_uv[1])
        if self.mirror:
            u = float(img_shape[1] - 1) - u
        if self.table_calib is not None and getattr(self.table_calib, "T_base_cam", None) is not None:
            from vision.hand_point import pixel_to_robot_3d

            xyz, _ = pixel_to_robot_3d((u, v), depth, self.cam.K, self.table_calib)
            if self.workspace is not None:
                (x0, x1), (y0, y1) = self.workspace
                if not (x0 <= xyz[0] <= x1 and y0 <= xyz[1] <= y1):
                    return None
            return (float(xyz[0]), float(xyz[1]))
        if self.hand_calib is not None and self.hand_calib.ready:
            xy = self.hand_calib.pixel_to_robot((u, v))[:2]
            if not self.hand_calib.inside(xy):
                return None
            return (float(xy[0]), float(xy[1]))
        return None

    def step_once(self) -> bool:
        """Grab one frame, update hand/gesture tracking, publish events, and render HUD. Returns False on quit."""
        import cv2

        try:
            img = self.cam.read()
            depth_raw = self.cam.read_depth() if self._has_depth else None
        except Exception as exc:
            self._consecutive_read_errors += 1
            print(f"[perception_node] camera read error ({self._consecutive_read_errors}): {exc}")
            if self._consecutive_read_errors >= 25:
                return False
            time.sleep(0.1)
            return True
        self._consecutive_read_errors = 0
        if self._live is not None and (depth_raw is not None or self._is_sim_cam):
            with self._state_lock:
                self._live_frame = (img, depth_raw, self.cam.K)  # unmirrored: detection works in camera coordinates
        depth_disp = cv2.flip(depth_raw, 1) if (self.mirror and depth_raw is not None) else depth_raw
        if self.mirror:
            img = cv2.flip(img, 1)

        t = time.perf_counter()
        now = time.time()
        hands = []
        ev = None
        if self.hand_det is not None and self.hold is not None:
            self.hand_det.mirrored = self.mirror
            hands = self.hand_det(img, t)
            ev = self.hold.update(hands, t)

        if hands:
            from vision.gestures import classify_pose

            best = max(hands, key=lambda x: x.score)
            palm_y = float(best.points[[0, 5, 9, 13, 17], 1].mean())
            hand_size = max(float(np.linalg.norm(best.points[0] - best.points[9])), 1.0)
            raw_pose = classify_pose(best)
            hover_xy = self.map_tip_to_table_xy(best.points[8], img.shape, depth=depth_raw) if raw_pose == "point" else None
            self.bus.publish(TOPIC_HANDS, {
                "palm_y": palm_y,
                "hand_size": hand_size,
                "pose": raw_pose,
                "hover_xy": list(hover_xy) if hover_xy is not None else None,
                "ts": now,
            })

        if ev is not None:
            xy = self.map_tip_to_table_xy(ev.tip, img.shape, depth=depth_raw) if ev.pose == "point" else None
            # Only publish 'point' if it mapped to a valid in-workspace XY (other poses don't need XY)
            if ev.pose != "point" or xy is not None:
                self.bus.publish(TOPIC_GESTURES, {
                    "pose": ev.pose,
                    "xy": list(xy) if xy is not None else None,
                    "tip": [float(ev.tip[0]), float(ev.tip[1])],
                    "ts": now,
                })

        if self.show:
            return self._render_hud(img, depth_raw, depth_disp, hands)
        return True

    def _render_hud(self, img: np.ndarray, depth_raw: np.ndarray | None, depth_disp: np.ndarray | None, hands: list) -> bool:
        import cv2
        from vision.gestures import classify_pose
        from vision.hands import draw_hands

        vis = draw_hands(img, hands, boxes=False, depth=depth_disp, K=self.cam.K) if hands else img.copy()
        if self.roi is not None:
            self.roi.draw(vis, mirrored=self.mirror)
        hb = self.hand_det.hand_box(vis.shape[:2]) if self.hand_det is not None and hasattr(self.hand_det, "hand_box") else None
        if hb is not None:
            cv2.rectangle(vis, (hb[0], hb[1]), (hb[2] - 1, hb[3] - 1), (0, 255, 120), 1, cv2.LINE_AA)
            cv2.putText(vis, "HAND ROI", (hb[0] + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 120), 1, cv2.LINE_AA)
        with self._state_lock:
            last = list(self._live_dets) if self._live is not None else []
        if self._live is None and self.locator is not None:
            last = list(getattr(self.locator, "last_detections", None) or [])  # no live thread: last scan
        if last and not self.mirror:  # masks + labels (+ chroma): the same pipeline and overlay as zed_live
            from vision.overlay import detections_to_segments, draw_segments

            vis = draw_segments(vis, detections_to_segments(last, vis.shape[:2]))
        with self._state_lock:
            poses = dict(self._tracked_poses)
            footprints = dict(self._tracked_footprints)
            table_z = self._tracked_table_z
            prompt = self._prompt

        K_cur = self.cam.K
        if (
            self.table_calib is not None
            and getattr(self.table_calib, "T_base_cam", None) is not None
            and K_cur is not None
            and not self.mirror
            and poses
        ):
            T_cb = np.linalg.inv(np.asarray(self.table_calib.T_base_cam, float))
            K_arr = np.asarray(K_cur, float)
            for lbl, p_dict in poses.items():
                fp = footprints.get(lbl)
                if fp is not None and len(fp) >= 3 and not last:  # masks already show the objects
                    pts_2d = []
                    for vx, vy in fp:
                        pc_fp = T_cb @ np.array([vx, vy, table_z, 1.0])
                        if pc_fp[2] > 0.05:
                            uv_fp = K_arr @ pc_fp[:3]
                            pts_2d.append([int(round(uv_fp[0] / uv_fp[2])), int(round(uv_fp[1] / uv_fp[2]))])
                    if len(pts_2d) >= 3:
                        cv2.polylines(vis, [np.array(pts_2d, dtype=np.int32)], True, (0, 200, 255), 2, cv2.LINE_AA)
                pc = T_cb @ np.array([float(p_dict["x"]), float(p_dict["y"]), table_z, 1.0])
                if pc[2] > 0.05:
                    uv = K_arr @ pc[:3]
                    u_p, v_p = int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))
                    cv2.circle(vis, (u_p, v_p), 5, (0, 255, 255), -1)
                    cv2.putText(vis, lbl, (u_p + 8, v_p - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

        for h in hands:
            p = classify_pose(h)
            if p:
                x0, y0, _, _ = h.bbox
                lbl_txt = p.upper()
                if p == "point" and poses:
                    hover_xy = self.map_tip_to_table_xy(h.points[8], img.shape, depth=depth_raw)
                    if hover_xy is not None:
                        best_lbl = min(
                            poses,
                            key=lambda k: float(np.hypot(poses[k]["x"] - hover_xy[0], poses[k]["y"] - hover_xy[1])),
                        )
                        if float(np.hypot(poses[best_lbl]["x"] - hover_xy[0], poses[best_lbl]["y"] - hover_xy[1])) <= 0.20:
                            lbl_txt += f" -> {best_lbl}"
                cv2.putText(vis, lbl_txt, (x0, max(24, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

        if self.hold is not None and self.hold.hand is not None and self.hold.progress > 0:
            c = tuple(int(v) for v in self.hold.hand.points[[0, 5, 9, 13, 17]].mean(axis=0))
            r = int(1.3 * max(abs(self.hold.hand.points[0] - self.hold.hand.points[9]).max(), 20))
            col = (0, 255, 0) if self.hold.progress >= 1 else (255, 255, 255)
            cv2.ellipse(vis, c, (r, r), -90, 0, 360 * self.hold.progress, col, 6, cv2.LINE_AA)

        cv2.rectangle(vis, (0, 0), (vis.shape[1], 44), (0, 0, 0), -1)
        cv2.putText(vis, prompt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(self._win, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return False
        if key == ord("m"):
            self.mirror = not self.mirror
        elif key == ord("r"):
            from vision.roi import DEFAULT_ROI, select_roi_interactive

            raw_img = cv2.flip(img, 1) if self.mirror else img
            new_roi = select_roi_interactive(raw_img)
            if new_roi is not None:
                self.roi = new_roi
                new_roi.save(DEFAULT_ROI)
                if self.locator is not None:
                    self.locator.set_roi(new_roi)
                    if self._live is not None:
                        self._live.reset()
                print(f"[perception_node] Updated object ROI -> {new_roi.rect} ({DEFAULT_ROI})")
        elif key == ord("s") and self.locator is not None:
            try:
                objs = self.scan_objects()
                print(f"[perception_node] Manual scan: {len(objs)} object(s): {[o.label for o in objs]}")
            except Exception as exc:
                print(f"[perception_node] Scan error: {exc}")
        return True


def main() -> None:
    p = argparse.ArgumentParser(description="Persistent Perception Node (ZED + YOLOE + MediaPipe Hands + HUD).")
    p.add_argument("--camera", default="zed", help="camera spec (default 'zed'; e.g. 'zed:wolf.local', '0')")
    p.add_argument("--calib", default=None, help="table calibration JSON (default vision/calib/table.json)")
    p.add_argument("--hand-calib", default=None, help="hand-point calibration JSON (default vision/calib/hand_point.json)")
    p.add_argument("--seg", default="yoloe", choices=("yoloe", "background"), help="object segmenter (default yoloe)")
    p.add_argument("--conf", type=float, default=0.35, help="YOLOE confidence threshold (default 0.35)")
    p.add_argument("--frames", type=int, default=3, help="frames to stabilize per object scan (default 3)")
    p.add_argument("--workspace", type=float, nargs=4, default=[-0.8, 0.8, -1.0, 0.8], metavar=("X0", "X1", "Y0", "Y1"))
    p.add_argument("--roi", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                   help="normalized (0..1) object-detection ROI rect (default: vision/calib/roi.json if present)")
    p.add_argument("--no-roi", action="store_true", help="disable image ROI filter for object detection")
    p.add_argument("--no-objects", action="store_true", help="skip loading YOLOE object locator")
    p.add_argument("--no-hands", action="store_true", help="skip loading MediaPipe hand detector")
    p.add_argument("--no-live", action="store_true", help="HUD shows only the last scan instead of live detections")
    p.add_argument("--live-hz", type=float, default=3.0, help="live detection rate for the HUD (default 3)")
    p.add_argument("--no-mirror", action="store_true", help="disable selfie mirroring on webcam")
    p.add_argument("--headless", action="store_true", help="do not open the OpenCV HUD window")
    p.add_argument("--scan-on-start", action="store_true", help="run an initial object scan immediately on startup")
    p.add_argument("--bus", default=None, help="bus address host:port (default 127.0.0.1:7667)")
    args = p.parse_args()

    x0, x1, y0, y1 = args.workspace
    mirror = False if args.no_mirror else (not str(args.camera).startswith("zed"))
    roi_arg: Any = False if args.no_roi else (tuple(args.roi) if args.roi is not None else "auto")
    with connect_bus(args.bus, name="perception_node") as bus:
        with PerceptionNode(
            bus,
            camera_spec=args.camera,
            calib_path=args.calib,
            hand_calib_path=args.hand_calib,
            seg=args.seg,
            conf=args.conf,
            frames=args.frames,
            workspace=((x0, x1), (y0, y1)),
            roi=roi_arg,
            enable_objects=not args.no_objects,
            enable_hands=not args.no_hands,
            mirror=mirror,
            show=not args.headless,
            live=not args.no_live,
            live_hz=args.live_hz,
        ) as node:
            print(
                f"[perception_node] Ready on camera={args.camera!r} "
                f"(objects={'on' if node.locator else 'off'}, hands={'on' if node.hand_det else 'off'})"
            )
            if args.scan_on_start and node.locator is not None:
                objs = node.scan_objects()
                print(f"[perception_node] Initial scan found {len(objs)} object(s): {[o.label for o in objs]}")
            try:
                while node.step_once():
                    pass
            except KeyboardInterrupt:
                print("\n[perception_node] Stopped.")


if __name__ == "__main__":
    main()
