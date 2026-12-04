"""Perception clients for task pipelines: BusPerceptionClient, VisionGestureSource, and Terminal fallback.

Supports three interchangeable modes behind one interface:
  1. `BusPerceptionClient`: attaches to a running `perception_node` over the IPC bus in < 2 ms
     (zero camera lock conflict, zero YOLOE / MediaPipe reload).
  2. `VisionGestureSource`: in-process MediaPipe + `GestureFlow` dialogue + camera stream
     (for standalone runs, `--sim` webcam testing with `allow_uncalibrated`, and unit tests).
  3. `TerminalGesturePlaceholder`: keyboard prompts when running without a gesture camera.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

from ipc.bus import Bus, connect_bus
from vision.api import SeenObject
from vision.node import (
    SERVICE_SCAN_OBJECTS,
    SERVICE_SET_TRACKED,
    TOPIC_GESTURES,
    TOPIC_HANDS,
    TOPIC_OBJECTS,
    TOPIC_TASK_OBJECTS,
    TOPIC_TASK_PROMPT,
)


@dataclass(frozen=True)
class GestureEvent:
    """One recognized hand gesture from the gesture detector."""

    kind: Literal["thumbs_up", "point", "triple_tap"]
    xy: tuple[float, float] | None = None  # table XY [m] in robot base frame (for point / triple_tap)


class TerminalGesturePlaceholder:
    """Terminal input gesture source (used when neither `--bus` nor `--gesture-camera` is active)."""

    def wait_for_open_palm(self, prompt: str = "Waiting for OPEN PALM [press Enter to trigger]: ") -> None:
        input(prompt)

    def sample_hand_y(self) -> tuple[float, float] | None:
        return None

    def wait_for_thumbs_up(self, prompt: str = "Waiting for THUMBS UP [press Enter to trigger]: ") -> None:
        input(prompt)

    def wait_for_gesture(self) -> GestureEvent:
        while True:
            raw = input("Waiting for gesture — enter 't' (thumbs up) or 'x y' (point XY in metres): ").strip().lower()
            if raw in ("t", "thumbs", "thumbs_up", "up", ""):
                return GestureEvent(kind="thumbs_up")
            parts = raw.replace(",", " ").split()
            if len(parts) == 2:
                try:
                    return GestureEvent(kind="point", xy=(float(parts[0]), float(parts[1])))
                except ValueError:
                    pass
            print("  Invalid input. Type 't' for thumbs up, or two numbers like '0.05 -0.50' for a table XY.")

    def wait_for_drop_xy(self, prompt: str = "Waiting for drop POINT — enter 'x y' [m] (or 'c' to cancel): ",
                         label: str | None = None) -> tuple[float, float] | None:
        while True:
            raw = input(prompt).strip().lower()
            if raw in ("c", "cancel"):
                return None
            parts = raw.replace(",", " ").split()
            if len(parts) == 2:
                try:
                    return (float(parts[0]), float(parts[1]))
                except ValueError:
                    pass
            print("  Invalid input. Enter two numbers in metres, e.g. '0.15 -0.45', or 'c' to cancel.")

    def wait_for_triple_tap(self, prompt: str = "Waiting for drop POINT — enter 'x y' [m]: ") -> tuple[float, float] | None:
        return self.wait_for_drop_xy(prompt)


def _call_hook(fn) -> None:
    """Run an arm hook (on_wake / on_idle); a failing move is reported, the dialogue keeps going."""
    if fn is None:
        return
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        print(f"  [Gesture] arm move failed: {exc}")


class BusPerceptionClient:
    """Gesture & object client backed by the persistent `perception_node` on the IPC bus."""

    def __init__(self, bus: Bus | None = None, *, frames: int = 3, scan_timeout: float = 20.0) -> None:
        self._own_bus = bus is None
        self.bus = connect_bus(name="perception-client") if bus is None else bus
        self.frames = max(1, int(frames))
        self.scan_timeout = scan_timeout
        self._last_hands: dict[str, Any] | None = self.bus.get_latest(TOPIC_HANDS)
        # Arm hooks for the palm dialogue (set by table_demo AFTER the handshake): on_wake = open palm seen
        # (arm to the listen pose), on_idle = back to idle (arm to its start pose). None = old behaviour.
        self.on_wake = self.on_idle = None
        self.listen_timeout = 6.0
        self.bus.subscribe(TOPIC_HANDS, self._on_hands)

    def _on_hands(self, data: dict[str, Any]) -> None:
        if isinstance(data, dict):
            self._last_hands = data

    def close(self) -> None:
        if self._own_bus:
            self.bus.close()

    def __enter__(self) -> "BusPerceptionClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _set_prompt(self, prompt: str) -> None:
        print(f"  [Gesture/Bus] {prompt}")
        try:
            self.bus.publish(TOPIC_TASK_PROMPT, {"prompt": prompt})
        except Exception:
            pass

    def get_objects(self, frames: int | None = None) -> list[SeenObject]:
        """Request a fresh stabilized object scan from `perception_node` (or fall back to latched objects)."""
        if self.bus.has_service(SERVICE_SCAN_OBJECTS):
            raw = self.bus.call(
                SERVICE_SCAN_OBJECTS,
                {"frames": frames or self.frames},
                timeout=self.scan_timeout,
            )
            return [SeenObject.from_dict(d) for d in (raw or [])]
        latched = self.bus.get_latest(TOPIC_OBJECTS)
        if latched:
            return [SeenObject.from_dict(d) for d in latched]
        raise RuntimeError(
            "No `vision/scan_objects` service or latched `vision/objects` on the bus. "
            "Start `uv run python scripts/perception_node.py` first."
        )

    def set_objects(
        self,
        poses: dict[str, Any],
        table_z: float = 0.0,
        footprints: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Push tracked object positions and footprints to `perception_node`'s HUD overlay."""
        payload = {
            "poses": {
                k: {"x": float(v.x), "y": float(v.y), "yaw": getattr(v, "yaw", None)}
                for k, v in poses.items()
            },
            "table_z": float(table_z),
            "footprints": {
                k: np.asarray(fp, float).reshape(-1, 2).tolist()
                for k, fp in (footprints or {}).items()
            },
        }
        try:
            self.bus.publish(TOPIC_TASK_OBJECTS, payload)
            if self.bus.has_service(SERVICE_SET_TRACKED):
                self.bus.call(SERVICE_SET_TRACKED, payload, timeout=2.0)
        except Exception:
            pass

    def wait_for_open_palm(self) -> None:
        self._set_prompt("Show OPEN PALM for handshake")
        self.bus.wait_for(TOPIC_GESTURES, lambda d: isinstance(d, dict) and d.get("pose") == "open_palm")

    def sample_hand_y(self) -> tuple[float, float] | None:
        now = time.time()
        h = self._last_hands
        if not (isinstance(h, dict) and "palm_y" in h and "hand_size" in h and (now - float(h.get("ts", 0.0))) <= 0.5):
            h = self.bus.get_latest(TOPIC_HANDS, max_age=0.5)
        if not isinstance(h, dict) or "palm_y" not in h or "hand_size" not in h:
            return None
        if (now - float(h.get("ts", 0.0))) > 0.5:
            return None
        return float(h["palm_y"]), float(h["hand_size"])

    def _wait_pose(self, poses: tuple[str, ...], timeout: float | None = None) -> dict | None:
        try:
            return self.bus.wait_for(TOPIC_GESTURES, lambda m: isinstance(m, dict) and m.get("pose") in poses,
                                     timeout=timeout)
        except TimeoutError:
            return None

    def _palm_dialogue(self, idle_prompt: str, listen_prompt: str, poses: tuple[str, ...]) -> dict:
        """idle (arm home) -> OPEN PALM -> arm to listen pose -> one of ``poses`` (returned) or THUMBS DOWN /
        timeout -> idle again."""
        while True:
            _call_hook(self.on_idle)
            self._set_prompt(idle_prompt)
            self._wait_pose(("open_palm",))
            _call_hook(self.on_wake)
            self._set_prompt(listen_prompt)
            d = self._wait_pose(poses + ("thumbs_down",), timeout=self.listen_timeout)
            if d is not None and d.get("pose") in poses:
                return d
            print("  [Gesture] Cancelled / timed out -> back to idle (show OPEN PALM to wake).")

    def wait_for_thumbs_up(self) -> None:
        if self.on_wake is not None or self.on_idle is not None:
            self._palm_dialogue("Show OPEN PALM to wake me", "THUMBS UP: start   THUMBS DOWN: cancel", ("thumbs_up",))
            return
        self._set_prompt("Show THUMBS UP to start demo")
        self.bus.wait_for(TOPIC_GESTURES, lambda d: isinstance(d, dict) and d.get("pose") == "thumbs_up")

    def wait_for_gesture(self) -> GestureEvent:
        if self.on_wake is not None or self.on_idle is not None:
            while True:
                d = self._palm_dialogue("Show OPEN PALM to wake me",
                                        "THUMBS UP: clean up   POINT: pick an item   THUMBS DOWN: cancel",
                                        ("thumbs_up", "point"))
                if d.get("pose") == "thumbs_up":
                    return GestureEvent(kind="thumbs_up")
                xy = d.get("xy")
                if isinstance(xy, (list, tuple)) and len(xy) >= 2:
                    return GestureEvent(kind="point", xy=(float(xy[0]), float(xy[1])))
        self._set_prompt("POINT at item to move, or THUMBS UP to clean up")
        while True:
            d = self.bus.wait_for(
                TOPIC_GESTURES,
                lambda m: isinstance(m, dict) and m.get("pose") in ("thumbs_up", "point"),
            )
            if d.get("pose") == "thumbs_up":
                return GestureEvent(kind="thumbs_up")
            xy = d.get("xy")
            if isinstance(xy, (list, tuple)) and len(xy) >= 2:
                return GestureEvent(kind="point", xy=(float(xy[0]), float(xy[1])))

    def wait_for_drop_xy(self, label: str | None = None, timeout: float = 20.0) -> tuple[float, float] | None:
        """POINT the destination -> THUMBS UP confirms (POINT again = other spot). THUMBS DOWN / OPEN PALM /
        ``timeout`` s without a gesture = cancel (None)."""
        what = f"{label}: " if label else ""
        self._set_prompt(f"{what}POINT where it should go   THUMBS DOWN: cancel")
        xy = None
        while True:
            want = ("point", "thumbs_down", "open_palm") + (("thumbs_up",) if xy is not None else ())
            d = self._wait_pose(want, timeout=timeout)
            if d is None or d.get("pose") in ("thumbs_down", "open_palm"):
                return None
            if d.get("pose") == "thumbs_up":
                return xy
            p = d.get("xy")
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                xy = (float(p[0]), float(p[1]))
                print(f"  [Gesture/Bus] destination ({xy[0]:+.3f}, {xy[1]:+.3f}) -> THUMBS UP to move {label or 'it'}")
                self._set_prompt(f"{what}THUMBS UP: move it there   POINT: other spot   THUMBS DOWN: cancel")

    def wait_for_triple_tap(self) -> tuple[float, float] | None:
        return self.wait_for_drop_xy()


class VisionGestureSource:
    """In-process gesture source using MediaPipe hands, `GestureFlow` dialogue, and 3D/table-plane pointing."""

    def __init__(
        self,
        camera_spec: str = "zed",
        hand_calib_path: str | Path | None = None,
        *,
        table_calib_path: str | Path | None = None,
        table_calib=None,
        workspace: tuple[tuple[float, float], tuple[float, float]] | None = ((-0.8, 1.0), (-1.0, 0.8)),
        mirror: bool = True,
        hold_time: float = 0.8,
        show: bool = True,
        timeout: float = 15.0,
        allow_uncalibrated: bool = False,
        cam=None,
        det=None,
        calib=None,
        find_closest_fn: Callable | None = None,
    ) -> None:
        from tasks.gesture_flow import GestureFlow
        from vision.calibration import DEFAULT_CALIB as DEFAULT_TABLE_CALIB, TableCalibration
        from vision.camera import open_camera, supports_depth
        from vision.gestures import PoseHold
        from vision.hand_point import DEFAULT_FILE, HandPointCalibration
        from vision.hands import HandDetector

        self._own_cam = cam is None
        self._own_det = det is None
        cam_kw = {"timeout": timeout} if isinstance(camera_spec, str) and camera_spec.startswith("zed:") else {}
        self.cam = open_camera(camera_spec, **cam_kw) if cam is None else cam
        self.calib = calib
        self.table_calib = table_calib
        self.workspace = workspace
        self._sim_table_bounds = ((-0.25, 0.25), (-0.55, -0.32))
        self._find_closest_fn = find_closest_fn
        try:
            if self.calib is None and self.table_calib is None:
                if hand_calib_path is not None:
                    self.calib = HandPointCalibration.load(hand_calib_path)
                else:
                    t_path = Path(table_calib_path or DEFAULT_TABLE_CALIB)
                    if t_path.exists() and (supports_depth(self.cam) or not DEFAULT_FILE.exists()):
                        self.table_calib = TableCalibration.load(t_path)
                    elif DEFAULT_FILE.exists():
                        self.calib = HandPointCalibration.load(DEFAULT_FILE)
                    elif t_path.exists():
                        self.table_calib = TableCalibration.load(t_path)
                    elif allow_uncalibrated:
                        print(
                            "  [Gesture] No table/hand calibration found — mapping webcam fingertip onto "
                            "simulated table area x=[-0.25..+0.25], y=[-0.55..-0.32] m."
                        )
                    else:
                        raise FileNotFoundError(
                            f"No calibration found at {t_path} or {DEFAULT_FILE}. "
                            "Run scripts/calibrate_touch.py or scripts/hand_point.py calibrate."
                        )
            if self.calib is not None and not self.calib.ready:
                raise ValueError(
                    f"Hand-point calibration {hand_calib_path or DEFAULT_FILE} needs >= 4 points. "
                    "Run: uv run python scripts/hand_point.py calibrate"
                )
        except Exception:
            if self._own_cam:
                self.cam.close()
            raise
        if det is None:
            from vision.roi import load_optional_roi
            hand_roi = load_optional_roi() if str(camera_spec).startswith("zed") else None  # ROI is ZED-only
            det = HandDetector(num_hands=2, min_confidence=0.5, mirrored=mirror, roi=hand_roi)
        self.det = det
        self.hold = PoseHold(hold_time=hold_time)
        self.flow = GestureFlow()
        self.on_wake = self.on_idle = None  # arm hooks, see BusPerceptionClient
        self._awake = False
        self.mirror = mirror
        self.show = show
        self._win = "table_demo gestures (q/Esc to quit)"
        self._preview_poses: dict[str, Any] = {}
        self._preview_footprints: dict[str, np.ndarray] = {}
        self._preview_table_z: float = 0.0

    def set_objects(
        self,
        poses: dict[str, Any],
        table_z: float = 0.0,
        footprints: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Update tracked objects for live camera overlay and hovered-target preview."""
        self._preview_poses = dict(poses)
        self._preview_table_z = float(table_z)
        if footprints is not None:
            self._preview_footprints = {k: np.asarray(v, float).copy() for k, v in footprints.items()}

    def __enter__(self) -> "VisionGestureSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._own_det:
            self.det.close()
        if self._own_cam:
            self.cam.close()
        if self.show:
            import cv2

            cv2.destroyAllWindows()

    def _map_tip_to_table_xy(self, tip_uv, img_shape, depth=None) -> tuple[float, float] | None:
        """Convert (potentially mirrored) fingertip pixel coordinates into calibrated table XY [m]."""
        u, v = float(tip_uv[0]), float(tip_uv[1])
        if self.mirror:
            u = float(img_shape[1] - 1) - u
        if self.table_calib is not None:
            from vision.hand_point import pixel_to_robot_3d

            xyz, _ = pixel_to_robot_3d((u, v), depth, getattr(self.cam, "K", None), self.table_calib)
            if self.workspace is not None:
                (x0, x1), (y0, y1) = self.workspace
                if not (x0 <= xyz[0] <= x1 and y0 <= xyz[1] <= y1):
                    print(f"  [Gesture] Pointed spot ({xyz[0]:+.3f}, {xyz[1]:+.3f}) m is outside workspace — ignored.")
                    return None
            return (float(xyz[0]), float(xyz[1]))
        if self.calib is None:
            # Uncalibrated webcam fallback (for SIM testing before table.json / hand_point.json exist)
            h, w = float(img_shape[0]), float(img_shape[1])
            nx = float(np.clip(float(tip_uv[0]) / max(w, 1.0), 0.0, 1.0))
            ny = float(np.clip(float(tip_uv[1]) / max(h, 1.0), 0.0, 1.0))
            (x0, x1), (y0, y1) = self._sim_table_bounds
            return (x0 + nx * (x1 - x0), y0 + ny * (y1 - y0))
        xy = self.calib.pixel_to_robot((u, v))[:2]
        if not self.calib.inside(xy):
            print(f"  [Gesture] Pointed spot ({xy[0]:+.3f}, {xy[1]:+.3f}) m is outside calibrated area — ignored.")
            return None
        return (float(xy[0]), float(xy[1]))

    def _step_dialogue(self, want_actions: set[str]):
        """Drive ``tasks.gesture_flow.GestureFlow`` (OPEN PALM wake -> THUMBS UP / POINT -> confirm)."""
        import cv2

        from vision.camera import supports_depth
        from vision.gestures import classify_pose
        from vision.hands import draw_hands

        state_colors = {
            "idle": (160, 160, 160),
            "listening": (255, 200, 0),
            "target": (255, 120, 0),
            "confirm": (0, 200, 255),
            "busy": (0, 220, 0),
        }
        last_prompt = None
        while True:
            prompt = f"[{self.flow.state.upper()}] {self.flow.prompt}"
            if prompt != last_prompt:
                print(f"  [Gesture] {prompt}")
                last_prompt = prompt
            try:
                img = self.cam.read()
            except Exception as e:
                print(f"  [Gesture] camera read error: {e}")
                time.sleep(0.2)
                continue
            depth_raw = self.cam.read_depth() if supports_depth(self.cam) else None
            depth_disp = cv2.flip(depth_raw, 1) if (self.mirror and depth_raw is not None) else depth_raw
            if self.mirror:
                img = cv2.flip(img, 1)
            self.det.mirrored = self.mirror
            t = time.perf_counter()
            hands = self.det(img, t)
            ev = self.hold.update(hands, t)
            actions = self.flow.update(ev, t)

            if self.show:
                vis = draw_hands(img, hands, boxes=False, depth=depth_disp, K=getattr(self.cam, "K", None))
                K_cur = getattr(self.cam, "K", None)
                if (
                    self.table_calib is not None
                    and getattr(self.table_calib, "T_base_cam", None) is not None
                    and K_cur is not None
                    and not self.mirror
                    and self._preview_poses
                ):
                    T_cb = np.linalg.inv(np.asarray(self.table_calib.T_base_cam, float))
                    K_arr = np.asarray(K_cur, float)
                    for lbl, pose in self._preview_poses.items():
                        pc = T_cb @ np.array([pose.x, pose.y, self._preview_table_z, 1.0])
                        if pc[2] > 0.05:
                            uv = (K_arr @ pc[:3])
                            u_p, v_p = int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))
                            cv2.circle(vis, (u_p, v_p), 5, (0, 255, 255), -1)
                            cv2.putText(vis, lbl, (u_p + 8, v_p - 8),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                for h in hands:
                    p = classify_pose(h)
                    if p:
                        x0, y0, _, _ = h.bbox
                        lbl_txt = p.upper()
                        if p == "point" and self._preview_poses:
                            hover_xy = self._map_tip_to_table_xy(h.points[8], img.shape, depth=depth_raw)
                            if hover_xy is not None:
                                fn = self._find_closest_fn
                                if fn is None:
                                    from tasks.table_demo import find_closest_object as fn
                                m = fn(
                                    hover_xy, self._preview_poses,
                                    footprints=self._preview_footprints, max_dist_m=0.20,
                                )
                                if m is not None:
                                    lbl_txt += f" -> {m}"
                        cv2.putText(vis, lbl_txt, (x0, max(24, y0 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                if self.hold.hand is not None and self.hold.progress > 0:
                    c = tuple(int(v) for v in self.hold.hand.points[[0, 5, 9, 13, 17]].mean(axis=0))
                    r = int(1.3 * max(abs(self.hold.hand.points[0] - self.hold.hand.points[9]).max(), 20))
                    col = (0, 255, 0) if self.hold.progress >= 1 else (255, 255, 255)
                    cv2.ellipse(vis, c, (r, r), -90, 0, 360 * self.hold.progress, col, 6, cv2.LINE_AA)
                bar_col = state_colors.get(self.flow.state, (255, 255, 255))
                cv2.rectangle(vis, (0, 0), (vis.shape[1], 48), (0, 0, 0), -1)
                cv2.putText(vis, f"[{self.flow.state.upper()}] {self.flow.prompt}", (12, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, bar_col, 2, cv2.LINE_AA)
                cv2.imshow(self._win, vis)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    raise KeyboardInterrupt("Aborted from gesture window.")

            for action in actions:
                if action[0] == "nod":
                    print("  [Gesture] Awake! Show THUMBS UP or POINT (THUMBS DOWN to cancel).")
                    if self.on_wake is not None:
                        _call_hook(self.on_wake)
                        self.flow._go("listening", time.perf_counter())  # listen timeout starts after the move
                        self._awake = True
                elif action[0] == "hover":
                    print(f"  [Gesture] Point locked ({self.flow.state} state).")
                elif action[0] == "cancel":
                    print("  [Gesture] Cancelled / timed out -> back to idle (show OPEN PALM to wake).")
                    if self._awake:  # only after a palm wake (not when a drop is cancelled while holding)
                        self._awake = False
                        _call_hook(self.on_idle)
                if action[0] in want_actions:
                    return action, img.shape, depth_raw

    def wait_for_open_palm(self) -> None:
        self.flow._go("idle", time.perf_counter())
        self._step_dialogue({"nod"})
        self.flow._go("idle", time.perf_counter())

    def sample_hand_y(self) -> tuple[float, float] | None:
        """Read one frame and return ``(palm_y_px, hand_size_px)`` for simulated handshake tracking."""
        import cv2

        try:
            img = self.cam.read()
        except Exception:
            return None
        if self.mirror:
            img = cv2.flip(img, 1)
        self.det.mirrored = self.mirror
        hands = self.det(img, time.perf_counter())
        if not hands:
            return None
        h = max(hands, key=lambda x: x.score)
        y = float(h.points[[0, 5, 9, 13, 17], 1].mean())
        size = max(float(np.linalg.norm(h.points[0] - h.points[9])), 1.0)
        return y, size

    def wait_for_thumbs_up(self) -> None:
        """Robust wake + confirm: hold OPEN PALM to wake, then THUMBS UP to start setting the table."""
        self.flow.table_set = False
        self.flow._go("idle", time.perf_counter())
        _call_hook(self.on_idle)
        while True:
            action, _, _ = self._step_dialogue({"set_table", "hover"})
            if action[0] == "set_table":
                self._awake = False
                self.flow.done(time.perf_counter())
                return
            self.flow._go("idle", time.perf_counter())
            self._awake = False
            _call_hook(self.on_idle)

    def wait_for_gesture(self) -> GestureEvent:
        """Robust wake + command: hold OPEN PALM to wake, then THUMBS UP (cleanup) or POINT (pick item)."""
        self.flow.table_set = True
        self.flow._go("idle", time.perf_counter())
        _call_hook(self.on_idle)
        while True:
            action, shape, depth_raw = self._step_dialogue({"clear_table", "hover"})
            self._awake = False
            if action[0] == "clear_table":
                self.flow.done(time.perf_counter())
                return GestureEvent(kind="thumbs_up")
            xy = self._map_tip_to_table_xy(action[1], shape, depth=depth_raw)
            if xy is not None:
                return GestureEvent(kind="point", xy=xy)
            self.flow._go("idle", time.perf_counter())
            _call_hook(self.on_idle)

    def wait_for_drop_xy(self, label: str | None = None) -> tuple[float, float] | None:
        """After selecting: POINT destination -> THUMBS UP to confirm (THUMBS DOWN / OPEN PALM / timeout cancels)."""
        self.flow._go("target", time.perf_counter())
        while True:
            action, shape, depth_raw = self._step_dialogue({"move", "cancel"})
            if action[0] == "cancel":
                return None
            xy = self._map_tip_to_table_xy(action[2], shape, depth=depth_raw)
            self.flow.done(time.perf_counter())
            return xy

    def wait_for_triple_tap(self) -> tuple[float, float] | None:
        return self.wait_for_drop_xy()
