"""High-level table-setting, interactive gesture-to-move, and cleanup demo for the Fairino FR3.

Demo sequence:
  1. Wait for a THUMBS UP gesture (camera via ``--gesture-camera``, else terminal placeholder).
  2. Detect all objects currently on the table via camera and save their start poses (for cleanup).
  3. Set the table in order:
       onderleggertje -> paper_plate (on top of onderleggertje, same center XY)
       -> paper_napkin (rotated to target yaw) -> coffee_cup (horizontal side grasp)
  4. Interactive mode (wait for hand gestures):
       - POINT at (x, y): grab the object closest to (x, y), wait for a second POINT
         at (x2, y2) (or THUMBS DOWN / OPEN PALM to cancel and put it back), and drop it there.
       - THUMBS UP: finish interactive mode and start cleanup.
  5. Clean the table: return every object to its saved start pose in the exact opposite order:
       coffee_cup -> paper_napkin -> paper_plate -> onderleggertje

Edit the ``TABLE_SETTING_TARGETS`` magic numbers right below to tune the set-table layout!

Run from the repo root:
    # Dry run (no robot motion; simulates gestures in terminal):
    uv run python -m tasks.table_demo --from-json logs/objects.json --dry-run

    # Real robot hover test (20 mm above the table) + live hand gestures on webcam:
    uv run python -m tasks.table_demo --camera zed --gesture-camera 0 --hover-mm 20
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from tasks.hard_code_per_object import (
    BORD_DIAMETER_M,
    CLOSING_AXES,
    CUP_DIAMETER_BOTTOM_M,
    CUP_DIAMETER_TOP_M,
    CUP_HEIGHT_M,
    LID_DIAMETER_M,
    ONDERLEGGER_DIAMETER_M,
    SERVIETTE_LENGTH_M,
    SERVIETTE_WIDTH_M,
    CupGraspPlan,
    ScrapeGraspConfig,
    canonical_label,
    check_place_reachability,
    check_plan_reachability,
    execute_grasp,
    execute_lid_on_cup,
    execute_place_object,
    plan_lid_on_cup,
    plan_object_grasp,
    plan_place_object,
    print_place_plan,
    print_plan,
)


# ===========================================================================
# MAGIC NUMBERS: Set-table layout (robot base frame, metres & degrees)
# Edit these coordinates on site after calibrating the table!
# ===========================================================================
@dataclass(frozen=True)
class ObjectPose:
    """Center XY [m] on the table and optional long-axis orientation [rad] (for serviette)."""

    x: float
    y: float
    yaw: float | None = None  # radians; None for round objects

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)


# Onderlegger and paper_plate share the exact same center point (plate sits on top of onderlegger).
PLATE_CENTER_XY = (0.05, -0.45)

TABLE_SETTING_TARGETS: dict[str, ObjectPose] = {
    "onderleggertje": ObjectPose(x=PLATE_CENTER_XY[0], y=PLATE_CENTER_XY[1]),
    "paper_plate":    ObjectPose(x=PLATE_CENTER_XY[0], y=PLATE_CENTER_XY[1]),
    "paper_napkin":   ObjectPose(x=-0.16, y=-0.45, yaw=float(np.radians(90.0))),  # long side along Y
    # Reachable for BOTH horizontal cup grasp (with 6 cm standoff) AND vertical top-down lid-on-cup!
    "coffee_cup":     ObjectPose(x=0.24, y=-0.50),                                # horizontal side grasp
}

# Exact order for setting the table; cleanup runs in the reverse order.
SET_ORDER: tuple[str, ...] = ("onderleggertje", "paper_plate", "paper_napkin", "coffee_cup")
CLEANUP_ORDER: tuple[str, ...] = tuple(reversed(SET_ORDER))

# Extra Z offset [m] when picking/placing the paper_plate while it sits on top of the onderleggertje.
PLATE_ON_ONDERLEGGER_Z_M = 0.002

# 3D mesh specs for the G.R.I.P. Control UI digital twin (exact dimensions from hard_code_per_object.py)
OBJECT_MESH_SPECS: dict[str, dict] = {
    "onderleggertje": {
        "shape": "disc",
        "dims": {"diameter": ONDERLEGGER_DIAMETER_M, "height": 0.002},
        "color": 0xeef7ff,
    },
    "paper_plate": {
        "shape": "disc",
        "dims": {"diameter": BORD_DIAMETER_M, "height": 0.006},
        "color": 0xe2b679,
    },
    "paper_napkin": {
        "shape": "box",
        "dims": {"length": SERVIETTE_LENGTH_M, "width": SERVIETTE_WIDTH_M, "height": 0.003},
        "color": 0xfff2b2,
    },
    "coffee_cup": {
        "shape": "cylinder",
        "dims": {"top_diameter": CUP_DIAMETER_TOP_M, "bottom_diameter": CUP_DIAMETER_BOTTOM_M, "height": CUP_HEIGHT_M},
        "color": 0xff9f5a,
    },
    "lid": {
        "shape": "disc",
        "dims": {"diameter": LID_DIAMETER_M, "height": 0.010},
        "color": 0xf4f7fb,
    },
}


def _pose_to_matrix(pose: ObjectPose, z_bottom: float) -> np.ndarray:
    yaw = 0.0 if pose.yaw is None else float(pose.yaw)
    T = np.eye(4, dtype=float)
    T[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [pose.x, pose.y, float(z_bottom)]
    return T


def _matrix_to_pos_quat(T: np.ndarray) -> tuple[list[float], list[float]]:
    qx, qy, qz, qw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [round(float(v), 5) for v in T[:3, 3]], [round(float(v), 5) for v in (qw, qx, qy, qz)]


class SceneObjectTracker:
    """Streams table object 3D poses to the G.R.I.P. UI (no-op outside the UI) and moves held objects with TCP."""

    def __init__(self, robot, table_z: float) -> None:
        self._robot = robot
        self._table_z = float(table_z)
        self._lock = threading.Lock()
        self._poses: dict[str, np.ndarray] = {}  # label -> 4x4 T_base_obj (origin = bottom center)
        self._held: list[tuple[str, np.ndarray]] = []  # [(label, T_tcp_obj), ...]
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_resting(self, label: str, pose: ObjectPose, stack_z_m: float = 0.0) -> None:
        canon = canonical_label(label)
        with self._lock:
            self._held = [(lbl, T) for lbl, T in self._held if lbl != canon]
            self._poses[canon] = _pose_to_matrix(pose, self._table_z + stack_z_m)
        self.publish()

    def set_all_resting(self, poses: dict[str, ObjectPose]) -> None:
        with self._lock:
            self._held = []
            for lbl, pose in poses.items():
                canon = canonical_label(lbl)
                if canon == "paper_plate" and _is_plate_on_onderlegger(poses):
                    sz = PLATE_ON_ONDERLEGGER_Z_M
                elif canon == "lid" and _is_lid_on_cup(poses):
                    sz = CUP_HEIGHT_M
                else:
                    sz = 0.0
                self._poses[canon] = _pose_to_matrix(pose, self._table_z + sz)
        self.publish()

    def attach(self, label: str, pose: ObjectPose, stack_z_m: float = 0.0) -> None:
        """Attach ``label`` rigidly to the current robot TCP so it rides with the gripper in the 3D UI."""
        if self._robot is None:
            return
        canon = canonical_label(label)
        T_tcp = np.asarray(self._robot.get_tcp_pose(), dtype=float)
        T_tcp_inv = np.linalg.inv(T_tcp)
        T_obj = _pose_to_matrix(pose, self._table_z + stack_z_m)
        with self._lock:
            self._poses[canon] = T_obj
            held: list[tuple[str, np.ndarray]] = [(canon, T_tcp_inv @ T_obj)]
            # If the lid is resting on top of the coffee cup, let it ride along with the cup!
            if canon == "coffee_cup" and "lid" in self._poses:
                T_lid = self._poses["lid"]
                if (
                    float(np.linalg.norm(T_lid[:2, 3] - T_obj[:2, 3])) <= 0.04
                    and float(T_lid[2, 3]) >= self._table_z + CUP_HEIGHT_M - 0.02
                ):
                    held.append(("lid", T_tcp_inv @ T_lid))
            self._held = held
        self._ensure_thread()
        self.publish()

    def detach(self, label: str, to_pose: ObjectPose, stack_z_m: float = 0.0) -> None:
        """Release ``label`` (and any companion lid riding on ``coffee_cup``) onto the table at ``to_pose``."""
        canon = canonical_label(label)
        with self._lock:
            lid_riding = canon == "coffee_cup" and any(lbl == "lid" for lbl, _ in self._held)
            self._held = []
            self._poses[canon] = _pose_to_matrix(to_pose, self._table_z + stack_z_m)
            if lid_riding:
                self._poses["lid"] = _pose_to_matrix(ObjectPose(to_pose.x, to_pose.y), self._table_z + CUP_HEIGHT_M)
        self.publish()

    def _ensure_thread(self) -> None:
        if self._thread is not None or self._robot is None:
            return

        def _loop() -> None:
            while not self._stop.wait(1.0 / 30.0):
                with self._lock:
                    held = list(self._held)
                if not held:
                    continue
                try:
                    T_tcp = np.asarray(self._robot.get_tcp_pose(), dtype=float)
                except Exception:
                    continue
                with self._lock:
                    if not self._held:
                        continue
                    held_labels = {lbl for lbl, _ in self._held}
                    for lbl, T_tcp_obj in held:
                        if lbl in held_labels:
                            self._poses[lbl] = T_tcp @ T_tcp_obj
                self.publish()

        self._thread = threading.Thread(target=_loop, daemon=True, name="ui-objects")
        self._thread.start()

    def publish(self) -> None:
        from ui.telemetry import send

        with self._lock:
            payload = {}
            for lbl, T in self._poses.items():
                spec = OBJECT_MESH_SPECS.get(lbl)
                if spec is None:
                    continue
                pos, quat = _matrix_to_pos_quat(T)
                payload[lbl] = {**spec, "pos": pos, "quat": quat}
        send({"objects": payload})

    def close(self) -> None:
        self._stop.set()


# ===========================================================================
# GESTURE SOURCES (camera static poses + fingertip homography, or terminal)
# ===========================================================================
@dataclass(frozen=True)
class GestureEvent:
    """One recognized hand gesture from the gesture detector."""

    kind: Literal["thumbs_up", "point", "triple_tap"]
    xy: tuple[float, float] | None = None  # table XY [m] in robot base frame (for point / triple_tap)


class TerminalGesturePlaceholder:
    """Terminal input gesture source (used when ``--gesture-camera`` is not supplied).

    Camera gesture sources expose the same methods:
      - ``wait_for_thumbs_up() -> None``
      - ``wait_for_gesture() -> GestureEvent``   (returns thumbs_up or point(x, y))
      - ``wait_for_drop_xy() -> tuple[float, float] | None`` (or ``wait_for_triple_tap``)
    """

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

    def wait_for_drop_xy(self, prompt: str = "Waiting for drop POINT — enter 'x y' [m] (or 'c' to cancel): ") -> tuple[float, float] | None:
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


class VisionGestureSource:
    """Live gesture source using MediaPipe hands, held static poses, and 3D/table-plane pointing.

    Uses ``vision/hands.py`` (``HandDetector``), ``vision/gestures.py`` (``PoseHold``), and either
    3D ZED depth + ``TableCalibration`` (``vision/calib/table.json``) or ``HandPointCalibration``
    (``vision/calib/hand_point.json``, calibrated by ``scripts/hand_point.py``).
    """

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
        self.det = HandDetector(num_hands=2, min_confidence=0.5, mirrored=mirror) if det is None else det
        self.hold = PoseHold(hold_time=hold_time)
        self.flow = GestureFlow()
        self.mirror = mirror
        self.show = show
        self._win = "table_demo gestures (q/Esc to quit)"
        self._preview_poses: dict[str, ObjectPose] = {}
        self._preview_footprints: dict[str, np.ndarray] = {}
        self._preview_table_z: float = 0.0

    def set_objects(
        self,
        poses: dict[str, ObjectPose],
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
                                m = find_closest_object(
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
                elif action[0] == "hover":
                    print(f"  [Gesture] Point locked ({self.flow.state} state).")
                elif action[0] == "cancel":
                    print("  [Gesture] Cancelled / timed out -> back to idle (show OPEN PALM to wake).")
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
        while True:
            action, _, _ = self._step_dialogue({"set_table", "hover"})
            if action[0] == "set_table":
                self.flow.done(time.perf_counter())
                return
            # Ignore POINT before the table has been set; return to idle cleanly
            self.flow._go("idle", time.perf_counter())

    def wait_for_gesture(self) -> GestureEvent:
        """Robust wake + command: hold OPEN PALM to wake, then THUMBS UP (cleanup) or POINT (pick item)."""
        self.flow.table_set = True
        self.flow._go("idle", time.perf_counter())
        while True:
            action, shape, depth_raw = self._step_dialogue({"clear_table", "hover"})
            if action[0] == "clear_table":
                self.flow.done(time.perf_counter())
                return GestureEvent(kind="thumbs_up")
            xy = self._map_tip_to_table_xy(action[1], shape, depth=depth_raw)
            if xy is not None:
                return GestureEvent(kind="point", xy=xy)
            self.flow._go("idle", time.perf_counter())

    def wait_for_drop_xy(self) -> tuple[float, float] | None:
        """After grabbing: POINT destination -> THUMBS UP to confirm (THUMBS DOWN / OPEN PALM / timeout cancels)."""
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


# ===========================================================================
# HIGH-LEVEL DEMO FUNCTIONS
# ===========================================================================
def detect_and_save_initial_poses(
    get_objects_fn: Callable[[], list],
) -> tuple[dict[str, ObjectPose], float]:
    """Detect all objects currently on the table and save their initial poses + ``table_z``.

    If multiple detections share a label, keeps the highest-confidence one (``get_objects()``
    returns detections sorted most-confident first).
    """
    objs = get_objects_fn()
    if not objs:
        raise RuntimeError("Camera did not detect any objects on the table.")

    saved: dict[str, ObjectPose] = {}
    print(f"\n[Vision] Detected {len(objs)} object(s) — saving initial start positions:")
    for obj in objs:
        label = canonical_label(obj.label)
        if label in saved:
            continue  # already saved the higher-confidence detection for this label
        x, y, _ = obj.position
        saved[label] = ObjectPose(x=float(x), y=float(y), yaw=obj.yaw)
        yaw_str = "round" if obj.yaw is None else f"yaw={np.degrees(obj.yaw):.1f} deg"
        print(f"  - {label:15s}: ({x:+.3f}, {y:+.3f}) m  [{yaw_str}]  (conf {obj.confidence:.2f})")

    table_z = float(objs[0].table_z)
    print(f"  table_z = {table_z:.4f} m")
    return saved, table_z


def _is_plate_on_onderlegger(current_poses: dict[str, ObjectPose], tol_m: float = 0.04) -> bool:
    """True when paper_plate is currently sitting on top of onderleggertje."""
    if "paper_plate" not in current_poses or "onderleggertje" not in current_poses:
        return False
    dist = float(np.linalg.norm(current_poses["paper_plate"].xy - current_poses["onderleggertje"].xy))
    return dist <= tol_m


def _is_lid_on_cup(current_poses: dict[str, ObjectPose], tol_m: float = 0.04) -> bool:
    """True when lid is currently sitting on top of coffee_cup."""
    if "lid" not in current_poses or "coffee_cup" not in current_poses:
        return False
    dist = float(np.linalg.norm(current_poses["lid"].xy - current_poses["coffee_cup"].xy))
    return dist <= tol_m


def _check_reachability_if_supported(robot, plan, *, is_place: bool = False):
    """Run Fairino IK + soft-limit validation when ``robot`` exposes ``inverse_kinematics`` and Fairino limits."""
    sdk = getattr(robot, "robot", None)
    if not (hasattr(robot, "inverse_kinematics") and hasattr(sdk, "GetJointSoftLimitDeg")):
        return None
    fn = check_place_reachability if is_place else check_plan_reachability
    q_first, issues = fn(robot, plan)
    if issues:
        raise RuntimeError("Plan failed IK/joint-limit check: " + "; ".join(issues))
    return q_first


def grab_object(
    robot,
    gripper,
    label: str,
    from_pose: ObjectPose,
    table_z: float,
    *,
    stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
    scene_tracker: SceneObjectTracker | None = None,
):
    """Grab one object from ``from_pose`` and lift it up (flat scrape or horizontal cup grasp)."""
    canon = canonical_label(label)
    if canon == "lid":
        print(f"  [Placeholder] Grabbing '{canon}' is not implemented yet — skipping.")
        return None

    arm_xy = None if dry_run else np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
    grasp_plan = plan_object_grasp(
        canon,
        from_pose.xy,
        table_z,
        yaw=from_pose.yaw,
        arm_xy=arm_xy,
        stack_z_m=stack_z_m,
        cfg=cfg,
    )
    if dry_run:
        print(f"  [Dry-run] Grab {canon} from ({from_pose.x:+.3f}, {from_pose.y:+.3f}):")
        print_plan(grasp_plan, cfg)
        return grasp_plan

    q_first = _check_reachability_if_supported(robot, grasp_plan, is_place=False)
    on_grasped = (lambda: scene_tracker.attach(canon, from_pose, stack_z_m=stack_z_m)) if scene_tracker is not None else None
    execute_grasp(robot, grasp_plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_first=q_first, on_grasped=on_grasped)
    return grasp_plan


def drop_held_object(
    robot,
    gripper,
    grasp_plan,
    to_pose: ObjectPose,
    table_z: float,
    *,
    stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    dry_run: bool = False,
    scene_tracker: SceneObjectTracker | None = None,
):
    """Bring the currently held object to ``to_pose`` (+ target yaw for serviette) and release it."""
    if grasp_plan is None:
        return None

    held_dir = grasp_plan.approach_dir if isinstance(grasp_plan, CupGraspPlan) else grasp_plan.closing_dir
    place_plan = plan_place_object(
        grasp_plan.label,
        to_pose.xy,
        table_z,
        target_yaw=to_pose.yaw,
        current_closing_dir=held_dir,
        stack_z_m=stack_z_m,
        cfg=cfg,
    )
    if dry_run:
        print(f"  [Dry-run] Drop {grasp_plan.label} at ({to_pose.x:+.3f}, {to_pose.y:+.3f}):")
        print_place_plan(place_plan)
        return place_plan

    q_above = _check_reachability_if_supported(robot, place_plan, is_place=True)
    on_released = (lambda: scene_tracker.detach(grasp_plan.label, to_pose, stack_z_m=stack_z_m)) if scene_tracker is not None else None
    execute_place_object(robot, place_plan, gripper=gripper, cfg=cfg, q_above=q_above, on_released=on_released)
    return place_plan


def move_object(
    robot,
    gripper,
    label: str,
    from_pose: ObjectPose,
    to_pose: ObjectPose,
    table_z: float,
    *,
    pick_stack_z_m: float = 0.0,
    place_stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
    scene_tracker: SceneObjectTracker | None = None,
) -> bool:
    """Grab ``label`` at ``from_pose`` and drop it at ``to_pose``. Returns True if moved, False if skipped."""
    grasp_plan = grab_object(
        robot, gripper, label, from_pose, table_z,
        stack_z_m=pick_stack_z_m, cfg=cfg, close_fn=close_fn, dry_run=dry_run,
        scene_tracker=scene_tracker,
    )
    if grasp_plan is None:
        return False
    drop_held_object(
        robot, gripper, grasp_plan, to_pose, table_z,
        stack_z_m=place_stack_z_m, cfg=cfg, dry_run=dry_run,
        scene_tracker=scene_tracker,
    )
    return True


def put_lid_on_cup(
    robot,
    gripper,
    lid_pose: ObjectPose,
    cup_pose: ObjectPose,
    table_z: float,
    *,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
    scene_tracker: SceneObjectTracker | None = None,
):
    """Grab the lid, carry it over ``cup_pose``, release onto the rim, close fingers, and tap it down."""
    arm_xy = None if dry_run else np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
    lid_plan = plan_lid_on_cup(lid_pose.xy, cup_pose.xy, table_z, arm_xy=arm_xy, cfg=cfg)
    if dry_run:
        print(f"  [Dry-run] Put lid ({lid_pose.x:+.3f}, {lid_pose.y:+.3f}) -> cup ({cup_pose.x:+.3f}, {cup_pose.y:+.3f}):")
        print_plan(lid_plan, cfg)
        return lid_plan

    q_hover = _check_reachability_if_supported(robot, lid_plan, is_place=False)
    on_grasped = (lambda: scene_tracker.attach("lid", lid_pose)) if scene_tracker is not None else None
    on_released = (lambda: scene_tracker.detach("lid", cup_pose, stack_z_m=CUP_HEIGHT_M)) if scene_tracker is not None else None
    execute_lid_on_cup(
        robot, lid_plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_hover=q_hover,
        on_grasped=on_grasped, on_released=on_released,
    )
    return lid_plan


def set_the_table(
    robot,
    gripper,
    current_poses: dict[str, ObjectPose],
    table_z: float,
    targets: dict[str, ObjectPose] = TABLE_SETTING_TARGETS,
    *,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
    scene_tracker: SceneObjectTracker | None = None,
) -> None:
    """Move all detected objects into their set-table positions in ``SET_ORDER`` (plus lid onto cup if present)."""
    print("\n=== STEP 1: SETTING THE TABLE ===")
    for label in SET_ORDER:
        if label not in current_poses:
            print(f"  [Skip] '{label}' was not detected on the table.")
            continue
        if label not in targets:
            print(f"  [Skip] No set-table target configured for '{label}'.")
            continue

        from_pose = current_poses[label]
        to_pose = targets[label]
        place_stack_z = PLATE_ON_ONDERLEGGER_Z_M if label == "paper_plate" else 0.0

        print(f"\n-> Placing {label} at ({to_pose.x:+.3f}, {to_pose.y:+.3f}) m"
              + (f", yaw={np.degrees(to_pose.yaw):.0f} deg" if to_pose.yaw is not None else ""))
        moved = move_object(
            robot, gripper, label, from_pose, to_pose, table_z,
            place_stack_z_m=place_stack_z, cfg=cfg, close_fn=close_fn, dry_run=dry_run,
            scene_tracker=scene_tracker,
        )
        if moved:
            current_poses[label] = to_pose

    if "lid" in current_poses and "coffee_cup" in current_poses and not _is_lid_on_cup(current_poses):
        lid_pose = current_poses["lid"]
        cup_pose = current_poses["coffee_cup"]
        print(f"\n-> Putting lid onto coffee_cup at ({cup_pose.x:+.3f}, {cup_pose.y:+.3f}) m")
        put_lid_on_cup(
            robot, gripper, lid_pose, cup_pose, table_z,
            cfg=cfg, close_fn=close_fn, dry_run=dry_run, scene_tracker=scene_tracker,
        )
        current_poses["lid"] = cup_pose

    print("\n=== TABLE IS SET ===")


def _extract_footprints(objs: list) -> dict[str, np.ndarray]:
    """Keep valid object footprints (area > 1e-6 m²) keyed by canonical label (most confident first)."""
    import cv2

    out: dict[str, np.ndarray] = {}
    for obj in objs:
        label = canonical_label(obj.label)
        if label in out:
            continue
        fp = np.asarray(getattr(obj, "footprint", ()), dtype=float).reshape(-1, 2)
        if len(fp) >= 3 and cv2.contourArea(fp.astype(np.float32)) > 1e-6:
            out[label] = fp
    return out


def find_closest_object(
    tap_xy: tuple[float, float],
    current_poses: dict[str, ObjectPose],
    *,
    footprints: dict[str, np.ndarray] | None = None,
    max_dist_m: float | None = None,
) -> str | None:
    """Return the label of the object at/closest to ``tap_xy`` (or None if beyond ``max_dist_m``)."""
    if not current_poses:
        raise RuntimeError("No tracked objects on the table.")
    tap = np.asarray(tap_xy, dtype=float).reshape(2)
    # Tie-break: if paper_plate sits on top of onderleggertje (same XY), pick the top object (paper_plate) first!
    top_priority = {lbl: idx for idx, lbl in enumerate(CLEANUP_ORDER)}
    if footprints:
        import cv2

        pt = (float(tap[0]), float(tap[1]))
        inside = []
        for lbl in current_poses:
            fp = footprints.get(lbl)
            if fp is not None and len(fp) >= 3 and cv2.contourArea(fp.astype(np.float32)) > 1e-6:
                if cv2.pointPolygonTest(fp.astype(np.float32), pt, False) >= 0:
                    inside.append(lbl)
        if inside:
            return min(inside, key=lambda lbl: (top_priority.get(lbl, 99), float(np.linalg.norm(current_poses[lbl].xy - tap))))
    best = min(
        current_poses,
        key=lambda lbl: (round(float(np.linalg.norm(current_poses[lbl].xy - tap)), 4), top_priority.get(lbl, 99)),
    )
    if max_dist_m is not None and float(np.linalg.norm(current_poses[best].xy - tap)) > max_dist_m:
        return None
    return best


def handle_interactive_taps(
    robot,
    gripper,
    current_poses: dict[str, ObjectPose],
    table_z: float,
    gestures,
    *,
    footprints: dict[str, np.ndarray] | None = None,
    max_pick_dist_m: float | None = 0.20,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
    scene_tracker: SceneObjectTracker | None = None,
) -> None:
    """Wait for hand gestures: point moves the closest object to a second point; thumbs up ends."""
    print("\n=== STEP 2: INTERACTIVE MODE (point to move an object, thumbs up to clean up) ===")
    if hasattr(gestures, "set_objects"):
        gestures.set_objects(current_poses, table_z, footprints)
    while True:
        event = gestures.wait_for_gesture()
        if event.kind == "thumbs_up":
            print("  [Gesture] THUMBS UP detected — starting cleanup!")
            return

        if event.kind in ("point", "triple_tap") and event.xy is not None:
            label = find_closest_object(
                event.xy, current_poses, footprints=footprints, max_dist_m=max_pick_dist_m
            )
            if label is None:
                print(f"\n  [Gesture] No object within {max_pick_dist_m:.2f} m of ({event.xy[0]:+.3f}, {event.xy[1]:+.3f}) — try again.")
                continue
            from_pose = current_poses[label]
            pick_stack_z = PLATE_ON_ONDERLEGGER_Z_M if (label == "paper_plate" and _is_plate_on_onderlegger(current_poses)) else 0.0

            print(f"\n  [Gesture] {event.kind.upper()} at ({event.xy[0]:+.3f}, {event.xy[1]:+.3f}) -> closest object is '{label}'")
            try:
                grasp_plan = grab_object(
                    robot, gripper, label, from_pose, table_z,
                    stack_z_m=pick_stack_z, cfg=cfg, close_fn=close_fn, dry_run=dry_run,
                    scene_tracker=scene_tracker,
                )
            except RuntimeError as exc:
                print(f"  [Error] Grab refused for '{label}': {exc}. Pick another spot.")
                continue
            if grasp_plan is None:
                continue  # e.g. lid placeholder skipped

            while True:
                drop_xy = gestures.wait_for_drop_xy() if hasattr(gestures, "wait_for_drop_xy") else gestures.wait_for_triple_tap()
                if drop_xy is None:
                    print(f"  [Gesture] Drop cancelled — returning '{label}' back to ({from_pose.x:+.3f}, {from_pose.y:+.3f})")
                    try:
                        drop_held_object(
                            robot, gripper, grasp_plan, from_pose, table_z,
                            stack_z_m=pick_stack_z, cfg=cfg, dry_run=dry_run,
                            scene_tracker=scene_tracker,
                        )
                    except RuntimeError as exc:
                        print(f"  [Error] Could not return '{label}': {exc}")
                    break

                print(f"  [Gesture] Drop target at ({drop_xy[0]:+.3f}, {drop_xy[1]:+.3f}) -> dropping '{label}'")
                # Keep the object's current yaw (e.g. serviette keeps its orientation when moved by gesture)
                to_pose = ObjectPose(x=float(drop_xy[0]), y=float(drop_xy[1]), yaw=from_pose.yaw)
                place_stack_z = (
                    PLATE_ON_ONDERLEGGER_Z_M
                    if (
                        label == "paper_plate"
                        and "onderleggertje" in current_poses
                        and float(np.linalg.norm(to_pose.xy - current_poses["onderleggertje"].xy)) <= 0.04
                    )
                    else 0.0
                )
                try:
                    drop_held_object(
                        robot, gripper, grasp_plan, to_pose, table_z,
                        stack_z_m=place_stack_z, cfg=cfg, dry_run=dry_run,
                        scene_tracker=scene_tracker,
                    )
                except RuntimeError as exc:
                    print(f"  [Error] Drop spot unreachable ({exc}). Point elsewhere or thumbs down to cancel.")
                    continue
                if footprints is not None and label in footprints:
                    footprints[label] = footprints[label] + (to_pose.xy - from_pose.xy)
                lid_rode_along = (label == "coffee_cup" and _is_lid_on_cup(current_poses))
                current_poses[label] = to_pose
                if lid_rode_along:
                    current_poses["lid"] = to_pose
                if hasattr(gestures, "set_objects"):
                    gestures.set_objects(current_poses, table_z, footprints)
                break


handle_interactive_gestures = handle_interactive_taps


def clean_the_table(
    robot,
    gripper,
    current_poses: dict[str, ObjectPose],
    start_poses: dict[str, ObjectPose],
    table_z: float,
    *,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
    scene_tracker: SceneObjectTracker | None = None,
) -> None:
    """Return every object to its saved start pose in ``CLEANUP_ORDER`` (opposite of setting order)."""
    print("\n=== STEP 3: CLEANING THE TABLE ===")
    for label in CLEANUP_ORDER:
        if label not in start_poses or label not in current_poses:
            continue

        from_pose = current_poses[label]
        to_pose = start_poses[label]
        pick_stack_z = PLATE_ON_ONDERLEGGER_Z_M if (label == "paper_plate" and _is_plate_on_onderlegger(current_poses)) else 0.0

        print(f"\n-> Returning {label} to start position ({to_pose.x:+.3f}, {to_pose.y:+.3f}) m"
              + (f", yaw={np.degrees(to_pose.yaw):.0f} deg" if to_pose.yaw is not None else ""))
        lid_rode_along = (label == "coffee_cup" and _is_lid_on_cup(current_poses))
        moved = move_object(
            robot, gripper, label, from_pose, to_pose, table_z,
            pick_stack_z_m=pick_stack_z, cfg=cfg, close_fn=close_fn, dry_run=dry_run,
            scene_tracker=scene_tracker,
        )
        if moved:
            current_poses[label] = to_pose
            if lid_rode_along:
                current_poses["lid"] = to_pose

    print("\n=== TABLE CLEANUP DONE ===")


def run_demo(
    robot,
    gripper,
    get_objects_fn: Callable[[], list],
    gestures=None,
    targets: dict[str, ObjectPose] = TABLE_SETTING_TARGETS,
    *,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
) -> tuple[dict[str, ObjectPose], dict[str, ObjectPose]]:
    """Run the complete demo: thumbs up -> detect -> set table -> interactive taps -> thumbs up -> cleanup."""
    gestures = gestures or TerminalGesturePlaceholder()

    gestures.wait_for_thumbs_up()
    objs = get_objects_fn()
    footprints = _extract_footprints(objs)
    start_poses, table_z = detect_and_save_initial_poses(lambda: objs)
    current_poses = dict(start_poses)

    tracker = SceneObjectTracker(robot, table_z) if not dry_run else None
    try:
        if tracker is not None:
            tracker.set_all_resting(current_poses)
        set_the_table(
            robot, gripper, current_poses, table_z, targets,
            cfg=cfg, close_fn=close_fn, dry_run=dry_run, scene_tracker=tracker,
        )
        if footprints:
            for lbl, pose in current_poses.items():
                if lbl in footprints and lbl in start_poses:
                    footprints[lbl] = footprints[lbl] + (pose.xy - start_poses[lbl].xy)
        handle_interactive_taps(
            robot, gripper, current_poses, table_z, gestures,
            footprints=footprints, cfg=cfg, close_fn=close_fn, dry_run=dry_run, scene_tracker=tracker,
        )
        clean_the_table(
            robot, gripper, current_poses, start_poses, table_z,
            cfg=cfg, close_fn=close_fn, dry_run=dry_run, scene_tracker=tracker,
        )
    finally:
        if tracker is not None:
            tracker.close()
    return start_poses, current_poses


def make_fake_detections(table_z: float = -0.0702) -> list:
    """Synthetic SeenObject detections in Fairino base frame for offline / UI simulation."""
    from vision.api import SeenObject

    def _mk(label: str, x: float, y: float, h: float, w: float, l: float, yaw: float | None = None):
        T = np.eye(4, dtype=float)
        a = 0.0 if yaw is None else yaw
        T[:3, :3] = [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
        T[:3, 3] = [x, y, table_z + h]
        return SeenObject(label, 0.95, T, (l, w, h), yaw, table_z, np.zeros((4, 2)), time.time())

    return [
        _mk("onderleggertje", 0.20, -0.45, 0.002, ONDERLEGGER_DIAMETER_M, ONDERLEGGER_DIAMETER_M),
        _mk("paper_plate",   -0.20, -0.42, 0.020, BORD_DIAMETER_M, BORD_DIAMETER_M),
        _mk("paper_napkin",   0.18, -0.34, 0.004, SERVIETTE_WIDTH_M, SERVIETTE_LENGTH_M, yaw=float(np.radians(11.5))),
        _mk("coffee_cup",    -0.18, -0.58, CUP_HEIGHT_M, CUP_DIAMETER_TOP_M, CUP_DIAMETER_TOP_M),
        _mk("lid",           -0.02, -0.32, 0.010, LID_DIAMETER_M, LID_DIAMETER_M),
    ]


# ===========================================================================
# CLI ENTRY POINT
# ===========================================================================
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default=None, help="live camera spec (e.g. 'zed' or 'zed:wendyos-hackathon-device-16.local')")
    p.add_argument("--from-json", type=Path, default=None, help="load initial detections from logs/objects.json")
    p.add_argument("--fake-detections", action="store_true",
                   help="use built-in synthetic object detections (for testing the whole demo in SIM)")
    p.add_argument("--calib", default=None, help="camera calibration file (default: vision/calib/table.json)")
    p.add_argument("--seg", default="yoloe", choices=("yoloe", "background"), help="vision segmenter (default yoloe)")
    p.add_argument("--conf", type=float, default=0.25, help="YOLOE confidence threshold (default 0.25)")
    p.add_argument("--frames", type=int, default=3, help="frames to average/stabilize per object scan (default 3)")
    p.add_argument("--workspace", type=float, nargs=4, default=[-0.8, 0.8, -1.0, 0.8], metavar=("X0", "X1", "Y0", "Y1"),
                   help="table XY bounds in Fairino base frame [m] (default: -0.8 0.8 -1.0 0.8)")
    p.add_argument("--dry-run", action="store_true", help="print all planned pick/place moves without moving hardware")
    p.add_argument("--yes", action="store_true", help="real robot: skip typed 'yes' confirmation")
    p.add_argument("--hover-mm", type=float, default=0.0, help="extra mm above table_z (first real test: 20)")
    p.add_argument("--cup-standoff", type=float, default=0.06,
                   help="horizontal pre-grasp standoff before cup [m] (default 0.06 so cup+lid overlap workspace)")
    p.add_argument("--closing-axis", default="-x", choices=tuple(CLOSING_AXES),
                   help="tool-frame axis from left finger to right finger (default -x, verified 2026-12-03 15:17)")
    p.add_argument("--ip", default="192.168.58.2", help="Fairino controller IP (default 192.168.58.2)")
    p.add_argument("--sim", action="store_true", help="run on the simulated Fairino FR3")
    p.add_argument("--viewer", action="store_true", help="with --sim: show the MuJoCo viewer")
    p.add_argument("--no-gripper", action="store_true", help="skip connecting to the Halberd BLE gripper")
    p.add_argument("--gripper-name", default="MEGAGRIPPER", help="Halberd BLE name (default MEGAGRIPPER)")
    p.add_argument("--speed", type=int, default=None, help="Fairino global speed override %% (default 30 real / 80 sim)")
    p.add_argument("--joint-speed", type=float, default=None, help="MoveJ speed [rad/s] (default 0.3 real / 1.5 sim)")
    p.add_argument("--linear-speed", type=float, default=None, help="MoveL speed [m/s] (default 0.02 real / 0.25 sim)")
    p.add_argument("--finger-speed", type=float, default=150.0, help="finger speed [%%/s] (default 150)")
    p.add_argument("--finger-delay", type=float, default=0.01, help="BLE + servo start delay [s] (default 0.01)")
    p.add_argument("--arm-lag", type=float, default=0.085, help="arm ServoCart lag [s] (default 0.085)")
    p.add_argument("--period", type=float, default=0.008, help="ServoCart period [s] (default 0.008)")
    p.add_argument("--gesture-camera", default=None,
                   help="camera spec for live hand gestures + pointing (e.g. 'zed', 'zed:wolf.local', '0'); default: terminal input")
    p.add_argument("--hand-calib", type=Path, default=None,
                   help="hand-point calibration JSON (default: vision/calib/hand_point.json)")
    p.add_argument("--no-mirror", action="store_true", help="disable selfie mirroring on --gesture-camera")
    p.add_argument("--handshake", action="store_true", help="start with open-palm handshake in drag mode")
    p.add_argument("--offer-pose", default="handshake", help="poses/<name>.json for --handshake (default handshake)")
    p.add_argument("--shake-timeout", type=float, default=20.0, help="seconds without shake before returning (default 20)")
    p.add_argument("--payload", type=float, default=None, help="gripper mass [kg] for --handshake drag mode")
    p.add_argument("--cog", type=float, nargs=3, default=[0.0, 0.0, 50.0], help="payload CoM [mm] from flange")
    p.add_argument("--friction", type=float, nargs="+", default=None, help="drag friction compensation 0..1 (1 or 6 values)")
    args = p.parse_args()

    if not args.camera and not args.from_json and not args.fake_detections:
        raise SystemExit("Provide --camera <spec>, --from-json <path>, or --fake-detections")

    if args.speed is None:
        args.speed = 80 if args.sim else 30
    if args.joint_speed is None:
        args.joint_speed = 1.5 if args.sim else 0.3
    if args.linear_speed is None:
        args.linear_speed = 0.25 if args.sim else 0.02

    cfg = ScrapeGraspConfig(
        surface_z_offset_m=args.hover_mm / 1000.0,
        cup_approach_standoff_m=args.cup_standoff,
        closing_axis=args.closing_axis,
        joint_speed=args.joint_speed,
        linear_speed=args.linear_speed,
        finger_speed=args.finger_speed,
        finger_delay=args.finger_delay,
        arm_lag=args.arm_lag,
        period=args.period,
    )

    gestures_ref = [None]

    def get_objects() -> list:
        if args.fake_detections:
            return make_fake_detections()
        if args.camera:
            from vision.api import ObjectLocator
            from vision.calibration import DEFAULT_CALIB

            calib_path = Path(args.calib) if args.calib else Path(DEFAULT_CALIB)
            if args.sim and not calib_path.exists():
                print(f"  [SIM] {calib_path} not found — using built-in fake table detections instead of --camera {args.camera}.")
                return make_fake_detections()

            seg_kw = {"conf": args.conf} if args.seg == "yoloe" else None
            x0, x1, y0, y1 = args.workspace
            cam_or_spec = args.camera
            g = gestures_ref[0]
            if g is not None and hasattr(g, "cam") and (
                args.camera == args.gesture_camera or {args.camera, args.gesture_camera} == {"zed", "zed-uvc"}
            ):
                cam_or_spec = g.cam  # share the open ZED stream instead of opening USB twice
            with ObjectLocator(
                cam_or_spec, calib=args.calib, seg=args.seg, seg_kw=seg_kw,
                frames=args.frames, workspace=((x0, x1), (y0, y1)),
            ) as locator:
                return locator.get_objects()
        from vision.api import load_json

        return load_json(args.from_json)

    def _make_gestures():
        if args.gesture_camera:
            # Overhead ZED streams are non-selfie views; laptop webcams default to selfie-mirrored.
            mirror = (not args.no_mirror) and (not args.gesture_camera.startswith("zed"))
            x0, x1, y0, y1 = args.workspace
            g = VisionGestureSource(
                args.gesture_camera,
                hand_calib_path=args.hand_calib,
                table_calib_path=args.calib,
                workspace=((x0, x1), (y0, y1)),
                mirror=mirror,
                allow_uncalibrated=bool(args.fake_detections or args.sim),
            )
            gestures_ref[0] = g
            return g
        return TerminalGesturePlaceholder()

    if args.dry_run:
        gestures = _make_gestures()
        try:
            run_demo(None, None, get_objects, gestures=gestures, cfg=cfg, dry_run=True)
        finally:
            if hasattr(gestures, "close"):
                gestures.close()
        return

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_check import confirm, connect, print_status, read_status
    from fairino_finger_close import armed, preflight

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        st = read_status(sdk)
        print_status(st)
        issues = preflight(robot, st)
        if issues:
            print("\nNOT moving, because:")
            for issue in issues:
                print("  -", issue)
            return

        print(f"\nAbout to start the table demo (speed {args.speed}%, linear {args.linear_speed:.3f} m/s"
              + (f", +{args.hover_mm:g} mm hover" if args.hover_mm else "") + ").")
        print("Park the arm out of camera view! Area clear? E-stop in hand? Ctrl+C stops.")
        if not confirm(args):
            print("Aborted, nothing was sent.")
            return

        gripper = None
        gestures = None
        try:
            gestures = _make_gestures()
            if not args.no_gripper:
                if args.sim:
                    from sim.fairino.fake_gripper import FakeHalberdFingers

                    gripper = FakeHalberdFingers.connect(args.gripper_name)
                else:
                    from robot.halberd_gripper import HalberdFingers

                    print(f"\nConnecting to gripper {args.gripper_name} (BLE scan ~5 s)...")
                    gripper = HalberdFingers.connect(args.gripper_name)
                    print(f"gripper {args.gripper_name}: left {gripper.left:.0f} %, right {gripper.right:.0f} %")

            if args.fake_detections:
                preview_objs = make_fake_detections()
                preview_poses = {
                    canonical_label(o.label): ObjectPose(float(o.position[0]), float(o.position[1]), o.yaw)
                    for o in preview_objs
                }
                SceneObjectTracker(None, float(preview_objs[0].table_z)).set_all_resting(preview_poses)

            with armed(sdk, args.speed, gripper):
                if args.handshake:
                    from tasks.handshake import run_handshake

                    run_handshake(
                        robot,
                        gestures=gestures,
                        offer_pose=args.offer_pose,
                        sim=args.sim,
                        joint_speed=args.joint_speed,
                        shake_timeout=args.shake_timeout,
                        payload=args.payload,
                        cog=args.cog,
                        friction=args.friction,
                    )
                run_demo(robot, gripper, get_objects, gestures=gestures, cfg=cfg)
        except KeyboardInterrupt:
            print("Stopped by Ctrl+C.")
        finally:
            if gestures is not None and hasattr(gestures, "close"):
                gestures.close()
            if gripper is not None:
                gripper.disconnect()


if __name__ == "__main__":
    main()
