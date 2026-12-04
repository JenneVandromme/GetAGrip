"""High-level table-setting, interactive gesture-to-move, and cleanup pipeline for the Fairino FR3.

Architecture (3 layers):
  1. Perception (`tasks/perception_client.py` / `vision/node.py`):
     `BusPerceptionClient` (talks to persistent `perception_node`), `VisionGestureSource` (in-process),
     or `TerminalGesturePlaceholder`.
  2. State Machine (`tasks/table_demo.py` -> `TableDemoPipeline` / `run_demo`):
     Explicit phases: `wait_start` -> `scan_table` -> `set_table` -> `interactive` -> `cleanup` -> `done`.
  3. Motion Executor (`tasks/motion_executor.py` / `tasks/hard_code_per_object.py`):
     Fairino IK + soft-limit validation, compensated scrape grasp, horizontal cup grasp, and 3D UI tracking.

Run with persistent background nodes (recommended — starts in 0.1 s, keeps camera & BLE warm):
    uv run python scripts/perception_node.py --camera zed          # terminal 1
    uv run python scripts/gripper_node.py --name MEGAGRIPPER       # terminal 2
    uv run python -m tasks.table_demo --bus --hover-mm 20          # terminal 3

Or run standalone in a single process:
    uv run python -m tasks.table_demo --from-json logs/objects.json --dry-run
    uv run python -m tasks.table_demo --camera zed --gesture-camera zed --hover-mm 20
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tasks.hard_code_per_object import (
    BORD_DIAMETER_M,
    CLOSING_AXES,
    CUP_DIAMETER_TOP_M,
    CUP_HEIGHT_M,
    LID_DIAMETER_M,
    ONDERLEGGER_DIAMETER_M,
    SERVIETTE_LENGTH_M,
    SERVIETTE_WIDTH_M,
    ScrapeGraspConfig,
    canonical_label,
    default_camera_xy,
    is_plate_on_onderlegger_xy,
)
from tasks.motion_executor import (
    OBJECT_MESH_SPECS,
    PLATE_ON_ONDERLEGGER_Z_M,
    ObjectPose,
    SceneObjectTracker,
    _check_reachability_if_supported,
    _is_lid_on_cup,
    _is_plate_on_onderlegger,
    _matrix_to_pos_quat,
    _pose_to_matrix,
    drop_held_object,
    grab_object,
    move_object as _exec_move_object,
    move_to_joint_safe,
    put_lid_on_cup,
)
from tasks.interrupt import InterruptibleRobot, MotionInterrupted
from tasks.perception_client import (
    BusPerceptionClient,
    GestureEvent,
    TerminalGesturePlaceholder,
    VisionGestureSource,
)

try:
    from airo_robots.exceptions import (
        InvalidTrajectoryException,
        RobotConfigurationException,
        RobotSafetyViolationException,
        TrajectoryConstraintViolationException,
    )
    _MOVE_ERRORS: tuple[type[Exception], ...] = (
        RuntimeError,
        RobotConfigurationException,
        RobotSafetyViolationException,
        TrajectoryConstraintViolationException,
        InvalidTrajectoryException,
    )
except ImportError:  # pragma: no cover - optional hardware driver dependency
    _MOVE_ERRORS = (RuntimeError,)

TOPIC_TASK_STATE = "task/state"

# ===========================================================================
# MAGIC NUMBERS: Set-table layout (robot base frame, metres & degrees)
# Edit these coordinates on site after calibrating the table!
# ===========================================================================
# Camera is at x ~ -0.66 looking along +X. The diner sits at the FAR side of the table (large +X) facing the camera
# (facing -X), so the diner's right = +Y, left = -Y, and "top of the plate" (away from the diner) = towards the camera (-X).
# Onderleggertje + plate stack in front of the diner, napkin to their right, cup to their left and past the top of the plate.
# (= the old near-camera layout rotated by -90 deg around the plate.) x = 0.20 is ~3 cm inside the sim IK limit for the
# stacked plate place (fails at x >= 0.24).
PLATE_CENTER_XY = (0.20, -0.45)

TABLE_SETTING_TARGETS: dict[str, ObjectPose] = {
    "onderleggertje": ObjectPose(x=PLATE_CENTER_XY[0], y=PLATE_CENTER_XY[1]),
    "paper_plate":    ObjectPose(x=PLATE_CENTER_XY[0], y=PLATE_CENTER_XY[1]),
    "paper_napkin":   ObjectPose(x=PLATE_CENTER_XY[0], y=PLATE_CENTER_XY[1] + 0.21, yaw=0.0),  # diner's right, long side along X
    # Cup uses a horizontal wrist (310 mm flange+tool reaches forward); diner's left, 13 cm past the plate towards the camera.
    "coffee_cup":     ObjectPose(x=PLATE_CENTER_XY[0] - 0.13, y=PLATE_CENTER_XY[1] - 0.13),
}

# Exact order for setting the table; cleanup runs in the reverse order.
SET_ORDER: tuple[str, ...] = ("onderleggertje", "paper_plate", "paper_napkin", "coffee_cup")
CLEANUP_ORDER: tuple[str, ...] = tuple(reversed(SET_ORDER))


# ===========================================================================
# ASYNC OPEN-PALM PAUSE MONITOR & VISUAL CLOSED-LOOP VERIFICATION
# ===========================================================================
class OpenPalmPauseMonitor:
    """Listens asynchronously to `vision/gestures` on the IPC bus for OPEN PALM safety pause/resume."""

    def __init__(self, bus=None, robot=None) -> None:
        self._bus = bus
        self._robot = robot  # InterruptibleRobot: OPEN PALM stops the arm immediately (stop_now)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._paused = False
        self._aborted = False
        self._armed = False
        if bus is not None:
            try:
                from vision.node import TOPIC_GESTURES

                bus.subscribe(TOPIC_GESTURES, self._on_gesture)
            except Exception:
                pass

    def set_armed(self, armed: bool) -> None:
        with self._cond:
            self._armed = armed
            if armed:
                self._aborted = False  # every phase / command starts fresh
            else:
                self._paused = False
                self._cond.notify_all()
            if hasattr(self._robot, "release"):
                self._robot.release()

    def _on_gesture(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        pose = data.get("pose")
        with self._cond:
            if not self._armed:
                return
            if pose == "open_palm" and not self._paused:
                self._paused = True
                if hasattr(self._robot, "stop_now"):
                    self._robot.stop_now()
                print("\n  [Safety] OPEN PALM — arm STOPPED. THUMBS UP = retry this step, THUMBS DOWN = abort (back to idle)")
                self._cond.notify_all()
            elif self._paused and pose == "thumbs_up":
                self._paused = False
                print("  [Safety] THUMBS UP — resuming task!")
                if hasattr(self._robot, "release"):
                    self._robot.release()
                self._cond.notify_all()
            elif self._paused and pose == "thumbs_down":
                self._paused = False
                self._aborted = True
                print("  [Safety] THUMBS DOWN — aborting, back to idle!")
                if hasattr(self._robot, "release"):
                    self._robot.release()
                self._cond.notify_all()

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def aborted(self) -> bool:
        with self._lock:
            return self._aborted

    def checkpoint(self) -> bool:
        """Block while paused; returns False if user aborted with thumbs_down, True to keep running."""
        with self._cond:
            while self._paused and not self._aborted:
                self._cond.wait(timeout=0.25)
            return not self._aborted


def _retry_after_stop(pause_monitor, what: str) -> bool:
    """The arm was stopped by OPEN PALM during ``what``: block until THUMBS UP (True = do it again) or THUMBS DOWN
    (False = abort). Without a monitor nothing can resume it -> abort."""
    print(f"  [Safety] '{what}' interrupted. If it holds an object, it keeps holding it.")
    return pause_monitor is not None and pause_monitor.checkpoint()


def _verify_object_moved(
    get_objects_fn: Callable[[], list] | None,
    label: str,
    from_pose: ObjectPose,
    to_pose: ObjectPose,
    *,
    target_tol_m: float = 0.08,
    still_at_start_tol_m: float = 0.04,
) -> tuple[bool, ObjectPose | None]:
    """Optional closed-loop check via vision after placing ``label``.

    Returns ``(ok, observed_pose)``: ``ok=False`` only when the object is clearly still sitting at ``from_pose``
    and not near ``to_pose`` (indicating a missed flat scrape worth retrying once).
    """
    if get_objects_fn is None:
        return True, None
    try:
        objs = get_objects_fn()
    except Exception:
        return True, None
    canon = canonical_label(label)
    match = next((o for o in objs if canonical_label(o.label) == canon), None)
    if match is None:
        return True, None
    obs = ObjectPose(float(match.position[0]), float(match.position[1]), match.yaw)
    d_target = float(np.linalg.norm(obs.xy - to_pose.xy))
    d_start = float(np.linalg.norm(obs.xy - from_pose.xy))
    if d_target <= target_tol_m:
        return True, obs
    if d_start <= still_at_start_tol_m and float(np.linalg.norm(to_pose.xy - from_pose.xy)) > 0.06:
        return False, obs
    return True, obs


# ===========================================================================
# PIPELINE HELPERS & STATE MACHINE STEPS
# ===========================================================================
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
    obstacles: dict[str, ObjectPose] | None = None,
    verify_grab_fn: Callable[[], list] | None = None,
    max_pick_retries: int = 2,
    verify_kw: dict | None = None,
) -> bool:
    """Grab ``label`` at ``from_pose`` and drop it at ``to_pose``. Returns True if moved, False if skipped."""
    return _exec_move_object(
        robot,
        gripper,
        label,
        from_pose,
        to_pose,
        table_z,
        pick_stack_z_m=pick_stack_z_m,
        place_stack_z_m=place_stack_z_m,
        cfg=cfg,
        close_fn=close_fn,
        dry_run=dry_run,
        scene_tracker=scene_tracker,
        obstacles=obstacles,
        grab_fn=grab_object,
        drop_fn=drop_held_object,
        verify_grab_fn=verify_grab_fn,
        max_pick_retries=max_pick_retries,
        verify_kw=verify_kw,
    )


def detect_and_save_initial_poses(
    get_objects_fn: Callable[[], list],
) -> tuple[dict[str, ObjectPose], float]:
    """Detect all objects currently on the table and save their initial poses + ``table_z``."""
    objs = get_objects_fn()
    if not objs:
        raise RuntimeError("Camera did not detect any objects on the table.")

    saved: dict[str, ObjectPose] = {}
    print(f"\n[Vision] Detected {len(objs)} object(s) — saving initial start positions:")
    for obj in objs:
        label = canonical_label(obj.label)
        if label in saved:
            continue
        x, y, _ = obj.position
        saved[label] = ObjectPose(x=float(x), y=float(y), yaw=obj.yaw, footprint=getattr(obj, "footprint", None))
        yaw_str = "round" if obj.yaw is None else f"yaw={np.degrees(obj.yaw):.1f} deg"
        print(f"  - {label:15s}: ({x:+.3f}, {y:+.3f}) m  [{yaw_str}]  (conf {obj.confidence:.2f})")

    table_z = float(objs[0].table_z)
    print(f"  table_z = {table_z:.4f} m")
    return saved, table_z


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


PARK_POSE = Path(__file__).resolve().parents[1] / "poses" / "park.json"


def attach_palm_listen(robot, gestures, q_home, *, listen_pose: str = "listen", sim: bool = False,
                       cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> None:
    """Palm dialogue arm moves: OPEN PALM -> arm to ``poses/<listen_pose>.json`` (towards the person), back to idle
    (cancel / thumbs down / timeout / start of every wait) -> arm to ``q_home`` (where the program started).
    Call this AFTER the handshake: the handshake's own open palm must not move the arm here."""
    if not hasattr(gestures, "on_wake"):
        return
    from tasks.hard_code_per_object import _wait_move
    from tasks.handshake import resolve_offer_joints

    q_listen = None
    try:  # same >= 10 deg joint-limit check as the handshake pose
        q_listen = resolve_offer_joints(robot, robot.robot, offer_pose=listen_pose, sim=sim)
    except Exception as exc:  # noqa: BLE001
        print(f"  [Gesture] no listen pose ({exc}); open palm won't move the arm.")
    q_home = np.asarray(q_home, float)

    def go(q, what: str) -> None:
        if q is None:
            return
        if float(np.max(np.abs(np.asarray(robot.get_joint_configuration()) - q))) < np.radians(0.5):
            return  # already there
        print(f"  [Gesture] arm -> {what}")
        move_to_joint_safe(robot, np.asarray(q), -0.072, None, cfg, step_name=what)

    gestures.on_wake = lambda: go(q_listen, f"listen pose ({listen_pose})")
    gestures.on_idle = lambda: go(q_home, "start pose")


def make_park_fn(
    robot,
    cfg: ScrapeGraspConfig,
    *,
    get_obstacles_fn: Callable[[], dict[str, ObjectPose]] | None = None,
    get_table_z_fn: Callable[[], float] | None = None,
    home_q=None,
) -> Callable[[], None] | None:
    """MoveJ (collision-free) before every rescan: to ``home_q`` (the start pose) if given, else poses/park.json."""
    if robot is None:
        return None
    if home_q is not None:
        q_home = np.asarray(home_q, dtype=float)

        def home() -> None:
            print("  [Vision] back to the start pose before rescanning")
            obs = get_obstacles_fn() if get_obstacles_fn is not None else None
            tz = float(get_table_z_fn()) if get_table_z_fn is not None else -0.0703
            move_to_joint_safe(robot, q_home, tz, obs, cfg, step_name="start_pose", fingers_open=True)

        return home
    if not PARK_POSE.exists():
        print(f"  [Vision] WARNING: {PARK_POSE.name} missing -> rescans happen with the arm wherever it is "
              "(record one out of camera view: uv run python scripts/fairino_teach.py record park)")
        return None
    import json

    q = np.radians(json.loads(PARK_POSE.read_text())["joints_deg"][0])

    def park() -> None:
        print("  [Vision] parking the arm out of camera view (poses/park.json) before rescanning")
        obs = get_obstacles_fn() if get_obstacles_fn is not None else None
        tz = float(get_table_z_fn()) if get_table_z_fn is not None else -0.0703
        move_to_joint_safe(robot, q, tz, obs, cfg, step_name="park", fingers_open=True)

    return park


def refresh_pose(rescan_fn: Callable[[], list] | None, park_fn: Callable[[], None] | None,
                 label: str, last_pose: ObjectPose,
                 other_poses: dict[str, ObjectPose] | None = None) -> ObjectPose:
    """Look again right before moving ``label``: park, rescan, take the detection of ``label`` closest to its last pose."""
    if rescan_fn is None:
        return last_pose
    if park_fn is not None:
        park_fn()
    try:
        objs = rescan_fn()
    except Exception as exc:
        print(f"  [Vision] rescan failed ({exc}); using last known pose of '{label}'")
        return last_pose
    cands = [o for o in objs if canonical_label(o.label) == label]
    if not cands:
        print(f"  [Vision] '{label}' not seen in the fresh scan; using last known pose ({last_pose.x:+.3f}, {last_pose.y:+.3f})")
        return last_pose
    o = min(cands, key=lambda o: float(np.hypot(*(np.asarray(o.position[:2]) - last_pose.xy))))
    oxy = np.asarray(o.position[:2], dtype=float)
    d_m = float(np.linalg.norm(oxy - last_pose.xy))
    if d_m > 0.12 and other_poses:
        near_other = any(
            k != label and float(np.linalg.norm(oxy - p.xy)) < 0.06
            for k, p in other_poses.items()
        )
        if near_other:
            print(f"  [Vision] '{label}' candidate ({oxy[0]:+.3f}, {oxy[1]:+.3f}) belongs to another tracked object; keeping ({last_pose.x:+.3f}, {last_pose.y:+.3f})")
            return last_pose
    new = ObjectPose(float(o.position[0]), float(o.position[1]), o.yaw, footprint=getattr(o, "footprint", None))
    d_mm = d_m * 1000.0
    print(f"  [Vision] fresh scan: {label} at ({new.x:+.3f}, {new.y:+.3f}) m ({d_mm:.0f} mm from last known)")
    return new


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
    pause_monitor: OpenPalmPauseMonitor | None = None,
    verify_rescan_fn: Callable[[], list] | None = None,
    verify_grab_fn: Callable[[], list] | None = None,
    rescan_fn: Callable[[], list] | None = None,
    park_fn: Callable[[], None] | None = None,
) -> None:
    """Move all detected objects into their set-table positions in ``SET_ORDER`` (rescanning before each move)."""
    print("\n=== STEP 1: SETTING THE TABLE ===")
    if pause_monitor is not None:
        pause_monitor.set_armed(True)
    try:
        for label in SET_ORDER:
            if pause_monitor is not None and not pause_monitor.checkpoint():
                print("  [Safety] Aborting set_the_table on user gesture.")
                return
            if label not in current_poses:
                print(f"  [Skip] '{label}' was not detected on the table.")
                continue
            if label not in targets:
                print(f"  [Skip] No set-table target configured for '{label}'.")
                continue

            while True:
                try:
                    from_pose = current_poses[label] = refresh_pose(
                        rescan_fn, park_fn, label, current_poses[label], other_poses=current_poses,
                    )
                    to_pose = targets[label]
                    ond_at_target = (
                        "onderleggertje" in current_poses
                        and is_plate_on_onderlegger_xy(to_pose.xy, current_poses["onderleggertje"].xy)
                    )
                    place_stack_z = PLATE_ON_ONDERLEGGER_Z_M if (label == "paper_plate" and ond_at_target) else 0.0

                    print(f"\n-> Placing {label} at ({to_pose.x:+.3f}, {to_pose.y:+.3f}) m"
                          + (f", yaw={np.degrees(to_pose.yaw):.0f} deg" if to_pose.yaw is not None else ""))
                    verified_ok = True
                    verified_obs: ObjectPose | None = None
                    for attempt in range(2):
                        try:
                            mv_kw: dict[str, Any] = {
                                "place_stack_z_m": place_stack_z,
                                "cfg": cfg,
                                "close_fn": close_fn,
                                "dry_run": dry_run,
                                "scene_tracker": scene_tracker,
                                "obstacles": current_poses,
                            }
                            if verify_grab_fn is not None:
                                mv_kw["verify_grab_fn"] = verify_grab_fn
                            moved = move_object(robot, gripper, label, from_pose, to_pose, table_z, **mv_kw)
                        except _MOVE_ERRORS as exc:
                            print(f"  [Error] Could not place '{label}': {exc}. Skipping to next item.")
                            moved = False
                            break
                        if not moved or dry_run or verify_rescan_fn is None:
                            break
                        if park_fn is not None:
                            park_fn()
                        verified_ok, verified_obs = _verify_object_moved(verify_rescan_fn, label, from_pose, to_pose)
                        if verified_ok:
                            break
                        if attempt == 0:
                            obs_str = f"({verified_obs.x:+.3f}, {verified_obs.y:+.3f})" if verified_obs else "start"
                            print(f"  [Verify] '{label}' still near start {obs_str} — retrying grasp once!")
                            from_pose = verified_obs or from_pose
                    if moved:
                        if verified_ok:
                            current_poses[label] = to_pose
                        else:
                            current_poses[label] = verified_obs or from_pose
                    break
                except MotionInterrupted:
                    if not _retry_after_stop(pause_monitor, label):
                        print("  [Safety] Aborting set_the_table on user gesture.")
                        return

        if "lid" in current_poses and "coffee_cup" in current_poses and not _is_lid_on_cup(current_poses):
            if pause_monitor is None or pause_monitor.checkpoint():
                lid_pose = current_poses["lid"]
                cup_pose = current_poses["coffee_cup"]
                print(f"\n-> Putting lid onto coffee_cup at ({cup_pose.x:+.3f}, {cup_pose.y:+.3f}) m")
                try:
                    put_lid_on_cup(
                        robot, gripper, lid_pose, cup_pose, table_z,
                        cfg=cfg, close_fn=close_fn, dry_run=dry_run, scene_tracker=scene_tracker,
                        obstacles=current_poses,
                    )
                except MotionInterrupted:
                    _retry_after_stop(pause_monitor, "lid")  # either way: lid skipped this time
                    return
                except _MOVE_ERRORS as exc:
                    print(f"  [Error] Could not put lid on coffee_cup: {exc}. Skipping lid.")
                else:
                    current_poses["lid"] = cup_pose
    finally:
        if pause_monitor is not None:
            pause_monitor.set_armed(False)

    print("\n=== TABLE IS SET ===")


def rescan_scene(rescan_fn: Callable[[], list], current_poses: dict[str, ObjectPose],
                 footprints: dict[str, np.ndarray] | None) -> bool:
    """Fresh scan -> update ``current_poses`` / ``footprints`` in place (per label: the detection closest to its last
    known pose; labels not seen keep their last pose). True if the scan returned anything."""
    try:
        objs = rescan_fn()
    except Exception as exc:  # noqa: BLE001
        print(f"  [Vision] rescan failed ({exc}); keeping the last known positions")
        return False
    if not objs:
        print("  [Vision] rescan saw nothing; keeping the last known positions")
        return False
    best: dict[str, Any] = {}
    for o in objs:
        try:
            label = canonical_label(o.label)
        except ValueError:
            continue
        last = current_poses.get(label)
        d = 0.0 if last is None else float(np.hypot(*(np.asarray(o.position[:2], float) - last.xy)))
        if label not in best or d < best[label][0]:
            best[label] = (d, o)
    for label, (d, o) in best.items():
        current_poses[label] = ObjectPose(float(o.position[0]), float(o.position[1]), o.yaw)
        fp = np.asarray(getattr(o, "footprint", ()), dtype=float).reshape(-1, 2)
        if footprints is not None and len(fp) >= 3:
            footprints[label] = fp
    print("  [Vision] rescanned: " + ", ".join(f"{k} ({v.x:+.3f}, {v.y:+.3f})" for k, v in sorted(current_poses.items())))
    return True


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
    verify_grab_fn: Callable[[], list] | None = None,
    pause_monitor: OpenPalmPauseMonitor | None = None,
    rescan_fn: Callable[[], list] | None = None,
    park_fn: Callable[[], None] | None = None,
) -> None:
    """Wait for hand gestures: point selects the closest object, point again = destination, thumbs up = move it
    (open palm stops the arm). Thumbs up without a selection ends (-> cleanup). With ``rescan_fn``: every OPEN PALM
    wake (arm to the listen pose) rescans the table before the POINT is taken."""
    print("\n=== STEP 2: INTERACTIVE MODE (point to move an object, thumbs up to clean up) ===")
    if hasattr(gestures, "set_objects"):
        gestures.set_objects(current_poses, table_z, footprints)
    prev_wake = getattr(gestures, "on_wake", None)
    if rescan_fn is not None and prev_wake is not None:
        def wake_and_rescan() -> None:
            prev_wake()  # arm to the listen pose
            if rescan_scene(rescan_fn, current_poses, footprints) and hasattr(gestures, "set_objects"):
                gestures.set_objects(current_poses, table_z, footprints)

        gestures.on_wake = wake_and_rescan
    try:
        loop_rescan = None if (rescan_fn is not None and prev_wake is not None) else rescan_fn
        _interactive_loop(robot, gripper, current_poses, table_z, gestures, footprints=footprints,
                          max_pick_dist_m=max_pick_dist_m, cfg=cfg, close_fn=close_fn, dry_run=dry_run,
                          scene_tracker=scene_tracker, verify_grab_fn=verify_grab_fn, pause_monitor=pause_monitor,
                          rescan_fn=loop_rescan, park_fn=park_fn)
    finally:
        if rescan_fn is not None and prev_wake is not None:
            gestures.on_wake = prev_wake


def _interactive_loop(robot, gripper, current_poses, table_z, gestures, *, footprints, max_pick_dist_m, cfg,
                      close_fn, dry_run, scene_tracker, verify_grab_fn, pause_monitor,
                      rescan_fn=None, park_fn=None) -> None:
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
            from_pose = current_poses[label] = refresh_pose(
                rescan_fn, park_fn, label, current_poses[label], other_poses=current_poses,
            )
            print(f"\n  [Gesture] {event.kind.upper()} at ({event.xy[0]:+.3f}, {event.xy[1]:+.3f}) -> selected '{label}'"
                  " (arm waits: POINT where it should go, then THUMBS UP)")
            # 2nd point = destination, THUMBS UP confirms (THUMBS DOWN / OPEN PALM / timeout = cancel)
            try:
                drop_xy = gestures.wait_for_drop_xy(label=label)
            except TypeError:  # gesture source without the label argument
                drop_xy = gestures.wait_for_drop_xy()
            if drop_xy is None:
                print(f"  [Gesture] Cancelled — '{label}' stays where it is.")
                continue
            to_pose = ObjectPose(x=float(drop_xy[0]), y=float(drop_xy[1]), yaw=from_pose.yaw)
            pick_stack_z = PLATE_ON_ONDERLEGGER_Z_M if (label == "paper_plate" and _is_plate_on_onderlegger(current_poses)) else 0.0
            place_stack_z = (
                PLATE_ON_ONDERLEGGER_Z_M
                if (
                    label == "paper_plate"
                    and "onderleggertje" in current_poses
                    and is_plate_on_onderlegger_xy(to_pose.xy, current_poses["onderleggertje"].xy)
                )
                else 0.0
            )
            lid_rode_along = (label == "coffee_cup" and _is_lid_on_cup(current_poses))
            print(f"  [Gesture] Moving '{label}' to ({to_pose.x:+.3f}, {to_pose.y:+.3f})  (OPEN PALM = stop)")
            moved = False
            if pause_monitor is not None:
                pause_monitor.set_armed(True)
            try:
                while True:
                    try:
                        mv_kw = {
                            "pick_stack_z_m": pick_stack_z,
                            "place_stack_z_m": place_stack_z,
                            "cfg": cfg,
                            "close_fn": close_fn,
                            "dry_run": dry_run,
                            "scene_tracker": scene_tracker,
                            "obstacles": current_poses,
                        }
                        if verify_grab_fn is not None:
                            mv_kw["verify_grab_fn"] = verify_grab_fn
                        moved = move_object(robot, gripper, label, from_pose, to_pose, table_z, **mv_kw)
                        break
                    except MotionInterrupted:
                        if not _retry_after_stop(pause_monitor, label):
                            print("  [Safety] Move aborted -> back to idle.")
                            break
                    except _MOVE_ERRORS as exc:
                        print(f"  [Error] Can't move '{label}' there: {exc}. Try another spot.")
                        break
            finally:
                if pause_monitor is not None:
                    pause_monitor.set_armed(False)
            if not moved:
                continue
            if footprints is not None and label in footprints:
                footprints[label] = footprints[label] + (to_pose.xy - from_pose.xy)
            current_poses[label] = to_pose
            if lid_rode_along:
                current_poses["lid"] = to_pose
            if hasattr(gestures, "set_objects"):
                gestures.set_objects(current_poses, table_z, footprints)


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
    pause_monitor: OpenPalmPauseMonitor | None = None,
    verify_grab_fn: Callable[[], list] | None = None,
    rescan_fn: Callable[[], list] | None = None,
    park_fn: Callable[[], None] | None = None,
) -> None:
    """Return every object to its saved start pose in ``CLEANUP_ORDER`` (rescanning before each move)."""
    print("\n=== STEP 3: CLEANING THE TABLE ===")
    if pause_monitor is not None:
        pause_monitor.set_armed(True)
    try:
        for label in CLEANUP_ORDER:
            if pause_monitor is not None and not pause_monitor.checkpoint():
                print("  [Safety] Aborting cleanup on user gesture.")
                return
            if label not in start_poses or label not in current_poses:
                continue

            from_pose = current_poses[label] = refresh_pose(
                rescan_fn, park_fn, label, current_poses[label], other_poses=current_poses,
            )
            to_pose = start_poses[label]
            pick_stack_z = PLATE_ON_ONDERLEGGER_Z_M if (label == "paper_plate" and _is_plate_on_onderlegger(current_poses)) else 0.0
            place_stack_z = (
                PLATE_ON_ONDERLEGGER_Z_M
                if (
                    label == "paper_plate"
                    and "onderleggertje" in current_poses
                    and is_plate_on_onderlegger_xy(to_pose.xy, current_poses["onderleggertje"].xy)
                )
                else 0.0
            )

            print(f"\n-> Returning {label} to start position ({to_pose.x:+.3f}, {to_pose.y:+.3f}) m"
                  + (f", yaw={np.degrees(to_pose.yaw):.0f} deg" if to_pose.yaw is not None else ""))
            lid_rode_along = (label == "coffee_cup" and _is_lid_on_cup(current_poses))
            moved = False
            reach_retries = 0
            while True:
                try:
                    mv_kw = {
                        "pick_stack_z_m": pick_stack_z,
                        "place_stack_z_m": place_stack_z,
                        "cfg": cfg,
                        "close_fn": close_fn,
                        "dry_run": dry_run,
                        "scene_tracker": scene_tracker,
                        "obstacles": current_poses,
                    }
                    if verify_grab_fn is not None:
                        mv_kw["verify_grab_fn"] = verify_grab_fn
                    moved = move_object(robot, gripper, label, from_pose, to_pose, table_z, **mv_kw)
                    break
                except MotionInterrupted:
                    if not _retry_after_stop(pause_monitor, label):
                        print("  [Safety] Aborting cleanup on user gesture.")
                        return
                except _MOVE_ERRORS as exc:
                    # Start spot at the edge of the arm's reach: pull the target 2 cm toward the base and retry.
                    r = float(np.hypot(to_pose.x, to_pose.y))
                    if "IK" in str(exc) and reach_retries < 3 and r > 0.1:
                        reach_retries += 1
                        k = (r - 0.02) / r
                        to_pose = ObjectPose(to_pose.x * k, to_pose.y * k, to_pose.yaw)
                        print(f"  [Reach] IK failed; retrying with target pulled in to ({to_pose.x:+.3f}, {to_pose.y:+.3f}) m")
                        continue
                    print(f"  [Error] Could not return '{label}': {exc}. Continuing cleanup.")
                    break
            if moved:
                current_poses[label] = to_pose
                if lid_rode_along:
                    current_poses["lid"] = to_pose
    finally:
        if pause_monitor is not None:
            pause_monitor.set_armed(False)

    print("\n=== TABLE CLEANUP DONE ===")


class TableDemoPipeline:
    """Explicit state machine driving the full table demo and publishing phase transitions."""

    def __init__(
        self,
        robot,
        gripper,
        get_objects_fn: Callable[[], list],
        gestures=None,
        targets: dict[str, ObjectPose] = TABLE_SETTING_TARGETS,
        *,
        cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
        close_fn: Callable | None = None,
        dry_run: bool = False,
        bus=None,
        verify_rescan: bool = False,
        rescan_each_move: bool = True,
        verify_pick: bool = True,
        home_q=None,
    ) -> None:
        self.home_q = home_q  # start pose: the arm returns here + rescans before every pick
        self.robot = robot
        self.rescan_each_move = rescan_each_move
        self.verify_pick = verify_pick
        self.gripper = gripper
        self.get_objects_fn = get_objects_fn
        self.gestures = gestures or TerminalGesturePlaceholder()
        self.targets = targets
        self.cfg = cfg
        self.close_fn = close_fn
        self.dry_run = dry_run
        self.bus = bus
        self.verify_rescan = verify_rescan
        self.pause_monitor = OpenPalmPauseMonitor(bus, robot=robot) if bus is not None else None
        self.phase = "idle"
        self.start_poses: dict[str, ObjectPose] = {}
        self.current_poses: dict[str, ObjectPose] = {}
        self.table_z: float = 0.0

    def _transition(self, phase: str) -> None:
        self.phase = phase
        if self.bus is not None:
            try:
                self.bus.publish(TOPIC_TASK_STATE, {
                    "phase": phase,
                    "poses": {
                        k: {"x": float(v.x), "y": float(v.y), "yaw": v.yaw}
                        for k, v in self.current_poses.items()
                    },
                    "table_z": self.table_z,
                    "ts": time.time(),
                })
            except Exception:
                pass

    def run(self) -> tuple[dict[str, ObjectPose], dict[str, ObjectPose]]:
        self._transition("wait_start")
        self.gestures.wait_for_thumbs_up()

        self._transition("scan_table")
        objs = self.get_objects_fn()
        footprints = _extract_footprints(objs)
        self.start_poses, self.table_z = detect_and_save_initial_poses(lambda: objs)
        self.current_poses = dict(self.start_poses)

        tracker = SceneObjectTracker(self.robot, self.table_z) if not self.dry_run else None
        rescan_fn = self.get_objects_fn if self.rescan_each_move else None
        verify_grab_fn = (
            self.get_objects_fn
            if (self.verify_pick and self.rescan_each_move and not self.dry_run)
            else None
        )
        park_fn = (
            make_park_fn(
                self.robot,
                self.cfg,
                get_obstacles_fn=lambda: self.current_poses,
                get_table_z_fn=lambda: self.table_z,
                home_q=self.home_q,
            )
            if (self.rescan_each_move and not self.dry_run)
            else None
        )
        try:
            if tracker is not None:
                tracker.set_all_resting(self.current_poses)

            self._transition("set_table")
            set_the_table(
                self.robot, self.gripper, self.current_poses, self.table_z, self.targets,
                cfg=self.cfg, close_fn=self.close_fn, dry_run=self.dry_run, scene_tracker=tracker,
                pause_monitor=self.pause_monitor,
                verify_rescan_fn=self.get_objects_fn if self.verify_rescan else None,
                verify_grab_fn=verify_grab_fn,
                rescan_fn=rescan_fn, park_fn=park_fn,
            )
            if footprints:
                for lbl, pose in self.current_poses.items():
                    if lbl in footprints and lbl in self.start_poses:
                        footprints[lbl] = footprints[lbl] + (pose.xy - self.start_poses[lbl].xy)

            self._transition("interactive")
            handle_interactive_taps(
                self.robot, self.gripper, self.current_poses, self.table_z, self.gestures,
                footprints=footprints, cfg=self.cfg, close_fn=self.close_fn, dry_run=self.dry_run,
                scene_tracker=tracker, verify_grab_fn=verify_grab_fn, pause_monitor=self.pause_monitor,
                rescan_fn=None if self.dry_run else self.get_objects_fn, park_fn=park_fn,
            )

            self._transition("cleanup")
            clean_the_table(
                self.robot, self.gripper, self.current_poses, self.start_poses, self.table_z,
                cfg=self.cfg, close_fn=self.close_fn, dry_run=self.dry_run, scene_tracker=tracker,
                pause_monitor=self.pause_monitor, verify_grab_fn=verify_grab_fn,
                rescan_fn=rescan_fn, park_fn=park_fn,
            )
        finally:
            if tracker is not None:
                tracker.close()

        self._transition("done")
        return self.start_poses, self.current_poses


def watch_and_move_objects(
    robot,
    gripper,
    get_objects_fn: Callable[[], list],
    targets: dict[str, ObjectPose] = TABLE_SETTING_TARGETS,
    *,
    pos_tol_m: float = 0.030,
    yaw_tol_rad: float = float(np.radians(15.0)),
    poll_interval_s: float = 0.4,
    max_cycles: int | None = None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
    bus=None,
    verify_pick: bool = True,
) -> int:
    """Continuously poll ``get_objects_fn()`` and move any out-of-place object to ``targets[label]``."""
    from robot.transforms import wrap_half_turn

    def _pub(phase: str, detected_map: dict[str, Any], table_z_val: float) -> None:
        if bus is None:
            return
        try:
            bus.publish(TOPIC_TASK_STATE, {
                "phase": phase,
                "poses": {
                    k: {"x": float(v.position[0]), "y": float(v.position[1]), "yaw": v.yaw}
                    for k, v in detected_map.items()
                },
                "table_z": table_z_val,
                "ts": time.time(),
            })
        except Exception:
            pass

    print("\n=== WATCH MODE: monitoring vision for objects to move (Ctrl+C to stop) ===")
    moved_total = 0
    cycles = 0
    last_idle_key = None
    warned_unreachable: set[tuple] = set()

    while max_cycles is None or cycles < max_cycles:
        cycles += 1
        objs = get_objects_fn()
        if not objs:
            if last_idle_key != "empty":
                print("  [Watch] No objects detected on table — spawn an object in the simulator to test!")
                last_idle_key = "empty"
                _pub("watch_empty", {}, 0.0)
            if max_cycles is None or cycles < max_cycles:
                time.sleep(poll_interval_s)
            continue

        detected: dict[str, Any] = {}
        for o in objs:
            try:
                lbl = canonical_label(o.label)
            except ValueError:
                continue
            if lbl not in detected:
                detected[lbl] = o
        tz = float(objs[0].table_z)

        action_taken = False
        for lbl in SET_ORDER:
            if lbl not in detected or lbl not in targets:
                continue
            obj = detected[lbl]
            tgt = targets[lbl]
            ox, oy, _ = (float(v) for v in obj.position)
            xy_err = float(np.hypot(ox - tgt.x, oy - tgt.y))
            yaw_err = (
                abs(float(wrap_half_turn(float(obj.yaw) - float(tgt.yaw))))
                if (tgt.yaw is not None and obj.yaw is not None)
                else 0.0
            )
            if xy_err <= pos_tol_m and yaw_err <= yaw_tol_rad:
                continue

            warn_key = (lbl, round(ox, 2), round(oy, 2))
            if warn_key in warned_unreachable:
                continue

            from_pose = ObjectPose(x=ox, y=oy, yaw=obj.yaw, footprint=getattr(obj, "footprint", None))
            ond = detected.get("onderleggertje")
            ond_at_from = ond is not None and is_plate_on_onderlegger_xy((ox, oy), ond.position[:2])
            ond_at_tgt = ond is not None and is_plate_on_onderlegger_xy(tgt.xy, ond.position[:2])
            pick_stack_z = PLATE_ON_ONDERLEGGER_Z_M if (lbl == "paper_plate" and ond_at_from) else 0.0
            place_stack_z = PLATE_ON_ONDERLEGGER_Z_M if (lbl == "paper_plate" and ond_at_tgt) else 0.0

            yaw_note = "" if tgt.yaw is None else f", target yaw={np.degrees(tgt.yaw):.0f} deg"
            print(
                f"\n[Watch] Noticed '{lbl}' at ({ox:+.3f}, {oy:+.3f}) m (conf {obj.confidence:.2f}) "
                f"-> moving to ({tgt.x:+.3f}, {tgt.y:+.3f}) m{yaw_note}"
            )
            _pub(f"watch_moving:{lbl}", detected, tz)
            detected_poses = {
                k: ObjectPose(float(v.position[0]), float(v.position[1]), v.yaw)
                for k, v in detected.items()
            }
            tracker = SceneObjectTracker(robot, tz) if not dry_run else None
            if tracker is not None:
                tracker.set_all_resting(detected_poses)
            try:
                ok = move_object(
                    robot,
                    gripper,
                    lbl,
                    from_pose,
                    tgt,
                    tz,
                    pick_stack_z_m=pick_stack_z,
                    place_stack_z_m=place_stack_z,
                    cfg=cfg,
                    close_fn=close_fn,
                    dry_run=dry_run,
                    scene_tracker=tracker,
                    obstacles=detected_poses,
                    verify_grab_fn=get_objects_fn if (verify_pick and not dry_run) else None,
                )
            except _MOVE_ERRORS as exc:
                print(f"  [Watch] Could not move '{lbl}' from ({ox:+.3f}, {oy:+.3f}) m: {exc}")
                warned_unreachable.add(warn_key)
                continue
            finally:
                if tracker is not None:
                    tracker.close()

            if ok:
                moved_total += 1
                action_taken = True
                last_idle_key = None
                warned_unreachable.clear()
            break  # Re-scan vision before picking the next object

        if not action_taken:
            settled_key = ("settled", tuple(sorted(detected.keys())))
            if last_idle_key != settled_key:
                names = ", ".join(sorted(detected.keys()))
                print(f"  [Watch] Table settled ({names} in place). Spawn or move an object to trigger motion...")
                last_idle_key = settled_key
                _pub("watch_settled", detected, tz)
            if max_cycles is None or cycles < max_cycles:
                time.sleep(poll_interval_s)

    return moved_total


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
    bus=None,
    rescan_each_move: bool = True,
) -> tuple[dict[str, ObjectPose], dict[str, ObjectPose]]:
    """Run the complete demo: thumbs up -> detect -> set table -> interactive taps -> thumbs up -> cleanup."""
    pipeline = TableDemoPipeline(
        robot,
        gripper,
        get_objects_fn,
        gestures=gestures,
        targets=targets,
        cfg=cfg,
        close_fn=close_fn,
        dry_run=dry_run,
        bus=bus,
        rescan_each_move=rescan_each_move,
    )
    return pipeline.run()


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
    p.add_argument("--bus", action="store_true",
                   help="use persistent perception_node / gripper_node over the IPC bus (starts in 0.1 s)")
    p.add_argument("--bus-addr", default=None, help="IPC bus address host:port (default 127.0.0.1:7667)")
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
    p.add_argument("--closing-axis", default="-x", choices=tuple(CLOSING_AXES),
                   help="tool-frame axis from left finger to right finger (default -x, verified 2026-12-03 15:17)")
    p.add_argument("--ip", default="192.168.58.2", help="Fairino controller IP (default 192.168.58.2)")
    p.add_argument("--sim", action="store_true", help="run on the simulated Fairino FR3")
    p.add_argument("--viewer", action="store_true", help="with --sim: show the MuJoCo viewer")
    p.add_argument("--no-gripper", action="store_true", help="skip connecting to the Halberd BLE gripper")
    p.add_argument("--real-gripper", action="store_true",
                   help="with --sim: drive the real physical MEGAGRIPPER over BLE alongside the simulated arm!")
    p.add_argument("--no-rescan", action="store_true",
                   help="do NOT park + rescan before every pick (default: look again before each move)")
    p.add_argument("--no-verify-pick", action="store_true",
                   help="disable post-lift camera check and alternate-side retry after each grab")
    p.add_argument("--verify-rescan", action="store_true",
                   help="re-scan vision after each set_table move and retry once if an object did not move")
    p.add_argument("--gripper-name", default="MEGAGRIPPER", help="Halberd BLE name (default MEGAGRIPPER)")
    p.add_argument("--speed", type=int, default=None, help="Fairino global speed override %% (default 30 real / 80 sim)")
    p.add_argument("--joint-speed", type=float, default=None, help="MoveJ speed [rad/s] (default 0.3 real / 1.5 sim)")
    p.add_argument("--linear-speed", type=float, default=None, help="MoveL speed [m/s] (default 0.02 real / 0.25 sim)")
    p.add_argument("--finger-speed", type=float, default=150.0, help="finger speed [%%/s] (default 150)")
    p.add_argument("--finger-delay", type=float, default=0.068, help="BLE + servo start delay [s] (default 0.068)")
    p.add_argument("--arm-lag", type=float, default=0.116, help="arm ServoCart lag [s] (default 0.116)")
    p.add_argument("--period", type=float, default=0.008, help="ServoCart period [s] (default 0.008)")
    p.add_argument("--gesture-camera", default=None,
                   help="camera spec for live hand gestures + pointing (e.g. 'zed', 'zed:wolf.local', '0'); default: terminal input")
    p.add_argument("--hand-calib", type=Path, default=None,
                   help="hand-point calibration JSON (default: vision/calib/hand_point.json)")
    p.add_argument("--no-mirror", action="store_true", help="disable selfie mirroring on --gesture-camera")
    p.add_argument("--watch", action="store_true",
                   help="continuously poll vision and move any newly spawned / displaced object to its target spot")
    p.add_argument("--watch-interval", type=float, default=0.4, help="seconds between vision scans in --watch mode")
    p.add_argument("--spawn-preset", action="store_true",
                   help="with --sim: reset/spawn the 4-object challenge set on the simulated table before starting")
    p.add_argument("--handshake", action="store_true", help="start with open-palm handshake in drag mode")
    p.add_argument("--offer-pose", default="handshake", help="poses/<name>.json for --handshake (default handshake)")
    p.add_argument("--listen-pose", default="listen",
                   help="poses/<name>.json: OPEN PALM moves the arm here, idle goes back to the start pose "
                        "(record: scripts/fairino_teach.py record listen --drag; 'none' = off)")
    p.add_argument("--shake-timeout", type=float, default=20.0, help="seconds without shake before returning (default 20)")
    p.add_argument("--payload", type=float, default=None, help="gripper mass [kg] for --handshake drag mode")
    p.add_argument("--cog", type=float, nargs=3, default=[0.0, 0.0, 50.0], help="payload CoM [mm] from flange")
    p.add_argument("--friction", type=float, nargs="+", default=None, help="drag friction compensation 0..1 (1 or 6 values)")
    args = p.parse_args()

    from ipc.bus import connect_bus
    from vision.node import SERVICE_SCAN_OBJECTS

    bus = None
    bus_perception: BusPerceptionClient | None = None
    try:
        bus = connect_bus(args.bus_addr, name="table_demo", auto_start=bool(args.bus))
        if args.bus and not bus.has_service(SERVICE_SCAN_OBJECTS):
            # Give a just-launched perception_node a short window before failing clearly instead of hanging on gestures.
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not bus.has_service(SERVICE_SCAN_OBJECTS):
                time.sleep(0.15)
            if not bus.has_service(SERVICE_SCAN_OBJECTS) and not (args.camera or args.from_json or args.fake_detections):
                bus.close()
                raise SystemExit(
                    "perception_node is not registered on the IPC bus ('vision/scan_objects' missing).\n"
                    "Use `uv run python scripts/launch_demo.py"
                    + (" --sim" if args.sim else "")
                    + "` or start `scripts/perception_node.py` first."
                )
        if args.bus or bus.has_service(SERVICE_SCAN_OBJECTS):
            bus_perception = BusPerceptionClient(bus, frames=args.frames)
            print("[table_demo] Connected to persistent perception_node on IPC bus.")
    except SystemExit:
        raise
    except Exception:
        if args.bus:
            raise
        bus = None

    if args.sim and not args.camera and not args.from_json and not args.fake_detections and bus_perception is None:
        args.camera = "sim"
    if not args.camera and not args.from_json and not args.fake_detections and bus_perception is None:
        raise SystemExit("Provide --bus, --camera <spec>, --from-json <path>, or --fake-detections")

    if args.sim and (args.camera == "sim" or args.spawn_preset or args.bus):
        from sim.fairino.sim_objects import load_sim_objects, spawn_demo_set

        if args.spawn_preset or (not args.watch and not load_sim_objects()):
            print("[SIM] Spawning 4-object challenge set on simulated table...")
            spawn_demo_set()

    if args.speed is None:
        args.speed = 80 if args.sim else 30
    if args.joint_speed is None:
        args.joint_speed = 1.5 if args.sim else 0.3
    if args.linear_speed is None:
        args.linear_speed = 0.25 if args.sim else 0.02

    cfg = ScrapeGraspConfig(
        surface_z_offset_m=args.hover_mm / 1000.0,
        closing_axis=args.closing_axis,
        joint_speed=args.joint_speed,
        linear_speed=args.linear_speed,
        finger_speed=args.finger_speed,
        finger_delay=args.finger_delay,
        arm_lag=args.arm_lag,
        period=args.period,
        camera_xy=default_camera_xy(args.calib),
    )

    gestures_ref: list[Any] = [None]
    locator_ref: list[Any] = [None]

    def get_objects() -> list:
        if args.fake_detections:
            return make_fake_detections()
        if args.from_json:
            from vision.api import load_json

            return load_json(args.from_json)
        if bus_perception is not None and not args.camera:
            return bus_perception.get_objects(frames=args.frames)
        if bus_perception is not None and bus.has_service(SERVICE_SCAN_OBJECTS):
            return bus_perception.get_objects(frames=args.frames)
        if args.camera:
            if args.sim and args.camera != "sim":
                from vision.calibration import DEFAULT_CALIB

                calib_path = Path(args.calib) if args.calib else Path(DEFAULT_CALIB)
                if not calib_path.exists():
                    print(f"  [SIM] {calib_path} not found — using built-in fake table detections instead of --camera {args.camera}.")
                    return make_fake_detections()
            if locator_ref[0] is None:
                from vision.api import ObjectLocator

                seg_kw = {"conf": args.conf} if args.seg == "yoloe" else None
                x0, x1, y0, y1 = args.workspace
                cam_or_spec = args.camera
                g = gestures_ref[0]
                if g is not None and hasattr(g, "cam") and (
                    args.camera == args.gesture_camera or {args.camera, args.gesture_camera} == {"zed", "zed-uvc"}
                ):
                    cam_or_spec = g.cam
                locator_ref[0] = ObjectLocator(
                    cam_or_spec, calib=args.calib, seg=args.seg, seg_kw=seg_kw,
                    frames=args.frames, workspace=((x0, x1), (y0, y1)),
                )
            return locator_ref[0].get_objects(frames=args.frames)
        raise RuntimeError("No object source configured.")

    def _make_gestures():
        if bus_perception is not None and (args.bus or not args.gesture_camera):
            return bus_perception
        if args.gesture_camera:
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

    def _cleanup_resources(gestures_obj, gripper_obj) -> None:
        if locator_ref[0] is not None:
            try:
                locator_ref[0].close()
            except Exception:
                pass
        if gestures_obj is not None and hasattr(gestures_obj, "close"):
            try:
                gestures_obj.close()
            except Exception:
                pass
        if gripper_obj is not None:
            try:
                gripper_obj.disconnect()
            except Exception:
                pass
        if bus is not None:
            try:
                bus.close()
            except Exception:
                pass

    if args.dry_run:
        gestures = None if args.watch else _make_gestures()
        try:
            if args.watch:
                watch_and_move_objects(
                    None, None, get_objects, poll_interval_s=args.watch_interval, max_cycles=1,
                    cfg=cfg, dry_run=True, bus=bus,
                )
            else:
                run_demo(None, None, get_objects, gestures=gestures, cfg=cfg, dry_run=True, bus=bus)
        finally:
            _cleanup_resources(gestures, None)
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
            _cleanup_resources(None, None)
            return

        print(f"\nAbout to start the table demo (speed {args.speed}%, linear {args.linear_speed:.3f} m/s"
              + (f", +{args.hover_mm:g} mm hover" if args.hover_mm else "") + ").")
        print("Park the arm out of camera view! Area clear? E-stop in hand? Ctrl+C stops.")
        if not confirm(args):
            print("Aborted, nothing was sent.")
            _cleanup_resources(None, None)
            return

        gripper = None
        gestures = None
        try:
            if not args.watch or args.handshake:
                gestures = _make_gestures()
            if not args.no_gripper:
                from robot.gripper_node import connect_gripper

                use_sim_gripper = bool(args.sim and not args.real_gripper)
                gripper = connect_gripper(args.gripper_name, bus=bus, sim=use_sim_gripper)

            if args.fake_detections:
                preview_objs = make_fake_detections()
                preview_poses = {
                    canonical_label(o.label): ObjectPose(float(o.position[0]), float(o.position[1]), o.yaw)
                    for o in preview_objs
                }
                SceneObjectTracker(None, float(preview_objs[0].table_z)).set_all_resting(preview_poses)

            with armed(sdk, args.speed, gripper):
                q_home = np.asarray(robot.get_joint_configuration())  # idle pose = where the program started
                if args.handshake:
                    from tasks.handshake import run_handshake

                    run_handshake(
                        robot,
                        gestures=gestures,
                        gripper=gripper,
                        offer_pose=args.offer_pose,
                        sim=args.sim,
                        joint_speed=args.joint_speed,
                        shake_timeout=args.shake_timeout,
                        payload=args.payload,
                        cog=args.cog,
                        friction=args.friction,
                    )
                live_verify = not args.no_verify_pick and not args.from_json and not args.fake_detections
                robot = InterruptibleRobot(robot)  # OPEN PALM can stop it mid-move (handshake keeps the raw arm)
                if gestures is not None and args.listen_pose != "none":
                    attach_palm_listen(robot, gestures, q_home, listen_pose=args.listen_pose, sim=args.sim, cfg=cfg)
                if args.watch:
                    watch_and_move_objects(
                        robot, gripper, get_objects, poll_interval_s=args.watch_interval, cfg=cfg, bus=bus,
                        verify_pick=live_verify,
                    )
                else:
                    TableDemoPipeline(
                        robot, gripper, get_objects, gestures=gestures, cfg=cfg, bus=bus,
                        verify_rescan=args.verify_rescan, rescan_each_move=not args.no_rescan,
                        verify_pick=live_verify, home_q=q_home,
                    ).run()
        except KeyboardInterrupt:
            print("Stopped by Ctrl+C.")
        finally:
            _cleanup_resources(gestures, gripper)


if __name__ == "__main__":
    main()
