"""Handshake detection from the arm's own TCP position while it is in drag mode (no camera needed).

    det = ShakeDetector(offer_tcp_xyz)
    every ~30 ms:  state = det.update(t, tcp_xyz)   # "waiting" | "touched" | "shaking" | "done"

touched : the TCP moved > TOUCH_MM from where it was offered (someone took the hand)
shaking : >= SHAKE_STROKES up/down strokes of >= SHAKE_AMP_MM each, within SHAKE_WINDOW s
done    : after shaking, the TCP stood still (< STILL_MM) for STILL_TIME s = they let go
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
import sys
import time

import numpy as np

TOUCH_MM = 8.0
SHAKE_AMP_MM = 12.0  # one stroke (up or down) must be at least this big
SHAKE_STROKES = 3  # up-down-up = a handshake
SHAKE_WINDOW = 4.0  # s
STILL_MM = 5.0
STILL_TIME = 1.5  # s
LIMIT_MARGIN_DEG = 10.0
POSES_DIR = Path(__file__).resolve().parents[1] / "poses"


class ShakeDetector:
    def __init__(self, xyz_ref):
        self.ref = np.asarray(xyz_ref, float)
        self.state = "waiting"
        self.stroke_times: list[float] = []
        self._dir = 0  # direction of the current stroke: +1 up, -1 down, 0 none yet
        self._ext = None  # z (mm) where the current stroke turned / its extreme so far
        self._hist = collections.deque()  # (t, xyz) of the last STILL_TIME s

    @property
    def strokes(self) -> int:
        return len(self.stroke_times)

    def update(self, t: float, xyz) -> str:
        p = np.asarray(xyz, float)
        z = p[2] * 1000.0
        if self.state == "waiting" and np.linalg.norm(p - self.ref) * 1000.0 > TOUCH_MM:
            self.state = "touched"

        if self._ext is None:
            self._ext = z
        if self._dir != 0 and (z - self._ext) * self._dir > 0:
            self._ext = z  # still going the same way: follow the extreme
        elif self._dir == 0 and abs(z - self._ext) >= SHAKE_AMP_MM:
            self._dir, self._ext = (1 if z > self._ext else -1), z  # first stroke
            self.stroke_times.append(t)
        elif self._dir != 0 and (self._ext - z) * self._dir >= SHAKE_AMP_MM:
            self._dir, self._ext = -self._dir, z  # turned around: a new stroke
            self.stroke_times.append(t)
        self.stroke_times = [s for s in self.stroke_times if t - s <= SHAKE_WINDOW]
        if self.state in ("waiting", "touched") and self.strokes >= SHAKE_STROKES:
            self.state = "shaking"

        self._hist.append((t, p))
        while t - self._hist[0][0] > STILL_TIME:
            self._hist.popleft()
        if self.state == "shaking" and t - self._hist[0][0] >= 0.9 * STILL_TIME:
            spread_mm = np.ptp(np.array([q for _, q in self._hist]), axis=0).max() * 1000.0
            if spread_mm < STILL_MM:
                self.state = "done"
        return self.state


def _scripts_dir() -> None:
    d = str(Path(__file__).resolve().parents[1] / "scripts")
    if d not in sys.path:
        sys.path.insert(0, d)


def wait_robot_state(sdk, cond, timeout: float = 3.0) -> bool:
    """Poll Fairino ``read_status(sdk)`` until ``cond(status)`` is True or timeout."""
    _scripts_dir()
    from fairino_check import read_status

    t_end = time.time() + timeout
    while time.time() < t_end:
        if cond(read_status(sdk)):
            return True
        time.sleep(0.05)
    return False


def load_pose_deg(name: str, poses_dir: Path = POSES_DIR) -> list[float] | None:
    f = poses_dir / f"{name}.json"
    return json.loads(f.read_text())["joints_deg"][0] if f.exists() else None


def sim_offer_pose(robot, q_start) -> np.ndarray:
    """Fallback offer pose in sim: 10 cm above the start pose."""
    T = robot.forward_kinematics(q_start)
    T[2, 3] += 0.10
    q = robot.inverse_kinematics(T)
    if q is None:
        raise RuntimeError("sim: could not compute a fallback offer pose; record poses/handshake.json")
    return np.asarray(q)


def resolve_offer_joints(robot, sdk, offer_pose: str = "handshake", sim: bool = False) -> np.ndarray:
    """Load/compute the handshake offer joint configuration and verify >= LIMIT_MARGIN_DEG from limits."""
    _scripts_dir()
    from fairino_teach import limit_problems, soft_limits

    q_start = np.asarray(robot.get_joint_configuration())
    offer = load_pose_deg(offer_pose)
    if offer is not None:
        q_offer = np.radians(offer)
    elif sim:
        q_offer = sim_offer_pose(robot, q_start)
    else:
        raise RuntimeError(
            f"No poses/{offer_pose}.json. Record the handshake pose first: "
            f"uv run python scripts/fairino_teach.py record {offer_pose} --drag"
        )
    limits = soft_limits(sdk)
    if limits is not None:
        bad = limit_problems(np.degrees(q_offer), limits)
        if bad:
            raise RuntimeError(f"Offer pose too close to joint limits (< {LIMIT_MARGIN_DEG:.0f} deg): " + "; ".join(bad))
    return q_offer


def _wait_move(action) -> None:
    if action is not None:
        action.wait(timeout=30.0)


def _drag_switch(sdk, on: bool) -> None:
    if on:
        if sdk.Mode(1) != 0 or sdk.DragTeachSwitch(1) != 0 or not wait_robot_state(sdk, lambda s: s["robot_state"] == 4, 2.0):
            raise RuntimeError("drag mode refused")
        return
    sdk.DragTeachSwitch(0)
    wait_robot_state(sdk, lambda s: s["robot_state"] != 4, 3.0)
    _scripts_dir()
    from fairino_check import read_status

    if read_status(sdk)["fault"] != (0, 0):
        sdk.ResetAllError()
        time.sleep(0.3)
    for _ in range(5):
        if sdk.Mode(0) == 0:
            return
        time.sleep(0.3)
    raise RuntimeError("automatic mode refused after drag")


def _set_handshake_fingers(gripper, state: str) -> None:
    """Drive optional Halberd gripper during handshake: 'open' (offer), 'hold' (35 % gentle), 'closed'."""
    if gripper is None:
        return
    try:
        if state == "open":
            gripper.set_speed(100)
            gripper.open(wait=False)
        elif state == "hold":
            if hasattr(gripper, "handshake_grip"):
                gripper.handshake_grip(wait=False)
            else:
                gripper.set_speed(80)
                gripper.set_both(35.0, 35.0, wait=False)
        elif state == "closed":
            gripper.set_speed(100)
            gripper.close(wait=False)
    except Exception as exc:
        print(f"  [Handshake] WARNING: gripper {state} failed ({exc})")


def friendly_nod(robot, *, joint_speed: float = 0.4, deg: float = 8.0) -> None:
    """Small polite wrist (J5) nod to acknowledge a guest or command."""
    try:
        q = np.asarray(robot.get_joint_configuration(), dtype=float)
        if q.shape != (6,):
            return
        q_down = q.copy()
        q_down[4] += np.radians(deg)
        _wait_move(robot.move_to_joint_configuration(q_down, joint_speed=joint_speed))
        _wait_move(robot.move_to_joint_configuration(q, joint_speed=joint_speed))
    except Exception:
        pass


def run_handshake(
    robot,
    gestures=None,
    *,
    gripper=None,
    offer_pose: str = "handshake",
    sim: bool = False,
    joint_speed: float = 0.3,
    shake_timeout: float = 20.0,
    payload: float | None = None,
    cog=(0.0, 0.0, 50.0),
    friction: list[float] | None = None,
    nod_on_complete: bool = True,
) -> bool:
    """Run one handshake cycle: wait open palm -> open & offer hand -> drag shake (soft close on touch) -> release & return."""
    sdk = robot.robot
    q_start = np.asarray(robot.get_joint_configuration())
    q_offer = resolve_offer_joints(robot, sdk, offer_pose=offer_pose, sim=sim)

    if payload is not None:
        robot.set_payload(payload, np.asarray(cog, float) / 1000.0)
    friction_on = False
    if friction:
        c = friction * 6 if len(friction) == 1 else friction
        if sdk.FrictionCompensationOnOff(1) == 0 and sdk.SetFrictionValue_level(c) == 0:
            friction_on = True
        else:
            print("  [Handshake] WARNING: friction compensation refused")

    try:
        if gestures is not None and hasattr(gestures, "wait_for_open_palm"):
            gestures.wait_for_open_palm()
        else:
            input("  [Handshake] Show OPEN PALM [press Enter to offer hand]: ")

        print("  [Handshake] Offering hand...")
        _set_handshake_fingers(gripper, "open")
        _wait_move(robot.move_to_joint_configuration(q_offer, joint_speed=joint_speed))
        _drag_switch(sdk, True)
        done = False
        fingers_closed_for_shake = False
        try:
            shake = ShakeDetector(robot.get_tcp_pose()[:3, 3])
            t0 = time.perf_counter()
            sim_anchor = None
            print("  [Handshake] Shake my hand, then let go...")
            while True:
                now = time.perf_counter()
                T = robot.get_tcp_pose()
                if sim and gestures is not None and hasattr(gestures, "sample_hand_y"):
                    hy = gestures.sample_hand_y()
                    if hy is not None:
                        y, size = hy
                        if sim_anchor is None:
                            sim_anchor = (y, T[2, 3])
                        Tn = T.copy()
                        Tn[2, 3] = sim_anchor[1] + np.clip((sim_anchor[0] - y) / size * 0.05, -0.1, 0.1)
                        sdk.sim_drag_to(Tn)
                        T = robot.get_tcp_pose()
                    else:
                        sim_anchor = None
                st = shake.update(now, T[:3, 3])
                if st in ("touched", "shaking") and not fingers_closed_for_shake:
                    _set_handshake_fingers(gripper, "hold")
                    fingers_closed_for_shake = True
                waited = now - t0
                if st == "done":
                    done = True
                    _set_handshake_fingers(gripper, "open")
                    print("  [Handshake] Nice to meet you!")
                    break
                if (st == "waiting" and waited > shake_timeout) or waited > 3 * shake_timeout:
                    _set_handshake_fingers(gripper, "open")
                    print("  [Handshake] No handshake detected, returning to start.")
                    break
                time.sleep(0.03)
        finally:
            _drag_switch(sdk, False)
        _wait_move(robot.move_to_joint_configuration(q_start, joint_speed=joint_speed))
        if done and nod_on_complete:
            friendly_nod(robot, joint_speed=joint_speed)
        return done
    finally:
        if friction_on:
            sdk.FrictionCompensationOnOff(0)
