"""Fairino FR3 arm motion wrapper (real robot + MuJoCo sim) with pre-move safety checks.

Wraps ``airo_robots.manipulators.hardware.fairino.Fairino`` (and ``sim/fairino/fake_sdk.py``
when ``sim=True``) while preserving all safety checks from ``scripts/fairino_check.py``:
workspace bounds, controller state checks, stationary drift check, joint soft-limit checks,
``--dry-run``, typed ``yes`` confirmation, ``StopMotion()`` on interrupt/error, and always
returning to manual mode on exit.
"""

from __future__ import annotations

import contextlib
import io
import os
import time
from dataclasses import dataclass

import numpy as np
from airo_robots.awaitable_action import ACTION_STATUS_ENUM
from scipy.spatial.transform import Rotation as R

from robot.base import SafetyError

DEFAULT_FAIRINO_IP = "192.168.58.2"

PROGRAM_STATE = {1: "stopped", 2: "RUNNING", 3: "PAUSED"}
ROBOT_STATE = {1: "stopped", 2: "MOVING", 3: "paused", 4: "DRAG MODE"}
ROBOT_MODE = {0: "automatic", 1: "manual"}


@dataclass
class FairinoSafetyLimits:
    """Workspace box [m] and joint limit margin [deg] checked before every motion."""

    x: tuple[float, float] = (-0.70, 0.70)
    y: tuple[float, float] = (-0.70, 0.70)
    z_min: float = -0.25  # venue table can sit below robot base z=0 (e.g. -0.07 m); tasks tighten via table_z
    z_max: float = 0.90
    joint_margin_deg: float = 2.0

    def check_pos(self, pos) -> None:
        x, y, z = pos
        ok = self.x[0] <= x <= self.x[1] and self.y[0] <= y <= self.y[1] and self.z_min <= z <= self.z_max
        if not ok:
            raise SafetyError(
                f"Target TCP position {np.round(pos, 3)} is outside the Fairino safety box "
                f"x={self.x} y={self.y} z=[{self.z_min}, {self.z_max}]."
            )


def read_status(sdk) -> dict:
    """Live status from the Fairino SDK state stream."""
    s = sdk.robot_state_pkg
    return {
        "mode": int(s.robot_mode),
        "program_state": int(s.program_state),
        "robot_state": int(s.robot_state),
        "enabled": int(s.rbtEnableState),
        "estop": int(s.EmergencyStop),
        "fault": (int(s.main_code), int(s.sub_code)),
    }


def print_status(st: dict) -> None:
    print(f"mode:          {ROBOT_MODE.get(st['mode'], st['mode'])}")
    print(f"program:       {PROGRAM_STATE.get(st['program_state'], st['program_state'])}")
    print(f"motion state:  {ROBOT_STATE.get(st['robot_state'], st['robot_state'])}")
    print(f"motors:        {'enabled' if st['enabled'] else 'disabled'} (raw {st['enabled']})")
    print(f"e-stop:        {'PRESSED' if st['estop'] else 'released'}")
    print(f"fault code:    {st['fault']}")


def problems_before_moving(st: dict) -> list[str]:
    p = []
    if st["program_state"] in (2, 3):
        p.append("a program is running or paused on the controller: stop it first")
    if st["robot_state"] == 4:
        p.append("the robot is in DRAG mode (hand-guiding): exit drag mode first")
    elif st["robot_state"] != 1:
        p.append(f"the robot is not standing still (motion state {st['robot_state']})")
    if st["estop"]:
        p.append("the e-stop is pressed")
    if st["fault"] != (0, 0):
        p.append(f"the controller reports a fault {st['fault']}: clear it first")
    return p


def set_manual(sdk) -> bool:
    """Switch back to manual mode and verify it."""
    err = sdk.Mode(1)
    time.sleep(0.3)
    mode = read_status(sdk)["mode"]
    if err == 0 and mode == 1:
        print("Back in manual mode.")
        return True
    print(f"!! WARNING: robot is still in {ROBOT_MODE.get(mode, mode).upper()} mode (Mode(1) returned {err}).")
    print("!! Clear the fault and switch back:  uv run python scripts/fairino_check.py --reset --manual")
    return False


def _orthonormalize_se3(T: np.ndarray) -> np.ndarray:
    """Project a 4x4 matrix's 3x3 block onto SO(3) (handles rounded JSON matrices for spatialmath.SE3)."""
    out = np.array(T, dtype=float, copy=True)
    out[:3, :3] = R.from_matrix(out[:3, :3]).as_matrix()
    out[3, :] = [0.0, 0.0, 0.0, 1.0]
    return out


def _candidate_seeds_rad(xyz, q_ref_rad: np.ndarray) -> list[np.ndarray]:
    """Current config first, then Fairino +X/-X top-down and horizontal-wrist postures aimed at (x, y)."""
    az = float(np.degrees(np.arctan2(xyz[1], xyz[0])))
    az_opp = float((az + 360.0) % 360.0 - 180.0)
    az_c = float(np.clip(az, -170.0, 170.0))
    az_opp_c = float(np.clip(az_opp, -170.0, 170.0))
    return [
        q_ref_rad,
        np.radians([az_c, -90.0, -90.0, -90.0, 90.0, 0.0]),
        np.radians([az_c, -60.0, -90.0, -120.0, 90.0, 0.0]),
        np.radians([az_opp_c, -90.0, 90.0, -90.0, -90.0, 0.0]),
        np.radians([az_opp_c, -120.0, 90.0, -60.0, -90.0, 0.0]),
        np.radians([az_c, -125.0, -125.0, -100.0, az_c, 0.0]),
        np.radians([90.0, -70.0, 115.0, -50.0, 68.0, 0.0]),
    ]


class FairinoArm:
    """Safe Fairino FR3 motion wrapper over ``airo_robots...Fairino``.

    Use as a context manager: ``with FairinoArm(...) as arm: ...``.
    """

    def __init__(
        self,
        ip: str = DEFAULT_FAIRINO_IP,
        sim: bool = False,
        viewer: bool = False,
        speed_pct: int = 10,
        joint_speed: float = 0.3,
        linear_speed: float = 0.05,
        limits: FairinoSafetyLimits | None = None,
        dry_run: bool = False,
        confirm: bool = True,
        start_joints_deg=None,
    ) -> None:
        if not 1 <= speed_pct <= 100:
            raise ValueError(f"speed_pct must be 1..100, got {speed_pct}")
        if not 0 < joint_speed <= np.pi:
            raise ValueError(f"joint_speed must be in (0, pi] rad/s, got {joint_speed}")
        if not 0 < linear_speed <= 2.0:
            raise ValueError(f"linear_speed must be in (0, 2.0] m/s, got {linear_speed}")

        self.ip = "sim" if sim else ip
        self.sim = sim
        self.viewer = viewer
        self.speed_pct = int(speed_pct)
        self.joint_speed = float(joint_speed)
        self.linear_speed = float(linear_speed)
        self.limits = limits or FairinoSafetyLimits()
        self.dry_run = dry_run
        self.confirm = confirm

        self._armed = False
        self._closed = False
        self._soft_limits_deg: list[tuple[float, float]] | None = None
        self._dry_run_q_rad: np.ndarray | None = None

        import airo_robots.manipulators.hardware.fairino as airo_fairino

        if sim:
            from sim.fairino.fake_sdk import fake_fairino_module

            fake = fake_fairino_module(viewer=viewer, start_joints_deg=start_joints_deg)
            airo_fairino._import_fairino_api = lambda: fake

        self._hush = (
            (lambda: contextlib.nullcontext())
            if (os.environ.get("FAIRINO_VERBOSE") or sim)
            else (lambda: contextlib.redirect_stdout(io.StringIO()))
        )
        with self._hush():
            self.robot = airo_fairino.Fairino(self.ip)
        self.sdk = self.robot.robot
        if sim:
            print("[SIM] connected to the simulated Fairino FR3 (no real robot involved)")
        from ui.telemetry import publish_fairino

        self._stop_telemetry = publish_fairino(self.sdk, "sim" if sim else "real")
        time.sleep(0.2 if sim else 0.5)

    # ------------------------------------------------------------------ state & limits
    def status(self) -> dict:
        return read_status(self.sdk)

    def get_joints_rad(self) -> np.ndarray:
        return np.asarray(self.robot.get_joint_configuration(), dtype=float)

    def get_joints_deg(self) -> np.ndarray:
        return np.degrees(self.get_joints_rad())

    def get_tcp_pose(self) -> np.ndarray:
        """Current TCP 4x4 homogeneous pose in robot base frame [m, rad]."""
        return np.asarray(self.robot.get_tcp_pose(), dtype=float)

    def soft_limits_deg(self) -> list[tuple[float, float]]:
        if self._soft_limits_deg is None:
            err, lim = self.sdk.GetJointSoftLimitDeg()
            if err != 0 or not lim:
                raise RuntimeError(f"Could not read joint soft limits (err={err})")
            v = [float(x) for x in lim]
            self._soft_limits_deg = [(v[2 * i], v[2 * i + 1]) for i in range(6)]
        return self._soft_limits_deg

    def check_joints_safe(self, q_rad) -> None:
        q_deg = np.degrees(np.asarray(q_rad, float))
        if q_deg.shape != (6,):
            raise ValueError(f"Expected 6 joints, got {q_deg.shape}")
        margin = self.limits.joint_margin_deg
        bad = [
            f"J{i + 1} {j:.1f} deg not within [{lo + margin:.1f}, {hi - margin:.1f}]"
            for i, (j, (lo, hi)) in enumerate(zip(q_deg, self.soft_limits_deg()))
            if not (lo + margin <= j <= hi - margin)
        ]
        if bad:
            raise SafetyError("Joint target outside Fairino soft limits: " + "; ".join(bad))
        T_fk = np.asarray(self.robot.forward_kinematics(np.radians(q_deg)), dtype=float)
        self.limits.check_pos(T_fk[:3, 3])

    def current_joints_rad(self) -> np.ndarray:
        """Current joint angles, or last planned dry-run target when ``dry_run=True``."""
        if self.dry_run and self._dry_run_q_rad is not None:
            return self._dry_run_q_rad.copy()
        return self.get_joints_rad()

    # ------------------------------------------------------------------ IK & arming
    def solve_ik(
        self,
        T_base_tcp: np.ndarray,
        q_seed_rad: np.ndarray | None = None,
        allow_flip: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve IK for a 4x4 TCP pose, checking safety box and joint soft limits.

        If ``allow_flip=True``, also tests ``T_base_tcp @ Rz(pi)`` (180 deg wrist flip for a
        symmetric 2-finger gripper) and returns ``(q_rad, T_resolved)``.
        """
        T = _orthonormalize_se3(T_base_tcp)
        self.limits.check_pos(T[:3, 3])
        q_ref = self.current_joints_rad() if q_seed_rad is None else np.asarray(q_seed_rad, float)

        candidates = [T]
        if allow_flip:
            flip = np.eye(4)
            flip[:3, :3] = R.from_euler("z", np.pi).as_matrix()
            candidates.append(T @ flip)

        best: tuple[float, np.ndarray, np.ndarray] | None = None
        for T_cand in candidates:
            for seed in _candidate_seeds_rad(T_cand[:3, 3], q_ref):
                q_sol = self.robot.inverse_kinematics(T_cand, joint_configuration_near=seed)
                if q_sol is None:
                    continue
                try:
                    self.check_joints_safe(q_sol)
                except SafetyError:
                    continue
                dist = float(np.linalg.norm(q_sol - q_ref))
                if best is None or dist < best[0]:
                    best = (dist, q_sol, T_cand)
                if seed is q_ref and not allow_flip:
                    return q_sol, T_cand
        if best is None:
            raise SafetyError(
                f"No safe/reachable Fairino IK solution for TCP pos {np.round(T[:3, 3], 3)} m"
            )
        return best[1], best[2]

    def _ensure_armed(self) -> None:
        if self._armed:
            return
        st = self.status()
        print()
        print_status(st)
        issues = problems_before_moving(st)
        q0 = self.get_joints_rad()
        time.sleep(0.1 if self.sim else 1.0)
        drift = float(np.degrees(np.abs(self.get_joints_rad() - q0)).max())
        if drift > 0.2:
            issues.append(f"the arm moved {drift:.1f} deg in the last second: someone else is moving it")
        if issues:
            raise SafetyError("Refusing to move Fairino: " + "; ".join(issues))

        if self.sim:
            print("(sim) auto-confirmed")
        elif self.confirm:
            steps = [f"set speed {self.speed_pct}%"]
            if st["mode"] != 0:
                steps.append("switch to AUTOMATIC mode")
            if not st["enabled"]:
                steps.append("enable motors")
            print(f"\nAbout to: {', '.join(steps)} and move the Fairino arm.")
            print("Area clear? E-stop in hand? Ctrl+C stops.")
            if input("Type 'yes' to continue: ").strip().lower() != "yes":
                raise RuntimeError("Aborted by user before moving.")

        if self.sdk.SetSpeed(self.speed_pct) != 0:
            raise RuntimeError("SetSpeed failed, nothing moved.")
        if st["mode"] != 0:
            err = self.sdk.Mode(0)
            if err != 0:
                raise RuntimeError(f"Mode(0) automatic was refused (error {err}). Nothing moved.")
        if not st["enabled"]:
            err = self.sdk.RobotEnable(1)
            if err != 0:
                set_manual(self.sdk)
                raise RuntimeError(f"RobotEnable(1) failed (error {err}).")
        self._armed = True

    # ------------------------------------------------------------------ motion
    def move_to_joints(self, q_rad, joint_speed: float | None = None) -> None:
        q = np.asarray(q_rad, dtype=float)
        self.check_joints_safe(q)
        spd = self.joint_speed if joint_speed is None else float(joint_speed)
        if self.dry_run:
            print(f"[dry-run] MoveJ q_deg={np.round(np.degrees(q), 1).tolist()} speed={spd:.2f} rad/s")
            self._dry_run_q_rad = q.copy()
            return
        self._ensure_armed()
        status = self.robot.move_to_joint_configuration(q, joint_speed=spd).wait(timeout=60)
        if status != ACTION_STATUS_ENUM.SUCCEEDED:
            raise RuntimeError(f"MoveJ did not reach target ({status}); fault {self.status()['fault']}")

    def move_to_pose(
        self,
        T_base_tcp: np.ndarray,
        linear: bool = False,
        speed: float | None = None,
        allow_flip: bool = False,
    ) -> np.ndarray:
        """Move TCP to 4x4 ``T_base_tcp`` (metres). Returns the resolved 4x4 pose."""
        T = _orthonormalize_se3(T_base_tcp)
        if linear:
            q_rad, T_resolved = self.solve_ik(T, allow_flip=False)
            spd = self.linear_speed if speed is None else float(speed)
            if self.dry_run:
                print(
                    f"[dry-run] MoveL xyz={np.round(T_resolved[:3, 3], 3).tolist()} "
                    f"q_deg={np.round(np.degrees(q_rad), 1).tolist()} speed={spd:.3f} m/s"
                )
                self._dry_run_q_rad = q_rad.copy()
                return T_resolved
            self._ensure_armed()
            status = self.robot.move_linear_to_tcp_pose(T_resolved, linear_speed=spd).wait(timeout=60)
            if status != ACTION_STATUS_ENUM.SUCCEEDED:
                raise RuntimeError(f"MoveL did not reach target ({status}); fault {self.status()['fault']}")
            return T_resolved

        q_rad, T_resolved = self.solve_ik(T, allow_flip=allow_flip)
        spd = self.joint_speed if speed is None else float(speed)
        if self.dry_run:
            print(
                f"[dry-run] MoveJ(IK) xyz={np.round(T_resolved[:3, 3], 3).tolist()} "
                f"q_deg={np.round(np.degrees(q_rad), 1).tolist()} speed={spd:.2f} rad/s"
            )
            self._dry_run_q_rad = q_rad.copy()
            return T_resolved
        self._ensure_armed()
        status = self.robot.move_to_joint_configuration(q_rad, joint_speed=spd).wait(timeout=60)
        if status != ACTION_STATUS_ENUM.SUCCEEDED:
            raise RuntimeError(f"MoveJ(IK) did not reach target ({status}); fault {self.status()['fault']}")
        return T_resolved

    def validate_poses(self, poses: list[np.ndarray], q_seed_rad: np.ndarray | None = None) -> np.ndarray:
        """Verify every pose in ``poses`` is inside safety limits and IK-reachable. Returns final q_rad."""
        q = self.current_joints_rad() if q_seed_rad is None else np.asarray(q_seed_rad, float)
        for T in poses:
            q, _ = self.solve_ik(_orthonormalize_se3(T), q_seed_rad=q, allow_flip=False)
        return q

    def stream_compensated_close(
        self,
        comp,
        gripper=None,
        period: float = 0.008,
        arm_lag: float = 0.085,
        finger_delay: float = 0.01,
    ) -> np.ndarray:
        """Stream ``FingerCompensation`` TCP poses via ``ServoCart`` synced with ``HalberdFingers``.

        Returns the final TCP pose ``comp.pose_at(comp.duration)``.
        """
        if not 0.001 <= period <= 0.016:
            raise ValueError(f"ServoCart period must be 0.001..0.016 s, got {period}")
        samples = [comp.pose_at(float(t)) for t in np.linspace(0.0, comp.duration, 11)]
        q_end = self.validate_poses(samples)
        T_end = _orthonormalize_se3(comp.pose_at(comp.duration))

        if self.dry_run:
            print(
                f"[dry-run] ServoCart compensated close {comp.start:g}->{comp.end:g}% "
                f"({comp.duration:.2f}s, fixed={comp.fixed}) -> end xyz={np.round(T_end[:3, 3], 3).tolist()}"
            )
            self._dry_run_q_rad = q_end
            return T_end

        self._ensure_armed()
        off_mm = float(np.linalg.norm(self.get_tcp_pose()[:3, 3] - comp.T_start[:3, 3]) * 1000.0)
        if off_mm > 3.0:
            raise RuntimeError(f"Arm is {off_mm:.1f} mm away from compensated close start pose: refusing ServoCart")

        to_fairino = self.robot._convert_homogeneous_pose_to_fairino_pose
        send_at = max(0.0, arm_lag - finger_delay)
        shift = max(0.0, finger_delay - arm_lag)
        extra_tail = 0.02 if self.sim else (arm_lag + 0.3)
        end_t = send_at + comp.duration + shift + extra_tail

        if gripper is not None:
            gripper.set_speed(comp.speed)

        err = self.sdk.ServoMoveStart()
        if err not in (0, None):
            raise RuntimeError(f"ServoMoveStart returned error code {err}")
        try:
            sent = False
            t0 = tick = time.perf_counter()
            while (t := time.perf_counter() - t0) < end_t:
                if not sent and t >= send_at:
                    if gripper is not None:
                        gripper.set_both(comp.end, comp.end, wait=False)
                    sent = True
                T = _orthonormalize_se3(comp.pose_at(t - shift))
                err = self.sdk.ServoCart(0, to_fairino(T).tolist(), [0.0] * 4, cmdT=period)
                if err not in (0, None):
                    raise RuntimeError(f"ServoCart returned error code {err}")
                tick += period
                time.sleep(max(0.0, tick - time.perf_counter()))
        except BaseException:
            try:
                self.sdk.StopMotion()
            except Exception:
                pass
            if gripper is not None:
                try:
                    gripper.stop()
                except Exception:
                    pass
            raise
        finally:
            self.sdk.ServoMoveEnd()

        if gripper is not None:
            deadline = time.monotonic() + 2.0
            while max(abs(gripper.left - comp.end), abs(gripper.right - comp.end)) > 1.0 and time.monotonic() < deadline:
                time.sleep(0.02)
        return T_end

    def set_payload(self, mass_kg: float, cog_m=(0.0, 0.0, 0.0)) -> None:
        self.robot.set_payload(float(mass_kg), np.asarray(cog_m, float))

    def set_tcp_offset(self, T_flange_tcp: np.ndarray) -> None:
        self.robot.set_tcp_offset(np.asarray(T_flange_tcp, float))

    # ------------------------------------------------------------------ cleanup
    def close(self, stop_motion: bool = False) -> None:
        if self._closed:
            return
        try:
            if self._armed:
                if stop_motion:
                    try:
                        self.sdk.StopMotion()
                    except Exception:
                        pass
                fault = self.status()["fault"]
                if fault != (0, 0):
                    print(f"Controller fault {fault}: clear with `uv run python scripts/fairino_check.py --reset --manual`")
                set_manual(self.sdk)
                self._armed = False
        finally:
            self._stop_telemetry()
            with self._hush():
                self.robot.close()
            self._closed = True

    def __enter__(self) -> "FairinoArm":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close(stop_motion=exc_type is not None)
        return False
