"""Real FR3 backend using pylibfranka (official Python bindings for libfranka).

pylibfranka is ONLY needed on the Ubuntu robot laptop:
    uv sync --extra robot        (Linux x86_64 wheels, Ubuntu 22.04+)
Everything else in this repo works without it.

API used (verified against pylibfranka 0.21.3 docs + type stubs):
    Robot(ip, RealtimeConfig.kEnforce | kIgnore), read_once(), set_collision_behavior(...),
    start_joint_position_control(ControllerMode.JointImpedance) -> ActiveControl
    ActiveControl.readOnce() -> (RobotState, Duration); writeOnce(JointPositions); motion_finished
    automatic_error_recovery(), stop()
    Gripper(ip): homing(), move(width, speed), grasp(width, speed, force, epsilon_inner, epsilon_outer),
    read_once() -> GripperState(width, max_width, is_grasped, temperature), stop()

Safety design:
  * low default speed (10 % of the FR3 joint limits), grasp force capped (SafetyLimits)
  * explicit confirmation before the first motion (skip with ``confirm=False`` / ``--yes``)
  * ``dry_run=True``: plans everything and prints it, but NEVER sends a motion or gripper command
  * libfranka reflexes / control errors -> automatic_error_recovery() (clears the error,
    does not move the robot) and a RobotMotionError is raised. The motion is NOT retried.
  * Ctrl+C during a motion -> robot.stop()
"""

from __future__ import annotations

import gc
import time

import numpy as np

from robot.base import GRIPPER_MAX_WIDTH, Robot, SafetyLimits
from robot.trajectory import JointTrajectory, min_jerk
from robot.transforms import column_major_to_matrix

# Conservative collision thresholds (same as the official pylibfranka example).
DEFAULT_TORQUE_THRESHOLDS = [20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0]  # Nm
DEFAULT_FORCE_THRESHOLDS = [20.0, 20.0, 20.0, 25.0, 25.0, 25.0]  # N, Nm


class RealBackendUnavailable(ImportError):
    pass


class RobotMotionError(RuntimeError):
    pass


def import_pylibfranka():
    """Import pylibfranka lazily with a helpful message."""
    try:
        import pylibfranka  # noqa: F401

        return pylibfranka
    except ImportError as e:
        raise RealBackendUnavailable(
            "pylibfranka is not installed (it is only needed on the Ubuntu robot laptop).\n"
            "  Install:  uv sync --extra robot      (Linux x86_64, Ubuntu 22.04+ only)\n"
            "  or:       pip install pylibfranka\n"
            "Make sure its libfranka version is compatible with the robot's system version\n"
            "(see docs/WORKFLOW.md). Use --backend sim to work without a robot."
        ) from e


class RealBackend(Robot):
    name = "real"

    def __init__(
        self,
        robot_ip: str,
        realtime: bool = True,
        dry_run: bool = False,
        speed_factor: float = 0.1,
        limits: SafetyLimits | None = None,
        confirm: bool = True,
        auto_recover: bool = True,
        with_gripper: bool = True,
    ):
        super().__init__(speed_factor=speed_factor, limits=limits)
        self.ip = robot_ip
        self.dry_run = dry_run
        self.confirm = confirm and not dry_run
        self.auto_recover = auto_recover
        self._confirmed = False
        self._robot = None
        self._gripper = None
        self._virtual_q: np.ndarray | None = None
        self._virtual_width = GRIPPER_MAX_WIDTH

        if dry_run:
            print("[real] DRY RUN: no motion or gripper commands will be sent.")
        try:
            plf = import_pylibfranka()
        except RealBackendUnavailable:
            if not dry_run:
                raise
            plf = None
            print("[real] pylibfranka not installed -> offline dry run from the home pose.")
        self.plf = plf
        # NB: in pylibfranka the specific exceptions derive from RuntimeError, not FrankaException.
        self._franka_errors = (
            (plf.ControlException, plf.CommandException, plf.NetworkException,
             plf.InvalidOperationException, plf.RealtimeException, plf.FrankaException)
            if plf is not None else ()
        )

        if plf is not None:
            if not realtime:
                print(
                    "[real] WARNING: --no-rt -> RealtimeConfig.kIgnore. Control is less stable without a\n"
                    "       real-time kernel (expect occasional 'communication_constraints_violation').\n"
                    "       Keep speeds low and close other programs."
                )
            rt = plf.RealtimeConfig.kEnforce if realtime else plf.RealtimeConfig.kIgnore
            try:
                self._robot = plf.Robot(robot_ip, rt)
            except Exception as e:  # NetworkException, IncompatibleVersionException, RealtimeException
                msg = (
                    f"[real] Could not connect to the robot at {robot_ip}: {type(e).__name__}: {e}\n"
                    "  - Is FCI activated in Desk and are the brakes unlocked?\n"
                    "  - Is the robot laptop on the direct cable with a static IP? (docs/WORKFLOW.md)\n"
                    "  - RealtimeException? Use a PREEMPT_RT kernel or try --no-rt.\n"
                    "  - IncompatibleVersion? pylibfranka/libfranka must match the robot system version."
                )
                if not dry_run:
                    raise RuntimeError(msg) from e
                print(msg + "\n[real] Continuing OFFLINE dry run from the home pose.")
            if self._robot is not None:
                self._recover_if_needed()
                if not dry_run:
                    self._robot.set_collision_behavior(
                        DEFAULT_TORQUE_THRESHOLDS, DEFAULT_TORQUE_THRESHOLDS,
                        DEFAULT_FORCE_THRESHOLDS, DEFAULT_FORCE_THRESHOLDS,
                    )
                if with_gripper:
                    try:
                        self._gripper = plf.Gripper(robot_ip)
                    except Exception as e:
                        print(f"[real] WARNING: gripper not available ({type(e).__name__}: {e}).")

        if dry_run:
            # Plan from the real current pose if we could connect, otherwise from home.
            self._virtual_q = (
                np.asarray(self._robot.read_once().q, float) if self._robot is not None else self.kin.home.copy()
            )
        self.check_fk_consistency()

    # ------------------------------------------------------------ helpers
    def _recover_if_needed(self) -> None:
        state = self._robot.read_once()
        mode = str(state.robot_mode)
        if "Reflex" in mode:
            print(f"[real] Robot is in {mode} (last errors: {state.last_motion_errors}). Running automatic error recovery.")
            self._robot.automatic_error_recovery()

    def check_fk_consistency(self, tol: float = 0.01) -> float | None:
        """Compare our FK (MuJoCo model + Franka Hand TCP) with the robot's O_T_EE. Returns the error [m]."""
        if self._robot is None:
            return None
        state = self._robot.read_once()
        ours, _ = self.kin.fk(np.asarray(state.q))
        theirs = column_major_to_matrix(state.O_T_EE)[:3, 3]
        err = float(np.linalg.norm(ours - theirs))
        if err > tol:
            print(
                f"[real] WARNING: our TCP FK differs from the robot's O_T_EE by {err * 1000:.1f} mm.\n"
                "       Check the end-effector configured in Desk (Franka Hand, TCP 0.1034 m) or adjust\n"
                "       sim/scene.py TCP_OFFSET if you use custom fingers."
            )
        return err

    def _ask_confirmation(self) -> None:
        if self._confirmed or not self.confirm:
            return
        print("\n" + "!" * 70)
        print("  The REAL robot is about to move. Keep the external enabling/stop button in hand,")
        print(f"  clear the workspace. Speed factor: {self.speed_factor:.2f}")
        print("!" * 70)
        if input('  Type "yes" to continue: ').strip().lower() != "yes":
            raise SystemExit("Aborted by user.")
        self._confirmed = True

    # ------------------------------------------------------------ Robot primitives
    def _read_q(self) -> np.ndarray:
        if self._virtual_q is not None:  # dry run: track a virtual robot
            return self._virtual_q.copy()
        return np.asarray(self._robot.read_once().q, float)

    def _execute(self, traj: JointTrajectory) -> None:
        vmax = np.abs(np.array([traj.velocity(t) for t in np.linspace(0, traj.duration, 50)])).max(axis=0)
        if self.dry_run or self._robot is None:
            print(
                f"[real][dry-run] joint trajectory {traj.duration:.2f}s  start={np.round(traj.start, 3)}\n"
                f"                goal={np.round(traj.goal, 3)}  peak |dq|={np.round(vmax, 2)} rad/s"
            )
            self._virtual_q = traj.goal.copy()
            return

        self._ask_confirmation()
        plf = self.plf
        dt = 0.001
        n = max(int(np.ceil(traj.duration / dt)) + 1, 2)
        samples = np.array([traj(i * dt) for i in range(n)])  # precompute: keep the 1 kHz loop cheap
        T = max(traj.duration, dt)

        gc_was_enabled = gc.isenabled()
        gc.disable()  # avoid GC pauses inside the 1 kHz loop
        try:
            control = self._robot.start_joint_position_control(plf.ControllerMode.JointImpedance)
            t = 0.0
            offset = None
            while True:
                state, period = control.readOnce()
                t += period.to_sec()
                if offset is None:
                    # Start exactly at the current commanded position, blend the offset away.
                    offset = np.asarray(state.q_d, float) - samples[0]
                # Interpolate between the 1 ms samples. (Flooring t/dt is a trap: accumulated float
                # time can repeat an index -> zero velocity for one tick -> acceleration reflex.)
                x = min(t / dt, n - 1.0)
                k = min(int(x), n - 2)
                frac = x - k
                s, _, _ = min_jerk(t / T)
                q_cmd = samples[k] * (1.0 - frac) + samples[k + 1] * frac + offset * (1.0 - s)
                cmd = plf.JointPositions(q_cmd.tolist())
                if t >= traj.duration:
                    cmd.motion_finished = True
                    control.writeOnce(cmd)
                    break
                control.writeOnce(cmd)
        except KeyboardInterrupt:
            self._robot.stop()
            raise
        except self._franka_errors as e:
            self._handle_motion_error(e)
        finally:
            if gc_was_enabled:
                gc.enable()

    def _handle_motion_error(self, e: Exception) -> None:
        details = ""
        try:
            details = f" last_motion_errors={self._robot.read_once().last_motion_errors}"
        except Exception:
            pass
        print(f"[real] Motion aborted: {type(e).__name__}: {e}{details}")
        if self.auto_recover:
            try:
                self._robot.automatic_error_recovery()
                print("[real] automatic_error_recovery() done. The motion was NOT retried.")
            except Exception as e2:
                print(f"[real] automatic_error_recovery failed: {e2}. Use Desk to unlock/recover.")
        raise RobotMotionError(str(e)) from e

    # ------------------------------------------------------------ gripper
    def _require_gripper(self) -> bool:
        if self.dry_run or self._gripper is None:
            if self._gripper is None and not self.dry_run:
                raise RuntimeError("No gripper connected.")
            return False
        return True

    def gripper_homing(self) -> bool:
        if not self._require_gripper():
            print("[real][dry-run] gripper.homing()")
            return True
        self._ask_confirmation()
        return bool(self._gripper.homing())

    def gripper_move(self, width: float, speed: float = 0.05) -> bool:
        width = float(np.clip(width, 0.0, GRIPPER_MAX_WIDTH))
        speed = float(min(speed, self.limits.max_gripper_speed))
        if not self._require_gripper():
            print(f"[real][dry-run] gripper.move(width={width:.4f}, speed={speed:.3f})")
            self._virtual_width = width
            return True
        self._ask_confirmation()
        try:
            return bool(self._gripper.move(width, speed))
        except self._franka_errors as e:
            print(f"[real] gripper.move failed: {e}")
            return False

    def gripper_grasp(self, width, speed=0.05, force=20.0, epsilon_inner=0.005, epsilon_outer=0.005) -> bool:
        force = float(np.clip(force, 0.0, self.limits.max_grasp_force))
        speed = float(min(speed, self.limits.max_gripper_speed))
        if not self._require_gripper():
            print(f"[real][dry-run] gripper.grasp(width={width:.4f}, speed={speed:.3f}, force={force:.1f}, "
                  f"eps_in={epsilon_inner}, eps_out={epsilon_outer})")
            self._virtual_width = width
            return True
        self._ask_confirmation()
        try:
            return bool(self._gripper.grasp(width, speed, force, epsilon_inner, epsilon_outer))
        except self._franka_errors as e:
            print(f"[real] gripper.grasp failed: {e}")
            return False

    def _gripper_state(self) -> tuple[float, bool]:
        if self._gripper is None or self.dry_run:
            if self._gripper is not None:
                s = self._gripper.read_once()
                return float(s.width), bool(s.is_grasped)
            return self._virtual_width, False
        s = self._gripper.read_once()
        return float(s.width), bool(s.is_grasped)

    def get_state(self):
        st = super().get_state()
        if self._robot is not None:
            rs = self._robot.read_once()
            st.extra["O_T_EE"] = column_major_to_matrix(rs.O_T_EE)
            st.extra["robot_mode"] = str(rs.robot_mode)
        return st

    def wait(self, seconds: float) -> None:
        if not self.dry_run:
            time.sleep(seconds)

    def stop(self) -> None:
        if self._robot is not None and not self.dry_run:
            try:
                self._robot.stop()
            except Exception:
                pass

    def close(self) -> None:
        self._robot = None
        self._gripper = None
