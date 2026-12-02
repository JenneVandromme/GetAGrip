"""MuJoCo implementation of the Robot interface."""

from __future__ import annotations

import numpy as np

from robot.base import GRIPPER_MAX_WIDTH, Robot, SafetyLimits
from robot.trajectory import JointTrajectory
from sim.env import SimEnv
from sim.scene import GRIPPER_KP, GRIPPER_KV, SceneConfig


class SimBackend(Robot):
    """Simulated FR3 + Franka Hand.

    The gripper copies the real Franka Hand behaviour:
      * ``gripper_move``: position control at the given speed.
      * ``gripper_grasp``: close at ``speed`` until the fingers stall on the object,
        then squeeze with a constant ``force``.
    Contact and friction on printed parts are only a ROUGH approximation of reality.
    """

    name = "sim"

    def __init__(
        self,
        env: SimEnv | None = None,
        scene: SceneConfig | None = None,
        viewer: bool = False,
        speed_factor: float = 0.5,
        limits: SafetyLimits | None = None,
    ):
        super().__init__(speed_factor=speed_factor, limits=limits)
        self.env = env if env is not None else SimEnv(scene, viewer=viewer)
        self._grasp_window: tuple[float, float] | None = None
        self.fingertip_below_tcp = self._measure_fingertip_below_tcp()

    def _measure_fingertip_below_tcp(self) -> float:
        """Lowest point of the finger collision geometry below the TCP, at the home pose (TCP pointing down)."""
        m, d = self.env.model, self.env.data
        fingers = {m.body("hand_left_finger").id, m.body("hand_right_finger").id}
        lowest = np.inf
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in fingers or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            corners = c + h * np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            world = d.geom_xpos[g] + corners @ d.geom_xmat[g].reshape(3, 3).T
            lowest = min(lowest, world[:, 2].min())
        return float(d.site("tcp").xpos[2] - lowest)

    # ------------------------------------------------------------ arm
    def _read_q(self) -> np.ndarray:
        return self.env.data.qpos[self.env.arm_qadr].copy()

    def _execute(self, traj: JointTrajectory) -> None:
        env = self.env
        n = int(np.ceil(traj.duration / env.dt))
        for i in range(1, n + 1):
            env.data.ctrl[env.arm_act] = traj(i * env.dt)
            env.step()
        env.data.ctrl[env.arm_act] = traj.goal
        env.wait(0.1)  # settle

    def wait(self, seconds: float) -> None:
        self.env.wait(seconds)

    # ------------------------------------------------------------ gripper
    def _width(self) -> float:
        return float(self.env.data.qpos[self.env.finger_qadr].sum())

    def _gripper_state(self) -> tuple[float, bool]:
        w = self._width()
        grasped = self._grasp_window is not None and self._grasp_window[0] <= w <= self._grasp_window[1]
        return w, grasped

    def _position_mode(self, max_force: float = 140.0) -> None:
        m, a = self.env.model, self.env.gripper_act
        m.actuator_gainprm[a, 0] = GRIPPER_KP
        m.actuator_biasprm[a, :3] = [0.0, -GRIPPER_KP, -GRIPPER_KV]
        m.actuator_forcerange[a] = [-max_force, max_force]

    def _force_mode(self, force: float) -> None:
        # Constant closing force. The actuator drives the finger tendon (0.5*(q1+q2)),
        # so each finger receives half the actuator force: tendon force = 2 x grasp force.
        m, a = self.env.model, self.env.gripper_act
        m.actuator_gainprm[a, 0] = 0.0
        m.actuator_biasprm[a, :3] = [-2.0 * force, 0.0, -GRIPPER_KV]
        m.actuator_forcerange[a] = [-2.0 * force - 1, 2.0 * force + 1]

    def _ramp(self, target_width: float, speed: float, stop_on_stall: bool) -> bool:
        """Ramp the half-width setpoint. Returns True if the fingers stalled (contact)."""
        env = self.env
        speed = min(max(speed, 1e-3), self.limits.max_gripper_speed)
        target = float(np.clip(target_width, 0.0, GRIPPER_MAX_WIDTH)) / 2
        c = float(env.data.ctrl[env.gripper_act])
        c = min(c, self._width() / 2 + 0.002) if target < c else c
        rate = speed / 2 * env.dt
        stall_steps = 0
        for _ in range(int(3.0 / env.dt)):  # hard timeout 3 s
            c = c + np.clip(target - c, -rate, rate)
            env.data.ctrl[env.gripper_act] = c
            env.step()
            lead = self._width() / 2 - c  # >0: fingers lag behind the setpoint (blocked when closing)
            if stop_on_stall:
                stall_steps = stall_steps + 1 if lead > 0.002 else 0
                if stall_steps > 10:
                    return True
            if c == target and abs(lead) < 5e-4:
                break
        return False

    def gripper_move(self, width: float, speed: float = 0.05) -> bool:
        self._grasp_window = None
        self._position_mode()
        self._ramp(width, speed, stop_on_stall=False)
        self.env.wait(0.05)
        return abs(self._width() - width) < 0.005

    def gripper_grasp(
        self,
        width: float,
        speed: float = 0.05,
        force: float = 20.0,
        epsilon_inner: float = 0.005,
        epsilon_outer: float = 0.005,
    ) -> bool:
        force = float(np.clip(force, 0.0, self.limits.max_grasp_force))
        self._position_mode(max_force=2.0 * force)
        self._ramp(0.0, speed, stop_on_stall=True)
        self._force_mode(force)
        self.env.wait(0.3)
        self._grasp_window = (width - epsilon_inner, width + epsilon_outer)
        return self._gripper_state()[1]

    def close(self) -> None:
        self.env.close()
