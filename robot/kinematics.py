"""FR3 + Franka Hand kinematics (FK / IK) using the MuJoCo model and `mink`.

The same code computes IK for the sim AND the real robot. It runs on a
model without table/objects, so only the arm matters. The TCP is the
``tcp`` site (Franka Hand TCP, 0.1034 m from the flange).
"""

from __future__ import annotations

import mujoco
import numpy as np

from robot.transforms import quat_to_rot, rot_to_quat

# FR3 limits from the Franka FR3 datasheet / FCI docs.
# TODO(verify): double-check against https://frankarobotics.github.io/docs/ (robot specs) for your system version.
FR3_MAX_JOINT_VEL = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])  # rad/s
FR3_MAX_JOINT_ACC = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])  # rad/s^2


class IKError(RuntimeError):
    pass


class Kinematics:
    """Forward and inverse kinematics for the 7 arm joints."""

    def __init__(self, model: mujoco.MjModel | None = None):
        import mink

        from sim.scene import ARM_JOINTS, HOME_Q, build_arm_only_model

        self.model = model if model is not None else build_arm_only_model()
        self.data = mujoco.MjData(self.model)
        self._qadr = np.array([self.model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.lower = self.model.jnt_range[[self.model.joint(j).id for j in ARM_JOINTS], 0]
        self.upper = self.model.jnt_range[[self.model.joint(j).id for j in ARM_JOINTS], 1]
        self.home = HOME_Q.copy()

        self._mink = mink
        self.config = mink.Configuration(self.model)
        self.tcp_task = mink.FrameTask("tcp", "site", position_cost=1.0, orientation_cost=1.0, lm_damping=1e-3)
        self.posture = mink.PostureTask(self.model, cost=1e-3)
        self.limits = [mink.ConfigurationLimit(self.model)]

    # ----------------------------------------------------------------- FK
    def _full_q(self, q7) -> np.ndarray:
        q = self.model.qpos0.copy()
        q[self._qadr] = q7
        return q

    def fk(self, q7) -> tuple[np.ndarray, np.ndarray]:
        """Return TCP (position, quat wxyz) in the robot base frame."""
        self.data.qpos[:] = self._full_q(q7)
        mujoco.mj_kinematics(self.model, self.data)
        sid = self.model.site("tcp").id
        pos = self.data.site_xpos[sid].copy()
        mat = self.data.site_xmat[sid].reshape(3, 3)
        from scipy.spatial.transform import Rotation as R

        return pos, rot_to_quat(R.from_matrix(mat))

    # ----------------------------------------------------------------- IK
    def ik(
        self,
        pos,
        quat_wxyz,
        q_seed=None,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
        max_iters: int = 400,
        posture_q=None,
    ) -> np.ndarray:
        """Solve for 7 joint angles reaching the TCP pose. Raises IKError if it does not converge."""
        mink = self._mink
        q_seed = self.home if q_seed is None else np.asarray(q_seed, float)
        self.config.update(self._full_q(q_seed))
        target = mink.SE3.from_rotation_and_translation(
            mink.SO3(wxyz=np.asarray(quat_wxyz, float)), np.asarray(pos, float)
        )
        self.tcp_task.set_target(target)
        self.posture.set_target(self._full_q(self.home if posture_q is None else posture_q))
        tasks = [self.tcp_task, self.posture]
        dt = 0.05
        for _ in range(max_iters):
            err = self.tcp_task.compute_error(self.config)
            if np.linalg.norm(err[:3]) < pos_tol and np.linalg.norm(err[3:]) < rot_tol:
                return self.config.q[self._qadr].copy()
            vel = mink.solve_ik(self.config, tasks, dt, solver="daqp", damping=1e-3, limits=self.limits)
            self.config.integrate_inplace(vel, dt)
        err = self.tcp_task.compute_error(self.config)
        raise IKError(
            f"IK did not converge for pos={np.round(pos, 3)} (pos err {np.linalg.norm(err[:3]) * 1000:.1f} mm, "
            f"rot err {np.degrees(np.linalg.norm(err[3:])):.1f} deg). Target may be out of reach."
        )

    def within_limits(self, q7, margin: float = 0.0) -> bool:
        q7 = np.asarray(q7)
        return bool(np.all(q7 >= self.lower + margin) and np.all(q7 <= self.upper - margin))

    @staticmethod
    def rotation_distance(q1_wxyz, q2_wxyz) -> float:
        return float((quat_to_rot(q1_wxyz).inv() * quat_to_rot(q2_wxyz)).magnitude())
