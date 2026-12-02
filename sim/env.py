"""SimEnv: owns the MuJoCo model/data, steps physics, optional viewer, camera rendering."""

from __future__ import annotations

import sys
import time
from typing import Callable

import mujoco
import numpy as np

from sim.scene import ARM_JOINTS, FINGER_JOINTS, HOME_Q, SceneConfig, build_model


class SimEnv:
    def __init__(self, cfg: SceneConfig | None = None, viewer: bool = False, realtime: bool | None = None):
        self.cfg = cfg or SceneConfig()
        self.model = build_model(self.cfg)
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep
        self.arm_qadr = np.array([self.model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.arm_dadr = np.array([self.model.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.finger_qadr = np.array([self.model.joint(j).qposadr[0] for j in FINGER_JOINTS])
        self.arm_act = np.array([self.model.actuator(j).id for j in ARM_JOINTS])
        self.gripper_act = self.model.actuator("gripper").id
        self.step_hooks: list[Callable[["SimEnv"], None]] = []
        self.realtime = viewer if realtime is None else realtime
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._wall_start = None
        self._last_sync = 0.0
        self.viewer = None
        self.reset()
        if viewer:
            self._launch_viewer()

    # ------------------------------------------------------------------ setup
    def _launch_viewer(self) -> None:
        import mujoco.viewer

        if sys.platform == "darwin" and getattr(mujoco.viewer, "_MJPYTHON", None) is None:
            raise RuntimeError(
                "On macOS the MuJoCo viewer needs `mjpython`. Run scripts via their launcher, e.g.\n"
                "  uv run python scripts/sim_demo.py --viewer   (re-launches itself under mjpython)\n"
                "or directly: uv run mjpython scripts/sim_demo.py --viewer"
            )
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.cam.lookat[:] = [0.45, 0.0, 0.15]
        self.viewer.cam.distance = 1.6
        self.viewer.cam.azimuth = 150
        self.viewer.cam.elevation = -25

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qadr] = HOME_Q
        self.data.qpos[self.finger_qadr] = 0.04
        self.data.ctrl[self.arm_act] = HOME_Q
        self.data.ctrl[self.gripper_act] = 0.04
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ stepping
    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            for hook in self.step_hooks:
                hook(self)
            if self.viewer is not None:
                self._sync_viewer()

    def _sync_viewer(self) -> None:
        if not self.viewer.is_running():
            raise KeyboardInterrupt("Viewer closed")
        if self.data.time - self._last_sync >= 1 / 60:
            self._last_sync = self.data.time
            self.viewer.sync()
        if self.realtime:
            if self._wall_start is None:
                self._wall_start = time.perf_counter() - self.data.time
            ahead = self.data.time - (time.perf_counter() - self._wall_start)
            if ahead > 0.002:
                time.sleep(ahead)

    def wait(self, seconds: float) -> None:
        self.step(int(round(seconds / self.dt)))

    # ------------------------------------------------------------------ objects
    def object_names(self) -> list[str]:
        return [self.model.body(i).name for i in range(self.model.nbody) if self.model.body(i).name.startswith("obj_")]

    def _free_qadr(self, body: str) -> int:
        jid = self.model.body(body).jntadr[0]
        return int(self.model.jnt_qposadr[jid])

    def object_pose(self, body: str) -> tuple[np.ndarray, np.ndarray]:
        """(position, quat wxyz) of an object body, e.g. ``obj_cube``."""
        b = self.data.body(body)
        return b.xpos.copy(), b.xquat.copy()

    def set_object_pose(self, body: str, pos, yaw: float = 0.0) -> None:
        a = self._free_qadr(body)
        self.data.qpos[a : a + 3] = pos
        self.data.qpos[a + 3 : a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        dadr = self.model.jnt_dofadr[self.model.body(body).jntadr[0]]
        self.data.qvel[dadr : dadr + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def park_object(self, body: str, index: int = 0) -> None:
        """Move an unused object far off the table."""
        self.set_object_pose(body, [-1.0, -1.0 + 0.2 * index, self.cfg.table_z - 0.7])

    # ------------------------------------------------------------------ contacts / rendering
    def finger_contact_force(self, body: str) -> float:
        """Sum of normal contact forces between the fingers and ``body`` [N]."""
        bid = self.model.body(body).id
        fingers = {self.model.body("hand_left_finger").id, self.model.body("hand_right_finger").id}
        total = 0.0
        f6 = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if (b1 == bid and b2 in fingers) or (b2 == bid and b1 in fingers):
                mujoco.mj_contactForce(self.model, self.data, i, f6)
                total += abs(f6[0])
        return total

    def render(self, camera: str = "overhead", width: int = 640, height: int = 480) -> np.ndarray:
        """RGB image (H, W, 3) uint8 from a named camera. Headless Linux: set MUJOCO_GL=egl."""
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height, width)
        r = self._renderers[key]
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def camera_intrinsics(self, camera: str, width: int, height: int) -> np.ndarray:
        """3x3 pinhole K matrix of a MuJoCo camera (for vision tests in sim)."""
        fovy = np.radians(self.model.cam(camera).fovy[0])
        f = 0.5 * height / np.tan(fovy / 2)
        return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
