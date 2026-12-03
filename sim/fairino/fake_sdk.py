"""A simulated Fairino controller that answers the same SDK calls as ``fairino.Robot.RPC``.

``airo_robots``' real ``Fairino`` driver runs on top of it unchanged (see ``fake_fairino_module``), so
our scripts behave the same against the sim as against the robot: same units, same IK/FK calls, same
mode/enable/speed/fault logic. A background thread steps MuJoCo in real time; ``--viewer`` shows it.

What is simulated (and fitted to the real arm via ``calibration.json``):
  * kinematics (FAIRINO URDF + calibrated flange/tool), joint soft limits
  * joint jog (StartJOG ref=0 / StopJOG / ImmStopJOG) at vel% x global speed, with max_dis
  * MoveJ timing (synchronous trapezoid, vel% x global speed%), MoveL (straight line, same timing on
    path length), StopMotion
  * modes, enable, global speed, the state stream (``robot_state_pkg``), faults we observed on the real
    controller: target outside soft limits -> fault (1, 17); calls refused with 14 while a fault is
    active; Mode(0) refused with 123 in drag mode
  * ServoMoveStart / ServoCart (mode 0) / ServoMoveEnd, with the real arm's measured 85 ms lag
Not simulated: Lua programs, teach points, ServoJ streaming, force/torque, collision
detection of the real controller. Drag mode: the arm becomes free (gravity compensated, damped); push it
in the viewer with Ctrl + right-drag.
"""

from __future__ import annotations

import contextlib
import threading
import time
import types

import mujoco
import numpy as np

from sim.fairino.model import JOINTS, Kinematics, build_model, ctrl_to_model, load_calibration, matrix_to_pose, \
    model_to_ctrl, pose_to_matrix
from sim.fairino.planner import plan_movej

FAULT_LIMIT = (1, 17)  # "PTP joint command over limit"
ERR_INTERFACE_FAILED = 14
ERR_NOT_ENABLED = 101
ERR_MODE_REFUSED = 123


class StatePkg:
    """The subset of ``RobotStatePkg`` fields our code reads."""

    def __init__(self):
        self.program_state = 1  # 1 stopped, 2 running, 3 paused
        self.robot_state = 1  # 1 stopped, 2 moving, 3 paused, 4 drag
        self.main_code = 0
        self.sub_code = 0
        self.robot_mode = 1  # 0 automatic, 1 manual (controller boots in manual)
        self.rbtEnableState = 1
        self.EmergencyStop = 0
        self.motion_done = 1
        self.tool = 1
        self.user = 0
        self.jt_cur_pos = [0.0] * 6
        self.tl_cur_pos = [0.0] * 6
        self.flange_cur_pos = [0.0] * 6


class FakeFairinoRPC:
    def __init__(self, ip: str = "sim", viewer: bool = False, start_joints_deg=None, cal: dict | None = None):
        self.ip = ip
        self.cal = cal or load_calibration()
        self.kin = Kinematics(self.cal)
        self.model = build_model(self.cal)
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINTS]
        self.robot_state_pkg = StatePkg()
        self._speed = 10.0
        self._plan = None  # (plan, t_start_sim, kind) ; kind "j" or "l"
        self._jog = None  # dict(joint, dir, v_target, v, acc, left, stopping) while jogging
        self._servo = None  # deque of (sim time to apply, q model rad) while a ServoCart stream is open
        self._servo_ending = False
        self._servo_lag = 0.085  # s: measured on the real FR3 (ADR gripper-mirrored-close, 2026-12-03 14:10)
        self._lock = threading.RLock()
        q0 = np.asarray(start_joints_deg if start_joints_deg is not None
                        else self.cal.get("sim_start_joints_deg", [53.8, -69.0, 87.8, -160.6, -89.3, -44.9]), float)
        self.dadr = [self.model.jnt_dofadr[self.model.joint(j).id] for j in JOINTS]
        self._q_cmd = ctrl_to_model(q0, self.cal)  # commanded joint angles (model rad): the arm is kinematic
        self._qd_cmd = np.zeros(6)
        self.data.qpos[self.qadr] = self._q_cmd
        self.model.dof_damping[self.dadr] = 8.0  # only felt in drag mode (otherwise the arm is kinematic)
        self.model.dof_armature[self.dadr] = 0.05
        mujoco.mj_forward(self.model, self.data)
        self._update_pkg()
        self.viewer = None
        if viewer:
            from mujoco import viewer as mj_viewer

            self.viewer = mj_viewer.launch_passive(self.model, self.data)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ simulation loop
    def _q_deg(self) -> np.ndarray:
        return model_to_ctrl(self.data.qpos[self.qadr], self.cal)

    def _update_pkg(self):
        p = self.robot_state_pkg
        q = self._q_deg()
        p.jt_cur_pos = q.tolist()
        p.tl_cur_pos = self.kin.fk_pose(q, "tcp")
        p.flange_cur_pos = self.kin.fk_pose(q, "flange")
        moving = self._plan is not None or self._jog is not None or self._servo is not None
        if p.robot_state != 4:
            p.robot_state = 2 if moving else 1
        p.motion_done = 0 if moving else 1

    def _loop(self):
        wall0, sim0 = time.perf_counter(), self.data.time
        last_sync = 0.0
        while self._running:
            vlock = self.viewer.lock() if self.viewer is not None else contextlib.nullcontext()
            with self._lock, vlock:
                target = sim0 + (time.perf_counter() - wall0)
                n = 0
                dragging = self.robot_state_pkg.robot_state == 4
                while self.data.time < target and n < 50:
                    if dragging:
                        # drag mode: the arm is FREE (gravity compensated + damped, like hand-guiding);
                        # push it in the viewer with Ctrl + right-drag on a link
                        mujoco.mj_step(self.model, self.data)
                    else:
                        self._apply_plan()
                        # kinematic arm: joints follow the plan exactly (like the controller's own
                        # tracking); objects in the scene still get pushed by the arm's geometry
                        self.data.qpos[self.qadr] = self._q_cmd
                        self.data.qvel[self.dadr] = self._qd_cmd
                        mujoco.mj_step(self.model, self.data)
                    n += 1
                if dragging:
                    self._q_cmd = self.data.qpos[self.qadr].copy()
                    self._qd_cmd = np.zeros(6)
                self.data.qpos[self.qadr] = self._q_cmd
                mujoco.mj_kinematics(self.model, self.data)
                self._update_pkg()
                if self.viewer is not None and time.perf_counter() - last_sync > 1 / 60:
                    if not self.viewer.is_running():
                        self.viewer = None
                    else:
                        self.viewer.sync()
                    last_sync = time.perf_counter()
            time.sleep(0.001)

    def _apply_jog(self):
        j = self._jog
        dt = self.model.opt.timestep
        v_goal = 0.0 if j["stopping"] else j["v_target"]
        j["v"] = min(v_goal, j["v"] + j["acc"] * dt) if j["v"] < v_goal else max(v_goal, j["v"] - j["acc"] * dt)
        step = min(j["v"] * dt, j["left"])
        j["left"] -= step
        q = model_to_ctrl(self._q_cmd, self.cal)
        q[j["joint"]] += j["dir"] * step
        self._q_cmd = ctrl_to_model(q, self.cal)
        qd = np.zeros(6)
        qd[j["joint"]] = j["dir"] * j["v"]
        self._qd_cmd = np.radians(qd * np.asarray(self.cal["joint_sign"]))
        if j["left"] <= 1e-9 or (j["stopping"] and j["v"] <= 0.0):
            self._jog = None
            self._qd_cmd = np.zeros(6)

    def _apply_plan(self):
        if self._servo is not None:  # ServoCart stream: commands take effect _servo_lag s later
            while self._servo and self._servo[0][0] <= self.data.time:
                self._q_cmd = self._servo.popleft()[1]
            self._qd_cmd = np.zeros(6)
            if self._servo_ending and not self._servo:
                self._servo, self._servo_ending = None, False
            return
        if self._jog is not None:
            self._apply_jog()
            return
        if self._plan is None:
            return
        plan, t0, kind, extra = self._plan
        t = self.data.time - t0
        if t >= plan.duration:
            q, qd = (plan.q1 if kind == "j" else extra(1.0)), np.zeros(6)
            self._plan = None
        elif kind == "j":
            q, qd = plan.sample(t)
        else:  # straight line in Cartesian space, joint solution by IK per sample
            p, _ = plan.progress(t)
            q, qd = extra(p), np.zeros(6)
        self._q_cmd = ctrl_to_model(q, self.cal)
        self._qd_cmd = np.radians(np.asarray(qd, float) * np.asarray(self.cal["joint_sign"]))

    def _fault(self):
        return (self.robot_state_pkg.main_code, self.robot_state_pkg.sub_code) != (0, 0)

    def _in_limits(self, q_deg) -> bool:
        return all(lo <= q <= hi for q, (lo, hi) in zip(q_deg, self.cal["soft_limits_deg"]))

    def _can_move(self) -> int:
        p = self.robot_state_pkg
        if self._fault():
            return ERR_INTERFACE_FAILED
        if not p.rbtEnableState:
            return ERR_NOT_ENABLED
        if p.robot_mode != 0 or p.robot_state == 4:
            return ERR_INTERFACE_FAILED  # real controller: motion commands need automatic mode
        return 0

    # ------------------------------------------------------------------ info / state
    def GetSDKVersion(self):
        return 0, ["SDK:sim", "Robot:sim (MuJoCo, FAIRINO fairino3_v6 URDF)"]

    def GetControllerIP(self):
        return 0, self.ip

    def GetRobotErrorCode(self):
        return 0, [self.robot_state_pkg.main_code, self.robot_state_pkg.sub_code]

    def GetActualJointPosDegree(self, flag=1):
        if self._fault():
            return ERR_INTERFACE_FAILED, None
        return 0, list(self.robot_state_pkg.jt_cur_pos)

    def GetActualJointPosRadian(self, flag=1):
        r = self.GetActualJointPosDegree(flag)
        return (r[0], None) if r[0] else (0, np.radians(r[1]).tolist())

    def GetActualTCPPose(self, flag=1):
        return 0, list(self.robot_state_pkg.tl_cur_pos)

    def GetActualToolFlangePose(self, flag=1):
        return 0, list(self.robot_state_pkg.flange_cur_pos)

    def GetForwardKin(self, joint_pos):
        return 0, self.kin.fk_pose(joint_pos, "tcp")

    def GetInverseKinRef(self, type, desc_pos, joint_pos_ref):  # noqa: A002 (SDK name)
        q = self._ik(pose_to_matrix(desc_pos), np.asarray(joint_pos_ref, float))
        return (0, q.tolist()) if q is not None else (ERR_INTERFACE_FAILED, None)

    def GetInverseKin(self, type, desc_pos, config=-1):  # noqa: A002
        return self.GetInverseKinRef(type, desc_pos, self._q_deg())

    def GetRobotRealTimeState(self):
        return 0, self.robot_state_pkg

    def GetRobotMotionDone(self):
        return 0, int(self.robot_state_pkg.motion_done)

    def GetJointSoftLimitDeg(self, flag=1):
        flat = [v for lo_hi in self.cal["soft_limits_deg"] for v in lo_hi]
        return 0, flat

    def GetTCPOffset(self, flag=1):
        return 0, list(self.cal["tool_offset_mm_deg"])

    def GetTargetPayload(self, flag=1):
        return 0, 0.0

    def GetTargetPayloadCog(self, flag=1):
        return 0, [0.0, 0.0, 0.0]

    def GetLoadedProgram(self):
        return 0, "(sim: Lua programs are not simulated)"

    def GetRobotTeachingPoint(self, name):
        return 143, None

    def GetLuaList(self):
        raise RuntimeError("sim: Lua programs are not simulated")

    def LuaDownLoad(self, fileName, savePath):
        return -1

    def ProgramLoad(self, program_name):
        return -1

    def ProgramRun(self):
        return -1

    def ProgramStop(self):
        return 0

    def CloseRPC(self):
        self._running = False
        self._thread.join(timeout=1)
        if self.viewer is not None:
            self.viewer.close()
        return 0

    # ------------------------------------------------------------------ commands
    def Mode(self, state):
        p = self.robot_state_pkg
        if int(state) == 0 and p.robot_state == 4:
            return ERR_MODE_REFUSED
        if self._fault():
            return ERR_INTERFACE_FAILED
        p.robot_mode = int(state)
        return 0

    def RobotEnable(self, state):
        self.robot_state_pkg.rbtEnableState = int(state)
        return 0

    def SetSpeed(self, vel):
        self._speed = float(np.clip(vel, 0, 100))
        return 0

    def DragTeachSwitch(self, state):
        p = self.robot_state_pkg
        if int(state) == 1:
            if p.robot_mode != 1:
                return ERR_INTERFACE_FAILED
            p.robot_state = 4
        elif p.robot_state == 4:
            with self._lock:
                p.robot_state = 1
                self.data.qvel[self.dadr] = 0.0  # holds where the hand left it
        return 0

    def ResetAllError(self):
        self.robot_state_pkg.main_code = self.robot_state_pkg.sub_code = 0
        return 0

    def StopMotion(self):
        with self._lock:
            self._plan = None
            self._jog = None
            self._qd_cmd = np.zeros(6)
        return 0

    def StartJOG(self, ref, nb, dir, max_dis, vel=20.0, acc=100.0):  # noqa: A002 (SDK names)
        """Joint jog (ref 0) only: move joint nb at vel% (x global speed) until StopJOG or max_dis degrees."""
        err = self._can_move()
        if err:
            return err
        if int(ref) != 0:
            raise NotImplementedError("sim: only joint jog (ref=0) is simulated")
        mj = self.cal["movej"]
        s = (float(vel) / 100.0) * (self._speed / 100.0)
        with self._lock:
            self._plan = None
            self._jog = dict(joint=int(nb) - 1, dir=1.0 if int(dir) == 1 else -1.0,
                             v_target=mj["max_joint_vel_deg_s"] * s,
                             acc=mj["max_joint_acc_deg_s2"] * max(float(acc), 1.0) / 100.0,
                             v=0.0, left=float(max_dis), stopping=False)
            self.robot_state_pkg.robot_state = 2
            self.robot_state_pkg.motion_done = 0
        return 0

    def StopJOG(self, ref):
        with self._lock:
            if self._jog is not None:
                self._jog["stopping"] = True
        return 0

    def ImmStopJOG(self):
        with self._lock:
            self._jog = None
            self._qd_cmd = np.zeros(6)
        return 0

    def MoveJ(self, joint_pos, tool, user, desc_pos=None, vel=20.0, acc=0.0, ovl=100.0, exaxis_pos=None,
              blendT=-1.0, offset_flag=0, offset_pos=None, **kwargs):
        err = self._can_move()
        if err:
            return err
        q1 = np.asarray(joint_pos, float)
        if not self._in_limits(q1):
            self.robot_state_pkg.main_code, self.robot_state_pkg.sub_code = FAULT_LIMIT
            return 0
        with self._lock:
            speed = self._speed * float(ovl) / 100.0
            plan = plan_movej(self._q_deg(), q1, float(vel), speed, self.cal["movej"])
            self._plan = (plan, self.data.time + self.cal["movej"].get("start_latency_s", 0.0), "j", None)
            self.robot_state_pkg.robot_state = 2
            self.robot_state_pkg.motion_done = 0
        return 0

    def MoveL(self, desc_pos, tool, user, joint_pos=None, vel=20.0, acc=0.0, ovl=100.0, blendR=-1.0,
              exaxis_pos=None, search=0, offset_flag=0, offset_pos=None, **kwargs):
        err = self._can_move()
        if err:
            return err
        with self._lock:
            q0 = self._q_deg()
            T0 = self.kin.fk(q0)
            T1 = pose_to_matrix(desc_pos)
            q_end = self._ik(T1, q0 if joint_pos is None else np.asarray(joint_pos, float))
            if q_end is None or not self._in_limits(q_end):
                self.robot_state_pkg.main_code, self.robot_state_pkg.sub_code = (1, 2)  # line target point error
                return 0
            from scipy.spatial.transform import Rotation, Slerp

            slerp = Slerp([0, 1], Rotation.from_matrix([T0[:3, :3], T1[:3, :3]]))
            cache = {"q": q0}

            def q_at(p, T0=T0, T1=T1):
                T = np.eye(4)
                T[:3, :3] = slerp([p]).as_matrix()[0]
                T[:3, 3] = T0[:3, 3] + (T1[:3, 3] - T0[:3, 3]) * p
                q = self._ik(T, cache["q"])
                if q is not None:
                    cache["q"] = q
                return cache["q"]

            # path length in mm, timed like MoveJ with the TCP speed limit as "max velocity"
            dist_mm = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]) * 1000.0)
            lin = {"max_joint_vel_deg_s": 2000.0, "max_joint_acc_deg_s2": 8000.0,
                   "acc_speed_exponent": self.cal["movej"].get("acc_speed_exponent", 1.0)}
            plan = plan_movej([0], [max(dist_mm, 1e-6)], float(vel), self._speed * float(ovl) / 100.0, lin)
            self._plan = (plan, self.data.time, "l", q_at)
            self.robot_state_pkg.robot_state = 2
            self.robot_state_pkg.motion_done = 0
        return 0

    def MoveCart(self, desc_pos, tool, user, vel=20.0, acc=0.0, ovl=100.0, blendT=-1.0, config=-1, **kwargs):
        q = self._ik(pose_to_matrix(desc_pos), self._q_deg())
        if q is None:
            self.robot_state_pkg.main_code, self.robot_state_pkg.sub_code = (1, 1)
            return 0
        return self.MoveJ(q.tolist(), tool, user, desc_pos=desc_pos, vel=vel, ovl=ovl)

    def SetToolCoord(self, *args, **kwargs):
        return 0

    def SetLoadWeight(self, *args, **kwargs):
        return 0

    def SetLoadCoord(self, *args, **kwargs):
        return 0

    def ServoMoveStart(self):
        err = self._can_move()
        if err:
            return err
        import collections

        with self._lock:
            self._plan, self._jog = None, None
            self._servo, self._servo_ending = collections.deque(), False
            self._servo_q = self._q_deg()
        return 0

    def ServoCart(self, mode, desc_pos, exaxis_pos=None, acc=0.0, vel=0.0, cmdT=0.008, filterT=0.0, gain=0.0,
                  *args, **kwargs):
        """mode 0 = absolute pose in the base frame (the only mode our scripts use)."""
        if self._servo is None:
            return ERR_INTERFACE_FAILED
        if int(mode) != 0:
            raise NotImplementedError("sim: only ServoCart mode 0 (absolute, base frame) is simulated")
        with self._lock:
            q = self._ik(pose_to_matrix(desc_pos), self._servo_q)
            if q is None or not self._in_limits(q):
                self.robot_state_pkg.main_code, self.robot_state_pkg.sub_code = (1, 2)
                return ERR_INTERFACE_FAILED
            self._servo_q = q
            self._servo.append((self.data.time + self._servo_lag, ctrl_to_model(q, self.cal)))
        return 0

    def ServoMoveEnd(self):
        with self._lock:
            if self._servo is not None:
                self._servo_ending = True
        return 0

    def FrictionCompensationOnOff(self, state):
        return 0

    def SetFrictionValue_level(self, coeff):
        return 0

    # ------------------------------------------------------------------ sim-only (not SDK)
    def sim_drag_to(self, T_target) -> bool:
        """Drag mode only: put the TCP at T_target as if a hand moved it there (IK). For scripts that
        emulate a person hand-guiding the arm (e.g. handshake.py --sim with the webcam)."""
        with self._lock:
            if self.robot_state_pkg.robot_state != 4:
                return False
            q = self._ik(np.asarray(T_target, float), self._q_deg())
            if q is None or not self._in_limits(q):
                return False
            self.data.qpos[self.qadr] = ctrl_to_model(q, self.cal)
            self.data.qvel[self.dadr] = 0.0
            self._q_cmd = self.data.qpos[self.qadr].copy()
            mujoco.mj_kinematics(self.model, self.data)
            self._update_pkg()
            return True

    def __getattr__(self, name):  # anything else the sim doesn't model
        if name[:1].isupper():
            def unsupported(*args, **kwargs):
                raise NotImplementedError(f"sim: Fairino SDK call {name}() is not simulated")
            return unsupported
        raise AttributeError(name)

    # ------------------------------------------------------------------ IK (damped least squares, on the model)
    def _ik(self, T_target, q_ref_deg, iters: int = 300) -> np.ndarray | None:
        """IK near q_ref: solutions are wrapped (+/-360 deg) into the soft limits; if the solve from q_ref fails
        or lands outside the limits, retry from the current pose and the start pose. Returns the in-limits
        solution closest to q_ref (like the controller's GetInverseKinRef), else any solution, else None."""
        q_ref = np.asarray(q_ref_deg, float)
        seeds = [q_ref, self._q_deg(), np.asarray(self.cal.get("sim_start_joints_deg", q_ref), float)]
        found = []
        for seed in seeds:
            q = self._ik_dls(T_target, seed, iters)
            if q is None:
                continue
            q = self._wrap(q, q_ref)
            if self._in_limits(q):
                return q if seed is seeds[0] else min([q, *found], key=lambda c: np.abs(c - q_ref).max())
            found.append(q)
        return found[0] if found else None

    def _wrap(self, q_deg, q_ref) -> np.ndarray:
        """Shift each joint by multiples of 360 deg: inside its soft limits if possible, closest to q_ref."""
        out = np.array(q_deg, float)
        for i, (lo, hi) in enumerate(self.cal["soft_limits_deg"]):
            cands = [out[i] + 360.0 * k for k in range(-8, 9)]
            ok = [c for c in cands if lo <= c <= hi] or cands
            out[i] = min(ok, key=lambda c: abs(c - q_ref[i]))
        return out

    def _ik_dls(self, T_target, q_start_deg, iters: int) -> np.ndarray | None:
        """Damped least squares with a capped step (no divergence on long jumps)."""
        m, d = self.kin.model, self.kin.data
        q = ctrl_to_model(q_start_deg, self.cal).copy()
        sid = self.kin.site_tcp
        jac_p, jac_r = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[self.kin.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.site_xmat[sid].reshape(3, 3)
            e_p = T_target[:3, 3] - d.site_xpos[sid]
            R_err = T_target[:3, :3] @ R.T
            e_r = 0.5 * np.array([R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]])
            if np.linalg.norm(e_p) < 1e-5 and np.linalg.norm(e_r) < 1e-4:
                return model_to_ctrl(q, self.cal)
            mujoco.mj_jacSite(m, d, jac_p, jac_r, sid)
            J = np.vstack([jac_p, jac_r])[:, self.kin.qadr]
            e = np.concatenate([e_p, e_r])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            step = np.abs(dq).max()
            q = q + (dq * (0.2 / step) if step > 0.2 else dq)  # at most ~11 deg per iteration
        return None


def fake_fairino_module(viewer: bool = False, start_joints_deg=None) -> types.ModuleType:
    """A stand-in for the ``fairino`` SDK package: ``module.Robot.RPC(ip)`` returns a FakeFairinoRPC."""
    robot_ns = types.SimpleNamespace(RPC=lambda ip: FakeFairinoRPC(ip, viewer=viewer, start_joints_deg=start_joints_deg))
    mod = types.ModuleType("fairino_sim")
    mod.Robot = robot_ns
    return mod


__all__ = ["FakeFairinoRPC", "fake_fairino_module", "matrix_to_pose"]
