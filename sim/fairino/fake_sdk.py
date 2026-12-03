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
  * ServoMoveStart / ServoCart (mode 0) / ServoMoveEnd with the real arm's measured 85 ms lag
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
from sim.fairino.sim_objects import SimGraspTracker, to_ui_objects_dict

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
        self._init_ik()
        self.model = build_model(self.cal)
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINTS]
        self.robot_state_pkg = StatePkg()
        self._speed = 10.0
        self._plan = None  # (plan, t_start_sim, kind) ; kind "j" or "l"
        self._jog = None  # dict(joint, dir, v_target, v, acc, left, stopping) while jogging
        self._servo_active = False
        self._servo = None  # deque of (sim time to apply, q model rad): ServoCart commands, applied _servo_lag later
        self._servo_lag = 0.085  # s: measured on the real FR3 (ADR gripper-mirrored-close, 2026-12-03 14:10)
        self._lock = threading.RLock()
        q0 = np.asarray(start_joints_deg if start_joints_deg is not None
                        else self.cal.get("sim_start_joints_deg", [53.8, -69.0, 87.8, -160.6, -89.3, -44.9]), float)
        self.dadr = [self.model.jnt_dofadr[self.model.joint(j).id] for j in JOINTS]
        self._mocap_ids: dict[str, int] = {}
        for lbl in ("onderleggertje", "paper_plate", "paper_napkin", "coffee_cup"):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"sim_obj_{lbl}")
            if bid >= 0 and self.model.body_mocapid[bid] >= 0:
                self._mocap_ids[lbl] = int(self.model.body_mocapid[bid])
        self._sim_tracker = SimGraspTracker()
        self.sim_objects: dict[str, dict] = {}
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
        T_tcp = self.kin.fk(q, "tcp")
        p.tl_cur_pos = matrix_to_pose(T_tcp)
        p.flange_cur_pos = self.kin.fk_pose(q, "flange")
        objs = self._sim_tracker.step(T_tcp)
        self.sim_objects = to_ui_objects_dict(objs)
        if self._mocap_ids:
            by_lbl = {o.label: o for o in objs}
            for lbl, mid in self._mocap_ids.items():
                o = by_lbl.get(lbl)
                if o is None:
                    self.data.mocap_pos[mid] = [0.0, 0.0, -5.0]
                    self.data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]
                else:
                    self.data.mocap_pos[mid] = o.center_xyz
                    self.data.mocap_quat[mid] = o.quat_wxyz
        moving = self._plan is not None or self._jog is not None or self._servo_active or bool(self._servo)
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
        if self._servo is not None:  # ServoCart stream: each command takes effect _servo_lag s later (like the FR3)
            while self._servo and self._servo[0][0] <= self.data.time:
                self._q_cmd = self._servo.popleft()[1]
            self._qd_cmd = np.zeros(6)
            if not self._servo_active and not self._servo:
                self._servo = None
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
        with self._lock:
            return 0, self.kin.fk_pose(joint_pos, "tcp")

    def GetInverseKinRef(self, type, desc_pos, joint_pos_ref):  # noqa: A002 (SDK name)
        with self._lock:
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
                q = self._ik_local(T, cache["q"])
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
        with self._lock:
            q = self._ik(pose_to_matrix(desc_pos), self._q_deg())
        if q is None:
            self.robot_state_pkg.main_code, self.robot_state_pkg.sub_code = (1, 1)
            return 0
        return self.MoveJ(q.tolist(), tool, user, desc_pos=desc_pos, vel=vel, ovl=ovl)

    def ServoMoveStart(self):
        err = self._can_move()
        if err:
            return err
        import collections

        with self._lock:
            self._plan = None
            self._jog = None
            self._servo_active = True
            self._servo = collections.deque()
            self._servo_q = self._q_deg()
        return 0

    def ServoCart(self, mode, desc_pos, exaxis_pos=None, pos_gain=None, acc=0.0, vel=0.0, cmdT=0.008,
                  filterT=0.0, gain=0.0, **kwargs):
        if int(mode) != 0:
            raise NotImplementedError(f"sim: ServoCart mode={mode} is not simulated (only mode=0 absolute base)")
        err = self._can_move()
        if err:
            return err
        if not self._servo_active:
            return ERR_INTERFACE_FAILED
        with self._lock:
            T = pose_to_matrix(desc_pos)
            q = self._ik_local(T, self._servo_q, iters=50)  # small steps: start from the last command
            if q is None:
                q = self._ik(T, self._servo_q)
            if q is None or not self._in_limits(q):
                self.robot_state_pkg.main_code, self.robot_state_pkg.sub_code = (1, 2)
                return 0
            self._servo_q = q
            self._servo.append((self.data.time + self._servo_lag, ctrl_to_model(q, self.cal)))
        return 0

    def ServoMoveEnd(self):
        with self._lock:
            self._servo_active = False  # queued commands still play out (the arm is ~85 ms behind)
        return 0

    def SetToolCoord(self, *args, **kwargs):
        return 0

    def SetLoadWeight(self, *args, **kwargs):
        return 0

    def SetLoadCoord(self, *args, **kwargs):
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

    # ------------------------------------------------------------------ IK (mink + soft limits + multi-seed fallback)
    def _init_ik(self) -> None:
        import mink

        m = self.kin.model
        lo_rad = ctrl_to_model([lo for lo, _ in self.cal["soft_limits_deg"]], self.cal)
        hi_rad = ctrl_to_model([hi for _, hi in self.cal["soft_limits_deg"]], self.cal)
        for idx, j in enumerate(JOINTS):
            jid = m.joint(j).id
            m.jnt_limited[jid] = 1
            m.jnt_range[jid] = [min(lo_rad[idx], hi_rad[idx]), max(lo_rad[idx], hi_rad[idx])]
        self._mink = mink
        self._ik_cfg = mink.Configuration(m)
        self._ik_task = mink.FrameTask("tcp", "site", position_cost=1.0, orientation_cost=1.0, lm_damping=1e-3)
        self._ik_posture = mink.PostureTask(m, cost=1e-3)
        self._ik_limits = [mink.ConfigurationLimit(m)]

    def _ik_local(self, T_target, q_seed_deg, q_posture_deg=None, iters: int = 250) -> np.ndarray | None:
        mink = self._mink
        lo_deg = np.array([lo for lo, _ in self.cal["soft_limits_deg"]], float)
        hi_deg = np.array([hi for _, hi in self.cal["soft_limits_deg"]], float)
        seed = np.clip(np.asarray(q_seed_deg, float), lo_deg + 0.5, hi_deg - 0.5)
        post = seed if q_posture_deg is None else np.clip(np.asarray(q_posture_deg, float), lo_deg, hi_deg)
        self._ik_cfg.update(ctrl_to_model(seed, self.cal))
        self._ik_task.set_target(mink.SE3.from_matrix(np.asarray(T_target, float)))
        self._ik_posture.set_target(ctrl_to_model(post, self.cal))
        tasks = [self._ik_task, self._ik_posture]
        dt = 0.05
        for _ in range(iters):
            err = self._ik_task.compute_error(self._ik_cfg)
            if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
                q_sol = model_to_ctrl(self._ik_cfg.q[self.kin.qadr], self.cal)
                if self._in_limits(q_sol):
                    return q_sol
            vel = mink.solve_ik(self._ik_cfg, tasks, dt, solver="daqp", damping=1e-3, limits=self._ik_limits)
            self._ik_cfg.integrate_inplace(vel, dt)
        return None

    def _ik(self, T_target, q_ref_deg, iters: int = 250) -> np.ndarray | None:
        q_ref = np.asarray(q_ref_deg, float)
        q = self._ik_local(T_target, q_ref, q_ref, iters=iters)
        if q is not None:
            return q
        xyz = np.asarray(T_target, float)[:3, 3]
        az = float(np.degrees(np.arctan2(xyz[1], xyz[0])))
        az_opp = float((az + 360.0) % 360.0 - 180.0)
        az_c = float(np.clip(az, -170.0, 170.0))
        az_opp_c = float(np.clip(az_opp, -170.0, 170.0))
        seeds = [
            [az_c, -90.0, -90.0, -90.0, 90.0, 0.0],
            [az_c, -60.0, -90.0, -120.0, 90.0, 0.0],
            [az_opp_c, -90.0, 90.0, -90.0, -90.0, 0.0],
            [az_opp_c, -120.0, 90.0, -60.0, -90.0, 0.0],
            # Horizontal-wrist postures (side cup grasps along table directions)
            [az_c, -125.0, -125.0, -100.0, az_c, 0.0],
            [az_c, -70.0, -90.0, -90.0, 0.0, 0.0],
            [az_opp_c, -110.0, 90.0, -90.0, 0.0, 0.0],
            [0.0, -125.0, -125.0, -100.0, 0.0, 0.0],
            [90.0, -70.0, 115.0, -50.0, 68.0, 0.0],
        ]
        best_q, best_cost = None, np.inf
        for s in seeds:
            cand = self._ik_local(T_target, s, q_ref, iters=iters)
            if cand is not None:
                cost = float(np.linalg.norm(cand - q_ref))
                if cost < best_cost:
                    best_q, best_cost = cand, cost
        return best_q


def fake_fairino_module(viewer: bool = False, start_joints_deg=None) -> types.ModuleType:
    """A stand-in for the ``fairino`` SDK package: ``module.Robot.RPC(ip)`` returns a FakeFairinoRPC."""
    robot_ns = types.SimpleNamespace(RPC=lambda ip: FakeFairinoRPC(ip, viewer=viewer, start_joints_deg=start_joints_deg))
    mod = types.ModuleType("fairino_sim")
    mod.Robot = robot_ns
    return mod


__all__ = ["FakeFairinoRPC", "fake_fairino_module", "matrix_to_pose"]
