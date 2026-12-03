"""MuJoCo model of the Fairino FR3 (FAIRINO's official URDF + meshes), calibrated to the real controller.

Source: github.com/FAIR-INNOVATION/frcobot_ros2, ``fairino_description/urdf/fairino3_v6.urdf`` and
``meshes/fairino3_v6/*.STL``, pinned to FAIRINO_COMMIT. That repo has no license, so the files are NOT
committed here: ``fetch()`` downloads them once into ``~/.cache/getagrip/`` (run
``uv run python scripts/fetch_assets.py`` while you have internet).

Calibration (``sim/fairino/calibration.json``, committed) maps the URDF to what the REAL controller
reports: flange offset after joint 6, base rotation/height, per-joint zero offsets, the joint soft
limits, the active tool (TCP) offset, and the MoveJ timing parameters. It is fitted from data captured
on the real arm with ``scripts/fairino_capture.py`` + ``scripts/fairino_compare.py fk --fit``.

Frames: world = the controller's base frame. Sites: ``flange`` (tool flange), ``tcp`` (flange + tool
offset). Joints: ``j1``..``j6`` (MuJoCo radians, already offset-corrected; convert from the
controller's degrees with ``ctrl_to_model``).
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

FAIRINO_COMMIT = "eea6fb85abd4f3d6beb5913eaab37bf2161a220b"
_BASE_URL = f"https://raw.githubusercontent.com/FAIR-INNOVATION/frcobot_ros2/{FAIRINO_COMMIT}/fairino_description"
_MESHES = ["base_link", "shoulder_link", "upperarm_link", "forearm_link", "wrist1_link", "wrist2_link", "wrist3_link"]
CACHE_DIR = (Path(os.environ.get("GETAGRIP_CACHE", "~/.cache/getagrip")).expanduser()
             / "fairino3_v6" / FAIRINO_COMMIT[:12])
CALIBRATION_FILE = Path(__file__).with_name("calibration.json")
JOINTS = [f"j{i}" for i in range(1, 7)]


def fetch(verbose: bool = True) -> Path:
    """Download the URDF + meshes into the cache (once). Returns the cache dir."""
    files = [("urdf/fairino3_v6.urdf", CACHE_DIR / "fairino3_v6.urdf")]
    files += [(f"meshes/fairino3_v6/{m}.STL", CACHE_DIR / "meshes" / f"{m}.STL") for m in _MESHES]
    missing = [(src, dst) for src, dst in files if not dst.exists()]
    if missing and verbose:
        print(f"Downloading Fairino FR3 model ({len(missing)} files) into {CACHE_DIR} ...")
    for src, dst in missing:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        try:
            urllib.request.urlretrieve(f"{_BASE_URL}/{src}", tmp)
        except Exception as e:
            raise RuntimeError(
                f"Could not download {src} ({e}). The Fairino model is fetched once with internet: "
                "`uv run python scripts/fetch_assets.py`."
            ) from e
        tmp.rename(dst)
    return CACHE_DIR


def load_calibration() -> dict:
    return json.loads(CALIBRATION_FILE.read_text())


def ctrl_to_model(q_ctrl_deg, cal: dict | None = None) -> np.ndarray:
    """Controller joint angles [deg] -> MuJoCo joint angles [rad]."""
    cal = cal or load_calibration()
    q = np.asarray(q_ctrl_deg, dtype=float)
    return np.radians(np.asarray(cal["joint_sign"]) * q + np.asarray(cal["joint_offset_deg"]))


def model_to_ctrl(q_model_rad, cal: dict | None = None) -> np.ndarray:
    """MuJoCo joint angles [rad] -> controller joint angles [deg]."""
    cal = cal or load_calibration()
    q = np.degrees(np.asarray(q_model_rad, dtype=float))
    return (q - np.asarray(cal["joint_offset_deg"])) / np.asarray(cal["joint_sign"])


def pose_to_matrix(pose_mm_deg) -> np.ndarray:
    """Fairino [x, y, z, rx, ry, rz] (mm, deg, fixed-axis XYZ) -> 4x4 (metres)."""
    p = np.asarray(pose_mm_deg, dtype=float)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", p[3:], degrees=True).as_matrix()
    T[:3, 3] = p[:3] / 1000.0
    return T


def matrix_to_pose(T) -> list[float]:
    """4x4 (metres) -> Fairino [x, y, z, rx, ry, rz] (mm, deg, fixed-axis XYZ)."""
    rpy = Rotation.from_matrix(np.asarray(T)[:3, :3]).as_euler("xyz", degrees=True)
    return [*(np.asarray(T)[:3, 3] * 1000.0).tolist(), *rpy.tolist()]


def _patched_urdf() -> Path:
    """Copy of the URDF with mesh paths pointing at the cache and MuJoCo compiler options."""
    d = fetch(verbose=True)
    src = (d / "fairino3_v6.urdf").read_text()
    src = re.sub(r"package://fairino_description/meshes/fairino3_v6/", "", src)
    src = re.sub(r"(<robot[^>]*>)", r'\1\n  <mujoco><compiler meshdir="meshes" discardvisual="true" '
                 r'balanceinertia="true" fusestatic="false"/></mujoco>', src, count=1)
    out = d / "fairino3_v6_mujoco.urdf"
    out.write_text(src)
    return out


def build_spec(cal: dict | None = None, tool_offset_mm_deg=None, table: bool = True) -> mujoco.MjSpec:
    """MjSpec of the calibrated arm (+ optional floor/table). Call ``.compile()`` for an MjModel."""
    cal = cal or load_calibration()
    spec = mujoco.MjSpec.from_file(str(_patched_urdf()))
    spec.modelname = "fairino_fr3"
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    w = spec.worldbody
    if table:
        floor = w.add_geom()
        floor.name = "floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.pos = [0, 0, -0.0703]  # calibrated venue table height (FK of poses/touch2.json)
        floor.size = [2, 2, 0.05]
        floor.rgba = [0.85, 0.85, 0.85, 1]
    light = w.add_light()
    light.pos = [0, 0, 2.5]
    light.dir = [0, 0, -1]
    cam = w.add_camera()
    cam.name = "front"
    cam.pos = [1.4, -1.4, 0.9]
    cx = np.array([0.7071, 0.7071, 0.0])
    cy = np.array([-0.25, 0.25, 0.94])
    cy /= np.linalg.norm(cy)
    cam.quat = Rotation.from_matrix(np.column_stack([cx, cy, np.cross(cx, cy)])).as_quat(scalar_first=True)

    # Place the URDF root so the world frame equals the controller's base frame.
    root = spec.body("base_link")
    root.pos = [0, 0, cal["base_z_m"]]
    root.quat = Rotation.from_euler("z", cal["base_yaw_deg"], degrees=True).as_quat(scalar_first=True)

    for b in spec.bodies:
        b.gravcomp = 1.0  # the real controller compensates gravity; arm tracks its plan exactly
    for g in spec.geoms:
        if g.name != "floor":
            g.contype, g.conaffinity = 0, 1  # arm touches objects/floor but not itself
            g.rgba = [0.93, 0.93, 0.93, 1]

    w3 = spec.body("wrist3_link")
    fl = w3.add_site()
    fl.name = "flange"
    fl.pos = [0, 0, cal["flange_offset_m"]]
    fl.size = [0.008, 0, 0]
    fl.rgba = [0.2, 0.4, 1, 1]
    tool = np.asarray(tool_offset_mm_deg if tool_offset_mm_deg is not None else cal["tool_offset_mm_deg"], float)
    T_tool = pose_to_matrix(tool)
    tcp = w3.add_site()
    tcp.name = "tcp"
    tcp.pos = (np.array([0, 0, cal["flange_offset_m"]]) + T_tool[:3, 3]).tolist()
    tcp.quat = Rotation.from_matrix(T_tool[:3, :3]).as_quat(scalar_first=True)
    tcp.size = [0.01, 0, 0]
    tcp.rgba = [1, 0.3, 0.1, 1]

    # Visual-only stand-in for the gripper: two fingers on the finger line (finger_axis_deg), so the
    # viewer shows how the real fingers are oriented. No collision.
    phi = np.radians(cal.get("finger_axis_deg", 0.0))
    R_f = T_tool[:3, :3] @ Rotation.from_euler("z", phi).as_matrix()  # x = finger line, z = tool axis
    q_f = Rotation.from_matrix(R_f).as_quat(scalar_first=True)
    tip = np.array([0, 0, cal["flange_offset_m"]]) + T_tool[:3, 3]
    for name, side, rgba in (("finger_a", 1, [0.1, 0.7, 0.2, 1]), ("finger_b", -1, [0.1, 0.4, 0.9, 1])):
        g = w3.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.006, 0.012, 0.03]
        g.pos = (tip + R_f @ np.array([side * 0.03, 0, -0.03])).tolist()
        g.quat = q_f
        g.rgba = rgba
        g.contype, g.conaffinity = 0, 0
    palm = w3.add_geom()
    palm.name = "gripper_palm"
    palm.type = mujoco.mjtGeom.mjGEOM_BOX
    palm.size = [0.045, 0.02, 0.008]
    palm.pos = (tip + R_f @ np.array([0, 0, -0.068])).tolist()
    palm.quat = q_f
    palm.rgba = [0.3, 0.3, 0.3, 1]
    palm.contype, palm.conaffinity = 0, 0

    if table:
        # Mocap visual bodies for simulated challenge objects (updated live in FakeFairinoRPC).
        # contype=conaffinity=2 keeps them through discardvisual="true" without colliding with the arm (0/1).
        obj_defs = [
            ("onderleggertje", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.094, 0.001, 0.0], [0.96, 0.96, 0.94, 1.0]),
            ("paper_plate", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0905, 0.010, 0.0], [0.80, 0.63, 0.43, 1.0]),
            ("paper_napkin", mujoco.mjtGeom.mjGEOM_BOX, [0.0985, 0.0515, 0.002], [0.96, 0.90, 0.72, 1.0]),
            ("coffee_cup", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.035, 0.055, 0.0], [0.22, 0.78, 0.96, 1.0]),
        ]
        for lbl, gtype, gsize, rgba in obj_defs:
            mb = w.add_body()
            mb.name = f"sim_obj_{lbl}"
            mb.mocap = True
            mb.pos = [0.0, 0.0, -5.0]
            og = mb.add_geom()
            og.name = f"sim_geom_{lbl}"
            og.type = gtype
            og.size = gsize
            og.rgba = rgba
            og.contype, og.conaffinity = 2, 2

    return spec  # no actuators: the fake controller drives the joints kinematically (see fake_sdk.py)


def build_model(cal: dict | None = None, tool_offset_mm_deg=None, table: bool = True) -> mujoco.MjModel:
    return build_spec(cal, tool_offset_mm_deg, table).compile()


class Kinematics:
    """Fast FK in the CONTROLLER's convention (degrees in, Fairino pose out). Pure computation."""

    def __init__(self, cal: dict | None = None, tool_offset_mm_deg=None):
        self.cal = cal or load_calibration()
        self.model = build_model(self.cal, tool_offset_mm_deg, table=False)
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINTS]
        self.site_tcp = self.model.site("tcp").id
        self.site_flange = self.model.site("flange").id

    def _site_T(self, sid) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.data.site_xmat[sid].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[sid]
        return T

    def fk(self, q_ctrl_deg, site: str = "tcp") -> np.ndarray:
        self.data.qpos[self.qadr] = ctrl_to_model(q_ctrl_deg, self.cal)
        mujoco.mj_kinematics(self.model, self.data)
        return self._site_T(self.site_tcp if site == "tcp" else self.site_flange)

    def fk_pose(self, q_ctrl_deg, site: str = "tcp") -> list[float]:
        return matrix_to_pose(self.fk(q_ctrl_deg, site))
