"""Build the MuJoCo scene: FR3 + Franka Hand + table + test objects (+ custom fingertips).

Coordinates: the robot base is at the world origin and the table top is at
``z = table_z`` (default 0: the robot stands on the same table as the
objects, like a typical FR3 setup). The SAME base-frame coordinates are used
by the real backend, so a pose that works in sim means the same thing on the
real robot, assuming you measure the real table/object positions in the
robot base frame.

Name conventions in the compiled model:
  joints   fr3_joint1..7, hand_finger_joint1/2
  actuator fr3_joint1..7 (position), gripper (position on finger tendon, ctrl = half width [m])
  sites    tcp (Franka Hand TCP, 0.1034 m from flange), place_target
  cameras  overhead (top-down, for vision), front, wrist
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from sim.assets import menagerie_paths
from sim.objects import ObjectSpec, add_object

ARM_JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["hand_finger_joint1", "hand_finger_joint2"]
HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])  # Menagerie "home" keyframe

# Franka Hand: TCP is 0.1034 m from the flange along the flange z axis
# (Franka docs, default EE frame with the Franka Hand). Hand is rotated -45 deg about z.
HAND_QUAT = (0.9238795, 0.0, 0.0, -0.3826834)
TCP_OFFSET = 0.1034
GRIPPER_MAX_WIDTH = 0.08  # m, Franka Hand stroke (2 x 40 mm)

# Sim gripper actuator. ctrl = target half-width (per finger opening) in metres.
# Force is limited by the actuator forcerange, which SimBackend sets per grasp.
GRIPPER_KP = 2000.0
GRIPPER_KV = 40.0


@dataclass
class FingertipConfig:
    """A custom fingertip STL attached to both fingers.

    STL frame convention (shared with ``cad/``): units mm, origin = centre of
    the gripping face, gripping-face normal = -Y (towards the object), +Z =
    along the finger towards the tip, X = across the finger.

    ``face_pos`` is where that origin ends up in the Menagerie finger body
    frame. The default puts it on the inner face of the stock rubber pad.
    TODO(verify): if your printed tip is thicker than the stock pad, move this
    inwards (decrease y) so the sim sees the reduced stroke.
    """

    stl_path: str | Path
    face_pos: tuple[float, float, float] = (0.0, 0.0015, 0.0445)
    scale: float = 0.001  # STL in mm -> m
    friction: tuple[float, float, float] = (1.0, 0.01, 0.0001)
    rgba: tuple[float, float, float, float] = (0.2, 0.6, 1.0, 1.0)
    # Disable the stock finger collision geometry so only the custom tip touches.
    replace_stock_collision: bool = True
    # Convex decomposition (needs the optional `coacd` package). Without it,
    # MuJoCo uses the CONVEX HULL of the mesh: grooves and ribs are filled in!
    decompose: bool = False


@dataclass
class SceneConfig:
    objects: list[tuple[ObjectSpec, tuple[float, float, float], float]] = field(default_factory=list)
    """List of (object, (x, y, z_of_center or None->rest on table), yaw)."""
    table_z: float = 0.0
    table_center: tuple[float, float] = (0.35, 0.0)
    table_half_size: tuple[float, float] = (0.7, 0.7)
    table_friction: tuple[float, float, float] = (0.7, 0.01, 0.0001)
    fingertip: FingertipConfig | None = None
    place_target: tuple[float, float, float] | None = None
    overhead_cam_height: float = 1.0
    overhead_cam_xy: tuple[float, float] = (0.5, 0.0)
    timestep: float = 0.002
    with_table: bool = True
    # Finger-object contact softness. MuJoCo's default (0.02 s) lets a 20 N grasp sink ~6 mm
    # into the light fingers; 2 x timestep is the stiffest stable setting.
    finger_contact_solref: tuple[float, float] | None = None  # None -> (2 * timestep, 1)
    finger_contact_solimp: tuple[float, ...] = (0.95, 0.99, 0.001, 0.5, 2)
    finger_friction: float = 1.0
    """Sliding friction of the STOCK fingertip pads (rubber-ish). Custom tips use FingertipConfig.friction."""
    aruco_markers: list[tuple[int, tuple[float, float], float]] = field(default_factory=list)
    """Optional ArUco markers on the table: (id, (x, y) centre, side length m). Used to test vision calibration in sim."""


def _build_robot_spec() -> mujoco.MjSpec:
    paths = menagerie_paths()
    spec = mujoco.MjSpec.from_file(str(paths.fr3_xml))
    hand = mujoco.MjSpec.from_file(str(paths.hand_xml))
    hand_body = spec.site("attachment_site").attach_body(hand.body("hand"), "hand_", "")
    hand_body.quat = list(HAND_QUAT)

    tcp = hand_body.add_site()
    tcp.name = "tcp"
    tcp.pos = [0, 0, TCP_OFFSET]
    tcp.size = [0.004, 0, 0]
    tcp.rgba = [1, 0.5, 0, 0.6]
    tcp.group = 1

    cam = hand_body.add_camera()
    cam.name = "wrist"
    cam.pos = [0.05, 0, 0.04]
    # Looks along +z of the hand (towards the fingers). MuJoCo cameras look along -z.
    cam.quat = [0, 1, 0, 0]
    cam.fovy = 70

    # Replace Menagerie's 0..255 gripper actuator by one in metres with a settable force.
    act = spec.actuator("hand_actuator8")
    act.name = "gripper"
    act.ctrlrange = [0.0, GRIPPER_MAX_WIDTH / 2]
    act.gainprm[0] = GRIPPER_KP
    act.biasprm[0:3] = [0.0, -GRIPPER_KP, -GRIPPER_KV]
    act.forcelimited = True
    act.forcerange = [-140.0, 140.0]

    # Gravity compensation on the robot (the real FR3 compensates gravity itself),
    # so the position servos track accurately.
    for body in spec.bodies:
        if body.name.startswith(("fr3_", "hand_", "base")):
            body.gravcomp = 1.0
    return spec


def _add_fingertips(spec: mujoco.MjSpec, cfg: FingertipConfig) -> None:
    stl = Path(cfg.stl_path)
    if not stl.exists():
        raise FileNotFoundError(f"Fingertip STL not found: {stl}. Run scripts/export_cad.py first.")

    mesh_files = [stl]
    if cfg.decompose:
        from sim.decompose import convex_decompose

        mesh_files = convex_decompose(stl)

    mesh_names = []
    for i, mf in enumerate(mesh_files):
        m = spec.add_mesh()
        m.name = f"fingertip_mesh_{i}"
        m.file = str(Path(mf).resolve())
        m.scale = [cfg.scale] * 3
        mesh_names.append(m.name)

    for finger in ("hand_left_finger", "hand_right_finger"):
        body = spec.body(finger)
        if cfg.replace_stock_collision:
            for g in body.geoms:
                if g.contype or g.conaffinity:
                    g.contype = 0
                    g.conaffinity = 0
        for i, name in enumerate(mesh_names):
            g = body.add_geom()
            g.name = f"{finger}_tip_{i}"
            g.type = mujoco.mjtGeom.mjGEOM_MESH
            g.meshname = name
            g.pos = list(cfg.face_pos)
            g.friction = list(cfg.friction)
            g.rgba = list(cfg.rgba)
            g.condim = 4
            g.mass = 0.01 / len(mesh_names)
            g.group = 0


def _add_finger_object_pairs(spec: mujoco.MjSpec, cfg: SceneConfig, object_bodies: list[str]) -> None:
    """Explicit finger-object contacts with friction = sqrt(mu_finger * mu_object).

    MuJoCo's default rule uses max(mu1, mu2), which would make a slippery object
    grip just as well as a sticky one. With explicit pairs, both the fingertip
    and the object friction matter.
    """
    fingers = ("hand_left_finger", "hand_right_finger")
    for finger in fingers:
        body = spec.body(finger)
        coll = [g for g in body.geoms if g.contype or g.conaffinity]
        for i, g in enumerate(coll):
            if not g.name:
                g.name = f"{finger}_coll{i}"
                g.friction = [cfg.finger_friction, 0.01, 0.0001]
            for ob in object_bodies:
                for og in spec.body(ob).geoms:
                    pair = spec.add_pair()
                    pair.geomname1 = g.name
                    pair.geomname2 = og.name
                    mu = float(np.sqrt(g.friction[0] * og.friction[0]))
                    tors = float(np.sqrt(g.friction[1] * og.friction[1]))
                    roll = float(np.sqrt(g.friction[2] * og.friction[2]))
                    pair.friction = [mu, mu, tors, roll, roll]
                    pair.condim = 4
                    pair.solref = list(cfg.finger_contact_solref or (max(2 * cfg.timestep, 0.002), 1.0))
                    pair.solimp = list(cfg.finger_contact_solimp)
        for ob in object_bodies:
            ex = spec.add_exclude()
            ex.bodyname1 = finger
            ex.bodyname2 = ob


def _add_table(spec: mujoco.MjSpec, cfg: SceneConfig) -> None:
    wb = spec.worldbody
    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0, 0, 0.05]
    floor.pos = [0, 0, cfg.table_z - 0.75]
    floor.rgba = [0.25, 0.3, 0.35, 1]

    if not cfg.with_table:
        return
    t = wb.add_geom()
    t.name = "table"
    t.type = mujoco.mjtGeom.mjGEOM_BOX
    hx, hy = cfg.table_half_size
    t.size = [hx, hy, 0.02]
    t.pos = [cfg.table_center[0], cfg.table_center[1], cfg.table_z - 0.02]
    t.rgba = [0.82, 0.8, 0.76, 1]  # light, low-saturation: easy background for colour segmentation
    t.friction = list(cfg.table_friction)


def _add_cameras_and_lights(spec: mujoco.MjSpec, cfg: SceneConfig) -> None:
    wb = spec.worldbody
    light = wb.add_light()
    light.pos = [0.5, 0, 2.0]
    light.dir = [0, 0, -1]
    light.diffuse = [0.7, 0.7, 0.7]
    light.castshadow = False

    cam = wb.add_camera()
    cam.name = "overhead"
    x, y = cfg.overhead_cam_xy
    cam.pos = [x, y, cfg.table_z + cfg.overhead_cam_height]
    cam.quat = [0.7071068, 0, 0, -0.7071068]  # looking straight down, image "up" = +x (away from robot)
    cam.fovy = 60

    cam = wb.add_camera()
    cam.name = "front"
    cam.pos = [1.4, 0.0, cfg.table_z + 0.7]
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [0, 1, 0, -0.45, 0, 0.9]
    cam.fovy = 50

    spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960


def _add_aruco(spec: mujoco.MjSpec, cfg: SceneConfig) -> None:
    """Flat ArUco markers on the table (visual only). ``side`` = black square side length.

    Orientation: marker top points along robot +x (like the printed sheet placed with its
    top edge away from the robot, sheet yaw = -90 deg; see vision/calibration.py).
    """
    if not cfg.aruco_markers:
        return
    from vision.aruco_markers import QUIET_ZONE, marker_texture_png

    for mid, (x, y), side in cfg.aruco_markers:
        tex = spec.add_texture()
        tex.name = f"aruco_tex_{mid}"
        tex.file = str(marker_texture_png(mid))
        tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        mat = spec.add_material()
        mat.name = f"aruco_mat_{mid}"
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
        g = spec.worldbody.add_geom()
        g.name = f"aruco_{mid}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        half = side / 2 * (1 + 2 * QUIET_ZONE)  # texture includes the white quiet zone
        g.size = [half, half, 0.0005]
        g.pos = [x, y, cfg.table_z + 0.0005]
        g.quat = [0.7071068, 0, 0, -0.7071068]
        g.material = mat.name
        g.contype = 0
        g.conaffinity = 0


def build_spec(cfg: SceneConfig | None = None) -> mujoco.MjSpec:
    """Return an (uncompiled) MjSpec of the full scene. Edit it further if you like."""
    cfg = cfg or SceneConfig()
    spec = _build_robot_spec()
    spec.modelname = "getagrip_fr3"
    spec.option.timestep = cfg.timestep
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC  # better friction cones for grasping
    spec.option.impratio = 10  # stiffer friction, reduces slip artefacts
    _add_table(spec, cfg)
    _add_cameras_and_lights(spec, cfg)
    _add_aruco(spec, cfg)
    if cfg.fingertip is not None:
        _add_fingertips(spec, cfg.fingertip)

    object_bodies = []
    for obj, pos, yaw in cfg.objects:
        x, y, z = pos
        if z is None:
            z = cfg.table_z + obj.height / 2 + 0.0005
        object_bodies.append(add_object(spec, obj, (x, y, z), yaw))
    _add_finger_object_pairs(spec, cfg, object_bodies)

    if cfg.place_target is not None:
        s = spec.worldbody.add_site()
        s.name = "place_target"
        s.pos = list(cfg.place_target)
        s.size = [0.02, 0.0005, 0]
        s.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        s.rgba = [0.1, 0.9, 0.1, 0.4]
        s.group = 3  # hidden from camera renders by default (would confuse colour detection)

    return spec


def build_model(cfg: SceneConfig | None = None) -> mujoco.MjModel:
    return build_spec(cfg).compile()


def build_arm_only_model() -> mujoco.MjModel:
    """FR3 + hand without table or objects: used for IK/FK on the real robot."""
    return build_spec(SceneConfig(with_table=False)).compile()
