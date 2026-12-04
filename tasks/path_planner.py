"""Whole-body 3D collision checking & tiered path planning for Fairino FR3 + Halberd gripper.

Checks ALL moving parts of the robot against every table object, the table plane, and the robot base:
  - Arm links (upperarm, forearm, wrist1, wrist2, wrist3) via exact capsules fitted to the
    calibrated FAIRINO FR3 URDF meshes (`sim.fairino.model.Kinematics`, ~22 us per FK).
  - Halberd gripper housing (flange -> palm), palm bar, and left/right parallelogram fingers
    (wide open envelope when open, narrow when closed).
  - Optional held object rigidly attached to the TCP (flat plate/doily/napkin extending outward
    from the pinched fingertips, vertical coffee cup hanging 8 cm below the horizontal TCP, or lid).

Joint-space transit planner (`plan_joint_path`, for MoveJ):
  - Tier 0 (< 1 ms): direct linear joint-space MoveJ segment if collision-free.
  - Tier 1 (~5-20 ms): deterministic safe arcs using local MuJoCo damped-Jacobian lifting
    (zero controller RPC calls; preserves elbow/wrist branch and J6-only cup roll) —
    midpoint lift, lift-over-descend, lateral XY detours, and high transit hub.
  - Tier 2 (~30-150 ms): deterministic seeded BiRRT (RRT-Connect) in 6D joint space with
    greedy shortcutting for dense clutter.

Horizontal-constrained Cartesian planner (`plan_cartesian_path`, for MoveL cup/lid transport):
  - Keeps wrist orientation strictly constant (cup stays upright at all times!).
  - Tier 0: direct MoveL -> Tier 1: elevated horizontal arch / lateral XY detours -> Tier 2: 2D A*
    detour at safe heights, verified with full-body IK + soft limits + collision checking.
"""

from __future__ import annotations

import heapq
import math
import threading
from dataclasses import dataclass
from typing import Mapping, Sequence

import mujoco
import numpy as np

from sim.fairino.model import Kinematics, ctrl_to_model
from tasks.collision_planner import OBJECT_HEIGHTS_M, TableObstacle
from tasks.hard_code_per_object import (
    BORD_DIAMETER_M,
    CLOSING_AXES,
    CUP_DIAMETER_TOP_M,
    CUP_HEIGHT_M,
    LID_DIAMETER_M,
    ONDERLEGGER_DIAMETER_M,
    SERVIETTE_LENGTH_M,
    SERVIETTE_WIDTH_M,
    CupGraspPlan,
    CupPlacePlan,
    LidOnCupPlan,
    PlacePlan,
    ScrapeGraspConfig,
    ScrapeGraspPlan,
    canonical_label,
    closed_z_offset_m,
    is_plate_on_onderlegger_xy,
    object_half_extent_m,
)

# Joint soft-limit safety margin [deg] matching scripts/fairino_teach.py
LIMIT_MARGIN_DEG = 2.0

# Moving arm bodies checked against table obstacles (base_link & shoulder_link are bolted to the table).
_MOVING_LINK_NAMES: tuple[str, ...] = (
    "upperarm_link",
    "forearm_link",
    "wrist1_link",
    "wrist2_link",
    "wrist3_link",
)
# Distal bodies checked against the robot's central base/shoulder column for self-collision.
_SELF_CHECK_DISTAL_LINKS: frozenset[str] = frozenset({"wrist1_link", "wrist2_link", "wrist3_link"})


@dataclass(frozen=True)
class Obstacle3D:
    """Axis-aligned vertical 3D cylinder (round objects) or 3D OBB (napkin) resting on the table."""

    label: str
    xy: np.ndarray        # (2,) center XY [m]
    z_bottom: float       # [m]
    z_top: float          # [m]
    radius: float = 0.04  # for cylinder
    yaw: float | None = None
    hx: float = 0.0       # half-length for OBB
    hy: float = 0.0       # half-width for OBB
    is_box: bool = False


# Mounting-profile exclusion zone in robot base frame [m]:
# The arm stands centered on a ~20 cm wide aluminum extrusion profile running along X (y in [-0.10, +0.10]),
# whose mounting plate sits at z = 0.0 m (table_z is ~-0.072 m in y < -0.10). Add +2 cm vertical safety
# margin (z <= 0.02 m) across the table-side profile edge AND the entire backward half-space (y >= -0.10 m)
# so no arm link, wrist, gripper, or held object can swing low onto the mounting profile or behind the base.
BACK_PROFILE_Y_MIN_M = -0.10
BACK_PROFILE_Z_TOP_M = 0.02
_BACK_PROFILE_Y_MAX_M = 1.50
BACK_PROFILE_EXCLUSION = Obstacle3D(
    label="back_profile",
    xy=np.array([0.0, 0.5 * (BACK_PROFILE_Y_MIN_M + _BACK_PROFILE_Y_MAX_M)], dtype=float),  # x in [-1.50, 1.50], y in [-0.10, 1.50]
    z_bottom=-0.50,
    z_top=BACK_PROFILE_Z_TOP_M,
    yaw=0.0,
    hx=1.50,
    hy=0.5 * (_BACK_PROFILE_Y_MAX_M - BACK_PROFILE_Y_MIN_M),
    is_box=True,
)


@dataclass(frozen=True)
class HeldObject:
    """Rigid geometry of an object currently gripped in the Halberd fingers (expressed in TCP frame)."""

    label: str
    is_horizontal: bool                  # True for horizontal-wrist coffee_cup
    closing_axis_tcp: np.ndarray         # (3,) unit vector in TCP frame (left -> right finger)
    center_offset_m: float               # flat: along +closing_axis_tcp; cup: overshoot past center along +z_tcp
    cup_grasp_height_m: float = 0.08
    dz_closed_m: float = 0.0158
    lid_on_cup: bool = False


@dataclass(frozen=True)
class CollisionResult:
    """Result of a whole-body 3D collision check."""

    free: bool
    clearance_m: float
    reason: str = ""


@dataclass(frozen=True)
class _LinkCapsule:
    name: str
    body_id: int
    pts_local: np.ndarray   # (K, 3) sample points along the capsule axis in body frame
    radius: float
    table_clearance_m: float
    check_self: bool


def obstacle_3d_from_table_obstacle(
    obs: TableObstacle,
    table_z: float,
    *,
    stack_z_m: float = 0.0,
) -> Obstacle3D:
    """Build a 3D upright obstacle volume from a 2D ``TableObstacle`` and ``table_z``."""
    canon = canonical_label(obs.label)
    xy = np.asarray(obs.xy, dtype=float).reshape(2)
    h = float(OBJECT_HEIGHTS_M.get(canon, 0.03))
    z_bot = float(table_z) + float(stack_z_m)
    z_top = z_bot + h
    if canon == "paper_napkin":
        return Obstacle3D(
            label=canon,
            xy=xy,
            z_bottom=z_bot,
            z_top=z_top,
            yaw=0.0 if obs.yaw is None else float(obs.yaw),
            hx=0.5 * SERVIETTE_LENGTH_M,
            hy=0.5 * SERVIETTE_WIDTH_M,
            is_box=True,
        )
    diam = {
        "onderleggertje": ONDERLEGGER_DIAMETER_M,
        "paper_plate": BORD_DIAMETER_M,
        "coffee_cup": CUP_DIAMETER_TOP_M,
        "lid": LID_DIAMETER_M,
    }.get(canon, 0.08)
    return Obstacle3D(
        label=canon,
        xy=xy,
        z_bottom=z_bot,
        z_top=z_top,
        radius=0.5 * diam,
        yaw=obs.yaw,
        is_box=False,
    )


def obstacles_3d_from_any(
    obstacles: Mapping[str, object] | Sequence[TableObstacle | Obstacle3D] | None,
    table_z: float,
    *,
    exclude_labels: Sequence[str] = (),
) -> list[Obstacle3D]:
    """Convert ``dict[label, ObjectPose]``, ``list[TableObstacle]``, or ``list[Obstacle3D]`` into 3D obstacles."""
    if not obstacles:
        return []
    excl = set()
    for lbl in exclude_labels:
        try:
            excl.add(canonical_label(lbl))
        except ValueError:
            excl.add(lbl)

    raw_table: list[TableObstacle] = []
    out: list[Obstacle3D] = []
    if isinstance(obstacles, Mapping):
        for lbl, pose in obstacles.items():
            try:
                canon = canonical_label(lbl)
            except ValueError:
                continue
            if canon in excl:
                continue
            xy = np.asarray(getattr(pose, "xy", pose), dtype=float).reshape(2)
            raw_table.append(TableObstacle(label=canon, xy=xy, yaw=getattr(pose, "yaw", None)))
    else:
        for item in obstacles:
            if isinstance(item, Obstacle3D):
                if item.label not in excl:
                    out.append(item)
            elif isinstance(item, TableObstacle):
                canon = canonical_label(item.label)
                if canon not in excl:
                    raw_table.append(TableObstacle(label=canon, xy=np.asarray(item.xy, float).reshape(2), yaw=item.yaw))

    by_lbl = {o.label: o for o in raw_table}
    cup_xy = by_lbl["coffee_cup"].xy if "coffee_cup" in by_lbl else None
    ond_xy = by_lbl["onderleggertje"].xy if "onderleggertje" in by_lbl else None

    for o in raw_table:
        stack_z = 0.0
        if o.label == "paper_plate" and ond_xy is not None and is_plate_on_onderlegger_xy(o.xy, ond_xy):
            stack_z = 0.002
        elif o.label == "lid" and cup_xy is not None and float(np.linalg.norm(o.xy - cup_xy)) <= 0.04:
            stack_z = CUP_HEIGHT_M
        out.append(obstacle_3d_from_table_obstacle(o, table_z, stack_z_m=stack_z))
    return out


def held_object_from_plan(
    grasp_plan: ScrapeGraspPlan | CupGraspPlan | LidOnCupPlan,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    *,
    lid_on_cup: bool = False,
) -> HeldObject:
    """Build a ``HeldObject`` describing the object held in the gripper after executing ``grasp_plan``."""
    canon = canonical_label(grasp_plan.label)
    ax = np.asarray(CLOSING_AXES[cfg.closing_axis], dtype=float)
    if isinstance(grasp_plan, CupGraspPlan) or canon == "coffee_cup":
        return HeldObject(
            label="coffee_cup",
            is_horizontal=True,
            closing_axis_tcp=ax,
            center_offset_m=float(cfg.cup_overshoot_m),
            cup_grasp_height_m=float(cfg.cup_grasp_height_m),
            dz_closed_m=0.0,
            lid_on_cup=lid_on_cup,
        )
    if isinstance(grasp_plan, LidOnCupPlan) or canon == "lid":
        return HeldObject(
            label="lid",
            is_horizontal=False,
            closing_axis_tcp=ax,
            center_offset_m=0.0,
            dz_closed_m=closed_z_offset_m(cfg.finger, cfg.finger_start_pct, 52.0),
        )
    half_ext = object_half_extent_m(canon)
    return HeldObject(
        label=canon,
        is_horizontal=False,
        closing_axis_tcp=ax,
        center_offset_m=float(half_ext - cfg.right_finger_inset_m),
        dz_closed_m=closed_z_offset_m(cfg.finger, cfg.finger_start_pct, cfg.finger_end_pct),
    )


def _signed_dist_points_to_obstacle(pts: np.ndarray, obs: Obstacle3D) -> np.ndarray:
    """Exact 3D signed distance [m] from each point in ``pts`` (N, 3) to upright ``obs`` (< 0 inside)."""
    dxy_vec = pts[:, :2] - obs.xy[None, :]
    if obs.is_box:
        a = 0.0 if obs.yaw is None else float(obs.yaw)
        ca, sa = math.cos(-a), math.sin(-a)
        lx = ca * dxy_vec[:, 0] - sa * dxy_vec[:, 1]
        ly = sa * dxy_vec[:, 0] + ca * dxy_vec[:, 1]
        dx = np.abs(lx) - obs.hx
        dy = np.abs(ly) - obs.hy
        inside_xy = (dx <= 0.0) & (dy <= 0.0)
        d_xy = np.where(
            inside_xy,
            np.maximum(dx, dy),
            np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0)),
        )
    else:
        d_xy = np.linalg.norm(dxy_vec, axis=1) - obs.radius

    d_z = np.maximum(obs.z_bottom - pts[:, 2], pts[:, 2] - obs.z_top)
    inside = (d_xy <= 0.0) & (d_z <= 0.0)
    return np.where(
        inside,
        np.maximum(d_xy, d_z),
        np.hypot(np.maximum(d_xy, 0.0), np.maximum(d_z, 0.0)),
    )


def _held_object_world_spheres(T_tcp: np.ndarray, held: HeldObject) -> tuple[np.ndarray, np.ndarray]:
    """World-frame sample sphere centers (M, 3) and radii (M,) covering the currently held object."""
    p_tcp = T_tcp[:3, 3]
    R_tcp = T_tcp[:3, :3]

    if held.is_horizontal:
        # Horizontal coffee cup: center is cup_overshoot_m BEHIND TCP along -z_tcp; cup is vertical in world Z.
        c_xy = (p_tcp - held.center_offset_m * R_tcp[:, 2])[:2]
        r_cup = 0.5 * CUP_DIAMETER_TOP_M  # 0.035 m
        cup_h = CUP_HEIGHT_M + (0.015 if held.lid_on_cup else 0.0)
        z_bot = float(p_tcp[2]) - held.cup_grasp_height_m
        z_top = z_bot + cup_h
        # Keep sphere centers inside [z_bot + r_eff, z_top - r_eff] or small vertical discs so bottom z is exact!
        # Using 4 spheres along vertical axis with radius r_cup, clamped so lowest sphere bottom == z_bot:
        z_lo = min(z_bot + r_cup, 0.5 * (z_bot + z_top))
        z_hi = max(z_top - r_cup, z_lo)
        zs = np.linspace(z_lo, z_hi, 4)
        pts = np.column_stack([np.full(4, c_xy[0]), np.full(4, c_xy[1]), zs])
        # Also include bottom rim ring (radius 0.012 m at z = z_bot + 0.012) so bottom edge clearance is exact!
        ang = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        r_ring = max(0.0, r_cup - 0.010)
        rim = np.column_stack([
            c_xy[0] + r_ring * np.cos(ang),
            c_xy[1] + r_ring * np.sin(ang),
            np.full(6, z_bot + 0.010),
        ])
        all_pts = np.vstack([pts, rim])
        all_rads = np.concatenate([np.full(4, r_cup), np.full(6, 0.010)])
        return all_pts, all_rads

    # Flat object or lid held at the fingertips (z_local = +dz_closed_m along TCP +z).
    # Sphere radius = 0.008 m -> bottom sits at fingertip_z - 0.008 (thin flat disc).
    r_disc = 0.008
    ax = held.closing_axis_tcp
    z_local = np.array([0.0, 0.0, 1.0], dtype=float)
    perp = np.cross(z_local, ax)
    perp_n = float(np.linalg.norm(perp))
    perp = perp / perp_n if perp_n > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=float)
    center_local = held.center_offset_m * ax + held.dz_closed_m * z_local

    if held.label == "paper_napkin":
        # Long axis is along `ax` (length = 19.7 cm), short axis along `perp` (width = 10.3 cm).
        hl = max(0.0, 0.5 * SERVIETTE_LENGTH_M - r_disc)
        hw = max(0.0, 0.5 * SERVIETTE_WIDTH_M - r_disc)
        offsets_local = [
            center_local,
            center_local + hl * ax + hw * perp,
            center_local + hl * ax - hw * perp,
            center_local - hl * ax + hw * perp,
            center_local - hl * ax - hw * perp,
            center_local + hl * ax,
            center_local - hl * ax,
        ]
    else:
        diam = {
            "onderleggertje": ONDERLEGGER_DIAMETER_M,
            "paper_plate": BORD_DIAMETER_M,
            "lid": LID_DIAMETER_M,
        }.get(held.label, 0.08)
        r_ring = max(0.0, 0.5 * diam - r_disc)
        offsets_local = [center_local]
        if r_ring > 0.005:
            for a in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
                offsets_local.append(center_local + r_ring * (math.cos(a) * ax + math.sin(a) * perp))

    local_arr = np.asarray(offsets_local, dtype=float)
    world_pts = local_arr @ R_tcp.T + p_tcp[None, :]
    return world_pts, np.full(len(world_pts), r_disc, dtype=float)


def _fit_mesh_capsule(model: mujoco.MjModel, geom_id: int) -> tuple[np.ndarray, float]:
    """Fit a tight outer bounding capsule (or sphere for compact wrist links) to a URDF STL mesh."""
    mid = model.geom_dataid[geom_id]
    vadr = model.mesh_vertadr[mid]
    vnum = model.mesh_vertnum[mid]
    verts = model.mesh_vert[vadr : vadr + vnum]
    R_g = np.zeros(9, dtype=float)
    mujoco.mju_quat2Mat(R_g, model.geom_quat[geom_id])
    vb = verts @ R_g.reshape(3, 3).T + model.geom_pos[geom_id]

    spans = vb.max(axis=0) - vb.min(axis=0)
    sorted_spans = np.sort(spans)
    ax_i = int(np.argmax(spans))
    c = 0.5 * (vb.min(axis=0) + vb.max(axis=0))

    # Compact links (wrist1/2/3): a single tight bounding sphere avoids inflating along a disc diameter
    if float(sorted_spans[2]) <= 1.5 * float(sorted_spans[1]):
        rad = float(np.linalg.norm(vb - c[None, :], axis=1).max())
        return c.reshape(1, 3), rad

    other = [j for j in range(3) if j != ax_i]
    r_trans = float(np.hypot(vb[:, other[0]] - c[other[0]], vb[:, other[1]] - c[other[1]]).max())
    lo, hi = float(vb[:, ax_i].min()), float(vb[:, ax_i].max())

    p0 = c.copy()
    p1 = c.copy()
    p0[ax_i] = min(c[ax_i], lo + 0.5 * r_trans)
    p1[ax_i] = max(c[ax_i], hi - 0.5 * r_trans)
    ab = p1 - p0
    ab2 = float(np.dot(ab, ab))
    s = np.clip(((vb - p0) @ ab) / max(ab2, 1e-12), 0.0, 1.0)
    rad = float(np.linalg.norm(vb - (p0 + np.outer(s, ab)), axis=1).max())

    length = float(np.linalg.norm(ab))
    k = max(2, int(math.ceil(length / 0.045)) + 1)
    ts = np.linspace(0.0, 1.0, k)
    pts = p0[None, :] + ts[:, None] * ab[None, :]
    return pts, rad


class WholeBodyCollisionChecker:
    """Fast whole-body 3D collision & clearance checker backed by the calibrated Fairino MuJoCo model."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.kin = Kinematics()
        self.model = self.kin.model
        self.data = self.kin.data
        self.cal = self.kin.cal
        self._signs = np.asarray(self.cal["joint_sign"], dtype=float)
        self._default_limits_deg: list[tuple[float, float]] = [
            (float(lo), float(hi)) for lo, hi in self.cal["soft_limits_deg"]
        ]

        # Build exact arm link capsules from the FAIRINO URDF STL meshes
        self._arm_capsules: list[_LinkCapsule] = []
        body_to_geom: dict[int, int] = {}
        for gi in range(self.model.ngeom):
            if self.model.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
                body_to_geom[int(self.model.geom_bodyid[gi])] = gi

        for bname in _MOVING_LINK_NAMES:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid < 0 or bid not in body_to_geom:
                continue
            pts_local, rad = _fit_mesh_capsule(self.model, body_to_geom[bid])
            self._arm_capsules.append(
                _LinkCapsule(
                    name=bname,
                    body_id=bid,
                    pts_local=pts_local,
                    radius=rad,
                    table_clearance_m=0.006,
                    check_self=(bname in _SELF_CHECK_DISTAL_LINKS),
                )
            )

        # Precompute gripper geometry in TCP frame (z = 0 at fingertips, z = -0.210 at flange).
        # Covers the Halberd PCB, bayonet mount, servo housing, cable connector, palm, and fingers.
        # Housing: z in [-0.210, -0.070], r = 0.048 m (bottom of housing sphere sits 2.2 cm above tips)
        self._grip_housing_local = np.array(
            [[0.0, 0.0, z] for z in (-0.195, -0.155, -0.115, -0.075)],
            dtype=float,
        )
        self._grip_housing_rad = 0.048

        # Palm bar: spans +/- 0.042 m along X (closing_axis = -x) at z = -0.068, r = 0.024 m
        self._grip_palm_local = np.array(
            [[-0.042, 0.0, -0.068], [0.0, 0.0, -0.068], [0.042, 0.0, -0.068]],
            dtype=float,
        )
        self._grip_palm_rad = 0.024

        # Open fingers: two parallelogram jaws at +/- 0.038 m along X, z in [-0.060, -0.014], r = 0.014 m
        # (sphere bottom is EXACTLY at z = 0.0 = fingertip!)
        self._fingers_open_local = np.array(
            [
                [-0.038, 0.0, -0.056],
                [-0.038, 0.0, -0.035],
                [-0.038, 0.0, -0.014],
                [+0.038, 0.0, -0.056],
                [+0.038, 0.0, -0.035],
                [+0.038, 0.0, -0.014],
            ],
            dtype=float,
        )
        self._fingers_open_rad = 0.014

        # Closed fingers: central jaws z in [-0.060, -0.014], r = 0.015 m (sphere bottom at z = 0.001)
        self._fingers_closed_local = np.array(
            [[0.0, 0.0, -0.056], [0.0, 0.0, -0.035], [0.0, 0.0, -0.015]],
            dtype=float,
        )
        self._fingers_closed_rad = 0.015

        # Pre-allocated constant radii arrays for zero-alloc fast collision checking
        self._arm_rads = [np.full(len(c.pts_local), c.radius, dtype=float) for c in self._arm_capsules]
        self._grip_housing_rads = np.full(len(self._grip_housing_local), self._grip_housing_rad, dtype=float)
        self._grip_palm_rads = np.full(len(self._grip_palm_local), self._grip_palm_rad, dtype=float)
        self._fingers_open_rads = np.full(len(self._fingers_open_local), self._fingers_open_rad, dtype=float)
        self._fingers_closed_rads = np.full(len(self._fingers_closed_local), self._fingers_closed_rad, dtype=float)

        self._upperarm_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "upperarm_link")
        self._upperarm_cap = next((c for c in self._arm_capsules if c.name == "upperarm_link"), None)
        self._forearm_cap = next((c for c in self._arm_capsules if c.name == "forearm_link"), None)
        self._base_xy = np.array([0.0, 0.0], dtype=float)

    def _fk_locked(self, q_rad: np.ndarray) -> tuple[np.ndarray, list[tuple[str, np.ndarray, float, float, bool]]]:
        """Run mj_kinematics (caller must hold self._lock) and return (T_tcp, arm_parts)."""
        q_deg = np.degrees(np.asarray(q_rad, dtype=float))
        self.data.qpos[self.kin.qadr] = ctrl_to_model(q_deg, self.cal)
        mujoco.mj_kinematics(self.model, self.data)
        T_tcp = self.kin._site_T(self.kin.site_tcp)
        parts: list[tuple[str, np.ndarray, float, float, bool]] = []
        for cap in self._arm_capsules:
            R_b = self.data.xmat[cap.body_id].reshape(3, 3)
            p_b = self.data.xpos[cap.body_id]
            wpts = cap.pts_local @ R_b.T + p_b[None, :]
            parts.append((cap.name, wpts, cap.radius, cap.table_clearance_m, cap.check_self))
        return T_tcp, parts

    def fk_tcp(self, q_rad: np.ndarray) -> np.ndarray:
        """Fast local TCP 4x4 pose [m] for ``q_rad``."""
        with self._lock:
            q_deg = np.degrees(np.asarray(q_rad, dtype=float))
            self.data.qpos[self.kin.qadr] = ctrl_to_model(q_deg, self.cal)
            mujoco.mj_kinematics(self.model, self.data)
            return self.kin._site_T(self.kin.site_tcp)

    def shift_q_local(
        self,
        q_rad: np.ndarray,
        dxyz: Sequence[float],
        *,
        keep_orient: bool = True,
        soft_limits_deg: list[tuple[float, float]] | None = None,
        steps: int = 10,
    ) -> np.ndarray | None:
        """Shift TCP by ``dxyz`` [m] using local MuJoCo damped-Jacobian IK (0 RPC calls, same joint branch)."""
        lims = soft_limits_deg or self._default_limits_deg
        lo_deg = np.array([lo + LIMIT_MARGIN_DEG for lo, _ in lims], dtype=float)
        hi_deg = np.array([hi - LIMIT_MARGIN_DEG for _, hi in lims], dtype=float)
        q_deg = np.clip(np.degrees(np.asarray(q_rad, dtype=float)), lo_deg, hi_deg)
        delta = np.asarray(dxyz, dtype=float).reshape(3)

        with self._lock:
            self.data.qpos[self.kin.qadr] = ctrl_to_model(q_deg, self.cal)
            mujoco.mj_kinematics(self.model, self.data)
            p0 = self.data.site_xpos[self.kin.site_tcp].copy()
            R0 = self.data.site_xmat[self.kin.site_tcp].reshape(3, 3).copy()
            p_goal = p0 + delta
            jacp = np.zeros((3, self.model.nv), dtype=float)
            jacr = np.zeros((3, self.model.nv), dtype=float)

            for _ in range(steps):
                self.data.qpos[self.kin.qadr] = ctrl_to_model(q_deg, self.cal)
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)
                err_p = p_goal - self.data.site_xpos[self.kin.site_tcp]
                if float(np.linalg.norm(err_p)) < 0.004:
                    break
                mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.kin.site_tcp)
                Jp = jacp[:, self.kin.qadr]
                if keep_orient:
                    R_cur = self.data.site_xmat[self.kin.site_tcp].reshape(3, 3)
                    err_r = 0.5 * (
                        np.cross(R_cur[:, 0], R0[:, 0])
                        + np.cross(R_cur[:, 1], R0[:, 1])
                        + np.cross(R_cur[:, 2], R0[:, 2])
                    )
                    J = np.vstack([Jp, 0.35 * jacr[:, self.kin.qadr]])
                    err = np.concatenate([np.clip(err_p, -0.07, 0.07), 0.35 * np.clip(err_r, -0.25, 0.25)])
                else:
                    J = Jp
                    err = np.clip(err_p, -0.07, 0.07)
                dq_model = J.T @ np.linalg.solve(J @ J.T + 0.0004 * np.eye(J.shape[0]), err)
                q_deg = np.clip(q_deg + np.degrees(dq_model) / self._signs, lo_deg, hi_deg)

            self.data.qpos[self.kin.qadr] = ctrl_to_model(q_deg, self.cal)
            mujoco.mj_kinematics(self.model, self.data)
            achieved = self.data.site_xpos[self.kin.site_tcp] - p0

        # Require meaningful progress in the requested direction (at least 40% of requested shift)
        req_norm = float(np.linalg.norm(delta))
        if req_norm > 1e-4 and float(np.dot(achieved, delta)) < 0.35 * req_norm * req_norm:
            return None
        return np.radians(q_deg)

    def check_config(
        self,
        q_rad: np.ndarray,
        obstacles: Sequence[Obstacle3D],
        table_z: float,
        *,
        held: HeldObject | None = None,
        fingers_open: bool = True,
        margin_m: float = 0.018,
        check_table: bool = True,
        finger_table_margin_m: float = 0.005,
        check_self: bool = True,
        check_exclusion: bool = True,
        excl_floor_m: float = 0.0,
    ) -> CollisionResult:
        """Whole-body 3D clearance check for one joint configuration ``q_rad``."""
        with self._lock:
            T_tcp, arm_parts = self._fk_locked(q_rad)

        R_tcp = T_tcp[:3, :3]
        p_tcp = T_tcp[:3, 3]

        # Collect all (name, world_pts (K,3), radii (K,), table_margin, check_self)
        parts: list[tuple[str, np.ndarray, np.ndarray, float, bool]] = [
            (name, pts, self._arm_rads[i], tclr, cself)
            for i, (name, pts, _rad, tclr, cself) in enumerate(arm_parts)
        ]
        parts.append((
            "gripper_housing",
            self._grip_housing_local @ R_tcp.T + p_tcp[None, :],
            self._grip_housing_rads,
            0.006,
            True,
        ))
        parts.append((
            "gripper_palm",
            self._grip_palm_local @ R_tcp.T + p_tcp[None, :],
            self._grip_palm_rads,
            0.005,
            True,
        ))
        f_local = self._fingers_open_local if fingers_open else self._fingers_closed_local
        f_rads = self._fingers_open_rads if fingers_open else self._fingers_closed_rads
        parts.append((
            "gripper_fingers",
            f_local @ R_tcp.T + p_tcp[None, :],
            f_rads,
            finger_table_margin_m,
            True,
        ))
        if held is not None:
            h_pts, h_rads = _held_object_world_spheres(T_tcp, held)
            parts.append((f"held_{held.label}", h_pts, h_rads, finger_table_margin_m, True))

        min_clr = 10.0
        worst_reason = ""

        # 1. Table plane check (never let arm/gripper/held object plunge into the table!)
        if check_table:
            tz = float(table_z)
            for name, pts, rads, t_req, _ in parts:
                clr = float((pts[:, 2] - rads - tz).min())
                # Table clearance is checked against min(t_req, max(0.0, margin_m)) when escaping a tight pose,
                # otherwise against t_req (5 mm for arm links, 2 mm for fingers/held during transit).
                req = min(t_req, margin_m) if margin_m < t_req else t_req
                if clr < req:
                    # Report signed clearance strictly below margin_m so escape logic tracks progress cleanly
                    c_rep = min(clr, margin_m - (req - clr))
                    if c_rep < min_clr:
                        min_clr = c_rep
                        worst_reason = f"{name} vs table (z_clr={clr * 1000:.1f}mm < {req * 1000:.0f}mm)"

        # 2. Self-collision / base column guard (prevents wrist/gripper swinging into base, upperarm, or forearm)
        if check_self:
            base_col = Obstacle3D(
                label="robot_base",
                xy=self._base_xy,
                z_bottom=float(table_z) - 0.10,
                z_top=0.23,
                radius=0.070,
            )
            upper_pts = parts[0][1] if len(parts) > 0 and parts[0][0] == "upperarm_link" else None
            upper_r = self._upperarm_cap.radius if self._upperarm_cap is not None else 0.074
            fore_pts = parts[1][1] if len(parts) > 1 and parts[1][0] == "forearm_link" else None
            fore_r = self._forearm_cap.radius if self._forearm_cap is not None else 0.067
            for name, pts, rads, _, cself in parts:
                if not cself:
                    continue
                d_base = float((_signed_dist_points_to_obstacle(pts, base_col) - rads).min())
                if d_base < 0.0 and d_base < min_clr:
                    min_clr = min(d_base, margin_m + d_base)
                    worst_reason = f"{name} vs robot_base ({d_base * 1000:.1f}mm)"
                if upper_pts is not None and name.startswith(("gripper_", "held_")):
                    diff = pts[:, None, :] - upper_pts[None, :, :]
                    d_ua = float((np.linalg.norm(diff, axis=2) - rads[:, None] - upper_r).min())
                    if d_ua < 0.005 and d_ua < min_clr:
                        min_clr = min(d_ua, margin_m - (0.005 - d_ua))
                        worst_reason = f"{name} vs upperarm ({d_ua * 1000:.1f}mm)"
                if fore_pts is not None and name.startswith(("gripper_", "held_")):
                    diff = pts[:, None, :] - fore_pts[None, :, :]
                    d_fa = float((np.linalg.norm(diff, axis=2) - rads[:, None] - fore_r).min())
                    if d_fa < 0.005 and d_fa < min_clr:
                        min_clr = min(d_fa, margin_m - (0.005 - d_fa))
                        worst_reason = f"{name} vs forearm ({d_fa * 1000:.1f}mm)"

        # 2b. Backward mounting-profile exclusion zone (y > 0, z <= 0.02 m across full width)
        excl_hit = False
        if check_exclusion:
            excl = BACK_PROFILE_EXCLUSION
            if float(table_z) - 0.20 < excl.z_bottom:
                excl = Obstacle3D(
                    label=excl.label,
                    xy=excl.xy,
                    z_bottom=float(table_z) - 0.20,
                    z_top=excl.z_top,
                    yaw=excl.yaw,
                    hx=excl.hx,
                    hy=excl.hy,
                    is_box=True,
                )
            for name, pts, rads, _, _ in parts:
                d_excl = float((_signed_dist_points_to_obstacle(pts, excl) - rads).min())
                if d_excl < excl_floor_m:
                    excl_hit = True
                    c_rep = min(d_excl, margin_m + d_excl)
                    if c_rep < min_clr or "back_profile" not in worst_reason:
                        if c_rep < min_clr:
                            min_clr = c_rep
                        if not worst_reason or c_rep <= min_clr:
                            worst_reason = f"{name} vs back_profile (excl={d_excl * 1000:.1f}mm)"

        # 3. Table obstacles check (every moving link + gripper + held object vs every obstacle)
        if obstacles:
            all_pts = np.vstack([p[1] for p in parts])
            all_rads = np.concatenate([p[2] for p in parts])
            part_slices: list[tuple[str, int, int]] = []
            idx = 0
            for name, pts, _, _, _ in parts:
                part_slices.append((name, idx, idx + len(pts)))
                idx += len(pts)

            for obs in obstacles:
                clrs = _signed_dist_points_to_obstacle(all_pts, obs) - all_rads
                i_min = int(np.argmin(clrs))
                c_min = float(clrs[i_min])
                if c_min < min_clr:
                    min_clr = c_min
                    hit_part = next(n for n, a, b in part_slices if a <= i_min < b)
                    worst_reason = f"{hit_part} vs {obs.label} (clr={c_min * 1000:.1f}mm)"

        is_free = (min_clr >= margin_m) and not excl_hit
        return CollisionResult(free=is_free, clearance_m=min_clr, reason="" if is_free else worst_reason)

    def check_tcp_and_held_pose(
        self,
        T_tcp: np.ndarray,
        obstacles: Sequence[Obstacle3D],
        table_z: float,
        *,
        held: HeldObject | None = None,
        fingers_open: bool = False,
        margin_m: float = 0.018,
    ) -> CollisionResult:
        """Ultra-fast 0-IK check of gripper + held object at 4x4 TCP pose ``T_tcp`` (for pre-screening)."""
        R_tcp = T_tcp[:3, :3]
        p_tcp = T_tcp[:3, 3]
        f_local = self._fingers_open_local if fingers_open else self._fingers_closed_local
        f_rad = self._fingers_open_rad if fingers_open else self._fingers_closed_rad
        pts_list = [
            self._grip_housing_local @ R_tcp.T + p_tcp[None, :],
            self._grip_palm_local @ R_tcp.T + p_tcp[None, :],
            f_local @ R_tcp.T + p_tcp[None, :],
        ]
        rads_list = [
            np.full(len(self._grip_housing_local), self._grip_housing_rad, dtype=float),
            np.full(len(self._grip_palm_local), self._grip_palm_rad, dtype=float),
            np.full(len(f_local), f_rad, dtype=float),
        ]
        if held is not None:
            hp, hr = _held_object_world_spheres(T_tcp, held)
            pts_list.append(hp)
            rads_list.append(hr)
        all_pts = np.vstack(pts_list)
        all_rads = np.concatenate(rads_list)

        min_clr = float((all_pts[:, 2] - all_rads - float(table_z)).min()) + margin_m - 0.005
        reason = "" if min_clr >= margin_m else "gripper/held vs table"
        d_excl = float((_signed_dist_points_to_obstacle(all_pts, BACK_PROFILE_EXCLUSION) - all_rads).min())
        excl_hit = d_excl < 0.0
        if excl_hit:
            c_rep = min(d_excl, margin_m + d_excl)
            if c_rep < min_clr:
                min_clr = c_rep
            reason = f"gripper/held vs back_profile (excl={d_excl * 1000:.1f}mm)"
        for obs in obstacles:
            clrs = _signed_dist_points_to_obstacle(all_pts, obs) - all_rads
            c_min = float(clrs.min())
            if c_min < min_clr:
                min_clr = c_min
                reason = f"gripper/held vs {obs.label} (clr={c_min * 1000:.1f}mm)"
        is_free = (min_clr >= margin_m) and not excl_hit
        return CollisionResult(free=is_free, clearance_m=min_clr, reason="" if is_free else reason)

    def in_soft_limits(
        self,
        q_rad: np.ndarray,
        soft_limits_deg: list[tuple[float, float]] | None = None,
    ) -> bool:
        lims = soft_limits_deg or self._default_limits_deg
        q_deg = np.degrees(np.asarray(q_rad, dtype=float))
        return all((lo + LIMIT_MARGIN_DEG) <= float(v) <= (hi - LIMIT_MARGIN_DEG) for v, (lo, hi) in zip(q_deg, lims))

    def check_joint_segment(
        self,
        q0_rad: np.ndarray,
        q1_rad: np.ndarray,
        obstacles: Sequence[Obstacle3D],
        table_z: float,
        *,
        held: HeldObject | None = None,
        fingers_open: bool = True,
        margin_m: float = 0.018,
        step_deg: float = 3.0,
        soft_limits_deg: list[tuple[float, float]] | None = None,
        start_escape_clr: float | None = None,
        goal_escape_clr: float | None = None,
        check_table: bool = True,
    ) -> CollisionResult:
        """Verify an entire linear joint-space MoveJ segment ``q0 -> q1`` is collision-free and in limits."""
        q0 = np.asarray(q0_rad, dtype=float)
        q1 = np.asarray(q1_rad, dtype=float)
        if not self.in_soft_limits(q1, soft_limits_deg):
            return CollisionResult(False, -1.0, "target joint config outside soft limits")

        max_dq_deg = float(np.degrees(np.abs(q1 - q0)).max())
        n_steps = max(8, int(math.ceil(max_dq_deg / max(step_deg, 1.0))) + 1)

        # Check midpoint first (bisection order) so blocked segments fail in ~0.1 ms!
        order = _bisection_indices(n_steps)
        # If escaping a tight start (q0) toward a clear target (q1), allow non-worsening clearance
        # along the escape move (e.g. lifting straight up beside a tall cup) as long as q1 is clear!
        excl_start_floor = 0.0
        if start_escape_clr is not None and goal_escape_clr is None:
            r_end = self.check_config(
                q1, obstacles, table_z, held=held, fingers_open=fingers_open,
                margin_m=margin_m, check_table=check_table,
            )
            start_esc_floor = min(margin_m, start_escape_clr - 0.002) if r_end.free else None
            if start_esc_floor is not None:
                r_excl0 = self.check_config(
                    q0, (), table_z, held=held, fingers_open=fingers_open,
                    margin_m=0.0, check_table=False, check_self=False, check_exclusion=True,
                )
                if not r_excl0.free:
                    excl_start_floor = r_excl0.clearance_m - 0.002
        else:
            start_esc_floor = None

        if goal_escape_clr is not None and start_escape_clr is None:
            r_beg = self.check_config(
                q0, obstacles, table_z, held=held, fingers_open=fingers_open,
                margin_m=margin_m, check_table=check_table,
            )
            goal_esc_floor = min(margin_m, goal_escape_clr - 0.002) if r_beg.free else None
        else:
            goal_esc_floor = None

        min_clr = 10.0
        for idx in order:
            s = idx / (n_steps - 1)
            q = (1.0 - s) * q0 + s * q1
            eff_margin = margin_m
            eff_excl_floor = 0.0
            if start_esc_floor is not None and s < 0.85:
                eff_margin = start_esc_floor
                eff_excl_floor = excl_start_floor
            elif start_escape_clr is not None and s <= 0.18:
                eff_margin = min(margin_m, start_escape_clr - 0.002 + (margin_m - start_escape_clr) * (s / 0.18))
                eff_excl_floor = excl_start_floor
            if goal_esc_floor is not None and s > 0.15:
                eff_margin = min(eff_margin, goal_esc_floor)
            elif goal_escape_clr is not None and s >= 0.82:
                eff_margin = min(eff_margin, goal_escape_clr - 0.002 + (margin_m - goal_escape_clr) * ((1.0 - s) / 0.18))
            res = self.check_config(
                q,
                obstacles,
                table_z,
                held=held,
                fingers_open=fingers_open,
                margin_m=eff_margin,
                check_table=check_table,
                excl_floor_m=eff_excl_floor,
            )
            if res.clearance_m < min_clr:
                min_clr = res.clearance_m
            if not res.free:
                return CollisionResult(False, res.clearance_m, f"s={s:.2f}: {res.reason}")
        return CollisionResult(True, min_clr, "")


def _bisection_indices(n: int) -> list[int]:
    """Return indices 0..n-1 ordered midpoint-first so blocked segments fail on the very first check."""
    if n <= 2:
        return list(range(n))
    out = [n // 2, 0, n - 1]
    seen = set(out)
    queue = [(0, n // 2), (n // 2, n - 1)]
    while queue:
        a, b = queue.pop(0)
        if b - a <= 1:
            continue
        mid = (a + b) // 2
        if mid not in seen:
            out.append(mid)
            seen.add(mid)
        queue.append((a, mid))
        queue.append((mid, b))
    return out


_CHECKER_SINGLETON: WholeBodyCollisionChecker | None = None
_CHECKER_LOCK = threading.Lock()


def get_collision_checker() -> WholeBodyCollisionChecker:
    """Process-wide singleton ``WholeBodyCollisionChecker`` (loads Fairino MuJoCo URDF once)."""
    global _CHECKER_SINGLETON
    with _CHECKER_LOCK:
        if _CHECKER_SINGLETON is None:
            _CHECKER_SINGLETON = WholeBodyCollisionChecker()
        return _CHECKER_SINGLETON


def _read_soft_limits_deg(robot, checker: WholeBodyCollisionChecker) -> list[tuple[float, float]]:
    sdk = getattr(robot, "robot", None)
    if sdk is not None and hasattr(sdk, "GetJointSoftLimitDeg"):
        try:
            err, lim = sdk.GetJointSoftLimitDeg()
            if err == 0 and lim and len(lim) == 12:
                return [(float(lim[2 * i]), float(lim[2 * i + 1])) for i in range(6)]
        except Exception:
            pass
    return list(checker._default_limits_deg)


# ---------------------------------------------------------------------------
# Joint-space path planning (Tier 0 direct -> Tier 1 local Jacobian arcs -> Tier 2 BiRRT + shortcut)
# ---------------------------------------------------------------------------
def _path_joint_length(path: Sequence[np.ndarray]) -> float:
    return sum(float(np.linalg.norm(path[i + 1] - path[i])) for i in range(len(path) - 1))


def _shortcut_joint_path(
    checker: WholeBodyCollisionChecker,
    path: list[np.ndarray],
    obstacles: Sequence[Obstacle3D],
    table_z: float,
    *,
    held: HeldObject | None,
    fingers_open: bool,
    margin_m: float,
    soft_limits_deg: list[tuple[float, float]],
    start_escape_clr: float | None,
    goal_escape_clr: float | None,
    max_rounds: int = 40,
) -> list[np.ndarray]:
    """Greedy shortcutting: collapse unnecessary intermediate waypoints while preserving collision-freedom."""
    pts = [np.asarray(q, dtype=float) for q in path]
    if len(pts) <= 2:
        return pts

    # 1. Exact node-to-node greedy skipping (removes redundant waypoints deterministically)
    changed = True
    while changed and len(pts) > 2:
        changed = False
        i = 0
        while i < len(pts) - 2:
            for j in range(len(pts) - 1, i + 1, -1):
                se = start_escape_clr if i == 0 else None
                ge = goal_escape_clr if j == len(pts) - 1 else None
                if checker.check_joint_segment(
                    pts[i], pts[j], obstacles, table_z,
                    held=held, fingers_open=fingers_open, margin_m=margin_m,
                    soft_limits_deg=soft_limits_deg, start_escape_clr=se, goal_escape_clr=ge,
                ).free:
                    pts = pts[: i + 1] + pts[j:]
                    changed = True
                    break
            i += 1

    # 2. Interpolated edge-to-edge smoothing (pulls corners closer to straight line)
    rng = np.random.default_rng(7)
    for _ in range(max_rounds):
        if len(pts) <= 2:
            break
        n_seg = len(pts) - 1
        i = int(rng.integers(0, n_seg))
        j = int(rng.integers(0, n_seg))
        if abs(j - i) < 2:
            continue
        if i > j:
            i, j = j, i
        a = float(rng.uniform(0.15, 0.85))
        b = float(rng.uniform(0.15, 0.85))
        qa = (1.0 - a) * pts[i] + a * pts[i + 1]
        qb = (1.0 - b) * pts[j] + b * pts[j + 1]
        if checker.check_joint_segment(
            qa, qb, obstacles, table_z,
            held=held, fingers_open=fingers_open, margin_m=margin_m,
            soft_limits_deg=soft_limits_deg,
        ).free:
            cand = pts[: i + 1] + [qa, qb] + pts[j + 1 :]
            if _path_joint_length(cand) < _path_joint_length(pts) - 1e-3:
                pts = cand

    # Final node-to-node cleanup pass
    i = 0
    while i < len(pts) - 2:
        for j in range(len(pts) - 1, i + 1, -1):
            se = start_escape_clr if i == 0 else None
            ge = goal_escape_clr if j == len(pts) - 1 else None
            if checker.check_joint_segment(
                pts[i], pts[j], obstacles, table_z,
                held=held, fingers_open=fingers_open, margin_m=margin_m,
                soft_limits_deg=soft_limits_deg, start_escape_clr=se, goal_escape_clr=ge,
            ).free:
                pts = pts[: i + 1] + pts[j:]
                break
        i += 1
    return pts


def _birrt_joint_space(
    checker: WholeBodyCollisionChecker,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    obstacles: Sequence[Obstacle3D],
    table_z: float,
    *,
    held: HeldObject | None,
    fingers_open: bool,
    margin_m: float,
    soft_limits_deg: list[tuple[float, float]],
    start_escape_clr: float | None,
    goal_escape_clr: float | None,
    max_iters: int = 220,
    step_rad: float = math.radians(14.0),
    rng_seed: int = 42,
) -> list[np.ndarray] | None:
    """Deterministic seeded RRT-Connect in 6D joint space with local corridor bias."""
    lo = np.radians([a + LIMIT_MARGIN_DEG for a, _ in soft_limits_deg])
    hi = np.radians([b - LIMIT_MARGIN_DEG for _, b in soft_limits_deg])

    # Corridor box around [q_start, q_goal] keeps elbows/wrists from making wild 180 deg flips
    # and respects live controller soft limits (J1..J6 with 2 deg safety margin).
    pad = np.radians([55.0, 55.0, 55.0, 55.0, 35.0, 35.0])
    box_lo = np.maximum(lo, np.minimum(q_start, q_goal) - pad)
    box_hi = np.minimum(hi, np.maximum(q_start, q_goal) + pad)

    rng = np.random.default_rng(rng_seed)
    tree_a: list[np.ndarray] = [q_start.copy()]
    parent_a: list[int] = [-1]
    tree_b: list[np.ndarray] = [q_goal.copy()]
    parent_b: list[int] = [-1]

    def _nearest(tree: list[np.ndarray], q: np.ndarray) -> int:
        arr = np.asarray(tree)
        dists = np.linalg.norm(arr - q[None, :], axis=1)
        return int(np.argmin(dists))

    def _extend(
        tree: list[np.ndarray],
        parents: list[int],
        q_target: np.ndarray,
        is_start_tree: bool,
    ) -> tuple[str, int]:
        idx = _nearest(tree, q_target)
        q_near = tree[idx]
        diff = q_target - q_near
        dist = float(np.linalg.norm(diff))
        if dist < 1e-6:
            return "reached", idx
        q_new = q_target.copy() if dist <= step_rad else q_near + (step_rad / dist) * diff
        se = start_escape_clr if (is_start_tree and idx == 0) else None
        ge = goal_escape_clr if (not is_start_tree and idx == 0) else None
        # When extending from tree_b (goal tree), q_near is closer to goal -> pass escape on start of segment
        if not is_start_tree:
            se, ge = ge, None
        if not checker.check_joint_segment(
            q_near, q_new, obstacles, table_z,
            held=held, fingers_open=fingers_open, margin_m=margin_m,
            step_deg=6.0, soft_limits_deg=soft_limits_deg,
            start_escape_clr=se, goal_escape_clr=ge,
        ).free:
            return "trapped", idx
        tree.append(q_new)
        parents.append(idx)
        return ("reached" if dist <= step_rad else "advanced"), len(tree) - 1

    def _connect(tree: list[np.ndarray], parents: list[int], q_target: np.ndarray, is_start_tree: bool) -> tuple[str, int]:
        status = "advanced"
        last_idx = 0
        for _ in range(18):
            status, last_idx = _extend(tree, parents, q_target, is_start_tree)
            if status != "advanced":
                break
        return status, last_idx

    def _trace(tree: list[np.ndarray], parents: list[int], idx: int) -> list[np.ndarray]:
        out = []
        while idx >= 0:
            out.append(tree[idx])
            idx = parents[idx]
        out.reverse()
        return out

    swapped = False
    for it in range(max_iters):
        p = float(rng.random())
        if p < 0.75:
            q_rand = rng.uniform(box_lo, box_hi)
        elif p < 0.90:
            # High-shoulder bias (lifts arm cleanly above table obstacles!)
            q_rand = rng.uniform(box_lo, box_hi)
            q_rand[1] = float(np.clip(q_rand[1] - math.radians(25.0), lo[1], hi[1]))
        else:
            # Explore wider J1-J4 within live soft limits, but keep J5/J6 inside the safe wrist corridor
            q_rand = rng.uniform(lo, hi)
            q_rand[4] = float(rng.uniform(box_lo[4], box_hi[4]))
            q_rand[5] = float(rng.uniform(box_lo[5], box_hi[5]))

        status_a, idx_a = _extend(tree_a, parent_a, q_rand, is_start_tree=not swapped)
        if status_a != "trapped":
            status_b, idx_b = _connect(tree_b, parent_b, tree_a[idx_a], is_start_tree=swapped)
            if status_b == "reached":
                path_a = _trace(tree_a, parent_a, idx_a)
                path_b = _trace(tree_b, parent_b, idx_b)
                path_b.reverse()
                full = path_a + path_b[1:]
                if swapped:
                    full.reverse()
                return full

        # Swap trees (standard RRT-Connect)
        tree_a, tree_b = tree_b, tree_a
        parent_a, parent_b = parent_b, parent_a
        swapped = not swapped

    return None


def _plan_joint_path_single_margin(
    checker: WholeBodyCollisionChecker,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    obstacles: Sequence[Obstacle3D],
    table_z: float,
    *,
    held: HeldObject | None,
    fingers_open: bool,
    margin_m: float,
    soft_limits_deg: list[tuple[float, float]],
    rng_seed: int,
) -> list[np.ndarray] | None:
    """Run Tier 0 -> Tier 1 -> Tier 2 at one fixed clearance margin. Returns [q_via..., q_goal] or None."""
    r0 = checker.check_config(q_start, obstacles, table_z, held=held, fingers_open=fingers_open, margin_m=margin_m)
    r1 = checker.check_config(q_goal, obstacles, table_z, held=held, fingers_open=fingers_open, margin_m=margin_m)
    # Never accept a goal that enters the backward mounting-profile exclusion zone
    if not checker.check_config(
        q_goal, (), table_z, held=held, fingers_open=fingers_open,
        margin_m=0.0, check_table=False, check_self=False, check_exclusion=True,
    ).free:
        return None
    start_esc = r0.clearance_m if not r0.free else None
    goal_esc = r1.clearance_m if not r1.free else None

    # Refuse if goal itself is in hard physical penetration (> 8 mm penetration) with a table obstacle
    if r1.clearance_m < -0.008:
        return None

    def _valid_chain(chain: list[np.ndarray]) -> bool:
        for i in range(len(chain) - 1):
            se = start_esc if i == 0 else None
            ge = goal_esc if i == len(chain) - 2 else None
            if not checker.check_joint_segment(
                chain[i], chain[i + 1], obstacles, table_z,
                held=held, fingers_open=fingers_open, margin_m=margin_m,
                soft_limits_deg=soft_limits_deg, start_escape_clr=se, goal_escape_clr=ge,
            ).free:
                return False
        return True

    # ---- Tier 0: Direct MoveJ (< 1 ms) ----
    if _valid_chain([q_start, q_goal]):
        return [q_goal.copy()]

    # ---- Tier 1: Deterministic local-Jacobian safe arches & lateral detours (~5-20 ms, 0 RPC!) ----
    T_start = checker.fk_tcp(q_start)
    T_goal = checker.fk_tcp(q_goal)
    max_obs_top = max((o.z_top for o in obstacles), default=table_z + 0.02)
    held_drop = (held.cup_grasp_height_m + 0.02) if (held is not None and held.is_horizontal) else (0.04 if held else 0.02)
    z_clear_base = max(max_obs_top + held_drop + margin_m + 0.04, T_start[2, 3] + 0.08, T_goal[2, 3] + 0.08)

    # Precompute lifted versions of q_start and q_goal at several heights
    lift_heights = [
        max(0.08, z_clear_base - T_start[2, 3]),
        max(0.16, z_clear_base + 0.07 - T_start[2, 3]),
        max(0.24, z_clear_base + 0.14 - T_start[2, 3]),
        max(0.32, z_clear_base + 0.22 - T_start[2, 3]),
    ]
    lift_heights_goal = [
        max(0.08, z_clear_base - T_goal[2, 3]),
        max(0.16, z_clear_base + 0.07 - T_goal[2, 3]),
        max(0.24, z_clear_base + 0.14 - T_goal[2, 3]),
        max(0.32, z_clear_base + 0.22 - T_goal[2, 3]),
    ]

    best_chain: list[np.ndarray] | None = None
    best_len = float("inf")

    def _consider(chain: list[np.ndarray]) -> None:
        nonlocal best_chain, best_len
        L = _path_joint_length(chain)
        if L >= best_len:
            return
        if _valid_chain(chain):
            best_chain = chain
            best_len = L

    # 1A. Midpoint vertical arch (single via waypoint — fastest & smoothest!)
    q_mid = 0.5 * (q_start + q_goal)
    for dz in (0.12, 0.20, 0.28, 0.36):
        q_mh = checker.shift_q_local(q_mid, [0.0, 0.0, dz], keep_orient=False, soft_limits_deg=soft_limits_deg)
        if q_mh is not None:
            _consider([q_start, q_mh, q_goal])

    # 1B. Start-lift, goal-lift, and Lift-Over-Descend (2 waypoints: up -> across -> down)
    qs_high: list[np.ndarray] = []
    qg_high: list[np.ndarray] = []
    for dz_s, dz_g in zip(lift_heights, lift_heights_goal):
        qsh = checker.shift_q_local(q_start, [0.0, 0.0, dz_s], keep_orient=True, soft_limits_deg=soft_limits_deg)
        if qsh is None:
            qsh = checker.shift_q_local(q_start, [0.0, 0.0, dz_s], keep_orient=False, soft_limits_deg=soft_limits_deg)
        qgh = checker.shift_q_local(q_goal, [0.0, 0.0, dz_g], keep_orient=True, soft_limits_deg=soft_limits_deg)
        if qgh is None:
            qgh = checker.shift_q_local(q_goal, [0.0, 0.0, dz_g], keep_orient=False, soft_limits_deg=soft_limits_deg)
        if qsh is not None:
            qs_high.append(qsh)
            _consider([q_start, qsh, q_goal])
        if qgh is not None:
            qg_high.append(qgh)
            _consider([q_start, qgh, q_goal])
        if qsh is not None and qgh is not None:
            _consider([q_start, qsh, qgh, q_goal])

    # 1C. Lateral XY detours around obstacles (at mid Z and lifted Z)
    d_xy = T_goal[:2, 3] - T_start[:2, 3]
    d_norm = float(np.linalg.norm(d_xy))
    perp_xy = np.array([-d_xy[1], d_xy[0]], dtype=float) / d_norm if d_norm > 1e-4 else np.array([1.0, 0.0])
    if best_chain is None:
        for side in (1.0, -1.0):
            for lat in (0.12, 0.20, 0.28):
                for dz in (0.06, 0.16, 0.26):
                    shift = np.array([side * lat * perp_xy[0], side * lat * perp_xy[1], dz], dtype=float)
                    qd = checker.shift_q_local(q_mid, shift, keep_orient=False, soft_limits_deg=soft_limits_deg)
                    if qd is not None:
                        _consider([q_start, qd, q_goal])
                        if qs_high and qg_high:
                            _consider([q_start, qs_high[0], qd, qg_high[0], q_goal])

    # 1D. High shoulder-lift retreat hub (pull elbow high above table center)
    if best_chain is None:
        lo_d = np.array([a + LIMIT_MARGIN_DEG for a, _ in soft_limits_deg])
        hi_d = np.array([b - LIMIT_MARGIN_DEG for _, b in soft_limits_deg])
        j1_mid = float(np.degrees(0.5 * (q_start[0] + q_goal[0])))
        for q_hub_deg in (
            [j1_mid, -85.0, 65.0, -70.0, -90.0, float(np.degrees(q_goal[5]))],
            [j1_mid, -100.0, 80.0, -70.0, -90.0, float(np.degrees(q_goal[5]))],
            [j1_mid, -85.0, 90.0, -70.0, float(np.degrees(q_goal[4])), float(np.degrees(q_goal[5]))],
        ):
            q_hub = np.radians(np.clip(q_hub_deg, lo_d, hi_d))
            _consider([q_start, q_hub, q_goal])
            if qs_high:
                _consider([q_start, qs_high[0], q_hub, q_goal])
            if qg_high:
                _consider([q_start, q_hub, qg_high[0], q_goal])
            if qs_high and qg_high:
                _consider([q_start, qs_high[0], q_hub, qg_high[0], q_goal])

    if best_chain is not None:
        short = _shortcut_joint_path(
            checker, best_chain, obstacles, table_z,
            held=held, fingers_open=fingers_open, margin_m=margin_m,
            soft_limits_deg=soft_limits_deg, start_escape_clr=start_esc, goal_escape_clr=goal_esc,
            max_rounds=15,
        )
        return short[1:]

    # ---- Tier 2: Seeded 6D Joint-Space BiRRT (RRT-Connect) + Shortcutting ----
    rrt_path = _birrt_joint_space(
        checker, q_start, q_goal, obstacles, table_z,
        held=held, fingers_open=fingers_open, margin_m=margin_m,
        soft_limits_deg=soft_limits_deg, start_escape_clr=start_esc, goal_escape_clr=goal_esc,
        rng_seed=rng_seed,
    )
    if rrt_path is not None:
        short = _shortcut_joint_path(
            checker, rrt_path, obstacles, table_z,
            held=held, fingers_open=fingers_open, margin_m=margin_m,
            soft_limits_deg=soft_limits_deg, start_escape_clr=start_esc, goal_escape_clr=goal_esc,
            max_rounds=25,
        )
        # Re-verify final shortcutted path at fine 2.5 deg resolution
        if _valid_chain(short):
            return short[1:]
    return None


def plan_joint_path(
    robot,
    q_start_rad: np.ndarray,
    q_goal_rad: np.ndarray,
    obstacles: Sequence[Obstacle3D],
    table_z: float,
    *,
    held: HeldObject | None = None,
    fingers_open: bool = True,
    margin_m: float = 0.018,
    tight_margin_m: float = 0.004,
    rng_seed: int = 42,
) -> list[np.ndarray]:
    """Plan a whole-body collision-free joint-space MoveJ path ``[q_via..., q_goal_rad]``.

    Tries nominal ``margin_m`` (18 mm) first; if dense clutter leaves no 18 mm corridor, retries
    once with ``tight_margin_m`` (4 mm). Raises ``RuntimeError`` if genuinely blocked.
    """
    checker = get_collision_checker()
    q_start = np.asarray(q_start_rad, dtype=float)
    q_goal = np.asarray(q_goal_rad, dtype=float)
    soft_limits = _read_soft_limits_deg(robot, checker)

    waypoints = _plan_joint_path_single_margin(
        checker, q_start, q_goal, obstacles, table_z,
        held=held, fingers_open=fingers_open, margin_m=margin_m,
        soft_limits_deg=soft_limits, rng_seed=rng_seed,
    )
    if waypoints is not None:
        return waypoints

    if tight_margin_m < margin_m:
        waypoints = _plan_joint_path_single_margin(
            checker, q_start, q_goal, obstacles, table_z,
            held=held, fingers_open=fingers_open, margin_m=tight_margin_m,
            soft_limits_deg=soft_limits, rng_seed=rng_seed + 1,
        )
        if waypoints is not None:
            print(f"  [Planner] Used tight clearance ({tight_margin_m * 1000:.0f} mm) to clear crowded table ({len(waypoints)} MoveJ step(s))")
            return waypoints

    r_direct = checker.check_joint_segment(
        q_start, q_goal, obstacles, table_z,
        held=held, fingers_open=fingers_open, margin_m=tight_margin_m,
        soft_limits_deg=soft_limits,
    )
    raise RuntimeError(f"No collision-free joint path found (direct blocked: {r_direct.reason})")


# ---------------------------------------------------------------------------
# Horizontal-constrained Cartesian path planning (for MoveL cup / lid carry)
# ---------------------------------------------------------------------------
def _astar_2d_xy(
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    obstacles_at_z: Sequence[Obstacle3D],
    inflate_m: float,
    bounds: tuple[tuple[float, float], tuple[float, float]] = ((-0.75, 0.75), (-0.85, 0.45)),
    res: float = 0.03,
) -> list[np.ndarray] | None:
    """Fast 2D A* detour in XY around obstacles blocking a fixed-Z horizontal plane."""
    x0, x1 = bounds[0]
    y0, y1 = bounds[1]
    nx = int(round((x1 - x0) / res)) + 1
    ny = int(round((y1 - y0) / res)) + 1

    def to_ij(xy: np.ndarray) -> tuple[int, int]:
        return (
            int(np.clip(round((float(xy[0]) - x0) / res), 0, nx - 1)),
            int(np.clip(round((float(xy[1]) - y0) / res), 0, ny - 1)),
        )

    def to_xy(ij: tuple[int, int]) -> np.ndarray:
        return np.array([x0 + ij[0] * res, y0 + ij[1] * res], dtype=float)

    s_ij = to_ij(start_xy)
    g_ij = to_ij(goal_xy)

    def cell_free(ij: tuple[int, int]) -> bool:
        if ij == s_ij or ij == g_ij:
            return True
        p = to_xy(ij)
        r_base = float(np.hypot(p[0], p[1]))
        if r_base < 0.16 or r_base > 0.78:
            return False
        pt3 = np.array([[p[0], p[1], 0.0]], dtype=float)
        for o in obstacles_at_z:
            o2 = Obstacle3D(o.label, o.xy, -1.0, 1.0, o.radius, o.yaw, o.hx, o.hy, o.is_box)
            if float(_signed_dist_points_to_obstacle(pt3, o2)[0]) < inflate_m:
                return False
        return True

    open_q: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, s_ij)]
    g_score: dict[tuple[int, int], float] = {s_ij: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    visited = 0
    while open_q and visited < 3000:
        _, g_cur, cur = heapq.heappop(open_q)
        if cur == g_ij:
            pts = [goal_xy.copy()]
            node = cur
            while node in came_from:
                node = came_from[node]
                if node != s_ij:
                    pts.append(to_xy(node))
            pts.append(start_xy.copy())
            pts.reverse()
            # Greedy line-of-sight simplification
            simp = [pts[0]]
            i = 0
            while i < len(pts) - 1:
                chosen = i + 1
                for j in range(len(pts) - 1, i + 1, -1):
                    ts = np.linspace(0.0, 1.0, max(5, int(np.linalg.norm(pts[j] - pts[i]) / 0.02) + 1))
                    seg = (1.0 - ts[:, None]) * pts[i][None, :] + ts[:, None] * pts[j][None, :]
                    seg3 = np.column_stack([seg, np.zeros(len(seg))])
                    ok = True
                    for o in obstacles_at_z:
                        o2 = Obstacle3D(o.label, o.xy, -1.0, 1.0, o.radius, o.yaw, o.hx, o.hy, o.is_box)
                        if float(_signed_dist_points_to_obstacle(seg3, o2).min()) < inflate_m:
                            ok = False
                            break
                    if ok:
                        chosen = j
                        break
                simp.append(pts[chosen])
                i = chosen
            return simp
        if g_cur > g_score.get(cur, float("inf")) + 1e-9:
            continue
        visited += 1
        for di, dj, step_c in nbrs:
            ni, nj = cur[0] + di, cur[1] + dj
            if not (0 <= ni < nx and 0 <= nj < ny):
                continue
            nxt = (ni, nj)
            ng = g_cur + step_c
            if ng >= g_score.get(nxt, float("inf")):
                continue
            if not cell_free(nxt):
                continue
            g_score[nxt] = ng
            came_from[nxt] = cur
            h = math.hypot(g_ij[0] - ni, g_ij[1] - nj)
            heapq.heappush(open_q, (ng + h, ng, nxt))
    return None


def _check_cartesian_chain(
    robot,
    checker: WholeBodyCollisionChecker,
    poses: Sequence[np.ndarray],
    q_start_rad: np.ndarray | None,
    obstacles: Sequence[Obstacle3D],
    table_z: float,
    *,
    held: HeldObject | None,
    fingers_open: bool,
    margin_m: float,
    soft_limits_deg: list[tuple[float, float]],
    step_m: float = 0.035,
) -> tuple[bool, str]:
    """Screen with 0-IK TCP+held geometry first, then verify full-body IK + soft limits along every MoveL leg."""
    # Phase 1: ultra-fast 0-IK TCP + gripper + held-object geometric screen along all legs
    for i in range(len(poses) - 1):
        T0, T1 = poses[i], poses[i + 1]
        dist = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
        n = max(4, int(math.ceil(dist / 0.02)) + 1)
        for s in np.linspace(0.0, 1.0, n):
            T = T0.copy()
            T[:3, 3] = (1.0 - s) * T0[:3, 3] + s * T1[:3, 3]
            res = checker.check_tcp_and_held_pose(T, obstacles, table_z, held=held, fingers_open=fingers_open, margin_m=margin_m)
            if not res.free:
                return False, f"leg {i} s={s:.2f}: {res.reason}"

    if robot is None or not hasattr(robot, "inverse_kinematics") or q_start_rad is None:
        return True, ""

    # Phase 2: full-body IK + soft limits + whole-body link collision check along all MoveL legs
    q_seed = np.asarray(q_start_rad, dtype=float)
    r0 = checker.check_config(q_seed, obstacles, table_z, held=held, fingers_open=fingers_open, margin_m=margin_m)
    start_esc = r0.clearance_m if not r0.free else None

    for i in range(len(poses) - 1):
        T0, T1 = poses[i], poses[i + 1]
        dist = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
        n = max(3, int(math.ceil(dist / step_m)) + 1)
        for k in range(1, n):
            s = k / (n - 1)
            T = T0.copy()
            T[:3, 3] = (1.0 - s) * T0[:3, 3] + s * T1[:3, 3]
            q_next = robot.inverse_kinematics(T, q_seed)
            if q_next is None:
                return False, f"leg {i} s={s:.2f}: no IK solution"
            q_next = np.asarray(q_next, dtype=float)
            if not checker.in_soft_limits(q_next, soft_limits_deg):
                return False, f"leg {i} s={s:.2f}: joint soft limit"
            # Guard against sudden IK branch flips along MoveL (> 35 deg jump per 3.5 cm step)
            if float(np.degrees(np.abs(q_next - q_seed)).max()) > 40.0:
                return False, f"leg {i} s={s:.2f}: IK branch jump"
            se = start_esc if (i == 0 and k == 1) else None
            res = checker.check_joint_segment(
                q_seed, q_next, obstacles, table_z,
                held=held, fingers_open=fingers_open, margin_m=margin_m,
                step_deg=4.0, soft_limits_deg=soft_limits_deg, start_escape_clr=se,
            )
            if not res.free:
                return False, f"leg {i} s={s:.2f}: {res.reason}"
            q_seed = q_next
    return True, ""


def plan_cartesian_path(
    robot,
    T_start: np.ndarray,
    T_goal: np.ndarray,
    q_start_rad: np.ndarray | None,
    obstacles: Sequence[Obstacle3D],
    table_z: float,
    *,
    held: HeldObject | None = None,
    fingers_open: bool = False,
    margin_m: float = 0.018,
    tight_margin_m: float = 0.004,
) -> list[np.ndarray]:
    """Plan a constant-orientation MoveL waypoint list ``[T_via..., T_goal]`` avoiding all obstacles.

    Keeps wrist orientation strictly identical to ``T_goal`` (so a carried coffee cup never tilts).
    """
    checker = get_collision_checker()
    T0 = np.asarray(T_start, dtype=float).copy()
    T1 = np.asarray(T_goal, dtype=float).copy()
    soft_limits = _read_soft_limits_deg(robot, checker)

    def _pose_at(xyz: Sequence[float]) -> np.ndarray:
        T = T1.copy()
        T[:3, 3] = np.asarray(xyz, dtype=float)
        return T

    def _solve(m_clr: float) -> list[np.ndarray] | None:
        # Tier 0: direct MoveL
        ok, _ = _check_cartesian_chain(
            robot, checker, [T0, T1], q_start_rad, obstacles, table_z,
            held=held, fingers_open=fingers_open, margin_m=m_clr, soft_limits_deg=soft_limits,
        )
        if ok:
            return [T1]

        p0, p1 = T0[:3, 3], T1[:3, 3]
        z_base = max(float(p0[2]), float(p1[2]))

        # Tier 1A: elevated horizontal arch (lift straight up -> translate -> lower straight down)
        for dz in (0.06, 0.11, 0.16, 0.22, 0.28):
            zt = z_base + dz
            chain = [T0, _pose_at([p0[0], p0[1], zt]), _pose_at([p1[0], p1[1], zt]), T1]
            ok, _ = _check_cartesian_chain(
                robot, checker, chain, q_start_rad, obstacles, table_z,
                held=held, fingers_open=fingers_open, margin_m=m_clr, soft_limits_deg=soft_limits,
            )
            if ok:
                return chain[1:]

        # Tier 1B: lateral XY detour around blocking obstacle (1-via triangle or 2-via box)
        d_xy = p1[:2] - p0[:2]
        dn = float(np.linalg.norm(d_xy))
        perp = np.array([-d_xy[1], d_xy[0]], dtype=float) / dn if dn > 1e-4 else np.array([1.0, 0.0])
        mid_xy = 0.5 * (p0[:2] + p1[:2])
        for dz in (0.0, 0.07, 0.14):
            zt = z_base + dz
            for lat in (0.10, 0.16, 0.22, 0.28):
                for side in (1.0, -1.0):
                    v_xy = mid_xy + side * lat * perp
                    chain1 = [T0, _pose_at([v_xy[0], v_xy[1], zt]), T1]
                    ok, _ = _check_cartesian_chain(
                        robot, checker, chain1, q_start_rad, obstacles, table_z,
                        held=held, fingers_open=fingers_open, margin_m=m_clr, soft_limits_deg=soft_limits,
                    )
                    if ok:
                        return chain1[1:]
                    v0 = p0[:2] + side * lat * perp
                    v1 = p1[:2] + side * lat * perp
                    chain2 = [T0, _pose_at([v0[0], v0[1], zt]), _pose_at([v1[0], v1[1], zt]), T1]
                    ok, _ = _check_cartesian_chain(
                        robot, checker, chain2, q_start_rad, obstacles, table_z,
                        held=held, fingers_open=fingers_open, margin_m=m_clr, soft_limits_deg=soft_limits,
                    )
                    if ok:
                        return chain2[1:]

        # Tier 2: 2D A* detour around obstacles in XY at safe Z planes
        inflate = (0.5 * CUP_DIAMETER_TOP_M if (held and held.is_horizontal) else 0.055) + m_clr + 0.015
        for dz in (0.0, 0.08, 0.16):
            zt = z_base + dz
            z_low_reach = zt - (held.cup_grasp_height_m if (held and held.is_horizontal) else 0.03)
            blocking = [o for o in obstacles if o.z_top + m_clr > z_low_reach]
            if z_low_reach < BACK_PROFILE_Z_TOP_M + m_clr:
                blocking.append(BACK_PROFILE_EXCLUSION)
            xy_pts = _astar_2d_xy(p0[:2], p1[:2], blocking, inflate_m=inflate)
            if not xy_pts or len(xy_pts) < 2:
                continue
            chain = [T0]
            if dz > 1e-3:
                chain.append(_pose_at([p0[0], p0[1], zt]))
            for xy in xy_pts[1:-1]:
                chain.append(_pose_at([xy[0], xy[1], zt]))
            if dz > 1e-3:
                chain.append(_pose_at([p1[0], p1[1], zt]))
            chain.append(T1)
            ok, _ = _check_cartesian_chain(
                robot, checker, chain, q_start_rad, obstacles, table_z,
                held=held, fingers_open=fingers_open, margin_m=m_clr, soft_limits_deg=soft_limits,
            )
            if ok:
                return chain[1:]
        return None

    res = _solve(margin_m)
    if res is not None:
        return res
    if tight_margin_m < margin_m:
        res = _solve(tight_margin_m)
        if res is not None:
            print(f"  [Planner] Used tight Cartesian clearance ({tight_margin_m * 1000:.0f} mm) ({len(res)} MoveL step(s))")
            return res

    _, why = _check_cartesian_chain(
        robot, checker, [T0, T1], q_start_rad, obstacles, table_z,
        held=held, fingers_open=fingers_open, margin_m=tight_margin_m, soft_limits_deg=soft_limits,
    )
    raise RuntimeError(f"No collision-free horizontal Cartesian path found ({why})")


# ---------------------------------------------------------------------------
# Whole-body collision checks for local grasp & place sequences
# ---------------------------------------------------------------------------
def check_grasp_plan_collisions(
    robot,
    plan: ScrapeGraspPlan | CupGraspPlan | LidOnCupPlan,
    q_first_rad: np.ndarray,
    obstacles: Sequence[Obstacle3D],
    *,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    margin_m: float = 0.012,
) -> list[str]:
    """Check ALL robot links + gripper along a grasp plan's local waypoints against obstacles, self, and back_profile."""
    if q_first_rad is None:
        return []
    checker = get_collision_checker()
    held = held_object_from_plan(plan, cfg)
    issues: list[str] = []

    # Exclude target object itself (and doily directly under paper_plate) from local grasp checks
    canon = canonical_label(plan.label)
    c_xy = np.asarray(plan.center_xy, dtype=float).reshape(2)
    sib_obs = [
        o for o in obstacles
        if o.label != canon
        and not (canon == "paper_plate" and o.label == "onderleggertje" and is_plate_on_onderlegger_xy(c_xy, o.xy))
    ]

    if isinstance(plan, CupGraspPlan):
        steps = [
            ("cup_pregrasp", plan.T_pregrasp, True, None),
            ("cup_grasp", plan.T_grasp, True, None),
            ("cup_lift", plan.T_lift, False, held),
        ]
    elif isinstance(plan, LidOnCupPlan):
        steps = [
            ("lid_hover", plan.T_hover, True, None),
            ("lid_touch", plan.T_touch, True, None),
            ("lid_lift", plan.T_lift, False, held),
        ]
    else:
        steps = [
            ("hover", plan.T_hover, True, None),
            ("touch", plan.T_touch, True, None),
            ("close_mid", plan.comp.pose_at(0.5 * plan.comp.duration), True, None),
            ("close_end", plan.comp.pose_at(plan.comp.duration), False, held),
            ("lift", plan.T_lift, False, held),
        ]

    q_seed = np.asarray(q_first_rad, dtype=float)
    for idx, (name, T, f_open, h_obj) in enumerate(steps):
        q = q_seed if idx == 0 else robot.inverse_kinematics(T, q_seed)
        if q is None:
            continue
        q = np.asarray(q, dtype=float)
        # During local grasp/touch, don't reject the deliberate table touch; only check sibling obstacles + self
        res = checker.check_config(
            q, sib_obs, plan.table_z,
            held=h_obj, fingers_open=f_open, margin_m=margin_m,
            check_table=False, check_self=True,
        )
        if not res.free:
            issues.append(f"{name}: collision {res.reason}")
            break
        q_seed = q
    return issues


def check_place_plan_collisions(
    robot,
    place_plan: PlacePlan | CupPlacePlan,
    q_above_rad: np.ndarray,
    obstacles: Sequence[Obstacle3D],
    *,
    held: HeldObject | None = None,
    margin_m: float = 0.012,
) -> list[str]:
    """Check ALL robot links + gripper + held object at place above/release/retreat against obstacles, self, and back_profile."""
    if q_above_rad is None:
        return []
    checker = get_collision_checker()
    canon = canonical_label(place_plan.label)
    t_xy = np.asarray(place_plan.target_center_xy, dtype=float).reshape(2)
    sib_obs = [
        o for o in obstacles
        if o.label != canon
        and not (canon == "paper_plate" and o.label == "onderleggertje" and is_plate_on_onderlegger_xy(t_xy, o.xy))
    ]

    steps = [
        ("place_above", place_plan.T_above, False, held),
        ("place_release", place_plan.T_release, False, held),
        ("place_retreat", place_plan.T_retreat, True, None),
    ]
    issues: list[str] = []
    q_seed = np.asarray(q_above_rad, dtype=float)
    for idx, (name, T, f_open, h_obj) in enumerate(steps):
        q = q_seed if idx == 0 else robot.inverse_kinematics(T, q_seed)
        if q is None:
            continue
        q = np.asarray(q, dtype=float)
        res = checker.check_config(
            q, sib_obs, place_plan.table_z,
            held=h_obj, fingers_open=f_open, margin_m=margin_m,
            check_table=False, check_self=True,
        )
        if not res.free:
            issues.append(f"{name}: collision {res.reason}")
            break
        q_seed = q
    return issues
