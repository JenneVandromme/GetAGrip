"""Per-object hard-coded grasp & place strategies for the Fairino FR3 + Halberd two-finger gripper.

Flat objects (``bord``/``paper_plate``, ``onderlegger``/``onderleggertje``, ``serviette``/``paper_napkin``)
use a perpendicular-to-surface scrape grasp integrated with ``tasks/finger_compensation.py``:
  Pick:
    1. Move hand perpendicular to the table, hovering 5 cm above ``table_z``, with:
         - right finger placed ``right_finger_inset_m`` (4 cm) inside the object border,
         - left finger pointing outward from the center (open span from ``ParallelogramFinger`` ~8 cm).
       Round objects approach from the border point closest to the arm; serviette aligns along its
       short (width) axis on whichever side is closer to the arm.
    2. Open both fingers completely (0 %).
    3. Descend vertically (MoveL) until both fingertips touch ``table_z``.
    4. Close both fingers mirrored (0 -> 100 %) while streaming ``FingerCompensation`` poses via
       ``ServoCart`` so the right fingertip stays fixed on the table and the left scrapes inward.
    5. Lift straight up (MoveL) from the post-close TCP pose, keeping the hand perpendicular.

  Place / Drop (flat objects):
    1. Compute closed TCP XY = ``target_center_xy - (half_extent - inset) * target_closing_dir``
       (rotating the wrist for ``serviette`` so its long axis matches ``target_yaw``).
    2. Anti-fold lay-down: MoveJ to ``T_above`` at object-diameter height above the table, shifted
       along ``+target_closing_dir`` (toward the right finger / hanging direction), then MoveL
       diagonally down while sweeping toward the left finger (``-target_closing_dir``) so the TCP
       arrives at ``place_tcp_xy`` right as it reaches ``closed_table_z + 5 mm``, open fingers, MoveL up.

Cup (``cup``/``coffee_cup``) uses a horizontal-wrist side grasp:
  Pick:
    1. Move next to the cup with the wrist strictly HORIZONTAL (TCP +z pointing toward the cup,
       closing axis horizontal so fingers are side-by-side), ``cup_grasp_height_m`` (8 cm) above ``table_z``.
    2. Open both fingers completely (0 %).
    3. Move linearly forward (MoveL) so the fingertips are 5 cm past the cup center (the region
       5 cm behind the fingertips embraces the cup).
    4. Squeeze both fingers until their spacing equals ``CUP_DIAMETER_BOTTOM_M`` (4.7 cm).
    5. Lift straight up (MoveL), keeping the wrist horizontal at all times.
  Place / Drop (cup):
    1. Translate linearly (MoveL) while lifted, keeping the wrist HORIZONTAL at all times, to
       above ``target_center_xy + 5 cm * approach_dir``.
    2. Lower vertically (MoveL) to ``cup_grasp_height_m`` above ``table_z`` (+ release clearance), open fingers,
       and retreat horizontally backwards away from the cup (MoveL).

Lid (``lid``) is put on the cup (``plan_lid_on_cup`` / ``execute_lid_on_cup``):
    1. Hover over the lid centre, open both fingers fully.
    2. Down until the open fingertips are 6 mm above the table (lid between the fingers, no scrape).
    3. Close both to 52 % at 20 %/s while the arm only rises (fingertips stay at the same height).
    4. Lift, carry the lid centre over the cup centre, down until the tips are 1 cm above the rim (cup 9.4 cm).
    5. Release both at max speed, up 5 cm, close fully, tap: quickly down 5 cm and back up.
  The lid position comes from ``--xy`` for now: camera detection is a placeholder (``locate_lid``).
  The cup comes from ``--cup-xy`` or the camera (``coffee_cup``).

Step helpers: ``move_to_hover``, ``open_fingers``, ``descend_to_table``, ``compensated_close``,
``approach_cup``, ``grab_cup``, ``lift``, ``release_left_then_right``, ``release_lid``, ``release_both_fast``.

Run from the repo root:
    uv run python -m tasks.hard_code_per_object --object bord --xy 0.09 -0.49 --table-z -0.0702 --dry-run
    uv run python -m tasks.hard_code_per_object --object cup --xy 0.22 -0.36 --table-z -0.0702 --dry-run
    uv run python -m tasks.hard_code_per_object --camera zed --object bord --hover-mm 20
    uv run python -m tasks.hard_code_per_object --object lid --xy 0.15 -0.45 --cup-xy 0.25 -0.40 --table-z -0.0702 --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from tasks.finger_compensation import FingerCompensation, ParallelogramFinger

# ---------------------------------------------------------------------------
# Measured object dimensions (cm -> m)
# ---------------------------------------------------------------------------
CM = 0.01

ONDERLEGGER_DIAMETER_M = 18.8 * CM
BORD_DIAMETER_M = 18.1 * CM
CUP_DIAMETER_BOTTOM_M = 4.7 * CM
CUP_DIAMETER_TOP_M = 7.0 * CM
LID_DIAMETER_M = 7.5 * CM
SERVIETTE_LENGTH_M = 19.7 * CM
SERVIETTE_WIDTH_M = 10.3 * CM

LID_CLOSE_PCT = 52.0                # lid: both fingers close to this % (not fully closed)
LID2_CLOSE_SPEED = 20.0             # lid v2: closing speed [%/s] (slow grab)
LID2_UP_M = 5.0 * CM                # lid v2: arm up this far after the release
LID2_TAP_M = 5.0 * CM               # lid v2: tap stroke (down, then back up)
LID_GRASP_TIP_HEIGHT_M = 0.6 * CM   # lid: fully open fingertips this far above the table at the grasp
CUP_HEIGHT_M = 9.4 * CM             # cup the lid goes on (measured)
LID_RELEASE_ABOVE_RIM_M = 1.0 * CM  # lid: fingertips this far above the cup rim when releasing
LID2_TAP_SPEED = 0.10               # lid v2: tap MoveL speed [m/s] (5x the default 0.02)

# Fairino workspace default (covers touch2 at x=+0.093, y=-0.487 and real Fairino readings)
DEFAULT_FAIRINO_WORKSPACE: tuple[tuple[float, float], tuple[float, float]] = ((-0.8, 0.8), (-1.0, 0.8))

# Accept both Dutch shorthand names and vision.api.LABELS
LABEL_ALIASES: dict[str, str] = {
    "bord": "paper_plate",
    "paper_plate": "paper_plate",
    "onderlegger": "onderleggertje",
    "onderleggertje": "onderleggertje",
    "serviette": "paper_napkin",
    "paper_napkin": "paper_napkin",
    "cup": "coffee_cup",
    "coffee_cup": "coffee_cup",
    "lid": "lid",
}

ROUND_SCRAPE_DIAMETERS_M: dict[str, float] = {
    "paper_plate": BORD_DIAMETER_M,
    "onderleggertje": ONDERLEGGER_DIAMETER_M,
}

# Only soft/compressible flat objects get downward scrape preload; rigid/thin round items (plate,
# onderlegger) sit on top of table_z under the fixed non-claw finger and oppose the servo if pushed down.
SCRAPE_PRELOAD_SCALE: dict[str, float] = {
    "paper_napkin": 1.0,
    "onderleggertje": 0.0,
    "paper_plate": 0.0,
}

# Center-to-center XY tolerance [m] for recognizing paper_plate resting on top of onderleggertje.
# Slightly under ONDERLEGGER_DIAMETER_M / 2 (9.4 cm) so off-center stacking + placement drift still match.
PLATE_ON_ONDERLEGGER_TOL_M = 0.09


def is_plate_on_onderlegger_xy(plate_xy, onderlegger_xy, tol_m: float = PLATE_ON_ONDERLEGGER_TOL_M) -> bool:
    """True when ``plate_xy`` sits on top of ``onderlegger_xy`` within ``tol_m`` center distance."""
    p = np.asarray(plate_xy, dtype=float).reshape(2)
    d = np.asarray(onderlegger_xy, dtype=float).reshape(2)
    return float(np.linalg.norm(p - d)) <= float(tol_m)

SUPPORTED_SCRAPE_LABELS: tuple[str, ...] = ("paper_plate", "onderleggertje", "paper_napkin")
SUPPORTED_LABELS: tuple[str, ...] = ("paper_plate", "onderleggertje", "paper_napkin", "coffee_cup")

# Tool-frame unit vector pointing from LEFT finger -> RIGHT finger (matches scripts/fairino_finger_close.py)
CLOSING_AXES: dict[str, tuple[float, float, float]] = {
    "y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
}

# Rotation from desired left->right world angle to TCP +y axis (given TCP +z = [0, 0, -1])
_CLOSING_AXIS_TO_Y_OFFSET: dict[str, float] = {
    "y": 0.0,
    "-y": np.pi,
    "x": -np.pi / 2,
    "-x": np.pi / 2,
}

# Cache (path_str, mtime_ns) -> (cam_x, cam_y) | None so ScrapeGraspConfig() stays fast and tracks recalibrations.
_CAMERA_XY_CACHE: dict[tuple[str, int], tuple[float, float] | None] = {}


def default_camera_xy(calib_path: str | Path | None = None) -> tuple[float, float] | None:
    """Horizontal camera position ``(x, y)`` [m] in robot base frame from ``table.json`` (or None if unavailable)."""
    from vision.calibration import DEFAULT_CALIB, TableCalibration

    path = Path(calib_path) if calib_path is not None else DEFAULT_CALIB
    if not path.exists():
        return None
    try:
        key = (str(path.resolve()), path.stat().st_mtime_ns)
    except OSError:
        return None
    if key in _CAMERA_XY_CACHE:
        return _CAMERA_XY_CACHE[key]
    cam_xy: tuple[float, float] | None = None
    try:
        cal = TableCalibration.load(path)
        if cal.T_base_cam is not None:
            T = np.asarray(cal.T_base_cam, dtype=float)
            if T.shape == (4, 4) and np.all(np.isfinite(T[:2, 3])):
                cam_xy = (float(T[0, 3]), float(T[1, 3]))
        if cam_xy is None and cal.camera_xy is not None:
            v = np.asarray(cal.camera_xy, dtype=float).reshape(2)
            if np.all(np.isfinite(v)):
                cam_xy = (float(v[0]), float(v[1]))
    except Exception:
        cam_xy = None
    _CAMERA_XY_CACHE[key] = cam_xy
    return cam_xy


def camera_ray_dir(center_xy, camera_xy) -> np.ndarray | None:
    """Horizontal unit vector from camera -> object center (the camera depth axis on the table)."""
    if camera_xy is None:
        return None
    v = np.asarray(center_xy, dtype=float).reshape(2) - np.asarray(camera_xy, dtype=float).reshape(2)
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return None
    return v / norm


def default_open_span_m(finger: ParallelogramFinger | None = None) -> float:
    """Full opening distance between left and right fingertips at 0 % [m] (~0.080 m)."""
    f = finger or ParallelogramFinger()
    return 2.0 * float(f.tip(0.0)[0])


def finger_pct_for_width(width_m: float, finger: ParallelogramFinger | None = None) -> float:
    """Both-finger percentage (0 = open, 100 = closed) that gives fingertip spacing ``width_m`` [m].

    Inverts ``opening(pct) = 2 * L * (cos(phi_closed) - cos(phi(pct)))`` from ``ParallelogramFinger``.
    """
    f = finger or ParallelogramFinger()
    if width_m < 0.0:
        raise ValueError(f"width_m must be >= 0, got {width_m}")
    cos_phi_closed = float(np.cos(np.radians(f.phi_closed_deg)))
    cos_phi = float(np.clip(cos_phi_closed - float(width_m) / (2.0 * f.link_length), -1.0, 1.0))
    phi_deg = float(np.degrees(np.arccos(cos_phi)))
    pct = 100.0 * (f.phi_open_deg - phi_deg) / (f.phi_open_deg - f.phi_closed_deg)
    return float(np.clip(pct, 0.0, 100.0))


def closed_z_offset_m(finger: ParallelogramFinger | None = None, start_pct: float = 0.0, end_pct: float = 100.0) -> float:
    """How much higher the TCP must be at ``end_pct`` (closed) than ``start_pct`` (open) for the same tip height.

    Positive (~+0.0158 m): closed fingertips reach further down than open ones, so the closed TCP
    sits ~15.8 mm higher than ``table_z`` when the fingertips touch the table.
    """
    f = finger or ParallelogramFinger()
    _, down_start = f.tip(start_pct)
    _, down_end = f.tip(end_pct)
    return float(down_end - down_start)


def canonical_label(label: str) -> str:
    """Normalize Dutch or English object labels to canonical vision.api labels."""
    key = label.strip().lower()
    if key not in LABEL_ALIASES:
        raise ValueError(f"Unknown object label {label!r}. Expected one of {sorted(LABEL_ALIASES)}.")
    return LABEL_ALIASES[key]


def object_half_extent_m(label: str) -> float:
    """Distance from object center to the grasped border [m] (radius for round, length/2 for serviette)."""
    canon = canonical_label(label)
    if canon in ROUND_SCRAPE_DIAMETERS_M:
        return 0.5 * ROUND_SCRAPE_DIAMETERS_M[canon]
    if canon == "paper_napkin":
        return 0.5 * SERVIETTE_LENGTH_M
    if canon == "lid":
        raise NotImplementedError("Grasp/place for 'lid' is not implemented yet.")
    if canon == "coffee_cup":
        return 0.5 * CUP_DIAMETER_BOTTOM_M
    raise ValueError(f"Unsupported object label: {canon!r}")


@dataclass(frozen=True)
class ScrapeGraspConfig:
    """Geometry, timing, and motion parameters for flat scrape grasps and horizontal cup grasps.

    Defaults for ``closing_axis``, ``finger_speed``, ``finger_delay``, ``arm_lag``, ``period``,
    and ``linear_speed`` match the hardware-verified values in ``scripts/fairino_finger_close.py``.
    """

    # Flat scrape grasp (bord, onderlegger, serviette)
    right_finger_inset_m: float = 4.0 * CM  # right finger placed this far INSIDE the object border
    open_finger_span_m: float = field(default_factory=default_open_span_m)  # ~8.0 cm from firmware calib
    hover_height_m: float = 5.0 * CM        # hover height above touch_z before descending
    lift_height_m: float = 10.0 * CM        # vertical lift distance after closing / on retreat after release
    place_sweep_ratio: float = 0.5          # flat place: T_above shifted ratio * extent toward right finger (+closing_dir)
    release_clearance_m: float = 0.5 * CM   # 5 mm above table on release (clears 2.7 mm mid-open finger dip)
    surface_z_offset_m: float = 0.0         # extra z offset above table_z (e.g. 0.020 for 20 mm hover test)
    scrape_preload_m: float = 0.0025        # downward scrape preload [m] for compressible flat objects (paper_napkin) when surface_z_offset_m <= 0
    tcp_to_fingertip_z_m: float = 0.0       # vertical distance from TCP to fingertips (0 if TCP is at tips)

    # Horizontal side grasp (coffee_cup)
    cup_grasp_height_m: float = 8.0 * CM         # wrist/fingertip height above table_z when grasping cup (8 cm, changed from 7 at the robot 2026-12-04)
    # Horizontal (cup) wrist rolled about the approach axis so the gripper's connector is on TOP (2026-12-04).
    # J6-ONLY roll (other joints stay as in the unrolled solution). J6 soft limit +-175 deg and limit_problems keeps a
    # 2 deg margin, so 172 (8 deg short of upright, ~11 mm tip height difference); 174+ is refused.
    cup_roll_deg: float = 172.0
    cup_overshoot_m: float = 8.0 * CM            # TCP 8 cm past cup center (was 5: real arm stopped short, 2026-12-04)
    cup_approach_standoff_m: float = 10.0 * CM   # pre-grasp / post-release distance before cup center
    cup_squeeze_width_m: float = CUP_DIAMETER_BOTTOM_M  # squeeze until finger gap == bottom diameter (4.7 cm)
    # Camera XY in robot base frame (from vision/calib/table.json) for depth-noise-robust grasp alignment:
    #   - coffee_cup: approach from behind the cup (-ray, toward camera; fallback +ray along same depth axis)
    #   - round flat objects (bord/onderlegger): grab a side perpendicular to the camera ray (fingers ⊥ ray)
    #   - serviette (paper_napkin): unchanged (grab along its short axis)
    camera_xy: tuple[float, float] | None = field(default_factory=default_camera_xy)

    # Verified 2026-12-03 15:17 on the real arm (see scripts/fairino_finger_close.py --closing-axis)
    closing_axis: str = "-x"
    finger_start_pct: float = 0.0           # 0 % = fully open
    finger_end_pct: float = 100.0           # 100 % = fully closed
    finger_speed: float = 150.0             # %/s (0.67 s full close)
    finger_delay: float = 0.068             # s between BLE command and finger motion (measured 68 ms at robot 2026-12-04)
    arm_lag: float = 0.116                  # s arm lags behind ServoCart stream (measured 116 ms at robot 2026-12-04)
    period: float = 0.008                   # s ServoCart streaming period (0.001..0.016)
    finger: ParallelogramFinger = field(default_factory=ParallelogramFinger)
    joint_speed: float = 0.3                # rad/s for move_to_joint_configuration (MoveJ)
    linear_speed: float = 0.02              # m/s for linear moves (MoveL)
    cup_linear_speed: float = 1.2           # m/s cup approach + lift after grabbing: 60 % of the FR3 max 2 m/s (2026-12-04)
    move_timeout_s: float = 120.0           # covers long MoveL cup transits even at slow real-robot speed (30%, 2 cm/s)            # seconds per arm motion


@dataclass(frozen=True)
class ScrapeGraspPlan:
    """Planned fingertip positions, 4x4 TCP poses, and FingerCompensation trajectory (base frame, m)."""

    label: str
    center_xy: np.ndarray        # (2,) object center in robot base frame [m]
    table_z: float               # table surface height [m]
    outward_dir: np.ndarray      # (2,) unit vector from center toward border (right -> left finger)
    closing_dir: np.ndarray      # (2,) unit vector from left -> right finger (= -outward_dir, toward center)
    center_offset_m: float       # distance from closed pinch point to object center along +closing_dir [m]
    right_finger_xy: np.ndarray  # (2,) target right fingertip XY [m]
    left_finger_xy: np.ndarray   # (2,) target left fingertip XY [m]
    T_hover: np.ndarray          # (4, 4) TCP pose hovering above touch_z
    T_touch: np.ndarray          # (4, 4) TCP pose with fingertips at touch_z
    T_lift: np.ndarray           # (4, 4) TCP pose lifted vertically from post-close pose
    comp: FingerCompensation     # mirrored-close arm compensation trajectory starting at T_touch


@dataclass(frozen=True)
class PlacePlan:
    """Planned poses to bring a held flat object to a target center (+ optional yaw) and release it."""

    label: str
    target_center_xy: np.ndarray  # (2,) desired object center on the table [m]
    table_z: float                # base table surface z [m]
    closing_dir: np.ndarray       # (2,) world direction left -> right finger (object sticks out this way)
    center_offset_m: float        # distance from closed pinch point to object center along +closing_dir [m]
    place_tcp_xy: np.ndarray      # (2,) closed TCP XY that puts the object center at target_center_xy [m]
    T_above: np.ndarray           # (4, 4) start pose at diameter height, shifted +sweep_offset_m toward right finger
    T_release: np.ndarray         # (4, 4) TCP pose just above surface where fingers open to release
    T_retreat: np.ndarray         # (4, 4) TCP pose straight up after opening
    sweep_offset_m: float = 0.0   # horizontal lead along +closing_dir from place_tcp_xy to T_above [m]


@dataclass(frozen=True)
class CupGraspPlan:
    """Planned horizontal-wrist side grasp for ``coffee_cup`` (wrist stays horizontal throughout)."""

    label: str
    center_xy: np.ndarray         # (2,) cup center in robot base frame [m]
    table_z: float                # table surface height [m]
    approach_dir: np.ndarray      # (2,) horizontal unit vector pointing into the cup
    squeeze_pct: float            # finger % giving CUP_DIAMETER_BOTTOM_M spacing
    T_pregrasp: np.ndarray        # (4, 4) next to the cup, wrist horizontal, cup_grasp_height_m above table
    T_grasp: np.ndarray           # (4, 4) TCP cup_overshoot_m past cup center, wrist horizontal
    T_lift: np.ndarray            # (4, 4) lifted straight up, wrist still horizontal
    roll_deg: float = 0.0         # cfg.cup_roll_deg used for the poses (J6-only roll, connector up)


@dataclass(frozen=True)
class CupPlacePlan:
    """Planned horizontal-wrist transport & drop for ``coffee_cup`` (wrist stays horizontal at all times)."""

    label: str
    target_center_xy: np.ndarray  # (2,) desired cup center on the table [m]
    table_z: float                # table surface height [m]
    approach_dir: np.ndarray      # (2,) horizontal unit vector (matches grasp wrist direction)
    T_above: np.ndarray           # (4, 4) lifted pose above drop point, wrist horizontal
    T_release: np.ndarray         # (4, 4) lowered to 10 cm (+ clearance) above table, wrist horizontal
    T_retreat: np.ndarray         # (4, 4) backed away horizontally from the cup after opening
    roll_deg: float = 0.0         # cfg.cup_roll_deg used for the poses (J6-only roll, connector up)


@dataclass
class VerticalCompensation:
    """Both fingers close mirrored while the TCP only rises, so both fingertips stay at the same height.

    Same interface as ``FingerCompensation`` (``T_start``, ``end``, ``duration``, ``pct_at``, ``pose_at``),
    so ``compensated_close`` can stream it. No sideways motion: the fingers close straight inward.
    """

    T_start: np.ndarray
    start: float = 0.0
    end: float = LID_CLOSE_PCT
    speed: float = LID2_CLOSE_SPEED
    finger: ParallelogramFinger = field(default_factory=ParallelogramFinger)

    def __post_init__(self) -> None:
        self.T_start = np.asarray(self.T_start, float)
        self._down_dir = self.T_start[:3, 2]  # TCP +z = flange -> fingertips (straight down for top-down poses)
        self._down0 = float(self.finger.tip(self.start)[1])

    @property
    def duration(self) -> float:
        return abs(self.end - self.start) / self.speed

    @property
    def sideways_dir(self) -> np.ndarray:
        return np.zeros(3)

    def pct_at(self, t) -> np.ndarray:
        from tasks.finger_compensation import finger_pct

        return finger_pct(self.start, self.end, self.speed, t)

    def offset_at(self, t) -> np.ndarray:
        """TCP translation from T_start that cancels the fingertips' downward motion; shape (..., 3)."""
        drop = np.asarray(self.finger.tip(self.pct_at(t))[1], float) - self._down0
        return -np.multiply.outer(drop, self._down_dir)

    def pose_at(self, t: float) -> np.ndarray:
        T = self.T_start.copy()
        T[:3, 3] += self.offset_at(float(t))
        return T


@dataclass(frozen=True)
class LidOnCupPlan:
    """Lid: grab it centred (no scrape), carry it over the cup, release, up, close, tap (base frame, m)."""

    label: str
    center_xy: np.ndarray        # (2,) lid centre [m]
    cup_xy: np.ndarray           # (2,) cup centre [m]
    table_z: float               # table surface height [m]
    closing_dir: np.ndarray      # (2,) left -> right finger
    T_hover: np.ndarray          # (4, 4) above the lid, fingers open
    T_touch: np.ndarray          # (4, 4) open fingertips LID_GRASP_TIP_HEIGHT_M above the table, centred on the lid
    T_lift: np.ndarray           # (4, 4) straight up from the post-close pose to transport height
    T_above_cup: np.ndarray      # (4, 4) transport height, lid centre over the cup centre
    T_release: np.ndarray        # (4, 4) fingertips LID_RELEASE_ABOVE_RIM_M above the cup rim
    comp: VerticalCompensation   # close to LID_CLOSE_PCT, arm only rises


# ---------------------------------------------------------------------------
# TCP pose builders (vertical top-down & horizontal side-grasp)
# ---------------------------------------------------------------------------
def tcp_pose_from_closing_dir(
    tcp_xy: np.ndarray,
    closing_dir: np.ndarray,
    tcp_z: float,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> np.ndarray:
    """Build a 4x4 top-down TCP pose (hand perpendicular to table) from TCP XY, Z, and ``closing_dir``.

    ``closing_dir`` is the desired world XY direction pointing from LEFT finger -> RIGHT finger,
    aligned with ``cfg.closing_axis`` in the tool frame.
    """
    if cfg.closing_axis not in _CLOSING_AXIS_TO_Y_OFFSET:
        raise ValueError(f"closing_axis must be one of {tuple(_CLOSING_AXIS_TO_Y_OFFSET)}, got {cfg.closing_axis!r}")

    c_xy = np.asarray(tcp_xy, dtype=float).reshape(2)
    d = np.asarray(closing_dir, dtype=float).reshape(2)
    norm = float(np.linalg.norm(d))
    if norm < 1e-6:
        raise ValueError("closing_dir must be a non-zero 2D vector")
    d = d / norm

    yaw_y = float(np.arctan2(d[1], d[0])) + _CLOSING_AXIS_TO_Y_OFFSET[cfg.closing_axis]
    y_axis = np.array([np.cos(yaw_y), np.sin(yaw_y), 0.0], dtype=float)
    z_axis = np.array([0.0, 0.0, -1.0], dtype=float)
    x_axis = np.cross(y_axis, z_axis)  # right-handed: det([x, y, z]) == +1

    T = np.eye(4, dtype=float)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = [c_xy[0], c_xy[1], float(tcp_z)]
    return T


def tcp_pose_from_fingers(
    right_finger_xy: np.ndarray,
    left_finger_xy: np.ndarray,
    tip_z: float,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> np.ndarray:
    """Compute a 4x4 top-down TCP pose (hand perpendicular to table) from desired left/right fingertip XY.

    Convention (matches ``scripts/fairino_finger_close.py --closing-axis``):
      - TCP +z points straight down ``[0, 0, -1]`` (perpendicular to the table surface).
      - ``cfg.closing_axis`` (``"y"``, ``"-y"``, ``"x"``, ``"-x"``) in the tool frame points from
        ``left_finger_xy`` toward ``right_finger_xy``.
      - TCP origin sits at the midpoint of the two fingertips, ``cfg.tcp_to_fingertip_z_m`` above ``tip_z``.
    """
    r_xy = np.asarray(right_finger_xy, dtype=float).reshape(2)
    l_xy = np.asarray(left_finger_xy, dtype=float).reshape(2)
    left_to_right = r_xy - l_xy
    if float(np.linalg.norm(left_to_right)) < 1e-6:
        raise ValueError("right_finger_xy and left_finger_xy must be distinct points")
    mid_xy = 0.5 * (r_xy + l_xy)
    return tcp_pose_from_closing_dir(mid_xy, left_to_right, float(tip_z) + cfg.tcp_to_fingertip_z_m, cfg)


def tcp_pose_horizontal(
    tcp_xy: np.ndarray,
    approach_dir: np.ndarray,
    tcp_z: float,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> np.ndarray:
    """Build a 4x4 horizontal-wrist TCP pose pointing along ``approach_dir`` with fingers side-by-side.

    Matches the ``horizontal`` finger convention in ``scripts/fairino_fingers.py``:
      - TCP +z points horizontally along ``approach_dir`` (parallel to the table, z == 0).
      - ``cfg.closing_axis`` (left finger -> right finger) points horizontally along
        ``cross(z_tcp, [0, 0, 1])``, so both fingers sit at the exact same height ``tcp_z``.
    """
    if cfg.closing_axis not in CLOSING_AXES:
        raise ValueError(f"closing_axis must be one of {tuple(CLOSING_AXES)}, got {cfg.closing_axis!r}")

    c_xy = np.asarray(tcp_xy, dtype=float).reshape(2)
    a2 = np.asarray(approach_dir, dtype=float).reshape(2)
    norm = float(np.linalg.norm(a2))
    if norm < 1e-6:
        raise ValueError("approach_dir must be a non-zero 2D vector")
    a2 = a2 / norm

    z_axis = np.array([a2[0], a2[1], 0.0], dtype=float)
    right_horiz = np.cross(z_axis, np.array([0.0, 0.0, 1.0]))  # [a2[1], -a2[0], 0], horizontal left -> right

    if cfg.closing_axis == "x":
        x_axis = right_horiz
        y_axis = np.cross(z_axis, x_axis)
    elif cfg.closing_axis == "-x":
        x_axis = -right_horiz
        y_axis = np.cross(z_axis, x_axis)
    elif cfg.closing_axis == "y":
        y_axis = right_horiz
        x_axis = np.cross(y_axis, z_axis)
    else:  # "-y"
        y_axis = -right_horiz
        x_axis = np.cross(y_axis, z_axis)

    T = np.eye(4, dtype=float)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = [c_xy[0], c_xy[1], float(tcp_z)]
    if cfg.cup_roll_deg:  # roll about the tool z (= approach = J6 axis): only J6 has to turn
        T[:3, :3] = T[:3, :3] @ _rot_z(np.radians(cfg.cup_roll_deg))
    return T


def _rot_z(a: float) -> np.ndarray:
    c, s_ = np.cos(a), np.sin(a)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


J6_ONLY_TOL_DEG = 10.0  # a rolled cup solution may differ from (unrolled + J6 roll) by at most this on joints 1-5


def _cup_ik_j6_roll(robot, T_rolled: np.ndarray, roll_deg: float, seeds: list) -> np.ndarray | None:
    """IK for a rolled horizontal cup pose that keeps joints 1-5 of the UNROLLED solution and only turns J6.

    Refuses wrist-flipped branches (they swing the arm through itself, seen 2026-12-04)."""
    T0 = T_rolled.copy()
    T0[:3, :3] = T_rolled[:3, :3] @ _rot_z(np.radians(-roll_deg))
    for seed in seeds:
        q0 = robot.inverse_kinematics(T0, seed)
        if q0 is None:
            continue
        s = np.array(q0, dtype=float)
        s[5] += np.radians(roll_deg)
        q = robot.inverse_kinematics(T_rolled, s)
        if q is not None and float(np.degrees(np.abs(np.asarray(q)[:5] - s[:5])).max()) <= J6_ONLY_TOL_DEG:
            return np.asarray(q, dtype=float)
    return None


def round_scrape_outward_candidates(
    center_xy: np.ndarray,
    arm_xy: np.ndarray | None = None,
    camera_xy=None,
) -> list[np.ndarray]:
    """Ordered outward border directions for round flat objects (``paper_plate``, ``onderleggertje``).

    When ``camera_xy`` is available, grabs a side PERPENDICULAR to the camera depth ray (so the two
    fingers are perpendicular to the camera ray and largely immune to depth noise along the ray),
    preferring the perpendicular side facing the robot base (shortest reach), then the opposite side.
    Without ``camera_xy``, falls back to the side closest to ``arm_xy`` (or robot ``-x``).
    """
    c_xy = np.asarray(center_xy, dtype=float).reshape(2)
    ray = camera_ray_dir(c_xy, camera_xy)
    if ray is not None:
        perp = np.array([-ray[1], ray[0]], dtype=float)
        # Prefer the perpendicular side facing the robot base (0, 0) for shortest reach / best IK;
        # fall back to arm_xy if object is right on the origin.
        ref = -c_xy
        if float(np.linalg.norm(ref)) < 1e-6 and arm_xy is not None:
            ref = np.asarray(arm_xy, dtype=float).reshape(2) - c_xy
        if float(np.dot(perp, ref)) < 0.0:
            perp = -perp
        return [perp, -perp]
    if arm_xy is not None:
        vec = np.asarray(arm_xy, dtype=float).reshape(2) - c_xy
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            return [vec / norm]
    return [np.array([-1.0, 0.0], dtype=float)]


def _choose_round_outward_dir(center_xy: np.ndarray, arm_xy: np.ndarray | None, camera_xy=None) -> np.ndarray:
    """Pick the primary outward border direction for a round flat object."""
    return round_scrape_outward_candidates(center_xy, arm_xy=arm_xy, camera_xy=camera_xy)[0]


def cup_approach_candidates(center_xy: np.ndarray, camera_xy=None) -> list[np.ndarray]:
    """Ordered horizontal approach directions pointing into the cup.

    When ``camera_xy`` is available, approaches along the camera depth axis:
      1. ``-ray`` (from BEHIND the cup in camera frame, moving toward the camera),
      2. ``+ray`` (fallback along the exact same depth axis from the camera side, if ``-ray`` is out of IK reach).
    Without ``camera_xy``, falls back to radially outward from the robot base.
    """
    c_xy = np.asarray(center_xy, dtype=float).reshape(2)
    ray = camera_ray_dir(c_xy, camera_xy)
    if ray is not None:
        return [-ray, ray]
    norm = float(np.linalg.norm(c_xy))
    if norm > 1e-6:
        return [c_xy / norm]
    return [np.array([0.0, -1.0], dtype=float)]


def _choose_cup_approach_dir(center_xy: np.ndarray, approach_dir=None, camera_xy=None) -> np.ndarray:
    """Horizontal approach unit vector pointing into the cup (explicit override, else from behind cup in camera frame)."""
    if approach_dir is not None:
        v = np.asarray(approach_dir, dtype=float).reshape(2)
        if float(np.linalg.norm(v)) > 1e-6:
            return v / float(np.linalg.norm(v))
    return cup_approach_candidates(center_xy, camera_xy=camera_xy)[0]


def _choose_short_axis_outward_dir(
    center_xy: np.ndarray,
    long_axis_yaw: float,
    arm_xy: np.ndarray | None,
) -> np.ndarray:
    """Pick the outward unit vector along the short (width) axis closest to ``arm_xy``."""
    # vision.api.SeenObject.yaw is the long axis; short axis is perpendicular (+pi/2).
    short_dir = np.array([-np.sin(long_axis_yaw), np.cos(long_axis_yaw)], dtype=float)
    if arm_xy is not None:
        to_arm = np.asarray(arm_xy, dtype=float).reshape(2) - center_xy
        if float(np.dot(short_dir, to_arm)) < 0.0:
            short_dir = -short_dir
    return short_dir


def _choose_long_axis_outward_dir(
    center_xy: np.ndarray,
    long_axis_yaw: float,
    arm_xy: np.ndarray | None,
) -> np.ndarray:
    """Pick the outward unit vector along the long (length) axis closest to ``arm_xy``."""
    long_dir = np.array([np.cos(long_axis_yaw), np.sin(long_axis_yaw)], dtype=float)
    if arm_xy is not None:
        to_arm = np.asarray(arm_xy, dtype=float).reshape(2) - center_xy
        if float(np.dot(long_dir, to_arm)) < 0.0:
            long_dir = -long_dir
    return long_dir


# ---------------------------------------------------------------------------
# Planning: flat scrape objects & horizontal cup
# ---------------------------------------------------------------------------
def plan_cup_grasp(
    center_xy,
    table_z: float,
    approach_dir=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> CupGraspPlan:
    """Plan horizontal-wrist side grasp for ``coffee_cup``:
      - Pre-grasp behind the cup along ``-approach_dir`` (by default behind the cup in camera frame),
        ``cup_approach_standoff_m`` before center and ``cup_grasp_height_m`` above table.
      - Move linearly along ``approach_dir`` (the camera depth axis) so fingertips push ``cup_overshoot_m``
        past the cup center.
      - Squeeze to ``CUP_DIAMETER_BOTTOM_M`` (4.7 cm) spacing and lift straight up horizontally.
    """
    c_xy = np.asarray(center_xy, dtype=float).reshape(2)
    a_dir = _choose_cup_approach_dir(c_xy, approach_dir, camera_xy=cfg.camera_xy)
    grasp_z = float(table_z) + cfg.surface_z_offset_m + cfg.cup_grasp_height_m

    pregrasp_xy = c_xy - cfg.cup_approach_standoff_m * a_dir
    grasp_xy = c_xy + cfg.cup_overshoot_m * a_dir

    T_pregrasp = tcp_pose_horizontal(pregrasp_xy, a_dir, grasp_z, cfg)
    T_grasp = tcp_pose_horizontal(grasp_xy, a_dir, grasp_z, cfg)
    T_lift = tcp_pose_horizontal(grasp_xy, a_dir, grasp_z + cfg.lift_height_m, cfg)
    squeeze_pct = finger_pct_for_width(cfg.cup_squeeze_width_m, cfg.finger)

    return CupGraspPlan(
        label="coffee_cup",
        center_xy=c_xy,
        table_z=float(table_z),
        approach_dir=a_dir,
        squeeze_pct=squeeze_pct,
        T_pregrasp=T_pregrasp,
        T_grasp=T_grasp,
        T_lift=T_lift,
        roll_deg=float(cfg.cup_roll_deg),
    )


CUP_APPROACH_OFFSETS_DEG: tuple[float, ...] = (0.0, -15.0, 15.0, -30.0, 30.0, -45.0, 45.0, -60.0, 60.0)


def cup_approach_dirs(center_xy) -> list[np.ndarray]:
    """Radial approach first, then rotated +-15..60 deg (exact radial can be unreachable for cups close to the base)."""
    c = np.asarray(center_xy, dtype=float).reshape(2)
    r = float(np.linalg.norm(c))
    base = np.arctan2(c[1], c[0]) if r > 1e-6 else -np.pi / 2
    return [np.array([np.cos(base + np.radians(d)), np.sin(base + np.radians(d))]) for d in CUP_APPROACH_OFFSETS_DEG]


def reachable_cup_plan(robot, plan: "CupGraspPlan", cfg: "ScrapeGraspConfig"):
    """First cup plan (radial, then rotated approaches) that passes ``check_plan_reachability``; else the radial one."""
    first = None
    for i, d in enumerate(cup_approach_dirs(plan.center_xy)):
        cand = plan if i == 0 else plan_cup_grasp(plan.center_xy, plan.table_z, approach_dir=d, cfg=cfg)
        q, issues = check_plan_reachability(robot, cand)
        if first is None:
            first = (cand, q, issues)
        if not issues:
            if i:
                print(f"  [cup] radial approach unreachable -> approaching {CUP_APPROACH_OFFSETS_DEG[i]:+.0f} deg off radial")
            return cand, q, issues
    return first


def plan_place_cup(
    target_center_xy,
    table_z: float,
    approach_dir=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> CupPlacePlan:
    """Plan horizontal-wrist transport & drop for a held ``coffee_cup``.

    Because the fingertips are ``cup_overshoot_m`` (8 cm) past the cup center along ``approach_dir``,
    placing the fingertips at ``target_center_xy + cup_overshoot_m * approach_dir`` sets the cup
    center right on ``target_center_xy``. Keeps the wrist horizontal during transit, drop, and retreat.
    """
    t_xy = np.asarray(target_center_xy, dtype=float).reshape(2)
    a_dir = _choose_cup_approach_dir(t_xy, approach_dir, camera_xy=cfg.camera_xy)
    release_z = float(table_z) + cfg.surface_z_offset_m + cfg.cup_grasp_height_m + cfg.release_clearance_m

    place_xy = t_xy + cfg.cup_overshoot_m * a_dir
    retreat_xy = t_xy - cfg.cup_approach_standoff_m * a_dir

    T_above = tcp_pose_horizontal(place_xy, a_dir, release_z + cfg.lift_height_m, cfg)
    T_release = tcp_pose_horizontal(place_xy, a_dir, release_z, cfg)
    T_retreat = tcp_pose_horizontal(retreat_xy, a_dir, release_z, cfg)

    return CupPlacePlan(
        label="coffee_cup",
        target_center_xy=t_xy,
        table_z=float(table_z),
        approach_dir=a_dir,
        T_above=T_above,
        T_release=T_release,
        T_retreat=T_retreat,
        roll_deg=float(cfg.cup_roll_deg),
    )


def _footprint_edge_extent_m(center_xy: np.ndarray, outward_dir: np.ndarray, footprint) -> float | None:
    """Distance [m] from ``center_xy`` along ``outward_dir`` to the outer edge of ``footprint`` (or None)."""
    if footprint is None:
        return None
    fp = np.asarray(footprint, dtype=float).reshape(-1, 2)
    if len(fp) < 3 or not np.all(np.isfinite(fp)) or float(np.ptp(fp, axis=0).max()) < 1e-3:
        return None
    c = np.asarray(center_xy, dtype=float).reshape(2)
    u = np.asarray(outward_dir, dtype=float).reshape(2)
    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-9:
        return None
    u = u / u_norm

    hits: list[float] = []
    n = len(fp)
    for i in range(n):
        a = fp[i] - c
        b = fp[(i + 1) % n] - c
        d = b - a
        denom = float(u[0] * d[1] - u[1] * d[0])
        if abs(denom) < 1e-9:
            continue
        t = float(a[0] * d[1] - a[1] * d[0]) / denom
        s = float(a[0] * u[1] - a[1] * u[0]) / denom
        if t > 0.0 and -1e-6 <= s <= 1.0 + 1e-6:
            hits.append(t)
    if hits:
        return max(hits)
    # If center lies slightly outside a noisy polygon, fall back to max forward projection near the ray
    perp = np.array([-u[1], u[0]], dtype=float)
    rel = fp - c
    fwd = rel @ u
    lat = np.abs(rel @ perp)
    near = (fwd > 0.0) & (lat <= 0.04)
    return float(fwd[near].max()) if np.any(near) else None


def plan_scrape_grasp(
    label: str,
    center_xy,
    table_z: float,
    yaw: float | None = None,
    arm_xy=None,
    stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    outward_dir=None,
    footprint=None,
) -> ScrapeGraspPlan:
    """Plan hover, touch, compensated-close, and lift poses for a flat object in robot base frame.

    Always places the left (scraping) claw OUTSIDE the object border along ``outward_dir`` and the
    right (fixed) finger INSIDE the object border, adapting to ``footprint`` when provided so the
    left claw never descends on top of an extended fold and the right finger never lands beside a
    narrowed/occluded edge.
    """
    canon = canonical_label(label)
    if canon == "coffee_cup":
        raise ValueError("coffee_cup uses horizontal side grasp: call plan_cup_grasp() or plan_object_grasp()")
    c_xy = np.asarray(center_xy, dtype=float).reshape(2)
    a_xy = None if arm_xy is None else np.asarray(arm_xy, dtype=float).reshape(2)
    half_extent = object_half_extent_m(canon)

    if outward_dir is not None:
        v = np.asarray(outward_dir, dtype=float).reshape(2)
        n = float(np.linalg.norm(v))
        if n < 1e-6:
            raise ValueError("outward_dir must be a non-zero 2D vector")
        outward_dir = v / n
    elif canon in ROUND_SCRAPE_DIAMETERS_M:
        outward_dir = _choose_round_outward_dir(c_xy, a_xy, camera_xy=cfg.camera_xy)
    elif canon == "paper_napkin":
        if yaw is None:
            raise ValueError("serviette / paper_napkin requires `yaw` (orientation of its long side in radians)")
        outward_dir = _choose_long_axis_outward_dir(c_xy, float(yaw), a_xy)
    else:
        raise ValueError(f"Unsupported object label: {canon!r}")

    effective_extent = half_extent
    edge_r = _footprint_edge_extent_m(c_xy, outward_dir, footprint)
    if edge_r is not None:
        # 1. If the visible/folded edge is closer than nominal, pull inward so the right finger stays inside.
        if edge_r < half_extent - 0.005:
            effective_extent = max(edge_r, 0.50 * half_extent)
        # 2. Ensure the left scraping claw stays at least 20 mm outside the observed footprint edge.
        min_left_outside_m = 0.020
        left_dist = (effective_extent - cfg.right_finger_inset_m) + cfg.open_finger_span_m
        if left_dist < edge_r + min_left_outside_m:
            needed = edge_r + min_left_outside_m + cfg.right_finger_inset_m - cfg.open_finger_span_m
            effective_extent = min(edge_r + 0.005, max(effective_extent, needed))

    center_offset_m = effective_extent - cfg.right_finger_inset_m
    closing_dir = -outward_dir  # left -> right finger (direction the object sticks out from closed pinch)
    right_finger_xy = c_xy + center_offset_m * outward_dir
    left_finger_xy = right_finger_xy + cfg.open_finger_span_m * outward_dir

    touch_z = float(table_z) + cfg.surface_z_offset_m + float(stack_z_m)
    T_hover = tcp_pose_from_fingers(right_finger_xy, left_finger_xy, touch_z + cfg.hover_height_m, cfg)
    T_touch = tcp_pose_from_fingers(right_finger_xy, left_finger_xy, touch_z, cfg)

    preload_m = cfg.scrape_preload_m * SCRAPE_PRELOAD_SCALE.get(canon, 0.0) if cfg.surface_z_offset_m <= 0.0 else 0.0
    comp = FingerCompensation(
        T_touch,
        start=cfg.finger_start_pct,
        end=cfg.finger_end_pct,
        speed=cfg.finger_speed,
        fixed="right",
        finger=cfg.finger,
        closing_axis=CLOSING_AXES[cfg.closing_axis],
        z_preload_m=preload_m,
    )
    T_lift = comp.pose_at(comp.duration).copy()
    T_lift[2, 3] += cfg.lift_height_m

    return ScrapeGraspPlan(
        label=canon,
        center_xy=c_xy,
        table_z=float(table_z),
        outward_dir=outward_dir,
        closing_dir=closing_dir,
        center_offset_m=center_offset_m,
        right_finger_xy=right_finger_xy,
        left_finger_xy=left_finger_xy,
        T_hover=T_hover,
        T_touch=T_touch,
        T_lift=T_lift,
        comp=comp,
    )


def plan_object_grasp(
    label: str,
    center_xy,
    table_z: float,
    yaw: float | None = None,
    arm_xy=None,
    stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    approach_dir=None,
    outward_dir=None,
    footprint=None,
) -> ScrapeGraspPlan | CupGraspPlan:
    """Dispatch to ``plan_cup_grasp`` for ``coffee_cup`` or ``plan_scrape_grasp`` for flat objects."""
    canon = canonical_label(label)
    if canon == "coffee_cup":
        return plan_cup_grasp(center_xy, table_z, approach_dir=approach_dir, cfg=cfg)
    return plan_scrape_grasp(
        canon,
        center_xy,
        table_z,
        yaw=yaw,
        arm_xy=arm_xy,
        stack_z_m=stack_z_m,
        cfg=cfg,
        outward_dir=outward_dir,
        footprint=footprint,
    )


def plan_place_object(
    label: str,
    target_center_xy,
    table_z: float,
    target_yaw: float | None = None,
    current_closing_dir=None,
    stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> PlacePlan | CupPlacePlan:
    """Plan poses to bring an already-grasped object to ``target_center_xy`` (+ ``target_yaw``) and drop it.

    For ``coffee_cup``, delegates to ``plan_place_cup`` (keeping the wrist horizontal, using
    ``current_closing_dir`` as the held ``approach_dir`` if provided).
    For flat objects, places the closed TCP at ``target_center_xy - (half_extent - inset) * closing_dir``.
    """
    canon = canonical_label(label)
    if canon == "coffee_cup":
        return plan_place_cup(target_center_xy, table_z, approach_dir=current_closing_dir, cfg=cfg)

    t_xy = np.asarray(target_center_xy, dtype=float).reshape(2)
    half_extent = object_half_extent_m(canon)
    center_offset_m = half_extent - cfg.right_finger_inset_m

    cur_dir = None
    if current_closing_dir is not None:
        v = np.asarray(current_closing_dir, dtype=float).reshape(2)
        if float(np.linalg.norm(v)) > 1e-6:
            cur_dir = v / float(np.linalg.norm(v))

    if canon == "paper_napkin":
        if target_yaw is None:
            closing_dir = cur_dir if cur_dir is not None else np.array([1.0, 0.0], dtype=float)
        else:
            cand = np.array([np.cos(float(target_yaw)), np.sin(float(target_yaw))], dtype=float)
            if cur_dir is not None and float(np.dot(cand, cur_dir)) < 0.0:
                cand = -cand
            closing_dir = cand
    else:
        closing_dir = cur_dir if cur_dir is not None else np.array([1.0, 0.0], dtype=float)

    place_tcp_xy = t_xy - center_offset_m * closing_dir

    dz_closed = closed_z_offset_m(cfg.finger, cfg.finger_start_pct, cfg.finger_end_pct)
    release_tcp_z = (
        float(table_z)
        + cfg.surface_z_offset_m
        + float(stack_z_m)
        + cfg.tcp_to_fingertip_z_m
        + dz_closed
        + cfg.release_clearance_m
    )

    extent_m = 2.0 * half_extent  # diameter for round objects, grasped width for serviette
    above_height_m = max(cfg.lift_height_m, extent_m)
    sweep_offset_m = max(0.0, float(cfg.place_sweep_ratio)) * extent_m
    # Start shifted in the right-finger direction (+closing_dir, where the object hangs) at object-diameter height,
    # then descend diagonally toward the left finger (-closing_dir) to lay flat without folding the wrong way.
    above_tcp_xy = place_tcp_xy + sweep_offset_m * closing_dir

    T_above = tcp_pose_from_closing_dir(above_tcp_xy, closing_dir, release_tcp_z + above_height_m, cfg)
    T_release = tcp_pose_from_closing_dir(place_tcp_xy, closing_dir, release_tcp_z, cfg)
    T_retreat = tcp_pose_from_closing_dir(place_tcp_xy, closing_dir, release_tcp_z + cfg.lift_height_m, cfg)

    return PlacePlan(
        label=canon,
        target_center_xy=t_xy,
        table_z=float(table_z),
        closing_dir=closing_dir,
        center_offset_m=center_offset_m,
        place_tcp_xy=place_tcp_xy,
        T_above=T_above,
        T_release=T_release,
        T_retreat=T_retreat,
        sweep_offset_m=sweep_offset_m,
    )


def locate_lid(*_args, **_kwargs):
    """Placeholder: the camera cannot detect the lid yet (comes later, like the other objects)."""
    raise NotImplementedError("Lid detection is not implemented yet: give the lid position with --xy X Y")


def plan_lid_on_cup(
    lid_xy,
    cup_xy,
    table_z: float,
    arm_xy=None,
    cup_height_m: float = CUP_HEIGHT_M,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> LidOnCupPlan:
    """Plan the lid-on-cup flow: centred top-down grab (open tips 6 mm above the table), close to
    ``LID_CLOSE_PCT`` with the arm only rising, lift, carry the lid centre over the cup centre,
    lower so the fingertips are ``LID_RELEASE_ABOVE_RIM_M`` above the rim."""
    l_xy = np.asarray(lid_xy, dtype=float).reshape(2)
    c_xy = np.asarray(cup_xy, dtype=float).reshape(2)
    a_xy = None if arm_xy is None else np.asarray(arm_xy, dtype=float).reshape(2)
    closing_dir = -_choose_round_outward_dir(l_xy, a_xy)  # fingers line up radially from the arm side

    base_z = float(table_z) + cfg.surface_z_offset_m
    touch_z = base_z + LID_GRASP_TIP_HEIGHT_M + cfg.tcp_to_fingertip_z_m
    T_touch = tcp_pose_from_closing_dir(l_xy, closing_dir, touch_z, cfg)
    T_hover = T_touch.copy()
    T_hover[2, 3] += cfg.hover_height_m

    comp = VerticalCompensation(T_touch, start=cfg.finger_start_pct, end=LID_CLOSE_PCT,
                                speed=LID2_CLOSE_SPEED, finger=cfg.finger)
    dz_closed = closed_z_offset_m(cfg.finger, cfg.finger_start_pct, LID_CLOSE_PCT)  # TCP rise for the same tip height
    release_z = base_z + cup_height_m + LID_RELEASE_ABOVE_RIM_M + dz_closed + cfg.tcp_to_fingertip_z_m
    T_release = tcp_pose_from_closing_dir(c_xy, closing_dir, release_z, cfg)
    T_above_cup = T_release.copy()
    T_above_cup[2, 3] += cfg.hover_height_m
    T_lift = comp.pose_at(comp.duration).copy()
    T_lift[2, 3] = T_above_cup[2, 3]  # straight up to transport height, then across to the cup

    return LidOnCupPlan("lid", l_xy, c_xy, float(table_z), closing_dir,
                        T_hover, T_touch, T_lift, T_above_cup, T_release, comp)


def plan_from_seen_object(
    obj,
    arm_xy=None,
    stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> ScrapeGraspPlan | CupGraspPlan:
    """Plan a grasp directly from a ``vision.api.SeenObject`` (flat scrape or horizontal cup)."""
    return plan_object_grasp(
        label=obj.label,
        center_xy=obj.position[:2],
        table_z=obj.table_z,
        yaw=obj.yaw,
        arm_xy=arm_xy,
        stack_z_m=stack_z_m,
        cfg=cfg,
        footprint=getattr(obj, "footprint", None),
    )


# ---------------------------------------------------------------------------
# IK / joint-limit reachability checks
# ---------------------------------------------------------------------------
def _ik_seed(robot) -> np.ndarray:
    """Prefer poses/touch2.json (known-good top-down Fairino pose) as IK seed; else current joints."""
    touch2 = Path(__file__).resolve().parents[1] / "poses" / "touch2.json"
    if touch2.exists():
        try:
            return np.radians(json.loads(touch2.read_text())["joints_deg"][0])
        except Exception:
            pass
    return robot.get_joint_configuration()


def _pose_seeds() -> list[np.ndarray]:
    """Extra IK seeds from recorded poses (demo.json = elbow config that reaches the horizontal cup grasp)."""
    out = []
    for name in ("demo", "touch2", "handshake"):
        try:
            out.append(np.radians(json.loads((Path(__file__).resolve().parents[1] / "poses" / f"{name}.json")
                                             .read_text())["joints_deg"][0]))
        except Exception:
            pass
    return out


def _interp_pose(T_a: np.ndarray, T_b: np.ndarray, alpha: float) -> np.ndarray:
    """Linearly interpolate TCP translation between ``T_a`` and ``T_b`` keeping ``T_b``'s orientation."""
    T = np.asarray(T_b, dtype=float).copy()
    T[:3, 3] = (1.0 - alpha) * np.asarray(T_a, dtype=float)[:3, 3] + alpha * np.asarray(T_b, dtype=float)[:3, 3]
    return T


def check_plan_reachability(robot, plan: ScrapeGraspPlan | CupGraspPlan | LidOnCupPlan) -> tuple[np.ndarray | None, list[str]]:
    """Verify IK + joint soft limits for every waypoint of a flat scrape or cup grasp (read-only)."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_teach import limit_problems, soft_limits

    problems: list[str] = []
    q_now = robot.get_joint_configuration()
    q_seed = q_now if isinstance(plan, CupGraspPlan) else _ik_seed(robot)
    limits = soft_limits(robot.robot)
    if limits is None:
        problems.append("could not read the joint soft limits")

    if isinstance(plan, CupGraspPlan):
        first_T = plan.T_pregrasp
        checks = [
            ("cup_pregrasp", plan.T_pregrasp),
            ("cup_approach_1/3", _interp_pose(plan.T_pregrasp, plan.T_grasp, 1.0 / 3.0)),
            ("cup_approach_2/3", _interp_pose(plan.T_pregrasp, plan.T_grasp, 2.0 / 3.0)),
            ("cup_grasp", plan.T_grasp),
            ("cup_lift_mid", _interp_pose(plan.T_grasp, plan.T_lift, 0.5)),
            ("cup_lift", plan.T_lift),
        ]
    elif isinstance(plan, LidOnCupPlan):
        first_T = plan.T_hover
        T_up = plan.T_release.copy()
        T_up[2, 3] += LID2_UP_M
        T_tap = T_up.copy()
        T_tap[2, 3] -= LID2_TAP_M
        checks = (
            [("lid_hover", plan.T_hover), ("lid_touch", plan.T_touch)]
            + [(f"lid_close t={t:.2f}s", plan.comp.pose_at(t)) for t in np.linspace(0.0, plan.comp.duration, 6)]
            + [("lid_lift", plan.T_lift), ("above_cup", plan.T_above_cup), ("lid_release", plan.T_release),
               ("up", T_up), ("tap_down", T_tap)]
        )
    else:
        first_T = plan.T_hover
        checks = (
            [("hover", plan.T_hover)]
            + [(f"close t={t:.2f}s", plan.comp.pose_at(t)) for t in np.linspace(0.0, plan.comp.duration, 11)]
            + [("lift", plan.T_lift)]
        )

    if isinstance(plan, CupGraspPlan) and plan.roll_deg:
        # J6-only roll: start from the normal elbow branch (demo pose first), never from wherever the arm is now
        q = q_first = _cup_ik_j6_roll(robot, first_T, plan.roll_deg, _pose_seeds() + [q_now])
        if q_first is None:
            return None, [f"cup_pregrasp: no J6-only rolled ({plan.roll_deg:.0f} deg) IK solution"]
    else:
        q = q_first = robot.inverse_kinematics(first_T, q_seed)
        if q_first is None:
            q = q_first = robot.inverse_kinematics(first_T, q_now)
    for seed in ([] if q_first is not None else _pose_seeds()):  # real controller IK only finds the branch near its seed
        q = q_first = robot.inverse_kinematics(first_T, seed)
        if q_first is not None:
            break
    for name, T in checks:
        q = robot.inverse_kinematics(T, q if q is not None else q_seed)
        if q is None:
            problems.append(f"{name}: no IK solution")
        elif limits:
            problems += [f"{name}: {p}" for p in limit_problems(np.degrees(q), limits)]
    return q_first, problems


def check_place_reachability(
    robot,
    place_plan: PlacePlan | CupPlacePlan,
    q_seed: np.ndarray | None = None,
) -> tuple[np.ndarray | None, list[str]]:
    """Verify IK + joint soft limits for place above, release, and retreat (read-only)."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_teach import limit_problems, soft_limits

    problems: list[str] = []
    q_now = robot.get_joint_configuration()
    default_seed = q_now if isinstance(place_plan, CupPlacePlan) else _ik_seed(robot)
    seed0 = q_seed if q_seed is not None else default_seed
    limits = soft_limits(robot.robot)
    if limits is None:
        problems.append("could not read the joint soft limits")

    q = q_above = robot.inverse_kinematics(place_plan.T_above, seed0)
    if q_above is None and q_seed is not None:
        q = q_above = robot.inverse_kinematics(place_plan.T_above, q_now)
    if q_above is None and isinstance(place_plan, CupPlacePlan) and place_plan.roll_deg:
        q = q_above = _cup_ik_j6_roll(robot, place_plan.T_above, place_plan.roll_deg, _pose_seeds() + [q_now])
    if q_above is None:
        q = q_above = robot.inverse_kinematics(place_plan.T_above, default_seed)
    for seed in ([] if q_above is not None else _pose_seeds()):
        q = q_above = robot.inverse_kinematics(place_plan.T_above, seed)
        if q_above is not None:
            break
    waypoints: list[tuple[str, np.ndarray]] = [("place_above", place_plan.T_above)]
    if isinstance(place_plan, CupPlacePlan):
        waypoints.append(("place_down_mid", _interp_pose(place_plan.T_above, place_plan.T_release, 0.5)))
    elif isinstance(place_plan, PlacePlan) and place_plan.sweep_offset_m > 1e-4:
        waypoints.append(("place_sweep_mid", _interp_pose(place_plan.T_above, place_plan.T_release, 0.5)))
    waypoints.append(("place_release", place_plan.T_release))
    if isinstance(place_plan, CupPlacePlan):
        waypoints.append(("place_retreat_mid", _interp_pose(place_plan.T_release, place_plan.T_retreat, 0.5)))
    waypoints.append(("place_retreat", place_plan.T_retreat))
    for name, T in waypoints:
        q = robot.inverse_kinematics(T, q if q is not None else seed0)
        if q is None:
            problems.append(f"{name}: no IK solution")
        elif limits:
            problems += [f"{name}: {p}" for p in limit_problems(np.degrees(q), limits)]
    return q_above, problems


def resolve_plan_reachability(
    robot,
    plan: ScrapeGraspPlan | CupGraspPlan | LidOnCupPlan,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> tuple[ScrapeGraspPlan | CupGraspPlan | LidOnCupPlan, np.ndarray | None, list[str]]:
    """Check reachability of ``plan`` and try the paired camera-aligned fallback if unreachable.

    - ``CupGraspPlan``: primary is ``-ray`` (from behind the cup); falls back to ``+ray`` (camera side,
      same depth axis) when ``-ray`` fails IK/joint limits.
    - Round ``ScrapeGraspPlan`` (``paper_plate``, ``onderleggertje``): primary is the base-facing side
      perpendicular to the camera ray; falls back to the opposite perpendicular side if unreachable.
    - ``paper_napkin``: falls back to the opposite short-axis side if unreachable.
    """
    q_first, issues = check_plan_reachability(robot, plan)
    if not issues:
        return plan, q_first, []

    alts: list[tuple[str, ScrapeGraspPlan | CupGraspPlan]] = []
    if isinstance(plan, CupGraspPlan):
        for d in cup_approach_candidates(plan.center_xy, camera_xy=cfg.camera_xy):
            if float(np.dot(d, plan.approach_dir)) < 0.99:
                alts.append(("camera-side (+ray) along depth axis", plan_cup_grasp(plan.center_xy, plan.table_z, approach_dir=d, cfg=cfg)))
        for off_deg, d in zip(CUP_APPROACH_OFFSETS_DEG, cup_approach_dirs(plan.center_xy)):
            alts.append((f"{off_deg:+.0f} deg off radial (fallback)", plan_cup_grasp(plan.center_xy, plan.table_z, approach_dir=d, cfg=cfg)))
    elif isinstance(plan, ScrapeGraspPlan):
        stack_z_m = float(plan.T_touch[2, 3]) - float(plan.table_z) - cfg.surface_z_offset_m - cfg.tcp_to_fingertip_z_m
        opp = -plan.outward_dir
        desc = "opposite perpendicular side" if plan.label in ROUND_SCRAPE_DIAMETERS_M else "opposite short-axis side"
        alts.append((desc, plan_scrape_grasp(plan.label, plan.center_xy, plan.table_z, stack_z_m=stack_z_m, cfg=cfg, outward_dir=opp)))
        if plan.label in ROUND_SCRAPE_DIAMETERS_M:
            base_ang = float(np.arctan2(plan.outward_dir[1], plan.outward_dir[0]))
            for deg in (30, -30, 150, -150, 60, -60, 120, -120, 90, -90):
                u = np.array([np.cos(base_ang + np.radians(deg)), np.sin(base_ang + np.radians(deg))], dtype=float)
                alts.append((f"{deg:+d} deg off perpendicular (fallback)", plan_scrape_grasp(plan.label, plan.center_xy, plan.table_z, stack_z_m=stack_z_m, cfg=cfg, outward_dir=u)))

    for desc, cand in alts:
        q_alt, alt_issues = check_plan_reachability(robot, cand)
        if not alt_issues:
            print(f"  [Fallback] Primary {plan.label} approach unreachable -> using {desc} {np.round(cand.approach_dir if isinstance(cand, CupGraspPlan) else cand.outward_dir, 3)}")
            return cand, q_alt, []

    return plan, q_first, issues


# ---------------------------------------------------------------------------
# Execution: arm + Halberd gripper
# ---------------------------------------------------------------------------
def _wait_move(action, step_name: str, timeout_s: float) -> None:
    """Wait for an airo-robots AwaitableAction and raise if it did not succeed."""
    status = action.wait(timeout=timeout_s)
    ok = getattr(status, "name", status) == "SUCCEEDED"
    if not ok:
        raise RuntimeError(f"Arm move {step_name!r} did not succeed (status={status!r})")


def _check_sdk(err, what: str) -> None:
    if err not in (0, None):
        raise RuntimeError(f"{what} returned error code {err}")


def _execute_joint_path(
    robot,
    q_path: list[np.ndarray],
    step_name: str,
    cfg: ScrapeGraspConfig,
) -> None:
    """Execute one or more joint-space MoveJ waypoints sequentially."""
    n = len(q_path)
    for idx, q_wp in enumerate(q_path):
        name = step_name if n == 1 else f"{step_name}[{idx + 1}/{n}]"
        _wait_move(
            robot.move_to_joint_configuration(np.asarray(q_wp, dtype=float), joint_speed=cfg.joint_speed),
            name,
            cfg.move_timeout_s,
        )


def _move_to_pose_via_ik(
    robot,
    T: np.ndarray,
    step_name: str,
    cfg: ScrapeGraspConfig,
    q_target=None,
    prefer_current_seed: bool = False,
    q_path: list[np.ndarray] | None = None,
) -> None:
    """MoveJ to TCP pose ``T`` (or along a pre-planned collision-free ``q_path``) via Fairino IK."""
    if q_path:
        _execute_joint_path(robot, q_path, step_name, cfg)
        return
    if q_target is None and hasattr(robot, "inverse_kinematics") and hasattr(robot, "move_to_joint_configuration"):
        primary = robot.get_joint_configuration() if prefer_current_seed else _ik_seed(robot)
        fallback = _ik_seed(robot) if prefer_current_seed else robot.get_joint_configuration()
        q_target = robot.inverse_kinematics(T, primary)
        if q_target is None:
            q_target = robot.inverse_kinematics(T, fallback)
        if q_target is None:
            raise RuntimeError(f"No IK solution for {step_name!r}")
    if q_target is not None:
        _wait_move(robot.move_to_joint_configuration(q_target, joint_speed=cfg.joint_speed), step_name, cfg.move_timeout_s)
    else:
        _wait_move(robot.move_to_tcp_pose(T, joint_speed=cfg.joint_speed), step_name, cfg.move_timeout_s)


def compensated_close(
    robot,
    gripper,
    plan: ScrapeGraspPlan,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> list[tuple]:
    """Close both fingers mirrored while streaming ``plan.comp`` via Fairino ``ServoCart``."""
    comp = plan.comp
    sdk = robot.robot
    to_fairino = robot._convert_homogeneous_pose_to_fairino_pose  # [x, y, z, rx, ry, rz] mm / deg

    off_mm = float(np.linalg.norm(np.asarray(robot.get_tcp_pose(), float)[:3, 3] - comp.T_start[:3, 3]) * 1000.0)
    if off_mm > 2.5:
        raise RuntimeError(f"Arm is {off_mm:.1f} mm from T_touch before streaming: aborting close")

    if gripper is not None:
        gripper.set_speed(cfg.finger_speed)

    send_at = max(0.0, cfg.arm_lag - cfg.finger_delay)
    shift = max(0.0, cfg.finger_delay - cfg.arm_lag)
    log: list[tuple] = []

    _check_sdk(sdk.ServoMoveStart(), "ServoMoveStart")
    try:
        sent = False
        t0 = tick = time.perf_counter()
        end = send_at + comp.duration + shift + cfg.arm_lag + 0.3
        while (t := time.perf_counter() - t0) < end:
            if not sent and t >= send_at:
                if gripper is not None:
                    gripper.set_both(comp.end, comp.end, wait=False)
                sent = True
            T = comp.pose_at(t - shift)
            _check_sdk(sdk.ServoCart(0, to_fairino(T).tolist(), [0.0] * 4, cmdT=cfg.period), "ServoCart")
            tcp = getattr(sdk.robot_state_pkg, "tl_cur_pos", None)
            tcp_xyz = [float(v) for v in tcp[:3]] if tcp is not None else [float("nan")] * 3
            pf = float(comp.pct_at(t - send_at - cfg.finger_delay))
            left_pct = float(gripper.left) if gripper is not None else float("nan")
            right_pct = float(gripper.right) if gripper is not None else float("nan")
            log.append((t, pf, left_pct, right_pct, *(T[:3, 3] * 1000.0), *tcp_xyz))
            tick += cfg.period
            time.sleep(max(0.0, tick - time.perf_counter()))
    finally:
        sdk.ServoMoveEnd()

    if gripper is not None:
        deadline = time.monotonic() + 2.0
        while max(abs(gripper.left - comp.end), abs(gripper.right - comp.end)) > 1.0 and time.monotonic() < deadline:
            time.sleep(0.02)

    settle_deadline = time.monotonic() + 0.25
    while getattr(getattr(sdk, "robot_state_pkg", None), "motion_done", 1) == 0 and time.monotonic() < settle_deadline:
        time.sleep(0.01)

    return log


# ---------------------------------------------------------------------------
# Step helpers (each does one part of a grasp / release)
# ---------------------------------------------------------------------------
def move_to_hover(
    robot,
    plan,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    q_hover: np.ndarray | None = None,
    q_path: list[np.ndarray] | None = None,
) -> None:
    """MoveJ (via IK or collision-free ``q_path``) to ``T_hover`` (flat) or ``T_pregrasp`` (cup, horizontal)."""
    if isinstance(plan, CupGraspPlan):
        _move_to_pose_via_ik(robot, plan.T_pregrasp, "cup_pregrasp", cfg, q_target=q_hover, prefer_current_seed=True, q_path=q_path)
    else:
        _move_to_pose_via_ik(robot, plan.T_hover, "hover", cfg, q_target=q_hover, q_path=q_path)


def open_fingers(gripper, percent: float = 0.0) -> None:
    """Open both fingers (0 % = fully open) at 100 %/s and wait until they are there."""
    if gripper is not None:
        gripper.set_speed(100)
        gripper.set_both(percent, percent)


def descend_to_table(robot, plan: ScrapeGraspPlan, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> None:
    """Straight down (MoveL) from hover until both fingertips touch the table (``plan.T_touch``)."""
    _wait_move(
        robot.move_linear_to_tcp_pose(plan.T_touch, linear_speed=cfg.linear_speed),
        "touch_surface",
        cfg.move_timeout_s,
    )
    time.sleep(0.3)


def _move_linear_checked(
    robot,
    T_target: np.ndarray,
    linear_speed: float,
    step_name: str,
    timeout_s: float,
) -> None:
    """MoveL to ``T_target``, stepping via verified Cartesian midpoints if a long jump fails live-seed IK."""
    reachable_fn = getattr(robot, "is_tcp_pose_reachable", None)
    if (
        callable(reachable_fn)
        and not reachable_fn(T_target)
        and hasattr(robot, "get_tcp_pose")
        and hasattr(robot, "inverse_kinematics")
        and hasattr(robot, "get_joint_configuration")
    ):
        T_cur = np.asarray(robot.get_tcp_pose(), dtype=float)
        dist = float(np.linalg.norm(np.asarray(T_target, dtype=float)[:3, 3] - T_cur[:3, 3]))
        if dist > 0.02:
            alphas = (1.0 / 3.0, 2.0 / 3.0) if dist > 0.12 else (0.5,)
            substeps = [_interp_pose(T_cur, T_target, a) for a in alphas]
            q = robot.get_joint_configuration()
            chained_ok = q is not None and bool(reachable_fn(substeps[0]))
            if chained_ok:
                for T_wp in substeps + [T_target]:
                    q = robot.inverse_kinematics(T_wp, q)
                    if q is None or bool(np.any(np.abs(np.asarray(q, dtype=float)) > np.pi)):
                        chained_ok = False
                        break
            if chained_ok:
                total = len(substeps) + 1
                for idx, T_wp in enumerate(substeps):
                    _wait_move(
                        robot.move_linear_to_tcp_pose(T_wp, linear_speed=linear_speed),
                        f"{step_name}[{idx + 1}/{total}]",
                        timeout_s,
                    )
    _wait_move(
        robot.move_linear_to_tcp_pose(T_target, linear_speed=linear_speed),
        step_name,
        timeout_s,
    )


def approach_cup(robot, plan: CupGraspPlan, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> None:
    """Horizontal MoveL from the pre-grasp pose until the fingertips are ``cup_overshoot_m`` past the cup centre."""
    _move_linear_checked(robot, plan.T_grasp, cfg.cup_linear_speed, "cup_grasp", cfg.move_timeout_s)


def grab_cup(gripper, pct: float | None = None, speed: float | None = None) -> None:
    """Close both fingers around the cup: to ``pct`` (e.g. ``plan.squeeze_pct``), or ``HalberdFingers.grab_cup``."""
    if gripper is None:
        return
    if pct is None:
        gripper.grab_cup()
        return
    if speed is not None:
        gripper.set_speed(speed)
    gripper.set_both(pct, pct)


def lift(robot, cfg: ScrapeGraspConfig = ScrapeGraspConfig(), rotation: np.ndarray | None = None,
         speed: float | None = None) -> None:
    """Lift ``cfg.lift_height_m`` straight up (MoveL) from where the TCP is now.

    ``rotation`` (3x3) overrides the hand orientation, e.g. to stay exactly perpendicular to the table.
    """
    T = np.asarray(robot.get_tcp_pose(), dtype=float).copy()
    if rotation is not None:
        T[:3, :3] = rotation
    T[2, 3] += cfg.lift_height_m
    _wait_move(robot.move_linear_to_tcp_pose(T, linear_speed=cfg.linear_speed if speed is None else speed), "lift",
               cfg.move_timeout_s)


def move_vertical(robot, dz_m: float, cfg: ScrapeGraspConfig = ScrapeGraspConfig(), speed: float | None = None,
                  step_name: str = "vertical") -> None:
    """MoveL straight up (+dz) or down (-dz) from where the TCP is now, orientation unchanged."""
    T = np.asarray(robot.get_tcp_pose(), dtype=float).copy()
    T[2, 3] += dz_m
    _wait_move(robot.move_linear_to_tcp_pose(T, linear_speed=speed or cfg.linear_speed), step_name, cfg.move_timeout_s)


def close_fingers(gripper) -> None:
    """Close both fingers fully (100 %) at 100 %/s and wait until they are there."""
    if gripper is not None:
        gripper.set_speed(100)
        gripper.set_both(100.0, 100.0)


def tap(robot, cfg: ScrapeGraspConfig = ScrapeGraspConfig(), depth_m: float = LID2_TAP_M,
        speed: float = LID2_TAP_SPEED) -> None:
    """Quick tap: straight down ``depth_m`` and straight back up, at ``speed`` m/s."""
    move_vertical(robot, -depth_m, cfg, speed, "tap_down")
    move_vertical(robot, depth_m, cfg, speed, "tap_up")


def release_left_then_right(gripper) -> None:
    """Release: left finger fully open first, then the right finger (each waits until it is there).

    Left/right as the user sees the gripper, which is mirrored vs the firmware axes: the finger the
    user calls "left" is ``HalberdFingers`` right (axis 1), so that one opens first (tested 2026-12-03).
    """
    if gripper is not None:
        gripper.set_speed(100)
        gripper.open_right()
        gripper.open_left()


def release_lid(gripper) -> None:
    """Lid release: left then right fully open (``release_left_then_right``), then the user's LEFT finger
    (= ``HalberdFingers`` right, mirrored) closes to 50 % and opens again, both at max speed."""
    release_left_then_right(gripper)
    if gripper is not None:
        gripper.set_speed(400)  # firmware max (MAX_SPEED_PCT_S) for both the close and the open
        gripper.set_right(50)
        gripper.open_right()
        gripper.set_speed(100)


def release_both_fast(gripper) -> None:
    """Release: both fingers open at the same time at max speed."""
    if gripper is not None:
        gripper.set_speed(400)  # firmware max (MAX_SPEED_PCT_S)
        gripper.set_both(0.0, 0.0)
        gripper.set_speed(100)


# ---------------------------------------------------------------------------
# Full flows
# ---------------------------------------------------------------------------
def execute_scrape_grasp(
    robot,
    plan: ScrapeGraspPlan,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    q_hover: np.ndarray | None = None,
    on_grasped: Callable | None = None,
    q_path: list[np.ndarray] | None = None,
) -> list[tuple]:
    """Flat objects: hover -> open fingers -> descend to table -> compensated close -> lift.

    Returns the ServoCart close log (empty if a custom ``close_fn`` was used).
    """
    move_to_hover(robot, plan, cfg, q_hover, q_path=q_path)
    open_fingers(gripper, plan.comp.start)
    descend_to_table(robot, plan, cfg)
    log: list[tuple] = []
    if close_fn is not None:
        close_fn(robot, gripper, plan)
    else:
        log = compensated_close(robot, gripper, plan, cfg)  # arm compensates while both fingers close
    if on_grasped is not None:
        on_grasped()
    lift(robot, cfg, rotation=plan.T_touch[:3, :3])
    return log


def execute_cup_grasp(
    robot,
    plan: CupGraspPlan,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    q_pregrasp: np.ndarray | None = None,
    on_grasped: Callable | None = None,
    q_path: list[np.ndarray] | None = None,
) -> None:
    """Cup (wrist horizontal throughout): hover (pre-grasp) -> open fingers -> move towards cup
    -> grab cup (squeeze to ``plan.squeeze_pct``) -> lift straight up."""
    move_to_hover(robot, plan, cfg, q_pregrasp, q_path=q_path)
    open_fingers(gripper, cfg.finger_start_pct)
    approach_cup(robot, plan, cfg)
    grab_cup(gripper, plan.squeeze_pct, speed=cfg.finger_speed)
    if on_grasped is not None:
        on_grasped()
    _move_linear_checked(robot, plan.T_lift, cfg.cup_linear_speed, "cup_lift", cfg.move_timeout_s)


def carry_lid_over_cup(
    robot,
    plan: LidOnCupPlan,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    transit_poses: list[np.ndarray] | None = None,
) -> None:
    """Straight up to transport height, across to above the cup (via optional safe waypoints), then down (all MoveL)."""
    _wait_move(robot.move_linear_to_tcp_pose(plan.T_lift, linear_speed=cfg.linear_speed), "lid_lift", cfg.move_timeout_s)
    carry_wps = list(transit_poses) if transit_poses else [plan.T_above_cup]
    for idx, T in enumerate(carry_wps):
        name = "above_cup" if len(carry_wps) == 1 else f"above_cup[{idx + 1}/{len(carry_wps)}]"
        _wait_move(robot.move_linear_to_tcp_pose(T, linear_speed=cfg.linear_speed), name, cfg.move_timeout_s)
    _wait_move(robot.move_linear_to_tcp_pose(plan.T_release, linear_speed=cfg.linear_speed), "lid_release", cfg.move_timeout_s)


def close_on_lid(robot, gripper, plan: LidOnCupPlan, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> list[tuple]:
    """Both fingers to ``LID_CLOSE_PCT`` at ``LID2_CLOSE_SPEED`` while the arm only rises (no scrape)."""
    from dataclasses import replace

    return compensated_close(robot, gripper, plan, replace(cfg, finger_speed=plan.comp.speed))


def execute_lid_on_cup(
    robot,
    plan: LidOnCupPlan,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    q_hover: np.ndarray | None = None,
    on_grasped: Callable | None = None,
    on_released: Callable | None = None,
    q_path: list[np.ndarray] | None = None,
    transit_poses: list[np.ndarray] | None = None,
) -> list[tuple]:
    """Lid: hover -> open fingers -> down (open tips 6 mm above table) -> close to 52 % (arm rises, no scrape)
    -> lift -> over the cup -> down to 1 cm above the rim -> release both at max speed
    -> up 5 cm -> close fully -> tap (quickly down 5 cm and back up)."""
    move_to_hover(robot, plan, cfg, q_hover, q_path=q_path)
    open_fingers(gripper, cfg.finger_start_pct)
    descend_to_table(robot, plan, cfg)
    log: list[tuple] = []
    if close_fn is not None:
        close_fn(robot, gripper, plan)
    else:
        log = close_on_lid(robot, gripper, plan, cfg)
    if on_grasped is not None:
        on_grasped()
    carry_lid_over_cup(robot, plan, cfg, transit_poses=transit_poses)
    release_both_fast(gripper)
    if on_released is not None:
        on_released()
    move_vertical(robot, LID2_UP_M, cfg, step_name="lid_up")
    close_fingers(gripper)
    tap(robot, cfg)
    return log


def execute_place_cup(
    robot,
    place_plan: CupPlacePlan,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    on_released: Callable | None = None,
    transit_poses: list[np.ndarray] | None = None,
) -> None:
    """Transport held cup with MoveL (wrist horizontal at ALL times!), lower, open, and back away."""
    # 1. Move linearly while lifted so the wrist NEVER tilts during transit (no spilling/tipping).
    wps = list(transit_poses) if transit_poses else [place_plan.T_above]
    for idx, T_wp in enumerate(wps):
        name = "cup_place_above" if len(wps) == 1 else f"cup_place_above[{idx + 1}/{len(wps)}]"
        _wait_move(
            robot.move_linear_to_tcp_pose(T_wp, linear_speed=cfg.linear_speed),
            name,
            cfg.move_timeout_s,
        )

    # 2. Lower vertically to table height + cup_grasp_height_m (+ release clearance), wrist horizontal.
    _move_linear_checked(robot, place_plan.T_release, cfg.linear_speed, "cup_place_release", cfg.move_timeout_s)

    # 3. Open fingers to release the cup.
    if gripper is not None:
        gripper.set_speed(100)
        gripper.set_both(cfg.finger_start_pct, cfg.finger_start_pct)

    if on_released is not None:
        on_released()

    # 4. Back away horizontally so the open fingers clear the side of the cup cleanly.
    _move_linear_checked(robot, place_plan.T_retreat, cfg.linear_speed, "cup_place_retreat", cfg.move_timeout_s)


def execute_place_object(
    robot,
    place_plan: PlacePlan | CupPlacePlan,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    q_above: np.ndarray | None = None,
    on_released: Callable | None = None,
    q_path: list[np.ndarray] | None = None,
    transit_poses: list[np.ndarray] | None = None,
) -> None:
    """Bring the currently held object to ``target_center_xy``, lower it, open to release, and retreat."""
    if isinstance(place_plan, CupPlacePlan):
        execute_place_cup(
            robot, place_plan, gripper=gripper, cfg=cfg, on_released=on_released, transit_poses=transit_poses,
        )
        return

    _move_to_pose_via_ik(robot, place_plan.T_above, "place_above", cfg, q_target=q_above, q_path=q_path)
    _wait_move(
        robot.move_linear_to_tcp_pose(place_plan.T_release, linear_speed=cfg.linear_speed),
        "place_release",
        cfg.move_timeout_s,
    )
    if gripper is not None:
        gripper.set_speed(100)
        gripper.set_both(cfg.finger_start_pct, cfg.finger_start_pct)
    if on_released is not None:
        on_released()
    _wait_move(
        robot.move_linear_to_tcp_pose(place_plan.T_retreat, linear_speed=cfg.linear_speed),
        "place_retreat",
        cfg.move_timeout_s,
    )


def execute_grasp(
    robot,
    plan: ScrapeGraspPlan | CupGraspPlan,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    q_first: np.ndarray | None = None,
    on_grasped: Callable | None = None,
    q_path: list[np.ndarray] | None = None,
) -> list[tuple]:
    """Execute either a flat ``ScrapeGraspPlan`` or a horizontal ``CupGraspPlan``."""
    if isinstance(plan, CupGraspPlan):
        execute_cup_grasp(
            robot, plan, gripper=gripper, cfg=cfg, q_pregrasp=q_first, on_grasped=on_grasped, q_path=q_path,
        )
        return []
    if isinstance(plan, LidOnCupPlan):
        return execute_lid_on_cup(
            robot, plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_hover=q_first,
            on_grasped=on_grasped, q_path=q_path,
        )
    return execute_scrape_grasp(
        robot, plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_hover=q_first,
        on_grasped=on_grasped, q_path=q_path,
    )


def pick_object(
    robot,
    obj_or_label,
    center_xy=None,
    table_z: float | None = None,
    yaw: float | None = None,
    stack_z_m: float = 0.0,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
) -> ScrapeGraspPlan | CupGraspPlan:
    """Read current arm XY, plan the per-object grasp (flat scrape or horizontal cup), and execute it."""
    arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
    if isinstance(obj_or_label, str):
        if center_xy is None or table_z is None:
            raise ValueError("center_xy and table_z are required when passing a label string")
        plan = plan_object_grasp(
            obj_or_label, center_xy, table_z, yaw=yaw, arm_xy=arm_xy, stack_z_m=stack_z_m, cfg=cfg
        )
    else:
        plan = plan_from_seen_object(obj_or_label, arm_xy=arm_xy, stack_z_m=stack_z_m, cfg=cfg)

    execute_grasp(robot, plan, gripper=gripper, cfg=cfg, close_fn=close_fn)
    return plan


def place_object(
    robot,
    label: str,
    target_center_xy,
    table_z: float,
    target_yaw: float | None = None,
    current_closing_dir=None,
    stack_z_m: float = 0.0,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> PlacePlan | CupPlacePlan:
    """Plan and execute placing an already-held object at ``target_center_xy`` (+ optional ``target_yaw``)."""
    place_plan = plan_place_object(
        label,
        target_center_xy,
        table_z,
        target_yaw=target_yaw,
        current_closing_dir=current_closing_dir,
        stack_z_m=stack_z_m,
        cfg=cfg,
    )
    execute_place_object(robot, place_plan, gripper=gripper, cfg=cfg)
    return place_plan


def pick_and_place_object(
    robot,
    label: str,
    pick_center_xy,
    place_center_xy,
    table_z: float,
    pick_yaw: float | None = None,
    place_yaw: float | None = None,
    pick_stack_z_m: float = 0.0,
    place_stack_z_m: float = 0.0,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
) -> tuple[ScrapeGraspPlan | CupGraspPlan, PlacePlan | CupPlacePlan]:
    """Pick an object from ``pick_center_xy`` and drop it cleanly at ``place_center_xy``."""
    grasp_plan = pick_object(
        robot,
        label,
        center_xy=pick_center_xy,
        table_z=table_z,
        yaw=pick_yaw,
        stack_z_m=pick_stack_z_m,
        gripper=gripper,
        cfg=cfg,
        close_fn=close_fn,
    )
    held_dir = grasp_plan.approach_dir if isinstance(grasp_plan, CupGraspPlan) else grasp_plan.closing_dir
    drop_plan = place_object(
        robot,
        label,
        target_center_xy=place_center_xy,
        table_z=table_z,
        target_yaw=place_yaw,
        current_closing_dir=held_dir,
        stack_z_m=place_stack_z_m,
        gripper=gripper,
        cfg=cfg,
    )
    return grasp_plan, drop_plan


# ---------------------------------------------------------------------------
# Human-readable plan printers
# ---------------------------------------------------------------------------
def print_plan(plan: ScrapeGraspPlan | CupGraspPlan | LidOnCupPlan, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> None:
    """Human-readable summary of a ScrapeGraspPlan, CupGraspPlan or LidOnCupPlan."""
    if isinstance(plan, LidOnCupPlan):
        mm = lambda T: np.round(T[:3, 3] * 1000, 1)  # noqa: E731
        print(f"Object:       lid -> on the cup  (centred grab, no scrape)")
        print(f"Lid XY:       {np.round(plan.center_xy, 4)} m   cup XY: {np.round(plan.cup_xy, 4)} m   "
              f"(table_z={plan.table_z:.4f} m)")
        print(f"Grab:         open tips {LID_GRASP_TIP_HEIGHT_M * 1000:.0f} mm above table, close to "
              f"{LID_CLOSE_PCT:g} % at {LID2_CLOSE_SPEED:g} %/s (arm rises "
              f"{plan.comp.offset_at(plan.comp.duration)[2] * 1000:.1f} mm)")
        print(f"TCP hover:    {mm(plan.T_hover)} mm")
        print(f"TCP touch:    {mm(plan.T_touch)} mm")
        print(f"TCP lift:     {mm(plan.T_lift)} mm")
        print(f"TCP over cup: {mm(plan.T_above_cup)} mm")
        print(f"TCP release:  {mm(plan.T_release)} mm   (tips {LID_RELEASE_ABOVE_RIM_M * 100:g} cm above a "
              f"{CUP_HEIGHT_M * 100:g} cm cup)")
        print(f"Then:         release both at max speed, up {LID2_UP_M * 100:g} cm, close fully, "
              f"tap down {LID2_TAP_M * 100:g} cm and back up at {LID2_TAP_SPEED:g} m/s")
        return
    if isinstance(plan, CupGraspPlan):
        print(f"Object:       {plan.label}  (horizontal side grasp)")
        print(f"Center XY:    {np.round(plan.center_xy, 4)} m   (table_z={plan.table_z:.4f} m)")
        print(f"Approach dir: {np.round(plan.approach_dir, 4)}   (closing_axis={cfg.closing_axis}, fingers horizontal)")
        print(f"Squeeze to:   {plan.squeeze_pct:.1f} %   (finger gap = {cfg.cup_squeeze_width_m * 100:.1f} cm)")
        print(f"TCP pregrasp: {np.round(plan.T_pregrasp[:3, 3] * 1000, 1)} mm")
        print(f"TCP grasp:    {np.round(plan.T_grasp[:3, 3] * 1000, 1)} mm  ({cfg.cup_overshoot_m * 100:g} cm past cup center)")
        print(f"TCP lift:     {np.round(plan.T_lift[:3, 3] * 1000, 1)} mm")
        return

    ts = np.linspace(0.0, plan.comp.duration, 401)
    off_mm = plan.comp.offset_at(ts) * 1000.0
    side = plan.comp.sideways_dir
    print(f"Object:       {plan.label}")
    print(f"Center XY:    {np.round(plan.center_xy, 4)} m   (table_z={plan.table_z:.4f} m)")
    print(f"Outward dir:  {np.round(plan.outward_dir, 4)}   (closing_axis={cfg.closing_axis})")
    print(f"Right finger: {np.round(plan.right_finger_xy, 4)} m   (fixed on table)")
    print(f"Left finger:  {np.round(plan.left_finger_xy, 4)} m   (scrapes inward)")
    print(f"TCP hover:    {np.round(plan.T_hover[:3, 3] * 1000, 1)} mm")
    print(f"TCP touch:    {np.round(plan.T_touch[:3, 3] * 1000, 1)} mm")
    print(f"Close comp:   {np.linalg.norm(off_mm[-1, :2]):.1f} mm sideways along "
          f"[{side[0]:+.2f} {side[1]:+.2f} {side[2]:+.2f}], "
          f"rises max {off_mm[:, 2].max():.1f} mm, ends {off_mm[-1, 2]:+.1f} mm "
          f"({plan.comp.duration:.2f} s at {plan.comp.speed:g} %/s)")
    print(f"TCP lift:     {np.round(plan.T_lift[:3, 3] * 1000, 1)} mm")


def print_place_plan(place_plan: PlacePlan | CupPlacePlan) -> None:
    """Human-readable summary of a PlacePlan or CupPlacePlan."""
    if isinstance(place_plan, CupPlacePlan):
        print(f"Place {place_plan.label} (wrist horizontal at all times):")
        print(f"  Target center: {np.round(place_plan.target_center_xy, 4)} m")
        print(f"  Approach dir:  {np.round(place_plan.approach_dir, 4)}")
        print(f"  TCP above:     {np.round(place_plan.T_above[:3, 3] * 1000, 1)} mm")
        print(f"  TCP release:   {np.round(place_plan.T_release[:3, 3] * 1000, 1)} mm")
        print(f"  TCP retreat:   {np.round(place_plan.T_retreat[:3, 3] * 1000, 1)} mm")
        return

    print(f"Place {place_plan.label}:")
    print(f"  Target center: {np.round(place_plan.target_center_xy, 4)} m  (offset {place_plan.center_offset_m * 100:.2f} cm)")
    print(f"  Closing dir:   {np.round(place_plan.closing_dir, 4)}")
    sweep_note = (
        f"  (lead +{place_plan.sweep_offset_m * 100:.1f} cm toward right finger -> sweeps left on descent)"
        if place_plan.sweep_offset_m > 1e-4
        else ""
    )
    print(f"  TCP above:     {np.round(place_plan.T_above[:3, 3] * 1000, 1)} mm{sweep_note}")
    print(f"  TCP release:   {np.round(place_plan.T_release[:3, 3] * 1000, 1)} mm")


# ---------------------------------------------------------------------------
# Vision selection & CLI
# ---------------------------------------------------------------------------
def _select_object(objs: list, want_label: str | None):
    if want_label:
        want = canonical_label(want_label)
        matches = [o for o in objs if canonical_label(o.label) == want]
    else:
        matches = [o for o in objs if canonical_label(o.label) in SUPPORTED_LABELS]
    if not matches:
        seen = [f"{o.label} ({o.confidence:.2f})" for o in objs]
        raise RuntimeError(f"No matching graspable object found (filter={want_label!r}, camera saw={seen})")
    return matches[0]


def pick_from_camera(
    robot,
    locator,
    gripper=None,
    label: str | None = None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
) -> ScrapeGraspPlan | CupGraspPlan:
    """Grab one live frame from ``vision.api.ObjectLocator``, select the target, and execute the grasp.

    Keep the arm parked out of the camera's view before calling this.
    """
    objs = locator.get_objects()
    target = _select_object(objs, label)
    return pick_object(robot, target, gripper=gripper, cfg=cfg, close_fn=close_fn)


def _print_detections(objs: list) -> None:
    print(f"Camera detected {len(objs)} object(s):")
    for i, o in enumerate(objs):
        x, y, z = o.position
        yaw_s = "round" if o.yaw is None else f"yaw={np.degrees(o.yaw):.0f}deg"
        relab = f"  (relabelled from {o.model_label})" if getattr(o, "relabelled", False) else ""
        print(f"  [{i}] {o.label:15s} conf={o.confidence:.2f}  pos=({x:.3f}, {y:.3f}, {z:.3f}) m  {yaw_s}{relab}")


def _cup_xy_from_args(args) -> np.ndarray:
    """Cup centre for the lid flow: ``--cup-xy``, else the coffee_cup seen by ``--camera`` / ``--from-json``."""
    if getattr(args, "cup_xy", None) is not None:
        return np.asarray(args.cup_xy, dtype=float)
    if getattr(args, "camera", None):
        from vision.api import ObjectLocator

        seg_kw = {"conf": args.conf} if args.seg == "yoloe" else None
        x0, x1, y0, y1 = args.workspace
        with ObjectLocator(args.camera, calib=args.calib, seg=args.seg, seg_kw=seg_kw,
                           workspace=((x0, x1), (y0, y1))) as locator:
            objs = locator.get_objects()
    elif getattr(args, "from_json", None):
        from vision.api import load_json

        objs = load_json(args.from_json)
    else:
        raise SystemExit("Lid flow: give the cup position with --cup-xy X Y (or --camera / --from-json)")
    _print_detections(objs)
    return np.asarray(_select_object(objs, "coffee_cup").position[:2], dtype=float)


def _load_target_from_args(args, arm_xy=None, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> ScrapeGraspPlan | CupGraspPlan | LidOnCupPlan:
    if args.object and canonical_label(args.object) == "lid":
        lid_xy = args.xy if args.xy is not None else locate_lid()  # placeholder: no lid detection yet
        return plan_lid_on_cup(lid_xy, _cup_xy_from_args(args), args.table_z, arm_xy=arm_xy, cfg=cfg)
    if args.camera:
        from vision.api import ObjectLocator

        seg_kw = {"conf": args.conf} if args.seg == "yoloe" else None
        x0, x1, y0, y1 = args.workspace
        with ObjectLocator(
            args.camera, calib=args.calib, seg=args.seg, seg_kw=seg_kw, workspace=((x0, x1), (y0, y1))
        ) as locator:
            objs = locator.get_objects()
        _print_detections(objs)
        obj = _select_object(objs, args.object)
        return plan_from_seen_object(obj, arm_xy=arm_xy, cfg=cfg)

    if args.from_json:
        from vision.api import load_json

        objs = load_json(args.from_json)
        _print_detections(objs)
        obj = _select_object(objs, args.object)
        return plan_from_seen_object(obj, arm_xy=arm_xy, cfg=cfg)

    if not args.object or args.xy is None:
        raise SystemExit("Provide --camera <spec>, --from-json <path>, or --object <name> --xy <x> <y>")
    yaw = None if args.yaw_deg is None else float(np.radians(args.yaw_deg))
    return plan_object_grasp(args.object, args.xy, args.table_z, yaw=yaw, arm_xy=arm_xy, cfg=cfg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--object", help="object label (bord/paper_plate, onderlegger/onderleggertje, serviette/paper_napkin, cup/coffee_cup, "
                        "lid = put the lid on the cup at --cup-xy)")
    p.add_argument("--xy", type=float, nargs=2, metavar=("X", "Y"), help="object center XY in robot base frame [m]")
    p.add_argument("--cup-xy", type=float, nargs=2, metavar=("X", "Y"), default=None,
                   help="lid: centre XY of the cup to put the lid on [m] (else the camera's coffee_cup)")
    p.add_argument("--place-xy", type=float, nargs=2, metavar=("X", "Y"), default=None,
                   help="optional drop center XY in robot base frame [m]")
    p.add_argument("--place-yaw-deg", type=float, default=None, help="optional drop long-axis yaw [deg] (serviette)")
    p.add_argument("--table-z", type=float, default=0.0, help="table surface z [m] (default 0.0)")
    p.add_argument("--yaw-deg", type=float, default=None, help="long-axis yaw [deg] (required for serviette)")
    p.add_argument("--from-json", type=Path, default=None, help="load SeenObject from logs/objects.json")
    p.add_argument("--camera", default=None, help="live camera spec (e.g. 'zed' or 'zed:wendyos-hackathon-device-16.local')")
    p.add_argument("--calib", default=None, help="camera calibration file (default: vision/calib/table.json)")
    p.add_argument("--seg", default="yoloe", choices=("yoloe", "background"), help="vision segmenter (default yoloe)")
    p.add_argument("--conf", type=float, default=0.25, help="YOLOE confidence threshold (default 0.25)")
    p.add_argument("--workspace", type=float, nargs=4, default=[-0.8, 0.8, -1.0, 0.8], metavar=("X0", "X1", "Y0", "Y1"),
                   help="table XY bounds in Fairino base frame [m] (default: -0.8 0.8 -1.0 0.8)")
    p.add_argument("--dry-run", action="store_true", help="print the planned poses and exit without connecting")
    p.add_argument("--hover-mm", type=float, default=0.0,
                   help="extra mm above table_z for touch/release pose (first test on real arm: 20)")
    p.add_argument("--closing-axis", default="-x", choices=tuple(CLOSING_AXES),
                   help="tool-frame axis from left finger to right finger (default -x, verified 2026-12-03 15:17)")
    p.add_argument("--ip", default="192.168.58.2", help="Fairino controller IP (default 192.168.58.2)")
    p.add_argument("--sim", action="store_true", help="run on the simulated Fairino FR3")
    p.add_argument("--viewer", action="store_true", help="with --sim: show the MuJoCo viewer")
    p.add_argument("--no-gripper", action="store_true", help="skip connecting to the Halberd BLE gripper")
    p.add_argument("--gripper-name", default="MEGAGRIPPER", help="Halberd BLE name (default MEGAGRIPPER)")
    p.add_argument("--speed", type=int, default=30, help="Fairino global speed override %% (default 30, 1..100)")
    p.add_argument("--joint-speed", type=float, default=0.3, help="MoveJ speed [rad/s] (default 0.3)")
    p.add_argument("--linear-speed", type=float, default=0.02, help="MoveL speed [m/s] (default 0.02)")
    p.add_argument("--finger-speed", type=float, default=150.0, help="finger speed [%%/s] (default 150)")
    p.add_argument("--finger-delay", type=float, default=0.068, help="BLE + servo start delay [s] (default 0.068)")
    p.add_argument("--arm-lag", type=float, default=0.116, help="arm ServoCart lag [s] (default 0.116)")
    p.add_argument("--period", type=float, default=0.008, help="ServoCart period [s] (default 0.008)")
    args = p.parse_args()

    cfg = ScrapeGraspConfig(
        surface_z_offset_m=args.hover_mm / 1000.0,
        closing_axis=args.closing_axis,
        joint_speed=args.joint_speed,
        linear_speed=args.linear_speed,
        finger_speed=args.finger_speed,
        finger_delay=args.finger_delay,
        arm_lag=args.arm_lag,
        period=args.period,
        camera_xy=default_camera_xy(args.calib),
    )

    if args.dry_run:
        plan = _load_target_from_args(args, arm_xy=None, cfg=cfg)
        print_plan(plan, cfg)
        if args.place_xy is not None and not isinstance(plan, LidOnCupPlan):
            place_yaw = None if args.place_yaw_deg is None else float(np.radians(args.place_yaw_deg))
            held_dir = plan.approach_dir if isinstance(plan, CupGraspPlan) else plan.closing_dir
            drop = plan_place_object(
                plan.label, args.place_xy, plan.table_z,
                target_yaw=place_yaw, current_closing_dir=held_dir, cfg=cfg,
            )
            print()
            print_place_plan(drop)
        return

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_check import confirm, connect, print_status, read_status
    from fairino_finger_close import armed, preflight, save_log

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        st = read_status(sdk)
        print_status(st)

        arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
        plan = _load_target_from_args(args, arm_xy=arm_xy, cfg=cfg)
        plan, q_first, issues = resolve_plan_reachability(robot, plan, cfg)
        print()
        print_plan(plan, cfg)

        drop_plan = None
        if args.place_xy is not None and not isinstance(plan, LidOnCupPlan):
            place_yaw = None if args.place_yaw_deg is None else float(np.radians(args.place_yaw_deg))
            held_dir = plan.approach_dir if isinstance(plan, CupGraspPlan) else plan.closing_dir
            drop_plan = plan_place_object(
                plan.label, args.place_xy, plan.table_z,
                target_yaw=place_yaw, current_closing_dir=held_dir, cfg=cfg,
            )
            print()
            print_place_plan(drop_plan)

        q_place_above = None
        if drop_plan is not None:
            q_place_above, place_issues = check_place_reachability(robot, drop_plan, q_seed=q_first)
            issues += place_issues
        issues += preflight(robot, st)
        if issues:
            print("\nNOT moving, because:")
            for issue in issues:
                print("  -", issue)
            return

        first_jump = float(np.degrees(np.abs(q_first - robot.get_joint_configuration())).max()) if q_first is not None else 0.0
        kind = ("horizontal cup grasp" if isinstance(plan, CupGraspPlan)
                else "lid onto the cup (grab, carry, release, up, close, tap)" if isinstance(plan, LidOnCupPlan)
                else "compensated scrape grasp")
        print(f"\nAbout to: set speed {args.speed}%, automatic mode, move to {plan.label} "
              f"(biggest joint change {first_jump:.0f} deg), run {kind}"
              + (", then bring and drop at --place-xy." if drop_plan
                 else "." if isinstance(plan, LidOnCupPlan) else " and lift."))
        print("Area clear? E-stop in hand? Ctrl+C stops.")
        if not confirm(args):
            print("Aborted, nothing was sent.")
            return

        gripper = None
        tracker = None
        log: list[tuple] = []
        try:
            if not args.no_gripper:
                from robot.gripper_node import connect_gripper

                gripper = connect_gripper(args.gripper_name, sim=args.sim)
                print(f"gripper {args.gripper_name}: left {gripper.left:.0f} %, right {gripper.right:.0f} %")

            close_fn = None
            if args.sim and gripper is None and isinstance(plan, (ScrapeGraspPlan, LidOnCupPlan)):
                def _sim_close(r, g, pl):
                    _wait_move(
                        r.move_linear_to_tcp_pose(pl.comp.pose_at(pl.comp.duration), linear_speed=cfg.linear_speed),
                        "sim_close",
                        cfg.move_timeout_s,
                    )
                close_fn = _sim_close

            on_grasped = None
            on_released = None
            if isinstance(plan, LidOnCupPlan):
                from tasks.motion_executor import ObjectPose, SceneObjectTracker

                tracker = SceneObjectTracker(robot, plan.table_z)
                lid_pose = ObjectPose(float(plan.center_xy[0]), float(plan.center_xy[1]))
                cup_pose = ObjectPose(float(plan.cup_xy[0]), float(plan.cup_xy[1]))
                tracker.set_all_resting({"lid": lid_pose, "coffee_cup": cup_pose})
                on_grasped = lambda: tracker.attach("lid", lid_pose)  # noqa: E731
                on_released = lambda: tracker.detach("lid", cup_pose, stack_z_m=CUP_HEIGHT_M)  # noqa: E731

            with armed(sdk, args.speed, gripper):
                if isinstance(plan, LidOnCupPlan):
                    log = execute_lid_on_cup(
                        robot, plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_hover=q_first,
                        on_grasped=on_grasped, on_released=on_released,
                    )
                else:
                    log = execute_grasp(robot, plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_first=q_first)
                    if drop_plan is not None:
                        execute_place_object(robot, drop_plan, gripper=gripper, cfg=cfg, q_above=q_place_above)
            print("Done.")
        except KeyboardInterrupt:
            print("Stopped by Ctrl+C.")
        finally:
            if tracker is not None:
                tracker.close()
            if log:
                save_log(log, args)
            if gripper is not None:
                gripper.disconnect()


if __name__ == "__main__":
    main()
