"""2D obstacle-aware approach ranking for Fairino FR3 flat scrapes and horizontal cup grasps.

Scores candidate approach directions against sibling table objects so:
  - Flat scrape grasps never drop the open left scraping finger onto a neighbouring object.
  - Horizontal coffee-cup approaches never sweep the wrist/fingers through an obstructing object.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from tasks.hard_code_per_object import (
    BORD_DIAMETER_M,
    CUP_DIAMETER_TOP_M,
    LID_DIAMETER_M,
    ONDERLEGGER_DIAMETER_M,
    SERVIETTE_LENGTH_M,
    SERVIETTE_WIDTH_M,
    ScrapeGraspConfig,
    canonical_label,
    is_plate_on_onderlegger_xy,
    object_half_extent_m,
    round_scrape_outward_candidates,
)

OBJECT_HEIGHTS_M: dict[str, float] = {
    "onderleggertje": 0.002,
    "paper_plate": 0.020,
    "paper_napkin": 0.004,
    "coffee_cup": 0.110,
    "lid": 0.012,
}


@dataclass(frozen=True)
class TableObstacle:
    label: str
    xy: np.ndarray  # (2,) [m]
    yaw: float | None = None


def point_clearance_to_obstacle(pt_xy: np.ndarray, obs: TableObstacle) -> float:
    """Signed Euclidean distance [m] from 2D point ``pt_xy`` to ``obs`` footprint (< 0 = inside)."""
    p = np.asarray(pt_xy, dtype=float).reshape(2)
    c = np.asarray(obs.xy, dtype=float).reshape(2)
    canon = canonical_label(obs.label)
    if canon == "paper_napkin":
        a = 0.0 if obs.yaw is None else float(obs.yaw)
        d = p - c
        ca, sa = np.cos(-a), np.sin(-a)
        lx = ca * d[0] - sa * d[1]
        ly = sa * d[0] + ca * d[1]
        hx, hy = 0.5 * SERVIETTE_LENGTH_M, 0.5 * SERVIETTE_WIDTH_M
        dx = abs(lx) - hx
        dy = abs(ly) - hy
        if dx <= 0.0 and dy <= 0.0:
            return float(max(dx, dy))
        return float(np.hypot(max(dx, 0.0), max(dy, 0.0)))

    diam = {
        "onderleggertje": ONDERLEGGER_DIAMETER_M,
        "paper_plate": BORD_DIAMETER_M,
        "coffee_cup": CUP_DIAMETER_TOP_M,
        "lid": LID_DIAMETER_M,
    }.get(canon, 0.08)
    return float(np.linalg.norm(p - c) - 0.5 * diam)


def _segment_min_clearance(p0: np.ndarray, p1: np.ndarray, obs: TableObstacle, samples: int = 9) -> float:
    ts = np.linspace(0.0, 1.0, samples)
    return min(point_clearance_to_obstacle((1.0 - t) * p0 + t * p1, obs) for t in ts)


def obstacles_from_poses(poses: Mapping[str, object] | None, *, exclude_label: str | None = None) -> list[TableObstacle]:
    """Convert a ``dict[label, ObjectPose]`` into a list of ``TableObstacle`` excluding ``exclude_label``."""
    if not poses:
        return []
    excl = canonical_label(exclude_label) if exclude_label else None
    out: list[TableObstacle] = []
    for lbl, pose in poses.items():
        try:
            canon = canonical_label(lbl)
        except ValueError:
            continue
        if canon == excl:
            continue
        xy = np.asarray(getattr(pose, "xy", pose), dtype=float).reshape(2)
        out.append(TableObstacle(label=canon, xy=xy, yaw=getattr(pose, "yaw", None)))
    return out


def scrape_clearance_m(
    label: str,
    center_xy: np.ndarray,
    outward_dir: np.ndarray,
    obstacles: list[TableObstacle],
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> float:
    """Minimum clearance [m] of the open left scraping finger zone from all sibling objects."""
    if not obstacles:
        return 1.0
    canon = canonical_label(label)
    c_xy = np.asarray(center_xy, dtype=float).reshape(2)
    u = np.asarray(outward_dir, dtype=float).reshape(2)
    u = u / max(float(np.linalg.norm(u)), 1e-9)

    half_ext = object_half_extent_m(canon)
    right_xy = c_xy + (half_ext - cfg.right_finger_inset_m) * u
    left_xy = right_xy + cfg.open_finger_span_m * u
    mid_xy = 0.5 * (right_xy + left_xy)

    min_clr = 1.0
    for obs in obstacles:
        # Plate sitting on top of onderleggertje: don't treat the doily under the plate as blocking
        if canon == "paper_plate" and obs.label == "onderleggertje" and is_plate_on_onderlegger_xy(c_xy, obs.xy):
            continue
        clr = min(
            point_clearance_to_obstacle(left_xy, obs) - 0.015,
            point_clearance_to_obstacle(mid_xy, obs) - 0.010,
        )
        if clr < min_clr:
            min_clr = clr
    return float(min_clr)


def cup_approach_clearance_m(
    center_xy: np.ndarray,
    approach_dir: np.ndarray,
    obstacles: list[TableObstacle],
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> float:
    """Minimum horizontal clearance [m] along the cup pregrasp -> grasp sweep corridor."""
    if not obstacles:
        return 1.0
    c_xy = np.asarray(center_xy, dtype=float).reshape(2)
    a = np.asarray(approach_dir, dtype=float).reshape(2)
    a = a / max(float(np.linalg.norm(a)), 1e-9)

    p_start = c_xy - (cfg.cup_approach_standoff_m + 0.04) * a
    p_end = c_xy + cfg.cup_overshoot_m * a

    min_clr = 1.0
    for obs in obstacles:
        h = OBJECT_HEIGHTS_M.get(obs.label, 0.02)
        # Tall objects (other cups/bottles) directly block the horizontal wrist corridor;
        # flat objects sit below 10 cm but still receive a small preference margin.
        half_w = 0.055 if h >= 0.04 else 0.020
        clr = _segment_min_clearance(p_start, p_end, obs) - half_w
        if h < 0.04:
            clr += 0.03  # softly prefer clear space without falsely rejecting valid passes over flat doilies
        if clr < min_clr:
            min_clr = clr
    return float(min_clr)


def rank_cup_approach_dirs(
    center_xy: np.ndarray,
    preferred_dirs: list[np.ndarray],
    obstacles: list[TableObstacle],
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> list[np.ndarray]:
    """Return candidate horizontal cup approach directions sorted: collision-free & max clearance first."""
    scored: list[tuple[int, float, int, np.ndarray]] = []
    for idx, d in enumerate(preferred_dirs):
        v = np.asarray(d, dtype=float).reshape(2)
        n = float(np.linalg.norm(v))
        if n < 1e-6:
            continue
        u = v / n
        clr = cup_approach_clearance_m(center_xy, u, obstacles, cfg)
        clear_bucket = 0 if clr >= 0.015 else 1
        # Within clearly-free directions preserve ergonomic priority order; among tight ones prefer max clearance.
        tie = float(idx) if clear_bucket == 0 else -clr
        scored.append((clear_bucket, tie, idx, u))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in scored]


def rank_scrape_outward_dirs(
    label: str,
    center_xy: np.ndarray,
    yaw: float | None,
    arm_xy: np.ndarray | None,
    obstacles: list[TableObstacle],
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> list[np.ndarray]:
    """Return candidate outward scrape directions sorted: obstacle-free first, closest to arm next."""
    canon = canonical_label(label)
    c_xy = np.asarray(center_xy, dtype=float).reshape(2)
    pref = np.array([-1.0, 0.0], dtype=float)
    if arm_xy is not None:
        v = np.asarray(arm_xy, dtype=float).reshape(2) - c_xy
        if float(np.linalg.norm(v)) > 1e-6:
            pref = v / float(np.linalg.norm(v))

    if canon == "paper_napkin":
        if yaw is None:
            return []
        long_dir = np.array([np.cos(float(yaw)), np.sin(float(yaw))], dtype=float)
        cands = [long_dir, -long_dir]
        if float(np.dot(cands[1], pref)) > float(np.dot(cands[0], pref)):
            cands = [cands[1], cands[0]]
    else:
        cam_cands = round_scrape_outward_candidates(c_xy, arm_xy=arm_xy, camera_xy=cfg.camera_xy)
        if cfg.camera_xy is not None and len(cam_cands) >= 2:
            # Prefer the two sides perpendicular to the camera ray (fingers ⊥ camera ray) first,
            # then fall back to nearby angles only if both perpendicular sides are obstructed.
            base_ang = float(np.arctan2(cam_cands[0][1], cam_cands[0][0]))
            offsets_deg = (0, 180, 30, -30, 150, -150, 60, -60, 120, -120, 90, -90)
        else:
            # No camera calibration: 12 candidate angles every 30 deg starting from arm-facing vector
            base_ang = float(np.arctan2(pref[1], pref[0]))
            offsets_deg = (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)
        cands = [
            np.array([np.cos(base_ang + np.radians(deg)), np.sin(base_ang + np.radians(deg))], dtype=float)
            for deg in offsets_deg
        ]

    scored: list[tuple[int, float, int, np.ndarray]] = []
    for idx, u in enumerate(cands):
        clr = scrape_clearance_m(canon, c_xy, u, obstacles, cfg)
        clear_bucket = 0 if clr >= 0.015 else 1
        tie = float(idx) if clear_bucket == 0 else -clr
        scored.append((clear_bucket, tie, idx, u))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in scored]
