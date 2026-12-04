"""Simulated table objects, kinematic grasp/carry tracking, and vision mock for Fairino FR3.

Bridges the simulator (``sim/fairino/`` + G.R.I.P. UI) and the vision interface (``vision/api.py``):
  * Spawns challenge objects (``onderleggertje``, ``paper_plate``, ``paper_napkin``, ``coffee_cup``)
    with their real measured dimensions on the calibrated Fairino table (``table_z`` from
    ``poses/touch2.json``).
  * Tracks live grasp attachment and release from actual arm TCP poses + ``FakeHalberdFingers``
    opening percentages (using ``ParallelogramFinger`` linkage geometry and ``closing_axis="-x"``),
    so objects physically lift, rotate, translate, stack, and settle on the table when the control
    flow moves them — and stay put if the arm misses or fails to close.
  * Produces ``vision.api.SeenObject`` instances (via ``SeenObject.from_detection``) and writes
    ``logs/objects.json`` in exact schema 1, plus synthetic RGB-D overhead frames for
    ``open_camera("sim")`` / ``scripts/locate_objects.py --camera sim``.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from robot.transforms import wrap_half_turn
from tasks.finger_compensation import ParallelogramFinger
from vision.api import LABELS, SeenObject, save_json
from vision.detect import Detection

REPO_ROOT = Path(__file__).resolve().parents[2]
SCENE_ENV = "GETAGRIP_SIM_SCENE"
DEFAULT_SCENE_FILE = REPO_ROOT / "logs" / "sim_scene.json"
DEFAULT_OBJECTS_JSON = REPO_ROOT / "logs" / "objects.json"


@dataclass(frozen=True)
class SimObjectSpec:
    label: str
    shape: str  # "cylinder" | "box"
    length: float  # [m]
    width: float  # [m]
    height: float  # [m]
    is_round: bool
    rgba: tuple[float, float, float, float]
    bgr: tuple[int, int, int]
    bottom_diameter: float | None = None  # [m] for tapered cup rendering


# Exact measured dimensions matching tasks/hard_code_per_object.py & vision/locate.py PROTOTYPES
SIM_OBJECT_SPECS: dict[str, SimObjectSpec] = {
    "onderleggertje": SimObjectSpec(
        label="onderleggertje",
        shape="cylinder",
        length=0.188,
        width=0.188,
        height=0.002,
        is_round=True,
        rgba=(0.96, 0.96, 0.94, 1.0),
        bgr=(242, 245, 245),
    ),
    "paper_plate": SimObjectSpec(
        label="paper_plate",
        shape="cylinder",
        length=0.181,
        width=0.181,
        height=0.020,
        is_round=True,
        rgba=(0.80, 0.63, 0.43, 1.0),
        bgr=(110, 160, 204),
    ),
    "paper_napkin": SimObjectSpec(
        label="paper_napkin",
        shape="box",
        length=0.197,
        width=0.103,
        height=0.004,
        is_round=False,
        rgba=(0.96, 0.90, 0.72, 1.0),
        bgr=(184, 230, 245),
    ),
    "coffee_cup": SimObjectSpec(
        label="coffee_cup",
        shape="cylinder",
        length=0.070,
        width=0.070,
        height=0.110,
        is_round=True,
        rgba=(0.22, 0.78, 0.96, 1.0),
        bgr=(245, 210, 90),
        bottom_diameter=0.047,
    ),
    "lid": SimObjectSpec(
        label="lid",
        shape="cylinder",
        length=0.075,
        width=0.075,
        height=0.012,
        is_round=True,
        rgba=(0.94, 0.96, 1.0, 1.0),
        bgr=(245, 240, 235),
    ),
}

LABEL_ALIASES: dict[str, str] = {
    "bord": "paper_plate",
    "plate": "paper_plate",
    "paper_plate": "paper_plate",
    "onderlegger": "onderleggertje",
    "doily": "onderleggertje",
    "onderleggertje": "onderleggertje",
    "serviette": "paper_napkin",
    "napkin": "paper_napkin",
    "paper_napkin": "paper_napkin",
    "cup": "coffee_cup",
    "coffee_cup": "coffee_cup",
    "lid": "lid",
    "deksel": "lid",
}

# Non-overlapping scattered start layout on the Fairino table (away from TABLE_SETTING_TARGETS)
DEFAULT_DEMO_SPAWNS: tuple[tuple[str, float, float, float | None], ...] = (
    ("onderleggertje", -0.24, -0.36, None),
    ("paper_plate", -0.22, -0.56, None),
    ("paper_napkin", -0.08, -0.20, 0.35),
    ("coffee_cup", -0.08, -0.45, None),
)


def resolve_label(label: str) -> str:
    key = label.strip().lower()
    if key not in LABEL_ALIASES:
        raise ValueError(f"Unknown simulated object {label!r}; choose from {list(LABELS)}")
    return LABEL_ALIASES[key]


_cached_table_z: float | None = None


def default_table_z() -> float:
    """Calibrated Fairino table height [m] from poses/touch2.json FK (~-0.0703 m)."""
    global _cached_table_z
    if _cached_table_z is not None:
        return _cached_table_z
    touch = REPO_ROOT / "poses" / "touch2.json"
    if touch.exists():
        try:
            from sim.fairino.model import Kinematics

            q_deg = json.loads(touch.read_text())["joints_deg"][0]
            _cached_table_z = float(Kinematics().fk(q_deg, "tcp")[2, 3])
            return _cached_table_z
        except Exception:
            pass
    _cached_table_z = -0.0703
    return _cached_table_z


def scene_file_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    env = os.environ.get(SCENE_ENV)
    return Path(env) if env else DEFAULT_SCENE_FILE


def make_footprint(label: str, x: float, y: float, yaw: float | None = None) -> np.ndarray:
    """2D convex outline (Nx2, [m]) on the table in robot_base frame."""
    spec = SIM_OBJECT_SPECS[resolve_label(label)]
    c = np.array([float(x), float(y)], dtype=float)
    if spec.is_round:
        angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        r = 0.5 * spec.length
        return c + r * np.column_stack([np.cos(angles), np.sin(angles)])
    a = 0.0 if yaw is None else float(yaw)
    hx, hy = 0.5 * spec.length, 0.5 * spec.width
    corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=float)
    cs, sn = np.cos(a), np.sin(a)
    rot = np.array([[cs, -sn], [sn, cs]], dtype=float)
    return c + corners @ rot.T


def upright_top_pose(x: float, y: float, z_top: float, yaw: float | None = None) -> np.ndarray:
    a = 0.0 if yaw is None else float(yaw)
    T = np.eye(4, dtype=float)
    T[:3, :3] = [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [float(x), float(y), float(z_top)]
    return T


@dataclass
class SimObject:
    id: str
    label: str
    T_base_obj: np.ndarray  # 4x4 pose of TOP-surface centre in robot_base [m]
    yaw: float | None  # None for round objects, [-pi/2, pi/2) for rectangular
    visual_yaw: float  # [rad] continuous yaw for 3D rendering
    table_z: float
    confidence: float = 0.96
    held: bool = False

    @property
    def spec(self) -> SimObjectSpec:
        return SIM_OBJECT_SPECS[self.label]

    @property
    def center_xyz(self) -> np.ndarray:
        """Geometric body centre (halfway between bottom and top along object Z) [m]."""
        return self.T_base_obj[:3, 3] - 0.5 * self.spec.height * self.T_base_obj[:3, 2]

    @property
    def bottom_xyz(self) -> np.ndarray:
        """Bottom-surface centre [m] (matches OBJECT_MESH_SPECS local z=0 in Three.js)."""
        return self.T_base_obj[:3, 3] - self.spec.height * self.T_base_obj[:3, 2]

    @property
    def quat_wxyz(self) -> list[float]:
        q_xyzw = Rotation.from_matrix(self.T_base_obj[:3, :3]).as_quat()
        return [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]

    def to_detection(self) -> Detection:
        """Construct a vision.detect.Detection matching vision.locate.Locator output."""
        spec = self.spec
        x, y, z_top = (float(v) for v in self.T_base_obj[:3, 3])
        fp = make_footprint(self.label, x, y, self.visual_yaw)
        area = np.pi * (0.5 * spec.length) ** 2 if spec.is_round else spec.length * spec.width
        circ = 0.92 if spec.is_round else float(4.0 * np.pi * area / (2.0 * (spec.length + spec.width)) ** 2)
        a_long = 0.0 if spec.is_round else float(wrap_half_turn(self.visual_yaw))
        closing_yaw = float(wrap_half_turn(a_long + np.pi / 2.0))
        h_above_table = max(0.001, z_top - float(self.table_z))
        # Pixel fields populated for vision.locate.draw() compatibility
        det = Detection(
            label=self.label,
            center_px=(0.0, 0.0),
            angle_px=a_long,
            size_px=(0.0, 0.0),
            area_px=area * 1e6,
            contour=np.zeros((4, 1, 2), dtype=np.int32),
            score=float(self.confidence),
            xy=(x, y),
            length=spec.length,
            width=spec.width,
            closing_yaw=closing_yaw,
            height=h_above_table,
            polygon=fp,
            area_m2=float(area),
            circularity=circ,
        )
        det.model_label = self.label
        det.depth_coverage = 1.0
        return det

    def to_seen_object(self, stamp: float | None = None) -> SeenObject:
        """Convert into vision.api.SeenObject via the exact SeenObject.from_detection path."""
        ts = time.time() if stamp is None else float(stamp)
        det = self.to_detection()
        return SeenObject.from_detection(det, float(self.table_z), ts)

    def to_scene_dict(self) -> dict:
        x, y, z = (float(v) for v in self.T_base_obj[:3, 3])
        c_xyz = self.center_xyz
        spec = self.spec
        return {
            "id": self.id,
            "label": self.label,
            "x": round(x, 5),
            "y": round(y, 5),
            "z_top": round(z, 5),
            "center": [round(float(c_xyz[0]), 5), round(float(c_xyz[1]), 5), round(float(c_xyz[2]), 5)],
            "quat": [round(v, 6) for v in self.quat_wxyz],
            "yaw": None if self.yaw is None else round(float(self.yaw), 5),
            "visual_yaw": round(float(self.visual_yaw), 5),
            "table_z": round(float(self.table_z), 5),
            "confidence": round(float(self.confidence), 3),
            "held": bool(self.held),
            "shape": spec.shape,
            "size": [spec.length, spec.width, spec.height],
            "bottom_diameter": spec.bottom_diameter,
            "rgba": list(spec.rgba),
            "T_base_obj": np.round(self.T_base_obj, 6).tolist(),
        }

    @classmethod
    def from_scene_dict(cls, d: dict) -> "SimObject":
        lbl = resolve_label(d["label"])
        spec = SIM_OBJECT_SPECS[lbl]
        yaw = None if spec.is_round else (None if d.get("yaw") is None else float(wrap_half_turn(float(d["yaw"]))))
        if not spec.is_round and yaw is None:
            yaw = 0.0
        vis_yaw = float(d.get("visual_yaw", 0.0 if yaw is None else yaw))
        table_z = float(d.get("table_z", default_table_z()))
        if "T_base_obj" in d:
            T = np.asarray(d["T_base_obj"], dtype=float)
        else:
            z_top = float(d.get("z_top", table_z + spec.height))
            T = upright_top_pose(float(d["x"]), float(d["y"]), z_top, vis_yaw)
        return cls(
            id=str(d["id"]),
            label=lbl,
            T_base_obj=T,
            yaw=yaw,
            visual_yaw=vis_yaw,
            table_z=table_z,
            confidence=float(d.get("confidence", 0.96)),
            held=bool(d.get("held", False)),
        )


# ---------------------------------------------------------------------------
# Disk persistence + vision JSON sync
# ---------------------------------------------------------------------------
_io_lock = threading.RLock()


def _resting_z_top(
    spec: SimObjectSpec,
    x: float,
    y: float,
    table_z: float,
    others: list[SimObject],
    exclude_id: str | None = None,
) -> float:
    """Compute top-surface Z [m] when resting at (x, y), stacking on flat objects (and cup rim for lid)."""
    base_z = float(table_z)
    pt = (float(x), float(y))
    for o in others:
        if o.id == exclude_id or o.held:
            continue
        if o.label == "coffee_cup" and spec.label != "lid":
            continue
        ox, oy, oz_top = (float(v) for v in o.T_base_obj[:3, 3])
        fp = make_footprint(o.label, ox, oy, o.visual_yaw)
        if cv2.pointPolygonTest(fp.astype(np.float32), pt, False) >= 0:
            base_z = max(base_z, oz_top)
    return base_z + spec.height


def load_sim_objects(path: str | Path | None = None) -> list[SimObject]:
    p = scene_file_path(path)
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text())
        return [SimObject.from_scene_dict(item) for item in raw.get("objects", [])]
    except Exception:
        return []


def save_sim_objects(
    objs: list[SimObject],
    path: str | Path | None = None,
    *,
    sync_vision_json: bool = True,
    objects_json_path: str | Path | None = None,
) -> float:
    """Atomically write sim_scene.json (+ logs/objects.json for unheld table objects). Returns mtime."""
    p = scene_file_path(path)
    with _io_lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": 1,
            "stamp": time.time(),
            "table_z": default_table_z(),
            "objects": [o.to_scene_dict() for o in objs],
        }
        tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(p)
        mtime = p.stat().st_mtime

        if sync_vision_json:
            out_json = Path(objects_json_path) if objects_json_path is not None else (
                p.with_name("objects.json") if os.environ.get(SCENE_ENV) else DEFAULT_OBJECTS_JSON
            )
            now = time.time()
            seen = [o.to_seen_object(stamp=now) for o in objs if not o.held]
            save_json(seen, out_json)
    return mtime


def _next_id(label: str, existing: list[SimObject]) -> str:
    used = {o.id for o in existing}
    idx = 1
    while f"{label}_{idx}" in used:
        idx += 1
    return f"{label}_{idx}"


def spawn_sim_object(
    label: str,
    x: float,
    y: float,
    yaw: float | None = None,
    *,
    table_z: float | None = None,
    confidence: float = 0.96,
    replace_label: bool = True,
    path: str | Path | None = None,
) -> SimObject:
    """Spawn (or reposition if ``replace_label=True``) a challenge object on the simulated table."""
    canon = resolve_label(label)
    spec = SIM_OBJECT_SPECS[canon]
    tz = default_table_z() if table_z is None else float(table_z)
    with _io_lock:
        objs = load_sim_objects(path)
        if replace_label:
            objs = [o for o in objs if o.label != canon]
        if spec.is_round:
            norm_yaw = None
            vis_yaw = 0.0 if yaw is None else float(yaw)
        else:
            norm_yaw = float(wrap_half_turn(0.0 if yaw is None else float(yaw)))
            vis_yaw = norm_yaw
        oid = _next_id(canon, objs)
        z_top = _resting_z_top(spec, float(x), float(y), tz, objs, exclude_id=oid)
        obj = SimObject(
            id=oid,
            label=canon,
            T_base_obj=upright_top_pose(float(x), float(y), z_top, vis_yaw),
            yaw=norm_yaw,
            visual_yaw=vis_yaw,
            table_z=tz,
            confidence=float(confidence),
            held=False,
        )
        objs.append(obj)
        save_sim_objects(objs, path)
    _notify_telemetry(objs)
    return obj


def spawn_demo_set(
    *,
    scatter: bool = False,
    seed: int | None = None,
    table_z: float | None = None,
    path: str | Path | None = None,
) -> list[SimObject]:
    """Spawn all four challenge objects on the Fairino table (fixed preset or random non-overlapping scatter)."""
    tz = default_table_z() if table_z is None else float(table_z)
    if not scatter:
        spawns = list(DEFAULT_DEMO_SPAWNS)
    else:
        rng = np.random.default_rng(seed)
        # Keep inside comfortable Fairino reach and away from TABLE_SETTING_TARGETS
        candidates: list[tuple[str, float, float, float | None]] = []
        placed_xyr: list[tuple[float, float, float]] = []
        for lbl in ("onderleggertje", "paper_plate", "paper_napkin", "coffee_cup"):
            spec = SIM_OBJECT_SPECS[lbl]
            rad = 0.5 * spec.length
            for _ in range(200):
                # Left or right half of the front table (-Y), reachable by both scrape and side cup grasps
                side = -1.0 if rng.random() < 0.5 else 1.0
                x = float(side * rng.uniform(0.18, 0.32))
                y = float(rng.uniform(-0.56, -0.30))
                if np.hypot(x, y) > 0.62 or np.hypot(x, y) < 0.34:
                    continue
                if any(np.hypot(x - px, y - py) < (rad + pr + 0.03) for px, py, pr in placed_xyr):
                    continue
                yaw = None if spec.is_round else float(rng.uniform(-np.pi / 2, np.pi / 2))
                placed_xyr.append((x, y, rad))
                candidates.append((lbl, x, y, yaw))
                break
            else:
                # Fallback to deterministic slot
                fb = dict((l, (fx, fy, fyaw)) for l, fx, fy, fyaw in DEFAULT_DEMO_SPAWNS)[lbl]
                candidates.append((lbl, fb[0], fb[1], fb[2]))
        spawns = candidates

    objs: list[SimObject] = []
    for lbl, x, y, yaw in spawns:
        spec = SIM_OBJECT_SPECS[lbl]
        norm_yaw = None if spec.is_round else float(wrap_half_turn(0.0 if yaw is None else yaw))
        vis_yaw = 0.0 if norm_yaw is None else norm_yaw
        oid = _next_id(lbl, objs)
        z_top = _resting_z_top(spec, x, y, tz, objs, exclude_id=oid)
        objs.append(
            SimObject(
                id=oid,
                label=lbl,
                T_base_obj=upright_top_pose(x, y, z_top, vis_yaw),
                yaw=norm_yaw,
                visual_yaw=vis_yaw,
                table_z=tz,
                confidence=0.96,
                held=False,
            )
        )
    save_sim_objects(objs, path)
    _notify_telemetry(objs)
    return objs


def spawn_barista_set(
    path: str | Path | None = None,
    *,
    lid_xy: tuple[float, float] = (0.05, -0.32),
    cup_xy: tuple[float, float] = (0.14, -0.44),
) -> list[SimObject]:
    """Spawn all 4 standard objects plus a cup ``lid`` positioned within both horizontal-cup and lid-on-cup IK."""
    objs = spawn_demo_set(path=path, scatter=False)
    spawn_sim_object("coffee_cup", cup_xy[0], cup_xy[1], path=path, replace_label=True)
    spawn_sim_object("lid", lid_xy[0], lid_xy[1], path=path, replace_label=True)
    return load_sim_objects(path)


def remove_sim_object(id_or_label: str, path: str | Path | None = None) -> list[SimObject]:
    with _io_lock:
        objs = load_sim_objects(path)
        canon = LABEL_ALIASES.get(id_or_label.strip().lower())
        kept = [o for o in objs if o.id != id_or_label and o.label != canon]
        save_sim_objects(kept, path)
    _notify_telemetry(kept)
    return kept


def clear_sim_objects(path: str | Path | None = None) -> None:
    save_sim_objects([], path)
    _notify_telemetry([])


def get_sim_seen_objects(
    path: str | Path | None = None,
    *,
    labels: tuple[str, ...] | None = None,
    workspace: tuple[tuple[float, float], tuple[float, float]] | None = None,
    min_confidence: float = 0.0,
) -> list[SeenObject]:
    """Return current unheld table objects as ``list[SeenObject]`` (most-confident first), matching ``ObjectLocator``."""
    now = time.time()
    objs = [o for o in load_sim_objects(path) if not o.held]
    seen = [o.to_seen_object(stamp=now) for o in objs if o.confidence >= min_confidence]
    if workspace is not None:
        (x0, x1), (y0, y1) = workspace
        seen = [s for s in seen if x0 <= s.position[0] <= x1 and y0 <= s.position[1] <= y1]
    if labels is not None:
        seen = [s for s in seen if s.label in labels]
    return sorted(seen, key=lambda s: -s.confidence)


def to_ui_objects_dict(objs: list[SimObject]) -> dict[str, dict]:
    """Format ``SimObject`` list into the ``dict[id, spec]`` schema consumed by ``ui/server.py`` & ``app.js``."""
    from tasks.motion_executor import OBJECT_MESH_SPECS

    counts: dict[str, int] = {}
    for o in objs:
        counts[o.label] = counts.get(o.label, 0) + 1
    out: dict[str, dict] = {}
    for o in objs:
        mesh_spec = OBJECT_MESH_SPECS.get(o.label)
        if mesh_spec is None:
            continue
        key = o.label if counts[o.label] == 1 else o.id
        bot = o.bottom_xyz
        out[key] = {
            **mesh_spec,
            "id": o.id,
            "label": o.label,
            "pos": [round(float(v), 5) for v in bot],
            "quat": [round(float(v), 5) for v in o.quat_wxyz],
            "x": round(float(o.T_base_obj[0, 3]), 5),
            "y": round(float(o.T_base_obj[1, 3]), 5),
            "yaw": o.yaw,
            "held": bool(o.held),
        }
    return out


def _notify_telemetry(objs: list[SimObject]) -> None:
    try:
        from ui.telemetry import send

        send({"objects": to_ui_objects_dict(objs)})
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Live process-local finger state + kinematic grasp tracker for FakeFairinoRPC
# ---------------------------------------------------------------------------
_finger_lock = threading.Lock()
_sim_fingers = {"left": 0.0, "right": 0.0, "updated": False}


def set_sim_fingers(left_pct: float, right_pct: float) -> None:
    with _finger_lock:
        _sim_fingers["left"] = float(left_pct)
        _sim_fingers["right"] = float(right_pct)
        _sim_fingers["updated"] = True


def get_sim_fingers() -> tuple[float, float, bool]:
    with _finger_lock:
        return _sim_fingers["left"], _sim_fingers["right"], _sim_fingers["updated"]


class SimGraspTracker:
    """Tracks spawned objects inside ``FakeFairinoRPC`` and attaches/releases them as the gripper closes/opens."""

    def __init__(self, path: str | Path | None = None, closing_axis: str = "-x"):
        self.path = scene_file_path(path)
        self.closing_axis = closing_axis
        self.finger = ParallelogramFinger()
        self.objects: list[SimObject] = []
        self._held_id: str | None = None
        self._T_tcp_obj: np.ndarray | None = None
        self._disk_mtime: float = -1.0
        self._last_disk_check: float = 0.0
        self._last_save: float = 0.0
        self._dirty: bool = False
        self.reload_from_disk(force=True)

    def reload_from_disk(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_disk_check < 0.15:
            return
        self._last_disk_check = now
        try:
            mtime = self.path.stat().st_mtime if self.path.exists() else 0.0
        except OSError:
            return
        if not force and mtime == self._disk_mtime:
            return
        disk_objs = load_sim_objects(self.path)
        self._disk_mtime = mtime
        if self._held_id is not None:
            held_obj = next((o for o in self.objects if o.id == self._held_id), None)
            if held_obj is not None:
                # Preserve in-flight held object while merging any external spawns/deletions
                others = [o for o in disk_objs if o.id != self._held_id and o.label != held_obj.label]
                self.objects = others + [held_obj]
                return
        self.objects = disk_objs

    def _fingertip_positions_base(
        self, T_base_tcp: np.ndarray, left_pct: float, right_pct: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (left_tip_xyz, right_tip_xyz, mid_tip_xyz) in robot_base frame [m]."""
        out_l, reach_l = self.finger.tip(left_pct)
        out_r, reach_r = self.finger.tip(right_pct)
        # closing_axis = "-x" -> left finger at +x_tcp, right finger at -x_tcp
        if self.closing_axis == "-x":
            p_l = np.array([out_l, 0.0, reach_l, 1.0])
            p_r = np.array([-out_r, 0.0, reach_r, 1.0])
        elif self.closing_axis == "x":
            p_l = np.array([-out_l, 0.0, reach_l, 1.0])
            p_r = np.array([out_r, 0.0, reach_r, 1.0])
        elif self.closing_axis == "y":
            p_l = np.array([0.0, -out_l, reach_l, 1.0])
            p_r = np.array([0.0, out_r, reach_r, 1.0])
        else:  # "-y"
            p_l = np.array([0.0, out_l, reach_l, 1.0])
            p_r = np.array([0.0, -out_r, reach_r, 1.0])
        b_l = (T_base_tcp @ p_l)[:3]
        b_r = (T_base_tcp @ p_r)[:3]
        return b_l, b_r, 0.5 * (b_l + b_r)

    def step(self, T_base_tcp: np.ndarray) -> list[SimObject]:
        """Advance object attachment/release for current ``T_base_tcp`` (4x4, metres)."""
        self.reload_from_disk()
        if not self.objects:
            return self.objects

        left_pct, right_pct, _ = get_sim_fingers()
        avg_pct = 0.5 * (left_pct + right_pct)

        if self._held_id is not None:
            held_obj = next((o for o in self.objects if o.id == self._held_id), None)
            if held_obj is None:
                self._held_id = None
                self._T_tcp_obj = None
            elif avg_pct <= 25.0:
                # Fingers opened -> release object cleanly onto table (+ stack if over another flat object)
                T_now = T_base_tcp @ self._T_tcp_obj
                x, y = float(T_now[0, 3]), float(T_now[1, 3])
                x_axis = T_now[:3, 0]
                vis_yaw = float(np.arctan2(x_axis[1], x_axis[0]))
                spec = held_obj.spec
                norm_yaw = None if spec.is_round else float(wrap_half_turn(vis_yaw))
                z_top = _resting_z_top(spec, x, y, held_obj.table_z, self.objects, exclude_id=held_obj.id)
                held_obj.T_base_obj = upright_top_pose(x, y, z_top, vis_yaw)
                held_obj.yaw = norm_yaw
                held_obj.visual_yaw = vis_yaw
                held_obj.held = False
                self._held_id = None
                self._T_tcp_obj = None
                self._dirty = True
                self._flush_to_disk(force=True)
            else:
                held_obj.T_base_obj = T_base_tcp @ self._T_tcp_obj
                self._dirty = True
                self._flush_to_disk(force=False)
            return self.objects

        # Not holding anything: check if closing fingers grasp an object
        if avg_pct < 42.0:
            return self.objects

        b_l, b_r, b_mid = self._fingertip_positions_base(T_base_tcp, left_pct, right_pct)
        # Cup side-grasp zone sits 5 cm behind the fingertips along -z_tcp
        cup_zone = (T_base_tcp @ np.array([0.0, 0.0, -0.05, 1.0]))[:3]

        # Prefer higher objects first when stacked (e.g. paper_plate on top of onderleggertje)
        candidates = sorted(self.objects, key=lambda o: float(o.T_base_obj[2, 3]), reverse=True)
        for obj in candidates:
            spec = obj.spec
            ox, oy, oz_top = (float(v) for v in obj.T_base_obj[:3, 3])
            oz_bot = oz_top - spec.height
            if obj.label == "coffee_cup":
                # Horizontal side squeeze (~50 %) or top-down rim grasp (~100 %)
                d_side = float(np.hypot(cup_zone[0] - ox, cup_zone[1] - oy))
                d_tips = float(np.hypot(b_mid[0] - ox, b_mid[1] - oy))
                z_ok = (oz_bot - 0.02) <= b_mid[2] <= (oz_top + 0.035)
                if z_ok and min(d_side, d_tips) <= 0.055:
                    self._attach(obj, T_base_tcp)
                    break
            elif obj.label == "lid":
                # Centred top-down lid pinch around LID_CLOSE_PCT (~52 %)
                if not (45.0 <= avg_pct <= 75.0):
                    continue
                d_tips = float(np.hypot(b_mid[0] - ox, b_mid[1] - oy))
                z_ok = (oz_bot - 0.025) <= b_mid[2] <= (oz_top + 0.035)
                if z_ok and d_tips <= 0.045:
                    self._attach(obj, T_base_tcp)
                    break
            else:
                # Flat object scrape grasp completes near 100 % closed
                if avg_pct < 82.0:
                    continue
                fp = make_footprint(obj.label, ox, oy, obj.visual_yaw).astype(np.float32)
                # Signed distance (> 0 inside polygon, < 0 outside in metres)
                d_mid = cv2.pointPolygonTest(fp, (float(b_mid[0]), float(b_mid[1])), True)
                d_r = cv2.pointPolygonTest(fp, (float(b_r[0]), float(b_r[1])), True)
                z_ok = (oz_bot - 0.025) <= min(b_mid[2], b_r[2]) <= (oz_top + 0.035)
                if z_ok and max(d_mid, d_r) >= -0.022:
                    self._attach(obj, T_base_tcp)
                    break

        return self.objects

    def _attach(self, obj: SimObject, T_base_tcp: np.ndarray) -> None:
        obj.held = True
        self._held_id = obj.id
        self._T_tcp_obj = np.linalg.inv(T_base_tcp) @ obj.T_base_obj
        self._dirty = True
        self._flush_to_disk(force=True)

    def _flush_to_disk(self, force: bool = False) -> None:
        if not self._dirty:
            return
        now = time.monotonic()
        if not force and now - self._last_save < 0.20:
            return
        self._last_save = now
        self._dirty = False
        self._disk_mtime = save_sim_objects(self.objects, self.path)


# ---------------------------------------------------------------------------
# Synthetic overhead RGB-D camera for open_camera("sim") / locate_objects.py
# ---------------------------------------------------------------------------
SIM_CAM_W, SIM_CAM_H = 1280, 720
SIM_CAM_K = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]], dtype=float)


def sim_camera_extrinsics(table_z: float | None = None) -> np.ndarray:
    """Overhead camera looking straight down at (0.04, -0.44, table_z) from 0.95 m above the table."""
    tz = default_table_z() if table_z is None else float(table_z)
    # Camera +x = robot +x, camera +y = robot -y (so robot +y is up in image, -y is down), camera +z = straight down [0, 0, -1]
    T = np.eye(4, dtype=float)
    T[:3, :3] = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    T[:3, 3] = [0.04, -0.44, tz + 0.95]
    return T


def render_sim_rgbd(
    objs: list[SimObject] | None = None,
    table_z: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[Detection]]:
    """Render synthetic overhead BGR image, aligned depth [m], and Detection list with pixel coords."""
    tz = default_table_z() if table_z is None else float(table_z)
    items = [o for o in (load_sim_objects() if objs is None else objs) if not o.held]
    T_bc = sim_camera_extrinsics(tz)
    T_cb = np.linalg.inv(T_bc)
    cam_z = float(T_bc[2, 3])

    img = np.full((SIM_CAM_H, SIM_CAM_W, 3), (145, 170, 195), dtype=np.uint8)
    depth = np.full((SIM_CAM_H, SIM_CAM_W), cam_z - tz, dtype=np.float32)

    def project_xy(pts_xy: np.ndarray, z_w: float) -> np.ndarray:
        pw = np.column_stack([pts_xy, np.full(len(pts_xy), z_w), np.ones(len(pts_xy))])
        pc = (T_cb @ pw.T).T
        uv = (SIM_CAM_K @ pc[:, :3].T).T
        return uv[:, :2] / uv[:, 2:3]

    # Sort lowest-first so stacked objects (paper_plate on onderleggertje) paint on top
    ordered = sorted(items, key=lambda o: float(o.T_base_obj[2, 3]))
    dets: list[Detection] = []
    for o in ordered:
        spec = o.spec
        ox, oy, oz_top = (float(v) for v in o.T_base_obj[:3, 3])
        fp_world = make_footprint(o.label, ox, oy, o.visual_yaw)
        poly_px = project_xy(fp_world, oz_top)
        pts_i32 = np.round(poly_px).astype(np.int32)

        mask = np.zeros((SIM_CAM_H, SIM_CAM_W), dtype=np.uint8)
        cv2.fillPoly(mask, [pts_i32], 255)
        img[mask > 0] = spec.bgr
        cv2.polylines(img, [pts_i32], True, (60, 60, 60), 2, cv2.LINE_AA)
        depth[mask > 0] = max(0.10, cam_z - oz_top)

        c_px = project_xy(np.array([[ox, oy]]), oz_top)[0]
        scale = float(SIM_CAM_K[0, 0] / max(0.10, cam_z - oz_top))
        base_det = o.to_detection()
        base_det.center_px = (float(c_px[0]), float(c_px[1]))
        base_det.size_px = (spec.length * scale, spec.width * scale)
        base_det.angle_px = -base_det.angle_px
        base_det.area_px = float(np.count_nonzero(mask))
        base_det.contour = pts_i32.reshape(-1, 1, 2)
        dets.append(base_det)
    return img, depth, dets
