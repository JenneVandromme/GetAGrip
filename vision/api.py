"""Vision -> arm interface: what objects are on the table and where, in the robot base frame.

Vision reports WHAT and WHERE; the arm module decides HOW to grasp (per-object grasp offsets belong there).

    from vision.api import ObjectLocator

    with ObjectLocator("zed:169.254.230.208") as vision:   # loads calibration + YOLOE once
        objs = vision.get_objects()                          # one fresh frame; park the arm out of view first
    cup = next(o for o in objs if o.label == "coffee_cup")
    T_base_grasp = cup.T_base_object @ GRASP["coffee_cup"]   # 4x4 -> airo move_to_tcp_pose (Fairino)
    target = cup.to_pick_target()                            # -> tasks.pick_place (Robot API / sim)

Conventions (also written into every JSON file):
  frame  robot base frame (from scripts/calibrate_camera.py), metres, radians
  T_base_object  origin = centre of the object's TOP surface; z up (table normal);
                 x = long axis of the footprint, or robot +x for round objects (yaw is None)
  labels LABELS below

JSON (``save_json`` / ``load_json``, written by scripts/locate_objects.py to logs/objects.json):
  {"schema": 1, "frame": "robot_base", "units": {"length": "m", "angle": "rad"}, "stamp": <unix s>,
   "objects": [SeenObject.to_dict(), ...]}
"""

from __future__ import annotations

from collections import Counter
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from robot.transforms import wrap_half_turn

SCHEMA = 1
LABELS = ("coffee_cup", "paper_plate", "paper_napkin", "onderleggertje")
ROUND_ASPECT = 1.15  # footprint long/short below this (and circular) -> no meaningful yaw


@dataclass(frozen=True)
class SeenObject:
    label: str  # one of LABELS
    confidence: float  # 0..1 segmentation-model score (background mode: prototype match)
    T_base_object: np.ndarray = field(repr=False)  # 4x4, see module docstring
    size: tuple[float, float, float]  # length, width, height [m]; length >= width, height = top above table
    yaw: float | None  # long axis [rad] in [-pi/2, pi/2); None for round objects
    table_z: float  # table surface z [m]
    footprint: np.ndarray = field(repr=False)  # Nx2 convex outline on the table [m]
    stamp: float  # camera capture time (unix seconds, Jetson clock: `age` assumes synced clocks)
    relabelled: bool = False  # the depth check overrode the model's label (model_label)
    model_label: str | None = None
    depth_coverage: float = 1.0  # fraction of the object with valid depth (low -> height/position less sure)

    @property
    def position(self) -> np.ndarray:
        """Top-surface centre (x, y, z) [m]."""
        return self.T_base_object[:3, 3].copy()

    @property
    def length(self) -> float:
        return self.size[0]

    @property
    def width(self) -> float:
        return self.size[1]

    @property
    def height(self) -> float:
        return self.size[2]

    @property
    def is_round(self) -> bool:
        return self.yaw is None

    @property
    def age(self) -> float:
        """Seconds since the frame was captured."""
        return time.time() - self.stamp

    def to_pick_target(self):
        """tasks.pick_place.PickTarget: top-down grasp across the short side (round: across the diameter)."""
        from tasks.pick_place import PickTarget

        x, y, _ = self.position
        closing = 0.0 if self.yaw is None else self.yaw + np.pi / 2
        return PickTarget(x=float(x), y=float(y), z_center=self.table_z + self.height / 2, height=self.height,
                          width=self.width, yaw=float(closing), name=self.label)

    def to_dict(self) -> dict:
        x, y, z = self.position
        return {
            "label": self.label, "confidence": round(self.confidence, 3),
            "position": [round(float(x), 4), round(float(y), 4), round(float(z), 4)],
            "yaw": None if self.yaw is None else round(self.yaw, 4),
            "size": [round(v, 4) for v in self.size],
            "table_z": round(self.table_z, 4),
            "T_base_object": np.round(self.T_base_object, 5).tolist(),
            "footprint": np.round(self.footprint, 4).tolist(),
            "stamp": self.stamp, "relabelled": self.relabelled, "model_label": self.model_label,
            "depth_coverage": round(self.depth_coverage, 3),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SeenObject":
        return cls(label=d["label"], confidence=d["confidence"], T_base_object=np.asarray(d["T_base_object"], float),
                   size=tuple(d["size"]), yaw=d["yaw"], table_z=d["table_z"],
                   footprint=np.asarray(d["footprint"], float).reshape(-1, 2), stamp=d["stamp"],
                   relabelled=d.get("relabelled", False), model_label=d.get("model_label"),
                   depth_coverage=d.get("depth_coverage", 1.0))

    @classmethod
    def from_detection(cls, det, table_z: float, stamp: float) -> "SeenObject":
        """From a vision.locate measurement (Detection with xy/height/length/width/closing_yaw/polygon)."""
        round_ = (det.label != "paper_napkin"  # napkin: always needs a yaw (scrape edge), even when ~square
                  and det.length / max(det.width, 1e-6) < ROUND_ASPECT and (det.circularity or 0) > 0.85)
        yaw = None if round_ else float(wrap_half_turn(det.closing_yaw - np.pi / 2))  # long axis
        a = 0.0 if yaw is None else yaw
        T = np.eye(4)
        T[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
        T[:3, 3] = [det.xy[0], det.xy[1], table_z + det.height]
        relabelled = det.model_label is not None and det.model_label != det.label
        return cls(label=det.label, confidence=float(det.score), T_base_object=T,
                   size=(float(det.length), float(det.width), float(det.height)), yaw=yaw, table_z=float(table_z),
                   footprint=np.asarray(det.polygon, float).reshape(-1, 2), stamp=float(stamp),
                   relabelled=relabelled, model_label=det.model_label,
                   depth_coverage=float(det.depth_coverage if det.depth_coverage is not None else 1.0))


def save_json(objs: list[SeenObject], path: str | Path = "logs/objects.json") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = max((o.stamp for o in objs), default=time.time())
    path.write_text(json.dumps({"schema": SCHEMA, "frame": "robot_base", "units": {"length": "m", "angle": "rad"},
                                "stamp": stamp, "objects": [o.to_dict() for o in objs]}, indent=2))
    return path


def load_json(path: str | Path = "logs/objects.json") -> list[SeenObject]:
    d = json.loads(Path(path).read_text())
    if d.get("schema") != SCHEMA or d.get("frame") != "robot_base":
        raise ValueError(f"{path}: expected schema {SCHEMA} in robot_base, got {d.get('schema')} / {d.get('frame')}")
    return [SeenObject.from_dict(o) for o in d["objects"]]


def _merge_cluster(hits: list[SeenObject]) -> SeenObject:
    """Aggregate repeated detections of the same physical object across frames."""
    counts = Counter(o.label for o in hits)
    label = max(
        counts,
        key=lambda lbl: (counts[lbl], float(np.mean([o.confidence for o in hits if o.label == lbl]))),
    )
    same = [o for o in hits if o.label == label]
    xs = [float(o.position[0]) for o in hits]
    ys = [float(o.position[1]) for o in hits]
    mx, my = float(np.median(xs)), float(np.median(ys))
    height = float(np.median([o.height for o in hits]))
    table_z = float(np.median([o.table_z for o in hits]))
    length = float(np.median([o.length for o in hits]))
    width = float(np.median([o.width for o in hits]))
    yaws = [o.yaw for o in same if o.yaw is not None]
    if len(yaws) <= len(same) // 2:
        yaw = None
    else:
        s = float(np.mean([np.sin(2.0 * y) for y in yaws]))
        c = float(np.mean([np.cos(2.0 * y) for y in yaws]))
        yaw = float(wrap_half_turn(0.5 * np.arctan2(s, c)))
    a = 0.0 if yaw is None else yaw
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [mx, my, table_z + height]
    rep = min(same, key=lambda o: float(np.hypot(o.position[0] - mx, o.position[1] - my)))
    return SeenObject(
        label=label,
        confidence=float(np.mean([o.confidence for o in same])),
        T_base_object=T,
        size=(length, width, height),
        yaw=yaw,
        table_z=table_z,
        footprint=rep.footprint.copy(),
        stamp=max(o.stamp for o in hits),
        relabelled=rep.relabelled,
        model_label=rep.model_label,
        depth_coverage=float(np.median([o.depth_coverage for o in hits])),
    )


def _stabilize_frames(
    per_frame: list[list[SeenObject]], min_hits: int, match_radius_m: float
) -> list[SeenObject]:
    """Match objects across frames by robot-frame XY proximity, dropping transient false positives."""
    clusters: list[list[SeenObject]] = []
    centers: list[np.ndarray] = []
    for objs in per_frame:
        used_clusters: set[int] = set()
        for o in sorted(objs, key=lambda x: -x.confidence):
            xy = o.position[:2]
            best_idx, best_key = None, None
            for idx, grp in enumerate(clusters):
                if idx in used_clusters:
                    continue
                d = float(np.linalg.norm(xy - centers[idx]))
                if d <= match_radius_m:
                    same_lbl = any(g.label == o.label for g in grp)
                    key = (0 if same_lbl else 1, d)
                    if best_key is None or key < best_key:
                        best_idx, best_key = idx, key
            if best_idx is None:
                if any(
                    float(np.linalg.norm(xy - centers[idx])) <= match_radius_m
                    and any(g.label == o.label for g in clusters[idx])
                    for idx in used_clusters
                ):
                    continue
                clusters.append([o])
                centers.append(xy.copy())
                used_clusters.add(len(clusters) - 1)
            else:
                clusters[best_idx].append(o)
                centers[best_idx] = np.median([h.position[:2] for h in clusters[best_idx]], axis=0)
                used_clusters.add(best_idx)
    return [_merge_cluster(grp) for grp in clusters if len(grp) >= min_hits]


def match_object_at(
    objs: list[SeenObject], xy_or_xyz, max_dist_m: float = 0.15
) -> SeenObject | None:
    """Return the object at/closest to a robot-frame table point (or None if nothing within ``max_dist_m``)."""
    if not objs:
        return None
    pt = (float(xy_or_xyz[0]), float(xy_or_xyz[1]))
    inside = []
    for o in objs:
        if len(o.footprint) >= 3:
            if cv2.pointPolygonTest(o.footprint.astype(np.float32), pt, False) >= 0:
                inside.append(o)
    if inside:
        return max(inside, key=lambda o: (round(float(o.position[2]), 3), -o.length * o.width, o.confidence))
    best = min(objs, key=lambda o: float(np.hypot(o.position[0] - pt[0], o.position[1] - pt[1])))
    dist = float(np.hypot(best.position[0] - pt[0], best.position[1] - pt[1]))
    return best if dist <= max_dist_m else None


class ObjectLocator:
    """Camera + calibration + segmenter, loaded once. ``get_objects()`` per pick.

    camera: a spec ("zed:<host>[:port]", "realsense") or an open camera object with read(), read_depth(), K
    seg:    "yoloe" (default; ``seg_kw`` -> YoloeSegmenter, e.g. conf), "background" (empty-table capture
            from scripts/locate_objects.py --background), or a segmenter object
    frames: number of frames to average/vote across per ``get_objects()`` call (default 3; 1 = single frame)
    locator_kw -> vision.locate.Locator (workspace, min_height, color_thresh, ...)
    """

    def __init__(self, camera="zed:wendyos-hackathon-device-16.local", calib=None, seg: str = "yoloe",
                 seg_kw: dict | None = None, background=None, min_confidence: float | None = None,
                 frames: int = 3, min_hits: int | None = None, match_radius_m: float = 0.06,
                 roi="auto", **locator_kw):
        from vision.calibration import DEFAULT_CALIB, TableCalibration
        from vision.camera import open_camera
        from vision.locate import DEFAULT_BACKGROUND, Background, Locator
        from vision.roi import load_optional_roi, parse_roi

        self._own_cam = isinstance(camera, str)
        self.cam = open_camera(camera) if self._own_cam else camera
        self._is_sim = bool(getattr(self.cam, "is_fairino_sim", False))
        self._workspace = locator_kw.get("workspace")
        if min_confidence is None:
            min_confidence = float((seg_kw or {}).get("conf", 0.35))
        self.min_confidence = float(min_confidence)
        self.frames = max(1, int(frames))
        self.min_hits = min_hits
        self.match_radius_m = float(match_radius_m)
        self.last_image, self.last_detections = None, []
        self._lock = threading.RLock()  # the segmenter is not thread-safe: live viewer and scans share it
        if roi == "auto":
            auto_ok = isinstance(camera, str) or calib is None or isinstance(calib, (str, Path)) or seg == "yoloe"
            self.roi = load_optional_roi() if auto_ok else None
        else:
            self.roi = parse_roi(roi)

        if self._is_sim:
            from sim.fairino.sim_objects import SIM_CAM_H, SIM_CAM_W, default_table_z, sim_camera_extrinsics

            tz = default_table_z()
            self.calib = TableCalibration(
                H=np.eye(3).tolist(),
                image_size=(SIM_CAM_W, SIM_CAM_H),
                rms_error_mm=0.0,
                n_points=4,
                table_z=tz,
                T_base_cam=sim_camera_extrinsics(tz).tolist(),
            )
            self.locator = None
            return

        self.calib = calib if calib is not None and not isinstance(calib, (str, Path)) \
            else TableCalibration.load(calib or DEFAULT_CALIB)
        segmenter, bg = None, None
        if seg == "yoloe":
            from vision.learned import YoloeSegmenter

            segmenter = YoloeSegmenter(**(seg_kw or {}))
        elif seg == "background":
            path = Path(background or DEFAULT_BACKGROUND)
            if not path.exists():
                raise FileNotFoundError(f"{path}: capture the empty table first (locate_objects.py --background)")
            bg = Background.load(path)
        elif isinstance(seg, str):
            raise ValueError(f"seg must be 'yoloe', 'background' or a segmenter object, got {seg!r}")
        else:
            segmenter = seg  # anything with segment(bgr) -> [(label, score, mask)], e.g. a fine-tuned model
        locator_kw.setdefault("roi", self.roi)
        self.locator = Locator(self.calib, bg, segmenter=segmenter, **locator_kw)

    def set_roi(self, roi) -> None:
        """Change the object-detection ROI everywhere it is used (this object, the Locator)."""
        from vision.roi import parse_roi

        with self._lock:
            self.roi = parse_roi(roi)
            if self.locator is not None:
                self.locator.roi = self.roi

    def detect(self, img, depth, K) -> list:
        """One frame -> ``Detection`` list (robot frame). THE single detection path: scans, the perception node's
        live view and zed_live all call this. Sim: the rendered scene's shapes, run through the same colour rule."""
        with self._lock:
            if self._is_sim:
                import copy

                from vision.segments import FLAT_ROUND, flat_round_label, mask_chroma, to_lab

                dets = [copy.copy(d) for d in getattr(self.cam, "last_detections", [])]
                lab = to_lab(img)
                above = np.zeros(img.shape[:2], bool)  # the sim paints lowest-first: judge only the visible part
                for d in reversed(dets):
                    m = np.zeros(img.shape[:2], np.uint8)
                    cv2.fillPoly(m, [np.asarray(d.contour, np.int32).reshape(-1, 1, 2)], 1)
                    visible = (m > 0) & ~above
                    above |= m > 0
                    if visible.sum() < 200:  # e.g. an onderleggertje almost hidden under its plate: keep ground truth
                        continue
                    d.chroma = mask_chroma(lab, visible)
                    if d.label in FLAT_ROUND:
                        d.label = flat_round_label(d.chroma)
                if self._workspace is not None:
                    (x0, x1), (y0, y1) = self._workspace
                    dets = [d for d in dets if x0 <= d.xy[0] <= x1 and y0 <= d.xy[1] <= y1]
                return dets
            return self.locator.locate(img, depth, K)

    def get_objects(self, labels: tuple[str, ...] | None = None, frames: int | None = None,
                    min_hits: int | None = None) -> list[SeenObject]:
        """Grab ``frames`` fresh frames, stabilize detections across them, and return objects (most confident first)."""
        n = self.frames if frames is None else max(1, int(frames))
        per_frame: list[list[SeenObject]] = []
        for i in range(n):
            try:
                img = self.cam.read()
            except StopIteration:
                if i == 0:
                    raise
                break
            stamp = getattr(self.cam, "stamp", None) or time.time()
            dets = self.detect(img, self.cam.read_depth() if hasattr(self.cam, "read_depth") else None, self.cam.K)
            self.last_image, self.last_detections = img, dets
            frame_objs = [SeenObject.from_detection(d, self.calib.table_z, stamp) for d in dets]
            frame_objs = [o for o in frame_objs if o.confidence >= self.min_confidence]
            per_frame.append(frame_objs)
        if len(per_frame) == 1:
            objs = per_frame[0]
        else:
            need = self.min_hits if min_hits is None else min_hits
            if need is None:
                need = (len(per_frame) // 2) + 1
            need = max(1, min(int(need), len(per_frame)))
            objs = _stabilize_frames(per_frame, need, self.match_radius_m)
        if labels is not None:
            objs = [o for o in objs if o.label in labels]
        return sorted(objs, key=lambda o: -o.confidence)

    def close(self) -> None:
        if self._own_cam:
            self.cam.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def get_objects(camera="zed:wendyos-hackathon-device-16.local", **kw) -> list[SeenObject]:
    """One-shot convenience (loads the model every call: use ObjectLocator in a loop)."""
    with ObjectLocator(camera, **kw) as v:
        return v.get_objects()
