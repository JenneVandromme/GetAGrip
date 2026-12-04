"""Multi-frame temporal object tracker and stack-relation detector for RGB-D table perception.

Solves three real venue failure modes seen with overhead ZED 2i + YOLOE streams:
  1. Single-frame stereo depth spikes / XY jitter -> sliding-window median XY + height filter.
  2. Parallel-jaw 180-degree yaw wrap-around (`-pi/2` vs `+pi/2`) -> doubled-angle circular mean.
  3. 1-frame phantom blobs and transient YOLOE label flicker (e.g. doily <-> plate) ->
     hit-count hysteresis (`min_hits >= 2`) + sliding-window majority label vote.

Pure NumPy — zero extra runtime dependencies, 100% offline.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence

import numpy as np

from vision.detect import Detection


def _circular_mean_pi(angles: Sequence[float]) -> float:
    """Mean of 180-degree periodic (pi-modular) gripper closing angles in `[-pi/2, pi/2)`."""
    if not angles:
        return 0.0
    a = np.asarray(angles, dtype=float)
    s = float(np.mean(np.sin(2.0 * a)))
    c = float(np.mean(np.cos(2.0 * a)))
    if math.hypot(s, c) < 1e-9:
        return float(a[-1])
    return 0.5 * math.atan2(s, c)


@dataclass
class TrackedObject:
    """Temporally smoothed 3D table object track."""

    track_id: int
    label: str
    xy: tuple[float, float]
    height: float
    closing_yaw: float
    length: float
    width: float
    area_m2: float
    score: float
    hits: int
    misses: int
    xy_std_mm: float
    last_seen_ts: float
    last_detection: Detection | None = None

    def to_detection(self) -> Detection:
        """Convert smoothed track into a `vision.detect.Detection` drop-in for downstream tasks."""
        base = self.last_detection
        if base is not None:
            d = Detection(
                self.label,
                base.center_px,
                base.angle_px,
                base.size_px,
                base.area_px,
                base.contour,
                self.score,
            )
            d.polygon = getattr(base, "polygon", None)
            d.chroma = getattr(base, "chroma", 0.0)
            d.b_star = getattr(base, "b_star", None)
            d.lace = getattr(base, "lace", None)
            d.circularity = getattr(base, "circularity", 0.0)
            d.model_label = getattr(base, "model_label", None)
            d.depth_coverage = getattr(base, "depth_coverage", 1.0)
        else:
            d = Detection(
                self.label,
                (0.0, 0.0),
                0.0,
                (0.0, 0.0),
                0.0,
                np.zeros((0, 1, 2), dtype=np.float32),
                self.score,
            )
        d.xy = (float(self.xy[0]), float(self.xy[1]))
        d.height = float(self.height)
        d.closing_yaw = float(self.closing_yaw)
        d.length = float(self.length)
        d.width = float(self.width)
        d.area_m2 = float(self.area_m2)
        d.track_id = self.track_id
        d.xy_std_mm = float(self.xy_std_mm)
        return d


@dataclass
class _TrackState:
    track_id: int
    window: int
    xys: deque[tuple[float, float]] = field(default_factory=deque)
    heights: deque[float] = field(default_factory=deque)
    yaws: deque[float] = field(default_factory=deque)
    lengths: deque[float] = field(default_factory=deque)
    widths: deque[float] = field(default_factory=deque)
    areas: deque[float] = field(default_factory=deque)
    scores: deque[float] = field(default_factory=deque)
    labels: deque[str] = field(default_factory=deque)
    chromas: deque[float] = field(default_factory=deque)
    b_stars: deque[float] = field(default_factory=deque)
    laces: deque[float] = field(default_factory=deque)
    hits: int = 0
    misses: int = 0
    last_seen_ts: float = 0.0
    last_detection: Detection | None = None

    def push(self, det: Detection, ts: float) -> None:
        for dq, val in (
            (self.xys, (float(det.xy[0]), float(det.xy[1]))),
            (self.heights, float(getattr(det, "height", 0.0))),
            (self.yaws, float(getattr(det, "closing_yaw", 0.0))),
            (self.lengths, float(getattr(det, "length", 0.0))),
            (self.widths, float(getattr(det, "width", 0.0))),
            (self.areas, float(getattr(det, "area_m2", 0.0))),
            (self.scores, float(getattr(det, "score", 1.0))),
            (self.labels, str(det.label)),
        ):
            dq.append(val)
            while len(dq) > self.window:
                dq.popleft()
        chroma = getattr(det, "chroma", None)
        if chroma is not None and np.isfinite(chroma):
            self.chromas.append(float(chroma))
            while len(self.chromas) > self.window:
                self.chromas.popleft()
        b_star = getattr(det, "b_star", None)
        if b_star is not None and np.isfinite(b_star):
            self.b_stars.append(float(b_star))
            while len(self.b_stars) > self.window:
                self.b_stars.popleft()
        lace = getattr(det, "lace", None)
        if lace is not None and np.isfinite(lace):
            self.laces.append(float(lace))
            while len(self.laces) > self.window:
                self.laces.popleft()
        self.hits += 1
        self.misses = 0
        self.last_seen_ts = ts
        self.last_detection = det

    @property
    def median_xy(self) -> tuple[float, float]:
        arr = np.asarray(self.xys, dtype=float)
        return (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))

    @property
    def majority_label(self) -> str:
        from vision.segments import FLAT_ROUND, LACE_BAND, flat_round_b_label, flat_round_label

        if self.laces and self.labels[-1] in FLAT_ROUND:  # plate vs onderleggertje: median lace score over the window
            med_lace = float(np.median(self.laces))
            if med_lace > LACE_BAND[1]:
                return "onderleggertje"
            if med_lace < LACE_BAND[0]:
                return "paper_plate"
            if self.b_stars:
                return flat_round_b_label(float(np.median(self.b_stars)))
        elif self.b_stars and self.labels[-1] in FLAT_ROUND:  # tiny mask (no lace) with signed b*
            return flat_round_b_label(float(np.median(self.b_stars)))
        elif self.chromas and self.labels[-1] in FLAT_ROUND:  # no lace/b* measured (sim): median chroma over window
            return flat_round_label(float(np.median(self.chromas)))
        counts = Counter(self.labels)
        top_n = counts.most_common(1)[0][1]
        # Break ties in favor of the most recent label
        for lbl in reversed(self.labels):
            if counts[lbl] == top_n:
                return lbl
        return self.labels[-1]

    def snapshot(self) -> TrackedObject:
        arr = np.asarray(self.xys, dtype=float)
        mx, my = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        if len(arr) >= 2:
            radial = np.hypot(arr[:, 0] - mx, arr[:, 1] - my)
            std_mm = float(np.std(radial) * 1000.0)
        else:
            std_mm = 0.0
        return TrackedObject(
            track_id=self.track_id,
            label=self.majority_label,
            xy=(mx, my),
            height=float(np.median(self.heights)),
            closing_yaw=_circular_mean_pi(list(self.yaws)),
            length=float(np.median(self.lengths)),
            width=float(np.median(self.widths)),
            area_m2=float(np.median(self.areas)),
            score=float(np.median(self.scores)),
            hits=self.hits,
            misses=self.misses,
            xy_std_mm=round(std_mm, 2),
            last_seen_ts=self.last_seen_ts,
            last_detection=self.last_detection,
        )


class TemporalObjectTracker:
    """Nearest-neighbor multi-frame object tracker with median smoothing and hysteresis."""

    def __init__(
        self,
        *,
        match_radius_m: float = 0.06,
        min_hits: int = 2,
        max_misses: int = 3,
        window: int = 7,
        label_mismatch_penalty_m: float = 0.025,
        emit_missed: bool = True,
    ) -> None:
        self.match_radius_m = float(match_radius_m)
        self.min_hits = max(1, int(min_hits))
        self.max_misses = max(0, int(max_misses))
        self.window = max(1, int(window))
        self.label_mismatch_penalty_m = float(label_mismatch_penalty_m)
        self.emit_missed = bool(emit_missed)
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: Sequence[Detection], *, ts: float | None = None) -> list[TrackedObject]:
        """Ingest one frame's detections and return currently confirmed `TrackedObject`s."""
        now = time.monotonic() if ts is None else float(ts)
        dets = sorted(
            (d for d in detections if getattr(d, "xy", None) is not None),
            key=lambda d: (-float(getattr(d, "score", 1.0)), -float(getattr(d, "area_m2", 0.0))),
        )

        # Build candidate (cost, track_id, det_idx) pairs within match_radius_m
        pairs: list[tuple[float, int, int]] = []
        for tid, tr in self._tracks.items():
            tx, ty = tr.median_xy
            tr_lbl = tr.majority_label
            for di, d in enumerate(dets):
                dist = math.hypot(float(d.xy[0]) - tx, float(d.xy[1]) - ty)
                if dist <= self.match_radius_m:
                    cost = dist + (0.0 if d.label == tr_lbl else self.label_mismatch_penalty_m)
                    pairs.append((cost, tid, di))
        pairs.sort(key=lambda item: item[0])

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _cost, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            self._tracks[tid].push(dets[di], now)
            matched_tracks.add(tid)
            matched_dets.add(di)

        # Age unmatched tracks & prune expired ones
        for tid in list(self._tracks):
            if tid not in matched_tracks:
                tr = self._tracks[tid]
                tr.misses += 1
                if tr.misses > self.max_misses:
                    del self._tracks[tid]

        # Spawn new tracks for unmatched detections (skip same-frame duplicates of an active same-label track)
        for di, d in enumerate(dets):
            if di in matched_dets:
                continue
            dx, dy = float(d.xy[0]), float(d.xy[1])
            d_lbl = str(d.label)
            if any(
                self._tracks[tid].majority_label == d_lbl
                and math.hypot(dx - self._tracks[tid].median_xy[0], dy - self._tracks[tid].median_xy[1]) <= self.match_radius_m
                for tid in matched_tracks
            ):
                continue
            tid = self._next_id
            self._next_id += 1
            tr = _TrackState(track_id=tid, window=self.window)
            tr.push(d, now)
            self._tracks[tid] = tr
            matched_tracks.add(tid)

        return self.confirmed_tracks()

    def confirmed_tracks(self) -> list[TrackedObject]:
        out = [
            tr.snapshot()
            for tr in self._tracks.values()
            if tr.hits >= self.min_hits and (self.emit_missed or tr.misses == 0)
        ]
        return sorted(out, key=lambda t: -t.area_m2)

    def confirmed_detections(self) -> list[Detection]:
        return [t.to_detection() for t in self.confirmed_tracks()]


def detect_stack_relations(
    items: Sequence[Detection | TrackedObject],
    *,
    plate_on_doily_tol_m: float = 0.055,
    lid_on_cup_tol_m: float = 0.045,
) -> list[dict[str, Any]]:
    """Detect physical stacking relationships (e.g. `paper_plate` on `onderleggertje`, `lid` on `coffee_cup`)."""
    relations: list[dict[str, Any]] = []
    by_label: dict[str, list[Detection | TrackedObject]] = {}
    for item in items:
        if getattr(item, "xy", None) is None:
            continue
        by_label.setdefault(str(item.label), []).append(item)

    for plate in by_label.get("paper_plate", []):
        for doily in by_label.get("onderleggertje", []):
            dist = math.hypot(plate.xy[0] - doily.xy[0], plate.xy[1] - doily.xy[1])
            if dist <= plate_on_doily_tol_m:
                relations.append({
                    "top": "paper_plate",
                    "bottom": "onderleggertje",
                    "xy_dist_mm": round(dist * 1000.0, 1),
                })

    for lid in by_label.get("lid", []):
        for cup in by_label.get("coffee_cup", []):
            dist = math.hypot(lid.xy[0] - cup.xy[0], lid.xy[1] - cup.xy[1])
            if dist <= lid_on_cup_tol_m:
                relations.append({
                    "top": "lid",
                    "bottom": "coffee_cup",
                    "xy_dist_mm": round(dist * 1000.0, 1),
                })

    return relations
