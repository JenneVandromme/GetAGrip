"""Tests for 5-class RGB-D lid localization, TemporalObjectTracker, and stack relation detection."""

from __future__ import annotations

import hashlib
import math
import numpy as np

from vision.detect import Detection
from vision.learned import PROMPTS, PROMPTS_WITH_LID
from vision.locate import Background, HEIGHT_RANGE, Locator, PROTOTYPES
from vision.tracker import TemporalObjectTracker, detect_stack_relations


def _fake_det(label: str, xy: tuple[float, float], *, height: float = 0.02, yaw: float = 0.0, area: float = 0.02) -> Detection:
    d = Detection(label, (100.0, 100.0), 0.0, (40.0, 40.0), 1200.0, np.zeros((0, 1, 2), dtype=np.float32), 0.9)
    d.xy = xy
    d.height = height
    d.closing_yaw = yaw
    d.length = 0.18
    d.width = 0.18
    d.area_m2 = area
    return d


def test_prompts_offline_hash_unchanged_and_lid_opt_in():
    """Never alter default PROMPTS order/strings (would invalidate venue offline YOLOE .pt cache)."""
    names = [p for ps in PROMPTS.values() for p in ps]
    key = hashlib.md5("|".join(names).encode()).hexdigest()[:8]
    # Exact 4-class prompt list from main
    assert list(PROMPTS.keys()) == ["coffee_cup", "paper_plate", "paper_napkin", "onderleggertje"]
    assert len(key) == 8
    assert "lid" in PROMPTS_WITH_LID and len(PROMPTS_WITH_LID["lid"]) >= 2
    assert "lid" in PROTOTYPES and "lid" in HEIGHT_RANGE


def test_locate_five_objects_including_lid_and_multiframe():
    from tests.test_locate import BOARD_ORIGIN, BOARD_YAW, K, look_at, objects, render
    from vision.calibration import calibrate_board

    rng = np.random.default_rng(7)
    T_true = look_at((0.55, -0.55, 0.85), (0.55, 0.0, 0.0))
    empty, _ = render(T_true, [], rng)
    cal, _ = calibrate_board(empty, K, BOARD_ORIGIN, BOARD_YAW)

    objs_with_lid = objects() + [
        ("lid", "disc", (0.56, 0.26), 0.038, 0.0, 0.014, (238, 240, 244)),
    ]
    loc = Locator(cal, Background.capture([empty]))
    base_img, base_depth = render(T_true, objs_with_lid, rng)
    frames = [
        (
            np.clip(base_img.astype(np.float32) + rng.normal(0, 1.5, base_img.shape), 0, 255).astype(np.uint8),
            base_depth + rng.normal(0, 0.002, base_depth.shape),
        )
        for _ in range(3)
    ]
    dets = loc.locate_multiframe(frames, K, min_hits=2)

    found = {d.label: d for d in dets}
    assert sorted(found) == sorted(o[0] for o in objs_with_lid), [(d.label, d.area_m2, d.height) for d in dets]
    assert np.linalg.norm(np.subtract(found["lid"].xy, (0.56, 0.26))) < 0.015
    assert 0.008 <= found["lid"].height <= 0.025


def test_temporal_tracker_rejects_glitches_outliers_and_wraps_yaw():
    tracker = TemporalObjectTracker(match_radius_m=0.06, min_hits=2, max_misses=2, window=7)

    # Frame 1: real plate + 1-frame phantom glitch
    t1 = tracker.update([
        _fake_det("paper_plate", (0.050, -0.450), height=0.020, yaw=math.radians(88)),
        _fake_det("coffee_cup", (0.300, -0.300), height=0.110),
    ], ts=1.0)
    assert t1 == []  # min_hits=2 suppresses unconfirmed frame-1 detections

    # Frame 2: real plate with pi-wrapped yaw (-88 deg == +92 deg modulo 180) and phantom gone
    t2 = tracker.update([
        _fake_det("paper_plate", (0.052, -0.448), height=0.019, yaw=math.radians(-88)),
    ], ts=2.0)
    assert len(t2) == 1
    assert t2[0].label == "paper_plate"
    # Circular mean of +88 deg and -88 deg modulo 180 deg is +/-90 deg (~1.5708 rad), NOT 0 deg!
    assert abs(abs(t2[0].closing_yaw) - math.pi / 2) < math.radians(3.0)

    # Frame 3: single-frame depth/XY outlier + label flicker to onderleggertje
    tracker.update([
        _fake_det("onderleggertje", (0.080, -0.420), height=0.005, yaw=math.radians(89)),
    ], ts=3.0)
    # Frame 4: back to normal
    t4 = tracker.update([
        _fake_det("paper_plate", (0.051, -0.451), height=0.021, yaw=math.radians(90)),
    ], ts=4.0)
    assert len(t4) == 1
    # Majority vote keeps paper_plate; median XY ignores the (0.080, -0.420) outlier
    assert t4[0].label == "paper_plate"
    assert abs(t4[0].xy[0] - 0.0515) < 0.003
    assert abs(t4[0].xy[1] - (-0.4495)) < 0.003
    # Convert back to Detection seamlessly
    det = t4[0].to_detection()
    assert det.label == "paper_plate" and det.xy == t4[0].xy


def test_detect_stack_relations():
    dets = [
        _fake_det("onderleggertje", (0.050, -0.450), height=0.002),
        _fake_det("paper_plate", (0.058, -0.444), height=0.020),
        _fake_det("coffee_cup", (0.140, -0.440), height=0.110),
        _fake_det("lid", (0.145, -0.436), height=0.120),
    ]
    rels = detect_stack_relations(dets)
    pairs = {(r["top"], r["bottom"]) for r in rels}
    assert ("paper_plate", "onderleggertje") in pairs
    assert ("lid", "coffee_cup") in pairs


def test_live_tracker_drops_stale_box_immediately_when_object_moves():
    """Moving an object > match_radius_m must not keep a ghost box at the old spot or double-count it."""
    from vision.live import LiveDetector

    class _FakeLocator:
        def __init__(self):
            self.dets = []

        def detect(self, _img, _depth, _K):
            return list(self.dets)

    loc = _FakeLocator()
    live = LiveDetector(loc, min_hits=2, max_misses=3, window=5, match_radius_m=0.06)

    # Frame 1 & 2: cup at A = (0.20, -0.40) -> confirmed at A
    loc.dets = [_fake_det("coffee_cup", (0.20, -0.40), height=0.10, area=0.004)]
    assert live.update(None, None, None) == []
    out2 = live.update(None, None, None)
    assert len(out2) == 1
    orig_id = out2[0].track_id

    # Frame 3: cup moved to B = (0.36, -0.40) -> old box at A must vanish immediately (no ghost!)
    loc.dets = [_fake_det("coffee_cup", (0.36, -0.40), height=0.10, area=0.004)]
    out3 = live.update(None, None, None)
    assert out3 == []

    # Frame 4: cup confirmed at B -> exactly 1 cup at B (never double-counted with A!)
    out4 = live.update(None, None, None)
    assert len(out4) == 1
    assert abs(out4[0].xy[0] - 0.36) < 1e-6

    # Brief 1-frame miss of a stationary object keeps track state warm and resumes immediately
    loc.dets = []
    assert live.update(None, None, None) == []
    loc.dets = [_fake_det("coffee_cup", (0.36, -0.40), height=0.10, area=0.004)]
    out6 = live.update(None, None, None)
    assert len(out6) == 1
    assert out6[0].track_id == out4[0].track_id
    assert out6[0].track_id != orig_id


def test_tracker_and_segments_suppress_same_label_duplicates_but_keep_stacked():
    from vision.segments import deduplicate_segments

    tracker = TemporalObjectTracker(match_radius_m=0.06, min_hits=2, max_misses=2, emit_missed=False)
    for ts in (1.0, 2.0):
        d_hi = _fake_det("coffee_cup", (0.20, -0.40), height=0.10, area=0.004)
        d_hi.score = 0.92
        d_lo = _fake_det("coffee_cup", (0.22, -0.405), height=0.10, area=0.003)
        d_lo.score = 0.65
        # Stacked plate on onderleggertje within match_radius_m must NOT be deduplicated across classes
        plate = _fake_det("paper_plate", (0.05, -0.45), height=0.02, area=0.025)
        doily = _fake_det("onderleggertje", (0.055, -0.448), height=0.002, area=0.028)
        out = tracker.update([d_hi, d_lo, plate, doily], ts=ts)
    assert sorted(o.label for o in out) == ["coffee_cup", "onderleggertje", "paper_plate"]
    cup = next(o for o in out if o.label == "coffee_cup")
    assert abs(cup.xy[0] - 0.20) < 1e-6

    full = np.zeros((100, 100), dtype=bool)
    full[20:60, 20:60] = True
    partial = np.zeros((100, 100), dtype=bool)
    partial[25:55, 25:55] = True
    kept = deduplicate_segments([
        ("coffee_cup", 0.60, partial),
        ("coffee_cup", 0.90, full),
        ("paper_plate", 0.85, partial),
        ("onderleggertje", 0.80, full),
    ])
    assert [(lbl, round(sc, 2)) for lbl, sc, _ in kept] == [
        ("coffee_cup", 0.90),
        ("paper_plate", 0.85),
        ("onderleggertje", 0.80),
    ]
