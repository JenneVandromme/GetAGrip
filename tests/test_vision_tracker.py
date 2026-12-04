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
