"""Tests for object-detection ROI filtering, robot/clutter false-positive rejection, and gesture ROI exemption."""

from __future__ import annotations

import threading
import time

import numpy as np

from ipc.bus import Bus, BusServer
from tests.test_api import FakeZed
from tests.test_locate import BOARD_ORIGIN, BOARD_YAW, K, FakeSegmenter, look_at, objects, render
from vision.calibration import calibrate_board
from vision.hands import Hand
from vision.locate import Locator, filter_segments_by_depth
from vision.node import TOPIC_GESTURES, PerceptionNode
from vision.roi import DEFAULT_ROI, ImageROI, parse_roi


def test_default_roi_file_loads_and_crops_cleanly():
    roi = ImageROI.load(DEFAULT_ROI)
    assert roi.rect == (0.32, 0.34, 0.74, 0.96)
    assert roi.exclude_rects == [(0.0, 0.0, 0.36, 0.65)]
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    crop, (ox, oy) = roi.crop(img)
    assert (ox, oy) == (int(np.floor(0.32 * 1280)), int(np.floor(0.34 * 720)))
    assert crop.shape[0] > 0 and crop.shape[1] > 0
    m = roi.mask((720, 1280))
    assert not m[int(0.50 * 720), int(0.34 * 1280)]  # robot base corner excluded
    assert m[int(0.57 * 720), int(0.52 * 1280)]      # table center included


def test_image_roi_mask_exclude_and_json_roundtrip(tmp_path):
    roi = ImageROI(rect=(0.2, 0.2, 0.8, 0.9), exclude_rects=[(0.2, 0.2, 0.3, 0.4)], note="test")
    p = roi.save(tmp_path / "roi.json")
    loaded = parse_roi(p)
    assert loaded == roi

    mask_inside = np.zeros((100, 100), dtype=bool)
    mask_inside[50:70, 50:70] = True
    mask_outside = np.zeros((100, 100), dtype=bool)
    mask_outside[0:15, 0:15] = True
    mask_excluded = np.zeros((100, 100), dtype=bool)
    mask_excluded[22:38, 22:28] = True

    kept = loaded.filter_segments(
        [("coffee_cup", 0.9, mask_inside), ("coffee_cup", 0.9, mask_outside), ("coffee_cup", 0.9, mask_excluded)],
        (100, 100),
    )
    assert len(kept) == 1
    assert int(kept[0][2].sum()) == 400


def test_locator_rejects_tall_arm_oversized_cup_and_base_blobs():
    rng = np.random.default_rng(3)
    T_true = look_at((0.55, -0.55, 0.85), (0.55, 0.0, 0.0))
    empty, _ = render(T_true, [], rng)
    cal, _ = calibrate_board(empty, K, BOARD_ORIGIN, BOARD_YAW)
    img, depth = render(T_true, objects(), rng)
    idx_map = render.idx

    # 1. Fake a tall robot-arm blob (above max_height = 0.25m) over an empty region
    arm_mask = np.zeros(img.shape[:2], dtype=bool)
    arm_mask[100:220, 200:320] = True
    depth_with_arm = depth.copy()
    depth_with_arm[arm_mask] = 0.35  # very close to camera -> well above table_z + 0.25m

    # 2. Fake an oversized "coffee_cup" (0.28m x 0.28m on the table, like a robot base)
    objs_with_giant = objects() + [("coffee_cup", "disc", (0.22, -0.30), 0.14, 0.0, 0.11, (240, 240, 240))]
    img2, depth2 = render(T_true, objs_with_giant, rng)
    idx2 = render.idx
    depth2[arm_mask] = 0.35

    class _MixedSeg:
        def segment(self, bgr):
            return [
                ("paper_plate", 0.85, idx2 == 0),
                ("coffee_cup", 0.90, idx2 == 1),
                ("paper_napkin", 0.80, idx2 == 2),
                ("paper_plate", 0.75, idx2 == 3),
                ("coffee_cup", 0.85, idx2 == 4),     # oversized 0.28m cup -> rejected by SIZE_RANGE
                ("coffee_cup", 0.70, arm_mask),      # tall arm link -> rejected by max_height
            ]

    dets = Locator(cal, segmenter=_MixedSeg()).locate(img2, depth2, K)
    # Only the 4 real challenge objects survive; both robot false positives are dropped
    assert sorted(d.label for d in dets) == ["coffee_cup", "onderleggertje", "paper_napkin", "paper_plate"]

    # Also verify robot-base keepout around (0, 0) rejects a real-sized cup at (0.05, 0.05)
    objs_at_base = objects() + [("coffee_cup", "disc", (0.05, 0.05), 0.04, 0.0, 0.11, (240, 240, 240))]
    img3, depth3 = render(T_true, objs_at_base, rng)
    seg3 = FakeSegmenter(render.idx, ["paper_plate", "coffee_cup", "paper_napkin", "paper_plate", "coffee_cup"])
    dets3 = Locator(cal, segmenter=seg3, min_base_radius=0.15).locate(img3, depth3, K)
    assert sorted(d.label for d in dets3) == ["coffee_cup", "onderleggertje", "paper_napkin", "paper_plate"]
    cup3 = next(d for d in dets3 if d.label == "coffee_cup")
    assert np.hypot(*cup3.xy) >= 0.15

    # Also verify a lid sitting ON TOP of a coffee cup (~0.115 m above table) is accepted when labelled "lid"
    objs_with_stacked_lid = objects() + [("lid", "disc", (0.50, -0.25), 0.038, 0.0, 0.115, (240, 240, 240))]
    img4, depth4 = render(T_true, objs_with_stacked_lid, rng)
    seg4 = FakeSegmenter(render.idx, ["paper_plate", "coffee_cup", "paper_napkin", "paper_plate", "lid"])
    dets4 = Locator(cal, segmenter=seg4).locate(img4, depth4, K)
    lid4 = next(d for d in dets4 if d.label == "lid")
    assert 0.10 <= lid4.height <= 0.13


def test_filter_segments_by_depth_rejects_oversized_cup():
    K_zed = np.array([[531.0, 0.0, 640.0], [0.0, 531.0, 360.0], [0.0, 0.0, 1.0]])
    depth = np.full((720, 1280), 0.60, dtype=np.float32)

    # Real cup at 0.60 m: ~62 px x 90 px -> ~7 cm x 10 cm, area ~ 0.006 m^2
    real_cup = np.zeros((720, 1280), dtype=bool)
    real_cup[350:440, 600:662] = True

    # Robot base at 0.60 m labelled as cup: 220 px x 240 px -> ~25 cm x 27 cm
    robot_base = np.zeros((720, 1280), dtype=bool)
    robot_base[300:540, 200:420] = True

    kept = filter_segments_by_depth([("coffee_cup", 0.9, real_cup), ("coffee_cup", 0.85, robot_base)], depth, K_zed)
    assert len(kept) == 1
    assert int(kept[0][2].sum()) == int(real_cup.sum())


def test_perception_node_roi_filters_objects_but_not_gestures():
    rng = np.random.default_rng(5)
    T_true = look_at((0.55, -0.55, 0.85), (0.55, 0.0, 0.0))
    empty, _ = render(T_true, [], rng)
    cal, _ = calibrate_board(empty, K, BOARD_ORIGIN, BOARD_YAW)
    img, depth = render(T_true, objects(), rng)
    idx_map = render.idx

    # ROI includes cup (u=736..805, v=175..266) and excludes onderleggertje (u=429..639, v=448..655)
    roi = ImageROI(rect=(0.55, 0.20, 0.80, 0.45))

    # Build a fake Hand outside the object ROI (top-left corner u=50..150, v=50..180) with open palm
    pts = np.zeros((21, 2), dtype=np.float32)
    pts[0] = [100, 180]
    for mcp, pip, tip, x in ((5, 6, 8, 70), (9, 10, 12, 95), (13, 14, 16, 120), (17, 18, 20, 145)):
        pts[mcp] = [x, 120]
        pts[pip] = [x, 90]
        pts[tip] = [x, 55]
    pts[1], pts[2], pts[3], pts[4] = [75, 160], [60, 140], [45, 125], [35, 110]
    hand_outside_roi = Hand(
        points=pts,
        z=np.zeros(21, dtype=np.float32),
        side="Right",
        score=0.95,
        world=None,
    )

    class _FakeHandDetector:
        mirrored = False

        def __call__(self, bgr, ts):
            # Must receive the FULL image, not cropped to the object ROI!
            assert bgr.shape[:2] == (720, 1280)
            return [hand_outside_roi]

        def close(self):
            pass

    seg = FakeSegmenter(idx_map, ["paper_plate", "coffee_cup", "paper_napkin", "paper_plate"])
    gestures_seen: list[dict] = []
    got_gesture = threading.Event()

    with BusServer(port=0) as srv:
        with (
            Bus(srv.address, name="test-node", auto_start=False) as bus_node,
            Bus(srv.address, name="test-sub", auto_start=False) as bus_sub,
        ):
            def _on_gesture(_topic, data, _env):
                gestures_seen.append(data)
                got_gesture.set()

            bus_sub.subscribe(TOPIC_GESTURES, _on_gesture)
            node = PerceptionNode(
                bus_node,
                cam=FakeZed(img, depth, 100.0),
                table_calib=cal,
                seg=seg,
                roi=roi,
                hand_det=_FakeHandDetector(),
                hold_time=0.01,
                frames=1,
                show=False,
            )
            try:
                objs = node.scan_objects()
                labels = {o.label for o in objs}
                assert "coffee_cup" in labels
                assert "onderleggertje" not in labels  # outside ROI -> filtered out

                assert node.step_once() is True
                time.sleep(0.02)
                assert node.step_once() is True
                assert got_gesture.wait(timeout=1.0)
                assert gestures_seen[-1]["pose"] == "open_palm"  # hand outside ROI STILL detected!
            finally:
                node.close()


def test_clean_mask_drops_spike_and_fills_holes():
    import cv2

    from vision.segments import clean_mask

    m = np.zeros((300, 300), bool)
    cv2.circle(m.view(np.uint8), (150, 150), 80, 1, -1)
    m[150:152, 230:290] = True  # thin spike leaking out of the disc
    m[140:150, 140:150] = False  # hole (lace)
    out = clean_mask(m)
    assert not out[150:152, 262:290].any() and out[145, 145] and out[150, 150]


def test_mask_chroma_ignores_lace_holes():
    from vision.segments import flat_round_label, mask_chroma

    lab = np.full((40, 40, 3), 128, np.float32)
    lab[..., 0] = 120  # table showing through the holes: darker, coloured
    lab[..., 2] = 128 + 30
    mask = np.ones((40, 40), bool)
    assert flat_round_label(mask_chroma(lab, mask)) == "paper_plate"  # solid kraft
    lab[:, ::2, 0], lab[:, ::2, 2] = 240, 128  # white threads on half the pixels
    assert flat_round_label(mask_chroma(lab, mask)) == "onderleggertje"


def test_sim_goes_through_detect_live_and_overlay(tmp_path):
    """The simulator uses the same ObjectLocator.detect / LiveDetector / overlay path as a real camera."""
    from sim.fairino.sim_objects import spawn_demo_set
    from vision.api import ObjectLocator
    from vision.camera import FairinoSimCamera
    from vision.live import LiveDetector
    from vision.overlay import detections_to_segments, draw_segments

    scene = tmp_path / "scene.json"
    spawn_demo_set(path=scene)
    cam = FairinoSimCamera(scene_path=scene)
    loc = ObjectLocator(cam, frames=1)
    live = LiveDetector(loc)
    for _ in range(3):
        img = cam.read()
        dets = live.update(img, cam.read_depth(), cam.K)
    truth = sorted(d.label for d in cam.last_detections)
    assert len(truth) == 4 and sorted(d.label for d in dets) == truth  # colour rule agrees with sim colours
    assert draw_segments(img, detections_to_segments(dets, img.shape[:2])).shape == img.shape


def test_fit_flat_round_threshold():
    from vision.segments import fit_flat_round_threshold

    thr, margin = fit_flat_round_threshold([11, 15, 16], [5, 8, 9])
    assert thr == 10.0 and margin == 1.0
    assert fit_flat_round_threshold([9, 15], [10, 5]) is None  # overlap
    assert fit_flat_round_threshold([], [5]) is None


def test_tracker_votes_flat_round_by_median_chroma():
    from vision.detect import Detection
    from vision.tracker import TemporalObjectTracker

    tr = TemporalObjectTracker(min_hits=2, window=5)
    for chroma, lbl in [(14, "paper_plate"), (9.5, "onderleggertje"), (13, "paper_plate"), (9.0, "onderleggertje"),
                        (15, "paper_plate")]:
        d = Detection(lbl, (10.0, 10.0), 0.0, (5.0, 5.0), 100.0, np.zeros((0, 1, 2), np.float32), 0.9)
        d.xy, d.height, d.chroma = (0.3, -0.3), 0.02, chroma
        d.closing_yaw, d.length, d.width, d.area_m2 = 0.0, 0.18, 0.18, 0.0257
        out = tr.update([d])
    assert out[0].label == "paper_plate"  # median chroma 13 >= 10, regardless of the flickering per-frame label


def test_roi_filter_keeps_full_mask():
    from vision.roi import ImageROI

    roi = ImageROI(rect=(0.0, 0.0, 1.0, 1.0), exclude_rects=[(0.0, 0.0, 0.2, 1.0)])
    m = np.zeros((100, 100), bool)
    m[40:60, 10:50] = True  # 10 of 40 columns inside the exclusion zone
    (_, _, out), = roi.filter_segments([("paper_plate", 0.9, m)], (100, 100))
    assert out.sum() == m.sum()
