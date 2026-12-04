"""RGB-D localisation (vision/locate.py) on a synthetic ZED frame: ChArUco board pose, background, 4 objects."""

import json

import cv2
import numpy as np

W, H = 1280, 720  # ZED HD720
K = np.array([[700.0, 0, 640], [0, 700.0, 360], [0, 0, 1]])
TABLE = (150, 175, 200)  # BGR light wood (see the object photo)
BOARD_ORIGIN, BOARD_YAW = (0.25, 0.30), np.radians(-90)  # top of the page away from the robot


def look_at(eye, target):
    z = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    T[:3, 3] = eye
    return T


def board_page():
    """The ChArUco board as printed, 0.5 mm/px, read with the calib.io text on the left (page frame)."""
    from vision.calibration import charuco_board

    img = charuco_board().generateImage((560, 400), marginSize=0)  # OpenCV frame: 7 wide x 5 high
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)  # -> portrait 400 x 560: OpenCV origin at the top-right


def objects():
    # (label, kind, centre, size, yaw, height, BGR) -- the real objects: kraft plate, cream napkin, white cup + doily
    return [
        ("paper_plate", "disc", (0.50, 0.05), 0.115, 0.0, 0.02, (110, 160, 200)),
        ("coffee_cup", "disc", (0.75, 0.22), 0.045, 0.0, 0.11, (240, 240, 240)),
        ("paper_napkin", "box", (0.78, -0.15), (0.33, 0.2), np.radians(30), 0.004, (200, 228, 238)),
        ("onderleggertje", "disc", (0.42, -0.27), 0.13, 0.0, 0.001, (245, 245, 245)),
    ]


def heightfield(xy, objs):
    h = np.zeros(xy.shape[:-1])
    idx = np.full(xy.shape[:-1], -1)
    for i, (_, kind, c, size, yaw, ht, _) in enumerate(objs):
        d = xy - c
        if kind == "disc":
            inside = np.linalg.norm(d, axis=-1) <= size
        else:
            cs, sn = np.cos(yaw), np.sin(yaw)
            lx, ly = d[..., 0] * cs + d[..., 1] * sn, -d[..., 0] * sn + d[..., 1] * cs
            inside = (np.abs(lx) <= size[0] / 2) & (np.abs(ly) <= size[1] / 2)
        idx = np.where(inside & (ht > h), i, idx)
        h = np.where(inside, np.maximum(h, ht), h)
    return h, idx


def render(T, objs, rng):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) @ T[:3, :3].T
    t = T[:3, 3]
    hit_z = np.zeros((H, W))
    hit = np.zeros((H, W), bool)
    for z in np.arange(0.12, 0.0, -0.001):  # march down: first level inside an object = surface
        s = (z - t[2]) / rays[..., 2]
        xy = (rays * s[..., None] + t)[..., :2]
        new = ~hit & (heightfield(xy, objs)[0] >= z - 1e-9)
        hit_z[new] = z
        hit |= new
    s = (hit_z - t[2]) / rays[..., 2]
    P = rays * s[..., None] + t
    depth = s.copy()  # rays have unit camera-z, so s = Z in the camera frame
    img = np.empty((H, W, 3), np.uint8)
    img[:] = TABLE
    # ChArUco board on the table (page frame: origin centre, +X right, +Y up)
    c, sn = np.cos(BOARD_YAW), np.sin(BOARD_YAW)
    d = P[..., :2] - BOARD_ORIGIN
    sx, sy = d[..., 0] * c + d[..., 1] * sn, -d[..., 0] * sn + d[..., 1] * c
    col, row = np.floor((sx + 0.10) * 2000).astype(int), np.floor((0.14 - sy) * 2000).astype(int)
    on = ~hit & (col >= 0) & (col < 400) & (row >= 0) & (row < 560)
    page = board_page()
    img[on] = page[row[on], col[on], None]
    idx = heightfield(P[..., :2] + 0.0, objs)[1] if objs else np.full((H, W), -1)
    for i, o in enumerate(objs):
        img[hit & (idx == i)] = o[6]
        if o[0] == "onderleggertje":  # the lace: a ring of small eyelets showing the table (vision.segments.lace_score)
            d = P[..., :2] - o[2]
            r, a = np.linalg.norm(d, axis=-1), np.arctan2(d[..., 1], d[..., 0])
            ring = (r > 0.62 * o[3]) & (r < 0.9 * o[3])
            spot = ((r / 0.012) % 1.0 < 0.7) & (((a * r) / 0.012) % 1.0 < 0.7)
            img[hit & (idx == i) & ring & spot] = TABLE
    img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    depth = depth + rng.normal(0, 0.002, depth.shape)  # ~2 mm ZED-like noise
    render.idx = np.where(hit, idx, -1)  # object index per pixel (ground-truth masks)
    return img, depth


def test_locate_paper_objects(tmp_path):
    from vision.calibration import calibrate_board
    from vision.locate import Background, Locator

    rng = np.random.default_rng(0)
    T_true = look_at((0.55, -0.55, 0.85), (0.55, 0.0, 0.0))

    empty, _ = render(T_true, [], rng)
    cal, rep = calibrate_board(empty, K, BOARD_ORIGIN, BOARD_YAW)
    T = rep["T_base_cam"]
    assert len(rep["corners"]) >= 16 and rep["rms_px"] < 0.5, (rep["corners"], rep["rms_px"])
    assert np.linalg.norm(T[:3, 3] - T_true[:3, 3]) < 0.01 and np.allclose(T[:3, :3], T_true[:3, :3], atol=0.01)

    img, depth = render(T_true, objects(), rng)
    dets = Locator(cal, Background.capture([empty])).locate(img, depth, K)
    found = {d.label: d for d in dets}
    assert sorted(found) == sorted(o[0] for o in objects()), [(d.label, d.area_m2, d.circularity, d.height) for d in dets]
    for label, _, c, size, _, ht, _ in objects():
        d = found[label]
        assert np.linalg.norm(np.subtract(d.xy, c)) < 0.015, (label, d.xy, c)
        assert abs(d.height - ht) < 0.01, (label, d.height, ht)
    assert abs(found["coffee_cup"].width - 0.09) < 0.015
    assert abs(found["paper_napkin"].length - 0.33) < 0.02 and abs(found["paper_napkin"].width - 0.2) < 0.02


class FakeSegmenter:
    """Stands in for YoloeSegmenter: true masks, but YOLOE's mistakes seen on the real photo at 640 px."""

    def __init__(self, idx, labels):
        self.idx, self.labels = idx, labels

    def segment(self, bgr):
        return [(lbl, 0.8, self.idx == i) for i, lbl in enumerate(self.labels)]


def test_locate_with_segmenter_fixes_labels_by_height(tmp_path):
    from vision.calibration import calibrate_board
    from vision.locate import Locator

    rng = np.random.default_rng(0)
    T_true = look_at((0.55, -0.55, 0.85), (0.55, 0.0, 0.0))
    empty, _ = render(T_true, [], rng)
    cal, _ = calibrate_board(empty, K, BOARD_ORIGIN, BOARD_YAW)

    img, depth = render(T_true, objects(), rng)
    # model says: plate, cup, napkin correct; doily called "paper_plate" (as YOLOE at 640 px does)
    seg = FakeSegmenter(render.idx, ["paper_plate", "coffee_cup", "paper_napkin", "paper_plate"])
    dets = Locator(cal, segmenter=seg).locate(img, depth, K)  # no background needed
    found = {d.label: d for d in dets}
    assert sorted(found) == sorted(o[0] for o in objects()), [(d.label, d.model_label, d.height) for d in dets]
    assert found["onderleggertje"].model_label == "paper_plate"
    for label, _, c, *_ in objects():
        assert np.linalg.norm(np.subtract(found[label].xy, c)) < 0.015, (label, found[label].xy, c)


def test_flat_object_ignores_tall_occluder_and_cup_trims_flying_depth_pixels():
    from vision.calibration import TableCalibration
    from vision.locate import Locator

    # Oblique camera similar to venue ZED (32 deg pitch), table at z=0
    T_cam = look_at((-0.65, -0.35, 0.55), (0.15, -0.45, 0.0))
    cal = TableCalibration(H=np.eye(3).tolist(), image_size=(W, H), rms_error_mm=0.0, n_points=4,
                           table_z=0.0, T_base_cam=T_cam.tolist())
    loc = Locator(cal)
    # Build table plane depth
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) @ T_cam[:3, :3].T
    depth = (0.0 - T_cam[2, 3]) / rays[..., 2]
    P_tbl = rays * depth[..., None] + T_cam[:3, 3]
    bgr = np.full((H, W, 3), 220, np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 1. Flat napkin (20x10 cm) at (0.20, -0.50) whose bottom 3% mask pixels touch a 95 mm coffee cup rim in front
    nap_mask = (np.abs(P_tbl[..., 0] - 0.20) <= 0.10) & (np.abs(P_tbl[..., 1] + 0.50) <= 0.05)
    ys, xs = np.nonzero(nap_mask)
    occl = nap_mask & (v >= ys.max() - 2)  # small strip of cup rim overlapping the napkin
    d_nap = depth.copy()
    d_nap[occl] = (0.095 - T_cam[2, 3]) / rays[occl, 2]
    P, plane_xy = loc.geometry(d_nap, K)
    det_nap = loc.measure(nap_mask, "paper_napkin", 0.8, lab, P, plane_xy, P[..., 2])
    assert det_nap is not None
    assert abs(det_nap.length - 0.20) < 0.02 and abs(det_nap.width - 0.10) < 0.02
    assert np.hypot(det_nap.xy[0] - 0.20, det_nap.xy[1] + 0.50) < 0.015

    # 2. Coffee cup (94 mm tall, 70 mm diameter) + 4 flying background-bleed pixels at h=14 mm far behind it
    d_cup = depth.copy()
    # Rays hitting cylinder top disk at z=0.094, center (0.0, -0.50), radius 0.035
    s_top = (0.094 - T_cam[2, 3]) / rays[..., 2]
    xy_top = (rays * s_top[..., None] + T_cam[:3, 3])[..., :2]
    cup_top = np.hypot(xy_top[..., 0] - 0.0, xy_top[..., 1] + 0.50) <= 0.035
    d_cup[cup_top] = s_top[cup_top]
    # Add 4 flying pixels 60 mm behind the cup at h=14 mm inside the cup mask
    s_fly = (0.014 - T_cam[2, 3]) / rays[..., 2]
    xy_fly = (rays * s_fly[..., None] + T_cam[:3, 3])[..., :2]
    fly = (np.hypot(xy_fly[..., 0] - 0.075, xy_fly[..., 1] + 0.50) <= 0.008) & ~cup_top
    cup_mask = cup_top | fly
    d_cup[fly] = s_fly[fly]
    # Connect fly to cup_top via a thin bridge so single contour includes both, or test measure directly on merged mask
    cup_mask = cv2.morphologyEx(cup_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) > 0
    P2, plane_xy2 = loc.geometry(d_cup, K)
    det_cup = loc.measure(cup_mask, "coffee_cup", 0.85, lab, P2, plane_xy2, P2[..., 2])
    assert det_cup is not None
    assert det_cup.length < 0.085, f"cup length spiked to {det_cup.length*1000:.0f} mm"
    assert abs(det_cup.height - 0.094) < 0.01


def test_classify_flat_round_uses_signed_b_star_in_ambiguous_lace_band(monkeypatch):
    from vision import segments

    mask = np.zeros((100, 100), dtype=bool)
    mask[10:90, 10:90] = True
    gray = np.full((100, 100), 180, np.uint8)
    # Warm kraft plate (BGR: low blue -> b* > 0) vs cool white doily (BGR: high blue -> b* < 0)
    plate_lab = segments.to_lab(np.full((100, 100, 3), (120, 165, 195), np.uint8))
    doily_lab = segments.to_lab(np.full((100, 100, 3), (245, 225, 215), np.uint8))

    # Simulate fluted kraft plate / washed-out doily landing inside LACE_BAND (0.6..1.6) with WRONG model_label
    monkeypatch.setattr(segments, "lace_score", lambda g, m: 1.18)
    assert segments.classify_flat_round(gray, plate_lab, mask, model_label="onderleggertje")[0] == "paper_plate"
    assert segments.classify_flat_round(gray, doily_lab, mask, model_label="paper_plate")[0] == "onderleggertje"
    # Small mask (score=None) also uses signed b* rather than unsigned chroma (cool white has high unsigned chroma!)
    monkeypatch.setattr(segments, "lace_score", lambda g, m: None)
    assert segments.classify_flat_round(gray, plate_lab, mask, model_label="onderleggertje")[0] == "paper_plate"
    assert segments.classify_flat_round(gray, doily_lab, mask, model_label="paper_plate")[0] == "onderleggertje"


def test_lace_score_rejects_fluted_plate_rim_regardless_of_colour():
    from vision import segments

    # Synthetic fluted disc (R=55): alternating bright ridges and dark valleys around the rim annulus, neutral colour
    h, w = 160, 160
    yy, xx = np.mgrid[0:h, 0:w]
    dx, dy = xx - 80.0, yy - 80.0
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)
    mask = r <= 55.0
    gray = np.full((h, w), 160.0, np.float32)
    rim = mask & (r >= 35.0)
    gray[rim] += 38.0 * np.sin(36.0 * theta[rim])  # strong symmetric radial flutes
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    neutral_lab = segments.to_lab(np.repeat(gray_u8[..., None], 3, axis=-1))

    assert segments.lace_score(gray_u8, mask) == 0.0
    assert segments.classify_flat_round(gray_u8, neutral_lab, mask, model_label="onderleggertje")[0] == "paper_plate"


def test_tracker_uses_median_b_star_inside_lace_band():
    from vision.detect import Detection
    from vision.tracker import TemporalObjectTracker

    tr = TemporalObjectTracker(min_hits=2, window=5)
    for b_star, lbl in [(14.0, "paper_plate"), (12.0, "paper_plate"), (10.0, "onderleggertje")]:
        d = Detection(lbl, (10.0, 10.0), 0.0, (5.0, 5.0), 100.0, np.zeros((0, 1, 2), np.float32), 0.9)
        d.xy, d.height, d.lace, d.b_star = (0.3, -0.3), 0.02, 1.15, b_star
        d.closing_yaw, d.length, d.width, d.area_m2 = 0.0, 0.18, 0.18, 0.0257
        out = tr.update([d])
    assert out[0].label == "paper_plate"


def test_measure_corrects_oblique_cup_self_occlusion_and_keeps_flat_sheets_on_plane():
    from vision.calibration import TableCalibration
    from vision.locate import Locator

    T_cam = look_at((-0.65, -0.35, 0.48), (0.15, -0.45, -0.07))
    cal = TableCalibration(H=np.eye(3).tolist(), image_size=(W, H), rms_error_mm=0.0, n_points=4,
                           table_z=-0.07, T_base_cam=T_cam.tolist())
    loc = Locator(cal)

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) @ T_cam[:3, :3].T
    depth = (-0.07 - T_cam[2, 3]) / rays[..., 2]
    P_tbl = rays * depth[..., None] + T_cam[:3, 3]
    bgr = np.full((H, W, 3), 220, np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 1. Self-occluded coffee_cup at (0.05, -0.50): only front 46 mm of the 70 mm cylinder visible along camera ray
    cup_true = np.array([0.05, -0.50])
    ray = (cup_true - T_cam[:2, 3])
    ray /= np.linalg.norm(ray)
    perp = np.array([-ray[1], ray[0]])
    s_cup = (-0.07 + 0.094 - T_cam[2, 3]) / rays[..., 2]
    xy_cup = (rays * s_cup[..., None] + T_cam[:3, 3])[..., :2]
    rel = xy_cup - cup_true
    cup_front = (np.abs(rel @ perp) <= 0.035) & ((rel @ ray) >= -0.035) & ((rel @ ray) <= 0.011) & (
        np.linalg.norm(rel, axis=-1) <= 0.035
    )
    d_cup = depth.copy()
    d_cup[cup_front] = s_cup[cup_front]
    P_c, pl_c = loc.geometry(d_cup, K)
    det_cup = loc.measure(cup_front, "coffee_cup", 0.9, lab, P_c, pl_c, P_c[..., 2] - (-0.07))
    assert det_cup is not None
    # Corrected center should be within 3 mm of true cup axis (uncorrected was ~12 mm toward camera)
    assert np.hypot(det_cup.xy[0] - cup_true[0], det_cup.xy[1] - cup_true[1]) < 0.004

    # 2. Thin flat napkin (4 mm) with 8 mm stereo depth noise should stay on plane_xy (no radial stretch)
    nap_mask = (np.abs(P_tbl[..., 0] - 0.25) <= 0.10) & (np.abs(P_tbl[..., 1] + 0.50) <= 0.0515)
    rng = np.random.default_rng(1)
    d_nap = depth + rng.normal(0.0, 0.004, depth.shape)
    P_n, pl_n = loc.geometry(d_nap, K)
    det_nap = loc.measure(nap_mask, "paper_napkin", 0.85, lab, P_n, pl_n, P_n[..., 2] - (-0.07))
    assert det_nap is not None
    assert abs(det_nap.width - 0.103) < 0.006
    assert np.hypot(det_nap.xy[0] - 0.25, det_nap.xy[1] + 0.50) < 0.004
