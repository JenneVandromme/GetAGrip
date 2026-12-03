"""RGB-D localisation (vision/locate.py) on a synthetic ZED frame: PnP pose from the sheet, background, 4 objects."""

import json

import cv2
import numpy as np

W, H = 1280, 720  # ZED HD720
K = np.array([[700.0, 0, 640], [0, 700.0, 360], [0, 0, 1]])
TABLE = (150, 175, 200)  # BGR light wood (see the object photo)
SHEET_ORIGIN, SHEET_YAW = (0.25, 0.30), np.radians(-90)


def look_at(eye, target):
    z = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    T[:3, 3] = eye
    return T


def sheet_raster(layout):
    """A4 at 0.5 mm/px, sheet frame centred, +Y up the page."""
    from vision.aruco_markers import dictionary

    img = np.full((594, 420), 255, np.uint8)
    s = int(layout["marker_size_m"] * 2000)
    for mid, (mx, my) in layout["markers"].items():
        m = cv2.aruco.generateImageMarker(dictionary(), int(mid), s)
        c, r = int(210 + mx * 2000 - s / 2), int(297 - my * 2000 - s / 2)
        img[r:r + s, c:c + s] = m
    return img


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


def render(T, objs, layout, rng):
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
    # sheet on the table
    c, sn = np.cos(SHEET_YAW), np.sin(SHEET_YAW)
    d = P[..., :2] - SHEET_ORIGIN
    sx, sy = d[..., 0] * c + d[..., 1] * sn, -d[..., 0] * sn + d[..., 1] * c
    col, row = np.round(210 + sx * 2000).astype(int), np.round(297 - sy * 2000).astype(int)
    on = ~hit & (col >= 0) & (col < 420) & (row >= 0) & (row < 594)
    ras = sheet_raster(layout)
    img[on] = ras[row[on], col[on], None]
    idx = heightfield(P[..., :2] + 0.0, objs)[1] if objs else np.full((H, W), -1)
    for i, o in enumerate(objs):
        img[hit & (idx == i)] = o[6]
    img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    depth = depth + rng.normal(0, 0.002, depth.shape)  # ~2 mm ZED-like noise
    render.idx = np.where(hit, idx, -1)  # object index per pixel (ground-truth masks)
    return img, depth


def test_locate_paper_objects(tmp_path):
    from vision.aruco_markers import make_marker_sheet
    from vision.calibration import calibrate, camera_pose_from_markers, markers_from_sheet
    from vision.locate import Background, Locator

    rng = np.random.default_rng(0)
    layout = json.loads(make_marker_sheet(tmp_path / "s.pdf").with_suffix(".json").read_text())
    refs = markers_from_sheet(layout, SHEET_ORIGIN, SHEET_YAW)
    T_true = look_at((0.55, -0.55, 0.85), (0.55, 0.0, 0.0))

    empty, _ = render(T_true, [], layout, rng)
    T, rms = camera_pose_from_markers(empty, refs, K)
    assert rms < 1.0 and np.linalg.norm(T[:3, 3] - T_true[:3, 3]) < 0.02
    cal = calibrate(empty, refs)
    cal.T_base_cam = T.tolist()

    img, depth = render(T_true, objects(), layout, rng)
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
    from vision.aruco_markers import make_marker_sheet
    from vision.calibration import calibrate, camera_pose_from_markers, markers_from_sheet
    from vision.locate import Locator

    rng = np.random.default_rng(0)
    layout = json.loads(make_marker_sheet(tmp_path / "s.pdf").with_suffix(".json").read_text())
    refs = markers_from_sheet(layout, SHEET_ORIGIN, SHEET_YAW)
    T_true = look_at((0.55, -0.55, 0.85), (0.55, 0.0, 0.0))
    empty, _ = render(T_true, [], layout, rng)
    cal = calibrate(empty, refs)
    cal.T_base_cam = camera_pose_from_markers(empty, refs, K)[0].tolist()

    img, depth = render(T_true, objects(), layout, rng)
    # model says: plate, cup, napkin correct; doily called "paper_plate" (as YOLOE at 640 px does)
    seg = FakeSegmenter(render.idx, ["paper_plate", "coffee_cup", "paper_napkin", "paper_plate"])
    dets = Locator(cal, segmenter=seg).locate(img, depth, K)  # no background needed
    found = {d.label: d for d in dets}
    assert sorted(found) == sorted(o[0] for o in objects()), [(d.label, d.model_label, d.height) for d in dets]
    assert found["onderleggertje"].model_label == "paper_plate"
    for label, _, c, *_ in objects():
        assert np.linalg.norm(np.subtract(found[label].xy, c)) < 0.015, (label, found[label].xy, c)
