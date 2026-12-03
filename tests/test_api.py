"""vision.api: SeenObject from a synthetic ZED frame, conventions, PickTarget, JSON round trip."""

import json

import numpy as np
import pytest

from tests.test_locate import BOARD_ORIGIN, BOARD_YAW, FakeSegmenter, K, look_at, objects, render


class FakeZed:
    """Same surface as vision.camera.ZedCamera: read(), read_depth(), K, stamp."""

    def __init__(self, img, depth, stamp):
        self.img, self.depth, self.K, self.stamp = img, depth, K, stamp

    def read(self):
        return self.img

    def read_depth(self):
        return self.depth

    def close(self):
        pass


@pytest.fixture(scope="module")
def seen(tmp_path_factory):
    from vision.api import ObjectLocator
    from vision.calibration import calibrate_board

    tmp = tmp_path_factory.mktemp("api")
    rng = np.random.default_rng(0)
    T_true = look_at((0.55, -0.55, 0.85), (0.55, 0.0, 0.0))
    empty, _ = render(T_true, [], rng)
    cal, _ = calibrate_board(empty, K, BOARD_ORIGIN, BOARD_YAW)
    img, depth = render(T_true, objects(), rng)
    seg = FakeSegmenter(render.idx, ["paper_plate", "coffee_cup", "paper_napkin", "paper_plate"])
    with ObjectLocator(FakeZed(img, depth, 1234.5), calib=cal, seg=seg) as v:
        return {o.label: o for o in v.get_objects()}


def test_seen_objects_follow_the_conventions(seen):
    from vision.api import LABELS

    assert sorted(seen) == sorted(LABELS)
    for label, kind, c, size, yaw, h, _ in objects():
        o = seen[label]
        assert o.stamp == 1234.5  # camera capture time, not processing time
        assert np.linalg.norm(o.position[:2] - c) < 0.015
        assert abs(o.position[2] - h) < 0.01 and abs(o.T_base_object[2, 3] - (o.table_z + o.height)) < 1e-9
        assert np.allclose(o.T_base_object[:3, 2], [0, 0, 1])  # z up
        if kind == "disc":
            assert o.yaw is None and np.allclose(o.T_base_object[:3, 0], [1, 0, 0])
    nap = seen["paper_napkin"]  # 0.33 x 0.2 box at 30 deg
    assert abs(nap.yaw - np.radians(30)) < np.radians(4)
    assert np.allclose(nap.T_base_object[:3, 0], [np.cos(nap.yaw), np.sin(nap.yaw), 0])
    assert abs(nap.length - 0.33) < 0.02 and abs(nap.width - 0.2) < 0.02
    assert seen["onderleggertje"].relabelled and seen["onderleggertje"].model_label == "paper_plate"
    assert not seen["coffee_cup"].relabelled


def test_pick_target_and_json_round_trip(seen, tmp_path):
    from vision.api import load_json, save_json

    cup = seen["coffee_cup"].to_pick_target()
    assert cup.name == "coffee_cup" and abs(cup.z_center - seen["coffee_cup"].height / 2) < 1e-9
    nap = seen["paper_napkin"].to_pick_target()
    assert abs(nap.yaw - (seen["paper_napkin"].yaw + np.pi / 2)) < 1e-9  # fingers close across the short side

    path = save_json(list(seen.values()), tmp_path / "objects.json")
    d = json.loads(path.read_text())
    assert d["schema"] == 1 and d["frame"] == "robot_base" and d["units"] == {"length": "m", "angle": "rad"}
    back = {o.label: o for o in load_json(path)}
    for k, o in seen.items():
        assert back[k].label == o.label and back[k].yaw == (None if o.yaw is None else round(o.yaw, 4))
        assert np.allclose(back[k].T_base_object, o.T_base_object, atol=1e-4)
        assert np.allclose(back[k].position, o.position, atol=1e-4)
    d["frame"] = "camera"
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        load_json(path)


def test_multiframe_stabilization_filters_false_positives_and_matches_point():
    from vision.api import ObjectLocator, match_object_at
    from vision.calibration import calibrate_board

    rng = np.random.default_rng(1)
    T_true = look_at((0.55, -0.55, 0.85), (0.55, 0.0, 0.0))
    empty, _ = render(T_true, [], rng)
    cal, _ = calibrate_board(empty, K, BOARD_ORIGIN, BOARD_YAW)
    img, depth = render(T_true, objects(), rng)
    idx_map = render.idx

    # Construct a spurious blob mask on an empty spot on the table
    bogus_mask = np.zeros(img.shape[:2], bool)
    bogus_mask[350:390, 620:660] = True

    class _SequenceSeg:
        def __init__(self):
            self.call = 0

        def segment(self, bgr):
            self.call += 1
            out = [
                ("paper_plate", 0.85, idx_map == 0),
                ("coffee_cup", 0.90, idx_map == 1),
                ("paper_napkin", 0.80, idx_map == 2),
                ("paper_plate", 0.75, idx_map == 3),  # relabelled to onderleggertje by height
            ]
            if self.call == 1:
                out.append(("coffee_cup", 0.60, bogus_mask))  # transient false positive (1 of 3 frames)
            if self.call == 2:
                out.append(("paper_napkin", 0.12, bogus_mask))  # below default min_confidence=0.25
            return out

    with ObjectLocator(FakeZed(img, depth, 2000.0), calib=cal, seg=_SequenceSeg(), frames=3) as v:
        objs = v.get_objects()

    assert sorted(o.label for o in objs) == ["coffee_cup", "onderleggertje", "paper_napkin", "paper_plate"]
    cup = next(o for o in objs if o.label == "coffee_cup")
    assert match_object_at(objs, cup.position) is cup
    assert match_object_at(objs, (5.0, 5.0)) is None
