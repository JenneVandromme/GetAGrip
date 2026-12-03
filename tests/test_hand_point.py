"""vision/hand_point.py calibration maths + the hover move of scripts/hand_point.py on the simulated arm."""

import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision.hand_point import FingertipAverager, HandPointCalibration

# a made-up camera: robot table point (x, y) [m] -> pixel, by a perspective homography
H_TRUE = np.array([[-900.0, 250.0, 300.0], [120.0, 700.0, 900.0], [0.15, 0.4, 1.0]])


def _pixels(xy):
    return cv2.perspectiveTransform(np.asarray(xy, np.float64).reshape(-1, 1, 2), H_TRUE).reshape(-1, 2)


def _calib(n=8, noise_px=1.0, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform([-0.4, -0.8], [0.2, -0.3], size=(n, 2))
    z = 0.02 + 0.01 * xy[:, 0]  # slightly tilted table
    px = _pixels(xy) + rng.normal(0, noise_px, (n, 2))
    return HandPointCalibration(pixels=px.tolist(), robot_xyz=np.column_stack([xy, z]).tolist(), image_size=[1280, 720])


def test_homography_recovers_table_points():
    c = _calib()
    assert c.ready
    e = c.errors_mm()
    assert e["fit_rms"] < 3 and e["loo_rms"] < 5  # 1 px noise ~ 1-2 mm at this scale
    p = c.pixel_to_robot(_pixels([[-0.1, -0.5]])[0])
    assert np.allclose(p[:2], [-0.1, -0.5], atol=0.004)
    assert abs(p[2] - (0.02 - 0.001)) < 0.002  # table plane


def test_workspace_and_minimum_points(tmp_path):
    c = _calib()
    assert c.inside([-0.1, -0.5]) and not c.inside([1.0, 1.0])
    assert not HandPointCalibration(pixels=c.pixels[:3], robot_xyz=c.robot_xyz[:3]).ready
    f = c.save(tmp_path / "hp.json")
    c2 = HandPointCalibration.load(f)
    assert c2.n == c.n and np.allclose(c2.pixel_to_robot(c.pixels[0]), c.pixel_to_robot(c.pixels[0]))


def test_fingertip_averager_rejects_motion(monkeypatch):
    import vision.hand_point as hp

    t = [0.0]
    monkeypatch.setattr(hp.time, "perf_counter", lambda: t[0])
    a = FingertipAverager(seconds=0.5)
    a.start()
    for i in range(10):
        t[0] = i * 0.06
        state, mean = a.add([100 + 0.5 * (i % 2), 200])
    assert state == "done" and np.allclose(mean, [100.25, 200], atol=0.3)
    t[0] = 1.0
    a.start()
    for i in range(10):
        t[0] = 1.06 + i * 0.06
        state, _ = a.add([100 + 10 * i, 200])
        if state != "busy":
            break
    assert state == "unsteady"


@pytest.mark.parametrize("start", [[30, -90, 90, -90, -90, 0],  # pointing straight down
                                   [60, -80, 100, -120, -60, -40]])  # tilted, like after dragging
def test_hover_move_on_sim_arm(start):
    pytest.importorskip("mujoco")
    from sim.fairino.model import fetch

    try:
        fetch(verbose=False)
    except RuntimeError:
        pytest.skip("Fairino model not downloaded")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import airo_robots.manipulators.hardware.fairino as airo_fairino
    import hand_point as script
    from airo_robots.awaitable_action import ACTION_STATUS_ENUM

    from sim.fairino.fake_sdk import FakeFairinoRPC

    fake = types.SimpleNamespace(Robot=types.SimpleNamespace(
        RPC=lambda ip: FakeFairinoRPC(start_joints_deg=start)))
    airo_fairino._import_fairino_api = lambda: fake
    robot = airo_fairino.Fairino("sim")
    try:
        args = types.SimpleNamespace(sim=True, speed=100, hover=0.05, linear_speed=0.25, keep_orientation=False)
        arm = script.Arm(robot, args)
        assert arm.arm()
        target = np.array([-0.35, -0.45, 0.02])
        moves = arm.plan_hover_moves(target)
        assert arm.unreachable(moves) is None
        assert arm.unreachable([np.eye(4) + _far()]) is not None
        for pose in moves:
            arm.start_linear(pose)
            assert arm.action.wait(timeout=30) == ACTION_STATUS_ENUM.SUCCEEDED
        T = arm.tcp()
        assert np.allclose(T[:3, 3], [-0.35, -0.45, 0.07], atol=0.002)  # above the target at hover height
        assert np.dot(T[:3, 2], [0, 0, -1]) > 0.9999  # gripper points straight down
        arm.close()
    finally:
        robot.close()


def _far():
    T = np.zeros((4, 4))
    T[:3, 3] = [3.0, 0.0, 0.5]  # 3 m away: out of reach
    return T


def test_pixel_to_robot_3d_uses_depth_and_falls_back_to_table_plane():
    from vision.calibration import TableCalibration
    from vision.hand_point import pixel_to_robot_3d

    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    # Camera 1.0 m directly above (0.2, -0.4), looking straight down (-Z in robot frame = +Z in camera frame)
    T = np.array([
        [1.0, 0.0, 0.0, 0.2],
        [0.0, -1.0, 0.0, -0.4],
        [0.0, 0.0, -1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    cal = TableCalibration(H=np.eye(3).tolist(), image_size=(640, 480), rms_error_mm=0.0, n_points=8,
                           table_z=0.0, T_base_cam=T.tolist())
    depth = np.full((480, 640), 0.85, dtype=np.float32)  # fingertip 15 cm above table
    p_3d, used_d = pixel_to_robot_3d((370.0, 240.0), depth, K, cal)
    assert used_d is True
    assert np.allclose(p_3d, [0.2 + 0.1 * 0.85, -0.4, 0.15], atol=1e-5)

    # NaN depth at fingertip -> intersects ray with table_z=0.0
    depth[:, :] = np.nan
    p_plane, used_d2 = pixel_to_robot_3d((370.0, 240.0), depth, K, cal)
    assert used_d2 is False
    assert np.allclose(p_plane, [0.2 + 0.1 * 1.0, -0.4, 0.0], atol=1e-5)
