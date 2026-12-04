import numpy as np
from scipy.spatial.transform import Rotation as R

from tasks.finger_compensation import FingerCompensation, ParallelogramFinger, firmware_servo_span_deg, perpendicular

DWENGO = ParallelogramFinger(phi_open_deg=154.2)  # Dwengo example geometry (= our first 144.5 deg calibration)

DOWN = np.diag([1.0, -1.0, -1.0])  # TCP z pointing down


def test_parallelogram_tip_matches_dwengo_geometry():
    out, down = DWENGO.tip(np.array([0.0, 100.0]))
    assert abs(2 * out[0] - 0.079) < 1e-3  # Dwengo example: 79 mm max opening
    assert abs(down[0] + 0.0142) < 2e-4 and abs(out[1]) < 1e-9 and abs(down[1]) < 1e-9


def tips_world(comp, t):
    """Both fingertips in the base frame (fully closed tips both at the TCP; constant offsets cancel)."""
    T = comp.pose_at(t)
    out, down = comp.finger.tip(comp.pct_at(t))
    c, a = T[:3, :3] @ np.array(comp.closing_axis), T[:3, :3] @ np.array(comp.approach_axis)
    return T[:3, 3] - out * c + down * a, T[:3, 3] + out * c + down * a  # left, right


def test_fixed_tip_stays_and_other_scrapes_at_same_height():
    comp = FingerCompensation(np.block([[DOWN, np.c_[[0.4, 0, 0.1]]], [0, 0, 0, 1]]), speed=50, fixed="right", finger=DWENGO)
    left0, right0 = tips_world(comp, 0)
    for t in np.linspace(0, comp.duration, 50):
        left, right = tips_world(comp, t)
        assert np.allclose(right, right0, atol=1e-12)  # fixed tip: exactly the same point
        assert abs(left[2] - right0[2]) < 1e-12  # moving tip: on the table the whole time
        assert np.allclose(comp.pose_at(t)[:3, :3], DOWN)  # never rotates
    assert np.allclose(tips_world(comp, comp.duration)[0], right0, atol=1e-12)  # closed: tips meet
    zs = np.array([comp.offset_at(t)[2] for t in np.linspace(0, comp.duration, 2001)])
    assert abs(zs.max() - (0.0142 + 0.0027)) < 2e-4 and abs(zs[-1] - 0.0142) < 2e-4  # up ~17 mm, ends +14.2
    assert abs(np.linalg.norm(comp.offset_at(comp.duration)[:2]) - 0.0395) < 2e-4  # 39.5 mm sideways


def test_perpendicular_keeps_yaw_and_points_down():
    T = np.eye(4)
    T[:3, :3] = (R.from_euler("x", 4, degrees=True) * R.from_matrix(DOWN)).as_matrix()
    P = perpendicular(T)
    assert np.allclose(P[:3, 2], [0, 0, -1]) and abs(P[:3, 0] @ [1, 0, 0] - 1) < 1e-9


def test_default_geometry_follows_firmware_calibration():
    span = firmware_servo_span_deg()
    assert span == 151.0  # fingers_calibration.h: both fingers 0 -> 151 deg
    f = ParallelogramFinger()
    assert f.phi_closed_deg == 65.4 and abs(f.phi_open_deg - (65.4 + 88.8 / 144.5 * span)) < 1e-9
