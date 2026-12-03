import numpy as np

from tasks.finger_compensation import FingerCompensation, ParallelogramFinger


def test_parallelogram_tip_matches_dwengo_geometry():
    out, down = ParallelogramFinger().tip(np.array([0.0, 100.0]))
    assert abs(2 * out[0] - 0.079) < 1e-3  # Dwengo example: 79 mm max opening
    assert abs(down[0] + 0.0142) < 2e-4 and abs(out[1]) < 1e-9 and abs(down[1]) < 1e-9


def test_lift_keeps_lowest_tip_on_table():
    T0 = np.eye(4)
    T0[:3, :3] = np.diag([1.0, -1.0, -1.0])  # pointing down
    comp = FingerCompensation(T0, left=(0, 100), right=(100, 100), speed=50)
    lifts = np.array([w.lift for w in comp.waypoints(dt=0.01)])
    assert comp.duration == 2.0 and lifts.min() >= 0 and lifts[0] == 0 and abs(lifts[-1]) < 1e-12
    assert abs(lifts.max() - 0.030 * (1 - np.sin(np.radians(65.4)))) < 1e-5  # dip at phi = 90 deg
    assert np.allclose(comp.pose_at(1.45)[:3, 3], [0, 0, lifts.max()], atol=1e-5)
