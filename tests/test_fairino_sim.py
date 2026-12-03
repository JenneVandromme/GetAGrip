"""Simulated Fairino FR3: kinematics against real-robot readings, and the fake controller's behaviour."""

import time

import numpy as np
import pytest

pytest.importorskip("mujoco")
from sim.fairino.model import Kinematics, fetch  # noqa: E402

try:
    fetch(verbose=False)
except RuntimeError:
    pytest.skip("Fairino model not downloaded (run scripts/fetch_assets.py)", allow_module_level=True)

from sim.fairino.fake_sdk import FakeFairinoRPC  # noqa: E402
from sim.fairino.planner import plan_movej  # noqa: E402

# TCP positions read from the REAL controller on 2026-12-03 (fairino_check.py output, rounded to 1 mm)
REAL = [
    ([71.5, -35.5, 43.4, -153.1, -67.2, -44.9], [-0.030, -0.789, 0.190]),
    ([52.4, -39.6, 74.7, -153.0, -67.2, -44.9], [-0.212, -0.639, -0.024]),
    ([53.8, -69.0, 87.8, -160.6, -89.3, -44.9], [-0.289, -0.574, 0.213]),
]


@pytest.mark.parametrize("q, tcp", REAL)
def test_fk_matches_real_controller(q, tcp):
    k = Kinematics()
    err_mm = 1000 * np.linalg.norm(np.array(k.fk_pose(q)[:3]) / 1000 - np.array(tcp))
    assert err_mm < 2.0  # readings were rounded to 1 mm / 0.1 deg


def test_planner_synchronised_trapezoid():
    p = plan_movej([0] * 6, [90, 45, 0, 0, 0, 0], 100, 50, {"max_joint_vel_deg_s": 180, "max_joint_acc_deg_s2": 720})
    q_end, qd_end = p.sample(p.duration)
    assert np.allclose(q_end, [90, 45, 0, 0, 0, 0]) and np.allclose(qd_end, 0)
    q_mid, _ = p.sample(p.duration / 2)
    assert np.isclose(q_mid[1] / q_mid[0], 0.5)  # joints move together
    assert np.isclose(p.v_peak, 90)  # 180 deg/s * 50 %


def test_fake_controller_movej_and_faults():
    rpc = FakeFairinoRPC(start_joints_deg=[0, -90, 90, -90, -90, 0])
    try:
        assert rpc.MoveJ([10, -90, 90, -90, -90, 0], 1, 0, vel=100) != 0  # manual mode: refused
        assert rpc.Mode(0) == 0 and rpc.SetSpeed(100) == 0
        assert rpc.MoveJ([10, -90, 90, -90, -90, 0], 1, 0, vel=100) == 0
        t0 = time.time()
        while rpc.GetRobotMotionDone()[1] == 0 and time.time() - t0 < 5:
            time.sleep(0.02)
        assert np.allclose(rpc.GetActualJointPosDegree()[1], [10, -90, 90, -90, -90, 0], atol=1e-6)
        # target outside the soft limits -> fault (1, 17) like the real controller, then calls refused
        rpc.MoveJ([10, -90, 160, -90, -90, 0], 1, 0, vel=100)
        assert rpc.GetRobotErrorCode()[1] == [1, 17]
        assert rpc.GetActualJointPosDegree()[0] == 14
        assert rpc.ResetAllError() == 0 and rpc.GetRobotErrorCode()[1] == [0, 0]
    finally:
        rpc.CloseRPC()
