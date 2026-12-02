"""Robot interface: sim backend, and real backend without/with a fake pylibfranka."""

import sys

import numpy as np
import pytest

from robot.base import SafetyError
from robot.transforms import pose_matrix, top_down_quat


def test_sim_backend_move_and_gripper(sim_robot):
    r = sim_robot
    target = [0.5, 0.1, 0.2]
    r.move_to_pose(target, top_down_quat(0.3))
    st = r.get_state()
    assert np.linalg.norm(st.tcp_pos - target) < 0.003
    r.move_to_pose([0.5, 0.1, 0.1], linear=True)
    assert abs(r.get_state().tcp_pos[2] - 0.1) < 0.003
    assert r.gripper_move(0.04)
    assert abs(r.get_state().gripper_width - 0.04) < 0.003
    assert not r.gripper_grasp(0.03, force=10)  # nothing between the fingers
    r.move_home()


def test_safety_box_blocks_table_collision(sim_robot):
    with pytest.raises(SafetyError):
        sim_robot.move_to_pose([0.5, 0.0, -0.05], top_down_quat(0))


def test_real_backend_without_pylibfranka(monkeypatch):
    monkeypatch.setitem(sys.modules, "pylibfranka", None)  # makes `import pylibfranka` fail
    from robot.real_backend import RealBackend, RealBackendUnavailable

    with pytest.raises(RealBackendUnavailable):
        RealBackend("172.16.0.2")
    # Dry run still works offline (plans, prints, never moves)
    with RealBackend("172.16.0.2", dry_run=True) as r:
        r.move_to_pose([0.5, 0.0, 0.2], top_down_quat(0))
        assert r.gripper_grasp(0.03)
        assert np.linalg.norm(r.get_state().tcp_pos - [0.5, 0, 0.2]) < 1e-3


@pytest.fixture
def fake_plf(monkeypatch):
    import tests.fake_pylibfranka as fake
    from robot.kinematics import Kinematics

    kin = Kinematics()
    fake.Robot.fk = staticmethod(lambda q: pose_matrix(*kin.fk(q)))
    monkeypatch.setitem(sys.modules, "pylibfranka", fake)
    return fake


def test_real_backend_control_loop_with_fake(fake_plf):
    from robot.real_backend import RealBackend

    with RealBackend("1.2.3.4", confirm=False, speed_factor=0.2) as r:
        assert r.check_fk_consistency() < 1e-6
        r.move_to_pose([0.45, -0.1, 0.25], top_down_quat(0.5))
        assert np.linalg.norm(r.get_state().tcp_pos - [0.45, -0.1, 0.25]) < 1e-3
        assert r._robot.commands > 100  # really ran a 1 kHz loop
        r.move_to_pose([0.45, -0.1, 0.15], linear=True)
        assert r.gripper_grasp(0.03, force=500)  # force gets clamped by SafetyLimits


def test_real_backend_reflex_recovery(fake_plf):
    from robot.real_backend import RealBackend, RobotMotionError

    with RealBackend("1.2.3.4", confirm=False) as r:
        r._robot.fail_next = True
        with pytest.raises(RobotMotionError):
            r.move_to_pose([0.45, 0.1, 0.3], top_down_quat(0))
        assert r._robot.recoveries == 1
        r.move_to_pose([0.45, 0.1, 0.3], top_down_quat(0))  # works again after recovery
