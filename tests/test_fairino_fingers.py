"""fairino_fingers.py: horizontal / vertical finger orientation by turning joint 6 only (on the sim)."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from sim.fairino.model import fetch  # noqa: E402

try:
    fetch(verbose=False)
except RuntimeError:
    pytest.skip("Fairino model not downloaded (run scripts/fetch_assets.py)", allow_module_level=True)

import airo_robots.manipulators.hardware.fairino as airo_fairino  # noqa: E402
import fairino_fingers as ff  # noqa: E402

from sim.fairino.fake_sdk import FakeFairinoRPC  # noqa: E402

DOWN = [30, -90, 90, -90, -90, 0]  # tool pointing straight down
SIDEWAYS = [53.8, -69.0, 87.8, -160.6, -89.3, -44.9]  # a recorded real pose, tool ~sideways


def _robot(q0):
    fake = types.SimpleNamespace(Robot=types.SimpleNamespace(RPC=lambda ip: FakeFairinoRPC(start_joints_deg=q0)))
    airo_fairino._import_fairino_api = lambda: fake
    return airo_fairino.Fairino("sim")


@pytest.mark.parametrize("q0", [DOWN, SIDEWAYS])
@pytest.mark.parametrize("mode", ["horizontal", "vertical"])
def test_orient_fingers(q0, mode):
    robot = _robot(q0)
    try:
        args = types.SimpleNamespace(sim=True, speed=100, joint_speed=3.0)
        s = ff.Session(robot, robot.robot, args)
        p_before = robot.get_tcp_pose()[:3, 3]
        s.to_mode(mode)
        q = robot.get_joint_configuration()
        assert np.allclose(np.degrees(q[:5]), q0[:5], atol=1e-3)  # only joint 6 moved
        assert np.allclose(robot.get_tcp_pose()[:3, 3], p_before, atol=1e-4)  # TCP stayed put
        T = ff.tool_frame(robot, q)
        f = ff.finger_axis_world(T, s.cal["finger_axis_deg"])
        d, _ = ff.target_direction(T, mode)
        assert abs(abs(f @ d) - 1) < 1e-4  # finger line is on the target line
        if q0 is DOWN:  # relative to the robot: vertical = radial, horizontal = across
            r = T[:3, 3] * [1, 1, 0]
            r /= np.linalg.norm(r)
            assert abs(f @ r) > 0.9999 if mode == "vertical" else abs(f @ r) < 1e-4
        else:  # sideways: horizontal = flat, vertical = as upright as possible
            assert abs(f[2]) < 1e-4 if mode == "horizontal" else abs(f[2]) > 0.5
        s.close()
    finally:
        robot.close()
