"""ShakeDetector on synthetic TCP traces (metres, 30 Hz)."""

import numpy as np

from tasks.handshake import ShakeDetector

FPS = 30
REF = np.array([0.4, 0.0, 0.3])


def run(zs_mm, still_s=2.0):
    det, states = ShakeDetector(REF), []
    zs = list(zs_mm) + [zs_mm[-1]] * int(still_s * FPS)
    for i, z in enumerate(zs):
        states.append(det.update(i / FPS, REF + [0, 0, z / 1000.0]))
    return det, states


def shake(cycles=2.0, amp_mm=25.0, hz=2.0, noise=0.0):
    t = np.arange(int(cycles / hz * FPS)) / FPS
    rng = np.random.default_rng(0)
    return amp_mm * np.sin(2 * np.pi * hz * t) + noise * rng.standard_normal(t.size)


def test_handshake_then_let_go():
    det, states = run(shake(noise=1.0))
    assert "shaking" in states and states[-1] == "done"


def test_one_bump_is_not_a_shake():
    zs = list(np.linspace(0, 30, 10)) + list(np.linspace(30, 0, 10))  # grab, lift once, put back
    det, states = run(zs)
    assert states[-1] == "touched"


def test_tiny_tremble_is_not_a_shake():
    det, states = run(shake(cycles=4, amp_mm=4, noise=1.0))
    assert "shaking" not in states


def test_still_holding_is_not_done():
    det = ShakeDetector(REF)
    zs = list(shake()) + [0.0] * 10  # shake, then keep moving a little (still holding)
    for i, z in enumerate(zs):
        det.update(i / FPS, REF + [0, 0, z / 1000.0])
    for i in range(60):
        st = det.update((len(zs) + i) / FPS, REF + [0, 0, 0.01 * np.sin(i / 3)])
    assert st == "shaking"


def test_run_handshake_sim_end_to_end():
    import sys
    import types
    from pathlib import Path
    import pytest

    pytest.importorskip("mujoco")
    from sim.fairino.model import fetch

    try:
        fetch(verbose=False)
    except RuntimeError:
        pytest.skip("Fairino model not downloaded")

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import airo_robots.manipulators.hardware.fairino as airo_fairino
    from sim.fairino.fake_sdk import FakeFairinoRPC
    from tasks.handshake import run_handshake

    fake = types.SimpleNamespace(Robot=types.SimpleNamespace(RPC=lambda ip: FakeFairinoRPC()))
    airo_fairino._import_fairino_api = lambda: fake
    robot = airo_fairino.Fairino("sim")
    try:
        robot.robot.Mode(0)
        q_start = np.asarray(robot.get_joint_configuration())

        class _SimHandGestures:
            def __init__(self):
                self.opened = False
                self.t0 = None

            def wait_for_open_palm(self):
                self.opened = True

            def sample_hand_y(self):
                import time
                if self.t0 is None:
                    self.t0 = time.perf_counter()
                dt = time.perf_counter() - self.t0
                # 2 Hz shake for 1.8 s (~3.6 strokes of +/- 30 mm), then hold still >= 1.5 s
                if dt < 1.8:
                    return 300.0 - 60.0 * np.sin(2.0 * np.pi * 2.0 * dt), 100.0
                return 300.0, 100.0

        g = _SimHandGestures()
        ok = run_handshake(robot, gestures=g, sim=True, joint_speed=1.0, shake_timeout=5.0)
        assert ok is True
        assert g.opened is True
        assert np.allclose(robot.get_joint_configuration(), q_start, atol=1e-2)
    finally:
        robot.close()
