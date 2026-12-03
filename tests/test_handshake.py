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
