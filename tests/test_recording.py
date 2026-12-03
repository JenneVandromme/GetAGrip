"""Recorded ZED frames: save_frame/load_frame round trip and the replay camera (dir, glob, loop)."""

import numpy as np


def test_save_and_replay_frames(tmp_path):
    from vision.camera import load_frame, open_camera, save_frame

    K = np.array([[700.0, 0, 640], [0, 700.0, 360], [0, 0, 1]])
    rng = np.random.default_rng(0)
    for i, tag in enumerate(["board", "board", "objects"]):
        color = rng.integers(0, 255, (72, 128, 3), np.uint8)
        depth = rng.uniform(0.4, 1.2, (72, 128)).astype(np.float32)
        depth[0, :10] = np.nan
        save_frame(tmp_path / f"{tag}_{i:04d}.npz", color, depth, K, 1000.0 + i)
    c, d, k, ts = load_frame(tmp_path / "objects_0002.npz")
    assert c.dtype == np.uint8 and np.isnan(d[0, :10]).all() and np.nanmax(np.abs(d - depth)) < 0.0006
    assert np.allclose(k, K) and ts == 1002.0

    cam = open_camera(f"replay:{tmp_path}/board_*.npz")
    assert [cam.read() is not None and cam.stamp for _ in range(3)] == [1000.0, 1001.0, 1000.0]  # loops
    assert np.allclose(cam.K, K) and cam.read_depth().shape == (72, 128)
    assert len(open_camera(f"replay:{tmp_path}").files) == 3
