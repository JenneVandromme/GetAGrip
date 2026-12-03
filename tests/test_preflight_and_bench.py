"""Tests for morning_preflight.py, vision_replay_bench.py, and perception_mjpeg.py."""

from __future__ import annotations

from http.server import ThreadingHTTPServer
from pathlib import Path
import threading
import urllib.request

import numpy as np

from scripts.morning_preflight import check_calibrations_and_poses, check_offline_assets, run_preflight
from scripts.perception_mjpeg import FrameHub, draw_bus_overlay, make_handler
from scripts.vision_replay_bench import format_markdown_report, inspect_recorded_clips, run_depth_noise_benchmark


def test_morning_preflight_runs_cleanly_in_sim():
    results = run_preflight(sim=True, skip_ik=False)
    by_name = {r.name: r for r in results}
    assert by_name["Fairino URDF/MuJoCo model"].status == "PASS"
    assert by_name["Halberd fingers_calibration.h"].status == "PASS"
    assert by_name["poses/touch2.json"].status == "PASS"
    # Every SET_ORDER object passes IK in sim
    for lbl in ("onderleggertje", "paper_plate", "paper_napkin", "coffee_cup"):
        assert by_name[f"Pick+Place {lbl}"].status == "PASS"
    # No hard FAILs in offline sim preflight
    assert not any(r.status == "FAIL" for r in results)


def test_vision_replay_bench_synthetic_noise_and_recorded_clips(tmp_path):
    rows = run_depth_noise_benchmark(noise_levels_mm=(0.0, 4.0), trials_per_level=1, seed=7)
    assert len(rows) == 2
    assert rows[0]["recall_pct"] >= 75.0
    assert rows[0]["mean_xy_err_mm"] is not None and rows[0]["mean_xy_err_mm"] < 20.0

    # Synthetic ZED clip matching data/zed_20261203 schema (works on fresh clones without gitignored data/)
    np.savez(
        tmp_path / "clip_test_0001.npz",
        color=np.zeros((120, 160, 3), dtype=np.uint8),
        depth=np.full((120, 160), 950, dtype=np.uint16),
        K=np.eye(3),
        ts=np.array(0.0),
    )
    clips = inspect_recorded_clips(tmp_path)
    assert len(clips) == 1
    assert clips[0]["valid_depth_pct"] == 100.0
    assert clips[0]["median_depth_m"] == 0.95

    md = format_markdown_report(rows, clips)
    assert "Depth Noise" in md and "clip_test_0001.npz" in md


def test_perception_mjpeg_serves_index_and_snapshot():
    hub = FrameHub()
    img = draw_bus_overlay(np.zeros((120, 160, 3), dtype=np.uint8), {"phase": "set_table", "prompt": "testing"})
    hub.update(img)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(hub))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        r_idx = urllib.request.urlopen(f"http://127.0.0.1:{port}/")
        assert r_idx.status == 200 and b"stream.mjpg" in r_idx.read()
        r_snap = urllib.request.urlopen(f"http://127.0.0.1:{port}/snapshot.jpg")
        jpg = r_snap.read()
        assert r_snap.status == 200 and jpg[:2] == b"\xff\xd8"  # valid JPEG SOI header
    finally:
        srv.shutdown()
        srv.server_close()
