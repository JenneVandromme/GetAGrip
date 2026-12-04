"""Tests for Fairino workspace reachability mapper and pitch chart generator."""

from __future__ import annotations

from scripts.generate_pitch_plots import plot_finger_compensation, plot_sim_vs_real_fk
from scripts.workspace_reachability import compute_reachability_grid, format_ascii_map, plot_reachability


def test_workspace_reachability_grid_and_heatmap(tmp_path):
    data = compute_reachability_grid(x_range=(-0.30, 0.30), y_range=(-0.55, -0.35), step_m=0.15)
    assert data["coverage_pct"]["scrape"] > 0.0
    assert data["coverage_pct"]["cup"] > 0.0
    assert data["coverage_pct"]["lid_on_cup"] > 0.0
    txt = format_ascii_map(data)
    assert "Fairino FR3 Table Reachability Map" in txt
    png = plot_reachability(data, tmp_path / "reach.png")
    assert png.exists() and png.stat().st_size > 5000


def test_pitch_plot_generators(tmp_path):
    p1 = plot_finger_compensation(tmp_path / "comp.png")
    p2 = plot_sim_vs_real_fk(tmp_path / "fk.png")
    assert p1.exists() and p1.stat().st_size > 5000
    assert p2.exists() and p2.stat().st_size > 5000
