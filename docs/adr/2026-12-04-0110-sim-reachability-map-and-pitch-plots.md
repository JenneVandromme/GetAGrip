# Fairino FR3 Table Reachability Mapper & Publication-Grade Pitch Metrics Pack

Status: Proposed (verified via pytest + live plot generation on real controller capture data)
Area: sim
Branch: feat/pitch-metrics-and-reachability   Owner: overnight engineering session

## Context
- Placing challenge objects on the venue table blindly led to unexpected Fairino IK/joint-limit failures (e.g., horizontal cup grasp folding J3 at r < 0.56 m radially, and top-down lid-on-cup exceeding the straight-down IK sphere at r > 0.55 m).
- The repo already contains real hardware validation datasets (`sim/fairino/reference/real_20261203-142348.json` with 304 controller FK samples) and exact kinematics (`tasks/finger_compensation.py`) that make compelling Day-2 pitch visuals.

## Decision
- **`scripts/workspace_reachability.py`**: sweeps the calibrated Fairino FR3 table using the MuJoCo URDF + soft limits (`sim/fairino/calibration.json`) and maps reachability for all three grasp primitives (`flat scrape`, `horizontal cup`, `top-down lid-on-cup`), outputting an ASCII terminal table map, optional JSON, and a 3-panel heatmap PNG.
- **`scripts/generate_pitch_plots.py`**: generates 3 dark-mode high-DPI engineering charts into `logs/pitch_plots/` directly from real repo measurements (parallelogram compensation + 85 ms lag profile, 304-sample sim-vs-real FK accuracy, and the 3-panel table reachability heatmap).

## Log
- 2026-12-04 01:10: implemented `workspace_reachability.py`, `generate_pitch_plots.py`, and verified with `tests/test_workspace_reachability.py`.
