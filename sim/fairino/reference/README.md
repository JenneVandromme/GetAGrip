# Reference data from the real Fairino FR3

Ground truth for calibrating and validating the simulator. Commit these files: they are small and
the whole team's sim calibration depends on them.

| file | made by | contents |
|---|---|---|
| `real_<timestamp>.json` | `scripts/fairino_capture.py` (read-only, nothing moves) | controller version, soft limits, active tool/TCP offset, payload, current pose, and ~300 joint configurations with the controller's own FK (`GetForwardKin`) |
| `traj_real_<poses>_<timestamp>.json` | `scripts/fairino_teach.py play <poses> --log` (the arm moves) | joint angles every 8 ms, move start/done events, speed settings |
| `traj_sim_<poses>_<timestamp>.json` | same command with `--sim` | the same log from the simulator, for side-by-side comparison |

Use them with:
```bash
uv run python scripts/fairino_compare.py fk   sim/fairino/reference/real_<ts>.json [--fit]
uv run python scripts/fairino_compare.py traj sim/fairino/reference/traj_real_<poses>_*.json [--fit]
```
`--fit` writes the result to `../calibration.json`. Log at several `--speed` values (e.g. 10, 30, 60)
so the speed scaling of the timing can be fitted.
