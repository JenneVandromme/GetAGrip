# Notes for coding agents (and humans) working in this repo

* Project overview, install and commands: `README.md`. Network/robot-laptop workflow: `docs/WORKFLOW.md`.
* **The venue robot is a Fairino FR3, not a Franka FR3.** For anything that touches the real arm,
  read `docs/FAIRINO.md` first. The Franka backend (`robot/real_backend.py`, `pylibfranka`) does
  not work with it; use `scripts/fairino_*.py` / `airo_robots.manipulators.hardware.fairino.Fairino`.
* Fairino SDK is installed manually (not on PyPI) via a `.pth` file in `.venv`: see `docs/FAIRINO.md` §2.
* Never move the real robot without the human confirming: every moving script asks for `yes`.
  Don't add `--yes`-style bypasses, and keep the pre-move checks in `scripts/fairino_check.py`
  (`problems_before_moving`, `set_manual`) when writing new motion code.
* Recorded poses live in `poses/*.json` (joint angles in degrees) and are meant to be committed.
* Package management: `uv` (`uv add`, `uv run`). Python 3.12.
