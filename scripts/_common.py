"""Shared helpers for the scripts in this folder (import this FIRST in every script)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # works even without `pip install -e .`
    sys.path.insert(0, str(REPO_ROOT))


def ensure_mjpython() -> None:
    """On macOS the interactive MuJoCo viewer must run under `mjpython`.

    If ``--viewer`` is on the command line and we are on macOS but not under
    mjpython, re-launch this same script with the venv's mjpython.
    """
    if sys.platform != "darwin" or "--viewer" not in sys.argv:
        return
    if os.environ.get("GAG_UNDER_MJPYTHON") == "1":
        return
    import mujoco.viewer

    if getattr(mujoco.viewer, "_MJPYTHON", None) is not None:
        return
    mjpython = Path(sys.executable).parent / "mjpython"
    if not mjpython.exists():
        print("mjpython not found next to your Python. Run with: uv run mjpython <script> --viewer")
        return
    os.environ["GAG_UNDER_MJPYTHON"] = "1"
    print("[macOS] re-launching under mjpython for the viewer ...")
    os.execv(str(mjpython), [str(mjpython), *sys.argv])
