"""Shared helpers for the scripts in this folder (import this FIRST in every script)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # works even without `pip install -e .`
    sys.path.insert(0, str(REPO_ROOT))

if sys.platform == "win32":  # the UI's Stop sends Ctrl+Break on Windows: treat it like Ctrl+C (cleanup runs)
    import signal

    def _break_as_interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGBREAK, _break_as_interrupt)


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


def show_image(title: str, img, saved_path: str | None = None) -> None:
    """Show an image and wait for a key, or open it in the OS image viewer under mjpython.

    Under mjpython (macOS + --viewer) the MuJoCo viewer owns the GUI thread and cv2.imshow
    crashes ("Unknown C++ exception from OpenCV code"), so we hand the saved PNG to Preview.
    """
    if sys.platform == "darwin" and os.environ.get("GAG_UNDER_MJPYTHON") == "1":
        if saved_path:
            import subprocess

            subprocess.run(["open", str(saved_path)], check=False)
            print(f"(opened {saved_path} in Preview: OpenCV windows can't run next to the MuJoCo viewer)")
        return
    import cv2

    cv2.imshow(title, img)
    print("Press any key in the image window to continue ...")
    cv2.waitKey(0)
    cv2.destroyWindow(title)
    cv2.waitKey(1)
