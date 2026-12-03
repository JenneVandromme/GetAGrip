"""Re-export `scripts/_common.py` for legacy Franka scripts in `scripts/legacy_franka/`."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPTS_DIR.parent
for p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from _common import REPO_ROOT, ensure_mjpython, show_image  # noqa: E402,F401
