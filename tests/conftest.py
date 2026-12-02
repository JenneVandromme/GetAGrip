import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture
def sim_robot():
    from robot.sim_backend import SimBackend

    r = SimBackend()
    yield r
    r.close()
