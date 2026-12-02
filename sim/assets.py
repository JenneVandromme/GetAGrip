"""Locate the MuJoCo Menagerie robot models.

The models are downloaded on first use by the `robot_descriptions` package
into ``~/.cache/robot_descriptions`` (override with the env var
``ROBOT_DESCRIPTIONS_CACHE``). Nothing large is committed to this repo.

Run ``uv run python scripts/fetch_assets.py`` once while you have internet:
the venue network may not have any.

Which model we use:
  * Arm:  Menagerie ``franka_fr3`` (FR3, no hand included).
  * Hand: Menagerie ``franka_emika_panda/hand.xml`` (the Franka Hand), attached
    to the FR3 flange (``attachment_site``) at -45 deg about z, the same as
    the real hand mount in ``franka_description``.
"""

from __future__ import annotations

import contextlib
import io
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MenageriePaths:
    fr3_xml: Path
    hand_xml: Path


def _quiet_import(module: str):
    """Import a robot_descriptions module (may git-clone Menagerie on first use)."""
    import importlib

    # robot_descriptions prints a large tqdm progress bar on first clone.
    with contextlib.redirect_stderr(io.StringIO()):
        return importlib.import_module(f"robot_descriptions.{module}")


def menagerie_paths() -> MenageriePaths:
    """Return paths to the FR3 arm and Franka Hand MJCF files (downloads if needed)."""
    fr3 = _quiet_import("fr3_mj_description")
    panda = _quiet_import("panda_mj_description")
    fr3_xml = Path(fr3.MJCF_PATH)
    hand_xml = Path(panda.PACKAGE_PATH) / "hand.xml"
    for p in (fr3_xml, hand_xml):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing model file {p}. Delete the robot_descriptions cache "
                f"({os.environ.get('ROBOT_DESCRIPTIONS_CACHE', '~/.cache/robot_descriptions')}) "
                "and re-run scripts/fetch_assets.py."
            )
    return MenageriePaths(fr3_xml=fr3_xml, hand_xml=hand_xml)
