"""Download the MuJoCo Menagerie models (FR3 + Franka Hand) into the local cache.

Run once while you HAVE internet (the venue / team router may not):
    uv run python scripts/fetch_assets.py
    uv run python scripts/fetch_assets.py --yoloe     # + YOLOE object segmentation (uv sync --extra detector)
"""

import _common  # noqa: F401

from sim.assets import menagerie_paths
from sim.scene import build_model

if __name__ == "__main__":
    import sys

    if "--yoloe" in sys.argv:  # vision: YOLOE weights + text-prompt embeddings (needs --extra detector)
        from vision.learned import YoloeSegmenter

        YoloeSegmenter()
        print("OK: YOLOE weights and prompt embeddings cached in vision/.cache/models")
    print("Fetching MuJoCo Menagerie (first time: ~1 min) ...")
    p = menagerie_paths()
    print(f"  FR3 : {p.fr3_xml}")
    print(f"  Hand: {p.hand_xml}")
    m = build_model()
    print(f"OK: compiled scene with {m.nq} qpos, {m.nu} actuators.")
