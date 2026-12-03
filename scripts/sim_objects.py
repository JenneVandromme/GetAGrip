"""Spawn, scatter, list, or clear simulated table objects (and sync logs/objects.json).

Examples:
    uv run python scripts/sim_objects.py preset
    uv run python scripts/sim_objects.py scatter
    uv run python scripts/sim_objects.py spawn coffee_cup 0.25 -0.45
    uv run python scripts/sim_objects.py spawn paper_napkin -0.22 -0.38 --yaw-deg 30
    uv run python scripts/sim_objects.py list
    uv run python scripts/sim_objects.py clear
"""

from __future__ import annotations

import _common  # noqa: F401

import argparse
import numpy as np

from sim.fairino.sim_objects import (
    DEFAULT_OBJECTS_JSON,
    clear_sim_objects,
    get_sim_seen_objects,
    remove_sim_object,
    scene_file_path,
    spawn_demo_set,
    spawn_sim_object,
)
from vision.api import LABELS


def _print_scene() -> None:
    seen = get_sim_seen_objects()
    print(f"Scene: {scene_file_path()}  |  Vision JSON: {DEFAULT_OBJECTS_JSON}  ({len(seen)} object(s))")
    for i, o in enumerate(seen):
        x, y, z = o.position
        yaw_str = "round" if o.yaw is None else f"yaw={np.degrees(o.yaw):+.1f} deg"
        print(
            f"  [{i}] {o.label:15s} conf={o.confidence:.2f}  top=({x:+.3f}, {y:+.3f}, {z:+.3f}) m  "
            f"size={o.length * 1000:.0f}x{o.width * 1000:.0f}x{o.height * 1000:.0f} mm  [{yaw_str}]"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("list", help="list currently spawned objects on the simulated table")
    sub.add_parser("preset", help="spawn the 4-object challenge demo set at default positions")
    sc = sub.add_parser("scatter", help="spawn all 4 challenge objects at random reachable positions")
    sc.add_argument("--seed", type=int, default=None, help="optional RNG seed")

    sp = sub.add_parser("spawn", help=f"spawn/move one object ({', '.join(LABELS)})")
    sp.add_argument("label", help="object label (e.g. coffee_cup, paper_plate, paper_napkin, onderleggertje)")
    sp.add_argument("x", type=float, help="table X [m] in Fairino base frame")
    sp.add_argument("y", type=float, help="table Y [m] in Fairino base frame")
    sp.add_argument("--yaw-deg", type=float, default=0.0, help="long-axis yaw [deg] (for paper_napkin)")
    sp.add_argument("--keep-existing", action="store_true", help="keep existing object of the same label")

    rm = sub.add_parser("remove", help="remove an object by id or label")
    rm.add_argument("target", help="object id or label")

    sub.add_parser("clear", help="remove all simulated objects from the table")

    args = p.parse_args()
    cmd = args.cmd or "list"
    if cmd == "preset":
        spawn_demo_set(scatter=False)
    elif cmd == "scatter":
        spawn_demo_set(scatter=True, seed=args.seed)
    elif cmd == "spawn":
        spawn_sim_object(
            args.label,
            args.x,
            args.y,
            yaw=float(np.radians(args.yaw_deg)),
            replace_label=not args.keep_existing,
        )
    elif cmd == "remove":
        remove_sim_object(args.target)
    elif cmd == "clear":
        clear_sim_objects()
    _print_scene()


if __name__ == "__main__":
    main()
