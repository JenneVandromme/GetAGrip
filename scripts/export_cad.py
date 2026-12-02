"""Export fingertip STLs to cad/out/.

    uv run python scripts/export_cad.py                          # all designs, default params
    uv run python scripts/export_cad.py --only vgroove,finray --step
    uv run python scripts/export_cad.py --set vgroove.groove_angle=120 --set vgroove.thickness=10
    uv run python scripts/export_cad.py --sweep vgroove.groove_angle=60,90,120 --sweep vgroove.groove_width=8,12

Then compare them in sim:
    uv run python scripts/evaluate.py --fingertips stock,cad/out/vgroove.stl --objects cylinder,sphere
"""

import _common  # noqa: F401

import argparse
import time

from cad.export import OUT_DIR, export_design, export_sweep, parse_sweep
from cad.fingertips import DESIGNS
from cad.mount_config import warn_if_unverified

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help=f"comma-separated subset of: {', '.join(DESIGNS)}")
    ap.add_argument("--set", action="append", default=[], help="override a parameter: design.param=value")
    ap.add_argument("--sweep", action="append", default=[], help="design.param=v1,v2,... (grid if repeated)")
    ap.add_argument("--step", action="store_true", help="also export STEP (for Fusion/Onshape/FreeCAD)")
    args = ap.parse_args()

    warn_if_unverified()
    t0 = time.time()
    if args.sweep:
        paths = export_sweep(args.sweep, step=args.step)
    else:
        overrides: dict[str, dict] = {}
        for s in args.set:
            d, p, vals = parse_sweep(s)
            overrides.setdefault(d, {})[p] = vals[0]
        names = args.only.split(",") if args.only else list(DESIGNS)
        paths = [export_design(n.strip(), step=args.step, **overrides.get(n.strip(), {})) for n in names]
    for p in paths:
        print(f"  wrote {p.relative_to(OUT_DIR.parent.parent)}  ({p.stat().st_size // 1024} kB)")
    print(f"{len(paths)} STL(s) in {time.time() - t0:.1f}s -> {OUT_DIR}")
