"""Batch grasp evaluation in sim: N randomised trials per object (and per fingertip), headless.

    uv run python scripts/evaluate.py --trials 10
    uv run python scripts/evaluate.py --objects cube,flat --trials 20 --force 30
    uv run python scripts/evaluate.py --fingertips stock,cad/out/flat_ribbed.stl,cad/out/vgroove.stl
    uv run python scripts/evaluate.py --objects sphere --friction 0.4 --mass 0.2

Writes one CSV row per trial to logs/sim_trials.csv and prints a summary table.
Then: uv run python scripts/compare_results.py logs/sim_trials.csv
"""

import _common

_common.ensure_mjpython()

import argparse  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from sim.evaluate import EvalConfig, run_eval, summary_table  # noqa: E402
from sim.objects import PRESETS, get_object  # noqa: E402
from sim.scene import FingertipConfig  # noqa: E402
from tasks.pick_place import GraspParams  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--objects", default=",".join(PRESETS), help="comma-separated presets")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fingertips", default="stock", help="comma-separated: 'stock' and/or STL paths")
    ap.add_argument("--decompose", action="store_true", help="convex-decompose fingertip STLs (needs coacd)")
    ap.add_argument("--tip-friction", type=float, default=1.0, help="sliding friction of custom fingertips")
    ap.add_argument("--force", type=float, default=20.0)
    ap.add_argument("--grasp-speed", type=float, default=0.05)
    ap.add_argument("--mass", type=float, help="override all object masses [kg]")
    ap.add_argument("--friction", type=float, help="override all object sliding friction")
    ap.add_argument("--pos-noise", type=float, default=0.05)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--log", default="logs/sim_trials.csv")
    ap.add_argument("--viewer", action="store_true", help="watch the trials (slow)")
    args = ap.parse_args()

    objects = []
    for name in args.objects.split(","):
        o = get_object(name.strip())
        if args.mass:
            o.mass = args.mass
        if args.friction:
            o.friction = (args.friction, *o.friction[1:])
        objects.append(o)

    tips: dict[str, FingertipConfig | None] = {}
    for t in args.fingertips.split(","):
        t = t.strip()
        if t == "stock":
            tips["stock"] = None
        else:
            tips[Path(t).stem] = FingertipConfig(t, decompose=args.decompose,
                                                 friction=(args.tip_friction, 0.01, 0.0001))

    cfg = EvalConfig(trials=args.trials, seed=args.seed, pos_noise=args.pos_noise, speed_factor=args.speed)
    params = GraspParams(grasp_force=args.force, grasp_speed=args.grasp_speed)
    t0 = time.time()
    df = run_eval(objects, cfg, params, tips, args.log, viewer=args.viewer)
    print(f"\n{len(df)} trials in {time.time() - t0:.1f}s -> {args.log}\n")
    print(summary_table(df).to_string())
    errs = df[df["error"] != ""]
    if len(errs):
        print(f"\n{len(errs)} trials had errors, e.g.: {errs['error'].iloc[0]}")


if __name__ == "__main__":
    main()
