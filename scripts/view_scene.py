"""Open the MuJoCo viewer on the scene with all test objects (or save a picture headless).

    uv run python scripts/view_scene.py --viewer
    uv run python scripts/view_scene.py --fingertip cad/out/vgroove.stl --viewer
    uv run python scripts/view_scene.py --snapshot scene.png --camera front
"""

import _common

_common.ensure_mjpython()

import argparse  # noqa: E402

from sim.env import SimEnv  # noqa: E402
from sim.objects import PRESETS  # noqa: E402
from sim.scene import FingertipConfig, SceneConfig  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--fingertip", help="STL from cad/out/ to mount on both fingers")
    ap.add_argument("--snapshot", help="save a PNG instead of opening the viewer")
    ap.add_argument("--camera", default="front", help="overhead | front | wrist")
    args = ap.parse_args()

    objs = [(o, (0.5, -0.2 + 0.1 * i, None), 0.3 * i) for i, o in enumerate(PRESETS.values())]
    cfg = SceneConfig(objects=objs, fingertip=FingertipConfig(args.fingertip) if args.fingertip else None,
                      place_target=(0.45, 0.25, 0.0))
    env = SimEnv(cfg, viewer=args.viewer)
    if args.snapshot:
        import cv2

        env.wait(0.2)
        cv2.imwrite(args.snapshot, env.render(args.camera, 1280, 960)[:, :, ::-1])
        print(f"Saved {args.snapshot}")
    elif args.viewer:
        print("Viewer open. Close the window to exit.")
        try:
            while True:
                env.wait(0.02)
        except KeyboardInterrupt:
            pass
    else:
        print("Nothing to do: pass --viewer or --snapshot FILE.png")
    env.close()
