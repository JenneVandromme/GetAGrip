"""Capture reference data from the REAL Fairino controller, to validate the simulator. READ ONLY.

    uv run python scripts/fairino_capture.py            # writes sim/fairino/reference/real_<timestamp>.json

Nothing moves. It records:
  * controller info: SDK/robot version, joint soft limits, active tool + user frame, TCP offset, payload
  * the current state: joints, TCP pose, flange pose
  * the controller's own forward kinematics (GetForwardKin) for ~300 joint configurations spread
    over the joint limits (pure computation on the controller, no motion), both for the active tool
    and, where available, the flange
This is the ground truth `scripts/fairino_compare.py fk` checks the MuJoCo model against.
Motion timing is captured separately with `fairino_teach.py play <name> --log`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from fairino_check import add_target_args, confirm, DEFAULT_IP, connect, read_status

OUT_DIR = Path(__file__).resolve().parents[1] / "sim" / "fairino" / "reference"


def ok(res):
    """SDK calls return (err, value) or err. Return value or None."""
    if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] == 0:
        return res[1] if len(res) == 2 else list(res[1:])
    return None


def as_floats(v):
    return None if v is None else [float(x) for x in v]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_target_args(p)
    p.add_argument("-n", type=int, default=300, help="number of random FK samples (default 300)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        st = read_status(sdk)
        pkg = sdk.robot_state_pkg
        data: dict = {
            "captured": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sdk_version": ok(sdk.GetSDKVersion()),
            "status": st,
            "tool_id": int(pkg.tool),
            "user_id": int(pkg.user),
            "tcp_offset_mm_deg": as_floats(ok(sdk.GetTCPOffset(0))),
            "payload_kg": ok(sdk.GetTargetPayload(0)),
            "payload_cog_mm": as_floats(ok(sdk.GetTargetPayloadCog(0))),
            "joints_deg": as_floats(ok(sdk.GetActualJointPosDegree(0))),
            "tcp_pose_mm_deg": as_floats(ok(sdk.GetActualTCPPose(0))),
            "flange_pose_mm_deg": as_floats(ok(sdk.GetActualToolFlangePose(0))),
        }
        err, lim = sdk.GetJointSoftLimitDeg()
        vals = [float(v) for v in lim] if err == 0 and lim else None
        limits = [(vals[2 * i], vals[2 * i + 1]) for i in range(6)] if vals else [(-175.0, 175.0)] * 6
        data["soft_limits_deg"] = limits
        for k in ("sdk_version", "tool_id", "tcp_offset_mm_deg", "payload_kg", "joints_deg", "tcp_pose_mm_deg",
                  "flange_pose_mm_deg", "soft_limits_deg"):
            print(f"{k:20} {data[k]}")

        rng = np.random.default_rng(args.seed)
        samples = []
        # current pose, the zero pose and a few hand-picked ones first, then random within (limits - 5 deg)
        fixed = [data["joints_deg"] or [0] * 6, [0.0] * 6, [0, -90, 90, -90, -90, 0], [90, -90, 45, -90, 90, 0]]
        lo = np.array([max(a, -175.0) + 5 for a, _ in limits])
        hi = np.array([min(b, 175.0) - 5 for _, b in limits])
        configs = fixed + [rng.uniform(lo, hi).round(3).tolist() for _ in range(args.n)]
        t0 = time.time()
        for i, q in enumerate(configs):
            q = [float(x) for x in q]
            tcp = as_floats(ok(sdk.GetForwardKin(q)))
            samples.append({"joints_deg": q, "tcp_pose_mm_deg": tcp})
            if (i + 1) % 50 == 0:
                print(f"  FK samples: {i + 1}/{len(configs)}")
        n_ok = sum(s["tcp_pose_mm_deg"] is not None for s in samples)
        print(f"FK: {n_ok}/{len(samples)} samples returned a pose ({time.time() - t0:.1f} s)")
        data["fk_samples"] = samples

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{'sim' if args.sim else 'real'}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(data, indent=1))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
