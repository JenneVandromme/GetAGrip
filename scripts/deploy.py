"""Pull the latest code on the robot laptop and run a script there, over SSH.

    uv run python scripts/deploy.py --host gag@robot-laptop.local --run "scripts/robot_check.py"
    uv run python scripts/deploy.py --host gag@192.168.1.50 --remote robot \\
        --run "scripts/pick_place.py --backend real --dry-run --x 0.5 --y 0 --width 0.05 --height 0.05"
    uv run python scripts/deploy.py --host gag@robot-laptop.local --pull-only

Works on macOS, Linux and Windows 10/11 (built-in OpenSSH client).
Uses `ssh -t` so the robot's "type yes" confirmation still works.
"""

import argparse
import shlex
import subprocess
import sys

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, help="user@host of the robot laptop")
    ap.add_argument("--dir", default="~/GetAGrip", help="repo path on the robot laptop")
    ap.add_argument("--remote", default="origin", help="git remote to pull from (e.g. 'robot')")
    ap.add_argument("--branch", default="", help="branch to pull (default: current)")
    ap.add_argument("--run", default="", help="script + args to run with `uv run python`")
    ap.add_argument("--pull-only", action="store_true")
    args = ap.parse_args()

    steps = [f"cd {args.dir}", f"git pull --ff-only {args.remote} {args.branch}".strip()]
    if args.run and not args.pull_only:
        steps.append(f"uv run python {args.run}")
    remote_cmd = " && ".join(steps)
    # Login shell so ~/.local/bin (uv) is on PATH.
    cmd = ["ssh", "-t", args.host, f"bash -lc {shlex.quote(remote_cmd)}"]
    print("$", " ".join(cmd))
    sys.exit(subprocess.call(cmd))
