"""Quick gripper exercise on either backend: open, close to a width, grasp with force, report.

    uv run python scripts/gripper_test.py                       # sim
    uv run python scripts/gripper_test.py --backend real --dry-run
    uv run python scripts/gripper_test.py --backend real --width 0.03 --force 20
"""

import _common

_common.ensure_mjpython()

import argparse  # noqa: E402

from robot.factory import add_robot_args, make_robot  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(ap)
    ap.add_argument("--width", type=float, default=0.03, help="expected object width for grasp [m]")
    ap.add_argument("--force", type=float, default=20.0)
    ap.add_argument("--grasp-speed", type=float, default=0.05)
    ap.add_argument("--homing", action="store_true")
    args = ap.parse_args()

    with make_robot(args) as robot:
        if args.homing:
            print("homing:", robot.gripper_homing())
        print("open:", robot.gripper_open(), robot.get_state().gripper_width)
        print("move to 0.04:", robot.gripper_move(0.04, args.grasp_speed), robot.get_state().gripper_width)
        ok = robot.gripper_grasp(args.width, args.grasp_speed, args.force, 0.01, 0.01)
        st = robot.get_state()
        print(f"grasp(width={args.width}, force={args.force}): {ok}  width={st.gripper_width:.4f} grasped={st.gripper_is_grasped}")
        print("open:", robot.gripper_open())
