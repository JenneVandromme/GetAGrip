"""Create a Robot from command-line flags, so every demo supports ``--backend sim|real``."""

from __future__ import annotations

import argparse

from robot.base import Robot, SafetyLimits

DEFAULT_ROBOT_IP = "172.16.0.2"  # Franka default for the control box FCI port. TODO(venue): confirm.


def add_robot_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    g = parser.add_argument_group("robot")
    g.add_argument("--backend", choices=["sim", "real"], default="sim", help="sim (default) or real robot")
    g.add_argument("--robot-ip", default=DEFAULT_ROBOT_IP, help=f"FR3 control IP (default {DEFAULT_ROBOT_IP})")
    g.add_argument("--no-rt", action="store_true",
                   help="real: RealtimeConfig.kIgnore (no RT kernel needed, LESS stable)")
    g.add_argument("--dry-run", action="store_true", help="real: plan and print, never move")
    g.add_argument("--yes", action="store_true", help="real: skip the 'type yes' confirmation")
    g.add_argument("--speed", type=float, default=None,
                   help="speed factor 0..1 of FR3 joint limits (default: sim 0.5, real 0.1)")
    g.add_argument("--viewer", action="store_true", help="sim: open the MuJoCo viewer")
    g.add_argument("--table-z", type=float, default=0.0, help="table height in the robot base frame [m]")
    return parser


def make_robot(args: argparse.Namespace, scene=None, limits: SafetyLimits | None = None) -> Robot:
    limits = limits or SafetyLimits(z_min=args.table_z + 0.005)
    if args.backend == "sim":
        from robot.sim_backend import SimBackend

        return SimBackend(scene=scene, viewer=args.viewer, speed_factor=args.speed or 0.5, limits=limits)

    from robot.real_backend import RealBackend, RealBackendUnavailable

    speed = args.speed or 0.1
    if speed > 0.3:
        print(f"[real] WARNING: speed factor {speed} is high for a hackathon. Consider <= 0.3.")
    try:
        return RealBackend(
            args.robot_ip,
            realtime=not args.no_rt,
            dry_run=args.dry_run,
            speed_factor=speed,
            limits=limits,
            confirm=not args.yes,
        )
    except RealBackendUnavailable as e:
        raise SystemExit(f"\n{e}") from None
