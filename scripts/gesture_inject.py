#!/usr/bin/env python3
"""Operator Fallback & Synthetic Gesture Injector for the GetAGrip IPC Bus (`vision/gestures`).

Publishes standard `vision/gestures` events (`{pose, xy, source}`) directly onto the IPC bus so
the team can:
  1. Test gesture-driven task state machines (`table_demo.py`, `demo_showreel.py`) without a ZED camera.
  2. Keep a silent 1-keystroke operator backup console during live judge demos in case stage
     spotlights temporarily wash out MediaPipe hand detection.

Examples:
    uv run python scripts/gesture_inject.py thumbs_up
    uv run python scripts/gesture_inject.py point 0.14 -0.44
    uv run python scripts/gesture_inject.py --interactive
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse
import time
from typing import Any

from ipc.bus import Bus, connect_bus

VALID_POSES = ("open_palm", "thumbs_up", "thumbs_down", "point", "peace", "fist")

HOTKEYS = {
    "1": "open_palm",
    "2": "thumbs_up",
    "3": "thumbs_down",
    "4": "peace",
    "5": "fist",
}


def build_gesture_payload(pose: str, xy: tuple[float, float] | None = None, *, source: str = "operator") -> dict[str, Any]:
    pose = str(pose).strip().lower()
    if pose not in VALID_POSES:
        raise ValueError(f"Unsupported gesture {pose!r}; expected one of {VALID_POSES}")
    payload: dict[str, Any] = {
        "pose": pose,
        "xy": [float(xy[0]), float(xy[1])] if xy is not None else None,
        "t": time.time(),
        "source": source,
    }
    return payload


def publish_gesture(bus: Bus, pose: str, xy: tuple[float, float] | None = None) -> dict[str, Any]:
    payload = build_gesture_payload(pose, xy)
    bus.publish("vision/gestures", payload)
    return payload


def _interactive_loop(bus: Bus) -> None:
    print("=== GetAGrip Operator Gesture Console (IPC topic: vision/gestures) ===")
    print("  [1] open_palm   (wake / pause / stop)")
    print("  [2] thumbs_up   (start / confirm / set table)")
    print("  [3] thumbs_down (cancel / cleanup)")
    print("  [4] peace       (cap the cup)")
    print("  [5] fist        (handshake)")
    print("  point <x> <y>   (point at robot-frame table XY in meters, e.g. 'point 0.14 -0.44')")
    print("  q               (quit)")
    while True:
        try:
            raw = input("gesture> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting gesture console.")
            return
        if not raw:
            continue
        if raw.lower() in ("q", "quit", "exit"):
            return
        parts = raw.split()
        cmd = HOTKEYS.get(parts[0], parts[0].lower())
        try:
            if cmd == "point":
                if len(parts) != 3:
                    print("  Usage: point <x_m> <y_m>  (example: point 0.14 -0.44)")
                    continue
                xy = (float(parts[1]), float(parts[2]))
                payload = publish_gesture(bus, "point", xy)
            else:
                payload = publish_gesture(bus, cmd)
            print(f"  -> published {payload['pose']} xy={payload['xy']}")
        except ValueError as exc:
            print(f"  ! {exc}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pose", nargs="?", choices=VALID_POSES, help="gesture pose to publish once")
    p.add_argument("x", nargs="?", type=float, default=None, help="optional table X [m] for 'point'")
    p.add_argument("y", nargs="?", type=float, default=None, help="optional table Y [m] for 'point'")
    p.add_argument("--interactive", "-i", action="store_true", help="open interactive operator gesture console")
    p.add_argument("--bus", default=None, help="bus address host:port (default 127.0.0.1:7667)")
    args = p.parse_args()

    if not args.interactive and not args.pose:
        p.error("Specify a gesture pose (e.g. 'thumbs_up') or pass --interactive.")

    with connect_bus(args.bus, name="gesture_inject") as bus:
        if args.interactive:
            _interactive_loop(bus)
            return
        xy = (args.x, args.y) if (args.x is not None and args.y is not None) else None
        payload = publish_gesture(bus, args.pose, xy)
        print(f"Published vision/gestures -> {payload}")


if __name__ == "__main__":
    main()
