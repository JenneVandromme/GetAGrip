"""Is the Halberd gripper reachable? Checks USB + Bluetooth and talks to the gripper over BLE.

    uv run python scripts/halberd_check.py                       # list USB boards + advertising grippers
    uv run python scripts/halberd_check.py --name MEGAGRIPPER       # connect, print descriptor, blink LED
    uv run python scripts/halberd_check.py --name MEGAGRIPPER --move   # close + open each finger (fingers move!)

The gripper speaks the Airo Gripper Protocol (AGP); the client is airo-robots'
GenericHalberdGripper (finger helpers: robot/halberd_gripper.py). Firmware: firmware/halberd (PlatformIO). See docs/HALBERD.md.
"""

import _common  # noqa: F401

import argparse
import sys
import time

HALBERD_VID = 0xD3E0  # Dwengo USB vendor id (bootloader + application)


def report(status: str, name: str, detail: str = "") -> None:
    color = {"PASS": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m", "INFO": "\033[36m"}.get(status, "")
    print(f"  {color}[{status}]\033[0m {name}" + (f"  -  {detail}" if detail else ""))


def check_usb() -> None:
    try:
        from serial.tools import list_ports
    except ImportError:
        report("INFO", "USB", "pyserial not installed (comes with the dev group: uv sync)")
        return
    ports = [p for p in list_ports.comports() if p.vid == HALBERD_VID]
    if ports:
        for p in ports:
            report("PASS", "USB serial", f"{p.device} ({p.product or 'Halberd'})")
    else:
        report("INFO", "USB serial", "no Halberd on USB (fine if it runs on battery / BLE only)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="gripper name set in firmware (GRIPPER_NAME in platformio.ini)")
    ap.add_argument("--address", help="BLE address, if several grippers share a name")
    ap.add_argument("--timeout", type=float, default=5.0, help="BLE scan time in seconds")
    ap.add_argument("--move", action="store_true", help="close + open each finger in turn (fingers move!)")
    args = ap.parse_args()

    print("Halberd check")
    check_usb()

    try:
        from airo_robots.grippers import GenericHalberdGripper
    except ImportError as e:
        report("FAIL", "airo-robots[halberd]", f"{e}  ->  run: uv sync")
        return 1

    try:
        found = GenericHalberdGripper.discover(timeout=args.timeout)
    except Exception as e:  # bleak raises backend-specific errors when there is no adapter
        report("FAIL", "Bluetooth", f"{type(e).__name__}: {e}  ->  is Bluetooth on?")
        return 1
    report("PASS", "Bluetooth", f"scan ok, {len(found)} Halberd gripper(s) advertising")
    for a in found:
        report("INFO", f"  {a.name!r}", f"{a.address}  {a.rssi} dBm")

    if not (args.name or args.address):
        if not found:
            report("WARN", "No gripper", "powered? flashed with AGP firmware? already connected elsewhere?")
        return 0

    try:
        from airo_robots.grippers import GenericHalberdGripper
        g = GenericHalberdGripper.connect(name=args.name, address=args.address, scan_timeout=args.timeout)
    except Exception as e:
        report("FAIL", "Connect", f"{type(e).__name__}: {e}")
        return 1
    try:
        d = g.descriptor
        axes = ", ".join(f"axis {a.axis_id}: {a.min_value:g}-{a.max_value:g} {a.unit}".strip() for a in d.axes)
        report("PASS", "Connect", f"profile {d.profile!r}, {axes}, positions now {[round(p, 1) for p in g.positions]}")
        report("INFO", "Poses", ", ".join(g.poses) or "none")
        report("INFO", "Sensors", ", ".join(f"{x.name} [{x.unit}]" for x in g.sensors) or "none declared")
        g.identify()
        report("INFO", "Identify", "the board's LED blinks for ~2 s")
        if args.move:
            from robot.halberd_gripper import HalberdFingers
            f = HalberdFingers(g)
            for label, action in [("Close left", f.close_left), ("Open left", f.open_left),
                                  ("Close right", f.close_right), ("Open right", f.open_right)]:
                action()
                report("PASS", label, f"left {f.left:.0f} %, right {f.right:.0f} %")
                time.sleep(0.5)
    finally:
        g.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
