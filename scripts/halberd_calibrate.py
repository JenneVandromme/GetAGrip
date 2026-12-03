"""Find each finger's FULLY OPEN and FULLY CLOSED servo angle (Halberd, USB cable required).

    uv run python scripts/halberd_calibrate.py            # auto-detects the Halberd's serial port

Commands (Enter after each):
    l 40      left servo to angle 40        r 120     right servo to angle 120
    l +5      left servo 5 degrees further  r -2      right servo 2 degrees back
    ?         show the firmware's current calibration
    q         quit
Move in small steps near the ends: stop as soon as the finger touches its end (open) or
the other finger / closes fully (closed), before the servo strains. Write the angles into
firmware/halberd/include/fingers_calibration.h, then re-flash:
    uv run pio run -d firmware/halberd -t upload
"""

import _common  # noqa: F401

import argparse
import sys
import time

import serial
from serial.tools import list_ports

HALBERD_VID = 0xD3E0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port (default: auto-detect the Halberd)")
    args = ap.parse_args()

    port = args.port or next((p.device for p in list_ports.comports() if p.vid == HALBERD_VID), None)
    if port is None:
        print("No Halberd found on USB. Plug in the USB-C cable (and close any serial monitor).")
        return 1
    ser = serial.Serial(port, 115200, timeout=0.3)
    time.sleep(0.3)
    ser.reset_input_buffer()

    def send(cmd: str) -> None:
        ser.write((cmd + "\n").encode())
        time.sleep(0.15)
        for line in ser.read_all().decode(errors="replace").splitlines():
            if line.strip():
                print("  board:", line.strip())

    print(__doc__.split("Commands", 1)[1].split("Write the", 1)[0])
    send("?")
    angle = {"l": None, "r": None}
    while True:
        try:
            cmd = input("calibrate> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd in ("q", "quit", "exit"):
            break
        if cmd == "?":
            send("?")
            continue
        parts = cmd.split()
        if len(parts) != 2 or parts[0] not in angle:
            print("  ? use e.g.  l 40   r +5   ?   q")
            continue
        finger, value = parts
        try:
            if value[0] in "+-":
                if angle[finger] is None:
                    print("  give an absolute angle first, e.g.  l 40")
                    continue
                target = angle[finger] + float(value)
            else:
                target = float(value)
        except ValueError:
            print("  angle must be a number")
            continue
        angle[finger] = max(0.0, min(180.0, target))
        send(f"{finger} {angle[finger]:.1f}")

    print("Result so far:", {("left" if k == "l" else "right"): v for k, v in angle.items()})
    print("Note: fingers stay at these raw angles until the next BLE move or a reset.")
    ser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
