#!/usr/bin/env python3
"""Start the persistent Halberd BLE Gripper Node (`MEGAGRIPPER`).

Keeps the Bluetooth LE connection alive across task restarts and serves `gripper/cmd`
while publishing `gripper/state` on the IPC bus (`127.0.0.1:7667`).
"""

import _common  # noqa: F401
from robot.gripper_node import main

if __name__ == "__main__":
    main()
