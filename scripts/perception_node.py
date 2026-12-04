#!/usr/bin/env python3
"""Start the persistent Perception Node (ZED + YOLOE + MediaPipe Hands + unified HUD).

Keeps the camera open and models warm in memory, publishing `vision/gestures` and `vision/hands`
and serving `vision/scan_objects` on the IPC bus (`127.0.0.1:7667`).
"""

import _common  # noqa: F401
from vision.node import main

if __name__ == "__main__":
    main()
