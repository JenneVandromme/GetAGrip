"""What the UI can run. Each program = a script in scripts/ (or pytest) + variants (preset arguments).

robot=True : the UI adds --sim (SIM mode) or --ip <ip> (REAL mode) and shows the arm's telemetry.
camera=True: the script opens its own camera window (cv2) on this laptop.
input=True : the script asks for typed input (e.g. the 'yes' before motion): use the console's input line.
"""

PROGRAMS = [
    {
        "id": "table_demo", "title": "Table setting demo", "category": "Demo", "module": "tasks.table_demo",
        "robot": True, "camera": True, "input": True, "moves": True,
        "about": "Full table-setting -> interactive finger-point to move -> reverse cleanup demo "
                 "(onderlegger, plate, serviette, horizontal cup). Uses GestureFlow dialogue: "
                 "hold OPEN PALM to wake -> THUMBS UP (set/clean up) or POINT item -> POINT drop -> THUMBS UP (THUMBS DOWN cancels).",
        "variants": [
            {"label": "SIM + webcam finger gestures",
             "args": ["--fake-detections", "--gesture-camera", "0",
                      "--speed", "80", "--joint-speed", "1.5", "--linear-speed", "0.25"]},
            {"label": "SIM (terminal input)",
             "args": ["--fake-detections", "--speed", "80", "--joint-speed", "1.5", "--linear-speed", "0.25"]},
            {"label": "ZED + 3D finger gestures (20 mm hover)",
             "args": ["--camera", "zed", "--gesture-camera", "zed", "--hover-mm", "20"]},
            {"label": "ZED objects only (20 mm hover)", "args": ["--camera", "zed", "--hover-mm", "20"]},
        ],
        "placeholder": "--hover-mm 20 --speed 50 --gesture-camera 0",
    },
    {
        "id": "handshake", "title": "Handshake", "category": "Demo", "script": "scripts/handshake.py",
        "robot": True, "camera": True, "input": True, "moves": True,
        "about": "Open palm -> arm offers its hand -> shake (drag mode) -> back to start -> gesture dialogue. "
                 "SIM: shake by moving your palm up/down in front of the webcam.",
        "variants": [{"label": "Run", "args": []}],
        "placeholder": "--payload 1.2 --cog 0 0 60 --friction 0.5 --camera 0",
    },
    {
        "id": "gestures", "title": "Gesture dialogue", "category": "Demo", "script": "scripts/gesture_live.py",
        "robot": False, "camera": True,
        "about": "Open palm = wake/stop, point = select, thumbs up/down = yes/no. Arm actions are simulated.",
        "variants": [{"label": "Laptop cam", "args": []}, {"label": "ZED (USB)", "args": ["--camera", "zed-uvc"]}],
    },
    {
        "id": "hand_point", "title": "Point -> arm goes there", "category": "Demo", "script": "scripts/hand_point.py",
        "robot": True, "camera": True, "input": True, "moves": True,
        "about": "Fingertip on the TABLE -> the arm hovers above it (homography calibration). Camera must stay put.",
        "variants": [{"label": "Test", "args": ["test"]}, {"label": "Calibrate", "args": ["calibrate"]}],
        "placeholder": "--camera zed-uvc --hover 0.05",
    },
    {
        "id": "check", "title": "Arm status & recovery", "category": "Arm", "script": "scripts/fairino_check.py",
        "robot": True, "input": True,
        "about": "Read-only status by default. Recovery presets for faults (3,x = joint over its limit).",
        "variants": [
            {"label": "Status (read only)", "args": []},
            {"label": "Reset faults + manual", "args": ["--reset", "--manual"]},
            {"label": "Drag ON (live joints)", "args": ["--drag", "on"]},
            {"label": "Drag OFF + reset", "args": ["--drag", "off", "--reset", "--manual"]},
            {"label": "Small J6 wiggle", "args": ["--move"], "moves": True},
        ],
    },
    {
        "id": "drag_feel", "title": "Drag feel tuning", "category": "Arm", "script": "scripts/fairino_drag_feel.py",
        "robot": True, "input": True,
        "about": "Drag mode + payload + friction compensation, changed live. Type + / - / 0.5 / j2 0.7 / p 1.3 / ? / q.",
        "variants": [{"label": "Run", "args": []}],
        "placeholder": "--payload 1.2 --cog 0 0 60 --friction 0.3",
    },
    {
        "id": "teach", "title": "Teach & replay poses", "category": "Arm", "script": "scripts/fairino_teach.py",
        "robot": True, "input": True, "pose_arg": True,
        "about": "Record poses (Enter = save, u = undo, q = finish), show them, or play them back.",
        "variants": [
            {"label": "Show", "args": ["show", "{pose}"]},
            {"label": "Record (drag)", "args": ["record", "{pose}", "--drag"]},
            {"label": "Play", "args": ["play", "{pose}"], "moves": True},
        ],
    },
    {
        "id": "fingers", "title": "Finger orientation (J6)", "category": "Arm", "script": "scripts/fairino_fingers.py",
        "robot": True, "input": True, "moves": True,
        "about": "Turn the gripper about its axis. Typed commands: h, v, +5, -12.5, d (drag), s (status), q.",
        "variants": [{"label": "Interactive", "args": ["--lines"]}, {"label": "Status", "args": ["status"],
                                                                     "moves": False}],
    },
    {
        "id": "finger_close", "title": "Mirrored finger close", "category": "Gripper",
        "script": "scripts/fairino_finger_close.py", "robot": True, "input": True,
        "about": "Wolf's compensation: both fingers close while the arm moves so the RIGHT fingertip stays on one "
                 "spot of the table (left tip scrapes toward it), then lift + shake. Touch pose: poses/touch2.json. "
                 "SIM = simulated arm + gripper (85 ms arm lag included).",
        "variants": [{"label": "Plan (read only)", "args": []}, {"label": "Run", "args": ["--run"], "moves": True},
                     {"label": "Run in the air (20 mm)", "args": ["--run", "--hover", "20"], "moves": True}],
        "placeholder": "--finger-speed 150 --lift 175 --shakes 2",
    },
    {
        "id": "finger_close_test", "title": "Finger close: step-by-step", "category": "Gripper",
        "script": "scripts/test_finger_close.py", "robot": True, "input": True, "moves": True,
        "about": "Guided hardware test: 1 connect, 2 fingers only, 3 direction nudge, 4 close in the air, 5 on the "
                 "table. Answer yes / skip per step in the terminal.",
        "variants": [{"label": "From step 1", "args": []}, {"label": "From step 4", "args": ["--from", "4"]}],
    },
    {
        "id": "halberd", "title": "Gripper (Halberd BLE)", "category": "Gripper", "script": "scripts/halberd_check.py",
        "robot": False,
        "about": "Connect to MEGAGRIPPER over Bluetooth. Check = no motion; Move = each finger closes + opens.",
        "variants": [{"label": "Check", "args": ["--name", "MEGAGRIPPER"]},
                     {"label": "Move fingers", "args": ["--name", "MEGAGRIPPER", "--move"], "moves": True}],
    },
    {
        "id": "hands", "title": "Hand tracking", "category": "Vision", "script": "scripts/hand_live.py",
        "robot": False, "camera": True,
        "about": "Live MediaPipe hand landmarks (21 points per hand).",
        "variants": [{"label": "Laptop cam", "args": ["--camera", "0"]}, {"label": "ZED (USB)", "args": []}],
    },
    {
        "id": "tests", "title": "Test suite", "category": "Dev", "module": "pytest",
        "robot": False,
        "about": "All unit tests (no hardware needed).",
        "variants": [{"label": "All tests", "args": ["-q"]}],
        "placeholder": "tests/test_gestures.py -k clap",
    },
]
