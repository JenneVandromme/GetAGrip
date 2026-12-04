"""What the UI can run. Each program = a script in scripts/ (or pytest) + variants (preset arguments).

robot=True : the UI adds --sim (SIM mode) or --ip <ip> (REAL mode) and shows the arm's telemetry.
camera=True: the script opens its own camera window (cv2) on this laptop.
input=True : the script asks for typed input (e.g. the 'yes' before motion): use the console's input line.
"""

PROGRAMS = [
    {
        "id": "launch_demo", "title": "One-command full demo", "category": "Demo",
        "script": "scripts/launch_demo.py",
        "robot": True, "camera": True, "input": True, "moves": True,
        "about": "Starts IPC bus + perception_node + gripper_node (skipping already-running nodes, auto-detecting zed:127.0.0.1 vs USB zed), "
                 "waits until ready, then runs the full table_demo.",
        "variants": [
            {"label": "Auto stack + Full demo", "args": []},
            {"label": "Safe hover (+20 mm)", "args": ["--hover-mm", "20"]},
            {"label": "Handshake + Full demo", "args": ["--handshake"]},
            {"label": "Handshake + hover (+20 mm)", "args": ["--handshake", "--hover-mm", "20"]},
            {"label": "Sim: Fast + auto-yes",
             "args": ["--speed", "80", "--joint-speed", "1.5", "--linear-speed", "0.25", "--yes"]},
        ],
        "placeholder": "--zed-node --no-rescan --verify-rescan --yes",
    },
    {
        "id": "table_demo", "title": "Full table demo", "category": "Demo", "module": "tasks.table_demo",
        "robot": True, "camera": True, "input": True, "moves": True,
        "about": "Set table (onderlegger, plate, napkin, cup + lid-on-cup with tap) -> interactive gesture pointing -> reverse cleanup. "
                 "GestureFlow dialogue: hold OPEN PALM to wake -> THUMBS UP (set/clean up) or POINT item -> POINT drop -> THUMBS UP.",
        "variants": [
            {"label": "Sim: Watch & move spawned",
             "args": ["--camera", "sim", "--watch", "--speed", "80", "--joint-speed", "1.5", "--linear-speed", "0.25"]},
            {"label": "Sim: Full demo (spawned)",
             "args": ["--camera", "sim", "--speed", "80", "--joint-speed", "1.5", "--linear-speed", "0.25"]},
            {"label": "Sim: Fake detections + lid",
             "args": ["--fake-detections", "--speed", "80", "--joint-speed", "1.5", "--linear-speed", "0.25"]},
            {"label": "Bus (fast, nodes running)", "args": ["--bus"]},
            {"label": "ZED shared (127.0.0.1) + gestures",
             "args": ["--camera", "zed:127.0.0.1", "--gesture-camera", "zed:127.0.0.1"]},
            {"label": "ZED + gestures", "args": ["--camera", "zed", "--gesture-camera", "zed"]},
            {"label": "ZED + terminal", "args": ["--camera", "zed"]},
            {"label": "SIM + webcam gestures",
             "args": ["--camera", "sim", "--gesture-camera", "0",
                      "--speed", "80", "--joint-speed", "1.5", "--linear-speed", "0.25"]},
        ],
        "placeholder": "--spawn-preset --handshake --hover-mm 20",
    },
    {
        "id": "grasp_test", "title": "Grasp tests (step-by-step)", "category": "Demo",
        "script": "scripts/test_grasp_flow.py",
        "robot": True, "input": True, "moves": True,
        "about": "Test each real-arm grasp safely with manual 'y' gates before closing & releasing "
                 "(uses live camera detections — IPC perception node if running, else ZED in REAL / sim table in SIM; "
                 "start with hover 20 mm, then LIVE 0 mm). For Lid -> cup, override --xy X Y in extra args.",
        "variants": [
            {"label": "Bord — hover 20 mm",
             "args": ["--flow", "scrape", "--object", "bord", "--hover-mm", "20"]},
            {"label": "Onderlegger — hover 20 mm",
             "args": ["--flow", "scrape", "--object", "onderlegger", "--hover-mm", "20"]},
            {"label": "Serviette — hover 20 mm",
             "args": ["--flow", "scrape", "--object", "serviette", "--hover-mm", "20"]},
            {"label": "Cup — hover 20 mm",
             "args": ["--flow", "cup", "--hover-mm", "20"]},
            {"label": "Lid -> cup — hover 20 mm",
             "args": ["--flow", "lid2", "--xy", "-0.02", "-0.32", "--hover-mm", "20"]},
            {"label": "Bord — LIVE (0 mm)",
             "args": ["--flow", "scrape", "--object", "bord"]},
            {"label": "Onderlegger — LIVE (0 mm)",
             "args": ["--flow", "scrape", "--object", "onderlegger"]},
            {"label": "Serviette — LIVE (0 mm)",
             "args": ["--flow", "scrape", "--object", "serviette"]},
            {"label": "Cup — LIVE (0 mm)",
             "args": ["--flow", "cup"]},
            {"label": "Lid -> cup — LIVE (0 mm)",
             "args": ["--flow", "lid2", "--xy", "-0.02", "-0.32"]},
        ],
        "placeholder": "--camera zed --xy 0.10 -0.40 --from-json logs/objects.json --speed 20 --no-lift",
    },
    {
        "id": "goto", "title": "Vision -> pick object", "category": "Demo", "script": "scripts/fairino_goto.py",
        "robot": True, "input": True, "moves": True,
        "about": "Locate object(s) via vision (or logs/objects.json) and execute per-object scrape or top-down grasp.",
        "variants": [
            {"label": "Sim: Pick all", "args": ["--camera", "sim", "--all", "--speed", "60", "--joint-speed", "1.0",
                                                "--linear-speed", "0.15"]},
            {"label": "Dry-run plan", "args": ["--all", "--dry-run"], "moves": False},
            {"label": "From objects.json", "args": ["--objects-json", "logs/objects.json"]},
        ],
        "placeholder": "--label paper_plate --place-x 0.05 --place-y -0.45",
    },
    {
        "id": "lid_on_cup", "title": "Lid onto cup", "category": "Demo", "module": "tasks.hard_code_per_object",
        "robot": True, "input": True, "moves": True,
        "about": "Grab the lid (centred, no scrape), carry it over the cup, drop onto the rim, close fingers, and tap it down.",
        "variants": [
            {"label": "SIM (demo layout)",
             "args": ["--object", "lid", "--xy", "-0.02", "-0.32", "--cup-xy", "0.24", "-0.50",
                      "--table-z", "-0.0702", "--speed", "80", "--joint-speed", "1.5", "--linear-speed", "0.25"]},
            {"label": "Dry run (plan only)",
             "args": ["--object", "lid", "--xy", "-0.02", "-0.32", "--cup-xy", "0.24", "-0.50",
                      "--table-z", "-0.0702", "--dry-run"], "moves": False},
        ],
        "placeholder": "--xy -0.02 -0.32 --cup-xy 0.24 -0.50 --hover-mm 20",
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
        "variants": [{"label": "ZED (3D)", "args": []}, {"label": "Laptop cam", "args": ["--camera", "0"]}],
    },
    {
        "id": "hand_point", "title": "Point -> arm goes there", "category": "Demo", "script": "scripts/hand_point.py",
        "robot": True, "camera": True, "input": True, "moves": True,
        "about": "Fingertip in ZED 3D / table plane -> the arm hovers above it. Camera must stay put.",
        "variants": [{"label": "Test", "args": ["test"]}, {"label": "Calibrate", "args": ["calibrate"]}],
        "placeholder": "--camera zed --hover 0.05",
    },
    {
        "id": "demo_showreel", "title": "Barista 5-act showreel", "category": "Demo",
        "script": "scripts/demo_showreel.py",
        "robot": True, "input": True, "moves": True,
        "about": "5-act barista choreography (greet, set_table, cap_cup at reachable target, interactive, cleanup).",
        "variants": [
            {"label": "Acts: set + cap + cleanup", "args": ["--acts", "greet,set_table,cap_cup,cleanup"]},
            {"label": "Cap cup only", "args": ["--acts", "cap_cup"]},
        ],
        "placeholder": "--yes --camera sim",
    },
    {
        "id": "zed_node", "title": "ZED camera server (:8554)", "category": "Nodes",
        "script": "zed_node/app.py", "robot": False,
        "about": "Owns the ZED USB camera and serves RGB+depth frames over HTTP (:8554/frame.npz) so multiple clients (zed:127.0.0.1) can share it.",
        "variants": [{"label": "Serve on :8554", "args": []}],
    },
    {
        "id": "perception_node", "title": "Perception node (keep warm)", "category": "Nodes",
        "script": "scripts/perception_node.py", "robot": False, "camera": True,
        "about": "Persistent ZED + YOLOE + MediaPipe Hands service on the IPC bus with unified HUD overlay. "
                 "Publishes vision/gestures & vision/hands and serves vision/scan_objects.",
        "variants": [
            {"label": "ZED (3D)", "args": ["--camera", "zed"]},
            {"label": "ZED + scan on start", "args": ["--camera", "zed", "--scan-on-start"]},
            {"label": "Sim table (no hardware)", "args": ["--camera", "sim", "--no-hands", "--scan-on-start"]},
            {"label": "Laptop cam (hands only)", "args": ["--camera", "0", "--no-objects"]},
            {"label": "ZED shared (zed:127.0.0.1)", "args": ["--camera", "zed:127.0.0.1", "--scan-on-start"]},
        ],
        "placeholder": "--conf 0.25 --frames 3",
    },
    {
        "id": "gripper_node", "title": "Gripper BLE node (keep warm)", "category": "Nodes",
        "script": "scripts/gripper_node.py", "robot": False,
        "about": "Keeps Halberd BLE (MEGAGRIPPER) connected in the background so task restarts don't wait 5 s for BLE scan.",
        "variants": [
            {"label": "MEGAGRIPPER (BLE)", "args": ["--name", "MEGAGRIPPER"]},
            {"label": "Simulated (--sim)", "args": ["--sim"]},
        ],
    },
    {
        "id": "bus_monitor", "title": "IPC Bus monitor", "category": "Nodes",
        "script": "scripts/bus_monitor.py", "robot": False,
        "about": "Live inspector (like lcm-spy / ros2 topic echo) for all Pub/Sub topics and RPC calls on 127.0.0.1:7667.",
        "variants": [
            {"label": "Live stream (*)", "args": []},
            {"label": "Status snapshot", "args": ["--status"]},
            {"label": "Vision topics only", "args": ["--topic", "vision/*"]},
        ],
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
        "id": "locate", "title": "Locate objects (vision)", "category": "Vision", "script": "scripts/locate_objects.py",
        "robot": False, "camera": True,
        "about": "Detect objects in 3D robot base frame and write logs/objects.json + logs/objects.png.",
        "variants": [
            {"label": "Sim scene", "args": ["--camera", "sim"]},
            {"label": "ZED live", "args": ["--camera", "zed", "--show"]},
        ],
        "placeholder": "--conf 0.25 --frames 3",
    },
    {
        "id": "hands", "title": "Hand tracking", "category": "Vision", "script": "scripts/hand_live.py",
        "robot": False, "camera": True,
        "about": "Live MediaPipe hand landmarks (21 points per hand).",
        "variants": [{"label": "Laptop cam", "args": ["--camera", "0"]}, {"label": "ZED (USB)", "args": []}],
    },
    {
        "id": "sim_objects", "title": "Sim table objects", "category": "Dev", "script": "scripts/sim_objects.py",
        "robot": False,
        "about": "Spawn, scatter, list, or clear challenge objects on the simulated Fairino table (syncs logs/objects.json).",
        "variants": [
            {"label": "Spawn demo set", "args": ["preset"]},
            {"label": "Scatter random", "args": ["scatter"]},
            {"label": "List objects", "args": ["list"]},
            {"label": "Clear table", "args": ["clear"]},
        ],
        "placeholder": "spawn coffee_cup 0.22 -0.48",
    },
    {
        "id": "preflight", "title": "Morning preflight check", "category": "Dev", "script": "scripts/morning_preflight.py",
        "robot": True,
        "about": "Read-only Day-2 readiness audit: offline assets, poses/calibrations, IPC bus nodes, and full SET_ORDER + lid IK validation.",
        "variants": [
            {"label": "Full check (with IK)", "args": []},
            {"label": "Quick (files + bus only)", "args": ["--skip-ik"]},
        ],
    },
    {
        "id": "pipeline_steps", "title": "Pipeline bring-up, step by step", "category": "Dev", "script": "scripts/pipeline_steps.py",
        "robot": True,
        "about": "net -> arm -> bus -> vision -> plan (read-only, stops at first FAIL), then gripper / grasp / demo (asks before moving).",
        "variants": [
            {"label": "All read-only steps", "args": ["all"]},
            {"label": "Vision scan", "args": ["vision"]},
            {"label": "Reach plan", "args": ["plan"]},
        ],
    },
    {
        "id": "vision_bench", "title": "Vision depth-noise bench", "category": "Vision", "script": "scripts/vision_replay_bench.py",
        "robot": False,
        "about": "Offline depth-noise stress test of vision.locate.Locator + inspection of recorded ZED venue clips (writes logs/vision_bench_report.md).",
        "variants": [
            {"label": "Run benchmark", "args": ["--trials", "3"]},
        ],
    },
    {
        "id": "mjpeg_hud", "title": "Camera MJPEG HUD server", "category": "Vision", "script": "scripts/perception_mjpeg.py",
        "robot": False,
        "about": "Lightweight browser-viewable MJPEG stream at http://127.0.0.1:8770/stream.mjpg with live IPC bus phase overlay.",
        "variants": [
            {"label": "Sim overhead", "args": ["--camera", "sim", "--port", "8770"]},
            {"label": "Laptop cam", "args": ["--camera", "0", "--port", "8770"]},
            {"label": "ZED live", "args": ["--camera", "zed", "--port", "8770"]},
        ],
    },
    {
        "id": "tests", "title": "Test suite", "category": "Dev", "module": "pytest",
        "robot": False,
        "about": "All unit tests (no hardware needed).",
        "variants": [{"label": "All tests", "args": ["-q"]}],
        "placeholder": "tests/test_bus_pipeline.py -q",
    },
]
