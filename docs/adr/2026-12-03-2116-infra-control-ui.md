# Control UI (G.R.I.P.): one launcher, web UI, MuJoCo digital twin, SIM/REAL switch

Status: Accepted (2026-12-03)

## Decision
`python3 launch.py` (Windows: `py launch.py`): stdlib-only bootstrapper, any Python 3.8+. Finds or installs
uv, runs `uv sync --all-extras` only when pyproject.toml/uv.lock changed (stamp in .venv, falls back to
`--offline`), fetches the 3D/hand models if missing, then starts `ui/server.py` in .venv and opens the browser.
Server: stdlib http.server + Server-Sent Events (no new dependencies, same on macOS/Linux/Windows), bound
to 127.0.0.1 only. Frontend: plain ES modules + three.js r170 vendored in ui/static/vendor (MIT), so it
works offline at the venue.
- Programs (`ui/programs.py`) run as subprocesses with console streaming and typed input forwarded
  (the scripts' own typed 'yes' stays). SIM adds `--sim`, REAL adds `--ip`; REAL first shows a modal
  (e-stop in hand + area clear). Stop = Ctrl+C to the script (Windows: Ctrl+Break, mapped to
  KeyboardInterrupt in scripts/_common.py) so cleanup runs, then terminate/kill.
- Digital twin: every fairino_* script started from the UI streams joints/TCP/status over UDP
  (`ui/telemetry.py`, hooked into `fairino_check.connect()`; no-op without GETAGRIP_TELEMETRY), from
  the sim AND the real arm. The server poses the Fairino MuJoCo model (kinematics only, no GL) and
  sends body poses; the browser draws the meshes as a hologram. Gripper fingers follow
  `HalberdFingers` moves (telemetry in `_move`).

## Findings
- `sim/fairino/model.py`'s finger/palm geoms never exist in the compiled model: the URDF compiler
  option `discardvisual="true"` drops geoms with contype=conaffinity=0. The UI draws the gripper itself
  from the TCP site; the MuJoCo viewer also never showed them.
- A process started in the background by a non-interactive shell inherits SIGINT=ignored, so Python
  never raises KeyboardInterrupt: server/launcher install their handlers explicitly.

## Alternatives dropped
- Server-side MuJoCo rendering streamed as video: needs an OpenGL context per OS (EGL/OSMesa/CGL).
- FastAPI/websockets: new dependencies to lock for three OSes; SSE + POST is enough.

## Open
Not tested on Windows/Linux yet (only macOS arm64). Programs with arrow-key terminal UIs run in their
typed-command mode (`fairino_fingers.py --lines`). Camera windows still open as native cv2 windows.

## Log
- 2026-12-03 21:30: finger close + step-by-step test in the UI (Gripper). Gripper drawn with the real parallelogram
  motion (tasks/finger_compensation.py geometry); floor drawn at the taught table height (FK of poses/touch2.json,
  ~-70 mm) with a pedestal under the base.
- 2026-12-03 21:40: sim IK (fake_sdk._ik) diverged on long jumps (lift pose -> joints like 2819 deg, random per run): step now capped at 0.2 rad, solutions wrapped into the soft limits, retries from other seeds. 6/6 plans clean.
- 2026-12-03 21:45: console tabs. Programs = tabs (pipes, line input); any number in parallel but ONE arm program
  (robot=True) at a time (server refuses a 2nd). `+ SHELL` = real terminal (PTY: $SHELL -i on macOS/Linux,
  PowerShell via pywinpty on Windows, new win32-only dependency) in the repo with .venv first on PATH and
  GETAGRIP_TELEMETRY set, so `claude` / `python scripts/...` work there and show up in the 3D view. xterm.js 5.5.0 +
  addon-fit 0.10.0 vendored (MIT). Esc = STOP the arm program, except while typing in a shell (Esc belongs to the
  terminal there, e.g. to interrupt claude); the STOP button always works. Verified: shell runs venv python +
  claude 2.1.326, lock refuses a 2nd arm program, STOP runs the script's cleanup.
- 2026-12-03 22:00: no restarts while developing. Scripts: fresh process per run (always current code).
  ui/programs.py: re-read on change, pushed to the page. ui/static/*: page reloads itself (sessions live in the
  server, logs are replayed). Server code (ui/server.py, ui/telemetry.py, sim/fairino/model.py): header button
  turns amber, click = hot restart: os.execv in place (same pid, so shells/programs stay our children), PTY/pipe
  fds inherited, state handed over in a temp JSON (GETAGRIP_UI_HANDOVER), same HTTP + UDP ports, new server
  adopts the sessions. Refused if `import ui.server, ui.telemetry, ui.programs, sim.fairino.model` fails.
  Verified: shell kept its env var, a running sim program kept answering, broken telemetry.py refused.
  Windows: exec doesn't keep the pid, so there it says to restart launch.py.
- 2026-12-03 22:20: merged origin/main into F_UI. Conflict only in sim/fairino/fake_sdk.py (both sides added
  ServoCart + an IK fix). Kept main's mink IK (soft limits built in; dropped our capped-step DLS) and ONE servo
  implementation: main's API/error behaviour + our 85 ms command queue (main's robot/fairino_arm.py and
  tasks/hard_code_per_object.py assume that lag too). sim_drag_to kept. Checked: 128 tests, finger close plan 5/5 +
  run, handshake sim, fairino_goto --sim (scrape close), UI server.
- 2026-12-03 22:45: terminal pop-out. ⧉ on a tab opens that session in its own window (ui/static/term.html: same
  server session, second view, plus a STOP ARM button because Esc can't reach the main UI from there). The tab shows
  a placeholder meanwhile (one PTY size: the pop-out owns it). ⇲ or closing the window = back in the tab (takes the
  terminal size back). Windows sync over BroadcastChannel, also after a main-UI reload. Verified in Chromium.
- 2026-12-03 23:05: shells moved out of the UI server into a terminal service, ui/termd.py (stdlib, 127.0.0.1:8766,
  own process group, ignores Ctrl+C, exits after 10 min with no shells and no viewers). The server starts it on the
  first + SHELL, proxies the page's shell traffic and relays its events (shell ids t1.., program ids p1..). Pop-outs
  load term.html FROM termd and talk to it directly, so they keep working while the UI server is down; after a
  relaunch the server reconnects and the tabs come back marked popped-out; ⇲ closes the window (the main page finds
  it again by window name after a reload; a pop-out closing itself was refused by headless Chromium). Telemetry UDP
  port fixed at 8767 so scripts started in a surviving shell still reach the new server's 3D view. Program tabs
  still live in the server (stopping the server stops arm programs: intended). An outdated idle termd is replaced
  on the next shell. Verified in Chromium: pop out, stop server, type in pop-out, relaunch, pop back in.
- 2026-12-03 23:20: terminal look fixes. Popped-back-in shells were garbled: the hidden tab copy rendered output at its
  own width while the PTY had the pop-out's width. termd now keeps each shell's cols/rows and broadcasts resizes; a
  hidden (popped) copy follows that size, never resizes the PTY itself, and every viewer replays the log at the
  recorded size before fitting (xterm reflows like a real terminal; full-screen apps redraw on SIGWINCH). ⤢ kept the
  keyboard on the button: focus returns to the terminal immediately, then refit + scroll to bottom.
- 2026-12-03 23:30: real cause of garbled TUIs after a resize: the shells had NO controlling terminal (ps: tty ??),
  so the kernel never sent SIGWINCH; claude/vim/top kept drawing at their start size (stty size was right, the apps
  never heard about it). termd now does setsid + TIOCSCTTY on the PTY in the child (preexec_fn). Verified: zsh trap
  gets WINCH on every toggle; claude /help big -> small -> big ends identical to the start. Dead start_shell removed
  from ui/server.py (shells live in termd).
