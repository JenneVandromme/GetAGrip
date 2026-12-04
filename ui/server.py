"""GetAGrip control UI server. Start it with `python3 launch.py` (repo root), not directly.

Stdlib only (http.server + Server-Sent Events), so it runs the same on macOS, Linux and Windows:
  * serves ui/static (three.js vendored: works offline at the venue)
  * digital twin: the Fairino MuJoCo model (sim/fairino/model.py) posed by UDP telemetry that every
    fairino_* script sends when started from here (ui/telemetry.py), from the sim AND the real arm
  * runs programs (ui/programs.py) as subprocesses: console output streamed, typed input forwarded
Binds to 127.0.0.1 only: nobody else on the network can start robot programs.
"""

from __future__ import annotations

import argparse
import codecs
import hashlib
import json
import os
import queue
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import webbrowser

import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(REPO))

import ui.programs as _programs  # noqa: E402

PROGRAMS_FILE = Path(_programs.__file__)
PROGRAMS = _programs.PROGRAMS


def programs() -> list:
    """ui/programs.py, re-read when the file changed (edit it while the UI runs: no restart needed)."""
    global PROGRAMS
    import importlib

    try:
        mtime = PROGRAMS_FILE.stat().st_mtime
        if mtime != getattr(programs, "mtime", None):
            if hasattr(programs, "mtime"):
                PROGRAMS = importlib.reload(_programs).PROGRAMS
            programs.mtime = mtime
    except Exception as e:  # syntax error while editing: keep the last good list
        print(f"ui/programs.py not reloaded: {e}", flush=True)
    return PROGRAMS


def dev_watcher():
    """Push 'programs' when ui/programs.py changes and 'reload' when the page's own files change."""
    def stamp():
        return max((f.stat().st_mtime for f in STATIC.glob("*.*")), default=0)

    def server_stamp():
        return max((f.stat().st_mtime for f in SERVER_FILES if f.exists()), default=0)

    seen_static, seen_prog, seen_server = stamp(), PROGRAMS_FILE.stat().st_mtime, server_stamp()
    while True:
        time.sleep(1.0)
        try:
            st, pr = stamp(), PROGRAMS_FILE.stat().st_mtime
        except OSError:
            continue
        if pr != seen_prog:
            seen_prog = pr
            hub.send("programs", programs())
        if st != seen_static:
            seen_static = st
            hub.send("reload", {})
        if server_stamp() != seen_server:
            hub.send("server_changed", {})

FAIRINO_RPC_PORT = 20003
DEFAULT_IP = "192.168.58.2"
LOG_KEEP = 200_000  # chars of console history sent to a page that (re)connects


# ------------------------------------------------------------------------------------------- events
class Hub:
    def __init__(self):
        self.clients: list[queue.Queue] = []
        self.lock = threading.Lock()

    def add(self) -> queue.Queue:
        q = queue.Queue(maxsize=500)
        with self.lock:
            self.clients.append(q)
        return q

    def remove(self, q):
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def send(self, event: str, data) -> None:
        msg = f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()
        with self.lock:
            for q in self.clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass  # slow page: drop frames rather than block


hub = Hub()


# --------------------------------------------------------------------------------------- digital twin
class Twin:
    """Fairino MuJoCo model posed by telemetry (or the sim start pose when nothing runs)."""

    def __init__(self):
        self.error = None
        self.lock = threading.Lock()
        self.arm = None  # last telemetry dict
        self.t_arm = 0.0
        self.fingers = {"left": 0.0, "right": 0.0}
        self.gripper_sensors: dict[str, float] = {}
        self.grasped: bool = False
        self.objects: dict[str, dict] = {}
        self._scene_mtime = -1.0
        self._last_scene_check = 0.0
        self.rate = 0.0
        try:
            import mujoco

            from sim.fairino.model import JOINTS, build_model, ctrl_to_model, load_calibration

            self.mj = mujoco
            self.cal = load_calibration()
            self.model = build_model(self.cal, table=False)
            self.data = mujoco.MjData(self.model)
            self.qadr = [self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINTS]
            self.ctrl_to_model = ctrl_to_model
            self.q_home = list(self.cal.get("sim_start_joints_deg", [53.8, -69.0, 87.8, -160.6, -89.3, -44.9]))
            self.q = list(self.q_home)
            self._pose(self.q)
            self.bodies = sorted({int(b) for b in self.model.geom_bodyid if b > 0})
            self.tcp_site = self.model.site("tcp").id
        except Exception as e:  # model not downloaded yet, mujoco missing, ...
            self.error = f"{type(e).__name__}: {e}"

    def _pose(self, q_deg):
        self.data.qpos[self.qadr] = self.ctrl_to_model(q_deg, self.cal)
        self.mj.mj_kinematics(self.model, self.data)

    def geometry(self) -> dict:
        if self.error:
            return {"error": self.error}
        m = self.model
        geoms = []
        for g in range(m.ngeom):
            if m.geom_type[g] == self.mj.mjtGeom.mjGEOM_PLANE:
                continue
            name = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_GEOM, g) or ""
            geoms.append({
                "body": int(m.geom_bodyid[g]), "type": int(m.geom_type[g]), "name": name,
                "size": m.geom_size[g].tolist(), "pos": m.geom_pos[g].tolist(), "quat": m.geom_quat[g].tolist(),
                "rgba": m.geom_rgba[g].tolist(),
                "mesh": int(m.geom_dataid[g]) if m.geom_type[g] == self.mj.mjtGeom.mjGEOM_MESH else -1,
            })
        lim = self.cal["soft_limits_deg"]
        sid, fid = self.tcp_site, self.model.site("flange").id
        body = int(m.site_bodyid[sid])
        R = np.zeros(9)
        self.mj.mju_quat2Mat(R, m.site_quat[sid])
        flange_in_tcp = R.reshape(3, 3).T @ (m.site_pos[fid] - m.site_pos[sid])
        tool = {"body": self.bodies.index(body) if body in self.bodies else len(self.bodies) - 1,
                "pos": m.site_pos[sid].tolist(), "quat": m.site_quat[sid].tolist(),
                "flange": flange_in_tcp.tolist(), "finger_axis_deg": float(self.cal.get("finger_axis_deg", 0.0))}
        try:  # parallelogram finger geometry (tasks/finger_compensation.py, follows the firmware calibration)
            from tasks.finger_compensation import ParallelogramFinger

            f = ParallelogramFinger()
            tool["finger"] = {"link": f.link_length, "phi_open": f.phi_open_deg, "phi_closed": f.phi_closed_deg}
        except Exception:
            pass
        table_z = None
        touch = REPO / "poses" / "touch2.json"  # taught with the open fingertips ON the table
        if touch.exists():
            try:
                self._pose(json.loads(touch.read_text())["joints_deg"][0])
                table_z = float(self.data.site_xpos[sid][2])
            except Exception:
                pass
            self._pose(self.q)
        return {"geoms": geoms, "bodies": self.bodies, "limits": lim, "home": self.q_home, "tool": tool,
                "table_z": table_z, "targets": _table_targets_dict(),
                "types": {"box": int(self.mj.mjtGeom.mjGEOM_BOX), "mesh": int(self.mj.mjtGeom.mjGEOM_MESH),
                          "sphere": int(self.mj.mjtGeom.mjGEOM_SPHERE),
                          "cylinder": int(self.mj.mjtGeom.mjGEOM_CYLINDER),
                          "capsule": int(self.mj.mjtGeom.mjGEOM_CAPSULE)}}

    def mesh(self, i: int) -> bytes:
        m = self.model
        va, nv = m.mesh_vertadr[i], m.mesh_vertnum[i]
        fa, nf = m.mesh_faceadr[i], m.mesh_facenum[i]
        v = m.mesh_vert[va:va + nv].astype("<f4").tobytes()
        f = m.mesh_face[fa:fa + nf].astype("<u4").tobytes()
        return struct.pack("<II", nv, nf) + v + f

    def on_arm(self, arm: dict):
        with self.lock:
            now = time.time()
            dt = now - self.t_arm
            if 0 < dt < 1:
                self.rate = 0.9 * self.rate + 0.1 / dt
            self.arm, self.t_arm = arm, now

    def _sync_disk_objects(self, live_sim: bool):
        if live_sim:
            return
        now = time.monotonic()
        if now - self._last_scene_check < 0.35:
            return
        self._last_scene_check = now
        try:
            from sim.fairino.sim_objects import load_sim_objects, scene_file_path, to_ui_objects_dict

            sf = scene_file_path()
            mtime = sf.stat().st_mtime if sf.exists() else 0.0
            if mtime != self._scene_mtime:
                self._scene_mtime = mtime
                self.objects = to_ui_objects_dict(load_sim_objects(sf))
        except Exception:
            pass

    def frame(self) -> dict:
        with self.lock:
            live = self.arm is not None and time.time() - self.t_arm < 1.5
            src = (self.arm or {}).get("source", "idle") if live else "idle"
            self._sync_disk_objects(live and src == "sim")
            arm = self.arm or {}
            last_q = arm.get("q")
            if not live:  # keep the last pose on screen, but don't show stale status as current
                arm = {"q": last_q} if last_q else {}
            q = arm.get("q") or self.q
            if not self.error:
                self._pose(q)
                self.q = list(q)
            bodies = [] if self.error else [self.data.xpos[b].tolist() + self.data.xquat[b].tolist()
                                            for b in self.bodies]
            tcp = arm.get("tcp") if live else None
            if tcp is None and not self.error:  # idle: TCP of the shown pose, from the model
                tcp = (self.data.site_xpos[self.tcp_site] * 1000.0).tolist()
            return {"src": src, "q": [round(v, 2) for v in q],
                    "tcp": tcp, "mode": arm.get("mode"), "state": arm.get("state"),
                    "fault": arm.get("fault"), "estop": arm.get("estop"), "enabled": arm.get("enabled"),
                    "hz": round(self.rate if live else 0.0, 1), "bodies": bodies, "fingers": self.fingers,
                    "gripper_sensors": dict(self.gripper_sensors), "grasped": bool(self.grasped),
                    "objects": dict(self.objects)}


twin: Twin | None = None
bus_bridge = None


def telemetry_listener(sock: socket.socket):
    while True:
        try:
            data, _ = sock.recvfrom(65536)
            msg = json.loads(data)
        except Exception:
            continue
        if "arm" in msg and twin:
            twin.on_arm(msg["arm"])
        if "fingers" in msg and twin:
            twin.fingers.update(msg["fingers"])
        if "gripper_sensors" in msg and twin and isinstance(msg["gripper_sensors"], dict):
            with twin.lock:
                twin.gripper_sensors = dict(msg["gripper_sensors"])
        if "grasped" in msg and twin:
            with twin.lock:
                twin.grasped = bool(msg["grasped"])
        if "objects" in msg and twin:
            with twin.lock:
                twin.objects = dict(msg["objects"])


def _table_targets_dict() -> list[dict]:
    try:
        from sim.fairino.sim_objects import SIM_OBJECT_SPECS
        from tasks.table_demo import TABLE_SETTING_TARGETS

        out = []
        for lbl, pose in TABLE_SETTING_TARGETS.items():
            spec = SIM_OBJECT_SPECS.get(lbl)
            if spec:
                out.append({"label": lbl, "x": pose.x, "y": pose.y, "yaw": pose.yaw,
                            "shape": spec.shape, "size": [spec.length, spec.width, spec.height]})
        return out
    except Exception:
        return []


def _handle_sim_objects_action(req: dict) -> tuple[dict, int]:
    from sim.fairino.sim_objects import (
        clear_sim_objects,
        load_sim_objects,
        remove_sim_object,
        spawn_demo_set,
        spawn_sim_object,
        to_ui_objects_dict,
    )

    act = str(req.get("action") or "list")
    if act == "gesture":
        try:
            from ipc.bus import connect_bus
            from vision.node import TOPIC_GESTURES

            with connect_bus(name="ui-gesture", auto_start=False) as b:
                b.publish(TOPIC_GESTURES, {"pose": req.get("pose"), "xy": req.get("xy"), "ts": time.time()})
        except Exception:
            pass
        return {"ok": True}, 200

    try:
        if act == "preset":
            objs = spawn_demo_set(scatter=False)
        elif act == "scatter":
            objs = spawn_demo_set(scatter=True)
        elif act == "spawn":
            lbl = str(req.get("label") or "coffee_cup")
            x = float(req.get("x", 0.15))
            y = float(req.get("y", -0.45))
            yaw_deg = float(req.get("yaw_deg", 0.0))
            spawn_sim_object(lbl, x, y, yaw=float(np.radians(yaw_deg)), replace_label=bool(req.get("replace", True)))
            objs = load_sim_objects()
        elif act == "remove":
            objs = remove_sim_object(str(req.get("target") or ""))
        elif act == "clear":
            clear_sim_objects()
            objs = []
        else:
            objs = load_sim_objects()
    except Exception as e:
        return {"error": str(e)}, 400

    ui_objs = to_ui_objects_dict(objs)
    if twin is not None:
        with twin.lock:
            twin.objects = dict(ui_objs)
            twin._scene_mtime = -1.0
        hub.send("pose", twin.frame())
    return {"ok": True, "objects": ui_objs}, 200


def pose_broadcaster():
    last = None
    t_last = 0.0
    while True:
        time.sleep(1 / 30)
        if twin is None:
            continue
        f = twin.frame()
        obj_key = json.dumps(f["objects"], sort_keys=True) if f["objects"] else ""
        key = (f["src"], tuple(f["q"]), f["fault"] and tuple(f["fault"]), f["state"], tuple(f["fingers"].values()),
               obj_key)
        if key != last or time.time() - t_last > 1.0:
            hub.send("pose", f)
            last, t_last = key, time.time()


# ------------------------------------------------------------------------------------------- sessions
class Session:
    """One console tab: a program (pipes, line input) or a shell (real PTY: zsh/bash/PowerShell, `claude`)."""

    def __init__(self, sid: int, kind: str, title: str, info: dict):
        self.id, self.kind, self.title, self.info = sid, kind, title, info
        self.proc = None  # subprocess.Popen, or winpty.PtyProcess on Windows shells
        self.master = None  # PTY master fd (POSIX shells)
        self.pty = False
        self.log = ""
        self.code = None
        self.t0 = time.time()
        self.lock = threading.Lock()

    @property
    def running(self) -> bool:
        if self.proc is None:
            return False
        if hasattr(self.proc, "poll"):
            return self.proc.poll() is None
        return self.proc.isalive()  # winpty

    def status(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "pty": self.pty, "running": self.running,
                "code": self.code, "t0": self.t0, **self.info}

    def emit(self, text: str, kind: str = "out"):
        with self.lock:
            self.log = (self.log + text)[-LOG_KEEP:]
        hub.send("out", {"id": self.id, "data": text, "kind": kind})

    def finished(self, code):
        self.code = code
        if self.kind == "program":
            self.emit(f"\n[exit {code}]\n", "exit")
        else:
            self.emit(f"\r\n[shell exited {code}]\r\n", "exit")
        hub.send("session", self.status())


class Adopted:
    """A child inherited across a hot restart. exec() keeps our pid, so it is still OUR child: we can wait on it."""

    def __init__(self, pid: int, stdin_fd=None, stdout_fd=None):
        self.pid, self.returncode = pid, None
        self.stdin = os.fdopen(stdin_fd, "wb", buffering=0) if stdin_fd is not None else None
        self.stdout = os.fdopen(stdout_fd, "rb") if stdout_fd is not None else None

    def poll(self):
        if self.returncode is None:
            try:
                pid, st = os.waitpid(self.pid, os.WNOHANG)
            except ChildProcessError:
                self.returncode = -1
                return self.returncode
            if pid:
                self.returncode = os.waitstatus_to_exitcode(st)
        return self.returncode

    def wait(self, timeout=None):
        t_end = None if timeout is None else time.time() + timeout
        while self.poll() is None:
            if t_end is not None and time.time() > t_end:
                raise subprocess.TimeoutExpired("adopted", timeout)
            time.sleep(0.05)
        return self.returncode

    def send_signal(self, sig):
        os.kill(self.pid, sig)

    def terminate(self):
        self.send_signal(signal.SIGTERM)

    def kill(self):
        self.send_signal(signal.SIGKILL)


class Sessions:
    def __init__(self, telemetry_port: int):
        self.items: dict[int, Session] = {}
        self.next_id = 1
        self.lock = threading.Lock()
        self.telemetry_port = telemetry_port

    def _new(self, kind, title, info) -> Session:
        with self.lock:
            s = Session(f"p{self.next_id}", kind, title, info)
            self.items[s.id] = s
            self.next_id += 1
        return s

    def env(self) -> dict:
        venv_bin = REPO / ".venv" / ("Scripts" if os.name == "nt" else "bin")
        path = str(venv_bin) + os.pathsep + os.environ.get("PATH", "")
        return dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PATH=path,
                    VIRTUAL_ENV=str(REPO / ".venv"), GETAGRIP_TELEMETRY=f"127.0.0.1:{self.telemetry_port}")

    def robot_busy(self) -> Session | None:
        return next((s for s in self.items.values() if s.kind == "program" and s.running and s.info.get("robot")),
                    None)

    def list(self) -> list[dict]:
        return [s.status() for s in self.items.values()]

    def get(self, sid) -> Session | None:
        return self.items.get(str(sid))

    # ------------------------------------------------------------------ programs
    def start_program(self, req: dict) -> tuple[Session | None, str | None]:
        prog = next((p for p in programs() if p["id"] == req.get("program")), None)
        if prog is None:
            return None, "unknown program"
        busy = self.robot_busy()
        if prog.get("robot") and busy:
            return None, f"'{busy.title}' is driving the arm: stop it first (one arm program at a time)"
        try:
            variant = prog["variants"][int(req.get("variant", 0))]
        except (IndexError, ValueError):
            return None, "unknown variant"
        pose = (req.get("pose") or "demo").strip()
        args = [a.replace("{pose}", pose) for a in variant["args"]]
        mode = req.get("mode", "sim")
        if prog.get("robot"):
            args += ["--sim"] if mode == "sim" else ["--ip", (req.get("ip") or DEFAULT_IP).strip()]
        try:
            args += shlex.split(req.get("extra") or "", posix=os.name != "nt")
        except ValueError as e:
            return None, f"extra arguments: {e}"
        head = ["-m", prog["module"]] if "module" in prog else [str(REPO / prog["script"])]
        cmd = [sys.executable, "-u", *head, *args]
        kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        try:
            proc = subprocess.Popen(cmd, cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, env=self.env(), **kw)
        except OSError as e:
            return None, str(e)
        shown = " ".join(["python", *head, *args]).replace(str(REPO) + os.sep, "")
        mode_shown = mode if prog.get("robot") else "local"
        s = self._new("program", prog["title"], {"program": prog["id"], "variant": variant["label"],
                                                 "mode": mode_shown, "cmd": shown, "robot": bool(prog.get("robot"))})
        s.proc = proc
        hub.send("session", s.status())
        s.emit(f"$ {shown}\n", "cmd")
        threading.Thread(target=self._read_pipe, args=(s,), daemon=True).start()
        return s, None

    def _read_pipe(self, s: Session):
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        out = s.proc.stdout
        while True:
            chunk = out.read1(4096) if hasattr(out, "read1") else out.read(1)
            if not chunk:
                break
            s.emit(dec.decode(chunk))
        s.finished(s.proc.wait())

    # ------------------------------------------------------------------ shells
    # shells: see ui/termd.py (they live outside this server so they survive restarts)

    @staticmethod
    def _winsize(fd, cols, rows):
        import fcntl
        import termios

        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", max(rows, 2), max(cols, 10), 0, 0))

    def _read_pty(self, s: Session):
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            try:
                chunk = os.read(s.master, 65536)
            except OSError:  # EIO: the shell exited
                break
            if not chunk:
                break
            s.emit(dec.decode(chunk))
        try:
            os.close(s.master)
        except OSError:
            pass
        s.finished(s.proc.wait())

    def _read_winpty(self, s: Session):
        while s.proc.isalive():
            try:
                data = s.proc.read(65536)
            except EOFError:
                break
            if data:
                s.emit(data)
        s.finished(s.proc.exitstatus)

    # ------------------------------------------------------------------ input / control
    def write(self, sid, data: str | None = None, text: str | None = None) -> str | None:
        s = self.get(sid)
        if s is None or not s.running:
            return "that session is not running"
        try:
            if s.pty:
                raw = data if data is not None else (text or "") + "\r"
                if os.name == "nt":
                    s.proc.write(raw)
                else:
                    os.write(s.master, raw.encode())
            else:
                line = text if text is not None else (data or "").rstrip("\r\n")
                s.proc.stdin.write((line + "\n").encode())
                s.proc.stdin.flush()
                s.emit(f"{line}\n", "in")
        except OSError as e:
            return str(e)
        return None

    def resize(self, sid, cols: int, rows: int) -> None:
        s = self.get(sid)
        if s is None or not s.pty or not s.running:
            return
        try:
            if os.name == "nt":
                s.proc.setwinsize(rows, cols)
            else:
                self._winsize(s.master, cols, rows)
        except OSError:
            pass

    def stop(self, sid) -> None:
        s = self.get(sid)
        if s is None or not s.running:
            return
        proc = s.proc
        if s.kind == "shell":
            if os.name == "nt":
                proc.terminate(force=True)
            else:
                try:
                    os.killpg(proc.pid, signal.SIGHUP)
                except OSError:
                    proc.terminate()
            return
        s.emit("\n[stopping: Ctrl+C sent, the script cleans up (drag off, manual mode)...]\n", "sys")
        try:
            proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        except OSError:
            pass

        def escalate():
            for after, action in ((6, proc.terminate), (3, proc.kill)):
                t_end = time.time() + after
                while time.time() < t_end:
                    if proc.poll() is not None:
                        return
                    time.sleep(0.1)
                s.emit(f"\n[{action.__name__}]\n", "sys")
                action()

        threading.Thread(target=escalate, daemon=True).start()

    def stop_robot(self) -> bool:
        s = self.robot_busy()
        if s:
            self.stop(s.id)
        return s is not None

    def close(self, sid) -> None:
        s = self.get(sid)
        if s is None:
            return
        if s.running:
            self.stop(s.id)
            if s.kind == "program":
                return  # tab closes after it exited (cleanup output stays visible until then)
        self.items.pop(s.id, None)
        hub.send("closed", {"id": s.id})

    # ------------------------------------------------------------------ hot restart (POSIX)
    def handover(self) -> dict:
        """Everything the next server needs to keep these sessions; their fds are made inheritable."""
        out = []
        for x in self.items.values():
            d = {"id": x.id, "kind": x.kind, "title": x.title, "info": x.info, "pty": x.pty, "log": x.log,
                 "code": x.code, "t0": x.t0}
            if x.running:
                fds = {"master": x.master} if x.kind == "shell" else \
                    {"stdin": x.proc.stdin.fileno(), "stdout": x.proc.stdout.fileno()}
                for fd in fds.values():
                    os.set_inheritable(fd, True)
                d.update(pid=x.proc.pid, fds=fds)
            out.append(d)
        return {"sessions": out, "next_id": self.next_id}

    def adopt(self, state: dict) -> int:
        n = 0
        for d in state["sessions"]:
            x = Session(d["id"], d["kind"], d["title"], d["info"])
            x.pty, x.log, x.code, x.t0 = d["pty"], d["log"], d["code"], d["t0"]
            self.items[x.id] = x
            if d.get("pid"):
                fds = d["fds"]
                if x.kind == "shell":
                    x.proc, x.master = Adopted(d["pid"]), fds["master"]
                    threading.Thread(target=self._read_pty, args=(x,), daemon=True).start()
                else:
                    x.proc = Adopted(d["pid"], fds["stdin"], fds["stdout"])
                    threading.Thread(target=self._read_pipe, args=(x,), daemon=True).start()
                n += 1
        self.next_id = max([state.get("next_id", 1)] + [int(k[1:]) + 1 for k in self.items if k[1:].isdigit()])
        return n

    def shutdown(self):
        for s in list(self.items.values()):
            if s.running:
                self.stop(s.id)
        t_end = time.time() + 10
        while time.time() < t_end and any(s.running and s.kind == "program" for s in self.items.values()):
            time.sleep(0.1)
        for s in self.items.values():
            if s.running and hasattr(s.proc, "kill"):
                s.proc.kill()


sessions: Sessions | None = None


# ------------------------------------------------------------------------------- terminal daemon client
class Termd:
    """Client of ui/termd.py, which owns the shells so they outlive this server. We start it (detached) when the
    first shell is needed, mirror its sessions for the page and relay its events into our hub."""

    def __init__(self, port: int = 8766):
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.shells: dict[str, dict] = {}  # id -> status (+log)
        self.lock = threading.Lock()
        self.version = hashlib.sha256((REPO / "ui" / "termd.py").read_bytes()).hexdigest()[:12]

    def req(self, path: str, body: dict | None = None, timeout: float = 3.0) -> dict:
        import urllib.error
        import urllib.request

        data = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return json.loads(e.read())
            except ValueError:
                return {"error": str(e)}
        except OSError as e:
            return {"error": f"terminal service not reachable: {e}"}

    def ping(self) -> dict | None:
        p = self.req("/api/ping", timeout=0.5)
        return None if "error" in p else p

    def ensure(self) -> str | None:
        p = self.ping()
        if p and p.get("version") != self.version and not p.get("running"):
            self.req("/api/quit", {})  # old code and nothing running: replace it
            time.sleep(0.6)
            p = None
        if p is None:
            log = open(REPO / "logs" / "termd.log", "ab")
            kw = ({"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
                  if os.name == "nt" else {"start_new_session": True})
            subprocess.Popen([sys.executable, "-m", "ui.termd", "--port", str(self.port)], cwd=REPO,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, close_fds=True, **kw)
            t_end = time.time() + 8
            while time.time() < t_end and (p := self.ping()) is None:
                time.sleep(0.1)
            if p is None:
                return "could not start the terminal service (see logs/termd.log)"
        self.req("/api/register", {"port": _ports.get("http")})
        return None

    def relay(self):
        """Follow termd's event stream (reconnects; termd may start later or restart)."""
        import http.client

        while True:
            if self.ping() is None:
                time.sleep(1.5)
                continue
            self.req("/api/register", {"port": _ports.get("http")})
            try:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=40)
                conn.request("GET", "/api/events")
                resp = conn.getresponse()
                event, data = None, []
                while True:
                    line = resp.fp.readline()
                    if not line:
                        break
                    line = line.decode("utf-8", "replace").rstrip("\r\n")
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        data.append(line[5:].lstrip())
                    elif not line and event:
                        self._dispatch(event, json.loads("\n".join(data)))
                        event, data = None, []
            except (OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(0.5)

    def _dispatch(self, event: str, d):
        with self.lock:
            if event == "hello":
                self.shells = {x["id"]: x for x in d["sessions"]}
                hub.send("shells", d["sessions"])
                return
            if event == "out" and d["id"] in self.shells:
                x = self.shells[d["id"]]
                x["log"] = (x.get("log", "") + d["data"])[-LOG_KEEP:]
            elif event == "session":
                self.shells[d["id"]] = {**self.shells.get(d["id"], {}), **d}
            elif event == "closed":
                self.shells.pop(d["id"], None)
            elif event == "popped" and d["id"] in self.shells:
                self.shells[d["id"]]["popped"] = d["on"]
            elif event == "resize" and d["id"] in self.shells:
                self.shells[d["id"]].update(cols=d["cols"], rows=d["rows"])
        if event in ("out", "session", "closed", "popped", "resize"):
            hub.send(event, d)

    def list(self) -> list[dict]:
        with self.lock:
            return [dict(x) for x in self.shells.values()]


termd = Termd(int(os.environ.get("GETAGRIP_TERMD_PORT", "8766")))


# ------------------------------------------------------------------------------------------ robot link
class Link:
    def __init__(self):
        self.ip = DEFAULT_IP
        self.state = {"ip": self.ip, "reachable": False, "ms": None}

    def loop(self):
        while True:
            ip = self.ip
            t0 = time.perf_counter()
            try:
                with socket.create_connection((ip, FAIRINO_RPC_PORT), timeout=0.5):
                    ok = True
            except OSError:
                ok = False
            self.state = {"ip": ip, "reachable": ok, "ms": round((time.perf_counter() - t0) * 1000) if ok else None}
            hub.send("link", self.state)
            time.sleep(2.0)


link = Link()


def system_info() -> dict:
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, timeout=3).stdout.strip()
        except Exception:
            return ""

    import platform

    return {"python": platform.python_version(), "os": f"{platform.system()} {platform.machine()}",
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"), "commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "model": twin.error if twin and twin.error else "ok", "termd_url": termd.url}


# ------------------------------------------------------------------------------------------------ http
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode())

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/events":
            return self._events()
        if path == "/api/model":
            return self._json(twin.geometry() if twin else {"error": "starting"})
        if path.startswith("/api/mesh/"):
            return self._send(200, twin.mesh(int(path.rsplit("/", 1)[1])), "application/octet-stream")
        if path == "/api/programs":
            return self._json(programs())
        if path == "/api/sessions":
            return self._json(sessions.list())
        if path == "/api/poses":
            return self._json(sorted(p.stem for p in (REPO / "poses").glob("*.json")))
        if path == "/api/info":
            return self._json(system_info())
        if path == "/api/sim/objects":
            from sim.fairino.sim_objects import load_sim_objects, to_ui_objects_dict

            return self._json({"objects": to_ui_objects_dict(load_sim_objects()),
                               "targets": _table_targets_dict()})
        if path == "/api/bus/status":
            return self._json(bus_bridge.status() if bus_bridge else {"bus_online": False, "nodes": {}})
        f = (STATIC / ("index.html" if path == "/" else path.lstrip("/"))).resolve()
        if STATIC.resolve() not in f.parents or not f.is_file():
            return self._send(404, b"not found", "text/plain")
        self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))

    def do_POST(self):
        path = urlparse(self.path).path
        n = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._json({"error": "bad json"}, 400)
        if path == "/api/run":
            if req.get("ip"):
                link.ip = req["ip"].strip()
            sess, err = sessions.start_program(req)
            return self._json({"error": err} if err else {"ok": True, "id": sess.id}, 409 if err else 200)
        shell = str(req.get("id", "")).startswith("t")  # shells live in ui/termd.py
        if path == "/api/shell":
            err = termd.ensure()
            r = {"error": err} if err else termd.req("/api/shell", req)
            return self._json(r, 409 if "error" in r else 200)
        if path == "/api/stop":  # Esc / STOP button: the arm program
            if shell:
                return self._json({"ok": True})
            sessions.stop_robot() if req.get("id") is None else sessions.stop(req["id"])
            return self._json({"ok": True})
        if path in ("/api/input", "/api/resize", "/api/close", "/api/recall") and shell:
            r = termd.req(path, req)
            return self._json(r, 409 if "error" in r else 200)
        if path == "/api/input":
            err = sessions.write(req.get("id"), data=req.get("data"), text=req.get("text"))
            return self._json({"error": err} if err else {"ok": True}, 409 if err else 200)
        if path == "/api/resize":
            sessions.resize(req.get("id"), int(req.get("cols") or 80), int(req.get("rows") or 24))
            return self._json({"ok": True})
        if path == "/api/close":
            sessions.close(req.get("id"))
            return self._json({"ok": True})
        if path == "/api/restart":
            err = hot_restart_check()
            if err:
                return self._json({"error": err}, 409)
            self._json({"ok": True})
            threading.Timer(0.3, hot_restart).start()
            return
        if path == "/api/ip":
            link.ip = str(req.get("ip") or DEFAULT_IP).strip()
            return self._json({"ok": True})
        if path == "/api/sim/objects":
            res, code = _handle_sim_objects_action(req)
            return self._json(res, code)
        if path == "/api/gripper/cmd":
            if bus_bridge is None:
                return self._json({"error": "bus bridge unavailable"}, 503)
            res, code = bus_bridge.send_gripper_cmd(req)
            return self._json(res, code)
        if path == "/api/stack/launch":
            res, code = _launch_demo_stack(req)
            return self._json(res, code)
        self._json({"error": "unknown"}, 404)

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = hub.add()
        try:
            hello = {"sessions": [dict(x.status(), log=x.log) for x in sessions.items.values()] + termd.list(),
                     "link": link.state,
                     "bus": bus_bridge.status() if bus_bridge else {"bus_online": False, "nodes": {}}}
            self.wfile.write(f"event: hello\ndata: {json.dumps(hello)}\n\n".encode())
            self.wfile.flush()
            while True:
                try:
                    msg = q.get(timeout=15)
                except queue.Empty:
                    msg = b": ping\n\n"
                self.wfile.write(msg)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            hub.remove(q)


def _zed_node_running(timeout: float = 0.25) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen("http://127.0.0.1:8554/health", timeout=timeout) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 500
    except Exception:
        return False


def _find_variant_index(prog_id: str, needle: str, default: int = 0) -> int:
    prog = next((p for p in programs() if p["id"] == prog_id), None)
    if not prog:
        return default
    for i, var in enumerate(prog.get("variants", [])):
        if needle in var.get("args", []):
            return i
    return default


def _launch_demo_stack(req: dict) -> tuple[dict, int]:
    """1-click launch of persistent perception_node + gripper_node (skips already-running nodes)."""
    mode = str(req.get("mode") or "sim")
    started: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []

    # Ensure the IPC broker is up once before spawning child nodes so they don't race binding :7667.
    try:
        from ipc.bus import connect_bus

        with connect_bus(name="ui_stack_init", auto_start=True, connect_timeout=1.5):
            pass
    except Exception:
        pass

    bus_st = bus_bridge.status() if bus_bridge else {"nodes": {}}
    nodes = bus_st.get("nodes", {})

    running_ids = {s.info.get("program") for s in sessions.items.values() if s.running}
    if mode == "sim":
        perc_variant = _find_variant_index("perception_node", "sim", default=2)
        grip_variant = _find_variant_index("gripper_node", "--sim", default=1)
    else:
        perc_cam = "zed:127.0.0.1" if _zed_node_running() else "zed"
        perc_variant = _find_variant_index("perception_node", perc_cam, default=0)
        grip_variant = _find_variant_index("gripper_node", "MEGAGRIPPER", default=0)

    targets = [
        ("perception_node", "perception", perc_variant),
        ("gripper_node", "gripper", grip_variant),
    ]
    for prog_id, node_key, variant_idx in targets:
        if nodes.get(node_key) or prog_id in running_ids:
            skipped.append(prog_id)
            continue
        sess, err = sessions.start_program({"program": prog_id, "variant": variant_idx, "mode": mode})
        if err:
            errors.append(f"{prog_id}: {err}")
        elif sess is not None:
            started.append(prog_id)
    code = 200 if not errors else 409
    return {"ok": not errors, "started": started, "skipped": skipped, "errors": errors}, code


HANDOVER_ENV = "GETAGRIP_UI_HANDOVER"
SERVER_FILES = [Path(__file__), Path(__file__).with_name("telemetry.py"), Path(__file__).with_name("bus_bridge.py"),
                REPO / "sim" / "fairino" / "model.py", REPO / "sim" / "fairino" / "sim_objects.py"]
# (ui/termd.py is NOT restarted with the server: that is the point. A new termd version is picked up when no
# shell runs: the server replaces an outdated idle termd on the next shell.)
_ports: dict = {}


def hot_restart_check() -> str | None:
    if os.name == "nt":
        return "hot restart needs macOS/Linux: on Windows restart launch.py (Ctrl+C, then py launch.py)"
    r = subprocess.run([sys.executable, "-c", "import ui.server, ui.telemetry, ui.programs, ui.termd, sim.fairino.model"],
                       cwd=REPO, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:  # never exec into a broken server: the sessions would be orphaned
        return "server code does not import, NOT restarting:\n" + (r.stderr.strip().splitlines() or ["?"])[-1]
    return None


def hot_restart():
    """Replace this process with a fresh server (os.execv keeps the pid, so shells/programs stay our children).
    Their PTY/pipe fds are inherited; the new server adopts them. Browser tabs reconnect by themselves."""
    import tempfile

    state = {"sessions": sessions.handover(), "udp_port": _ports["udp"], "http_port": _ports["http"],
             "link_ip": link.ip}
    fd, path = tempfile.mkstemp(prefix="grip-handover-", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(state, f)
    os.environ[HANDOVER_ENV] = path
    print("\n  [hot restart] new server code, keeping", len(state["sessions"]["sessions"]), "session(s) ...", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os.chdir(REPO)
    os.execv(sys.executable, [sys.executable, "-m", "ui.server", "--port", str(_ports["http"]), "--no-browser"])


def _interrupt(*_):
    raise KeyboardInterrupt


def main() -> None:
    global twin, sessions, bus_bridge
    signal.signal(signal.SIGINT, _interrupt)  # also when started with SIGINT ignored (background/IDE)
    signal.signal(signal.SIGTERM, _interrupt)
    ap = argparse.ArgumentParser(description="GetAGrip control UI")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    handover = None
    if os.environ.get(HANDOVER_ENV):
        path = Path(os.environ.pop(HANDOVER_ENV))
        try:
            handover = json.loads(path.read_text())
        finally:
            path.unlink(missing_ok=True)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:  # fixed port: shells in ui/termd.py (and their scripts) outlive this server and keep sending here
        udp.bind(("127.0.0.1", handover["udp_port"] if handover else 8767))
    except OSError:
        udp.bind(("127.0.0.1", 0))
    sessions = Sessions(udp.getsockname()[1])
    if handover:
        link.ip = handover.get("link_ip", link.ip)
        print(f"  [hot restart] adopted {sessions.adopt(handover['sessions'])} running session(s)", flush=True)
    server = None
    ports = [handover["http_port"]] * 40 if handover else range(args.port, args.port + 20)
    for port in ports:
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            if handover:
                time.sleep(0.05)
            continue
    if server is None:
        raise SystemExit(f"no free port in {args.port}..{args.port + 19}")
    server.daemon_threads = True
    _ports.update(udp=udp.getsockname()[1], http=server.server_address[1])
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"\n  G.R.I.P. control UI  ->  {url}\n  (Ctrl+C here to quit)\n", flush=True)
    twin = Twin()
    if twin.error:
        print(f"  3D twin unavailable: {twin.error}\n  -> with internet: python scripts/fetch_assets.py", flush=True)
    from ui.bus_bridge import BusBridge

    bus_bridge = BusBridge(hub, twin).start()
    for target in (lambda: telemetry_listener(udp), pose_broadcaster, link.loop, dev_watcher, termd.relay):
        threading.Thread(target=target, daemon=True).start()
    if not args.no_browser and not handover:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nshutting down ...")
    finally:
        if bus_bridge is not None:
            bus_bridge.stop()
        sessions.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
