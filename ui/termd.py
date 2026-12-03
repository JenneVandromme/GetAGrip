"""Terminal daemon: owns the UI's shells, so they (and their pop-out windows) survive the UI server.

Started (detached, in its own process group) by ui/server.py when the first shell is needed; Ctrl+C on
launch.py does not reach it. Stdlib only, 127.0.0.1 only. The UI server is a client: it proxies the main page's
shell traffic here and relays our events. Pop-out windows load term.html from HERE and talk to us directly,
so they keep working while the UI server is down; after `python3 launch.py` the new server reconnects.

    python -m ui.termd [--port 8766]      # normally started by ui/server.py, not by hand
Exits by itself after IDLE_EXIT s with no shells and nobody connected.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
PORT = int(os.environ.get("GETAGRIP_TERMD_PORT", "8766"))
TELEMETRY_PORT = 8767  # fixed, so shells started before a UI restart still reach the new server's 3D twin
LOG_KEEP = 200_000
IDLE_EXIT = 600.0
VERSION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
SERVED = {"/term.html", "/term.js", "/style.css", "/vendor/xterm/xterm.js", "/vendor/xterm/xterm.css",
          "/vendor/xterm/addon-fit.js"}
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}


def _take_ctty():
    """In the child, after setsid: make the PTY (fd 0) its controlling terminal, like a real terminal app does.
    Without it the kernel never sends SIGWINCH on resize, so claude/vim/top keep drawing at the old size."""
    import fcntl
    import termios

    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


class Hub:
    def __init__(self):
        self.clients: list[tuple[queue.Queue, str | None]] = []
        self.lock = threading.Lock()

    def add(self, popout: str | None) -> queue.Queue:
        q = queue.Queue(maxsize=2000)
        with self.lock:
            self.clients.append((q, popout))
        return q

    def remove(self, q):
        with self.lock:
            self.clients = [c for c in self.clients if c[0] is not q]

    def send(self, event: str, data, only_popout: str | None = None):
        msg = f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()
        with self.lock:
            for q, pop in self.clients:
                if only_popout is not None and pop != only_popout:
                    continue
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass

    def count(self) -> int:
        return len(self.clients)

    def popout_viewers(self, sid: str) -> int:
        return sum(1 for _, pop in self.clients if pop == sid)


hub = Hub()


class Shell:
    def __init__(self, sid: str, title: str):
        self.id, self.title = sid, title
        self.proc = None
        self.master = None
        self.log = ""
        self.code = None
        self.t0 = time.time()
        self.cols, self.rows = 100, 24  # current PTY size: viewers replay the log at this size, then reflow
        self.lock = threading.Lock()

    @property
    def running(self) -> bool:
        if self.proc is None:
            return False
        return self.proc.poll() is None if hasattr(self.proc, "poll") else self.proc.isalive()

    def status(self, with_log: bool = False) -> dict:
        d = {"id": self.id, "kind": "shell", "title": self.title, "pty": True, "running": self.running,
             "code": self.code, "t0": self.t0, "mode": "local", "popped": hub.popout_viewers(self.id) > 0,
             "cols": self.cols, "rows": self.rows}
        if with_log:
            d["log"] = self.log
        return d

    def emit(self, text: str, kind: str = "out"):
        with self.lock:
            self.log = (self.log + text)[-LOG_KEEP:]
        hub.send("out", {"id": self.id, "data": text, "kind": kind})


class Daemon:
    def __init__(self):
        self.shells: dict[str, Shell] = {}
        self.n = 0
        self.lock = threading.Lock()
        self.server_port = None
        self.t_idle = time.time()

    def env(self) -> dict:
        venv_bin = REPO / ".venv" / ("Scripts" if os.name == "nt" else "bin")
        env = dict(os.environ, PATH=str(venv_bin) + os.pathsep + os.environ.get("PATH", ""),
                   VIRTUAL_ENV=str(REPO / ".venv"), PYTHONIOENCODING="utf-8", TERM="xterm-256color",
                   COLORTERM="truecolor", GETAGRIP_TELEMETRY=f"127.0.0.1:{TELEMETRY_PORT}")
        env.pop("GETAGRIP_TERMD_PORT", None)
        return env

    def create(self, cols: int, rows: int) -> Shell:
        with self.lock:
            self.n += 1
            s = Shell(f"t{self.n}", f"Shell {self.n}")
            s.cols, s.rows = cols, rows
            self.shells[s.id] = s
        if os.name == "nt":
            from winpty import PtyProcess

            s.proc = PtyProcess.spawn("powershell.exe -NoLogo", cwd=str(REPO), env=self.env(), dimensions=(rows, cols))
            threading.Thread(target=self._read_winpty, args=(s,), daemon=True).start()
        else:
            import pty

            master, slave = pty.openpty()
            self._winsize(master, cols, rows)
            shell = os.environ.get("SHELL") or ("/bin/zsh" if Path("/bin/zsh").exists() else "/bin/bash")
            s.proc = subprocess.Popen([shell, "-i"], cwd=REPO, env=self.env(), stdin=slave, stdout=slave, stderr=slave,
                                      start_new_session=True, close_fds=True, preexec_fn=_take_ctty)
            os.close(slave)
            s.master = master
            threading.Thread(target=self._read_pty, args=(s,), daemon=True).start()
        hub.send("session", s.status())
        return s

    @staticmethod
    def _winsize(fd, cols, rows):
        import fcntl
        import termios

        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", max(rows, 2), max(cols, 10), 0, 0))

    def _read_pty(self, s: Shell):
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            try:
                chunk = os.read(s.master, 65536)
            except OSError:
                break
            if not chunk:
                break
            s.emit(dec.decode(chunk))
        try:
            os.close(s.master)
        except OSError:
            pass
        self._finished(s, s.proc.wait())

    def _read_winpty(self, s: Shell):
        while s.proc.isalive():
            try:
                data = s.proc.read(65536)
            except EOFError:
                break
            if data:
                s.emit(data)
        self._finished(s, s.proc.exitstatus)

    def _finished(self, s: Shell, code):
        s.code = code
        s.emit(f"\r\n[shell exited {code}]\r\n", "exit")
        hub.send("session", s.status())

    def write(self, sid, data=None, text=None) -> str | None:
        s = self.shells.get(sid)
        if s is None or not s.running:
            return "that shell is not running"
        raw = data if data is not None else (text or "") + "\r"
        try:
            s.proc.write(raw) if os.name == "nt" else os.write(s.master, raw.encode())
        except OSError as e:
            return str(e)
        return None

    def resize(self, sid, cols: int, rows: int):
        s = self.shells.get(sid)
        if s is None or not s.running:
            return
        try:
            s.proc.setwinsize(rows, cols) if os.name == "nt" else self._winsize(s.master, cols, rows)
        except OSError:
            return
        if (cols, rows) != (s.cols, s.rows):
            s.cols, s.rows = cols, rows
            hub.send("resize", {"id": sid, "cols": cols, "rows": rows})  # hidden copies follow the owner's size

    def close(self, sid):
        s = self.shells.pop(sid, None)
        if s is None:
            return
        if s.running:
            try:
                if os.name == "nt":
                    s.proc.terminate(force=True)
                else:
                    os.killpg(s.proc.pid, signal.SIGHUP)
            except OSError:
                pass
        hub.send("recall", {"id": sid}, only_popout=sid)
        hub.send("closed", {"id": sid})

    def stop_arm(self) -> str | None:
        if not self.server_port:
            return "the UI server is not running (no arm program can be running either)"
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{self.server_port}/api/stop", data=b"{}",
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=2).read()
        except OSError:
            return "the UI server is not running (no arm program can be running either)"
        return None

    def idle_loop(self):
        while True:
            time.sleep(10)
            if any(s.running for s in self.shells.values()) or hub.count():
                self.t_idle = time.time()
            elif time.time() - self.t_idle > IDLE_EXIT:
                os._exit(0)


daemon = Daemon()


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # a closed browser tab is not an error worth a traceback
        if not isinstance(sys.exc_info()[1], OSError):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode())

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/api/ping":
            return self._json({"ok": True, "version": VERSION, "pid": os.getpid(), "shells": len(self.server.d.shells),
                               "running": sum(1 for s in daemon.shells.values() if s.running)})
        if u.path == "/api/sessions":
            return self._json([s.status(with_log=True) for s in daemon.shells.values()])
        if u.path == "/api/events":
            pop = parse_qs(u.query).get("popout", [None])[0]
            return self._events(pop)
        if u.path in SERVED:
            f = STATIC / u.path.lstrip("/")
            if f.is_file():
                return self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        path = urlparse(self.path).path
        n = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._json({"error": "bad json"}, 400)
        if path == "/api/shell":
            try:
                s = daemon.create(int(req.get("cols") or 100), int(req.get("rows") or 24))
            except Exception as e:  # e.g. pywinpty missing on Windows
                return self._json({"error": f"could not start a shell: {e}"}, 409)
            return self._json({"ok": True, "id": s.id})
        if path == "/api/input":
            err = daemon.write(req.get("id"), data=req.get("data"), text=req.get("text"))
            return self._json({"error": err} if err else {"ok": True}, 409 if err else 200)
        if path == "/api/resize":
            daemon.resize(req.get("id"), int(req.get("cols") or 80), int(req.get("rows") or 24))
            return self._json({"ok": True})
        if path == "/api/close":
            daemon.close(req.get("id"))
            return self._json({"ok": True})
        if path == "/api/recall":  # put a popped-out shell back in its tab: its pop-out window closes itself
            hub.send("recall", {"id": req.get("id")}, only_popout=req.get("id"))
            return self._json({"ok": True})
        if path == "/api/register":  # the UI server tells us where it is (for STOP ARM from a pop-out)
            daemon.server_port = int(req.get("port") or 0) or None
            return self._json({"ok": True, "telemetry_port": TELEMETRY_PORT})
        if path == "/api/stop_arm":
            err = daemon.stop_arm()
            return self._json({"error": err} if err else {"ok": True}, 409 if err else 200)
        if path == "/api/quit":  # only when nothing runs (the UI server uses this to update an old daemon)
            if any(s.running for s in daemon.shells.values()):
                return self._json({"error": "shells are running"}, 409)
            self._json({"ok": True})
            threading.Timer(0.2, lambda: os._exit(0)).start()
            return
        self._json({"error": "unknown"}, 404)

    def _events(self, popout: str | None):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = hub.add(popout)
        if popout in daemon.shells:
            hub.send("popped", {"id": popout, "on": True})
        try:
            hello = {"sessions": [s.status(with_log=True) for s in daemon.shells.values()], "version": VERSION}
            self.wfile.write(f"event: hello\ndata: {json.dumps(hello)}\n\n".encode())
            self.wfile.flush()
            while True:
                try:
                    msg = q.get(timeout=15)
                except queue.Empty:
                    msg = b": ping\n\n"
                self.wfile.write(msg)
                self.wfile.flush()
        except OSError:
            pass
        finally:
            hub.remove(q)
            if popout in daemon.shells and hub.popout_viewers(popout) == 0:
                hub.send("popped", {"id": popout, "on": False})


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    if os.name != "nt":
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C in the launcher's terminal is not for us
    server = Server(("127.0.0.1", args.port), Handler)
    server.d = daemon
    print(f"termd {VERSION} on 127.0.0.1:{args.port} (pid {os.getpid()})", flush=True)
    threading.Thread(target=daemon.idle_loop, daemon=True).start()
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
