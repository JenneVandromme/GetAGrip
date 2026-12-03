"""Lightweight LCM-style Pub/Sub + Request/Reply RPC bus (stdlib only, cross-platform).

Why this exists:
  - Decouples heavy/exclusive resources (ZED camera + YOLOE + MediaPipe, Halberd BLE gripper,
    Fairino arm state) from fast-iterating task pipelines (`tasks/table_demo.py`, etc.).
  - Gives LCM's named-channel Pub/Sub (`bus.publish("vision/gestures", ...)` / `bus.subscribe(...)`)
    PLUS latched latest-value cache (`bus.get_latest("vision/objects")`) and synchronous RPC with
    acknowledgments (`bus.call("gripper/cmd", {"op": "set_both", "left": 50, "right": 50})`).
  - Zero external C/Java dependencies; works offline across Linux, macOS, and Windows.

Usage:
    from ipc.bus import connect_bus

    with connect_bus(name="my_node") as bus:
        # Publish on a topic
        bus.publish("vision/gestures", {"pose": "thumbs_up", "xy": None})

        # Read the latest latched message on a topic
        objs = bus.get_latest("vision/objects")

        # Wait for the next matching message on a topic
        ev = bus.wait_for("vision/gestures", predicate=lambda d: d.get("pose") == "thumbs_up")

        # Call an RPC service exposed by another node
        res = bus.call("gripper/cmd", {"op": "open", "wait": True})
"""

from __future__ import annotations

import argparse
import fnmatch
import inspect
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Callable

ENV_BUS = "GETAGRIP_BUS"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7667  # Classic LCM port
DEFAULT_ADDR = f"{DEFAULT_HOST}:{DEFAULT_PORT}"


class BusError(RuntimeError):
    """Base error for IPC bus connectivity or protocol failures."""


class BusRPCError(BusError):
    """Raised when a remote RPC service is unavailable or raises an exception."""


def parse_addr(addr: str | tuple[str, int] | None = None) -> tuple[str, int]:
    """Parse `'host:port'` or `(host, port)` (defaults to `$GETAGRIP_BUS` or `127.0.0.1:7667`)."""
    if isinstance(addr, tuple):
        return str(addr[0]), int(addr[1])
    raw = (addr or os.environ.get(ENV_BUS) or DEFAULT_ADDR).strip()
    host, sep, port_str = raw.rpartition(":")
    if not sep or not port_str.isdigit():
        raise ValueError(f"Expected bus address 'host:port', got {raw!r}")
    return (host or DEFAULT_HOST), int(port_str)


def _send_line(sock: socket.socket, lock: threading.Lock, payload: dict[str, Any]) -> bool:
    """Serialize `payload` as a single JSON line and send it atomically. Returns False if closed."""
    raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    with lock:
        try:
            sock.sendall(raw)
            return True
        except OSError:
            return False


class _ClientConn:
    """Server-side representation of one connected client."""

    def __init__(self, sock: socket.socket, peer: tuple[str, int]) -> None:
        self.sock = sock
        self.peer = peer
        self.name = f"{peer[0]}:{peer[1]}"
        self.lock = threading.Lock()
        self.patterns: set[str] = set()
        self.services: set[str] = set()

    def send(self, msg: dict[str, Any]) -> bool:
        return _send_line(self.sock, self.lock, msg)

    def matches(self, topic: str) -> bool:
        for pat in list(self.patterns):
            if pat == "*" or pat == topic or fnmatch.fnmatchcase(topic, pat):
                return True
        return False


class BusServer:
    """Central localhost message broker routing Pub/Sub topics, latched state, and RPC calls."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
        self.host = host
        self.port = int(port)
        self._srv_sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._clients: set[_ClientConn] = set()
        self._services: dict[str, _ClientConn] = {}
        self._latest: dict[str, dict[str, Any]] = {}
        self._pending_rpc: dict[str, tuple[_ClientConn, str, float]] = {}

    @property
    def address(self) -> tuple[str, int]:
        return (self.host, self.port)

    @property
    def addr_str(self) -> str:
        return f"{self.host}:{self.port}"

    def start(self) -> "BusServer":
        if self._srv_sock is not None:
            return self
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, self.port))
        self.port = int(s.getsockname()[1])
        s.listen(64)
        self._srv_sock = s
        self._stop.clear()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True, name="bus-server")
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._srv_sock is not None:
            try:
                self._srv_sock.close()
            except OSError:
                pass
            self._srv_sock = None
        with self._lock:
            clients = list(self._clients)
            self._clients.clear()
            self._services.clear()
            self._pending_rpc.clear()
        for c in clients:
            try:
                c.sock.close()
            except OSError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)

    def __enter__(self) -> "BusServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    def _accept_loop(self) -> None:
        assert self._srv_sock is not None
        while not self._stop.is_set():
            try:
                conn, peer = self._srv_sock.accept()
            except OSError:
                break
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            client = _ClientConn(conn, peer)
            with self._lock:
                self._clients.add(client)
            threading.Thread(target=self._client_loop, args=(client,), daemon=True, name=f"bus-peer-{peer[1]}").start()

    def _client_loop(self, client: _ClientConn) -> None:
        try:
            f = client.sock.makefile("r", encoding="utf-8", errors="replace")
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._handle_msg(client, msg)
        except OSError:
            pass
        finally:
            self._disconnect_client(client)

    def _disconnect_client(self, client: _ClientConn) -> None:
        failed_rpcs: list[tuple[_ClientConn, str, str]] = []
        with self._lock:
            self._clients.discard(client)
            for svc in list(client.services):
                if self._services.get(svc) is client:
                    del self._services[svc]
            for req_id, (caller, svc_name, _) in list(self._pending_rpc.items()):
                if caller is client:
                    del self._pending_rpc[req_id]
                elif self._services.get(svc_name) is None and svc_name in client.services:
                    del self._pending_rpc[req_id]
                    failed_rpcs.append((caller, req_id, svc_name))
        for caller, req_id, svc_name in failed_rpcs:
            caller.send({
                "op": "reply",
                "id": req_id,
                "ok": False,
                "error": f"Service {svc_name!r} disconnected while handling RPC",
            })
        try:
            client.sock.close()
        except OSError:
            pass

    def _handle_msg(self, client: _ClientConn, msg: dict[str, Any]) -> None:
        op = msg.get("op")
        if op == "hello":
            client.name = str(msg.get("name") or client.name)
            return

        if op == "pub":
            topic = str(msg.get("topic") or "")
            if not topic:
                return
            envelope = {
                "op": "msg",
                "topic": topic,
                "data": msg.get("data"),
                "ts": float(msg.get("ts") or time.time()),
                "src": str(msg.get("src") or client.name),
            }
            with self._lock:
                self._latest[topic] = envelope
                targets = [c for c in self._clients if c.matches(topic)]
            for c in targets:
                c.send(envelope)
            return

        if op == "sub":
            pat = str(msg.get("topic") or "*")
            with self._lock:
                client.patterns.add(pat)
            return

        if op == "unsub":
            pat = str(msg.get("topic") or "*")
            with self._lock:
                client.patterns.discard(pat)
            return

        if op == "get_latest":
            req_id = str(msg.get("id") or "")
            topic = str(msg.get("topic") or "")
            with self._lock:
                env = self._latest.get(topic)
            client.send({"op": "reply", "id": req_id, "ok": True, "result": env})
            return

        if op == "info":
            req_id = str(msg.get("id") or "")
            with self._lock:
                info = {
                    "topics": {
                        k: {"ts": v["ts"], "src": v["src"]}
                        for k, v in sorted(self._latest.items())
                    },
                    "services": {
                        svc: prov.name for svc, prov in sorted(self._services.items())
                    },
                    "clients": sorted({c.name for c in self._clients}),
                }
            client.send({"op": "reply", "id": req_id, "ok": True, "result": info})
            return

        if op == "register":
            svc = str(msg.get("service") or "")
            req_id = str(msg.get("id") or "")
            if not svc:
                return
            with self._lock:
                self._services[svc] = client
                client.services.add(svc)
            if req_id:
                client.send({"op": "reply", "id": req_id, "ok": True, "result": svc})
            return

        if op == "call":
            req_id = str(msg.get("id") or "")
            svc = str(msg.get("service") or "")
            params = msg.get("params")
            ts = time.time()
            with self._lock:
                provider = self._services.get(svc)
                spies = [c for c in self._clients if "*" in c.patterns]
                if provider is not None:
                    self._pending_rpc[req_id] = (client, svc, ts)
            for spy in spies:
                spy.send({
                    "op": "msg",
                    "topic": f"$rpc/call/{svc}",
                    "data": params,
                    "ts": ts,
                    "src": client.name,
                })
            if provider is None:
                client.send({
                    "op": "reply",
                    "id": req_id,
                    "ok": False,
                    "error": f"Service {svc!r} is not registered on the bus.",
                })
                return
            if not provider.send({
                "op": "rpc_req",
                "id": req_id,
                "service": svc,
                "params": params,
                "src": client.name,
            }):
                with self._lock:
                    self._pending_rpc.pop(req_id, None)
                client.send({
                    "op": "reply",
                    "id": req_id,
                    "ok": False,
                    "error": f"Service {svc!r} connection closed.",
                })
            return

        if op == "rpc_rep":
            req_id = str(msg.get("id") or "")
            with self._lock:
                entry = self._pending_rpc.pop(req_id, None)
                spies = [c for c in self._clients if "*" in c.patterns]
            if entry is None:
                return
            caller, svc, _ = entry
            ok = bool(msg.get("ok", True))
            res = msg.get("result")
            err = msg.get("error")
            caller.send({
                "op": "reply",
                "id": req_id,
                "ok": ok,
                "result": res,
                "error": err,
            })
            for spy in spies:
                spy.send({
                    "op": "msg",
                    "topic": f"$rpc/reply/{svc}",
                    "data": {"ok": ok, "result": res, "error": err},
                    "ts": time.time(),
                    "src": client.name,
                })


class Bus:
    """Client connection to the GetAGrip Pub/Sub + RPC bus."""

    def __init__(
        self,
        addr: str | tuple[str, int] | None = None,
        *,
        name: str | None = None,
        auto_start: bool = True,
        connect_timeout: float = 3.0,
    ) -> None:
        self.host, self.port = parse_addr(addr)
        self.name = name or f"{ os.path.basename(sys.argv[0]) or 'python' }[{os.getpid()}]"
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closed = False
        self._subs: dict[str, list[Callable[[str, Any, dict[str, Any]], None]]] = {}
        self._services: dict[str, Callable[[Any], Any]] = {}
        self._pending: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        self._local_latest: dict[str, dict[str, Any]] = {}
        self._wait_cond = threading.Condition()
        self._event_seq = 0
        self._last_msg: dict[str, Any] | None = None
        self._dispatch_q: queue.Queue[tuple[str, Any]] = queue.Queue()

        self._sock = self._connect_socket(auto_start=auto_start, timeout=connect_timeout)
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True, name=f"bus-read-{self.name}")
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True, name=f"bus-work-{self.name}")
        self._reader_thread.start()
        self._worker_thread.start()
        _send_line(self._sock, self._send_lock, {"op": "hello", "name": self.name})

    @property
    def address(self) -> tuple[str, int]:
        return (self.host, self.port)

    def _connect_socket(self, *, auto_start: bool, timeout: float) -> socket.socket:
        try:
            s = socket.create_connection((self.host, self.port), timeout=timeout)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(None)
            return s
        except OSError as first_err:
            if not auto_start or self.host not in ("127.0.0.1", "localhost"):
                raise BusError(f"Cannot connect to bus at {self.host}:{self.port}: {first_err}") from first_err
            _spawn_daemon_server(self.host, self.port)
            deadline = time.monotonic() + timeout
            last_err: Exception = first_err
            while time.monotonic() < deadline:
                try:
                    s = socket.create_connection((self.host, self.port), timeout=0.25)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s.settimeout(None)
                    return s
                except OSError as e:
                    last_err = e
                    time.sleep(0.03)
            raise BusError(f"Failed to auto-start bus server on {self.host}:{self.port}: {last_err}") from last_err

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending.values())
            self._pending.clear()
        for ev, box in pending:
            box["ok"] = False
            box["error"] = "Bus connection closed"
            ev.set()
        with self._wait_cond:
            self._wait_cond.notify_all()
        self._dispatch_q.put(("stop", None))
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self) -> "Bus":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- Pub / Sub -------------------------------------------------------------------------
    def publish(self, topic: str, data: Any) -> None:
        """Publish JSON-serializable `data` on `topic`."""
        ts = time.time()
        env = {"op": "pub", "topic": topic, "data": data, "ts": ts, "src": self.name}
        with self._state_lock:
            self._local_latest[topic] = {"op": "msg", "topic": topic, "data": data, "ts": ts, "src": self.name}
        if not _send_line(self._sock, self._send_lock, env):
            raise BusError(f"Bus connection closed while publishing to {topic!r}")

    def subscribe(
        self,
        topic_pattern: str,
        callback: Callable[[str, Any, dict[str, Any]], None] | Callable[[Any], None] | None = None,
    ) -> None:
        """Subscribe to `topic_pattern` (exact name, glob like `'vision/*'`, or `'*'`).

        `callback`, if provided, may take `(data)` or `(topic, data, envelope)`.
        """
        with self._state_lock:
            cbs = self._subs.setdefault(topic_pattern, [])
            if callback is not None and callback not in cbs:
                cbs.append(callback)
        if not _send_line(self._sock, self._send_lock, {"op": "sub", "topic": topic_pattern}):
            raise BusError(f"Bus connection closed while subscribing to {topic_pattern!r}")

    def get_latest(self, topic: str, default: Any = None, *, max_age: float | None = None) -> Any:
        """Return the latest latched payload published on `topic` (or `default` if none / too old)."""
        env = self.get_latest_envelope(topic)
        if env is None:
            return default
        if max_age is not None and (time.time() - float(env.get("ts", 0.0))) > max_age:
            return default
        return env.get("data", default)

    def get_latest_envelope(self, topic: str, timeout: float = 2.0) -> dict[str, Any] | None:
        """Return the full `{topic, data, ts, src}` envelope for the latest message on `topic`."""
        return self._request({"op": "get_latest", "topic": topic}, timeout=timeout)

    def wait_for(
        self,
        topic: str,
        predicate: Callable[[Any], bool] | None = None,
        *,
        timeout: float | None = None,
        poll_fn: Callable[[], None] | None = None,
    ) -> Any:
        """Subscribe to `topic` and block until a new message arrives matching `predicate(data)`."""
        matched: list[Any] = []
        cond = threading.Condition()

        def _on_msg(_t: str, data: Any, _env: dict[str, Any]) -> None:
            try:
                ok = True if predicate is None else bool(predicate(data))
            except Exception:
                ok = False
            if ok:
                with cond:
                    matched.append(data)
                    cond.notify_all()

        self.subscribe(topic, _on_msg)
        deadline = None if timeout is None else (time.monotonic() + timeout)
        try:
            while True:
                if poll_fn is not None:
                    poll_fn()
                with cond:
                    if matched:
                        return matched.pop(0)
                    if self._closed:
                        raise BusError("Bus closed while waiting for message")
                    wait_s = 0.05 if poll_fn is not None else 0.25
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TimeoutError(f"Timed out waiting for message on {topic!r} ({timeout}s)")
                        wait_s = min(wait_s, rem)
                    cond.wait(timeout=wait_s)
        finally:
            with self._state_lock:
                cbs = self._subs.get(topic, [])
                if _on_msg in cbs:
                    cbs.remove(_on_msg)

    # -- Request / Reply RPC ---------------------------------------------------------------
    def register_service(self, service: str, handler: Callable[[Any], Any], *, timeout: float = 2.0) -> None:
        """Register `handler(params) -> result` as the provider for `service` on the bus."""
        with self._state_lock:
            self._services[service] = handler
        self._request({"op": "register", "service": service}, timeout=timeout)

    def call(self, service: str, params: Any = None, *, timeout: float = 15.0) -> Any:
        """Invoke RPC `service` with `params` and wait for its return value."""
        return self._request({"op": "call", "service": service, "params": params}, timeout=timeout)

    def info(self, timeout: float = 2.0) -> dict[str, Any]:
        """Return `{topics, services, clients}` currently active on the bus."""
        return self._request({"op": "info"}, timeout=timeout) or {"topics": {}, "services": {}, "clients": []}

    def has_service(self, service: str) -> bool:
        """True if `service` is currently registered by a live node on the bus."""
        try:
            return service in self.info().get("services", {})
        except Exception:
            return False

    # -- Internals -------------------------------------------------------------------------
    def _request(self, payload: dict[str, Any], timeout: float) -> Any:
        req_id = uuid.uuid4().hex[:12]
        ev = threading.Event()
        box: dict[str, Any] = {}
        with self._state_lock:
            if self._closed:
                raise BusError("Bus is closed")
            self._pending[req_id] = (ev, box)
        msg = dict(payload, id=req_id)
        if not _send_line(self._sock, self._send_lock, msg):
            with self._state_lock:
                self._pending.pop(req_id, None)
            raise BusError("Failed to send request to bus")
        if not ev.wait(timeout=timeout):
            with self._state_lock:
                self._pending.pop(req_id, None)
            raise TimeoutError(f"Bus request {payload.get('op')}:{payload.get('service') or payload.get('topic')} timed out after {timeout}s")
        if not box.get("ok", False):
            raise BusRPCError(str(box.get("error") or "Unknown bus RPC error"))
        return box.get("result")

    def _reader_loop(self) -> None:
        try:
            f = self._sock.makefile("r", encoding="utf-8", errors="replace")
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                op = msg.get("op")
                if op == "reply":
                    req_id = str(msg.get("id") or "")
                    with self._state_lock:
                        entry = self._pending.pop(req_id, None)
                    if entry is not None:
                        ev, box = entry
                        box.update(msg)
                        ev.set()
                elif op in ("msg", "rpc_req"):
                    self._dispatch_q.put((op, msg))
        except OSError:
            pass
        finally:
            self.close()

    def _worker_loop(self) -> None:
        while True:
            kind, msg = self._dispatch_q.get()
            if kind == "stop":
                break
            if kind == "msg":
                self._deliver_msg(msg)
            elif kind == "rpc_req":
                # Run RPC handler in its own thread so slow RPCs (e.g. BLE move or 3-frame scan)
                # never block incoming messages or other RPC calls.
                threading.Thread(target=self._execute_rpc, args=(msg,), daemon=True).start()

    def _deliver_msg(self, msg: dict[str, Any]) -> None:
        topic = str(msg.get("topic") or "")
        data = msg.get("data")
        with self._state_lock:
            self._local_latest[topic] = msg
            matching_cbs: list[Callable] = []
            for pat, cbs in self._subs.items():
                if pat == "*" or pat == topic or fnmatch.fnmatchcase(topic, pat):
                    for cb in cbs:
                        if cb not in matching_cbs:
                            matching_cbs.append(cb)
        for cb in matching_cbs:
            try:
                if _takes_three_args(cb):
                    cb(topic, data, msg)
                else:
                    cb(data)
            except Exception as exc:
                print(f"[bus] subscriber error on {topic!r}: {exc}", file=sys.stderr)

    def _execute_rpc(self, msg: dict[str, Any]) -> None:
        req_id = str(msg.get("id") or "")
        svc = str(msg.get("service") or "")
        params = msg.get("params")
        with self._state_lock:
            handler = self._services.get(svc)
        if handler is None:
            _send_line(self._sock, self._send_lock, {
                "op": "rpc_rep",
                "id": req_id,
                "ok": False,
                "error": f"No local handler for {svc!r}",
            })
            return
        try:
            res = handler(params)
            _send_line(self._sock, self._send_lock, {
                "op": "rpc_rep",
                "id": req_id,
                "ok": True,
                "result": res,
            })
        except Exception as exc:
            _send_line(self._sock, self._send_lock, {
                "op": "rpc_rep",
                "id": req_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            })


def _takes_three_args(cb: Callable) -> bool:
    """True when `cb` accepts `(topic, data, envelope)` rather than single-arg `(data)`."""
    try:
        sig = inspect.signature(cb)
    except (TypeError, ValueError):
        return False
    pos = 0
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            pos += 1
    return pos >= 3


def connect_bus(
    addr: str | tuple[str, int] | None = None,
    *,
    name: str | None = None,
    auto_start: bool = True,
    connect_timeout: float = 3.0,
) -> Bus:
    """Connect to the GetAGrip bus (auto-starting the background broker if needed)."""
    return Bus(addr, name=name, auto_start=auto_start, connect_timeout=connect_timeout)


def _spawn_daemon_server(host: str, port: int) -> None:
    """Spawn a detached background `python -m ipc.bus --serve` broker process."""
    cmd = [sys.executable, "-m", "ipc.bus", "--serve", "--host", host, "--port", str(port)]
    kw: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    else:
        kw["start_new_session"] = True
    subprocess.Popen(cmd, **kw)


def main() -> None:
    p = argparse.ArgumentParser(description="GetAGrip IPC message bus server & inspector.")
    p.add_argument("--serve", action="store_true", help="run the central message broker")
    p.add_argument("--host", default=DEFAULT_HOST, help=f"bind/connect host (default {DEFAULT_HOST})")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"bind/connect port (default {DEFAULT_PORT})")
    args = p.parse_args()

    if args.serve:
        try:
            with BusServer(args.host, args.port) as srv:
                print(f"[bus] broker listening on {srv.addr_str} (Ctrl+C to stop)", flush=True)
                while True:
                    time.sleep(1.0)
        except OSError as exc:
            # Another process may have won the race to bind the port; exit quietly.
            print(f"[bus] {args.host}:{args.port} already bound ({exc})", file=sys.stderr)
        except KeyboardInterrupt:
            pass
        return

    with connect_bus((args.host, args.port), name="bus-cli") as bus:
        info = bus.info()
        print(f"Bus @ {args.host}:{args.port}")
        print(f"  Clients : {', '.join(info['clients']) or '(none)'}")
        print(f"  Services: {', '.join(f'{k} ({v})' for k, v in info['services'].items()) or '(none)'}")
        print(f"  Topics  : {', '.join(info['topics'].keys()) or '(none)'}")


if __name__ == "__main__":
    main()
