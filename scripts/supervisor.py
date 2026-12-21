#!/usr/bin/env python3
"""Loopback model frontends share one lazy, exclusive backend pool."""

import fcntl
import http.client
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from backends import omlx, splash

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
PID_FILE = LOGS / "supervisor.pid"
LOG_FILE = LOGS / "supervisor.log"
MODEL_ID = splash.MODEL_ID
GLIMMER_ID = omlx.MODEL_ID
GLIMMER_PORT = int(os.environ.get("GLIMMER_PORT", "8000"))
OMLX_PORT = int(os.environ.get("OMLX_PORT", "8001"))
FRONT_PORT = int(os.environ.get("SUPERVISOR_PORT", "8766"))
CHAT_PORT = int(os.environ.get("CHAT_PORT", "8765"))
DASHBOARD_PORT = int(os.environ.get("DASHBOARD_PORT", "9137"))
BACK_PORT = int(os.environ.get("SPLASH_PORT", "8767"))
MONITOR_PATHS = {"/status", "/metrics", "/v1/models", "/health"}
INFERENCE_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/embeddings",
}
HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "server",
    "date",
}
MAX_REQUEST_BYTES = 128 * 1024 * 1024


def _registered_tool_names(body):
    """Function names offered in a chat-completions request, or None."""
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    tools = payload.get("tools") if isinstance(payload, dict) else None
    if not isinstance(tools, list):
        return None
    names = {
        tool["function"]["name"]
        for tool in tools
        if isinstance(tool, dict)
        and isinstance(tool.get("function"), dict)
        and isinstance(tool["function"].get("name"), str)
    }
    return names or None


def normalize_tool_name(name, registered):
    """Repair Glimmer ATEM calls that repeat the name as a namespace prefix.

    The model occasionally emits ``<atem:invoke name="bash.bash">`` even
    though only ``bash`` is registered. Exact matches always win; otherwise
    the segment after the last dot is accepted when it is a registered tool.
    """
    if not isinstance(name, str) or name in registered:
        return name
    _, separator, tail = name.rpartition(".")
    if separator and tail in registered:
        log(f"normalized Glimmer tool name {name!r} -> {tail!r}")
        return tail
    return name


def rewrite_tool_names(obj, registered):
    """Normalize tool-call names in one completion payload; report changes."""
    changed = False
    choices = obj.get("choices") if isinstance(obj, dict) else None
    for choice in choices or []:
        if not isinstance(choice, dict):
            continue
        for key in ("delta", "message"):
            part = choice.get(key)
            calls = part.get("tool_calls") if isinstance(part, dict) else None
            for call in calls or []:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict):
                    continue
                name = function.get("name")
                fixed = normalize_tool_name(name, registered)
                if fixed != name:
                    function["name"] = fixed
                    changed = True
    return changed


class ToolNameFilter:
    """Rewrites namespaced Glimmer tool names inside a proxied response.

    SSE mode line-buffers the stream so events split across chunks survive;
    JSON mode buffers the whole body. Anything unparseable passes through
    untouched, so the filter can never corrupt a response it does not know.
    """

    SSE = "sse"
    JSON = "json"

    def __init__(self, registered, mode):
        self.registered = registered
        self.mode = mode
        self.buffer = b""

    def feed(self, chunk):
        self.buffer += chunk
        if self.mode == self.JSON:
            return b""
        out = bytearray()
        while True:
            index = self.buffer.find(b"\n")
            if index < 0:
                break
            line = self.buffer[:index]
            self.buffer = self.buffer[index + 1 :]
            out += self._rewrite_line(line) + b"\n"
        return bytes(out)

    def finish(self):
        rest, self.buffer = self.buffer, b""
        if self.mode == self.JSON:
            if not rest.strip():
                return b""
            try:
                payload = json.loads(rest)
            except ValueError:
                return rest
            return (
                json.dumps(payload, ensure_ascii=False).encode()
                if rewrite_tool_names(payload, self.registered)
                else rest
            )
        return self._rewrite_line(rest) if rest.strip() else b""

    def _rewrite_line(self, line):
        stripped = line.rstrip(b"\r")
        if not stripped.startswith(b"data:"):
            return line
        data = stripped[len(b"data:") :].lstrip(b" ")
        if not data or data == b"[DONE]":
            return line
        try:
            payload = json.loads(data)
        except ValueError:
            return line
        if not rewrite_tool_names(payload, self.registered):
            return line
        return b"data: " + json.dumps(payload, ensure_ascii=False).encode()


def tool_name_filter(response, body):
    """Build the filter for a Glimmer inference response, or None."""
    registered = _registered_tool_names(body)
    if not registered:
        return None
    if any(key.lower() == "content-encoding" for key, _ in response.getheaders()):
        return None
    content_type = (response.getheader("Content-Type") or "").lower()
    if "text/event-stream" in content_type:
        return ToolNameFilter(registered, ToolNameFilter.SSE)
    if "application/json" in content_type:
        return ToolNameFilter(registered, ToolNameFilter.JSON)
    return None


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def model_list(model=MODEL_ID, owner="splash"):
    return json.dumps(
        {
            "object": "list",
            "data": [{"id": model, "object": "model", "owned_by": owner}],
        }
    ).encode()


class Backend:
    """Own the child process; count each request once, including cold starts."""

    def __init__(self, logs=LOGS, port=BACK_PORT, idle_seconds=None, name="qwen"):
        self.name = name
        self.engine = "omlx" if name == "glimmer" else "splash"
        self.model = GLIMMER_ID if name == "glimmer" else MODEL_ID
        self.pidfile = logs / (self.engine + ".pid")
        self.api_key = secrets.token_urlsafe(32) if name == "glimmer" else None
        self.logs = logs
        self.port = port
        self.idle_seconds = (
            float(os.environ.get(self.engine.upper() + "_IDLE_MINUTES", "10")) * 60
            if idle_seconds is None
            else idle_seconds
        )
        self.start_timeout = float(
            os.environ.get(self.engine.upper() + "_START_TIMEOUT_S", "900")
        )
        self.state = threading.Lock()
        self.lifecycle = threading.Lock()
        self.shutdown = threading.Event()
        self.process = None
        self.ready = False
        self.loading = False
        self.active = 0
        self.last_done = time.monotonic()
        self.models = model_list(self.model, self.engine)

    def snapshot(self):
        with self.state:
            alive = self.process is not None and self.process.poll() is None
            status = (
                "loading"
                if self.loading
                else ("ready" if alive and self.ready else "sleeping")
            )
            return {
                "state": status,
                "active": self.active,
                "backend_pid": self.process.pid if alive else None,
                "idle_minutes": self.idle_seconds / 60,
            }

    def command(self):
        if self.name == "glimmer":
            return omlx.command(ROOT, self.port)
        return splash.command(ROOT, self.port, DASHBOARD_PORT)

    def ensure_vacant(self):
        # Never adopt or compete with an unmanaged server, even after a crash.
        with socket.socket() as probe:
            probe.settimeout(1)
            if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                raise RuntimeError(f"{self.engine} port {self.port} already occupied")

    def begin(self):
        with self.state:
            self.active += 1
        # The caller always finishes this reservation, even when loading fails.
        with self.lifecycle:
            if self.shutdown.is_set():
                raise RuntimeError("Supervisor is stopping")
            if self.process is not None and self.process.poll() is None and self.ready:
                return
            self._stop()
            self.ensure_vacant()
            self.logs.mkdir(parents=True, exist_ok=True)
            with self.state:
                self.loading = True
            try:
                with (self.logs / (self.engine + ".log")).open("ab") as output:
                    self.process = subprocess.Popen(
                        self.command(),
                        env={
                            **os.environ,
                            "HF_HUB_OFFLINE": "1",
                            "OMLX_HF_CACHE_ENABLED": "0",
                            "OMLX_API_KEY": self.api_key,
                            "PYTHONUNBUFFERED": "1",
                        }
                        if self.engine == "omlx"
                        else None,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                    )
                self.pidfile.write_text(str(self.process.pid) + "\n")
                log(f"starting {self.engine} on internal port {self.port}")
                deadline = time.monotonic() + self.start_timeout
                while not self.shutdown.is_set() and time.monotonic() < deadline:
                    if self.process.poll() is not None:
                        raise RuntimeError(
                            f"{self.engine} exited; see logs/{self.engine}.log"
                        )
                    connection = http.client.HTTPConnection(
                        "127.0.0.1", self.port, timeout=1
                    )
                    try:
                        headers = (
                            {"Authorization": f"Bearer {self.api_key}"}
                            if self.api_key
                            else {}
                        )
                        connection.request("GET", "/v1/models", headers=headers)
                        response = connection.getresponse()
                        body = response.read()
                        if response.status == 200 and json.loads(body).get("data"):
                            with self.state:
                                if self.name == "qwen":
                                    self.models = body
                                self.ready = True
                            log(f"{self.engine} ready")
                            return
                    except (OSError, ValueError, http.client.HTTPException):
                        pass
                    finally:
                        connection.close()
                    self.shutdown.wait(0.25)
                raise RuntimeError(
                    f"{self.engine} startup timed out or supervisor stopped"
                )
            except Exception:
                self._stop()
                raise
            finally:
                with self.state:
                    self.loading = False

    def finish(self):
        with self.state:
            self.active -= 1
            self.last_done = time.monotonic()

    def _stop(self):
        """Called under the lifecycle lock; wait for actual memory release."""
        with self.state:
            self.ready = False
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            self.process = None
            self.pidfile.unlink(missing_ok=True)

    def stop_if_idle(self):
        # Lock ordering matches begin(): lifecycle then state. A reservation
        # made before loading also prevents the watchdog from stopping it.
        with self.lifecycle:
            with self.state:
                idle = time.monotonic() - self.last_done
                should_stop = (
                    self.process is not None
                    and self.active == 0
                    and idle >= self.idle_seconds
                )
            if not should_stop:
                return False
            self._stop()
            log(f"idle {idle:.1f} s: {self.engine} stopped; listeners remain ready")
            return True

    def stop(self):
        self.shutdown.set()
        with self.lifecycle:
            self._stop()

    def watchdog(self):
        while not self.shutdown.wait(1):
            try:
                self.stop_if_idle()
            except (OSError, subprocess.SubprocessError) as error:
                log(f"watchdog error: {error}")


class Busy(RuntimeError):
    pass


class ModelPool:
    """A reservation covers cold start through the last byte of a response."""

    def __init__(self, engines):
        self.engines = engines
        self.lock = threading.Lock()
        self.owner = None
        self.count = 0

    def snapshot(self):
        return {k: b.snapshot() for k, b in self.engines.items()}

    def _evict(self, keep=None):
        # Caller holds the admission lock and there are no reservations.
        for key, backend in self.engines.items():
            if key != keep:
                with backend.lifecycle:
                    backend._stop()
                    backend.ensure_vacant()

    def unload(self):
        with self.lock:
            if self.count:
                return False
            self._evict()
            return True

    @contextmanager
    def request(self, name):
        backend = self.engines[name]
        with self.lock:
            if self.count:
                if name != self.owner or name == "glimmer":
                    raise Busy("Local model busy; retry after the current stream")
            else:
                self._evict(keep=name)
                self.owner = name
            self.count += 1
        try:
            backend.begin()
            yield backend
        finally:
            backend.finish()
            with self.lock:
                self.count -= 1


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(30)
        self.response_started = False

    def log_message(self, fmt, *args):
        log(f"{self.path} {fmt % args}")

    def send_response(self, *args, **kwargs):
        self.response_started = True
        super().send_response(*args, **kwargs)

    def __getattr__(self, name):
        if name.startswith("do_"):
            return self.dispatch
        raise AttributeError(name)

    def cors(self):
        origin = self.headers.get("Origin")
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers", "Content-Type, Authorization, X-Api-Key"
            )

    def reply(self, status, body=b"", content_type="application/json"):
        self.close_connection = True
        self.send_response(status)
        self.cors()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def dispatch(self):
        try:
            return self.route()
        except Busy as error:
            self.reply(503, json.dumps({"error": {"message": str(error)}}).encode())
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except (
            OSError,
            ValueError,
            RuntimeError,
            http.client.HTTPException,
            subprocess.SubprocessError,
        ) as error:
            log(f"request failed: {error}")
            self.close_connection = True
            if not self.response_started:
                self.reply(502, json.dumps({"error": {"message": str(error)}}).encode())

    def route(self):
        path = urlsplit(self.path).path
        self.backend = self.server.backend
        origin = self.headers.get("Origin")
        if origin and origin not in self.server.allowed_origins:
            # Don't reflect an untrusted origin in a CORS response.
            del self.headers["Origin"]
            return self.reply(403, b'{"error":"Origin not allowed"}')
        if self.command == "OPTIONS":
            return self.reply(204)
        if self.headers.get("Transfer-Encoding"):
            return self.reply(
                400, b'{"error":"Use Content-Length, not Transfer-Encoding"}'
            )
        lengths = self.headers.get_all("Content-Length", [])
        try:
            if len(lengths) > 1:
                raise ValueError()
            length = int(lengths[0]) if lengths else 0
            if length < 0:
                raise ValueError()
        except ValueError:
            return self.reply(400, b'{"error":"Invalid Content-Length"}')
        if length > MAX_REQUEST_BYTES:
            return self.reply(413, b'{"error":"Request too large"}')
        if self.command in {"GET", "HEAD"}:
            if path == "/health":
                health = dict(
                    self.backend.snapshot(),
                    backends=self.server.pool.snapshot(),
                    supervisor_pid=os.getpid(),
                    root=str(ROOT),
                )
                return self.reply(200, json.dumps(health).encode())
            if path == "/favicon.ico":
                return self.reply(204)
            pages = {
                "dashboard": {"/", "/index.html", "/dashboard.html"},
                "chat": {"/", "/index.html", "/chat.html"},
            }
            if path in pages.get(self.server.role, set()):
                filename = (
                    "dashboard.html" if self.server.role == "dashboard" else "chat.html"
                )
                return self.reply(
                    200, (ROOT / filename).read_bytes(), "text/html; charset=utf-8"
                )
            if path not in MONITOR_PATHS:
                return self.reply(404, b'{"error":"Not found"}')
            if path == "/v1/models" and self.server.role == "glimmer":
                return self.reply(200, self.backend.models)
            if self.backend.snapshot()["state"] == "ready":
                return self.proxy(None, monitor=True)
            if path == "/v1/models":
                return self.reply(200, getattr(self.backend, "models", model_list()))
            return self.reply(503, b'{"state":"sleeping","ready":false}')
        if path in MONITOR_PATHS or self.server.role == "dashboard":
            return self.reply(405, b'{"error":"Read-only endpoint"}')
        if self.command != "POST" or path not in INFERENCE_PATHS:
            return self.reply(404, b'{"error":"API not found"}')
        if not self.server.slots.acquire(blocking=False):
            return self.reply(503, b'{"error":"Supervisor busy; retry later"}')
        try:
            body = self.rfile.read(length)
            if len(body) != length:
                return self.reply(400, b'{"error":"Incomplete request body"}')
            name = "glimmer" if self.server.role == "glimmer" else "qwen"
            if self.server.role in ("glimmer", "chat"):
                try:
                    payload = json.loads(body)
                except ValueError:
                    payload = None
                if not isinstance(payload, dict):
                    return self.reply(400, b'{"error":"Expected a JSON object"}')
                model = payload.get("model")
                if self.server.role == "chat" and model == GLIMMER_ID:
                    name = "glimmer"
                if name == "glimmer" and model != GLIMMER_ID:
                    return self.reply(
                        400, b'{"error":"Expected the Glimmer target model"}'
                    )
            with self.server.pool.request(name) as backend:
                self.backend = backend
                self.proxy(body)
        finally:
            self.server.slots.release()

    def proxy(self, body, monitor=False):
        timeout = (
            5 if monitor else float(os.environ.get("SPLASH_RESPONSE_TIMEOUT_S", "900"))
        )
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.backend.port, timeout=timeout
        )
        try:
            connection_headers = {
                h.strip().lower() for h in self.headers.get("Connection", "").split(",")
            }
            headers = {
                key: value
                for key, value in self.headers.items()
                if key.lower() not in HOP_HEADERS | connection_headers | {"origin"}
            }
            if self.backend.api_key:
                headers = {
                    key: value
                    for key, value in headers.items()
                    if key.lower() not in {"authorization", "x-api-key"}
                }
                headers["Authorization"] = f"Bearer {self.backend.api_key}"
            connection.request(self.command, self.path, body, headers)
            response = connection.getresponse()
            self.send_response(response.status)
            excluded = HOP_HEADERS | {
                "access-control-allow-origin",
                "access-control-allow-headers",
                "access-control-allow-methods",
            }
            for key, value in response.getheaders():
                if key.lower() not in excluded:
                    self.send_header(key, value)
            self.cors()
            self.send_header("Connection", "close")
            has_body = self.command != "HEAD" and response.status not in {204, 304}
            if has_body:
                self.send_header("Transfer-Encoding", "chunked")
            elif response.getheader("Content-Length"):
                self.send_header("Content-Length", response.getheader("Content-Length"))
            self.end_headers()
            if has_body:
                tool_filter = None
                if getattr(self.backend, "name", None) == "glimmer":
                    tool_filter = tool_name_filter(response, body)
                while True:
                    chunk = response.read1(65536)
                    if not chunk:
                        break
                    if tool_filter:
                        chunk = tool_filter.feed(chunk)
                        if not chunk:
                            continue
                    self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                    self.wfile.flush()
                if tool_filter:
                    tail = tool_filter.finish()
                    if tail:
                        self.wfile.write(b"%x\r\n" % len(tail) + tail + b"\r\n")
                        self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        finally:
            connection.close()
            self.close_connection = True


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    # Match admission capacity instead of the stdlib's five-connection backlog.
    request_queue_size = 64


def bind_listeners(backend, ports):
    """Bind all ports before serving. Failure closes only sockets we created."""
    pool = backend if isinstance(backend, ModelPool) else ModelPool({"qwen": backend})
    servers = []
    slots = threading.BoundedSemaphore(64)
    try:
        for role, port in ports:
            try:
                server = LocalServer(("127.0.0.1", port), Handler)
            except OSError as error:
                raise RuntimeError(
                    f"Cannot bind {role} port {port}: {error}"
                ) from error
            servers.append(server)
            server.role = role
            server.pool = pool
            server.backend = pool.engines["glimmer" if role == "glimmer" else "qwen"]
            server.slots = slots
        origins = {
            f"http://127.0.0.1:{port}"
            for port in (FRONT_PORT, CHAT_PORT, DASHBOARD_PORT)
        }
        origins.update(f"http://127.0.0.1:{server.server_port}" for server in servers)
        for server in servers:
            server.allowed_origins = origins
        return servers
    except Exception:
        for server in servers:
            server.server_close()
        raise


def read_pid():
    try:
        pid = int(PID_FILE.read_text().strip())
        return pid if pid > 1 else None
    except (OSError, ValueError):
        return None


def control_lock():
    LOGS.mkdir(parents=True, exist_ok=True)
    return (LOGS / "supervisor.lock").open("a")


def service_running():
    with control_lock() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


def health():
    connection = http.client.HTTPConnection("127.0.0.1", FRONT_PORT, timeout=1)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        data = json.loads(response.read())
        if response.status == 200 and data.get("root") == str(ROOT):
            return data
    except (OSError, ValueError, http.client.HTTPException):
        pass
    finally:
        connection.close()
    return None


def run():
    pool = ModelPool(
        {
            "qwen": Backend(),
            "glimmer": Backend(port=OMLX_PORT, name="glimmer"),
        }
    )
    ports = [
        ("api", FRONT_PORT),
        ("glimmer", GLIMMER_PORT),
        ("chat", CHAT_PORT),
        ("dashboard", DASHBOARD_PORT),
    ]
    if len({port for _, port in ports} | {BACK_PORT, OMLX_PORT}) != 6:
        raise RuntimeError("All public and internal ports must differ")
    with control_lock() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        servers = bind_listeners(pool, ports)
        stopping = threading.Event()
        unloading = threading.Event()
        signal.signal(signal.SIGUSR1, lambda *_: unloading.set())
        signal.signal(signal.SIGTERM, lambda *_: stopping.set())
        signal.signal(signal.SIGINT, lambda *_: stopping.set())
        threads = []
        try:
            PID_FILE.write_text(str(os.getpid()) + "\n")
            for server in servers:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                threads.append(thread)
            for backend in pool.engines.values():
                threading.Thread(target=backend.watchdog, daemon=True).start()
            log(
                f"ready: API :{FRONT_PORT}/v1, chat :{CHAT_PORT}/, "
                f"dashboard :{DASHBOARD_PORT}/dashboard.html; Glimmer :{GLIMMER_PORT}/v1"
            )
            while not stopping.wait(0.25):
                if unloading.is_set():
                    unloading.clear()
                    try:
                        log("unloaded" if pool.unload() else "unload skipped: busy")
                    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
                        log(f"unload failed: {error}")
        finally:
            for backend in pool.engines.values():
                backend.shutdown.set()
            for backend in pool.engines.values():
                backend.stop()
            for server, thread in zip(servers, threads):
                server.shutdown()
                thread.join()
            for server in servers:
                server.server_close()
            PID_FILE.unlink(missing_ok=True)


def start():
    if service_running():
        if health():
            print(f"already running, pid {read_pid()}")
            return
        raise RuntimeError(
            "Supervisor is running but not ready; inspect logs before restarting"
        )
    LOGS.mkdir(parents=True, exist_ok=True)
    service = f"gui/{os.getuid()}/com.personal.local-llm"
    child = None
    if (
        sys.platform == "darwin"
        and subprocess.run(
            ["launchctl", "print", service], check=False, capture_output=True
        ).returncode
        == 0
    ):
        subprocess.run(["launchctl", "kickstart", service], check=True)
    else:
        with LOG_FILE.open("ab") as output:
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "run"],
                stdout=output,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if child and child.poll() is not None:
            raise RuntimeError("Supervisor startup failed; see logs/supervisor.log")
        data = health()
        if data and (child is None or data.get("supervisor_pid") == child.pid):
            print(
                f"ready: API http://127.0.0.1:{FRONT_PORT}/v1 (pid {data['supervisor_pid']})"
            )
            return
        time.sleep(0.1)
    if child:
        child.terminate()
        child.wait(timeout=20)
    raise RuntimeError("Supervisor startup timed out; see logs/supervisor.log")


def stop():
    pid = read_pid()
    if not service_running():
        PID_FILE.unlink(missing_ok=True)
        print("not running")
        return
    if pid is None:
        raise RuntimeError("Supervisor lock is held without a valid PID; inspect logs")
    data = health()
    if not data or data["supervisor_pid"] != pid:
        raise RuntimeError("Cannot verify supervisor identity; refusing to stop")
    if data["active"] or any(b["active"] for b in data.get("backends", {}).values()):
        raise RuntimeError("Model is busy; retry after generation finishes")
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 25
    while service_running() and time.monotonic() < deadline:
        time.sleep(0.1)
    if service_running():
        raise RuntimeError(
            "Supervisor did not stop; inspect logs (no forced kill performed)"
        )
    print("stopped supervisor and model backends")


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "help"
    if command == "run":
        run()
    elif command == "start":
        start()
    elif command == "stop":
        stop()
    elif command == "restart":
        stop()
        start()
    elif command == "unload":
        data = health()
        if not data or "backends" not in data:
            raise RuntimeError("Unified supervisor is not running")
        if any(b["active"] for b in data["backends"].values()):
            raise RuntimeError("Cannot unload an active model")
        os.kill(data["supervisor_pid"], signal.SIGUSR1)
        print("requested idle model unload")
    elif command == "switch":
        name = sys.argv[2] if len(sys.argv) > 2 else ""
        if name not in ("qwen", "glimmer"):
            raise RuntimeError("choose qwen or glimmer")
        port, model = (
            (GLIMMER_PORT, GLIMMER_ID) if name == "glimmer" else (FRONT_PORT, MODEL_ID)
        )
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
        try:
            # A real one-token inference also warms oMLX's lazy engine.
            body = json.dumps(
                {
                    "model": model,
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "Hi"}],
                }
            )
            connection.request(
                "POST",
                "/v1/chat/completions",
                body,
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError(f"Switch failed: {response.status} {data[:300]}")
            print(f"{name} ready")
        finally:
            connection.close()
    elif command == "status":
        data = health() if service_running() else None
        print("supervisor:", "up" if data else "down or not ready")
        if data:
            for name, item in data.get("backends", {"qwen": data}).items():
                print(
                    f"{name}: {item['state']}; active requests: {item['active']}; "
                    f"idle stop: {item['idle_minutes']:g} minutes"
                )
        print(
            f"API: http://127.0.0.1:{FRONT_PORT}/v1\n"
            f"Glimmer: http://127.0.0.1:{GLIMMER_PORT}/v1\n"
            f"Chat: http://127.0.0.1:{CHAT_PORT}/\n"
            f"Dashboard: http://127.0.0.1:{DASHBOARD_PORT}/dashboard.html"
        )
    elif command == "logs":
        count = int(sys.argv[2]) if len(sys.argv) > 2 else 60
        if count < 1:
            raise ValueError("Log line count must be positive")
        subprocess.run(["tail", "-n", str(count), str(LOG_FILE)], check=True)
    else:
        print(
            "usage: scripts/model.sh start|stop|restart|status|switch qwen|glimmer|unload|logs [N]"
        )
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
