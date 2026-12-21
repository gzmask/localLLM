import importlib.util
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "supervisor", Path(__file__).resolve().parents[1] / "scripts/supervisor.py"
)
supervisor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(supervisor)


class FakeBackend:
    def __init__(self):
        self.ready = False
        self.active = 0
        self.starts = 0
        self.last_done = 1.0
        self.lock = threading.Lock()

    def snapshot(self):
        return {"state": "ready" if self.ready else "sleeping", "active": self.active}

    def begin(self):
        with self.lock:
            self.active += 1
            if not self.ready:
                self.starts += 1
                self.ready = True

    def finish(self):
        with self.lock:
            self.active -= 1
            self.last_done = time.monotonic()


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.backend = FakeBackend()
        self.servers = supervisor.bind_listeners(
            self.backend, [("api", 0), ("chat", 0), ("dashboard", 0)]
        )
        self.threads = []
        for server in self.servers:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.threads.append(thread)

    def tearDown(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join()

    def request(self, role, method, path, body=None, headers=None):
        server = next(s for s in self.servers if s.role == role)
        connection = HTTPConnection(*server.server_address, timeout=3)
        connection.request(method, path, body, headers or {})
        response = connection.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        connection.close()
        return result

    def test_pages_and_discovery_never_wake_or_extend_idle(self):
        for role, path, needle in [
            ("api", "/v1/models", b'"data"'),
            ("chat", "/", b"Qwen local chat"),
            ("dashboard", "/dashboard.html", b"Splash Metrics Dashboard"),
        ]:
            status, _, body = self.request(role, "GET", path)
            self.assertEqual(200, status)
            self.assertIn(needle, body)
        for path in ("/status", "/metrics"):
            self.assertEqual(503, self.request("api", "GET", path)[0])
        self.assertEqual(0, self.backend.starts)
        self.assertEqual(1.0, self.backend.last_done)

    def test_head_has_real_length_without_a_body(self):
        status, headers, body = self.request("dashboard", "HEAD", "/dashboard.html")
        self.assertEqual(200, status)
        self.assertGreater(int(headers["Content-Length"]), 100)
        self.assertEqual(b"", body)

    def test_only_real_api_posts_wake(self):
        for role, path in [
            ("api", "/unknown"),
            ("api", "/v1/unknown"),
            ("api", "/v1/memory/release"),
            ("dashboard", "/"),
            ("api", "/status"),
            ("chat", "/../.git/config"),
        ]:
            self.assertIn(self.request(role, "POST", path, b"{}")[0], (404, 405))
        self.assertEqual(0, self.backend.starts)

    def test_busy_and_invalid_bodies_do_not_wake(self):
        slots = self.servers[0].slots
        for _ in range(64):
            slots.acquire()
        try:
            self.assertEqual(
                503, self.request("api", "POST", "/v1/chat/completions", b"{}")[0]
            )
        finally:
            for _ in range(64):
                slots.release()
        for value in ("invalid", "-1"):
            self.assertEqual(
                400,
                self.request(
                    "api",
                    "POST",
                    "/v1/chat/completions",
                    b"",
                    {"Content-Length": value},
                )[0],
            )
        self.assertEqual(
            413,
            self.request(
                "api",
                "POST",
                "/v1/chat/completions",
                b"",
                {"Content-Length": str(supervisor.MAX_REQUEST_BYTES + 1)},
            )[0],
        )
        self.assertEqual(0, self.backend.starts)

    def test_traversal_never_reads_repository_files(self):
        for path in ("/../.git/config", "/%2e%2e/.git/config", "/README.md"):
            status, _, body = self.request("dashboard", "GET", path)
            self.assertEqual(404, status)
            self.assertNotIn(b"[remote", body)

    def test_preflight_is_local_and_rejects_untrusted_origins(self):
        origin = "http://127.0.0.1:8765"
        status, headers, _ = self.request(
            "api", "OPTIONS", "/v1/chat/completions", headers={"Origin": origin}
        )
        self.assertEqual(204, status)
        self.assertEqual(origin, headers["Access-Control-Allow-Origin"])
        self.assertEqual(
            403,
            self.request(
                "api",
                "POST",
                "/v1/chat/completions",
                b"{}",
                {"Origin": "https://evil.example"},
            )[0],
        )
        self.assertEqual(0, self.backend.starts)

    def test_accept_backlog_matches_request_admission_limit(self):
        # The stdlib default backlog is only five; admission allows 64.
        self.assertGreaterEqual(self.servers[0].request_queue_size, 64)

    def test_each_concurrent_request_keeps_its_own_body_and_connection(self):
        def echo(handler, body):
            time.sleep(0.02)
            handler.reply(200, body)

        with (
            patch.object(supervisor.Handler, "proxy", echo),
            ThreadPoolExecutor(max_workers=8) as pool,
        ):
            responses = list(
                pool.map(
                    lambda i: self.request(
                        "api",
                        "POST",
                        "/v1/chat/completions",
                        json.dumps({"request": i}).encode(),
                    ),
                    range(16),
                )
            )
        self.assertEqual(
            list(range(16)), [json.loads(r[2])["request"] for r in responses]
        )
        self.assertTrue(all(r[0] == 200 for r in responses))
        self.assertEqual(1, self.backend.starts)
        self.assertEqual(0, self.backend.active)

    def test_start_failure_returns_error_and_releases_activity(self):
        def fail():
            self.backend.active += 1
            raise RuntimeError("test loading failure")

        with patch.object(self.backend, "begin", fail):
            status, _, body = self.request("api", "POST", "/v1/chat/completions", b"{}")
        self.assertEqual(502, status)
        self.assertIn(b"test loading failure", body)
        self.assertEqual(0, self.backend.active)

    def test_later_bind_collision_closes_only_newly_owned_sockets(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            created = []
            original = supervisor.LocalServer

            def track(*args, **kwargs):
                server = original(*args, **kwargs)
                created.append(server)
                return server

            with (
                patch.object(supervisor, "LocalServer", track),
                self.assertRaisesRegex(RuntimeError, "Cannot bind dashboard"),
            ):
                supervisor.bind_listeners(
                    self.backend,
                    [("api", 0), ("chat", 0), ("dashboard", occupied.getsockname()[1])],
                )
            self.assertEqual(2, len(created))
            self.assertTrue(all(s.socket.fileno() == -1 for s in created))
            with socket.create_connection(occupied.getsockname(), timeout=1):
                pass  # The external listener must remain open.


class LifecycleTests(unittest.TestCase):
    def test_idle_stop_uses_last_work_and_never_stops_active_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = supervisor.Backend(Path(directory), port=8767, idle_seconds=1)
            process = unittest.mock.Mock()
            process.poll.return_value = None
            backend.process = process
            backend.ready = True
            backend.last_done = time.monotonic() - 10
            backend.active = 1
            self.assertFalse(backend.stop_if_idle())
            process.terminate.assert_not_called()
            backend.active = 0
            self.assertTrue(backend.stop_if_idle())
            process.terminate.assert_called_once()
            self.assertEqual("sleeping", backend.snapshot()["state"])

    def test_subprocess_cold_start_stream_and_idle_monitoring(self):
        with tempfile.TemporaryDirectory() as directory:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            backend = supervisor.Backend(Path(directory), port=port, idle_seconds=0.1)
            command = [
                sys.executable,
                str(Path(__file__).with_name("fake_splash.py")),
                "--port",
                str(port),
                "--delay",
                "0.3",
            ]
            server = supervisor.bind_listeners(backend, [("api", 0)])[0]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.object(
                    backend, "command", return_value=command
                ) as start_command:
                    connection = HTTPConnection(*server.server_address, timeout=5)
                    connection.request("POST", "/v1/chat/completions", b"{}")
                    deadline = time.monotonic() + 2
                    while (
                        backend.snapshot()["state"] != "loading"
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.01)
                    monitor = HTTPConnection(*server.server_address, timeout=0.2)
                    monitor.request("GET", "/v1/models")
                    self.assertEqual(200, monitor.getresponse().status)
                    monitor.close()  # Discovery cannot wait for the model to load.
                    response = connection.getresponse()
                    self.assertEqual(200, response.status)
                    self.assertIn(b'"content":"OK"', response.readline())
                    self.assertEqual(1, backend.snapshot()["active"])
                    self.assertFalse(backend.stop_if_idle())
                    self.assertIn(b"[DONE]", response.read())
                    connection.close()
                    deadline = time.monotonic() + 1
                    while backend.snapshot()["active"] and time.monotonic() < deadline:
                        time.sleep(0.01)
                    last_done = backend.last_done
                    # Ready-state monitor traffic must not reset the idle clock.
                    for path in ("/status", "/metrics", "/v1/models"):
                        monitor = HTTPConnection(*server.server_address, timeout=1)
                        monitor.request("GET", path)
                        monitor.getresponse().read()
                        monitor.close()
                    self.assertEqual(last_done, backend.last_done)
                    time.sleep(0.15)
                    self.assertTrue(backend.stop_if_idle())
                    self.assertFalse((Path(directory) / "splash.pid").exists())
                    self.assertEqual("sleeping", backend.snapshot()["state"])
                    self.assertEqual(1, start_command.call_count)
            finally:
                backend.stop()
                server.shutdown()
                server.server_close()
                thread.join()


class ToolNameFilterTests(unittest.TestCase):
    REGISTERED = frozenset({"bash", "read", "codemode"})

    def test_duplicate_namespace_is_repaired(self):
        self.assertEqual(
            "bash", supervisor.normalize_tool_name("bash.bash", self.REGISTERED)
        )

    def test_other_namespace_prefix_is_repaired(self):
        self.assertEqual(
            "read", supervisor.normalize_tool_name("functions.read", self.REGISTERED)
        )

    def test_registered_dotted_name_wins(self):
        registered = self.REGISTERED | {"mcp.x"}
        self.assertEqual("mcp.x", supervisor.normalize_tool_name("mcp.x", registered))

    def test_unknown_dotted_name_passes_through(self):
        self.assertEqual("a.b", supervisor.normalize_tool_name("a.b", self.REGISTERED))

    def test_plain_name_passes_through(self):
        self.assertEqual(
            "bash", supervisor.normalize_tool_name("bash", self.REGISTERED)
        )

    def test_sse_events_split_across_chunks(self):
        filt = supervisor.ToolNameFilter(self.REGISTERED, supervisor.ToolNameFilter.SSE)
        event = b'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"read.read"}}]}}]}\n\n'
        out = filt.feed(event[:17]) + filt.feed(event[17:]) + filt.finish()
        payload = json.loads(out.strip()[len(b"data: ") :])
        self.assertEqual(
            "read", payload["choices"][0]["delta"]["tool_calls"][0]["function"]["name"]
        )

    def test_unchanged_lines_pass_through_verbatim(self):
        stream = b'data:{"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
        filt = supervisor.ToolNameFilter(self.REGISTERED, supervisor.ToolNameFilter.SSE)
        self.assertEqual(stream, filt.feed(stream) + filt.finish())

    def test_json_mode_buffers_until_finish(self):
        filt = supervisor.ToolNameFilter(
            self.REGISTERED, supervisor.ToolNameFilter.JSON
        )
        body = b'{"choices":[{"message":{"tool_calls":[{"function":{"name":"codemode.codemode"}}]}}]}'
        self.assertEqual(b"", filt.feed(body[:25]))
        self.assertEqual(b"", filt.feed(body[25:]))
        payload = json.loads(filt.finish())
        self.assertEqual(
            "codemode",
            payload["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        )

    def test_registered_names_come_from_request_body(self):
        body = json.dumps({"tools": [{"function": {"name": "bash"}}]}).encode()
        self.assertEqual({"bash"}, supervisor._registered_tool_names(body))
        self.assertIsNone(supervisor._registered_tool_names(b"{"))
        self.assertIsNone(supervisor._registered_tool_names(b'{"tools":[]}'))


class ConfigurationTests(unittest.TestCase):
    def test_pi_glimmer_context_and_thinking_levels(self):
        config = json.loads((supervisor.ROOT / "config/pi-omlx.json").read_text())
        model = config["omlx"]["models"][0]
        self.assertEqual(supervisor.GLIMMER_ID, model["id"])
        self.assertEqual(524_288, model["contextWindow"])
        self.assertEqual(16_384, model["maxTokens"])
        self.assertTrue(model["reasoning"])
        self.assertTrue(model["compat"]["supportsReasoningEffort"])
        self.assertEqual("openai", model["compat"]["thinkingFormat"])
        self.assertEqual(
            {
                "off": None,
                "minimal": None,
                "low": "low",
                "medium": "medium",
                "high": "high",
                "xhigh": "xhigh",
                "max": None,
            },
            model["thinkingLevelMap"],
        )

    def test_glimmer_settings_and_target_only_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").symlink_to(supervisor.ROOT / "config")
            python = root / ".venv-omlx/bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
            models = root / "models/omlx"
            for name in (supervisor.GLIMMER_ID, supervisor.omlx.DRAFT_ID):
                (models / name).mkdir(parents=True)
            (models / supervisor.GLIMMER_ID / "config.json").touch()
            (models / supervisor.omlx.DRAFT_ID / "model.safetensors").touch()
            path = root / ".runtime/omlx/model_settings.json"
            with patch.dict(supervisor.os.environ, {"GLIMMER_DFLASH": "1"}):
                cmd = supervisor.omlx.command(root, 8001)
            data = json.loads(path.read_text())
            model = data["models"][supervisor.GLIMMER_ID]
            self.assertEqual(4, data["version"])
            self.assertTrue(data["models"][supervisor.omlx.DRAFT_ID]["is_hidden"])
            self.assertEqual(supervisor.omlx.DRAFT_ID, model["dflash_draft_model"])
            self.assertIs(False, model["dflash_draft_quant_enabled"])
            self.assertIs(False, model["turboquant_kv_enabled"])
            self.assertEqual(8, model["dflash_block_size"])
            self.assertEqual("adaptive", model["dflash_verify_mode"])
            self.assertEqual(524_288, model["max_context_window"])
            self.assertEqual(16_384, model["max_tokens"])
            self.assertEqual("low", model["chat_template_kwargs"]["reasoning_effort"])
            self.assertNotIn("reasoning_effort", model.get("forced_ct_kwargs", []))
            self.assertEqual("1", cmd[cmd.index("--max-concurrent-requests") + 1])
            self.assertEqual("balanced", cmd[cmd.index("--memory-guard") + 1])
            self.assertEqual("512MB", cmd[cmd.index("--hot-cache-max-size") + 1])
            self.assertEqual("20GB", cmd[cmd.index("--paged-ssd-cache-max-size") + 1])
            self.assertIn("--paged-ssd-cache-dir", cmd)
            with patch.dict(supervisor.os.environ, {"GLIMMER_DFLASH": "0"}):
                supervisor.omlx.command(root, 8001)
            target = json.loads(path.read_text())["models"][supervisor.GLIMMER_ID]
            self.assertFalse(target["dflash_enabled"])
            self.assertNotIn("dflash_draft_model", target)


class ServiceTests(unittest.TestCase):
    def test_managed_start_waits_for_launchd_pid(self):
        with (
            patch.object(supervisor.sys, "platform", "darwin"),
            patch.object(supervisor, "service_running", return_value=False),
            patch.object(supervisor, "health", return_value={"supervisor_pid": 1234}),
            patch.object(supervisor.subprocess, "run") as run,
            patch.object(supervisor.subprocess, "Popen") as popen,
        ):
            run.return_value.returncode = 0
            supervisor.start()
            self.assertEqual("kickstart", run.call_args.args[0][1])
            popen.assert_not_called()


class SwitchingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.engines = {}
        for name in ("qwen", "glimmer"):
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            engine = supervisor.Backend(Path(tmp.name), port=port, name=name)
            self.addCleanup(engine.stop)
            engine.command = lambda port=port: [
                sys.executable,
                str(Path(__file__).with_name("fake_splash.py")),
                "--port",
                str(port),
            ]
            self.engines[name] = engine
        self.pool = supervisor.ModelPool(self.engines)
        self.servers = supervisor.bind_listeners(
            self.pool, [("api", 0), ("glimmer", 0), ("chat", 0)]
        )
        for server in self.servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)

    def open(self, index, path="/v1/chat/completions", body=b"{}"):
        conn = HTTPConnection(*self.servers[index].server_address, timeout=5)
        self.addCleanup(conn.close)
        if index == 1 and body == b"{}":
            body = json.dumps({"model": supervisor.GLIMMER_ID}).encode()
        conn.request("GET" if body is None else "POST", path, body)
        return conn.getresponse()

    def test_discovery_stream_exclusion_and_switch_back(self):
        info = self.open(1, "/v1/models", None)
        model = json.loads(info.read())["data"][0]["id"]
        self.assertEqual(supervisor.GLIMMER_ID, model)
        self.assertTrue(all(b.process is None for b in self.engines.values()))
        response = self.open(0)
        self.assertIn(b"OK", response.readline())
        old = self.engines["qwen"].process
        self.assertEqual(503, self.open(1).status)
        self.assertIsNone(old.poll())
        self.assertIsNone(self.engines["glimmer"].process)
        self.assertIn(b"[DONE]", response.read())
        with self.pool.request("glimmer"):
            self.assertIsNotNone(old.poll())
            draft = self.engines["glimmer"].process
            self.assertEqual(503, self.open(1).status)
            self.assertEqual(503, self.open(0).status)
            self.assertFalse(self.pool.unload())
        with self.pool.request("qwen"):
            self.assertIsNotNone(draft.poll())
        self.assertTrue(self.pool.unload())

    def test_chat_routes_glimmer_and_api_rejects_other_models(self):
        body = json.dumps({"model": supervisor.GLIMMER_ID}).encode()
        self.assertEqual(400, self.open(1, body=b'{"model":"not-installed"}').status)
        self.assertIsNone(self.engines["glimmer"].process)
        self.assertIn(b"[DONE]", self.open(2, body=body).read())
        health = json.loads(self.open(0, "/health", None).read())
        self.assertEqual("sleeping", health["state"])
        self.assertEqual("ready", health["backends"]["glimmer"]["state"])

    def test_failed_switch_releases_reservation(self):
        self.engines["glimmer"].command = lambda: ["/nonexistent/test-omlx"]
        self.assertEqual(502, self.open(1).status)
        with self.pool.request("qwen"):
            self.assertEqual(0, self.engines["glimmer"].active)

    def test_unowned_backend_port_blocks_other_model(self):
        with socket.socket() as foreign:
            foreign.bind(("127.0.0.1", self.engines["glimmer"].port))
            foreign.listen()
            self.assertEqual(502, self.open(0).status)
            self.assertIsNone(self.engines["qwen"].process)

    def test_glimmer_namespaced_tool_names_are_normalized(self):
        self.engines["glimmer"].command = lambda: [
            sys.executable,
            str(Path(__file__).with_name("fake_splash.py")),
            "--port",
            str(self.engines["glimmer"].port),
            "--tool-call",
            "bash.bash",
        ]
        body = json.dumps(
            {
                "model": supervisor.GLIMMER_ID,
                "stream": True,
                "tools": [{"type": "function", "function": {"name": "bash"}}],
            }
        ).encode()
        raw = self.open(1, body=body).read()
        self.assertNotIn(b"bash.bash", raw)
        events = [
            json.loads(line[len(b"data:") :].strip())
            for line in raw.splitlines()
            if line.startswith(b"data:") and line.rstrip() != b"data: [DONE]"
        ]
        calls = [
            call
            for event in events
            for call in event["choices"][0]["delta"].get("tool_calls", [])
        ]
        self.assertEqual(["bash"], [call["function"]["name"] for call in calls])


if __name__ == "__main__":
    unittest.main()
