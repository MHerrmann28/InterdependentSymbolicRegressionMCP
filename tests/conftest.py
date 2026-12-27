"""Shared pytest fixtures: a fake ISR API and a SymbolicRegressionServer pointed at it."""
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_FILE = REPO_ROOT / "example_data" / "example.txt"
SERVER_SCRIPT = REPO_ROOT / "server" / "isr_server.py"
TOOL_NAMES = {"check_isr_ready", "submit_regression_by_points", "submit_regression_by_path",
              "get_job_status", "list_jobs"}

# Environment variables the Docker image sets, which must not leak into the tests.
SERVER_ENV_VARS = ("ISR_API_URL", "ISR_DATA_DIR", "MCP_TRANSPORT", "MCP_HOST", "MCP_PORT", "MCP_ALLOWED_HOSTS")


async def call_tool(session, name: str, **arguments) -> dict:
    """Call a tool through an MCP ClientSession and return its result as a dict."""
    result = await session.call_tool(name, arguments)
    assert not result.is_error, result.content
    if result.structured_content is not None:
        content = result.structured_content
        # Some SDK versions wrap non-object results as {"result": ...}.
        return content["result"] if set(content) == {"result"} else content
    return json.loads(result.content[0].text)


class FakeISR:
    """
    In-process stand-in for the ISR fit-function API (GET /ready, POST /v1/fits, GET /v1/fits/{id}).
    Tests steer it through its attributes and inspect what the MCP server sent in `requests`.
    """

    def __init__(self, url: str):
        self.url = url
        self.reset()

    def reset(self):
        self.jobs: dict[str, dict] = {}                     # job_id -> body served by GET /v1/fits/{id}
        self.requests: list[tuple[str, str, Any]] = []      # (method, path, json body) in arrival order
        self.override: tuple[int, dict | bytes] | None = None  # if set, the response to every request
        self.delay_s: float = 0.0                           # wait before answering, to provoke timeouts

    def handle(self, method: str, path: str, body: Any) -> tuple[int, dict | bytes]:
        self.requests.append((method, path, body))
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.override is not None:
            return self.override

        if method == "GET" and path == "/ready":
            return 200, {"status": "ok"}
        if method == "POST" and path == "/v1/fits":
            job_id = str(uuid.uuid4())
            self.jobs[job_id] = {"job_id": job_id, "state": "queued"}
            return 202, self.jobs[job_id]
        if method == "GET" and path.startswith("/v1/fits/"):
            job = self.jobs.get(path.removeprefix("/v1/fits/"))
            return (200, job) if job else (404, {"detail": "job not found"})
        return 404, {"detail": "no such route"}


def _make_handler(fake: FakeISR):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test output quiet
            pass

        def _respond(self, method: str):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else None
            status, payload = fake.handle(method, self.path, body)
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._respond("GET")

        def do_POST(self):
            self._respond("POST")

    return Handler


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # A client that timed out closes the socket before a delayed reply: not a test failure.
        pass


@pytest.fixture(scope="session")
def _fake_isr_session():
    """Start one fake ISR HTTP server for the whole test session."""
    fake = FakeISR(url="")
    httpd = _QuietServer(("127.0.0.1", 0), _make_handler(fake))
    fake.url = f"http://127.0.0.1:{httpd.server_port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield fake
    httpd.shutdown()


@pytest.fixture
def fake_isr(_fake_isr_session) -> FakeISR:
    """The fake ISR API, reset to its default behaviour for each test."""
    _fake_isr_session.reset()
    return _fake_isr_session


@pytest.fixture
def clean_env(monkeypatch):
    """Remove the server's configuration variables, so each test sets exactly what it needs."""
    for name in SERVER_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def make_server(clean_env):
    """
    Factory: build a SymbolicRegressionServer talking to the given API URL.
    data_dir is the only directory submit_regression_by_path may read; None disables file access.
    """
    from server.isr_server import SymbolicRegressionServer

    def _make(api_url: str, data_dir: Path | None = EXAMPLE_FILE.parent):
        clean_env.setenv("ISR_API_URL", api_url)
        if data_dir is not None:
            clean_env.setenv("ISR_DATA_DIR", str(data_dir))
        return SymbolicRegressionServer()

    return _make


@pytest.fixture
def isr_server(fake_isr, make_server):
    """A SymbolicRegressionServer talking to the fake ISR API."""
    return make_server(fake_isr.url)


@pytest.fixture
def anyio_backend():
    """Run async tests (marked with @pytest.mark.anyio) on asyncio only."""
    return "asyncio"
