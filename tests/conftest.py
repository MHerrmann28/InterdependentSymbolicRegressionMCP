"""Shared pytest fixtures: the fake ISR API (server/mock_isr.py) and a SymbolicRegressionServer pointed at it."""
import json
import threading
from pathlib import Path

import pytest

from server.mock_isr import FakeISR, QuietServer, make_handler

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


@pytest.fixture(scope="session")
def _fake_isr_session():
    """Start one fake ISR HTTP server for the whole test session."""
    fake = FakeISR(url="")
    httpd = QuietServer(("127.0.0.1", 0), make_handler(fake))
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
