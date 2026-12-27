"""
Tests for the streamable HTTP transport: its configuration, a real server spoken to over HTTP,
and the DNS rebinding protection that keeps web pages in the user's browser from reaching it.
"""
import os
import socket
import subprocess
import sys
import time

import httpx2
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from utils.connection_handling import DEFAULT_HTTP_PORT, http_options_from_env, transport_from_env
from tests.conftest import REPO_ROOT, SERVER_SCRIPT, TOOL_NAMES, call_tool

# A minimal MCP initialize request, for probing the endpoint without a client library.
INITIALIZE = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                         "clientInfo": {"name": "test", "version": "0"}}}
MCP_HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


# ------------------------------------------------------------------ configuration

def test_transport_defaults_to_stdio(clean_env):
    assert transport_from_env() == "stdio"


@pytest.mark.parametrize("value", ["http", "HTTP", " http "])
def test_transport_http_is_recognized(clean_env, value):
    clean_env.setenv("MCP_TRANSPORT", value)
    assert transport_from_env() == "http"


def test_unknown_transport_is_rejected(clean_env):
    clean_env.setenv("MCP_TRANSPORT", "websocket")
    with pytest.raises(ValueError, match="MCP_TRANSPORT"):
        transport_from_env()


def test_http_defaults_listen_on_localhost_only(clean_env):
    options = http_options_from_env()
    security = options["transport_security"]

    assert options["host"] == "127.0.0.1"
    assert options["port"] == DEFAULT_HTTP_PORT
    assert security.enable_dns_rebinding_protection is True
    assert security.allowed_hosts == ["127.0.0.1:*", "localhost:*", "[::1]:*"]


def test_protection_stays_on_when_listening_on_all_interfaces(clean_env):
    # The SDK only enables the protection by itself for localhost; in Docker we listen on 0.0.0.0.
    clean_env.setenv("MCP_HOST", "0.0.0.0")
    security = http_options_from_env()["transport_security"]
    assert security.enable_dns_rebinding_protection is True
    assert "localhost:*" in security.allowed_hosts


def test_http_options_are_read_from_env(clean_env):
    clean_env.setenv("MCP_HOST", "0.0.0.0")
    clean_env.setenv("MCP_PORT", "9000")
    clean_env.setenv("MCP_ALLOWED_HOSTS", "localhost:*, isr-mcp:9000")
    options = http_options_from_env()
    security = options["transport_security"]

    assert (options["host"], options["port"]) == ("0.0.0.0", 9000)
    assert security.allowed_hosts == ["localhost:*", "isr-mcp:9000"]
    assert "http://isr-mcp:9000" in security.allowed_origins


@pytest.mark.parametrize("port", ["abc", "0", "70000", "-1", ""])
def test_invalid_port_is_rejected(clean_env, port):
    clean_env.setenv("MCP_PORT", port)
    with pytest.raises(ValueError, match="MCP_PORT"):
        http_options_from_env()


def test_empty_allowed_hosts_are_rejected(clean_env):
    clean_env.setenv("MCP_ALLOWED_HOSTS", " , ")
    with pytest.raises(ValueError, match="MCP_ALLOWED_HOSTS"):
        http_options_from_env()


# ------------------------------------------------------------------ a real server over HTTP

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def http_server(fake_isr, tmp_path):
    """Start the MCP server with MCP_TRANSPORT=http as a subprocess; yield its base URL."""
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MCP_", "ISR_"))}
    # 0.0.0.0 like in Docker, where the SDK would leave DNS rebinding protection off by itself.
    env |= {"MCP_TRANSPORT": "http", "MCP_HOST": "0.0.0.0", "MCP_PORT": str(port),
            "ISR_API_URL": fake_isr.url, "PYTHONPATH": str(REPO_ROOT)}
    log_path = tmp_path / "server.log"

    with open(log_path, "w") as log:
        proc = subprocess.Popen([sys.executable, str(SERVER_SCRIPT)], env=env, stdout=log, stderr=log)
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 20
        while True:
            if proc.poll() is not None:
                pytest.fail(f"MCP server exited early:\n{log_path.read_text()}")
            try:
                if httpx2.get(f"{base_url}/health", timeout=1).is_success:
                    break
            except httpx2.RequestError:
                pass
            if time.monotonic() > deadline:
                pytest.fail(f"MCP server did not start:\n{log_path.read_text()}")
            time.sleep(0.1)
        yield base_url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_health_endpoint(http_server):
    response = httpx2.get(f"{http_server}/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_tools_work_over_http(http_server, fake_isr):
    async with streamable_http_client(f"{http_server}/mcp") as (read, write), \
            ClientSession(read, write) as session:
        await session.initialize()
        tools = {tool.name for tool in (await session.list_tools()).tools}
        ready = await call_tool(session, "check_isr_ready")
        submitted = await call_tool(session, "submit_regression_by_points",
                                    X_0=[1, 2], y_0=[3, 4], X_1=[5], y_1=[6])
        status = await call_tool(session, "get_job_status", job_id=submitted["job_id"])

    assert tools == TOOL_NAMES
    assert ready["ready"] is True
    assert status["job_status"] == "queued"


def test_request_with_allowed_host_is_accepted(http_server):
    # Positive control for the two tests below: the same request, with nothing forged.
    response = httpx2.post(f"{http_server}/mcp", json=INITIALIZE, headers=MCP_HEADERS)
    assert response.status_code == 200


def test_foreign_host_header_is_rejected(http_server):
    # DNS rebinding: a page on evil.example resolves its name to 127.0.0.1, so the browser
    # sends "Host: evil.example" to our port. The server must refuse it.
    headers = MCP_HEADERS | {"Host": "evil.example"}
    response = httpx2.post(f"{http_server}/mcp", json=INITIALIZE, headers=headers)
    assert response.status_code == 421


def test_foreign_origin_is_rejected(http_server):
    # A web page calling localhost directly: the browser sets the page's Origin.
    headers = MCP_HEADERS | {"Origin": "http://evil.example"}
    response = httpx2.post(f"{http_server}/mcp", json=INITIALIZE, headers=headers)
    assert response.status_code == 403
