"""End-to-end tests: start the real MCP server as a subprocess and talk to it over stdio, like Claude does."""
import json
import os
import sys
from contextlib import asynccontextmanager

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.anyio

SERVER_SCRIPT = REPO_ROOT / "server" / "isr_server.py"
TOOL_NAMES = {"check_isr_ready", "submit_regression_by_points", "submit_regression_by_path",
              "get_job_status", "list_jobs"}


@asynccontextmanager
async def mcp_session(api_url: str):
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        env={**os.environ, "ISR_API_URL": api_url, "PYTHONPATH": str(REPO_ROOT)},
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


async def call_tool(session: ClientSession, name: str, **arguments) -> dict:
    """Call a tool and return its result as a dict."""
    result = await session.call_tool(name, arguments)
    assert not result.is_error, result.content
    if result.structured_content is not None:
        content = result.structured_content
        # Some SDK versions wrap non-object results as {"result": ...}.
        return content["result"] if set(content) == {"result"} else content
    return json.loads(result.content[0].text)


async def test_all_tools_are_registered_with_descriptions(fake_isr):
    async with mcp_session(fake_isr.url) as session:
        tools = (await session.list_tools()).tools

    assert {tool.name for tool in tools} == TOOL_NAMES
    for tool in tools:
        assert tool.description, f"{tool.name} has no description"
        # Tools are bound methods: `self` must not leak into the schema Claude sees.
        assert "self" not in tool.input_schema.get("properties", {}), tool.name


async def test_submit_and_poll_job_over_protocol(fake_isr):
    async with mcp_session(fake_isr.url) as session:
        ready = await call_tool(session, "check_isr_ready")
        submitted = await call_tool(session, "submit_regression_by_points",
                                    X_0=[1, 2], y_0=[3, 4], X_1=[5], y_1=[6])
        status = await call_tool(session, "get_job_status", job_id=submitted["job_id"])

    assert ready["ready"] is True
    assert submitted["job_status"] == "queued"
    assert status["job_status"] == "queued"
    assert ("POST", "/v1/fits", {"points_ind": [[1.0, 2.0], [3.0, 4.0]], "points_dep": [[5.0], [6.0]]}) \
        in fake_isr.requests


async def test_unreachable_isr_is_reported_not_raised():
    async with mcp_session("http://127.0.0.1:1") as session:
        result = await call_tool(session, "check_isr_ready")
    assert result["ready"] is False
    assert result["error"] == "unreachable"
