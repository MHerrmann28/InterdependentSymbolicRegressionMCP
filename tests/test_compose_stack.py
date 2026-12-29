"""
End-to-end test against a running compose stack, as an MCP client would use it.
Skipped unless ISR_MCP_URL points at the stack's MCP endpoint, e.g.

    docker compose -f docker/compose.yaml -f docker/compose.mock.yaml up -d --build --wait
    ISR_MCP_URL=http://127.0.0.1:8001/mcp python -m pytest tests/test_compose_stack.py -v

ISR_STACK_TIMEOUT_S (default 30) bounds how long to wait for the job; raise it for the real ISR.
"""
import os
import time

import anyio
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from tests.conftest import call_tool

MCP_URL = os.getenv("ISR_MCP_URL")
TIMEOUT_S = float(os.getenv("ISR_STACK_TIMEOUT_S", "30"))

pytestmark = pytest.mark.skipif(not MCP_URL, reason="set ISR_MCP_URL to test a running compose stack")


@pytest.mark.anyio
async def test_full_flow_against_running_stack():
    async with streamable_http_client(MCP_URL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            ready = await call_tool(session, "check_isr_ready")
            assert ready["ready"] is True, ready

            # example.txt ships in the image's /data, and compose mounts example_data there.
            submitted = await call_tool(session, "submit_regression_by_path", path="example.txt")
            job_id = submitted["job_id"]

            deadline = time.monotonic() + TIMEOUT_S
            while True:
                status = await call_tool(session, "get_job_status", job_id=job_id)
                if status.get("job_status") in ("done", "failed") or time.monotonic() > deadline:
                    break
                await anyio.sleep(1)

            assert status.get("job_status") == "done", status
            assert status["body"]["result"]["combined"]["f"], status
