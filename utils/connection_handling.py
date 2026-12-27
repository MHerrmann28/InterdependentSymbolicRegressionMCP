import os
from typing import Any
from mcp.server.transport_security import TransportSecuritySettings


TRANSPORTS = ("stdio", "http")
DEFAULT_HTTP_PORT = 8001   # 8000 is the ISR API's port
DEFAULT_ALLOWED_HOSTS = "127.0.0.1:*,localhost:*,[::1]:*"


def transport_from_env() -> str:
    """The transport chosen by MCP_TRANSPORT: "stdio" (default) or "http"."""
    transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
    if transport not in TRANSPORTS:
        raise ValueError(f"MCP_TRANSPORT must be one of {TRANSPORTS}, got {transport!r}")
    return transport


def http_options_from_env() -> dict[str, Any]:
    """
    Options for the streamable HTTP transport, read from MCP_HOST, MCP_PORT and MCP_ALLOWED_HOSTS.

    DNS rebinding protection is always enabled: the SDK only turns it on by itself when listening on
    localhost, but inside a container the server must listen on 0.0.0.0. Without it, any web page
    open in the user's browser could send requests to the server through a hostname it controls.
    """
    host = os.getenv("MCP_HOST", "127.0.0.1").strip()

    raw_port = os.getenv("MCP_PORT", str(DEFAULT_HTTP_PORT)).strip()
    if not raw_port.isdigit() or not 1 <= int(raw_port) <= 65535:
        raise ValueError(f"MCP_PORT must be a port number between 1 and 65535, got {raw_port!r}")

    raw_hosts = os.getenv("MCP_ALLOWED_HOSTS", DEFAULT_ALLOWED_HOSTS)
    allowed_hosts = [h.strip() for h in raw_hosts.split(",") if h.strip()]
    if not allowed_hosts:
        raise ValueError("MCP_ALLOWED_HOSTS must list at least one host, e.g. 'localhost:*'")

    return {
        "host": host,
        "port": int(raw_port),
        "transport_security": TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=[f"{scheme}://{h}" for h in allowed_hosts for scheme in ("http", "https")],
        ),
    }