"""Headers sent with every call from the agentic system to an MCP server.

They travel on the HTTP connection. Agents do not see them and cannot pass
them as tool arguments.
"""

import os


def mcp_headers() -> dict[str, str]:
    return {
        "X-API-Key": os.getenv("MCP_API_KEY", ""),
        "X-System-Id": os.getenv("MCP_SYSTEM_ID", ""),
    }


def mcp_server(url_env: str) -> dict:
    base = os.getenv(url_env, "").rstrip("/")
    return {
        "url": f"{base}/mcp",
        "transport": "streamable-http",
        "headers": mcp_headers(),
    }
