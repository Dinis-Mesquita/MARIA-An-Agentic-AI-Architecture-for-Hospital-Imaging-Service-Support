"""Connection check for MCP HTTP requests.

Callers send X-API-Key and X-System-Id on the HTTP connection. Those values
are not tool arguments. A request is accepted only when both match the
server environment.
"""

import hmac
import os

import uvicorn
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

_API_KEY_HEADER = b"x-api-key"
_SYSTEM_ID_HEADER = b"x-system-id"


def _header(scope: Scope, name: bytes) -> bytes:
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            return value
    return b""


class McpAuthMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.api_key = os.getenv("MCP_API_KEY", "").encode()
        self.system_id = os.getenv("MCP_SYSTEM_ID", "").encode()
        if not self.api_key or not self.system_id:
            print(
                "[mcp-auth] MCP_API_KEY and MCP_SYSTEM_ID must both be set. "
                "Every request will be rejected until they are."
            )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        if not self.api_key or not self.system_id:
            await _reject(scope, receive, send, 503, "MCP authentication is not configured")
            return

        presented_key = _header(scope, _API_KEY_HEADER)
        presented_system = _header(scope, _SYSTEM_ID_HEADER)
        if not (
            hmac.compare_digest(presented_key, self.api_key)
            and hmac.compare_digest(presented_system, self.system_id)
        ):
            system_label = presented_system.decode("utf-8", errors="replace") or "(missing)"
            print(
                f"[mcp-auth] rejected {scope.get('method', '')} {scope.get('path', '')} "
                f"from system {system_label}"
            )
            await _reject(scope, receive, send, 401, "unauthorized")
            return

        await self.app(scope, receive, send)


async def _reject(
    scope: Scope, receive: Receive, send: Send, status: int, detail: str
) -> None:
    response = JSONResponse({"error": detail}, status_code=status)
    await response(scope, receive, send)


def serve(mcp) -> None:
    """Run the FastMCP streamable-HTTP app behind the connection check."""
    app = mcp.streamable_http_app()
    app.add_middleware(McpAuthMiddleware)
    uvicorn.run(
        app,
        host=mcp.settings.host,
        port=mcp.settings.port,
        log_level="info",
    )
