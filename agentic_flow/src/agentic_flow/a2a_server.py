"""One process, one agent, one port.

serve.py starts this file once per worker:
    python src/agentic_flow/a2a_server.py explanation

Every agent uses A2A_API_KEY. Each has its own port because the card
is always at /.well-known/agent-card.json.
"""

import contextvars
import hmac
import os
import sys
from pathlib import Path

# This file is launched by path, so crews/ and mcp_client.py are not on the path yet.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from crewai.a2a.utils.task import cancel as cancel_a2a_task
from crewai.a2a.utils.task import execute as execute_a2a_task
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

A2A_API_KEY_ENV = "A2A_API_KEY"
# These GETs stay public so a caller can read the card before sending the key.
_PUBLIC_PATHS = {"/.well-known/agent-card.json", "/.well-known/agent.json"}

# Same tools as flow_process._TOOLS_NEEDING_CALLER_IDS. The A2A client sends
# user_id, run_id, agent_id, and system_id; the hook copies them onto the call.
# Auth refuses a mask when any of them is missing, and the tool schema tells
# the model not to pass them.
_TOOLS_NEEDING_CALLER_IDS = frozenset({
    "download_studies",
    "pacs_query_tool",
    "dicom_metadata",
    "m0009_1",
    "mint_exam_link",
    "txt_or_pdf_read",
    "ich_rag_retrieval",
    "search_clinical_knowledge",
    "list_templates",
    "retrieve_template",
    "record_finding",
    "get_patient_history",
})
# The client sends these. Headers are X-User-Id, X-Run-Id, X-Agent-Id, X-System-Id.
# The same names in message.metadata are used when the matching header is empty.
_CALLER_KEYS = ("user_id", "run_id", "agent_id", "system_id")
_CALLER_HEADERS = {
    "user_id": "x-user-id",
    "run_id": "x-run-id",
    "agent_id": "x-agent-id",
    "system_id": "x-system-id",
}
_PLACEHOLDER_IDS = {"", "none", "...", "missing", "unknown"}
# Headers seen by the middleware, then the four ids for the tool hook.
_REQUEST_HEADERS: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "a2a_request_headers", default=None
)
_A2A_CALLER: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "a2a_caller", default=None
)
_CALLER_HOOK_REGISTERED = False


def a2a_api_key() -> str:
    return os.getenv(A2A_API_KEY_ENV, "").strip()


def make_a2a_config(url: str):
    """Card and auth shared by every A2A agent. The URL is the only difference.

    This object does not open a port. serve() is what listens.
    security_schemes is what the public card tells callers to send.
    """
    api_key = a2a_api_key()
    if not api_key:
        return None                        # caller must not start a server with no key
    from a2a.types import APIKeySecurityScheme, SecurityScheme
    from crewai.a2a import A2AServerConfig
    from crewai.a2a.auth.server_schemes import APIKeyServerAuth

    # security_schemes is copied onto the public card so callers know the header name.
    # SecurityScheme is a wrapper, so the real scheme sits under root.
    return A2AServerConfig(
        url=url,
        auth=APIKeyServerAuth(api_key=api_key, name="X-API-Key", location="header"),
        security=[{"apiKey": []}],          # card says requests must use the apiKey scheme
        security_schemes={
            "apiKey": SecurityScheme(
                root=APIKeySecurityScheme.model_validate({
                    "type": "apiKey",
                    "in": "header",
                    "name": "X-API-Key",
                })
            )
        },
    )


def _header(scope: Scope, name: str) -> str:
    # ASGI headers arrive as raw bytes, lowercase names.
    target = name.encode()
    for key, value in scope.get("headers", []):
        if key.lower() == target:
            return value.decode("utf-8", errors="replace")
    return ""


def _presented_secret(scope: Scope) -> str:
    # Accept the same key as X-API-Key or as Authorization: Bearer.
    api_key = _header(scope, "x-api-key").strip()
    if api_key:
        return api_key                     # X-API-Key wins when both headers are present
    authorization = _header(scope, "authorization").strip()
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()   # drop the "Bearer " prefix
    return ""


class ApiKeyMiddleware:
    """Reject calls that do not carry A2A_API_KEY. The card GET is the exception.

    The SDK does not apply A2AServerConfig.auth by itself, so this is the gate.
    """

    def __init__(self, app: ASGIApp, auth) -> None:
        self.app = app                     # the A2A app that runs after the check
        self.auth = auth                   # APIKeyServerAuth from the config

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # Discovery stays open. message/send and everything else need the key.
        if scope.get("method") == "GET" and scope.get("path", "") in _PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return

        if self.auth is None:
            response = JSONResponse({"error": "A2A authentication is not configured"}, status_code=503)
            await response(scope, receive, send)
            return

        presented = _presented_secret(scope)
        expected = self.auth.api_key.get_secret_value().encode()
        # compare_digest avoids leaking the key through timing. Wrong key never reaches the agent.
        if not presented or not hmac.compare_digest(presented.encode(), expected):
            response = JSONResponse({"error": "unauthorized"}, status_code=401)
            await response(scope, receive, send)
            return
        await self.auth.authenticate(presented)  # CrewAI checks the same secret again
        headers = {key: _header(scope, name) for key, name in _CALLER_HEADERS.items()}
        token = _REQUEST_HEADERS.set(headers)
        try:
            await self.app(scope, receive, send)  # key matched; hand the request to A2A
        finally:
            _REQUEST_HEADERS.reset(token)


def _clean_id(value) -> str:
    text = "" if value is None else str(value).strip()
    if text.lower() in _PLACEHOLDER_IDS:
        return ""
    return text


def _message_metadata(context: RequestContext) -> dict:
    """Caller ids may sit on the message or on the send params."""
    found = {}
    message = getattr(context, "message", None)
    sources = [
        getattr(message, "metadata", None) if message is not None else None,
        getattr(context, "metadata", None),
    ]
    params = getattr(context, "_params", None)
    if params is not None:
        sources.append(getattr(params, "metadata", None))
    for source in sources:
        if isinstance(source, dict):
            found.update(source)
    return found


def _caller_from_request(context: RequestContext) -> dict[str, str]:
    """Headers win. metadata fills any header the client left empty."""
    headers = _REQUEST_HEADERS.get() or {}
    metadata = _message_metadata(context)
    caller = {}
    for key in _CALLER_KEYS:
        caller[key] = _clean_id(headers.get(key)) or _clean_id(metadata.get(key))
    return caller


def _missing_caller_ids(caller: dict[str, str]) -> list[str]:
    return [key for key in _CALLER_KEYS if not caller.get(key)]


async def _reject_missing_ids(context: RequestContext, event_queue: EventQueue, missing: list[str]) -> None:
    text = (
        "Missing caller ids: " + ", ".join(missing) + ". "
        "Send X-User-Id, X-Run-Id, X-Agent-Id, and X-System-Id, "
        "or the same names in message.metadata."
    )
    from a2a.server.tasks import TaskUpdater
    from a2a.utils import new_agent_text_message

    updater = TaskUpdater(event_queue, context.task_id, context.context_id)
    await updater.failed(new_agent_text_message(text))


def _inject_caller_ids(context):
    """Copy the client's user_id, run_id, agent_id, and system_id onto the tool call."""
    if getattr(context, "tool_name", None) not in _TOOLS_NEEDING_CALLER_IDS:
        return None
    caller = _A2A_CALLER.get()
    if not caller:
        return None
    if context.tool_input is None:
        context.tool_input = {}
    for key in _CALLER_KEYS:
        context.tool_input[key] = caller[key]
    print(
        "Injecting A2A caller ids: "
        + " ".join(f"{key}={caller[key]}" for key in _CALLER_KEYS)
    )
    return None


def _register_caller_hook() -> None:
    global _CALLER_HOOK_REGISTERED
    if _CALLER_HOOK_REGISTERED:
        return
    from crewai.hooks import register_before_tool_call_hook
    register_before_tool_call_hook(_inject_caller_ids)
    _CALLER_HOOK_REGISTERED = True


class CrewAIExecutor(AgentExecutor):
    """Run the incoming message on this process's agent.

    The client supplies user_id, run_id, agent_id, and system_id. The tool
    hook copies those values onto the call. This process does not invent them.
    """

    def __init__(self, agent) -> None:
        self.agent = agent

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        # context holds the A2A message. event_queue is how the result is streamed back.
        caller = _caller_from_request(context)
        missing = _missing_caller_ids(caller)
        if missing:
            await _reject_missing_ids(context, event_queue, missing)
            return
        token = _A2A_CALLER.set(caller)
        try:
            await execute_a2a_task(self.agent, context, event_queue)
        finally:
            _A2A_CALLER.reset(token)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await cancel_a2a_task(context, event_queue)


def serve(agent, config, host: str, port: int) -> None:
    """Listen until this process is killed. One card, at config.url."""
    if config is None or config.auth is None:
        raise SystemExit("Refusing to serve an A2A agent without API key auth.")

    card = agent.to_agent_card(str(config.url))  # role, goal, backstory, and tools become the card
    handler = DefaultRequestHandler(
        agent_executor=CrewAIExecutor(agent),    # message/send lands in execute() above
        task_store=InMemoryTaskStore(),          # task state lives in this process only
    )
    app = A2AStarletteApplication(agent_card=card, http_handler=handler).build(
        middleware=[Middleware(ApiKeyMiddleware, auth=config.auth)]
    )
    _register_caller_hook()
    print(f"[a2a] {card.name} at {config.url}  (X-API-Key or Bearer token)")
    uvicorn.run(app, host=host, port=port, log_level="info")  # blocks; this is the listener


def _load(module, crew_name, method, port_env):
    """Import one crew and build its agent before the port opens."""
    import importlib

    from a2a_config import a2a_url

    host = os.getenv("A2A_HOST", "").strip()       # bind address, 0.0.0.0
    url = a2a_url(port_env)                        # public URL, http://127.0.0.1:<port>
    if not host or url is None:
        raise SystemExit(f"Set A2A_HOST, A2A_PUBLIC_URL, and {port_env} in .env.")
    config = make_a2a_config(url)                  # same API key, this agent's URL
    if config is None:
        raise SystemExit(f"Set {A2A_API_KEY_ENV} before serving {method}.")
    mod = importlib.import_module(module)          # e.g. crews.recommendation_crew.recommendation_crew
    agent = getattr(getattr(mod, crew_name)(), method)()  # RecommendationCrew().recommendation_agent()
    return agent, config, host, int(url.rsplit(":", 1)[-1])  # port is the last part of the URL


# Each row: Python module, crew class, agent method, port variable in .env.
# A2A_HOST and A2A_PUBLIC_URL are shared. Review, orchestrator, and interface are omitted.
_AGENT_SPECS = {
    "viewer": ("crews.viewer_crew.viewer_crew", "ViewerCrew", "viewer_agent", "VIEWER_A2A_PORT"),
    "retrieval": ("crews.retrieval_crew.retrieval_crew", "RetrievalCrew", "retrieval_agent", "RETRIEVAL_A2A_PORT"),
    "vision": ("crews.vision_crew.vision_crew", "VisionCrew", "vision_agent", "VISION_A2A_PORT"),
    "information": ("crews.information_crew.information_crew", "InformationCrew", "information_agent", "INFORMATION_A2A_PORT"),
    "recommendation": ("crews.recommendation_crew.recommendation_crew", "RecommendationCrew", "recommendation_agent", "RECOMMENDATION_A2A_PORT"),
    "draft_report": ("crews.draft_report_crew.draft_report_crew", "DraftReportCrew", "draft_report_agent", "DRAFT_REPORT_A2A_PORT"),
    "triage": ("crews.triage_crew.triage_crew", "TriageCrew", "triage_agent", "TRIAGE_A2A_PORT"),
}


def _loader(spec):
    # A fresh function per row, so each name keeps its own spec.
    def load():
        return _load(*spec)
    return load


# "explanation" -> load function that returns (agent, config, host, port).
SERVERS = {name: _loader(spec) for name, spec in _AGENT_SPECS.items()}


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "viewer"  # argument from serve.py
    loader = SERVERS.get(name)
    if loader is None:
        known = ", ".join(sorted(SERVERS))
        raise SystemExit(f"Unknown A2A agent {name!r}. Known agents: {known}")
    agent, config, host, port = loader()   # builds the agent; MCP tools connect here
    serve(agent, config, host, port)       # does not return


if __name__ == "__main__":
    main()
