"""
ui_listener.py

Adapted for CrewAI Flows. Emits structured events onto a queue so the
Streamlit UI can render live agent reasoning and tool usage.

Key events used for visible output:
  - AgentLogsExecutionEvent      → formatted_answer  (full reasoning block per agent step)
  - LLMStreamChunkEvent          → chunk + from_agent (token-level streaming)
  - ToolUsageStartedEvent        → tool name + input
  - ToolUsageFinishedEvent       → tool output
  - TaskCompletedEvent           → output.raw        (task final answer)
  - CrewKickoffCompletedEvent    → output.raw        (crew final answer — used as chat reply)
  - MethodExecutionStartedEvent / FinishedEvent  (flow step framing)
  - HumanFeedbackRequestedEvent  → flow_id, flow_name, method, message, outcomes, current_state
  - HumanFeedbackReceivedEvent   → feedback submitted — flow resuming
  - LLMGuardrailStartedEvent     → guardrail name + retry count (validation starting)
  - LLMGuardrailCompletedEvent   → success / failure + error message + retry count
  - LLMGuardrailFailedEvent      → hard failure + error message + retry count

Usage:
    from ui_listener import create_listener
    listener = create_listener(event_queue)   # before flow.kickoff()
"""

import json
import queue
from crewai.events import (
    BaseEventListener,
    FlowStartedEvent,
    FlowFinishedEvent,
    MethodExecutionStartedEvent,
    MethodExecutionFinishedEvent,
    MethodExecutionFailedEvent,
    AgentLogsStartedEvent,
    AgentLogsExecutionEvent,
    AgentReasoningStartedEvent,
    AgentReasoningCompletedEvent,
    LLMCallStartedEvent,
    LLMCallCompletedEvent,
    LLMStreamChunkEvent,
    LLMGuardrailStartedEvent,
    LLMGuardrailCompletedEvent,
    #LLMGuardrailFailedEvent,
    ToolUsageStartedEvent,
    ToolUsageFinishedEvent,
    ToolUsageErrorEvent,
    TaskStartedEvent,
    TaskCompletedEvent,
    TaskFailedEvent,
    CrewKickoffStartedEvent,
    CrewKickoffCompletedEvent,
    HumanFeedbackRequestedEvent,
    HumanFeedbackReceivedEvent,
)


# Hard cap on how much text any single tool_done event is allowed to put
# into the execution panel. This is a defensive backstop, not the primary
# fix: the primary fix is that after_tool_call hooks (see flow_process.py's
# _make_m0009_1_image_hook) must RETURN their modified result to actually
# replace what the agent — and this listener — see; mutating
# context.tool_result and returning None silently keeps the original,
# unmutated result. Even with that fixed, this cap means no single tool
# (this one or a future one) can ever flood the UI with a huge blob again.
_TOOL_OUTPUT_UI_CHAR_LIMIT = 4000


def _sanitize_tool_output_for_ui(output: str) -> str:
    """
    Strips any leftover "overlay_images" payloads (should already be gone
    by the time this fires, once the after_tool_call hook is returning
    correctly — see the note above) and truncates long output so the
    execution panel never renders megabytes of base64 text.
    """
    if not output:
        return output

    try:
        parsed = json.loads(output)
    except Exception:
        parsed = None

    if isinstance(parsed, list):
        changed = False
        for item in parsed:
            if isinstance(item, dict) and "overlay_images" in item:
                item.pop("overlay_images", None)
                changed = True
        if changed:
            output = json.dumps(parsed)

    if len(output) > _TOOL_OUTPUT_UI_CHAR_LIMIT:
        output = output[:_TOOL_OUTPUT_UI_CHAR_LIMIT] + f"… (truncated, {len(output)} chars total)"

    return output


def create_listener(event_queue: queue.Queue):
    """
    Event shapes emitted
    ────────────────────
    {"kind": "flow_start",    "flow": str}
    {"kind": "flow_done",     "flow": str}

    {"kind": "method_start",  "method": str}
    {"kind": "method_done",   "method": str}
    {"kind": "method_error",  "method": str, "error": str}

    {"kind": "crew_start"}
    {"kind": "crew_done",     "output": str}   ← final crew answer

    {"kind": "agent_log",     "agent": str, "text": str}   ← full reasoning block
    {"kind": "token",         "agent": str, "chunk": str}  ← streaming token

    {"kind": "tool_start",    "agent": str, "tool": str, "input": str}
    {"kind": "tool_done",     "agent": str, "tool": str, "output": str}
    {"kind": "tool_error",    "agent": str, "error": str}

    {"kind": "task_start",    "agent": str, "description": str}
    {"kind": "task_done",     "agent": str, "output": str}
    {"kind": "task_fail"}

    # ── Guardrail events ─────────────────────────────────────────────────
    # These fire when a task has a string-based or LLM-powered guardrail.
    # The agent field is populated from the current task's agent role
    # (carried by the event where available; the UI uses _current_agent
    # as fallback since guardrail events are always nested inside a task).

    {"kind": "guardrail_start",
     "agent":         str,   ← agent role running the guarded task
     "guardrail":     str,   ← short description / repr of the guardrail
     "retry_count":   int}   ← 0 on first attempt, increments on retry

    {"kind": "guardrail_done",
     "agent":         str,
     "guardrail":     str,
     "retry_count":   int,
     "success":       bool,  ← True = output passed validation
     "error":         str}   ← validation failure message (empty on success)

    {"kind": "guardrail_fail",
     "agent":         str,
     "guardrail":     str,
     "retry_count":   int,
     "error":         str}   ← hard failure (exception, not just invalid output)
    # ─────────────────────────────────────────────────────────────────────

    {"kind": "feedback_needed",
     "flow_id":       str,        ← unique execution ID for resume()
     "flow_name":     str,
     "method":        str,
     "message":       str,        ← prompt shown to the user
     "outcomes":      list[str],  ← optional routing outcomes (may be empty)
     "current_state": any}        ← flow state snapshot at pause time

    {"kind": "feedback_received", "feedback": str, "outcome": str}

    {"kind": "done"}   ← terminal signal sent by run_flow() thread
    """

    class UIListener(BaseEventListener):
        def __init__(self):
            super().__init__()

        def setup_listeners(self, crewai_event_bus):

            # ── Flow lifecycle ──────────────────────────────────────────────

            @crewai_event_bus.on(FlowStartedEvent)
            def on_flow_start(source, event):
                event_queue.put({
                    "kind": "flow_start",
                    "flow": getattr(event, "flow_name", "") or "",
                })

            @crewai_event_bus.on(FlowFinishedEvent)
            def on_flow_done(source, event):
                event_queue.put({
                    "kind": "flow_done",
                    "flow": getattr(event, "flow_name", "") or "",
                })

            # ── Flow method steps (@start / @listen) ────────────────────────

            @crewai_event_bus.on(MethodExecutionStartedEvent)
            def on_method_start(source, event):
                event_queue.put({
                    "kind":   "method_start",
                    "method": getattr(event, "method_name", "") or "",
                })

            @crewai_event_bus.on(MethodExecutionFinishedEvent)
            def on_method_done(source, event):
                event_queue.put({
                    "kind":   "method_done",
                    "method": getattr(event, "method_name", "") or "",
                })

            @crewai_event_bus.on(MethodExecutionFailedEvent)
            def on_method_error(source, event):
                event_queue.put({
                    "kind":   "method_error",
                    "method": getattr(event, "method_name", "") or "",
                    "error":  str(getattr(event, "error", "") or ""),
                })

            # ── Human feedback pause (@human_feedback decorator) ─────────────

            @crewai_event_bus.on(HumanFeedbackRequestedEvent)
            def on_feedback_requested(source, event):
                event_queue.put({
                    "kind":          "feedback_needed",
                    "flow_id":       str(getattr(event, "flow_id",       "") or ""),
                    "flow_name":     str(getattr(event, "flow_name",     "") or ""),
                    "method":        str(getattr(event, "method_name",   "") or ""),
                    "message":       str(getattr(event, "message",       "") or ""),
                    "outcomes":      list(getattr(event, "outcomes",     []) or []),
                    "current_state": getattr(event, "current_state", None),
                })

            # ── Crew lifecycle ───────────────────────────────────────────────

            @crewai_event_bus.on(CrewKickoffStartedEvent)
            def on_crew_start(source, event):
                event_queue.put({"kind": "crew_start"})

            @crewai_event_bus.on(CrewKickoffCompletedEvent)
            def on_crew_done(source, event):
                output = getattr(event, "output", None)
                raw = ""
                if output:
                    raw = getattr(output, "raw", None) or str(output)
                event_queue.put({"kind": "crew_done", "output": raw})

            # ── Agent logs (full reasoning / answer blocks) ──────────────────

            @crewai_event_bus.on(AgentLogsStartedEvent)
            def on_agent_log_start(source, event):
                agent = getattr(event, "agent_role", "") or ""
                desc  = getattr(event, "task_description", "") or ""
                event_queue.put({
                    "kind":        "task_start",
                    "agent":       str(agent).strip(),
                    "description": desc[:200],
                })

            @crewai_event_bus.on(AgentLogsExecutionEvent)
            def on_agent_log(source, event):
                agent = getattr(event, "agent_role", "") or ""
                text  = getattr(event, "formatted_answer", "") or ""
                event_queue.put({
                    "kind":  "agent_log",
                    "agent": str(agent).strip(),
                    "text":  str(text),
                })

            # ── Token streaming ──────────────────────────────────────────────

            @crewai_event_bus.on(LLMStreamChunkEvent)
            def on_token(source, event):
                chunk = getattr(event, "chunk", "") or ""
                agent = (
                    getattr(event, "agent_role", None)
                    or getattr(event, "from_agent", None)
                    or ""
                )
                if chunk:
                    event_queue.put({
                        "kind":  "token",
                        "agent": str(agent).strip(),
                        "chunk": str(chunk),
                    })

            # ── Guardrail events ─────────────────────────────────────────────
            # All three events share the same helper to extract the guardrail
            # name: we truncate the repr of the guardrail object so the UI
            # stays readable regardless of how verbose the guardrail's __repr__
            # is.  The agent role is carried directly on the event where
            # available (crewai attaches it when it can); the UI falls back to
            # the currently-active agent block when the field is absent.

            def _guardrail_name(event) -> str:
                raw = getattr(event, "guardrail", None)
                if raw is None:
                    return "guardrail"
                s = str(raw)
                return (s[:60] + "…") if len(s) > 60 else s

            def _guardrail_agent(event) -> str:
                return str(
                    getattr(event, "agent_role", None)
                    or getattr(event, "agent", None)
                    or ""
                ).strip()

            @crewai_event_bus.on(LLMGuardrailStartedEvent)
            def on_guardrail_start(source, event):
                event_queue.put({
                    "kind":        "guardrail_start",
                    "agent":       _guardrail_agent(event),
                    "guardrail":   _guardrail_name(event),
                    "retry_count": int(getattr(event, "retry_count", 0) or 0),
                })

            @crewai_event_bus.on(LLMGuardrailCompletedEvent)
            def on_guardrail_done(source, event):
                event_queue.put({
                    "kind":        "guardrail_done",
                    "agent":       _guardrail_agent(event),
                    "guardrail":   _guardrail_name(event),
                    "retry_count": int(getattr(event, "retry_count", 0) or 0),
                    "success":     bool(getattr(event, "success", False)),
                    "error":       str(getattr(event, "error", "") or ""),
                })

            '''@crewai_event_bus.on(LLMGuardrailFailedEvent)
            def on_guardrail_fail(source, event):
                event_queue.put({
                    "kind":        "guardrail_fail",
                    "agent":       _guardrail_agent(event),
                    "guardrail":   _guardrail_name(event),
                    "retry_count": int(getattr(event, "retry_count", 0) or 0),
                    "error":       str(getattr(event, "error", "") or ""),
                })'''

            # ── Tool usage ───────────────────────────────────────────────────

            @crewai_event_bus.on(ToolUsageStartedEvent)
            def on_tool_start(source, event):
                agent = getattr(event, "agent_role", None) or getattr(event, "agent", "") or ""
                tool  = getattr(event, "tool_name",  None) or getattr(event, "tool",  "") or ""
                inp   = (
                    getattr(event, "tool_input", None)
                    or getattr(event, "tool_args", None)
                    or getattr(event, "input", "")
                    or ""
                )
                event_queue.put({
                    "kind":  "tool_start",
                    "agent": str(agent).strip(),
                    "tool":  str(tool),
                    "input": str(inp),
                })

            @crewai_event_bus.on(ToolUsageFinishedEvent)
            def on_tool_done(source, event):
                agent  = getattr(event, "agent_role", None) or getattr(event, "agent",  "") or ""
                tool   = getattr(event, "tool_name",  None) or getattr(event, "tool",   "") or ""
                output = getattr(event, "output",     None) or getattr(event, "result", "") or ""
                event_queue.put({
                    "kind":   "tool_done",
                    "agent":  str(agent).strip(),
                    "tool":   str(tool),
                    "output": _sanitize_tool_output_for_ui(str(output)),
                })

            @crewai_event_bus.on(ToolUsageErrorEvent)
            def on_tool_error(source, event):
                agent = getattr(event, "agent_role", None) or getattr(event, "agent", "") or ""
                event_queue.put({
                    "kind":  "tool_error",
                    "agent": str(agent).strip(),
                    "error": str(getattr(event, "error", "") or ""),
                })

            # ── Task completion ──────────────────────────────────────────────

            @crewai_event_bus.on(TaskCompletedEvent)
            def on_task_done(source, event):
                agent  = getattr(event, "agent_role", "") or ""
                output = getattr(event, "output", None)
                raw    = ""
                if output:
                    raw = getattr(output, "raw", None) or str(output)
                event_queue.put({
                    "kind":   "task_done",
                    "agent":  str(agent).strip(),
                    "output": raw,
                })

            @crewai_event_bus.on(TaskFailedEvent)
            def on_task_fail(source, event):
                event_queue.put({"kind": "task_fail"})

            # ── Human feedback received ──────────────────────────────────────

            @crewai_event_bus.on(HumanFeedbackReceivedEvent)
            def on_feedback_received(source, event):
                feedback = getattr(event, "feedback", "") or ""
                outcome  = getattr(event, "outcome",  "") or ""
                event_queue.put({
                    "kind":     "feedback_received",
                    "feedback": str(feedback),
                    "outcome":  str(outcome),
                })

    return UIListener()