"""
execution_audit.py
──────────────────
Structured, machine-readable audit of every flow execution: the inputs
and outputs of every crew kickoff, every tool call and every LLM call.
Lives next to the human-readable audit (audit_log.py's run.txt +
uploads/) in the same run folder, but in its own execution/ subfolder,
so the uploads retention in cleanup_user_uploads never touches it:

    AUDIT_LOG_ROOT/<username>/<run_id>/
      run.txt                          (audit_log.py — human readable)
      uploads/                         (audit_log.py — pruned by retention)
      execution/
        run_meta.json                  run id, user id, system id, flow id, status
        interface_initial/iter_01/     one folder per HITL iteration of the goal rewrite
          record.json                    kickoff inputs + pydantic output
          llm_calls.json                 every rendered LLM call (CrewAI wrappers included)
        orchestrator/iter_01/          one folder per HITL iteration of the plan
          record.json, llm_calls.json
        approved.json                  goal + plan the user approved (what execute_plan ran)
        steps/01_query_agent/          one folder per executed plan step
          record.json                    kickoff inputs + output of that crew
          tool_calls.json                one entry per hop: proposed args, executed args, observation
          llm_calls.json
        final_interface/
          record.json, llm_calls.json
        unscoped_llm_calls.json        LLM calls outside any stage (e.g. @human_feedback outcome collapse)
        episode.json                   consolidated view, written only when the run completes

The folder layout is what says which stage/agent/iteration a record
belongs to; the records themselves only carry CrewAI fingerprints
(crew / agent / task uuids) to tie tool and LLM calls back to the crew
kickoff that produced them.

Everything is append-only / write-once per stage, and every counter
(iteration numbers, hop numbers) is derived from what is already on
disk, so a flow paused on @human_feedback and resumed in a NEW process
(flow_process._worker_resume) keeps writing into the same folder
without clobbering anything. The run folder is keyed off
state["run_id"] (set by app.py through kickoff inputs, restored by
Agentic_Flow.from_pending on resume).

What gets captured, and from where:
  - stage records (inputs/outputs)  → main.py wraps each kickoff_crew call
                                       in `with execution_audit.stage(...)`
  - tool calls                      → before/after tool-call hooks
                                       (register_pre_hooks / register_post_hooks)
  - LLM calls                       → LLMCallCompletedEvent on the event bus
                                       (register_post_hooks), routed to the stage
                                       by agent/task fingerprint

Tool-call hook ORDER matters, and flow_process.py relies on it:
  - register_pre_hooks() must run BEFORE any other before-hook, so
    proposed_args is exactly what the model emitted (before user_id
    injection or the HITL gates rewrite the input).
  - register_post_hooks() must run AFTER every other after-hook, so
    observation is exactly what the model saw next (after e.g. the
    m0009_1 hook has stripped overlay images).
A call whose before-hook chain blocked it (HITL rejection) never
reaches the after-hooks; it's flushed as status="blocked" on the next
call or when the stage ends.

Every write is best-effort: an audit failure prints and is swallowed,
it never breaks the flow.
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from audit_log import AUDIT_LOG_ROOT, make_run_id

EXECUTION_DIRNAME = "execution"

# LLM calls carry the full message history on every hop, which is what
# makes them useful (exact rendered prompt) but also what makes them big.
CAPTURE_LLM_CALLS = os.environ.get("AUDIT_LLM_CALLS", "1") != "0"

_B64_RUN = re.compile(r"(?:data:[\w/+.-]+;base64,)?[A-Za-z0-9+/]{2000,}={0,2}")
_B64_KEY_HINTS = ("base64", "b64", "image_bytes")

_lock = threading.RLock()

# Process-local "where am I" context. The flow runs stages strictly one
# after another inside one process, so a single slot is enough.
_ctx: dict = {"run_dir": None, "stage_dir": None}
_pending_tool_calls: list[dict] = []
# agent/task .id → (stage folder, fingerprint). LLM events are dispatched
# on the event bus's thread pool, possibly after the stage already
# closed, so they're routed by who emitted them rather than by _ctx. The
# events only carry task_id/agent_id (the objects themselves are dropped),
# hence the id → fingerprint lookup.
_stage_by_component_id: dict[str, tuple[Path, str | None]] = {}
_hooks_registered = {"pre": False, "post": False}


# ────────────────────────────────────────────────────────────────────────────
# Serialization helpers
# ────────────────────────────────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def _default(obj):
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()
        except Exception:
            pass
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    if isinstance(obj, Path):
        return str(obj)
    return repr(obj)


def _strip_base64(value, key: str = ""):
    """Recursively replaces base64 blobs with a size marker."""
    if isinstance(value, dict):
        return {k: _strip_base64(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strip_base64(v, key) for v in value]
    if isinstance(value, str):
        if any(h in key.lower() for h in _B64_KEY_HINTS) and len(value) > 256:
            return f"<base64 stripped: {len(value)} chars>"
        if len(value) >= 2000:
            return _B64_RUN.sub(lambda m: f"<base64 stripped: {len(m.group(0))} chars>", value)
    return value


def _sanitize(value):
    """JSON-safe, base64-free deep copy of an arbitrary value."""
    try:
        plain = json.loads(json.dumps(value, default=_default, ensure_ascii=False))
    except Exception:
        plain = repr(value)
    return _strip_base64(plain)


def _sanitize_observation(result) -> str | None:
    """Tool results are strings the model reads; keep them strings, just base64-free."""
    if result is None:
        return None
    if not isinstance(result, str):
        result = json.dumps(_sanitize(result), ensure_ascii=False)
    stripped = result.strip()
    if stripped[:1] in "{[":
        try:
            return json.dumps(_strip_base64(json.loads(stripped)), ensure_ascii=False)
        except Exception:
            pass
    return _strip_base64(result)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _read_json_list(path: Path) -> list:
    data = _read_json(path, default=[])
    return data if isinstance(data, list) else []


def _append_json_list(path: Path, obj: dict, counter_key: str) -> None:
    """Appends obj to the JSON array in path, numbering it 1-based under counter_key."""
    items = _read_json_list(path)
    obj[counter_key] = len(items) + 1
    items.append(obj)
    _write_json(path, items)


# ────────────────────────────────────────────────────────────────────────────
# CrewAI fingerprints
# ────────────────────────────────────────────────────────────────────────────

def _fp(obj) -> str | None:
    """uuid_str of a CrewAI component's fingerprint (Crew, Agent, Task)."""
    if obj is None:
        return None
    try:
        return obj.fingerprint.uuid_str
    except Exception:
        return None


def _crew_fingerprints(crew) -> dict:
    return {
        "crew": _fp(crew),
        "agents": [_fp(a) for a in getattr(crew, "agents", None) or []],
        "tasks": [_fp(t) for t in getattr(crew, "tasks", None) or []],
    }


def _call_fingerprints(context) -> dict:
    """Crew/agent/task fingerprints of whoever triggered a tool or LLM call."""
    return {
        "crew": _fp(getattr(context, "crew", None)),
        "agent": _fp(getattr(context, "agent", None)),
        "task": _fp(getattr(context, "task", None)),
    }


# ────────────────────────────────────────────────────────────────────────────
# Run folder
# ────────────────────────────────────────────────────────────────────────────

def _username(state) -> str:
    return state.get("username") or state.get("user_id") or "unknown"


def run_dir_for(state) -> Path:
    """
    execution/ folder of the current run. Falls back to a locally minted
    id (kept on state so a resume reuses it) when the flow was started
    without run_id, e.g. main.kickoff() outside the Streamlit app.
    """
    run_id = state.get("run_id")
    if not run_id:
        run_id = state.get("audit_run_id")
        if not run_id:
            run_id = make_run_id(_username(state), time.time())
            state["audit_run_id"] = run_id
    return Path(AUDIT_LOG_ROOT) / _username(state) / str(run_id) / EXECUTION_DIRNAME


def _touch_run_meta(run_dir: Path, state, **updates) -> None:
    meta_path = run_dir / "run_meta.json"
    meta = _read_json(meta_path, default=None) or {
        "run_id": run_dir.parent.name,
        "username": _username(state),
        "user_id": _username(state),
        "system_id": os.environ.get("MCP_SYSTEM_ID", ""),
        "flow_id": state.get("id"),
        "created_at": _now_iso(),
        "status": "running",
    }
    meta.setdefault("user_id", _username(state))
    meta.setdefault("system_id", os.environ.get("MCP_SYSTEM_ID", ""))
    meta.update(updates)
    meta["updated_at"] = _now_iso()
    _write_json(meta_path, meta)


# ────────────────────────────────────────────────────────────────────────────
# Stage records (called from main.py)
# ────────────────────────────────────────────────────────────────────────────

def _crew_output_to_dict(result) -> dict:
    if result is None:
        return {}
    out = {}
    pyd = getattr(result, "pydantic", None)
    out["pydantic"] = _sanitize(pyd.model_dump()) if pyd is not None else None
    tasks = []
    for t in getattr(result, "tasks_output", None) or []:
        tp = getattr(t, "pydantic", None)
        tasks.append({
            "name": getattr(t, "name", None),
            "description": getattr(t, "description", None),
            "expected_output": getattr(t, "expected_output", None),
            "pydantic": _sanitize(tp.model_dump()) if tp is not None else None,
        })
    out["tasks_output"] = tasks
    return out


class _StageHandle:
    def __init__(self):
        self.result = None
        self.extra: dict = {}

    def set_result(self, crew_output, **extra) -> None:
        self.result = crew_output
        self.extra.update(extra)


def _next_iter_dir(base: Path) -> Path:
    n = len([p for p in base.glob("iter_*") if p.is_dir()]) + 1 if base.is_dir() else 1
    return base / f"iter_{n:02d}"


@contextmanager
def stage(state, name: str, inputs: dict, crew=None, step_index: int | None = None, agent: str | None = None):
    """
    Wraps one kickoff_crew call. name is "interface_initial",
    "orchestrator", "step" or "final_interface" and, together with
    step_index/agent for steps, only decides the folder the record goes
    to. Tool and LLM calls fired while inside the block are written to
    that same folder.

        crew = Orchestrator().crew()
        with execution_audit.stage(self.state, "orchestrator", plan_inputs, crew) as audit:
            plan = kickoff_crew(crew, inputs=plan_inputs)
            audit.set_result(plan)
    """
    handle = _StageHandle()
    stage_dir = None
    record: dict = {}
    try:
        with _lock:
            run_dir = run_dir_for(state)
            if name == "step":
                stage_dir = run_dir / "steps" / f"{int(step_index):02d}_{agent}"
            elif name == "final_interface":
                stage_dir = run_dir / "final_interface"
            else:
                stage_dir = _next_iter_dir(run_dir / name)
            stage_dir.mkdir(parents=True, exist_ok=True)
            _touch_run_meta(run_dir, state)

            fingerprints = _crew_fingerprints(crew)
            agent_ids = [fp for fp in (fingerprints.get("agents") or []) if fp]
            for component in (getattr(crew, "agents", None) or []) + (getattr(crew, "tasks", None) or []):
                component_id = getattr(component, "id", None)
                if component_id is not None:
                    _stage_by_component_id[str(component_id)] = (stage_dir, _fp(component))
            record = {
                "run_id": run_dir.parent.name,
                "user_id": _username(state),
                "agent_id": agent_ids[0] if agent_ids else "",
                "system_id": os.environ.get("MCP_SYSTEM_ID", ""),
                "fingerprints": fingerprints,
                "started_at": _now_iso(),
                "inputs": _sanitize(inputs),
            }
            _ctx.update(run_dir=run_dir, stage_dir=stage_dir)
            _pending_tool_calls.clear()
    except Exception as exc:
        print(f"[execution_audit] stage open error ({name}): {exc}")

    t0 = time.time()
    status, error = "ok", None
    try:
        yield handle
    except BaseException as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            with _lock:
                _flush_blocked_tool_calls()
                if stage_dir is not None:
                    record.update({
                        "finished_at": _now_iso(),
                        "duration_s": round(time.time() - t0, 3),
                        "status": status,
                        "error": error,
                        "output": _crew_output_to_dict(handle.result),
                        "extra": _sanitize(handle.extra),
                        "n_tool_calls": len(_read_json_list(stage_dir / "tool_calls.json")),
                    })
                    _write_json(stage_dir / "record.json", record)
                _ctx.update(stage_dir=None)
        except Exception as exc:
            print(f"[execution_audit] stage close error ({name}): {exc}")


def log_approved(state) -> None:
    """Goal + plan the user signed off on — the plan execute_plan actually runs."""
    try:
        with _lock:
            run_dir = run_dir_for(state)
            _write_json(run_dir / "approved.json", {
                "approved_at": _now_iso(),
                "user_goal": state.get("user_goal"),
                "goal": state.get("goal"),
                "plan": _sanitize(state.get("plan")),
                "plan_text": state.get("plan_text"),
            })
    except Exception as exc:
        print(f"[execution_audit] approved write error: {exc}")


def finalize(state, status: str = "complete") -> None:
    """
    Consolidates the run into execution/episode.json (inputs, outputs and
    tool hops of every stage; LLM calls stay in their own files and are
    only referenced by path). Only complete runs get an episode.json, so
    consumers can glob for it to pick usable episodes.
    """
    try:
        with _lock:
            run_dir = run_dir_for(state)

            def _iters(stage_name):
                base = run_dir / stage_name
                return [
                    _read_json(d / "record.json")
                    for d in sorted(p for p in base.glob("iter_*") if p.is_dir())
                ] if base.is_dir() else []

            steps = []
            steps_dir = run_dir / "steps"
            if steps_dir.is_dir():
                for d in sorted(p for p in steps_dir.iterdir() if p.is_dir()):
                    rec = _read_json(d / "record.json", default={}) or {}
                    rec["tool_calls"] = _read_json_list(d / "tool_calls.json")
                    rec["llm_calls_file"] = str((d / "llm_calls.json").relative_to(run_dir))
                    steps.append(rec)

            _touch_run_meta(run_dir, state, status=status, finished_at=_now_iso())
            _write_json(run_dir / "episode.json", {
                "run_meta": _read_json(run_dir / "run_meta.json"),
                "interface_initial": _iters("interface_initial"),
                "orchestrator": _iters("orchestrator"),
                "approved": _read_json(run_dir / "approved.json"),
                "steps": steps,
                "final_interface": _read_json(run_dir / "final_interface" / "record.json"),
            })
    except Exception as exc:
        print(f"[execution_audit] finalize error: {exc}")


# ────────────────────────────────────────────────────────────────────────────
# CrewAI hooks (registered in flow_process.py workers / main.kickoff)
# ────────────────────────────────────────────────────────────────────────────

def _flush_blocked_tool_calls() -> None:
    """Calls that went through the pre-hook but never reached the post-hook."""
    while _pending_tool_calls:
        entry = _pending_tool_calls.pop(0)
        entry.update(status="blocked", observation=None, finished_at=_now_iso())
        _write_tool_call(entry)


def _write_tool_call(entry: dict) -> None:
    stage_dir = entry.pop("_stage_dir", None)
    entry.pop("_t0", None)
    if stage_dir is None:
        return
    _append_json_list(stage_dir / "tool_calls.json", entry, "hop")


def _pre_tool_call(context):
    try:
        with _lock:
            _flush_blocked_tool_calls()
            _pending_tool_calls.append({
                "_stage_dir": _ctx["stage_dir"],
                "fingerprints": _call_fingerprints(context),
                "tool_name": context.tool_name,
                "proposed_args": _sanitize(copy.deepcopy(context.tool_input or {})),
                "started_at": _now_iso(),
                "_t0": time.time(),
            })
    except Exception as exc:
        print(f"[execution_audit] pre-tool hook error: {exc}")
    return None


def _post_tool_call(context):
    try:
        with _lock:
            entry = None
            for i in range(len(_pending_tool_calls) - 1, -1, -1):
                if _pending_tool_calls[i]["tool_name"] == context.tool_name:
                    entry = _pending_tool_calls.pop(i)
                    break
            if entry is None:
                entry = {
                    "_stage_dir": _ctx["stage_dir"],
                    "fingerprints": _call_fingerprints(context),
                    "tool_name": context.tool_name,
                    "proposed_args": None,
                    "started_at": None,
                }
            t0 = entry.pop("_t0", None)
            entry.update(
                status="ok",
                executed_args=_sanitize(context.tool_input or {}),
                observation=_sanitize_observation(getattr(context, "tool_result", None)),
                finished_at=_now_iso(),
                duration_s=round(time.time() - t0, 3) if t0 else None,
            )
            _write_tool_call(entry)
    except Exception as exc:
        print(f"[execution_audit] post-tool hook error: {exc}")
    return None


def _on_llm_call_completed(source, event):
    try:
        with _lock:
            task_entry = _stage_by_component_id.get(str(getattr(event, "task_id", None)))
            agent_entry = _stage_by_component_id.get(str(getattr(event, "agent_id", None)))
            fingerprints = {
                "agent": agent_entry[1] if agent_entry else None,
                "task": task_entry[1] if task_entry else None,
            }
            stage_dir = (task_entry or agent_entry or (None,))[0]
            if stage_dir is not None:
                path = stage_dir / "llm_calls.json"
            elif _ctx["run_dir"] is not None:
                path = _ctx["run_dir"] / "unscoped_llm_calls.json"
            else:
                return
            _append_json_list(path, {
                "call": None,
                "fingerprints": fingerprints,
                "model": getattr(event, "model", None),
                "messages": _sanitize(getattr(event, "messages", None)),
                "response": _sanitize(getattr(event, "response", None)),
                "finish_reason": getattr(event, "finish_reason", None),
                "usage": _sanitize(getattr(event, "usage", None)),
                "at": _now_iso(),
            }, "call")
    except Exception as exc:
        print(f"[execution_audit] llm event error: {exc}")


def register_pre_hooks() -> None:
    """Call right after clear_before_tool_call_hooks(), before any other before-hook."""
    if _hooks_registered["pre"]:
        return
    from crewai.hooks import register_before_tool_call_hook
    register_before_tool_call_hook(_pre_tool_call)
    _hooks_registered["pre"] = True


def register_post_hooks() -> None:
    """
    Call after every other after-tool hook has been registered.

    LLM calls are captured from the event bus, not with
    register_after_llm_call_hook: in crewai 1.14.7, having ANY after-LLM
    hook registered makes the executor str() the response, which turns
    native tool calls into a plain-text "final answer" and the tool
    never runs.
    """
    if _hooks_registered["post"]:
        return
    from crewai.hooks import register_after_tool_call_hook
    register_after_tool_call_hook(_post_tool_call)
    if CAPTURE_LLM_CALLS:
        from crewai.events import crewai_event_bus
        from crewai.events.types.llm_events import LLMCallCompletedEvent
        crewai_event_bus.on(LLMCallCompletedEvent)(_on_llm_call_completed)
    _hooks_registered["post"] = True
