# lifecycle_log.py
"""
Append-only audit log. One JSON object per line, same field order as
pacs-proxy and pacs-auth:

    {"time": "2026-10-07T15:39:00Z", "service": "information-mcp", "event": "file_read", "outcome": "ok", "user_id": "alice", "run_id": "alice_20261007_153900", "agent_id": "...", "system_id": "thesis", "study_uid": "1.2.3"}

time is UTC. A blank caller id is written as MISSING.
"""

import json
import os
import time

LIFECYCLE_LOG_PATH = "/information_mcp/lifecycle.log"
SERVICE = "information-mcp"


def _present(value, blank: str = "MISSING") -> str:
    text = "" if value is None else str(value).strip()
    if text in {"", "None", "..."}:
        return blank
    return text


def _outcome(event: str, extra: dict) -> str:
    explicit = extra.pop("outcome", None)
    if explicit:
        return str(explicit)
    reason = str(extra.get("reason") or "")
    if event.endswith("_failure") or reason in {"lookup_failed", "save_failed", "no_files"}:
        return "error"
    if reason.startswith("missing"):
        return "denied"
    return "ok"


def format_audit_line(
    service: str,
    event: str,
    outcome: str,
    user_id,
    run_id,
    agent_id,
    system_id,
    *,
    blank: str = "MISSING",
    **fields,
) -> str:
    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "service": service,
        "event": event,
        "outcome": outcome,
        "user_id": _present(user_id, blank),
        "run_id": _present(run_id, blank),
        "agent_id": _present(agent_id, blank),
        "system_id": _present(system_id, blank),
    }
    for key, value in fields.items():
        if key in record or value is None:
            continue
        if isinstance(value, (int, float, bool, list, dict)):
            record[key] = value
        else:
            record[key] = str(value)
    return json.dumps(record, ensure_ascii=False, separators=(", ", ": "), default=str)


def log_event(
    event: str,
    study_uid: str,
    *,
    user_id: str,
    run_id: str,
    agent_id: str,
    system_id: str,
    **extra,
) -> None:
    """user_id, run_id, agent_id and system_id are written on every line."""
    os.makedirs(os.path.dirname(LIFECYCLE_LOG_PATH), exist_ok=True)
    outcome = _outcome(event, extra)
    line = format_audit_line(
        SERVICE,
        event,
        outcome,
        user_id,
        run_id,
        agent_id,
        system_id,
        study_uid=study_uid,
        **extra,
    )
    with open(LIFECYCLE_LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


_CALLER_KEYS = ("user_id", "run_id", "agent_id", "system_id")
_PLACEHOLDER_IDS = {"", "None", "...", "MISSING", "UNKNOWN"}


def require_caller(event: str, study_uid: str, *, user_id, run_id, agent_id, system_id) -> None:
    """Refuse the call unless user_id, run_id, agent_id, and system_id are all present."""
    values = {
        "user_id": user_id,
        "run_id": run_id,
        "agent_id": agent_id,
        "system_id": system_id,
    }
    for key in _CALLER_KEYS:
        text = "" if values[key] is None else str(values[key]).strip()
        if text not in _PLACEHOLDER_IDS:
            continue
        log_event(
            event,
            study_uid,
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            system_id=system_id,
            reason=f"missing_{key}",
        )
        raise ValueError(f"{key} is required")
