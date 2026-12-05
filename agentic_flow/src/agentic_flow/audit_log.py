"""
audit_log.py
────────────
Shared, UI-agnostic helpers for the audit trail under AUDIT_LOG_ROOT.

Deliberately has zero Streamlit imports/calls — it needs to be safely
importable both from app.py (the Streamlit parent process) and from
flow_process.py's spawned subprocess, and importing app.py directly
from the subprocess isn't an option since app.py calls
st.set_page_config() and other Streamlit APIs at module level.

Contents:
  - AUDIT_LOG_ROOT, make_run_id      → where a run's folder lives / its name
  - get_run_dir, ensure_run_subdirs  → build a run's folder path and create
                                        its standard uploads/ subfolder up
                                        front (see docstrings)
  - log_upload_event                 → append-only per-user ledger of what
                                        files were uploaded and later deleted
                                        (see docstring)
  - cleanup_user_uploads             → deletes run_dir/uploads/ once that
                                        folder is an hour old; never run.txt
  - format_duration                  → shared by the UI (run labels) and the log text
  - ENTRY_STYLE                      → kind -> (bg_color, accent_color, icon) for
                                        tool/guardrail entries; the single source of
                                        truth for both the HTML UI cards (app.py) and
                                        the plain-text log below, so they can't drift
  - humanize_key, format_value_text,
    prettify_agent_output_text       → plain-text mirror of app.py's HTML prettifier,
                                        used when a task's JSON output goes into run.txt
  - build_run_log_txt                → renders one run as plain text (download button
                                        AND save_run_to_disk both call this)
  - save_run_to_disk                 → writes run.txt to AUDIT_LOG_ROOT/<user>/<run_id>/
"""

import json
import os
import shutil
import threading
import time
from datetime import datetime

AUDIT_LOG_ROOT = os.path.join(os.getcwd(), "audit_logs")  # ← change to wherever you want it stored

# Standard subfolder name inside every run's audit folder
# (AUDIT_LOG_ROOT/<username>/<run_id>/), alongside run.txt:
#   uploads/         staged input files (app.py's stage_uploaded_files)
UPLOADS_DIRNAME = "uploads"


def make_run_id(username: str, start_time: float) -> str:
    """
    Folder name for one run: {username}_{YYYYMMDD_HHMMSS}.
    """
    ts = datetime.fromtimestamp(start_time).strftime("%Y%m%d_%H%M%S")
    return f"{username or 'unknown'}_{ts}"


def get_run_dir(username: str, run_id: str) -> str:
    """
    Path to one run's audit folder: AUDIT_LOG_ROOT/<username>/<run_id>/.
    Centralizes the join app.py (and flow_process.py, if it ever needs
    the same path) would otherwise each build by hand, so they can't
    drift apart if AUDIT_LOG_ROOT or the folder-naming scheme ever
    changes.
    """
    return os.path.join(AUDIT_LOG_ROOT, username or "unknown", run_id)


def ensure_run_subdirs(run_dir: str) -> dict:
    """
    Creates (if missing) and returns the standard subfolder that lives
    inside every run's audit folder, alongside run.txt:

      - uploads/  staged input files.

    Called once per run, right after run_dir itself is created (in
    app.py's _run_execution), so it exists up front no matter which
    process writes into it first. Returns a dict with the path so the
    caller doesn't have to re-derive it.
    """
    uploads_dir = os.path.join(run_dir, UPLOADS_DIRNAME)
    os.makedirs(uploads_dir, exist_ok=True)
    return {"uploads_dir": uploads_dir}


def log_upload_event(username: str, run_id: str, event_type: str, detail: str = ""):
    """
    Append one plain-text line to AUDIT_LOG_ROOT/<username>/file_audit.log
    — a single, ever-growing, append-only ledger of what files existed and
    what happened to them, for that user across all their runs.

    Two event types are written today:
      "UPLOADED" — from app.py's stage_file_audit, right after a run's
                   files are written to run_dir/uploads/. detail lists the
                   total size staged plus each file's name (no per-file
                   sizes — the aggregate is what matters for an audit read).
      "DELETED"  — from cleanup_user_uploads below, when a run's uploads/
                   folder is older than an hour. detail lists the total
                   freed and what was removed —
                   DICOM studies collapsed to one entry per study_uid
                   folder (see cleanup_user_uploads/_scan_uploads), since
                   organize_temp_folder groups instances as
                   study_uid/series_uid/*.dcm and per-instance filenames
                   aren't meaningful at this level; every other file
                   listed individually by name.

    Kept separate from any individual run's run.txt on purpose: a finished
    run.txt is meant to be a closed record of that run's *execution*, and
    should never be edited after the fact — e.g. appending "uploads
    deleted on <date>" days after the run finished would make a
    "completed" audit record mutable, which undermines the point of it
    being a record at all. This file instead tracks "what files existed
    for this user, when, and what happened to them" as its own trail,
    readable start to finish without opening any individual run folder.

    Format (plain text, one event per line):
        2026-09-02 10:15:30 | run=alice_20260902_101530 | UPLOADED | total=2.4MB | files=scan1.dcm, scan2.dcm, notes.txt
        2026-09-09 03:00:00 | run=alice_20260902_101530 | DELETED  | freed=2.4MB | reason=age | files=medical_images/ID_494156fc7d, notes.txt
    """
    user_dir = os.path.join(AUDIT_LOG_ROOT, username or "unknown")
    os.makedirs(user_dir, exist_ok=True)

    
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{ts} | run={run_id} | {event_type}"
    if detail:
        line += f" | {detail}"
    try:
        with open(os.path.join(user_dir, "file_audit.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as exc:
        print(f"[audit_log] file_audit.log write error: {exc}")


def _scan_uploads(path: str):
    """
    One pass over an uploads/ folder, returning (size_mb, entries):

      - size_mb: total size of everything under `path`, including files
        inside DICOM study/series subfolders.
      - entries: what to show in the log line. DICOM studies are
        collapsed to a single entry per study_uid folder
        (uploads/medical_images/<study_uid>/) rather than every
        series/instance file inside it — organize_temp_folder (in
        flow.py) groups instances as study_uid/series_uid/*.dcm, and
        individual instance filenames aren't meaningful at the
        audit-log level. Every other file (text_files/, images/,
        audio/, video/, unknown/, or anything not yet reorganized —
        e.g. at upload time, before organize_temp_folder has run) is
        listed individually by its relative path. No per-file sizes —
        size_mb already carries the aggregate, which is what an audit
        read actually needs.
    """
    medical_images_root = os.path.join(path, "medical_images")
    total_bytes = 0
    entries: list[str] = []

    if os.path.isdir(medical_images_root):
        for study_entry in sorted(os.scandir(medical_images_root), key=lambda e: e.name):
            entries.append(os.path.relpath(study_entry.path, path))
            if study_entry.is_dir():
                for root, _, files in os.walk(study_entry.path):
                    for f in files:
                        fp = os.path.join(root, f)
                        if os.path.isfile(fp):
                            total_bytes += os.path.getsize(fp)
            elif study_entry.is_file():
                total_bytes += study_entry.stat().st_size

    for root, dirs, files in os.walk(path, topdown=True):
        if root == path and "medical_images" in dirs:
            dirs.remove("medical_images")  # already summarized above
        for f in files:
            fp = os.path.join(root, f)
            if os.path.isfile(fp):
                total_bytes += os.path.getsize(fp)
                entries.append(os.path.relpath(fp, path))

    return total_bytes / (1024 ** 2), entries


def cleanup_user_uploads(username: str, current_run_id: str = "",
                          max_age_hours: float = 1):
    """
    Delete one user's uploads/ folders once they are older than
    max_age_hours. run.txt and execution/ are never deleted.

    Age is the uploads/ directory's own mtime. A paused run, a run with
    no run.txt, and the run named by current_run_id are not spared —
    current_run_id is only still accepted so existing callers keep working.

    Called when a flow process finishes, and every minute by
    start_upload_cleanup().
    """
    del current_run_id  # age is the only rule; a live run is not spared
    user_dir = os.path.join(AUDIT_LOG_ROOT, username or "unknown")
    if not os.path.exists(user_dir):
        return

    try:
        candidates = []
        for e in os.scandir(user_dir):
            if not e.is_dir():
                continue
            uploads_dir = os.path.join(e.path, "uploads")
            if os.path.isdir(uploads_dir):
                candidates.append((e.name, uploads_dir))
    except Exception as exc:
        print(f"[audit_log] uploads cleanup scan error: {exc}")
        return

    cutoff = time.time() - (max_age_hours * 3600)
    for run_id, uploads_dir in candidates:
        try:
            if os.path.getmtime(uploads_dir) >= cutoff:
                continue
            size_mb, entries = _scan_uploads(uploads_dir)
            # Every run gets an uploads/ dir from ensure_run_subdirs even
            # when the user sent no files; age cleanup would otherwise log
            # DELETED with freed=0 although nothing was ever staged.
            shutil.rmtree(uploads_dir, ignore_errors=True)
            if size_mb <= 0 and not entries:
                continue
            log_upload_event(
                username, run_id, "DELETED",
                detail=f"freed={size_mb:.1f}MB | reason=age | files={', '.join(entries)}",
            )
        except Exception as exc:
            print(f"[audit_log] uploads cleanup error on {uploads_dir}: {exc}")


_UPLOAD_CLEANUP_INTERVAL_SECONDS = 60
_upload_cleanup_started = False


def cleanup_all_user_uploads(max_age_hours: float = 1) -> None:
    """Run cleanup_user_uploads for every user under AUDIT_LOG_ROOT."""
    if not os.path.isdir(AUDIT_LOG_ROOT):
        return
    try:
        users = [e.name for e in os.scandir(AUDIT_LOG_ROOT) if e.is_dir()]
    except Exception as exc:
        print(f"[audit_log] uploads cleanup user scan error: {exc}")
        return
    for username in users:
        cleanup_user_uploads(username, "", max_age_hours)


def _upload_cleanup_loop() -> None:
    while True:
        try:
            cleanup_all_user_uploads()
        except Exception as exc:
            print(f"[audit_log] uploads cleanup loop error: {exc}")
        time.sleep(_UPLOAD_CLEANUP_INTERVAL_SECONDS)


def start_upload_cleanup() -> None:
    """
    Delete uploads/ folders an hour after they were written, even if no
    later run ever finishes. Safe to call on every Streamlit rerun: the
    thread is started once per process.
    """
    global _upload_cleanup_started
    if _upload_cleanup_started:
        return
    _upload_cleanup_started = True
    threading.Thread(
        target=_upload_cleanup_loop,
        name="upload-cleanup",
        daemon=True,
    ).start()


# ────────────────────────────────────────────────────────────────────────────
# Formatting shared with the UI (app.py imports format_duration, ENTRY_STYLE)
# ────────────────────────────────────────────────────────────────────────────

def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    mins, secs = divmod(seconds, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins:02d}m {secs:02d}s"


# kind -> (bg_color rgba string, accent hex, icon). The single source of
# truth for tool/guardrail entry styling: app.py's HTML cards
# (_build_entries_html) and build_run_log_txt below both read from this
# same dict, so the icons used in the live UI, the "Save Log" download,
# and the auto-saved audit run.txt can never drift out of sync with
# each other.
ENTRY_STYLE = {
    "tool_start":      ("rgba(224,231,255,0.55)", "#6366F1", "🔧"),
    "tool_done":       ("rgba(220,252,231,0.55)", "#16A34A", "✅"),
    "tool_error":      ("rgba(254,226,226,0.55)", "#DC2626", "❌"),
    "guardrail_start": ("rgba(254,243,199,0.55)", "#D97706", "🛡"),
    "guardrail_pass":  ("rgba(220,252,231,0.55)", "#16A34A", "✅"),
    "guardrail_warn":  ("rgba(255,237,213,0.55)", "#EA580C", "⚠️"),
    "guardrail_fail":  ("rgba(254,226,226,0.55)", "#DC2626", "❌"),
    "tool_resumed":    ("rgba(224,231,255,0.55)", "#6366F1", "▶"),
}


def humanize_key(key: str) -> str:
    label = str(key).replace("_", " ").replace("-", " ").strip()
    return label[:1].upper() + label[1:] if label else label


def format_value_text(value, indent: int = 0) -> str:
    """
    Plain-text mirror of app.py's _format_value_html — same recursive
    prettifying (snake_case → Title Case labels, 0–1 floats →
    percentages, nested structures indented) but rendered as indented
    lines instead of HTML, for the saved/downloaded log so it reads
    like the UI card.
    """
    pad = "  " * indent
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        if 0.0 <= value <= 1.0:
            return f"{value * 100:.1f}%"
        return f"{value:.3g}"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        s = value.strip()
        return s if s else "—"
    if isinstance(value, list):
        if not value:
            return "None"
        lines = []
        for i, item in enumerate(value, 1):
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{pad}{i}.")
                lines.append(format_value_text(item, indent + 1))
            else:
                lines.append(f"{pad}{i}. {format_value_text(item, indent)}")
        return "\n".join(lines)
    if isinstance(value, dict):
        if not value:
            return "None"
        lines = []
        for k, v in value.items():
            label = humanize_key(k)
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{pad}{label}:")
                lines.append(format_value_text(v, indent + 1))
            else:
                lines.append(f"{pad}{label}: {format_value_text(v, indent)}")
        return "\n".join(lines)
    return str(value)


def prettify_agent_output_text(raw_text: str):
    """
    Text equivalent of app.py's _prettify_agent_output: parses JSON
    output and renders it readably as indented plain text. Returns None
    if the text isn't JSON, so the caller falls back to the raw text
    as-is (e.g. the flow's final natural-language answer).
    """
    stripped = (raw_text or "").strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        parsed = json.loads(stripped)
    except Exception:
        return None
    if not isinstance(parsed, (dict, list)):
        return None
    try:
        return format_value_text(parsed, indent=0)
    except Exception:
        return None


def _read_json_file(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _load_execution_ids(username: str, run_id: str) -> tuple[dict, list]:
    """
    Session ids from execution/run_meta.json, plus one stage record per
    crew kickoff ordered by started_at. That order matches the agent
    sections in the UI log, including a goal revision that returns to
    the interface after the orchestrator has already run.
    """
    execution_dir = os.path.join(get_run_dir(username, run_id), "execution")
    meta = _read_json_file(os.path.join(execution_dir, "run_meta.json")) or {}
    if not isinstance(meta, dict):
        meta = {}
    if not os.path.isdir(execution_dir):
        return meta, []

    records = []

    def _add(path: str) -> None:
        rec = _read_json_file(path)
        if isinstance(rec, dict):
            records.append(rec)

    for stage in ("interface_initial", "orchestrator"):
        base = os.path.join(execution_dir, stage)
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            if name.startswith("iter_"):
                _add(os.path.join(base, name, "record.json"))

    steps_dir = os.path.join(execution_dir, "steps")
    if os.path.isdir(steps_dir):
        for name in sorted(os.listdir(steps_dir)):
            _add(os.path.join(steps_dir, name, "record.json"))

    _add(os.path.join(execution_dir, "final_interface", "record.json"))
    records.sort(key=lambda rec: rec.get("started_at") or "")
    return meta, records


def _is_feedback_section(agent_name: str) -> bool:
    return "Human Feedback" in agent_name


def _append_fingerprint_lines(lines: list, record: dict) -> None:
    fingerprints = record.get("fingerprints") or {}
    if not isinstance(fingerprints, dict):
        return
    crew = fingerprints.get("crew")
    agents = [item for item in (fingerprints.get("agents") or []) if item]
    tasks = [item for item in (fingerprints.get("tasks") or []) if item]
    if not crew and not agents and not tasks:
        return
    if crew:
        lines.append(f"  Crew:  {crew}")
    if len(agents) == 1:
        lines.append(f"  Agent: {agents[0]}")
    elif agents:
        lines.append("  Agents:")
        for index, agent_id in enumerate(agents, 1):
            lines.append(f"    {index}. {agent_id}")
    if len(tasks) == 1:
        lines.append(f"  Task:  {tasks[0]}")
    elif tasks:
        lines.append("  Tasks:")
        for index, task_id in enumerate(tasks, 1):
            lines.append(f"    {index}. {task_id}")
    lines.append("")


def build_run_log_txt(run: dict) -> str:
    """
    Renders a run as plain text, styled to mirror the execution panel's
    UI cards as closely as text allows: boxed header, one section per
    agent with a 🤖 label, JSON output prettified the same way the UI's
    render_agent_block() does on screen, and tool/guardrail entries
    using the icons from ENTRY_STYLE above (kept in sync with the UI
    automatically since both read from the same dict).

    When the run carries run_id and username, the header shows run id,
    user id, system id and flow id, and each crew section shows the
    CrewAI fingerprints for that kickoff, read from execution/.

    Used by both save_run_to_disk() (auto-saved audit copy) and
    app.py's "Save Log" download button, so the two are always
    identical in content.
    """
    lines = []
    label      = run.get("label", "Run")
    start_time = run.get("start_time")
    end_time   = run.get("end_time")
    error      = run.get("error")
    run_id     = run.get("run_id")
    username   = run.get("username")
    meta, stage_records = ({}, [])
    if run_id and username:
        meta, stage_records = _load_execution_ids(username, run_id)
    user_id = meta.get("user_id") or meta.get("username") or username or "MISSING"
    system_id = meta.get("system_id") or os.environ.get("MCP_SYSTEM_ID") or "MISSING"
    flow_id = meta.get("flow_id") or "MISSING"
    header_run_id = meta.get("run_id") or run_id or "MISSING"

    lines.append("┏" + "━" * 58 + "┓")
    lines.append(f"  {label}")
    lines.append(f"  Run id:    {header_run_id}")
    lines.append(f"  User id:   {user_id}")
    lines.append(f"  System id: {system_id}")
    lines.append(f"  Flow id:   {flow_id}")
    if start_time:
        lines.append(f"  Started:  {datetime.fromtimestamp(start_time).strftime('%Y-%m-%d %H:%M:%S')}")
    if end_time:
        lines.append(f"  Finished: {datetime.fromtimestamp(end_time).strftime('%Y-%m-%d %H:%M:%S')}")
        if start_time:
            lines.append(f"  Duration: {format_duration(end_time - start_time)}")
    lines.append(f"  Status:   {'❌ ERROR' if error else '✅ OK'}")
    lines.append("┗" + "━" * 58 + "┛")
    lines.append("")

    stage_index = 0
    for agent_name, data in run.get("agents", []):
        text    = data.get("text", "")    if isinstance(data, dict) else data
        entries = data.get("entries", []) if isinstance(data, dict) else []

        lines.append(f"🤖 {agent_name}")
        lines.append("─" * 60)
        if not _is_feedback_section(str(agent_name)) and stage_index < len(stage_records):
            _append_fingerprint_lines(lines, stage_records[stage_index])
            stage_index += 1

        pretty = prettify_agent_output_text(text) if text else None
        if pretty is not None:
            lines.append(pretty)
        elif text:
            lines.append(text.strip())
        else:
            lines.append("(no output)")

        if entries:
            lines.append("")
            for e in entries:
                kind  = e.get("kind", "info")
                title = e.get("title", "")
                body  = e.get("body", "")
                _, _, icon = ENTRY_STYLE.get(kind, ("", "", "ℹ"))
                lines.append(f"  {icon} {title}")
                for bline in body.splitlines():
                    lines.append(f"      {bline}")

        lines.append("")
        lines.append("")

    if error:
        lines.append("┏" + "━" * 58 + "┓")
        lines.append("  ❌ ERROR")
        lines.append("┗" + "━" * 58 + "┛")
        lines.append(error.get("message", ""))
        lines.append("")
        lines.append("Traceback:")
        lines.append(error.get("trace", ""))

    return "\n".join(lines)


def save_run_to_disk(username: str, run: dict, run_id: str):
    """
    Persist one finished run's readable log under
    AUDIT_LOG_ROOT/<username>/<run_id>/run.txt, independent of whether
    the user ever clicks 'Save Log'. Same content the download button
    produces — see build_run_log_txt(). Uploaded files for this same run
    already live alongside it, in AUDIT_LOG_ROOT/<username>/<run_id>/uploads/
    (staged by app.py's stage_file_audit at the start of the run).
    """
    run_dir = os.path.join(AUDIT_LOG_ROOT, username or "unknown", run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run.txt"), "w", encoding="utf-8") as f:
        f.write(build_run_log_txt(run))