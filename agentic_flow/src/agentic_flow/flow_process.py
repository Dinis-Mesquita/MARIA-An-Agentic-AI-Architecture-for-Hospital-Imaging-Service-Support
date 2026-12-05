"""
flow_process.py
───────────────
Runs Agentic_Flow in an isolated child process and streams events back
to the parent via a multiprocessing.Queue.

The child process is intentionally thin: it imports only what it needs,
runs the flow, puts events on the queue, and exits.  All UI state lives
in the parent (Streamlit) process.

Public API
──────────
    start_flow_process(user_goal, temp_dir, event_queue, response_queue, user_id, run_id, max_seconds=...)  → Process
    resume_flow_process(flow_id, feedback, event_queue, response_queue, user_id, run_id, max_seconds=...)  → Process

Queues
──────
    event_queue    child → parent   flow events (task_start, tool_done, feedback_needed, ...)
    response_queue parent → child   human responses (study selection, clinical context, ...)

    response_queue is needed by both workers — HITL blocks on it inside
    the before_tool_call hook during crew execution, whenever
    download_studies or ich_rag_retrieval is reached (first run or after
    a resume).

HITL Strategy
─────────────
Each subprocess starts with an empty global hook registry (fresh module
import on spawn / fresh state per process). The hook registry is
process-local, so BOTH _worker_new and _worker_resume must register every
hook themselves — registering it once in _worker_new has no effect on
the separate process _worker_resume spawns later. Each _make_*_hook()
builds its own closure; each worker calls register_before_tool_call_hook()
with each one before kickoff()/resume().

Both hooks below share a single event kind, "tool_input_needed", so the
parent only has to listen for one thing on event_queue. They're told
apart by the "tool" field in the event payload:
    tool == "download_studies"    → study checklist UI
    tool == "ich_rag_retrieval"   → clinical-context checklist
The parent replies on response_queue with a dict containing the matching
"request_id" plus whatever fields that particular tool's hook expects
(documented in each hook's docstring below).

Note: these hooks block on response_queue.get() with NO timeout of their
own. That's intentional — see RUNAWAY / TIMEOUT PROTECTION below for why
a per-hook timeout isn't the mechanism used to bound run time here.

STUDY METADATA CACHE
─────────────────────
download_studies' display checklist needs patient_name/study_date/etc.
for each study_uid. Relying on the LLM to faithfully copy this forward
from pacs_query_tool's output into download_studies' studies_metadata
argument turned out to be unreliable — the model frequently omitted or
garbled it. Instead, an after_tool_call hook on pacs_query_tool captures
its output directly (ground truth, not LLM-reproduced) into a
process-local cache keyed by study_uid, and the download-approval hook
reads from that cache instead of from context.tool_input.

VISION IMAGE FORWARDING
────────────────────────
The vision model (m0009_1) runs on a separate machine (the MCP server).
Its tool response carries the overlay images back as base64, embedded
in the same JSON as the diagnosis numbers (see m0009_1.py's
_collect_overlay_images). An after_tool_call hook here
(_make_m0009_1_image_hook) decodes those blobs, forwards the raw bytes
straight to the parent process over event_queue as a "tool_done" event
(app.py's existing tool_done handler already renders whatever's in an
event's "images" list), and RETURNS the image-stripped JSON as the new
tool_result — after_tool_call hooks replace the result with whatever
they return, not with attribute mutation, so this return is what keeps
the LLM's context down to just the numeric diagnosis fields, never
image bytes. There's no shared folder or disk hop involved anywhere in
this path; the bytes travel MCP tool response → this hook →
event_queue → Streamlit, and that's it.

AUDIT-LOG CLEANUP
──────────────────
Each worker receives run_id (the audit-folder name for THIS run, e.g.
"alice_20260901_101530"). Right after the terminal "done" event is put
on event_queue — success or error — the worker calls
cleanup_user_uploads(user_id, run_id) from audit_log.py, which deletes
uploads/ folders older than one hour. run.txt and execution/ are never
deleted. A paused run does not get its own call (HumanFeedbackPending
returns before the "done" put), but the Streamlit process also runs
that same one-hour sweep every minute, so a pause does not keep the
files. See audit_log.cleanup_user_uploads.

If the run is forcibly killed by the watchdog below, the child never
reaches its own "done" branch either, so the watchdog itself calls
cleanup_user_uploads after the kill — see watch_and_kill().

RUNAWAY / TIMEOUT PROTECTION
──────────────────────────────
Rather than threading a timeout through every place the child could get
stuck — a blocking HITL wait, a hung LLM call, a stuck MCP tool call,
crewai internals — a single mechanism guards the whole run from
OUTSIDE the child process: watch_and_kill(). It's started by the parent
immediately after spawning the child (see start_flow_process /
resume_flow_process) and does exactly one thing: if the child hasn't
exited within max_seconds, it SIGTERMs it, then SIGKILLs it if that
doesn't work, joins it (mandatory — a kill()/terminate() without a
matching join() leaves a zombie/defunct process behind), and runs
cleanup_user_uploads on the parent's behalf since the child never got
the chance to.

This is deliberately stage-agnostic: proc.join(timeout=...) and
proc.terminate()/kill() act on the OS process itself, not on any
Python-level state inside it, so it doesn't matter whether the child is
blocked on response_queue.get(), mid-LLM-call, or wedged anywhere else.
No cooperation from the child's code is required, which is what makes
this the actual guarantee against phantom/leftover processes — internal
timeouts are best-effort by comparison.
"""

from __future__ import annotations

import base64
import json
import multiprocessing
import os
import threading
import time
import traceback

from audit_log import cleanup_user_uploads
import execution_audit


# ────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ────────────────────────────────────────────────────────────────────────────

def _put(q: multiprocessing.Queue, event: dict):
    """Non-blocking queue put with a silent fallback."""
    try:
        q.put_nowait(event)
    except Exception as exc:
        print(f"[flow_process] queue put error: {exc}")


# Every agent-facing tool. The hook overwrites these arguments so the
# model cannot invent them. system_id is the same value the MCP connection
# already sends as X-System-Id.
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

# Process-local cache: study_uid -> display metadata, populated as
# pacs_query_tool and dicom_metadata results come back. Same lifetime as the hook registry —
# lives and dies with this one flow-run process, so there's no cross-user
# or cross-run leakage to worry about.
_STUDY_METADATA_CACHE: dict = {}

# m0009_1 exams for the current run, in the structured-report shape
# (hemorrhage_signal and classes). Set when the vision step finishes.
# If the information agent sends the detector field names instead, the
# clinical-context hook replaces that payload with this list.
_RAG_EXAMS: list = []


def set_rag_exams(exams: list) -> None:
    global _RAG_EXAMS
    _RAG_EXAMS = exams if isinstance(exams, list) else []


_RAG_CLASS_NAMES = {
    "any",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
}


def _exam_has_class_scores(item: dict) -> bool:
    classes = item.get("classes")
    if not isinstance(classes, list):
        return False
    names = {
        row.get("class_name")
        for row in classes
        if isinstance(row, dict)
    }
    return _RAG_CLASS_NAMES.issubset(names)


def _usable_rag_exams(exams) -> bool:
    if not isinstance(exams, list) or not exams:
        return False
    for item in exams:
        if not isinstance(item, dict) or not item.get("exam_id"):
            return False
        if not isinstance(item.get("hemorrhage_signal"), bool):
            return False
        if not _exam_has_class_scores(item):
            return False
    return True


def _agent_fingerprint(context) -> str:
    """CrewAI fingerprint of the agent that proposed this tool call."""
    agent = getattr(context, "agent", None)
    try:
        return agent.fingerprint.uuid_str or ""
    except Exception:
        return ""


def _make_caller_ids_hook(user_id: str, run_id: str):
    """
    Injects user_id, run_id, the calling agent's fingerprint, and system_id
    into every agent-facing tool.

    The model is told not to pass them and must never invent them. This hook
    always overwrites with the session user, this run's id, the agent
    fingerprint, and MCP_SYSTEM_ID (empty string if one of them is missing).
    """
    from crewai.hooks import ToolCallHookContext

    def _inject_caller_ids(context: ToolCallHookContext):
        if context.tool_name not in _TOOLS_NEEDING_CALLER_IDS:
            return None
        if context.tool_input is None:
            context.tool_input = {}
        context.tool_input["user_id"] = user_id or ""
        context.tool_input["run_id"] = run_id or ""
        context.tool_input["agent_id"] = _agent_fingerprint(context)
        context.tool_input["system_id"] = os.getenv("MCP_SYSTEM_ID", "")

        print(
            "Injecting caller ids: "
            f"user_id={context.tool_input['user_id']} "
            f"run_id={context.tool_input['run_id']} "
            f"agent_id={context.tool_input['agent_id']} "
            f"system_id={context.tool_input['system_id']}"
        )
        return None

    return _inject_caller_ids


def _make_pacs_query_tool_cache_hook():
    def _cache_search_results(context):
        if context.tool_name != "pacs_query_tool":
            return None

        result = getattr(context, "tool_result", None)
        if result is None:
            print(f"[pacs_query_tool_cache_hook] tool_result is None for pacs_query_tool call")
            return None

        try:
            parsed = json.loads(result) if isinstance(result, str) else result
            if not isinstance(parsed, dict):
                return None

            for study in parsed.get("studies", []):
                uid = study.get("study_uid")
                if not uid:
                    continue

                patient    = study.get("patient", {}) or {}
                study_tags = study.get("study", {}) or {}

                series = study.get("series", []) or []

                modalities = []
                for s in series:
                    modality_value = s.get("modality")
                    if modality_value and modality_value not in modalities:
                        modalities.append(modality_value)

                modality = ", ".join(modalities)
                body_parts = []
                for s in series:
                    body_part_value = s.get("body_part")
                    if body_part_value and body_part_value not in body_parts:
                        body_parts.append(body_part_value)

                def _filled(value, default=""):
                    text = str(value).strip() if value is not None else ""
                    return text or default

                _STUDY_METADATA_CACHE[uid] = {
                    "patient_name":      _filled(patient.get("PatientName"), "Unknown"),
                    "patient_id":        _filled(patient.get("PatientID"), "Unknown"),
                    "study_date":        _filled(study_tags.get("StudyDate"), "Unknown"),
                    "modality":          modality or "Unknown",
                    "study_description": _filled(study_tags.get("StudyDescription")),
                    "series_count":      len(study.get("series", []) or []),
                    "body_part":         ", ".join(body_parts),
                    "patient_age":       _filled(patient.get("PatientAge")),
                    "patient_sex":       _filled(patient.get("PatientSex")),
                }

            print(f"[pacs_query_tool_cache_hook] Cached metadata for {len(parsed.get('studies', []))} studies")

        except Exception as exc:
            print(f"[pacs_query_tool_cache_hook] Failed to cache metadata: {exc}")

        return None

    return _cache_search_results


def _make_dicom_metadata_cache_hook():
    """
    Same cache as the pacs_query_tool hook, filled from dicom_metadata.

    dicom_metadata returns one row per series (patient_id, patient_name,
    study_date, study_id, modality, body_part, patient_age, patient_sex,
    descriptions). Rows for one study are folded into the existing cache
    entry. patient_id, patient_name, and study_date are written when
    present and the cache still has no real value, so upload-only runs
    (no pacs_query_tool) still have the same fields the PACS query hook
    stores for retrieved studies.
    """
    def _join_unique(rows, key):
        values = []
        for row in rows:
            value = row.get(key)
            if value and value not in values:
                values.append(value)
        return ", ".join(values)

    def _cache_dicom_metadata(context):
        if context.tool_name != "dicom_metadata":
            return None

        result = getattr(context, "tool_result", None)
        if result is None:
            print("[dicom_metadata_cache_hook] tool_result is None for dicom_metadata call")
            return None

        try:
            parsed = json.loads(result) if isinstance(result, str) else result
            # The tool returns a list of per-series rows. A one-series study
            # arrives as a single object (what the model and the audit see),
            # which the previous list-only check discarded — so patient_id
            # never entered the cache.
            if isinstance(parsed, dict):
                parsed = [parsed]
            if not isinstance(parsed, list):
                print(f"[dicom_metadata_cache_hook] unexpected result type: {type(parsed).__name__}")
                return None

            by_study: dict[str, list] = {}
            for row in parsed:
                if not isinstance(row, dict):
                    continue
                uid = row.get("study_id")
                if not uid:
                    continue
                by_study.setdefault(uid, []).append(row)

            for uid, rows in by_study.items():
                entry = _STUDY_METADATA_CACHE.get(uid, {})
                modality = _join_unique(rows, "modality")
                body_part = _join_unique(rows, "body_part")
                study_description = _join_unique(rows, "study_description")
                if modality:
                    entry["modality"] = modality
                if body_part:
                    entry["body_part"] = body_part
                if study_description:
                    entry["study_description"] = study_description
                patient_id = next(
                    (r.get("patient_id") for r in rows if r.get("patient_id")),
                    None,
                )
                existing_id = str(entry.get("patient_id") or "").strip()
                if patient_id and (not existing_id or existing_id == "Unknown"):
                    entry["patient_id"] = patient_id
                patient_name = next(
                    (r.get("patient_name") for r in rows if r.get("patient_name")),
                    None,
                )
                existing_name = str(entry.get("patient_name") or "").strip()
                if patient_name and (not existing_name or existing_name == "Unknown"):
                    entry["patient_name"] = patient_name
                study_date = next(
                    (r.get("study_date") for r in rows if r.get("study_date")),
                    None,
                )
                existing_date = str(entry.get("study_date") or "").strip()
                if study_date and (not existing_date or existing_date == "Unknown"):
                    entry["study_date"] = study_date
                age = next((r.get("patient_age") for r in rows if r.get("patient_age")), None)
                sex = next((r.get("patient_sex") for r in rows if r.get("patient_sex")), None)
                if age:
                    entry["patient_age"] = age
                if sex:
                    entry["patient_sex"] = sex
                entry["series_count"] = len(rows)
                entry["series"] = [
                    {
                        "series_id": r.get("series_id"),
                        "modality": r.get("modality"),
                        "body_part": r.get("body_part"),
                        "series_description": r.get("series_description"),
                    }
                    for r in rows
                ]
                _STUDY_METADATA_CACHE[uid] = entry

            print(f"[dicom_metadata_cache_hook] Cached metadata for {len(by_study)} studies")

        except Exception as exc:
            print(f"[dicom_metadata_cache_hook] Failed to cache metadata: {exc}")

        return None

    return _cache_dicom_metadata


def _make_m0009_1_image_hook(event_queue: multiprocessing.Queue):
    """
    Builds the after_tool_call closure that forwards m0009_1's overlay
    images to the UI and keeps them out of the agent's context.

    m0009_1's JSON result (see m0009_1.py) carries an "overlay_images"
    list per exam, each entry a {"filename", "data_base64"} pair. This
    hook:
      1. Parses context.tool_result.
      2. Pops "overlay_images" off each exam entry and base64-decodes it
         to raw bytes.
      3. Puts a "tool_done" event straight on event_queue with those
         bytes under "images" — app.py's existing tool_done handler
         already does _add_images(cur, event.get("images", [])), so no
         parent-side changes are needed to render them.
      4. Returns the image-free JSON as the new tool_result. Note this
         MUST be a return value, not an assignment to
         context.tool_result — after_tool_call hooks replace the result
         with whatever they return; a plain attribute mutation is
         silently discarded and the agent (and the event bus) would
         still see the original, image-laden JSON.

    NOTE: if ui_listener.py already emits its own "tool_done" event for
    every tool call (including m0009_1) with the plain-text output, this
    hook's event will show up as a second, images-only entry for the
    same tool call — harmless (app.py appends entries, it doesn't
    overwrite) but slightly redundant. Merge them by having ui_listener
    look up a cache this hook populates instead, if you'd rather have a
    single combined entry.
    """
    def _extract_and_forward_images(context):
        if context.tool_name != "m0009_1":
            return None

        result = getattr(context, "tool_result", None)
        if result is None:
            return None

        try:
            parsed = json.loads(result) if isinstance(result, str) else result
        except Exception as exc:
            print(f"[m0009_1_image_hook] Failed to parse tool_result: {exc}")
            return None

        if not isinstance(parsed, list):
            return None

        all_images = []
        for exam in parsed:
            if not isinstance(exam, dict):
                continue
            images_b64 = exam.pop("overlay_images", [])
            for img in images_b64:
                try:
                    all_images.append(base64.b64decode(img["data_base64"]))
                except Exception as exc:
                    print(f"[m0009_1_image_hook] Failed to decode {img.get('filename')}: {exc}")

        if all_images:
            _put(event_queue, {
                "kind":   "tool_done",
                "tool":   "m0009_1",
                "output": "",   # avoid a duplicate text entry if ui_listener already logs one
                "images": all_images,
            })
            print(f"[m0009_1_image_hook] Forwarded {len(all_images)} overlay image(s) to the UI")

        # IMPORTANT: after_tool_call hooks apply their RETURN VALUE as the
        # new tool_result — assigning to context.tool_result and returning
        # None (the previous version of this hook) is silently discarded
        # and the agent still gets the original, image-laden JSON. This
        # return is what actually keeps the base64 blobs out of both the
        # agent's context and ui_listener's ToolUsageFinishedEvent output.
        return json.dumps(parsed)

    return _extract_and_forward_images


def _make_hitl_hook(event_queue: multiprocessing.Queue, response_queue: multiprocessing.Queue):
    """
    Builds the before_tool_call closure for download approval.

    Shared by _worker_new and _worker_resume so both processes register
    identical gating logic — the registry is process-local, so each
    process must call register_before_tool_call_hook(...) itself with
    the object this returns.

    Display metadata (patient_name, study_date, etc.) now comes from
    _STUDY_METADATA_CACHE (populated by pacs_query_tool's after_tool_call
    hook), not from context.tool_input — download_studies' MCP schema
    only actually needs user_id + study_uids to run.

    This hook blocks on response_queue.get() with no timeout of its own.
    That's intentional: the whole run (including this wait) is bounded
    from the parent process by watch_and_kill(), which kills the child
    outright if it overruns max_seconds — see the RUNAWAY / TIMEOUT
    PROTECTION note at the top of this file for why that's the single
    mechanism used instead of a timeout here.

    Event emitted (kind="tool_input_needed", tool="download_studies"):
        {"kind", "request_id", "tool", "studies": [...]}
    Expected response on response_queue:
        {"request_id": ..., "selected_study_uids": [...]}   (empty list = cancel)
    """
    from crewai.hooks import ToolCallHookContext

    def _hitl_download_approval(context: ToolCallHookContext):
        if context.tool_name != "download_studies":
            return None

        study_uids = context.tool_input.get("study_uids", [])
        #print(f"[hitl_hook] study_uids from tool_input: {study_uids}")
        #print(f"[hitl_hook] current cache keys: {list(_STUDY_METADATA_CACHE.keys())}")
        #print(f"metadata recolhida:{_STUDY_METADATA_CACHE}")


        studies_for_display = []
        for uid in study_uids:
            meta = _STUDY_METADATA_CACHE.get(uid, {})
            studies_for_display.append({
                "study_uid":         uid,
                "patient_name":      meta.get("patient_name", "Unknown"),
                "patient_id":        meta.get("patient_id", "Unknown"),
                "study_date":        meta.get("study_date", "Unknown"),
                "modality":          meta.get("modality", "Unknown"),
                "study_description": meta.get("study_description", ""),
                "series_count":      meta.get("series_count", "?"),
                "body_part":         meta.get("body_part", ""),
                "patient_age":       meta.get("patient_age", ""),
                "patient_sex":       meta.get("patient_sex", ""),
            })

        import uuid as _uuid
        request_id = str(_uuid.uuid4())
        print(f"[hitl_hook] FIRED — pid={os.getpid()} request_id={request_id}")

        event_queue.put({
            "kind":       "tool_input_needed",
            "request_id": request_id,
            "tool":       "download_studies",
            "studies":    studies_for_display,
        })

        while True:
            msg = response_queue.get()
            if msg.get("request_id") == request_id:
                selected_uids = msg.get("selected_study_uids", [])
                break

        if not selected_uids:
            print("[hitl_hook] Cancelled by user.")
            return False  # _run never called

        approved = [uid for uid in study_uids if uid in selected_uids]
        context.tool_input["study_uids"] = approved  # mutate in-place
        # download_studies MCP schema is only user_id + study_uids
        context.tool_input.pop("studies_metadata", None)
        context.tool_input.pop("temp_path", None)
        return None  # allow execution

    return _hitl_download_approval


def _make_clinical_context_hook(event_queue: multiprocessing.Queue, response_queue: multiprocessing.Queue):
    """
    Builds the before_tool_call closure that pauses ich_rag_retrieval calls
    so the user can optionally pick clinical context checkboxes.

    Shared by _worker_new and _worker_resume, same as _make_hitl_hook — the
    hook registry is process-local, so both workers must register this
    closure themselves.

    Like _make_hitl_hook, this blocks on response_queue.get() with no
    timeout of its own; watch_and_kill() in the parent is what bounds the
    total run time regardless of where the child is stuck.

    Flow:
      1. A call to ich_rag_retrieval is intercepted before it runs.
      2. The UI shows a fixed checklist of clinical factors (see
         CLINICAL_CONTEXT_FIELDS below), each with a short description, and
         the user checks zero, one, or more.
      3. Only the checked fields are set to True in the structured
         clinical_context dict the RAG tool expects — unchecked fields are
         left out entirely rather than set to False, since "not selected"
         isn't the same as "confirmed absent".
      4. context.tool_input["clinical_context"] is mutated in place and the
         tool proceeds — exactly like the download-approval hook mutates
         study_uids.

    Event emitted (kind="tool_input_needed", tool="ich_rag_retrieval"):
        {"kind", "request_id", "tool", "exams": [...], "known_fields": [...]}
        where known_fields is a list of {"field": ..., "description": ...}
    Expected response on response_queue:
        {"request_id": ..., "skip": bool, "selected_fields": [...]}
        (skip=True or an empty selected_fields list ⇒ no clinical context is added)
    """
    from crewai.hooks import ToolCallHookContext

    # Keep this in sync with whatever RagIchAssistantInput.clinical_context is
    # actually consumed downstream (integration guide section 9). Each entry
    # is (field_name, short description shown next to its checkbox in the UI).
    CLINICAL_CONTEXT_FIELDS = (
        ("hypertension",           "History of high blood pressure."),
        ("diabetes",               "History of diabetes mellitus."),
        ("chronic_liver_disease",  "Chronic liver disease (e.g. cirrhosis)."),
        ("coagulopathy",           "Known bleeding or clotting disorder."),
        ("prior_stroke",           "Prior history of stroke."),
        ("altered_consciousness",  "Altered level of consciousness on presentation."),
        ("focal_deficit",          "Focal neurological deficit on exam."),
        ("severe_headache",        "Severe or \"worst-ever\" headache."),
        ("seizures",               "Seizure activity at or around onset."),
        ("antiplatelet_use",       "Current use of antiplatelet medication (e.g. aspirin, clopidogrel)."),
        ("anticoagulant_use",      "Current use of anticoagulant medication (e.g. warfarin, DOACs)."),
        ("substance_abuse",        "History of substance abuse (e.g. cocaine, alcohol)."),
        ("recent_trauma",          "Recent head or neck trauma."),
        ("prior_neurosurgery",     "Prior neurosurgical procedure."),
        ("vascular_malformation",  "Known vascular malformation (e.g. aneurysm, AVM)."),
        ("thrombocytopenia",       "Low platelet count."),
        ("high_inr",               "Elevated INR (over-anticoagulated)."),
        ("neurosurgery_available", "Neurosurgery service available at this facility."),
        ("transfer_planned",       "Transfer to another facility planned or in progress."),
    )
    CLINICAL_CONTEXT_FIELD_NAMES = {name for name, _ in CLINICAL_CONTEXT_FIELDS}

    def _clinical_context_gate(context: ToolCallHookContext):
        if context.tool_name != "ich_rag_retrieval":
            return None

        if context.tool_input is None:
            context.tool_input = {}
        if not _usable_rag_exams(context.tool_input.get("exams")) and _RAG_EXAMS:
            context.tool_input["exams"] = _RAG_EXAMS
            print(f"[ich_rag] using the m0009_1 exams list ({len(_RAG_EXAMS)} exam(s))")

        exams = context.tool_input.get("exams", []) or []
        for e in exams:
            if isinstance(e, dict) and not e.get("exam_id") and e.get("study_uid"):
                e["exam_id"] = e["study_uid"]
        exams_for_display = [
            {
                "exam_id": e.get("exam_id") or e.get("study_uid") or "Unknown",
                "positive_subtypes": e.get("positive_subtypes", []),
                "hemorrhage_signal": e.get("hemorrhage_signal")
                if isinstance(e.get("hemorrhage_signal"), bool)
                else e.get("exam_has_hemorrhage_signal", False),
            }
            for e in exams
        ]

        import uuid as _uuid
        request_id = str(_uuid.uuid4())
        print(f"[clinical_context_hook] FIRED — pid={os.getpid()} request_id={request_id}")

        event_queue.put({
            "kind":         "tool_input_needed",
            "request_id":   request_id,
            "tool":         "ich_rag_retrieval",
            "exams":        exams_for_display,
            "known_fields": [
                {"field": name, "description": desc}
                for name, desc in CLINICAL_CONTEXT_FIELDS
            ],
        })

        while True:
            msg = response_queue.get()
            if msg.get("request_id") == request_id:
                skip = msg.get("skip", False)
                selected_fields = msg.get("selected_fields") or []
                break

        if skip or not selected_fields:
            context.tool_input["clinical_context"] = {}
            print("[clinical_context_hook] No additional clinical context provided.")
            return None

        parsed = {
            field: True
            for field in selected_fields
            if field in CLINICAL_CONTEXT_FIELD_NAMES
        }
        context.tool_input["clinical_context"] = parsed
        print(f"[clinical_context_hook] clinical_context set: {parsed}")

        return None  # allow execution

    return _clinical_context_gate


# ────────────────────────────────────────────────────────────────────────────
# Child-process entry points
# ────────────────────────────────────────────────────────────────────────────

def _worker_new(
    user_goal: str,
    temp_dir: str,
    event_queue: multiprocessing.Queue,
    response_queue: multiprocessing.Queue,
    user_id: str,
    run_id: str,
):
    try:
        from main import Agentic_Flow
        from crewai.flow import HumanFeedbackPending
        from crewai.hooks import (
            register_before_tool_call_hook,
            register_after_tool_call_hook,
            clear_before_tool_call_hooks,
        )
        from ui_listener import create_listener
    except ImportError as exc:
        _put(event_queue, {"kind": "done", "error": str(exc), "trace": traceback.format_exc()})
        return

    # Fresh subprocess = empty registry. Register both shared closures —
    # each captures the inherited queue objects directly, no pickling.
    clear_before_tool_call_hooks()
    execution_audit.register_pre_hooks()
    register_before_tool_call_hook(_make_caller_ids_hook(user_id, run_id))
    register_before_tool_call_hook(_make_hitl_hook(event_queue, response_queue))
    register_before_tool_call_hook(_make_clinical_context_hook(event_queue, response_queue))
    register_after_tool_call_hook(_make_pacs_query_tool_cache_hook())
    register_after_tool_call_hook(_make_dicom_metadata_cache_hook())
    register_after_tool_call_hook(_make_m0009_1_image_hook(event_queue))
    execution_audit.register_post_hooks()
    print(f"[flow_process] hooks registered — pid={os.getpid()}")

    # Everything below is unchanged
    listener = create_listener(event_queue)
    print(f">>> [MULTIPROCESSING] Child process running — PID={os.getpid()} | goal={user_goal[:80]!r} | user_id={user_id}")

    try:
        flow = Agentic_Flow()
        flow.state["files"] = temp_dir
        flow.state["user_id"] = user_id
        # Also set username for compatibility with any code that expects it
        flow.state["username"] = user_id
        
        result = flow.kickoff(inputs={
            "user_goal": user_goal,
            "files": temp_dir,
            "run_id": run_id,
        })
        

        if isinstance(result, HumanFeedbackPending):
            ctx = result.context
            _put(event_queue, {
                "kind":          "feedback_needed",
                "flow_id":       str(ctx.flow_id),
                "method":        str(ctx.method_name),
                "method_output": str(ctx.method_output or ""),
                "message":       str(ctx.message or ""),
                "outcomes":      list(ctx.emit or []),
            })
            # Paused. The one-hour upload sweep runs in the parent process.
            return

        raw = (
            getattr(result, "raw", None)
            or getattr(result, "response", None)
            or str(result)
        )
        _put(event_queue, {"kind": "done", "result": raw or ""})
        try:
            cleanup_user_uploads(user_id, run_id)
        except Exception as exc:
            print(f"[flow_process] cleanup error: {exc}")

    except Exception as exc:
        _put(event_queue, {
            "kind":  "done",
            "error": str(exc),
            "trace": traceback.format_exc(),
        })
        try:
            cleanup_user_uploads(user_id, run_id)
        except Exception as cleanup_exc:
            print(f"[flow_process] cleanup error: {cleanup_exc}")
    finally:
        time.sleep(2)


def _worker_resume(
    flow_id: str,
    feedback: str,
    event_queue: multiprocessing.Queue,
    response_queue: multiprocessing.Queue,
    user_id: str,
    run_id: str,
):
    """
    Child process: resume a flow paused at @human_feedback.

    Registers the same hooks as _worker_new. This is a fresh process with
    an empty hook registry, so skipping registration here would let any
    download_studies or ich_rag_retrieval call reached after resume run
    ungated — even though the user already went through these gates once
    earlier in the session, a resumed flow can still route back into a
    fresh download or RAG call (e.g. feedback like "also grab study X" or
    "search for this hemorrhage subtype instead"), and those calls deserve
    the same gates as the first time.

    Note: _STUDY_METADATA_CACHE is a fresh, empty dict in this process too
    (module-level state doesn't survive across separate processes). If the
    resumed flow calls download_studies for a study that was only ever
    searched in the *previous* process (before the pause), its cache entry
    won't be present here and the checklist will show "Unknown" for that
    study. This matches the existing behavior for any state that isn't
    explicitly carried across the pause/resume boundary.
    """
    import logging as _logging
    os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
    _logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(_logging.ERROR)
    _logging.getLogger("streamlit").disabled = True

    try:
        from main import Agentic_Flow
        from crewai.flow import HumanFeedbackPending
        from llm_config import make_llm
        from crewai.hooks import (
            register_before_tool_call_hook,
            register_after_tool_call_hook,
            clear_before_tool_call_hooks,
        )
        from ui_listener import create_listener
    except ImportError as exc:
        _put(event_queue, {"kind": "done", "error": str(exc), "trace": traceback.format_exc()})
        return

    clear_before_tool_call_hooks()
    execution_audit.register_pre_hooks()
    register_before_tool_call_hook(_make_caller_ids_hook(user_id, run_id))
    register_before_tool_call_hook(_make_hitl_hook(event_queue, response_queue))
    register_before_tool_call_hook(_make_clinical_context_hook(event_queue, response_queue))
    register_after_tool_call_hook(_make_pacs_query_tool_cache_hook())
    register_after_tool_call_hook(_make_dicom_metadata_cache_hook())
    register_after_tool_call_hook(_make_m0009_1_image_hook(event_queue))
    execution_audit.register_post_hooks()
    print(f"[flow_process] resume hooks registered — pid={os.getpid()}")

    listener = create_listener(event_queue)  # noqa: F841
    print(f">>> [MULTIPROCESSING] Resume child process running — PID={os.getpid()} | flow_id={flow_id!r} | user_id={user_id}")

    try:
        flow = Agentic_Flow.from_pending(flow_id)
        
        # Ensure user_id is in the restored state
        if "user_id" not in flow.state:
            flow.state["user_id"] = user_id
            flow.state["username"] = user_id
            print(f"[flow_process] Restored user_id in resumed flow: {user_id}")
        
        flow._pending_feedback_context.llm = make_llm()
        result = flow.resume(feedback)

        if isinstance(result, HumanFeedbackPending):
            ctx = result.context
            _put(event_queue, {
                "kind":          "feedback_needed",
                "flow_id":       str(ctx.flow_id),
                "method":        str(ctx.method_name),
                "method_output": str(ctx.method_output or ""),
                "message":       str(ctx.message or ""),
                "outcomes":      list(ctx.emit or []),
            })
            # Paused again. The one-hour upload sweep runs in the parent process.
            return

        raw = (
            result.pydantic.model_dump()
            if hasattr(result, "pydantic")
            else str(result)
        )
        _put(event_queue, {"kind": "done", "result": raw or ""})
        try:
            cleanup_user_uploads(user_id, run_id)
        except Exception as exc:
            print(f"[flow_process] cleanup error: {exc}")

    except Exception as exc:
        _put(event_queue, {
            "kind":  "done",
            "error": str(exc),
            "trace": traceback.format_exc(),
        })
        try:
            cleanup_user_uploads(user_id, run_id)
        except Exception as cleanup_exc:
            print(f"[flow_process] cleanup error: {cleanup_exc}")
    finally:
        time.sleep(2)


# ────────────────────────────────────────────────────────────────────────────
# Runaway-process watchdog  (runs in the PARENT process)
# ────────────────────────────────────────────────────────────────────────────

# Default ceiling for an entire run (kickoff or resume), in seconds.
# Overridable per-call via start_flow_process(..., max_seconds=...) /
# resume_flow_process(..., max_seconds=...).
DEFAULT_MAX_RUN_SECONDS = 60*40


def watch_and_kill(
    proc: multiprocessing.Process,
    user_id: str,
    run_id: str,
    max_seconds: float,
    event_queue: multiprocessing.Queue,
    stop_event: "threading.Event | None" = None,
) -> threading.Thread:
    """
    Starts a daemon thread in the PARENT process that force-kills `proc`
    if it hasn't exited within max_seconds — no matter what stage it's
    in (blocked on a HITL response_queue.get(), mid-LLM-call, stuck in
    crewai/MCP internals, anything). This is the single, stage-agnostic
    kill switch for the whole worker; nothing inside the child needs its
    own timeout logic for this to work.

    Why this is enough on its own:
      - proc.join(timeout=...) blocks the WATCHDOG thread, not the
        child — it just waits for the OS to report the child dead, so
        it doesn't matter what the child's Python code is doing.
      - proc.terminate()/kill() act on the OS process directly, not on
        any in-process Python state, so they work regardless of what
        the child is stuck on.
      - The join() calls after terminate()/kill() are mandatory: without
        them the reaped-but-unjoined child becomes a zombie/defunct
        process. This is the actual guarantee against phantom processes,
        not the SIGTERM/SIGKILL calls by themselves.

    Cleanup: a killed child never reaches its own "done" event or its
    own cleanup_user_uploads() call, so this function does both on the
    child's behalf once it's confirmed dead.

    stop_event: optional threading.Event. If the caller sets this once
    the run finishes normally (e.g. right after seeing a "done" event
    on event_queue), the watchdog thread wakes up immediately instead
    of sitting on proc.join(timeout=...) until the full max_seconds
    elapses. Purely a resource-tidiness nicety — proc.join() below
    already returns immediately once the process has actually exited,
    so this only matters for how long the (harmless, daemon) watchdog
    thread itself lingers.
    """
    def _watch():
        # proc.join blocks THIS thread only, regardless of what the
        # child process is doing internally.
        proc.join(timeout=max_seconds)

        if not proc.is_alive():
            return  # child finished on its own, well within the deadline

        if stop_event is not None and stop_event.is_set():
            return  # caller already confirmed normal completion

        print(f"[flow_process] WATCHDOG: pid={proc.pid} exceeded {max_seconds}s — killing")

        proc.terminate()          # SIGTERM: ask nicely first
        proc.join(timeout=5)

        if proc.is_alive():
            print(f"[flow_process] pid={proc.pid} ignored SIGTERM — sending SIGKILL")
            proc.kill()            # SIGKILL: unignorable
            proc.join(timeout=5)   # mandatory — reaps it, prevents a zombie

        if proc.is_alive():
            # Should be unreachable on POSIX; flag loudly if it ever happens.
            print(f"[flow_process] WARNING: pid={proc.pid} still alive after SIGKILL")
        else:
            print(f"[flow_process] pid={proc.pid} killed and reaped")

        _put(event_queue, {
            "kind":  "done",
            "error": f"Run exceeded max runtime ({int(max_seconds)}s) and was forcibly stopped.",
        })
        try:
            cleanup_user_uploads(user_id, run_id)
        except Exception as exc:
            print(f"[flow_process] cleanup error after forced kill: {exc}")

    t = threading.Thread(target=_watch, daemon=True, name=f"watchdog-{proc.pid}")
    t.start()
    return t


# ────────────────────────────────────────────────────────────────────────────
# Public factory functions  (called from app.py / Streamlit parent)
# ────────────────────────────────────────────────────────────────────────────

def start_flow_process(
    user_goal: str,
    temp_dir: str,
    event_queue: multiprocessing.Queue,
    response_queue: multiprocessing.Queue,
    user_id: str,
    run_id: str,
    max_seconds: float = DEFAULT_MAX_RUN_SECONDS,
) -> multiprocessing.Process:
    """
    Spawn a new child process to run a fresh flow, and arm the watchdog
    that force-kills it (and cleans up) if it runs longer than
    max_seconds, regardless of what it's doing when the deadline hits.
    """
    proc = multiprocessing.Process(
        target=_worker_new,
        args=(user_goal, temp_dir, event_queue, response_queue, user_id, run_id),
        daemon=True,
        name=f"flow-new-{os.getpid()}",
    )
    proc.start()
    watch_and_kill(proc, user_id, run_id, max_seconds, event_queue)
    return proc


def resume_flow_process(
    flow_id: str,
    feedback: str,
    event_queue: multiprocessing.Queue,
    response_queue: multiprocessing.Queue,
    user_id: str,
    run_id: str,
    max_seconds: float = DEFAULT_MAX_RUN_SECONDS,
) -> multiprocessing.Process:
    """
    Spawn a new child process to resume a paused flow, and arm the same
    watchdog as start_flow_process — a resumed run gets its own fresh
    max_seconds budget from the moment it's spawned.
    """
    proc = multiprocessing.Process(
        target=_worker_resume,
        args=(flow_id, feedback, event_queue, response_queue, user_id, run_id),
        daemon=True,
        name=f"flow-resume-{os.getpid()}",
    )
    proc.start()
    watch_and_kill(proc, user_id, run_id, max_seconds, event_queue)
    return proc