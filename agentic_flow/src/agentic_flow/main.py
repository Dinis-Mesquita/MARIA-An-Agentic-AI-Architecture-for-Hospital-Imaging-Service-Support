import os, shutil, time
import json
import uuid
from pathlib import Path

import filetype
import httpx
import pydicom
from crewai.flow import Flow, listen, start, or_
from crewai.flow import HumanFeedbackProvider, HumanFeedbackPending, PendingFeedbackContext
from crewai.flow.human_feedback import human_feedback

from crews.orchestrator.orchestrator import Orchestrator
from crews.retrieval_crew.retrieval_crew import RetrievalCrew
from crews.vision_crew.vision_crew import VisionCrew
from crews.viewer_crew.viewer_crew import ViewerCrew
from crews.information_crew.information_crew import InformationCrew
from crews.recommendation_crew.recommendation_crew import RecommendationCrew
from crews.draft_report_crew.draft_report_crew import DraftReportCrew
from crews.triage_crew.triage_crew import TriageCrew
from crews.interface_crew.interface_crew import InterfaceCrew
from vllm_serve import start_vllm, stop_vllm
import execution_audit
from mcp_client import mcp_headers
from llm_config import make_llm

llm = make_llm(extra_body={"parallel_tool_calls": False})


# ══════════════════════════════════════════════════════════════════════════════
# HUMAN FEEDBACK PROVIDER
# ══════════════════════════════════════════════════════════════════════════════

class UIProvider(HumanFeedbackProvider):

    """
    Non-blocking provider for Streamlit.

    When the flow reaches @human_feedback, this provider is called on the
    run_flow() background thread. It raises HumanFeedbackPending, which
    causes flow.kickoff() to return that object instead of blocking.
    The background thread then puts a "feedback_needed" event on the queue
    and exits cleanly. The UI shows the review form; when the user submits,
    the button handler calls Agentic_Flow.from_pending(flow_id).resume(str),
    which runs the rest of the flow synchronously and puts its result into
    result_holder via a second short-lived thread.
    """
    def request_feedback(self, context: PendingFeedbackContext, flow: Flow) -> str:
        raise HumanFeedbackPending(context=context)


# ══════════════════════════════════════════════════════════════════════════════
# FILE DETECTION
#
# filetype is a pure-Python library — no system dependencies.
# It reads the first few bytes of the file (magic bytes) and matches against
# known signatures. Returns a Kind object with .mime and .extension, or None
# if the format isn't recognised.
#
# Limitation: filetype doesn't detect plain text or CSV because those have
# no magic bytes. We handle that with a simple extension fallback.
# ══════════════════════════════════════════════════════════════════════════════

# MIME types that filetype can return → our internal kind name
MIME_TO_KIND = {
    "application/dicom": "medical_image",
    "application/pdf":   "pdf",
}

# Extension fallback for formats with no magic bytes (plain text files).
# Only reached when filetype.guess() returns None.
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".xml", ".log", ".html", ".rtf"}


def get_file_kind(file_path: str) -> str:
    kind = filetype.guess(file_path)

    if kind is not None:
        mime = kind.mime                        # e.g. "image/png", "application/dicom"

        if mime in MIME_TO_KIND:
            return MIME_TO_KIND[mime]           # medical_image, pdf

        # filetype uses standard MIME prefixes for everything else
        if mime.startswith("image/"):  return "image"
        if mime.startswith("audio/"):  return "audio"
        if mime.startswith("video/"):  return "video"

        return "unknown"

    # filetype returned None — no magic bytes matched.
    # Plain text files (.txt, .csv, .json, etc.) always land here.
    ext = Path(file_path).suffix.lower()
    if ext in TEXT_EXTENSIONS:
        return "text"

    return "unknown"


_CLASS_NAMES = (
    "any",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
)


def _class_names(classes) -> set:
    if not isinstance(classes, list):
        return set()
    return {
        item.get("class_name")
        for item in classes
        if isinstance(item, dict) and isinstance(item.get("class_name"), str)
    }


def _triage_exam(record: dict) -> dict | None:
    """Copy the structured-report fields the RAG call uses."""
    structured = record.get("structured_report")
    if not isinstance(structured, dict):
        return None
    exam_id = structured.get("exam_id") or record.get("exam_id")
    if not isinstance(exam_id, str) or not exam_id.strip():
        return None

    signal = structured.get("hemorrhage_signal")
    classes = structured.get("classes")
    if not isinstance(signal, bool) or not set(_CLASS_NAMES).issubset(_class_names(classes)):
        return None

    subtypes = structured.get("positive_subtypes")
    top_series = structured.get("top_series_by_class")
    series = record.get("series")
    return {
        "exam_id": exam_id,
        "status": structured.get("status") or record.get("status") or "success",
        "hemorrhage_signal": signal,
        "positive_subtypes": subtypes if isinstance(subtypes, list) else [],
        "classes": classes,
        "top_series_by_class": top_series if isinstance(top_series, dict) else {},
        "series": series if isinstance(series, list) else [],
    }


def m0009_exams_from_diagnosis(diagnosis) -> list:
    """The m0009_1 exams inside a vision result, in the structured-report shape."""
    if not isinstance(diagnosis, dict):
        return []
    exams = []
    for item in diagnosis.get("tool_results") or []:
        if not isinstance(item, dict) or item.get("tool_name") != "m0009_1":
            continue
        output = item.get("output")
        records = output if isinstance(output, list) else [output]
        for record in records:
            if not isinstance(record, dict):
                continue
            exam = _triage_exam(record)
            if exam is not None:
                exams.append(exam)
    return exams


def _get_dicom_study_series(file_path: str) -> tuple[str, str]:
    """
    Return (StudyInstanceUID, SeriesInstanceUID) from a DICOM file.
    Dots in UIDs are replaced with underscores for safe folder names.
    Falls back to 'study_unknown' / 'series_unknown' on any failure.
    """
    try:
        ds         = pydicom.dcmread(file_path, stop_before_pixels=True, force=True)
        study_uid  = getattr(ds, "StudyInstanceUID",  None)
        series_uid = getattr(ds, "SeriesInstanceUID", None)
        study  = str(study_uid).strip().replace(".", "_")  if study_uid  else "study_unknown"
        series = str(series_uid).strip().replace(".", "_") if series_uid else "series_unknown"
        return study, series
    except Exception:
        return "study_unknown", "series_unknown"


# ══════════════════════════════════════════════════════════════════════════════
# TEMP-FOLDER ORGANISER
#
# Takes the flat temp directory produced by the upload stage and reorganises
# its contents into typed sub-folders:
#
#   <temp_dir>/
#     medical_images/
#       <study_uid>/
#         <series_uid>/    ← one sub-folder per series inside each study
#           file.dcm
#     text_files/
#       notes.txt
#       notes.pdf
#     images/
#       photo.png
#     audio/
#       clip.mp3
#     video/
#       scan.mp4
#     unknown/
#       oddfile.xyz
# Folders are only created when at least one file of that type exists.
# Files are *moved* (not copied) so no extra disk space is consumed.
# ══════════════════════════════════════════════════════════════════════════════

# Maps our internal kind name → sub-folder name inside temp_dir
KIND_TO_SUBFOLDER = {
    "medical_image": "medical_images",
    "pdf":           "text_files",
    "text":          "text_files",
    "image":         "images",
    "audio":         "audio",
    "video":         "video",
    "unknown":       "unknown",
}

#organiza a temp_dir do upload
def organize_temp_folder(temp_dir):
    """
    Walk *temp_dir* recursively, classify every file, move it into a
    typed sub-folder, and (for DICOM) further group by StudyInstanceUID
    and then SeriesInstanceUID.

    Returns a dict describing the resulting folder structure (see docstring
    above).  All values are absolute path strings; absent categories are None.
    """
    temp_path = Path(temp_dir).resolve()

    all_files = []

    # Walk through everything inside the directory tree
    for path in temp_path.rglob("*"):

        # Check whether the current item is a file
        is_a_file = path.is_file()

        if is_a_file:
            all_files.append(path)

    if not all_files:
        print(">>> organize_temp_folder: no files found in temp dir")
        return {
            "medical_images": None,
            "dicom_studies":  {},
            "text_files": None,
            "images":  None,
            "audio":   None,
            "video":   None,
            "unknown": None,
        }

    # study_uid → {"path": Path, "series": {series_uid → Path}}
    dicom_studies: dict[str, dict] = {}

    result_folders: dict[str, Path | None] = {
        "medical_images": None,
        "text_files": None,
        "images":  None,
        "audio":   None,
        "video":   None,
        "unknown": None,
    }

    for file_path in all_files:
        kind = get_file_kind(str(file_path))

        if kind == "medical_image":
            study_uid, series_uid = _get_dicom_study_series(str(file_path))
            target_dir = temp_path / "medical_images" / study_uid / series_uid
            target_dir.mkdir(parents=True, exist_ok=True)

            if study_uid not in dicom_studies:
                dicom_studies[study_uid] = {
                    "path":   temp_path / "medical_images" / study_uid,
                    "series": {},
                }
            dicom_studies[study_uid]["series"][series_uid] = target_dir
            #result_folders["medical_images"] = temp_path / "medical_images"

        else:
            subfolder  = KIND_TO_SUBFOLDER.get(kind, "unknown")
            target_dir = temp_path / subfolder
            target_dir.mkdir(parents=True, exist_ok=True)
            #result_folders[subfolder] = target_dir

        dest = target_dir / file_path.name

        if dest.exists() and dest.resolve() != file_path.resolve():
            dest = target_dir / f"{file_path.stem}_{uuid.uuid4().hex[:6]}{file_path.suffix}"
        if file_path.resolve() != dest.resolve():
            shutil.move(str(file_path), str(dest))


# ══════════════════════════════════════════════════════════════════════════════
# SEND MEDICAL FILES TO VISION-MCP
#
# Streams each DICOM study (grouped by study_uid, with series sub-paths
# preserved in the filename) to the vision-mcp server's /upload_medical_files
# route as multipart/form-data. No base64 — files are opened and streamed
# from disk, so memory use stays proportional to the chunking httpx does
# internally rather than to the size of the whole study.
#
# "vision-mcp" is the docker-compose service name; both containers share
# the default compose network, so the service name resolves without any
# host-port mapping or extra_hosts entry (that's only needed for
# host.docker.internal, which points at the host machine, not a sibling
# container).
# ══════════════════════════════════════════════════════════════════════════════

VISION_MCP_UPLOAD_URL = "http://vision-mcp:8101/upload_medical_files"
INFORMATION_MCP_UPLOAD_URL = "http://information-mcp:8102/upload_text_files"
INFORMATION_MCP_URL = os.getenv("INFORMATION_MCP", "http://information-mcp:8102").rstrip("/")


def send_text_files_to_mcp(text_files_folder: str, endpoint_url: str = INFORMATION_MCP_UPLOAD_URL, user_id: str = "", run_id: str = "", agent_id: str = "flow") -> None:
    """
    Streams every file under text_files_folder (flat — organize_temp_folder
    doesn't nest these) to information-mcp's /upload_text_files route as
    multipart/form-data. Files are stored under their original basename.
    """
    text_path = Path(text_files_folder)
    if not text_path.is_dir():
        return

    file_handles = []
    files_payload = []
    for f in text_path.rglob("*"):
        if f.is_file():
            fh = open(f, "rb")
            file_handles.append(fh)
            # Basename only — never send a relative path like "uploads/notes.txt"
            files_payload.append(("files", (f.name, fh)))

    if not files_payload:
        return

    try:
        resp = httpx.post(
            endpoint_url,
            data={"user_id": user_id, "run_id": run_id, "agent_id": agent_id},
            files=files_payload,
            headers=mcp_headers(),
            timeout=120.0,
        )
        resp.raise_for_status()
        print(f"Sent text files to information-mcp: {resp.json()}")
    except httpx.HTTPError as e:
        print(f"Failed to send text files to information-mcp: {e}")
    finally:
        for fh in file_handles:
            fh.close()


def send_medical_files_to_mcp(studies_folder: str, endpoint_url: str = VISION_MCP_UPLOAD_URL, user_id: str = "", run_id: str = "", agent_id: str = "flow") -> None:
    studies_path = Path(studies_folder)
    if not studies_path.is_dir():
        return

    for study_dir in studies_path.iterdir():
        if not study_dir.is_dir():
            continue

        file_handles = []
        files_payload = []
        for series_dir in study_dir.iterdir():
            if not series_dir.is_dir():
                continue
            for dcm_file in series_dir.glob("*"):
                if dcm_file.is_file():
                    fh = open(dcm_file, "rb")
                    file_handles.append(fh)
                    files_payload.append(
                        ("files", (f"{series_dir.name}/{dcm_file.name}", fh, "application/dicom"))
                    )

        if not files_payload:
            continue

        try:
            resp = httpx.post(
                endpoint_url,
                data={"study_uid": study_dir.name, "user_id": user_id, "run_id": run_id, "agent_id": agent_id},
                files=files_payload,
                headers=mcp_headers(),
                timeout=120.0,
            )
            resp.raise_for_status()
            print(f"Sent study {study_dir.name} to vision-mcp: {resp.json()}")
        except httpx.HTTPError as e:
            print(f"Failed to send study {study_dir.name} to vision-mcp: {e}")
        finally:
            for fh in file_handles:
                fh.close()


# ══════════════════════════════════════════════════════════════════════════════
# FILE RECORD BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def process_file(file_path: str) -> dict:
    p = Path(file_path)
    return {
        "id":   str(uuid.uuid4()),
        "path": str(p.resolve()),
        "name": p.name,
        "kind": get_file_kind(file_path),
    }


# ══════════════════════════════════════════════════════════════════════════════
# UPLOAD SUMMARY  (agent-facing — "was anything uploaded, and what kind")
#
# Call AFTER organize_temp_folder() has already sorted temp_dir into typed
# sub-folders — this just walks the result and reports it, it never moves
# anything itself.
#
# The point: previously the crews were always handed provided_files=None,
# so an agent had no way to tell "the user said 'this' and there really is
# an uploaded exam" apart from "the user said 'this' and there's nothing
# there." Now it gets a small, honest fact sheet instead of having to guess
# purely from wording. Whether the user's message actually REFERS to what
# was uploaded is still a judgment call for the LLM (see InterfaceCrew) —
# this function only answers "what exists", not "what the user meant".
# ══════════════════════════════════════════════════════════════════════════════

def summarize_uploaded_files(temp_dir: str) -> dict:
    """
    Returns:
        {
          "has_uploaded_files": bool,
          "kinds_present":      ["medical_image", "text", ...],
          "files":              [{"filename": ..., "kind": ..., "study_uid"?: ...}, ...],
          "dicom_study_count":  int,
        }
    """
    empty = {
        "has_uploaded_files": False,
        "kinds_present":      [],
        "files":              [],
        "dicom_study_count":  0,
    }

    if not temp_dir or not os.path.isdir(temp_dir):
        return empty

    temp_path = Path(temp_dir).resolve()
    all_files = [p for p in temp_path.rglob("*") if p.is_file()]
    if not all_files:
        return empty

    entries: list[dict] = []
    kinds_seen: set[str] = set()
    study_uids_seen: set[str] = set()

    for p in all_files:
        kind = get_file_kind(str(p))
        kinds_seen.add(kind)
        entry = {"filename": p.name, "kind": kind}
        if kind == "medical_image":
            study_uid, _series_uid = _get_dicom_study_series(str(p))
            entry["study_uid"] = study_uid
            study_uids_seen.add(study_uid)
        entries.append(entry)

    return {
        "has_uploaded_files": True,
        "kinds_present":      sorted(kinds_seen),
        "files":              entries,
        "dicom_study_count":  len(study_uids_seen),
    }


def redact_file_summary(full_summary: dict) -> dict:
    """
    Strips filenames and DICOM study UIDs out of summarize_uploaded_files()'s
    output before it's interpolated into ANY LLM prompt (InterfaceCrew,
    Orchestrator, ...).

    Why: agents whose job is to talk ABOUT an upload (rewrite a goal, plan
    steps) never need to name a specific file or UID to do that — those
    are internal identifiers for the tools that actually operate on files
    later (retrieval/vision/viewer agents via PACS lookups, DICOM reads).
    Handing a model concrete IDs is also exactly how it ends up fabricating
    confident, unrequested detail like "...DICOM study with UID 1.2.840...".
    Removing the IDs from the input is a stronger fix than instructing the
    model not to repeat them — it can't leak what it was never given.

    Example — a 3-instance DICOM study plus one text file, BEFORE redaction
    (this is summarize_uploaded_files()'s raw output, kept in flow state
    for tool-executing crews, never interpolated into a prompt):

        {
          "has_uploaded_files": True,
          "kinds_present": ["medical_image", "text"],
          "counts": {"medical_image": 3, "text": 1},
          "dicom_study_count": 1,
        }
    """
    files = full_summary.get("files", [])
    return {
        "has_uploaded_files": full_summary.get("has_uploaded_files", False),
        "kinds_present":      full_summary.get("kinds_present", []),
        "counts": {
            kind: sum(1 for f in files if f.get("kind") == kind)
            for kind in full_summary.get("kinds_present", [])
        },
        "dicom_study_count": full_summary.get("dicom_study_count", 0),
    }


# ══════════════════════════════════════════════════════════════════════════════
# CREW REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

CREW_REGISTRY = {
    #"query_formulation_agent": {
    #    "crew": QueryFormulationCrew,
    #    "input_key": ["description"],
    #    "result": "query",
    #},
    "query_agent": {
        "crew": RetrievalCrew,
        "input_key": ["user_id", "description", "medical_files_info"],
        "result": "query_result",
    },
    "vision_agent": {
        "crew": VisionCrew,
        "input_key": ["user_id", "query_result", "description", "medical_files_info"],
        "result": "diagnosis",
    },
    "viewer_agent": {
        "crew": ViewerCrew,
        "input_key": ["user_id", "query_result", "description"],
        "result": "viewer_url",
    },
    "information_agent": {
        "crew": InformationCrew,
        "input_key": ["diagnosis", "exams", "description", "text_files", "text_files_info"],
        "result": "information",
    },
    "recommendation_agent": {
        "crew": RecommendationCrew,
        "input_key": ["diagnosis", "information", "description"],
        "result": "justification",
    },
    "explanation_agent": {
        "crew": RecommendationCrew,
        "input_key": ["diagnosis", "information", "description"],
        "result": "justification",
    },
    "draft_report_agent": {
        "crew": DraftReportCrew,
        "input_key": ["diagnosis", "description", "justification"],
        "result": "report",
    },
    "report_agent": {
        "crew": DraftReportCrew,
        "input_key": ["diagnosis", "description", "justification"],
        "result": "report",
    },
    "triage_agent": {
        "crew": TriageCrew,
        "input_key": ["diagnosis", "justification", "description"],
        "result": "triage",
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# CREW HELPER
# ══════════════════════════════════════════════════════════════════════════════

def kickoff_crew(crew_instance, inputs=None):
    result = crew_instance.kickoff(inputs=inputs) if inputs else crew_instance.kickoff()
    if hasattr(result, "__iter__") and not hasattr(result, "pydantic"):
        for _ in result:
            pass
        return result.result
    return result


# ══════════════════════════════════════════════════════════════════════════════
# FLOW
# ══════════════════════════════════════════════════════════════════════════════

class Agentic_Flow(Flow):


    @start()
    def setup(self):

        temp_dir  = self.state.get("files", "")   # folder path string from app.py

        if temp_dir and os.path.isdir(temp_dir):
            organize_temp_folder(temp_dir)
            upload_user_id = self.state.get("user_id") or self.state.get("username") or ""
            upload_run_id = self.state.get("run_id") or ""
            send_medical_files_to_mcp(
                f"{temp_dir}/medical_images",
                user_id=upload_user_id,
                run_id=upload_run_id,
                agent_id="flow",
            )
            send_text_files_to_mcp(
                f"{temp_dir}/text_files",
                user_id=upload_user_id,
                run_id=upload_run_id,
                agent_id="flow",
            )

        self.state["studies_folder"]    = f"{temp_dir}/medical_images"
        self.state["text_files"]        = f"{temp_dir}/text_files"

        # Full detail (filenames, DICOM UIDs) — kept on state for any
        # tool-executing crew that might need it later, but NEVER
        # interpolated into a prompt directly (see redact_file_summary).
        uploaded_files_detail = summarize_uploaded_files(temp_dir)
        self.state["uploaded_files_detail"] = uploaded_files_detail

        # Per-file identifiers for the crews that actually operate on files
        # (retrieval/vision/viewer need to know WHICH study; information_agent
        # needs to know WHICH document). Unlike provided_files below, these
        # are handed directly to execution-stage crews, not to the
        # planning-stage InterfaceCrew/Orchestrator — those two only ever
        # see counts/kinds via redact_file_summary.
        medical_files_info = []
        seen_studies = set()
        for f in uploaded_files_detail["files"]:
            if f["kind"] != "medical_image":
                continue
            study_uid = f.get("study_uid")
            if not study_uid or study_uid in seen_studies:
                continue
            seen_studies.add(study_uid)
            medical_files_info.append({"study_uid": study_uid})
        self.state["medical_files_info"] = medical_files_info
        self.state["text_files_info"] = [
            {"filename": f["filename"]}
            for f in uploaded_files_detail["files"]
            if f["kind"] in ("text", "pdf")
        ]

        # What actually reaches the LLM: counts/kinds only, no filenames
        # or UIDs, so the model has nothing concrete to fabricate detail
        # around or repeat back unprompted. Serialized as JSON (not a bare
        # dict) so the manager LLM sees clean JSON rather than Python repr
        # (True/False, single quotes) — cheaper and more reliable to parse.
        provided_files = json.dumps(redact_file_summary(uploaded_files_detail))
        self.state["provided_files"] = provided_files
        print(f"provided_files: {provided_files}")
        print(f'studies_folder:{self.state["studies_folder"]}\ntext_files{self.state["text_files"]}')


    @human_feedback(
        message="Updated prompt, unless the original already worked best.",
        llm=llm,
        emit=["goal_approved", "goal_revision_requested"],
        default_outcome="goal_approved",
        provider=UIProvider(),
    )
    @listen(or_("setup", "goal_revision_requested"))
    def initial_interface(self):
        user_goal = self.state.get("user_goal", "")
        user_id = self.state.get("username", "")
        provided_files = self.state.get("provided_files", "")
        goal = self.state.get("goal", "")

        feedback= self.last_human_feedback.feedback if self.last_human_feedback else None

        medical_files_info = json.dumps(self.state.get("medical_files_info", []))
        text_files_info    = json.dumps(self.state.get("text_files_info", []))

        interface_initial_inputs = {
            "user_goal": user_goal,
            "provided_files": provided_files,
            "medical_files_info": medical_files_info,
            "text_files_info": text_files_info,
            "feedback": feedback,
            "current_goal": goal,
        }
        crew = InterfaceCrew().crew(mode="initial")
        with execution_audit.stage(self.state, "interface_initial", interface_initial_inputs, crew) as audit:
            goal = kickoff_crew(crew, inputs=interface_initial_inputs)
            audit.set_result(goal)
        self.state["user_goal"] = user_goal
        self.state["goal"]      = goal.pydantic.model_dump()["goal"]


        return self.state["goal"]

    @human_feedback(
        message="Please review this plan. Press enter to approve, or describe what needs changing:",
        emit=["approved", "revision_requested"],
        default_outcome="approved",
        llm=llm,
        provider=UIProvider(),
    )
    @listen(or_("goal_approved", "revision_requested"))
    def orchestrator(self):
        goal         = self.state["goal"]
        current_plan = self.state.get("plan_text", None)
        user_id = self.state.get("username", "")



        feedback= self.last_human_feedback.feedback if self.last_human_feedback else None
        # Same structured summary InterfaceCrew got — was previously
        # self.state["files"], the raw temp_dir filesystem path, which
        # leaked an implementation detail the planner has no use for.
        provided_files = self.state.get("provided_files")
        medical_files_info = json.dumps(self.state.get("medical_files_info", []))
        text_files_info    = json.dumps(self.state.get("text_files_info", []))

        plan_inputs = {
            "goal": goal,
            "current_plan": current_plan,
            "feedback": feedback,
            "provided_files": provided_files,
            "medical_files_info": medical_files_info,
            "text_files_info": text_files_info,
        }
        crew = Orchestrator().crew()
        with execution_audit.stage(self.state, "orchestrator", plan_inputs, crew) as audit:
            plan = kickoff_crew(crew, inputs=plan_inputs)
            audit.set_result(plan)

        self.state["plan"] = plan.pydantic.model_dump()

        try:
            plan_dict = plan.pydantic.model_dump()
            steps = plan_dict.get("steps", [])

            lines = []
            for i, step in enumerate(steps):
                agent       = step.get("assigned_agent", "?")
                description = step.get("description", "")
                lines.append(f"  {i + 1}. [{agent}] {description}")

            steps_text = "\n".join(lines)
            plan_text  = f"Plan — {len(steps)} step{'s' if len(steps) != 1 else ''}:\n{steps_text}"
        except Exception:
            plan_text = str(plan.pydantic)


        self.state["plan_text"] = plan_text
        return plan_text

    @listen("approved")
    def execute_plan(self):
        self.state["execution_log"] = []
        self.state["exams"] = "[]"
        from flow_process import set_rag_exams
        set_rag_exams([])
        user_id = self.state.get("username", "")
        self.state["user_id"] = user_id
        execution_audit.log_approved(self.state)

        for step_index, step in enumerate(self.state["plan"]["steps"], start=1):
            assigned_agent = step["assigned_agent"]
            description    = step["description"]
            self.state["agent"]       = assigned_agent
            self.state["description"] = description

            config = CREW_REGISTRY[assigned_agent]
            crew = config["crew"]().crew()

            inputs = {"description": description}
            for key in config["input_key"]:
                value = self.state.get(key)
                if isinstance(value, dict) and key in value:
                    value = value[key]
                inputs[key] = value

            with execution_audit.stage(self.state, "step", inputs, crew,
                                       step_index=step_index, agent=assigned_agent) as audit:
                result = kickoff_crew(crew, inputs=inputs)
                audit.set_result(result)

            self.state[config["result"]] = result.pydantic.model_dump() if result.pydantic else result.raw
            if assigned_agent == "vision_agent":
                exams = m0009_exams_from_diagnosis(self.state.get("diagnosis"))
                self.state["exams"] = json.dumps(exams, ensure_ascii=False)
                from flow_process import set_rag_exams
                set_rag_exams(exams)

            self.state["execution_log"].append({
                "agent":       assigned_agent,
                #"description": description,
                #"inputs":      inputs,
                "result":      result.pydantic.model_dump() if result.pydantic else result.raw,
            })

            print(f"Completed: {assigned_agent}")


    @listen(execute_plan)
    def final_interface(self):
        context      = self.state["execution_log"]
        goal         = self.state["goal"]
        final_interface_inputs = {"user_goal": goal, "context": context}
        crew = InterfaceCrew().crew(mode="final", context=context)
        with execution_audit.stage(self.state, "final_interface", final_interface_inputs, crew) as audit:
            final_output = kickoff_crew(crew, inputs=final_interface_inputs)
            audit.set_result(final_output)
        execution_audit.finalize(self.state)
        parsed = final_output.pydantic
        if parsed is not None and hasattr(parsed, "to_markdown"):
            self.state["final_output"] = parsed.to_markdown()
        else:
            self.state["final_output"] = final_output.raw
        print(context)
        return self.state["final_output"]


# ══════════════════════════════════════════════════════════════════════════════
# ENTRYPOINTS
# ══════════════════════════════════════════════════════════════════════════════

def kickoff():
    execution_audit.register_pre_hooks()
    execution_audit.register_post_hooks()
    vllm_proc = start_vllm()
    try:
        Agentic_Flow().kickoff()
    finally:
        stop_vllm(vllm_proc)


def plot():
    flow     = Agentic_Flow()
    result   = flow.plot(filename="diagrama.html", show=False)
    dest_dir = os.path.join(os.getcwd(), "diagrama_flow")
    shutil.copytree(os.path.dirname(result), dest_dir, dirs_exist_ok=True)
    print(f"Flow visualization copied to: {dest_dir}")


if __name__ == "__main__":
    kickoff()