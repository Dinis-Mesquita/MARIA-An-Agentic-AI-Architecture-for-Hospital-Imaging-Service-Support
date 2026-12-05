"""
MCP tool: m0009_1 (head CT hemorrhage vision model)

Analyzes non-contrast cranial CT DICOM exams to detect and classify
intracranial hemorrhage, by shelling out to run_single_exam.sh inside
a dedicated venv (head_ct_venv) with its own torch/sklearn stack.

Each exam_uid is resolved to a local folder under STUDIES_ROOT
(populated by download_studies) — the agent only ever passes bare
StudyInstanceUIDs, never filesystem paths.

Each call gets a new runtime directory. The detector refuses to write
into a directory that already exists. Grad-CAM overlays, when the model
produced them, are the only images returned to the UI.
"""

import importlib.util
import json
import base64
import subprocess
from pathlib import Path
from typing import List, Literal
from audit_logger import log_event, require_caller
from mcp.server.fastmcp import FastMCP

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR / "m0009_1"
MODEL_VENV = ROOT_DIR / "head_ct_venv"

# Base folder where downloaded studies live. Each study_uid gets its own
# subfolder here, e.g. STUDIES_ROOT/{study_uid}/{series_uid}/instance_NNNN.dcm
# — this must match download_studies' temp_path for a given deployment.
STUDIES_ROOT = "/vision_mcp/studies"
RUNTIME_ROOT = ROOT_DIR / "runtime_work"

_runner_spec = importlib.util.spec_from_file_location(
    "head_ct_runner",
    ROOT_DIR / "integration" / "head_ct_runner.py",
)
_runner = importlib.util.module_from_spec(_runner_spec)
_runner_spec.loader.exec_module(_runner)
run_exam = _runner.run_exam


def _collect_gradcam_overlays(gradcam: dict) -> list[dict]:
    """
    Base64-encode only the Grad-CAM overlay PNGs listed in the report.

    work_dir/png holds the three-window RGB inputs, not explanations.
    Original and heatmap files stay on disk; the UI receives the overlays.
    """
    images = []
    for artifact in gradcam.get("artifacts") or []:
        overlay = (artifact.get("outputs") or {}).get("overlay_png")
        if not overlay:
            continue
        img_path = Path(overlay)
        if not img_path.is_file():
            print(f"[m0009_1] Grad-CAM overlay missing: {img_path}")
            continue
        try:
            images.append({
                "filename": img_path.name,
                "data_base64": base64.b64encode(img_path.read_bytes()).decode("ascii"),
            })
        except Exception as exc:
            print(f"[m0009_1] Failed to read Grad-CAM overlay {img_path}: {exc}")
    return images


def _process_log_tail(exc: BaseException) -> str:
    cmd = getattr(exc, "cmd", None)
    if not isinstance(cmd, (list, tuple)) or len(cmd) < 5:
        return ""
    log = Path(str(cmd[4])).parent / "stderr.log"
    if not log.is_file():
        return ""
    text = log.read_text(errors="replace").strip()
    if len(text) > 2000:
        text = text[-2000:]
    return text


def register(mcp: FastMCP) -> None:

    @mcp.tool()
    def m0009_1(user_id: str, exam_uids: List[str], any_mode: Literal["independent", "max_subtypes"] = "independent", run_id: str = "", agent_id: str = "", system_id: str = "") -> str:
        """
        Analyzes non-contrast cranial CT DICOM exams to detect and classify intracranial hemorrhage.
        Processes one or more exams, identified by their StudyInstanceUID, and estimates the overall
        probability of intracranial hemorrhage, along with probabilities for specific hemorrhage
        subtypes, including epidural, intraparenchymal, intraventricular, subarachnoid, and subdural
        hemorrhage. Returns a structured summary for each exam containing the hemorrhage signal,
        predicted positive subtypes, class probabilities, and the most suspicious imaging series.
        Results are exported as JSON/CSV for seamless integration with external systems, clinical
        triage workflows, and agentic/RAG decision-support pipelines. If an exam_uid is not found
        locally, this tool call fails with an error telling you to use the download_studies tool first.

        Each exam is written to a new directory under runtime_work. A previous run for the same
        study is never overwritten. The returned object is the detector process output.
        report_json is the path a literature tool must pass through unchanged.
        Do not describe a negative result as a normal CT. Do not fill location, laterality,
        volume, mass effect, midline shift, hydrocephalus, fractures, or other anatomy:
        those fields are not assessed. Keep literature recommendations separate from these
        image predictions.

        Output fields per exam:
        - exam_id and study_uid: the StudyInstanceUID of this exam.
        - request_id: unique id of this execution. Never reuse a previous result.
        - report_json: path of this run's detector report.
        - exam_has_hemorrhage_signal, positive_subtypes, and max_probabilities_by_class.
        - top_series_by_class and series.
        - warnings, gradcam, any_mode, model_experiment, and report_version.

        Args:
            user_id: Identifier of the user requesting access to the exam. Must
                always be empty if there is none. Never generate a random one.
            exam_uids: List of DICOM StudyInstanceUIDs to analyze. Each value must
                exactly match a study_uid already downloaded locally (e.g. via the
                download_studies tool).
            any_mode: either 'independent' or 'max_subtypes'.
            run_id: Filled automatically. Do not pass this. Never generate one.
            agent_id: Filled automatically. Do not pass this. Never generate one.
            system_id: Filled automatically. Do not pass this. Never generate one.
                The call is refused when user_id, run_id, agent_id, or system_id is missing.
        """
        require_caller(
            "m_0009_1",
            exam_uids[0] if exam_uids else "-",
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            system_id=system_id,
        )
        results = []

        for exam_uid in exam_uids:
            exam_dir = Path(STUDIES_ROOT) / exam_uid
            if not exam_dir.is_dir():
                log_event("m_0009_1_failure", exam_uid, user_id=user_id, run_id=run_id, agent_id=agent_id, system_id=system_id, reason="not_found")
                raise Exception(
                    f"Exam '{exam_uid}' was not found locally. "
                    "Use the download_studies tool to retrieve this study first."
                )

            print(f"\n[m0009_1] Running exam {exam_uid}\n")

            try:
                result = run_exam(
                    exam_uid=exam_uid,
                    model_root=ROOT_DIR,
                    studies_root=STUDIES_ROOT,
                    runtime_root=RUNTIME_ROOT,
                    any_mode=any_mode,
                    gradcam=True,
                    venv_dir=MODEL_VENV,
                )
                gradcam = result.get("gradcam") or {}
                # Consumed and stripped client-side by the after_tool_call
                # hook in flow_process.py before the agent ever sees this JSON.
                result["overlay_images"] = _collect_gradcam_overlays(gradcam)
                results.append(result)
            except ValueError as exc:
                log_event("m_0009_1_failure", exam_uid, user_id=user_id, run_id=run_id, agent_id=agent_id, system_id=system_id, reason="not_found")
                raise Exception(
                    f"Exam '{exam_uid}' was not found locally. "
                    "Use the download_studies tool to retrieve this study first."
                ) from exc
            except subprocess.TimeoutExpired as exc:
                log_event("m_0009_1_failure", exam_uid, user_id=user_id, run_id=run_id, agent_id=agent_id, system_id=system_id, reason="timeout")
                detail = _process_log_tail(exc) or "the detector exceeded its time limit"
                raise Exception(
                    f"Tool failed for exam {exam_uid}: {detail}. Please retry."
                ) from exc
            except subprocess.CalledProcessError as exc:
                log_event("m_0009_1_failure", exam_uid, user_id=user_id, run_id=run_id, agent_id=agent_id, system_id=system_id, reason="subprocess")
                detail = _process_log_tail(exc) or f"exit code {exc.returncode}"
                raise Exception(
                    f"Tool failed for exam {exam_uid}: subprocess error: {detail}. "
                    "Please retry."
                ) from exc
            except FileNotFoundError as exc:
                log_event("m_0009_1_failure", exam_uid, user_id=user_id, run_id=run_id, agent_id=agent_id, system_id=system_id, reason="missing_file")
                raise Exception(
                    f"Tool failed for exam {exam_uid}: {exc}. Please retry the tool call."
                ) from exc
            except KeyError as exc:
                log_event("m_0009_1_failure", exam_uid, user_id=user_id, run_id=run_id, agent_id=agent_id, system_id=system_id, reason="report")
                raise Exception(
                    f"Tool failed for exam {exam_uid}: Could not read report.json: {exc}. "
                    "Please retry the tool call."
                ) from exc

            log_event(
                "m_0009_1_success",
                exam_uid,
                user_id=user_id, run_id=run_id, agent_id=agent_id, system_id=system_id,
                request_id=result.get("request_id"),
                gradcam=gradcam.get("status"),
            )

        return json.dumps(results, indent=2, ensure_ascii=False)
