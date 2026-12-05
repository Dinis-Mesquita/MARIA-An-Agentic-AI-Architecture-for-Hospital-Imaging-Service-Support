"""
MCP tool: dicom_metadata

Extracts clinical metadata from every DICOM series of the given
study_uids, without loading pixel data. Each study_uid is resolved to
a local folder under STUDIES_ROOT (populated by download_studies).
One random file is sampled per series and its metadata is returned,
grouped by study and series.
"""

import os
import random
from typing import List

import pydicom
from mcp.server.fastmcp import FastMCP
from audit_logger import log_event, require_caller
# Base folder where downloaded studies live. Each study_uid gets its own
# subfolder here, e.g. STUDIES_ROOT/{study_uid}/{series_uid}/instance_NNNN.dcm
# — this must match download_studies' temp_path for a given deployment.
STUDIES_ROOT = "/vision_mcp/studies"


def _sanitize(value):
    if value is None:
        return ""
    if isinstance(value, pydicom.multival.MultiValue):
        parts = [_sanitize(v) for v in value]
        return ", ".join(part for part in parts if part)
    if isinstance(value, pydicom.valuerep.DSfloat):
        return float(value)
    if isinstance(value, pydicom.valuerep.IS):
        return int(value)
    return str(value).strip()


def _read_metadata(file_path: str) -> dict:
    try:
        dcm = pydicom.dcmread(file_path, stop_before_pixels=True)
    except Exception as e:
        raise RuntimeError(
            f"Could not read DICOM file '{file_path}': {e}"
        ) from e

    raw = {
        "patient_id": getattr(dcm, "PatientID", None),
        "patient_name": getattr(dcm, "PatientName", None),
        "study_date": getattr(dcm, "StudyDate", None),
        "study_instance_uid": getattr(dcm, "StudyInstanceUID", None),
        "series_instance_uid": getattr(dcm, "SeriesInstanceUID", None),
        "modality":           getattr(dcm, "Modality", None),
        "body_part":          getattr(dcm, "BodyPartExamined", None),
        "study_description":  getattr(dcm, "StudyDescription", None),
        "series_description": getattr(dcm, "SeriesDescription", None),
        "patient_age":        getattr(dcm, "PatientAge", None),
        "patient_sex":        getattr(dcm, "PatientSex", None),
        #"rows":               getattr(dcm, "Rows", None),
        #"columns":            getattr(dcm, "Columns", None),
        #"slice_thickness":    getattr(dcm, "SliceThickness", None),
        #"pixel_spacing":      getattr(dcm, "PixelSpacing", None),
        #"manufacturer":       getattr(dcm, "Manufacturer", None),
        #"institution":        getattr(dcm, "InstitutionName", None),
        #"series_number":      getattr(dcm, "SeriesNumber", None),
        #"instance_number":    getattr(dcm, "InstanceNumber", None),
    }
    return {k: _sanitize(v) for k, v in raw.items()}


def _collect_files(folder: str) -> list[str]:
    """Return all files directly inside a folder (non-recursive)."""
    try:
        return [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if os.path.isfile(os.path.join(folder, f))
        ]
    except Exception:
        return []


def register(mcp: FastMCP) -> None:

    @mcp.tool()
    def dicom_metadata(user_id: str, study_uids: List[str], run_id: str = "", agent_id: str = "", system_id: str = "") -> list[dict]:
        """
        Extracts clinical metadata from every DICOM series of the given
        study_uids, without loading pixel data. One random file is sampled
        per series and metadata is returned grouped by study and series.
        Use this before any analysis or reporting step to understand what
        imaging data is available. Do not call this tool again for the same study.
        This tool does NOT download any studies.

        Args:
            user_id: Identifier of the user requesting access to the exam. Must
                always be empty if there is none. Never generate a random one.
            study_uids: List of DICOM StudyInstanceUIDs to inspect. Each
                value must exactly match a study_uid already downloaded
                locally (e.g. via the download_studies tool).
            run_id: Filled automatically. Do not pass this. Never generate one.
            agent_id: Filled automatically. Do not pass this. Never generate one.
            system_id: Filled automatically. Do not pass this. Never generate one.
                The call is refused when user_id, run_id, agent_id, or system_id is missing.
        """
        require_caller(
            "metadata_retrieval",
            study_uids[0] if study_uids else "-",
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            system_id=system_id,
        )
        if not study_uids:
            raise ValueError("study_uids must contain at least one StudyInstanceUID.")

        results = []

        for study_uid in study_uids:
            study_path = os.path.join(STUDIES_ROOT, study_uid)

            if not os.path.isdir(study_path):
                raise FileNotFoundError(
                    f"Study '{study_uid}' was not found locally. "
                    "Retrieve or upload a study first."
                )

            series_dirs = sorted(
                (e for e in os.scandir(study_path) if e.is_dir()),
                key=lambda e: e.name,
            )

            if not series_dirs:
                raise FileNotFoundError(f"No series sub-folders found for study '{study_uid}'.")

            for series_entry in series_dirs:
                files = _collect_files(series_entry.path)
                if not files:
                    continue

                sampled = random.choice(files)
                metadata = _read_metadata(sampled)

                results.append({

                    "patient_id": metadata.get("patient_id"),
                    "patient_name": metadata.get("patient_name"),
                    "study_date": metadata.get("study_date"),
                    "study_id": study_uid,
                    "series_id": series_entry.name,
                    "sampled_file": os.path.basename(sampled),
                    "modality": metadata.get("modality"),
                    "body_part": metadata.get("body_part"),
                    "patient_age": metadata.get("patient_age"),
                    "patient_sex": metadata.get("patient_sex"),
                    "study_description": metadata.get("study_description") or "",
                    "series_description": metadata.get("series_description") or "",
                })

                log_event(
                    "metadata_retrieval",
                    study_uid,
                    user_id=user_id,
                    run_id=run_id,
                    agent_id=agent_id,
                    system_id=system_id,
                )

        if not results:
            raise FileNotFoundError("No readable DICOM series found for any of the given study_uids.")

        return results