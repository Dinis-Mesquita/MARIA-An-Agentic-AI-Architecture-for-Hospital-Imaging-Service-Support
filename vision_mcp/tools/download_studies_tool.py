"""
MCP tool: download_studies

WHAT THIS TOOL DOES
--------------------
Given one or more StudyInstanceUIDs, this tool downloads the full study
from the PACS and saves it organized by series, under STUDIES_ROOT:

    {STUDIES_ROOT}/{StudyInstanceUID}/{SeriesInstanceUID}/instance_0000.dcm
                                                          instance_0001.dcm

HOW IT GETS THE DATA
---------------------
Standard DICOMweb WADO-RS retrieve:

    GET /dicom-web/studies/{StudyInstanceUID}

Works against any conformant PACS, not just Orthanc.

HOW CREDENTIALS WORK (the "mask" system)
------------------------------------------
This tool never sees the real PACS credentials. It mints a short-lived,
single-use token from auth_service, sends that to proxy.py, which is
the only service that ever injects real credentials into the request.

HOW SERIES ORGANIZATION WORKS
-------------------------------
WADO-RS returns all instances in one big multipart HTTP response.
We can't reliably know the series UID from the MIME headers (Orthanc
doesn't include Content-Location), so we:
  1. Stream everything into a flat temporary folder first
     ({STUDIES_ROOT}/{study_uid}/_flat/instance_0000.dcm ...)
  2. After the download is complete, read the SeriesInstanceUID tag
     from each .dcm file using pydicom (header only, no pixel data)
  3. Move each file to its correct series subfolder
     ({STUDIES_ROOT}/{study_uid}/{series_uid}/instance_NNNN.dcm)
  4. Delete the flat folder

HUMAN-IN-THE-LOOP
------------------
This tool does NOT implement approval logic itself. Approval happens
one layer up, in flow_process._worker_new, via a before_tool_call hook
(register_before_tool_call_hook) that intercepts calls to this tool,
blocks for user selection, and rewrites the incoming study_uids before
this tool ever sees them. By the time download_studies executes, the
user has already approved every UID in the list.
"""

import json
import os
import re
import shutil
from typing import Any, Dict, List, Optional

import httpx
import pydicom
from mcp.server.fastmcp import FastMCP
from audit_logger import log_event
# ── Configuration ──────────────────────────────────────────────────────────
AUTH_SERVICE_URL = f'{os.getenv("AUTH_SERVICE_URL", "").rstrip("/")}/mint-download-mask'
PROXY_URL = os.getenv("PROXY_URL", "").rstrip("/")
MINT_API_KEY = os.getenv("MINT_API_KEY", "")

# Base folder where downloaded studies are saved. Each study_uid gets its
# own subfolder here — this must match the STUDIES_ROOT used by
# dicom_metadata and m0009_1 for a given deployment.
STUDIES_ROOT = "/vision_mcp/studies"

_FLAT_STAGING_DIR = "_flat"
NETWORK_CHUNK_SIZE = 65536


# ── Step 1: get a one-time download token from auth_service ────────────
def _mint_download_mask(study_uid: str, user_id: str, run_id: str = "", agent_id: str = "", system_id: str = "") -> dict:
    """
    Returns {"mask": "<token>", "allowed_path": "dicom-web/studies/..."}.
    Raises RuntimeError with a plain-language message on any auth_service
    error (bad API key, study not found, unreachable, ...) instead of
    leaking a raw httpx error — same style as mint_exam_link's _mint_one.
    """
    if not MINT_API_KEY:
        raise RuntimeError("MINT_API_KEY is not configured for this tool.")

    try:
        response = httpx.post(
            AUTH_SERVICE_URL,
            json={"user_id": user_id, "study_uid": study_uid, "run_id": run_id, "agent_id": agent_id},
            headers={"x-api-key": MINT_API_KEY, "x-system-id": system_id or os.getenv("MCP_SYSTEM_ID", "")},
            timeout=15,
        )
    except httpx.RequestError as exc:
        raise RuntimeError(f"Could not reach the auth service ({exc})") from exc

    if response.status_code == 401:
        raise RuntimeError("Invalid API key when minting the download mask.")
    if response.status_code == 404:
        raise RuntimeError("No study found in the PACS for this study_uid.")
    if response.status_code == 400:
        detail = response.json().get("detail", response.text) if response.headers.get("content-type", "").startswith("application/json") else response.text
        raise RuntimeError(f"Bad request ({detail})")
    if response.status_code != 200:
        raise RuntimeError(f"Auth service returned {response.status_code}: {response.text[:200]}")

    return response.json()


# ── Step 2: stream the WADO-RS multipart response into a flat folder ───
def _stream_to_flat_folder(
    response: httpx.Response, content_type: str, flat_dir: str
) -> List[str]:
    """
    A WADO-RS response for a whole study looks like this:

        --boundary123
        Content-Type: application/dicom

        <raw bytes of instance 1>
        --boundary123
        Content-Type: application/dicom

        <raw bytes of instance 2>
        --boundary123--              <- trailing "--" means no more parts

    At this stage we don't know (or care) which series each instance
    belongs to — we just split on the boundary markers and write each
    instance as its own .dcm file into a flat staging folder.
    Series organization happens in the next step, using pydicom.

    The state machine:
        PREAMBLE -> skip everything before the first boundary marker
        HEADERS  -> skip the small per-part MIME headers (we don't need them here)
        BODY     -> stream raw instance bytes to disk until the next boundary
    """
    boundary_match = re.search(r'boundary="?([^";]+)"?', content_type)
    if not boundary_match:
        raise ValueError(f"No multipart boundary in Content-Type: {content_type!r}")
    boundary_marker = b"--" + boundary_match.group(1).encode()

    os.makedirs(flat_dir, exist_ok=True)

    saved_paths: List[str] = []
    instance_number = 0
    pending_bytes = b""
    state = "PREAMBLE"
    current_output_file = None

    try:
        for network_chunk in response.iter_bytes(NETWORK_CHUNK_SIZE):
            pending_bytes += network_chunk

            # Process as much of the buffer as possible before reading
            # the next chunk from the network.
            while True:

                if state == "PREAMBLE":
                    # Skip everything before the very first boundary.
                    idx = pending_bytes.find(boundary_marker)
                    if idx == -1:
                        break
                    pending_bytes = pending_bytes[idx + len(boundary_marker):]
                    state = "HEADERS"

                elif state == "HEADERS":
                    # Skip the per-part MIME headers — we'll read the
                    # series UID from the DICOM file itself later.
                    idx = pending_bytes.find(b"\r\n\r\n")
                    if idx == -1:
                        break
                    pending_bytes = pending_bytes[idx + 4:]

                    output_path = os.path.join(flat_dir, f"instance_{instance_number:04d}.dcm")
                    instance_number += 1
                    current_output_file = open(output_path, "wb")
                    saved_paths.append(output_path)
                    state = "BODY"

                elif state == "BODY":
                    idx = pending_bytes.find(boundary_marker)

                    if idx == -1:
                        # Boundary not yet visible. Flush everything except
                        # the last few bytes — the boundary might be split
                        # across this chunk and the next one.
                        if len(pending_bytes) > len(boundary_marker):
                            safe = len(pending_bytes) - len(boundary_marker)
                            current_output_file.write(pending_bytes[:safe])
                            pending_bytes = pending_bytes[safe:]
                        break

                    # Found the next boundary: write the tail of this instance.
                    tail = pending_bytes[:idx]
                    if tail.endswith(b"\r\n"):
                        # MIME puts a line break before each boundary —
                        # that's formatting, not part of the DICOM file.
                        tail = tail[:-2]

                    current_output_file.write(tail)
                    current_output_file.close()
                    current_output_file = None
                    pending_bytes = pending_bytes[idx + len(boundary_marker):]

                    if pending_bytes[:2] == b"--":
                        # Closing boundary (--boundary123--): we're done.
                        return saved_paths

                    state = "HEADERS"

    finally:
        if current_output_file is not None and not current_output_file.closed:
            current_output_file.close()

    return saved_paths


# ── Step 3: reorganize flat files into per-series subfolders ──────────
def _organize_by_series(flat_paths: List[str], study_dir: str) -> dict:
    """
    Reads the SeriesInstanceUID DICOM tag from each file
    (header only — pydicom's stop_before_pixels=True means it never
    loads the actual image data, so this is fast even for large files),
    then moves each file to:

        {study_dir}/{SeriesInstanceUID}/instance_NNNN.dcm

    Returns a dict mapping series_uid -> list of final file paths.
    """
    series_counters: dict = {}
    series_files: dict = {}

    for flat_path in flat_paths:
        try:
            # Read only the DICOM header — no pixel data loaded.
            ds = pydicom.dcmread(flat_path, stop_before_pixels=True)
            series_uid = str(ds.SeriesInstanceUID)
        except Exception:
            # Malformed DICOM file or missing tag — put it in a fallback
            # folder rather than crashing the whole study.
            series_uid = "unknown_series"

        series_dir = os.path.join(study_dir, series_uid)
        os.makedirs(series_dir, exist_ok=True)

        instance_number = series_counters.get(series_uid, 0)
        series_counters[series_uid] = instance_number + 1

        dest_path = os.path.join(series_dir, f"instance_{instance_number:04d}.dcm")
        shutil.move(flat_path, dest_path)

        if series_uid not in series_files:
            series_files[series_uid] = []
        series_files[series_uid].append(dest_path)

    return series_files


# ── Step 4: orchestrate mask + download + organize for one study ───────
def _download_one_study(study_uid: str, user_id: str, run_id: str = "", agent_id: str = "", system_id: str = "") -> dict:
    mask_info = _mint_download_mask(study_uid, user_id, run_id, agent_id, system_id)
    mask = mask_info["mask"]
    allowed_path = mask_info["allowed_path"]

    download_url = f"{PROXY_URL}/{allowed_path}"
    request_headers = {
        "Authorization": f"Bearer {mask}",
        "Accept": "multipart/related; type=application/dicom",
    }

    study_dir = os.path.join(STUDIES_ROOT, study_uid)
    flat_dir = os.path.join(study_dir, _FLAT_STAGING_DIR)

    # Stream all instances into the flat staging folder first.
    try:
        with httpx.stream("GET", download_url, headers=request_headers, timeout=None) as response:
            if response.status_code == 401:
                raise RuntimeError("Download mask invalid or expired.")
            if response.status_code == 403:
                raise RuntimeError("Mask not valid for this path (wrong path, or a single-use download mask already spent).")
            if response.status_code == 502:
                response.read()  # need the body before .text is usable on a streamed response
                raise RuntimeError(f"Orthanc unreachable via the proxy: {response.text[:200]}")
            if response.status_code != 200:
                response.read()
                raise RuntimeError(f"Proxy returned {response.status_code}: {response.text[:200]}")
            content_type = response.headers.get("Content-Type", "")
            flat_paths = _stream_to_flat_folder(response, content_type, flat_dir)
    except httpx.RequestError as exc:
        raise RuntimeError(f"Could not reach the proxy ({exc})") from exc

    # Reorganize into per-series subfolders using DICOM header tags.
    series_files = _organize_by_series(flat_paths, study_dir)

    # Clean up the now-empty staging folder.
    shutil.rmtree(flat_dir, ignore_errors=True)

    total_instances = sum(len(f) for f in series_files.values())

    return {
        "study_uid": study_uid,
        #"saved_to": study_dir,
        "series": {
            uid: {"instance_count": len(files)}
            for uid, files in series_files.items()
        },
        "total_series": len(series_files),
        "total_instances": total_instances,
    }


def register(mcp: FastMCP) -> None:

    # Approval (which study_uids are allowed) is decided entirely upstream,
    # by the before_tool_call hook in flow_process._worker_new. This tool
    # just downloads whatever study_uids it's called with.
    @mcp.tool()
    def download_studies(
        user_id: str,
        study_uids: List[str],
        run_id: str = "",
        agent_id: str = "",
        system_id: str = "",
    ) -> str:
        """
        Retrieves and downloads DICOM studies.

        Call this tool whenever the user requests to retrieve or download a study
        and a Study Instance UID is already known.

        Args:
            user_id: Identifier of the user requesting access to the exam. Must
                always be empty if there is none. Never generate a random one.
            study_uids: List of DICOM StudyInstanceUIDs for the studies to
                retrieve. Each value must exactly match the 'study_uid' field
                returned by search_study. Never derive, transform, or guess
                these values.
            run_id: Filled automatically. Do not pass this. Never generate one.
            agent_id: Filled automatically. Do not pass this. Never generate one.
            system_id: Filled automatically. Do not pass this. Never generate one.

        """
        if not study_uids:
            raise ValueError("study_uids must contain at least one StudyInstanceUID.")

        downloaded = []
        for study_uid in study_uids:

            study_dir = os.path.join(STUDIES_ROOT, study_uid)
            if not os.path.exists(study_dir):
                
                downloaded.append(_download_one_study(study_uid, user_id, run_id, agent_id, system_id))
                log_event(
                    "downloaded",
                    study_uid,
                    user_id=user_id,
                    run_id=run_id,
                    agent_id=agent_id,
                    system_id=system_id,
                )

            else:
                downloaded.append({
                    "study_uid": study_uid,
                    "status": "already_in_cache",
                    #"saved_to": study_dir,
                })
                log_event(
                    "already_in_cache",
                    study_uid,
                    user_id=user_id,
                    run_id=run_id,
                    agent_id=agent_id,
                    system_id=system_id,
                )

        return json.dumps({"Retrieved Studies": downloaded}, indent=2, default=str)