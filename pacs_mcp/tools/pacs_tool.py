
"""
MCP tool: pacs_query_tool

Looks up a study (and its series) from Orthanc's REST API, by patient
name/ID, accession number, study date, and/or modality. Read-only
metadata only — no pixel data, no DICOM file bytes.

HOW CREDENTIALS WORK (the "mask" system)
------------------------------------------
This tool never sees the real PACS credentials. It mints a short-lived
query mask from auth_service, sends that to proxy.py, which is the
only service that ever injects real credentials into the request.
Unlike download_studies_tool's mask, a query mask isn't scoped to one
study (pacs_query_tool usually doesn't have a study_uid yet — that's what
it's for) — it's scoped instead to the fixed set of read-only paths
this tool calls (tools/find, series/*, instances/*/tags), and stays
usable for the rest of a search's fan-out rather than being burned
after one request.

This is a different trust boundary than mint_exam_link_tool.py:
- mint_exam_link produces a link a human clicks, so credentials must
  never be embedded in it.
- pacs_query_tool runs entirely server-side; the response is sanitized
  JSON the agent reasons over, nothing the user clicks on.

Output is a JSON string (not prose) so downstream agents/tools — e.g.
the viewer task that expects {query_result} with a total_results and
studies[] shape — can parse it directly instead of re-extracting a
study_uid out of indented text. Each study entry has study_uid as a
plain top-level field specifically so it's a one-line lookup for
whatever consumes this next (e.g. ["studies"][0]["study_uid"]).

Runs inside the "pacs-mcp" container, reaching the proxy by its compose
service name (http://proxy:8042) — not via the 127.0.0.1:8000 host
port mapping in docker-compose.yml, which only works for host access
and is unreachable from inside another container.
"""

import json
import os
from typing import Dict, List, Optional

import httpx
from mcp.server.fastmcp import FastMCP
from audit_logger import log_event

AUTH_SERVICE_URL = f'{os.getenv("AUTH_SERVICE_URL", "").rstrip("/")}/mint-query-mask'
PROXY_URL = os.getenv("PROXY_URL", "").rstrip("/")
MINT_API_KEY = os.getenv("MINT_API_KEY", "")

_MAX_RESULTS = 25

# Maps tool input fields -> DICOM tags Orthanc's /tools/find understands.
_SEARCHABLE_TAGS = {
    "study_uid": "StudyInstanceUID",
    "patient_name": "PatientName",
    "patient_id": "PatientID",
    "accession_number": "AccessionNumber",
    "study_date": "StudyDate",          # DICOM format YYYYMMDD, or a range "YYYYMMDD-YYYYMMDD"
    "modality": "ModalitiesInStudy",
}



# ── Get a reusable query mask from auth_service ─────────────────────────
def _mint_query_mask(user_id: str, run_id: str = "", agent_id: str = "", system_id: str = "") -> dict:
    """
    Returns {"mask": "<token>", "allowed_path_prefixes": [...]}.
    Raises RuntimeError with a plain-language message on any auth_service
    error (bad API key, unreachable, ...) instead of leaking a raw httpx
    error — same style as mint_exam_link_tool's _mint_one.
    """
    if not MINT_API_KEY:
        raise RuntimeError("MINT_API_KEY is not configured for this tool.")

    try:
        response = httpx.post(
            AUTH_SERVICE_URL,
            json={"user_id": user_id, "run_id": run_id, "agent_id": agent_id},
            headers={"x-api-key": MINT_API_KEY, "x-system-id": system_id or os.getenv("MCP_SYSTEM_ID", "")},
            timeout=15,
        )
    except httpx.RequestError as exc:
        raise RuntimeError(f"Could not reach the auth service ({exc})") from exc

    if response.status_code == 401:
        raise RuntimeError("Invalid API key when minting the query mask.")
    if response.status_code == 400:
        detail = response.json().get("detail", response.text) if response.headers.get("content-type", "").startswith("application/json") else response.text
        raise RuntimeError(f"Bad request ({detail})")
    if response.status_code == 503:
        raise RuntimeError("The auth service is not fully configured (check its environment).")
    if response.status_code != 200:
        raise RuntimeError(f"Auth service returned {response.status_code}: {response.text[:200]}")

    return response.json()


def _present(*sources: dict, key: str) -> str:
    """First non-empty value for key across the tag dicts, or "" if none."""
    for source in sources:
        value = source.get(key) if isinstance(source, dict) else None
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _result_json(filters: Dict[str, str], studies: List[dict], error: Optional[str] = None) -> str:
    """
    Single place that shapes every return path into the same JSON structure,
    so a caller never has to handle "sometimes prose, sometimes JSON, sometimes
    an error string" — total_results and studies[] are always present.
    Pretty-printed (indent=2) for readability in logs and easier scanning by
    smaller models, rather than one unbroken line.
    """
    payload = {
        "filters_used": filters,
        "total_results": len(studies),
        "studies": studies,
    }
    if error:
        payload["error"] = error
    return json.dumps(payload, default=str, indent=2)

def register(mcp: FastMCP) -> None:

    @mcp.tool()
    def pacs_query_tool(
        user_id: str,
        study_uid: Optional[str] = None,
        patient_name: Optional[str] = None,
        patient_id: Optional[str] = None,
        accession_number: Optional[str] = None,
        study_date: Optional[str] = None,
        modality: Optional[str] = None,
        run_id: str = "",
        agent_id: str = "",
        system_id: str = "",
    ) -> str:
        """
        Searches Orthanc for studies matching study_uid, patient name, patient ID,
        accession number, study date, and/or modality (up to 25 results). Returns
        the study header without downloading images: patient id, patient name,
        patient age, patient sex, study date, study description, and for each
        series the series UID, modality, instance count, body part, and series
        description. A header field that is absent in the PACS is returned as
        an empty string, not omitted. StudyID is not returned. No pixel data.
        At least one search field must be provided but leave the others blank
        if you lack information and do not attempt to make up information in
        any way. This tool does not download
        the studies, it only searches for them.

        Args:
            study_uid: StudyInstanceUID, if already known.
            patient_name: Patient name, supports partial/wildcard matching.
            patient_id: Patient ID / MRN.
            accession_number: Accession number of the study.
            study_date: DICOM date YYYYMMDD, or a range 'YYYYMMDD-YYYYMMDD'.
            modality: Modality present in the study, e.g. CT, MR, CR.
            user_id: Identifier of the user requesting information. Must always be empty if there is none. Never generate a random one.
            run_id: Filled automatically. Do not pass this. Never generate one.
            agent_id: Filled automatically. Do not pass this. Never generate one.
            system_id: Filled automatically. Do not pass this. Never generate one.
        """
        local_vars = {
            "study_uid": study_uid,
            "patient_name": patient_name,
            "patient_id": patient_id,
            "accession_number": accession_number,
            "study_date": study_date,
            "modality": modality,
        }
        filters = {
            tag: str(local_vars[field])
            for field, tag in _SEARCHABLE_TAGS.items()
            if local_vars.get(field)
        }
        if not filters:
            return _result_json(
                filters={},
                studies=[],
                error="Provide at least one of study_uid, patient_name, patient_id, accession_number, study_date, modality.",
            )

        find_query = {
            "Level": "Study",
            "Query": filters,
            "Expand": True,
            "CaseSensitive": False,
            "Limit": _MAX_RESULTS,
        }

        try:
            mask_info = _mint_query_mask(user_id, run_id, agent_id, system_id)
        except RuntimeError as exc:
            return _result_json(filters=filters, studies=[], error=str(exc))

        mask = mask_info["mask"]
        request_headers = {"Authorization": f"Bearer {mask}"}

        try:
            with httpx.Client(timeout=30, headers=request_headers) as client:
                resp = client.post(f"{PROXY_URL}/tools/find", json=find_query)
                if resp.status_code == 401:
                    return _result_json(filters=filters, studies=[], error="Query mask invalid or expired.")
                if resp.status_code == 403:
                    return _result_json(filters=filters, studies=[], error="Mask not valid for this path.")
                if resp.status_code == 502:
                    return _result_json(filters=filters, studies=[], error=f"Orthanc unreachable via the proxy: {resp.text[:200]}")
                if resp.status_code != 200:
                    return _result_json(filters=filters, studies=[], error=f"Proxy returned {resp.status_code}: {resp.text[:200]}")
                studies_raw = resp.json()

                if not studies_raw:
                    return _result_json(filters=filters, studies=[])

                studies = []
                #print(f"Studies_RAW: {studies_raw}")
                for study in studies_raw:
                    study_tags = study.get("MainDicomTags", {})
                    patient_tags = study.get("PatientMainDicomTags", {})

                    series_info = []
                    header = {}
                    for series_id in study.get("Series", []):
                        try:
                            series_resp = client.get(f"{PROXY_URL}/series/{series_id}")
                            series_resp.raise_for_status()
                            series_data = series_resp.json()
                            instance_ids = series_data.get("Instances", [])
                            indexed_tags = series_data.get("MainDicomTags", {})

                            # Header only. The instance tags call does not download pixels.
                            full_tags = {}
                            if instance_ids:
                                try:
                                    tags_resp = client.get(
                                        f"{PROXY_URL}/instances/{instance_ids[0]}/tags",
                                        params={"simplify": "true"},
                                    )
                                    tags_resp.raise_for_status()
                                    full_tags = tags_resp.json()
                                except httpx.HTTPError:
                                    pass  # fall back to the indexed subset only, below

                            tags = full_tags if full_tags else indexed_tags
                            if tags and not header:
                                header = tags

                            series_info.append({
                                "series_uid": _present(indexed_tags, tags, key="SeriesInstanceUID"),
                                "modality": _present(indexed_tags, tags, key="Modality"),
                                "number_of_instances": len(instance_ids),
                                "body_part": _present(tags, indexed_tags, key="BodyPartExamined"),
                                "series_description": _present(tags, indexed_tags, key="SeriesDescription"),
                            })
                        except httpx.HTTPError:
                            continue  # skip a series we couldn't read rather than failing the whole search


                    study_uid_result = _present(study_tags, header, key="StudyInstanceUID")
                    patient = {
                        "PatientID": _present(patient_tags, header, key="PatientID"),
                        "PatientName": _present(patient_tags, header, key="PatientName"),
                        "PatientAge": _present(patient_tags, header, key="PatientAge"),
                        "PatientSex": _present(patient_tags, header, key="PatientSex"),
                    }
                    study_fields = {
                        "StudyInstanceUID": study_uid_result,
                        "StudyDate": _present(study_tags, header, key="StudyDate"),
                        "StudyDescription": _present(study_tags, header, key="StudyDescription"),
                    }

                    studies.append({
                        # Top-level, flat field — the one thing downstream tools/agents
                        # should reach for first, no digging through nested tags needed.
                        "study_uid": study_uid_result,
                        # Orthanc's internal resource ID — NOT a DICOM identifier, never
                        # use this where a study_uid is expected (e.g. mint_exam_link).
                        #"orthanc_internal_id": study.get("ID"),
                        "patient": patient,
                        "study": study_fields,
                        #"is_stable": study.get("IsStable"),
                        #"last_update": study.get("LastUpdate"),
                        "series": series_info,
                    })

                    log_event(
                        "successful_pacs_query",
                        study_uid_result,
                        user_id=user_id,
                        run_id=run_id,
                        agent_id=agent_id,
                        system_id=system_id,
                    )

        except httpx.RequestError as exc:
            return _result_json(filters=filters, studies=[], error=f"Could not reach the proxy ({exc}).")

        return _result_json(filters=filters, studies=studies)




