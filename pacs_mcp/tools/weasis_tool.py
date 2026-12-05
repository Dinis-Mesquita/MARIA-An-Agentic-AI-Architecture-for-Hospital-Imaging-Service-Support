"""
MCP tool: mint_exam_link

Lets an agent generate short-lived Weasis viewer link(s) for one or more
DICOM studies, by calling the pacs-auth service's /mint-mask endpoint
(see auth_service.py). The agent never sees Orthanc credentials — it
only gets back opaque, expiring weasis:// URIs built from mask tokens
that the proxy validates against Redis.

Accepts study_uids: a list of one or more DICOM StudyInstanceUIDs. For a
single study, pass a list with one item — every study_uid gets its own
link, in one call, instead of the caller looping and calling this tool
repeatedly.

Output is JSON (not prose) so downstream consumers can read each link
without re-parsing text, consistent with search_study's output shape.

Runs inside the "pacs-mcp" container, which is on the same compose
network as "auth". Reach the auth service by its service name
(http://auth:8008), never by localhost/127.0.0.1 — any host-port
mapping in docker-compose.yml is only for direct host access (e.g.
curl-ing the tool minting endpoint from outside docker), it isn't
used for container-to-container traffic.
"""

import json
import os
from typing import List

import requests
from mcp.server.fastmcp import FastMCP
from audit_logger import log_event
# AUTH_SERVICE_URL comes from .env (compose service name "auth" on the internal network).
AUTH_URL = f'{os.getenv("AUTH_SERVICE_URL", "").rstrip("/")}/mint-weasis-mask'
API_KEY = os.getenv("MINT_API_KEY", "")


def _mint_one(user_id: str, study_uid: str, run_id: str = "", agent_id: str = "", system_id: str = "") -> dict:
    try:
        resp = requests.post(
            AUTH_URL,
            json={
                "user_id": user_id,
                "study_uid": study_uid,
                "run_id": run_id,
                "agent_id": agent_id,
            },
            headers={"x-api-key": API_KEY, "x-system-id": system_id or os.getenv("MCP_SYSTEM_ID", "")},
            timeout=10,
        )
    except requests.RequestException as exc:
        return {"study_uid": study_uid, "status": "error", "message": f"Could not reach the auth service ({exc})"}

    if resp.status_code == 401:
        return {"study_uid": study_uid, "status": "error", "message": "Invalid API key when minting the exam link."}
    if resp.status_code == 404:
        return {"study_uid": study_uid, "status": "error", "message": "No study found in the PACS for this study_uid."}
    if resp.status_code == 400:
        detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
        return {"study_uid": study_uid, "status": "error", "message": f"Bad request ({detail})"}
    if resp.status_code != 200:
        return {"study_uid": study_uid, "status": "error", "message": f"Auth service returned {resp.status_code}: {resp.text}"}

    data = resp.json()
    weasis_uri = data.get("weasis_uri")
    if not weasis_uri:
        return {"study_uid": study_uid, "status": "error", "message": "Auth service response did not include a weasis_uri."}

    log_event(
                "weasis_link_created",
                study_uid,
                user_id=user_id,
                run_id=run_id,
                agent_id=agent_id,
                system_id=system_id,
            )

    return {"study_uid": study_uid, "status": "granted", "weasis_uri": weasis_uri}


def register(mcp: FastMCP) -> None:

    @mcp.tool()
    def mint_exam_link(user_id: str, study_uids: List[str], run_id: str = "", agent_id: str = "", system_id: str = "") -> str:
        """
        Generates short-lived Weasis viewer link(s) (weasis:// URIs) so a user can
        open one or more medical imaging studies. Provide study_uids — a list of
        one or more StudyInstanceUIDs — and requires user_id.

        Args:
            user_id: Identifier of the user requesting access to the exam. Must
                always be empty if there is none. Never generate a random one.
            study_uids: One or more DICOM StudyInstanceUIDs to generate viewer
                links for. For a single study, pass a list with one item.
            run_id: Filled automatically. Do not pass this. Never generate one.
            agent_id: Filled automatically. Do not pass this. Never generate one.
            system_id: Filled automatically. Do not pass this. Never generate one.
        """
        if not os.getenv("AUTH_SERVICE_URL"):
            return json.dumps({"error": "AUTH_SERVICE_URL is not set for this tool (check .env / the pacs-mcp service's env)."})
        if not API_KEY:
            return json.dumps({"error": "MINT_API_KEY is not set for this tool (check the pacs-mcp service's env)."})

        resolved = [uid for uid in study_uids if uid]
        if not resolved:
            return json.dumps({
                "error": "No study_uid found to mint a link for. Provide at least one non-empty study_uid in study_uids."
            })

        links = [_mint_one(user_id, uid, run_id, agent_id, system_id) for uid in resolved]
        return json.dumps({"links": links}, indent=2)