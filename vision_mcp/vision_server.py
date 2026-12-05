import os
import shutil
import threading
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from mcp_auth import serve

mcp = FastMCP("vision-mcp-server", host="0.0.0.0", port=8101)  # 1. create empty server

from tools.head_ct_tool import head_ct_vision_tool
head_ct_vision_tool.register(mcp)
from tools import metadata_retrieval_tool, download_studies_tool
metadata_retrieval_tool.register(mcp)
download_studies_tool.register(mcp)

from audit_logger import log_event

_CALLER_KEYS = ("user_id", "run_id", "agent_id", "system_id")
_BLANK_IDS = {"", "None", "...", "MISSING", "UNKNOWN"}


def _clean_id(value) -> str:
    text = "" if value is None else str(value).strip()
    if text in _BLANK_IDS:
        return ""
    return text


def _form_caller(form, request: Request) -> dict:
    return {
        "user_id": _clean_id(form.get("user_id")),
        "run_id": _clean_id(form.get("run_id")),
        "agent_id": _clean_id(form.get("agent_id")),
        "system_id": _clean_id(request.headers.get("x-system-id")),
    }


def _missing_caller(caller: dict) -> str | None:
    for key in _CALLER_KEYS:
        if not caller.get(key):
            return key
    return None

# ── Automatic cleanup of local working copies ───────────────────────────
# Studies and detector runs are both deleted once their folder is an hour
# old. Nothing is spared because a run might still be reading it.
STUDIES_ROOT = "/vision_mcp/studies"
RUNTIME_ROOT = str(head_ct_vision_tool.RUNTIME_ROOT)
MAX_AGE_HOURS = 1
CLEANUP_INTERVAL_SECONDS = 60


# ── New: receive medical files pushed from the agentic flow's setup() stage ──
# Multipart/form-data instead of JSON+base64: request.form() streams the
# upload, and each file is written to disk in chunks, so the server never
# holds a whole study in memory at once (matters for large DICOM series).
# Requires python-multipart to be installed (Starlette's form parser needs it).
@mcp.custom_route("/upload_medical_files", methods=["POST"])
async def upload_medical_files(request: Request) -> JSONResponse:
    form = await request.form()

    study_uid = form.get("study_uid", "unknown_study")
    caller = _form_caller(form, request)
    missing = _missing_caller(caller)
    if missing:
        log_event("uploaded", str(study_uid), **caller, reason=f"missing_{missing}")
        return JSONResponse({"error": f"{missing} is required"}, status_code=400)

    upload_files = form.getlist("files")  # list of starlette.datastructures.UploadFile

    if not upload_files:
        log_event("uploaded", str(study_uid), **caller, reason="no_files")
        return JSONResponse({"error": "no files provided"}, status_code=400)

    study_dir = Path(STUDIES_ROOT) / study_uid
    study_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for upload in upload_files:
        # upload.filename may carry "series_uid/file.dcm" so series stay grouped
        dest = study_dir / upload.filename
        dest.parent.mkdir(parents=True, exist_ok=True)

        with open(dest, "wb") as out:
            while chunk := await upload.read(1024 * 1024):  # 1MB chunks
                out.write(chunk)

        saved.append(str(dest))

    log_event("uploaded", study_uid, **caller, reason="pushed_from_flow", count=len(saved))
    return JSONResponse({"status": "ok", "saved": saved, "count": len(saved)})


def _purge_expired(root: str, store: str) -> None:
    """Delete direct children of root whose mtime is older than MAX_AGE_HOURS."""
    if not os.path.isdir(root):
        return
    cutoff = time.time() - (MAX_AGE_HOURS * 3600)
    for name in os.listdir(root):
        path = os.path.join(root, name)
        try:
            if os.path.getmtime(path) >= cutoff:
                continue
        except OSError:
            continue
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                os.remove(path)
            except OSError as exc:
                print(f"[cleanup] could not remove {path}: {exc}")
                continue
        log_event(
            "deleted",
            name,
            user_id="system",
            run_id="system",
            agent_id="system",
            system_id=os.getenv("MCP_SYSTEM_ID", ""),
            reason="expired",
            store=store,
        )
        print(f"[cleanup] Removed expired {store} {name}")


def _cleanup_expired() -> None:
    """
    Runs forever in a background thread. Every CLEANUP_INTERVAL_SECONDS,
    deletes downloaded studies and detector working directories older than
    one hour. Only the local copies — never the PACS.
    """
    while True:
        try:
            _purge_expired(STUDIES_ROOT, "studies")
            #_purge_expired(RUNTIME_ROOT, "runtime_work")
        except Exception as exc:
            # Never let a cleanup hiccup take down the whole server.
            print(f"[cleanup] Error during cleanup pass: {exc}")

        time.sleep(CLEANUP_INTERVAL_SECONDS)


threading.Thread(target=_cleanup_expired, name="vision-cleanup", daemon=True).start()


if __name__ == "__main__":
    serve(mcp)