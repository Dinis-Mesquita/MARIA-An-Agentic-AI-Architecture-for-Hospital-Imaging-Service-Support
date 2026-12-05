import os
import shutil
import threading
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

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

from mcp_auth import serve

mcp = FastMCP("information-mcp-server", host="0.0.0.0", port=8102)  # 1. create empty server

from tools import text_reader, list_templates, retrieve_template, patient_memory, clinical_knowledge, patient_memory
text_reader.register(mcp)
list_templates.register(mcp)
retrieve_template.register(mcp)


patient_memory.register(mcp)
clinical_knowledge.register(mcp)
patient_memory.register(mcp)

from tools.rag_ich_assistant_2 import rag_ich_tool
rag_ich_tool.register(mcp)

# ── New: receive text/pdf files pushed from the agentic flow's setup() stage ──
# Multipart/form-data, same reasoning as vision-mcp's /upload_medical_files:
# request.form() streams the upload and each file is written in chunks, so
# the server never holds a whole batch in memory at once.
# Requires python-multipart to be installed (Starlette's form parser needs it).
DOCUMENTS_ROOT = "/information_mcp/documents"


@mcp.custom_route("/upload_text_files", methods=["POST"])
async def upload_text_files(request: Request) -> JSONResponse:
    form = await request.form()

    caller = _form_caller(form, request)
    missing = _missing_caller(caller)
    if missing:
        log_event("text_uploaded", "-", **caller, reason=f"missing_{missing}")
        return JSONResponse({"error": f"{missing} is required"}, status_code=400)

    upload_files = [
        item for item in form.getlist("files")
        if hasattr(item, "read") and hasattr(item, "filename")
    ]

    if not upload_files:
        log_event("text_uploaded", "-", **caller, reason="no_files")
        return JSONResponse({"error": "no files provided"}, status_code=400)

    # txt_or_pdf_read resolves files as DOCUMENTS_ROOT/<filename>.
    # Save under that basename and overwrite a previous copy of the same name.
    # The run id stays on the audit event, not in the filename.
    root = Path(DOCUMENTS_ROOT)
    root.mkdir(parents=True, exist_ok=True)

    saved = []
    for upload in upload_files:
        filename = Path(upload.filename or "").name
        if not filename:
            continue

        dest = root / filename
        with open(dest, "wb") as out:
            while chunk := await upload.read(1024 * 1024):  # 1MB chunks
                out.write(chunk)

        saved.append(str(dest))

    if not saved:
        log_event("text_uploaded", "-", **caller, reason="no_files")
        return JSONResponse({"error": "no files provided"}, status_code=400)

    log_event("text_uploaded", "-", **caller, reason="pushed_from_flow", count=len(saved))
    return JSONResponse({"status": "ok", "saved": saved, "count": len(saved)})


# Uploaded text/pdf files are deleted once they are an hour old.
# The RAG scratch sweep is disabled below.
MAX_AGE_HOURS = 1
CLEANUP_INTERVAL_SECONDS = 60
# RAG_RUNTIME_ROOT = str(rag_ich_tool.RUNTIME_ROOT)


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
    """Every minute, delete uploaded documents older than one hour."""
    while True:
        try:
            _purge_expired(DOCUMENTS_ROOT, "documents")
            # _purge_expired(RAG_RUNTIME_ROOT, "rag_runtime")
        except Exception as exc:
            print(f"[cleanup] Error during cleanup pass: {exc}")
        time.sleep(CLEANUP_INTERVAL_SECONDS)


threading.Thread(target=_cleanup_expired, name="information-cleanup", daemon=True).start()


if __name__ == "__main__":
    serve(mcp)