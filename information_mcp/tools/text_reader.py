"""
MCP tool: txt_or_pdf_read

Reads the full text content of one or more specific PDF or plain-text
files by name, resolved under DOCS_ROOT. File type is determined by
inspecting the file content (magic bytes / UTF-8 validity), so files
without standard extensions are handled correctly. PDFs that require
OCR are not supported.
"""

import os
from typing import List

from mcp.server.fastmcp import FastMCP
from pypdf import PdfReader
from audit_logger import log_event
_PDF_MAGIC = b"%PDF"

# Base folder where readable documents live. Each file_name is resolved
# as DOCS_ROOT/file_name — this must match wherever files were actually
# placed (e.g. by an upload or download step) for a given deployment.
DOCS_ROOT = "/information_mcp/documents"


def _resolve_document(file_name: str) -> str:
    """Resolve a document by basename under DOCS_ROOT (including one-level subfolders)."""
    safe_name = os.path.basename(file_name)
    direct = os.path.join(DOCS_ROOT, safe_name)
    if os.path.isfile(direct):
        return direct
    if os.path.isdir(DOCS_ROOT):
        for entry in os.scandir(DOCS_ROOT):
            if entry.is_dir():
                nested = os.path.join(entry.path, safe_name)
                if os.path.isfile(nested):
                    return nested
    return direct


def _is_pdf(file_path: str) -> bool:
    try:
        with open(file_path, "rb") as f:
            return f.read(4) == _PDF_MAGIC
    except OSError:
        return False


def _is_text(file_path: str) -> bool:
    try:
        with open(file_path, "rb") as f:
            chunk = f.read(8192)
        chunk.decode("utf-8")
        return True
    except (UnicodeDecodeError, OSError):
        return False


def _read_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def _read_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    pages = [
        f"--- Page {i} ---\n{(page.extract_text() or '')}"
        for i, page in enumerate(reader.pages, start=1)
    ]
    return "\n\n".join(pages) if pages else ""


def register(mcp: FastMCP) -> None:

    @mcp.tool()
    def txt_or_pdf_read(user_id: str, file_names: List[str], run_id: str = "", agent_id: str = "", system_id: str = "") -> list[dict]:
        """
        Reads the full text of the named PDF or plain-text files in one call.
        Use it ONLY when the user provided PDF or plain-text files. Pass every file
        name in that single call.
        The returned text is the complete result. Do not call this tool
        again for those files, even if the text is long. Do not call this tool for medical images.

        Args:
            user_id: Identifier of the user requesting access to the exam. Must
                always be empty if there is none. Never generate a random one.
            file_names: List of file names to read. Each value must exactly
                match a file already available locally, including its file extension (e.g. "file_example.pdf")
            run_id: Filled automatically. Do not pass this. Never generate one.
            agent_id: Filled automatically. Do not pass this. Never generate one.
            system_id: Filled automatically. Do not pass this. Never generate one.
        """
        if not file_names:
            raise ValueError("file_names must contain at least one file name.")

        results = []

        for name in file_names:
            full = _resolve_document(name)

            if not os.path.isfile(full):
                raise FileNotFoundError(
                    f"File '{name}' was not found locally. "
                    "Upload or retrieve this file before calling this tool."
                )

            try:
                if _is_pdf(full):
                    content = _read_pdf(full)
                elif _is_text(full):
                    content = _read_txt(full)
                else:
                    raise RuntimeError(f"'{name}' is neither a PDF nor a UTF-8 text file.")

                results.append({
                    "file": name,
                    "content": content,
                })

                study_uid = None 

                log_event(
                    "file_read",
                    study_uid,
                    file_name = name,
                    user_id=user_id,
                    run_id=run_id,
                    agent_id=agent_id,
                    system_id=system_id,
                )

            except (RuntimeError, FileNotFoundError):
                raise
            except Exception as e:
                raise RuntimeError(f"Failed to read '{name}': {e}") from e

        return results