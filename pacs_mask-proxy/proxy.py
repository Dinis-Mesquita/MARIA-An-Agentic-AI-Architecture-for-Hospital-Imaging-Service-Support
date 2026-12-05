"""
Path 2 — DICOM serving (Weasis → proxy → Redis → Orthanc)

Weasis sends requests here with Authorization: Bearer <mask>.
We validate the mask in Redis, strip it, inject Orthanc Basic auth,
and stream DICOM data back. This service never talks to the auth service.

NEW: also serves download masks minted by /mint-download-mask in
auth_service.py, and query masks minted by /mint-query-mask. Every mint
endpoint now tags its Redis value with an explicit "kind" field (view /
download / query) rather than this file inferring the type from which
other fields happen to be present. Download masks are scoped to one
exact path, single-use — unlike view masks, which stay broad on purpose
(Weasis needs many sub-paths per study: series, instances, frames,
rendered, etc) — and query masks, which stay usable across a whole
search's fan-out of sub-requests.
"""

import json        
import logging       
import os
import time          
from pathlib import Path  

import httpx
import redis
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
ORTHANC_URL = os.getenv("ORTHANC_URL", "http://orthanc:8042").rstrip("/")
ORTHANC_USER = os.getenv("ORTHANC_USER", "")
ORTHANC_PASS = os.getenv("ORTHANC_PASS", "")
LOG_DIR = Path("/pacs_mask-proxy/logs")



LOG_DIR.mkdir(parents=True, exist_ok=True)

# Suppress noisy loggers BEFORE attaching any handlers so their output
# never reaches our logger at all. basicConfig would be too late because
# httpx/httpcore (and uvicorn) may already have touched the root logger
# by the time imports finish, making basicConfig a silent no-op.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

# Configurar o nosso logger nomeado directamente em vez de usar basicConfig.
# basicConfig só configura o root logger e só tem efeito se ainda não houver
# handlers — qualquer lib importada antes pode já o ter inicializado.
_formatter = logging.Formatter("%(message)s")  # apenas a mensagem, o JSON já tem toda a informação

# dois handlers: ficheiro persistente (UTF-8 explícito) + stdout para docker logs
_file_handler = logging.FileHandler(LOG_DIR / "proxy.log", encoding="utf-8", mode="a")
_file_handler.setFormatter(_formatter)

_stream_handler = logging.StreamHandler()
_stream_handler.setFormatter(_formatter)

logger = logging.getLogger("pacs.proxy")
logger.setLevel(logging.INFO)
logger.addHandler(_file_handler)
logger.addHandler(_stream_handler)
logger.propagate = False  # evita double-logging pelo root logger (uvicorn tem handlers lá)



# igual ao auth_service
_CALLER_KEYS = ("user_id", "run_id", "agent_id", "system_id")
_BLANK_IDS = {"", "None", "..."}


def _present(value, blank: str = "UNKNOWN") -> str:
    text = "" if value is None else str(value).strip()
    if text in _BLANK_IDS:
        return blank
    return text


def format_audit_line(event: str, outcome: str, user_id, run_id, agent_id, system_id, **fields) -> str:
    """One JSON object per line. Same key order as the MCP lifecycle logs."""
    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "service": "pacs-proxy",
        "event": event,
        "outcome": outcome,
        "user_id": _present(user_id),
        "run_id": _present(run_id),
        "agent_id": _present(agent_id),
        "system_id": _present(system_id),
    }
    for key, value in fields.items():
        if key in record or value is None:
            continue
        if isinstance(value, (int, float, bool, list, dict)):
            record[key] = value
        else:
            record[key] = str(value)
    return json.dumps(record, ensure_ascii=False, separators=(", ", ": "), default=str)


def _audit(event: str, outcome: str, **kwargs) -> None:
    ids = {key: kwargs.pop(key, "") for key in _CALLER_KEYS}
    logger.info("%s", format_audit_line(event, outcome, **ids, **kwargs))


def _correlation_fields(user_id: str, run_id: str, agent_id: str, system_id: str = "") -> dict:
    """Ids stored on the mask. Always returned so every proxy line carries the four fields."""
    return {
        "user_id": user_id or "",
        "run_id": run_id or "",
        "agent_id": agent_id or "",
        "system_id": system_id or "",
    }


#exclui logs dos segmentos que nao sao necessarios
NOISY_SEGMENTS = (
    "/instances/",
    "/frames/",
    "/thumbnail",
    "/rendered",
    "/bulkdata",
)

# Headers que nao sao passados para o orthanc
# frozenset é imutavel e nao pode ser modificada apos ser criada e tem fast lookup
HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
})

app = FastAPI(title="PACS Proxy — mask-gated DICOMweb")
redis_client = redis.Redis(host=REDIS_HOST, port=6379, decode_responses=True)

GRANTED_LOG_TTL = 1800
# Se um access foi logado com sucesso para uma mask, nao logar outro access com sucesso para a mesma mask
def _should_log_granted(mask: str) -> bool:
    """Returns True only once per mask within the TTL period using Redis SETNX."""
    key = f"logged_mask:{mask}"
    if redis_client.setnx(key, "1"): # cria uma chave se nao existir, se ja existir, retorna False
        redis_client.expire(key, GRANTED_LOG_TTL) # define o tempo de expiracao da chave
        return True
    return False # se False, nao logar outro access com sucesso para a mesma mask

def _require_valid_mask(request: Request) -> tuple[str, str | None, str | None, list[str] | None, str, str, str, str, str, str]:
    """
    Returns (mask, study_uid, allowed_path, allowed_path_prefixes, caller_ip, mask_kind, user_id, run_id, agent_id, system_id).

    Every mint endpoint in auth_service.py now writes an explicit "kind"
    field ("view" | "download" | "query") into the JSON it stores under
    mask:{mask} — mask_kind is read straight from that, not inferred from
    which other fields happen to be present:
      - View masks (minted by /mint-weasis-mask): {"kind": "view", "study_uid": ...}.
        allowed_path and allowed_path_prefixes come back as None -> no path
        restriction, exactly like before.
      - Download masks (minted by /mint-download-mask): {"kind": "download",
        "study_uid": ..., "allowed_path": ...}. allowed_path comes back
        set -> caller below must match it exactly.
      - Query masks (minted by /mint-query-mask, used by search_study):
        {"kind": "query", "allowed_path_prefixes": [...]}. There's no
        study_uid at mint time (search_study doesn't have one yet), so
        study_uid comes back as None; allowed_path_prefixes comes back
        set -> caller below must match one of the prefixes.

    Two fallback branches below only matter for masks minted in the brief
    window before this "kind" tagging was deployed — a bare string (the
    old view-mask shape) or untagged JSON (the old download-mask shape).
    Those masks all expire within MASK_TTL_SECONDS regardless, so the
    fallbacks are a self-resolving compatibility shim, not part of the
    steady-state design, and can be deleted once nothing pre-deploy is
    left in Redis.
    """
    caller_ip = request.client.host if request.client else "unknown"  #ip do cliente
    auth = request.headers.get("authorization", "")

    if not auth.startswith("Bearer "):
        
        _audit("dicom_access", "denied",
               reason="missing_bearer_token",
               mask_kind="unknown",
               ip=caller_ip,
               path=str(request.url.path))
        raise HTTPException(401, "Bearer mask required")

    mask = auth.removeprefix("Bearer ").strip()
    raw = redis_client.get(f"mask:{mask}")

    if not raw:
        
        _audit("dicom_access", "denied",
               reason="invalid_or_expired_mask",
               mask_prefix=mask[:8],  # apenas os primeiros 8 chars por seguranca
               mask_kind="unknown",
               ip=caller_ip,
               path=str(request.url.path))
        raise HTTPException(401, "Invalid or expired mask")

    study_uid = None
    allowed_path = None
    allowed_path_prefixes = None
    user_id = ""
    run_id = ""
    agent_id = ""
    system_id = ""

    try:
        entry = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        # Legacy fallback: pre-deploy view mask, stored as a bare string.
        study_uid = raw
        mask_kind = "view"
    else:
        user_id = str(entry.get("user_id") or "")
        run_id = str(entry.get("run_id") or "")
        agent_id = str(entry.get("agent_id") or "")
        system_id = str(entry.get("system_id") or "")
        kind = entry.get("kind")
        if kind == "query":
            allowed_path_prefixes = entry.get("allowed_path_prefixes")
            mask_kind = "query"
        elif kind == "download":
            study_uid = entry.get("study_uid")
            allowed_path = entry.get("allowed_path")
            mask_kind = "download"
        elif kind == "view":
            study_uid = entry.get("study_uid")
            mask_kind = "view"
        else:
            # Legacy fallback: pre-deploy download mask, JSON but no "kind"
            # field yet — recognizable by having study_uid/allowed_path
            # instead.
            study_uid = entry.get("study_uid")
            allowed_path = entry.get("allowed_path")
            mask_kind = "download"

    return mask, study_uid, allowed_path, allowed_path_prefixes, caller_ip, mask_kind, user_id, run_id, agent_id, system_id


# Copia todos os headers da requisicao do Weasis excepto os headers hop-by-hop e Authorization
# (vai substituir pelas credenciais reais do Orthanc)
def _client_headers(request: Request) -> dict[str, str]:
    return {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in HOP_BY_HOP and key.lower() != "authorization"
    }


@app.api_route("/{path:path}", methods=["GET", "POST"]) #, "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"  # pode ser qualquer metodo
# se /patients/123 entao path = patients/123
async def forward_to_orthanc(path: str, request: Request):
    if not ORTHANC_USER or not ORTHANC_PASS:
        raise HTTPException(503, "Orthanc credentials are not configured")

    mask, study_uid, allowed_path, allowed_path_prefixes, caller_ip, mask_kind, user_id, run_id, agent_id, system_id = _require_valid_mask(request)
    ids = _correlation_fields(user_id, run_id, agent_id, system_id)

    # NEW: download masks are exact-path, single-use. Reject any path that
    # doesn't match what /mint-download-mask computed server-side, and burn
    # the mask immediately on a valid match — even if the upstream Orthanc
    # call below ends up failing. View masks (allowed_path is None) skip
    # this entirely and keep their original broad behavior.
    if allowed_path is not None:
        if path != allowed_path:
            _audit("dicom_access", "denied",
                   reason="path_not_allowed_for_download_mask",
                   study_uid=study_uid,
                   mask_prefix=mask[:8],
                   mask_kind=mask_kind,
                   requested_path=path,
                   allowed_path=allowed_path,
                   ip=caller_ip,
                   **ids)
            raise HTTPException(403, "Mask not valid for this path")

        redis_client.delete(f"mask:{mask}")

    # NEW: query masks (search_study) are prefix-matched, not exact-path —
    # one search fans out into /tools/find plus a /series/{id} and
    # /instances/{id}/tags call per series, so this has to allow a handful
    # of paths rather than one. Unlike download masks, a valid match here
    # does NOT burn the mask — it stays usable for the rest of the search's
    # fan-out until its TTL runs out.
    elif allowed_path_prefixes is not None:
        if not any(path == prefix or path.startswith(prefix) for prefix in allowed_path_prefixes):
            _audit("dicom_access", "denied",
                   reason="path_not_allowed_for_query_mask",
                   mask_prefix=mask[:8],
                   mask_kind=mask_kind,
                   requested_path=path,
                   allowed_path_prefixes=allowed_path_prefixes,
                   ip=caller_ip,
                   **ids)
            raise HTTPException(403, "Mask not valid for this path")

    # Log only the first granted request per mask to avoid hundreds of lines when Weasis opens a study
    if _should_log_granted(mask):
        _audit(
            "dicom_access", "granted",
            study_uid=study_uid,
            mask_prefix=mask[:8],
            mask_kind=mask_kind,
            method=request.method,
            path=path,
            ip=caller_ip,
            **ids,
        )

    url = f"{ORTHANC_URL}/{path}"  # constroi a url para o orthanc
    if request.url.query:
        url = f"{url}?{request.url.query}"  # adiciona a query a url

    body = await request.body()
    client = httpx.AsyncClient(
        timeout=None,
        auth=(ORTHANC_USER, ORTHANC_PASS),
    )

    try:
        upstream = await client.send(  # faz a requisicao para o orthanc
            client.build_request(
                request.method,
                url,
                headers=_client_headers(request),
                content=body or None,
            ),
            stream=True,
        )
    except httpx.RequestError as exc:
        await client.aclose()
        
        _audit("dicom_access", "error",
               reason="orthanc_unreachable",
               error=str(exc),
               ip=caller_ip,
               **ids)
        raise HTTPException(502, f"Orthanc unreachable: {exc}") from exc

    # Log Orthanc response status code for every request to track backend health
    if upstream.status_code >= 400 or not any(seg in path for seg in NOISY_SEGMENTS): #loga tudo menos os segmentos que nao sao necessarios, mas continua a logar os erros
        _audit(
            "orthanc_response",
            "success" if upstream.status_code < 400 else "error",
            study_uid=study_uid,
            mask_prefix=mask[:8],
            mask_kind=mask_kind,
            method=request.method,
            path=path,
            status_code=upstream.status_code,
            ip=caller_ip,
            **ids,
        )

    out_headers = {
        k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP
    }

    async def stream():  # stream da resposta do orthanc
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk  # envia o chunk para o cliente
        finally:  # fecha a conexao
            await upstream.aclose()
            await client.aclose()

    if request.method == "HEAD":  # so headers, sem body
        await upstream.aclose()
        await client.aclose()
        return Response(status_code=upstream.status_code, headers=out_headers)

    return StreamingResponse(stream(), status_code=upstream.status_code, headers=out_headers)  # envia a resposta para o cliente