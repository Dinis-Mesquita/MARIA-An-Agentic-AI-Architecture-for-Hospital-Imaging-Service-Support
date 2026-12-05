"""
Path 1 — Mask minting (agent → auth → Redis)

The CrewAI tool POSTs /mint-mask with an API key and a study UID.
We store a short-lived opaque mask in Redis and return a weasis:// URL.
Real Orthanc credentials never leave the proxy.
"""

import json          
import logging       
import os
import secrets
import time          
from pathlib import Path  
from urllib.parse import quote

import httpx
import redis
from fastapi import FastAPI, HTTPException, Request

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
MINT_API_KEY = os.getenv("MINT_API_KEY", "")
PUBLIC_DICOMWEB_URL = os.getenv("PUBLIC_DICOMWEB_URL", "").rstrip("/")
MASK_TTL_SECONDS = int(os.getenv("MASK_TTL_SECONDS", "1200"))
LOG_DIR = Path("/pacs_mask-proxy/logs")

# Needed only to verify a study_uid actually exists before minting a mask for it.
ORTHANC_URL = os.getenv("ORTHANC_URL", "http://orthanc:8042").rstrip("/")
ORTHANC_USER = os.getenv("ORTHANC_USER", "")
ORTHANC_PASS = os.getenv("ORTHANC_PASS", "")


LOG_DIR.mkdir(parents=True, exist_ok=True)

# Suppress noisy loggers BEFORE attaching any handlers so their output
# never reaches our logger at all. basicConfig would be too late because
# uvicorn may already have touched the root logger by the time imports
# finish, making basicConfig a silent no-op.
logging.getLogger("uvicorn").setLevel(logging.WARNING)
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

# Configurar o nosso logger nomeado directamente em vez de usar basicConfig.
# basicConfig só configura o root logger e só tem efeito se ainda não houver
# handlers — qualquer lib importada antes pode já o ter inicializado.
_formatter = logging.Formatter("%(message)s")  # apenas a mensagem, o JSON já tem toda a informação

# dois handlers: ficheiro persistente (UTF-8 explícito) + stdout para docker logs
_file_handler = logging.FileHandler(LOG_DIR / "auth.log", encoding="utf-8", mode="a")
_file_handler.setFormatter(_formatter)

_stream_handler = logging.StreamHandler()
_stream_handler.setFormatter(_formatter)

logger = logging.getLogger("pacs.auth")
logger.setLevel(logging.INFO)
logger.addHandler(_file_handler)
logger.addHandler(_stream_handler)
logger.propagate = False  # evita double-logging pelo root logger (uvicorn tem handlers lá)



# funcao auxiliar que escreve uma linha de log estruturada em JSON
# event: o que aconteceu (ex: "mint_mask")
# outcome: resultado (ex: "granted", "denied", "error")
# **kwargs: campos extra (ip, study_uid, etc)
_CALLER_KEYS = ("user_id", "run_id", "agent_id", "system_id")
_PLACEHOLDER_IDS = {"", "None", "...", "MISSING", "UNKNOWN"}


def _clean_id(value) -> str:
    text = "" if value is None else str(value).strip()
    if text in _PLACEHOLDER_IDS:
        return ""
    return text


def _caller(body, request: Request) -> dict:
    """The four caller ids. Blank or placeholder values stay empty so a grant can be refused."""
    source = body if isinstance(body, dict) else {}
    return {
        "user_id": _clean_id(source.get("user_id")),
        "run_id": _clean_id(source.get("run_id")),
        "agent_id": _clean_id(source.get("agent_id")),
        "system_id": _clean_id(request.headers.get("x-system-id")),
    }


def _present(value, blank: str = "MISSING") -> str:
    text = "" if value is None else str(value).strip()
    if text in {"", "None", "..."}:
        return blank
    return text


def format_audit_line(event: str, outcome: str, user_id, run_id, agent_id, system_id, **fields) -> str:
    """One JSON object per line. Same key order as the MCP lifecycle logs and the proxy."""
    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "service": "pacs-auth",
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


def _audit(event: str, outcome: str, caller: dict, **kwargs) -> None:
    logger.info("%s", format_audit_line(
        event,
        outcome,
        caller.get("user_id"),
        caller.get("run_id"),
        caller.get("agent_id"),
        caller.get("system_id"),
        **kwargs,
    ))


def _require_caller(event: str, caller: dict, caller_ip: str) -> None:
    """A mask is only minted when all four ids are present."""
    for key in _CALLER_KEYS:
        if not caller.get(key):
            _audit(event, "denied", caller, reason=f"missing_{key}", ip=caller_ip)
            raise HTTPException(400, f"{key} is required")


app = FastAPI(title="PACS Auth — mask minting")
redis_client = redis.Redis(host=REDIS_HOST, port=6379, decode_responses=True)  # conecta ao redis


def _build_weasis_uri(study_uid: str, mask: str) -> str:
    # transforma o comando do weasis para um url
    command = (
        f'$dicom:rs --url "{PUBLIC_DICOMWEB_URL}" '
        f'-r "studyUID={study_uid}" '   # filtra pelo studyUID
        f'-H "Authorization: Bearer {mask}"'  # adiciona o token ao header
    )
    return f"weasis://?{quote(command, safe='')}"


# Verifica se o study_uid existe mesmo no Orthanc antes de gerar uma mask.
# Sem isto, o /mint-mask gera uma mask valida para qualquer study_uid, mesmo
# que esse estudo nao exista — falha "closed" (False) se nao conseguir confirmar.
async def _study_exists(study_uid: str) -> bool | None:
    """
    Returns True if confirmed present, False if confirmed absent, or None if
    we couldn't determine either way (e.g. Orthanc unreachable) — so a
    transient failure to check isn't reported to the caller as a false
    "study not found".
    """
    try:
        async with httpx.AsyncClient(
            timeout=10,
            auth=(ORTHANC_USER, ORTHANC_PASS)
        ) as client:

            resp = await client.get(
                f"{ORTHANC_URL}/dicom-web/studies",
                params={"StudyInstanceUID": study_uid},
            )

            resp.raise_for_status()

            studies = resp.json()
            

            return len(studies) > 0

    except Exception:
        return None


@app.post("/mint-weasis-mask")
async def mint_mask(request: Request):
    caller_ip = request.client.host if request.client else "unknown"  # ip para o log

    body = await request.json()
    caller = _caller(body, request)

    if not MINT_API_KEY:
        _audit("mint_weasis_mask", "error", caller, reason="MINT_API_KEY_not_configured", ip=caller_ip)
        raise HTTPException(503, "MINT_API_KEY is not configured")

    if request.headers.get("x-api-key", "") != MINT_API_KEY:
        _audit("mint_weasis_mask", "denied", caller, reason="invalid_api_key", ip=caller_ip)
        raise HTTPException(401, "Invalid API key")

    _require_caller("mint_weasis_mask", caller, caller_ip)

    study_uid = body.get("study_uid")
    if not study_uid:
        _audit("mint_weasis_mask", "denied", caller, reason="missing_study_uid", ip=caller_ip)
        raise HTTPException(400, "study_uid is required")

    exists = await _study_exists(study_uid)
    if exists is None:
        _audit("mint_weasis_mask", "error", caller, reason="could_not_verify_study", study_uid=study_uid, ip=caller_ip)
        raise HTTPException(503, "Could not verify the study against the PACS; try again shortly")
    if not exists:
        _audit("mint_weasis_mask", "denied", caller, reason="study_not_found", study_uid=study_uid, ip=caller_ip)
        raise HTTPException(404, "No study found in the PACS for the given study_uid")

    if not PUBLIC_DICOMWEB_URL:
        _audit("mint_weasis_mask", "error", caller, reason="PUBLIC_DICOMWEB_URL_not_configured", ip=caller_ip)
        raise HTTPException(503, "PUBLIC_DICOMWEB_URL is not configured")

    mask = secrets.token_urlsafe(16)  # Gera um token aleatorio de 16 bytes
    redis_client.setex(
        f"mask:{mask}",
        MASK_TTL_SECONDS,
        json.dumps({"kind": "view", "study_uid": study_uid, **caller}),
    )
    # KEY:   mask:abc123
    # VALUE: {"kind": "view", "study_uid": "study_789"}
    # EXPIRES IN: 300s
    
    _audit(
        "mint_weasis_mask", "granted",
        caller,
        study_uid=study_uid,
        mask_prefix=mask[:8], #so os primeiros 8 chars do mask para nao expor o token completo 
        #permite rastrear o mesmo token entre auth e proxy sem expor o token completo
        ttl_seconds=MASK_TTL_SECONDS,
        ip=caller_ip,
        expires_at=time.strftime(                          #quando expira, util para auditoria
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime(time.time() + MASK_TTL_SECONDS)
        ),
    )

    return {"mask": mask, "weasis_uri": _build_weasis_uri(study_uid, mask)}




@app.post("/mint-download-mask")
async def mint_download_mask(request: Request):
    caller_ip = request.client.host if request.client else "unknown"

    body = await request.json()
    caller = _caller(body, request)

    if not MINT_API_KEY:
        _audit("mint_download_mask", "error", caller, reason="MINT_API_KEY_not_configured", ip=caller_ip)
        raise HTTPException(503, "MINT_API_KEY is not configured")

    if request.headers.get("x-api-key", "") != MINT_API_KEY:
        _audit("mint_download_mask", "denied", caller, reason="invalid_api_key", ip=caller_ip)
        raise HTTPException(401, "Invalid API key")

    _require_caller("mint_download_mask", caller, caller_ip)

    study_uid = body.get("study_uid")
    if not study_uid:
        _audit("mint_download_mask", "denied", caller, reason="missing_study_uid", ip=caller_ip)
        raise HTTPException(400, "study_uid is required")

    exists = await _study_exists(study_uid)
    if exists is None:
        _audit("mint_download_mask", "error", caller, reason="could_not_verify_study", study_uid=study_uid, ip=caller_ip)
        raise HTTPException(503, "Could not verify the study against the PACS; try again shortly")
    if not exists:
        _audit("mint_download_mask", "denied", caller, reason="study_not_found", study_uid=study_uid, ip=caller_ip)
        raise HTTPException(404, "No study found in the PACS for the given study_uid")

    mask = secrets.token_urlsafe(16)


    allowed_path = f"dicom-web/studies/{study_uid}"
    # Weasis needs broad path access (series, instances, thumbnails, etc.).
    # Download masks should be narrow: one specific WADO-RS fetch, once.
    # Without allowed_path, a download mask = view mask (any path, reusable,
    # full TTL). Leak risk: repeated study read access for 5 min, not 1 fetch.

    redis_client.setex(
        f"mask:{mask}",
        MASK_TTL_SECONDS,
        json.dumps({
            "kind": "download",
            "study_uid": study_uid,
            "allowed_path": allowed_path,
            **caller,
        }),
    )

    _audit(
        "mint_download_mask", "granted",
        caller,
        study_uid=study_uid,
        allowed_path=allowed_path,
        mask_prefix=mask[:8],
        ttl_seconds=MASK_TTL_SECONDS,
        ip=caller_ip,
        expires_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + MASK_TTL_SECONDS)),
    )

    return {"mask": mask, "allowed_path": allowed_path}


@app.post("/mint-query-mask")
async def mint_query_mask(request: Request):
    caller_ip = request.client.host if request.client else "unknown"

    body = await request.json()
    caller = _caller(body, request)

    if not MINT_API_KEY:
        _audit("mint_query_mask", "error", caller, reason="MINT_API_KEY_not_configured", ip=caller_ip)
        raise HTTPException(503, "MINT_API_KEY is not configured")

    if request.headers.get("x-api-key", "") != MINT_API_KEY:
        _audit("mint_query_mask", "denied", caller, reason="invalid_api_key", ip=caller_ip)
        raise HTTPException(401, "Invalid API key")

    _require_caller("mint_query_mask", caller, caller_ip)

    mask = secrets.token_urlsafe(16)

    # No study_uid yet — that's the whole point of search_study, it's how a
    # study_uid gets found in the first place. So unlike view/download masks
    # this can't be scoped to one study or one exact path. Instead it's
    # scoped to the fixed set of read-only Orthanc paths search_study
    # actually calls: /tools/find to run the query, then /series/{id} and
    # /instances/{id}/tags to expand each matching study's series. Multi-use
    # within the TTL — unlike download masks (one exact path, single-use,
    # burned on first hit) — because a single search fans out into many
    # series/instance lookups.
    allowed_path_prefixes = ["tools/find", "series/", "instances/"]

    redis_client.setex(
        f"mask:{mask}",
        MASK_TTL_SECONDS,
        json.dumps({
            "kind": "query",
            "allowed_path_prefixes": allowed_path_prefixes,
            **caller,
        }),
    )

    _audit(
        "mint_query_mask", "granted",
        caller,
        allowed_path_prefixes=allowed_path_prefixes,
        mask_prefix=mask[:8],
        ttl_seconds=MASK_TTL_SECONDS,
        ip=caller_ip,
        expires_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + MASK_TTL_SECONDS)),
    )

    return {"mask": mask, "allowed_path_prefixes": allowed_path_prefixes}