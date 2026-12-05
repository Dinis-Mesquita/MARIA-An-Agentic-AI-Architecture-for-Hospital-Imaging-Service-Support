import multiprocessing
import streamlit as st
import streamlit.components.v1 as components
import base64
import os
import uuid
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
from crewai.flow import HumanFeedbackPending
import traceback
import tempfile
import queue
import time
from datetime import datetime
import psutil
from crewai import LLM
import csv
import json
import zipfile
import tarfile
from login import render_login

from flow_process import start_flow_process, resume_flow_process
from crews.interface_crew.interface_crew import FinalResponse
from audit_log import (
    AUDIT_LOG_ROOT, make_run_id, get_run_dir, ensure_run_subdirs, log_upload_event,
    save_run_to_disk, build_run_log_txt, format_duration, start_upload_cleanup,
    ENTRY_STYLE, humanize_key, format_value_text, prettify_agent_output_text,
)
# Uploads/ older than an hour are deleted by this thread, whether or not a
# run is still open. run.txt and execution/ are left alone.
start_upload_cleanup()
# NOTE: everything above now lives in audit_log.py — a small, Streamlit-free
# module importable both here and from flow_process.py's subprocess (which
# also calls cleanup_user_uploads right after each run finishes).
# save_run_to_disk/build_run_log_txt build the plain-text run log;
# log_upload_event is called below, from stage_uploaded_files, to record
# what was uploaded (the matching "DELETED" side is written by
# cleanup_user_uploads when retention prunes it later). format_duration and
# ENTRY_STYLE are also used by the HTML rendering below, kept in sync by
# importing the same source instead of duplicating them. run_id itself is
# still generated here, in _run_execution, and kept in
# st.session_state._run_id (not a plain local) so it survives the
# st.rerun() a mid-run tool_input_needed pause triggers.

try:
    from pynvml import (
        nvmlInit, nvmlShutdown, nvmlDeviceGetCount,
        nvmlDeviceGetHandleByIndex, nvmlDeviceGetName,
        nvmlDeviceGetMemoryInfo, nvmlDeviceGetUtilizationRates,
    )
except Exception:
    nvmlInit = None

import urllib.error
import urllib.request
# Local Whisper (zuazo/whisper-large-v3-pt). Uncomment this block, the
# load_distil_whisper() call, and the old transcribe_audio below to run
# transcription in this process again.
#import io
#import numpy as np
#import soundfile as sf
#import torch
#import torchaudio


# faster-whisper-large-v3 on the gpuserver2 LiteLLM proxy, same place as the
# agent models. The key is LLM_API_KEY in .env.
WHISPER_MODEL = "faster-whisper-large-v3"
WHISPER_URL = "http://10.0.0.3:4000/v1/audio/transcriptions"


#@st.cache_resource
#def load_distil_whisper():
#    """
#    Loads Distil-Large-v3.5 once per process.
#    Cached across Streamlit reruns and sessions.
#    """
#    import torch
#    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
#
#    model_id = "zuazo/whisper-large-v3-pt"
#
#    device = "cuda" if torch.cuda.is_available() else "cpu"
#    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
#
#    print("Loading Distil-Large-v3.5 processor...")
#    processor = AutoProcessor.from_pretrained(model_id)
#
#    print("Loading Distil-Large-v3.5 model...")
#    model = AutoModelForSpeechSeq2Seq.from_pretrained(
#        model_id,
#        torch_dtype=torch_dtype,
#        low_cpu_mem_usage=True,
#        use_safetensors=True,
#    )
#
#    model = model.to(device)
#    model.eval()
#
#    print(f"✓ Distil-Large-v3.5 loaded successfully on {device}")
#    print(f"Model class: {model.__class__.__name__}")
#    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
#
#    return processor, model, device, torch_dtype
#
#
#load_distil_whisper()


def transcribe_audio(audio_bytes: bytes) -> str:
    """Sends the mic recording to faster-whisper-large-v3 on the LiteLLM proxy."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise ValueError("LLM_API_KEY is not set. Add it to .env.")

    boundary = uuid.uuid4().hex

    def field(name: str, value: bytes, filename: str = "", content_type: str = "") -> bytes:
        disposition = f'form-data; name="{name}"'
        if filename:
            disposition += f'; filename="{filename}"'
        headers = f"--{boundary}\r\nContent-Disposition: {disposition}\r\n"
        if content_type:
            headers += f"Content-Type: {content_type}\r\n"
        return headers.encode() + b"\r\n" + value + b"\r\n"

    body = b"".join([
        field("model", WHISPER_MODEL.encode()),
        field("language", b"pt"),
        field("file", audio_bytes, "audio.wav", "audio/wav"),
        f"--{boundary}--\r\n".encode(),
    ])
    request = urllib.request.Request(
        WHISPER_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"Whisper server returned {exc.code}: {detail}") from exc

    return (payload.get("text") or "").strip()


#def transcribe_audio(audio_bytes: bytes) -> str:
#    """
#    Transcribes WAV/audio bytes using Distil-Large-v3.5.
#    """
#
#
#
#    processor, model, device, torch_dtype = load_distil_whisper()
#
#    # Decode audio
#    audio_array, sample_rate = sf.read(
#        io.BytesIO(audio_bytes),
#        dtype="float32"
#    )
#
#    # Convert stereo -> mono
#    if audio_array.ndim > 1:
#        audio_array = audio_array.mean(axis=1)
#
#    # Distil-Whisper expects 16 kHz
#    target_sr = 16000
#
#    if sample_rate != target_sr:
#        waveform = torch.from_numpy(audio_array).unsqueeze(0)
#
#        waveform = torchaudio.functional.resample(
#            waveform,
#            sample_rate,
#            target_sr
#        )
#
#        audio_array = waveform.squeeze(0).numpy()
#
#    # Prepare inputs
#    inputs = processor(
#        audio_array,
#        sampling_rate=target_sr,
#        return_tensors="pt"
#    )
#
#    # Move tensors to GPU/CPU
#    inputs = {
#        k: v.to(device, dtype=torch_dtype)
#        if v.is_floating_point()
#        else v.to(device)
#        for k, v in inputs.items()
#    }
#
#    # Generate transcription
#    with torch.no_grad():
#        predicted_ids = model.generate(
#            **inputs,
#            max_new_tokens=128,
#            num_beams=1,
#            return_timestamps=False,
#        )
#
#    # Decode
#    transcription = processor.batch_decode(
#        predicted_ids,
#        skip_special_tokens=True
#    )[0]
#
#    return transcription.strip()


# ── Auth guard ───────────────────────────────
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False


if not st.session_state.logged_in:
    render_login()    

    st.stop()
# ────


user_id = st.session_state.get("username", "unknown")
#print(user_id)

# ── Required for multiprocessing on macOS / Windows ──────────────────────────
# This guard is a no-op on Linux (fork), but harmless everywhere.
# Wrapped in try/except because Streamlit re-runs this module on every
# interaction and set_start_method raises if called more than once.
try:
    multiprocessing.set_start_method("spawn")
except RuntimeError:
    pass  # already set — safe to ignore

ARCHIVE_MAX_UNCOMPRESSED_MB = 2000


def extract_archives(staged_paths: list[str], temp_dir: str) -> list[str]:

    if not temp_dir:
        return []
    
    final_paths = []
    for path in staged_paths:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, "r") as zf:
                total_bytes = sum(i.file_size for i in zf.infolist())
                if total_bytes > ARCHIVE_MAX_UNCOMPRESSED_MB * 1024 ** 2:
                    raise ValueError(
                        f"Archive {os.path.basename(path)} would unpack to "
                        f"{total_bytes / 1024**2:.0f} MB — exceeds {ARCHIVE_MAX_UNCOMPRESSED_MB} MB limit."
                    )
                zf.extractall(temp_dir)
                extracted = [
                    os.path.join(temp_dir, m.filename)
                    for m in zf.infolist() if not m.is_dir()
                ]
            print(f">>> EXTRACTED zip {os.path.basename(path)} → {len(extracted)} files")
            final_paths.extend(extracted)
        elif tarfile.is_tarfile(path):
            with tarfile.open(path, "r:*") as tf:
                total_bytes = sum(m.size for m in tf.getmembers() if m.isfile())
                if total_bytes > ARCHIVE_MAX_UNCOMPRESSED_MB * 1024 ** 2:
                    raise ValueError(
                        f"Archive {os.path.basename(path)} would unpack to "
                        f"{total_bytes / 1024**2:.0f} MB — exceeds {ARCHIVE_MAX_UNCOMPRESSED_MB} MB limit."
                    )
                tf.extractall(temp_dir, filter="data")
                extracted = [
                    os.path.join(temp_dir, m.name)
                    for m in tf.getmembers() if m.isfile()
                ]
            print(f">>> EXTRACTED tar {os.path.basename(path)} → {len(extracted)} files")
            final_paths.extend(extracted)
        else:
            final_paths.append(path)
    return final_paths


UPLOAD_AUDIT_LOG      = "upload_audit.csv"
UPLOAD_CHUNK_SIZE     = 4 * 1024 * 1024



def log_upload_audit(username: str, filename: str, size_bytes: int, temp_dir: str):
    file_exists = os.path.isfile(UPLOAD_AUDIT_LOG)
    try:
        with open(UPLOAD_AUDIT_LOG, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "user", "filename", "size_bytes", "temp_dir"])
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                username or "unknown", filename, size_bytes, temp_dir,
            ])
    except Exception as e:
        print(f">>> ERROR writing upload audit: {e}")


def save_feedback_csv(rating, text):
    file_path = "app_feedback.csv"
    file_exists = os.path.isfile(file_path)
    try:
        with open(file_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "rating", "feedback"])
            now = datetime.now()
            writer.writerow([now.strftime("%m/%d/%Y %H:%M:%S"), rating, text])
    except Exception as e:
        print(">>> ERROR SAVING FEEDBACK:", e)


def stage_uploaded_files(uploaded_files, run_dir: str):
    """
    Stage uploaded files into <run_dir>/uploads/. run_dir is the same
    per-run audit folder used for run.txt
    (AUDIT_LOG_ROOT/<username>/<run_id>/), so each run's inputs and its
    log live together, sorted by user.

    Also records an "UPLOADED" line in that user's uploaded_files.log
    (via log_upload_event) — total staged size as one aggregate, plus
    each file's name (no per-file sizes; the aggregate is what an audit
    read actually needs). This is the counterpart to the "DELETED" line
    cleanup_user_uploads writes later when retention prunes this run's
    uploads/. Files are still flat at this point (organize_temp_folder,
    which groups DICOM instances into study_uid/series_uid/ subfolders,
    only runs later inside the flow subprocess), so no study-collapsing
    is needed here — that only applies on the deletion side, in
    audit_log._scan_uploads. username and run_id are derived from
    run_dir's own path (AUDIT_LOG_ROOT/<username>/<run_id>) rather than
    passed in separately, since that's exactly how the caller
    constructs run_dir.
    """
    upload_dir = os.path.join(run_dir, "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    paths = []
    staged_names = []
    total_bytes = 0
    for f in uploaded_files:
        dest_path  = os.path.join(upload_dir, f.name)
        file_bytes = f.getvalue()
        total_size = len(file_bytes)
        offset     = 0
        with open(dest_path, "wb") as out:
            while offset < total_size:
                chunk = file_bytes[offset: offset + UPLOAD_CHUNK_SIZE]
                out.write(chunk)
                offset += len(chunk)
        paths.append(dest_path)
        staged_names.append(f.name)
        total_bytes += total_size
        print(f">>> STAGED {f.name} ({total_size / 1024:.1f} KB) → {dest_path}")

    if staged_names:
        username = os.path.basename(os.path.dirname(run_dir))
        run_id   = os.path.basename(run_dir)
        log_upload_event(
            username, run_id, "UPLOADED",
            detail=f"total={total_bytes / (1024 ** 2):.1f}MB | files=" + ", ".join(staged_names),
        )

    return paths, upload_dir


def get_last_user_message():
    for msg in reversed(st.session_state.chat_history):
        if msg.get("role") == "user":
            return msg
    return None


SPINNER_CSS = """
<style>
@keyframes fsd-fade-slide-in {
    from { opacity: 0; transform: translateY(4px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fsd-dot-fade {
    0%, 80%, 100% { opacity: 0.15; transform: scale(0.7); }
    40%            { opacity: 1;   transform: scale(1);   }
}
.fsd-wrap {
    display: flex; align-items: center; gap: 12px;
    padding: 9px 14px; background: #EFF6FF;
    border: 1px solid #BFDBFE; border-radius: 10px;
    animation: fsd-fade-slide-in 0.3s ease both;
    margin-bottom: 2px; box-sizing: border-box; width: 100%;
}
.fsd-dots { display: flex; align-items: center; gap: 5px; flex-shrink: 0; }
.fsd-dot  { width: 7px; height: 7px; border-radius: 50%; background: #2563EB; }
.fsd-dot:nth-child(1) { animation: fsd-dot-fade 1.4s ease-in-out infinite 0.0s; }
.fsd-dot:nth-child(2) { animation: fsd-dot-fade 1.4s ease-in-out infinite 0.2s; }
.fsd-dot:nth-child(3) { animation: fsd-dot-fade 1.4s ease-in-out infinite 0.4s; }
.fsd-text  { display: flex; flex-direction: column; gap: 1px; min-width: 0; flex: 1; }
.fsd-agent { font-size: 0.85rem; font-weight: 600; color: #1E40AF; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.fsd-timer { font-size: 0.68rem; color: #6B7280; font-family: monospace; letter-spacing: 0.04em; }
.fsd-wrap.starting { background: #FFF7ED; border-color: #FCD34D; }
.fsd-wrap.starting .fsd-dot   { background: #D97706; }
.fsd-wrap.starting .fsd-agent { color: #92400E; }
.fsd-wrap.paused { background: #FFFBEB; border-color: #FCD34D; }
.fsd-wrap.paused .fsd-dot   { background: #B45309; }
.fsd-wrap.paused .fsd-agent { color: #78350F; }
.fsd-wrap.paused .fsd-timer { color: #92400E; }
</style>
"""


def _spinner_html(timer_str: str, agent_str: str, variant: str = "",
                  bg_color: str = None, accent_color: str = None) -> str:
    cls = "fsd-wrap" + (f" {variant}" if variant else "")
    timer_line = f"<div class='fsd-timer'>⏱ {timer_str}</div>" if timer_str else ""

    # Inline overrides win over the CSS classes when an agent color is given
    wrap_style = ""
    dot_style  = ""
    text_style = ""
    if accent_color and not variant:
        wrap_style = f" style='background:{bg_color};border-color:{accent_color}66;'"
        dot_style  = f" style='background:{accent_color};'"
        text_style = f" style='color:{accent_color};'"

    return f"""
{SPINNER_CSS}
<div class="{cls}"{wrap_style}>
  <div class="fsd-dots">
    <div class="fsd-dot"{dot_style}></div><div class="fsd-dot"{dot_style}></div><div class="fsd-dot"{dot_style}></div>
  </div>
  <div class="fsd-text">
    <div class="fsd-agent"{text_style}>{agent_str}</div>
    {timer_line}
  </div>
</div>
"""


def _status_html(timer_str: str, agent_str: str, variant: str = "",
                 bg_color: str = None, accent_color: str = None) -> str:
    cls = "fsd-wrap" + (f" {variant}" if variant else "")
    timer_line = f"<div class='fsd-timer'>⏱ {timer_str}</div>" if timer_str else ""

    wrap_style = ""
    text_style = ""
    if accent_color and not variant:
        wrap_style = f" style='background:{bg_color};border-color:{accent_color}66;'"
        text_style = f" style='color:{accent_color};'"

    return f"""
{SPINNER_CSS}
<div class="{cls}"{wrap_style}>
  <div class="fsd-text">
    <div class="fsd-agent"{text_style}>{agent_str}</div>
    {timer_line}
  </div>
</div>
"""


def update_status(status_box, current_agent: str, run_start_monotonic: float,
                  paused_elapsed: float, pause_started_at, system_starting: bool = False):
    if status_box is None:
        return
    elapsed = int(get_active_elapsed(run_start_monotonic, paused_elapsed, pause_started_at))
    mins, secs = divmod(elapsed, 60)
    t = f"{mins}m {secs:02d}s" if mins else f"{secs}s"
    if system_starting:
        status_box.markdown(_spinner_html("", "System is starting…", "starting"), unsafe_allow_html=True)
    elif pause_started_at is not None:
        status_box.markdown(_status_html(t, "⏸ Paused — awaiting your feedback", "paused"), unsafe_allow_html=True)
    elif current_agent:
        bg_color, accent_color = get_agent_color(current_agent)
        status_box.markdown(
            _spinner_html(t, f"🤖 {current_agent} is running…", bg_color=bg_color, accent_color=accent_color),
            unsafe_allow_html=True,
        )
    else:
        status_box.markdown(_spinner_html(t, "Flow is running…"), unsafe_allow_html=True)


def get_active_elapsed(run_start_monotonic: float, paused_elapsed: float, pause_started_at) -> float:
    if pause_started_at is not None or run_start_monotonic is None:
        return paused_elapsed
    return paused_elapsed + (time.monotonic() - run_start_monotonic)


def get_system_metrics():
    cpu_pct = psutil.cpu_percent(interval=0.2)
    mem = psutil.virtual_memory()
    metrics = {
        "cpu_pct": cpu_pct,
        "ram_used_gb": mem.used / (1024 ** 3),
        "ram_total_gb": mem.total / (1024 ** 3),
        "ram_pct": mem.percent,
        "gpu_name": "Unavailable",
        "gpu_util_pct": None,
        "gpu_mem_used_gb": None,
        "gpu_mem_total_gb": None,
    }
    if nvmlInit is None:
        return metrics
    try:
        nvmlInit()
        if nvmlDeviceGetCount() > 0:
            handle = nvmlDeviceGetHandleByIndex(0)
            mem_info = nvmlDeviceGetMemoryInfo(handle)
            util = nvmlDeviceGetUtilizationRates(handle)
            gpu_name = nvmlDeviceGetName(handle)
            if isinstance(gpu_name, bytes):
                gpu_name = gpu_name.decode("utf-8", errors="ignore")
            metrics.update({
                "gpu_name": gpu_name,
                "gpu_util_pct": util.gpu,
                "gpu_mem_used_gb": mem_info.used / (1024 ** 3),
                "gpu_mem_total_gb": mem_info.total / (1024 ** 3),
            })
    except Exception:
        pass
    finally:
        try:
            nvmlShutdown()
        except Exception:
            pass
    return metrics


@st.fragment(run_every=5 if not st.session_state.get("running", False) else None)
def render_system_metrics(target_container=None):
    container = target_container if target_container is not None else st
    m = get_system_metrics()
    cpu = f"{m['cpu_pct']:.1f}%"
    ram = f"{m['ram_used_gb']:.1f}/{m['ram_total_gb']:.1f} GB ({m['ram_pct']:.0f}%)"
    gpu_name = m["gpu_name"]
    if m["gpu_util_pct"] is None:
        gpu = gpu_name
    else:
        gpu_pct = (m["gpu_mem_used_gb"] / m["gpu_mem_total_gb"] * 100) if m["gpu_mem_total_gb"] else 0
        gpu = f"{m['gpu_mem_used_gb']:.1f}/{m['gpu_mem_total_gb']:.1f} GB ({gpu_pct:.0f}%)"
    container.markdown("#### System Resources")
    container.markdown(f"**CPU:** {cpu} | **RAM:** {ram} | **GPU ({gpu_name}):** {gpu}")


def normalize_agent_name(agent_label: str) -> str:
    base    = (agent_label or "").split("—")[0].strip().lower()
    cleaned = base.replace("-", " ").replace("/", " ")
    cleaned = " ".join(cleaned.split())
    return cleaned.replace(" ", "_")


def get_agent_color(agent_label: str):
    raw_key = normalize_agent_name(agent_label)
    palette = {
        "interface":         ("#DBEAFE", "#1D4ED8"),
        "triage":            ("#FEE2E2", "#B91C1C"),
        "query_formulation": ("#FEF3C7", "#B45309"),
        "retrieval":         ("#E0E7FF", "#4338CA"),
        "query":             ("#E0E7FF", "#4338CA"),
        "viewer":            ("#DCFCE7", "#166534"),
        "vision":            ("#FCE7F3", "#BE185D"),
        "information":       ("#E0F2FE", "#0369A1"),
        "explanation":       ("#EDE9FE", "#6D28D9"),
        "recommendation":    ("#EDE9FE", "#6D28D9"),
        "review":            ("#FFEDD5", "#C2410C"),
        "report":            ("#CCFBF1", "#0F766E"),
        "draft_report":      ("#CCFBF1", "#0F766E"),
        "orchestrator":      ("#F3F4F6", "#374151"),
        "human":             ("#FFF7ED", "#92400E"),
        "flow":              ("#E5E7EB", "#374151"),
    }
    key = raw_key.replace("_agent", "").replace("agent_", "")
    if key in palette:
        return palette[key]
    for palette_key in palette:
        if palette_key != "flow" and palette_key in raw_key:
            return palette[palette_key]
    return palette["flow"]


def _escape_html(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")


PRETTIFY_TEXT_TRUNCATE_CHARS = 600
PRETTIFY_INDENT_PX = 14


def _format_value_html(value, depth: int = 0) -> str:
    """
    Recursively renders a parsed JSON value (dict/list/scalar) as
    readable HTML: snake_case keys become "Title Case" labels, 0–1
    floats become percentages, long strings get truncated, and nested
    structures are indented rather than shown as a raw JSON dump.
    """
    if value is None:
        return "<em>—</em>"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        if 0.0 <= value <= 1.0:
            return f"{value * 100:.1f}%"
        return f"{value:.3g}"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return "<em>—</em>"
        #if len(s) > PRETTIFY_TEXT_TRUNCATE_CHARS:
        #    s = s[:PRETTIFY_TEXT_TRUNCATE_CHARS].rsplit(" ", 1)[0] + "… *(truncated — see Save Log for full text)*"
        return _escape_html(s)
    if isinstance(value, list):
        if not value:
            return "<em>None</em>"

        if all(item is None or isinstance(item, (str, int, float, bool)) for item in value):
            return "".join(
                f"<div style='margin-left:{PRETTIFY_INDENT_PX * (depth + 1)}px;'>"
                f"<strong>{i}.</strong> {_format_value_html(item)}</div>"
                for i, item in enumerate(value, 1)
            )
        blocks = []
        for i, item in enumerate(value, 1):
            rendered = _format_value_html(item, depth + 1)
            blocks.append(
                f"<div style='margin-top:6px;margin-left:{PRETTIFY_INDENT_PX * depth}px;'>"
                f"<strong>{i}.</strong> {rendered}</div>"
            )
        return "".join(blocks)
    if isinstance(value, dict):
        if not value:
            return "<em>None</em>"
        rows = []
        for k, v in value.items():
            label    = _escape_html(humanize_key(k))
            is_empty = v is None or v == "" or v == [] or v == {}
            rendered = _format_value_html(v, depth + 1)
            is_block = isinstance(v, (dict, list)) and not is_empty
            rows.append(
                f"<div style='margin-top:{6 if is_block else 3}px;margin-left:{PRETTIFY_INDENT_PX * depth}px;'>"
                f"<strong>{label}:</strong>{'' if is_block else ' '}{rendered}</div>"
            )
        return "".join(rows)
    return _escape_html(str(value))


def _prettify_agent_output(raw_text: str):
    """
    Best-effort formatting of a task's final output for display. Agent
    outputs are frequently raw JSON dicts/lists (tool call results
    returned verbatim as the task output) which are hard to read as a
    single escaped, pre-wrapped blob. If the text parses as JSON, render
    it as readable labeled HTML instead. If it doesn't parse as JSON —
    e.g. the flow's final natural-language answer, or the Human Feedback
    summary block — return None so the caller falls back to the
    original plain-text rendering; that content is already meant to be
    read as-is.
    """
    stripped = raw_text.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        parsed = json.loads(stripped)
    except Exception:
        return None
    if not isinstance(parsed, (dict, list)):
        return None
    try:
        return _format_value_html(parsed, depth=0)
    except Exception:
        return None


DETAILS_CSS = """
<style>
.fsd-details {
    border-top: 1px dashed rgba(0,0,0,0.12);
    padding-top: 6px;
}
.fsd-details > summary {
    cursor: pointer;
    list-style: none;
    display: flex;
    align-items: center;
    gap: 7px;
    user-select: none;
    padding: 6px 8px;
    border-radius: 6px;
    transition: background 0.15s ease;
}
.fsd-details > summary::-webkit-details-marker { display: none; }
.fsd-details > summary::marker { content: ""; }
.fsd-details > summary:hover {
    background: rgba(0,0,0,0.05);
}
.fsd-details > summary .fsd-chevron {
    display: inline-flex;
    transition: transform 0.15s ease;
    font-size: 0.65rem;
    opacity: 0.75;
}
.fsd-details[open] > summary .fsd-chevron {
    transform: rotate(90deg);
}
.fsd-details > summary .fsd-hint {
    margin-left: auto;
    font-size: 0.68rem;
    font-weight: 400;
    opacity: 0.55;
    font-style: italic;
}
</style>
"""


def _build_entries_html(entries: list) -> str:
    entry_html = ""
    for entry in entries:
        kind  = entry.get("kind", "info")
        title = entry.get("title", "")
        body  = entry.get("body", "")
        box_bg, box_border, icon = ENTRY_STYLE.get(kind, ("rgba(243,244,246,0.55)", "#9CA3AF", "ℹ"))
        body_html = (
            f"<div style='margin-top:6px;font-size:0.78rem;color:#374151;"
            f"background:rgba(255,255,255,0.6);border-radius:5px;padding:6px 8px;"
            f"white-space:pre-wrap;word-break:break-word;font-family:monospace;'>"
            f"{_escape_html(body)}</div>"
        ) if body else ""
        entry_html += (
            f"<div style='margin-top:8px;padding:8px 10px;background:{box_bg};"
            f"border:1px solid {box_border}66;border-left:3px solid {box_border};"
            f"border-radius:0 7px 7px 0;'>"
            f"<div style='font-size:0.8rem;font-weight:600;color:{box_border};'>"
            f"{icon}&nbsp;{_escape_html(title)}</div>{body_html}</div>"
        )
    return entry_html


# ─────────────────────────────────────────────────────────────────────────
# Vision agent images.
#
# Overlay images for the head-CT vision tool (m0009_1) come from the MCP
# server, which is a separate machine — there is no local folder to scan.
# The tool's response carries them back as base64, and flow_process.py's
# after_tool_call hook (_make_m0009_1_image_hook) decodes them and puts a
# "tool_done" event straight on the queue with the raw bytes under
# "images". That event lands in the ordinary tool_done handler below
# (_add_images(cur, event.get("images", []))), same as any other tool's
# images — no per-agent special-casing needed here anymore.
# ─────────────────────────────────────────────────────────────────────────


def _guess_image_mime(data: bytes) -> str:
    """Sniffs the mime type from magic bytes (no imghdr — deprecated/removed in recent Python)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    return "image/png"  # sane default


def _image_to_data_uri(img):
    """
    Normalizes anything render_agent_block's `images` list can contain —
    raw bytes (the normal case now, decoded from the vision tool's MCP
    response in flow_process.py), a local file path, or an http(s) URL —
    into something an <img> tag's src can use directly.
    """
    try:
        if isinstance(img, (bytes, bytearray)):
            data = bytes(img)
            return f"data:{_guess_image_mime(data)};base64,{base64.b64encode(data).decode('ascii')}"
        if isinstance(img, str):
            if img.startswith(("http://", "https://", "data:")):
                return img
            if os.path.isfile(img):
                with open(img, "rb") as f:
                    data = f.read()
                return f"data:{_guess_image_mime(data)};base64,{base64.b64encode(data).decode('ascii')}"
    except Exception as e:
        print(f">>> _image_to_data_uri error: {e}")
    return None


def _render_image_gallery(images: list, accent_color: str):
    """
    Renders `images` as a fanned stack of thumbnails that opens into a
    swipeable, keyboard-navigable lightbox on click, as a single
    self-contained HTML/CSS/JS component (no extra pip package).

    NOTE on "fullscreen": Streamlit embeds custom HTML in a sandboxed
    iframe, so position:fixed / position:absolute here are relative to
    that iframe's own box, not the real browser viewport — the component
    genuinely cannot paint over the rest of the page. The lightbox below
    is sized to fill its (generously sized) component box instead, which
    reads as a proper in-panel lightbox rather than a literal OS-level
    fullscreen overlay.
    """
    data_uris = [u for u in (_image_to_data_uri(img) for img in images) if u]
    if not data_uris:
        return

    gid = f"gal_{uuid.uuid4().hex[:8]}"
    images_js = json.dumps(data_uris)
    box_height = 380

    html = f"""
    <style>
      html, body {{ margin: 0; padding: 0; }}
      #{gid} {{
        font-family: -apple-system, BlinkMacSystemFont, sans-serif;
        position: relative; width: 100%; height: {box_height}px;
        background: #F9FAFB; border-radius: 10px; overflow: hidden;
      }}
      #{gid} .stack {{
        position: absolute; inset: 0; display: flex; align-items: center;
        justify-content: center;
      }}
      #{gid} .thumb {{
        width: 130px; height: 130px; object-fit: cover; border-radius: 10px;
        border: 3px solid white; box-shadow: 0 4px 14px rgba(0,0,0,0.22);
        cursor: pointer; transition: transform 0.18s ease, box-shadow 0.18s ease;
        margin-left: -46px;
      }}
      #{gid} .thumb:first-child {{ margin-left: 0; }}
      #{gid} .stack:hover .thumb {{ transform: translateY(-4px); }}
      #{gid} .thumb:hover {{
        transform: translateY(-14px) scale(1.06) !important;
        box-shadow: 0 10px 24px rgba(0,0,0,0.3); z-index: 50 !important;
      }}
      #{gid} .count-badge {{
        position: absolute; bottom: 10px; right: 14px; background: {accent_color};
        color: white; font-size: 12px; font-weight: 600; padding: 3px 9px;
        border-radius: 999px; opacity: 0.9;
      }}
      #{gid} .overlay {{
        display: none; position: absolute; inset: 0; z-index: 100;
        background: rgba(12,12,16,0.94);
        flex-direction: column; align-items: center; justify-content: center;
      }}
      #{gid} .overlay.open {{ display: flex; }}
      #{gid} .overlay img.main {{
        max-width: 88%; max-height: 66%; border-radius: 8px;
        box-shadow: 0 10px 40px rgba(0,0,0,0.5); user-select: none; object-fit: contain;
      }}
      #{gid} .nav-btn {{
        position: absolute; top: 46%; transform: translateY(-50%);
        background: rgba(255,255,255,0.12); border: none; color: white;
        width: 38px; height: 38px; border-radius: 50%; font-size: 19px;
        cursor: pointer; display: flex; align-items: center; justify-content: center;
      }}
      #{gid} .nav-btn:hover {{ background: rgba(255,255,255,0.25); }}
      #{gid} .prev {{ left: 12px; }}
      #{gid} .next {{ right: 12px; }}
      #{gid} .close-btn {{
        position: absolute; top: 10px; right: 14px; background: none; border: none;
        color: white; font-size: 22px; cursor: pointer; opacity: 0.75; line-height: 1;
      }}
      #{gid} .close-btn:hover {{ opacity: 1; }}
      #{gid} .counter {{
        position: absolute; top: 14px; left: 16px; color: white;
        font-size: 12px; opacity: 0.7; letter-spacing: 0.03em;
      }}
      #{gid} .filmstrip {{
        display: flex; gap: 6px; margin-top: 12px; max-width: 90%; overflow-x: auto;
        padding: 4px;
      }}
      #{gid} .filmstrip img {{
        width: 42px; height: 42px; object-fit: cover; border-radius: 6px;
        opacity: 0.5; cursor: pointer; border: 2px solid transparent; flex-shrink: 0;
      }}
      #{gid} .filmstrip img.active {{ opacity: 1; border-color: {accent_color}; }}
    </style>
    <div id="{gid}">
      <div class="stack" id="{gid}_stack"></div>
      <div class="count-badge" id="{gid}_badge"></div>
      <div class="overlay" id="{gid}_overlay">
        <button class="close-btn" id="{gid}_close">✕</button>
        <div class="counter" id="{gid}_counter"></div>
        <button class="nav-btn prev" id="{gid}_prev">‹</button>
        <img class="main" id="{gid}_main" src="" />
        <button class="nav-btn next" id="{gid}_next">›</button>
        <div class="filmstrip" id="{gid}_filmstrip"></div>
      </div>
    </div>
    <script>
      (function() {{
        const images = {images_js};
        let idx = 0;
        const stack     = document.getElementById("{gid}_stack");
        const badge     = document.getElementById("{gid}_badge");
        const overlay   = document.getElementById("{gid}_overlay");
        const mainImg   = document.getElementById("{gid}_main");
        const counter   = document.getElementById("{gid}_counter");
        const filmstrip = document.getElementById("{gid}_filmstrip");

        badge.textContent = images.length + (images.length === 1 ? " image" : " images");

        images.forEach((src, i) => {{
          const t = document.createElement("img");
          t.src = src; t.className = "thumb";
          t.style.zIndex = images.length - i;
          t.style.transform = "rotate(" + ((i % 2 === 0 ? -1 : 1) * (2 + i)) + "deg)";
          t.addEventListener("click", () => openAt(i));
          stack.appendChild(t);

          const f = document.createElement("img");
          f.src = src;
          f.addEventListener("click", () => show(i));
          filmstrip.appendChild(f);
        }});

        function show(i) {{
          idx = (i + images.length) % images.length;
          mainImg.src = images[idx];
          counter.textContent = (idx + 1) + " / " + images.length;
          [...filmstrip.children].forEach((el, j) => el.classList.toggle("active", j === idx));
        }}
        function openAt(i) {{ show(i); overlay.classList.add("open"); }}
        function closeGal() {{ overlay.classList.remove("open"); }}

        document.getElementById("{gid}_prev").addEventListener("click", () => show(idx - 1));
        document.getElementById("{gid}_next").addEventListener("click", () => show(idx + 1));
        document.getElementById("{gid}_close").addEventListener("click", closeGal);
        overlay.addEventListener("click", (e) => {{ if (e.target === overlay) closeGal(); }});

        document.addEventListener("keydown", (e) => {{
          if (!overlay.classList.contains("open")) return;
          if (e.key === "ArrowRight") show(idx + 1);
          if (e.key === "ArrowLeft")  show(idx - 1);
          if (e.key === "Escape")     closeGal();
        }});

        let touchStartX = null;
        overlay.addEventListener("touchstart", (e) => {{ touchStartX = e.changedTouches[0].clientX; }});
        overlay.addEventListener("touchend", (e) => {{
          if (touchStartX === null) return;
          const dx = e.changedTouches[0].clientX - touchStartX;
          if (Math.abs(dx) > 40) show(idx + (dx < 0 ? 1 : -1));
          touchStartX = null;
        }});
      }})();
    </script>
    """
    components.html(html, height=box_height, scrolling=False)


def render_agent_block(agent_name: str, text: str, active: bool = False,
                       entries: list = None, images: list = None, key_suffix: str = ""):
    """
    Renders an agent's card: header + final output always visible.
    Tool calls / guardrail events go inside a collapsible <details> block
    directly beneath the card instead of being inlined into the same
    HTML blob — this keeps the card focused on the agent's actual output
    and lets the (often long/noisy) tool trail be tucked away.

    NOTE: this uses a plain HTML <details>/<summary> element rather than
    st.expander(key=...) on purpose. During a live run, redraw() re-renders
    every agent block many times within a *single* Streamlit script run
    (once per streamed event, all before the script actually reruns).
    st.expander requires its key to be unique per run, so a fixed key
    re-created dozens of times in one run raises "multiple elements with
    the same key". A <details> tag is just markup — it carries no
    Streamlit key and can be re-emitted any number of times per run with
    no conflict, while still giving native click-to-expand/collapse
    behavior in the browser. key_suffix is accepted for API symmetry with
    earlier revisions but is no longer needed for uniqueness.

    `images` (list of file paths, URLs, or bytes) — anything st.image()
    accepts — render as REAL st.image() widgets right under the card,
    NOT inside the HTML string above. That's what's needed to get
    Streamlit's native hover "expand ⛶" icon → full-screen, pannable
    view. An HTML <img> tag inside the markdown string would just be a
    flat picture with none of that.
    """
    bg_color, accent_color = get_agent_color(agent_name)
    entries = entries or []
    images  = images or []
    border     = f"3px solid {accent_color}" if active else f"1px solid {accent_color}55"
    shadow     = f"0 0 0 2px {accent_color}33, 0 10px 20px rgba(15,23,42,0.18)" if active else "none"
    pill_style = (
        f"display:inline-block;padding:2px 8px;border-radius:999px;"
        f"background:{accent_color};color:white;font-size:0.75rem;font-weight:600;margin-left:8px;"
    )
    active_badge = f"<span style='{pill_style}'>ACTIVE</span>" if active else ""
    pretty_output = _prettify_agent_output(text) if text else None
    if pretty_output is not None:
        main_block = (
            f"<div style='margin-top:10px;padding:10px 12px;background:rgba(255,255,255,0.55);"
            f"border:1px solid {accent_color}44;border-radius:7px;font-size:0.85rem;color:#1F2937;"
            f"line-height:1.6;word-break:break-word;'>{pretty_output}</div>"
        )
    elif text:
        main_block = (
            f"<div style='margin-top:10px;padding:10px 12px;background:rgba(255,255,255,0.55);"
            f"border:1px solid {accent_color}44;border-radius:7px;font-size:0.85rem;color:#1F2937;"
            f"line-height:1.55;white-space:pre-wrap;word-break:break-word;'>{_escape_html(text)}</div>"
        )
    else:
        main_block = ""
    fallback = (
        "<div style='margin-top:8px;font-size:0.8rem;color:#6B7280;font-style:italic;'>No output yet.</div>"
    ) if not text and not entries and not images else ""

    if entries:
        entry_html  = _build_entries_html(entries)
        open_attr   = " open" if active else ""
        details_block = (
            f"{DETAILS_CSS}"
            f"<details class='fsd-details'{open_attr} style='margin-top:10px;'>"
            f"<summary style='font-size:0.8rem;font-weight:600;color:{accent_color};'>"
            f"<span class='fsd-chevron'>▶</span>"
            f"🔧 Tool &amp; guardrail activity ({len(entries)})"
            f"<span class='fsd-hint'>click to {'collapse' if active else 'expand'}</span>"
            f"</summary>"
            f"<div style='margin-top:4px;padding-left:2px;'>{entry_html}</div>"
            f"</details>"
        )
    else:
        details_block = ""

    # NOTE: bottom margin dropped to 0 (was "margin:8px 0") when images are
    # present, so the image strip below sits flush against the card instead
    # of having a visible gap — makes the two read as one connected unit.
    card_margin = "8px 0 0 0" if images else "8px 0"
    st.markdown(
        f"<div style='background:{bg_color};border:{border};border-radius:10px;"
        f"padding:12px 14px;margin:{card_margin};box-shadow:{shadow};'>"
        f"<div style='display:flex;align-items:center;justify-content:space-between;'>"
        f"<strong style='color:{accent_color};'>🤖 {agent_name}</strong>{active_badge}</div>"
        f"{main_block}{fallback}{details_block}</div>",
        unsafe_allow_html=True,
    )

    # ── Images for this agent's turn ────────────────────────────────────
    # Stacked-thumbnail lightbox (click → swipe/arrow-key through the set)
    # instead of a plain grid — see _render_image_gallery.
    if images:
        st.markdown(
            f"<div style='height:0;border-left:3px solid {accent_color};"
            f"margin-left:14px;'></div>",
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            _render_image_gallery(images, accent_color)


def render_run(run: dict, run_index: int, expanded: bool = False):
    label           = run.get("label", "Run") 
    error           = run.get("error")
    start_time      = run.get("start_time")
    end_time        = run.get("end_time")
    active_duration = run.get("active_duration")
    if start_time and end_time:
        started_str    = datetime.fromtimestamp(start_time).strftime("%H:%M:%S")
        duration_str   = format_duration(active_duration if active_duration is not None else end_time - start_time)
        expander_label = f"{label if len(label) <= 40 else label[:40] + '...'}\nInício: {started_str}  ·  Duração {duration_str}"
    elif start_time:
        expander_label = f"{label if len(label) <= 40 else label[:40] + '...'}\nInício: {datetime.fromtimestamp(start_time).strftime('%H:%M:%S')}"
    else:
        expander_label = label
    if error:
        expander_label = f"❌ {expander_label}"
    with st.expander(expander_label, expanded=expanded):
        btn_col1, btn_col2, _ = st.columns([1, 1, 3])
        file_ts  = datetime.fromtimestamp(start_time).strftime("%Y%m%d_%H%M%S") if start_time else "run"
        filename = f"flow_log_{file_ts}.txt"
        btn_col1.download_button(
            label="Save Log", data=build_run_log_txt(run),
            file_name=filename, mime="text/plain",
            key=f"save_log_{run_index}_{file_ts}", use_container_width=True,
        )
        if btn_col2.button("Delete", key=f"delete_run_{run_index}_{file_ts}",
                           use_container_width=True, type="secondary"):
            st.session_state.run_history.pop(run_index)
            st.rerun()
        for i, (agent_name, data) in enumerate(run.get("agents", [])):
            text    = data.get("text", "")    if isinstance(data, dict) else data
            entries = data.get("entries", []) if isinstance(data, dict) else []
            images  = data.get("images", [])  if isinstance(data, dict) else []
            render_agent_block(agent_name, text, active=False, entries=entries,
                               images=images, key_suffix=f"hist{run_index}_{i}")
        if error:
            with st.expander("🔴 Error", expanded=True):
                st.error(f"**{error['message']}**")
                with st.expander("🔍 Show traceback"):
                    st.code(error["trace"])


def render_live_blocks(live_texts: dict, current_agent: str, is_running: bool, segment_index: int = 0):
    for i, (agent_name, data) in enumerate(live_texts.items()):
        text    = data.get("text", "")    if isinstance(data, dict) else data
        entries = data.get("entries", []) if isinstance(data, dict) else []
        images  = data.get("images", [])  if isinstance(data, dict) else []
        render_agent_block(agent_name, text,
                           active=(agent_name == current_agent and is_running),
                           entries=entries, images=images, key_suffix=f"live{segment_index}_{i}")


def render_error_chat_message(error_message: str, trace: str):
    st.markdown(
        f"""
        <div style='background:#FEF2F2;border:1px solid #FECACA;border-left:4px solid #DC2626;
                    border-radius:10px;padding:14px 16px;margin:4px 0;'>
            <div style='display:flex;align-items:center;gap:8px;margin-bottom:6px;'>
                <span style='font-size:1.1rem;'>❌</span>
                <strong style='color:#991B1B;font-size:0.95rem;'>Flow error</strong>
            </div>
            <div style='color:#7F1D1D;font-size:0.88rem;font-family:monospace;
                        background:#FEE2E2;border-radius:6px;padding:8px 10px;
                        white-space:pre-wrap;word-break:break-word;'>{error_message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("🔍 Show traceback"):
        st.code(trace, language="python")


# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("running",              False),
    ("chat_history",         []),
    ("msg_id",               0),
    ("last_error",           None),
    ("run_history",          []),
    ("pending_feedback",     None),
    # ── multiprocessing replacements for the old threading primitives ──────
    ("_mp_queue",            None),   # multiprocessing.Queue  (parent reads)
    ("_flow_proc",           None),   # multiprocessing.Process handle
    # ── everything else unchanged ──────────────────────────────────────────
    ("_result_holder",       None),
    ("_live_segments",       None),
    ("_current_agent",       None),
    ("_agent_key_counter",   None),
    ("_run_start_time",      None),
    ("_run_start_monotonic", None),
    ("_paused_elapsed",      0.0),
    ("_pause_started_at",    None),
    ("_temp_dir",            None),
    ("_listener",            None),
    ("_final_answer",        ""),
    ("app_feedback",         False),
    ("complete_run",         False),
    ("_left_status_box",     None),
    ("_mp_response_queue",   None),
    ("_last_audio_id",       None),
    # ── this run's audit-folder name; set once per run in _run_execution
    # and read back at save time. Must live in session_state (not a
    # plain local) since a tool_input_needed pause calls st.rerun() mid-
    # run, tearing down _run_execution's call stack entirely — see the
    # note above make_run_id().
    ("_run_id",              None),
    # ── event-loop tracking that must survive tool_input_needed reruns ─────
    ("_last_agent",          ""),
    ("_originating_agent",   ""),
    ("_active_guardrail",    None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# Must run before the composer text_area (key="_composer_text") is
# instantiated further down — Streamlit forbids setting session_state for
# a widget's key after that widget has already been created in the same
# script run, so clearing happens here, at the top of the *next* run,
# via a plain (non-widget) flag instead.
if st.session_state.get("_clear_composer", False):
    st.session_state._composer_text = ""
    st.session_state._clear_composer = False


def _current_segment() -> dict:
    segs = st.session_state._live_segments
    return segs[-1] if segs else {}


def _push_segment():
    st.session_state._live_segments.append({})
    st.session_state._agent_key_counter = {}
    st.session_state._current_agent     = None


def _log_human_decision(kind: str, title: str, body: str = ""):
    """
    Records a human decision (study-selection approval, clinical-context
    checklist, etc.) as an entry on whichever agent block is currently
    open, instead of starting a new segment.

    Tool-level HITL hooks (download_studies, ich_rag_retrieval) pause the
    *same* child process mid-task — it's blocked on response_queue.get()
    inside the before_tool_call hook, not finished. The agent's box in the
    execution panel is still "in progress" at this point. Calling
    _push_segment() here (as the flow-level @human_feedback branch does)
    would reset st.session_state._current_agent to None, which causes two
    problems:
      1. Any tool_done/task_done event that lands after the user submits
         (which is common for ich_rag_retrieval, since its ToolUsageStarted
         event already fired before the hook paused it) gets silently
         dropped, because those handlers only append output when
         `st.session_state._current_agent` is truthy. This is why
         multi-select clinical-context results were vanishing.
      2. If a fresh tool_start/task_start event *does* arrive, open_block()
         sees current_agent is None and starts a brand-new box in a new
         segment instead of continuing the one that was already open —
         splitting one continuous run into two visible boxes.

    Logging the decision as an entry on the still-open box (mirroring how
    the "tool_resumed" event already logs the hook unblocking) keeps
    _current_agent intact, so later events attach where they should.
    """
    if st.session_state._live_segments is None:
        return
    cur = st.session_state._current_agent
    seg = _current_segment()
    if cur:
        if cur not in seg:
            seg[cur] = {"text": "", "entries": [], "images": []}
        seg[cur]["entries"].append({"kind": kind, "title": title, "body": body})
    else:
        # No agent block is currently open (shouldn't normally happen for
        # these two tool-level hooks, but keep a safe fallback so the
        # decision is still visible somewhere).
        seg["👤 Human Input"] = {"text": body or title, "entries": [], "images": []}


def _active_elapsed_str() -> str:
    secs = int(get_active_elapsed(
        st.session_state._run_start_monotonic,
        st.session_state._paused_elapsed,
        st.session_state._pause_started_at,
    ))
    mins, secs = divmod(secs, 60)
    return f"{mins}m {secs:02d}s" if mins else f"{secs}s"


# ── UI Layout ─────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Radiology Co-worker", layout="wide")
st.markdown(
    """
    <style>
    div[data-testid="stButton"] button[kind="primary"] {
        border-radius: 999px; border: 0; padding: 0.5rem 1rem; font-weight: 600;
        box-shadow: 0 6px 18px rgba(29,78,216,0.22);
        transition: transform 0.12s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover {
        transform: translateY(-1px); box-shadow: 0 10px 24px rgba(29,78,216,0.28);
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown("**Notes:** To visualize exams, you must have [Weasis](https://weasis.org/en/getting-started/download-dicom-viewer/index.html) installed and to have the :red[**VPN configuration**] set up.\n If Chrome blocks the microphone, allow `http://gpuserver.di.uminho.pt:8501/` at `chrome://flags/#unsafely-treat-insecure-origin-as-secure` and restart.")
st.markdown("More information on [GitHub](https://github.com/Dinis-Mesquita/MARIA-An-Agentic-AI-Architecture-for-Hospital-Imaging-Service-Support).")
st.info("AI-generated content for informational purposes only. It does not constitute a final diagnosis or clinical decision and must be always reviewed by a qualified clinician before any clinical action is taken.",
    icon="⚠️")


if "show_execution_panel" not in st.session_state:
    st.session_state.show_execution_panel = True

_, toggle_col = st.columns([10, 2])
with toggle_col:
    if st.button(
        "⟨ Hide Execution Panel" if st.session_state.show_execution_panel else "⟩ Show Execution Panel",
        use_container_width=True,
        disabled=st.session_state.running,
        key="toggle_execution_panel",
        type="primary",
        #icon="🧭",
    ):
        st.session_state.show_execution_panel = not st.session_state.show_execution_panel
        st.rerun()

if st.session_state.show_execution_panel:
    left_col, right_col = st.columns([1.5, 1])
else:
    left_col  = st.container()
    right_col = None


# ── LEFT — Chat ───────────────────────────────────────────────────────────────
with left_col:
    st.subheader("Conversation")
    with st.container(height=550):
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                ts = msg.get("timestamp")
                if ts:
                    st.markdown(
                        f"<div style='font-size:0.68rem;color:#9CA3AF;margin-bottom:4px;'>{ts}</div>",
                        unsafe_allow_html=True,
                    )
                if msg.get("agent"):
                    st.caption(msg["agent"])
                if msg.get("is_error"):
                    render_error_chat_message(msg.get("error_message", "Unknown error"), msg.get("error_trace", ""))
                elif msg.get("text"):
                    st.markdown(msg["text"])
                if msg.get("files"):
                    files = msg["files"]
                    max_shown = 5

                    for f in files[:max_shown]:
                        st.caption(f"📎 {f.name}")

                    remaining = len(files) - max_shown
                    #if remaining > 0:
                    #   st.caption(f"📎 and {remaining} more file{'s' if remaining > 1 else ''}...")
                    if remaining > 0:
                        with st.expander(f"and {remaining} more file{'s' if remaining > 1 else ''}..."):
                            for f in files[max_shown:]:
                                st.caption(f"📎 {f.name}")

        if st.session_state.pending_feedback is not None:
            pending = st.session_state.pending_feedback
            kind    = pending.get("kind")

            # ── Tool-level HITL: checkbox study selection before retrieval ────────
            if kind == "tool_input_needed" and pending.get("tool") == "download_studies":
                studies    = pending.get("studies", [])
                request_id = pending.get("request_id")

                with st.chat_message("assistant"):
                    with st.container(border=True):
                        st.markdown("**Select studies to retrieve - Confirm any Study UIDs**")
                        st.caption(f"{len(studies)} Studies found - Please check the studies you want to retrieve")
                        print(f"STUDIES: {studies}")

                        selected_uids = []
                        for i, study in enumerate(studies):
                            label_parts = [
                                study.get("study_uid", "Unknown"),
                                study.get("patient_name", "Unknown"),
                                study.get("patient_id", "Unknown"),
                                study.get("study_date", ""),
                                study.get("modality", ""),
                                study.get("body_part", ""),
                                study.get("patient_sex", ""),
                                study.get("patient_age", ""),
                            ]
                            #description  = study.get("study_description", "")
                            series_count = study.get("series_count", "?")
                            label = " · ".join(p for p in label_parts if p)
                            #if description:
                            #    label += f" — {description}"
                            label += f" ({series_count} series)"

                            if st.checkbox(label, value=True, key=f"dl_study_{request_id}_{i}"):
                                selected_uids.append(study.get("study_uid"))

                        col1, col2 = st.columns([1, 1])
                        download_clicked = col1.button(
                            f"Retrieve {len(selected_uids)} Selected" if selected_uids else "Nothing selected",
                            type="primary",
                            use_container_width=True,
                            key=f"dl_submit_{request_id}",
                            disabled=not selected_uids,
                        )
                        cancel_clicked = col2.button(
                            "Cancel",
                            type="secondary",
                            use_container_width=True,
                            key=f"dl_cancel_{request_id}",
                        )

                        if download_clicked or cancel_clicked:
                            final_selection = selected_uids if download_clicked else []

                            # Log what the user did in the execution panel, as
                            # an entry on the still-open agent block (does NOT
                            # push a new segment — see _log_human_decision).
                            _log_human_decision(
                                "tool_resumed",
                                "👤 Human Approval",
                                (
                                    f"Approved for retrieval: {', '.join(final_selection)}"
                                    if final_selection else
                                    "Retrieval cancelled by user."
                                ),
                            )

                            # Resume the elapsed timer.
                            st.session_state._pause_started_at    = None
                            st.session_state._run_start_monotonic = time.monotonic()

                            # Unblock the hook in the child process.
                            # No new process spawned — the same child is still alive,
                            # blocked on response_queue.get() inside the hook.
                            st.session_state._mp_response_queue.put({
                                "request_id":          request_id,
                                "selected_study_uids": final_selection,
                            })

                            st.session_state.pending_feedback = None
                            st.session_state.running = True
                            st.rerun()

            # ── Tool-level HITL: clinical context checklist before RAG ────────────
            elif kind == "tool_input_needed" and pending.get("tool") == "ich_rag_retrieval":
                exams        = pending.get("exams", [])
                known_fields = pending.get("known_fields", [])
                request_id   = pending.get("request_id")

                with st.chat_message("assistant"):
                    with st.container(border=True):
                        st.markdown("**Add clinical context (optional)**")
                        exam_ids = ", ".join(e.get("exam_id", "Unknown") for e in exams)
                        st.caption(f"Exam(s): {exam_ids}" if exam_ids else "No exam metadata available.")
                        st.caption(
                            "Check any relevant clinical factors below, or continue without selecting any."
                        )

                        selected_fields = []
                        for field_info in known_fields:
                            field_name = field_info.get("field", "")
                            description = field_info.get("description", "")
                            label = field_name.replace("_", " ").capitalize()
                            # Description now lives in the checkbox's `help`
                            # tooltip (small "ⓘ" next to the label) instead
                            # of a separate st.caption() line underneath.
                            # With 19 items stacked, the old caption text
                            # was easy to misattribute to the wrong
                            # checkbox — the tooltip ties it unambiguously
                            # to the item it belongs to and keeps the list
                            # compact.
                            checked = st.checkbox(
                                label,
                                value=False,
                                key=f"rag_ctx_{request_id}_{field_name}",
                                help=description,
                            )
                            if checked:
                                selected_fields.append(field_name)

                        add_clicked = st.button(
                            f"Continue with {len(selected_fields)} selected" if selected_fields else "Continue with no context",
                            type="primary",
                            use_container_width=True,
                            key=f"rag_ctx_submit_{request_id}",
                        )

                        if add_clicked:
                            final_selected = selected_fields
                            skip = not final_selected

                            # Log what the user did in the execution panel, as
                            # an entry on the still-open agent block (does NOT
                            # push a new segment — see _log_human_decision).
                            # This is also what fixes the multi-select bug:
                            # previously _push_segment() here cleared
                            # _current_agent, so the tool_done/task_done events
                            # that follow (with the RAG results) had nowhere
                            # to attach and were silently dropped.
                            _log_human_decision(
                                "tool_resumed",
                                "👤 Clinical Context",
                                (
                                    f"Selected: {', '.join(final_selected)}"
                                    if final_selected else
                                    "No additional clinical context provided."
                                ),
                            )

                            # Resume the elapsed timer.
                            st.session_state._pause_started_at    = None
                            st.session_state._run_start_monotonic = time.monotonic()

                            # Unblock the hook in the child process — same
                            # child stays alive, blocked on response_queue.get()
                            # inside the hook. No new process, no resume_flow_process.
                            st.session_state._mp_response_queue.put({
                                "request_id":      request_id,
                                "skip":            skip,
                                "selected_fields": final_selected,
                            })

                            st.session_state.pending_feedback = None
                            st.session_state.running = True
                            st.rerun()

            # ── Flow-level HITL: text feedback for @human_feedback steps ─────────
            else:
                flow_id = pending.get("flow_id", "")
                output  = pending.get("method_output", "")
                message = pending.get("message", "")
                with st.chat_message("assistant"):
                    with st.container(border=True):
                        st.markdown("**Review required (Human-In-The-Loop)**")
                        if message:
                            st.markdown(message)
                        if output:
                            st.markdown(output)
                        feedback_text = st.text_area(
                            "Feedback (leave empty to approve):", height=120,
                            placeholder="Type changes here or leave blank to approve...",
                            key="hitl_feedback_text",
                        )
                        if st.button("Submit", type="primary", use_container_width=True, key="hitl_submit"):
                            fb = feedback_text.strip()
                            print(">>> RESUMING WITH FEEDBACK:", repr(fb))
                            st.session_state._pause_started_at    = None
                            st.session_state._run_start_monotonic = time.monotonic()

                            # This branch DOES spawn a genuinely new child
                            # process (resume_flow_process), so a fresh
                            # segment boundary here is correct — unlike the
                            # two tool-level hooks above.
                            if st.session_state._live_segments is not None:
                                _push_segment()
                                seg   = _current_segment()
                                label = "👤 Human Feedback"
                                seg[label] = {
                                    "text": (
                                        f"Output shown to user:\n"
                                        f"{output}\n\n"
                                        f"────────────────────\n\n"
                                        f"User feedback:\n"
                                        f"{fb or '(no changes — approved as-is)'}"
                                    ),
                                    "entries": [],
                                    "images": [],
                                }

                            new_q = multiprocessing.Queue()
                            st.session_state._mp_queue = new_q
                            resume_proc = resume_flow_process(
                                flow_id, fb, new_q, st.session_state._mp_response_queue, user_id,
                                run_id=st.session_state._run_id,   # NEW — same run's audit folder
                            )
                            st.session_state._flow_proc = resume_proc
                            st.session_state.pending_feedback = None
                            st.session_state.running = True
                            st.rerun()

        if st.session_state.running:
            with st.chat_message("assistant"):
                if st.session_state._left_status_box is None:
                    st.session_state._left_status_box = st.empty()
                update_status(
                    st.session_state._left_status_box,
                    st.session_state._current_agent,
                    st.session_state._run_start_monotonic,
                    st.session_state._paused_elapsed,
                    st.session_state._pause_started_at,
                )
        else:
            st.session_state._left_status_box = None

    is_input_disabled = st.session_state.running or st.session_state.pending_feedback is not None

    uploaded_files = st.file_uploader(
        "Attach files",
        accept_multiple_files=True,
        disabled=is_input_disabled,
        label_visibility="collapsed",
        key="file_uploader",
    )

    if "_composer_text" not in st.session_state:
        st.session_state._composer_text = ""

    # ── Mic popover: must run BEFORE the text_area below is instantiated,
    # so that setting st.session_state._composer_text here (to append the
    # transcript) happens before the widget with that key is created in
    # this same script run. Doing it the other way around raises a
    # StreamlitAPIException ("cannot modify session_state for a widget
    # after it's been instantiated").
    mic_col, input_col, send_col = st.columns([2, 7, 1])

    with mic_col:
        
        audio_value = st.audio_input(
            "Record", label_visibility="collapsed", disabled=is_input_disabled,
        )
        if audio_value is not None:
            audio_bytes = audio_value.getvalue()
            audio_id    = hash(audio_bytes)
            if st.session_state._last_audio_id != audio_id:
                st.session_state._last_audio_id = audio_id
                with st.spinner("Transcribing…"):
                    try:
                        transcript = transcribe_audio(audio_bytes)
                        existing = st.session_state._composer_text
                        st.session_state._composer_text = (
                            f"{existing} {transcript}".strip() if existing else transcript
                        )
                    except Exception as e:
                        st.error(f"Transcription failed: {e}")

    with input_col:
        typed_text = st.text_area(
            "Send a message...",
            key="_composer_text",
            height=70,
            label_visibility="collapsed",
            placeholder="Send a message...",
            disabled=is_input_disabled,
        )

    with send_col:
        send_clicked = st.button(
            "Send", type="primary", use_container_width=True, disabled=is_input_disabled,
        )

    user_input = None
    if send_clicked:
        user_input = st.session_state._composer_text.strip()

    if user_input and not st.session_state.running:
        if not user_input.strip():
            st.warning("Please enter a message before sending.")
        else:
            st.session_state.msg_id += 1
            st.session_state.chat_history.append({
                "id":        st.session_state.msg_id,
                "role":      "user",
                "text":      user_input,
                "files":     uploaded_files or [],
                "timestamp": datetime.now().strftime("%d %b %Y · %H:%M"),
            })
            st.session_state._live_segments       = [{}]
            st.session_state._run_start_time      = time.time()
            st.session_state._run_start_monotonic = time.monotonic()
            st.session_state._paused_elapsed      = 0.0
            st.session_state._pause_started_at    = None
            st.session_state._current_agent       = None
            st.session_state._agent_key_counter   = {}
            st.session_state._final_answer        = ""
            st.session_state.running              = True
            st.session_state._clear_composer      = True
            st.rerun()

    if st.session_state.complete_run:
        if st.session_state.app_feedback:
            st.markdown("---")
            st.success("Thank you for your feedback!")
        else:
            st.markdown("---")
            st.markdown("### Help us improve")
            if "feedback_rating" not in st.session_state:
                st.session_state.feedback_rating = None

            def render_feedback_button(label, value, col):
                selected     = st.session_state.feedback_rating == value
                button_label = f"**{label}**" if selected else label
                button_type  = "primary" if selected else "secondary"
                if col.button(button_label, use_container_width=True, type=button_type):
                    st.session_state.feedback_rating = value
                    st.rerun()

            col1, col2, col3 = st.columns(3)
            render_feedback_button("👍 Good", "Good", col1)
            render_feedback_button("😐 Okay", "Okay", col2)
            render_feedback_button("👎 Bad",  "Bad",  col3)

            with st.form("feedback_form", clear_on_submit=True):
                feedback_text = st.text_area(
                    "Additional feedback (optional)",
                    placeholder="Tell us what worked or what didn't...",
                    key="feedback_text",
                )
                if st.form_submit_button("Submit Feedback"):
                    if not st.session_state.feedback_rating:
                        st.warning("Please select a rating first.")
                    else:
                        save_feedback_csv(rating=st.session_state.feedback_rating, text=feedback_text)
                        st.success("Thank you for your feedback!")
                        st.session_state.app_feedback    = True
                        st.session_state.feedback_rating = None
                        st.rerun()


# ── RIGHT — Execution Log ─────────────────────────────────────────────────────
live_placeholder = None
status_box       = None

if right_col is not None and st.session_state.show_execution_panel:
    with right_col:
        st.subheader("Flow Execution")
        with st.container(height=550):
            for run_index, run in enumerate(st.session_state.run_history):
                render_run(run, run_index=run_index, expanded=False)

            live_segs = st.session_state._live_segments
            if live_segs is not None:
                status_box = st.empty()
                if st.session_state.running or st.session_state.pending_feedback is not None:
                    update_status(
                        status_box,
                        st.session_state._current_agent,
                        st.session_state._run_start_monotonic,
                        st.session_state._paused_elapsed,
                        st.session_state._pause_started_at,
                    )
                live_placeholder = st.empty()
                with live_placeholder.container():
                    for seg_idx, seg in enumerate(live_segs):
                        render_live_blocks(seg, st.session_state._current_agent,
                                          st.session_state.running, segment_index=seg_idx)

        bottom_metrics_placeholder = st.empty()
        render_system_metrics(bottom_metrics_placeholder)
        #st.image("src/agentic_flow/agentic_architecture.PNG", width='stretch')
        #st.markdown("Prompting tips:")
        #st.markdown("- Use quotes to refer to an id")



# ── EXECUTION ─────────────────────────────────────────────────────────────────
def _as_final_markdown(text: str) -> str:
    """The left panel receives the interface agent's raw JSON. Render the sections."""
    raw = (text or "").strip()
    if not raw.startswith("{"):
        return raw
    try:
        data = json.loads(raw)
    except Exception:
        return raw
    if not isinstance(data, dict) or "study_details" not in data:
        return raw
    try:
        rendered = FinalResponse.model_validate(data).to_markdown()
    except Exception:
        return raw
    return rendered.strip() or raw


def _run_execution(status_box=None, left_status_box=None):
    """
    Drives the event loop.  The flow now runs in a child *process*
    (`_flow_proc`) and communicates back through `_mp_queue`.

    On first call  → spawns a new process via start_flow_process()
    On resume call → process was already spawned in the HITL submit handler
    """
    mp_q: multiprocessing.Queue = st.session_state._mp_queue

    # ── First call: spawn the child process ───────────────────────────────
    if mp_q is None:
        last_user = get_last_user_message()
        raw_files = last_user.get("files", []) or []
        username  = st.session_state.get("username", "unknown")

        if st.session_state._live_segments is None:
            st.session_state._live_segments       = [{}]
            st.session_state._run_start_time      = time.time()
            st.session_state._run_start_monotonic = time.monotonic()
            st.session_state._paused_elapsed      = 0.0
            st.session_state._pause_started_at    = None
            st.session_state._agent_key_counter   = {}
            st.session_state._current_agent       = None

        run_start_time = st.session_state._run_start_time

        # Generate the audit-folder name now (not just at save time) so
        # uploads and the eventual run.txt land in the same folder. Kept
        # in session_state — see the note above make_run_id() for why.
        run_id  = make_run_id(username, run_start_time)
        run_dir = get_run_dir(username, run_id)
        os.makedirs(run_dir, exist_ok=True)
        ensure_run_subdirs(run_dir)  # creates uploads/ (and anything else audit_log manages)
        st.session_state._run_id = run_id

        file_paths, temp_dir = stage_uploaded_files(raw_files, run_dir)
        extract_archives(file_paths, temp_dir)

        st.session_state._temp_dir     = temp_dir
        st.session_state._final_answer = ""

        mp_q = multiprocessing.Queue()
        response_q = multiprocessing.Queue()          # NEW
        st.session_state._mp_queue = mp_q
        st.session_state._mp_response_queue = response_q   # NEW

        proc = start_flow_process(
            user_goal=last_user.get("text", ""),
            user_id=user_id,
            temp_dir=temp_dir,
            event_queue=mp_q,
            response_queue=response_q,                # NEW
            run_id=run_id,                             # NEW — enables per-user cleanup in the subprocess
        )
        st.session_state._flow_proc = proc
        print(f">>> [MULTIPROCESSING] NEW flow process spawned — PID={proc.pid} | user_goal={last_user.get('text','')[:80]!r}")
        # ── vLLM start (disabled — handled externally) ────────────────────
        
        #try:
        #    vllm_proc = start_vllm()
        #except Exception as vllm_exc:
        #    error_message = f"vLLM failed to start: {vllm_exc}"
        #    error_trace   = traceback.format_exc()
        #    print(f">>> VLLM START ERROR: {error_message}")
        #    result_holder["error"] = RuntimeError(error_message)
        #    result_holder["trace"] = error_trace
        #    event_queue.put({"kind": "done"})
        #    vllm_proc = None

        #st.session_state._vllm_proc = vllm_proc

        #if vllm_proc is not None:
        #    st.session_state._vllm_ready = True
        #---------
        

    else:
        # Resumed: process was already started in the HITL submit button handler
        run_start_time = st.session_state._run_start_time

    result_holder: dict = {}

    # ── Event-loop tracking that must survive a tool_input_needed pause ────
    # These live in session_state (not plain locals) because a
    # "tool_input_needed" event triggers st.rerun() mid-loop, which tears
    # down this function's call stack entirely. A fresh call to
    # _run_execution() on the next rerun would otherwise reset any plain
    # local back to its initial value, losing track of which agent/task
    # was in flight and dropping that agent's final output.
    for key, default in [
        ("_last_agent",        ""),
        ("_originating_agent", ""),
        ("_active_guardrail",  None),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    # ── Live-rendering helpers (identical to original) ────────────────────
    def redraw():
        if live_placeholder is None:
            return
        with live_placeholder.container():
            for seg_idx, seg in enumerate(st.session_state._live_segments):
                render_live_blocks(seg, st.session_state._current_agent,
                                   st.session_state.running, segment_index=seg_idx)

    def open_block(base_key: str) -> str:
        counter = st.session_state._agent_key_counter
        seg     = _current_segment()
        if (st.session_state._current_agent is None
                or not st.session_state._current_agent.startswith(base_key)):
            count = counter.get(base_key, 0) + 1
            counter[base_key] = count
            key = base_key if count == 1 else f"{base_key} ({count})"
            st.session_state._current_agent = key
            if key not in seg:
                seg[key] = {"text": "", "entries": [], "images": []}
        return st.session_state._current_agent

    def _append_to_block(key: str, text: str):
        seg = _current_segment()
        if key not in seg:
            seg[key] = {"text": "", "entries": [], "images": []}
        existing = seg[key]["text"].strip()
        seg[key]["text"] = (existing + "\n\n" + text) if existing else text

    def _add_entry(key: str, kind: str, title: str, body: str = ""):
        seg = _current_segment()
        if key not in seg:
            seg[key] = {"text": "", "entries": [], "images": []}
        seg[key]["entries"].append({"kind": kind, "title": title, "body": body})

    def _add_images(key: str, image_paths: list):
        """
        Attaches images (raw bytes, file paths, or URLs — anything
        st.image() accepts) to the given agent block so they render as
        real st.image() widgets under the card (native fullscreen expand
        on click). For the vision tool, these arrive as raw bytes decoded
        from the MCP tool's response — see _make_m0009_1_image_hook in
        flow_process.py — never as a folder path.
        """
        if not image_paths:
            return
        seg = _current_segment()
        if key not in seg:
            seg[key] = {"text": "", "entries": [], "images": []}
        seg[key]["images"].extend(image_paths)

    def update_both(system_starting=False):
        for box in [status_box, st.session_state._left_status_box]:
            update_status(
                box,
                st.session_state._current_agent,
                st.session_state._run_start_monotonic,
                st.session_state._paused_elapsed,
                st.session_state._pause_started_at,
                system_starting=system_starting,
            )

    update_both()

    # ── Event loop ────────────────────────────────────────────────────────
    last_timer_second   = -1
    last_metrics_update = 0.0

    try:
        while True:
            now = time.time()

            active_elapsed_s = int(get_active_elapsed(
                st.session_state._run_start_monotonic,
                st.session_state._paused_elapsed,
                st.session_state._pause_started_at,
            ))
            if active_elapsed_s != last_timer_second:
                last_timer_second = active_elapsed_s
                update_both()
                redraw()

            if (now - last_metrics_update) >= 1.0:
                render_system_metrics(bottom_metrics_placeholder)
                last_metrics_update = now

            # ── drain the multiprocessing queue ───────────────────────────
            try:
                event = mp_q.get(timeout=0.1)
                print(event)
            except Exception:   # queue.Empty or EOFError if child crashed
                # Check whether child died unexpectedly
                proc = st.session_state._flow_proc
                if proc is not None and not proc.is_alive() and mp_q.empty():
                    result_holder["error"] = RuntimeError(
                        f"Flow process exited unexpectedly (code {proc.exitcode})"
                    )
                    result_holder["trace"] = ""
                    break
                continue

            kind = event.get("kind")

            # ── terminal event ─────────────────────────────────────────────
            if kind == "done":
                if "error" in event:
                    result_holder["error"] = RuntimeError(event["error"])
                    result_holder["trace"] = event.get("trace", "")
                else:
                    result_holder["result"] = event.get("result", "")
                break


            elif kind in (
                "debug_hooks_registered", "debug_hook_fired",
                "debug_tool_run", "hook_error",
            ):
                print(f">>> [HITL DEBUG] {event}")
                cur = st.session_state._current_agent
                if cur:
                    if kind == "debug_hooks_registered":
                        title = (
                            f"Hooks registered: {event.get('count', 0)}"
                            f" | HITL active: {event.get('hitl_active', '?')}"
                        )
                        body  = ""
                    elif kind == "debug_hook_fired":
                        title = f"Hook fired: {event.get('tool', '?')}"
                        body  = str(event.get("study_uids", ""))
                    elif kind == "debug_tool_run":
                        title = (
                            f"download_studies.run() pid={event.get('pid', '?')}"
                            f" | HITL={event.get('hitl_active', '?')}"
                            f" | studies={event.get('study_count', '?')}"
                        )
                        body  = ""
                    else:
                        title = f"Hook error: {event.get('tool', '?')}"
                        body  = f"{event.get('error', '')}\n\n{event.get('trace', '')}"
                    _add_entry(cur, "tool_start", title, body)
                    redraw()

            elif kind == "tool_input_needed":
                # The study-retrieval hook is blocking on response_queue.get() inside the
                # child process. Pause the timer, store the pending state, stop the
                # drain loop and let Streamlit rerun to render the checkbox UI.
                # The child process stays alive — we just stop polling it for now.
                st.session_state._paused_elapsed = get_active_elapsed(
                    st.session_state._run_start_monotonic,
                    st.session_state._paused_elapsed,
                    st.session_state._pause_started_at,
                )
                st.session_state._run_start_monotonic = None
                st.session_state._pause_started_at    = time.monotonic()
                st.session_state.pending_feedback = {
                    "kind":         "tool_input_needed",
                    "request_id":   event.get("request_id"),
                    "tool":         event.get("tool"),
                    "studies":      event.get("studies", []),
                    "exams":        event.get("exams", []),
                    "known_fields": event.get("known_fields", []),
                }
                st.session_state.running = False
                st.rerun()



            elif kind == "feedback_needed":
                st.session_state._paused_elapsed = get_active_elapsed(
                    st.session_state._run_start_monotonic,
                    st.session_state._paused_elapsed,
                    st.session_state._pause_started_at,
                )
                st.session_state._run_start_monotonic = None
                st.session_state._pause_started_at    = time.monotonic()
                st.session_state.pending_feedback = {
                    "flow_id":       event.get("flow_id", ""),
                    "method":        event.get("method", ""),
                    "method_output": event.get("method_output", ""),
                    "message":       event.get("message", ""),
                    "outcomes":      event.get("outcomes", []),
                }

            elif kind == "method_error":
                key = open_block(f"⚙ {event.get('method') or 'step'}")
                _append_to_block(key, f"❌ **Error:** {event.get('error', '')}")
                redraw()

            elif kind == "task_start":
                if st.session_state._active_guardrail is None:
                    agent = event.get("agent") or st.session_state._last_agent or "Agent"
                    st.session_state._last_agent = agent
                    st.session_state._originating_agent = ""
                    open_block(agent)
                    redraw()

            elif kind == "task_done":
                agent  = event.get("agent") or st.session_state._last_agent or ""
                output = event.get("output") or ""
                if output:
                    st.session_state._final_answer = output
                if st.session_state._active_guardrail is None:
                    target = st.session_state._originating_agent or st.session_state._last_agent or agent
                    if target:
                        key = open_block(target)
                        if output:
                            _append_to_block(key, output)
                        st.session_state._originating_agent = ""
                        redraw()

            elif kind == "guardrail_start":
                guardrail   = event.get("guardrail", "guardrail")
                retry_count = event.get("retry_count", 0)
                st.session_state._originating_agent = st.session_state._last_agent
                st.session_state._active_guardrail  = guardrail
                cur = st.session_state._current_agent
                if cur:
                    retry_label = f" (retry {retry_count})" if retry_count else ""
                    _add_entry(cur, "guardrail_start", f"Guardrail validating{retry_label}: {guardrail}")
                    redraw()

            elif kind == "guardrail_done":
                success     = event.get("success", True)
                error       = event.get("error", "")
                retry_count = event.get("retry_count", 0)
                target_key  = st.session_state._originating_agent or st.session_state._current_agent
                if target_key:
                    if success:
                        _add_entry(target_key, "guardrail_pass", "Guardrail passed")
                        st.session_state._active_guardrail  = None
                        st.session_state._originating_agent = ""
                    else:
                        retry_label = f" — retry {retry_count + 1}" if retry_count else ""
                        err_preview = f": {error}" if error else ""
                        _add_entry(target_key, "guardrail_warn",
                                   f"Guardrail failed{retry_label}{err_preview} — agent will retry")
                    redraw()

            elif kind == "guardrail_fail":
                error       = event.get("error", "")
                retry_count = event.get("retry_count", 0)
                target_key  = st.session_state._originating_agent or st.session_state._current_agent
                if target_key:
                    err_preview = f": {error}" if error else ""
                    _add_entry(target_key, "guardrail_fail",
                               f"Guardrail hard-failed (attempt {retry_count}){err_preview}")
                    redraw()
                st.session_state._active_guardrail  = None
                st.session_state._originating_agent = ""

            elif kind == "crew_done":
                output = event.get("output") or ""
                if output:
                    st.session_state._final_answer = output

            elif kind == "tool_start":
                agent = event.get("agent") or ""
                tool  = event.get("tool") or "tool"
                inp   = event.get("input") or ""
                if agent:
                    open_block(agent)
                cur = st.session_state._current_agent
                if cur:
                    _add_entry(cur, "tool_start", f"Using tool: {tool}", inp)
                    redraw()

            elif kind == "tool_resumed":
                # A before_tool_call hook (download approval / clinical context)
                # just unblocked. The actual tool call (download, RAG subprocess,
                # etc.) can take a while and won't emit anything else until
                # tool_done — this entry is what fills that gap so the run
                # doesn't look frozen right after the user submits input.
                cur = st.session_state._current_agent
                if cur:
                    _add_entry(cur, "tool_resumed", event.get("detail", "Resuming…"))
                    redraw()

            elif kind == "tool_done":
                cur = st.session_state._current_agent
                tool_name = event.get("tool", "tool")
                if cur:
                    if event.get("output"):
                        _add_entry(cur, "tool_done", f"{tool_name} done", event.get("output", ""))
                    _add_images(cur, event.get("images", []))
                    redraw()

            elif kind == "tool_error":
                cur = st.session_state._current_agent
                if cur:
                    _add_entry(cur, "tool_error", "Tool error", event.get("error", ""))
                    redraw()

    except Exception as e:
        result_holder["error"] = e
        result_holder["trace"] = traceback.format_exc()

    # ── Post-loop ─────────────────────────────────────────────────────────
    if st.session_state.pending_feedback is not None:
        # Paused for HITL — do NOT clear state, just stop running flag
        st.session_state.running = False
        st.rerun()
        return

    # Clean up child process handle
    proc = st.session_state._flow_proc
    if proc is not None:
        proc.join(timeout=5)
        if proc.is_alive():
            proc.terminate()
    st.session_state._flow_proc = None
    st.session_state._mp_queue  = None

    run_end_time         = time.time()
    final_active_elapsed = get_active_elapsed(
        st.session_state._run_start_monotonic,
        st.session_state._paused_elapsed,
        st.session_state._pause_started_at,
    )
    final_answer = st.session_state._final_answer or ""

    all_agents: list = []
    for seg in (st.session_state._live_segments or []):
        for name, data in seg.items():
            all_agents.append((name, data))

    if "error" in result_holder:
        error_message = str(result_holder["error"])
        error_trace   = result_holder.get("trace", "")
        run_record = {
            "label":           (get_last_user_message() or {}).get("text", "")[:60],
            "agents":          all_agents,
            "start_time":      run_start_time,
            "end_time":        run_end_time,
            "active_duration": final_active_elapsed,
            "run_id":          st.session_state._run_id,
            "username":        user_id,
            "error":           {"message": error_message, "trace": error_trace},
        }
        st.session_state.run_history.append(run_record)
        save_run_to_disk(user_id, run_record, st.session_state._run_id)
        st.session_state.chat_history.append({
            "role":          "assistant",
            "agent":         "Flow Assistant",
            "is_error":      True,
            "error_message": error_message,
            "error_trace":   error_trace,
            "timestamp":     datetime.now().strftime("%d %b %Y · %H:%M"),
        })
    else:
        run_record = {
            "label":           (get_last_user_message() or {}).get("text", "")[:60],
            "agents":          all_agents,
            "start_time":      run_start_time,
            "end_time":        run_end_time,
            "active_duration": final_active_elapsed,
            "run_id":          st.session_state._run_id,
            "username":        user_id,
        }
        st.session_state.run_history.append(run_record)
        save_run_to_disk(user_id, run_record, st.session_state._run_id)
        if final_answer.strip():
            chat_text = _as_final_markdown(final_answer)
        elif result_holder.get("result", "").strip():
            chat_text = _as_final_markdown(result_holder["result"])
        elif all_agents:
            last_data = all_agents[-1][1]
            chat_text = last_data.get("text", "") if isinstance(last_data, dict) else last_data
        else:
            chat_text = ""

        st.session_state.chat_history.append({
            "role":      "assistant",
            "agent":     "Flow Assistant",
            "text":      chat_text,
            "timestamp": datetime.now().strftime("%d %b %Y · %H:%M"),
        })

    st.session_state.complete_run = True

    # Clear per-run state
    st.session_state._live_segments       = None
    st.session_state._current_agent       = None
    st.session_state._agent_key_counter   = None
    st.session_state._run_start_time      = None
    st.session_state._run_start_monotonic = None
    st.session_state._paused_elapsed      = 0.0
    st.session_state._pause_started_at    = None
    st.session_state._temp_dir            = None
    st.session_state._listener            = None
    st.session_state._final_answer        = ""
    st.session_state._result_holder       = None
    st.session_state._last_agent          = ""
    st.session_state._originating_agent   = ""
    st.session_state._active_guardrail    = None
    st.session_state._run_id              = None

    st.session_state.running = False
    st.rerun()


if st.session_state.running:
    _run_execution(
        status_box=status_box,
        left_status_box=st.session_state._left_status_box,
    )