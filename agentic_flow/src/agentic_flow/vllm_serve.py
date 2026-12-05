import os, shutil, subprocess, time, signal
import urllib.request, urllib.error

VLLM_ENV_PY = "/mounts/dinis/projeto_tese/agentic_flow/vllm_venv/bin/python"
VLLM_HOST    = "0.0.0.0"
VLLM_PORT    = "8001"
VLLM_STARTUP_TIMEOUT = 180   # seconds to wait for the server to be ready

#Qwen/Qwen2.5-7B-Instruct
qwen_model= "Qwen/Qwen3-4B-Instruct-2507"
medgemma_model = "google/medgemma-1.5-4b-it"

cmd_qwen = [
        VLLM_ENV_PY, "-m", "vllm.entrypoints.openai.api_server",
        "--model", qwen_model,
        "--host",                   VLLM_HOST,
        "--port",                   VLLM_PORT,
        "--served-model-name",      "manager",
        "--dtype",                  "bfloat16",
        "--gpu-memory-utilization", "0.33",
        "--max-model-len",          "4096",
        "--max-num-seqs",           "1",
        "--enable-auto-tool-choice",
        "--tool-call-parser",       "hermes",
        
        #"--default-chat-template-kwargs", '{"enable_thinking": true}'
    ]

cmd_qwen35 = [
        VLLM_ENV_PY, "-m", "vllm.entrypoints.openai.api_server",
        "--model", "Qwen/Qwen3.5-9B",
        "--host",                   VLLM_HOST,
        "--port",                   VLLM_PORT,
        "--served-model-name",      "manager",
        "--dtype",                  "bfloat16",
        "--gpu-memory-utilization", "0.45",
        "--max-model-len",          "4096",
        "--max-num-seqs",           "1",
        "--enable-auto-tool-choice",
        "--tool-call-parser",       "qwen3_coder",
        
    ]

cmd_medgemma = [
        VLLM_ENV_PY, "-m", "vllm.entrypoints.openai.api_server", medgemma_model,
        "--host",                   VLLM_HOST,

        "--port",                   VLLM_PORT,
        "--served-model-name",      "manager",
        "--dtype",                  "bfloat16",
        "--gpu-memory-utilization", "0.25",
        "--max-model-len",          "4096",
        "--max-num-seqs",           "1",
    "--enable-auto-tool-choice",
    "--tool-call-parser",       "pythonic",  
        #"--limit-mm-per-prompt '{"image": 1}'"
    ]
    
cmd_llama = [
    VLLM_ENV_PY, "-m", "vllm.entrypoints.openai.api_server", "meta-llama/Llama-3.1-8B-Instruct",
    "--host",                   VLLM_HOST,
    "--port",                   VLLM_PORT,
    "--served-model-name",      "manager",
    "--dtype",                  "bfloat16",
    "--gpu-memory-utilization", "0.35",
    "--max-model-len",          "8192",
    "--max-num-seqs",           "1",
    "--enable-auto-tool-choice",
    "--tool-call-parser",       "llama3_json",
]

cmd_mistral = [
    VLLM_ENV_PY, "-m", "vllm.entrypoints.openai.api_server", "mistralai/Mistral-7B-Instruct-v0.3",
    "--host",                   VLLM_HOST,
    "--port",                   VLLM_PORT,
    "--served-model-name",      "manager",
    "--dtype",                  "bfloat16",
    "--gpu-memory-utilization", "0.35",
    "--max-model-len",          "4096",   # down from 8192
    "--max-num-seqs",           "1",
    "--enable-auto-tool-choice",
    "--tool-call-parser",       "mistral",
]

def start_vllm(): 
    """Start vLLM server as a background process and wait until it's ready."""
    
    cmd = cmd_qwen
    print(f"[vLLM] Starting server: {' '.join(cmd)}")
    proc = subprocess.Popen(    #Popen doesn't wait for the process to finish
        cmd,
        #stdout=subprocess.PIPE, #Creates an internal pipe where vLLM's output gets sent, instead of printing to your terminal
        #stderr=subprocess.STDOUT, #merges stderr into stdout
        #meter em comentario caso seja necessario ver que erros existem
        text=True,
        preexec_fn=os.setsid,   # gives us a process group to kill cleanly
    )

    # Poll until the health endpoint responds or timeout is reached
    
    deadline = time.time() + VLLM_STARTUP_TIMEOUT
    while time.time() < deadline:
        if proc.poll() is not None: #checks if the process has exited, returns None if still running, or an exit code if it stopped. Detects a crash during startup.
            raise RuntimeError(f"[vLLM] Process exited unexpectedly during startup.")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=2)
            print("[vLLM] Server is ready.")
            return proc
        except urllib.error.URLError:
            time.sleep(2)

    proc.terminate()
    raise TimeoutError(f"[vLLM] Server did not become ready within {VLLM_STARTUP_TIMEOUT}s.")


def stop_vllm(proc):
    if proc and proc.poll() is None:
        print("[vLLM] Stopping server…")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            time.sleep(3)
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception as e:
            print(f"Error killing vLLM: {e}")