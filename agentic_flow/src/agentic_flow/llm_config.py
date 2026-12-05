"""CrewAI client. Uncomment the local block below to switch off Qwen."""

import os

from crewai import LLM

# Qwen on the gpuserver2 LiteLLM proxy. Reachable only over the VPN.
# The key is LLM_API_KEY in .env.
LLM_MODEL = "nvidia/Qwen3.8-27B-NVFP4"
LLM_BASE_URL = "http://10.0.0.3:4000/v1"
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()

# Local vLLM, served as "manager" on port 8001.
# Uncomment these three lines to override the Qwen settings above.
#LLM_MODEL = "manager"
#LLM_BASE_URL = "http://host.docker.internal:8001/v1"  # "http://vllm:8001/v1", "http://localhost:8001/v1"
#LLM_API_KEY = "not-needed"


def make_llm(**kwargs):
    """OpenAI-compatible client using LLM_MODEL, LLM_BASE_URL, and LLM_API_KEY.

    provider='openai' keeps a model id that contains a slash, such as
    nvidia/Qwen3.8-27B-NVFP4. Without it, CrewAI treats 'nvidia' as the provider.
    """
    if not LLM_API_KEY:
        raise ValueError("LLM_API_KEY is not set. Add it to .env.")

    extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    caller_extra = kwargs.pop("extra_body", None)
    if caller_extra:
        extra_body.update(caller_extra)

    params = {
        "model": LLM_MODEL,
        "provider": "openai",
        "base_url": LLM_BASE_URL,
        "api_key": LLM_API_KEY,
        "temperature": 0.6,
        "extra_body": extra_body,
    }
    params.update(kwargs)
    return LLM(**params)
