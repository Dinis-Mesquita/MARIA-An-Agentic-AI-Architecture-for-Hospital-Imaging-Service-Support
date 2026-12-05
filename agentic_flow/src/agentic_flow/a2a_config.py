"""A2A card for one agent. This does not open a port."""

import os


def a2a_url(port_env: str) -> str | None:
    """http://127.0.0.1:<port> from A2A_PUBLIC_URL and that agent's port."""
    public = os.getenv("A2A_PUBLIC_URL", "").strip().rstrip("/")
    port = os.getenv(port_env, "").strip()
    if not public or not port:
        return None
    return f"{public}:{port}"


def a2a_config(port_env: str):
    """Shared A2A_API_KEY. Each agent only changes the port in .env."""
    if not os.getenv("A2A_API_KEY", "").strip():
        return None
    url = a2a_url(port_env)
    if url is None:
        return None
    try:
        from a2a_server import make_a2a_config
    except ImportError:
        return None
    return make_a2a_config(url)
