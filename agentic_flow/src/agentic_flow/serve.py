"""Start A2A listeners and the Streamlit app in this container."""

import os
import signal
import subprocess
import sys

# The Streamlit command this process will launch. It does not run A2A.
_STREAMLIT = [
    "streamlit",
    "run",
    "src/agentic_flow/app.py",          # the in-app flow UI
    "--server.port=8501",               # UI port; A2A uses 8502+
    "--server.address=0.0.0.0",         # listen inside the container, not only localhost
    "--server.enableCORS=false",
    "--server.enableXsrfProtection=false",
    "--server.enableWebsocketCompression=false",
    "--server.headless=true",           # no browser, no prompt; Docker runs it
]

# Every process started below. Used to stop them together.
children: list[subprocess.Popen] = []


def _stop(*_args) -> None:
    # Docker stop sends SIGTERM. Ctrl+C sends SIGINT. Both land here.
    for process in children:
        if process.poll() is None:      
            process.terminate()
    sys.exit(0)


def main() -> None:
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    # A2A listeners are off. Streamlit is the only process started here.
    # if os.getenv("A2A_API_KEY", "").strip():
    #     # One process per worker. Review, orchestrator, and interface are not in SERVERS.
    #     from a2a_server import SERVERS
    #
    #     for name in SERVERS:
        #         # Example: python src/agentic_flow/a2a_server.py recommendation
    #         children.append(
    #             subprocess.Popen([sys.executable, "src/agentic_flow/a2a_server.py", name])
    #         )

    app = subprocess.Popen(_STREAMLIT)   # the UI; this parent does not serve HTTP itself
    children.append(app)
    code = app.wait()                    # block here until Streamlit exits
    for process in children:
        if process.poll() is None:       # shut down any A2A listener still up
            process.terminate()
    sys.exit(code)                       # container exits with Streamlit's status


if __name__ == "__main__":
    main()
