import bcrypt
import json
import os
import time
import streamlit as st
from pathlib import Path

# ── Credentials ───────────────────────────────────────────────────────────────
CREDENTIALS_FILE = "src/agentic_flow/credentials.json"

def _load_credentials() -> dict[str, str]:
    path = Path(CREDENTIALS_FILE)
    if not path.exists():
        st.error(f"Credentials file not found: {CREDENTIALS_FILE}")
        return {}
    try:
        data = json.loads(path.read_text())
        users = data["users"]
        if not isinstance(users, list) or not users:
            raise KeyError("users")
        return {
            entry["username"]: entry["password_hash"]
            for entry in users
        }
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        st.error(f"Invalid credentials file: {e}")
        return {}

# ── Config ────────────────────────────────────────────────────────────────────
MAX_ATTEMPTS = 5
ATTEMPT_DELAY_SECONDS = 1


def _verify_password(password: str, password_hash: str) -> bool:
    if not password_hash:
        st.error("Missing password_hash in credentials file.")
        return False
    try:
        return bcrypt.checkpw(
            password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except ValueError:
        st.error("Invalid password_hash format.")
        return False


# ── Rate limiting ─────────────────────────────────────────────────────────────
def _get_attempts() -> list[float]:
    return st.session_state.get("_attempts", [])


def is_locked_out() -> tuple[bool, int]:
    attempts = _get_attempts()
    if len(attempts) >= MAX_ATTEMPTS:
        return True, 0
    return False, 0


def record_attempt():
    attempts = _get_attempts()
    attempts.append(1.0)
    st.session_state._attempts = attempts


def attempts_left() -> int:
    return MAX_ATTEMPTS - len(_get_attempts())


# ── Login UI ──────────────────────────────────────────────────────────────────
def render_login():
    st.title("Authentication")

    locked, _ = is_locked_out()
    if locked:
        st.error("🔒 Too many failed attempts. Please reload the page to try again.")
        return

    username = st.text_input("Username", max_chars=32)
    password = st.text_input("Password", type="password", max_chars=128)

    feedback = st.session_state.pop("_login_feedback", None)
    if feedback:
        level, text = feedback
        if level == "error":
            st.error(text)

    if st.button("Login", type="primary"):
        now = time.time()
        last_attempt = st.session_state.get("_last_login_attempt_at", 0.0)
        if now - last_attempt < ATTEMPT_DELAY_SECONDS:
            st.error("⏳ Please wait 1 second before trying again.")
            return
        st.session_state._last_login_attempt_at = now

        if not username or not password:
            st.error("Please fill in all fields.")
            return

        locked, _ = is_locked_out()
        if locked:
            st.rerun()
            return

        users = _load_credentials()
        stored_hash = users.get(username)
        password_ok = bool(stored_hash) and _verify_password(password, stored_hash)

        if password_ok:
            st.session_state.logged_in = True
            st.session_state.username = username
            st.rerun()
        else:
            record_attempt()
            left = attempts_left()
            if left == 0:
                st.session_state["_login_feedback"] = (
                    "error",
                    "🔒 Too many failed attempts. Please reload the page to try again.",
                )
            else:
                st.session_state["_login_feedback"] = (
                    "error",
                    f"❌ Invalid credentials. **{left} attempt(s)** remaining before lockout.",
                )
            st.rerun()