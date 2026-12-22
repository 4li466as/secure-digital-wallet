"""Single-user authentication for SecureDigitalWallet.

The application is an individual, single-user vault.  It is protected by one
password whose salted PBKDF2-SHA256 hash is stored in ``data/auth.json``.
Neither the password nor the Fernet vault key is ever written to the session,
the templates or the audit log.

The password can be created on the first visit (``/setup``) or seeded from the
``WALLET_PASSWORD`` environment variable before the first start.  All routes
except the login/setup pages and static files require an authenticated session.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path

from flask import jsonify, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from wallet.config import DATA_DIR, ensure_dirs

AUTH_PATH = DATA_DIR / "auth.json"
SESSION_SECRET_PATH = DATA_DIR / "session_secret.key"
MIN_PASSWORD_LENGTH = 8
SESSION_MAX_AGE_SECONDS = 8 * 60 * 60

PUBLIC_ENDPOINTS = {"login", "login_submit", "setup", "setup_submit", "static"}


def _auth_path() -> Path:
    ensure_dirs()
    return AUTH_PATH


def _session_secret_path() -> Path:
    ensure_dirs()
    return SESSION_SECRET_PATH


def is_configured() -> bool:
    path = _auth_path()
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(data, dict) and bool(data.get("password_hash"))


def set_password(password: str) -> None:
    """Store a salted hash of the single-user password."""
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must have at least {MIN_PASSWORD_LENGTH} characters.")
    payload = {
        "password_hash": generate_password_hash(password, method="pbkdf2:sha256:600000"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path = _auth_path()
    tmp = path.with_name("auth.json.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def verify_password(password: str) -> bool:
    path = _auth_path()
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        stored = data.get("password_hash") or ""
    except Exception:
        return False
    if not stored:
        return False
    try:
        return check_password_hash(stored, password or "")
    except Exception:
        return False


def bootstrap_from_env() -> None:
    """Create the password from WALLET_PASSWORD on first start, if set."""
    password = os.environ.get("WALLET_PASSWORD", "")
    if password and not is_configured() and len(password) >= MIN_PASSWORD_LENGTH:
        set_password(password)


def session_secret() -> str:
    """Return the Flask session signing key (env or persisted random value)."""
    env_key = os.environ.get("WALLET_SECRET_KEY", "")
    if len(env_key) >= 16:
        return env_key
    path = _session_secret_path()
    if path.is_file():
        value = path.read_text(encoding="utf-8").strip()
        if len(value) >= 32:
            return value
    value = secrets.token_hex(32)
    path.write_text(value, encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return value


def safe_next(target: str | None) -> str:
    """Accept only a local absolute path as a post-login redirect target."""
    if not target or not target.startswith("/") or target.startswith("//"):
        return url_for("index")
    if "\\" in target or "\r" in target or "\n" in target:
        return url_for("index")
    return target


def login_session() -> None:
    session.clear()
    session["authenticated"] = True
    session["login_at"] = time.time()
    session.permanent = True


def require_login():
    """before_request guard: protect every non-public route and direct URL."""
    endpoint = request.endpoint
    if endpoint in PUBLIC_ENDPOINTS:
        return None
    if not is_configured():
        if request.path.startswith("/api/"):
            return jsonify({"error": "setup required"}), 401
        return redirect(url_for("setup"))
    if not session.get("authenticated"):
        if request.path.startswith("/api/"):
            return jsonify({"error": "authentication required"}), 401
        next_url = request.full_path if request.method == "GET" else None
        return redirect(url_for("login", next=next_url))
    login_at = session.get("login_at") or 0
    try:
        expired = (time.time() - float(login_at)) > SESSION_MAX_AGE_SECONDS
    except (TypeError, ValueError):
        expired = True
    if expired:
        session.clear()
        if request.path.startswith("/api/"):
            return jsonify({"error": "session expired"}), 401
        return redirect(url_for("login"))
    return None
