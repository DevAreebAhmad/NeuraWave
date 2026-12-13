"""Sign-in, sign-out, password change and role checks (M9 FE-1 to FE-4).

- Passwords: werkzeug.security hashes, never stored or logged in clear.
- Session: Flask's signed cookie; signed out after 15 minutes without a request
  (M9 FE-2).
- Roles admin and staff. Admin-only endpoints return 403 to Staff in the API
  too, not just hidden in the page (SEC-2).
- Every page and API endpoint needs sign-in (SEC-1). This is enforced once for
  the whole app in require_sign_in(), and the decorators repeat it per view.
- 5 failed sign-ins lock the account for 5 minutes (SEC-4).
- Every POST carries a CSRF token (form field or X-CSRF-Token header).
"""
from __future__ import annotations

import functools
import hmac
import secrets
import sqlite3
import time

from flask import (Blueprint, abort, flash, g, jsonify, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from .db import get_db

bp = Blueprint("auth", __name__)

IDLE_TIMEOUT_S = 15 * 60
LOCK_AFTER_FAILURES = 5
LOCK_SECONDS = 5 * 60
MIN_PASSWORD_LENGTH = 8
ROLES = ("admin", "staff")

# Endpoints reachable without signing in.
PUBLIC_ENDPOINTS = {"auth.login", "static", "views.favicon"}
# Requests that are not user activity and must not extend the session.
PASSIVE_ENDPOINTS = {"api.stream"}

_dummy_hash: str | None = None


def create_user(conn: sqlite3.Connection, username: str, password: str, role: str,
                display_name: str = "", email: str = "") -> int:
    """Insert a user. Raises ValueError on a bad role, short password or taken name."""
    username = username.strip()
    if not username:
        raise ValueError("username is required")
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    try:
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, display_name, email, role, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (username, generate_password_hash(password), display_name.strip() or username,
             email.strip(), role, time.time()),
        )
    except sqlite3.IntegrityError:
        raise ValueError(f"username {username!r} is already taken") from None
    conn.commit()
    return int(cur.lastrowid)


def _wants_json() -> bool:
    return request.path.startswith("/api/")


def _unauthenticated():
    if _wants_json():
        return jsonify(error="sign-in required"), 401
    target = request.full_path if request.query_string else request.path
    return redirect(url_for("auth.login", next=target))


def login_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if g.get("user") is None:
            return _unauthenticated()
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if g.get("user") is None:
            return _unauthenticated()
        if g.user["role"] != "admin":
            if _wants_json():
                return jsonify(error="admin role required"), 403
            abort(403)
        return view(*args, **kwargs)
    return wrapped


def csrf_token() -> str:
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)
    return session["csrf"]


@bp.before_app_request
def load_user() -> None:
    g.user = None
    uid = session.get("uid")
    if uid is None:
        return
    now = time.time()
    if now - session.get("seen", 0) > IDLE_TIMEOUT_S:
        session.clear()
        g.session_expired = True
        return
    row = get_db().execute(
        "SELECT id, username, display_name, email, role, active FROM users WHERE id = ?", (uid,)
    ).fetchone()
    if row is None or not row["active"]:
        session.clear()
        return
    g.user = row
    if request.endpoint not in PASSIVE_ENDPOINTS:
        session["seen"] = now


@bp.before_app_request
def require_sign_in():
    if g.user is None and request.endpoint not in PUBLIC_ENDPOINTS:
        if g.get("session_expired") and not _wants_json():
            flash("You were signed out after 15 minutes without activity.", "info")
        return _unauthenticated()
    return None


@bp.before_app_request
def check_csrf() -> None:
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    expected = session.get("csrf")
    sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
    if not expected or not sent or not hmac.compare_digest(expected, sent):
        abort(400, description="Missing or wrong CSRF token. Reload the page and try again.")


@bp.app_context_processor
def inject_globals() -> dict:
    return {"csrf_token": csrf_token, "current_user": g.get("user")}


def _safe_next(target: str | None) -> str:
    # Only local paths: never redirect to another site after sign-in.
    if target and target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target
    return url_for("views.overview")


def _check_dummy(password: str) -> None:
    """Spend the same time as a real check, so timing does not reveal usernames."""
    global _dummy_hash
    if _dummy_hash is None:
        _dummy_hash = generate_password_hash(secrets.token_hex(16))
    check_password_hash(_dummy_hash, password)


@bp.route("/login", methods=["GET", "POST"])
def login():
    if g.user is not None:
        return redirect(url_for("views.overview"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        error = _attempt_login(username, password)
        if error is None:
            return redirect(_safe_next(request.args.get("next")))
        flash(error, "error")
    return render_template("login.html"), (401 if request.method == "POST" else 200)


def _attempt_login(username: str, password: str) -> str | None:
    """Return None on success (session set) or the message to show."""
    db = get_db()
    now = time.time()
    wrong = "Wrong username or password."
    row = db.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    if row is None:
        _check_dummy(password)
        return wrong
    if row["locked_until"] and row["locked_until"] > now:
        minutes = max(1, round((row["locked_until"] - now) / 60))
        return f"Too many failed sign-ins. Try again in {minutes} minute{'s' if minutes > 1 else ''}."
    if not check_password_hash(row["password_hash"], password) or not row["active"]:
        failures = row["failed_logins"] + 1
        if failures >= LOCK_AFTER_FAILURES:
            db.execute("UPDATE users SET failed_logins = 0, locked_until = ? WHERE id = ?",
                       (now + LOCK_SECONDS, row["id"]))
        else:
            db.execute("UPDATE users SET failed_logins = ? WHERE id = ?", (failures, row["id"]))
        db.commit()
        return wrong
    db.execute("UPDATE users SET failed_logins = 0, locked_until = NULL, last_login_at = ? WHERE id = ?",
               (now, row["id"]))
    db.commit()
    session.clear()  # new session id contents on sign-in
    session.permanent = True
    session["uid"] = row["id"]
    session["seen"] = now
    session["csrf"] = secrets.token_urlsafe(32)
    return None


@bp.post("/logout")
def logout():
    session.clear()
    flash("Signed out.", "info")
    return redirect(url_for("auth.login"))


@bp.route("/account/password", methods=["GET", "POST"])
@login_required
def change_password():
    if request.method == "POST":
        current = request.form.get("current_password", "")
        new = request.form.get("new_password", "")
        confirm = request.form.get("confirm_password", "")
        db = get_db()
        row = db.execute("SELECT password_hash FROM users WHERE id = ?", (g.user["id"],)).fetchone()
        if not check_password_hash(row["password_hash"], current):
            flash("Current password is wrong.", "error")
        elif len(new) < MIN_PASSWORD_LENGTH:
            flash(f"New password must be at least {MIN_PASSWORD_LENGTH} characters.", "error")
        elif new != confirm:
            flash("The new passwords do not match.", "error")
        else:
            db.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                       (generate_password_hash(new), g.user["id"]))
            db.commit()
            flash("Password changed.", "info")
            return redirect(url_for("views.overview"))
    return render_template("password.html")
