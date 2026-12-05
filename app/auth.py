"""Session authentication and role checks."""
from __future__ import annotations

from functools import wraps

from flask import flash, redirect, session, url_for
from werkzeug.security import check_password_hash

from .db import connect


def authenticate(db_path: str, username: str, password: str):
    # Usernames are case-insensitive: normalise before lookup and compare
    # case-insensitively so stored names match in any case. Passwords are
    # compared exactly as entered and remain case-sensitive.
    normalised = (username or "").strip().lower()
    conn = connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? COLLATE NOCASE",
            (normalised,)).fetchone()
    finally:
        conn.close()
    if row is not None and row["role"] == "assistant":
        # The automated assistant account can never sign in.
        return None
    if row and check_password_hash(row["password_hash"], password):
        return row
    return None


def current_user() -> dict | None:
    if "user_id" not in session:
        return None
    return {
        "id": session["user_id"],
        "username": session.get("username"),
        "role": session.get("role"),
        "display_name": session.get("display_name"),
    }


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if current_user() is None:
            flash("Please sign in to continue.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def role_required(*roles):
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            user = current_user()
            if user is None:
                return redirect(url_for("login"))
            if user["role"] not in roles:
                flash("Your role does not have access to that page.", "danger")
                return redirect(url_for("dashboard"))
            return view(*args, **kwargs)

        return wrapped

    return decorator
