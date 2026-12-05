"""MedNexus web application factory."""
from __future__ import annotations

import os

from flask import Flask

from .db import init_db
from .routes import register_routes


def create_app(db_path: str | None = None) -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("MEDNEXUS_SECRET_KEY", "mednexus-dev-key")
    if db_path is None:
        db_path = os.path.join(os.path.dirname(__file__), "..", "instance", "mednexus.db")
    app.config["DB_PATH"] = os.path.normpath(db_path)
    init_db(app.config["DB_PATH"])
    register_routes(app)
    return app
