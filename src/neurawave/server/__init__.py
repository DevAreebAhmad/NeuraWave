"""NeuraWave server: dashboard, sign-in and MQTT ingest (M8, M9, M12).

    create_app(config=None) -> Flask

Configuration comes from the environment, then the optional config dict:

    NW_SECRET_KEY  session signing key (required, except with TESTING=True)
    NW_DB_PATH     SQLite file, default data/server/neurawave.db
    NW_MQTT_HOST   default localhost
    NW_MQTT_PORT   default 1883
    NW_SITE        default lab
    NW_TIMEZONE    display time zone, default Asia/Karachi

The database must exist first: `nw-server init-db`.
"""
from __future__ import annotations

import logging
import os
from datetime import timedelta
from pathlib import Path

from flask import Flask

from .db import DEFAULT_DB_PATH, close_db, connect, room_rows
from .live_state import LiveState
from .timeutil import DEFAULT_TIMEZONE, fmt_duration, fmt_time, get_tz

log = logging.getLogger(__name__)


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__)
    settings = {
        "SECRET_KEY": os.environ.get("NW_SECRET_KEY"),
        "DB_PATH": os.environ.get("NW_DB_PATH", DEFAULT_DB_PATH),
        "MQTT_HOST": os.environ.get("NW_MQTT_HOST", "localhost"),
        "MQTT_PORT": int(os.environ.get("NW_MQTT_PORT", "1883")),
        "SITE": os.environ.get("NW_SITE", "lab"),
        "TIMEZONE": os.environ.get("NW_TIMEZONE", DEFAULT_TIMEZONE),
        "START_INGEST": True,
        "SESSION_COOKIE_HTTPONLY": True,
        "SESSION_COOKIE_SAMESITE": "Lax",
        "PERMANENT_SESSION_LIFETIME": timedelta(minutes=15),
    }
    if config and config.get("TESTING"):
        settings.update(SECRET_KEY=settings["SECRET_KEY"] or "test-only-secret", START_INGEST=False)
    settings.update(config or {})
    app.config.update(settings)

    if not app.config["SECRET_KEY"]:
        raise RuntimeError("NW_SECRET_KEY is not set. Example: export NW_SECRET_KEY=$(openssl rand -hex 32)")
    db_path = Path(app.config["DB_PATH"])
    if not db_path.exists():
        raise RuntimeError(f"database {db_path} not found; run `nw-server init-db` first")

    conn = connect(db_path)
    try:
        live = LiveState(room_rows(conn))
    finally:
        conn.close()
    app.extensions["nw_live"] = live
    tz = get_tz(app.config["TIMEZONE"])
    app.extensions["nw_tz"] = tz
    app.jinja_env.filters["localtime"] = lambda ts, with_date=True: fmt_time(ts, tz, with_date)
    app.jinja_env.filters["duration"] = fmt_duration

    from . import api, auth, views
    app.register_blueprint(auth.bp)
    app.register_blueprint(views.bp)
    app.register_blueprint(api.bp)
    app.teardown_appcontext(close_db)

    if app.config["START_INGEST"]:
        from .ingest import Ingest
        ingest = Ingest(str(db_path), app.config["SITE"], live)
        ingest.start(app.config["MQTT_HOST"], app.config["MQTT_PORT"])
        app.extensions["nw_ingest"] = ingest
        from .device_monitor import DeviceMonitor
        monitor = DeviceMonitor(str(db_path), live)
        monitor.start()
        app.extensions["nw_monitor"] = monitor
    return app
