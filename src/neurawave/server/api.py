"""JSON and Server-Sent Events endpoints. Every one needs sign-in (SEC-1)."""
from __future__ import annotations

import json
import time

from flask import Blueprint, Response, current_app, jsonify, request

from .auth import ROLES, admin_required, create_user, login_required
from .db import get_db
from .history import todays_visits as todays

bp = Blueprint("api", __name__, url_prefix="/api")

# How often a stream re-derives statuses with the server clock, so Offline and
# Prolonged appear even when no message arrives (PER-4: within 1 s).
STREAM_TICK_S = 0.5
# A full snapshot at least this often keeps proxies from closing the stream
# and refreshes the browser's estimate of the server clock.
STREAM_KEEPALIVE_S = 15.0
# Fields that change every tick and must not count as a change by themselves.
_VOLATILE = ("health_received_at",)


@bp.get("/rooms")
@login_required
def rooms():
    return jsonify(current_app.extensions["nw_live"].snapshot(time.time()))


@bp.get("/rooms/<room_id>/visits/today")
@login_required
def todays_visits(room_id: str):
    db = get_db()
    if db.execute("SELECT 1 FROM rooms WHERE id = ?", (room_id,)).fetchone() is None:
        return jsonify(error="unknown room"), 404
    visits = todays(db, room_id, current_app.extensions["nw_tz"], time.time())
    return jsonify(room=room_id, visits=visits)


@bp.get("/stream")
@login_required
def stream():
    live = current_app.extensions["nw_live"]

    def events():
        yield "retry: 2000\n\n"
        version, last_key, last_sent = -1, None, 0.0
        while True:
            version = live.wait(version, STREAM_TICK_S)
            now = time.time()
            snap = live.snapshot(now)
            key = json.dumps([{k: v for k, v in r.items() if k not in _VOLATILE} for r in snap["rooms"]])
            if key != last_key or now - last_sent >= STREAM_KEEPALIVE_S:
                last_key, last_sent = key, now
                yield f"data: {json.dumps(snap, separators=(',', ':'))}\n\n"

    return Response(events(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@bp.get("/users")
@admin_required
def list_users():
    rows = get_db().execute(
        "SELECT id, username, display_name, email, role, active, created_at, last_login_at"
        " FROM users ORDER BY username").fetchall()
    return jsonify(users=[dict(r) for r in rows])


@bp.post("/users")
@admin_required
def add_user():
    body = request.get_json(silent=True) or {}
    try:
        uid = create_user(get_db(), str(body.get("username", "")), str(body.get("password", "")),
                          str(body.get("role", "staff")), str(body.get("display_name", "")),
                          str(body.get("email", "")))
    except ValueError as exc:
        return jsonify(error=str(exc), roles=list(ROLES)), 400
    return jsonify(id=uid), 201
