"""HTML pages.

- Washroom Overview (M8 FE-2, SRS mockup W2): the page the evaluators watch.
- Room detail (M8 FE-3): one room's state, link health and today's visits.
- History (M12 FE-1, FE-2, FE-4): visits and events with filters and CSV.

Live pages are rendered once here and then kept current by /api/stream.
"""
from __future__ import annotations

import time

from flask import (Blueprint, Response, abort, current_app, flash, redirect, render_template,
                   request, url_for)

from . import history as hist
from .auth import admin_required, login_required
from .db import get_db, room_rows

bp = Blueprint("views", __name__)

MAX_PROLONGED_MINUTES = 240


@bp.get("/")
@login_required
def overview():
    snap = current_app.extensions["nw_live"].snapshot(time.time())
    return render_template("overview.html", snap=snap)


def _room_or_404(room_id: str) -> dict:
    rows = room_rows(get_db(), room_id)
    if not rows:
        abort(404)
    return rows[0]


@bp.get("/favicon.ico")
def favicon():
    # Browsers ask for /favicon.ico before reading the page's <link>; public on purpose.
    return redirect(url_for("static", filename="favicon.svg"), code=301)


@bp.get("/rooms/<room_id>")
@login_required
def room_detail(room_id: str):
    room = _room_or_404(room_id)
    now = time.time()
    snap = current_app.extensions["nw_live"].snapshot(now)
    view = next((r for r in snap["rooms"] if r["id"] == room_id), None)
    if view is None:  # room added after the server started
        abort(404)
    tz = current_app.extensions["nw_tz"]
    visits = hist.todays_visits(get_db(), room_id, tz, now)
    return render_template("room.html", room=room, view=view, snap={**snap, "rooms": [view]},
                           visits=visits, max_prolonged=MAX_PROLONGED_MINUTES,
                           tz_name=current_app.config["TIMEZONE"])


@bp.post("/rooms/<room_id>/settings")
@admin_required
def room_settings(room_id: str):
    """Admin: the gateway's nw-live link (C6) and the Prolonged limit (FR-W2.3)."""
    _room_or_404(room_id)
    live_url = request.form.get("live_url", "").strip()
    if live_url and not (live_url.startswith("http://") or live_url.startswith("https://")):
        flash("The live signal link must start with http:// or https://.", "error")
        return redirect(url_for("views.room_detail", room_id=room_id))
    try:
        minutes = int(request.form.get("prolonged_minutes", ""))
        if not 1 <= minutes <= MAX_PROLONGED_MINUTES:
            raise ValueError
    except ValueError:
        flash(f"Prolonged limit must be a whole number of minutes from 1 to {MAX_PROLONGED_MINUTES}.", "error")
        return redirect(url_for("views.room_detail", room_id=room_id))
    db = get_db()
    db.execute("UPDATE rooms SET live_url = ?, prolonged_minutes = ? WHERE id = ?",
               (live_url, minutes, room_id))
    db.commit()
    current_app.extensions["nw_live"].update_room(room_rows(db, room_id)[0])
    flash("Room settings saved.", "info")
    return redirect(url_for("views.room_detail", room_id=room_id))


def _filters() -> hist.Filters:
    rooms = [r["id"] for r in get_db().execute("SELECT id FROM rooms ORDER BY id")]
    return hist.parse_filters(request.args, rooms)


@bp.get("/history")
@login_required
def history():
    f = _filters()
    for msg in f.errors:
        flash(msg, "error")
    tz = current_app.extensions["nw_tz"]
    rows, total = hist.fetch(get_db(), f, tz)
    pages = max(1, -(-total // hist.PAGE_SIZE))
    rooms = get_db().execute("SELECT id, name FROM rooms ORDER BY id").fetchall()
    return render_template("history.html", f=f, rows=rows, total=total, pages=pages,
                           page_size=hist.PAGE_SIZE, rooms=rooms, event_types=hist.ALL_EVENT_TYPES,
                           event_labels=hist.EVENT_LABELS, tz_name=current_app.config["TIMEZONE"])


@bp.get("/history.csv")
@login_required
def history_csv():
    f = _filters()
    tz = current_app.extensions["nw_tz"]
    body = hist.to_csv(get_db(), f, tz)
    stamp = time.strftime("%Y%m%d-%H%M")
    # BOM so Excel opens the UTF-8 file with the right encoding.
    return Response("﻿" + body, mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="neurawave-{f.kind}-{stamp}.csv"'})
