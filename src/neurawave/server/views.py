"""HTML pages. The Washroom Overview (M8 FE-2, SRS mockup W2) is the page the
evaluators watch; it is rendered once here and then kept live by /api/stream."""
from __future__ import annotations

import time

from flask import Blueprint, current_app, render_template

from .auth import login_required

bp = Blueprint("views", __name__)


@bp.get("/")
@login_required
def overview():
    snap = current_app.extensions["nw_live"].snapshot(time.time())
    return render_template("overview.html", snap=snap)
