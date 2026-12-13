"""Room detail (C6) and History with filters and CSV (C7)."""
from __future__ import annotations

import csv
import io
import time
from datetime import date, datetime, timedelta, timezone

import pytest

from neurawave import messages
from neurawave.server import create_app
from neurawave.server import history as hist
from neurawave.server import timeutil
from neurawave.server.auth import create_user
from neurawave.server.db import connect, init_db
from neurawave.server.ingest import Ingest

PKT = timezone(timedelta(hours=5))
ADMIN_PW = "admin-pass-123"
STAFF_PW = "staff-pass-123"


@pytest.fixture()
def db_path(tmp_path):
    path = tmp_path / "h.db"
    init_db(path)
    conn = connect(path)
    create_user(conn, "admin", ADMIN_PW, "admin")
    create_user(conn, "nurse", STAFF_PW, "staff")
    conn.close()
    return path


@pytest.fixture()
def app(db_path):
    return create_app({"TESTING": True, "DB_PATH": str(db_path)})


@pytest.fixture()
def ingest(app, db_path):
    return Ingest(str(db_path), "lab", app.extensions["nw_live"])


def _csrf(client):
    with client.session_transaction() as s:
        s.setdefault("csrf", "tok")
        return s["csrf"]


def signed_in(app, who="nurse"):
    c = app.test_client()
    pw = ADMIN_PW if who == "admin" else STAFF_PW
    assert c.post("/login", data={"username": who, "password": pw, "csrf_token": _csrf(c)}).status_code == 302
    return c


def pkt(y, mo, d, h=0, mi=0, s=0) -> float:
    return datetime(y, mo, d, h, mi, s, tzinfo=PKT).timestamp()


def add_visit(ingest, room, start, duration):
    end = start + duration
    ev = messages.event(room, "visit_ended", {"start": start, "end": end, "duration_s": duration}, ts=end)
    assert ingest.handle(messages.topic("lab", room, "event"), messages.encode(ev), now=end)


def add_event(ingest, room, etype, data, ts):
    ev = messages.event(room, etype, data, ts=ts)
    assert ingest.handle(messages.topic("lab", room, "event"), messages.encode(ev), now=ts)


def csv_rows(resp):
    text = resp.get_data(as_text=True)
    assert text.startswith("﻿")
    return list(csv.reader(io.StringIO(text[1:])))


# ---- time helpers ----

def test_time_helpers_use_pakistan_time():
    tz = timeutil.get_tz("Asia/Karachi")
    assert timeutil.day_start(date(2026, 12, 9), tz) == pkt(2026, 12, 9)
    assert timeutil.fmt_time(pkt(2026, 12, 9, 20, 15, 31), tz) == "09 Dec 2026, 20:15:31"
    assert timeutil.iso_time(pkt(2026, 12, 9, 20, 15, 31), tz) == "2026-12-09T20:15:31+05:00"
    assert [timeutil.fmt_duration(s) for s in (0, 75, 3725, None)] == ["0:00", "1:15", "1:02:05", ""]


def test_time_zone_falls_back_without_tz_database(monkeypatch):
    import zoneinfo

    def missing(_name):
        raise zoneinfo.ZoneInfoNotFoundError("no tzdata (Windows)")
    monkeypatch.setattr(zoneinfo, "ZoneInfo", missing)
    tz = timeutil.get_tz("Asia/Karachi")
    assert tz.utcoffset(None) == timedelta(hours=5)
    with pytest.raises(ValueError):
        timeutil.get_tz("Mars/Olympus")


# ---- history page (M12 FE-1, FE-2) ----

def test_history_lists_visits_newest_first_in_local_time(app, ingest):
    add_visit(ingest, "A", pkt(2026, 12, 8, 9, 0), 120)
    add_visit(ingest, "B", pkt(2026, 12, 9, 10, 30), 65)
    html = signed_in(app).get("/history").get_data(as_text=True)
    assert html.index("09 Dec 2026, 10:30:00") < html.index("08 Dec 2026, 09:00:00")
    assert "1:05" in html and "2:00" in html
    assert "Showing 1 to 2 of 2 visits" in html


def test_filters_by_room_and_local_date_range(app, ingest):
    add_visit(ingest, "A", pkt(2026, 12, 8, 23, 59, 30), 20)   # 8 Dec local
    add_visit(ingest, "A", pkt(2026, 12, 9, 0, 0, 10), 20)     # 9 Dec local (8 Dec in UTC)
    add_visit(ingest, "B", pkt(2026, 12, 9, 12, 0), 20)
    c = signed_in(app)
    html = c.get("/history?room=A&from=2026-12-09&to=2026-12-09").get_data(as_text=True)
    assert "of 1 visits" in html and "09 Dec 2026, 00:00:10" in html
    assert "of 2 visits" in c.get("/history?from=2026-12-09").get_data(as_text=True)
    assert "of 1 visits" in c.get("/history?to=2026-12-08").get_data(as_text=True)


def test_event_filters_type_and_min_confidence(app, ingest):
    t = pkt(2026, 12, 9, 11)
    add_event(ingest, "A", "occupancy_changed", {"from": "vacant", "to": "occupied"}, t)
    add_event(ingest, "A", "possible_fall", {"confidence": 0.6, "model_id": "m"}, t + 1)
    add_event(ingest, "B", "fall_detected", {"confidence": 0.93, "model_id": "m"}, t + 2)
    c = signed_in(app)
    assert "of 3 events" in c.get("/history?kind=events").get_data(as_text=True)
    only = c.get("/history?kind=events&type=fall_detected").get_data(as_text=True)
    assert "of 1 events" in only and "Confidence 93%" in only
    conf = c.get("/history?kind=events&min_conf=80").get_data(as_text=True)
    # 0.6 fall hidden; occupancy event has no confidence so it stays
    assert "of 2 events" in conf and "Possible fall" not in conf.split("<tbody>")[1]


def test_bad_filters_show_a_message_not_an_error(app):
    c = signed_in(app)
    r = c.get("/history?kind=nope&room=Z&from=09-12-2026&type=dance&min_conf=150&page=abc")
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    for text in ("Unknown room", "From date must look like", "Unknown event type", "Minimum confidence"):
        assert text in html
    r2 = c.get("/history?from=2026-12-10&to=2026-12-01")
    assert "From date is after To date" in r2.get_data(as_text=True)


def test_pagination_keeps_filters(app, ingest):
    base = pkt(2026, 12, 9, 8)
    for i in range(hist.PAGE_SIZE + 5):
        add_visit(ingest, "A", base + i * 100, 30)
    c = signed_in(app)
    p1 = c.get("/history?room=A").get_data(as_text=True)
    assert f"Showing 1 to {hist.PAGE_SIZE} of {hist.PAGE_SIZE + 5} visits" in p1
    assert "page=2" in p1 and "room=A" in p1.split("page=2")[0].rsplit("href", 1)[1]
    p2 = c.get("/history?room=A&page=2").get_data(as_text=True)
    assert f"Showing {hist.PAGE_SIZE + 1} to {hist.PAGE_SIZE + 5}" in p2


# ---- CSV export (M12 FE-4) ----

def test_csv_export_matches_filters(app, ingest):
    add_visit(ingest, "A", pkt(2026, 12, 9, 10), 90)
    add_visit(ingest, "B", pkt(2026, 12, 9, 11), 30)
    r = signed_in(app).get("/history.csv?room=A")
    assert r.mimetype == "text/csv"
    assert "attachment" in r.headers["Content-Disposition"] and "neurawave-visits-" in r.headers["Content-Disposition"]
    rows = csv_rows(r)
    assert rows[0] == ["room", "room_name", "start_local", "end_local", "duration_s", "duration", "event_id"]
    assert len(rows) == 2 and rows[1][0] == "A"
    assert rows[1][2] == "2026-12-09T10:00:00+05:00" and rows[1][5] == "1:30"


def test_csv_events_and_formula_cells_are_neutralised(app, ingest, db_path):
    conn = connect(db_path)
    conn.execute("UPDATE rooms SET name = '=HYPERLINK(\"x\")' WHERE id = 'A'")
    conn.commit()
    add_event(ingest, "A", "fall_detected", {"confidence": 0.9, "model_id": "m"}, pkt(2026, 12, 9, 9))
    rows = csv_rows(signed_in(app).get("/history.csv?kind=events"))
    assert rows[0][:4] == ["room", "room_name", "time_local", "type"]
    assert rows[1][1].startswith("'=") and rows[1][3] == "fall_detected" and rows[1][5] == "0.9"


def test_history_needs_sign_in(app):
    c = app.test_client()
    assert c.get("/history").status_code == 302
    assert c.get("/history.csv").status_code == 302
    assert c.get("/api/rooms/A/visits/today").status_code == 401


# ---- room detail (M8 FE-3) ----

def test_room_detail_shows_state_link_health_and_todays_visits(app, ingest):
    now = time.time()
    ingest.handle("nw/lab/A/health", messages.encode(messages.health(
        "A", gateway_id="gw-1", receiver_online=True, packet_rate=99.5, loss_ratio=0.004, rssi=-55,
        channel=6, crc_errors=0, last_frame_ts=now, ts=now)), now=now)
    ingest.handle("nw/lab/A/state", messages.encode(messages.state(
        "A", occupancy="occupied", activity="walk_stand", confidence=0.88, since=now - 20,
        model_id="rf-occupancy-20261218-01", gateway_id="gw-1", ts=now)), now=now)
    add_visit(ingest, "A", now - 600, 60)                    # today
    add_visit(ingest, "A", now - 3 * 86400, 60)              # days ago: not listed
    html = signed_in(app).get("/rooms/A").get_data(as_text=True)
    for text in ("Occupied", "88%", "rf-occupancy-20261218-01", "gw-1", "99.5 /s", "0.4%", "-55 dBm"):
        assert text in html, text
    assert 'data-visits-count>1<' in html
    assert "No live signal link set" in html
    assert "Room settings" not in html  # Staff sees no admin form
    visits = signed_in(app).get("/api/rooms/A/visits/today").get_json()["visits"]
    assert len(visits) == 1 and visits[0]["duration"] == "1:00"


def test_room_detail_unknown_room_is_404(app):
    c = signed_in(app)
    assert c.get("/rooms/Z").status_code == 404
    assert c.get("/api/rooms/Z/visits/today").status_code == 404


def test_admin_sets_live_link_and_prolonged_limit(app):
    staff = signed_in(app)
    r = staff.post("/rooms/A/settings", data={"live_url": "http://10.0.0.5:8050", "prolonged_minutes": "5",
                                              "csrf_token": _csrf(staff)})
    assert r.status_code == 403
    admin = signed_in(app, "admin")
    ok = admin.post("/rooms/A/settings", data={"live_url": "http://10.0.0.5:8050", "prolonged_minutes": "5",
                                               "csrf_token": _csrf(admin)}, follow_redirects=True)
    html = ok.get_data(as_text=True)
    assert 'href="http://10.0.0.5:8050"' in html and "Room settings saved" in html
    snap = app.extensions["nw_live"].snapshot(time.time())
    assert snap["rooms"][0]["prolonged_minutes"] == 5   # live state picks it up at once


@pytest.mark.parametrize("url,minutes", [("javascript:alert(1)", "20"), ("http://ok:8050", "0"),
                                         ("http://ok:8050", "lots")])
def test_room_settings_rejects_bad_values(app, url, minutes):
    admin = signed_in(app, "admin")
    r = admin.post("/rooms/A/settings", data={"live_url": url, "prolonged_minutes": minutes,
                                              "csrf_token": _csrf(admin)}, follow_redirects=True)
    assert "Room settings saved" not in r.get_data(as_text=True)
    row = connect(app.config["DB_PATH"]).execute("SELECT live_url, prolonged_minutes FROM rooms WHERE id='A'").fetchone()
    assert (row["live_url"], row["prolonged_minutes"]) == ("", 20)


def test_overview_links_each_room_to_its_detail_page(app):
    html = signed_in(app).get("/").get_data(as_text=True)
    assert 'href="/rooms/A"' in html and 'href="/rooms/B"' in html and 'href="/history"' in html


def test_room_detail_does_not_call_a_silent_receiver_connected(app, ingest):
    old = time.time() - 60  # last health a minute ago: room is Offline
    ingest.handle("nw/lab/B/health", messages.encode(messages.health(
        "B", gateway_id="gw-1", receiver_online=True, packet_rate=100.0, loss_ratio=0.0, rssi=-50,
        channel=6, crc_errors=0, last_frame_ts=old, ts=old)), now=old)
    html = signed_in(app).get("/rooms/B").get_data(as_text=True)
    assert 'data-status="offline"' in html
    assert "Unknown, no recent report" in html and ">Connected<" not in html
