"""Server tests: database, sign-in and roles, ingest, live status, pages.

No broker and no network: ingest is driven through Ingest.handle(), the web
side through Flask's test client on a temporary database.
"""
from __future__ import annotations

import json
import sqlite3

import pytest

from neurawave import messages
from neurawave.server import create_app
from neurawave.server import auth as auth_mod
from neurawave.server.auth import create_user
from neurawave.server.cli import main as cli_main
from neurawave.server.db import connect, init_db, room_rows
from neurawave.server.ingest import Ingest
from neurawave.server.live_state import LiveState, derive_status

ADMIN_PW = "admin-pass-123"
STAFF_PW = "staff-pass-123"


@pytest.fixture()
def db_path(tmp_path):
    path = tmp_path / "server" / "test.db"
    init_db(path)
    conn = connect(path)
    create_user(conn, "admin", ADMIN_PW, "admin", "Admin User")
    create_user(conn, "nurse", STAFF_PW, "staff", "Nurse One")
    conn.close()
    return path


@pytest.fixture()
def app(db_path):
    return create_app({"TESTING": True, "DB_PATH": str(db_path)})


@pytest.fixture()
def client(app):
    return app.test_client()


def _csrf(client) -> str:
    with client.session_transaction() as s:
        s.setdefault("csrf", "test-token")
        return s["csrf"]


def login(client, username, password):
    return client.post("/login", data={"username": username, "password": password,
                                       "csrf_token": _csrf(client)})


def _ingest(app, db_path) -> Ingest:
    return Ingest(str(db_path), "lab", app.extensions["nw_live"])


def _send(ingest, kind, msg, now, room="A"):
    return ingest.handle(messages.topic("lab", room, kind), messages.encode(msg), now=now)


def _state(occupancy="occupied", ts=1000.0, since=990.0, room="A"):
    return messages.state(room, occupancy=occupancy,
                          activity="walk_stand" if occupancy == "occupied" else "empty",
                          confidence=0.9, since=since, model_id="rf-test", gateway_id="gw-test", ts=ts)


def _health(ts=1000.0, online=True, room="A"):
    return messages.health(room, gateway_id="gw-test", receiver_online=online,
                           packet_rate=100.0 if online else 0.0, loss_ratio=0.0, rssi=-54,
                           channel=6, crc_errors=0, last_frame_ts=ts, ts=ts)


# ---- database and CLI ----

def test_init_db_seeds_rooms_with_wal_and_foreign_keys(tmp_path):
    path = tmp_path / "new" / "x.db"
    init_db(path)
    init_db(path)  # idempotent
    conn = connect(path)
    assert [r["id"] for r in conn.execute("SELECT id FROM rooms ORDER BY id")] == ["A", "B"]
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO visits (room_id, start_ts, end_ts, duration_s, event_id)"
                     " VALUES ('Z', 1, 2, 1, 'e')")


def test_cli_init_db_and_create_admin(tmp_path, monkeypatch):
    path = tmp_path / "cli.db"
    monkeypatch.setenv("NW_DB_PATH", str(path))
    assert cli_main(["init-db"]) == 0
    monkeypatch.setattr("getpass.getpass", lambda _prompt="": "long-enough-pw")
    assert cli_main(["create-admin", "--username", "boss"]) == 0
    assert cli_main(["create-admin", "--username", "boss"]) == 1  # taken
    row = connect(path).execute("SELECT role FROM users WHERE username = 'boss'").fetchone()
    assert row["role"] == "admin"


def test_create_app_refuses_without_secret_or_database(tmp_path, db_path, monkeypatch):
    monkeypatch.delenv("NW_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NW_SECRET_KEY"):
        create_app({"DB_PATH": str(db_path), "START_INGEST": False})
    with pytest.raises(RuntimeError, match="init-db"):
        create_app({"TESTING": True, "DB_PATH": str(tmp_path / "missing.db")})


def test_create_user_rules(db_path):
    conn = connect(db_path)
    with pytest.raises(ValueError):
        create_user(conn, "x", "short", "staff")
    with pytest.raises(ValueError):
        create_user(conn, "x", "long-enough", "root")
    with pytest.raises(ValueError):
        create_user(conn, "ADMIN", "long-enough", "staff")  # usernames are case-insensitive


# ---- sign-in and roles (M9, SEC-1, SEC-2, SEC-4) ----

def test_sign_in_success_and_failure(client):
    bad = login(client, "nurse", "wrong-password")
    assert bad.status_code == 401
    assert b"Wrong username or password" in bad.data
    unknown = login(client, "nobody", "whatever-pw")
    assert b"Wrong username or password" in unknown.data
    ok = login(client, "nurse", STAFF_PW)
    assert ok.status_code == 302 and ok.headers["Location"].endswith("/")
    page = client.get("/")
    assert page.status_code == 200 and b"Washroom Overview" in page.data


def test_anonymous_redirected_on_pages_and_401_on_api(client):
    page = client.get("/")
    assert page.status_code == 302 and "/login" in page.headers["Location"]
    for url in ("/api/rooms", "/api/stream", "/api/users", "/api/nothing-here"):
        assert client.get(url).status_code == 401, url
    assert client.get("/static/app.css").status_code == 200


def test_staff_gets_403_on_admin_endpoint(client):
    login(client, "nurse", STAFF_PW)
    assert client.get("/api/users").status_code == 403
    r = client.post("/api/users", json={"username": "x", "password": "long-enough"},
                    headers={"X-CSRF-Token": _csrf(client)})
    assert r.status_code == 403


def test_admin_can_list_and_create_users(client):
    login(client, "admin", ADMIN_PW)
    names = [u["username"] for u in client.get("/api/users").get_json()["users"]]
    assert names == ["admin", "nurse"]
    assert all("password_hash" not in u for u in client.get("/api/users").get_json()["users"])
    r = client.post("/api/users", json={"username": "nurse2", "password": "long-enough", "role": "staff"},
                    headers={"X-CSRF-Token": _csrf(client)})
    assert r.status_code == 201
    assert login(client.application.test_client(), "nurse2", "long-enough").status_code == 302


def test_post_without_csrf_token_is_rejected(client):
    r = client.post("/login", data={"username": "nurse", "password": STAFF_PW})
    assert r.status_code == 400


def test_account_locks_after_five_failures(client, monkeypatch):
    for _ in range(5):
        login(client, "nurse", "wrong-password")
    locked = login(client, "nurse", STAFF_PW)
    assert locked.status_code == 401 and b"Try again in 5 minutes" in locked.data
    real = auth_mod.time.time
    monkeypatch.setattr(auth_mod.time, "time", lambda: real() + auth_mod.LOCK_SECONDS + 1)
    assert login(client, "nurse", STAFF_PW).status_code == 302


def test_session_ends_after_15_minutes_idle(client):
    login(client, "nurse", STAFF_PW)
    assert client.get("/api/rooms").status_code == 200
    with client.session_transaction() as s:
        s["seen"] -= auth_mod.IDLE_TIMEOUT_S + 1
    assert client.get("/api/rooms").status_code == 401


def test_sign_out_and_safe_next_redirect(client):
    r = client.post("/login?next=//evil.example/x", data={
        "username": "nurse", "password": STAFF_PW, "csrf_token": _csrf(client)})
    assert r.headers["Location"] == "/"
    client.post("/logout", data={"csrf_token": _csrf(client)})
    assert client.get("/api/rooms").status_code == 401


def test_password_change(client):
    login(client, "nurse", STAFF_PW)
    r = client.post("/account/password", data={
        "current_password": STAFF_PW, "new_password": "brand-new-pw", "confirm_password": "brand-new-pw",
        "csrf_token": _csrf(client)})
    assert r.status_code == 302
    client.post("/logout", data={"csrf_token": _csrf(client)})
    assert login(client, "nurse", STAFF_PW).status_code == 401
    assert login(client, "nurse", "brand-new-pw").status_code == 302


# ---- display status (interfaces 5.4, REL-8) ----

def _row(**kw):
    base = {"id": "A", "name": "Room A", "prolonged_minutes": 20, "state_ts": None,
            "health_received_at": None, "receiver_online": None, "occupancy": None, "since": None}
    base.update(kw)
    return base


@pytest.mark.parametrize("row,now,expected", [
    (_row(), 100.0, "not_ready"),
    (_row(health_received_at=95.0, receiver_online=1), 100.0, "not_ready"),
    (_row(state_ts=90.0, occupancy="vacant", since=50.0, health_received_at=95.0, receiver_online=1), 100.0, "vacant"),
    # Offline is never shown as Vacant:
    (_row(state_ts=90.0, occupancy="vacant", since=50.0, health_received_at=85.0, receiver_online=1), 100.0, "offline"),
    (_row(state_ts=90.0, occupancy="vacant", since=50.0, health_received_at=99.0, receiver_online=0), 100.0, "offline"),
    (_row(state_ts=90.0, occupancy="vacant", since=50.0), 100.0, "offline"),
    (_row(state_ts=90.0, occupancy="occupied", since=50.0, health_received_at=99.0, receiver_online=1), 100.0, "occupied"),
    (_row(state_ts=90.0, occupancy="occupied", since=0.0, health_received_at=1250.0, receiver_online=1), 1250.0, "prolonged"),
])
def test_derive_status(row, now, expected):
    assert derive_status(row, now) == expected


def test_offline_boundary_uses_offline_after_s():
    row = _row(state_ts=1.0, occupancy="vacant", since=0.0, health_received_at=100.0, receiver_online=1)
    assert derive_status(row, 100.0 + messages.OFFLINE_AFTER_S) == "vacant"
    assert derive_status(row, 100.0 + messages.OFFLINE_AFTER_S + 0.01) == "offline"


# ---- MQTT ingest (C3) ----

def test_ingest_state_health_and_older_state_ignored(app, db_path):
    ing = _ingest(app, db_path)
    assert _send(ing, "health", _health(ts=1000.0), now=1000.0)
    assert _send(ing, "state", _state("occupied", ts=1000.0, since=995.0), now=1000.0)
    assert not _send(ing, "state", _state("vacant", ts=999.0), now=1000.5)   # older
    assert not _send(ing, "state", _state("occupied", ts=1000.0), now=1001.0)  # repeated
    row = room_rows(connect(db_path), "A")[0]
    assert row["occupancy"] == "occupied" and row["since"] == 995.0 and row["receiver_online"] == 1
    snap = app.extensions["nw_live"].snapshot(1001.0)
    assert snap["rooms"][0]["status"] == "occupied"
    assert snap["rooms"][1]["status"] == "not_ready"


def test_ingest_events_dedupe_and_record_visits(app, db_path):
    ing = _ingest(app, db_path)
    ev = messages.event("A", "visit_ended", {"start": 100.0, "end": 160.0, "duration_s": 60.0}, ts=160.0)
    assert _send(ing, "event", ev, now=160.0)
    assert not _send(ing, "event", ev, now=161.0)  # QoS 1 redelivery
    flip = messages.event("A", "occupancy_changed", {"from": "occupied", "to": "vacant"}, ts=160.0)
    assert _send(ing, "event", flip, now=160.0)
    conn = connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
    visit = conn.execute("SELECT * FROM visits").fetchall()
    assert len(visit) == 1 and visit[0]["duration_s"] == 60.0


@pytest.mark.parametrize("topic,payload", [
    ("nw/lab/A/state", b"\xff\xfe not utf-8"),
    ("nw/lab/A/state", b"{not json"),
    ("nw/lab/A/state", b"[1, 2, 3]"),
    ("nw/lab/A/state", json.dumps({"v": 1, "room": "A"}).encode()),
    ("nw/lab/A/state", json.dumps({**_state(), "confidence": float("nan")}).encode()),
    ("nw/lab/A/health", messages.encode(_state())),                 # wrong kind for topic
    ("nw/lab/B/state", messages.encode(_state(room="A"))),          # room mismatch
    ("nw/lab/Z/state", messages.encode(_state(room="Z"))),          # unconfigured room
    ("nw/other/A/state", messages.encode(_state())),                # other site
    ("nw/lab/A/video", b"{}"),
    ("random/topic", b"{}"),
])
def test_ingest_drops_bad_input_without_crashing(app, db_path, topic, payload):
    ing = _ingest(app, db_path)
    assert ing.handle(topic, payload, now=1000.0) is False
    row = room_rows(connect(db_path), "A")[0]
    assert row["state_ts"] is None


# ---- API and pages ----

def test_rooms_api_and_stream_send_snapshot(app, client, db_path):
    ing = _ingest(app, db_path)
    import time
    now = time.time()
    _send(ing, "health", _health(ts=now), now=now)
    _send(ing, "state", _state("occupied", ts=now, since=now - 30), now=now)
    login(client, "nurse", STAFF_PW)
    rooms = client.get("/api/rooms").get_json()["rooms"]
    assert [(r["id"], r["status"]) for r in rooms] == [("A", "occupied"), ("B", "not_ready")]

    resp = client.get("/api/stream")
    assert resp.mimetype == "text/event-stream"
    it = iter(resp.response)
    first = next(it)
    assert (first.decode() if isinstance(first, bytes) else first).startswith("retry:")
    chunk = next(it)
    chunk = chunk.decode() if isinstance(chunk, bytes) else chunk
    data = json.loads(chunk.removeprefix("data: ").strip())
    assert data["rooms"][0]["status"] == "occupied"
    assert "amplitude" not in chunk and "csi" not in chunk.lower()  # PRI-3
    resp.close()


def test_stream_pushes_change_quickly(app, db_path):
    """A state change reaches a waiting stream well within 1 s (PER-4)."""
    import threading
    import time
    live = app.extensions["nw_live"]
    ing = _ingest(app, db_path)
    v0 = live.version
    t0 = time.monotonic()
    threading.Timer(0.05, lambda: _send(ing, "health", _health(ts=time.time()), now=time.time())).start()
    v1 = live.wait(v0, timeout=2.0)
    assert v1 != v0 and time.monotonic() - t0 < 1.0


def test_overview_renders_every_state_with_icon_and_label(app, client):
    live = app.extensions["nw_live"]
    live.replace_all([
        {"id": "A", "name": "Room A, home bathroom", "prolonged_minutes": 20, "state_ts": 1.0,
         "occupancy": "vacant", "since": 1.0, "health_received_at": 0.0, "receiver_online": 1},
        {"id": "B", "name": "Room B, hospital washroom", "prolonged_minutes": 20},
    ])
    login(client, "nurse", STAFF_PW)
    html = client.get("/").get_data(as_text=True)
    assert 'data-room="A" data-status="offline"' in html       # stale health: Offline, not Vacant
    assert 'data-room="B" data-status="not_ready"' in html
    assert "#i-offline" in html and ">Offline<" in html and ">Not ready<" in html
    assert "https://" not in html  # nothing loaded from the internet (REL-7)


def test_live_state_wait_times_out():
    live = LiveState([])
    assert live.wait(live.version, timeout=0.01) == live.version


def test_cli_create_user_staff_by_default(tmp_path, monkeypatch):
    path = tmp_path / "cli2.db"
    monkeypatch.setenv("NW_DB_PATH", str(path))
    monkeypatch.setattr("getpass.getpass", lambda _prompt="": "long-enough-pw")
    assert cli_main(["create-user", "--username", "nurse1"]) == 0
    assert cli_main(["create-user", "--username", "boss2", "--role", "admin"]) == 0
    conn = connect(path)
    roles = dict(conn.execute("SELECT username, role FROM users").fetchall())
    assert roles == {"nurse1": "staff", "boss2": "admin"}


def test_favicon_is_public_and_linked(client):
    r = client.get("/favicon.ico")
    assert r.status_code == 301 and r.headers["Location"].endswith("/static/favicon.svg")
    assert client.get("/static/favicon.svg").status_code == 200
    assert 'rel="icon"' in client.get("/login").get_data(as_text=True)
