"""Device offline/online transitions are logged into History (M12 FE-1, M18 FE-2)."""
from __future__ import annotations

import json

import pytest

from neurawave import messages
from neurawave.server import create_app
from neurawave.server.auth import create_user
from neurawave.server.db import connect, init_db
from neurawave.server.device_monitor import DeviceMonitor
from neurawave.server.ingest import Ingest


@pytest.fixture()
def setup(tmp_path):
    path = tmp_path / "m.db"
    init_db(path)
    app = create_app({"TESTING": True, "DB_PATH": str(path)})
    live = app.extensions["nw_live"]
    return app, path, Ingest(str(path), "lab", live), DeviceMonitor(str(path), live)


def health(ing, t, online=True, room="A"):
    msg = messages.health(room, gateway_id="gw", receiver_online=online, packet_rate=100.0 if online else 0.0,
                          loss_ratio=0.0, rssi=-50, channel=6, crc_errors=0, last_frame_ts=t, ts=t)
    assert ing.handle(messages.topic("lab", room, "health"), messages.encode(msg), now=t)


def events(path):
    return [(r["room_id"], r["type"], r["ts"], json.loads(r["data_json"]))
            for r in connect(path).execute("SELECT * FROM events ORDER BY ts, id")]


def test_gateway_silence_and_return_are_logged_once(setup):
    _app, path, ing, mon = setup
    assert mon.check(100.0) == []                     # never connected: nothing
    health(ing, 100.0)
    assert mon.check(101.0) == []                     # first contact: not an event
    assert mon.check(110.0) == []                     # 10 s exactly: still online
    assert mon.check(111.0) == [("A", "device_offline")]
    assert mon.check(115.0) == []                     # logged once, not every tick
    health(ing, 130.0)
    assert mon.check(130.5) == [("A", "device_online")]
    ev = events(path)
    assert ev[0][1:] == ("device_offline", 110.0, {"reason": "no_health"})
    assert ev[1][1:] == ("device_online", 130.0, {"offline_s": 20.0})


def test_unplugged_receiver_is_logged_with_reason(setup):
    _app, path, ing, mon = setup
    health(ing, 100.0)
    mon.check(100.5)
    health(ing, 102.0, online=False)
    assert mon.check(102.5) == [("A", "device_offline")]
    assert events(path)[0][2:] == (102.0, {"reason": "receiver_unplugged"})


def test_restart_does_not_repeat_the_last_transition(setup):
    app, path, ing, mon = setup
    health(ing, 100.0)
    mon.check(100.5)
    mon.check(120.0)
    again = DeviceMonitor(str(path), app.extensions["nw_live"])  # server restarted, still offline
    assert again.check(200.0) == []
    health(ing, 210.0)
    assert again.check(210.5) == [("A", "device_online")]
    assert events(path)[-1][3] == {"offline_s": 100.0}


def test_device_events_show_in_history_and_csv(setup):
    app, path, ing, mon = setup
    conn = connect(path)
    create_user(conn, "nurse", "staff-pass-1", "staff")
    health(ing, 100.0, room="B")
    mon.check(100.5)
    mon.check(200.0)
    c = app.test_client()
    with c.session_transaction() as s:
        s["csrf"] = "t"
    c.post("/login", data={"username": "nurse", "password": "staff-pass-1", "csrf_token": "t"})
    html = c.get("/history?kind=events&type=device_offline").get_data(as_text=True)
    assert "Device offline" in html and "No signal from gateway" in html and "of 1 events" in html
    assert "device_offline" in c.get("/history.csv?kind=events").get_data(as_text=True)


def test_retained_state_before_first_health_is_not_an_outage(setup):
    _app, path, ing, mon = setup
    st = messages.state("A", occupancy="vacant", activity="empty", confidence=0.9, since=50.0,
                        model_id="m", gateway_id="gw", ts=90.0)
    ing.handle(messages.topic("lab", "A", "state"), messages.encode(st), now=100.0)
    assert mon.check(100.1) == []
    health(ing, 100.5)
    assert mon.check(101.0) == []
    assert events(path) == []
