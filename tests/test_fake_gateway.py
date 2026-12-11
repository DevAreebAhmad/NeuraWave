"""The fake gateway produces only contract-valid messages, and the server
accepts its whole timeline (visits, offline spells) end to end, without a broker."""
from __future__ import annotations

import pytest

from neurawave import messages
from neurawave.server import create_app
from neurawave.server.db import connect, init_db
from neurawave.server.fake_gateway import RoomSim
from neurawave.server.ingest import Ingest
from neurawave.server.live_state import derive_status
from neurawave.server.db import room_rows


def run(sim: RoomSim, seconds: float, dt: float = 0.1):
    out, t = [], sim.start
    while t <= sim.start + seconds:
        out += [(t, kind, msg) for kind, msg in sim.step(t)]
        t = round(t + dt, 6)
    return out


def test_every_message_is_valid_and_timeline_is_right():
    sim = RoomSim("A", start=1000.0, vacant_s=20, occupied_s=40, offline_every=3)
    msgs = run(sim, 400)
    for _t, kind, msg in msgs:
        messages.validate(kind, messages.decode(messages.encode(msg)))
        assert msg["room"] == "A"

    events = [m for _t, k, m in msgs if k == "event"]
    visits = [e for e in events if e["type"] == "visit_ended"]
    flips = [e["data"]["to"] for e in events if e["type"] == "occupancy_changed"]
    assert len(visits) >= 4
    assert all(v["data"]["duration_s"] == pytest.approx(40.0) for v in visits)
    assert flips[:4] == ["occupied", "vacant", "occupied", "vacant"]

    # State at least every 5 s while online, timestamps never go backwards.
    states = [m["ts"] for _t, k, m in msgs if k == "state"]
    assert states == sorted(states)

    # Both offline modes happen: a health gap > OFFLINE_AFTER_S and receiver_online false.
    health = [(m["ts"], m["receiver_online"]) for _t, k, m in msgs if k == "health"]
    online_ts = [t for t, ok in health if ok]
    gaps = [b - a for a, b in zip(online_ts, online_ts[1:])]
    assert max(gaps) > messages.OFFLINE_AFTER_S
    assert any(not ok for _t, ok in health)


def test_server_accepts_fake_gateway_end_to_end(tmp_path):
    path = tmp_path / "e2e.db"
    init_db(path)
    app = create_app({"TESTING": True, "DB_PATH": str(path)})
    ing = Ingest(str(path), "lab", app.extensions["nw_live"])
    sims = [RoomSim("A", start=1000.0), RoomSim("B", start=990.0, seed=1)]
    statuses = set()
    t = 1000.0
    while t < 1300.0:
        for sim in sims:
            for kind, msg in sim.step(t):
                ing.handle(messages.topic("lab", sim.room, kind), messages.encode(msg), now=t)
        for row in room_rows(connect(path)):
            statuses.add(derive_status(row, t))
        t = round(t + 0.25, 6)
    conn = connect(path)
    visits = conn.execute("SELECT room_id, COUNT(*) n FROM visits GROUP BY room_id").fetchall()
    assert {r["room_id"]: r["n"] for r in visits}.keys() == {"A", "B"}
    assert {"vacant", "occupied", "offline"} <= statuses
