"""Logs device offline / online transitions into History (M12 FE-1, M18 FE-2).

The gateway cannot report its own silence, so the server watches the Offline
rule (interfaces.md 5.4) on its own clock and writes an event when a room's
link goes down or comes back. These events are made by the server, not
received over MQTT, so they are not part of messages.EVENT_TYPES.

A room that has never sent health is not logged (a retained state can arrive
before the first health; that is not an outage). After a restart the monitor
continues from the last logged transition, so it does not repeat it.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid

from .. import messages
from .db import connect
from .live_state import LiveState

log = logging.getLogger(__name__)

SERVER_EVENT_TYPES = ("device_offline", "device_online")
CHECK_EVERY_S = 1.0


class DeviceMonitor:
    def __init__(self, db_path: str, live: LiveState) -> None:
        self.live = live
        self._conn = connect(db_path)
        self._lock = threading.Lock()
        self._link: dict[str, str] = {}          # room -> "online" | "offline"
        self._offline_since: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        rows = self._conn.execute(
            "SELECT room_id, type, ts FROM events e WHERE type IN (?, ?) AND ts = ("
            " SELECT MAX(ts) FROM events WHERE room_id = e.room_id AND type IN (?, ?))",
            (*SERVER_EVENT_TYPES, *SERVER_EVENT_TYPES)).fetchall()
        for r in rows:
            self._link[r["room_id"]] = "offline" if r["type"] == "device_offline" else "online"
            if r["type"] == "device_offline":
                self._offline_since[r["room_id"]] = r["ts"]

    def check(self, now: float | None = None) -> list[tuple[str, str]]:
        """Compare every room with its last known link state; log changes. Returns (room, type) logged."""
        now = time.time() if now is None else now
        logged: list[tuple[str, str]] = []
        for room in self.live.snapshot(now)["rooms"]:
            health_at = room["health_received_at"]
            if health_at is None:
                # No health ever: never connected, or only a retained state has
                # arrived so far (it reaches the server before the first health).
                continue
            current = "offline" if room["status"] == "offline" else "online"
            previous = self._link.get(room["id"])
            if previous == current or (previous is None and current == "online"):
                self._link[room["id"]] = current
                continue
            if current == "offline":
                unplugged = room["receiver_online"] is False
                if unplugged:
                    ts, data = health_at, {"reason": "receiver_unplugged"}
                else:
                    ts = health_at + messages.OFFLINE_AFTER_S
                    data = {"reason": "no_health"}
                ts = min(ts, now)
                self._offline_since[room["id"]] = ts
            else:
                ts = min(health_at, now)
                start = self._offline_since.pop(room["id"], None)
                data = {"offline_s": round(ts - start, 1)} if start is not None else {}
            etype = f"device_{current}"
            self._write(room["id"], etype, ts, data, now)
            self._link[room["id"]] = current
            logged.append((room["id"], etype))
        return logged

    def _write(self, room: str, etype: str, ts: float, data: dict, now: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events (event_id, room_id, ts, type, data_json, received_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (str(uuid.uuid4()), room, ts, etype, json.dumps(data), now))
            self._conn.commit()
        log.info("room %s: %s %s", room, etype, data)

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.wait(CHECK_EVERY_S):
                try:
                    self.check()
                except Exception:  # keep watching even after a database hiccup
                    log.exception("device monitor check failed")
        self._thread = threading.Thread(target=loop, name="nw-device-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
