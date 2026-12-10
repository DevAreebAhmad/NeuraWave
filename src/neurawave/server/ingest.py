"""MQTT subscriber: gateway messages -> SQLite + live state (C3).

Subscribes to nw/<site>/+/{state,event,health}. Every message is parsed,
decoded and checked with messages.validate() before anything is stored;
anything invalid is logged and dropped. Nothing a gateway sends can crash the
server (interfaces.md 5, "Do not trust MQTT input").

handle() does all the work and needs no broker, so tests call it directly.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time

import paho.mqtt.client as mqtt

from .. import messages
from .db import connect, room_rows
from .live_state import LiveState

log = logging.getLogger(__name__)


class Ingest:
    def __init__(self, db_path: str, site: str, live: LiveState) -> None:
        self.site = site
        self.live = live
        self._conn = connect(db_path)
        self._lock = threading.Lock()
        self._warned_rooms: set[str] = set()
        self._client: mqtt.Client | None = None

    # ---- message handling (no broker needed) ----

    def handle(self, topic_name: str, payload: bytes, now: float | None = None) -> bool:
        """Process one message. Returns True if it changed stored state."""
        now = time.time() if now is None else now
        try:
            site, room, kind = messages.parse_topic(topic_name)
        except ValueError:
            log.warning("dropped message on unexpected topic %r", topic_name)
            return False
        if site != self.site:
            return False
        try:
            msg = messages.decode(payload)
            messages.validate(kind, msg)
        except (UnicodeDecodeError, ValueError) as exc:  # JSONDecodeError is a ValueError
            log.warning("dropped invalid %s message for room %r: %s", kind, room, exc)
            return False
        if msg["room"] != room:
            log.warning("dropped %s message: topic room %r but payload room %r", kind, room, msg["room"])
            return False

        with self._lock:
            try:
                if not self._room_known(room):
                    return False
                changed = {"state": self._state, "event": self._event, "health": self._health}[kind](room, msg, now)
                self._conn.commit()
                rows = room_rows(self._conn, room) if changed else []
            except sqlite3.Error:
                self._conn.rollback()
                log.exception("database error while storing %s for room %r", kind, room)
                return False
        if rows:
            self.live.update_room(rows[0])
        return changed

    def _room_known(self, room: str) -> bool:
        row = self._conn.execute("SELECT site FROM rooms WHERE id = ?", (room,)).fetchone()
        if row is None or row["site"] != self.site:
            if room not in self._warned_rooms:  # health arrives every 2 s: warn once
                self._warned_rooms.add(room)
                log.warning("ignoring messages for unconfigured room %r", room)
            return False
        return True

    def _state(self, room: str, msg: dict, now: float) -> bool:
        prev = self._conn.execute("SELECT state_ts FROM room_status WHERE room_id = ?", (room,)).fetchone()
        if prev is not None and prev["state_ts"] is not None and msg["ts"] <= prev["state_ts"]:
            return False  # older or repeated (retained redelivery): interfaces.md 5.4
        self._conn.execute(
            "INSERT INTO room_status (room_id, occupancy, activity, confidence, since, model_id,"
            " gateway_id, state_ts, state_received_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(room_id) DO UPDATE SET occupancy = excluded.occupancy,"
            " activity = excluded.activity, confidence = excluded.confidence, since = excluded.since,"
            " model_id = excluded.model_id, gateway_id = excluded.gateway_id,"
            " state_ts = excluded.state_ts, state_received_at = excluded.state_received_at",
            (room, msg["occupancy"], msg["activity"], msg["confidence"], msg["since"],
             msg["model_id"], msg["gateway_id"], msg["ts"], now),
        )
        return True

    def _event(self, room: str, msg: dict, now: float) -> bool:
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO events (event_id, room_id, ts, type, data_json, received_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (msg["event_id"], room, msg["ts"], msg["type"], json.dumps(msg["data"]), now),
        )
        if cur.rowcount == 0:
            return False  # duplicate event_id (QoS 1 redelivery)
        if msg["type"] == "visit_ended":
            d = msg["data"]
            self._conn.execute(
                "INSERT OR IGNORE INTO visits (room_id, start_ts, end_ts, duration_s, event_id)"
                " VALUES (?, ?, ?, ?, ?)",
                (room, d["start"], d["end"], d["duration_s"], msg["event_id"]),
            )
        return True

    def _health(self, room: str, msg: dict, now: float) -> bool:
        prev = self._conn.execute("SELECT health_ts FROM room_status WHERE room_id = ?", (room,)).fetchone()
        if prev is not None and prev["health_ts"] is not None and msg["ts"] <= prev["health_ts"]:
            return False
        self._conn.execute(
            "INSERT INTO room_status (room_id, receiver_online, packet_rate, loss_ratio, rssi,"
            " channel, crc_errors, last_frame_ts, health_ts, health_received_at, gateway_id)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(room_id) DO UPDATE SET receiver_online = excluded.receiver_online,"
            " packet_rate = excluded.packet_rate, loss_ratio = excluded.loss_ratio,"
            " rssi = excluded.rssi, channel = excluded.channel, crc_errors = excluded.crc_errors,"
            " last_frame_ts = excluded.last_frame_ts, health_ts = excluded.health_ts,"
            " health_received_at = excluded.health_received_at,"
            " gateway_id = COALESCE(room_status.gateway_id, excluded.gateway_id)",
            (room, int(msg["receiver_online"]), msg["packet_rate"], msg["loss_ratio"], msg["rssi"],
             msg["channel"], msg["crc_errors"], msg["last_frame_ts"], msg["ts"], now, msg["gateway_id"]),
        )
        return True

    # ---- broker connection ----

    def start(self, host: str, port: int) -> None:
        """Connect in the background. paho retries forever if the broker is down or restarts."""
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"nw-server-{self.site}")
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.on_message = self._on_message
        client.reconnect_delay_set(min_delay=1, max_delay=10)
        client.connect_async(host, port, keepalive=30)
        client.loop_start()
        self._client = client
        log.info("MQTT ingest connecting to %s:%s (site %s)", host, port, self.site)

    def stop(self) -> None:
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()
            self._client = None

    def _on_connect(self, client, _userdata, _flags, reason_code, _properties) -> None:
        if reason_code.is_failure:
            log.warning("MQTT connect refused: %s", reason_code)
            return
        # Subscribing in on_connect re-subscribes after every reconnect.
        # messages.topic() rejects wildcards by design, so the filter is built here.
        client.subscribe([(f"{messages.TOPIC_ROOT}/{self.site}/+/{kind}", 1) for kind in messages.KINDS])
        log.info("MQTT ingest connected and subscribed")

    def _on_disconnect(self, _client, _userdata, _flags, reason_code, _properties) -> None:
        log.warning("MQTT disconnected (%s); reconnecting", reason_code)

    def _on_message(self, _client, _userdata, message) -> None:
        try:
            self.handle(message.topic, message.payload)
        except Exception:  # last line of defence: never let the network thread die
            log.exception("unexpected error handling message on %r", message.topic)
