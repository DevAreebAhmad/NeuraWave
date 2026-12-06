"""MQTT topics and payloads between room gateways and the server.

Shared contract (docs/interfaces.md section 5). The gateway builds messages with
state(), event() and health(); the server checks every message it receives with
validate(). Neither side writes these dicts by hand. Change only with the whole
team, and bump SCHEMA_VERSION when a field changes meaning.
"""
from __future__ import annotations

import json
import time
import uuid

from .labels import CLASSES

SCHEMA_VERSION = 1
TOPIC_ROOT = "nw"
KINDS = ("state", "event", "health")
OCCUPANCY = ("vacant", "occupied")
EVENT_TYPES = ("occupancy_changed", "visit_ended", "possible_fall", "fall_detected")

# kind -> (QoS, retained)
PUBLISH_OPTIONS = {"state": (1, True), "event": (1, False), "health": (0, False)}

# Seconds without a health message before the server shows a room as Offline (REL-8).
OFFLINE_AFTER_S = 10.0


def topic(site: str, room: str, kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown message kind {kind!r}")
    for part in (site, room):
        if not part or any(c in part for c in "/+#"):
            raise ValueError(f"invalid topic part {part!r}")
    return f"{TOPIC_ROOT}/{site}/{room}/{kind}"


def parse_topic(name: str) -> tuple[str, str, str]:
    """'nw/lab/A/state' -> ('lab', 'A', 'state')."""
    parts = name.split("/")
    if len(parts) != 4 or parts[0] != TOPIC_ROOT or parts[3] not in KINDS:
        raise ValueError(f"not a NeuraWave topic: {name!r}")
    return parts[1], parts[2], parts[3]


def state(room: str, *, occupancy: str, activity: str, confidence: float, since: float,
          model_id: str, gateway_id: str, ts: float | None = None) -> dict:
    """Current room state. Published on every change and at least every 5 s."""
    msg = {"v": SCHEMA_VERSION, "room": room, "ts": _now(ts), "occupancy": occupancy,
           "activity": activity, "confidence": round(float(confidence), 3),
           "since": float(since), "model_id": model_id, "gateway_id": gateway_id}
    validate("state", msg)
    return msg


def event(room: str, type: str, data: dict, *, ts: float | None = None,
          event_id: str | None = None) -> dict:
    """Something that happened once. data fields depend on type (interfaces.md 5.3)."""
    msg = {"v": SCHEMA_VERSION, "room": room, "ts": _now(ts),
           "event_id": event_id or str(uuid.uuid4()), "type": type, "data": data}
    validate("event", msg)
    return msg


def health(room: str, *, gateway_id: str, receiver_online: bool, packet_rate: float,
           loss_ratio: float, rssi: int | None, channel: int | None, crc_errors: int,
           last_frame_ts: float | None, ts: float | None = None) -> dict:
    """Sensing link health for one room. Published every 2 s."""
    msg = {"v": SCHEMA_VERSION, "room": room, "ts": _now(ts), "gateway_id": gateway_id,
           "receiver_online": bool(receiver_online), "packet_rate": float(packet_rate),
           "loss_ratio": float(loss_ratio), "rssi": rssi, "channel": channel,
           "crc_errors": int(crc_errors), "last_frame_ts": last_frame_ts}
    validate("health", msg)
    return msg


_NUM = (int, float)
_REQUIRED = {
    "state": {"room": str, "ts": _NUM, "occupancy": str, "activity": str,
              "confidence": _NUM, "since": _NUM, "model_id": str, "gateway_id": str},
    "event": {"room": str, "ts": _NUM, "event_id": str, "type": str, "data": dict},
    "health": {"room": str, "ts": _NUM, "gateway_id": str, "receiver_online": bool,
               "packet_rate": _NUM, "loss_ratio": _NUM, "crc_errors": int},
}
_EVENT_DATA = {
    "occupancy_changed": {"from": str, "to": str},
    "visit_ended": {"start": _NUM, "end": _NUM, "duration_s": _NUM},
    "possible_fall": {"confidence": _NUM, "model_id": str},
    "fall_detected": {"confidence": _NUM, "model_id": str},
}


def validate(kind: str, msg: dict) -> None:
    """Raise ValueError if msg does not follow the contract for its kind."""
    if kind not in _REQUIRED:
        raise ValueError(f"unknown message kind {kind!r}")
    if not isinstance(msg, dict):
        raise ValueError("message must be a JSON object")
    if msg.get("v") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version {msg.get('v')!r}")
    _check_fields(msg, _REQUIRED[kind], kind)
    if kind == "state":
        if msg["occupancy"] not in OCCUPANCY:
            raise ValueError(f"occupancy must be one of {OCCUPANCY}")
        if msg["activity"] not in CLASSES:
            raise ValueError(f"activity must be one of {CLASSES}")
        if not 0.0 <= msg["confidence"] <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
    elif kind == "event":
        if msg["type"] not in EVENT_TYPES:
            raise ValueError(f"event type must be one of {EVENT_TYPES}")
        _check_fields(msg["data"], _EVENT_DATA[msg["type"]], f"{msg['type']} data")
        if msg["type"] == "occupancy_changed" and {msg["data"]["from"], msg["data"]["to"]} != set(OCCUPANCY):
            raise ValueError("occupancy_changed must go between vacant and occupied")
    elif kind == "health":
        for key in ("rssi", "channel"):
            if key not in msg or not (msg[key] is None or isinstance(msg[key], int)):
                raise ValueError(f"health.{key} must be an int or null")
        if "last_frame_ts" not in msg or not (msg["last_frame_ts"] is None or isinstance(msg["last_frame_ts"], _NUM)):
            raise ValueError("health.last_frame_ts must be a number or null")


def encode(msg: dict) -> bytes:
    return json.dumps(msg, separators=(",", ":")).encode("utf-8")


def decode(payload: bytes) -> dict:
    return json.loads(payload.decode("utf-8"))


def _check_fields(obj: dict, fields: dict, where: str) -> None:
    for key, kind in fields.items():
        if key not in obj:
            raise ValueError(f"{where}: missing field {key!r}")
        value = obj[key]
        # bool is an int in Python; never accept it where a number is meant.
        if isinstance(value, bool) and kind is not bool:
            raise ValueError(f"{where}: field {key!r} has the wrong type")
        if not isinstance(value, kind):
            raise ValueError(f"{where}: field {key!r} has the wrong type")


def _now(ts: float | None) -> float:
    return round(time.time() if ts is None else float(ts), 3)
