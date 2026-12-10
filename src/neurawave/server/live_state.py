"""In-memory room state shared between the MQTT ingest thread and SSE streams.

The display status of a room (interfaces.md 5.4) is derived here, from the last
state and health rows and the server clock, so the Offline rule also fires when
a room sends nothing at all (REL-8).
"""
from __future__ import annotations

import threading

from .. import messages

STATUSES = ("not_ready", "offline", "vacant", "occupied", "prolonged")
# "fall" is reserved for FYP-II (M7/M17); the slot CSS already has a style for it.
STATUS_LABELS = {
    "not_ready": "Not ready",
    "offline": "Offline",
    "vacant": "Vacant",
    "occupied": "Occupied",
    "prolonged": "Prolonged",
    "fall": "Fall",
}


def derive_status(row: dict, now: float) -> str:
    """Display status of one room.

    Order matters. A room that has never sent anything is Not ready. Otherwise
    Offline wins over everything (no health within OFFLINE_AFTER_S by the
    server clock, or the last health said the receiver is unplugged), so an
    Offline room is never shown as Vacant. Then Not ready if there is no state
    yet, then Vacant / Occupied / Prolonged from the last state.
    """
    has_state = row.get("state_ts") is not None
    has_health = row.get("health_received_at") is not None
    if not has_state and not has_health:
        return "not_ready"
    if (not has_health
            or now - row["health_received_at"] > messages.OFFLINE_AFTER_S
            or not row.get("receiver_online")):
        return "offline"
    if not has_state:
        return "not_ready"
    if row.get("occupancy") != "occupied":
        return "vacant"
    since = row.get("since")
    limit_s = (row.get("prolonged_minutes") or 0) * 60
    if since is not None and limit_s > 0 and now - since > limit_s:
        return "prolonged"
    return "occupied"


def room_view(row: dict, now: float) -> dict:
    """What the dashboard needs for one slot. Contains no raw CSI (PRI-3)."""
    status = derive_status(row, now)
    return {
        "id": row["id"],
        "name": row["name"],
        "status": status,
        "label": STATUS_LABELS[status],
        "occupancy": row.get("occupancy"),
        "activity": row.get("activity"),
        "confidence": row.get("confidence"),
        "since": row.get("since"),
        "prolonged_minutes": row.get("prolonged_minutes"),
        "model_id": row.get("model_id"),
        "gateway_id": row.get("gateway_id"),
        "receiver_online": None if row.get("receiver_online") is None else bool(row["receiver_online"]),
        "packet_rate": row.get("packet_rate"),
        "loss_ratio": row.get("loss_ratio"),
        "rssi": row.get("rssi"),
        "channel": row.get("channel"),
        "health_received_at": row.get("health_received_at"),
        "state_ts": row.get("state_ts"),
    }


class LiveState:
    """Latest row per room plus a version counter that streams wait on."""

    def __init__(self, rows: list[dict] | None = None) -> None:
        self._cond = threading.Condition()
        self._rooms: dict[str, dict] = {r["id"]: dict(r) for r in rows or []}
        self.version = 0

    def replace_all(self, rows: list[dict]) -> None:
        with self._cond:
            self._rooms = {r["id"]: dict(r) for r in rows}
            self.version += 1
            self._cond.notify_all()

    def update_room(self, row: dict) -> None:
        with self._cond:
            self._rooms[row["id"]] = dict(row)
            self.version += 1
            self._cond.notify_all()

    def snapshot(self, now: float) -> dict:
        with self._cond:
            rows = [self._rooms[k] for k in sorted(self._rooms)]
        return {"server_now": now, "rooms": [room_view(r, now) for r in rows]}

    def wait(self, seen_version: int, timeout: float) -> int:
        """Block until the version differs from seen_version or timeout; return it."""
        with self._cond:
            self._cond.wait_for(lambda: self.version != seen_version, timeout)
            return self.version
