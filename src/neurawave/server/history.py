"""History queries (M12 FE-1 list, FE-2 filters, FE-4 CSV) and today's visits (C6).

Filters come from the query string, so a filtered view is a shareable URL and
the CSV export uses exactly the same filters as the page.
"""
from __future__ import annotations

import csv
import io
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta, tzinfo
from urllib.parse import urlencode

from .. import messages
from .device_monitor import SERVER_EVENT_TYPES
from .timeutil import day_start, fmt_duration, fmt_time, iso_time

PAGE_SIZE = 50
CSV_MAX_ROWS = 100_000
KINDS = ("visits", "events")
EVENT_LABELS = {
    "occupancy_changed": "Occupancy changed",
    "visit_ended": "Visit ended",
    "possible_fall": "Possible fall",
    "fall_detected": "Fall detected",
    "device_offline": "Device offline",
    "device_online": "Device online",
}
# Gateway events (MQTT) plus the server's own link events.
ALL_EVENT_TYPES = (*messages.EVENT_TYPES, *SERVER_EVENT_TYPES)


@dataclass
class Filters:
    kind: str = "visits"
    room: str = ""
    date_from: date | None = None
    date_to: date | None = None          # inclusive
    event_type: str = ""
    min_confidence: float | None = None  # 0..1; only events that carry a confidence
    page: int = 1
    errors: list[str] = field(default_factory=list)

    def query_args(self, **override) -> dict:
        """Non-empty filters as URL parameters (for pagination and CSV links)."""
        args = {
            "kind": self.kind,
            "room": self.room,
            "from": self.date_from.isoformat() if self.date_from else "",
            "to": self.date_to.isoformat() if self.date_to else "",
            "type": self.event_type if self.kind == "events" else "",
            "min_conf": f"{self.min_confidence * 100:g}" if self.min_confidence is not None and self.kind == "events" else "",
        }
        args.update(override)
        return {k: v for k, v in args.items() if v not in ("", None)}

    def url_query(self, **override) -> str:
        return urlencode(self.query_args(**override))


def parse_filters(args, room_ids: list[str]) -> Filters:
    """Read filters from request.args. Bad values are dropped with a message, never a 500."""
    f = Filters()
    kind = args.get("kind", "visits")
    f.kind = kind if kind in KINDS else "visits"
    room = args.get("room", "")
    if room and room not in room_ids:
        f.errors.append(f"Unknown room {room!r}.")
    elif room:
        f.room = room
    for key, attr, name in (("from", "date_from", "From"), ("to", "date_to", "To")):
        value = args.get(key, "").strip()
        if value:
            try:
                setattr(f, attr, date.fromisoformat(value))
            except ValueError:
                f.errors.append(f"{name} date must look like 2026-12-09.")
    if f.date_from and f.date_to and f.date_from > f.date_to:
        f.errors.append("From date is after To date; showing nothing until that is fixed.")
    etype = args.get("type", "")
    if etype and etype not in ALL_EVENT_TYPES:
        f.errors.append(f"Unknown event type {etype!r}.")
    elif etype:
        f.event_type = etype
    conf = args.get("min_conf", "").strip()
    if conf:
        try:
            pct = float(conf)
            if not 0 <= pct <= 100:
                raise ValueError
            f.min_confidence = pct / 100
        except ValueError:
            f.errors.append("Minimum confidence must be a number from 0 to 100.")
    try:
        f.page = max(1, int(args.get("page", "1")))
    except ValueError:
        f.page = 1
    return f


def _where(f: Filters, tz: tzinfo, time_col: str, room_col: str) -> tuple[str, list]:
    clauses, params = [], []
    if f.room:
        clauses.append(f"{room_col} = ?")
        params.append(f.room)
    if f.date_from:
        clauses.append(f"{time_col} >= ?")
        params.append(day_start(f.date_from, tz))
    if f.date_to:
        clauses.append(f"{time_col} < ?")
        params.append(day_start(f.date_to + timedelta(days=1), tz))
    if f.kind == "events":
        if f.event_type:
            clauses.append("e.type = ?")
            params.append(f.event_type)
        if f.min_confidence is not None:
            # Occupancy events carry no confidence, so the filter does not hide them.
            clauses.append("(json_extract(e.data_json, '$.confidence') IS NULL"
                           " OR json_extract(e.data_json, '$.confidence') >= ?)")
            params.append(f.min_confidence)
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def _select(f: Filters, tz: tzinfo) -> tuple[str, str, list]:
    if f.kind == "visits":
        where, params = _where(f, tz, "v.start_ts", "v.room_id")
        base = " FROM visits v JOIN rooms r ON r.id = v.room_id" + where
        cols = "SELECT v.room_id, r.name AS room_name, v.start_ts, v.end_ts, v.duration_s, v.event_id"
        order = " ORDER BY v.start_ts DESC, v.id DESC"
    else:
        where, params = _where(f, tz, "e.ts", "e.room_id")
        base = " FROM events e JOIN rooms r ON r.id = e.room_id" + where
        cols = "SELECT e.room_id, r.name AS room_name, e.ts, e.type, e.data_json, e.event_id"
        order = " ORDER BY e.ts DESC, e.id DESC"
    return cols + base + order, "SELECT COUNT(*)" + base, params


def fetch(conn: sqlite3.Connection, f: Filters, tz: tzinfo, limit: int = PAGE_SIZE,
          offset: int | None = None) -> tuple[list[dict], int]:
    """One page of rows (as display dicts) and the total row count."""
    if f.date_from and f.date_to and f.date_from > f.date_to:
        return [], 0
    sql, count_sql, params = _select(f, tz)
    total = conn.execute(count_sql, params).fetchone()[0]
    if offset is None:
        offset = (f.page - 1) * limit
    rows = conn.execute(sql + " LIMIT ? OFFSET ?", [*params, limit, offset]).fetchall()
    return [_display(dict(r), f.kind, tz) for r in rows], total


def _display(row: dict, kind: str, tz: tzinfo) -> dict:
    if kind == "visits":
        row["start"] = fmt_time(row["start_ts"], tz)
        row["end"] = fmt_time(row["end_ts"], tz, with_date=False)
        row["duration"] = fmt_duration(row["duration_s"])
        return row
    data = json.loads(row["data_json"])
    row["data"] = data
    row["time"] = fmt_time(row["ts"], tz)
    row["type_label"] = EVENT_LABELS.get(row["type"], row["type"])
    row["confidence"] = data.get("confidence")
    row["details"] = event_details(row["type"], data, tz)
    return row


def event_details(etype: str, data: dict, tz: tzinfo) -> str:
    if etype == "occupancy_changed":
        return f"{data['from'].capitalize()} to {data['to']}"
    if etype == "visit_ended":
        return (f"{fmt_time(data['start'], tz, with_date=False)} to "
                f"{fmt_time(data['end'], tz, with_date=False)}, {fmt_duration(data['duration_s'])}")
    if etype == "device_offline":
        return "Receiver unplugged" if data.get("reason") == "receiver_unplugged" else "No signal from gateway"
    if etype == "device_online":
        return f"Back online after {fmt_duration(data['offline_s'])}" if "offline_s" in data else "Back online"
    if "confidence" in data:
        return f"Confidence {round(data['confidence'] * 100)}%, model {data.get('model_id', '')}"
    return ""


def todays_visits(conn: sqlite3.Connection, room_id: str, tz: tzinfo, now: float) -> list[dict]:
    """Visits in this room that ended today (local time), newest first."""
    from .timeutil import local_date
    start = day_start(local_date(now, tz), tz)
    rows = conn.execute(
        "SELECT start_ts, end_ts, duration_s FROM visits WHERE room_id = ? AND end_ts >= ?"
        " ORDER BY start_ts DESC", (room_id, start)).fetchall()
    return [{"start": fmt_time(r["start_ts"], tz, with_date=False),
             "end": fmt_time(r["end_ts"], tz, with_date=False),
             "duration": fmt_duration(r["duration_s"]),
             "duration_s": r["duration_s"]} for r in rows]


def _cell(value) -> object:
    # Spreadsheet apps run cells that start with these characters as formulas.
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def to_csv(conn: sqlite3.Connection, f: Filters, tz: tzinfo) -> str:
    """All rows matching the filters (up to CSV_MAX_ROWS), local and UTC-offset times."""
    rows, _total = fetch(conn, f, tz, limit=CSV_MAX_ROWS, offset=0)
    buf = io.StringIO()
    w = csv.writer(buf)
    if f.kind == "visits":
        w.writerow(["room", "room_name", "start_local", "end_local", "duration_s", "duration", "event_id"])
        for r in rows:
            w.writerow([_cell(x) for x in (r["room_id"], r["room_name"], iso_time(r["start_ts"], tz),
                                           iso_time(r["end_ts"], tz), round(r["duration_s"], 1),
                                           r["duration"], r["event_id"])])
    else:
        w.writerow(["room", "room_name", "time_local", "type", "details", "confidence", "event_id"])
        for r in rows:
            w.writerow([_cell(x) for x in (r["room_id"], r["room_name"], iso_time(r["ts"], tz), r["type"],
                                           r["details"], "" if r["confidence"] is None else r["confidence"],
                                           r["event_id"])])
    return buf.getvalue()
