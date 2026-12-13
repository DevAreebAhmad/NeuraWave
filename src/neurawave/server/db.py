"""SQLite access: one connection per request, schema creation and room seeding.

Plain sqlite3, no ORM (AGENTS.md section 4). WAL mode lets the MQTT ingest
thread write while page requests read.
"""
from __future__ import annotations

import sqlite3
import time
from importlib import resources
from pathlib import Path

from flask import current_app, g

DEFAULT_DB_PATH = "data/server/neurawave.db"

# Configured rooms (interfaces.md section 5). init-db seeds these once.
SEED_ROOMS = (
    ("A", "Room A, home bathroom"),
    ("B", "Room B, hospital washroom"),
)


def connect(path: str | Path) -> sqlite3.Connection:
    """Open the database with foreign keys and WAL on. Rows behave like dicts.

    check_same_thread is off because the ingest thread's connection is created
    on the main thread; every user of a shared connection must hold a lock.
    """
    conn = sqlite3.connect(str(path), timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(path: str | Path, site: str = "lab") -> None:
    """Create the folder, tables and seed rooms. Safe to run again."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = resources.files(__package__).joinpath("schema.sql").read_text(encoding="utf-8")
    conn = connect(path)
    try:
        conn.executescript(schema)
        now = time.time()
        conn.executemany(
            "INSERT OR IGNORE INTO rooms (id, name, site, created_at) VALUES (?, ?, ?, ?)",
            [(room_id, name, site, now) for room_id, name in SEED_ROOMS],
        )
        conn.commit()
    finally:
        conn.close()


def get_db() -> sqlite3.Connection:
    """The current request's connection, opened on first use."""
    if "db" not in g:
        g.db = connect(current_app.config["DB_PATH"])
    return g.db


def close_db(_exc: BaseException | None = None) -> None:
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def room_rows(conn: sqlite3.Connection, room_id: str | None = None) -> list[dict]:
    """Rooms joined with their latest status, as plain dicts, ordered by id."""
    sql = ("SELECT r.id, r.name, r.site, r.prolonged_minutes, r.live_url, s.* "
           "FROM rooms r LEFT JOIN room_status s ON s.room_id = r.id")
    args: tuple = ()
    if room_id is not None:
        sql += " WHERE r.id = ?"
        args = (room_id,)
    return [dict(row) for row in conn.execute(sql + " ORDER BY r.id", args)]
