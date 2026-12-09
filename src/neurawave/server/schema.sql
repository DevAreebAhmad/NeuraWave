-- NeuraWave server database (SQLite). Times are Unix seconds (REAL).
-- Every statement is idempotent, so init-db can run again safely.

CREATE TABLE IF NOT EXISTS users (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    username       TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    password_hash  TEXT    NOT NULL,
    display_name   TEXT    NOT NULL DEFAULT '',
    email          TEXT    NOT NULL DEFAULT '',
    phone          TEXT    NOT NULL DEFAULT '',
    role           TEXT    NOT NULL CHECK (role IN ('admin', 'staff')),
    active         INTEGER NOT NULL DEFAULT 1,
    failed_logins  INTEGER NOT NULL DEFAULT 0,
    locked_until   REAL,
    created_at     REAL    NOT NULL,
    last_login_at  REAL
);

-- Rooms are configured here, never created from MQTT traffic.
CREATE TABLE IF NOT EXISTS rooms (
    id                 TEXT    PRIMARY KEY,          -- 'A', 'B'
    name               TEXT    NOT NULL,
    site               TEXT    NOT NULL,
    prolonged_minutes  INTEGER NOT NULL DEFAULT 20,  -- FR-W2.3
    live_url           TEXT    NOT NULL DEFAULT '',  -- gateway nw-live page (C6)
    created_at         REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id     TEXT    NOT NULL UNIQUE,            -- UUID4 from the gateway
    room_id      TEXT    NOT NULL REFERENCES rooms(id),
    ts           REAL    NOT NULL,                   -- gateway clock
    type         TEXT    NOT NULL,
    data_json    TEXT    NOT NULL,
    received_at  REAL    NOT NULL                    -- server clock
);
CREATE INDEX IF NOT EXISTS events_room_ts ON events (room_id, ts);
CREATE INDEX IF NOT EXISTS events_ts ON events (ts);

CREATE TABLE IF NOT EXISTS visits (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    room_id     TEXT    NOT NULL REFERENCES rooms(id),
    start_ts    REAL    NOT NULL,
    end_ts      REAL    NOT NULL,
    duration_s  REAL    NOT NULL,
    event_id    TEXT    NOT NULL UNIQUE REFERENCES events(event_id)
);
CREATE INDEX IF NOT EXISTS visits_room_start ON visits (room_id, start_ts);

-- Latest known state and link health per room. *_received_at use the server
-- clock: the Offline rule must not depend on the gateway's clock being right.
CREATE TABLE IF NOT EXISTS room_status (
    room_id             TEXT PRIMARY KEY REFERENCES rooms(id),
    occupancy           TEXT,
    activity            TEXT,
    confidence          REAL,
    since               REAL,
    model_id            TEXT,
    gateway_id          TEXT,
    state_ts            REAL,
    state_received_at   REAL,
    receiver_online     INTEGER,
    packet_rate         REAL,
    loss_ratio          REAL,
    rssi                INTEGER,
    channel             INTEGER,
    crc_errors          INTEGER,
    last_frame_ts       REAL,
    health_ts           REAL,
    health_received_at  REAL
);
