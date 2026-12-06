# Asjad: server and dashboard (30% milestone)

You own SRS modules **M8** (web dashboard), **M9** (authentication), **M10**
(user profiles), **M11** (notifications), **M12** (history) and **M15** (reports).
For the 30% milestone: M8, M9, M12, the display side of M18, and a little of M10.
Your path: `src/neurawave/server/` (Python, templates, static files).

Read `AGENTS.md` and `docs/interfaces.md` first. Section 5 of the interfaces file
(MQTT messages) and section 5.4 (server rules) define exactly what you receive and
how rooms must be shown.

You do **not** need the ESP32 or Abdul's models. Task C2 gives you a fake gateway
that publishes contract-correct messages, so you can build everything now.

---

## C1. Server skeleton and database (Dec 6–8)

Create `src/neurawave/server/` as a Flask application factory:

```
src/neurawave/server/
    __init__.py      create_app(config=None) -> Flask
    db.py            sqlite3 connection per request, schema creation
    schema.sql
    cli.py           entry point nw-server: init-db, create-admin, run
    auth.py          blueprint: sign-in, sign-out, password change
    views.py         blueprint: overview, room detail, history
    api.py           blueprint: JSON + SSE endpoints
    ingest.py        MQTT subscriber (C3)
    live_state.py    in-memory room state shared with SSE streams
    templates/  static/
```

- Python's built-in `sqlite3`, no ORM. Database at `data/server/neurawave.db`
  (create the folder). Enable foreign keys and WAL mode.
- `nw-server init-db`, `nw-server create-admin --username <u>` (prompts for the
  password), `nw-server run` (127.0.0.1:8000). Add `nw-server` to
  `[project.scripts]` in `pyproject.toml`.
- Configuration: `NW_SECRET_KEY` (from the environment; refuse to start without
  one except in tests), `NW_DB_PATH`, `NW_MQTT_HOST`/`NW_MQTT_PORT`
  (default `localhost:1883`), `NW_SITE` (default `lab`).

Suggested schema (yours to refine; keep it in `schema.sql`):

```sql
users(id, username UNIQUE, password_hash, display_name, email, phone,
      role CHECK(role IN ('admin','staff')), active, failed_logins,
      locked_until, created_at, last_login_at)
rooms(id TEXT PRIMARY KEY,           -- 'A', 'B'
      name, site, prolonged_minutes DEFAULT 20, created_at)
events(id, event_id UNIQUE, room_id, ts, type, data_json, received_at)
visits(id, room_id, start_ts, end_ts, duration_s)
room_status(room_id PRIMARY KEY, occupancy, activity, confidence, since,
            model_id, gateway_id, state_ts,
            receiver_online, packet_rate, loss_ratio, rssi, channel, health_ts)
```

Seed rooms `A` ("Room A, home bathroom") and `B` ("Room B, hospital washroom")
in `init-db`.

**Done when:** `init-db`, `create-admin` and `run` work, and tests use Flask's
test client with a temporary database.

## C2. Fake gateway for development (Dec 6–9)

Create `src/neurawave/server/fake_gateway.py`, entry point `nw-fake-gateway`:

```
uv run nw-fake-gateway --rooms A,B --mqtt localhost:1883
```

It plays a loop for each room: vacant 20 s → occupied 40 s → vacant, sometimes
going offline (stops health for 15 s, or sends `receiver_online: false`).
Build every message with `messages.state()`, `messages.event()`,
`messages.health()`, publish to `messages.topic(...)` with
`messages.PUBLISH_OPTIONS` and `messages.encode()`. Use paho-mqtt 2.x
(`mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)`).

This is a development tool only. The real messages come from Abdul's
`nw-gateway`, which uses the same builders, so if your server accepts the fake
gateway it accepts the real one.

## C3. MQTT ingest (Dec 10–13)

`ingest.py`: a paho-mqtt client running in a background thread started by
`create_app` (not in tests). Subscribe to `nw/<site>/+/state`, `.../event`,
`.../health`.

For every message:

1. `messages.parse_topic()` and `messages.decode()`; then
   `messages.validate(kind, payload)`. Invalid → log a warning and drop.
   Never crash on bad input.
2. **state:** ignore if older than the room's last `state_ts`; otherwise update
   `room_status` and the in-memory live state.
3. **event:** insert into `events` (ignore duplicates by `event_id`).
   `visit_ended` also inserts into `visits`.
4. **health:** update `room_status` health columns and `health_ts`.
5. Notify the SSE streams (C4).

Reconnect automatically if the broker restarts. Unknown room ids are logged and
ignored (rooms are configured, not auto-created).

## C4. Washroom Overview (M8 FE-2) with live updates (Dec 12–16)

The screen the evaluators watch (SRS mockup W2, Figure 2.5).

- One slot per room. States and how they are decided (interfaces 5.4):
  - **Offline**: no health for `messages.OFFLINE_AFTER_S` (10 s) or last health had
    `receiver_online: false`. **Never show an Offline room as Vacant** (REL-8).
  - **Not ready**: configured room that has never sent a `state`.
  - **Vacant** / **Occupied**: from the last `state`; Occupied shows a timer
    counting from `since`.
  - **Prolonged** (FR-W2.3): occupied longer than the room's `prolonged_minutes`.
    Computed by the server from `since`.
  - **Fall**: reserved for FYP-II; design the slot so it can be added.
- Each state has a colour **and** an icon **and** a text label (never colour
  alone), readable from 3 m (USE-1): large type, high contrast.
- Live updates with **Server-Sent Events** (`/api/stream`), not polling. A state
  change must appear within 1 s (PER-4, FR-W2.8). The Offline check must also run
  on a timer on the server, because an offline room sends nothing.
- Responsive from 360 px phones to 1920 px wall displays (SRS 2.8.1), light and
  dark themes.
- Plain HTML, CSS and JavaScript with Jinja templates. No front-end build step,
  no CDN (the system must work offline). Chart.js, when needed later, is vendored
  into `static/`.

## C5. Sign-in and roles (M9 FE-1, FE-3; Dec 8–12)

- Username and password, hashed with `werkzeug.security.generate_password_hash`.
- Flask session cookie; sign-out; inactivity timeout 15 minutes (M9 FE-2).
- Roles `admin` and `staff`. Decorators `@login_required` and `@admin_required`.
  **Staff must be blocked from Admin functions in the API too, not just hidden in
  the page (SEC-2).**
- Every page and every API endpoint requires sign-in (SEC-1), including the SSE stream.
- If time allows: lock an account for 5 minutes after 5 failed sign-ins (SEC-4);
  password change (M9 FE-4).

**Done when:** tests cover sign-in success and failure, Staff getting 403 on an
Admin endpoint, and an anonymous request being redirected (pages) or getting 401
(API).

## C6. Room detail (M8 FE-3; Dec 17–20)

Per room: current state and since when, confidence, model id, gateway, link
health (packet rate, loss, RSSI, channel, last seen), and today's visits.

Raw CSI never reaches the server (interfaces section 7), so the live signal plot
is a link to the gateway's `nw-live` page (`http://<gateway-host>:8050`),
configurable per room.

## C7. History (M12 FE-1, FE-2, FE-4; Dec 18–22)

- Paginated list of events and visits.
- Filters: date range, room, event type, minimum confidence where it applies.
- Export the filtered list to CSV (M12 FE-4).
- Times shown in local time (Asia/Karachi), stored as Unix seconds.

## C8. Small extras if time allows

- Admin users page: create, disable, change role (M10 FE-1, FE-3).
- Profile page for the signed-in user: display name, email (M10 FE-2).

---

## Do not

- Do not trust or crash on MQTT input; always `validate()` first.
- Do not build MQTT payloads by hand or copy field names; import `messages`.
- Do not receive or store raw CSI on the server.
- Do not add a JavaScript framework, a build step or anything loaded from the internet.
- Do not show Offline as Vacant, ever.
- Do not change `labels.py`, `messages.py` or `docs/interfaces.md` on your own.

## Hand-offs

- **From Abdul:** real gateway messages (Dec 19 checkpoint). Until then, use your fake gateway.
- **From Areeb:** gateway health comes through Abdul's gateway, in the same `health` messages.
- **To the team:** the dashboard for the Dec 23 full demo.
