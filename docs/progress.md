# NeuraWave progress log

The running record of what has been done, what was found, and what is next.
Update it whenever something is finished or decided (newest entries at the top
of each section). A new chat or a new teammate should be able to resume from
this file plus `AGENTS.md`.

Last updated: 2026-12-10.

## Status at a glance

| Area | State |
|---|---|
| Live CSI from one ESP32-S3 (router mode) | Working: 100 packets/s, 0% loss |
| Transmitter/receiver pair firmware | Not started (needs more boards) |
| Signal pipeline (M2) | Done and tested |
| Recording tool, sessions format | `neurawave.sessions` done (A2); `nw-record` not built |
| ML (M3–M7) | Motion index only; public dataset downloaded |
| Server and dashboard (M8–M12) | C1–C7 done: sign-in and roles, MQTT ingest, live Overview, room detail, history + CSV, fake gateway (merged, PR #1) |
| Team context and task files | Done: `AGENTS.md`, `docs/interfaces.md`, `docs/tasks/` |
| GitHub remote | https://github.com/DevAreebAhmad/NeuraWave (public) |

Tests: 102 passing (`uv run pytest`).

## Done

### 2026-12-10: `neurawave.sessions`, A2 (Areeb)
- `load_session` validates session.json against interfaces 3.2 (format, id
  pattern vs folder, room/date/subject/baseline consistency, labels, ordered
  non-overlapping segments); `iter_sessions`; `read_amplitude`;
  `write_synthetic_session` for tests. Same API as Abdul's stand-in; his branch
  passes all tests with the real module.
- Router mode: `read_amplitude` keeps the main channel shape only when two
  shapes are really present (separation score: real router capture 114,
  simulator and one-shape data at most 2.4; threshold 10).
- Merged Asjad's PR #1 (C1–C7). Follow-ups asked: `nw-server create-user --role
  staff` for the demo; log device offline/online into History.

### 2026-12-09: room detail and history, C6–C7 (Asjad, branch `asjad/server`)
- Room detail page (M8 FE-3): live state, confidence, model, gateway, link
  health (receiver, packet rate, loss, RSSI, channel, last seen), today's
  visits (refresh when a visit ends), link to the gateway's nw-live page.
  Admin sets the link and the Prolonged limit per room.
- History (M12 FE-1, FE-2, FE-4): visits or events, filters for local date
  range, room, event type and minimum confidence, 50 per page, CSV export
  with the same filters (local ISO times, Excel-safe cells).
- Times shown in Asia/Karachi (`NW_TIMEZONE`), with a fixed UTC+5 fallback
  for Windows machines without a time-zone database.
- Checked live with Mosquitto + fake gateway + browser.
- Next (Asjad): C8 extras (admin users page, profile) if time; Dec 19 check
  with Abdul's nw-gateway.

### 2026-12-09: server C1–C5 (Asjad, branch `asjad/server`)
- `src/neurawave/server/`: Flask app factory, SQLite schema (WAL, foreign keys),
  `nw-server init-db | create-admin | run`, rooms A and B seeded.
- `nw-fake-gateway`: contract-correct state/event/health for any rooms, with
  visits and both offline modes (no health; `receiver_online: false`).
- MQTT ingest: `validate()` on every message, drops bad input, ignores older
  state, dedupes `event_id`, records visits, reconnects after a broker restart.
- Washroom Overview over SSE: Vacant, Occupied (timer), Prolonged, Offline,
  Not ready; colour + icon + word; Offline decided on a server timer and never
  shown as Vacant; light/dark; 360 px to wall display; no CDN.
- Sign-in (hashed passwords), Admin/Staff with 403 in the API, 15 min idle
  sign-out, lock after 5 failures, password change, CSRF on every POST.
- Checked live with Mosquitto + fake gateway + browser: state changes reach the
  page in under 1 s; Offline appears at 10 s. Dec 12 checkpoint met.
- Next (Asjad): room detail (C6), history with filters and CSV (C7).

### 2026-12-05: team hand-off
- `AGENTS.md` (shared context for every coding agent), `CLAUDE.md` (imports it),
  `docs/interfaces.md` (contracts), `docs/tasks/{areeb,abdul,asjad}.md`.
- Contracts as code: `src/neurawave/labels.py` (classes and recording labels),
  `src/neurawave/messages.py` (MQTT topics, builders, `validate`), with tests.
- `scripts/fetch_public_data.py` (cross-platform download and checksum).
- Added `paho-mqtt` dependency; `models/` gitignored.

### 2026-11-26: live viewer (commit e39e6f5)
- `nw-live`: browser view at :8050 of link health, motion index (60 s), a
  per-subcarrier change heatmap (20 s), amplitude profile and board log; light
  and dark themes; reconnects when the board is unplugged.
- `features.motion_index`: mean over subcarriers of std / mean over the last second.
- Found and worked around the router two-shape problem (see Findings).
- Board log lines are cleaned of terminal control bytes.

### 2026-11-26: first live CSI (commits 3e3d419, then e39e6f5)
- ESP-IDF 5.1.7 installed for esp32 and esp32s3; firmware `csi_rx_router` built
  and flashed to the team's ESP32-S3.
- Frame v1 (`shared/frame_spec.md`), C encoder component `nw_frame`, Python
  decoder with CRC and resync, verified byte-for-byte by a test that compiles the
  C encoder on the host.
- Gateway package: subcarrier selection (52), Hampel, baseline normalisation,
  moving average, timestamp unwrap and resampling, 200/25 windowing (offline and
  streaming give identical windows), serial/file/simulated sources.
- `nw-capture`: live link statistics and `.nwraw` recording.
- Live results: 100 packets/s, 0% loss, 0 CRC errors, RSSI about −54 dBm on
  channel 1, zeros exactly on DC and guard subcarriers, amplitude mean 26.5 /
  max 54 of 127 with `shift = 2`.

### 2026-11-26: planning
- Read the scope documents (v1.0, v1.1), SRS v3.4 and the SRS presentation.
- Studied RuView (reference only) and Espressif esp-csi (firmware base).
- Found and downloaded the public PG-DQSNet fall dataset: `(2011, 200, 52)` at
  about 100 Hz, 429 falls, CC BY 4.0. Matches our window shape.
- Defined the 30% milestone: one room working end to end (see `AGENTS.md` section 8).

## Findings worth keeping

- **The team's board is an ESP32-S3**, not the WROOM-32 the SRS names. It uses
  the S3's native USB (USB Serial/JTAG), so the firmware writes frames through
  that driver; console config is in `sdkconfig.defaults.esp32s3`.
- **Opening the S3's serial port resets the board**; it takes about 6 s to rejoin
  Wi-Fi. Harmless; the tools say "waiting for CSI".
- **Text CSV output cannot carry 100 Hz** at 921600 baud (about 150 KB/s needed);
  the binary frame is about 40 KB/s.
- **Router two-shape problem:** in router mode the router's replies arrive in two
  distinct channel shapes, about 50/50 in random order (likely antenna
  switching). Mixed, an empty room reads 29% on the motion index; following one
  shape gives about 5% (quiet) versus 15–30% with movement. `ShapeSplitter`
  handles it. Our own transmitter should not have this; verify in A4.
- **Timing jitter** in router mode: median 9.75 ms between packets, 95th
  percentile 19 ms; `resample_uniform` evens it out.
- **SRS inconsistency:** M2 FE-4 says drop pilots (48 subcarriers), §1.6.2 says
  52. Decided: 52.
- **SRS gap (open decision D1):** no class for a person sitting still.

## Next (30% milestone, details in `docs/tasks/`)

| Person | Next tasks |
|---|---|
| Areeb | A1 GitHub repo and boards; A2 `sessions.py` by Dec 9; A3 `nw-record`; A4 pair firmware; A5 recording days; A6 `health.py`; A7 integration |
| Abdul | B1 public data loader; B2 M3 features; B3 RF/SVM/KNN; B4 CNN-LSTM; B5 session dataset; B6 `nw-gateway`; B7 fall confirmation (stretch) |
| Asjad | C1 server and database; C2 fake gateway; C3 MQTT ingest; C4 Washroom Overview; C5 sign-in and roles; C6 room detail; C7 history; C8 users page |

Checkpoints: Dec 9 sessions → Abdul; Dec 12 fake gateway drives dashboard;
Dec 19 gateway replay drives dashboard; Dec 23 full live demo.

## Open decisions

- D1: class for sitting still (see `AGENTS.md` section 4).
- D2: exact date of the 30% evaluation.
- D3: SRS revision (ESP32-S3, 52 subcarriers wording, router finding).
