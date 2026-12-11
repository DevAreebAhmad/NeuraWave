# NeuraWave interfaces

These are the contracts between the three parts of the system. Each part has one
owner (see `AGENTS.md`), but these interfaces belong to the whole team: **change
them only after all three of you agree, in a pull request that edits this file
first.** Code that crosses a boundary must follow this file exactly. When the
code and this file disagree, this file wins and the code is the bug.

Two contracts are also code, so nobody retypes them:

- `src/neurawave/labels.py`: label strings and model classes (section 2)
- `src/neurawave/messages.py`: MQTT topics, builders and `validate()` (section 5)

Always import these modules. Never copy their strings or field names.

```
  ESP32 receiver ──USB serial──▶ room gateway (Python) ──MQTT──▶ server (Flask + SQLite) ──HTTP/SSE──▶ browser
   [Areeb]         frame v1       [Abdul: nw-gateway]   sec. 5     [Asjad: nw-server]
                                       ▲
           recordings (sec. 3) ──▶ training (Abdul) ──▶ model artifact (sec. 4)
           [Areeb: nw-record]
```

---

## 1. Fixed signal parameters

| Parameter | Value | Where it is set |
|---|---|---|
| Serial frame format | v1, `shared/frame_spec.md` | firmware `nw_frame`, `neurawave.frame` |
| Subcarriers kept | 52: −26..−1 and 1..26, pilots included | `neurawave.subcarriers` |
| Amplitude only | Phase is not used (ESP32 phase has random offsets) | — |
| CSI scaling | `manu_scale = true`, `shift = 2`; identical for every recording | firmware `csi_init()` |
| Packet rate | 100 per second | firmware Kconfig `NW_PING_HZ` / transmitter |
| Window | 200 packets (2 s), new window every 25 packets (0.25 s) | `neurawave.windows` |
| Cleaning chain | Hampel (half-window 5, 3σ) → divide by empty-room baseline → moving average (5) | `neurawave.preprocess.clean()` |

Training and the live gateway must both call `preprocess.clean()` with the same
parameters. Never re-implement the cleaning chain.

## 2. Labels and classes (`neurawave.labels`)

**Model classes**, always in this order: `empty`, `enter_leave`, `walk_stand`,
`sit_stand`, `fall`, `fall_like`.

**Recording labels** are finer than classes, so the class set can change later
without recording again:

| Recording label | Class | Occupied |
|---|---|---|
| `empty` | `empty` | no |
| `enter`, `leave` | `enter_leave` | yes |
| `walk`, `stand_still` | `walk_stand` | yes |
| `sit_down`, `stand_up` | `sit_stand` | yes |
| `sit_still` | not mapped yet (open decision D1) | yes |
| `fall_forward`, `fall_backward`, `fall_sideways`, `fall_seated` | `fall` | yes |
| `sit_quick`, `bend_pick_up`, `drop_object` | `fall_like` | yes |

Use `labels.to_class(label)` and `labels.is_occupied(label)`. Windows whose label
maps to `None` are left out of 6-class training but are used for occupancy
(occupied/vacant) training.

## 3. Recording sessions (written by `nw-record`, read by training)

### 3.1 Layout

```
data/sessions/<session_id>/
    raw.nwraw        serial byte stream exactly as received (frame v1 + board log text)
    session.json     manifest, below
```

`session_id` = `<room>-<YYYYMMDD>-<subject>-<NN>`, for example `A-20261215-S01-03`.
For empty-room sessions with nobody present, subject is `S00`.
The empty-room **baseline** recorded at the start of each day is
`<room>-<YYYYMMDD>-baseline`.

### 3.2 `session.json`

```json
{
  "format": "nw-session/1",
  "session_id": "A-20261215-S01-03",
  "room": "A",
  "subject": "S-01",
  "date": "2026-12-15",
  "link_mode": "pair",
  "is_baseline": false,
  "baseline_session": "A-20261215-baseline",
  "receiver": {"node_id": 1, "chip": "esp32s3", "channel": 6, "firmware": "csi_rx_pair"},
  "placement": {"height_m": 1.0, "distance_m": 2.5, "notes": ""},
  "protocol": "occupancy_v1",
  "started_at": "2026-12-15T10:02:11+05:00",
  "duration_s": 312.4,
  "frames": 31190,
  "lost": 12,
  "segments": [
    {"label": "empty", "start_s": 0.0, "end_s": 60.0},
    {"label": "enter", "start_s": 61.5, "end_s": 64.0}
  ],
  "notes": ""
}
```

Rules:

- `link_mode` is `"pair"` (our transmitter, valid for the dataset) or `"router"`
  (router mode, pipeline development only, never used for reported results).
- `subject` is an anonymous code `S-01`, `S-02`, `S-03`, or `null` for nobody
  present. The mapping from codes to names is kept offline by Areeb and is
  **never** committed (SRS PRI-2).
- `segments[].start_s` and `end_s` are **seconds since the first CSI frame in
  `raw.nwraw`, on the receiver's clock** (`timestamp_us`, unwrapped). They are not
  wall-clock times. Time not covered by a segment is a transition: ignore it.
- Every segment label is a recording label from section 2.
- Segments do not overlap and are in time order.

### 3.3 Reading sessions (`neurawave.sessions`, owned by Areeb)

```python
from neurawave.sessions import load_session, iter_sessions, read_amplitude

s = load_session("data/sessions/A-20261215-S01-03")    # -> Session (validated)
s.session_id, s.room, s.subject, s.date, s.link_mode, s.is_baseline, s.baseline_session
s.segments            # list[Segment(label: str, start_s: float, end_s: float)]
t, amp = read_amplitude(s)
# t:   (n,) float64, seconds since the first frame (receiver clock, unwrapped)
# amp: (n, 52) float32, raw amplitude before cleaning
for s in iter_sessions("data/sessions"): ...
```

Router mode (development only): the router's replies come in two channel shapes,
so `read_amplitude` keeps one. Pass the day's baseline so every session keeps the
same shape as its baseline, and use `ShapeFollower` live so the gateway makes the
same choice as training:

```python
baseline = Baseline.fit(read_amplitude(load_session(baseline_dir))[1])
t, amp = read_amplitude(s, reference=baseline.reference)   # router: t may have gaps
follower = ShapeFollower(baseline.reference)                 # gateway, router mode only
if follower.accept(amp_row): ...                             # False during 2 s warm-up
```

### 3.4 Turning sessions into windows (owned by Abdul)

1. Load the day's baseline session and fit `preprocess.Baseline` on its amplitude.
2. `resample_uniform()` to 100 Hz, then `clean(amp, baseline)`.
3. `sliding_windows(x, 200, 25)`.
4. A window takes a segment's label if at least 80% of its time lies inside that
   one segment. Otherwise it is dropped.
5. Every window keeps its `session_id`, `subject` and `room`, so splits can group
   by them.

**Splits are always by session, never by window**: windows from one session go to
exactly one of train, validation or test. SRS split: sessions 60/20/20, plus a
leave-one-subject-out test.

## 4. Model artifacts (written by training, loaded by `nw-gateway`)

```
models/<model_id>/            (gitignored; share through the team Drive folder)
    model.keras | model.joblib
    meta.json
```

`model_id` = `<kind>-<target>-<YYYYMMDD>-<NN>`, for example `rf-occupancy-20261218-01`.

```json
{
  "format": "nw-model/1",
  "model_id": "rf-occupancy-20261218-01",
  "kind": "rf",
  "target": "occupancy",
  "classes": ["vacant", "occupied"],
  "input": "features:stat_fft_v1",
  "window": 200, "hop": 25, "rate_hz": 100, "n_subcarriers": 52,
  "preprocess": {"hampel_half_window": 5, "smooth": 5, "baseline": true},
  "room": "A",
  "trained_on": ["A-20261215-S01-01", "A-20261215-S02-01"],
  "metrics": {"split": "session", "accuracy": 0.0, "macro_f1": 0.0},
  "created_at": "2026-12-18T16:40:00+05:00"
}
```

- `kind`: `rf`, `svm`, `knn` or `cnn_lstm`.
- `target`: `occupancy` (classes `vacant`, `occupied`) or `activity` (classes =
  `labels.CLASSES`, or a stated subset).
- `input`: `features:<feature_set>` for classical models or `raw` for windowed
  amplitude `(200, 52)`.
- `metrics` must be copied from a real evaluation run (`reports/results/<run_id>/`).

## 5. MQTT: gateway → server (`neurawave.messages`)

- Broker: Mosquitto on the server machine, `localhost:1883`, no TLS for the 30%
  milestone. The SRS target (TLS on 8883) comes in FYP-II.
- Site id: `lab`. Room ids: `A` (home bathroom set-up), `B` (hospital washroom).
- Topics: `nw/<site>/<room>/state`, `nw/<site>/<room>/event`, `nw/<site>/<room>/health`.
  Build them with `messages.topic()`.
- Payloads: UTF-8 JSON from `messages.state()`, `messages.event()`,
  `messages.health()`, encoded with `messages.encode()`. Every payload has
  `"v": 1`, `"room"` and `"ts"` (Unix seconds, float, gateway clock).
- QoS and retain: `messages.PUBLISH_OPTIONS`, i.e. state QoS 1 retained, event QoS 1,
  health QoS 0.
- The server calls `messages.validate(kind, payload)` on everything it receives,
  logs and drops anything invalid, and never crashes on bad input.

### 5.1 state

Published on every change of occupancy or activity, and at least every 5 s.

```json
{"v": 1, "room": "A", "ts": 1765790531.212, "occupancy": "occupied",
 "activity": "walk_stand", "confidence": 0.91, "since": 1765790502.0,
 "model_id": "rf-occupancy-20261218-01", "gateway_id": "gw-areeb-laptop"}
```

`since` is when the current `occupancy` began. An occupancy-only model reports
`activity` as `empty` when vacant and `walk_stand` when occupied.

### 5.2 health

Published every 2 s for each room the gateway serves, including when the
receiver is unplugged (`receiver_online: false`, `packet_rate: 0`).

```json
{"v": 1, "room": "A", "ts": 1765790531.5, "gateway_id": "gw-areeb-laptop",
 "receiver_online": true, "packet_rate": 100.0, "loss_ratio": 0.0,
 "rssi": -54, "channel": 6, "crc_errors": 0, "last_frame_ts": 1765790531.49}
```

### 5.3 event

| `type` | `data` | When |
|---|---|---|
| `occupancy_changed` | `{"from": "vacant", "to": "occupied"}` | Occupancy flips after the 3 s hold |
| `visit_ended` | `{"start": ts, "end": ts, "duration_s": s}` | Occupied → vacant |
| `possible_fall` | `{"confidence": c, "model_id": m}` | Fall result not confirmed (stretch) |
| `fall_detected` | `{"confidence": c, "model_id": m}` | Fall confirmed by 1 s stillness (stretch) |

`event_id` is a UUID4 made by the gateway; the server stores each `event_id` once.

### 5.4 Server rules

- **Offline (M18, REL-8):** a room is `Offline` if no `health` message arrived in
  `messages.OFFLINE_AFTER_S` (10 s), or the last one had `receiver_online: false`.
  An Offline room is **never** shown as Vacant.
- **Not ready:** a configured room that has never sent a `state` message.
- A `state` message older than the room's last `state` (by `ts`) is ignored.

## 6. Ports and processes

| Process | Command | Port |
|---|---|---|
| MQTT broker | `mosquitto` | 1883 |
| Server and dashboard | `uv run nw-server run` | http://127.0.0.1:8000 |
| Room gateway | `uv run nw-gateway --room A --port <serial> --model models/<id>` | — |
| Live CSI viewer | `uv run nw-live --port <serial>` | http://127.0.0.1:8050 |

Only one program can open a serial port at a time: stop `nw-live` or
`nw-capture` before starting `nw-gateway` on the same board.

## 7. Data that never leaves the gateway

Raw CSI (frames, amplitude, windows) stays on the gateway machine (SRS PRI-3).
The server receives only the messages in section 5. The dashboard's raw-signal
view therefore links to the gateway's `nw-live` page instead of copying CSI to
the server.
