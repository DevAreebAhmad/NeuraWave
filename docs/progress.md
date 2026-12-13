# NeuraWave progress log

The running record of what has been done, what was found, and what is next.
Update it whenever something is finished or decided (newest entries at the top
of each section). A new chat or a new teammate should be able to resume from
this file plus `AGENTS.md`.

Last updated: 2026-12-13.

## Status at a glance

| Area | State |
|---|---|
| Live CSI from one ESP32-S3 (router mode) | Working; packet-loss test done (47 + 23 min, busy router): 98.5–98.9% of 100/s delivered, 0 serial loss |
| Transmitter/receiver pair firmware | Not started (needs more boards) |
| Signal pipeline (M2) | Done and tested |
| Recording tool, sessions format | Done (A2, A3); used on the board: Room A, 2 baselines + 4 sessions, router mode |
| ML (M3–M7) | All merged (PRs #2–#7): public-data models, gateway replaying into the dashboard, fall confirmation, session dataset. Occupancy on router data: not reportable (see below) |
| Server and dashboard (M8–M12) | C1–C7 done: sign-in and roles, MQTT ingest, live Overview, room detail, history + CSV, fake gateway (merged, PR #1) |
| Team context and task files | Done: `AGENTS.md`, `docs/interfaces.md`, `docs/tasks/` |
| GitHub remote | https://github.com/DevAreebAhmad/NeuraWave (public) |

Tests: 181 passing (1 more skipped without TensorFlow) (`uv run pytest`).

## Done

### 2026-12-13 (night): occupancy RF with clean negatives (Abdul) - development data
- All 6 room A sessions (router mode). Per Areeb, A-20261213-baseline, S01-01
  and S01-02 had a second person asleep in the room: `--not-vacant
  A-20261213-S01-01,A-20261213-S01-02` drops their `empty` windows, so the only
  negatives are the clean empty segments of A-20261212-S01-01 and
  A-20261213-S00-01 (470 windows against 5972 occupied).
- Run `reports/results/20261213-2351-rf-roomA-router/` (ROUTER-MODE DATA, not
  a result; no occupancy accuracy goes in the report or the slides).
  Leave-one-session-out still recognises 0 of 470 empty-room windows: the
  finding from the first run stands, and 2 minutes of empty room are too few.
- Demo model: `models/rf-occupancy-20261213-02` (trained on all sessions with
  the clean negatives). Replay of A-20261212-S01-01 (in-sample, pipeline demo
  only): vacant at about 64 s during the empty segment, occupied again at 141 s.

### 2026-12-13: Room A recordings and packet-loss test (Areeb)
- Firmware: the router-mode ping no longer waits for each reply
  (`timeout_ms = interval`). A busy router (pearl10, RTT ~250 ms) cut the rate
  to 1/RTT (~5/s); now ~100/s. Late replies still give CSI.
- Packet loss (SRS PER-5), `scripts/link_report.py`, output in
  `reports/results/link-20261212/`: 47.2 min and 23.3 min on a busy hostel
  router (pearl10, ch 11): 98.5% and 98.9% of the nominal 100/s delivered,
  0 frames lost on the serial link, 0 CRC errors, longest gap 1.1 s; the
  per-second rate is uneven (17–25% of seconds below 90/s). Not one full hour.
- Room A = Areeb's hostel room, board taped to the wall, router pearl14
  (outside the room, ch 11, single channel shape, ~100/s). Sessions:
  A-20261212-baseline, A-20261212-S01-01, A-20261213-baseline,
  A-20261213-S01-01, A-20261213-S01-02, A-20261213-S00-01 (all router mode).
  **A second person was asleep in the room** in A-20261213-baseline,
  -S01-01 and -S01-02 (noted in each session.json): their `empty` segments
  are not vacant. Enter/leave were recorded alone, so those segments include
  time outside the room.
- Retrained Abdul's RF (leave-one-session-out) on all sessions without those
  `empty` segments: still 0 of 470 vacant windows recognised; too little real
  empty-room data in router mode. Occupancy accuracy is not reported.

### 2026-12-13: B6 review fixes, PR #5 (Abdul)
Areeb's review (train/serve skew) addressed point by point:
1. Router mode: the gateway follows one shape with `sessions.ShapeFollower`
   (reference = the baseline) when `meta.json` says `link_mode: router`;
   training records `link_mode` in `meta.json`.
2. and 3. One pipeline for training and live: `windows.CleanWindower`
   resamples to 100 Hz on the receiver clock, cleans with `preprocess.clean()`
   in blocks with enough margin (15 frames, at least the 12 the filters need;
   0.15 s look-ahead) that every row is final, then cuts 200/25 windows. Tests show its windows equal batch
   `resample_uniform` + whole-recording `clean` + `sliding_windows` (max
   difference 1e-7), including on a replay through the gateway. `model.py`
   checks `rate_hz == 100`.
4. `--fast` is refused unless `--dry-run` (messages printed, never published).
5. `on_disconnect` resets the windower, the shape follower, the receiver clock
   and the votes (`OccupancyTracker.reset_votes()`).
6. Latency: bounded deque (last 1000 windows), rolling summary logged every 60 s.
7. `neurawave.health.HealthTracker` replaces the interim tracker; CRC errors
   via `on_crc_errors()`.
8. The first state needs a full vote held for 3 s, like any change, so a
   start-up glitch cannot publish a phantom visit.
9. Merged with main.

### 2026-12-11: `nw-record`, A3 (Areeb)
- Guided recording: 5 s link check (>= 90/s, <= 5% loss), protocol steps from
  `protocols/*.json` (timed, repeated, optional start delay), Space/r/s/q keys,
  Ctrl+C saves. Key presses are mapped from the host clock to the receiver
  clock using the least-delayed frame of the last 2 s (within 5 ms in tests).
- Protocols: `occupancy_v1` (as in task A3), `baseline_v1` (60 s, 10 s delay
  to leave the room). Refuses names as subjects, a missing day baseline, and a
  second baseline; validates the manifest with `load_session` before exiting.
- `--sim` for trying it without hardware (saved as router mode and marked
  SIMULATED). Not yet run on the real board.

### 2026-12-13: first occupancy RF on Areeb's router recordings (Abdul) - development data
- `nw-train-baselines --dataset sessions --room A --models rf --allow-router`
  on A-20261212-S01-01 and A-20261213-S01-01 (router mode, one subject),
  enter/leave dropped, leave-one-session-out. Run
  `reports/results/20261213-1016-rf-roomA-router/` (ROUTER-MODE DATA, not a result).
- It does not work yet: 82.3% accuracy only because 90% of windows are
  occupied; macro F1 0.451, and **0 of 472 empty-room windows** were called
  vacant on the other day, while 331 occupied windows were called vacant.
- Why: a person sitting or standing still moves the signal less than the empty
  room's own noise (motion index median: empty 2.5-3.3%, sit_still 1.6-2.7%,
  stand_still 2.2-2.3%, walk 7.8-8.4%), and the baseline-normalised level
  is not consistent across days. With one router link, "empty" and "someone
  still" are not separable from these features. Only 60 s of empty room per
  session also leaves 472 vacant windows against 4066 occupied.
- Next: more empty-room data (the morning empty session), pair mode, and an
  occupancy rule driven by entering/leaving movement rather than per-window
  presence.
- Replay of A-20261213-S01-01 through `nw-gateway --fast --dry-run` with this
  model: valid state/event/health messages, visits published, processing
  latency median 26 ms per window (+150 ms cleaning look-ahead).

### 2026-12-13: B5 dataset from our recordings, on the real `sessions` (Abdul)
- `ml/dataset.py`: `build_dataset(root, room=, target=, link_mode=)` ->
  `WindowDataset` per interfaces 3.4. Windows come from `windows.CleanWindower`
  (the gateway's pipeline), sessions are read with
  `read_amplitude(session, reference=baseline.reference)` so router sessions
  follow the baseline's shape like `ShapeFollower` live, and labels use window
  start times (a router stream need not start at 0). `session_baseline()` is
  shared with `nw-gateway --baseline`.
- `nw-train-baselines` / `nw-train-cnn-lstm --dataset sessions --room A
  [--target activity] [--allow-router]`: session-wise 60/20/20 (CNN-LSTM early
  stopping on the validation sessions) and leave-one-subject-out, in which the
  empty-room sessions (no subject) always stay in training and are never a
  held-out "subject". Router-mode data is refused without `--allow-router`;
  with it, reports say "ROUTER-MODE DATA" and the dataset name ends in
  `-router`. `meta.json` records `link_mode`.
- Occupancy drops `enter`/`leave` windows (those segments include time outside
  the room). With fewer than 5 sessions, 60/20/20 cannot give every part a
  session, so training uses leave-one-session-out instead.
- Tests now use Areeb's `neurawave.sessions`; the stand-in is deleted. New:
  training windows equal the gateway's live windows on the same recording.
- **For recording (Areeb):** a segment shorter than 1.6 s never labels a window
  (80% of 2 s). Keep `enter`/`leave` (and every labelled action) at least
  2.5 s long, or the `enter_leave` class gets no training data. A room needs
  about 10+ sessions for the 60/20/20 split to mean anything.

### 2026-12-09: B7 fall confirmation, offline on the public data (Abdul)
- `ml/fall_confirm.py`: `FallConfirmer` (streaming M7 rule: confidence >= 0.70
  and majority of 3 windows start a check; still in the next 1 s ->
  `fall_detected`, else `possible_fall`), `stillness()`, and `nw-fall-confirm`
  (RF out-of-fold probabilities, threshold chosen on training folds to keep 90%
  of training falls). Run `reports/results/20261209-2142-fall_confirm-lixb123/`.
- Adapted to the public data: clips are separate 2 s recordings at least 4 s
  apart, so the 3-window majority cannot be tested and "the following 1 s" is
  the last 1 s of the clip. `motion_index` is unusable there (see B2), so
  stillness is the mean per-subcarrier std over that second.
- Result (public data): the 0.70 confidence gate cuts fall sensitivity from
  33-36% to 3-6%, because the RF is rarely that sure on an unseen room or
  person. The stillness check changes almost nothing (all non-falls: 6.9% ->
  6.4% false alarms leave-one-room-out, no change on fall-like actions):
  falls end about as still as `bend` and `lie_down`, which are exactly the
  false alarms.
- Decision: the gateway does **not** publish `fall_detected` / `possible_fall`
  yet (task B7: only after it works offline). Revisit with our continuous
  recordings, where the 3-window majority and a real following second exist.

### 2026-12-09: B6 `nw-gateway` (Abdul)
- `src/neurawave/gateway/`: `model.py` (loads `models/<id>` per `meta.json`,
  cleans each window as in training, features or raw), `occupancy.py` (majority
  of 3 windows, 3 s hold, `visit_ended`), `runner.py` (`nw-gateway`: serial or
  `--file` replay, `--fast` on the receiver clock; MQTT via `messages` only;
  health every 2 s; state on change and every 5 s; serial retry every 2 s;
  paho reconnects and queues). Latency per window is logged.
- Until Areeb's `neurawave.health` lands, an interim tracker with the same
  interface (task A6) is used and a warning is logged; delete it then.
  `--baseline <session folder>` needs `neurawave.sessions`; meanwhile a `.npz`
  from `Baseline.save` works.
- Tests (fake MQTT client, no broker): a simulated 12 s empty / 15 s walking /
  12 s empty replay gives vacant->occupied, occupied->vacant and one
  `visit_ended` (16.5 s), every message valid on its topic with the contract
  QoS/retain. Processing latency in the replay: median 4.6 ms per window. The
  simulator is for development only; these are not results.
- Known delay by design: occupancy is published about 3.5 s after a change (3 s
  hold plus smoothing), and a visit's end reads about 2 s late because the last
  2 s window still contains the movement.
- Still to do for Dec 19: a real occupancy model (needs B5 and recordings) and a
  replay through Mosquitto into Asjad's dashboard.

### 2026-12-10: `neurawave.health` (A6) and `ShapeFollower` (Areeb)
- `health.HealthTracker`: packet rate over 1 s, loss over the last 10 s (an old
  outage does not linger), RSSI/channel of the last frame, CRC errors via
  `on_crc_errors(total)`, offline after a disconnect or 3 s without frames;
  thread-safe. Replaces the gateway's interim tracker.
- `sessions.ShapeFollower` (live) and `read_amplitude(s, reference=...)`
  (training) keep the router shape closest to the day's baseline, so baseline,
  sessions and the live gateway follow the same shape (gateway review item 1).

### 2026-12-10: `neurawave.sessions`, A2 (Areeb)
- `load_session` validates session.json against interfaces 3.2 (format, id
  pattern vs folder, room/date/subject/baseline consistency, labels, ordered
  non-overlapping segments); `iter_sessions`; `read_amplitude`;
  `write_synthetic_session` for tests. Same API as Abdul's stand-in; his branch
  passes all tests with the real module.
- Router mode: `read_amplitude` keeps the main channel shape only when two
  shapes are really present (separation score: real router capture 114,
  simulator and one-shape data at most 2.4; threshold 10).
- Merged Abdul's PRs #2–#4 (B1–B4) with review follow-ups (see PR comments).
  PR #5 (gateway) needs changes: live input is not prepared like training
  (router shapes, resampling, per-window cleaning).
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

### 2026-12-09: B4 first CNN-LSTM on the public data (Abdul)
- `ml/cnn_lstm.py`, `nw-train-cnn-lstm`: Conv1D(64,5)-BN-ReLU-MaxPool x2,
  LSTM(64), Dropout(0.3), softmax. Class-weighted loss, early stopping
  (patience 6) and best-checkpoint on a validation set split off the training
  groups by `capture_group`, Gaussian noise and +-10% time-warp augmentation,
  seed 0. Same splits and `evaluate.py` as B3. Training resumes after an
  interruption (`--time-budget`).
- `pyproject.toml`: `dl` extra pins `keras<3.4`, because the lock had resolved
  Keras 3.16, which calls NumPy-2-only APIs and fails on our NumPy 1.26.
- Run `reports/results/20261209-2117-cnn_lstm-lixb123/`; all four models in
  `reports/results/20261209-2117-comparison-lixb123/summary.md`. Public data:

  | Model | Split | Accuracy | Macro F1 | Fall sensitivity | False alarms (fall-like) |
  |---|---|---|---|---|---|
  | CNN-LSTM | leave-one-room-out | 46.8% | 0.421 | 42.9% | 52.8% |
  | CNN-LSTM | leave-one-participant-out | 75.9% | 0.469 | 4.7% | 5.9% |

- Finding: the first CNN-LSTM does not beat Random Forest across rooms or
  people. It stops after 9-21 epochs because validation loss (on other capture
  groups) rises almost at once: it fits the training rooms and people, not falls
  in general. On leave-one-participant-out it predicts nearly everything as
  non-fall. Hyperparameters were not tuned on test folds; any tuning must use
  the validation groups only. Next: per-window normalisation and stronger
  regularisation, then pretrain on public data and fine-tune per room on ours.
- Review (2026-12-10): do not report these CNN-LSTM numbers yet. Validation
  groups take far more than 20% of training data in some folds, and early
  stopping uses the unweighted validation loss. Fix both, then re-run.

### 2026-12-09: B3 classical baselines on the public data (Abdul)
- `nw-train-baselines`: RF, SVM (RBF, standardised), KNN (k=5, standardised),
  balanced class weights where supported, fixed hyperparameters (no tuning).
  `ml/evaluate.py`: metrics, fall sensitivity, false-alarm rate on fall-like
  actions, leave-one-group-out predictions, session 60/20/20 split for B5,
  run reports. Runs: `reports/results/20261209-2032-{rf,svm,knn}-lixb123/`.
- Public dataset results (fall vs non-fall, 2011 windows, 429 falls):

  | Model | Split | Accuracy | Macro F1 | Fall sensitivity | False alarms (fall-like) |
  |---|---|---|---|---|---|
  | RF | leave-one-room-out | 80.4% | 0.649 | 32.9% | 7.4% |
  | RF | leave-one-participant-out | 82.2% | 0.676 | 35.2% | 7.4% |
  | SVM | leave-one-room-out | 49.0% | 0.456 | 55.7% | 53.5% |
  | SVM | leave-one-participant-out | 56.6% | 0.506 | 50.6% | 39.8% |
  | KNN | leave-one-room-out | 70.1% | 0.593 | 43.6% | 31.3% |
  | KNN | leave-one-participant-out | 70.1% | 0.610 | 51.0% | 37.6% |

- Finding: hand-crafted features do not carry over to an unseen room or person
  (fall sensitivity 33-56%, far below BO-2's 85%). Caveat from review: in this
  dataset room and person are confounded (one participant dominates two of the
  three rooms) and folds are very uneven, so these splits cannot separate a
  room effect from a person effect. Consistent with, but not evidence for, SRS
  CON-1. RF figures vary by about 0.5 points between machines (under review).

### 2026-12-09: B2 M3 features (Abdul)
- `features.extract_features` (`FEATURE_SET = "stat_fft_v1"`): per subcarrier
  mean, variance, MAD, skewness, kurtosis, FFT band energy (0-1, 1-3, 3-6, 6-12,
  12-25 Hz, mean removed) and spectral entropy, plus the window's
  `motion_index`: 573 features. `feature_names()` gives matching names
  (`sc-26_mean` ... `motion_index`). `cached_features()` caches to
  `data/cache/<key>-stat_fft_v1.npz`, keyed by a SHA-256 of the input.
- Public data: 2011 windows in 1.8 s, 0.16 s from cache, all finite.
- Finding: the public data is normalised around 0, so `motion_index` reads
  2,000-30,000% there and carries no meaning. Baselines on the public data drop
  that column; it stays for our own cleaned data.

### 2026-12-09: B1 public dataset loader (Abdul)
- `neurawave.ml.public_data.load_lixb123()` returns `PublicData` (X, y, action,
  participant, room, session, capture_group). Rows are aligned by
  `records.csv` `array_index` (checked, not assumed) and `binary_label` is
  checked against `y`. Loaded with `allow_pickle=False`.
- Checked on the real data: X (2011, 200, 52) float32, 429 falls, 3 participants,
  3 rooms. Tests in `tests/test_public_data.py` (real-data test skips when the
  file is absent).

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
