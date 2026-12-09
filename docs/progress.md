# NeuraWave progress log

The running record of what has been done, what was found, and what is next.
Update it whenever something is finished or decided (newest entries at the top
of each section). A new chat or a new teammate should be able to resume from
this file plus `AGENTS.md`.

Last updated: 2026-12-05.

## Status at a glance

| Area | State |
|---|---|
| Live CSI from one ESP32-S3 (router mode) | Working: 100 packets/s, 0% loss |
| Transmitter/receiver pair firmware | Not started (needs more boards) |
| Signal pipeline (M2) | Done and tested |
| Recording tool, sessions format | Specified in `docs/interfaces.md`, not built |
| ML (M3–M7) | Motion index only; public dataset downloaded |
| Server and dashboard (M8–M12) | Not started |
| Team context and task files | Done: `AGENTS.md`, `docs/interfaces.md`, `docs/tasks/` |
| GitHub remote | Not created yet (local repo only) |

Tests: 70 passing (`uv run pytest`).

## Done

### 2026-12-09: B5 dataset from our recordings, built ahead of `sessions` (Abdul)
- `ml/dataset.py`: `build_dataset(root, room=, target=, link_mode=)` ->
  `WindowDataset`, following interfaces 3.4 exactly (baseline -> resample ->
  clean -> 200/25 windows -> 80% label rule -> group columns).
  `session_baseline()` is shared with `nw-gateway --baseline`, so training and
  live use the same baseline.
- `nw-train-baselines` / `nw-train-cnn-lstm --dataset sessions --room A
  [--target activity] [--allow-router]`: session-wise 60/20/20 (CNN-LSTM early
  stopping on the validation sessions) and leave-one-subject-out. Router-mode
  data is refused without `--allow-router`; with it, reports are marked
  "ROUTER-MODE DATA" and the dataset name ends in `-router`.
- Built against interfaces 3.3 because `neurawave.sessions` (due Dec 9) is not
  merged. Tests use `tests/fake_sessions.py`, a stand-in written from task A2;
  they switch to the real module automatically when it exists. Delete the
  stand-in then and check the tests still pass.
- End-to-end test: synthetic sessions -> RF occupancy model -> `nw-gateway`
  with the baseline loaded from its session folder -> replay of a recorded
  session gives vacant->occupied->vacant and `visit_ended`.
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
  (fall sensitivity 33-56%, far below BO-2's 85%). A leaky random split (a
  diagnostic only, not a result) gives about 90%, so the features hold signal;
  the gap is domain shift, which is what the dataset's paper studies. This
  supports SRS CON-1 (one model per room, trained on that room) and is the
  baseline the CNN-LSTM (B4) has to beat.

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
