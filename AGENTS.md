# NeuraWave: context for every contributor and coding agent

Read this whole file before changing anything. Then read `docs/interfaces.md` and
your own task file in `docs/tasks/`. If something you are asked to do conflicts
with this file, stop and say so instead of guessing.

## 1. The project

NeuraWave is a Final Year Project at COMSATS University Islamabad (BS Computer
Science 2023–2027). Supervisor Dr. Inayat ur Rehman, co-supervisor Dr. Rashid
Mukhtar. The requirements are in **SRS v3.4** (the team has the PDF; section
numbers below refer to it).

**What it does:** detects falls and washroom occupancy from the ordinary Wi-Fi
signal in a room, with no camera, microphone or wearable. A pair of ESP32 boards
measures Channel State Information (CSI): how each of 52 Wi-Fi subcarriers
arrives, about 100 times a second. A human body changes that signal. A model on
a room gateway classifies 2-second windows of it; a server shows every washroom
on a dashboard and escalates falls to staff and family.

**Two deployment profiles:** Home (family caregivers, phone alerts) and Hospital
(nursing station watching up to 8 washrooms). Only washrooms are monitored.

**Key SRS targets** (Table 1.1):

| Target | Value |
|---|---|
| Occupancy accuracy on held-out sessions | ≥ 90% per room (BO-1) |
| Fall sensitivity, four fall types | ≥ 85% (BO-2) |
| False fall alerts | ≤ 1 per room per 8 h (BO-11) |
| Fall shown on dashboard / on phone | ≤ 3 s / ≤ 8 s (BO-3) |
| Packet rate and loss | 100/s, ≤ 5% loss (PER-5) |
| Classification latency | ≤ 2 s (PER-1) |
| Hardware for two rooms | < 25,000 PKR (BO-8) |

**Privacy rules that shape the code:** no images, audio or identity anywhere
(PRI-1, PRI-2); raw CSI never leaves the gateway machine (PRI-3); everything
except phone push works offline (REL-7).

The SRS has 20 modules (M1–M20). This repository currently targets the **30%
milestone** (section 8).

## 2. Team and ownership

| Person | Area | Modules | Owns these paths |
|---|---|---|---|
| **Areeb** (FA23-BCS-017) | Hardware, firmware, signal, recording, integration | M1, M2, M14, M16, M17, M18 | `firmware/`, `shared/`, `src/neurawave/{frame,subcarriers,preprocess,sources,sessions,health}.py`, `src/neurawave/tools/{capture,live,record}*`, `protocols/` |
| **Abdul** (FA23-BCS-008) | Machine learning and the room gateway | M3, M4, M5, M6, M7, M13 | `src/neurawave/{features,windows}.py`, `src/neurawave/ml/`, `src/neurawave/gateway/`, `reports/` |
| **Asjad** (FA23-BCS-020) | Server, dashboard, users | M8, M9, M10, M11, M12, M15 | `src/neurawave/server/` (including templates and static files) |
| **Everyone** (change only by agreement) | Contracts | — | `AGENTS.md`, `CLAUDE.md`, `docs/interfaces.md`, `src/neurawave/{labels,messages}.py`, `pyproject.toml` |

Rules:

- Change files in your own paths freely. To change someone else's file, ask
  them, or open a pull request and have them review it.
- To change a contract, edit `docs/interfaces.md` first in a pull request that
  all three approve, then the code.
- `pyproject.toml`: anyone may add a dependency, but say why in the pull request,
  and never add one that needs NumPy 2 or Python other than 3.11.

## 3. Architecture

```
 Room (washroom)                    Gateway machine (laptop / RPi 4)          Server machine
 ┌──────────────────────────┐       ┌───────────────────────────────┐        ┌──────────────────────────────┐
 │ ESP32-S3 transmitter      │ Wi-Fi │ nw-gateway (Abdul)            │  MQTT  │ Mosquitto broker :1883        │
 │   100 packets/s ───────▶  │       │  serial → frames (frame.py)   │ ─────▶ │ nw-server (Asjad) :8000       │
 │ ESP32-S3 receiver ──USB───┼──────▶│  amplitude (subcarriers.py)   │ state  │  validate → SQLite            │
 │   CSI → binary frames     │       │  clean (preprocess.py)        │ event  │  Washroom Overview (SSE)      │
 └──────────────────────────┘       │  windows → model → rules      │ health │  sign-in, roles, history      │
                                    │  health (health.py, Areeb)    │        └──────────────────────────────┘
                                    │ nw-live: raw signal view      │
                                    └───────────────────────────────┘
 Offline: nw-record (Areeb) → data/sessions → training (Abdul) → models/<id> → nw-gateway
```

In a home, gateway and server may run on the same laptop.

## 4. Decisions already made (do not change without the team)

1. **Hardware is ESP32-S3** (the team's board: ESP32-S3, 8 MB PSRAM, native USB,
   appears as `/dev/ttyACM0` on Linux or `COMx` on Windows). The SRS still says
   ESP32-WROOM-32; it will be updated. The firmware supports both chips.
2. **Serial frame format v1** (`shared/frame_spec.md`): magic `0x4E570001`,
   sequence number, CRC-16. Do not change it.
3. **52 subcarriers, pilots included.** Amplitude only.
4. **CSI scaling `shift = 2`**, fixed for every recording, so sessions are comparable.
5. **Windows: 200 packets every 25** at 100 Hz.
6. **Six classes** in `labels.CLASSES`, fine-grained recording labels in
   `labels.RECORDING_LABELS`.
7. **One model per room**, trained or fine-tuned on that room's recordings (SRS CON-1).
8. **Router mode is for development only.** With one board, the receiver pings
   the Wi-Fi router and measures CSI on the replies. The router's replies arrive
   in two alternating channel shapes (probably antenna switching), which looks
   like constant motion: an empty room reads 29% on the motion index instead of
   about 5%. `preprocess.ShapeSplitter` follows one shape as a workaround. **Data
   recorded in router mode is never used for the dataset or reported results.**
   The dataset is recorded with our own transmitter/receiver pair (`link_mode: "pair"`).
9. **Stack:** Python 3.11 only, NumPy < 2, SciPy, scikit-learn 1.4, TensorFlow /
   Keras 2.16 (CNN-LSTM), Flask 3.x, SQLite (Python's `sqlite3`), paho-mqtt 2.x,
   Eclipse Mosquitto, ESP-IDF 5.1.7 for firmware. Package manager: `uv`.
10. **No cloud services** in the 30% scope. Firebase / FCM and the Flutter app
    (M19) are FYP-II.

### Open decisions (raise in the team chat; do not decide alone)

- **D1. A class for a person sitting still.** The SRS's six classes have no class
  for someone sitting still on the seat, which is the most common washroom state.
  Recordings label it `sit_still` (not mapped to a class yet). Occupancy models
  already use it as "occupied". Options: map it to `walk_stand` (rename that
  class "present"), or add a seventh class and update the SRS.
- **D2. Exact date of the 30% evaluation** (assumed late December).
- **D3. SRS revision:** ESP32-S3 in OE-1, CON-2 and Table 1.4; M2 FE-4 wording
  (keep 52 subcarriers, pilots included); router-mode finding.

## 5. What exists in the code today

| File | What it does |
|---|---|
| `firmware/components/nw_frame/` | C encoder for frame v1, shared by all receiver firmware |
| `firmware/csi_rx_router/` | Receiver, router mode: pings the gateway at 100 Hz, streams CSI frames over USB |
| `shared/frame_spec.md` | Byte layout of frame v1 and the subcarrier layout |
| `src/neurawave/frame.py` | `CsiFrame`, `encode()`, `FrameDecoder` (resyncs around log text, checks CRC), `LinkStats` (loss from sequence numbers) |
| `src/neurawave/subcarriers.py` | `amplitudes(iq, first_word_invalid)` → `(n, 52)` |
| `src/neurawave/preprocess.py` | `hampel`, `Baseline`, `moving_average`, `clean`, `unwrap_timestamps`, `resample_uniform`, `ShapeSplitter` |
| `src/neurawave/windows.py` | `sliding_windows`, `StreamWindower` (identical output offline and live) |
| `src/neurawave/features.py` | `motion_index(amp)`; Abdul adds the M3 feature set here |
| `src/neurawave/sources.py` | `SerialSource`, `FileSource` (replay `.nwraw`), `Simulator` (synthetic, development only) |
| `src/neurawave/labels.py` | Label and class contract |
| `src/neurawave/messages.py` | MQTT contract: `topic`, `state`, `event`, `health`, `validate` |
| `src/neurawave/tools/capture.py` | `nw-capture`: live link statistics, `.nwraw` recording |
| `src/neurawave/tools/live.py`, `live.html` | `nw-live`: browser view of the live signal at :8050 |
| `scripts/fetch_public_data.py` | Downloads the public fall dataset (section 7) |
| `tests/` | pytest suite, including a host build of the C frame encoder |

Measured on the team's ESP32-S3 in router mode: 100 packets/s, 0% loss over 30 s,
amplitude mean about 26 of 127 with no clipping.

## 6. Working conventions

### Setup

```
# Install uv: https://docs.astral.sh/uv/getting-started/installation/
git clone <repo-url> neurawave && cd neurawave
uv sync --extra ml          # creates .venv with Python 3.11
uv run pytest               # must pass before you start
```

- Windows: serial ports are `COM3` and similar; everything else is the same.
- Mosquitto (needed by Abdul and Asjad): Linux `sudo pacman -S mosquitto` /
  `sudo apt install mosquitto`; Windows installer from mosquitto.org; then run
  `mosquitto -v`.
- ESP-IDF 5.1.7 is needed only for firmware work (Areeb).
- Hardware is not needed for most work: use `--sim`, `FileSource` replays of
  recordings, the public dataset, or a fake gateway.

### Code

- Match the existing style: type hints, `from __future__ import annotations`,
  small modules, docstrings that explain *why* (units, shapes, SRS references),
  not what the next line does. Array shapes in docstrings, e.g. `(n, 52)`.
- Command-line tools are entry points named `nw-<name>` in `pyproject.toml`,
  built with `argparse`, with a usage block in the module docstring.
- Every new module gets tests in `tests/test_<area>.py`. Tests must not need
  hardware, a running broker or the network: use the simulator, small synthetic
  arrays, `FileSource` on a tiny fixture, or Flask's test client.
- Do not reimplement anything listed in section 5. Import it.
- Paths: recordings `data/sessions/`, ad-hoc captures `data/raw/`, public data
  `data/external/`, caches `data/cache/`, server database `data/server/`,
  models `models/`, evaluation output `reports/results/<run_id>/`.
- Never commit: `data/`, `models/`, `.venv/`, `sdkconfig`, `sdkconfig.secrets`,
  `secret.txt`, passwords, or anything that links a subject code to a name.

### Git

- `main` is always working. Work on a branch named `<your-name>/<topic>`, for
  example `abdul/baselines`.
- Small pull requests. Before opening one: `uv run pytest` passes and you have
  rebased on the latest `main`. One teammate reviews; the owner of any file you
  touched outside your paths must approve.
- Commit messages: imperative summary that names the module, e.g.
  `M12: Add history filters and CSV export`.

### Honesty rules for results (the evaluation depends on these)

- Never write a number into a report, model `meta.json`, README or slide unless
  a committed script produced it from real data. Keep the run's output in
  `reports/results/<run_id>/`.
- Simulator output is never a result.
- Router-mode recordings are never a result.
- Report accuracy only on **session-wise** splits (and leave-one-subject-out).
  A random window-level split leaks near-identical windows between train and
  test and inflates accuracy.
- Results on the public dataset are labelled as such and cite it (section 7).
- If something does not work or a target is missed, say so plainly.

## 7. External material

- **Public fall dataset (PG-DQSNet)**: ESP32-S3, about 100 Hz, `X` is
  `(2011, 200, 52)` already-normalised amplitude, `y` fall (1) / non-fall (0),
  429 falls; `records.csv` gives participant, room, session and fine action per
  window. 3 participants, 3 rooms. CC BY 4.0. Get it with
  `uv run python scripts/fetch_public_data.py`. Cite: X. Li et al., "Physics-Guided
  Domain-Quality Selective Learning for Cross-Domain Wi-Fi CSI Fall Recognition,"
  *Electronics* 15(22), 5415, 2026, doi:10.3390/electronics15225415.
- **RuView** (github.com/ruvnet/RuView, MIT): a related ESP32 CSI platform used as
  a reference only. Do not copy code from it. Do not quote its accuracy claims.
- **Espressif esp-csi** (Apache-2.0): our firmware is based on its examples.

## 8. The 30% milestone

### Scope (about 32 of the SRS's 88 features)

| Module | Features in scope | Owner |
|---|---|---|
| M1 Signal acquisition | FE-1 to FE-4 (FE-4 stretch) | Areeb |
| M2 Preprocessing | FE-1 to FE-4 | Areeb |
| M3 Feature extraction | FE-1 to FE-4 | Abdul |
| M4 Model training | FE-1, FE-2 (first CNN-LSTM), FE-4, FE-5 (recording tool: Areeb) | Abdul |
| M5 Real-time inference | FE-1, FE-2, FE-4 | Abdul |
| M6 Occupancy | FE-1, FE-2, FE-3, FE-5 | Abdul |
| M7 Fall detection | FE-1, FE-2 on the public dataset (stretch) | Abdul |
| M8 Dashboard | FE-1, FE-2, FE-3 | Asjad |
| M9 Authentication | FE-1, FE-3 (FE-2, FE-4 if time) | Asjad |
| M12 History | FE-1, FE-2, FE-4 | Asjad |
| M18 Device health | FE-1, FE-2 (offline state) | Areeb (gateway side), Asjad (display) |

Out of scope until FYP-II: escalation (M17), push and the app (M19), reports
(M15), analytics (M13), settings (M14), extras (M16), site setup (M20), TLS.

### The demo the evaluators will see

1. Sign in to the dashboard as Staff; the Washroom Overview shows Room A **Vacant**.
2. Someone walks into the room: within a few seconds the slot shows **Occupied**
   with a running timer.
3. They leave: the slot returns to **Vacant** and the visit appears in History.
4. Unplug the receiver: the slot shows **Offline** within 10 s, never Vacant.
5. The live signal view shows the CSI reacting to movement.
6. A results table: occupancy accuracy on held-out sessions; RF, SVM, KNN and
   CNN-LSTM compared; fall results on the public dataset; packet loss over 1 hour.

### Schedule

| Week | Areeb | Abdul | Asjad |
|---|---|---|---|
| Dec 6–12 | GitHub repo; order 3 ESP32-S3 boards; `sessions.py` (by Dec 9); `nw-record` | Public data loader, M3 features, RF/SVM/KNN on public data | Server skeleton, database, sign-in and roles, fake gateway |
| Dec 13–19 | Transmitter and pair firmware; lab set-up; recording days 1 and 2; `health.py` | CNN-LSTM on public data; session dataset loader; models on our data | MQTT ingest, Washroom Overview with live updates, Offline state |
| Dec 20–26 | Integration lead; demo script; SRS updates | `nw-gateway`: live inference, occupancy rules, MQTT publishing; final results | Room detail, History with filters and CSV; polish |
| Dec 27 → evaluation | Rehearsal, buffer | Results tables | Bug fixes |

### Checkpoints where your parts meet

| Date | Check | Who |
|---|---|---|
| Dec 9 | `neurawave.sessions` merged; Abdul can load a router-mode test session | Areeb → Abdul |
| Dec 12 | Asjad's fake gateway drives his dashboard through Mosquitto | Asjad |
| Dec 19 | `nw-gateway` replaying a recorded session drives the real dashboard | Abdul + Asjad |
| Dec 23 | Full live demo end to end with the transmitter/receiver pair | All |

## 9. Glossary

- **CSI**: Channel State Information, the per-subcarrier measurement of how a
  Wi-Fi packet arrived. We use its amplitude.
- **Subcarrier**: one of the narrow frequency slices of a Wi-Fi channel; we keep 52.
- **Frame**: one CSI measurement sent from the receiver over USB (frame v1).
- **Window**: 200 consecutive frames (2 s), the unit the model classifies.
- **Session**: one recording with its labels (`data/sessions/<id>/`).
- **Baseline**: the empty-room recording taken at the start of each day, used to
  normalise amplitude.
- **Router mode / pair mode**: one board pinging the Wi-Fi router, versus our own
  transmitter and receiver. Only pair mode is used for the dataset.
- **Motion index**: average per-subcarrier fluctuation over the last second,
  relative to each subcarrier's level, in percent.
- **Gateway**: the program next to the receiver that turns CSI into results.
- **Station mode**: full-screen dashboard at a nursing station (FYP-II).
