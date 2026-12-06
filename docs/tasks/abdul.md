# Abdul: machine learning and the room gateway (30% milestone)

You own SRS modules **M3** (feature extraction), **M4** (model training), **M5**
(real-time inference), **M6** (occupancy) and **M7** (fall detection, stretch).
Your paths: `src/neurawave/{features,windows}.py`, `src/neurawave/ml/`,
`src/neurawave/gateway/`, `reports/`.

Read `AGENTS.md` and `docs/interfaces.md` first. You need sections 1–5 of the
interfaces file in particular: you consume recordings (section 3), produce model
artifacts (section 4) and publish MQTT messages (section 5).

You do **not** need the ESP32 for tasks B1–B4. Start there.

---

## B1. Public dataset loader (Dec 6–8)

**Goal:** load the public fall dataset so you can build and test the whole ML
pipeline before our own recordings exist.

1. Run `uv run python scripts/fetch_public_data.py`. It downloads and verifies
   `data/external/lixb123/extracted/` (`dataset.npz`, `records.csv`).
2. Create `src/neurawave/ml/__init__.py` and `src/neurawave/ml/public_data.py`:

```python
def load_lixb123(root="data/external/lixb123/extracted") -> PublicData
# PublicData fields:
#   X: (2011, 200, 52) float32   amplitude, already normalised by the authors
#   y: (2011,) int64             1 = fall, 0 = non-fall
#   action: (2011,) str          fine action from records.csv ("fall_forward", "walk_slow", ...)
#   participant, room, session, capture_group: (2011,) str   for grouped splits
```

Facts about this data (checked): `X` rows are in the same order as `records.csv`
(use its `array_index` column to confirm the order, do not assume). The authors
already normalised amplitude, so **do not** run `preprocess.clean()` on it. Its
window shape matches ours (200 × 52 at about 100 Hz), so models built on it
transfer directly to our input shape. Load `.npz` with `allow_pickle=False`.

**Done when:** a test loads the data (skip the test with `pytest.mark.skipif`
when the file is absent, so the suite still passes without it) and checks the
shapes and that `y.sum() == 429`.

## B2. M3 features (Dec 6–9)

**Goal:** the hand-crafted features the classical baselines use.

In `src/neurawave/features.py` (keep `motion_index`, it is used by the live
tools), add:

```python
FEATURE_SET = "stat_fft_v1"

def extract_features(windows: np.ndarray, rate_hz: float = 100.0) -> np.ndarray:
    """(n, 200, 52) windows -> (n, F) float32 features."""

def feature_names(n_subcarriers: int = 52) -> list[str]:
    """Names in the same order as extract_features columns, e.g. 'sc-26_mean'."""
```

- **FE-1, statistics:** for every subcarrier over the window: mean, variance,
  median absolute deviation, skewness, kurtosis.
- **FE-2, spectral:** for every subcarrier, energy in a few bands of the
  amplitude's FFT (suggested: 0–1, 1–3, 3–6, 6–12, 12–25 Hz; remove the mean
  first), plus spectral entropy.
- Also include `motion_index` of the window as one feature.
- **FE-3, raw windows** for the CNN-LSTM already exist: `windows.sliding_windows`.
  Do not write another windowing function.
- **FE-4, caching:** `cached_features(key: str, windows, ...)` saves to
  `data/cache/<key>-stat_fft_v1.npz` and reuses it when the inputs match (use a
  hash of the array bytes in the key).

If you change the feature definition later, bump `FEATURE_SET` (`stat_fft_v2`),
because model `meta.json` files record which set they were trained on.

**Done when:** tests check the output shape, that names and columns line up, and
that a window with a 2 Hz sine on one subcarrier puts its energy in the 1–3 Hz
band of that subcarrier.

## B3. Classical baselines and evaluation (Dec 8–12)

**Goal:** M4 FE-1 and FE-4, first on the public data.

Create `src/neurawave/ml/evaluate.py` and `src/neurawave/ml/train_baselines.py`
(entry point `nw-train-baselines`).

- Models: Random Forest, SVM (RBF, standardised features), KNN (standardised).
  Use class weights (`class_weight="balanced"`) where the model supports them.
- **Splits are grouped, never random by window.**
  - Public data: leave-one-room-out and leave-one-participant-out
    (`GroupKFold` / `LeaveOneGroupOut` on `room` or `participant`); report both.
  - Our data: by session (60/20/20) and leave-one-subject-out (interfaces 3.4).
- Metrics (`evaluate.py`): accuracy, macro F1, per-class precision and recall,
  confusion matrix. For fall tasks also **fall sensitivity** (recall of the fall
  class) and **false-alarm rate** on fall-like actions (`bend`, `sit down`,
  `lie_down` in the public data; `labels.FALL_LIKE` in ours).
- Output for every run, in `reports/results/<run_id>/`:
  `metrics.json` (all numbers, the split, the data used, the git commit),
  `confusion.png`, and a short `summary.md` table. `run_id` =
  `<YYYYMMDD-HHMM>-<model>-<dataset>`. Commit these small files: they are the
  evidence for the evaluation.
- Save the trained model as an artifact per interfaces section 4
  (`models/<model_id>/model.joblib` + `meta.json`), with `metrics` copied from
  the run.

**Done when:** one command trains all three baselines on the public data with
both grouped splits and writes the reports; tests run the pipeline on a tiny
synthetic dataset.

## B4. First CNN-LSTM (Dec 13–16)

**Goal:** M4 FE-2 and FE-3.

- Add an optional dependency group in `pyproject.toml`:
  `dl = ["tensorflow==2.16.*"]` (Python 3.11, NumPy < 2). Install with
  `uv sync --extra ml --extra dl`. Import TensorFlow only inside
  `src/neurawave/ml/cnn_lstm.py`, so the rest of the package works without it.
- Input `(200, 52)`. A reasonable start: Conv1D(64, kernel 5) → BatchNorm → ReLU
  → MaxPool(2) → Conv1D(64, 5) → BatchNorm → ReLU → MaxPool(2) → LSTM(64) →
  Dropout(0.3) → Dense(n_classes, softmax). The convolution learns patterns
  across subcarriers and short time spans; the LSTM learns how they evolve.
- Class-weighted loss (falls are rare), early stopping on validation loss,
  checkpointing, augmentation: Gaussian noise injection and random time warping
  (stretch a window by ±10% and crop/pad back to 200).
- Same grouped splits and the same `evaluate.py` as B3, so the comparison with
  RF/SVM/KNN is fair (BO-4).
- Pretrain on the public data (fall vs non-fall). Save with `model.save()` as
  `models/<model_id>/model.keras` + `meta.json`.
- Seed everything; record seeds in `metrics.json`.

**Done when:** a results table compares all four models on the public data with
the same splits, and a smoke test (skipped if TensorFlow is not installed)
trains for one epoch on random data.

## B5. Dataset from our recordings (Dec 14–18)

**Goal:** turn `data/sessions/` into training arrays. Depends on Areeb's
`neurawave.sessions` (due Dec 9).

Create `src/neurawave/ml/dataset.py`:

```python
def build_dataset(root="data/sessions", *, room: str, target: str = "occupancy",
                  link_mode: str = "pair") -> WindowDataset
# WindowDataset: X (n, 200, 52) float32 cleaned windows, y (n,) int,
#                classes tuple, session_id/subject/fine_label (n,) str
```

Follow interfaces 3.4 exactly: day's baseline → `resample_uniform` to 100 Hz →
`preprocess.clean(amp, baseline)` → `sliding_windows(x, 200, 25)` → 80% label
rule → keep group columns. `target="occupancy"` uses `labels.is_occupied`;
`target="activity"` uses `labels.to_class` and drops windows that map to `None`.
Refuse `link_mode="router"` for anything that writes a report, unless a flag
like `--allow-router` is passed and the report says so.

Then train the baselines and the CNN-LSTM on our occupancy data with session-wise
and leave-one-subject-out splits. The BO-1 target is ≥ 90% occupancy accuracy.

**Done when:** tests build a dataset from small synthetic sessions made with
`sessions.write_synthetic_session()` (Areeb provides it with `sessions`). Pass
`link_mode="router"` explicitly in those tests, since synthetic sessions are not
real data.

## B6. `nw-gateway`: live inference and occupancy (Dec 18–24)

**Goal:** M5 FE-1/2/4 and M6 FE-1/2/3/5: the program the demo runs.

Create `src/neurawave/gateway/` with entry point `nw-gateway`:

```
uv run nw-gateway --room A --site lab --port /dev/ttyACM0 \
    --model models/rf-occupancy-20261218-01 --baseline data/sessions/A-20261220-baseline \
    --mqtt localhost:1883
# also: --file <raw.nwraw> (replay, for testing and the Dec 19 checkpoint)
```

Pipeline per frame, reusing existing code only:

1. `SerialSource` / `FileSource` → `CsiFrame`
2. `subcarriers.amplitudes` → `Baseline` from the given session
3. `StreamWindower(200, 25)` on cleaned amplitude. Clean each window with
   `preprocess.clean()` exactly as in training.
4. Model from `models/<id>/meta.json`: `features:stat_fft_v1` →
   `extract_features`; `raw` → the window itself.
5. **Smoothing (M5 FE-2):** majority vote over the last 3 window results.
6. **Occupancy rule (M6 FE-2):** the published occupancy changes only after the
   smoothed result has disagreed with it continuously for 3 s.
7. **Visits (M6 FE-3):** on occupied → vacant, publish `visit_ended` with start,
   end and duration.
8. **Publish (M5 FE-4):** `messages.state()` on every change and at least every
   5 s; `messages.event()` for `occupancy_changed` and `visit_ended`;
   `messages.health()` every 2 s using Areeb's `health.HealthTracker`. Topics
   from `messages.topic()`, QoS/retain from `messages.PUBLISH_OPTIONS`,
   payloads from `messages.encode()`. Never build these dicts by hand.
9. If the serial port disappears, keep publishing health with
   `receiver_online: false` and reconnect every 2 s (see how `tools/live.py` does it).
10. If the broker is down, keep running and reconnect; never crash.

Latency target (PER-1): an activity is classified within 2 s. Log the time from
frame arrival to publish and report it.

**Done when:** replaying a recorded session with `--file` produces the expected
`occupancy_changed` and `visit_ended` messages (test with a fake MQTT client
object, no broker needed), and on Dec 19 the replay drives Asjad's dashboard.

## B7. Stretch: fall confirmation on the public data (M7 FE-1/2)

Offline only for now: a fall result with confidence ≥ 0.70 and a majority over 3
windows starts a check; the fall is confirmed if the following 1 s is still
(`motion_index` below a threshold you choose from data). Report how confirmation
changes sensitivity and false alarms on the public data. Publish
`fall_detected` / `possible_fall` from the gateway only after this works offline.

---

## Do not

- Do not split by window. Do not report results from router-mode data or the simulator.
- Do not re-implement cleaning, windowing, amplitude extraction or MQTT payloads.
- Do not commit `data/`, `models/` or large files. Commit `reports/results/` (small).
- Do not change `labels.py`, `messages.py` or `docs/interfaces.md` on your own.
- Do not tune hyperparameters on the test split. Use the validation split.

## Hand-offs

- **From Areeb:** `neurawave.sessions` (Dec 9), recordings (Dec 15–18),
  `health.HealthTracker` (Dec 18).
- **To Asjad:** MQTT messages from `nw-gateway` (Dec 19 checkpoint).
- **To the team:** results tables in `reports/results/` for the evaluation.
