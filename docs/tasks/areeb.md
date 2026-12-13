# Areeb: hardware, firmware, signal, recording and integration (30% milestone)

You own SRS modules **M1** (signal acquisition), **M2** (preprocessing), **M18**
(device health), the recording tool (**M4 FE-5**), and later M14, M16 and M17.
You are also the **integration lead** for the demo.
Your paths: `firmware/`, `shared/`, `protocols/`,
`src/neurawave/{frame,subcarriers,preprocess,sources,sessions,health}.py`,
`src/neurawave/tools/{capture,live,record}*`.

Read `AGENTS.md` and `docs/interfaces.md` first. You define the recording format
(interfaces section 3) that Abdul trains on, and the health data (section 5.2)
that Asjad displays.

Already done (see `docs/progress.md`): router-mode receiver firmware, frame v1,
decoding and link statistics, the full M2 cleaning chain, `nw-capture`, `nw-live`.

---

## A1. Repository and hardware (Dec 6–7)

1. Create a **private** GitHub repository, push `main`, and invite Abdul and Asjad.
   Protect `main`: pull requests required, one approval, tests must pass if CI is added.
2. Order **3 more ESP32-S3** boards (same type as ours: ESP32-S3, native USB). That
   gives a transmitter and receiver for Room A, and one spare (Room B needs two
   more later). Keep the receipts for the budget (BO-8).
3. Create the shared Drive folder `NeuraWave/data/sessions/` and
   `NeuraWave/models/` for recordings and trained models (they are not in git).

## A2. `neurawave.sessions` (done Dec 10, PR #8)

Implement interfaces section 3.3 exactly in `src/neurawave/sessions.py`:

- `Segment(label, start_s, end_s)`, `Session` dataclass with the manifest fields.
- `load_session(path) -> Session`: reads and **validates** `session.json`
  (format string, every label in `labels.RECORDING_LABELS`, segments ordered and
  non-overlapping, `link_mode` in `pair`/`router`, subject code pattern).
- `iter_sessions(root)`.
- `read_amplitude(session) -> (t, amp)`: decode `raw.nwraw` with `FileSource`,
  `t` from unwrapped `timestamp_us`, seconds since the first frame; amplitude via
  `subcarriers.amplitudes` with the first-word fix. For `link_mode == "router"`,
  follow one shape with `ShapeSplitter` and say so in the docstring.
- `write_synthetic_session(path, segments, link_mode="router")`: builds a small
  valid session from the `Simulator` (empty segments → `"empty"` activity, others
  → `"walking"`), for tests. Abdul's dataset tests reuse it.

**Done when:** tests round-trip a synthetic session and reject bad manifests.

## A3. `nw-record`: the guided recording tool (M4 FE-5; written Dec 11, test on the board)

```
uv run nw-record --port /dev/ttyACM0 --room A --subject S-01 --protocol occupancy_v1
uv run nw-record --port /dev/ttyACM0 --room A --baseline        # 60 s empty room, start of each day
```

- A protocol is a JSON file in `protocols/`, e.g. `protocols/occupancy_v1.json`:
  a list of steps `{label, seconds or repeats, instruction}`. The tool shows the
  instruction, counts down, beeps (terminal bell) at start and end, and records
  the segment boundaries.
- Before starting: check the link (packet rate ≥ 90/s, loss ≤ 5%) for 5 s, refuse
  to start otherwise, and require the day's baseline to exist (except in
  `--baseline` mode).
- Segment times: convert the moments the operator starts and stops each step
  (host clock) into seconds since the first frame **on the receiver clock**, using
  the frames' `host_time` and `timestamp_us` (interfaces 3.2).
- Keys: Space = start/stop the current step, `r` = redo the step (discard its
  segment), `q` = finish and save. Ctrl+C must still save what was recorded.
- Writes `data/sessions/<session_id>/raw.nwraw` + `session.json`, with the next
  free `NN`. `link_mode` comes from `--link-mode` (default `pair`).

`protocols/occupancy_v1.json` (the 30% data), per subject per day:

| Step | Recording label | Amount |
|---|---|---|
| Empty room, nobody inside | `empty` | 60 s |
| Walk in and close the door | `enter` | 10 times |
| Open the door and walk out | `leave` | 10 times |
| Walk around | `walk` | 60 s |
| Stand still | `stand_still` | 60 s |
| Sit down on the seat | `sit_down` | 10 times |
| Sit still | `sit_still` | 120 s |
| Stand up | `stand_up` | 10 times |

Falls (`fall_*`) and fall-like movements wait for FYP-II and the mat, under the
safety rules in SRS 1.6.2 (written consent, a second member present, mat only).

## A4. Transmitter and pair-mode receiver firmware (Dec 13–16)

- `firmware/csi_tx/`: sends packets at a fixed 100 Hz on a fixed channel. Base it
  on Espressif esp-csi `examples/get-started/csi_send` (ESP-NOW broadcast).
  Kconfig: channel, rate.
- `firmware/csi_rx_pair/`: like `csi_rx_router`, but no Wi-Fi association: fixed
  channel, accepts CSI only from the transmitter's MAC (Kconfig), same frame v1
  output. Base it on esp-csi `csi_recv`. Move the shared USB/UART link code
  (`link_init`, `link_write`) out of `csi_rx_router/main/app_main.c` into a
  component `firmware/components/nw_link/` used by both receivers.
- Verify with `nw-capture`: 100 packets/s, ≤ 5% loss over 1 hour (PER-5; this
  number goes in the results table), and that an empty room's motion index is
  low **without** `ShapeSplitter`. Record the 1-hour run as evidence.
- Stretch (M1 FE-4): serial commands to change channel, rate and transmit power.

## A5. Lab set-up and recording days (Dec 14–19)

- Set up Room A as in SRS 1.6.2: boards on opposite walls about 1 m high and 2–3 m
  apart, the line between them crossing the area in front of the seat; a chair at
  toilet height; door. Pick the least-used 2.4 GHz channel with a Wi-Fi analyser
  app. Photograph and log positions, channel and power; do not move furniture
  between recording and testing.
- Written consent from each subject; codes S-01..S-03; keep the name mapping offline.
- **Two recording days** at least (SRS asks for three over the project): each day
  starts with the baseline, then `occupancy_v1` for each subject.
- Upload sessions to the Drive folder the same day.

## A6. `neurawave.health` (M18 FE-1, gateway side; done Dec 10)

`src/neurawave/health.py`:

```python
class HealthTracker:
    def __init__(self, room: str, gateway_id: str): ...
    def on_frame(self, frame: CsiFrame) -> None: ...          # call for every frame
    def on_disconnect(self) -> None: ...                       # serial port lost
    def on_crc_errors(self, total: int) -> None: ...          # decoder.crc_errors
    def message(self, now: float | None = None) -> dict:       # messages.health(...)
```

Packet rate over the last second, loss from `LinkStats`, last RSSI and channel,
CRC errors from the decoder, `last_frame_ts`; `receiver_online` false after a
disconnect or 3 s without frames. Abdul's `nw-gateway` calls it and publishes
`message()` every 2 s. Raise nothing here: the low-priority alert (M18 FE-2) is
the server showing Offline.

## A7. Integration lead (Dec 19 onwards)

- Run the checkpoints in `AGENTS.md` section 8 and chase whatever blocks them.
- Write `docs/demo.md`: the exact steps and commands for the evaluation demo,
  including what to do if the Wi-Fi or a board fails (replay a recorded session
  with `nw-gateway --file`).
- Collect results into one table for the evaluation: occupancy accuracy (session
  split and leave-one-subject-out), four-model comparison, public-data fall
  results, 1-hour packet loss. Every number must link to a run in
  `reports/results/`.
- SRS revision (open decision D3) and D1 with the team.
- Keep `docs/progress.md` current.

---

## Do not

- Do not change frame v1, `shift = 2`, the 52-subcarrier selection or the cleaning
  defaults without the team: recordings and models depend on them.
- Do not use router-mode recordings for the dataset.
- Do not commit `sdkconfig`, `sdkconfig.secrets`, `secret.txt` or subject names.

## Hand-offs

- **To Abdul:** `sessions` (Dec 9), recordings (Dec 15–18), `health` (Dec 18).
- **To Asjad:** nothing direct; health reaches him through Abdul's gateway.
