# NeuraWave

Wi-Fi CSI fall detection and washroom occupancy. COMSATS University Islamabad FYP
(SRS v3.4).

**Start here:** `AGENTS.md` (project context and rules), `docs/interfaces.md`
(contracts between parts), `docs/tasks/<name>.md` (your tasks), `docs/progress.md`
(what is done and what is next).

## Layout

| Path | What |
|---|---|
| `shared/frame_spec.md` | Binary CSI frame format between firmware and gateway |
| `firmware/components/nw_frame` | Frame encoder (C), shared by all receiver firmware |
| `firmware/csi_rx_router` | Single-board receiver: pings the router/hotspot, streams CSI (interim setup) |
| `src/neurawave` | Gateway: frame decoding, subcarriers, preprocessing (M2), windows, sources |
| `src/neurawave/tools/capture.py` | `nw-capture`: live link stats and recording |
| `tests` | Unit tests, including a host build of the C encoder |
| `data/` | Recordings and external datasets (gitignored) |

## Setup

Python 3.11 is required (TensorFlow 2.16). With [uv](https://docs.astral.sh/uv/):

```
uv sync --extra ml
uv run pytest
```

## Firmware

ESP-IDF 5.1.7 in `~/esp/esp-idf`.

```
cd firmware/csi_rx_router
cp sdkconfig.secrets.example sdkconfig.secrets   # set your Wi-Fi SSID and password
rm -f sdkconfig
. ~/esp/esp-idf/export.sh
idf.py build flash -p /dev/ttyUSB0
```

The board must join a 2.4 GHz network. It pings the gateway at 100 Hz and captures
CSI from the replies.

## Capture

```
uv run nw-capture --port /dev/ttyUSB0
uv run nw-capture --port /dev/ttyUSB0 --seconds 60 --out data/raw/A-empty-01 --label empty --room A
uv run nw-capture --sim          # no hardware: synthetic CSI, development only
```

`motion %` is the motion index: each subcarrier's fluctuation over the last second
relative to its level, averaged. An empty room sits at a steady floor (about 4–6%
in router mode); movement near the link raises it.

## Live viewer

```
uv run nw-live --port /dev/ttyACM0     # opens http://127.0.0.1:8050
uv run nw-live --file data/raw/bench-static-01.nwraw
```

Link health, the motion index over 60 s, a per-subcarrier change heatmap over
20 s, the amplitude profile, and the board's log. Add `?theme=dark` or
`?theme=light` to the URL to override the system theme.

## Router mode caveat

In router mode the router's replies arrive with two different channel shapes,
about half each, in random order (most likely the router alternating transmit
antennas). Mixed, they read as constant motion (about 29% in an empty room
instead of about 9%). `preprocess.ShapeSplitter` learns the two shapes and the
tools follow one of them. Our own single-antenna transmitter avoids this, so
router-mode recordings are for pipeline development, not the training dataset.

## External data

`data/external/lixb123`: PG-DQSNet cross-domain fall dataset (ESP32-S3, CC BY 4.0),
2,011 windows of 200 × 52 amplitude at about 100 Hz, 429 falls. Credit: X. Li et al.,
*Electronics* 15(22), 5415, 2026, doi:10.3390/electronics15225415.
