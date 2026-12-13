"""Link quality of a raw capture: packet rate, losses and gaps (SRS packet-loss test).

    uv run python scripts/link_report.py data/raw/packetloss-hostel-20261212-1h.nwraw

Times are on the receiver clock (timestamp_us, unwrapped). "Serial loss" counts
frames the board produced but the laptop never received (seq gaps). In router
mode the expected rate is NW_PING_HZ (100/s), but the board keeps CSI from every
frame the router sends it, so a busy second can exceed 100.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neurawave.preprocess import unwrap_timestamps  # noqa: E402
from neurawave.sources import FileSource  # noqa: E402

NOMINAL_HZ = 100


def report(path: Path) -> dict:
    src = FileSource(path)
    seq, ts, rssi, chan, iq_len = [], [], [], [], []
    for f in src.frames():
        seq.append(f.seq)
        ts.append(f.timestamp_us)
        rssi.append(f.rssi)
        chan.append(f.channel)
        iq_len.append(len(f.iq))
    if len(ts) < 2:
        raise SystemExit(f"{path}: fewer than 2 frames")
    t = (unwrap_timestamps(np.array(ts)) - ts[0]) / 1e6
    seq = np.array(seq, dtype=np.int64)
    dseq = np.diff(seq) % 2**32
    serial_lost = int(np.sum(dseq[dseq > 1] - 1))
    resets = int(np.sum(dseq == 0) + np.sum(dseq > 2**31))

    duration = float(t[-1])
    per_s = np.bincount(t.astype(int))[:int(duration)]  # whole seconds only
    gaps = np.diff(t)
    rssi = np.array(rssi)
    return {
        "file": str(path),
        "frames": len(t),
        "duration_s": round(duration, 1),
        "mean_rate_hz": round(len(t) / duration, 2),
        "delivered_vs_nominal": round(len(t) / (duration * NOMINAL_HZ), 4),
        "serial_lost": serial_lost,
        "serial_loss_ratio": round(serial_lost / (serial_lost + len(t)), 6),
        "seq_resets": resets,
        "crc_errors": src.decoder.crc_errors,
        "rate_per_s": {
            "p5": float(np.percentile(per_s, 5)),
            "median": float(np.median(per_s)),
            "p95": float(np.percentile(per_s, 95)),
            "min": int(per_s.min()),
            "seconds_below_90": int(np.sum(per_s < 90)),
            "seconds_below_50": int(np.sum(per_s < 50)),
            "seconds": len(per_s),
        },
        "gaps_s": {
            "max": round(float(gaps.max()), 3),
            "over_0.1": int(np.sum(gaps > 0.1)),
            "over_0.5": int(np.sum(gaps > 0.5)),
            "over_1.0": int(np.sum(gaps > 1.0)),
        },
        "rssi_dbm": {"mean": round(float(rssi.mean()), 1), "min": int(rssi.min()),
                     "max": int(rssi.max())},
        "channels": sorted(set(chan)),
        "lltf_only_frames": round(float(np.mean(np.array(iq_len) == 128)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, help="also write the reports to this file")
    args = ap.parse_args()
    out = [report(p) for p in args.files]
    text = json.dumps(out if len(out) > 1 else out[0], indent=2)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")


if __name__ == "__main__":
    main()
