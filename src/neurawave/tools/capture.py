"""Stream CSI from a receiver, show link statistics once a second, optionally record.

    nw-capture --port /dev/ttyUSB0
    nw-capture --port /dev/ttyUSB0 --seconds 60 --out data/raw/test1 --label empty
    nw-capture --sim
    nw-capture --file data/raw/test1.nwraw
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..features import motion_index
from ..frame import LinkStats
from ..preprocess import ShapeSplitter
from ..sources import FileSource, SerialSource, Simulator
from ..subcarriers import amplitudes


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--port", help="receiver serial port, e.g. /dev/ttyUSB0")
    src.add_argument("--file", help="replay a .nwraw recording")
    src.add_argument("--sim", action="store_true", help="synthetic CSI (development only)")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--seconds", type=float, help="stop after this long")
    p.add_argument("--out", help="recording path without extension; writes .nwraw and .json")
    p.add_argument("--label", help="activity label stored in the sidecar")
    p.add_argument("--room", help="room code stored in the sidecar")
    p.add_argument("--subject", help="anonymous subject code, e.g. S-01")
    args = p.parse_args(argv)

    if args.port:
        source = SerialSource(args.port, args.baud)
    elif args.file:
        source = FileSource(args.file, realtime=True)
    else:
        source = Simulator()

    raw = None
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = out.with_suffix(".nwraw").open("wb")

    link = LinkStats()
    started = time.monotonic()
    started_at = datetime.now(timezone.utc)
    last_print = started
    second: list = []
    recent: deque[np.ndarray] = deque(maxlen=50)  # last second of the followed shape
    splitter = ShapeSplitter()  # router mode: follow one transmit path
    total = 0

    def on_log(line: str) -> None:
        print(f"  [board] {line}", flush=True)

    print("Waiting for CSI (the board restarts when the port opens and takes a few seconds to join Wi-Fi)...", flush=True)
    print("time    rate Hz  loss    rssi  ch  sub  crc  motion %", flush=True)
    try:
        for frame in source.frames(raw_sink=raw, on_log=on_log):
            now = time.monotonic()
            if total == 0:
                last_print = now
            link.update(frame.seq)
            second.append(frame)
            total += 1
            if now - last_print >= 1.0:
                full = [f for f in second if len(f.iq) >= 128]
                if full:
                    for row in amplitudes(np.stack([f.iq for f in full]),
                                          [f.first_word_invalid for f in full]):
                        if splitter.label(row) == 0:
                            recent.append(row)
                motion = motion_index(np.stack(recent)) if len(recent) > 1 else 0.0
                last = second[-1]
                crc = getattr(source, "decoder", None)
                print(f"{now - started:6.1f}s {len(second) / (now - last_print):7.1f}  "
                      f"{link.loss_ratio:5.1%}  {last.rssi:4d}  {last.channel:2d}  "
                      f"{last.n_subcarriers:3d}  {crc.crc_errors if crc else 0:3d}  "
                      f"{motion:6.2f}", flush=True)
                second.clear()
                last_print = now
            if args.seconds and now - started >= args.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if raw is not None:
            raw.close()

    if args.out:
        meta = {
            "format": "nwraw/1",
            "started_at": started_at.isoformat(),
            "duration_s": round(time.monotonic() - started, 2),
            "source": args.port or args.file or "simulator",
            "frames": total,
            "lost": link.lost,
            "loss_ratio": round(link.loss_ratio, 4),
            "label": args.label,
            "room": args.room,
            "subject": args.subject,
        }
        Path(args.out).with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(f"saved {total} frames to {Path(args.out).with_suffix('.nwraw')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
