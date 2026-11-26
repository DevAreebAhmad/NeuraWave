"""Live CSI viewer in the browser: link health, motion, and a subcarrier heatmap.

    nw-live --port /dev/ttyACM0
    nw-live --sim
    nw-live --file data/raw/bench-static-01.nwraw

Opens http://127.0.0.1:8050. This is the seed of the room detail page (Module 8
FE-3) and is for looking at the signal, not a detector.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from collections import deque
from importlib import resources

import numpy as np
from flask import Flask, Response

from ..features import motion_index
from ..frame import LinkStats
from ..preprocess import ShapeSplitter
from ..sources import FileSource, SerialSource, Simulator
from ..subcarriers import LLTF_IQ_LEN, amplitudes, data_subcarriers

ROW_GROUP = 2             # followed frames per heatmap column: ~50 Hz -> 25 columns/s
HISTORY_ROWS = 25 * 20    # 20 s of heatmap
MOTION_EVERY = 10         # received frames between motion points: 10 per second
HISTORY_MOTION = 10 * 60  # 60 s of motion
PUSH_PERIOD = 0.1


class LiveState:
    """Shared between the reader thread and the browser streams.

    Each history keeps a running total, so a stream can send only what it has
    not sent yet.
    """

    def __init__(self, source_name: str) -> None:
        self.lock = threading.Lock()
        self.source_name = source_name
        self.status = "starting"
        self.status_detail = "Opening the receiver"
        self.rows: deque[list] = deque(maxlen=HISTORY_ROWS)
        self.rows_total = 0
        self.motion: deque[list] = deque(maxlen=HISTORY_MOTION)
        self.motion_total = 0
        self.logs: deque[str] = deque(maxlen=200)
        self.logs_total = 0
        self.stats: dict = {}

    def set_status(self, status: str, detail: str = "") -> None:
        with self.lock:
            self.status, self.status_detail = status, detail

    def add_log(self, line: str) -> None:
        with self.lock:
            self.logs.append(line)
            self.logs_total += 1

    def snapshot_since(self, rows_seen: int, motion_seen: int, logs_seen: int) -> dict:
        with self.lock:
            def tail(items: deque, total: int, seen: int) -> list:
                n = min(total - seen, len(items))
                return list(items)[len(items) - n:] if n > 0 else []
            return {
                "status": self.status,
                "detail": self.status_detail,
                "source": self.source_name,
                "stats": self.stats,
                "rows": tail(self.rows, self.rows_total, rows_seen),
                "motion": tail(self.motion, self.motion_total, motion_seen),
                "logs": tail(self.logs, self.logs_total, logs_seen),
                "totals": [self.rows_total, self.motion_total, self.logs_total],
            }


def read_loop(make_source, state: LiveState, retry: bool) -> None:
    link = LinkStats()
    group: list[np.ndarray] = []
    recent: deque[np.ndarray] = deque(maxlen=50)  # last second of the followed shape
    arrivals: deque[float] = deque()
    kept_arrivals: deque[float] = deque()
    frames = kept = 0
    while True:
        source = make_source()
        # Router mode: follow one of the router's two channel shapes (see ShapeSplitter).
        splitter = ShapeSplitter()
        state.set_status("starting", "Waiting for CSI. The board restarts when the "
                                     "port opens and takes a few seconds to join Wi-Fi.")
        try:
            for frame in source.frames(on_log=state.add_log):
                if len(frame.iq) < LLTF_IQ_LEN:
                    continue
                now = time.time()
                frames += 1
                link.update(frame.seq)
                amp = amplitudes(frame.iq[None], [frame.first_word_invalid])[0]
                arrivals.append(now)
                for q in (arrivals, kept_arrivals):
                    while q and q[0] < now - 1.0:
                        q.popleft()
                follow = splitter.label(amp) == 0
                if follow:
                    kept += 1
                    kept_arrivals.append(now)
                    group.append(amp)
                    recent.append(amp)
                with state.lock:
                    if splitter.centroids is None:
                        state.status, state.status_detail = "starting", "Learning the router's channel shapes (2 s)"
                    else:
                        state.status, state.status_detail = "streaming", ""
                    if follow and len(group) == ROW_GROUP:
                        state.rows.append([round(now, 3)] + np.round(np.mean(group, axis=0), 1).tolist())
                        state.rows_total += 1
                        group.clear()
                    if follow and kept % (MOTION_EVERY // 2) == 0 and len(recent) > 1:
                        state.motion.append([round(now, 3), round(motion_index(np.stack(recent)), 2)])
                        state.motion_total += 1
                    state.stats = {
                        "rate": len(arrivals), "kept": len(kept_arrivals), "loss": round(100 * link.loss_ratio, 2),
                        "rssi": frame.rssi, "channel": frame.channel, "frames": frames,
                        "crc": getattr(source, "decoder").crc_errors if hasattr(source, "decoder") else 0,
                    }
        except Exception as exc:  # serial unplugged, port busy, ...
            state.set_status("disconnected", f"{type(exc).__name__}: {exc}")
        else:
            state.set_status("ended", "Recording finished")
        if not retry:
            return
        time.sleep(2.0)


def create_app(state: LiveState) -> Flask:
    app = Flask(__name__)
    page = resources.files("neurawave.tools").joinpath("live.html").read_text()
    subcarriers = data_subcarriers().tolist()

    @app.get("/")
    def index() -> Response:
        return Response(page, mimetype="text/html")

    @app.get("/stream")
    def stream() -> Response:
        def events():
            seen = [0, 0, 0]
            yield f"event: meta\ndata: {json.dumps({'subcarriers': subcarriers})}\n\n"
            while True:
                snap = state.snapshot_since(*seen)
                seen = snap.pop("totals")
                yield f"data: {json.dumps(snap)}\n\n"
                time.sleep(PUSH_PERIOD)
        return Response(events(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache"})

    return app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--port", help="receiver serial port, e.g. /dev/ttyACM0")
    src.add_argument("--file", help="replay a .nwraw recording at its original speed")
    src.add_argument("--sim", action="store_true", help="synthetic CSI (development only)")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--http-port", type=int, default=8050)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args(argv)

    if args.port:
        name, make, retry = args.port, lambda: SerialSource(args.port, args.baud), True
    elif args.file:
        name, make, retry = args.file, lambda: FileSource(args.file, realtime=True), False
    else:
        name, make, retry = "simulator", Simulator, False

    state = LiveState(name)
    threading.Thread(target=read_loop, args=(make, state, retry), daemon=True).start()
    url = f"http://127.0.0.1:{args.http_port}"
    print(f"NeuraWave live viewer: {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    create_app(state).run(host="127.0.0.1", port=args.http_port, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
