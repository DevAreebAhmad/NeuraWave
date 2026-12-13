"""``nw-gateway``: the program the demo runs (M5 FE-1, FE-2, FE-4; M6 FE-1, FE-2, FE-3, FE-5).

    uv run nw-gateway --room A --site lab --port /dev/ttyACM0 \\
        --model models/rf-occupancy-20261218-01 \\
        --baseline data/sessions/A-20261220-baseline --mqtt localhost:1883
    uv run nw-gateway --room A --file data/sessions/A-20261215-S01-03/raw.nwraw \\
        --model models/<id> --baseline <baseline>              # real-time replay
    uv run nw-gateway ... --file <raw.nwraw> --fast --dry-run   # fast, prints messages

Per frame: amplitude (``subcarriers.amplitudes``) -> in router mode only frames
of the shape training kept (``sessions.ShapeFollower``) -> the model's
``CleanWindower``: 100 Hz grid on the receiver clock, ``preprocess.clean()``,
200/25 windows, the same code that built the training windows -> model ->
majority of 3 windows -> 3 s occupancy hold -> MQTT. ``state`` on every change
and at least every 5 s, ``event`` for ``occupancy_changed`` and ``visit_ended``,
``health`` every 2 s from ``neurawave.health.HealthTracker``, all built with
``neurawave.messages``.

Never crashes on a lost receiver or broker: an unplugged board keeps ``health``
going with ``receiver_online: false`` and is retried every 2 s, and the stream,
votes and shape tracking restart cleanly; the MQTT client reconnects by itself
and queues QoS 1 messages meanwhile.

``--fast`` replays on a virtual clock from the receiver timestamps, which runs
ahead of the wall clock, so it is only allowed with ``--dry-run`` (messages go to
stdout, never to a broker where future timestamps would block real states).
Latency from frame arrival to publish is logged as a rolling summary (PER-1).
"""
from __future__ import annotations

import argparse
import logging
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from neurawave import messages
from neurawave.frame import CsiFrame
from neurawave.gateway.model import LoadedModel, Prediction
from neurawave.gateway.occupancy import OccupancyTracker
from neurawave.health import HealthTracker
from neurawave.preprocess import Baseline
from neurawave.subcarriers import LLTF_IQ_LEN, amplitudes

log = logging.getLogger("nw-gateway")
HEALTH_EVERY_S = 2.0
STATE_EVERY_S = 5.0
RETRY_S = 2.0
LATENCY_LOG_EVERY_S = 60.0
LATENCY_KEEP = 1000  # windows in the rolling latency summary


# --- baseline -----------------------------------------------------------------

def load_baseline(path: str | Path) -> Baseline:
    """A baseline session folder, or a ``.npz`` saved with ``Baseline.save``.
    The session baseline is computed exactly as in training
    (``ml.dataset.session_baseline`` when present, else the same rule here)."""
    path = Path(path)
    if path.suffix == ".npz":
        return Baseline.load(path)
    from neurawave.sessions import load_session, read_amplitude

    s = load_session(path)
    if not s.is_baseline:
        raise SystemExit(f"{path} is not a baseline session")
    try:
        from neurawave.ml.dataset import session_baseline
    except ImportError:  # dataset module lands with B5; identical rule
        _, amp = read_amplitude(s)
        return Baseline.fit(amp)
    return session_baseline(s)


# --- MQTT ---------------------------------------------------------------------

class Publisher:
    """Publishes contract messages on their topics. Never raises."""

    def __init__(self, client, site: str, room: str) -> None:
        self.client, self.site, self.room = client, site, room

    def send(self, kind: str, msg: dict) -> None:
        qos, retain = messages.PUBLISH_OPTIONS[kind]
        try:
            self.client.publish(messages.topic(self.site, self.room, kind), messages.encode(msg),
                                qos=qos, retain=retain)
        except Exception as exc:  # a broken client must not stop the gateway
            log.warning("publish %s failed: %s", kind, exc)


class PrintClient:
    """``--dry-run``: prints ``topic payload`` lines instead of publishing."""

    def __init__(self, out=None) -> None:
        self.out = out or sys.stdout

    def publish(self, topic, payload, qos, retain):
        print(topic, payload.decode("utf-8"), file=self.out, flush=True)

    def loop_stop(self):
        pass

    def disconnect(self):
        pass


def mqtt_client(address: str, client_id: str):
    """paho client that connects in the background and keeps reconnecting."""
    import paho.mqtt.client as mqtt

    host, _, port = address.partition(":")
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    c.reconnect_delay_set(min_delay=1, max_delay=10)
    c.max_queued_messages_set(1000)
    c.on_connect = lambda *a: log.info("MQTT connected to %s", address)
    c.on_disconnect = lambda *a: log.warning("MQTT disconnected; reconnecting")
    c.connect_async(host or "localhost", int(port or 1883), keepalive=30)
    c.loop_start()
    return c


# --- the gateway ----------------------------------------------------------------

class Gateway:
    """Frame-by-frame pipeline. ``on_frame`` and ``tick`` take the current time so
    replays can run on a virtual clock. Thread-safe (a ticker thread calls ``tick``)."""

    def __init__(self, room: str, gateway_id: str, model: LoadedModel, baseline: Baseline | None,
                 publisher: Publisher, health: HealthTracker) -> None:
        self.room, self.gateway_id = room, gateway_id
        self.model, self.baseline, self.pub, self.health = model, baseline, publisher, health
        self.windower = model.windower(baseline)  # raises if a needed baseline is missing
        self.follower = None
        if model.link_mode == "router":
            from neurawave.sessions import ShapeFollower
            self.follower = ShapeFollower(baseline.reference if baseline is not None else None)
        self.tracker = OccupancyTracker()
        self.lock = threading.Lock()
        self.last_health = self.last_state = float("-inf")
        self.latency_ms: deque[float] = deque(maxlen=LATENCY_KEEP)
        self.last_latency_log = float("-inf")
        self.windows = 0
        self.decoder = None  # the source's FrameDecoder, for CRC error counts
        self._clock_reset()

    def _clock_reset(self) -> None:
        self._ts_prev: int | None = None
        self._ts_wraps = 0
        self._ts_first = 0

    def _frame_seconds(self, ts_us: int) -> float:
        """Receiver time in seconds since the first frame of this stream, unwrapped
        like ``preprocess.unwrap_timestamps`` (training uses the same clock)."""
        if self._ts_prev is None:
            self._ts_first = ts_us
        elif ts_us < self._ts_prev:
            self._ts_wraps += 1 << 32
        self._ts_prev = ts_us
        return (ts_us + self._ts_wraps - self._ts_first) / 1e6

    def on_frame(self, frame: CsiFrame, now: float) -> None:
        arrived = time.perf_counter()
        with self.lock:
            frame.host_time = now
            self.health.on_frame(frame, now)
            if len(frame.iq) >= LLTF_IQ_LEN:
                amp = amplitudes(frame.iq[None], [frame.first_word_invalid])[0]
                t_s = self._frame_seconds(frame.timestamp_us)
                if self.follower is None or self.follower.accept(amp):
                    for window, _start in self.windower.push(t_s, amp):
                        pred = self.model.predict(window)
                        self._apply(pred, now)
                        self.windows += 1
                        self.latency_ms.append(1000 * (time.perf_counter() - arrived))
            self._tick(now)

    def on_disconnect(self) -> None:
        """Receiver lost: restart the stream so nothing joins across the gap."""
        with self.lock:
            self.health.on_disconnect()
            self.windower.reset()
            if self.follower is not None:
                self.follower.reset()
            self.tracker.reset_votes()
            self._clock_reset()

    def tick(self, now: float) -> None:
        with self.lock:
            self._tick(now)

    def _apply(self, pred: Prediction, now: float) -> None:
        up = self.tracker.feed(pred, now)
        for type_, data in up.events:
            self.pub.send("event", messages.event(self.room, type_, data, ts=now))
            log.info("event %s %s", type_, data)
        if up.state_changed:
            self._send_state(now)

    def _send_state(self, now: float) -> None:
        t = self.tracker
        self.pub.send("state", messages.state(
            self.room, occupancy=t.occupancy, activity=t.activity, confidence=t.confidence,
            since=t.since, model_id=self.model.model_id, gateway_id=self.gateway_id, ts=now))
        self.last_state = now

    def _tick(self, now: float) -> None:
        if now - self.last_health >= HEALTH_EVERY_S:
            if self.decoder is not None:
                self.health.on_crc_errors(self.decoder.crc_errors)
            self.pub.send("health", self.health.message(now))
            self.last_health = now
        if self.tracker.occupancy is not None and now - self.last_state >= STATE_EVERY_S:
            self._send_state(now)
        if now - self.last_latency_log >= LATENCY_LOG_EVERY_S:
            if self.latency_ms:
                log.info(self.latency_summary())
            self.last_latency_log = now

    def latency_summary(self) -> str:
        """Processing time per window over the last ``LATENCY_KEEP`` windows, from
        the frame that completed it arriving to its result being published. The
        end-to-end delay of a change adds the cleaning look-ahead
        (``windower.context`` frames), the window span and the smoothing/hold."""
        if not self.latency_ms:
            return "latency: no windows processed"
        a = np.asarray(self.latency_ms)
        look = 1000 * self.windower.context / self.windower.rate_hz
        return (f"latency over last {len(a)} windows: median {np.median(a):.1f} ms, "
                f"p95 {np.percentile(a, 95):.1f} ms, max {a.max():.1f} ms, plus {look:.0f} ms "
                f"cleaning look-ahead (PER-1 target: classified within 2000 ms)")


def receiver_clock(frames: Iterable[CsiFrame], start: float):
    """Yield ``(frame, now)`` with ``now`` from the receiver's own timestamps
    (unwrapped 32-bit microseconds), for replays faster than real time."""
    first = prev = None
    offset = 0
    for f in frames:
        if first is None:
            first = prev = f.timestamp_us
        if f.timestamp_us < prev:
            offset += 1 << 32
        prev = f.timestamp_us
        yield f, start + (f.timestamp_us + offset - first) / 1e6


def _ticker(gw: Gateway, stop: threading.Event) -> None:
    while not stop.wait(0.5):
        gw.tick(time.time())


def run_file(gw: Gateway, path: str | Path, fast: bool) -> None:
    from neurawave.sources import FileSource

    src = FileSource(path, realtime=not fast)
    gw.decoder = src.decoder
    if fast:
        for frame, now in receiver_clock(src.frames(), time.time()):
            gw.on_frame(frame, now)
        return
    stop = threading.Event()
    threading.Thread(target=_ticker, args=(gw, stop), daemon=True).start()
    try:
        for frame in src.frames():
            gw.on_frame(frame, time.time())
    finally:
        stop.set()


def run_serial(gw: Gateway, port: str) -> None:
    from neurawave.sources import SerialSource

    stop = threading.Event()
    threading.Thread(target=_ticker, args=(gw, stop), daemon=True).start()
    try:
        while True:
            src = SerialSource(port)
            gw.decoder = src.decoder
            try:
                for frame in src.frames():
                    gw.on_frame(frame, time.time())
            except Exception as exc:  # unplugged, port busy, ... (same as tools/live.py)
                log.warning("receiver lost (%s: %s); retrying every %.0f s",
                            type(exc).__name__, exc, RETRY_S)
            gw.on_disconnect()
            time.sleep(RETRY_S)
    finally:
        stop.set()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NeuraWave room gateway")
    ap.add_argument("--room", required=True)
    ap.add_argument("--site", default="lab")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--port", help="receiver serial port, e.g. /dev/ttyACM0 or COM3")
    src.add_argument("--file", help="replay a .nwraw recording in real time")
    ap.add_argument("--fast", action="store_true",
                    help="with --file and --dry-run: replay as fast as possible")
    ap.add_argument("--dry-run", action="store_true", help="print messages instead of publishing")
    ap.add_argument("--model", required=True, help="models/<model_id>")
    ap.add_argument("--baseline", help="baseline session folder or Baseline .npz")
    ap.add_argument("--mqtt", default="localhost:1883")
    ap.add_argument("--gateway-id", default=f"gw-{socket.gethostname()}")
    a = ap.parse_args(argv)
    if a.fast and not (a.file and a.dry_run):
        ap.error("--fast needs --file and --dry-run: its clock runs ahead of real time, and "
                 "future timestamps would make the server ignore the next real states")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stderr)

    model = LoadedModel.from_dir(a.model)
    baseline = load_baseline(a.baseline) if a.baseline else None
    client = PrintClient() if a.dry_run else mqtt_client(a.mqtt, f"{a.gateway_id}-{a.room}")
    gw = Gateway(a.room, a.gateway_id, model, baseline, Publisher(client, a.site, a.room),
                 HealthTracker(a.room, a.gateway_id))
    log.info("room %s, model %s (%s mode), %s", a.room, model.model_id, model.link_mode,
             "dry run" if a.dry_run else f"publishing to {a.mqtt}")
    try:
        if a.file:
            run_file(gw, a.file, a.fast)
        else:
            run_serial(gw, a.port)
    except KeyboardInterrupt:
        pass
    finally:
        log.info(gw.latency_summary())
        client.loop_stop()
        client.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
