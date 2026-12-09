"""``nw-gateway``: the program the demo runs (M5 FE-1, FE-2, FE-4; M6 FE-1, FE-2, FE-3, FE-5).

    uv run nw-gateway --room A --site lab --port /dev/ttyACM0 \\
        --model models/rf-occupancy-20261218-01 \\
        --baseline data/sessions/A-20261220-baseline --mqtt localhost:1883
    uv run nw-gateway --room A --file data/sessions/A-20261215-S01-03/raw.nwraw \\
        --model models/<id> --baseline <baseline> [--fast]

Per frame: amplitude (``subcarriers.amplitudes``) -> ``StreamWindower(200, 25)``
-> each window cleaned with ``preprocess.clean()`` as in training -> model ->
majority of 3 windows -> 3 s occupancy hold -> MQTT. ``state`` on every change
and at least every 5 s, ``event`` for ``occupancy_changed`` and ``visit_ended``,
``health`` every 2 s, all built with ``neurawave.messages``.

Never crashes on a lost receiver or broker: an unplugged board keeps ``health``
going with ``receiver_online: false`` and is retried every 2 s; the MQTT client
reconnects by itself and queues QoS 1 messages meanwhile.

``--file`` replays a recording at its own speed (for the dashboard), or with
``--fast`` as fast as possible on a clock taken from the receiver timestamps
(for tests). Latency from frame arrival to publish is logged (PER-1).
"""
from __future__ import annotations

import argparse
import logging
import socket
import threading
import time
from collections import deque
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from neurawave import messages
from neurawave.frame import CsiFrame, LinkStats
from neurawave.gateway.model import LoadedModel, Prediction
from neurawave.gateway.occupancy import OccupancyTracker
from neurawave.preprocess import Baseline
from neurawave.subcarriers import LLTF_IQ_LEN, amplitudes
from neurawave.windows import HOP, WINDOW, StreamWindower

log = logging.getLogger("nw-gateway")
HEALTH_EVERY_S = 2.0
STATE_EVERY_S = 5.0
RETRY_S = 2.0


# --- health -------------------------------------------------------------------

class InterimHealthTracker:
    """Stand-in with the interface of Areeb's ``health.HealthTracker`` (task A6).

    Used only while ``neurawave.health`` is not merged; delete it then. Rate over
    the last second, loss from ``LinkStats``, offline after a disconnect or 3 s
    without frames.
    """

    def __init__(self, room: str, gateway_id: str) -> None:
        self.room, self.gateway_id = room, gateway_id
        self.link = LinkStats()
        self.arrivals: deque[float] = deque()
        self.last: CsiFrame | None = None
        self.online = False
        self.crc_errors = 0

    def on_frame(self, frame: CsiFrame) -> None:
        self.link.update(frame.seq)
        self.arrivals.append(frame.host_time)
        self.last, self.online = frame, True

    def on_disconnect(self) -> None:
        self.online = False

    def message(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        while self.arrivals and self.arrivals[0] < now - 1.0:
            self.arrivals.popleft()
        last_ts = self.last.host_time if self.last else None
        online = self.online and last_ts is not None and now - last_ts <= 3.0
        return messages.health(
            self.room, gateway_id=self.gateway_id, receiver_online=online,
            packet_rate=float(len(self.arrivals)) if online else 0.0,
            loss_ratio=self.link.loss_ratio, rssi=self.last.rssi if self.last else None,
            channel=self.last.channel if self.last else None, crc_errors=self.crc_errors,
            last_frame_ts=round(last_ts, 3) if last_ts is not None else None, ts=now)


def make_health_tracker(room: str, gateway_id: str):
    try:
        from neurawave.health import HealthTracker  # Areeb, task A6
    except ImportError:
        log.warning("neurawave.health not available yet; using the interim health tracker")
        return InterimHealthTracker(room, gateway_id)
    return HealthTracker(room, gateway_id)


# --- baseline -----------------------------------------------------------------

def load_baseline(path: str | Path) -> Baseline:
    """A baseline session folder (needs ``neurawave.sessions``) or a ``.npz`` saved
    with ``Baseline.save``. The session baseline is ``Baseline.fit`` on the raw
    amplitude of the day's empty-room recording, as in training (interfaces 3.4)."""
    path = Path(path)
    if path.suffix == ".npz":
        return Baseline.load(path)
    try:
        from neurawave.sessions import load_session
    except ImportError as exc:
        raise SystemExit("--baseline <session folder> needs neurawave.sessions (Areeb, task A2). "
                         "Until it is merged pass a .npz made with Baseline.save().") from exc
    from neurawave.ml.dataset import session_baseline  # the same baseline as training
    try:
        return session_baseline(load_session(path))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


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
                 publisher: Publisher, health) -> None:
        if model.needs_baseline and baseline is None:
            raise ValueError(f"{model.model_id} was trained with a baseline; pass --baseline")
        self.room, self.gateway_id = room, gateway_id
        self.model, self.baseline, self.pub, self.health = model, baseline, publisher, health
        self.tracker = OccupancyTracker()
        self.windower = StreamWindower(WINDOW, HOP)
        self.lock = threading.Lock()
        self.last_health = self.last_state = float("-inf")
        self.latency_ms: list[float] = []
        self.windows = 0
        self.decoder = None  # the source's FrameDecoder, for CRC error counts

    def on_frame(self, frame: CsiFrame, now: float) -> None:
        with self.lock:
            if len(frame.iq) < LLTF_IQ_LEN:
                return
            frame.host_time = now
            self.health.on_frame(frame)
            amp = amplitudes(frame.iq[None], [frame.first_word_invalid])[0]
            for w in self.windower.push(amp):
                started = time.perf_counter()
                pred = self.model.predict(self.model.clean_window(w, self.baseline))
                self._apply(pred, now)
                self.windows += 1
                self.latency_ms.append(1000 * (time.perf_counter() - started))
            self._tick(now)

    def on_disconnect(self) -> None:
        with self.lock:
            self.health.on_disconnect()
            self.windower = StreamWindower(WINDOW, HOP)  # never join windows across a gap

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
            if self.decoder is not None and hasattr(self.health, "crc_errors"):
                self.health.crc_errors = self.decoder.crc_errors
            self.pub.send("health", self.health.message(now))
            self.last_health = now
        if self.tracker.occupancy is not None and now - self.last_state >= STATE_EVERY_S:
            self._send_state(now)

    def latency_summary(self) -> str:
        """Processing time per window, from the last frame of a window arriving to
        its result being published. Add the window's own 2 s span and the hop for
        the end-to-end delay of a change."""
        if not self.latency_ms:
            return "latency: no windows processed"
        a = np.asarray(self.latency_ms)
        return (f"latency over {len(a)} windows: median {np.median(a):.1f} ms, "
                f"p95 {np.percentile(a, 95):.1f} ms, max {a.max():.1f} ms "
                f"(PER-1 target: classified within 2000 ms)")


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
    src.add_argument("--file", help="replay a .nwraw recording")
    ap.add_argument("--fast", action="store_true", help="with --file: replay as fast as possible")
    ap.add_argument("--model", required=True, help="models/<model_id>")
    ap.add_argument("--baseline", help="baseline session folder or Baseline .npz")
    ap.add_argument("--mqtt", default="localhost:1883")
    ap.add_argument("--gateway-id", default=f"gw-{socket.gethostname()}")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    model = LoadedModel.from_dir(a.model)
    baseline = load_baseline(a.baseline) if a.baseline else None
    client = mqtt_client(a.mqtt, f"{a.gateway_id}-{a.room}")
    gw = Gateway(a.room, a.gateway_id, model, baseline, Publisher(client, a.site, a.room),
                 make_health_tracker(a.room, a.gateway_id))
    log.info("room %s, model %s, publishing to %s", a.room, model.model_id, a.mqtt)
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
