"""Where CSI frames come from: the receiver's serial port, a recording, or a simulator.

Every source yields CsiFrame objects and can copy the raw byte stream to a sink,
so a live session can be saved as .nwraw and replayed through the same decoder.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO

import numpy as np

from .frame import CsiFrame, FrameDecoder, encode

LogHandler = Callable[[str], None]


class SerialSource:
    def __init__(self, port: str, baud: int = 921600) -> None:
        self.port = port
        self.baud = baud
        self.decoder = FrameDecoder()

    def frames(self, raw_sink: BinaryIO | None = None,
               on_log: LogHandler | None = None) -> Iterator[CsiFrame]:
        import serial

        ser = serial.Serial()
        ser.port = self.port
        ser.baudrate = self.baud
        ser.timeout = 0.05
        # Opening with DTR/RTS asserted holds many ESP32 boards in reset.
        ser.dtr = False
        ser.rts = False
        ser.open()
        try:
            while True:
                data = ser.read(max(1, ser.in_waiting))
                if not data:
                    continue
                if raw_sink is not None:
                    raw_sink.write(data)
                yield from self.decoder.feed(data, time.time())
                if on_log is not None:
                    for line in self.decoder.drain_logs():
                        on_log(line)
        finally:
            ser.close()


class FileSource:
    """Replays a .nwraw recording, optionally at its original speed."""

    def __init__(self, path: str | Path, realtime: bool = False) -> None:
        self.path = Path(path)
        self.realtime = realtime
        self.decoder = FrameDecoder()

    def frames(self, raw_sink: BinaryIO | None = None,
               on_log: LogHandler | None = None) -> Iterator[CsiFrame]:
        start_wall = time.monotonic()
        first_ts: int | None = None
        with self.path.open("rb") as f:
            while chunk := f.read(65536):
                if raw_sink is not None:
                    raw_sink.write(chunk)
                for frame in self.decoder.feed(chunk):
                    if self.realtime:
                        if first_ts is None:
                            first_ts = frame.timestamp_us
                        due = ((frame.timestamp_us - first_ts) & 0xFFFFFFFF) / 1e6
                        delay = due - (time.monotonic() - start_wall)
                        if delay > 0:
                            time.sleep(delay)
                    frame.host_time = time.time()
                    yield frame
                if on_log is not None:
                    for line in self.decoder.drain_logs():
                        on_log(line)


# Activity -> (person path amplitude, path length swing in metres, swing rate in Hz)
_ACTIVITIES = {
    "empty": (0.0, 0.0, 0.0),
    "still": (0.25, 0.01, 0.3),
    "walking": (0.45, 1.2, 0.8),
    "sitting": (0.35, 0.3, 0.4),
}


class Simulator:
    """Synthetic LLTF CSI from a few static paths plus one moving person.

    For developing the gateway and dashboard without hardware only. It is not a
    physical model and must never be used for training or evaluation results.
    """

    def __init__(self, schedule: list[tuple[str, float]] | None = None,
                 rate_hz: float = 100.0, node_id: int = 1, drop_prob: float = 0.01,
                 seed: int = 0, loop: bool = True) -> None:
        self.schedule = schedule or [("empty", 10), ("walking", 8), ("still", 10),
                                     ("walking", 5), ("empty", 10)]
        for name, _ in self.schedule:
            if name not in _ACTIVITIES:
                raise ValueError(f"unknown activity {name!r}")
        self.rate_hz = rate_hz
        self.node_id = node_id
        self.drop_prob = drop_prob
        self.loop = loop
        self.rng = np.random.default_rng(seed)
        k = np.where(np.arange(64) < 32, np.arange(64), np.arange(64) - 64)
        self._freq = k * 312.5e3              # baseband offset of each subcarrier
        self._rf = 2.437e9 + self._freq       # channel 6 carrier plus offset
        self._active = (np.abs(k) <= 26) & (k != 0)
        self._static = [(1.0, 10e-9), (0.6, 35e-9), (0.35, 70e-9)]

    def activity_at(self, t: float) -> str:
        total = sum(d for _, d in self.schedule)
        if self.loop:
            t %= total
        for name, duration in self.schedule:
            if t < duration:
                return name
            t -= duration
        return self.schedule[-1][0]

    def _csi(self, t: float, activity: str) -> np.ndarray:
        h = np.zeros(64, dtype=np.complex64)
        for a, tau in self._static:
            h += a * np.exp(-2j * np.pi * self._freq * tau)
        amp, swing_m, swing_hz = _ACTIVITIES[activity]
        if amp:
            path_m = 6.0 + swing_m * np.sin(2 * np.pi * swing_hz * t)
            h += amp * np.exp(-2j * np.pi * self._rf * path_m / 3e8)
        h *= 18.0
        h += self.rng.normal(0, 0.6, 64) + 1j * self.rng.normal(0, 0.6, 64)
        h[~self._active] = 0
        iq = np.empty(128, dtype=np.int8)
        iq[0::2] = np.clip(np.round(h.imag), -128, 127)
        iq[1::2] = np.clip(np.round(h.real), -128, 127)
        return iq

    def frames(self, raw_sink: BinaryIO | None = None, on_log: LogHandler | None = None,
               realtime: bool = True) -> Iterator[CsiFrame]:
        start = time.monotonic()
        seq = 0
        n = 0
        while True:
            t = n / self.rate_hz
            if not self.loop and t >= sum(d for _, d in self.schedule):
                return
            n += 1
            seq += 1
            if self.rng.random() < self.drop_prob:
                continue
            if realtime:
                delay = t - (time.monotonic() - start)
                if delay > 0:
                    time.sleep(delay)
            frame = CsiFrame(
                node_id=self.node_id, seq=seq, timestamp_us=int(t * 1e6) & 0xFFFFFFFF,
                rssi=int(-45 + self.rng.normal(0, 1)), noise_floor=-95, channel=6,
                flags=0, rate=11, iq=self._csi(t, self.activity_at(t)), host_time=time.time(),
            )
            if raw_sink is not None:
                raw_sink.write(encode(frame))
            yield frame
