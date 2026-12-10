"""Sensing link health for one room, gateway side (M18 FE-1).

    tracker = HealthTracker("A", "gw-areeb-laptop")
    tracker.on_frame(frame)               # every decoded frame
    tracker.on_crc_errors(decoder.crc_errors)
    tracker.on_disconnect()               # serial port lost
    publish(tracker.message())            # every 2 s, messages.health(...)

The server turns `receiver_online: false`, or no message for 10 s, into the
Offline state (the low-priority alert of M18 FE-2), so nothing is raised here.
on_frame and message may be called from different threads.
"""
from __future__ import annotations

import threading
import time
from collections import deque

from . import messages
from .frame import CsiFrame, LinkStats

RATE_WINDOW_S = 1.0     # packet_rate: frames received in the last second
LOSS_WINDOW_S = 10.0    # loss_ratio: recent, so an old outage does not linger
STALE_AFTER_S = 3.0     # receiver_online false after this long without frames


class HealthTracker:
    def __init__(self, room: str, gateway_id: str) -> None:
        self.room = room
        self.gateway_id = gateway_id
        self.link = LinkStats()                       # totals since start
        self._lock = threading.Lock()
        self._recent: deque[tuple[float, int]] = deque()  # (host_time, frames lost before it)
        self._last: CsiFrame | None = None
        self._last_time: float | None = None
        self._connected = False
        self._crc_errors = 0

    def on_frame(self, frame: CsiFrame, now: float | None = None) -> None:
        """Call for every decoded frame, including ones too short for amplitude."""
        if now is None:
            now = frame.host_time or time.time()
        with self._lock:
            lost_before = self.link.lost
            self.link.update(frame.seq)
            self._recent.append((now, self.link.lost - lost_before))
            self._last, self._last_time = frame, now
            self._connected = True

    def on_crc_errors(self, total: int) -> None:
        """Cumulative CRC error count from the FrameDecoder (it counts, we report)."""
        with self._lock:
            self._crc_errors = int(total)

    def on_disconnect(self) -> None:
        """The serial port went away; the next frame marks the receiver online again."""
        with self._lock:
            self._connected = False

    def message(self, now: float | None = None) -> dict:
        """A health message for this moment, built and validated by messages.health()."""
        now = time.time() if now is None else now
        with self._lock:
            while self._recent and self._recent[0][0] < now - LOSS_WINDOW_S:
                self._recent.popleft()
            online = (self._connected and self._last_time is not None
                      and now - self._last_time <= STALE_AFTER_S)
            rate = sum(1 for t, _ in self._recent if t >= now - RATE_WINDOW_S)
            received = len(self._recent)
            lost = sum(n for _, n in self._recent)
            last = self._last
            return messages.health(
                self.room, gateway_id=self.gateway_id, receiver_online=online,
                packet_rate=float(rate) if online else 0.0,
                loss_ratio=lost / (received + lost) if received + lost else 0.0,
                rssi=last.rssi if last else None, channel=last.channel if last else None,
                crc_errors=self._crc_errors,
                last_frame_ts=round(self._last_time, 3) if self._last_time is not None else None,
                ts=now)
