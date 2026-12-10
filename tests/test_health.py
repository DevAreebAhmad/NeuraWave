import numpy as np
import pytest

from neurawave import messages
from neurawave.frame import CsiFrame
from neurawave.health import HealthTracker


def frame(seq, rssi=-50, channel=6):
    return CsiFrame(node_id=1, seq=seq, timestamp_us=seq * 10_000, rssi=rssi, noise_floor=-95,
                    channel=channel, flags=0, rate=11, iq=np.zeros(128, dtype=np.int8))


def test_before_any_frame_is_offline():
    m = HealthTracker("A", "gw").message(now=100.0)
    messages.validate("health", m)
    assert m["receiver_online"] is False and m["packet_rate"] == 0.0
    assert m["rssi"] is None and m["last_frame_ts"] is None


def test_rate_loss_and_link_fields():
    h = HealthTracker("A", "gw")
    seqs = [s for s in range(1, 201) if s % 10 != 0]       # every 10th frame lost
    for i, s in enumerate(seqs):
        h.on_frame(frame(s, rssi=-54, channel=1), now=100.0 + i / 90)
    h.on_crc_errors(3)
    now = 100.0 + (len(seqs) - 1) / 90
    m = h.message(now=now)
    assert m["receiver_online"] is True
    assert m["packet_rate"] == pytest.approx(91, abs=1)
    assert m["loss_ratio"] == pytest.approx(0.1, abs=0.01)
    assert (m["rssi"], m["channel"], m["crc_errors"]) == (-54, 1, 3)
    assert m["last_frame_ts"] == pytest.approx(now, abs=1e-3)


def test_old_loss_ages_out():
    h = HealthTracker("A", "gw")
    h.on_frame(frame(1), now=0.0)
    h.on_frame(frame(50), now=1.0)                          # 48 lost
    for s in range(51, 151):
        h.on_frame(frame(s), now=1.0 + (s - 50) / 100)
    assert h.message(now=2.0)["loss_ratio"] > 0.2
    for s in range(151, 1300):
        h.on_frame(frame(s), now=2.0 + (s - 150) / 100)
    assert h.message(now=13.4)["loss_ratio"] == 0.0


def test_offline_after_disconnect_and_when_stale():
    h = HealthTracker("A", "gw")
    h.on_frame(frame(1), now=10.0)
    assert h.message(now=12.9)["receiver_online"] is True
    stale = h.message(now=13.5)
    assert stale["receiver_online"] is False and stale["packet_rate"] == 0.0
    h.on_disconnect()
    assert h.message(now=10.5)["receiver_online"] is False
    h.on_frame(frame(2), now=20.0)
    assert h.message(now=20.1)["receiver_online"] is True
