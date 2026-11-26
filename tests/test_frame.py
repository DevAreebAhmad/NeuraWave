import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from neurawave.frame import CsiFrame, FrameDecoder, LinkStats, encode

ROOT = Path(__file__).resolve().parents[1]


def make_frame(seq: int = 1) -> CsiFrame:
    return CsiFrame(node_id=2, seq=seq, timestamp_us=1000 * seq, rssi=-50,
                    noise_floor=-92, channel=6, flags=1, rate=11,
                    iq=np.arange(-64, 64, dtype=np.int8))


def test_round_trip():
    frames = FrameDecoder().feed(encode(make_frame(5)))
    assert len(frames) == 1
    f = frames[0]
    assert (f.seq, f.rssi, f.channel, f.first_word_invalid) == (5, -50, 6, True)
    np.testing.assert_array_equal(f.iq, np.arange(-64, 64, dtype=np.int8))


def test_resyncs_around_log_text_and_split_reads():
    stream = b"I (10) boot: hello\n" + encode(make_frame(1)) + b"W (20) nw_rx: stat\n" + encode(make_frame(2))
    dec = FrameDecoder()
    frames = []
    for i in range(0, len(stream), 7):  # arbitrary chunking, as from a serial port
        frames += dec.feed(stream[i:i + 7])
    assert [f.seq for f in frames] == [1, 2]
    assert dec.drain_logs() == ["I (10) boot: hello", "W (20) nw_rx: stat"]


def test_corrupted_frame_is_dropped():
    bad = bytearray(encode(make_frame(1)))
    bad[30] ^= 0xFF
    dec = FrameDecoder()
    frames = dec.feed(bytes(bad) + encode(make_frame(2)))
    assert [f.seq for f in frames] == [2]
    assert dec.crc_errors == 1


def test_link_stats_counts_gaps_and_wrap():
    link = LinkStats()
    for seq in [0xFFFFFFFE, 0xFFFFFFFF, 0, 3, 4]:
        link.update(seq)
    assert link.received == 5
    assert link.lost == 2
    link.update(0)  # board reboot
    assert link.resets == 1 and link.lost == 2


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
def test_firmware_encoder_matches_python_decoder(tmp_path):
    comp = ROOT / "firmware" / "components" / "nw_frame"
    exe = tmp_path / "encode"
    subprocess.run(["cc", "-std=c99", "-Wall", "-Werror", "-I", str(comp / "include"),
                    str(comp / "nw_frame.c"), str(ROOT / "tests" / "c" / "encode_main.c"),
                    "-o", str(exe)], check=True)
    stream = subprocess.run([str(exe)], check=True, capture_output=True).stdout
    dec = FrameDecoder()
    frames = dec.feed(stream)
    assert [f.seq for f in frames] == [0xFFFFFFFE, 0xFFFFFFFF]
    f = frames[0]
    assert (f.node_id, f.timestamp_us, f.rssi, f.noise_floor, f.channel, f.flags, f.rate) == \
        (7, 123456789, -42, -95, 11, 3, 3)
    np.testing.assert_array_equal(f.iq, np.arange(-64, 64, dtype=np.int8))
    assert dec.crc_errors == 0
    assert len(dec.drain_logs()) == 2
