"""Binary CSI frames sent by the receiver firmware (shared/frame_spec.md).

The encoder mirrors firmware/components/nw_frame/nw_frame.c. Frames start with a
magic number and end with a CRC so the decoder can resynchronise around the
board's text log lines, which share the same UART.
"""
from __future__ import annotations

import binascii
import re
import struct
from dataclasses import dataclass

import numpy as np

MAGIC = 0x4E570001
MAGIC_BYTES = struct.pack("<I", MAGIC)
VERSION = 1
HEADER = struct.Struct("<IHBBIIbbBBB3x")
CRC = struct.Struct("<H")
MAX_IQ_LEN = 1024

FLAG_FIRST_WORD_INVALID = 0x01
FLAG_HT = 0x02
FLAG_HT40 = 0x04

_MAX_LOG_LINE = 512
# Terminal escape sequences and control bytes (the ESP32 ROM prints some at boot).
_CONTROL = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|[\x00-\x08\x0b-\x1f\x7f\ufffd]")


def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE, as computed by nw_crc16_ccitt() in the firmware."""
    return binascii.crc_hqx(data, 0xFFFF)


@dataclass(slots=True)
class CsiFrame:
    node_id: int
    seq: int
    timestamp_us: int
    rssi: int
    noise_floor: int
    channel: int
    flags: int
    rate: int
    iq: np.ndarray  # int8, per subcarrier: imaginary then real
    host_time: float = 0.0

    @property
    def first_word_invalid(self) -> bool:
        return bool(self.flags & FLAG_FIRST_WORD_INVALID)

    @property
    def n_subcarriers(self) -> int:
        return len(self.iq) // 2

    def to_complex(self) -> np.ndarray:
        v = self.iq.astype(np.float32).reshape(-1, 2)
        return v[:, 1] + 1j * v[:, 0]


def encode(frame: CsiFrame) -> bytes:
    iq = np.asarray(frame.iq, dtype=np.int8).tobytes()
    if len(iq) > MAX_IQ_LEN or len(iq) % 2:
        raise ValueError(f"invalid I/Q length {len(iq)}")
    body = HEADER.pack(
        MAGIC, len(iq), VERSION, frame.node_id, frame.seq & 0xFFFFFFFF,
        frame.timestamp_us & 0xFFFFFFFF, frame.rssi, frame.noise_floor,
        frame.channel, frame.flags, frame.rate,
    ) + iq
    return body + CRC.pack(crc16(body))


class FrameDecoder:
    """Incremental decoder for a serial byte stream of frames mixed with log text."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._text = bytearray()
        self._logs: list[str] = []
        self.frames = 0
        self.crc_errors = 0
        self.skipped_bytes = 0

    def feed(self, data: bytes, host_time: float = 0.0) -> list[CsiFrame]:
        self._buf += data
        out: list[CsiFrame] = []
        while True:
            start = self._buf.find(MAGIC_BYTES)
            if start < 0:
                # Keep a possible partial magic at the end of the buffer.
                self._skip(max(0, len(self._buf) - (len(MAGIC_BYTES) - 1)))
                break
            self._skip(start)
            if len(self._buf) < HEADER.size:
                break
            fields = HEADER.unpack_from(self._buf)
            iq_len, version = fields[1], fields[2]
            if version != VERSION or iq_len > MAX_IQ_LEN or iq_len % 2:
                self._skip(1)
                continue
            body_len = HEADER.size + iq_len
            if len(self._buf) < body_len + CRC.size:
                break
            body = bytes(self._buf[:body_len])
            (crc,) = CRC.unpack_from(self._buf, body_len)
            if crc != crc16(body):
                self.crc_errors += 1
                self._skip(1)
                continue
            del self._buf[:body_len + CRC.size]
            self.frames += 1
            out.append(CsiFrame(
                node_id=fields[3], seq=fields[4], timestamp_us=fields[5],
                rssi=fields[6], noise_floor=fields[7], channel=fields[8],
                flags=fields[9], rate=fields[10],
                iq=np.frombuffer(body, dtype=np.int8, offset=HEADER.size).copy(),
                host_time=host_time,
            ))
        return out

    def drain_logs(self) -> list[str]:
        """Board log lines seen between frames since the last call."""
        logs, self._logs = self._logs, []
        return logs

    def _skip(self, n: int) -> None:
        if n <= 0:
            return
        self._text += self._buf[:n]
        del self._buf[:n]
        self.skipped_bytes += n
        *lines, rest = self._text.split(b"\n")
        for line in lines:
            text = _CONTROL.sub("", line.decode("utf-8", "replace")).strip()
            if text:
                self._logs.append(text)
        self._text = bytearray(rest[-_MAX_LOG_LINE:])


class LinkStats:
    """Packets received and lost, from frame sequence numbers (PER-5)."""

    def __init__(self) -> None:
        self.received = 0
        self.lost = 0
        self.resets = 0
        self._last: int | None = None

    def update(self, seq: int) -> None:
        if self._last is not None:
            gap = (seq - self._last) & 0xFFFFFFFF
            if gap == 0:
                return
            if gap < 0x80000000:
                self.lost += gap - 1
            else:
                self.resets += 1  # board restarted, sequence began again
        self._last = seq
        self.received += 1

    @property
    def loss_ratio(self) -> float:
        total = self.received + self.lost
        return self.lost / total if total else 0.0
