# NeuraWave CSI frame format, version 1

Every CSI packet the receiver captures is sent to the room gateway over USB serial
(921600 baud, 8N1) as one binary frame. The board's text log lines share the same
UART, so frames start with a magic number and end with a CRC; the gateway decoder
skips anything between frames and shows it as board log output.

The format follows the idea of RuView's ADR-018 frame (magic, node, sequence, RSSI,
then raw I/Q) with a length field and CRC added for a shared serial link.

All multi-byte fields are little-endian.

| Offset | Size | Type | Field | Notes |
|---|---|---|---|---|
| 0 | 4 | u32 | magic | `0x4E570001` |
| 4 | 2 | u16 | iq_len | bytes of I/Q data that follow the header (even, at most 1024) |
| 6 | 1 | u8 | version | `1` |
| 7 | 1 | u8 | node_id | receiver ID, set in firmware config |
| 8 | 4 | u32 | seq | increments for every CSI packet accepted by the receiver; gaps mean frames were dropped on the board or the link |
| 12 | 4 | u32 | timestamp_us | `rx_ctrl.timestamp`, the radio's microsecond clock (wraps every ~71 minutes) |
| 16 | 1 | i8 | rssi | dBm |
| 17 | 1 | i8 | noise_floor | dBm |
| 18 | 1 | u8 | channel | primary 2.4 GHz channel |
| 19 | 1 | u8 | flags | bit 0: first word invalid; bit 1: HT (802.11n) packet; bit 2: 40 MHz |
| 20 | 1 | u8 | rate | PHY rate code from `rx_ctrl.rate` |
| 21 | 3 | — | reserved | zero |
| 24 | iq_len | i8[] | iq | raw ESP-IDF CSI buffer: per subcarrier, imaginary then real |
| 24 + iq_len | 2 | u16 | crc | CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over bytes 0 to 23 + iq_len |

## Subcarrier layout (ESP32, LLTF only, 20 MHz)

With only the LLTF enabled the buffer is 128 bytes: 64 subcarriers in the order
0..31, then -32..-1. The gateway keeps the 52 subcarriers -26..-1 and 1..26
(dropping DC and the guard bands). Pilots (±7, ±21) are kept by default because
their CSI is a valid channel estimate; they can be dropped with `drop_pilots=True`.

When the "first word invalid" flag is set, the first 4 bytes (subcarriers 0 and 1)
are unreliable; the gateway copies subcarrier 2's amplitude into subcarrier 1.

## Recording files

`.nwraw` files hold the serial byte stream exactly as received, including board log
lines, so a recording can be replayed through the same decoder as live data. Each
has a `.json` sidecar with the session metadata.
