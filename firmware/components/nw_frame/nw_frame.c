#include "nw_frame.h"

#include <string.h>

uint16_t nw_crc16_ccitt(const uint8_t *data, size_t len)
{
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; b++) {
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

static void put_u16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static void put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

size_t nw_frame_encode(uint8_t *out, size_t out_cap, const nw_frame_hdr_t *hdr,
                       const int8_t *iq, uint16_t iq_len)
{
    if (iq_len > NW_FRAME_MAX_IQ || (iq_len & 1)) {
        return 0;
    }
    size_t total = NW_FRAME_HEADER_SIZE + iq_len + NW_FRAME_CRC_SIZE;
    if (out_cap < total) {
        return 0;
    }

    put_u32(&out[0], NW_FRAME_MAGIC);
    put_u16(&out[4], iq_len);
    out[6] = NW_FRAME_VERSION;
    out[7] = hdr->node_id;
    put_u32(&out[8], hdr->seq);
    put_u32(&out[12], hdr->timestamp_us);
    out[16] = (uint8_t)hdr->rssi;
    out[17] = (uint8_t)hdr->noise_floor;
    out[18] = hdr->channel;
    out[19] = hdr->flags;
    out[20] = hdr->rate;
    memset(&out[21], 0, 3);
    memcpy(&out[NW_FRAME_HEADER_SIZE], iq, iq_len);

    size_t body = NW_FRAME_HEADER_SIZE + iq_len;
    put_u16(&out[body], nw_crc16_ccitt(out, body));
    return total;
}
