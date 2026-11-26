/*
 * NeuraWave CSI frame encoder, shared by all receiver firmware.
 * Layout: shared/frame_spec.md. Plain C so it also builds on the host for tests.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#define NW_FRAME_MAGIC       0x4E570001u
#define NW_FRAME_VERSION     1
#define NW_FRAME_HEADER_SIZE 24
#define NW_FRAME_CRC_SIZE    2
#define NW_FRAME_MAX_IQ      1024
#define NW_FRAME_MAX_SIZE    (NW_FRAME_HEADER_SIZE + NW_FRAME_MAX_IQ + NW_FRAME_CRC_SIZE)

#define NW_FLAG_FIRST_WORD_INVALID 0x01
#define NW_FLAG_HT                 0x02
#define NW_FLAG_HT40               0x04

typedef struct {
    uint8_t node_id;
    uint32_t seq;
    uint32_t timestamp_us;
    int8_t rssi;
    int8_t noise_floor;
    uint8_t channel;
    uint8_t flags;
    uint8_t rate;
} nw_frame_hdr_t;

uint16_t nw_crc16_ccitt(const uint8_t *data, size_t len);

/* Writes one frame into out. Returns its size, or 0 if out is too small or
 * iq_len is invalid. */
size_t nw_frame_encode(uint8_t *out, size_t out_cap, const nw_frame_hdr_t *hdr,
                       const int8_t *iq, uint16_t iq_len);
