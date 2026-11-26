/* Host build of the firmware encoder: writes two frames to stdout for the
 * Python decoder to check (tests/test_frame.py). */
#include <stdio.h>

#include "nw_frame.h"

int main(void)
{
    int8_t iq[128];
    for (int i = 0; i < 128; i++) {
        iq[i] = (int8_t)(i - 64);
    }
    nw_frame_hdr_t hdr = {
        .node_id = 7, .seq = 0xFFFFFFFEu, .timestamp_us = 123456789u,
        .rssi = -42, .noise_floor = -95, .channel = 11,
        .flags = NW_FLAG_FIRST_WORD_INVALID | NW_FLAG_HT, .rate = 3,
    };
    uint8_t out[NW_FRAME_MAX_SIZE];
    for (int n = 0; n < 2; n++) {
        size_t len = nw_frame_encode(out, sizeof(out), &hdr, iq, sizeof(iq));
        fputs("I (123) wifi: log text between frames\n", stdout);
        fwrite(out, 1, len, stdout);
        hdr.seq++;
    }
    return 0;
}
