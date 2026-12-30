/*
 * SubDepthPack C99 API
 * Copyright (c) 2026 Sub-Net e.U. and SubDepthPack contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef SUB_DEPTHPACK_H
#define SUB_DEPTHPACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_DEPTHPACK_VERSION_MAJOR 0
#define SUB_DEPTHPACK_VERSION_MINOR 2
#define SUB_DEPTHPACK_VERSION_PATCH 0
#define SUB_DEPTHPACK_VERSION_STRING "0.2.0"

#define SUB_DEPTHPACK_OK 0
#define SUB_DEPTHPACK_ERR_NULL -1
#define SUB_DEPTHPACK_ERR_ARG -2
#define SUB_DEPTHPACK_ERR_CODEC -3
#define SUB_DEPTHPACK_ERR_PANIC -4

#define SUB_DEPTHPACK_CHANNEL_DEPTH_MM 0
#define SUB_DEPTHPACK_CHANNEL_THERMAL_MK 1
#define SUB_DEPTHPACK_CHANNEL_LIDAR_RANGE_MM 2
#define SUB_DEPTHPACK_CHANNEL_NEAR_IR_U16 3
#define SUB_DEPTHPACK_CHANNEL_GENERIC_U16 4

#define SUB_DEPTHPACK_PRED_HORIZ_DELTA 0
#define SUB_DEPTHPACK_PRED_MED_2D 1
#define SUB_DEPTHPACK_PRED_AUTO 2

#define SUB_DEPTHPACK_BACKEND_SIMD_PFOR 0
#define SUB_DEPTHPACK_BACKEND_RECOIL_RANS 1
#define SUB_DEPTHPACK_BACKEND_AUTO_SMALLEST 2

typedef struct sub_depthpack_encode_opts {
    uint8_t channel_kind;
    uint8_t predictor;
    uint8_t backend;
    uint16_t quant_step;
    uint16_t zero_value;
    uint32_t unit_scale_num;
    uint32_t unit_scale_den;
    int32_t unit_offset;
    uint32_t keyframe_interval;
} sub_depthpack_encode_opts_t;

typedef struct sub_depthpack_info {
    uint8_t version;
    uint8_t channel_kind;
    uint8_t predictor;
    uint8_t entropy_backend;
    uint32_t width;
    uint32_t height;
    uint32_t frame_count;
    uint16_t quant_step;
    uint16_t zero_value;
    uint32_t unit_scale_num;
    uint32_t unit_scale_den;
    int32_t unit_offset;
    uint64_t total_payload;
    uint32_t header_crc32;
} sub_depthpack_info_t;

/* NUL-terminated crate version. Does not change the last error. */
const char *sub_depthpack_version(void);

/*
 * Thread-local message from the last failed call on this thread, or "".
 * The pointer stays valid until the next fallible call on the same thread.
 */
const char *sub_depthpack_error(void);

/* Last integer status from a fallible call on this thread. */
int32_t sub_depthpack_error_code(void);

/*
 * Encode `frame_count` contiguous row-major u16 frames (`width * height * frame_count`
 * samples) into a newly allocated SDP1 byte buffer.
 * Pass `opts == NULL` for default options (DEPTH_MM, MED_2D, RECOIL_RANS, lossless).
 * Caller must release `*out` with sub_depthpack_free(*out, *out_len).
 */
int32_t sub_depthpack_encode_u16(
    const uint16_t *pixels,
    uint32_t width,
    uint32_t height,
    uint32_t frame_count,
    const sub_depthpack_encode_opts_t *opts,
    uint8_t **out,
    size_t *out_len
);

/*
 * Decode frame `frame_idx` from an SDP1 stream into a newly allocated row-major
 * u16 buffer. `out_width` and `out_height` are optional (may be NULL).
 * Caller must release `*out_pixels` with sub_depthpack_free_u16(*out_pixels, *out_count).
 */
int32_t sub_depthpack_decode_u16(
    const uint8_t *sdp,
    size_t sdp_len,
    uint32_t frame_idx,
    uint16_t **out_pixels,
    size_t *out_count,
    uint32_t *out_width,
    uint32_t *out_height
);

/* Parse and validate the 48-byte SDP1 header into `*out_info`. */
int32_t sub_depthpack_info(
    const uint8_t *sdp,
    size_t sdp_len,
    sub_depthpack_info_t *out_info
);

/* Release a byte buffer returned by sub_depthpack_encode_u16(). NULL is ignored. */
void sub_depthpack_free(uint8_t *buf, size_t len);

/* Release a u16 pixel buffer returned by sub_depthpack_decode_u16(). NULL is ignored. */
void sub_depthpack_free_u16(uint16_t *buf, size_t count);

#ifdef __cplusplus
}
#endif

#endif /* SUB_DEPTHPACK_H */
