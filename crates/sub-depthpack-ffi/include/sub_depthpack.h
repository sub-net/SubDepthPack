/*
 * SubDepthPack C99 API
 * Copyright (c) 2026 Sub-Net e.U. and SubDepthPack contributors
 * SPDX-License-Identifier: LicenseRef-MITNC-1.1
 */

#ifndef SUB_DEPTHPACK_H
#define SUB_DEPTHPACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_DEPTHPACK_VERSION_MAJOR 0
#define SUB_DEPTHPACK_VERSION_MINOR 4
#define SUB_DEPTHPACK_VERSION_PATCH 0
#define SUB_DEPTHPACK_VERSION_STRING "0.4.0"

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

#define SUB_DEPTHPACK_ALICE_FIDELITY_GEOMETRIC 0
#define SUB_DEPTHPACK_ALICE_FIDELITY_BIT_EXACT_F32 1

typedef struct sub_depthpack_alice_config {
    float coord_quant_m;
    float min_range_m;
    float max_offset_m;
    uint32_t min_horiz_res;
    uint32_t max_horiz_res;
    uint32_t max_azimuth_cols;
    uint16_t range_scale_mm;
    uint8_t fidelity;
    uint8_t reserved;
} sub_depthpack_alice_config_t;

typedef struct sub_depthpack_alice_model sub_depthpack_alice_model_t;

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
 *
 * Preconditions:
 * - `pixels` must be non-NULL, aligned to alignof(uint16_t), and point to
 *   `width * height * frame_count` initialized uint16_t samples.
 * - `opts`, if non-NULL, must be properly aligned and initialized.
 * - `out` and `out_len` must be non-NULL, properly aligned, writable, and mutually
 *   non-aliasing with each other and all input buffers.
 *
 * Ownership:
 * - On SUB_DEPTHPACK_OK, caller owns `*out` (`*out_len` bytes) and must release it
 *   exactly once via sub_depthpack_free(*out, *out_len) (never free() or
 *   sub_depthpack_free_u16()).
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
 *
 * Preconditions:
 * - `sdp` must be non-NULL and point to `sdp_len` initialized bytes (sdp_len >= 1).
 * - `out_pixels` and `out_count` must be non-NULL, properly aligned, and writable.
 * - `out_width` and `out_height`, if non-NULL, must be properly aligned and writable.
 * - All non-NULL output pointers must be mutually non-aliasing and disjoint from `sdp`.
 *
 * Ownership:
 * - On SUB_DEPTHPACK_OK, caller owns `*out_pixels` (`*out_count` uint16_t samples) and
 *   must release it exactly once via sub_depthpack_free_u16(*out_pixels, *out_count)
 *   (never free() or sub_depthpack_free()).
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

/*
 * Parse and validate the 48-byte SDP1 header into `*out_info`.
 *
 * Preconditions:
 * - `sdp` must be non-NULL and point to `sdp_len` initialized bytes (sdp_len >= 1).
 * - `out_info` must be non-NULL, properly aligned, writable, and disjoint from `sdp`.
 */
int32_t sub_depthpack_info(
    const uint8_t *sdp,
    size_t sdp_len,
    sub_depthpack_info_t *out_info
);

/*
 * Release a byte buffer returned by sub_depthpack_encode_u16(). NULL is a no-op.
 * If non-NULL, `buf` and `len` must match the exact values returned by
 * sub_depthpack_encode_u16(), and each buffer must be freed at most once.
 */
void sub_depthpack_free(uint8_t *buf, size_t len);

/*
 * Release a u16 pixel buffer returned by sub_depthpack_decode_u16(). NULL is a no-op.
 * If non-NULL, `buf` and `count` must match the exact values returned by
 * sub_depthpack_decode_u16(), and each buffer must be freed at most once.
 */
void sub_depthpack_free_u16(uint16_t *buf, size_t count);

/*
 * Release a float buffer returned by sub_depthpack_alice_decode_xyz(). NULL is a no-op.
 * If non-NULL, `count` must be `out_point_count * 3` matching the exact allocation returned
 * by sub_depthpack_alice_decode_xyz(), and each buffer must be freed at most once.
 */
void sub_depthpack_free_f32(float *buf, size_t count);

/*
 * Estimate spinning LiDAR beam intrinsics from an uncalibrated right-handed point cloud
 * of `point_count` contiguous `[x, y, z]` float triples (SI metres).
 * Pass `cfg == NULL` for default estimation parameters.
 *
 * Ownership:
 * - On SUB_DEPTHPACK_OK, caller owns `*out_model` and must release it exactly once via
 *   sub_depthpack_alice_model_free(*out_model).
 */
int32_t sub_depthpack_alice_estimate(
    const float *xyz,
    size_t point_count,
    const sub_depthpack_alice_config_t *cfg,
    sub_depthpack_alice_model_t **out_model,
    uint32_t *out_beam_count,
    uint32_t *out_azimuth_cols
);

/*
 * Release an opaque model returned by sub_depthpack_alice_estimate(). NULL is a no-op.
 */
void sub_depthpack_alice_model_free(sub_depthpack_alice_model_t *model);

/*
 * Project and encode `point_count` `[x, y, z]` float triples using `model` into an ALRI v1
 * container wrapping an unmodified SDP1 v1 stream.
 * Pass `cfg == NULL` and/or `opts == NULL` for defaults.
 *
 * Ownership:
 * - On SUB_DEPTHPACK_OK, caller owns `*out` (`*out_len` bytes) and must release it
 *   exactly once via sub_depthpack_free(*out, *out_len).
 */
int32_t sub_depthpack_alice_project_encode(
    const sub_depthpack_alice_model_t *model,
    const float *xyz,
    size_t point_count,
    const sub_depthpack_alice_config_t *cfg,
    const sub_depthpack_encode_opts_t *opts,
    uint8_t **out,
    size_t *out_len
);

/*
 * Decode and unproject frame `frame_idx` from an ALRI v1 container into `(*out_point_count * 3)`
 * contiguous `[x, y, z]` float triples (SI metres).
 *
 * Ownership:
 * - On SUB_DEPTHPACK_OK, caller owns `*out_xyz` (`*out_point_count * 3` floats) and must
 *   release it exactly once via sub_depthpack_free_f32(*out_xyz, *out_point_count * 3).
 */
int32_t sub_depthpack_alice_decode_xyz(
    const uint8_t *alri,
    size_t alri_len,
    uint32_t frame_idx,
    float **out_xyz,
    size_t *out_point_count
);

/*
 * Return a zero-copy view of the unmodified embedded SDP1 v1 stream inside `alri`.
 * The returned `*out_sdp1` pointer borrows from `alri` and must NOT be freed.
 */
int32_t sub_depthpack_alice_extract_sdp1(
    const uint8_t *alri,
    size_t alri_len,
    const uint8_t **out_sdp1,
    size_t *out_sdp1_len
);

#ifdef __cplusplus
}
#endif

#endif /* SUB_DEPTHPACK_H */
