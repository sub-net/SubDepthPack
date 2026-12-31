/*
 * C99 smoke test for libsub_depthpack.
 *
 * cc -std=c99 -Wall -Wextra -Werror -pedantic smoke_c_ffi.c \
 *    -Icrates/sub-depthpack-ffi/include -L<libdir> -Wl,-rpath,<libdir> -lsub_depthpack
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sub_depthpack.h"

int main(void) {
    const char *ver = sub_depthpack_version();
    const uint32_t w = 64;
    const uint32_t h = 48;
    const uint32_t frames = 3;
    const size_t per_frame = (size_t)w * (size_t)h;
    const size_t total = per_frame * (size_t)frames;
    uint16_t *src = NULL;
    uint8_t *sdp = NULL;
    size_t sdp_len = 0;
    sub_depthpack_info_t info;
    sub_depthpack_encode_opts_t opts;
    int32_t rc;
    uint32_t f, r, c;

    if (!ver || strcmp(ver, SUB_DEPTHPACK_VERSION_STRING) != 0) {
        fprintf(stderr, "smoke: version mismatch\n");
        return 1;
    }
    printf("version %s\n", ver);

    rc = sub_depthpack_encode_u16(NULL, w, h, 1, NULL, &sdp, &sdp_len);
    if (rc != SUB_DEPTHPACK_ERR_NULL || sub_depthpack_error_code() != SUB_DEPTHPACK_ERR_NULL) {
        fprintf(stderr, "smoke: expected ERR_NULL, got %d\n", rc);
        return 1;
    }
    if (!sub_depthpack_error() || sub_depthpack_error()[0] == '\0') {
        fprintf(stderr, "smoke: expected error string after NULL encode\n");
        return 1;
    }

    src = (uint16_t *)malloc(total * sizeof(uint16_t));
    if (!src) {
        fprintf(stderr, "smoke: malloc failed\n");
        return 1;
    }
    for (f = 0; f < frames; f++) {
        for (r = 0; r < h; r++) {
            for (c = 0; c < w; c++) {
                size_t idx = (size_t)f * per_frame + (size_t)r * (size_t)w + (size_t)c;
                if (r < 8 || ((c + f) % 19 == 0)) {
                    src[idx] = 0;
                } else {
                    src[idx] = (uint16_t)(1800u + r * 20u + c * 3u + f * 2u);
                }
            }
        }
    }

    opts.channel_kind = SUB_DEPTHPACK_CHANNEL_DEPTH_MM;
    opts.predictor = SUB_DEPTHPACK_PRED_MED_2D;
    opts.backend = SUB_DEPTHPACK_BACKEND_RECOIL_RANS;
    opts.quant_step = 1;
    opts.zero_value = 0;
    opts.unit_scale_num = 1;
    opts.unit_scale_den = 1000;
    opts.unit_offset = 0;
    opts.keyframe_interval = 10;

    rc = sub_depthpack_encode_u16(src, w, h, frames, &opts, &sdp, &sdp_len);
    if (rc != SUB_DEPTHPACK_OK || !sdp || sdp_len < 48) {
        fprintf(stderr, "smoke: encode failed: %s\n", sub_depthpack_error());
        free(src);
        return 1;
    }
    if (memcmp(sdp, "SDP1", 4) != 0) {
        fprintf(stderr, "smoke: encoded magic is not SDP1\n");
        sub_depthpack_free(sdp, sdp_len);
        free(src);
        return 1;
    }
    printf("encoded %zu bytes for %u frames\n", sdp_len, frames);

    memset(&info, 0, sizeof(info));
    rc = sub_depthpack_info(sdp, sdp_len, &info);
    if (rc != SUB_DEPTHPACK_OK || info.width != w || info.height != h || info.frame_count != frames) {
        fprintf(stderr, "smoke: info failed: %s\n", sub_depthpack_error());
        sub_depthpack_free(sdp, sdp_len);
        free(src);
        return 1;
    }

    for (f = 0; f < frames; f++) {
        uint16_t *dec = NULL;
        size_t dec_count = 0;
        uint32_t dec_w = 0;
        uint32_t dec_h = 0;
        rc = sub_depthpack_decode_u16(sdp, sdp_len, f, &dec, &dec_count, &dec_w, &dec_h);
        if (rc != SUB_DEPTHPACK_OK || !dec || dec_count != per_frame || dec_w != w || dec_h != h) {
            fprintf(stderr, "smoke: decode frame %u failed: %s\n", f, sub_depthpack_error());
            sub_depthpack_free_u16(dec, dec_count);
            sub_depthpack_free(sdp, sdp_len);
            free(src);
            return 1;
        }
        if (memcmp(dec, src + (size_t)f * per_frame, per_frame * sizeof(uint16_t)) != 0) {
            fprintf(stderr, "smoke: bit-exact mismatch on frame %u\n", f);
            sub_depthpack_free_u16(dec, dec_count);
            sub_depthpack_free(sdp, sdp_len);
            free(src);
            return 1;
        }
        sub_depthpack_free_u16(dec, dec_count);
    }

    sub_depthpack_free(sdp, sdp_len);
    free(src);

    /* Additive ALICE-LRI C99 round-trip check. */
    {
        const uint32_t cols = 256;
        const size_t n_pts = 2u * (size_t)cols;
        float *xyz = (float *)malloc(n_pts * 3u * sizeof(float));
        sub_depthpack_alice_model_t *model = NULL;
        uint32_t beam_count = 0;
        uint32_t azimuth_cols = 0;
        uint8_t *alri = NULL;
        size_t alri_len = 0;
        const uint8_t *sdp_view = NULL;
        size_t sdp_view_len = 0;
        float *dec_xyz = NULL;
        size_t dec_pts = 0;
        uint32_t b, u;
        if (!xyz) {
            fprintf(stderr, "smoke: malloc xyz failed\n");
            return 1;
        }
        for (b = 0; b < 2; b++) {
            double phi = (b == 0) ? -0.12 : 0.12;
            for (u = 0; u < cols; u++) {
                double th = (6.283185307179586 * (double)u) / (double)cols;
                double rad = 10.0 + 2.0 * cos(th);
                size_t k = ((size_t)b * (size_t)cols + (size_t)u) * 3u;
                xyz[k] = (float)(rad * cos(phi) * cos(th));
                xyz[k + 1u] = (float)(rad * cos(phi) * sin(th));
                xyz[k + 2u] = (float)(rad * sin(phi));
            }
        }
        rc = sub_depthpack_alice_estimate(xyz, n_pts, NULL, &model, &beam_count, &azimuth_cols);
        if (rc != SUB_DEPTHPACK_OK || !model || beam_count != 2u || azimuth_cols != cols) {
            fprintf(stderr, "smoke: alice_estimate failed: %s\n", sub_depthpack_error());
            free(xyz);
            return 1;
        }
        rc = sub_depthpack_alice_project_encode(model, xyz, n_pts, NULL, NULL, &alri, &alri_len);
        if (rc != SUB_DEPTHPACK_OK || !alri || alri_len < 48u || memcmp(alri, "ALRI", 4) != 0) {
            fprintf(stderr, "smoke: alice_project_encode failed: %s\n", sub_depthpack_error());
            sub_depthpack_alice_model_free(model);
            free(xyz);
            return 1;
        }
        rc = sub_depthpack_alice_extract_sdp1(alri, alri_len, &sdp_view, &sdp_view_len);
        if (rc != SUB_DEPTHPACK_OK || !sdp_view || sdp_view_len < 48u || memcmp(sdp_view, "SDP1", 4) != 0) {
            fprintf(stderr, "smoke: alice_extract_sdp1 failed: %s\n", sub_depthpack_error());
            sub_depthpack_free(alri, alri_len);
            sub_depthpack_alice_model_free(model);
            free(xyz);
            return 1;
        }
        rc = sub_depthpack_alice_decode_xyz(alri, alri_len, 0u, &dec_xyz, &dec_pts);
        if (rc != SUB_DEPTHPACK_OK || !dec_xyz || dec_pts != n_pts) {
            fprintf(stderr, "smoke: alice_decode_xyz failed: %s\n", sub_depthpack_error());
            sub_depthpack_free(alri, alri_len);
            sub_depthpack_alice_model_free(model);
            free(xyz);
            return 1;
        }
        sub_depthpack_free_f32(dec_xyz, dec_pts * 3u);
        sub_depthpack_free(alri, alri_len);
        sub_depthpack_alice_model_free(model);
        free(xyz);
    }

    printf("smoke_c_ffi: PASS\n");
    return 0;
}
