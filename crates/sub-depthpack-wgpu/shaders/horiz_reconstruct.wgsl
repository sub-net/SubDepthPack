// Portable WGSL compute shader for SDP1 HORIZ_DELTA scanline reconstruction.
//
// Supports I-frames and adaptive I/P-scan P-frames with zero-bitmask hole skipping,
// arbitrary odd or even frame widths (zero data races on packed `u16` pairs via atomic
// boundary writes), optional dequantization (`quant_step > 1`), and optional direct
// metric `f32` depth conversion (`(raw * unit_scale_num) / unit_scale_den + unit_offset`,
// mapping invalid/`zero_value` samples to `0.0`).
//
// Spatial orientation contract:
//   Row-major `pixels[row * width + col]`, top-left origin (`row = 0` top, `col = 0` left).
//   Packed `u16` output stores `(pixel[2*k] | (pixel[2*k + 1] << 16))` in `out_u16_packed[k]`.
//
// Entry points:
//   1. `compute_row_seeds`: Single-workgroup tiled segmented prefix scan resolving each
//      scanline's incoming `prev_row_first` seed across I-frame chains and P-frame temporal
//      resets.
//   2. `reconstruct_rows`: Parallel per-scanline reconstruction (1 thread per scanline)
//      writing packed `u16` pairs and optionally metric `f32` depth.
//   3. `dequant_convert`: Parallel per-pair post-pass for `quant_step > 1` sequences that
//      transforms quantized reference `u16` pairs into dequantized `u16` and/or metric `f32`.

struct HorizParams {
    width: u32,
    height: u32,
    zero_value: u32,
    // Bitfields:
    //   bit 0 (1u) : is_p_frame
    //   bit 1 (2u) : all_valid
    //   bit 2 (4u) : prev_all_valid
    //   bit 3 (8u) : write_f32
    //   bit 4 (16u): write_u16
    flags: u32,
    quant_step: u32,
    unit_scale: f32,
    unit_offset: f32,
    _pad0: u32,
};

struct RowMeta {
    res_offset: u32,
    // bits 0..31: valid pixel count in row; bit 31: is_temporal (1 = temporal row in P-frame)
    valid_and_mode: u32,
    first_col: u32,
    seed: i32,
};

@group(0) @binding(0) var<uniform> params: HorizParams;
@group(0) @binding(1) var<storage, read> residuals: array<i32>;
@group(0) @binding(2) var<storage, read> cur_mask: array<u32>;
@group(0) @binding(3) var<storage, read> prev_u16_packed: array<u32>;
@group(0) @binding(4) var<storage, read> prev_mask: array<u32>;
@group(0) @binding(5) var<storage, read_write> row_meta: array<RowMeta>;
@group(0) @binding(6) var<storage, read_write> out_u16_packed: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> out_f32: array<f32>;

var<workgroup> wg_reset_a: array<u32, 256>;
var<workgroup> wg_val_a: array<i32, 256>;
var<workgroup> wg_reset_b: array<u32, 256>;
var<workgroup> wg_val_b: array<i32, 256>;
var<workgroup> wg_carry_val: i32;

fn mask_bit_cur(idx: u32) -> bool {
    return ((cur_mask[idx >> 5u] >> (idx & 31u)) & 1u) != 0u;
}

fn mask_bit_prev(idx: u32) -> bool {
    return ((prev_mask[idx >> 5u] >> (idx & 31u)) & 1u) != 0u;
}

fn read_prev_u16(idx: u32) -> u32 {
    let word = prev_u16_packed[idx >> 1u];
    return (word >> ((idx & 1u) * 16u)) & 0xffffu;
}

fn apply_dequant(raw_u16: u32, quant_step: u32) -> u32 {
    if (quant_step <= 1u) {
        return raw_u16;
    }
    return min(raw_u16 * quant_step, 65535u);
}

fn to_metric_f32(u16_val: u32, is_valid: bool) -> f32 {
    if (!is_valid || u16_val == params.zero_value) {
        return 0.0;
    }
    return f32(u16_val) * params.unit_scale + params.unit_offset;
}

// Pass 1: Tiled 256-lane segmented prefix scan over rows `0..height` to compute each
// scanline's incoming `prev_row_first` seed. Must be dispatched with `(1, 1, 1)`.
@compute @workgroup_size(256)
fn compute_row_seeds(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let height = params.height;
    let width = params.width;
    let is_p_frame = (params.flags & 1u) != 0u;
    let prev_all_valid = (params.flags & 4u) != 0u;

    if (lid == 0u) {
        wg_carry_val = 0;
    }
    workgroupBarrier();

    let num_tiles = (height + 255u) >> 8u;
    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let base = tile << 8u;
        let r = base + lid;

        var my_reset: u32 = 0u;
        var my_val: i32 = 0;
        if (r < height) {
            let rm = row_meta[r];
            let valid_cnt = rm.valid_and_mode & 0x7fffffffu;
            let is_temp = (rm.valid_and_mode >> 31u) != 0u;
            if (valid_cnt > 0u) {
                let d0 = residuals[rm.res_offset];
                let idx0 = r * width + rm.first_col;
                if (is_p_frame && is_temp && (prev_all_valid || mask_bit_prev(idx0))) {
                    my_reset = 1u;
                    my_val = i32(read_prev_u16(idx0)) + d0;
                } else {
                    my_reset = 0u;
                    my_val = d0;
                }
            }
        }

        wg_reset_a[lid] = my_reset;
        wg_val_a[lid] = my_val;
        workgroupBarrier();

        // 8-step double-buffered Hillis-Steele inclusive segmented scan (log2(256) = 8).
        for (var step: u32 = 0u; step < 8u; step = step + 1u) {
            let offset = 1u << step;
            let use_a_as_src = (step & 1u) == 0u;
            var r_cur: u32;
            var v_cur: i32;
            if (use_a_as_src) {
                r_cur = wg_reset_a[lid];
                v_cur = wg_val_a[lid];
            } else {
                r_cur = wg_reset_b[lid];
                v_cur = wg_val_b[lid];
            }

            var out_r = r_cur;
            var out_v = v_cur;
            if (lid >= offset && r_cur == 0u) {
                var r_prev: u32;
                var v_prev: i32;
                if (use_a_as_src) {
                    r_prev = wg_reset_a[lid - offset];
                    v_prev = wg_val_a[lid - offset];
                } else {
                    r_prev = wg_reset_b[lid - offset];
                    v_prev = wg_val_b[lid - offset];
                }
                out_r = r_prev;
                out_v = v_prev + v_cur;
            }

            if (use_a_as_src) {
                wg_reset_b[lid] = out_r;
                wg_val_b[lid] = out_v;
            } else {
                wg_reset_a[lid] = out_r;
                wg_val_a[lid] = out_v;
            }
            workgroupBarrier();
        }

        // Convert inclusive scan in `wg_*_a` into exclusive `seed` with incoming `wg_carry_val`.
        let carry = wg_carry_val;
        var seed = carry;
        if (lid > 0u) {
            let prev_r = wg_reset_a[lid - 1u];
            let prev_v = wg_val_a[lid - 1u];
            seed = select(carry + prev_v, prev_v, prev_r != 0u);
        }
        if (r < height) {
            row_meta[r].seed = seed;
        }
        workgroupBarrier();

        if (lid == 255u) {
            let last_r = wg_reset_a[255u];
            let last_v = wg_val_a[255u];
            wg_carry_val = select(carry + last_v, last_v, last_r != 0u);
        }
        workgroupBarrier();
    }
}

// Pass 2: Parallel per-scanline reconstruction (1 invocation per scanline).
@compute @workgroup_size(64)
fn reconstruct_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= params.height) {
        return;
    }

    let width = params.width;
    let zero_val = params.zero_value;
    let is_p_frame = (params.flags & 1u) != 0u;
    let all_valid = (params.flags & 2u) != 0u;
    let prev_all_valid = (params.flags & 4u) != 0u;
    let write_f32 = (params.flags & 8u) != 0u;
    let quant_step = params.quant_step;

    let rm = row_meta[r];
    let valid_cnt = rm.valid_and_mode & 0x7fffffffu;
    let is_temporal = (rm.valid_and_mode >> 31u) != 0u;
    var res_pos = rm.res_offset;
    var last_valid = rm.seed;
    let row_off = r * width;

    // Fast path for completely empty (all-invalid) scanlines.
    if (valid_cnt == 0u) {
        let zero_pair = zero_val | (zero_val << 16u);
        var c: u32 = 0u;
        if ((row_off & 1u) != 0u) {
            atomicOr(&out_u16_packed[row_off >> 1u], zero_val << 16u);
            if (write_f32) {
                out_f32[row_off] = 0.0;
            }
            c = 1u;
        }
        while (c + 1u < width) {
            let idx = row_off + c;
            atomicStore(&out_u16_packed[idx >> 1u], zero_pair);
            if (write_f32) {
                out_f32[idx] = 0.0;
                out_f32[idx + 1u] = 0.0;
            }
            c = c + 2u;
        }
        if (c < width) {
            let idx = row_off + c;
            atomicOr(&out_u16_packed[idx >> 1u], zero_val);
            if (write_f32) {
                out_f32[idx] = 0.0;
            }
        }
        return;
    }

    var c: u32 = 0u;

    // Leading odd-aligned pixel (only when `width` is odd and `r` is odd).
    if ((row_off & 1u) != 0u) {
        let idx = row_off;
        let cur_valid = all_valid || mask_bit_cur(idx);
        var out_u16 = zero_val;
        if (cur_valid) {
            let d = residuals[res_pos];
            res_pos = res_pos + 1u;
            var pred = last_valid;
            if (is_p_frame && is_temporal && (prev_all_valid || mask_bit_prev(idx))) {
                pred = i32(read_prev_u16(idx));
            }
            let raw_val = pred + d;
            last_valid = raw_val;
            out_u16 = apply_dequant(u32(clamp(raw_val, 0, 65535)), quant_step);
        }
        atomicOr(&out_u16_packed[idx >> 1u], out_u16 << 16u);
        if (write_f32) {
            out_f32[idx] = to_metric_f32(out_u16, cur_valid);
        }
        c = 1u;
    }

    // Interior aligned pairs: `(row_off + c)` is guaranteed even, owning the full `u32` word.
    while (c + 1u < width) {
        let idx0 = row_off + c;
        let valid0 = all_valid || mask_bit_cur(idx0);
        var u16_0 = zero_val;
        if (valid0) {
            let d0 = residuals[res_pos];
            res_pos = res_pos + 1u;
            var pred0 = last_valid;
            if (is_p_frame && is_temporal && (prev_all_valid || mask_bit_prev(idx0))) {
                pred0 = i32(read_prev_u16(idx0));
            }
            let raw0 = pred0 + d0;
            last_valid = raw0;
            u16_0 = apply_dequant(u32(clamp(raw0, 0, 65535)), quant_step);
        }

        let idx1 = idx0 + 1u;
        let valid1 = all_valid || mask_bit_cur(idx1);
        var u16_1 = zero_val;
        if (valid1) {
            let d1 = residuals[res_pos];
            res_pos = res_pos + 1u;
            var pred1 = last_valid;
            if (is_p_frame && is_temporal && (prev_all_valid || mask_bit_prev(idx1))) {
                pred1 = i32(read_prev_u16(idx1));
            }
            let raw1 = pred1 + d1;
            last_valid = raw1;
            u16_1 = apply_dequant(u32(clamp(raw1, 0, 65535)), quant_step);
        }

        atomicStore(&out_u16_packed[idx0 >> 1u], u16_0 | (u16_1 << 16u));
        if (write_f32) {
            out_f32[idx0] = to_metric_f32(u16_0, valid0);
            out_f32[idx1] = to_metric_f32(u16_1, valid1);
        }
        c = c + 2u;
    }

    // Trailing even-aligned single pixel (only when `width` is odd and `r` is even).
    if (c < width) {
        let idx = row_off + c;
        let cur_valid = all_valid || mask_bit_cur(idx);
        var out_u16 = zero_val;
        if (cur_valid) {
            let d = residuals[res_pos];
            res_pos = res_pos + 1u;
            var pred = last_valid;
            if (is_p_frame && is_temporal && (prev_all_valid || mask_bit_prev(idx))) {
                pred = i32(read_prev_u16(idx));
            }
            let raw_val = pred + d;
            last_valid = raw_val;
            out_u16 = apply_dequant(u32(clamp(raw_val, 0, 65535)), quant_step);
        }
        atomicOr(&out_u16_packed[idx >> 1u], out_u16);
        if (write_f32) {
            out_f32[idx] = to_metric_f32(out_u16, cur_valid);
        }
    }
}

// Pass 3 (used only for `quant_step > 1` sequences): dequantize a quantized reference
// frame (`prev_u16_packed`) into final `out_u16_packed` and/or `out_f32`.
@compute @workgroup_size(256)
fn dequant_convert(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let pixel_count = params.width * params.height;
    let word_count = (pixel_count + 1u) >> 1u;
    let w = gid.y * (num_wg.x * 256u) + gid.x;
    if (w >= word_count) {
        return;
    }

    let all_valid = (params.flags & 2u) != 0u;
    let write_f32 = (params.flags & 8u) != 0u;
    let write_u16 = (params.flags & 16u) != 0u;
    let quant_step = params.quant_step;
    let zero_val = params.zero_value;

    let packed = prev_u16_packed[w];
    let idx0 = w << 1u;
    let valid0 = all_valid || mask_bit_cur(idx0);
    let raw0 = packed & 0xffffu;
    let out0 = select(zero_val, apply_dequant(raw0, quant_step), valid0);

    var out1: u32 = 0u;
    let idx1 = idx0 + 1u;
    if (idx1 < pixel_count) {
        let valid1 = all_valid || mask_bit_cur(idx1);
        let raw1 = packed >> 16u;
        out1 = select(zero_val, apply_dequant(raw1, quant_step), valid1);
        if (write_f32) {
            out_f32[idx1] = to_metric_f32(out1, valid1);
        }
    }

    if (write_u16) {
        atomicStore(&out_u16_packed[w], out0 | (out1 << 16u));
    }
    if (write_f32) {
        out_f32[idx0] = to_metric_f32(out0, valid0);
    }
}
