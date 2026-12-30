// Portable WGSL compute shader for SDP1 HORIZ_DELTA scanline reconstruction.
//
// Supports single-frame and wave-batched multi-frame (up to 32 independent frames per
// dispatch) I-frames and adaptive I/P-scan P-frames with zero-bitmask hole skipping,
// arbitrary odd or even frame widths (plain coalesced `u32` stores for even widths;
// race-free atomic boundary writes for odd widths), optional dequantization
// (`quant_step > 1`), and optional direct metric `f32` depth conversion.
//
// Spatial orientation contract:
//   Row-major `pixels[row * width + col]`, top-left origin (`row = 0` top, `col = 0` left).
//   Packed `u16` output stores `(pixel[2*k] | (pixel[2*k + 1] << 16))` in `out_u16_packed[k]`.
//
// Entry points:
//   1. `compute_row_seeds`: Wave-parallel tiled segmented prefix scan (`wg_id.x` = frame slot)
//      resolving each scanline's incoming `prev_row_first` seed.
//   2. `reconstruct_all_temporal_even`: Zero-shared-memory, zero-barrier coalesced fast path
//      for even-width all-valid all-temporal P-frame waves.
//   3. `reconstruct_intra_even`: Lean even-width pure I-frame scanline reconstructor with
//      plain coalesced `u32` stores.
//   4. `reconstruct_pframe_even`: Even-width adaptive I/P-frame scanline reconstructor with
//      coalesced `u32` `prev_u16` loads and plain coalesced `u32` stores.
//   5. `reconstruct_rows`: General odd-width I/P-frame reconstructor using `atomicOr` on
//      shared row-boundary `u32` words.
//   6. `dequant_convert`: Wave-parallel per-pair post-pass for `quant_step > 1` sequences.
//
// Uses 100% baseline WebGPU 1.0 WGSL (`naga::Capabilities::empty()`).

struct WaveFrameDesc {
    // x: res_base (i32 elems), y: cur_mask_base (u32 words),
    // z: prev_u16_base (u32 words), w: prev_mask_base (u32 words)
    src_offsets: vec4<u32>,
    // x: row_meta_base (RowMeta elems), y: out_u16_base (u32 words),
    // z: out_f32_base (f32 elems), w: per-frame flags
    //   bit 0 (1u) : is_p_frame
    //   bit 1 (2u) : all_valid
    //   bit 2 (4u) : prev_all_valid
    //   bit 3 (8u) : write_f32
    //   bit 4 (16u): write_u16
    //   bit 5 (32u): all_temporal
    dst_offsets_and_flags: vec4<u32>,
};

struct HorizParams {
    width: u32,
    height: u32,
    zero_value: u32,
    frame_count: u32,
    quant_step: u32,
    unit_scale: f32,
    unit_offset: f32,
    row_wg_x: u32,
    frames: array<WaveFrameDesc, 32>,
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
// Distinct entry points bind either `out_u16_packed` (odd-width `atomicOr`) or `out_u16_plain`
// (even-width / dequant non-atomic stores) at `@group(0) @binding(6)`.
@group(0) @binding(6) var<storage, read_write> out_u16_packed: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> out_u16_plain: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_f32: array<f32>;
@group(0) @binding(8) var<storage, read_write> status_flags: array<atomic<u32>>;

var<workgroup> wg_reset_a: array<u32, 256>;
var<workgroup> wg_val_a: array<i32, 256>;
var<workgroup> wg_reset_b: array<u32, 256>;
var<workgroup> wg_val_b: array<i32, 256>;
var<workgroup> wg_carry_val: i32;
var<workgroup> wg_mask_words: array<u32, 32>;
var<workgroup> wg_prev_mask_words: array<u32, 32>;
var<workgroup> wg_chunk_pop: array<u32, 32>;
var<workgroup> wg_chunk_off: array<u32, 33>;

fn mask_bit_cur(base_word: u32, idx: u32) -> bool {
    return ((cur_mask[base_word + (idx >> 5u)] >> (idx & 31u)) & 1u) != 0u;
}

fn mask_bit_prev(base_word: u32, idx: u32) -> bool {
    return ((prev_mask[base_word + (idx >> 5u)] >> (idx & 31u)) & 1u) != 0u;
}

fn read_prev_u16(base_word: u32, idx: u32) -> u32 {
    let word = prev_u16_packed[base_word + (idx >> 1u)];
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

// Pass 1: Wave-parallel tiled 256-lane segmented prefix scan over rows `0..height` to compute
// each scanline's incoming `prev_row_first` seed. Dispatched with `(frame_count, 1, 1)`.
@compute @workgroup_size(256)
fn compute_row_seeds(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let f_idx = wg_id.x;
    if (f_idx >= params.frame_count) {
        return;
    }

    let lid = local_id.x;
    let height = params.height;
    let width = params.width;
    let fd = params.frames[f_idx];
    let res_base = fd.src_offsets.x;
    let prev_u16_base = fd.src_offsets.z;
    let prev_mask_base = fd.src_offsets.w;
    let row_meta_base = fd.dst_offsets_and_flags.x;
    let fflags = fd.dst_offsets_and_flags.w;
    let is_p_frame = (fflags & 1u) != 0u;
    let prev_all_valid = (fflags & 4u) != 0u;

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
            let rm = row_meta[row_meta_base + r];
            let valid_cnt = rm.valid_and_mode & 0x7fffffffu;
            let is_temp = (rm.valid_and_mode >> 31u) != 0u;
            if (valid_cnt > 0u) {
                let d0 = residuals[res_base + rm.res_offset];
                let idx0 = r * width + rm.first_col;
                if (is_p_frame && is_temp && (prev_all_valid || mask_bit_prev(prev_mask_base, idx0))) {
                    my_reset = 1u;
                    my_val = i32(read_prev_u16(prev_u16_base, idx0)) + d0;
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
        for (var step: u32 = 0u; step < 8u; step = step + 2u) {
            let off0 = 1u << step;
            let r_a = wg_reset_a[lid];
            let v_a = wg_val_a[lid];
            var out_r0 = r_a;
            var out_v0 = v_a;
            if (lid >= off0 && r_a == 0u) {
                out_r0 = wg_reset_a[lid - off0];
                out_v0 = wg_val_a[lid - off0] + v_a;
            }
            wg_reset_b[lid] = out_r0;
            wg_val_b[lid] = out_v0;
            workgroupBarrier();

            let off1 = 1u << (step + 1u);
            let r_b = wg_reset_b[lid];
            let v_b = wg_val_b[lid];
            var out_r1 = r_b;
            var out_v1 = v_b;
            if (lid >= off1 && r_b == 0u) {
                out_r1 = wg_reset_b[lid - off1];
                out_v1 = wg_val_b[lid - off1] + v_b;
            }
            wg_reset_a[lid] = out_r1;
            wg_val_a[lid] = out_v1;
            workgroupBarrier();
        }

        let carry = wg_carry_val;
        var seed = carry;
        if (lid > 0u) {
            let prev_r = wg_reset_a[lid - 1u];
            let prev_v = wg_val_a[lid - 1u];
            seed = select(carry + prev_v, prev_v, prev_r != 0u);
        }
        if (r < height) {
            row_meta[row_meta_base + r].seed = seed;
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

// Pass 2a: Ultra-lean zero-shared-memory, zero-barrier coalesced fast path for waves where
// every frame is even-width, all-valid, and all-temporal. Dispatched with
// `(word_wg_x, word_wg_y, frame_count)` (256 u32 words = 512 pixels per workgroup).
@compute @workgroup_size(256)
fn reconstruct_all_temporal_even(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let f_idx = wg_id.z;
    if (f_idx >= params.frame_count) {
        return;
    }

    let word_count = (params.width * params.height) >> 1u;
    let w = (wg_id.y * params.row_wg_x + wg_id.x) * 256u + local_id.x;
    if (w >= word_count) {
        return;
    }

    let fd = params.frames[f_idx];
    let res_base = fd.src_offsets.x;
    let prev_u16_base = fd.src_offsets.z;
    let out_u16_base = fd.dst_offsets_and_flags.y;
    let out_f32_base = fd.dst_offsets_and_flags.z;
    let fflags = fd.dst_offsets_and_flags.w;
    let write_f32 = (fflags & 8u) != 0u;
    let quant_step = params.quant_step;

    let pw = prev_u16_packed[prev_u16_base + w];
    let px = w << 1u;
    let raw0 = i32(pw & 0xffffu) + residuals[res_base + px];
    let raw1 = i32(pw >> 16u) + residuals[res_base + px + 1u];

    if ((bitcast<u32>(raw0) | bitcast<u32>(raw1)) > 65535u) {
        atomicOr(&status_flags[0], 1u);
    }

    let u16_0 = apply_dequant(u32(clamp(raw0, 0, 65535)), quant_step);
    let u16_1 = apply_dequant(u32(clamp(raw1, 0, 65535)), quant_step);
    out_u16_plain[out_u16_base + w] = u16_0 | (u16_1 << 16u);
    if (write_f32) {
        out_f32[out_f32_base + px] = to_metric_f32(u16_0, true);
        out_f32[out_f32_base + px + 1u] = to_metric_f32(u16_1, true);
    }
}

// Pass 2b: Lean even-width pure I-frame scanline reconstructor with plain coalesced `u32`
// stores (no P-frame registers or odd-width atomics). Dispatched with
// `(row_wg_x, row_wg_y, frame_count)`.
@compute @workgroup_size(256)
fn reconstruct_intra_even(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let f_idx = wg_id.z;
    let r = wg_id.y * params.row_wg_x + wg_id.x;
    if (f_idx >= params.frame_count || r >= params.height) {
        return;
    }

    let lid = local_id.x;
    let width = params.width;
    let pixel_count = width * params.height;
    let zero_val = params.zero_value;
    let quant_step = params.quant_step;

    let fd = params.frames[f_idx];
    let res_base = fd.src_offsets.x;
    let cur_mask_base = fd.src_offsets.y;
    let row_meta_base = fd.dst_offsets_and_flags.x;
    let out_u16_base = fd.dst_offsets_and_flags.y;
    let out_f32_base = fd.dst_offsets_and_flags.z;
    let fflags = fd.dst_offsets_and_flags.w;
    let all_valid = (fflags & 2u) != 0u;
    let write_f32 = (fflags & 8u) != 0u;

    let rm = row_meta[row_meta_base + r];
    let row_off = r * width;
    let cur_mask_end = cur_mask_base + ((pixel_count + 31u) >> 5u);

    var tile_res_off = res_base + rm.res_offset;
    var carry_val = rm.seed;
    let num_tiles = (width + 1023u) >> 10u;

    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let base = tile << 10u;
        let c0 = base + (lid << 2u);
        let c1 = c0 + 1u;
        let c2 = c0 + 2u;
        let c3 = c0 + 3u;

        var v0 = c0 < width;
        var v1 = c1 < width;
        var v2 = c2 < width;
        var v3 = c3 < width;
        var r0 = tile_res_off + (lid << 2u);

        if (!all_valid) {
            if (lid < 32u) {
                let col_start = base + (lid << 5u);
                if (col_start < width) {
                    let bit_start = row_off + col_start;
                    let w_idx = cur_mask_base + (bit_start >> 5u);
                    let bit_rem = bit_start & 31u;
                    let rem_cols = width - col_start;

                    var bits = cur_mask[w_idx] >> bit_rem;
                    if (bit_rem != 0u && (w_idx + 1u) < cur_mask_end) {
                        bits = bits | (cur_mask[w_idx + 1u] << (32u - bit_rem));
                    }
                    if (rem_cols < 32u) {
                        bits = bits & ((1u << rem_cols) - 1u);
                    }
                    wg_mask_words[lid] = bits;
                    wg_chunk_pop[lid] = countOneBits(bits);
                } else {
                    wg_mask_words[lid] = 0u;
                    wg_chunk_pop[lid] = 0u;
                }
            }
            workgroupBarrier();

            if (lid == 0u) {
                var acc: u32 = 0u;
                for (var ch: u32 = 0u; ch < 32u; ch = ch + 1u) {
                    wg_chunk_off[ch] = acc;
                    acc = acc + wg_chunk_pop[ch];
                }
                wg_chunk_off[32u] = acc;
            }
            workgroupBarrier();

            let ch = lid >> 3u;
            let bit0 = (lid & 7u) << 2u;
            let mword = wg_mask_words[ch];
            let nib = (mword >> bit0) & 0xfu;
            v0 = (nib & 1u) != 0u;
            v1 = (nib & 2u) != 0u;
            v2 = (nib & 4u) != 0u;
            v3 = (nib & 8u) != 0u;
            let intra = countOneBits(mword & ((1u << bit0) - 1u));
            r0 = tile_res_off + wg_chunk_off[ch] + intra;
            tile_res_off = tile_res_off + wg_chunk_off[32u];
        } else {
            tile_res_off = tile_res_off + min(1024u, width - base);
        }

        let r1 = r0 + select(0u, 1u, v0);
        let r2 = r1 + select(0u, 1u, v1);
        let r3 = r2 + select(0u, 1u, v2);

        var d0: i32 = 0;
        var d1: i32 = 0;
        var d2: i32 = 0;
        var d3: i32 = 0;
        if (v0) { d0 = residuals[r0]; }
        if (v1) { d1 = residuals[r1]; }
        if (v2) { d2 = residuals[r2]; }
        if (v3) { d3 = residuals[r3]; }

        let p0_v = d0;
        let p1_v = p0_v + d1;
        let p2_v = p1_v + d2;
        let p3_v = p2_v + d3;

        wg_val_a[lid] = p3_v;
        workgroupBarrier();

        for (var step: u32 = 0u; step < 8u; step = step + 2u) {
            let off0 = 1u << step;
            let va = wg_val_a[lid];
            var out0 = va;
            if (lid >= off0) {
                out0 = wg_val_a[lid - off0] + va;
            }
            wg_val_b[lid] = out0;
            workgroupBarrier();

            let off1 = 1u << (step + 1u);
            let vb = wg_val_b[lid];
            var out1 = vb;
            if (lid >= off1) {
                out1 = wg_val_b[lid - off1] + vb;
            }
            wg_val_a[lid] = out1;
            workgroupBarrier();
        }

        var thread_in = carry_val;
        if (lid > 0u) {
            thread_in = carry_val + wg_val_a[lid - 1u];
        }
        let raw0 = thread_in + p0_v;
        let raw1 = thread_in + p1_v;
        let raw2 = thread_in + p2_v;
        let raw3 = thread_in + p3_v;
        carry_val = carry_val + wg_val_a[255u];

        let oor_bits = select(0u, bitcast<u32>(raw0), v0)
            | select(0u, bitcast<u32>(raw1), v1)
            | select(0u, bitcast<u32>(raw2), v2)
            | select(0u, bitcast<u32>(raw3), v3);
        if (oor_bits > 65535u) {
            atomicOr(&status_flags[0], 1u);
        }

        let u16_0 = select(zero_val, apply_dequant(u32(clamp(raw0, 0, 65535)), quant_step), v0);
        let u16_1 = select(zero_val, apply_dequant(u32(clamp(raw1, 0, 65535)), quant_step), v1);
        let u16_2 = select(zero_val, apply_dequant(u32(clamp(raw2, 0, 65535)), quant_step), v2);
        let u16_3 = select(zero_val, apply_dequant(u32(clamp(raw3, 0, 65535)), quant_step), v3);

        if (c0 < width) {
            let idx0 = row_off + c0;
            out_u16_plain[out_u16_base + (idx0 >> 1u)] = u16_0 | (u16_1 << 16u);
            if (write_f32) {
                out_f32[out_f32_base + idx0] = to_metric_f32(u16_0, v0);
                out_f32[out_f32_base + idx0 + 1u] = to_metric_f32(u16_1, v1);
            }
        }
        if (c2 < width) {
            let idx2 = row_off + c2;
            out_u16_plain[out_u16_base + (idx2 >> 1u)] = u16_2 | (u16_3 << 16u);
            if (write_f32) {
                out_f32[out_f32_base + idx2] = to_metric_f32(u16_2, v2);
                out_f32[out_f32_base + idx2 + 1u] = to_metric_f32(u16_3, v3);
            }
        }

        if (tile + 1u < num_tiles) {
            workgroupBarrier();
        }
    }
}

// Pass 2c: Even-width adaptive I/P-frame scanline reconstructor with coalesced `u32`
// `prev_u16` loads and plain non-atomic `u32` stores. Dispatched with
// `(row_wg_x, row_wg_y, frame_count)`.
@compute @workgroup_size(256)
fn reconstruct_pframe_even(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let f_idx = wg_id.z;
    let r = wg_id.y * params.row_wg_x + wg_id.x;
    if (f_idx >= params.frame_count || r >= params.height) {
        return;
    }

    let lid = local_id.x;
    let width = params.width;
    let pixel_count = width * params.height;
    let zero_val = params.zero_value;
    let quant_step = params.quant_step;

    let fd = params.frames[f_idx];
    let res_base = fd.src_offsets.x;
    let cur_mask_base = fd.src_offsets.y;
    let prev_u16_base = fd.src_offsets.z;
    let prev_mask_base = fd.src_offsets.w;
    let row_meta_base = fd.dst_offsets_and_flags.x;
    let out_u16_base = fd.dst_offsets_and_flags.y;
    let out_f32_base = fd.dst_offsets_and_flags.z;
    let fflags = fd.dst_offsets_and_flags.w;

    let is_p_frame = (fflags & 1u) != 0u;
    let all_valid = (fflags & 2u) != 0u;
    let prev_all_valid = (fflags & 4u) != 0u;
    let write_f32 = (fflags & 8u) != 0u;
    let all_temporal = (fflags & 32u) != 0u;

    let rm = row_meta[row_meta_base + r];
    let is_temporal = (rm.valid_and_mode >> 31u) != 0u;
    let row_off = r * width;
    let mask_words = (pixel_count + 31u) >> 5u;
    let cur_mask_end = cur_mask_base + mask_words;
    let prev_mask_end = prev_mask_base + mask_words;

    var tile_res_off = res_base + rm.res_offset;
    var carry_val = rm.seed;
    let num_tiles = (width + 1023u) >> 10u;

    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let base = tile << 10u;
        let c0 = base + (lid << 2u);
        let c1 = c0 + 1u;
        let c2 = c0 + 2u;
        let c3 = c0 + 3u;

        var v0 = c0 < width;
        var v1 = c1 < width;
        var v2 = c2 < width;
        var v3 = c3 < width;
        var r0 = tile_res_off + (lid << 2u);
        var prev_nib: u32 = 0xfu;

        let need_prev_mask = is_p_frame && !prev_all_valid && !all_temporal;
        if (!all_valid || need_prev_mask) {
            if (lid < 32u) {
                let col_start = base + (lid << 5u);
                if (col_start < width) {
                    let bit_start = row_off + col_start;
                    let w_off = bit_start >> 5u;
                    let bit_rem = bit_start & 31u;
                    let rem_cols = width - col_start;

                    if (!all_valid) {
                        let w_idx = cur_mask_base + w_off;
                        var bits = cur_mask[w_idx] >> bit_rem;
                        if (bit_rem != 0u && (w_idx + 1u) < cur_mask_end) {
                            bits = bits | (cur_mask[w_idx + 1u] << (32u - bit_rem));
                        }
                        if (rem_cols < 32u) {
                            bits = bits & ((1u << rem_cols) - 1u);
                        }
                        wg_mask_words[lid] = bits;
                        wg_chunk_pop[lid] = countOneBits(bits);
                    }
                    if (need_prev_mask) {
                        let pw_idx = prev_mask_base + w_off;
                        var pbits = prev_mask[pw_idx] >> bit_rem;
                        if (bit_rem != 0u && (pw_idx + 1u) < prev_mask_end) {
                            pbits = pbits | (prev_mask[pw_idx + 1u] << (32u - bit_rem));
                        }
                        if (rem_cols < 32u) {
                            pbits = pbits & ((1u << rem_cols) - 1u);
                        }
                        wg_prev_mask_words[lid] = pbits;
                    }
                } else {
                    if (!all_valid) {
                        wg_mask_words[lid] = 0u;
                        wg_chunk_pop[lid] = 0u;
                    }
                    if (need_prev_mask) {
                        wg_prev_mask_words[lid] = 0u;
                    }
                }
            }
            workgroupBarrier();

            if (!all_valid) {
                if (lid == 0u) {
                    var acc: u32 = 0u;
                    for (var ch: u32 = 0u; ch < 32u; ch = ch + 1u) {
                        wg_chunk_off[ch] = acc;
                        acc = acc + wg_chunk_pop[ch];
                    }
                    wg_chunk_off[32u] = acc;
                }
                workgroupBarrier();

                let ch = lid >> 3u;
                let bit0 = (lid & 7u) << 2u;
                let mword = wg_mask_words[ch];
                let nib = (mword >> bit0) & 0xfu;
                v0 = (nib & 1u) != 0u;
                v1 = (nib & 2u) != 0u;
                v2 = (nib & 4u) != 0u;
                v3 = (nib & 8u) != 0u;
                let intra = countOneBits(mword & ((1u << bit0) - 1u));
                r0 = tile_res_off + wg_chunk_off[ch] + intra;
                tile_res_off = tile_res_off + wg_chunk_off[32u];
            } else {
                tile_res_off = tile_res_off + min(1024u, width - base);
            }

            if (need_prev_mask) {
                let ch = lid >> 3u;
                let bit0 = (lid & 7u) << 2u;
                prev_nib = (wg_prev_mask_words[ch] >> bit0) & 0xfu;
            }
        } else {
            tile_res_off = tile_res_off + min(1024u, width - base);
        }

        let r1 = r0 + select(0u, 1u, v0);
        let r2 = r1 + select(0u, 1u, v1);
        let r3 = r2 + select(0u, 1u, v2);

        var raw0: i32 = 0;
        var raw1: i32 = 0;
        var raw2: i32 = 0;
        var raw3: i32 = 0;

        if (all_temporal) {
            // Even width: `row_off + c0` and `row_off + c2` are always word-aligned `u16` pairs.
            if (v0 || v1) {
                let pw01 = prev_u16_packed[prev_u16_base + ((row_off + c0) >> 1u)];
                if (v0) { raw0 = i32(pw01 & 0xffffu) + residuals[r0]; }
                if (v1) { raw1 = i32(pw01 >> 16u) + residuals[r1]; }
            }
            if (v2 || v3) {
                let pw23 = prev_u16_packed[prev_u16_base + ((row_off + c2) >> 1u)];
                if (v2) { raw2 = i32(pw23 & 0xffffu) + residuals[r2]; }
                if (v3) { raw3 = i32(pw23 >> 16u) + residuals[r3]; }
            }
        } else if (!is_p_frame) {
            var d0: i32 = 0;
            var d1: i32 = 0;
            var d2: i32 = 0;
            var d3: i32 = 0;
            if (v0) { d0 = residuals[r0]; }
            if (v1) { d1 = residuals[r1]; }
            if (v2) { d2 = residuals[r2]; }
            if (v3) { d3 = residuals[r3]; }

            let p0_v = d0;
            let p1_v = p0_v + d1;
            let p2_v = p1_v + d2;
            let p3_v = p2_v + d3;

            wg_val_a[lid] = p3_v;
            workgroupBarrier();

            for (var step: u32 = 0u; step < 8u; step = step + 2u) {
                let off0 = 1u << step;
                let va = wg_val_a[lid];
                var out0 = va;
                if (lid >= off0) {
                    out0 = wg_val_a[lid - off0] + va;
                }
                wg_val_b[lid] = out0;
                workgroupBarrier();

                let off1 = 1u << (step + 1u);
                let vb = wg_val_b[lid];
                var out1 = vb;
                if (lid >= off1) {
                    out1 = wg_val_b[lid - off1] + vb;
                }
                wg_val_a[lid] = out1;
                workgroupBarrier();
            }

            var thread_in = carry_val;
            if (lid > 0u) {
                thread_in = carry_val + wg_val_a[lid - 1u];
            }
            raw0 = thread_in + p0_v;
            raw1 = thread_in + p1_v;
            raw2 = thread_in + p2_v;
            raw3 = thread_in + p3_v;
            carry_val = carry_val + wg_val_a[255u];
        } else {
            var rst0: u32 = 0u;
            var val0: i32 = 0;
            var rst1: u32 = 0u;
            var val1: i32 = 0;
            var rst2: u32 = 0u;
            var val2: i32 = 0;
            var rst3: u32 = 0u;
            var val3: i32 = 0;

            let t0 = is_temporal && (prev_all_valid || ((prev_nib & 1u) != 0u));
            let t1 = is_temporal && (prev_all_valid || ((prev_nib & 2u) != 0u));
            let t2 = is_temporal && (prev_all_valid || ((prev_nib & 4u) != 0u));
            let t3 = is_temporal && (prev_all_valid || ((prev_nib & 8u) != 0u));

            var pw01: u32 = 0u;
            if ((v0 && t0) || (v1 && t1)) {
                pw01 = prev_u16_packed[prev_u16_base + ((row_off + c0) >> 1u)];
            }
            var pw23: u32 = 0u;
            if ((v2 && t2) || (v3 && t3)) {
                pw23 = prev_u16_packed[prev_u16_base + ((row_off + c2) >> 1u)];
            }

            if (v0) {
                let d = residuals[r0];
                if (t0) {
                    rst0 = 1u;
                    val0 = i32(pw01 & 0xffffu) + d;
                } else {
                    val0 = d;
                }
            }
            if (v1) {
                let d = residuals[r1];
                if (t1) {
                    rst1 = 1u;
                    val1 = i32(pw01 >> 16u) + d;
                } else {
                    val1 = d;
                }
            }
            if (v2) {
                let d = residuals[r2];
                if (t2) {
                    rst2 = 1u;
                    val2 = i32(pw23 & 0xffffu) + d;
                } else {
                    val2 = d;
                }
            }
            if (v3) {
                let d = residuals[r3];
                if (t3) {
                    rst3 = 1u;
                    val3 = i32(pw23 >> 16u) + d;
                } else {
                    val3 = d;
                }
            }

            let p0_r = rst0;
            let p0_v = val0;
            let p1_r = select(p0_r, 1u, rst1 != 0u);
            let p1_v = select(p0_v + val1, val1, rst1 != 0u);
            let p2_r = select(p1_r, 1u, rst2 != 0u);
            let p2_v = select(p1_v + val2, val2, rst2 != 0u);
            let p3_r = select(p2_r, 1u, rst3 != 0u);
            let p3_v = select(p2_v + val3, val3, rst3 != 0u);

            wg_reset_a[lid] = p3_r;
            wg_val_a[lid] = p3_v;
            workgroupBarrier();

            for (var step: u32 = 0u; step < 8u; step = step + 2u) {
                let off0 = 1u << step;
                let r_a = wg_reset_a[lid];
                let v_a = wg_val_a[lid];
                var out_r0 = r_a;
                var out_v0 = v_a;
                if (lid >= off0 && r_a == 0u) {
                    out_r0 = wg_reset_a[lid - off0];
                    out_v0 = wg_val_a[lid - off0] + v_a;
                }
                wg_reset_b[lid] = out_r0;
                wg_val_b[lid] = out_v0;
                workgroupBarrier();

                let off1 = 1u << (step + 1u);
                let r_b = wg_reset_b[lid];
                let v_b = wg_val_b[lid];
                var out_r1 = r_b;
                var out_v1 = v_b;
                if (lid >= off1 && r_b == 0u) {
                    out_r1 = wg_reset_b[lid - off1];
                    out_v1 = wg_val_b[lid - off1] + v_b;
                }
                wg_reset_a[lid] = out_r1;
                wg_val_a[lid] = out_v1;
                workgroupBarrier();
            }

            var thread_in = carry_val;
            if (lid > 0u) {
                let pr = wg_reset_a[lid - 1u];
                let pv = wg_val_a[lid - 1u];
                thread_in = select(carry_val + pv, pv, pr != 0u);
            }
            raw0 = select(thread_in + p0_v, p0_v, p0_r != 0u);
            raw1 = select(thread_in + p1_v, p1_v, p1_r != 0u);
            raw2 = select(thread_in + p2_v, p2_v, p2_r != 0u);
            raw3 = select(thread_in + p3_v, p3_v, p3_r != 0u);
            let last_r = wg_reset_a[255u];
            let last_v = wg_val_a[255u];
            carry_val = select(carry_val + last_v, last_v, last_r != 0u);
        }

        let oor_bits = select(0u, bitcast<u32>(raw0), v0)
            | select(0u, bitcast<u32>(raw1), v1)
            | select(0u, bitcast<u32>(raw2), v2)
            | select(0u, bitcast<u32>(raw3), v3);
        if (oor_bits > 65535u) {
            atomicOr(&status_flags[0], 1u);
        }

        let u16_0 = select(zero_val, apply_dequant(u32(clamp(raw0, 0, 65535)), quant_step), v0);
        let u16_1 = select(zero_val, apply_dequant(u32(clamp(raw1, 0, 65535)), quant_step), v1);
        let u16_2 = select(zero_val, apply_dequant(u32(clamp(raw2, 0, 65535)), quant_step), v2);
        let u16_3 = select(zero_val, apply_dequant(u32(clamp(raw3, 0, 65535)), quant_step), v3);

        if (c0 < width) {
            let idx0 = row_off + c0;
            out_u16_plain[out_u16_base + (idx0 >> 1u)] = u16_0 | (u16_1 << 16u);
            if (write_f32) {
                out_f32[out_f32_base + idx0] = to_metric_f32(u16_0, v0);
                out_f32[out_f32_base + idx0 + 1u] = to_metric_f32(u16_1, v1);
            }
        }
        if (c2 < width) {
            let idx2 = row_off + c2;
            out_u16_plain[out_u16_base + (idx2 >> 1u)] = u16_2 | (u16_3 << 16u);
            if (write_f32) {
                out_f32[out_f32_base + idx2] = to_metric_f32(u16_2, v2);
                out_f32[out_f32_base + idx2 + 1u] = to_metric_f32(u16_3, v3);
            }
        }

        if (tile + 1u < num_tiles) {
            workgroupBarrier();
        }
    }
}

// Pass 2d: General odd-width per-scanline reconstruction (uses `atomicOr` on shared
// row-boundary `u32` words; target buffer must be zero-cleared prior to dispatch).
@compute @workgroup_size(256)
fn reconstruct_rows(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let f_idx = wg_id.z;
    let r = wg_id.y * params.row_wg_x + wg_id.x;
    if (f_idx >= params.frame_count || r >= params.height) {
        return;
    }

    let lid = local_id.x;
    let width = params.width;
    let pixel_count = width * params.height;
    let zero_val = params.zero_value;
    let quant_step = params.quant_step;

    let fd = params.frames[f_idx];
    let res_base = fd.src_offsets.x;
    let cur_mask_base = fd.src_offsets.y;
    let prev_u16_base = fd.src_offsets.z;
    let prev_mask_base = fd.src_offsets.w;
    let row_meta_base = fd.dst_offsets_and_flags.x;
    let out_u16_base = fd.dst_offsets_and_flags.y;
    let out_f32_base = fd.dst_offsets_and_flags.z;
    let fflags = fd.dst_offsets_and_flags.w;

    let is_p_frame = (fflags & 1u) != 0u;
    let all_valid = (fflags & 2u) != 0u;
    let prev_all_valid = (fflags & 4u) != 0u;
    let write_f32 = (fflags & 8u) != 0u;
    let all_temporal = (fflags & 32u) != 0u;

    let rm = row_meta[row_meta_base + r];
    let is_temporal = (rm.valid_and_mode >> 31u) != 0u;
    let row_off = r * width;
    let mask_words = (pixel_count + 31u) >> 5u;
    let cur_mask_end = cur_mask_base + mask_words;
    let prev_mask_end = prev_mask_base + mask_words;

    var tile_res_off = res_base + rm.res_offset;
    var carry_val = rm.seed;
    let num_tiles = (width + 1023u) >> 10u;

    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let base = tile << 10u;
        let c0 = base + (lid << 2u);
        let c1 = c0 + 1u;
        let c2 = c0 + 2u;
        let c3 = c0 + 3u;

        var v0 = c0 < width;
        var v1 = c1 < width;
        var v2 = c2 < width;
        var v3 = c3 < width;
        var r0 = tile_res_off + (lid << 2u);
        var prev_nib: u32 = 0xfu;

        let need_prev_mask = is_p_frame && !prev_all_valid && !all_temporal;
        if (!all_valid || need_prev_mask) {
            if (lid < 32u) {
                let col_start = base + (lid << 5u);
                if (col_start < width) {
                    let bit_start = row_off + col_start;
                    let w_off = bit_start >> 5u;
                    let bit_rem = bit_start & 31u;
                    let rem_cols = width - col_start;

                    if (!all_valid) {
                        let w_idx = cur_mask_base + w_off;
                        var bits = cur_mask[w_idx] >> bit_rem;
                        if (bit_rem != 0u && (w_idx + 1u) < cur_mask_end) {
                            bits = bits | (cur_mask[w_idx + 1u] << (32u - bit_rem));
                        }
                        if (rem_cols < 32u) {
                            bits = bits & ((1u << rem_cols) - 1u);
                        }
                        wg_mask_words[lid] = bits;
                        wg_chunk_pop[lid] = countOneBits(bits);
                    }
                    if (need_prev_mask) {
                        let pw_idx = prev_mask_base + w_off;
                        var pbits = prev_mask[pw_idx] >> bit_rem;
                        if (bit_rem != 0u && (pw_idx + 1u) < prev_mask_end) {
                            pbits = pbits | (prev_mask[pw_idx + 1u] << (32u - bit_rem));
                        }
                        if (rem_cols < 32u) {
                            pbits = pbits & ((1u << rem_cols) - 1u);
                        }
                        wg_prev_mask_words[lid] = pbits;
                    }
                } else {
                    if (!all_valid) {
                        wg_mask_words[lid] = 0u;
                        wg_chunk_pop[lid] = 0u;
                    }
                    if (need_prev_mask) {
                        wg_prev_mask_words[lid] = 0u;
                    }
                }
            }
            workgroupBarrier();

            if (!all_valid) {
                if (lid == 0u) {
                    var acc: u32 = 0u;
                    for (var ch: u32 = 0u; ch < 32u; ch = ch + 1u) {
                        wg_chunk_off[ch] = acc;
                        acc = acc + wg_chunk_pop[ch];
                    }
                    wg_chunk_off[32u] = acc;
                }
                workgroupBarrier();

                let ch = lid >> 3u;
                let bit0 = (lid & 7u) << 2u;
                let mword = wg_mask_words[ch];
                let nib = (mword >> bit0) & 0xfu;
                v0 = (nib & 1u) != 0u;
                v1 = (nib & 2u) != 0u;
                v2 = (nib & 4u) != 0u;
                v3 = (nib & 8u) != 0u;
                let intra = countOneBits(mword & ((1u << bit0) - 1u));
                r0 = tile_res_off + wg_chunk_off[ch] + intra;
                tile_res_off = tile_res_off + wg_chunk_off[32u];
            } else {
                tile_res_off = tile_res_off + min(1024u, width - base);
            }

            if (need_prev_mask) {
                let ch = lid >> 3u;
                let bit0 = (lid & 7u) << 2u;
                prev_nib = (wg_prev_mask_words[ch] >> bit0) & 0xfu;
            }
        } else {
            tile_res_off = tile_res_off + min(1024u, width - base);
        }

        let r1 = r0 + select(0u, 1u, v0);
        let r2 = r1 + select(0u, 1u, v1);
        let r3 = r2 + select(0u, 1u, v2);

        var raw0: i32 = 0;
        var raw1: i32 = 0;
        var raw2: i32 = 0;
        var raw3: i32 = 0;

        if (all_temporal) {
            if (v0) { raw0 = i32(read_prev_u16(prev_u16_base, row_off + c0)) + residuals[r0]; }
            if (v1) { raw1 = i32(read_prev_u16(prev_u16_base, row_off + c1)) + residuals[r1]; }
            if (v2) { raw2 = i32(read_prev_u16(prev_u16_base, row_off + c2)) + residuals[r2]; }
            if (v3) { raw3 = i32(read_prev_u16(prev_u16_base, row_off + c3)) + residuals[r3]; }
        } else if (!is_p_frame) {
            var d0: i32 = 0;
            var d1: i32 = 0;
            var d2: i32 = 0;
            var d3: i32 = 0;
            if (v0) { d0 = residuals[r0]; }
            if (v1) { d1 = residuals[r1]; }
            if (v2) { d2 = residuals[r2]; }
            if (v3) { d3 = residuals[r3]; }

            let p0_v = d0;
            let p1_v = p0_v + d1;
            let p2_v = p1_v + d2;
            let p3_v = p2_v + d3;

            wg_val_a[lid] = p3_v;
            workgroupBarrier();

            for (var step: u32 = 0u; step < 8u; step = step + 2u) {
                let off0 = 1u << step;
                let va = wg_val_a[lid];
                var out0 = va;
                if (lid >= off0) {
                    out0 = wg_val_a[lid - off0] + va;
                }
                wg_val_b[lid] = out0;
                workgroupBarrier();

                let off1 = 1u << (step + 1u);
                let vb = wg_val_b[lid];
                var out1 = vb;
                if (lid >= off1) {
                    out1 = wg_val_b[lid - off1] + vb;
                }
                wg_val_a[lid] = out1;
                workgroupBarrier();
            }

            var thread_in = carry_val;
            if (lid > 0u) {
                thread_in = carry_val + wg_val_a[lid - 1u];
            }
            raw0 = thread_in + p0_v;
            raw1 = thread_in + p1_v;
            raw2 = thread_in + p2_v;
            raw3 = thread_in + p3_v;
            carry_val = carry_val + wg_val_a[255u];
        } else {
            var rst0: u32 = 0u;
            var val0: i32 = 0;
            var rst1: u32 = 0u;
            var val1: i32 = 0;
            var rst2: u32 = 0u;
            var val2: i32 = 0;
            var rst3: u32 = 0u;
            var val3: i32 = 0;

            if (v0) {
                let d = residuals[r0];
                if (is_temporal && (prev_all_valid || ((prev_nib & 1u) != 0u))) {
                    rst0 = 1u;
                    val0 = i32(read_prev_u16(prev_u16_base, row_off + c0)) + d;
                } else {
                    val0 = d;
                }
            }
            if (v1) {
                let d = residuals[r1];
                if (is_temporal && (prev_all_valid || ((prev_nib & 2u) != 0u))) {
                    rst1 = 1u;
                    val1 = i32(read_prev_u16(prev_u16_base, row_off + c1)) + d;
                } else {
                    val1 = d;
                }
            }
            if (v2) {
                let d = residuals[r2];
                if (is_temporal && (prev_all_valid || ((prev_nib & 4u) != 0u))) {
                    rst2 = 1u;
                    val2 = i32(read_prev_u16(prev_u16_base, row_off + c2)) + d;
                } else {
                    val2 = d;
                }
            }
            if (v3) {
                let d = residuals[r3];
                if (is_temporal && (prev_all_valid || ((prev_nib & 8u) != 0u))) {
                    rst3 = 1u;
                    val3 = i32(read_prev_u16(prev_u16_base, row_off + c3)) + d;
                } else {
                    val3 = d;
                }
            }

            let p0_r = rst0;
            let p0_v = val0;
            let p1_r = select(p0_r, 1u, rst1 != 0u);
            let p1_v = select(p0_v + val1, val1, rst1 != 0u);
            let p2_r = select(p1_r, 1u, rst2 != 0u);
            let p2_v = select(p1_v + val2, val2, rst2 != 0u);
            let p3_r = select(p2_r, 1u, rst3 != 0u);
            let p3_v = select(p2_v + val3, val3, rst3 != 0u);

            wg_reset_a[lid] = p3_r;
            wg_val_a[lid] = p3_v;
            workgroupBarrier();

            for (var step: u32 = 0u; step < 8u; step = step + 2u) {
                let off0 = 1u << step;
                let r_a = wg_reset_a[lid];
                let v_a = wg_val_a[lid];
                var out_r0 = r_a;
                var out_v0 = v_a;
                if (lid >= off0 && r_a == 0u) {
                    out_r0 = wg_reset_a[lid - off0];
                    out_v0 = wg_val_a[lid - off0] + v_a;
                }
                wg_reset_b[lid] = out_r0;
                wg_val_b[lid] = out_v0;
                workgroupBarrier();

                let off1 = 1u << (step + 1u);
                let r_b = wg_reset_b[lid];
                let v_b = wg_val_b[lid];
                var out_r1 = r_b;
                var out_v1 = v_b;
                if (lid >= off1 && r_b == 0u) {
                    out_r1 = wg_reset_b[lid - off1];
                    out_v1 = wg_val_b[lid - off1] + v_b;
                }
                wg_reset_a[lid] = out_r1;
                wg_val_a[lid] = out_v1;
                workgroupBarrier();
            }

            var thread_in = carry_val;
            if (lid > 0u) {
                let pr = wg_reset_a[lid - 1u];
                let pv = wg_val_a[lid - 1u];
                thread_in = select(carry_val + pv, pv, pr != 0u);
            }
            raw0 = select(thread_in + p0_v, p0_v, p0_r != 0u);
            raw1 = select(thread_in + p1_v, p1_v, p1_r != 0u);
            raw2 = select(thread_in + p2_v, p2_v, p2_r != 0u);
            raw3 = select(thread_in + p3_v, p3_v, p3_r != 0u);
            let last_r = wg_reset_a[255u];
            let last_v = wg_val_a[255u];
            carry_val = select(carry_val + last_v, last_v, last_r != 0u);
        }

        let oor_bits = select(0u, bitcast<u32>(raw0), v0)
            | select(0u, bitcast<u32>(raw1), v1)
            | select(0u, bitcast<u32>(raw2), v2)
            | select(0u, bitcast<u32>(raw3), v3);
        if (oor_bits > 65535u) {
            atomicOr(&status_flags[0], 1u);
        }

        let u16_0 = select(zero_val, apply_dequant(u32(clamp(raw0, 0, 65535)), quant_step), v0);
        let u16_1 = select(zero_val, apply_dequant(u32(clamp(raw1, 0, 65535)), quant_step), v1);
        let u16_2 = select(zero_val, apply_dequant(u32(clamp(raw2, 0, 65535)), quant_step), v2);
        let u16_3 = select(zero_val, apply_dequant(u32(clamp(raw3, 0, 65535)), quant_step), v3);

        if (c0 < width) {
            let idx0 = row_off + c0;
            atomicOr(&out_u16_packed[out_u16_base + (idx0 >> 1u)], u16_0 << ((idx0 & 1u) * 16u));
            if (write_f32) {
                out_f32[out_f32_base + idx0] = to_metric_f32(u16_0, v0);
            }
        }
        if (c1 < width) {
            let idx1 = row_off + c1;
            atomicOr(&out_u16_packed[out_u16_base + (idx1 >> 1u)], u16_1 << ((idx1 & 1u) * 16u));
            if (write_f32) {
                out_f32[out_f32_base + idx1] = to_metric_f32(u16_1, v1);
            }
        }
        if (c2 < width) {
            let idx2 = row_off + c2;
            atomicOr(&out_u16_packed[out_u16_base + (idx2 >> 1u)], u16_2 << ((idx2 & 1u) * 16u));
            if (write_f32) {
                out_f32[out_f32_base + idx2] = to_metric_f32(u16_2, v2);
            }
        }
        if (c3 < width) {
            let idx3 = row_off + c3;
            atomicOr(&out_u16_packed[out_u16_base + (idx3 >> 1u)], u16_3 << ((idx3 & 1u) * 16u));
            if (write_f32) {
                out_f32[out_f32_base + idx3] = to_metric_f32(u16_3, v3);
            }
        }

        if (tile + 1u < num_tiles) {
            workgroupBarrier();
        }
    }
}

// Pass 3 (used only for `quant_step > 1` sequences): wave-parallel dequantize of quantized
// reference frames (`prev_u16_packed`) into final `out_u16_plain` and/or `out_f32`.
@compute @workgroup_size(256)
fn dequant_convert(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let f_idx = wg_id.z;
    if (f_idx >= params.frame_count) {
        return;
    }

    let pixel_count = params.width * params.height;
    let word_count = (pixel_count + 1u) >> 1u;
    let w = (wg_id.y * params.row_wg_x + wg_id.x) * 256u + local_id.x;
    if (w >= word_count) {
        return;
    }

    let fd = params.frames[f_idx];
    let cur_mask_base = fd.src_offsets.y;
    let prev_u16_base = fd.src_offsets.z;
    let out_u16_base = fd.dst_offsets_and_flags.y;
    let out_f32_base = fd.dst_offsets_and_flags.z;
    let fflags = fd.dst_offsets_and_flags.w;

    let all_valid = (fflags & 2u) != 0u;
    let write_f32 = (fflags & 8u) != 0u;
    let write_u16 = (fflags & 16u) != 0u;
    let quant_step = params.quant_step;
    let zero_val = params.zero_value;

    let packed = prev_u16_packed[prev_u16_base + w];
    let idx0 = w << 1u;
    let valid0 = all_valid || mask_bit_cur(cur_mask_base, idx0);
    let raw0 = packed & 0xffffu;
    let out0 = select(zero_val, apply_dequant(raw0, quant_step), valid0);

    var out1: u32 = 0u;
    let idx1 = idx0 + 1u;
    if (idx1 < pixel_count) {
        let valid1 = all_valid || mask_bit_cur(cur_mask_base, idx1);
        let raw1 = packed >> 16u;
        out1 = select(zero_val, apply_dequant(raw1, quant_step), valid1);
        if (write_f32) {
            out_f32[out_f32_base + idx1] = to_metric_f32(out1, valid1);
        }
    }

    if (write_u16) {
        out_u16_plain[out_u16_base + w] = out0 | (out1 << 16u);
    }
    if (write_f32) {
        out_f32[out_f32_base + idx0] = to_metric_f32(out0, valid0);
    }
}
