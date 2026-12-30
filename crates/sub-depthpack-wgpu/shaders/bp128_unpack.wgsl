// Portable WGSL compute shader for SDP1 SIMD_PFOR block unpacking.
//
// Each workgroup of 128 threads decodes one 128-element 4-lane vertical BP128 block
// (or a trailing partial LSB-first bit-packed block of 1..=127 elements), applies
// patched high-bit exceptions (1-, 2-, or 3-byte formats), and ZigZag-decodes into
// signed `i32` residuals directly in GPU storage memory. Supports single-frame and
// multi-frame batched block descriptor tables in one dispatch.
//
// Uses 100% baseline WebGPU 1.0 integer arithmetic (`naga::Capabilities::empty()`).

struct Bp128Params {
    block_count: u32,
    dispatch_wg_x: u32,
    _pad0: u32,
    _pad1: u32,
};

struct PforBlockDesc {
    // Byte offset of the packed bit-stream (immediately after the 1-byte block header).
    packed_byte_off: u32,
    // Byte offset of the exception index table (immediately after `exc_count_m1`), or 0.
    exc_idx_off: u32,
    // Bitfields:
    //   bits  0..8 : base bit-width `b` (0..=17)
    //   bits  8..16: `elem_count` (1..=128)
    //   bits 16..24: `exc_count` (0..=128)
    //   bits 24..26: `exc_fmt` (0 = 1B, 1 = 2B, 2 = 3B)
    //   bit  26    : `is_tail` (0 = full 4-lane BP128, 1 = trailing LSB-first partial block)
    flags_and_counts: u32,
    // Starting output element index in `residuals`.
    out_offset: u32,
};

@group(0) @binding(0) var<uniform> params: Bp128Params;
@group(0) @binding(1) var<storage, read> blocks: array<PforBlockDesc>;
@group(0) @binding(2) var<storage, read> payload: array<u32>;
@group(0) @binding(3) var<storage, read_write> residuals: array<i32>;

var<workgroup> smem_vals: array<u32, 128>;

fn read_u8(byte_off: u32) -> u32 {
    let w = payload[byte_off >> 2u];
    let sh = (byte_off & 3u) * 8u;
    return (w >> sh) & 0xffu;
}

fn read_u32_unaligned(byte_off: u32) -> u32 {
    let w_idx = byte_off >> 2u;
    let rem = byte_off & 3u;
    let w0 = payload[w_idx];
    if (rem == 0u) {
        return w0;
    }
    let w1 = payload[w_idx + 1u];
    let sh = rem * 8u;
    return (w0 >> sh) | (w1 << (32u - sh));
}

@compute @workgroup_size(128)
fn bp128_unpack(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let blk_idx = wg_id.y * params.dispatch_wg_x + wg_id.x;
    if (blk_idx >= params.block_count) {
        return;
    }

    let lid = local_id.x;
    let desc = blocks[blk_idx];
    let fc = desc.flags_and_counts;
    let b = fc & 0xffu;
    let elem_count = (fc >> 8u) & 0xffu;
    let exc_count = (fc >> 16u) & 0xffu;
    let exc_fmt = (fc >> 24u) & 0x3u;
    let is_tail = (fc & (1u << 26u)) != 0u;

    // Stage 1: Unpack base `b`-bit values into workgroup shared memory.
    var v: u32 = 0u;
    if (lid < elem_count && b > 0u) {
        let mask = (1u << b) - 1u;
        if (!is_tail) {
            // 4-lane vertical BP128: lane = lid & 3, group = lid >> 2.
            let lane = lid & 3u;
            let group = lid >> 2u;
            let bit_total = group * b;
            let word_idx = bit_total >> 5u;
            let bit_pos = bit_total & 31u;
            let base_w = (desc.packed_byte_off >> 2u) + (word_idx << 2u) + lane;
            let rem = desc.packed_byte_off & 3u;
            var w0 = payload[base_w];
            if (rem != 0u) {
                let sh = rem * 8u;
                w0 = (w0 >> sh) | (payload[base_w + 1u] << (32u - sh));
            }
            v = w0 >> bit_pos;
            if (bit_pos + b > 32u) {
                var w1 = payload[base_w + 4u];
                if (rem != 0u) {
                    let sh = rem * 8u;
                    w1 = (w1 >> sh) | (payload[base_w + 5u] << (32u - sh));
                }
                v = v | (w1 << (32u - bit_pos));
            }
            v = v & mask;
        } else {
            // Trailing partial block (< 128 elements): contiguous LSB-first bit-stream.
            // Since `b <= 17` and `bit_shift <= 7`, `bit_shift + b <= 24 <= 32`.
            let bit_total = lid * b;
            let byte_off = desc.packed_byte_off + (bit_total >> 3u);
            let bit_shift = bit_total & 7u;
            v = (read_u32_unaligned(byte_off) >> bit_shift) & mask;
        }
    }
    smem_vals[lid] = v;
    workgroupBarrier();

    // Stage 2: Patch high-bit exceptions in parallel.
    // Host `scan_pfor_blocks` guarantees every exception index is unique and `< elem_count`,
    // and every patched ZigZag value fits within `0..=131070`, so writes are data-race free.
    if (lid < exc_count) {
        let idx = read_u8(desc.exc_idx_off + lid);
        let hi_base = desc.exc_idx_off + exc_count;
        var hi: u32 = 0u;
        if (exc_fmt == 0u) {
            hi = read_u8(hi_base + lid);
        } else if (exc_fmt == 1u) {
            let off = hi_base + lid * 2u;
            hi = read_u8(off) | (read_u8(off + 1u) << 8u);
        } else {
            let off = hi_base + lid * 3u;
            hi = read_u8(off) | (read_u8(off + 1u) << 8u) | (read_u8(off + 2u) << 16u);
        }
        if (idx < elem_count) {
            smem_vals[idx] = smem_vals[idx] | (hi << b);
        }
    }
    workgroupBarrier();

    // Stage 3: ZigZag decode to signed `i32` and store to global residual buffer.
    if (lid < elem_count) {
        let zz = smem_vals[lid];
        let signed_res = bitcast<i32>((zz >> 1u) ^ (0u - (zz & 1u)));
        residuals[desc.out_offset + lid] = signed_res;
    }
}
