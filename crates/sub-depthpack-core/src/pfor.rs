//! Stage 4A: 128-element 4-lane SIMD-PFOR (BP128 + patched exceptions).
//!
//! Full 128-element blocks pack 4 interleaved lanes (`[v0,v4,...]`, `[v1,v5,...]`,
//! `[v2,v6,...]`, `[v3,v7,...]`) into `b` little-endian `[u32; 4]` words (`16 * b` bytes),
//! followed by an optional compact exception table. Both scalar and `--features simd`
//! paths read and write the exact same byte layout.

use alloc::vec::Vec;

use crate::types::DepthError;

const BLOCK_LEN: usize = 128;
const MAX_BITS: usize = 17;
const HDR_HAS_EXC: u8 = 0x20;

/// Compute the byte size needed for each exception high-bit value.
#[inline(always)]
fn exc_hi_format(max_hi_bits: usize) -> (u8, usize) {
    if max_hi_bits <= 8 {
        (0, 1)
    } else if max_hi_bits <= 16 {
        (1, 2)
    } else {
        (2, 3)
    }
}

/// Choose the exact cost-minimal base bit-width `b in 0..=17` for a block.
fn choose_bit_width(block: &[u32], is_full_block: bool) -> (usize, usize, u8) {
    let mut hist = [0u16; MAX_BITS + 1];
    let mut max_bits = 0usize;
    for &v in block {
        let bits = if v == 0 {
            0usize
        } else {
            (32 - v.leading_zeros()) as usize
        };
        let clamped = bits.min(MAX_BITS);
        hist[clamped] += 1;
        if clamped > max_bits {
            max_bits = clamped;
        }
    }
    if max_bits == 0 {
        return (0, 0, 0);
    }

    let n = block.len();
    let mut best_b = max_bits;
    let mut best_exc = 0usize;
    let mut best_fmt = 0u8;
    let mut best_cost = if is_full_block {
        16 * max_bits
    } else {
        (n * max_bits).div_ceil(8)
    };

    let mut covered = 0usize;
    for (b, &h) in hist.iter().enumerate().take(max_bits) {
        covered += h as usize;
        let exc = n - covered;
        let (fmt, hi_bytes) = exc_hi_format(max_bits - b);
        let packed_bytes = if is_full_block {
            16 * b
        } else {
            (n * b).div_ceil(8)
        };
        let exc_bytes = if exc == 0 {
            0
        } else {
            1 + exc * (1 + hi_bytes)
        };
        let cost = packed_bytes + exc_bytes;
        if cost < best_cost {
            best_cost = cost;
            best_b = b;
            best_exc = exc;
            best_fmt = fmt;
        }
    }

    (best_b, best_exc, best_fmt)
}

/// Scalar 4-lane vertical BP128 pack of 128 `b`-bit values into `16 * b` bytes.
#[cfg(not(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
)))]
fn pack_bp128(vals: &[u32; BLOCK_LEN], b: usize, out: &mut Vec<u8>) {
    pack_bp128_scalar(vals, b, out);
}

#[allow(dead_code)]
fn pack_bp128_scalar(vals: &[u32; BLOCK_LEN], b: usize, out: &mut Vec<u8>) {
    if b == 0 {
        return;
    }
    let mask = if b == 32 { u32::MAX } else { (1u32 << b) - 1 };
    let mut words = [[0u32; 4]; MAX_BITS];
    let mut word_idx = 0usize;
    let mut bit_pos = 0usize;

    for g in 0..32 {
        let base = g * 4;
        let v0 = vals[base] & mask;
        let v1 = vals[base + 1] & mask;
        let v2 = vals[base + 2] & mask;
        let v3 = vals[base + 3] & mask;

        words[word_idx][0] |= v0 << bit_pos;
        words[word_idx][1] |= v1 << bit_pos;
        words[word_idx][2] |= v2 << bit_pos;
        words[word_idx][3] |= v3 << bit_pos;

        let next_pos = bit_pos + b;
        if next_pos >= 32 {
            word_idx += 1;
            let spill = next_pos - 32;
            if spill > 0 {
                let shift = 32 - bit_pos;
                words[word_idx][0] |= v0 >> shift;
                words[word_idx][1] |= v1 >> shift;
                words[word_idx][2] |= v2 >> shift;
                words[word_idx][3] |= v3 >> shift;
            }
            bit_pos = spill;
        } else {
            bit_pos = next_pos;
        }
    }

    let start = out.len();
    out.resize(start + 16 * b, 0);
    let dst = &mut out[start..];
    for (w, lane_word) in words.iter().take(b).enumerate() {
        let off = w * 16;
        dst[off..off + 4].copy_from_slice(&lane_word[0].to_le_bytes());
        dst[off + 4..off + 8].copy_from_slice(&lane_word[1].to_le_bytes());
        dst[off + 8..off + 12].copy_from_slice(&lane_word[2].to_le_bytes());
        dst[off + 12..off + 16].copy_from_slice(&lane_word[3].to_le_bytes());
    }
}

/// Scalar 4-lane vertical BP128 unpack of `16 * b` bytes into 128 `u32` values.
#[cfg(not(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
)))]
fn unpack_bp128(src: &[u8], b: usize, out: &mut [u32; BLOCK_LEN]) {
    unpack_bp128_scalar(src, b, out);
}

#[allow(dead_code)]
fn unpack_bp128_scalar(src: &[u8], b: usize, out: &mut [u32; BLOCK_LEN]) {
    if b == 0 {
        out.fill(0);
        return;
    }
    let mask = (1u32 << b) - 1;
    let mut words = [[0u32; 4]; MAX_BITS];
    for (w, lane_word) in words.iter_mut().take(b).enumerate() {
        let off = w * 16;
        lane_word[0] = u32::from_le_bytes(src[off..off + 4].try_into().unwrap());
        lane_word[1] = u32::from_le_bytes(src[off + 4..off + 8].try_into().unwrap());
        lane_word[2] = u32::from_le_bytes(src[off + 8..off + 12].try_into().unwrap());
        lane_word[3] = u32::from_le_bytes(src[off + 12..off + 16].try_into().unwrap());
    }

    let mut word_idx = 0usize;
    let mut bit_pos = 0usize;
    for g in 0..32 {
        let base = g * 4;
        let mut v0 = words[word_idx][0] >> bit_pos;
        let mut v1 = words[word_idx][1] >> bit_pos;
        let mut v2 = words[word_idx][2] >> bit_pos;
        let mut v3 = words[word_idx][3] >> bit_pos;

        let next_pos = bit_pos + b;
        if next_pos >= 32 {
            word_idx += 1;
            let spill = next_pos - 32;
            if spill > 0 {
                let shift = 32 - bit_pos;
                v0 |= words[word_idx][0] << shift;
                v1 |= words[word_idx][1] << shift;
                v2 |= words[word_idx][2] << shift;
                v3 |= words[word_idx][3] << shift;
            }
            bit_pos = spill;
        } else {
            bit_pos = next_pos;
        }

        out[base] = v0 & mask;
        out[base + 1] = v1 & mask;
        out[base + 2] = v2 & mask;
        out[base + 3] = v3 & mask;
    }
}

/// x86_64 SSE2 4-lane BP128 pack/unpack (baseline on all x86_64 CPUs, bit-exact with scalar).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn pack_bp128(vals: &[u32; BLOCK_LEN], b: usize, out: &mut Vec<u8>) {
    if b == 0 {
        return;
    }
    use core::arch::x86_64::*;

    let start = out.len();
    out.resize(start + 16 * b, 0);
    let dst = &mut out[start..];

    // SAFETY: SSE2 is guaranteed on x86_64; bounds of `vals` (128 u32) and `dst` (16*b bytes)
    // are checked statically and by `resize` above.
    unsafe {
        let mask = _mm_set1_epi32(((1u32 << b) - 1) as i32);
        let mut words = [_mm_setzero_si128(); MAX_BITS];
        let mut word_idx = 0usize;
        let mut bit_pos = 0usize;

        for g in 0..32 {
            let v = _mm_and_si128(_mm_loadu_si128(vals.as_ptr().add(g * 4).cast()), mask);
            let sh_l = _mm_cvtsi32_si128(bit_pos as i32);
            words[word_idx] = _mm_or_si128(words[word_idx], _mm_sll_epi32(v, sh_l));

            let next_pos = bit_pos + b;
            if next_pos >= 32 {
                word_idx += 1;
                let spill = next_pos - 32;
                if spill > 0 {
                    let sh_r = _mm_cvtsi32_si128((32 - bit_pos) as i32);
                    words[word_idx] = _mm_or_si128(words[word_idx], _mm_srl_epi32(v, sh_r));
                }
                bit_pos = spill;
            } else {
                bit_pos = next_pos;
            }
        }

        for (w, &vec_word) in words.iter().take(b).enumerate() {
            _mm_storeu_si128(dst.as_mut_ptr().add(w * 16).cast(), vec_word);
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn unpack_bp128(src: &[u8], b: usize, out: &mut [u32; BLOCK_LEN]) {
    if b == 0 {
        out.fill(0);
        return;
    }
    use core::arch::x86_64::*;

    debug_assert!(src.len() >= 16 * b);
    // SAFETY: SSE2 is baseline on x86_64; caller verified `src.len() >= 16 * b` and `out` has 128 u32s.
    unsafe {
        let mask = _mm_set1_epi32(((1u32 << b) - 1) as i32);
        let mut words = [_mm_setzero_si128(); MAX_BITS];
        for (w, slot) in words.iter_mut().take(b).enumerate() {
            *slot = _mm_loadu_si128(src.as_ptr().add(w * 16).cast());
        }

        let mut word_idx = 0usize;
        let mut bit_pos = 0usize;
        for g in 0..32 {
            let sh_r = _mm_cvtsi32_si128(bit_pos as i32);
            let mut v = _mm_srl_epi32(words[word_idx], sh_r);

            let next_pos = bit_pos + b;
            if next_pos >= 32 {
                word_idx += 1;
                let spill = next_pos - 32;
                if spill > 0 {
                    let sh_l = _mm_cvtsi32_si128((32 - bit_pos) as i32);
                    v = _mm_or_si128(v, _mm_sll_epi32(words[word_idx], sh_l));
                }
                bit_pos = spill;
            } else {
                bit_pos = next_pos;
            }

            let masked = _mm_and_si128(v, mask);
            _mm_storeu_si128(out.as_mut_ptr().add(g * 4).cast(), masked);
        }
    }
}

/// aarch64 NEON 4-lane BP128 pack/unpack (bit-exact with scalar).
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
fn pack_bp128(vals: &[u32; BLOCK_LEN], b: usize, out: &mut Vec<u8>) {
    if b == 0 {
        return;
    }
    use core::arch::aarch64::*;

    let start = out.len();
    out.resize(start + 16 * b, 0);
    let dst = &mut out[start..];

    // SAFETY: NEON is mandatory on aarch64; slice lengths are checked above.
    unsafe {
        let mask = vdupq_n_u32((1u32 << b) - 1);
        let mut words = [vdupq_n_u32(0); MAX_BITS];
        let mut word_idx = 0usize;
        let mut bit_pos = 0usize;

        for g in 0..32 {
            let v = vandq_u32(vld1q_u32(vals.as_ptr().add(g * 4)), mask);
            let sh_l = vdupq_n_s32(bit_pos as i32);
            words[word_idx] = vorrq_u32(words[word_idx], vshlq_u32(v, sh_l));

            let next_pos = bit_pos + b;
            if next_pos >= 32 {
                word_idx += 1;
                let spill = next_pos - 32;
                if spill > 0 {
                    let sh_r = vdupq_n_s32(-((32 - bit_pos) as i32));
                    words[word_idx] = vorrq_u32(words[word_idx], vshlq_u32(v, sh_r));
                }
                bit_pos = spill;
            } else {
                bit_pos = next_pos;
            }
        }

        for (w, &vec_word) in words.iter().take(b).enumerate() {
            vst1q_u8(dst.as_mut_ptr().add(w * 16), vreinterpretq_u8_u32(vec_word));
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
fn unpack_bp128(src: &[u8], b: usize, out: &mut [u32; BLOCK_LEN]) {
    if b == 0 {
        out.fill(0);
        return;
    }
    use core::arch::aarch64::*;

    debug_assert!(src.len() >= 16 * b);
    // SAFETY: NEON is mandatory on aarch64; caller verified `src.len() >= 16 * b`.
    unsafe {
        let mask = vdupq_n_u32((1u32 << b) - 1);
        let mut words = [vdupq_n_u32(0); MAX_BITS];
        for (w, slot) in words.iter_mut().take(b).enumerate() {
            *slot = vreinterpretq_u32_u8(vld1q_u8(src.as_ptr().add(w * 16)));
        }

        let mut word_idx = 0usize;
        let mut bit_pos = 0usize;
        for g in 0..32 {
            let sh_r = vdupq_n_s32(-(bit_pos as i32));
            let mut v = vshlq_u32(words[word_idx], sh_r);

            let next_pos = bit_pos + b;
            if next_pos >= 32 {
                word_idx += 1;
                let spill = next_pos - 32;
                if spill > 0 {
                    let sh_l = vdupq_n_s32((32 - bit_pos) as i32);
                    v = vorrq_u32(v, vshlq_u32(words[word_idx], sh_l));
                }
                bit_pos = spill;
            } else {
                bit_pos = next_pos;
            }

            vst1q_u32(out.as_mut_ptr().add(g * 4), vandq_u32(v, mask));
        }
    }
}

/// WASM128 4-lane BP128 pack/unpack (bit-exact with scalar).
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn pack_bp128(vals: &[u32; BLOCK_LEN], b: usize, out: &mut Vec<u8>) {
    if b == 0 {
        return;
    }
    use core::arch::wasm32::*;

    let start = out.len();
    out.resize(start + 16 * b, 0);
    let dst = &mut out[start..];

    // SAFETY: simd128 is enabled via target_feature; slice bounds are guaranteed.
    unsafe {
        let mask = u32x4_splat((1u32 << b) - 1);
        let mut words = [u32x4_splat(0); MAX_BITS];
        let mut word_idx = 0usize;
        let mut bit_pos = 0usize;

        for g in 0..32 {
            let v = v128_and(v128_load(vals.as_ptr().add(g * 4).cast()), mask);
            words[word_idx] = v128_or(words[word_idx], u32x4_shl(v, bit_pos as u32));

            let next_pos = bit_pos + b;
            if next_pos >= 32 {
                word_idx += 1;
                let spill = next_pos - 32;
                if spill > 0 {
                    words[word_idx] = v128_or(words[word_idx], u32x4_shr(v, (32 - bit_pos) as u32));
                }
                bit_pos = spill;
            } else {
                bit_pos = next_pos;
            }
        }

        for (w, &vec_word) in words.iter().take(b).enumerate() {
            v128_store(dst.as_mut_ptr().add(w * 16).cast(), vec_word);
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn unpack_bp128(src: &[u8], b: usize, out: &mut [u32; BLOCK_LEN]) {
    if b == 0 {
        out.fill(0);
        return;
    }
    use core::arch::wasm32::*;

    debug_assert!(src.len() >= 16 * b);
    // SAFETY: simd128 is enabled via target_feature; caller verified `src.len() >= 16 * b`.
    unsafe {
        let mask = u32x4_splat((1u32 << b) - 1);
        let mut words = [u32x4_splat(0); MAX_BITS];
        for (w, slot) in words.iter_mut().take(b).enumerate() {
            *slot = v128_load(src.as_ptr().add(w * 16).cast());
        }

        let mut word_idx = 0usize;
        let mut bit_pos = 0usize;
        for g in 0..32 {
            let mut v = u32x4_shr(words[word_idx], bit_pos as u32);
            let next_pos = bit_pos + b;
            if next_pos >= 32 {
                word_idx += 1;
                let spill = next_pos - 32;
                if spill > 0 {
                    v = v128_or(v, u32x4_shl(words[word_idx], (32 - bit_pos) as u32));
                }
                bit_pos = spill;
            } else {
                bit_pos = next_pos;
            }
            v128_store(out.as_mut_ptr().add(g * 4).cast(), v128_and(v, mask));
        }
    }
}

/// Bit-pack a trailing partial block (`count < 128`) LSB-first into `ceil(count * b / 8)` bytes.
fn pack_tail(block: &[u32], b: usize, out: &mut Vec<u8>) {
    if b == 0 {
        return;
    }
    let mask = (1u64 << b) - 1;
    let mut bit_buf = 0u64;
    let mut bit_cnt = 0usize;
    for &v in block {
        bit_buf |= (v as u64 & mask) << bit_cnt;
        bit_cnt += b;
        while bit_cnt >= 8 {
            out.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bit_cnt -= 8;
        }
    }
    if bit_cnt > 0 {
        out.push((bit_buf & 0xFF) as u8);
    }
}

/// Unpack a trailing partial block (`count < 128`) from `ceil(count * b / 8)` bytes.
fn unpack_tail(src: &[u8], count: usize, b: usize, out: &mut [u32]) -> Result<(), DepthError> {
    if b == 0 {
        out[..count].fill(0);
        return Ok(());
    }
    let mask = (1u64 << b) - 1;
    let mut bit_buf = 0u64;
    let mut bit_cnt = 0usize;
    let mut pos = 0usize;
    for dst in out.iter_mut().take(count) {
        while bit_cnt < b {
            bit_buf |= (src[pos] as u64) << bit_cnt;
            pos += 1;
            bit_cnt += 8;
        }
        *dst = (bit_buf & mask) as u32;
        bit_buf >>= b;
        bit_cnt -= b;
    }
    if pos != src.len() || bit_buf != 0 {
        return Err(DepthError::CorruptStream("nonzero padding in PFOR tail"));
    }
    Ok(())
}

/// Encode ZigZag residuals (`0..=131070`) using 128-element 4-lane SIMD-PFOR blocks.
pub(crate) fn encode_pfor_residuals(zz: &[u32], out: &mut Vec<u8>) {
    if zz.is_empty() {
        return;
    }
    let mut chunks = zz.chunks_exact(BLOCK_LEN);
    let mut exc_indices = [0u8; BLOCK_LEN];
    let mut exc_hi = [0u32; BLOCK_LEN];

    for chunk in &mut chunks {
        let arr: &[u32; BLOCK_LEN] = chunk.try_into().unwrap();
        let (b, exc_count, exc_fmt) = choose_bit_width(arr, true);
        let has_exc = exc_count > 0;
        let hdr = (b as u8)
            | if has_exc {
                HDR_HAS_EXC | (exc_fmt << 6)
            } else {
                0
            };
        out.push(hdr);
        pack_bp128(arr, b, out);

        if has_exc {
            let mut written = 0usize;
            for (idx, &v) in arr.iter().enumerate() {
                let hi = v >> b;
                if hi != 0 {
                    exc_indices[written] = idx as u8;
                    exc_hi[written] = hi;
                    written += 1;
                }
            }
            debug_assert_eq!(written, exc_count);
            out.push((written - 1) as u8);
            out.extend_from_slice(&exc_indices[..written]);
            write_exc_hi(&exc_hi[..written], exc_fmt, out);
        }
    }

    let rem = chunks.remainder();
    if !rem.is_empty() {
        let (b, exc_count, exc_fmt) = choose_bit_width(rem, false);
        let has_exc = exc_count > 0;
        let hdr = (b as u8)
            | if has_exc {
                HDR_HAS_EXC | (exc_fmt << 6)
            } else {
                0
            };
        out.push(hdr);
        pack_tail(rem, b, out);

        if has_exc {
            let mut written = 0usize;
            for (idx, &v) in rem.iter().enumerate() {
                let hi = v >> b;
                if hi != 0 {
                    exc_indices[written] = idx as u8;
                    exc_hi[written] = hi;
                    written += 1;
                }
            }
            debug_assert_eq!(written, exc_count);
            out.push((written - 1) as u8);
            out.extend_from_slice(&exc_indices[..written]);
            write_exc_hi(&exc_hi[..written], exc_fmt, out);
        }
    }
}

#[inline]
fn write_exc_hi(his: &[u32], fmt: u8, out: &mut Vec<u8>) {
    match fmt {
        0 => {
            for &h in his {
                out.push(h as u8);
            }
        }
        1 => {
            for &h in his {
                out.extend_from_slice(&(h as u16).to_le_bytes());
            }
        }
        _ => {
            for &h in his {
                let b = h.to_le_bytes();
                out.extend_from_slice(&b[0..3]);
            }
        }
    }
}

/// Patch exceptions into a decoded block slice.
fn apply_exceptions(
    input: &[u8],
    pos: &mut usize,
    b: usize,
    exc_fmt: u8,
    block_out: &mut [u32],
) -> Result<(), DepthError> {
    let exc_count_m1 = *input
        .get(*pos)
        .ok_or(DepthError::Truncated("PFOR exception count"))?;
    *pos += 1;
    let exc_count = exc_count_m1 as usize + 1;
    if exc_count > block_out.len() {
        return Err(DepthError::CorruptStream(
            "PFOR exception count exceeds block size",
        ));
    }
    let hi_bytes = match exc_fmt {
        0 => 1usize,
        1 => 2usize,
        2 => 3usize,
        _ => return Err(DepthError::CorruptStream("invalid PFOR exception format")),
    };
    let idx_end = *pos + exc_count;
    let hi_end = idx_end + exc_count * hi_bytes;
    if hi_end > input.len() {
        return Err(DepthError::Truncated("PFOR exception payload"));
    }
    let indices = &input[*pos..idx_end];
    let hi_slice = &input[idx_end..hi_end];
    *pos = hi_end;

    for (k, &idx_u8) in indices.iter().enumerate() {
        let idx = idx_u8 as usize;
        if idx >= block_out.len() {
            return Err(DepthError::CorruptStream("PFOR exception index out of range"));
        }
        let hi = match exc_fmt {
            0 => hi_slice[k] as u32,
            1 => u16::from_le_bytes([hi_slice[2 * k], hi_slice[2 * k + 1]]) as u32,
            _ => {
                let off = 3 * k;
                u32::from_le_bytes([hi_slice[off], hi_slice[off + 1], hi_slice[off + 2], 0])
            }
        };
        let shifted = hi
            .checked_shl(b as u32)
            .ok_or(DepthError::CorruptStream("PFOR exception shift overflow"))?;
        let patched = block_out[idx] | shifted;
        if patched > 131_070 {
            return Err(DepthError::CorruptStream(
                "PFOR patched residual out of 17-bit range",
            ));
        }
        block_out[idx] = patched;
    }
    Ok(())
}

/// Streaming L1-resident SIMD-PFOR residual decoder (decodes 128-element BP128 blocks on demand).
pub(crate) struct PforResidualDecoder<'a> {
    input: &'a [u8],
    pos: usize,
    remaining: usize,
}

impl<'a> PforResidualDecoder<'a> {
    pub(crate) fn new(input: &'a [u8], count: usize) -> Result<Self, DepthError> {
        if count == 0 && !input.is_empty() {
            return Err(DepthError::CorruptStream(
                "non-empty PFOR stream for zero residuals",
            ));
        }
        Ok(Self {
            input,
            pos: 0,
            remaining: count,
        })
    }

    /// Decode up to `dst.len()` residuals (must be a multiple of 128 when `remaining > dst.len()`).
    pub(crate) fn decode_chunk(&mut self, dst: &mut [u32]) -> Result<usize, DepthError> {
        let take = dst.len().min(self.remaining);
        if take == 0 {
            return Ok(0);
        }
        debug_assert!(take == self.remaining || (take & (BLOCK_LEN - 1)) == 0);
        self.remaining -= take;

        let full_blocks = take / BLOCK_LEN;
        for blk in 0..full_blocks {
            let hdr = *self
                .input
                .get(self.pos)
                .ok_or(DepthError::Truncated("PFOR block header"))?;
            self.pos += 1;
            let b = (hdr & 0x1F) as usize;
            if b > MAX_BITS {
                return Err(DepthError::CorruptStream("PFOR bit-width exceeds 17"));
            }
            let has_exc = (hdr & HDR_HAS_EXC) != 0;
            let exc_fmt = (hdr >> 6) & 0x03;
            if !has_exc && exc_fmt != 0 {
                return Err(DepthError::CorruptStream(
                    "nonzero PFOR exception format without exception flag",
                ));
            }
            let packed_len = 16 * b;
            if self.pos + packed_len > self.input.len() {
                return Err(DepthError::Truncated("PFOR packed block"));
            }
            let slice_mut: &mut [u32; BLOCK_LEN] =
                (&mut dst[blk * BLOCK_LEN..(blk + 1) * BLOCK_LEN])
                    .try_into()
                    .unwrap();
            unpack_bp128(&self.input[self.pos..self.pos + packed_len], b, slice_mut);
            self.pos += packed_len;

            if has_exc {
                apply_exceptions(self.input, &mut self.pos, b, exc_fmt, slice_mut)?;
            }
        }

        let rem = take % BLOCK_LEN;
        if rem > 0 {
            let hdr = *self
                .input
                .get(self.pos)
                .ok_or(DepthError::Truncated("PFOR tail block header"))?;
            self.pos += 1;
            let b = (hdr & 0x1F) as usize;
            if b > MAX_BITS {
                return Err(DepthError::CorruptStream("PFOR tail bit-width exceeds 17"));
            }
            let has_exc = (hdr & HDR_HAS_EXC) != 0;
            let exc_fmt = (hdr >> 6) & 0x03;
            if !has_exc && exc_fmt != 0 {
                return Err(DepthError::CorruptStream(
                    "nonzero PFOR tail exception format without exception flag",
                ));
            }
            let packed_len = (rem * b).div_ceil(8);
            if self.pos + packed_len > self.input.len() {
                return Err(DepthError::Truncated("PFOR packed tail block"));
            }
            let slice_mut = &mut dst[full_blocks * BLOCK_LEN..take];
            unpack_tail(&self.input[self.pos..self.pos + packed_len], rem, b, slice_mut)?;
            self.pos += packed_len;

            if has_exc {
                apply_exceptions(self.input, &mut self.pos, b, exc_fmt, slice_mut)?;
            }
        }
        Ok(take)
    }

    pub(crate) fn finish(self) -> Result<(), DepthError> {
        if self.remaining != 0 {
            return Err(DepthError::CorruptStream("unconsumed PFOR residuals"));
        }
        if self.pos != self.input.len() {
            return Err(DepthError::CorruptStream("trailing bytes in PFOR stream"));
        }
        Ok(())
    }
}

/// Decode `count` ZigZag residuals from a 128-element 4-lane SIMD-PFOR stream.
#[cfg(test)]
pub(crate) fn decode_pfor_residuals(
    input: &[u8],
    count: usize,
    out: &mut Vec<u32>,
) -> Result<(), DepthError> {
    out.clear();
    out.resize(count, 0);
    let mut dec = PforResidualDecoder::new(input, count)?;
    let n = dec.decode_chunk(out)?;
    debug_assert_eq!(n, count);
    dec.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bp128_scalar_and_active_bit_identical() {
        let mut vals = [0u32; BLOCK_LEN];
        for (i, v) in vals.iter_mut().enumerate() {
            *v = ((i as u32).wrapping_mul(2654435761) >> 15) & 0x1FFFF;
        }
        for b in 0..=MAX_BITS {
            let mut scalar_bytes = Vec::new();
            let mut active_bytes = Vec::new();
            pack_bp128_scalar(&vals, b, &mut scalar_bytes);
            pack_bp128(&vals, b, &mut active_bytes);
            assert_eq!(scalar_bytes, active_bytes, "pack mismatch for b={b}");

            let mut out_scalar = [0u32; BLOCK_LEN];
            let mut out_active = [0u32; BLOCK_LEN];
            unpack_bp128_scalar(&active_bytes, b, &mut out_scalar);
            unpack_bp128(&active_bytes, b, &mut out_active);
            assert_eq!(out_scalar, out_active, "unpack mismatch for b={b}");

            let mask = if b == 0 { 0 } else { (1u32 << b) - 1 };
            for i in 0..BLOCK_LEN {
                assert_eq!(out_active[i], vals[i] & mask);
            }
        }
    }

    #[test]
    fn pfor_roundtrip_with_exceptions_and_tail() {
        let mut data = Vec::with_capacity(300);
        for i in 0..300u32 {
            let v = if i % 41 == 0 {
                131_070
            } else if i % 17 == 0 {
                900
            } else {
                i % 7
            };
            data.push(v);
        }
        let mut enc = Vec::new();
        encode_pfor_residuals(&data, &mut enc);
        let mut dec = Vec::new();
        decode_pfor_residuals(&enc, data.len(), &mut dec).unwrap();
        assert_eq!(dec, data);
    }
}
