//! Stage 4A: 128-element 4-lane SIMD-PFOR (BP128 + patched exceptions).
//!
//! Full 128-element blocks pack 4 interleaved lanes (`[v0,v4,...]`, `[v1,v5,...]`,
//! `[v2,v6,...]`, `[v3,v7,...]`) into `b` little-endian `[u32; 4]` words (`16 * b` bytes),
//! followed by an optional compact exception table. Both scalar and `--features simd`
//! paths read and write the exact same byte layout.

use alloc::vec::Vec;

use crate::predict::{zigzag_decode, zigzag_encode};
use crate::types::DepthError;

const BLOCK_LEN: usize = 128;
const MAX_BITS: usize = 17;
const HDR_HAS_EXC: u8 = 0x20;

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
use crate::x86::has_avx2;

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

/// Branchless bit-length of `v: u32` (`0` for `0`, else `32 - v.leading_zeros()`), clamped to `MAX_BITS`.
#[inline(always)]
fn bit_len_clamped(v: u32) -> usize {
    // `((v as u64) << 1) | 1` is always non-zero, so `ilog2()` compiles to a single `bsr`
    // with zero `v == 0` branch on baseline x86_64.
    let bits = (((v as u64) << 1) | 1).ilog2() as usize;
    bits.min(MAX_BITS)
}

/// Choose the exact cost-minimal base bit-width `b in 0..=17` for a block (branchless 4-way split scalar).
fn choose_bit_width_scalar(block: &[u32], is_full_block: bool) -> (usize, usize, u8) {
    let mut or_all = 0u32;
    let mut h0 = [0u8; MAX_BITS + 1];
    let mut h1 = [0u8; MAX_BITS + 1];
    let mut h2 = [0u8; MAX_BITS + 1];
    let mut h3 = [0u8; MAX_BITS + 1];

    let mut chunks = block.chunks_exact(4);
    for c in &mut chunks {
        or_all |= c[0] | c[1] | c[2] | c[3];
        h0[bit_len_clamped(c[0])] += 1;
        h1[bit_len_clamped(c[1])] += 1;
        h2[bit_len_clamped(c[2])] += 1;
        h3[bit_len_clamped(c[3])] += 1;
    }
    for &v in chunks.remainder() {
        or_all |= v;
        h0[bit_len_clamped(v)] += 1;
    }

    if or_all == 0 {
        return (0, 0, 0);
    }
    let max_bits = (32 - or_all.leading_zeros() as usize).min(MAX_BITS);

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
    for b in 0..max_bits {
        covered += (h0[b] as usize) + (h1[b] as usize) + (h2[b] as usize) + (h3[b] as usize);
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

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[inline(always)]
fn finish_full_block_from_bit_lens(
    bit_lens: &[u8; BLOCK_LEN],
    max_bits: usize,
) -> (usize, usize, u8) {
    // All SIMD paths clamp bit lengths before this reduction. Count the
    // exceptions directly, avoiding 128 data-dependent histogram updates.
    choose_width_by_count::<false>(max_bits, |b| {
        bit_lens
            .iter()
            .map(|&len| u8::from(len as usize > b))
            .sum::<u8>() as usize
    })
}

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[inline(always)]
fn choose_width_by_count<const NARROW: bool>(
    max_bits: usize,
    count_above: impl Fn(usize) -> usize,
) -> (usize, usize, u8) {
    // Narrowing the base never removes exceptions. Stop when even a zero-bit
    // base cannot win. Prefer the smaller patched width on ties, as in the
    // ascending scalar search. The unpatched width wins ties against patches.
    let mut best = (max_bits, 0, 0);
    let mut cost = 16 * max_bits;
    for b in (0..max_bits).rev() {
        let exc = count_above(b);
        let (fmt, hi_bytes) = if NARROW {
            (0, 1)
        } else {
            exc_hi_format(max_bits - b)
        };
        let patch_cost = 1 + exc * (1 + hi_bytes);
        if patch_cost > cost {
            break;
        }
        let total = 16 * b + patch_cost;
        if total < cost || (total == cost && best.1 != 0) {
            best = (b, exc, fmt);
            cost = total;
        }
    }
    best
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
fn choose_bit_width_sse2(block: &[u32; BLOCK_LEN]) -> (usize, usize, u8) {
    use core::arch::x86_64::*;

    // SAFETY: SSE2 is baseline on x86_64; `block` has 128 `u32` elements.
    unsafe {
        let ptr = block.as_ptr();
        let mut or0 = _mm_setzero_si128();
        let mut or1 = _mm_setzero_si128();
        let mut or2 = _mm_setzero_si128();
        let mut or3 = _mm_setzero_si128();
        let mut p = [_mm_setzero_si128(); 8];

        for (i, slot) in p.iter_mut().enumerate() {
            let base = i * 16;
            let a = _mm_loadu_si128(ptr.add(base).cast());
            let b = _mm_loadu_si128(ptr.add(base + 4).cast());
            let c = _mm_loadu_si128(ptr.add(base + 8).cast());
            let d = _mm_loadu_si128(ptr.add(base + 12).cast());
            or0 = _mm_or_si128(or0, a);
            or1 = _mm_or_si128(or1, b);
            or2 = _mm_or_si128(or2, c);
            or3 = _mm_or_si128(or3, d);
            let ab = _mm_packs_epi32(a, b);
            let cd = _mm_packs_epi32(c, d);
            *slot = _mm_packus_epi16(ab, cd);
        }

        let or128 = _mm_or_si128(_mm_or_si128(or0, or1), _mm_or_si128(or2, or3));
        let or64 = _mm_or_si128(or128, _mm_srli_si128::<8>(or128));
        let or32 = _mm_or_si128(or64, _mm_srli_si128::<4>(or64));
        let or_all = _mm_cvtsi128_si32(or32) as u32;

        if or_all == 0 {
            return (0, 0, 0);
        }
        let max_bits = (32 - or_all.leading_zeros() as usize).min(MAX_BITS);

        if max_bits <= 7 {
            let zero = _mm_setzero_si128();
            return choose_width_by_count::<true>(max_bits, |b| {
                let thresh = _mm_set1_epi8(((1u32 << b) - 1) as i8);
                let s0 = _mm_add_epi8(_mm_cmpgt_epi8(p[0], thresh), _mm_cmpgt_epi8(p[1], thresh));
                let s1 = _mm_add_epi8(_mm_cmpgt_epi8(p[2], thresh), _mm_cmpgt_epi8(p[3], thresh));
                let s2 = _mm_add_epi8(_mm_cmpgt_epi8(p[4], thresh), _mm_cmpgt_epi8(p[5], thresh));
                let s3 = _mm_add_epi8(_mm_cmpgt_epi8(p[6], thresh), _mm_cmpgt_epi8(p[7], thresh));
                let neg = _mm_add_epi8(_mm_add_epi8(s0, s1), _mm_add_epi8(s2, s3));
                let pos = _mm_sub_epi8(zero, neg);
                let sad = _mm_sad_epu8(pos, zero);
                (_mm_cvtsi128_si64(sad) as usize)
                    + (_mm_cvtsi128_si64(_mm_srli_si128::<8>(sad)) as usize)
            });
        }

        if or_all < (1u32 << 23) {
            let bias = _mm_set1_epi8(126);
            let cap = _mm_set1_epi8(MAX_BITS as i8);
            let mut bit_lens = [0u8; BLOCK_LEN];
            for i in 0..8 {
                let base = i * 16;
                let e0 = _mm_srli_epi32::<23>(_mm_castps_si128(_mm_cvtepi32_ps(_mm_loadu_si128(
                    ptr.add(base).cast(),
                ))));
                let e1 = _mm_srli_epi32::<23>(_mm_castps_si128(_mm_cvtepi32_ps(_mm_loadu_si128(
                    ptr.add(base + 4).cast(),
                ))));
                let e2 = _mm_srli_epi32::<23>(_mm_castps_si128(_mm_cvtepi32_ps(_mm_loadu_si128(
                    ptr.add(base + 8).cast(),
                ))));
                let e3 = _mm_srli_epi32::<23>(_mm_castps_si128(_mm_cvtepi32_ps(_mm_loadu_si128(
                    ptr.add(base + 12).cast(),
                ))));
                let packed = _mm_packus_epi16(_mm_packs_epi32(e0, e1), _mm_packs_epi32(e2, e3));
                let bl = _mm_min_epu8(_mm_subs_epu8(packed, bias), cap);
                _mm_storeu_si128(bit_lens.as_mut_ptr().add(base).cast(), bl);
            }
            return finish_full_block_from_bit_lens(&bit_lens, max_bits);
        }
    }

    choose_bit_width_scalar(block, true)
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn choose_bit_width_avx2(block: &[u32; BLOCK_LEN]) -> (usize, usize, u8) {
    unsafe {
        use core::arch::x86_64::*;

        let ptr = block.as_ptr();
        let mut or0 = _mm256_setzero_si256();
        let mut or1 = _mm256_setzero_si256();
        let mut or2 = _mm256_setzero_si256();
        let mut or3 = _mm256_setzero_si256();
        let mut p = [_mm256_setzero_si256(); 4];

        for (i, slot) in p.iter_mut().enumerate() {
            let base = i * 32;
            let a = _mm256_loadu_si256(ptr.add(base).cast());
            let b = _mm256_loadu_si256(ptr.add(base + 8).cast());
            let c = _mm256_loadu_si256(ptr.add(base + 16).cast());
            let d = _mm256_loadu_si256(ptr.add(base + 24).cast());
            or0 = _mm256_or_si256(or0, a);
            or1 = _mm256_or_si256(or1, b);
            or2 = _mm256_or_si256(or2, c);
            or3 = _mm256_or_si256(or3, d);
            let ab = _mm256_packs_epi32(a, b);
            let cd = _mm256_packs_epi32(c, d);
            *slot = _mm256_packus_epi16(ab, cd);
        }

        let or_v = _mm256_or_si256(_mm256_or_si256(or0, or1), _mm256_or_si256(or2, or3));
        let or128 = _mm_or_si128(
            _mm256_castsi256_si128(or_v),
            _mm256_extracti128_si256::<1>(or_v),
        );
        let or64 = _mm_or_si128(or128, _mm_srli_si128::<8>(or128));
        let or32 = _mm_or_si128(or64, _mm_srli_si128::<4>(or64));
        let or_all = _mm_cvtsi128_si32(or32) as u32;

        if or_all == 0 {
            return (0, 0, 0);
        }
        let max_bits = (32 - or_all.leading_zeros() as usize).min(MAX_BITS);

        let count = |p: &[__m256i; 4], thresh| {
            let zero = _mm256_setzero_si256();
            let s01 = _mm256_add_epi8(
                _mm256_cmpgt_epi8(p[0], thresh),
                _mm256_cmpgt_epi8(p[1], thresh),
            );
            let s23 = _mm256_add_epi8(
                _mm256_cmpgt_epi8(p[2], thresh),
                _mm256_cmpgt_epi8(p[3], thresh),
            );
            let pos = _mm256_sub_epi8(zero, _mm256_add_epi8(s01, s23));
            let sad = _mm256_sad_epu8(pos, zero);
            let s128 = _mm_add_epi64(
                _mm256_castsi256_si128(sad),
                _mm256_extracti128_si256::<1>(sad),
            );
            (_mm_cvtsi128_si64(s128) as usize)
                + (_mm_cvtsi128_si64(_mm_srli_si128::<8>(s128)) as usize)
        };
        if max_bits <= 7 {
            return choose_width_by_count::<true>(max_bits, |b| {
                count(&p, _mm256_set1_epi8(((1u32 << b) - 1) as i8))
            });
        }
        if or_all < (1u32 << 23) {
            let bias = _mm256_set1_epi8(126);
            let cap = _mm256_set1_epi8(MAX_BITS as i8);
            for (i, slot) in p.iter_mut().enumerate() {
                let base = i * 32;
                let e0 = _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(
                    _mm256_loadu_si256(ptr.add(base).cast()),
                )));
                let e1 = _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(
                    _mm256_loadu_si256(ptr.add(base + 8).cast()),
                )));
                let e2 = _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(
                    _mm256_loadu_si256(ptr.add(base + 16).cast()),
                )));
                let e3 = _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(
                    _mm256_loadu_si256(ptr.add(base + 24).cast()),
                )));
                let packed =
                    _mm256_packus_epi16(_mm256_packs_epi32(e0, e1), _mm256_packs_epi32(e2, e3));
                let bl = _mm256_min_epu8(_mm256_subs_epu8(packed, bias), cap);
                *slot = bl;
            }
            return choose_width_by_count::<false>(max_bits, |b| {
                count(&p, _mm256_set1_epi8(b as i8))
            });
        }

        choose_bit_width_scalar(block, true)
    }
}

/// Choose the exact cost-minimal base bit-width `b in 0..=17` for a full 128-element block (aarch64 NEON).
#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
fn choose_bit_width_neon(block: &[u32; BLOCK_LEN]) -> (usize, usize, u8) {
    use core::arch::aarch64::*;

    // SAFETY: NEON is baseline on aarch64; `block` has 128 `u32` elements.
    unsafe {
        let ptr = block.as_ptr();
        let mut or0 = vdupq_n_u32(0);
        let mut or1 = vdupq_n_u32(0);
        let mut or2 = vdupq_n_u32(0);
        let mut or3 = vdupq_n_u32(0);
        let mut p = [vdupq_n_u8(0); 8];

        for (i, slot) in p.iter_mut().enumerate() {
            let base = i * 16;
            let a = vld1q_u32(ptr.add(base));
            let b = vld1q_u32(ptr.add(base + 4));
            let c = vld1q_u32(ptr.add(base + 8));
            let d = vld1q_u32(ptr.add(base + 12));
            or0 = vorrq_u32(or0, a);
            or1 = vorrq_u32(or1, b);
            or2 = vorrq_u32(or2, c);
            or3 = vorrq_u32(or3, d);
            let ab = vcombine_u16(vqmovn_u32(a), vqmovn_u32(b));
            let cd = vcombine_u16(vqmovn_u32(c), vqmovn_u32(d));
            *slot = vcombine_u8(vqmovn_u16(ab), vqmovn_u16(cd));
        }

        let or128 = vorrq_u32(vorrq_u32(or0, or1), vorrq_u32(or2, or3));
        let or64 = vorr_u32(vget_low_u32(or128), vget_high_u32(or128));
        let or_all = vget_lane_u32::<0>(or64) | vget_lane_u32::<1>(or64);

        if or_all == 0 {
            return (0, 0, 0);
        }
        let max_bits = (32 - or_all.leading_zeros() as usize).min(MAX_BITS);

        if max_bits <= 8 {
            let zero = vdupq_n_u8(0);
            return choose_width_by_count::<true>(max_bits, |b| {
                let thresh = vdupq_n_u8(((1u32 << b) - 1) as u8);
                // `vcgtq_u8` produces 0xFF (-1 mod 256) where `p[k] > thresh`; subtracting accumulates +1/hit.
                let mut acc = zero;
                for &pv in &p {
                    acc = vsubq_u8(acc, vcgtq_u8(pv, thresh));
                }
                vaddlvq_u8(acc) as usize
            });
        }

        // Hardware `vclzq_u32` computes exact `32 - clz(v)` across the entire `u32` range.
        let v32 = vdupq_n_u32(32);
        let cap = vdupq_n_u8(MAX_BITS as u8);
        let mut bit_lens = [0u8; BLOCK_LEN];
        for i in 0..8 {
            let base = i * 16;
            let e0 = vsubq_u32(v32, vclzq_u32(vld1q_u32(ptr.add(base))));
            let e1 = vsubq_u32(v32, vclzq_u32(vld1q_u32(ptr.add(base + 4))));
            let e2 = vsubq_u32(v32, vclzq_u32(vld1q_u32(ptr.add(base + 8))));
            let e3 = vsubq_u32(v32, vclzq_u32(vld1q_u32(ptr.add(base + 12))));
            let ab = vcombine_u16(vqmovn_u32(e0), vqmovn_u32(e1));
            let cd = vcombine_u16(vqmovn_u32(e2), vqmovn_u32(e3));
            let bl = vminq_u8(vcombine_u8(vqmovn_u16(ab), vqmovn_u16(cd)), cap);
            vst1q_u8(bit_lens.as_mut_ptr().add(base), bl);
        }
        finish_full_block_from_bit_lens(&bit_lens, max_bits)
    }
}

/// Choose the exact cost-minimal base bit-width `b in 0..=17` for a full 128-element block (WASM128).
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn choose_bit_width_wasm(block: &[u32; BLOCK_LEN]) -> (usize, usize, u8) {
    use core::arch::wasm32::*;

    // SAFETY: `simd128` is enabled via `target_feature`; `block` has 128 `u32` elements.
    unsafe {
        let ptr = block.as_ptr();
        let mut or0 = u32x4_splat(0);
        let mut or1 = u32x4_splat(0);
        let mut or2 = u32x4_splat(0);
        let mut or3 = u32x4_splat(0);
        let mut p = [u32x4_splat(0); 8];

        for (i, slot) in p.iter_mut().enumerate() {
            let base = i * 16;
            let a = v128_load(ptr.add(base).cast());
            let b = v128_load(ptr.add(base + 4).cast());
            let c = v128_load(ptr.add(base + 8).cast());
            let d = v128_load(ptr.add(base + 12).cast());
            or0 = v128_or(or0, a);
            or1 = v128_or(or1, b);
            or2 = v128_or(or2, c);
            or3 = v128_or(or3, d);
            let ab = u16x8_narrow_i32x4(a, b);
            let cd = u16x8_narrow_i32x4(c, d);
            *slot = u8x16_narrow_i16x8(ab, cd);
        }

        let or128 = v128_or(v128_or(or0, or1), v128_or(or2, or3));
        let or_all = u32x4_extract_lane::<0>(or128)
            | u32x4_extract_lane::<1>(or128)
            | u32x4_extract_lane::<2>(or128)
            | u32x4_extract_lane::<3>(or128);

        if or_all == 0 {
            return (0, 0, 0);
        }
        let max_bits = (32 - or_all.leading_zeros() as usize).min(MAX_BITS);

        if max_bits <= 8 {
            return choose_width_by_count::<true>(max_bits, |b| {
                let thresh = u8x16_splat(((1u32 << b) - 1) as u8);
                let s0 = i8x16_add(u8x16_gt(p[0], thresh), u8x16_gt(p[1], thresh));
                let s1 = i8x16_add(u8x16_gt(p[2], thresh), u8x16_gt(p[3], thresh));
                let s2 = i8x16_add(u8x16_gt(p[4], thresh), u8x16_gt(p[5], thresh));
                let s3 = i8x16_add(u8x16_gt(p[6], thresh), u8x16_gt(p[7], thresh));
                let pos = i8x16_neg(i8x16_add(i8x16_add(s0, s1), i8x16_add(s2, s3)));
                let sum16 = i16x8_extadd_pairwise_u8x16(pos);
                let sum32 = i32x4_extadd_pairwise_u16x8(sum16);
                (u32x4_extract_lane::<0>(sum32)
                    + u32x4_extract_lane::<1>(sum32)
                    + u32x4_extract_lane::<2>(sum32)
                    + u32x4_extract_lane::<3>(sum32)) as usize
            });
        }

        if or_all < (1u32 << 23) {
            let bias = u8x16_splat(126);
            let cap = u8x16_splat(MAX_BITS as u8);
            let mut bit_lens = [0u8; BLOCK_LEN];
            for i in 0..8 {
                let base = i * 16;
                let e0 = u32x4_shr(f32x4_convert_i32x4(v128_load(ptr.add(base).cast())), 23);
                let e1 = u32x4_shr(f32x4_convert_i32x4(v128_load(ptr.add(base + 4).cast())), 23);
                let e2 = u32x4_shr(f32x4_convert_i32x4(v128_load(ptr.add(base + 8).cast())), 23);
                let e3 = u32x4_shr(
                    f32x4_convert_i32x4(v128_load(ptr.add(base + 12).cast())),
                    23,
                );
                let packed =
                    u8x16_narrow_i16x8(u16x8_narrow_i32x4(e0, e1), u16x8_narrow_i32x4(e2, e3));
                let bl = u8x16_min(u8x16_sub_sat(packed, bias), cap);
                v128_store(bit_lens.as_mut_ptr().add(base).cast(), bl);
            }
            return finish_full_block_from_bit_lens(&bit_lens, max_bits);
        }
    }

    choose_bit_width_scalar(block, true)
}

/// Choose the exact cost-minimal base bit-width `b in 0..=17` for a block.
#[inline]
fn choose_bit_width(block: &[u32], is_full_block: bool) -> (usize, usize, u8) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if is_full_block && block.len() == BLOCK_LEN {
        let arr: &[u32; BLOCK_LEN] = block.try_into().unwrap();
        return if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 + OS YMM state support.
            unsafe { choose_bit_width_avx2(arr) }
        } else {
            choose_bit_width_sse2(arr)
        };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    if is_full_block && block.len() == BLOCK_LEN {
        let arr: &[u32; BLOCK_LEN] = block.try_into().unwrap();
        return choose_bit_width_neon(arr);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    if is_full_block && block.len() == BLOCK_LEN {
        let arr: &[u32; BLOCK_LEN] = block.try_into().unwrap();
        return choose_bit_width_wasm(arr);
    }
    choose_bit_width_scalar(block, is_full_block)
}

/// Scalar 4-lane vertical BP128 pack of 128 `b`-bit values into `16 * b` bytes.
#[cfg(not(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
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
#[cfg(all(
    test,
    not(all(
        feature = "simd",
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ))
))]
fn unpack_bp128(src: &[u8], b: usize, out: &mut [u32; BLOCK_LEN]) {
    unpack_bp128_scalar(src, b, out);
}

#[cfg(not(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
)))]
fn unpack_bp128_i32(src: &[u8], b: usize, out: &mut [i32; BLOCK_LEN]) {
    let mut tmp = [0u32; BLOCK_LEN];
    unpack_bp128_scalar(src, b, &mut tmp);
    for (dst, &u) in out.iter_mut().zip(tmp.iter()) {
        *dst = zigzag_decode(u);
    }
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

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
macro_rules! unroll_32 {
    ($g:ident => $body:block) => {{
        {
            const $g: usize = 0;
            $body
        }
        {
            const $g: usize = 1;
            $body
        }
        {
            const $g: usize = 2;
            $body
        }
        {
            const $g: usize = 3;
            $body
        }
        {
            const $g: usize = 4;
            $body
        }
        {
            const $g: usize = 5;
            $body
        }
        {
            const $g: usize = 6;
            $body
        }
        {
            const $g: usize = 7;
            $body
        }
        {
            const $g: usize = 8;
            $body
        }
        {
            const $g: usize = 9;
            $body
        }
        {
            const $g: usize = 10;
            $body
        }
        {
            const $g: usize = 11;
            $body
        }
        {
            const $g: usize = 12;
            $body
        }
        {
            const $g: usize = 13;
            $body
        }
        {
            const $g: usize = 14;
            $body
        }
        {
            const $g: usize = 15;
            $body
        }
        {
            const $g: usize = 16;
            $body
        }
        {
            const $g: usize = 17;
            $body
        }
        {
            const $g: usize = 18;
            $body
        }
        {
            const $g: usize = 19;
            $body
        }
        {
            const $g: usize = 20;
            $body
        }
        {
            const $g: usize = 21;
            $body
        }
        {
            const $g: usize = 22;
            $body
        }
        {
            const $g: usize = 23;
            $body
        }
        {
            const $g: usize = 24;
            $body
        }
        {
            const $g: usize = 25;
            $body
        }
        {
            const $g: usize = 26;
            $body
        }
        {
            const $g: usize = 27;
            $body
        }
        {
            const $g: usize = 28;
            $body
        }
        {
            const $g: usize = 29;
            $body
        }
        {
            const $g: usize = 30;
            $body
        }
        {
            const $g: usize = 31;
            $body
        }
    }};
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! unroll_8 {
    ($j:ident => $body:block) => {{
        {
            const $j: usize = 0;
            $body
        }
        {
            const $j: usize = 1;
            $body
        }
        {
            const $j: usize = 2;
            $body
        }
        {
            const $j: usize = 3;
            $body
        }
        {
            const $j: usize = 4;
            $body
        }
        {
            const $j: usize = 5;
            $body
        }
        {
            const $j: usize = 6;
            $body
        }
        {
            const $j: usize = 7;
            $body
        }
    }};
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! unroll_16 {
    ($k:ident => $body:block) => {{
        {
            const $k: usize = 0;
            $body
        }
        {
            const $k: usize = 1;
            $body
        }
        {
            const $k: usize = 2;
            $body
        }
        {
            const $k: usize = 3;
            $body
        }
        {
            const $k: usize = 4;
            $body
        }
        {
            const $k: usize = 5;
            $body
        }
        {
            const $k: usize = 6;
            $body
        }
        {
            const $k: usize = 7;
            $body
        }
        {
            const $k: usize = 8;
            $body
        }
        {
            const $k: usize = 9;
            $body
        }
        {
            const $k: usize = 10;
            $body
        }
        {
            const $k: usize = 11;
            $body
        }
        {
            const $k: usize = 12;
            $body
        }
        {
            const $k: usize = 13;
            $body
        }
        {
            const $k: usize = 14;
            $body
        }
        {
            const $k: usize = 15;
            $body
        }
    }};
}

/// Unrolled constant-`B` SSE2 4-lane BP128 pack: writes `16 * B` bytes directly to `dst`
/// with zero stack array, zero `memset`/`memcpy`, and immediate constant shifts.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! pack_bp128_sse2_body {
    ($b:literal, $vals:expr, $dst:expr) => {{
        use core::arch::x86_64::*;

        const B: usize = $b;
        let mask = _mm_set1_epi32(((1u32 << B) - 1) as i32);
        let src_ptr = $vals.as_ptr();
        let dst: *mut u8 = $dst;
        let mut acc = _mm_setzero_si128();

        unroll_32!(G => {
            const BIT_POS: usize = (G * B) % 32;
            const WORD_IDX: usize = (G * B) / 32;
            const NEXT_POS: usize = BIT_POS + B;

            let v = _mm_and_si128(_mm_loadu_si128(src_ptr.add(G * 4).cast()), mask);
            if BIT_POS == 0 {
                acc = v;
            } else {
                acc = _mm_or_si128(acc, _mm_slli_epi32::<{ BIT_POS as i32 }>(v));
            }
            if NEXT_POS >= 32 {
                _mm_storeu_si128(dst.add(WORD_IDX * 16).cast(), acc);
                if G < 31 && NEXT_POS > 32 {
                    acc = _mm_srli_epi32::<{ (32 - BIT_POS) as i32 }>(v);
                }
            }
        });
    }};
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[allow(unused_assignments)]
#[inline(never)]
unsafe fn pack_bp128_sse2(vals: &[u32; BLOCK_LEN], b: usize, dst: *mut u8) {
    unsafe {
        match b {
            1 => pack_bp128_sse2_body!(1, vals, dst),
            2 => pack_bp128_sse2_body!(2, vals, dst),
            3 => pack_bp128_sse2_body!(3, vals, dst),
            4 => pack_bp128_sse2_body!(4, vals, dst),
            5 => pack_bp128_sse2_body!(5, vals, dst),
            6 => pack_bp128_sse2_body!(6, vals, dst),
            7 => pack_bp128_sse2_body!(7, vals, dst),
            8 => pack_bp128_sse2_body!(8, vals, dst),
            9 => pack_bp128_sse2_body!(9, vals, dst),
            10 => pack_bp128_sse2_body!(10, vals, dst),
            11 => pack_bp128_sse2_body!(11, vals, dst),
            12 => pack_bp128_sse2_body!(12, vals, dst),
            13 => pack_bp128_sse2_body!(13, vals, dst),
            14 => pack_bp128_sse2_body!(14, vals, dst),
            15 => pack_bp128_sse2_body!(15, vals, dst),
            16 => pack_bp128_sse2_body!(16, vals, dst),
            17 => pack_bp128_sse2_body!(17, vals, dst),
            _ => unreachable!(),
        }
    }
}

/// Unrolled constant-`B` AVX2 paired-group 4-lane BP128 pack (`1 <= B <= 16`).
/// Loads 8 `u32`s per step (even group in low 128-bit lane, odd group in high 128-bit lane),
/// cutting loads/shifts/masks in half and storing each completed 16-byte word directly to `dst`.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! pack_bp128_avx2_body {
    ($b:literal, $vals:expr, $dst:expr) => {{
        use core::arch::x86_64::*;

        const B: usize = $b;
        let mask = _mm256_set1_epi32(((1u32 << B) - 1) as i32);
        let src_ptr = $vals.as_ptr();
        let dst: *mut u8 = $dst;
        let mut acc = _mm256_setzero_si256();
        let mut prev_odd_carry = _mm_setzero_si128();

        unroll_16!(K => {
            const BIT_POS: usize = (K * 2 * B) % 32;
            const WORD_IDX: usize = (K * 2 * B) / 32;
            const END_VAL: usize = BIT_POS + B;
            const END_STEP: usize = BIT_POS + 2 * B;

            let v = _mm256_and_si256(_mm256_loadu_si256(src_ptr.add(K * 8).cast()), mask);
            if BIT_POS == 0 {
                acc = v;
            } else {
                acc = _mm256_or_si256(acc, _mm256_slli_epi32::<{ BIT_POS as i32 }>(v));
            }
            if END_STEP >= 32 {
                let even = _mm256_castsi256_si128(acc);
                let odd = _mm256_extracti128_si256::<1>(acc);
                let w = _mm_or_si128(
                    _mm_or_si128(even, prev_odd_carry),
                    _mm_slli_epi32::<{ B as i32 }>(odd),
                );
                _mm_storeu_si128(dst.add(WORD_IDX * 16).cast(), w);
                if K < 15 {
                    prev_odd_carry = _mm_srli_epi32::<{ (32 - B) as i32 }>(odd);

                    if END_VAL > 32 {
                        acc = _mm256_srli_epi32::<{ (32 - BIT_POS) as i32 }>(v);
                    } else if END_STEP > 32 {
                        acc = _mm256_setzero_si256();
                    }
                }
            }
        });
    }};
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
#[allow(unused_assignments)]
#[inline(never)]
unsafe fn pack_bp128_avx2(vals: &[u32; BLOCK_LEN], b: usize, dst: *mut u8) {
    unsafe {
        match b {
            1 => pack_bp128_avx2_body!(1, vals, dst),
            2 => pack_bp128_avx2_body!(2, vals, dst),
            3 => pack_bp128_avx2_body!(3, vals, dst),
            4 => pack_bp128_avx2_body!(4, vals, dst),
            5 => pack_bp128_avx2_body!(5, vals, dst),
            6 => pack_bp128_avx2_body!(6, vals, dst),
            7 => pack_bp128_avx2_body!(7, vals, dst),
            8 => pack_bp128_avx2_body!(8, vals, dst),
            9 => pack_bp128_avx2_body!(9, vals, dst),
            10 => pack_bp128_avx2_body!(10, vals, dst),
            11 => pack_bp128_avx2_body!(11, vals, dst),
            12 => pack_bp128_avx2_body!(12, vals, dst),
            13 => pack_bp128_avx2_body!(13, vals, dst),
            14 => pack_bp128_avx2_body!(14, vals, dst),
            15 => pack_bp128_avx2_body!(15, vals, dst),
            16 => pack_bp128_avx2_body!(16, vals, dst),
            17 => pack_bp128_sse2_body!(17, vals, dst),
            _ => unreachable!(),
        }
    }
}

/// x86_64 SSE2/AVX2 4-lane BP128 pack wrapper for parity tests (bit-exact with scalar).
#[cfg(all(
    test,
    feature = "simd",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
fn pack_bp128(vals: &[u32; BLOCK_LEN], b: usize, out: &mut Vec<u8>) {
    if b == 0 {
        return;
    }
    debug_assert!(b <= MAX_BITS);
    let byte_len = 16 * b;
    out.reserve(byte_len);
    let start = out.len();
    // SAFETY: `reserve(byte_len)` guarantees `byte_len` writable bytes at `start`.
    // Both `pack_bp128_avx2` and `pack_bp128_sse2` initialize every byte in `0..16*b`.
    unsafe {
        let dst = out.as_mut_ptr().add(start);
        if has_avx2() {
            pack_bp128_avx2(vals, b, dst);
        } else {
            pack_bp128_sse2(vals, b, dst);
        }
        out.set_len(start + byte_len);
    }
}

/// Unrolled constant-`B` SSE2 4-lane BP128 unpack (optional fused SIMD unzigzag).
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! unpack_bp128_sse2_body {
    ($b:literal, $unzigzag:expr, $src:expr, $out:expr) => {{
        use core::arch::x86_64::*;

        const B: usize = $b;
        let src: *const u8 = $src;
        let out: *mut u32 = $out;
        let mask = _mm_set1_epi32(((1u32 << B) - 1) as i32);
        let one = _mm_set1_epi32(1);
        let zero = _mm_setzero_si128();
        let mut cur = _mm_setzero_si128();

        unroll_32!(G => {
            const BIT_POS: usize = (G * B) % 32;
            const WORD_IDX: usize = (G * B) / 32;
            const NEXT_POS: usize = BIT_POS + B;

            if BIT_POS == 0 {
                cur = _mm_loadu_si128(src.add(WORD_IDX * 16).cast());
            }
            let mut v = if BIT_POS == 0 {
                cur
            } else {
                _mm_srli_epi32::<{ BIT_POS as i32 }>(cur)
            };
            if NEXT_POS > 32 {
                let next = _mm_loadu_si128(src.add((WORD_IDX + 1) * 16).cast());
                v = _mm_or_si128(v, _mm_slli_epi32::<{ (32 - BIT_POS) as i32 }>(next));
                if G < 31 {
                    cur = next;
                }
            }
            if NEXT_POS != 32 {
                v = _mm_and_si128(v, mask);
            }
            if $unzigzag {
                let half = _mm_srli_epi32::<1>(v);
                let sign = _mm_sub_epi32(zero, _mm_and_si128(v, one));
                v = _mm_xor_si128(half, sign);
            }
            _mm_storeu_si128(out.add(G * 4).cast(), v);
        });
    }};
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[allow(unused_assignments)]
#[inline(never)]
unsafe fn unpack_bp128_sse2<const UNZIGZAG: bool>(src: *const u8, b: usize, out: *mut u32) {
    unsafe {
        use core::arch::x86_64::*;
        match b {
            0 => {
                let zero = _mm_setzero_si128();
                for g in 0..32 {
                    _mm_storeu_si128(out.add(g * 4).cast(), zero);
                }
            }
            1 => unpack_bp128_sse2_body!(1, UNZIGZAG, src, out),
            2 => unpack_bp128_sse2_body!(2, UNZIGZAG, src, out),
            3 => unpack_bp128_sse2_body!(3, UNZIGZAG, src, out),
            4 => unpack_bp128_sse2_body!(4, UNZIGZAG, src, out),
            5 => unpack_bp128_sse2_body!(5, UNZIGZAG, src, out),
            6 => unpack_bp128_sse2_body!(6, UNZIGZAG, src, out),
            7 => unpack_bp128_sse2_body!(7, UNZIGZAG, src, out),
            8 => unpack_bp128_sse2_body!(8, UNZIGZAG, src, out),
            9 => unpack_bp128_sse2_body!(9, UNZIGZAG, src, out),
            10 => unpack_bp128_sse2_body!(10, UNZIGZAG, src, out),
            11 => unpack_bp128_sse2_body!(11, UNZIGZAG, src, out),
            12 => unpack_bp128_sse2_body!(12, UNZIGZAG, src, out),
            13 => unpack_bp128_sse2_body!(13, UNZIGZAG, src, out),
            14 => unpack_bp128_sse2_body!(14, UNZIGZAG, src, out),
            15 => unpack_bp128_sse2_body!(15, UNZIGZAG, src, out),
            16 => unpack_bp128_sse2_body!(16, UNZIGZAG, src, out),
            17 => unpack_bp128_sse2_body!(17, UNZIGZAG, src, out),
            _ => unreachable!(),
        }
    }
}

/// Unrolled constant-`B` AVX2 paired-group 4-lane BP128 unpack (`1 <= B <= 16`).
/// Pairs word `W[w]` (low 128-bit lane) with `W_shift[w] = (W[w] >> B) | (W[w+1] << (32 - B))`
/// (high 128-bit lane) so each 256-bit step emits 8 contiguous `u32`/`i32` outputs in one store.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! unpack_bp128_avx2_body {
    ($b:literal, $unzigzag:expr, $src:expr, $out:expr) => {{
        use core::arch::x86_64::*;

        const B: usize = $b;
        let src: *const u8 = $src;
        let out: *mut u32 = $out;
        let mask = _mm256_set1_epi32(((1u32 << B) - 1) as i32);
        let one = _mm256_set1_epi32(1);
        let zero = _mm256_setzero_si256();

        let mut w_next = _mm_loadu_si128(src.cast());
        let mut cur = _mm256_setzero_si256();

        unroll_16!(K => {
            const BIT_POS: usize = (K * 2 * B) % 32;
            const WORD_IDX: usize = (K * 2 * B) / 32;
            const END_VAL: usize = BIT_POS + B;

            const NEED_LOAD: bool = if K == 0 {
                true
            } else {
                let prev_bit_pos = ((K - 1) * 2 * B) % 32;
                let prev_word_idx = ((K - 1) * 2 * B) / 32;
                (prev_bit_pos + B <= 32) && (WORD_IDX != prev_word_idx)
            };

            if NEED_LOAD {
                let w_cur = w_next;
                let w_shift = if WORD_IDX + 1 < B {
                    w_next = _mm_loadu_si128(src.add((WORD_IDX + 1) * 16).cast());
                    _mm_or_si128(
                        _mm_srli_epi32::<{ B as i32 }>(w_cur),
                        _mm_slli_epi32::<{ (32 - B) as i32 }>(w_next),
                    )
                } else {
                    _mm_srli_epi32::<{ B as i32 }>(w_cur)
                };
                cur = _mm256_set_m128i(w_shift, w_cur);
            }

            let mut v = if BIT_POS == 0 {
                cur
            } else {
                _mm256_srli_epi32::<{ BIT_POS as i32 }>(cur)
            };

            if END_VAL > 32 {
                let w_cur = w_next;
                let w_shift = if WORD_IDX + 2 < B {
                    w_next = _mm_loadu_si128(src.add((WORD_IDX + 2) * 16).cast());
                    _mm_or_si128(
                        _mm_srli_epi32::<{ B as i32 }>(w_cur),
                        _mm_slli_epi32::<{ (32 - B) as i32 }>(w_next),
                    )
                } else {
                    _mm_srli_epi32::<{ B as i32 }>(w_cur)
                };
                let next_pair = _mm256_set_m128i(w_shift, w_cur);
                v = _mm256_or_si256(
                    v,
                    _mm256_slli_epi32::<{ (32 - BIT_POS) as i32 }>(next_pair),
                );
                if K < 15 {
                    cur = next_pair;
                }
            }

            if END_VAL != 32 {
                v = _mm256_and_si256(v, mask);
            }
            if $unzigzag {
                let half = _mm256_srli_epi32::<1>(v);
                let sign = _mm256_sub_epi32(zero, _mm256_and_si256(v, one));
                v = _mm256_xor_si256(half, sign);
            }
            _mm256_storeu_si256(out.add(K * 8).cast(), v);
        });
    }};
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
#[allow(unused_assignments)]
#[inline(never)]
unsafe fn unpack_bp128_avx2<const UNZIGZAG: bool>(src: *const u8, b: usize, out: *mut u32) {
    unsafe {
        use core::arch::x86_64::*;
        match b {
            0 => {
                let zero = _mm256_setzero_si256();
                for k in 0..16 {
                    _mm256_storeu_si256(out.add(k * 8).cast(), zero);
                }
            }
            1 => unpack_bp128_avx2_body!(1, UNZIGZAG, src, out),
            2 => unpack_bp128_avx2_body!(2, UNZIGZAG, src, out),
            3 => unpack_bp128_avx2_body!(3, UNZIGZAG, src, out),
            4 => unpack_bp128_avx2_body!(4, UNZIGZAG, src, out),
            5 => unpack_bp128_avx2_body!(5, UNZIGZAG, src, out),
            6 => unpack_bp128_avx2_body!(6, UNZIGZAG, src, out),
            7 => unpack_bp128_avx2_body!(7, UNZIGZAG, src, out),
            8 => unpack_bp128_avx2_body!(8, UNZIGZAG, src, out),
            9 => unpack_bp128_avx2_body!(9, UNZIGZAG, src, out),
            10 => unpack_bp128_avx2_body!(10, UNZIGZAG, src, out),
            11 => unpack_bp128_avx2_body!(11, UNZIGZAG, src, out),
            12 => unpack_bp128_avx2_body!(12, UNZIGZAG, src, out),
            13 => unpack_bp128_avx2_body!(13, UNZIGZAG, src, out),
            14 => unpack_bp128_avx2_body!(14, UNZIGZAG, src, out),
            15 => unpack_bp128_avx2_body!(15, UNZIGZAG, src, out),
            16 => unpack_bp128_avx2_body!(16, UNZIGZAG, src, out),
            17 => unpack_bp128_sse2_body!(17, UNZIGZAG, src, out),
            _ => unreachable!(),
        }
    }
}

// For 1, 2 and 4 bits, every symbol fits within one byte. Reorder a
// four-lane input word into eight groups of four symbols, then apply one
// shift per group and decode 32 signed bytes with a single shuffle.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_small_i16<const B: usize>(src: *const u8, dst: *mut i16) {
    use core::arch::x86_64::*;
    const { assert!(matches!(B, 1 | 2 | 4)) };
    let shifts = const {
        let mut shifts = [0i32; 8];
        let mut i = 0;
        while i < 8 {
            shifts[i] = ((i * B) & 7) as i32;
            i += 1;
        }
        shifts
    };
    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8,
    ));
    // SAFETY: the block decoder checked 16*B input bytes and space for
    // 128 outputs. Each iteration reads one of B words and writes 32 i16s.
    unsafe {
        let shifts = _mm256_loadu_si256(shifts.as_ptr().cast());
        let mask = _mm256_set1_epi8((1 << B) - 1);
        macro_rules! decode {
            ($j:literal) => {{
                const J: usize = $j;
                let index: [u8; 32] = const {
                    let mut index = [0; 32];
                    let mut i = 0;
                    while i < 32 {
                        index[i] = ((i % 4) * 4 + ((J * 8 + i / 4) * B / 8) % 4) as u8;
                        i += 1;
                    }
                    index
                };
                let word = _mm_loadu_si128(src.add(16 * (J * B / 4)).cast());
                let bytes = _mm256_shuffle_epi8(
                    _mm256_broadcastsi128_si256(word),
                    _mm256_loadu_si256(index.as_ptr().cast()),
                );
                let codes = _mm256_and_si256(_mm256_srlv_epi32(bytes, shifts), mask);
                let d = _mm256_shuffle_epi8(lut, codes);
                _mm256_storeu_si256(
                    dst.add(J * 32).cast(),
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(d)),
                );
                _mm256_storeu_si256(
                    dst.add(J * 32 + 16).cast(),
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(d)),
                );
            }};
        }
        decode!(0);
        decode!(1);
        decode!(2);
        decode!(3);
    }
}

/// Direct AVX2 BP128 unpack + unzigzag into 128 signed `i16` values (`b = 1..=15`).
///
/// Pre-builds `B` 256-bit word pairs `[W[w] | (W[w] >> 2B) | (W[w+1] << (32 - 2B))]`
/// so each extract yields `[g0 | g2]` and `[g1 | g3]`, and `_mm256_packs_epi32`
/// produces `[g0, g1 | g2, g3]` in exact order with ZERO cross-lane `vpermq`,
/// followed by 16-lane `i16` unzigzag and 8 total 256-bit stores.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! unpack_bp128_i16_avx2_body {
    ($b:literal, $src:expr, $out:expr) => {{
        use core::arch::x86_64::*;

        const B: usize = $b;
        let src: *const u8 = $src;
        let out: *mut i16 = $out;
        let mask = _mm256_set1_epi32(((1u32 << B) - 1) as i32);
        let one16 = _mm256_set1_epi16(1);
        let zero = _mm256_setzero_si256();

        let mut pairs = [_mm256_setzero_si256(); B];
        let mut w_cur = _mm_loadu_si128(src.cast());
        for w in 0..B {
            if B.is_power_of_two() {
                let hi = _mm_srli_epi32::<{ (2 * B) as i32 }>(w_cur);
                pairs[w] = _mm256_set_m128i(hi, w_cur);
                if w + 1 < B {
                    w_cur = _mm_loadu_si128(src.add((w + 1) * 16).cast());
                }
            } else if w + 1 < B {
                let w_nxt = _mm_loadu_si128(src.add((w + 1) * 16).cast());
                let hi = _mm_or_si128(
                    _mm_srli_epi32::<{ (2 * B) as i32 }>(w_cur),
                    _mm_slli_epi32::<{ (32 - 2 * B) as i32 }>(w_nxt),
                );
                pairs[w] = _mm256_set_m128i(hi, w_cur);
                w_cur = w_nxt;
            } else {
                let hi = _mm_srli_epi32::<{ (2 * B) as i32 }>(w_cur);
                pairs[w] = _mm256_set_m128i(hi, w_cur);
            }
        }

        unroll_8!(J => {
            const W0: usize = (4 * J * B) / 32;
            const P0: usize = (4 * J * B) % 32;
            const E0: usize = P0 + B;
            const W0_NEXT: usize = if E0 > 32 { W0 + 1 } else { W0 };
            const SH0: i32 = if E0 > 32 { (32 - P0) as i32 } else { 1 };

            let mut u0 = if P0 == 0 {
                pairs[W0]
            } else {
                _mm256_srli_epi32::<{ P0 as i32 }>(pairs[W0])
            };
            if E0 > 32 {
                u0 = _mm256_or_si256(u0, _mm256_slli_epi32::<SH0>(pairs[W0_NEXT]));
            }
            if E0 != 32 {
                u0 = _mm256_and_si256(u0, mask);
            }

            const W1: usize = ((4 * J + 1) * B) / 32;
            const P1: usize = ((4 * J + 1) * B) % 32;
            const E1: usize = P1 + B;
            const W1_NEXT: usize = if E1 > 32 { W1 + 1 } else { W1 };
            const SH1: i32 = if E1 > 32 { (32 - P1) as i32 } else { 1 };

            let mut u1 = if P1 == 0 {
                pairs[W1]
            } else {
                _mm256_srli_epi32::<{ P1 as i32 }>(pairs[W1])
            };
            if E1 > 32 {
                u1 = _mm256_or_si256(u1, _mm256_slli_epi32::<SH1>(pairs[W1_NEXT]));
            }
            if E1 != 32 {
                u1 = _mm256_and_si256(u1, mask);
            }

            // B <= 15 => u0, u1 in 0..=32767 (no signed saturation in packs_epi32).
            let pu = _mm256_packs_epi32(u0, u1);
            let res = if B <= 4 {
                // All 16 zigzag values fit one byte-shuffle table. The
                // high bytes of pu are zero, so sign extend the low bytes.
                let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
                    0,-1,1,-2,2,-3,3,-4,4,-5,5,-6,6,-7,7,-8
                ));
                let bytes = _mm256_shuffle_epi8(lut, pu);
                _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(bytes))
            } else {
                let half = _mm256_srli_epi16::<1>(pu);
                let sign = _mm256_sub_epi16(zero, _mm256_and_si256(pu, one16));
                _mm256_xor_si256(half, sign)
            };
            _mm256_storeu_si256(out.add(J * 16).cast(), res);
        });
    }};
}

/// Unpack + unzigzag a 128-element BP128 block (`b <= 16`) directly into 128 signed `i16` values.
///
/// # Safety
/// Caller must verify AVX2 support, `b <= 16`, `src` readable for `16 * b` bytes,
/// and `out` writable for `128` `i16` elements.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn unpack_bp128_i16_avx2(src: *const u8, b: usize, out: *mut i16) {
    unsafe {
        use core::arch::x86_64::*;
        match b {
            0 => {
                let zero = _mm256_setzero_si256();
                for j in 0..8usize {
                    _mm256_storeu_si256(out.add(j * 16).cast(), zero);
                }
            }
            1 => unpack_bp128_i16_avx2_body!(1, src, out),
            2 => unpack_bp128_i16_avx2_body!(2, src, out),
            3 => unpack_bp128_i16_avx2_body!(3, src, out),
            4 => unpack_bp128_i16_avx2_body!(4, src, out),
            5 => unpack_bp128_i16_avx2_body!(5, src, out),
            6 => unpack_bp128_i16_avx2_body!(6, src, out),
            7 => unpack_bp128_i16_avx2_body!(7, src, out),
            8 => unpack_bp128_i16_avx2_body!(8, src, out),
            9 => unpack_bp128_i16_avx2_body!(9, src, out),
            10 => unpack_bp128_i16_avx2_body!(10, src, out),
            11 => unpack_bp128_i16_avx2_body!(11, src, out),
            12 => unpack_bp128_i16_avx2_body!(12, src, out),
            13 => unpack_bp128_i16_avx2_body!(13, src, out),
            14 => unpack_bp128_i16_avx2_body!(14, src, out),
            15 => unpack_bp128_i16_avx2_body!(15, src, out),
            16 => {
                let zero = _mm256_setzero_si256();
                let one16 = _mm256_set1_epi16(1);
                let deint = _mm256_setr_epi8(
                    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13,
                    2, 3, 6, 7, 10, 11, 14, 15,
                );
                for j in 0..8usize {
                    let w = _mm256_loadu_si256(src.add(j * 32).cast());
                    let half = _mm256_srli_epi16::<1>(w);
                    let sign = _mm256_sub_epi16(zero, _mm256_and_si256(w, one16));
                    let d = _mm256_xor_si256(half, sign);
                    let ordered = _mm256_shuffle_epi8(d, deint);
                    _mm256_storeu_si256(out.add(j * 16).cast(), ordered);
                }
            }
            _ => unreachable!(),
        }
    }
}

#[cfg(all(
    test,
    feature = "simd",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
#[inline]
fn unpack_bp128(src: &[u8], b: usize, out: &mut [u32; BLOCK_LEN]) {
    debug_assert!(b <= MAX_BITS);
    debug_assert!(src.len() >= 16 * b);
    // SAFETY: Caller verified `src.len() >= 16 * b` and `b <= MAX_BITS`; `out` has 128 `u32`s.
    unsafe {
        if has_avx2() {
            unpack_bp128_avx2::<false>(src.as_ptr(), b, out.as_mut_ptr());
        } else {
            unpack_bp128_sse2::<false>(src.as_ptr(), b, out.as_mut_ptr());
        }
    }
}

#[cfg(all(
    test,
    feature = "simd",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
#[inline]
fn unpack_bp128_i32(src: &[u8], b: usize, out: &mut [i32; BLOCK_LEN]) {
    debug_assert!(b <= MAX_BITS);
    debug_assert!(src.len() >= 16 * b);
    // SAFETY: Caller verified `src.len() >= 16 * b` and `b <= MAX_BITS`; `out` has 128 `i32`s
    // (same layout and alignment as `[u32; 128]`), and `UNZIGZAG = true` writes signed `i32` values.
    unsafe {
        if has_avx2() {
            unpack_bp128_avx2::<true>(src.as_ptr(), b, out.as_mut_ptr().cast());
        } else {
            unpack_bp128_sse2::<true>(src.as_ptr(), b, out.as_mut_ptr().cast());
        }
    }
}

/// Unrolled constant-`B` aarch64 NEON 4-lane BP128 pack: writes `16 * B` bytes directly to `dst`
/// with zero stack array and immediate constant shifts.
#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
macro_rules! pack_bp128_neon_body {
    ($b:literal, $vals:expr, $dst:expr) => {{
        use core::arch::aarch64::*;

        const B: usize = $b;
        let mask = vdupq_n_u32((1u32 << B) - 1);
        let src_ptr = $vals.as_ptr();
        let dst: *mut u8 = $dst;
        let mut acc = vdupq_n_u32(0);

        unroll_32!(G => {
            const BIT_POS: usize = (G * B) % 32;
            const WORD_IDX: usize = (G * B) / 32;
            const NEXT_POS: usize = BIT_POS + B;
            const SH_L: i32 = if BIT_POS > 0 { BIT_POS as i32 } else { 1 };
            const SH_R: i32 = if NEXT_POS > 32 {
                (32 - BIT_POS) as i32
            } else {
                1
            };

            let v = vandq_u32(vld1q_u32(src_ptr.add(G * 4)), mask);
            if BIT_POS == 0 {
                acc = v;
            } else {
                acc = vsliq_n_u32::<SH_L>(acc, v);
            }
            if NEXT_POS >= 32 {
                vst1q_u8(dst.add(WORD_IDX * 16), vreinterpretq_u8_u32(acc));
                if G < 31 && NEXT_POS > 32 {
                    acc = vshrq_n_u32::<SH_R>(v);
                }
            }
        });
    }};
}

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
#[allow(unused_assignments)]
#[inline(never)]
unsafe fn pack_bp128_neon(vals: &[u32; BLOCK_LEN], b: usize, dst: *mut u8) {
    unsafe {
        match b {
            1 => pack_bp128_neon_body!(1, vals, dst),
            2 => pack_bp128_neon_body!(2, vals, dst),
            3 => pack_bp128_neon_body!(3, vals, dst),
            4 => pack_bp128_neon_body!(4, vals, dst),
            5 => pack_bp128_neon_body!(5, vals, dst),
            6 => pack_bp128_neon_body!(6, vals, dst),
            7 => pack_bp128_neon_body!(7, vals, dst),
            8 => pack_bp128_neon_body!(8, vals, dst),
            9 => pack_bp128_neon_body!(9, vals, dst),
            10 => pack_bp128_neon_body!(10, vals, dst),
            11 => pack_bp128_neon_body!(11, vals, dst),
            12 => pack_bp128_neon_body!(12, vals, dst),
            13 => pack_bp128_neon_body!(13, vals, dst),
            14 => pack_bp128_neon_body!(14, vals, dst),
            15 => pack_bp128_neon_body!(15, vals, dst),
            16 => pack_bp128_neon_body!(16, vals, dst),
            17 => pack_bp128_neon_body!(17, vals, dst),
            _ => unreachable!(),
        }
    }
}

/// aarch64 NEON 4-lane BP128 pack (bit-exact with scalar, zero stack array).
#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
fn pack_bp128(vals: &[u32; BLOCK_LEN], b: usize, out: &mut Vec<u8>) {
    if b == 0 {
        return;
    }
    debug_assert!(b <= MAX_BITS);
    let byte_len = 16 * b;
    out.reserve(byte_len);
    let start = out.len();
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    // SAFETY: NEON is mandatory on aarch64; `reserve(byte_len)` guarantees `byte_len`
    // writable bytes in `spare_capacity_mut`, and `pack_bp128_neon` initializes every byte.
    unsafe {
        pack_bp128_neon(vals, b, dst);
        out.set_len(start + byte_len);
    }
}

/// Unrolled constant-`B` aarch64 NEON 4-lane BP128 unpack (optional fused SIMD unzigzag).
#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
macro_rules! unpack_bp128_neon_body {
    ($b:literal, $unzigzag:expr, $src:expr, $out:expr) => {{
        use core::arch::aarch64::*;

        const B: usize = $b;
        let src: *const u8 = $src;
        let out: *mut u32 = $out;
        let mask = vdupq_n_u32((1u32 << B) - 1);
        let one = vdupq_n_u32(1);
        let zero = vdupq_n_u32(0);
        let mut cur = vdupq_n_u32(0);

        unroll_32!(G => {
            const BIT_POS: usize = (G * B) % 32;
            const WORD_IDX: usize = (G * B) / 32;
            const NEXT_POS: usize = BIT_POS + B;
            const SH_R: i32 = if BIT_POS > 0 { BIT_POS as i32 } else { 1 };
            const SH_L: i32 = if NEXT_POS > 32 {
                (32 - BIT_POS) as i32
            } else {
                1
            };

            if BIT_POS == 0 {
                cur = vreinterpretq_u32_u8(vld1q_u8(src.add(WORD_IDX * 16)));
            }
            let mut v = if BIT_POS == 0 {
                cur
            } else {
                vshrq_n_u32::<SH_R>(cur)
            };
            if NEXT_POS > 32 {
                let next = vreinterpretq_u32_u8(vld1q_u8(src.add((WORD_IDX + 1) * 16)));
                v = vsliq_n_u32::<SH_L>(v, next);
                if G < 31 {
                    cur = next;
                }
            }
            if NEXT_POS != 32 {
                v = vandq_u32(v, mask);
            }
            if $unzigzag {
                let half = vshrq_n_u32::<1>(v);
                let sign = vsubq_u32(zero, vandq_u32(v, one));
                v = veorq_u32(half, sign);
            }
            vst1q_u32(out.add(G * 4), v);
        });
    }};
}

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
#[allow(unused_assignments)]
#[inline(never)]
unsafe fn unpack_bp128_neon<const UNZIGZAG: bool>(src: *const u8, b: usize, out: *mut u32) {
    unsafe {
        use core::arch::aarch64::*;
        match b {
            0 => {
                let zero = vdupq_n_u32(0);
                for g in 0..32 {
                    vst1q_u32(out.add(g * 4), zero);
                }
            }
            1 => unpack_bp128_neon_body!(1, UNZIGZAG, src, out),
            2 => unpack_bp128_neon_body!(2, UNZIGZAG, src, out),
            3 => unpack_bp128_neon_body!(3, UNZIGZAG, src, out),
            4 => unpack_bp128_neon_body!(4, UNZIGZAG, src, out),
            5 => unpack_bp128_neon_body!(5, UNZIGZAG, src, out),
            6 => unpack_bp128_neon_body!(6, UNZIGZAG, src, out),
            7 => unpack_bp128_neon_body!(7, UNZIGZAG, src, out),
            8 => unpack_bp128_neon_body!(8, UNZIGZAG, src, out),
            9 => unpack_bp128_neon_body!(9, UNZIGZAG, src, out),
            10 => unpack_bp128_neon_body!(10, UNZIGZAG, src, out),
            11 => unpack_bp128_neon_body!(11, UNZIGZAG, src, out),
            12 => unpack_bp128_neon_body!(12, UNZIGZAG, src, out),
            13 => unpack_bp128_neon_body!(13, UNZIGZAG, src, out),
            14 => unpack_bp128_neon_body!(14, UNZIGZAG, src, out),
            15 => unpack_bp128_neon_body!(15, UNZIGZAG, src, out),
            16 => unpack_bp128_neon_body!(16, UNZIGZAG, src, out),
            17 => unpack_bp128_neon_body!(17, UNZIGZAG, src, out),
            _ => unreachable!(),
        }
    }
}

#[cfg(all(
    test,
    feature = "simd",
    target_arch = "aarch64",
    target_feature = "neon"
))]
#[inline]
fn unpack_bp128(src: &[u8], b: usize, out: &mut [u32; BLOCK_LEN]) {
    debug_assert!(b <= MAX_BITS);
    debug_assert!(src.len() >= 16 * b);
    // SAFETY: NEON is mandatory on aarch64; caller verified `src.len() >= 16 * b`.
    unsafe {
        unpack_bp128_neon::<false>(src.as_ptr(), b, out.as_mut_ptr());
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn unpack_bp128_i32(src: &[u8], b: usize, out: &mut [i32; BLOCK_LEN]) {
    debug_assert!(b <= MAX_BITS);
    debug_assert!(src.len() >= 16 * b);
    // SAFETY: NEON is mandatory on aarch64; caller verified `src.len() >= 16 * b` and `out`
    // has 128 `i32`s (identical layout to `[u32; 128]`), written with fused SIMD unzigzag.
    unsafe {
        unpack_bp128_neon::<true>(src.as_ptr(), b, out.as_mut_ptr().cast());
    }
}

/// Unrolled constant-`B` WASM128 4-lane BP128 pack: writes `16 * B` bytes directly to `dst`
/// with zero stack array and constant shift amounts.
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
macro_rules! pack_bp128_wasm_body {
    ($b:literal, $vals:expr, $dst:expr) => {{
        use core::arch::wasm32::*;

        const B: usize = $b;
        let mask = u32x4_splat((1u32 << B) - 1);
        let src_ptr = $vals.as_ptr();
        let dst: *mut u8 = $dst;
        let mut acc = u32x4_splat(0);

        unroll_32!(G => {
            const BIT_POS: usize = (G * B) % 32;
            const WORD_IDX: usize = (G * B) / 32;
            const NEXT_POS: usize = BIT_POS + B;

            let v = v128_and(v128_load(src_ptr.add(G * 4).cast()), mask);
            if BIT_POS == 0 {
                acc = v;
            } else {
                acc = v128_or(acc, u32x4_shl(v, BIT_POS as u32));
            }
            if NEXT_POS >= 32 {
                v128_store(dst.add(WORD_IDX * 16).cast(), acc);
                if G < 31 && NEXT_POS > 32 {
                    acc = u32x4_shr(v, (32 - BIT_POS) as u32);
                }
            }
        });
    }};
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unused_assignments)]
#[inline(never)]
unsafe fn pack_bp128_wasm(vals: &[u32; BLOCK_LEN], b: usize, dst: *mut u8) {
    unsafe {
        match b {
            1 => pack_bp128_wasm_body!(1, vals, dst),
            2 => pack_bp128_wasm_body!(2, vals, dst),
            3 => pack_bp128_wasm_body!(3, vals, dst),
            4 => pack_bp128_wasm_body!(4, vals, dst),
            5 => pack_bp128_wasm_body!(5, vals, dst),
            6 => pack_bp128_wasm_body!(6, vals, dst),
            7 => pack_bp128_wasm_body!(7, vals, dst),
            8 => pack_bp128_wasm_body!(8, vals, dst),
            9 => pack_bp128_wasm_body!(9, vals, dst),
            10 => pack_bp128_wasm_body!(10, vals, dst),
            11 => pack_bp128_wasm_body!(11, vals, dst),
            12 => pack_bp128_wasm_body!(12, vals, dst),
            13 => pack_bp128_wasm_body!(13, vals, dst),
            14 => pack_bp128_wasm_body!(14, vals, dst),
            15 => pack_bp128_wasm_body!(15, vals, dst),
            16 => pack_bp128_wasm_body!(16, vals, dst),
            17 => pack_bp128_wasm_body!(17, vals, dst),
            _ => unreachable!(),
        }
    }
}

/// WASM128 4-lane BP128 pack (bit-exact with scalar, zero stack array).
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn pack_bp128(vals: &[u32; BLOCK_LEN], b: usize, out: &mut Vec<u8>) {
    if b == 0 {
        return;
    }
    debug_assert!(b <= MAX_BITS);
    let byte_len = 16 * b;
    out.reserve(byte_len);
    let start = out.len();
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    // SAFETY: `simd128` is enabled via `target_feature`; `reserve(byte_len)` guarantees
    // `byte_len` writable bytes in `spare_capacity_mut`, and `pack_bp128_wasm` initializes all.
    unsafe {
        pack_bp128_wasm(vals, b, dst);
        out.set_len(start + byte_len);
    }
}

/// Unrolled constant-`B` WASM128 4-lane BP128 unpack (optional fused SIMD unzigzag).
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
macro_rules! unpack_bp128_wasm_body {
    ($b:literal, $unzigzag:expr, $src:expr, $out:expr) => {{
        use core::arch::wasm32::*;

        const B: usize = $b;
        let src: *const u8 = $src;
        let out: *mut u32 = $out;
        let mask = u32x4_splat((1u32 << B) - 1);
        let one = u32x4_splat(1);
        let mut cur = u32x4_splat(0);

        unroll_32!(G => {
            const BIT_POS: usize = (G * B) % 32;
            const WORD_IDX: usize = (G * B) / 32;
            const NEXT_POS: usize = BIT_POS + B;

            if BIT_POS == 0 {
                cur = v128_load(src.add(WORD_IDX * 16).cast());
            }
            let mut v = if BIT_POS == 0 {
                cur
            } else {
                u32x4_shr(cur, BIT_POS as u32)
            };
            if NEXT_POS > 32 {
                let next = v128_load(src.add((WORD_IDX + 1) * 16).cast());
                v = v128_or(v, u32x4_shl(next, (32 - BIT_POS) as u32));
                if G < 31 {
                    cur = next;
                }
            }
            if NEXT_POS != 32 {
                v = v128_and(v, mask);
            }
            if $unzigzag {
                let half = u32x4_shr(v, 1);
                let sign = i32x4_neg(v128_and(v, one));
                v = v128_xor(half, sign);
            }
            v128_store(out.add(G * 4).cast(), v);
        });
    }};
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unused_assignments)]
#[inline(never)]
unsafe fn unpack_bp128_wasm<const UNZIGZAG: bool>(src: *const u8, b: usize, out: *mut u32) {
    unsafe {
        use core::arch::wasm32::*;
        match b {
            0 => {
                let zero = u32x4_splat(0);
                for g in 0..32 {
                    v128_store(out.add(g * 4).cast(), zero);
                }
            }
            1 => unpack_bp128_wasm_body!(1, UNZIGZAG, src, out),
            2 => unpack_bp128_wasm_body!(2, UNZIGZAG, src, out),
            3 => unpack_bp128_wasm_body!(3, UNZIGZAG, src, out),
            4 => unpack_bp128_wasm_body!(4, UNZIGZAG, src, out),
            5 => unpack_bp128_wasm_body!(5, UNZIGZAG, src, out),
            6 => unpack_bp128_wasm_body!(6, UNZIGZAG, src, out),
            7 => unpack_bp128_wasm_body!(7, UNZIGZAG, src, out),
            8 => unpack_bp128_wasm_body!(8, UNZIGZAG, src, out),
            9 => unpack_bp128_wasm_body!(9, UNZIGZAG, src, out),
            10 => unpack_bp128_wasm_body!(10, UNZIGZAG, src, out),
            11 => unpack_bp128_wasm_body!(11, UNZIGZAG, src, out),
            12 => unpack_bp128_wasm_body!(12, UNZIGZAG, src, out),
            13 => unpack_bp128_wasm_body!(13, UNZIGZAG, src, out),
            14 => unpack_bp128_wasm_body!(14, UNZIGZAG, src, out),
            15 => unpack_bp128_wasm_body!(15, UNZIGZAG, src, out),
            16 => unpack_bp128_wasm_body!(16, UNZIGZAG, src, out),
            17 => unpack_bp128_wasm_body!(17, UNZIGZAG, src, out),
            _ => unreachable!(),
        }
    }
}

#[cfg(all(
    test,
    feature = "simd",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
#[inline]
fn unpack_bp128(src: &[u8], b: usize, out: &mut [u32; BLOCK_LEN]) {
    debug_assert!(b <= MAX_BITS);
    debug_assert!(src.len() >= 16 * b);
    // SAFETY: `simd128` is enabled via `target_feature`; caller verified `src.len() >= 16 * b`.
    unsafe {
        unpack_bp128_wasm::<false>(src.as_ptr(), b, out.as_mut_ptr());
    }
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn unpack_bp128_i32(src: &[u8], b: usize, out: &mut [i32; BLOCK_LEN]) {
    debug_assert!(b <= MAX_BITS);
    debug_assert!(src.len() >= 16 * b);
    // SAFETY: `simd128` is enabled via `target_feature`; caller verified `src.len() >= 16 * b`
    // and `out` has 128 `i32`s (identical layout to `[u32; 128]`), written with fused SIMD unzigzag.
    unsafe {
        unpack_bp128_wasm::<true>(src.as_ptr(), b, out.as_mut_ptr().cast());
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

/// Collect `(idx, v >> b)` for all elements with `v >> b != 0` in a full 128-element block.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn collect_exceptions_avx2(
    arr: &[u32; BLOCK_LEN],
    b: usize,
    exc_indices: &mut [u8; BLOCK_LEN],
    exc_hi: &mut [u32; BLOCK_LEN],
) -> usize {
    unsafe {
        use core::arch::x86_64::*;

        let sh = _mm_cvtsi32_si128(b as i32);
        let zero = _mm256_setzero_si256();
        let ptr = arr.as_ptr();
        let mut written = 0usize;

        for g in 0..16 {
            let base = g * 8;
            let v = _mm256_loadu_si256(ptr.add(base).cast());
            let hi = _mm256_srl_epi32(v, sh);
            let eq0 = _mm256_cmpeq_epi32(hi, zero);
            let mut mask = (!_mm256_movemask_ps(_mm256_castsi256_ps(eq0))) & 0xFF;
            while mask != 0 {
                let tz = mask.trailing_zeros() as usize;
                let idx = base + tz;
                exc_indices[written] = idx as u8;
                exc_hi[written] = arr[idx] >> b;
                written += 1;
                mask &= mask - 1;
            }
        }
        written
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
fn collect_exceptions_sse2(
    arr: &[u32; BLOCK_LEN],
    b: usize,
    exc_indices: &mut [u8; BLOCK_LEN],
    exc_hi: &mut [u32; BLOCK_LEN],
) -> usize {
    use core::arch::x86_64::*;

    // SAFETY: SSE2 is baseline on x86_64; `arr`, `exc_indices`, `exc_hi` have 128 elements.
    unsafe {
        let sh = _mm_cvtsi32_si128(b as i32);
        let zero = _mm_setzero_si128();
        let ptr = arr.as_ptr();
        let mut written = 0usize;

        for g in 0..32 {
            let base = g * 4;
            let v = _mm_loadu_si128(ptr.add(base).cast());
            let hi = _mm_srl_epi32(v, sh);
            let eq0 = _mm_cmpeq_epi32(hi, zero);
            let mut mask = (!_mm_movemask_ps(_mm_castsi128_ps(eq0))) & 0xF;
            while mask != 0 {
                let tz = mask.trailing_zeros() as usize;
                let idx = base + tz;
                exc_indices[written] = idx as u8;
                exc_hi[written] = arr[idx] >> b;
                written += 1;
                mask &= mask - 1;
            }
        }
        written
    }
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
#[inline]
fn collect_exceptions_full(
    arr: &[u32; BLOCK_LEN],
    b: usize,
    exc_indices: &mut [u8; BLOCK_LEN],
    exc_hi: &mut [u32; BLOCK_LEN],
) -> usize {
    let mut written = 0usize;
    for (idx, &v) in arr.iter().enumerate() {
        let hi = v >> b;
        if hi != 0 {
            exc_indices[written] = idx as u8;
            exc_hi[written] = hi;
            written += 1;
        }
    }
    written
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn encode_full_blocks_avx2(zz_full: &[u32], out: &mut Vec<u8>) {
    unsafe {
        let mut exc_indices = [0u8; BLOCK_LEN];
        let mut exc_hi = [0u32; BLOCK_LEN];

        for chunk in zz_full.chunks_exact(BLOCK_LEN) {
            let arr: &[u32; BLOCK_LEN] = chunk.try_into().unwrap();
            let (b, exc_count, exc_fmt) = choose_bit_width_avx2(arr);
            let has_exc = exc_count > 0;
            let hdr = (b as u8)
                | if has_exc {
                    HDR_HAS_EXC | (exc_fmt << 6)
                } else {
                    0
                };
            let packed_len = 16 * b;
            let exc_extra = if has_exc {
                1 + exc_count * (2 + exc_fmt as usize)
            } else {
                0
            };
            out.reserve(1 + packed_len + exc_extra);
            let start = out.len();
            let base_ptr = out.as_mut_ptr().add(start);
            *base_ptr = hdr;
            if b > 0 {
                pack_bp128_avx2(arr, b, base_ptr.add(1));
            }
            out.set_len(start + 1 + packed_len);

            if has_exc {
                let written = collect_exceptions_avx2(arr, b, &mut exc_indices, &mut exc_hi);
                debug_assert_eq!(written, exc_count);
                write_exceptions_inline(&exc_indices[..written], &exc_hi[..written], exc_fmt, out);
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline(never)]
fn encode_full_blocks_sse2(zz_full: &[u32], out: &mut Vec<u8>) {
    let mut exc_indices = [0u8; BLOCK_LEN];
    let mut exc_hi = [0u32; BLOCK_LEN];

    for chunk in zz_full.chunks_exact(BLOCK_LEN) {
        let arr: &[u32; BLOCK_LEN] = chunk.try_into().unwrap();
        let (b, exc_count, exc_fmt) = choose_bit_width_sse2(arr);
        let has_exc = exc_count > 0;
        let hdr = (b as u8)
            | if has_exc {
                HDR_HAS_EXC | (exc_fmt << 6)
            } else {
                0
            };
        let packed_len = 16 * b;
        let exc_extra = if has_exc {
            1 + exc_count * (2 + exc_fmt as usize)
        } else {
            0
        };
        out.reserve(1 + packed_len + exc_extra);
        let start = out.len();
        // SAFETY: `reserve` guarantees `1 + packed_len` writable bytes; `pack_bp128_sse2` writes all `16 * b`.
        unsafe {
            let base_ptr = out.as_mut_ptr().add(start);
            *base_ptr = hdr;
            if b > 0 {
                pack_bp128_sse2(arr, b, base_ptr.add(1));
            }
            out.set_len(start + 1 + packed_len);
        }

        if has_exc {
            let written = collect_exceptions_sse2(arr, b, &mut exc_indices, &mut exc_hi);
            debug_assert_eq!(written, exc_count);
            write_exceptions_inline(&exc_indices[..written], &exc_hi[..written], exc_fmt, out);
        }
    }
}

#[inline(always)]
fn write_exceptions_inline(indices: &[u8], his: &[u32], fmt: u8, out: &mut Vec<u8>) {
    let n = indices.len();
    out.push((n - 1) as u8);
    // Avoid libc `memcpy@plt` for tiny typical exception counts (avg 2-3 bytes).
    if n <= 16 {
        for &idx in indices {
            out.push(idx);
        }
    } else {
        out.extend_from_slice(indices);
    }
    write_exc_hi(his, fmt, out);
}

/// Encode ZigZag residuals (`0..=131070`) using 128-element 4-lane SIMD-PFOR blocks.
pub(crate) fn encode_pfor_residuals(zz: &[u32], out: &mut Vec<u8>) {
    if zz.is_empty() {
        return;
    }
    // Pre-reserve typical LiDAR/depth footprint (~4 bits/sample + 1 B/block header) to avoid reallocs.
    out.reserve(zz.len() / 2 + zz.len() / BLOCK_LEN + 64);

    let full_len = zz.len() & !(BLOCK_LEN - 1);
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if full_len > 0 {
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 + OS YMM state support.
            unsafe { encode_full_blocks_avx2(&zz[..full_len], out) };
        } else {
            encode_full_blocks_sse2(&zz[..full_len], out);
        }
    }

    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    if full_len > 0 {
        let mut exc_indices = [0u8; BLOCK_LEN];
        let mut exc_hi = [0u32; BLOCK_LEN];
        for chunk in zz[..full_len].chunks_exact(BLOCK_LEN) {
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
                let written = collect_exceptions_full(arr, b, &mut exc_indices, &mut exc_hi);
                debug_assert_eq!(written, exc_count);
                write_exceptions_inline(&exc_indices[..written], &exc_hi[..written], exc_fmt, out);
            }
        }
    }

    let rem = &zz[full_len..];
    if !rem.is_empty() {
        let mut exc_indices = [0u8; BLOCK_LEN];
        let mut exc_hi = [0u32; BLOCK_LEN];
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
            write_exceptions_inline(&exc_indices[..written], &exc_hi[..written], exc_fmt, out);
        }
    }
}

#[inline(always)]
fn write_exc_hi(his: &[u32], fmt: u8, out: &mut Vec<u8>) {
    match fmt {
        0 => {
            out.reserve(his.len());
            for &h in his {
                out.push(h as u8);
            }
        }
        1 => {
            out.reserve(his.len() * 2);
            for &h in his {
                out.extend_from_slice(&(h as u16).to_le_bytes());
            }
        }
        _ => {
            out.reserve(his.len() * 3);
            for &h in his {
                let b = h.to_le_bytes();
                out.extend_from_slice(&b[0..3]);
            }
        }
    }
}

/// Parse and slice the exception header, index table, and high-bits payload.
#[inline(always)]
fn parse_exception_slices<'a>(
    input: &'a [u8],
    pos: &mut usize,
    exc_fmt: u8,
    block_len: usize,
) -> Result<(&'a [u8], &'a [u8]), DepthError> {
    let exc_count_m1 = *input
        .get(*pos)
        .ok_or(DepthError::Truncated("PFOR exception count"))?;
    *pos += 1;
    let exc_count = exc_count_m1 as usize + 1;
    if exc_count > block_len {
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
    let payload_len = exc_count * (1 + hi_bytes);
    if input.len() - *pos < payload_len {
        return Err(DepthError::Truncated("PFOR exception payload"));
    }
    let idx_end = *pos + exc_count;
    let hi_end = *pos + payload_len;
    let indices = &input[*pos..idx_end];
    let hi_slice = &input[idx_end..hi_end];
    debug_assert!(block_len <= BLOCK_LEN);
    let mut seen = [0u64; 2];
    for &idx_u8 in indices {
        let idx = idx_u8 as usize;
        if idx >= block_len {
            return Err(DepthError::CorruptStream(
                "PFOR exception index out of range",
            ));
        }
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if (seen[word] & bit) != 0 {
            return Err(DepthError::CorruptStream("duplicate PFOR exception index"));
        }
        seen[word] |= bit;
    }
    *pos = hi_end;
    Ok((indices, hi_slice))
}

#[inline(always)]
fn patch_u32_slot(slot: &mut u32, hi: u32, b: usize) -> Result<(), DepthError> {
    let patched = (*slot as u64) | ((hi as u64) << b);
    if patched > 131_070 {
        return Err(DepthError::CorruptStream(
            "PFOR patched residual out of 17-bit range",
        ));
    }
    *slot = patched as u32;
    Ok(())
}

/// Patch exceptions into a decoded `u32` block slice.
#[inline(never)]
fn apply_exceptions(
    input: &[u8],
    pos: &mut usize,
    b: usize,
    exc_fmt: u8,
    block_out: &mut [u32],
) -> Result<(), DepthError> {
    let (indices, hi_slice) = parse_exception_slices(input, pos, exc_fmt, block_out.len())?;

    match exc_fmt {
        0 => {
            for (&idx_u8, &hi_u8) in indices.iter().zip(hi_slice.iter()) {
                let slot = block_out
                    .get_mut(idx_u8 as usize)
                    .ok_or(DepthError::CorruptStream(
                        "PFOR exception index out of range",
                    ))?;
                patch_u32_slot(slot, hi_u8 as u32, b)?;
            }
        }
        1 => {
            for (&idx_u8, hi_chunk) in indices.iter().zip(hi_slice.chunks_exact(2)) {
                let slot = block_out
                    .get_mut(idx_u8 as usize)
                    .ok_or(DepthError::CorruptStream(
                        "PFOR exception index out of range",
                    ))?;
                let hi = u16::from_le_bytes([hi_chunk[0], hi_chunk[1]]) as u32;
                patch_u32_slot(slot, hi, b)?;
            }
        }
        _ => {
            for (&idx_u8, hi_chunk) in indices.iter().zip(hi_slice.chunks_exact(3)) {
                let slot = block_out
                    .get_mut(idx_u8 as usize)
                    .ok_or(DepthError::CorruptStream(
                        "PFOR exception index out of range",
                    ))?;
                let hi = u32::from_le_bytes([hi_chunk[0], hi_chunk[1], hi_chunk[2], 0]);
                patch_u32_slot(slot, hi, b)?;
            }
        }
    }
    Ok(())
}

#[allow(dead_code)]
#[inline(always)]
fn patch_i32_slot(slot: &mut i32, hi: u32, b: usize) -> Result<(), DepthError> {
    let low = zigzag_encode(*slot);
    let patched = (low as u64) | ((hi as u64) << b);
    if patched > 131_070 {
        return Err(DepthError::CorruptStream(
            "PFOR patched residual out of 17-bit range",
        ));
    }
    *slot = zigzag_decode(patched as u32);
    Ok(())
}

/// Patch exceptions directly into a decoded+unzigzagged `i32` block slice.
#[allow(dead_code)]
#[inline(never)]
fn apply_exceptions_i32(
    input: &[u8],
    pos: &mut usize,
    b: usize,
    exc_fmt: u8,
    block_out: &mut [i32],
) -> Result<(), DepthError> {
    apply_exceptions_i32_from(input, pos, b, exc_fmt, 0, block_out)
}

#[allow(dead_code)]
#[inline(never)]
fn apply_exceptions_i32_from(
    input: &[u8],
    pos: &mut usize,
    b: usize,
    exc_fmt: u8,
    start_k: usize,
    block_out: &mut [i32],
) -> Result<(), DepthError> {
    let (indices, hi_slice) = parse_exception_slices(input, pos, exc_fmt, block_out.len())?;

    match exc_fmt {
        0 => {
            for (&idx_u8, &hi_u8) in indices[start_k..].iter().zip(hi_slice[start_k..].iter()) {
                let slot = block_out
                    .get_mut(idx_u8 as usize)
                    .ok_or(DepthError::CorruptStream(
                        "PFOR exception index out of range",
                    ))?;
                patch_i32_slot(slot, hi_u8 as u32, b)?;
            }
        }
        1 => {
            for (&idx_u8, hi_chunk) in indices[start_k..]
                .iter()
                .zip(hi_slice[start_k * 2..].chunks_exact(2))
            {
                let slot = block_out
                    .get_mut(idx_u8 as usize)
                    .ok_or(DepthError::CorruptStream(
                        "PFOR exception index out of range",
                    ))?;
                let hi = u16::from_le_bytes([hi_chunk[0], hi_chunk[1]]) as u32;
                patch_i32_slot(slot, hi, b)?;
            }
        }
        _ => {
            for (&idx_u8, hi_chunk) in indices[start_k..]
                .iter()
                .zip(hi_slice[start_k * 3..].chunks_exact(3))
            {
                let slot = block_out
                    .get_mut(idx_u8 as usize)
                    .ok_or(DepthError::CorruptStream(
                        "PFOR exception index out of range",
                    ))?;
                let hi = u32::from_le_bytes([hi_chunk[0], hi_chunk[1], hi_chunk[2], 0]);
                patch_i32_slot(slot, hi, b)?;
            }
        }
    }
    Ok(())
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn patch_i16_slot(slot: &mut i16, hi: u32, b: usize) -> Result<bool, DepthError> {
    let low = zigzag_encode(*slot as i32);
    let patched = (low as u64) | ((hi as u64) << b);
    if patched > 131_070 {
        return Err(DepthError::CorruptStream(
            "PFOR patched residual out of 17-bit range",
        ));
    }
    if patched > 65_535 {
        return Ok(false);
    }
    *slot = zigzag_decode(patched as u32) as i16;
    Ok(true)
}

/// Patch exceptions directly into a decoded+unzigzagged 128-element `i16` block.
///
/// Returns `Ok(None)` if all exceptions fit in `i16`, or `Ok(Some(k))` if exception `k`
/// exceeds `i16` range (in which case exceptions `0..k` were already applied into `block_out`
/// and `k..` must be applied after widening to `i32`).
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline(never)]
fn apply_exceptions_i16(
    input: &[u8],
    pos: &mut usize,
    b: usize,
    exc_fmt: u8,
    block_out: &mut [i16; BLOCK_LEN],
) -> Result<Option<usize>, DepthError> {
    let (indices, hi_slice) = parse_exception_slices(input, pos, exc_fmt, BLOCK_LEN)?;

    // `parse_exception_slices` already verified every `idx < BLOCK_LEN` (128), so `idx & 0x7F`
    // is an identity that lets LLVM elide bounds checks on `[i16; 128]` with zero `unsafe`.
    match exc_fmt {
        0 => {
            for (k, (&idx_u8, &hi_u8)) in indices.iter().zip(hi_slice.iter()).enumerate() {
                let slot = &mut block_out[(idx_u8 & 0x7F) as usize];
                if !patch_i16_slot(slot, hi_u8 as u32, b)? {
                    return Ok(Some(k));
                }
            }
        }
        1 => {
            for (k, (&idx_u8, hi_chunk)) in indices.iter().zip(hi_slice.chunks_exact(2)).enumerate()
            {
                let slot = &mut block_out[(idx_u8 & 0x7F) as usize];
                let hi = u16::from_le_bytes([hi_chunk[0], hi_chunk[1]]) as u32;
                if !patch_i16_slot(slot, hi, b)? {
                    return Ok(Some(k));
                }
            }
        }
        _ => {
            for (k, (&idx_u8, hi_chunk)) in indices.iter().zip(hi_slice.chunks_exact(3)).enumerate()
            {
                let slot = &mut block_out[(idx_u8 & 0x7F) as usize];
                let hi = u32::from_le_bytes([hi_chunk[0], hi_chunk[1], hi_chunk[2], 0]);
                if !patch_i16_slot(slot, hi, b)? {
                    return Ok(Some(k));
                }
            }
        }
    }
    Ok(None)
}

#[cfg(all(
    test,
    feature = "simd",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn decode_full_blocks_u32_avx2(
    input: &[u8],
    pos: &mut usize,
    dst: &mut [u32],
    full_blocks: usize,
) -> Result<(), DepthError> {
    unsafe {
        let mut p = *pos;
        let in_len = input.len();
        let in_ptr = input.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        for blk in 0..full_blocks {
            if p >= in_len {
                *pos = p;
                return Err(DepthError::Truncated("PFOR block header"));
            }
            let hdr = *in_ptr.add(p);
            p += 1;
            let b = (hdr & 0x1F) as usize;
            if b > MAX_BITS {
                *pos = p;
                return Err(DepthError::CorruptStream("PFOR bit-width exceeds 17"));
            }
            let has_exc = (hdr & HDR_HAS_EXC) != 0;
            let exc_fmt = (hdr >> 6) & 0x03;
            if !has_exc && exc_fmt != 0 {
                *pos = p;
                return Err(DepthError::CorruptStream(
                    "nonzero PFOR exception format without exception flag",
                ));
            }
            let packed_len = 16 * b;
            if in_len - p < packed_len {
                *pos = p;
                return Err(DepthError::Truncated("PFOR packed block"));
            }
            let out_blk = dst_ptr.add(blk * BLOCK_LEN);
            unpack_bp128_avx2::<false>(in_ptr.add(p), b, out_blk);
            p += packed_len;

            if has_exc {
                let block_slice = core::slice::from_raw_parts_mut(out_blk, BLOCK_LEN);
                if let Err(e) = apply_exceptions(input, &mut p, b, exc_fmt, block_slice) {
                    *pos = p;
                    return Err(e);
                }
            }
        }
        *pos = p;
        Ok(())
    }
}

#[cfg(all(
    test,
    feature = "simd",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
#[inline(never)]
fn decode_full_blocks_u32_sse2(
    input: &[u8],
    pos: &mut usize,
    dst: &mut [u32],
    full_blocks: usize,
) -> Result<(), DepthError> {
    let mut p = *pos;
    let in_len = input.len();
    let in_ptr = input.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    for blk in 0..full_blocks {
        if p >= in_len {
            *pos = p;
            return Err(DepthError::Truncated("PFOR block header"));
        }
        // SAFETY: `p < in_len` checked above.
        let hdr = unsafe { *in_ptr.add(p) };
        p += 1;
        let b = (hdr & 0x1F) as usize;
        if b > MAX_BITS {
            *pos = p;
            return Err(DepthError::CorruptStream("PFOR bit-width exceeds 17"));
        }
        let has_exc = (hdr & HDR_HAS_EXC) != 0;
        let exc_fmt = (hdr >> 6) & 0x03;
        if !has_exc && exc_fmt != 0 {
            *pos = p;
            return Err(DepthError::CorruptStream(
                "nonzero PFOR exception format without exception flag",
            ));
        }
        let packed_len = 16 * b;
        if in_len - p < packed_len {
            *pos = p;
            return Err(DepthError::Truncated("PFOR packed block"));
        }
        // SAFETY: `in_len - p >= packed_len`, `b <= MAX_BITS`, and `blk < full_blocks` => `out_blk` has 128 u32s.
        unsafe {
            let out_blk = dst_ptr.add(blk * BLOCK_LEN);
            unpack_bp128_sse2::<false>(in_ptr.add(p), b, out_blk);
            p += packed_len;

            if has_exc {
                let block_slice = core::slice::from_raw_parts_mut(out_blk, BLOCK_LEN);
                if let Err(e) = apply_exceptions(input, &mut p, b, exc_fmt, block_slice) {
                    *pos = p;
                    return Err(e);
                }
            }
        }
    }
    *pos = p;
    Ok(())
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
#[allow(dead_code)]
#[inline(never)]
unsafe fn decode_full_blocks_i32_avx2_ptr(
    input: &[u8],
    pos: &mut usize,
    dst_ptr: *mut i32,
    full_blocks: usize,
) -> Result<(), DepthError> {
    unsafe {
        let mut p = *pos;
        let in_len = input.len();
        let in_ptr = input.as_ptr();

        for blk in 0..full_blocks {
            if p >= in_len {
                *pos = p;
                return Err(DepthError::Truncated("PFOR block header"));
            }
            let hdr = *in_ptr.add(p);
            p += 1;
            let b = (hdr & 0x1F) as usize;
            if b > MAX_BITS {
                *pos = p;
                return Err(DepthError::CorruptStream("PFOR bit-width exceeds 17"));
            }
            let has_exc = (hdr & HDR_HAS_EXC) != 0;
            let exc_fmt = (hdr >> 6) & 0x03;
            if !has_exc && exc_fmt != 0 {
                *pos = p;
                return Err(DepthError::CorruptStream(
                    "nonzero PFOR exception format without exception flag",
                ));
            }
            let packed_len = 16 * b;
            if in_len - p < packed_len {
                *pos = p;
                return Err(DepthError::Truncated("PFOR packed block"));
            }
            let out_blk = dst_ptr.add(blk * BLOCK_LEN);
            unpack_bp128_avx2::<true>(in_ptr.add(p), b, out_blk.cast());
            p += packed_len;

            if has_exc {
                let block_slice = core::slice::from_raw_parts_mut(out_blk, BLOCK_LEN);
                if let Err(e) = apply_exceptions_i32(input, &mut p, b, exc_fmt, block_slice) {
                    *pos = p;
                    return Err(e);
                }
            }
        }
        *pos = p;
        Ok(())
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
#[cold]
#[inline(never)]
unsafe fn widen_i16_to_i32_avx2(src: *const i16, dst: *mut i32, count: usize) {
    unsafe {
        use core::arch::x86_64::*;
        let mut i = 0usize;
        while i + 8 <= count {
            let v16 = _mm_loadu_si128(src.add(i).cast());
            _mm256_storeu_si256(dst.add(i).cast(), _mm256_cvtepi16_epi32(v16));
            i += 8;
        }
        while i < count {
            dst.add(i).write(*src.add(i) as i32);
            i += 1;
        }
    }
}

/// Decode `full_blocks` 128-element BP128 blocks directly into `dst_i16_ptr` via AVX2.
/// Returns `Ok(true)` if all blocks fit in `i16` (`dst_i16_ptr[0..full_blocks*128]` initialized),
/// or `Ok(false)` if any block had `b == 17` or an exception outside `i16` (in which case
/// all `full_blocks*128` elements are widened/decoded into `dst_i32_ptr`).
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn decode_full_blocks_i16_or_i32_avx2(
    input: &[u8],
    pos: &mut usize,
    dst_i16_ptr: *mut i16,
    dst_i32_ptr: *mut i32,
    full_blocks: usize,
) -> Result<bool, DepthError> {
    unsafe {
        let mut p = *pos;
        let in_len = input.len();
        let in_ptr = input.as_ptr();

        for blk in 0..full_blocks {
            if p >= in_len {
                *pos = p;
                return Err(DepthError::Truncated("PFOR block header"));
            }
            let hdr = *in_ptr.add(p);
            p += 1;
            let b = (hdr & 0x1F) as usize;
            if b > MAX_BITS {
                *pos = p;
                return Err(DepthError::CorruptStream("PFOR bit-width exceeds 17"));
            }
            let has_exc = (hdr & HDR_HAS_EXC) != 0;
            let exc_fmt = (hdr >> 6) & 0x03;
            if !has_exc && exc_fmt != 0 {
                *pos = p;
                return Err(DepthError::CorruptStream(
                    "nonzero PFOR exception format without exception flag",
                ));
            }
            let packed_len = 16 * b;
            if in_len - p < packed_len {
                *pos = p;
                return Err(DepthError::Truncated("PFOR packed block"));
            }

            if b == MAX_BITS {
                // Widen previously decoded i16 blocks to i32, then finish in i32.
                widen_i16_to_i32_avx2(dst_i16_ptr, dst_i32_ptr, blk * BLOCK_LEN);
                let out_blk32 = dst_i32_ptr.add(blk * BLOCK_LEN);
                unpack_bp128_avx2::<true>(in_ptr.add(p), b, out_blk32.cast());
                p += packed_len;
                if has_exc {
                    let block_slice = core::slice::from_raw_parts_mut(out_blk32, BLOCK_LEN);
                    if let Err(e) = apply_exceptions_i32(input, &mut p, b, exc_fmt, block_slice) {
                        *pos = p;
                        return Err(e);
                    }
                }
                let rem_blocks = full_blocks - (blk + 1);
                if rem_blocks > 0 {
                    if let Err(e) = decode_full_blocks_i32_avx2_ptr(
                        input,
                        &mut p,
                        dst_i32_ptr.add((blk + 1) * BLOCK_LEN),
                        rem_blocks,
                    ) {
                        *pos = p;
                        return Err(e);
                    }
                }
                *pos = p;
                return Ok(false);
            }

            let out_blk16 = dst_i16_ptr.add(blk * BLOCK_LEN);
            let blk_src = in_ptr.add(p);
            match b {
                0 => {
                    use core::arch::x86_64::*;
                    let zero = _mm256_setzero_si256();
                    for j in 0..8usize {
                        _mm256_storeu_si256(out_blk16.add(j * 16).cast(), zero);
                    }
                }
                1 => unpack_small_i16::<1>(blk_src, out_blk16),
                2 => unpack_small_i16::<2>(blk_src, out_blk16),
                3 => unpack_bp128_i16_avx2_body!(3, blk_src, out_blk16),
                4 => unpack_small_i16::<4>(blk_src, out_blk16),
                5 => unpack_bp128_i16_avx2_body!(5, blk_src, out_blk16),
                _ => unpack_bp128_i16_avx2(blk_src, b, out_blk16),
            }
            p += packed_len;

            if has_exc {
                let exc_start_p = p;
                let block_arr16 = &mut *(out_blk16 as *mut [i16; BLOCK_LEN]);
                match apply_exceptions_i16(input, &mut p, b, exc_fmt, block_arr16) {
                    Ok(None) => {}
                    Ok(Some(first_wide_k)) => {
                        // Widen all blocks 0..=blk (including exceptions 0..first_wide_k) to i32.
                        widen_i16_to_i32_avx2(dst_i16_ptr, dst_i32_ptr, (blk + 1) * BLOCK_LEN);
                        let mut p_exc = exc_start_p;
                        let block_slice32 = core::slice::from_raw_parts_mut(
                            dst_i32_ptr.add(blk * BLOCK_LEN),
                            BLOCK_LEN,
                        );
                        if let Err(e) = apply_exceptions_i32_from(
                            input,
                            &mut p_exc,
                            b,
                            exc_fmt,
                            first_wide_k,
                            block_slice32,
                        ) {
                            *pos = p_exc;
                            return Err(e);
                        }
                        p = p_exc;
                        let rem_blocks = full_blocks - (blk + 1);
                        if rem_blocks > 0 {
                            if let Err(e) = decode_full_blocks_i32_avx2_ptr(
                                input,
                                &mut p,
                                dst_i32_ptr.add((blk + 1) * BLOCK_LEN),
                                rem_blocks,
                            ) {
                                *pos = p;
                                return Err(e);
                            }
                        }
                        *pos = p;
                        return Ok(false);
                    }
                    Err(e) => {
                        *pos = p;
                        return Err(e);
                    }
                }
            }
        }
        *pos = p;
        Ok(true)
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[allow(dead_code)]
#[inline(never)]
unsafe fn decode_full_blocks_i32_sse2_ptr(
    input: &[u8],
    pos: &mut usize,
    dst_ptr: *mut i32,
    full_blocks: usize,
) -> Result<(), DepthError> {
    unsafe {
        let mut p = *pos;
        let in_len = input.len();
        let in_ptr = input.as_ptr();

        for blk in 0..full_blocks {
            if p >= in_len {
                *pos = p;
                return Err(DepthError::Truncated("PFOR block header"));
            }
            let hdr = *in_ptr.add(p);
            p += 1;
            let b = (hdr & 0x1F) as usize;
            if b > MAX_BITS {
                *pos = p;
                return Err(DepthError::CorruptStream("PFOR bit-width exceeds 17"));
            }
            let has_exc = (hdr & HDR_HAS_EXC) != 0;
            let exc_fmt = (hdr >> 6) & 0x03;
            if !has_exc && exc_fmt != 0 {
                *pos = p;
                return Err(DepthError::CorruptStream(
                    "nonzero PFOR exception format without exception flag",
                ));
            }
            let packed_len = 16 * b;
            if in_len - p < packed_len {
                *pos = p;
                return Err(DepthError::Truncated("PFOR packed block"));
            }
            let out_blk = dst_ptr.add(blk * BLOCK_LEN);
            unpack_bp128_sse2::<true>(in_ptr.add(p), b, out_blk.cast());
            p += packed_len;

            if has_exc {
                let block_slice = core::slice::from_raw_parts_mut(out_blk, BLOCK_LEN);
                if let Err(e) = apply_exceptions_i32(input, &mut p, b, exc_fmt, block_slice) {
                    *pos = p;
                    return Err(e);
                }
            }
        }
        *pos = p;
        Ok(())
    }
}

/// Decoded chunk representation returned by `PforResidualDecoder::decode_chunk_i16_or_i32`.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PforChunk {
    /// `n` signed `i16` residuals initialized in `dst_i16[0..n]`.
    I16(usize),
    /// `n` signed `i32` residuals initialized in `dst_i32[0..n]`.
    I32(usize),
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

    /// Decode up to `dst.len()` ZigZag `u32` residuals (must be a multiple of 128 when `remaining > dst.len()`).
    #[cfg(test)]
    #[inline(never)]
    pub(crate) fn decode_chunk(&mut self, dst: &mut [u32]) -> Result<usize, DepthError> {
        let take = dst.len().min(self.remaining);
        if take == 0 {
            return Ok(0);
        }
        debug_assert!(take == self.remaining || (take & (BLOCK_LEN - 1)) == 0);
        self.remaining -= take;

        let full_blocks = take / BLOCK_LEN;
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        if full_blocks > 0 {
            if has_avx2() {
                // SAFETY: `has_avx2()` verified AVX2 + OS YMM state support; `dst.len() >= full_blocks * 128`.
                unsafe {
                    decode_full_blocks_u32_avx2(self.input, &mut self.pos, dst, full_blocks)?;
                }
            } else {
                decode_full_blocks_u32_sse2(self.input, &mut self.pos, dst, full_blocks)?;
            }
        }

        #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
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
            if self.input.len() - self.pos < packed_len {
                return Err(DepthError::Truncated("PFOR packed block"));
            }
            let slice_mut: &mut [u32; BLOCK_LEN] = (&mut dst
                [blk * BLOCK_LEN..(blk + 1) * BLOCK_LEN])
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
            if self.input.len() - self.pos < packed_len {
                return Err(DepthError::Truncated("PFOR packed tail block"));
            }
            let slice_mut = &mut dst[full_blocks * BLOCK_LEN..take];
            unpack_tail(
                &self.input[self.pos..self.pos + packed_len],
                rem,
                b,
                slice_mut,
            )?;
            self.pos += packed_len;

            if has_exc {
                apply_exceptions(self.input, &mut self.pos, b, exc_fmt, slice_mut)?;
            }
        }
        Ok(take)
    }

    /// Decode up to `dst.len()` signed `i32` residuals directly (BP128 unpack + SIMD unzigzag + exception patch).
    #[inline(never)]
    pub(crate) fn decode_chunk_i32(&mut self, dst: &mut [i32]) -> Result<usize, DepthError> {
        let take = dst.len().min(self.remaining);
        if take == 0 {
            return Ok(0);
        }
        debug_assert!(take == self.remaining || (take & (BLOCK_LEN - 1)) == 0);
        self.remaining -= take;

        let full_blocks = take / BLOCK_LEN;
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        if full_blocks > 0 {
            if has_avx2() {
                // SAFETY: `has_avx2()` verified AVX2 + OS YMM state support; `dst.len() >= full_blocks * 128`.
                unsafe {
                    decode_full_blocks_i32_avx2_ptr(
                        self.input,
                        &mut self.pos,
                        dst.as_mut_ptr(),
                        full_blocks,
                    )?;
                }
            } else {
                // SAFETY: `dst.len() >= full_blocks * 128`.
                unsafe {
                    decode_full_blocks_i32_sse2_ptr(
                        self.input,
                        &mut self.pos,
                        dst.as_mut_ptr(),
                        full_blocks,
                    )?;
                }
            }
        }

        #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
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
            if self.input.len() - self.pos < packed_len {
                return Err(DepthError::Truncated("PFOR packed block"));
            }
            let slice_mut: &mut [i32; BLOCK_LEN] = (&mut dst
                [blk * BLOCK_LEN..(blk + 1) * BLOCK_LEN])
                .try_into()
                .unwrap();
            unpack_bp128_i32(&self.input[self.pos..self.pos + packed_len], b, slice_mut);
            self.pos += packed_len;

            if has_exc {
                apply_exceptions_i32(self.input, &mut self.pos, b, exc_fmt, slice_mut)?;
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
            if self.input.len() - self.pos < packed_len {
                return Err(DepthError::Truncated("PFOR packed tail block"));
            }
            let mut tail_u32 = [0u32; BLOCK_LEN];
            unpack_tail(
                &self.input[self.pos..self.pos + packed_len],
                rem,
                b,
                &mut tail_u32[..rem],
            )?;
            self.pos += packed_len;

            if has_exc {
                apply_exceptions(self.input, &mut self.pos, b, exc_fmt, &mut tail_u32[..rem])?;
            }
            let out_tail = &mut dst[full_blocks * BLOCK_LEN..take];
            for (d, &u) in out_tail.iter_mut().zip(tail_u32[..rem].iter()) {
                *d = zigzag_decode(u);
            }
        }
        Ok(take)
    }

    /// Decode up to `dst_i16.len()` signed residuals directly into uninitialized `i16` storage on
    /// AVX2 (falling back seamlessly to `dst_i32` on SSE2, `b == 17`, or exceptions outside `i16`).
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    #[inline(never)]
    pub(crate) fn decode_chunk_i16_or_i32(
        &mut self,
        dst_i16: &mut [core::mem::MaybeUninit<i16>],
        dst_i32: &mut [core::mem::MaybeUninit<i32>],
    ) -> Result<PforChunk, DepthError> {
        debug_assert_eq!(dst_i16.len(), dst_i32.len());
        let take = dst_i16.len().min(self.remaining);
        if take == 0 {
            return Ok(PforChunk::I16(0));
        }
        debug_assert!(take == self.remaining || (take & (BLOCK_LEN - 1)) == 0);
        self.remaining -= take;

        let full_blocks = take / BLOCK_LEN;
        let full_elems = full_blocks * BLOCK_LEN;
        let i16_ptr = dst_i16.as_mut_ptr().cast::<i16>();
        let i32_ptr = dst_i32.as_mut_ptr().cast::<i32>();

        let mut in_i16 = if full_blocks > 0 {
            if has_avx2() {
                // SAFETY: `has_avx2()` verified AVX2; both buffers have at least `full_elems` slots.
                unsafe {
                    decode_full_blocks_i16_or_i32_avx2(
                        self.input,
                        &mut self.pos,
                        i16_ptr,
                        i32_ptr,
                        full_blocks,
                    )?
                }
            } else {
                // SAFETY: `dst_i32` has at least `full_elems` slots.
                unsafe {
                    decode_full_blocks_i32_sse2_ptr(
                        self.input,
                        &mut self.pos,
                        i32_ptr,
                        full_blocks,
                    )?;
                }
                false
            }
        } else {
            has_avx2()
        };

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
            if self.input.len() - self.pos < packed_len {
                return Err(DepthError::Truncated("PFOR packed tail block"));
            }
            let mut tail_u32 = [0u32; BLOCK_LEN];
            unpack_tail(
                &self.input[self.pos..self.pos + packed_len],
                rem,
                b,
                &mut tail_u32[..rem],
            )?;
            self.pos += packed_len;

            if has_exc {
                apply_exceptions(self.input, &mut self.pos, b, exc_fmt, &mut tail_u32[..rem])?;
            }

            if in_i16 {
                let mut all_fit = true;
                for &u in &tail_u32[..rem] {
                    if u > 65_535 {
                        all_fit = false;
                        break;
                    }
                }
                if all_fit {
                    for (slot, &u) in dst_i16[full_elems..take].iter_mut().zip(&tail_u32[..rem]) {
                        slot.write(zigzag_decode(u) as i16);
                    }
                } else {
                    // Widen full_elems from dst_i16 to dst_i32.
                    for (i, slot) in dst_i32.iter_mut().enumerate().take(full_elems) {
                        // SAFETY: `0..full_elems` initialized in `dst_i16` when `in_i16 == true`.
                        let v = unsafe { *i16_ptr.add(i) };
                        slot.write(v as i32);
                    }
                    for (slot, &u) in dst_i32[full_elems..take].iter_mut().zip(&tail_u32[..rem]) {
                        slot.write(zigzag_decode(u));
                    }
                    in_i16 = false;
                }
            } else {
                for (slot, &u) in dst_i32[full_elems..take].iter_mut().zip(&tail_u32[..rem]) {
                    slot.write(zigzag_decode(u));
                }
            }
        }

        if in_i16 {
            Ok(PforChunk::I16(take))
        } else {
            Ok(PforChunk::I32(take))
        }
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
            let mut out_i32 = [0i32; BLOCK_LEN];
            unpack_bp128_scalar(&active_bytes, b, &mut out_scalar);
            unpack_bp128(&active_bytes, b, &mut out_active);
            unpack_bp128_i32(&active_bytes, b, &mut out_i32);
            assert_eq!(out_scalar, out_active, "unpack mismatch for b={b}");

            let mask = if b == 0 { 0 } else { (1u32 << b) - 1 };
            for i in 0..BLOCK_LEN {
                assert_eq!(out_active[i], vals[i] & mask);
                assert_eq!(out_i32[i], zigzag_decode(out_scalar[i]));
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    #[test]
    fn bp128_sse2_and_avx2_explicit_bit_identical() {
        let mut vals = [0u32; BLOCK_LEN];
        for (i, v) in vals.iter_mut().enumerate() {
            *v = ((i as u32).wrapping_mul(1664525).wrapping_add(1013904223) >> 11) & 0x1FFFF;
        }
        for b in 0..=MAX_BITS {
            let mut scalar_bytes = Vec::new();
            pack_bp128_scalar(&vals, b, &mut scalar_bytes);

            let mut sse2_bytes = alloc::vec![0u8; 16 * b];
            let mut out_sse2 = [0u32; BLOCK_LEN];
            let mut out_sse2_i32 = [0i32; BLOCK_LEN];
            unsafe {
                if b > 0 {
                    pack_bp128_sse2(&vals, b, sse2_bytes.as_mut_ptr());
                }
                unpack_bp128_sse2::<false>(sse2_bytes.as_ptr(), b, out_sse2.as_mut_ptr());
                unpack_bp128_sse2::<true>(sse2_bytes.as_ptr(), b, out_sse2_i32.as_mut_ptr().cast());
            }
            assert_eq!(scalar_bytes, sse2_bytes, "SSE2 pack mismatch for b={b}");

            let mut out_scalar = [0u32; BLOCK_LEN];
            unpack_bp128_scalar(&scalar_bytes, b, &mut out_scalar);
            assert_eq!(out_scalar, out_sse2, "SSE2 unpack mismatch for b={b}");
            for i in 0..BLOCK_LEN {
                assert_eq!(out_sse2_i32[i], zigzag_decode(out_scalar[i]));
            }

            if has_avx2() {
                let mut avx2_bytes = alloc::vec![0u8; 16 * b];
                let mut out_avx2 = [0u32; BLOCK_LEN];
                let mut out_avx2_i32 = [0i32; BLOCK_LEN];
                unsafe {
                    if b > 0 {
                        pack_bp128_avx2(&vals, b, avx2_bytes.as_mut_ptr());
                    }
                    unpack_bp128_avx2::<false>(avx2_bytes.as_ptr(), b, out_avx2.as_mut_ptr());
                    unpack_bp128_avx2::<true>(
                        avx2_bytes.as_ptr(),
                        b,
                        out_avx2_i32.as_mut_ptr().cast(),
                    );
                }
                assert_eq!(scalar_bytes, avx2_bytes, "AVX2 pack mismatch for b={b}");
                assert_eq!(out_scalar, out_avx2, "AVX2 unpack mismatch for b={b}");
                for i in 0..BLOCK_LEN {
                    assert_eq!(out_avx2_i32[i], zigzag_decode(out_scalar[i]));
                }

                if b <= 16 {
                    let mut out_avx2_i16 = [0i16; BLOCK_LEN];
                    unsafe {
                        unpack_bp128_i16_avx2(avx2_bytes.as_ptr(), b, out_avx2_i16.as_mut_ptr());
                    }
                    for i in 0..BLOCK_LEN {
                        assert_eq!(
                            out_avx2_i16[i] as i32,
                            zigzag_decode(out_scalar[i]),
                            "AVX2 i16 unpack mismatch at b={b} idx={i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn choose_bit_width_matches_reference_across_regimes() {
        fn reference(block: &[u32], is_full_block: bool) -> (usize, usize, u8) {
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

        let mut cases: Vec<[u32; BLOCK_LEN]> = Vec::new();
        cases.push([0u32; BLOCK_LEN]);
        // Single-width and boundary-tie blocks across all max_bits 1..=17
        for mb in 1..=MAX_BITS {
            let max_v = (1u32 << mb) - 1;
            for exc_cnt in [1usize, 5, 7, 8, 9, 16, 64, 128] {
                let mut blk = [0u32; BLOCK_LEN];
                for slot in blk.iter_mut().take(exc_cnt) {
                    *slot = max_v;
                }
                cases.push(blk);
            }
        }
        // Mixed LiDAR-like + large outliers + values >= 2^23 and u32::MAX
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..32 {
            let mut blk = [0u32; BLOCK_LEN];
            for slot in &mut blk {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let r = (s >> 32) as u32;
                *slot = match r % 20 {
                    0 => 0,
                    1 => r & 0x1FFFF,
                    2 => r & 0xFF,
                    _ => r & 0x0F,
                };
            }
            cases.push(blk);
        }
        let mut huge = [3u32; BLOCK_LEN];
        huge[17] = 1 << 24;
        huge[99] = u32::MAX;
        cases.push(huge);

        for blk in &cases {
            let expected = reference(blk, true);
            assert_eq!(choose_bit_width_scalar(blk, true), expected);
            assert_eq!(choose_bit_width(blk, true), expected);
            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            {
                assert_eq!(choose_bit_width_sse2(blk), expected);
                if has_avx2() {
                    assert_eq!(unsafe { choose_bit_width_avx2(blk) }, expected);
                }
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

        // Verify decode_chunk_i32 matches decode_chunk + zigzag_decode across multi-chunk streaming.
        let mut dec_i32 = PforResidualDecoder::new(&enc, data.len()).unwrap();
        let mut out_i32 = Vec::with_capacity(data.len());
        let mut chunk = [0i32; BLOCK_LEN];
        loop {
            let n = dec_i32.decode_chunk_i32(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            out_i32.extend_from_slice(&chunk[..n]);
        }
        dec_i32.finish().unwrap();
        let expected_i32: Vec<i32> = data.iter().map(|&u| zigzag_decode(u)).collect();
        assert_eq!(out_i32, expected_i32);
    }

    #[test]
    fn rejects_duplicate_exception_index() {
        // Full 128-element block (low half idx=5 and high half idx=70)
        for dup_idx in [5u8, 70u8] {
            let mut stream = Vec::new();
            // hdr: b=4, has_exc=1, exc_fmt=0 (1-byte high bits)
            stream.push(4 | HDR_HAS_EXC);
            stream.extend_from_slice(&[0u8; 16 * 4]);
            stream.push(1); // exc_count - 1 => 2 exceptions
            stream.extend_from_slice(&[dup_idx, dup_idx]);
            stream.extend_from_slice(&[1, 2]);

            let mut out_u32 = Vec::new();
            let err_u32 = decode_pfor_residuals(&stream, BLOCK_LEN, &mut out_u32);
            assert!(
                matches!(err_u32, Err(DepthError::CorruptStream(_))),
                "u32 decode must reject duplicate exception index {dup_idx}"
            );

            let mut dec_i32 = PforResidualDecoder::new(&stream, BLOCK_LEN).unwrap();
            let mut buf_i32 = [0i32; BLOCK_LEN];
            let err_i32 = dec_i32.decode_chunk_i32(&mut buf_i32);
            assert!(
                matches!(err_i32, Err(DepthError::CorruptStream(_))),
                "i32 decode must reject duplicate exception index {dup_idx}"
            );
        }

        // Tail block (count=16, duplicate idx=3)
        let mut tail_stream = Vec::new();
        tail_stream.push(4 | HDR_HAS_EXC);
        tail_stream.extend_from_slice(&[0u8; 8]); // 16 * 4 bits = 8 bytes
        tail_stream.push(1); // 2 exceptions
        tail_stream.extend_from_slice(&[3, 3]);
        tail_stream.extend_from_slice(&[1, 2]);

        let mut out_u32 = Vec::new();
        assert!(matches!(
            decode_pfor_residuals(&tail_stream, 16, &mut out_u32),
            Err(DepthError::CorruptStream(_))
        ));
        let mut dec_i32 = PforResidualDecoder::new(&tail_stream, 16).unwrap();
        let mut buf_i32 = [0i32; 16];
        assert!(matches!(
            dec_i32.decode_chunk_i32(&mut buf_i32),
            Err(DepthError::CorruptStream(_))
        ));
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    #[test]
    fn decode_chunk_i16_or_i32_covers_fast_widen_and_errors() {
        // 1. Pure i16 fast path across b = 0..=16 (including i16-fitting exceptions + tail)
        let mut data_i16 = Vec::new();
        for b in 0..=16usize {
            let max_v = if b == 0 { 0 } else { (1u32 << b) - 1 };
            for i in 0..BLOCK_LEN {
                let v = if b == 4 && (i == 5 || i == 90) {
                    12_345 // fits in i16 via exception
                } else {
                    ((i as u32).wrapping_mul(1664525).wrapping_add(1013904223) >> 15) & max_v
                };
                data_i16.push(v);
            }
        }
        // Add 37-element tail fitting in i16
        for i in 0..37u32 {
            data_i16.push(i * 17);
        }
        let mut enc = Vec::new();
        encode_pfor_residuals(&data_i16, &mut enc);

        let mut dec = PforResidualDecoder::new(&enc, data_i16.len()).unwrap();
        let mut got = Vec::with_capacity(data_i16.len());
        let mut b16 = [core::mem::MaybeUninit::<i16>::uninit(); 1024];
        let mut b32 = [core::mem::MaybeUninit::<i32>::uninit(); 1024];
        loop {
            match dec.decode_chunk_i16_or_i32(&mut b16, &mut b32).unwrap() {
                PforChunk::I16(0) | PforChunk::I32(0) => break,
                PforChunk::I16(n) => {
                    for slot in &b16[..n] {
                        got.push(unsafe { slot.assume_init() } as i32);
                    }
                }
                PforChunk::I32(n) => {
                    assert!(
                        !has_avx2(),
                        "AVX2 should stay in I16 for i16-fitting stream"
                    );
                    for slot in &b32[..n] {
                        got.push(unsafe { slot.assume_init() });
                    }
                }
            }
        }
        dec.finish().unwrap();
        let expected: Vec<i32> = data_i16.iter().map(|&u| zigzag_decode(u)).collect();
        assert_eq!(got, expected);

        // 2. Mixed stream forcing mid-block exception widening (after an i16-fitting exception)
        //    AND a b=17 block AND a wide tail (> 65535).
        let mut mixed = Vec::new();
        // Block 0: small b=3 values (i16)
        mixed.extend((0..BLOCK_LEN).map(|i| (i as u32) & 7));
        // Block 1: b=4 with exception 0 fitting in i16 (500) and exception 1 overflowing i16 (131_070)
        for i in 0..BLOCK_LEN {
            mixed.push(match i {
                3 => 500,
                19 => 131_070,
                77 => 90_000,
                _ => (i as u32) & 15,
            });
        }
        // Block 2: b=17 dense (no exceptions)
        for i in 0..BLOCK_LEN {
            mixed.push(70_000 + (i as u32) * 400);
        }
        // Tail: 19 elements with one wide value (131_070)
        for i in 0..19u32 {
            mixed.push(if i == 11 { 131_070 } else { i });
        }

        let mut enc_m = Vec::new();
        encode_pfor_residuals(&mixed, &mut enc_m);
        let mut dec_m = PforResidualDecoder::new(&enc_m, mixed.len()).unwrap();
        let mut got_m = Vec::with_capacity(mixed.len());
        loop {
            match dec_m.decode_chunk_i16_or_i32(&mut b16, &mut b32).unwrap() {
                PforChunk::I16(0) | PforChunk::I32(0) => break,
                PforChunk::I16(n) => {
                    for slot in &b16[..n] {
                        got_m.push(unsafe { slot.assume_init() } as i32);
                    }
                }
                PforChunk::I32(n) => {
                    for slot in &b32[..n] {
                        got_m.push(unsafe { slot.assume_init() });
                    }
                }
            }
        }
        dec_m.finish().unwrap();
        let expected_m: Vec<i32> = mixed.iter().map(|&u| zigzag_decode(u)).collect();
        assert_eq!(got_m, expected_m);

        // 3. Rejects out-of-range patched residual (> 131_070) and duplicate exception indices
        let mut bad_dup = Vec::new();
        bad_dup.push(4 | HDR_HAS_EXC);
        bad_dup.extend_from_slice(&[0u8; 16 * 4]);
        bad_dup.push(1);
        bad_dup.extend_from_slice(&[12, 12]);
        bad_dup.extend_from_slice(&[1, 2]);
        let mut dec_bad = PforResidualDecoder::new(&bad_dup, BLOCK_LEN).unwrap();
        assert!(matches!(
            dec_bad.decode_chunk_i16_or_i32(&mut b16[..BLOCK_LEN], &mut b32[..BLOCK_LEN]),
            Err(DepthError::CorruptStream(_))
        ));
    }
}
