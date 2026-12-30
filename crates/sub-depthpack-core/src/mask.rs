//! Stage 1: Zero-Bitmask extraction, RLE/rANS compression, and fast decoding.
//!
//! Each pixel gets 1 bit (`1` = valid, `0` = invalid/`zero_value`), packed LSB-first
//! into `ceil(pixel_count / 8)` bytes.

use alloc::vec;
use alloc::vec::Vec;

use crate::rans::{decode_rans_bytes, encode_rans_bytes};
use crate::types::DepthError;

const MASK_ALL_ZERO: u8 = 0;
const MASK_RAW: u8 = 1;
const MASK_BIT_RLE: u8 = 2;
const MASK_RANS_BYTES: u8 = 3;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_caps {
    use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
    use core::sync::atomic::{AtomicU8, Ordering};

    const INIT_BIT: u8 = 1 << 0;
    const POPCNT_BIT: u8 = 1 << 1;
    const AVX2_BIT: u8 = 1 << 2;

    static CAPS: AtomicU8 = AtomicU8::new(0);

    #[target_feature(enable = "xsave")]
    unsafe fn read_xcr0() -> u64 {
        _xgetbv(0)
    }

    #[cold]
    fn detect() -> u8 {
        let mut caps = INIT_BIT;
        let max_leaf = __cpuid(0).eax;
        if max_leaf >= 1 {
            let leaf1 = __cpuid(1);
            // ECX bit 23 = POPCNT
            if (leaf1.ecx & (1 << 23)) != 0 {
                caps |= POPCNT_BIT;
            }
            // OSXSAVE (ECX bit 27) + AVX (ECX bit 28) required before XGETBV & AVX2.
            let has_osxsave = (leaf1.ecx & (1 << 27)) != 0;
            let has_avx = (leaf1.ecx & (1 << 28)) != 0;
            if has_osxsave && has_avx && max_leaf >= 7 {
                // SAFETY: OSXSAVE is set, so XGETBV is valid and will not #UD.
                let xcr0 = unsafe { read_xcr0() };
                // XCR0[2:1] == 0b11 verifies OS saves both XMM and YMM state.
                if (xcr0 & 0x6) == 0x6 {
                    let leaf7 = __cpuid_count(7, 0);
                    // EBX bit 5 = AVX2
                    if (leaf7.ebx & (1 << 5)) != 0 {
                        caps |= AVX2_BIT;
                    }
                }
            }
        }
        CAPS.store(caps, Ordering::Relaxed);
        caps
    }

    #[inline(always)]
    fn get() -> u8 {
        let c = CAPS.load(Ordering::Relaxed);
        if c != 0 {
            c
        } else {
            detect()
        }
    }

    #[inline(always)]
    pub(super) fn has_popcnt() -> bool {
        (get() & POPCNT_BIT) != 0
    }

    #[inline(always)]
    pub(super) fn has_avx2() -> bool {
        (get() & AVX2_BIT) != 0
    }
}

/// Raw-pointer scalar tail helper for SIMD paths writing directly into uninitialized `Vec` capacity.
///
/// # Safety
/// - `start_px` must be a multiple of 8 with `start_px <= pixels.len()`.
/// - `out_ptr` must be valid for writes of `pixels.len().div_ceil(8)` bytes.
///
/// On return, every byte in `(start_px >> 3)..pixels.len().div_ceil(8)` has been initialized.
#[cfg(any(
    all(feature = "simd", target_arch = "x86_64"),
    all(feature = "simd", target_arch = "aarch64"),
    all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"),
))]
#[inline]
unsafe fn extract_zero_mask_tail_ptr(
    pixels: &[u16],
    zero_value: u16,
    out_ptr: *mut u8,
    start_px: usize,
) -> u32 {
    let n = pixels.len();
    let mut valid_count = 0u32;
    let mut i = start_px;
    let mut out_i = start_px >> 3;

    while i + 8 <= n {
        let b = u8::from(pixels[i] != zero_value)
            | (u8::from(pixels[i + 1] != zero_value) << 1)
            | (u8::from(pixels[i + 2] != zero_value) << 2)
            | (u8::from(pixels[i + 3] != zero_value) << 3)
            | (u8::from(pixels[i + 4] != zero_value) << 4)
            | (u8::from(pixels[i + 5] != zero_value) << 5)
            | (u8::from(pixels[i + 6] != zero_value) << 6)
            | (u8::from(pixels[i + 7] != zero_value) << 7);
        out_ptr.add(out_i).write(b);
        valid_count += b.count_ones();
        i += 8;
        out_i += 1;
    }

    let rem = n - i;
    if rem > 0 {
        let mut b = 0u8;
        for bit in 0..rem {
            if pixels[i + bit] != zero_value {
                b |= 1u8 << bit;
                valid_count += 1;
            }
        }
        out_ptr.add(out_i).write(b);
    }

    valid_count
}

#[cfg(any(
    test,
    not(any(
        all(feature = "simd", target_arch = "x86_64"),
        all(feature = "simd", target_arch = "aarch64"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"),
    ))
))]
fn extract_zero_mask_scalar(pixels: &[u16], zero_value: u16) -> (Vec<u8>, u32) {
    let n = pixels.len();
    let byte_len = n.div_ceil(8);
    let mut mask = vec![0u8; byte_len];
    let mut valid_count = 0u32;
    let mut i = 0usize;
    let mut out_i = 0usize;

    while i + 8 <= n {
        let b = u8::from(pixels[i] != zero_value)
            | (u8::from(pixels[i + 1] != zero_value) << 1)
            | (u8::from(pixels[i + 2] != zero_value) << 2)
            | (u8::from(pixels[i + 3] != zero_value) << 3)
            | (u8::from(pixels[i + 4] != zero_value) << 4)
            | (u8::from(pixels[i + 5] != zero_value) << 5)
            | (u8::from(pixels[i + 6] != zero_value) << 6)
            | (u8::from(pixels[i + 7] != zero_value) << 7);
        mask[out_i] = b;
        valid_count += b.count_ones();
        i += 8;
        out_i += 1;
    }

    let rem = n - i;
    if rem > 0 {
        let mut b = 0u8;
        for bit in 0..rem {
            if pixels[i + bit] != zero_value {
                b |= 1u8 << bit;
                valid_count += 1;
            }
        }
        mask[out_i] = b;
    }

    (mask, valid_count)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn extract_zero_mask_sse2(pixels: &[u16], zero_value: u16, out_ptr: *mut u8) -> u32 {
    use core::arch::x86_64::{
        __m128i, _mm_cmpeq_epi16, _mm_loadu_si128, _mm_movemask_epi8, _mm_packs_epi16,
        _mm_set1_epi16,
    };

    let n = pixels.len();
    let zv = _mm_set1_epi16(zero_value as i16);
    let px_ptr = pixels.as_ptr();
    let mut i = 0usize;
    let mut out_i = 0usize;
    let mut valid_count = 0u32;

    while i + 64 <= n {
        let p0 = _mm_packs_epi16(
            _mm_cmpeq_epi16(_mm_loadu_si128(px_ptr.add(i) as *const __m128i), zv),
            _mm_cmpeq_epi16(_mm_loadu_si128(px_ptr.add(i + 8) as *const __m128i), zv),
        );
        let p1 = _mm_packs_epi16(
            _mm_cmpeq_epi16(_mm_loadu_si128(px_ptr.add(i + 16) as *const __m128i), zv),
            _mm_cmpeq_epi16(_mm_loadu_si128(px_ptr.add(i + 24) as *const __m128i), zv),
        );
        let p2 = _mm_packs_epi16(
            _mm_cmpeq_epi16(_mm_loadu_si128(px_ptr.add(i + 32) as *const __m128i), zv),
            _mm_cmpeq_epi16(_mm_loadu_si128(px_ptr.add(i + 40) as *const __m128i), zv),
        );
        let p3 = _mm_packs_epi16(
            _mm_cmpeq_epi16(_mm_loadu_si128(px_ptr.add(i + 48) as *const __m128i), zv),
            _mm_cmpeq_epi16(_mm_loadu_si128(px_ptr.add(i + 56) as *const __m128i), zv),
        );

        let m0 = _mm_movemask_epi8(p0) as u32 as u64;
        let m1 = _mm_movemask_epi8(p1) as u32 as u64;
        let m2 = _mm_movemask_epi8(p2) as u32 as u64;
        let m3 = _mm_movemask_epi8(p3) as u32 as u64;
        let valid_word = !(m0 | (m1 << 16) | (m2 << 32) | (m3 << 48));
        core::ptr::write_unaligned(out_ptr.add(out_i) as *mut u64, valid_word.to_le());
        valid_count += valid_word.count_ones();

        i += 64;
        out_i += 8;
    }

    while i + 16 <= n {
        let eq0 = _mm_cmpeq_epi16(_mm_loadu_si128(px_ptr.add(i) as *const __m128i), zv);
        let eq1 = _mm_cmpeq_epi16(_mm_loadu_si128(px_ptr.add(i + 8) as *const __m128i), zv);
        let packed = _mm_packs_epi16(eq0, eq1);
        let valid_u16 = !(_mm_movemask_epi8(packed) as u16);
        core::ptr::write_unaligned(out_ptr.add(out_i) as *mut u16, valid_u16.to_le());
        valid_count += valid_u16.count_ones();

        i += 16;
        out_i += 2;
    }

    valid_count + extract_zero_mask_tail_ptr(pixels, zero_value, out_ptr, i)
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn extract_zero_mask_avx2(pixels: &[u16], zero_value: u16, out_ptr: *mut u8) -> u32 {
    use core::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi16, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_packs_epi16,
        _mm256_permute4x64_epi64, _mm256_set1_epi16,
    };

    let n = pixels.len();
    let zv = _mm256_set1_epi16(zero_value as i16);
    let px_ptr = pixels.as_ptr();
    let mut i = 0usize;
    let mut out_i = 0usize;
    let mut valid_count = 0u32;

    while i + 64 <= n {
        let eq0 = _mm256_cmpeq_epi16(_mm256_loadu_si256(px_ptr.add(i) as *const __m256i), zv);
        let eq1 = _mm256_cmpeq_epi16(_mm256_loadu_si256(px_ptr.add(i + 16) as *const __m256i), zv);
        let eq2 = _mm256_cmpeq_epi16(_mm256_loadu_si256(px_ptr.add(i + 32) as *const __m256i), zv);
        let eq3 = _mm256_cmpeq_epi16(_mm256_loadu_si256(px_ptr.add(i + 48) as *const __m256i), zv);

        // `_mm256_packs_epi16` packs in-lane ([p0..7, p16..23 | p8..15, p24..31]);
        // `0xD8` restores linear [p0..7, p8..15, p16..23, p24..31] order.
        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(eq0, eq1));
        let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(eq2, eq3));

        let m0 = _mm256_movemask_epi8(p01) as u32 as u64;
        let m1 = _mm256_movemask_epi8(p23) as u32 as u64;
        let valid_word = !(m0 | (m1 << 32));
        core::ptr::write_unaligned(out_ptr.add(out_i) as *mut u64, valid_word.to_le());
        valid_count += valid_word.count_ones();

        i += 64;
        out_i += 8;
    }

    if i + 32 <= n {
        let eq0 = _mm256_cmpeq_epi16(_mm256_loadu_si256(px_ptr.add(i) as *const __m256i), zv);
        let eq1 = _mm256_cmpeq_epi16(_mm256_loadu_si256(px_ptr.add(i + 16) as *const __m256i), zv);
        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(eq0, eq1));
        let valid_u32 = !(_mm256_movemask_epi8(p01) as u32);
        core::ptr::write_unaligned(out_ptr.add(out_i) as *mut u32, valid_u32.to_le());
        valid_count += valid_u32.count_ones();

        i += 32;
    }

    valid_count + extract_zero_mask_tail_ptr(pixels, zero_value, out_ptr, i)
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn extract_zero_mask_neon(pixels: &[u16], zero_value: u16, out_ptr: *mut u8) -> u32 {
    use core::arch::aarch64::{
        vaddv_u8, vbicq_u8, vceqq_u16, vcnt_u8, vcombine_u8, vdupq_n_u16, vget_high_u8,
        vget_low_u8, vld1q_u16, vld1q_u8, vmovn_u16, vpadd_u8, vpaddq_u8, vst1_u8,
    };

    const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    let n = pixels.len();
    let zv = vdupq_n_u16(zero_value);
    let weights = vld1q_u8(BIT_WEIGHTS.as_ptr());
    let px_ptr = pixels.as_ptr();
    let mut i = 0usize;
    let mut out_i = 0usize;
    let mut valid_count = 0u32;

    while i + 64 <= n {
        let eq0 = vcombine_u8(
            vmovn_u16(vceqq_u16(vld1q_u16(px_ptr.add(i)), zv)),
            vmovn_u16(vceqq_u16(vld1q_u16(px_ptr.add(i + 8)), zv)),
        );
        let eq1 = vcombine_u8(
            vmovn_u16(vceqq_u16(vld1q_u16(px_ptr.add(i + 16)), zv)),
            vmovn_u16(vceqq_u16(vld1q_u16(px_ptr.add(i + 24)), zv)),
        );
        let eq2 = vcombine_u8(
            vmovn_u16(vceqq_u16(vld1q_u16(px_ptr.add(i + 32)), zv)),
            vmovn_u16(vceqq_u16(vld1q_u16(px_ptr.add(i + 40)), zv)),
        );
        let eq3 = vcombine_u8(
            vmovn_u16(vceqq_u16(vld1q_u16(px_ptr.add(i + 48)), zv)),
            vmovn_u16(vceqq_u16(vld1q_u16(px_ptr.add(i + 56)), zv)),
        );

        let m0 = vbicq_u8(weights, eq0);
        let m1 = vbicq_u8(weights, eq1);
        let m2 = vbicq_u8(weights, eq2);
        let m3 = vbicq_u8(weights, eq3);

        let p01 = vpaddq_u8(m0, m1);
        let p23 = vpaddq_u8(m2, m3);
        let q0123 = vpaddq_u8(p01, p23);
        let bytes8 = vpadd_u8(vget_low_u8(q0123), vget_high_u8(q0123));

        vst1_u8(out_ptr.add(out_i), bytes8);
        valid_count += vaddv_u8(vcnt_u8(bytes8)) as u32;

        i += 64;
        out_i += 8;
    }

    while i + 16 <= n {
        let eq = vcombine_u8(
            vmovn_u16(vceqq_u16(vld1q_u16(px_ptr.add(i)), zv)),
            vmovn_u16(vceqq_u16(vld1q_u16(px_ptr.add(i + 8)), zv)),
        );
        let m = vbicq_u8(weights, eq);
        let b0 = vaddv_u8(vget_low_u8(m));
        let b1 = vaddv_u8(vget_high_u8(m));
        out_ptr.add(out_i).write(b0);
        out_ptr.add(out_i + 1).write(b1);
        valid_count += b0.count_ones() + b1.count_ones();

        i += 16;
        out_i += 2;
    }

    valid_count + extract_zero_mask_tail_ptr(pixels, zero_value, out_ptr, i)
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn extract_zero_mask_wasm128(pixels: &[u16], zero_value: u16, out_ptr: *mut u8) -> u32 {
    use core::arch::wasm32::{
        i16x8_eq, i16x8_splat, i8x16_bitmask, i8x16_narrow_i16x8, v128, v128_load,
    };

    let n = pixels.len();
    let zv = i16x8_splat(zero_value as i16);
    let px_ptr = pixels.as_ptr();
    let mut i = 0usize;
    let mut out_i = 0usize;
    let mut valid_count = 0u32;

    while i + 64 <= n {
        let p0 = i8x16_narrow_i16x8(
            i16x8_eq(v128_load(px_ptr.add(i) as *const v128), zv),
            i16x8_eq(v128_load(px_ptr.add(i + 8) as *const v128), zv),
        );
        let p1 = i8x16_narrow_i16x8(
            i16x8_eq(v128_load(px_ptr.add(i + 16) as *const v128), zv),
            i16x8_eq(v128_load(px_ptr.add(i + 24) as *const v128), zv),
        );
        let p2 = i8x16_narrow_i16x8(
            i16x8_eq(v128_load(px_ptr.add(i + 32) as *const v128), zv),
            i16x8_eq(v128_load(px_ptr.add(i + 40) as *const v128), zv),
        );
        let p3 = i8x16_narrow_i16x8(
            i16x8_eq(v128_load(px_ptr.add(i + 48) as *const v128), zv),
            i16x8_eq(v128_load(px_ptr.add(i + 56) as *const v128), zv),
        );

        let m0 = i8x16_bitmask(p0) as u64;
        let m1 = i8x16_bitmask(p1) as u64;
        let m2 = i8x16_bitmask(p2) as u64;
        let m3 = i8x16_bitmask(p3) as u64;
        let valid_word = !(m0 | (m1 << 16) | (m2 << 32) | (m3 << 48));
        core::ptr::write_unaligned(out_ptr.add(out_i) as *mut u64, valid_word.to_le());
        valid_count += valid_word.count_ones();

        i += 64;
        out_i += 8;
    }

    while i + 16 <= n {
        let eq0 = i16x8_eq(v128_load(px_ptr.add(i) as *const v128), zv);
        let eq1 = i16x8_eq(v128_load(px_ptr.add(i + 8) as *const v128), zv);
        let packed = i8x16_narrow_i16x8(eq0, eq1);
        let valid_u16 = !i8x16_bitmask(packed);
        core::ptr::write_unaligned(out_ptr.add(out_i) as *mut u16, valid_u16.to_le());
        valid_count += valid_u16.count_ones();

        i += 16;
        out_i += 2;
    }

    valid_count + extract_zero_mask_tail_ptr(pixels, zero_value, out_ptr, i)
}

/// Extract the LSB-first validity bitmask from `pixels`, returning `(mask_bytes, valid_count)`.
pub(crate) fn extract_zero_mask(pixels: &[u16], zero_value: u16) -> (Vec<u8>, u32) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let byte_len = pixels.len().div_ceil(8);
        let mut mask = Vec::with_capacity(byte_len);
        let out_ptr = mask.as_mut_ptr();
        let valid_count = if x86_caps::has_avx2() && x86_caps::has_popcnt() {
            // SAFETY: AVX2 + OSXSAVE(XMM+YMM) + POPCNT verified via CPUID/XGETBV;
            // `out_ptr` has capacity `byte_len` and every byte `0..byte_len` is initialized.
            unsafe { extract_zero_mask_avx2(pixels, zero_value, out_ptr) }
        } else {
            // SAFETY: SSE2 is guaranteed on all x86_64 targets;
            // `out_ptr` has capacity `byte_len` and every byte `0..byte_len` is initialized.
            unsafe { extract_zero_mask_sse2(pixels, zero_value, out_ptr) }
        };
        // SAFETY: Every byte in `0..byte_len` was written by the SIMD loop + tail helper.
        unsafe { mask.set_len(byte_len) };
        (mask, valid_count)
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        let byte_len = pixels.len().div_ceil(8);
        let mut mask = Vec::with_capacity(byte_len);
        let out_ptr = mask.as_mut_ptr();
        // SAFETY: NEON is mandatory on aarch64; `out_ptr` has capacity `byte_len` and every byte
        // `0..byte_len` is initialized by the SIMD loop + tail helper.
        let valid_count = unsafe { extract_zero_mask_neon(pixels, zero_value, out_ptr) };
        // SAFETY: Every byte in `0..byte_len` was written above.
        unsafe { mask.set_len(byte_len) };
        (mask, valid_count)
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        let byte_len = pixels.len().div_ceil(8);
        let mut mask = Vec::with_capacity(byte_len);
        let out_ptr = mask.as_mut_ptr();
        // SAFETY: simd128 is enabled via `target_feature`; `out_ptr` has capacity `byte_len` and
        // every byte `0..byte_len` is initialized by the SIMD loop + tail helper.
        let valid_count = unsafe { extract_zero_mask_wasm128(pixels, zero_value, out_ptr) };
        // SAFETY: Every byte in `0..byte_len` was written above.
        unsafe { mask.set_len(byte_len) };
        (mask, valid_count)
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64"),
        all(feature = "simd", target_arch = "aarch64"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"),
    )))]
    {
        extract_zero_mask_scalar(pixels, zero_value)
    }
}

#[cold]
#[inline(never)]
fn push_varint_u32_slow(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline(always)]
fn push_varint_u32(out: &mut Vec<u8>, v: u32) {
    if v < 0x80 {
        out.push(v as u8);
    } else if v < 0x4000 {
        out.extend_from_slice(&[((v & 0x7F) as u8) | 0x80, (v >> 7) as u8]);
    } else {
        push_varint_u32_slow(out, v);
    }
}

#[cold]
#[inline(never)]
fn read_varint_u32_slow(input: &[u8], pos: &mut usize, b0: u8) -> Result<u32, DepthError> {
    let mut val = (b0 & 0x7F) as u32;
    let mut shift = 7u32;
    loop {
        let b = *input
            .get(*pos)
            .ok_or(DepthError::Truncated("zero-bitmask RLE varint"))?;
        *pos += 1;
        if shift >= 28 && (b >> (32 - shift)) != 0 {
            return Err(DepthError::CorruptStream("zero-bitmask RLE varint overflow"));
        }
        val |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 35 {
            return Err(DepthError::CorruptStream("zero-bitmask RLE varint too long"));
        }
    }
}

#[inline(always)]
fn read_varint_u32(input: &[u8], pos: &mut usize) -> Result<u32, DepthError> {
    let p = *pos;
    if p >= input.len() {
        return Err(DepthError::Truncated("zero-bitmask RLE varint"));
    }
    let b0 = input[p];
    *pos = p + 1;
    if b0 < 0x80 {
        return Ok(b0 as u32);
    }
    if p + 1 < input.len() {
        let b1 = input[p + 1];
        if b1 < 0x80 {
            *pos = p + 2;
            return Ok(((b0 & 0x7F) as u32) | ((b1 as u32) << 7));
        }
    }
    read_varint_u32_slow(input, pos, b0)
}

/// Encode bitmask as alternating run lengths using 64-bit word scanning.
///
/// Returns `true` if the encoded stream stayed strictly shorter than `max_len`; returns `false`
/// early if it reaches `max_len` (in which case raw mask beats RLE).
fn encode_bit_rle(mask: &[u8], pixel_count: usize, max_len: usize, out: &mut Vec<u8>) -> bool {
    out.clear();
    out.push(MASK_BIT_RLE);
    if pixel_count == 0 {
        return out.len() < max_len;
    }

    let first_bit = mask[0] & 1;
    out.push(first_bit);

    let mut cur_bit = first_bit;
    let mut expect_word = if first_bit == 0 { 0u64 } else { u64::MAX };
    let mut run = 0u32;

    // Fast word-at-a-time scan over 64-bit chunks.
    let full_words = pixel_count / 64;
    for chunk in mask[..full_words * 8].chunks_exact(8) {
        let word = u64::from_le_bytes(chunk.try_into().unwrap());
        if word == expect_word {
            run += 64;
            continue;
        }
        if word == !expect_word {
            // Bit 0 of word 0 matches `cur_bit`, so `run > 0` whenever a full-inverted word occurs.
            push_varint_u32(out, run);
            cur_bit ^= 1;
            expect_word = !expect_word;
            run = 64;
            if out.len() >= max_len {
                return false;
            }
            continue;
        }

        // Mixed word: XOR with `expect_word` so matching bits are 0 and mismatches are 1.
        let mut w = word ^ expect_word;
        let mut rem_bits = 64u32;
        loop {
            let matching = w.trailing_zeros();
            if matching >= rem_bits {
                run += rem_bits;
                break;
            }
            run += matching;
            push_varint_u32(out, run);
            cur_bit ^= 1;
            expect_word = !expect_word;
            w = !(w >> matching);
            rem_bits -= matching;
            run = 0;
        }
        if out.len() >= max_len {
            return false;
        }
    }

    let mut bit_idx = full_words * 64;
    while bit_idx < pixel_count {
        let bit = (mask[bit_idx >> 3] >> (bit_idx & 7)) & 1;
        if bit == cur_bit {
            run += 1;
        } else {
            push_varint_u32(out, run);
            cur_bit = bit;
            run = 1;
        }
        bit_idx += 1;
    }
    if run > 0 {
        push_varint_u32(out, run);
    }
    out.len() < max_len
}

/// Compress a non-all-valid zero-bitmask. Caller omits the mask when `valid_count == pixel_count`.
pub(crate) fn compress_zero_mask(
    mask: &[u8],
    pixel_count: usize,
    valid_count: u32,
    try_rans: bool,
    out: &mut Vec<u8>,
) {
    out.clear();
    if valid_count == 0 {
        out.push(MASK_ALL_ZERO);
        return;
    }

    let raw_len = 1 + mask.len();
    out.reserve(mask.len().min(4096) + 8);
    let best_is_rle = encode_bit_rle(mask, pixel_count, raw_len, out);
    let best_len = if best_is_rle { out.len() } else { raw_len };

    // Skip byte-rANS completely when bit-run RLE already compressed the mask to <= 30% of raw size.
    let rle_already_compact = best_is_rle && out.len() * 10 <= mask.len() * 3;
    if try_rans && best_len > 64 && !rle_already_compact {
        let mut rans_buf = Vec::new();
        rans_buf.push(MASK_RANS_BYTES);
        encode_rans_bytes(mask, &mut rans_buf);
        // Only choose byte-rANS over fast RLE/raw when it saves >= 25%.
        if rans_buf.len() * 4 < best_len * 3 {
            out.clear();
            out.extend_from_slice(&rans_buf);
            return;
        }
    }

    if !best_is_rle {
        out.clear();
        out.reserve(raw_len);
        out.push(MASK_RAW);
        out.extend_from_slice(mask);
    }
}

/// Fill `run` consecutive 1-bits starting at `bit_pos` in `mask`.
#[inline]
fn set_one_run(mask: &mut [u8], mut bit_pos: usize, mut run: usize) {
    if run == 0 {
        return;
    }

    // Word-aligned 64-bit fast path: avoids cross-address store-forwarding stalls and handles
    // runs >= 8 bits (and within-word short runs) in 1-2 `u64` operations.
    let word_byte = (bit_pos >> 6) << 3;
    if word_byte + 8 <= mask.len() {
        let bit_in_word = bit_pos & 63;
        if bit_in_word + run <= 64 {
            let bits = if run == 64 {
                u64::MAX
            } else {
                ((1u64 << run) - 1) << bit_in_word
            };
            let dst: &mut [u8; 8] = (&mut mask[word_byte..word_byte + 8]).try_into().unwrap();
            *dst = (u64::from_le_bytes(*dst) | bits).to_le_bytes();
            return;
        }

        if bit_in_word != 0 {
            let bits = u64::MAX << bit_in_word;
            let dst: &mut [u8; 8] = (&mut mask[word_byte..word_byte + 8]).try_into().unwrap();
            *dst = (u64::from_le_bytes(*dst) | bits).to_le_bytes();
            let take = 64 - bit_in_word;
            bit_pos += take;
            run -= take;
        }

        let mut byte_off = bit_pos >> 3;
        let full_words = run >> 6;
        if full_words > 0 {
            let full_bytes = full_words << 3;
            let slice = &mut mask[byte_off..byte_off + full_bytes];
            if full_words < 8 {
                for w in slice.chunks_exact_mut(8) {
                    w.copy_from_slice(&[0xFF; 8]);
                }
            } else {
                slice.fill(0xFF);
            }
            byte_off += full_bytes;
            bit_pos += full_bytes << 3;
            run &= 63;
        }

        if run == 0 {
            return;
        }
        if byte_off + 8 <= mask.len() {
            let bits = (1u64 << run) - 1;
            let dst: &mut [u8; 8] = (&mut mask[byte_off..byte_off + 8]).try_into().unwrap();
            *dst = (u64::from_le_bytes(*dst) | bits).to_le_bytes();
            return;
        }
    }

    // Tail path for runs touching the final `< 8` bytes of a non-8-byte-multiple mask.
    let start_rem = bit_pos & 7;
    if start_rem != 0 {
        let take = (8 - start_rem).min(run);
        let bits = (((1u16 << take) - 1) as u8) << start_rem;
        mask[bit_pos >> 3] |= bits;
        bit_pos += take;
        run -= take;
    }
    let full_bytes = run >> 3;
    if full_bytes > 0 {
        let byte_start = bit_pos >> 3;
        mask[byte_start..byte_start + full_bytes].fill(0xFF);
        bit_pos += full_bytes * 8;
        run &= 7;
    }
    if run > 0 {
        let bits = ((1u16 << run) - 1) as u8;
        mask[bit_pos >> 3] |= bits;
    }
}

/// Out-of-line wrapper so `MASK_BIT_RLE`/`MASK_RAW`/`MASK_ALL_ZERO` frames never incur
/// `decode_rans_bytes`'s ~9 KiB stack frame and stack probe.
#[inline(never)]
fn decode_rans_mask_bytes(src: &[u8], byte_len: usize) -> Result<Vec<u8>, DepthError> {
    let mut mask = Vec::with_capacity(byte_len);
    decode_rans_bytes(src, byte_len, &mut mask)?;
    Ok(mask)
}

/// Decompress a zero-bitmask and verify its `valid_count` matches the frame header.
pub(crate) fn decompress_zero_mask(
    encoded: &[u8],
    pixel_count: usize,
    expected_valid: u32,
) -> Result<Vec<u8>, DepthError> {
    let byte_len = pixel_count.div_ceil(8);
    let mode = *encoded
        .first()
        .ok_or(DepthError::Truncated("zero-bitmask mode"))?;

    match mode {
        MASK_ALL_ZERO => {
            if encoded.len() != 1 {
                return Err(DepthError::CorruptStream("trailing bytes in all-zero mask"));
            }
            if expected_valid != 0 {
                return Err(DepthError::CorruptStream(
                    "all-zero mask has nonzero valid_count",
                ));
            }
            Ok(vec![0u8; byte_len])
        }
        MASK_RAW => {
            if encoded.len() != 1 + byte_len {
                return Err(DepthError::CorruptStream("raw zero-bitmask length mismatch"));
            }
            let mask = encoded[1..].to_vec();
            verify_mask_tail_and_count(&mask, pixel_count, expected_valid)?;
            Ok(mask)
        }
        MASK_BIT_RLE => {
            if encoded.len() < 2 {
                return Err(DepthError::Truncated("RLE zero-bitmask header"));
            }
            let first_bit = encoded[1];
            if first_bit > 1 {
                return Err(DepthError::CorruptStream(
                    "invalid initial bit in RLE zero-bitmask",
                ));
            }
            let mut mask = vec![0u8; byte_len];
            let mut pos = 2usize;
            let mut bit_pos = 0usize;
            let mut valid = 0u32;

            if first_bit == 1 && bit_pos < pixel_count {
                let run = read_varint_u32(encoded, &mut pos)? as usize;
                if run == 0 {
                    return Err(DepthError::CorruptStream("zero-length run in bitmask RLE"));
                }
                if run > pixel_count - bit_pos {
                    return Err(DepthError::CorruptStream(
                        "bitmask RLE run exceeds frame pixels",
                    ));
                }
                set_one_run(&mut mask, bit_pos, run);
                valid += run as u32;
                bit_pos += run;
            }

            while bit_pos < pixel_count {
                let zrun = read_varint_u32(encoded, &mut pos)? as usize;
                if zrun == 0 {
                    return Err(DepthError::CorruptStream("zero-length run in bitmask RLE"));
                }
                if zrun > pixel_count - bit_pos {
                    return Err(DepthError::CorruptStream(
                        "bitmask RLE run exceeds frame pixels",
                    ));
                }
                bit_pos += zrun;
                if bit_pos >= pixel_count {
                    break;
                }

                let orun = read_varint_u32(encoded, &mut pos)? as usize;
                if orun == 0 {
                    return Err(DepthError::CorruptStream("zero-length run in bitmask RLE"));
                }
                if orun > pixel_count - bit_pos {
                    return Err(DepthError::CorruptStream(
                        "bitmask RLE run exceeds frame pixels",
                    ));
                }
                set_one_run(&mut mask, bit_pos, orun);
                valid += orun as u32;
                bit_pos += orun;
            }
            if pos != encoded.len() {
                return Err(DepthError::CorruptStream(
                    "trailing bytes in RLE zero-bitmask",
                ));
            }
            if valid != expected_valid {
                return Err(DepthError::CorruptStream(
                    "decoded RLE mask valid_count mismatch",
                ));
            }
            Ok(mask)
        }
        MASK_RANS_BYTES => {
            let mask = decode_rans_mask_bytes(&encoded[1..], byte_len)?;
            verify_mask_tail_and_count(&mask, pixel_count, expected_valid)?;
            Ok(mask)
        }
        _ => Err(DepthError::CorruptStream("unknown zero-bitmask mode")),
    }
}

#[cfg(any(test, not(all(feature = "simd", target_arch = "aarch64"))))]
fn count_mask_ones_scalar(mask: &[u8]) -> u32 {
    let mut valid = 0u32;
    let mut chunks = mask.chunks_exact(8);
    for c in &mut chunks {
        valid += u64::from_le_bytes(c.try_into().unwrap()).count_ones();
    }
    for &b in chunks.remainder() {
        valid += b.count_ones();
    }
    valid
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "popcnt")]
unsafe fn count_mask_ones_popcnt(mask: &[u8]) -> u32 {
    let mut chunks32 = mask.chunks_exact(32);
    let (mut a0, mut a1, mut a2, mut a3) = (0u64, 0u64, 0u64, 0u64);
    for c in &mut chunks32 {
        a0 += u64::from_le_bytes(c[0..8].try_into().unwrap()).count_ones() as u64;
        a1 += u64::from_le_bytes(c[8..16].try_into().unwrap()).count_ones() as u64;
        a2 += u64::from_le_bytes(c[16..24].try_into().unwrap()).count_ones() as u64;
        a3 += u64::from_le_bytes(c[24..32].try_into().unwrap()).count_ones() as u64;
    }
    let mut total = (a0 + a1 + a2 + a3) as u32;
    let mut chunks8 = chunks32.remainder().chunks_exact(8);
    for c in &mut chunks8 {
        total += u64::from_le_bytes(c.try_into().unwrap()).count_ones();
    }
    for &b in chunks8.remainder() {
        total += b.count_ones();
    }
    total
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn count_mask_ones_neon(mask: &[u8]) -> u32 {
    use core::arch::aarch64::{vaddlvq_u8, vaddq_u8, vcntq_u8, vdupq_n_u8, vld1q_u8};

    let mut total = 0u32;
    let mut chunks64 = mask.chunks_exact(64);
    let mut acc0 = vdupq_n_u8(0);
    let mut acc1 = vdupq_n_u8(0);
    let mut batch = 0u32;

    for c in &mut chunks64 {
        let p = c.as_ptr();
        let c0 = vcntq_u8(vld1q_u8(p));
        let c1 = vcntq_u8(vld1q_u8(p.add(16)));
        let c2 = vcntq_u8(vld1q_u8(p.add(32)));
        let c3 = vcntq_u8(vld1q_u8(p.add(48)));
        acc0 = vaddq_u8(acc0, vaddq_u8(c0, c1));
        acc1 = vaddq_u8(acc1, vaddq_u8(c2, c3));
        batch += 1;
        // Each lane gains at most 16 per chunk; 15 * 16 = 240 <= 255.
        if batch == 15 {
            total += vaddlvq_u8(acc0) as u32 + vaddlvq_u8(acc1) as u32;
            acc0 = vdupq_n_u8(0);
            acc1 = vdupq_n_u8(0);
            batch = 0;
        }
    }
    if batch > 0 {
        total += vaddlvq_u8(acc0) as u32 + vaddlvq_u8(acc1) as u32;
    }

    let mut rem16 = chunks64.remainder().chunks_exact(16);
    let mut tail_acc = vdupq_n_u8(0);
    let mut has_tail = false;
    for c in &mut rem16 {
        tail_acc = vaddq_u8(tail_acc, vcntq_u8(vld1q_u8(c.as_ptr())));
        has_tail = true;
    }
    if has_tail {
        total += vaddlvq_u8(tail_acc) as u32;
    }

    for &b in rem16.remainder() {
        total += b.count_ones();
    }
    total
}

#[inline]
fn count_mask_ones(mask: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_caps::has_popcnt() {
            // SAFETY: POPCNT verified via CPUID.1:ECX[23].
            return unsafe { count_mask_ones_popcnt(mask) };
        }
        count_mask_ones_scalar(mask)
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { count_mask_ones_neon(mask) }
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64"),
        all(feature = "simd", target_arch = "aarch64"),
    )))]
    {
        count_mask_ones_scalar(mask)
    }
}

fn verify_mask_tail_and_count(
    mask: &[u8],
    pixel_count: usize,
    expected_valid: u32,
) -> Result<(), DepthError> {
    let rem = pixel_count & 7;
    if rem != 0 {
        let tail_mask = (1u8 << rem) - 1;
        if (mask[mask.len() - 1] & !tail_mask) != 0 {
            return Err(DepthError::CorruptStream(
                "nonzero padding bits in zero-bitmask",
            ));
        }
    }
    let valid = count_mask_ones(mask);
    if valid != expected_valid {
        return Err(DepthError::CorruptStream("zero-bitmask valid_count mismatch"));
    }
    Ok(())
}

/// Test whether pixel `idx` is marked valid in an LSB-first bitmask.
#[inline(always)]
pub(crate) fn mask_is_valid(mask: &[u8], idx: usize) -> bool {
    ((mask[idx >> 3] >> (idx & 7)) & 1) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rle_raw_and_rans_roundtrip() {
        // Structured sky + object mask
        let mut pixels = vec![1500u16; 640 * 480];
        for r in 0..120 {
            for c in 0..640 {
                pixels[r * 640 + c] = 0;
            }
        }
        let (mask, valid) = extract_zero_mask(&pixels, 0);
        let mut enc = Vec::new();
        compress_zero_mask(&mask, pixels.len(), valid, false, &mut enc);
        assert!(enc.len() < 32, "expected tiny RLE mask, got {}", enc.len());
        let dec = decompress_zero_mask(&enc, pixels.len(), valid).unwrap();
        assert_eq!(dec, mask);

        // Non-multiple-of-8 length (17 pixels)
        let small = vec![0, 5, 5, 0, 1, 0, 0, 9, 9, 9, 0, 2, 0, 3, 4, 0, 7];
        let (smask, svalid) = extract_zero_mask(&small, 0);
        compress_zero_mask(&smask, small.len(), svalid, true, &mut enc);
        let sdec = decompress_zero_mask(&enc, small.len(), svalid).unwrap();
        assert_eq!(sdec, smask);
    }

    #[test]
    fn extract_zero_mask_matches_scalar_all_lengths() {
        let mut seed = 0xDEAD_BEEF_1234_5678u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };

        for &zero_value in &[0u16, 1, 0x7FFF, 0xFFFF] {
            for len in 0..=145usize {
                let pixels: Vec<u16> = (0..len)
                    .map(|_| {
                        let r = next();
                        if r % 3 == 0 {
                            zero_value
                        } else {
                            let v = (r & 0xFFFF) as u16;
                            if v == zero_value {
                                v.wrapping_add(1)
                            } else {
                                v
                            }
                        }
                    })
                    .collect();

                let expected = extract_zero_mask_scalar(&pixels, zero_value);
                let actual = extract_zero_mask(&pixels, zero_value);
                assert_eq!(actual, expected, "dispatch mismatch len={len} zv={zero_value}");
                assert_eq!(
                    count_mask_ones(&actual.0),
                    expected.1,
                    "popcnt mismatch len={len} zv={zero_value}"
                );

                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                {
                    let byte_len = len.div_ceil(8);
                    let mut sse_mask = Vec::with_capacity(byte_len);
                    let sse_valid = unsafe {
                        let v = extract_zero_mask_sse2(&pixels, zero_value, sse_mask.as_mut_ptr());
                        sse_mask.set_len(byte_len);
                        v
                    };
                    assert_eq!(
                        (sse_mask, sse_valid),
                        expected,
                        "sse2 mismatch len={len} zv={zero_value}"
                    );
                    if x86_caps::has_avx2() && x86_caps::has_popcnt() {
                        let mut avx_mask = Vec::with_capacity(byte_len);
                        let avx_valid = unsafe {
                            let v =
                                extract_zero_mask_avx2(&pixels, zero_value, avx_mask.as_mut_ptr());
                            avx_mask.set_len(byte_len);
                            v
                        };
                        assert_eq!(
                            (avx_mask, avx_valid),
                            expected,
                            "avx2 mismatch len={len} zv={zero_value}"
                        );
                    }
                    if x86_caps::has_popcnt() {
                        let hw = unsafe { count_mask_ones_popcnt(&expected.0) };
                        assert_eq!(hw, expected.1, "hw popcnt mismatch len={len}");
                    }
                }
            }
        }
    }

    #[test]
    fn set_one_run_all_short_and_long_lengths() {
        let total_bits = 700usize;
        let byte_len = total_bits.div_ceil(8);
        for bit_pos in 0..16usize {
            for run in 0..=600usize {
                let mut fast = vec![0u8; byte_len];
                set_one_run(&mut fast, bit_pos, run);

                let mut ref_mask = vec![0u8; byte_len];
                for b in bit_pos..bit_pos + run {
                    ref_mask[b >> 3] |= 1u8 << (b & 7);
                }
                assert_eq!(fast, ref_mask, "set_one_run mismatch pos={bit_pos} run={run}");
            }
        }
        // Also test non-8-byte-multiple mask lengths (tail-byte path).
        for byte_len in [1usize, 3, 7, 9, 13, 15] {
            let max_bits = byte_len * 8;
            for bit_pos in 0..max_bits {
                for run in 0..=(max_bits - bit_pos) {
                    let mut fast = vec![0u8; byte_len];
                    set_one_run(&mut fast, bit_pos, run);

                    let mut ref_mask = vec![0u8; byte_len];
                    for b in bit_pos..bit_pos + run {
                        ref_mask[b >> 3] |= 1u8 << (b & 7);
                    }
                    assert_eq!(
                        fast, ref_mask,
                        "set_one_run tail mismatch len={byte_len} pos={bit_pos} run={run}"
                    );
                }
            }
        }
    }

    #[test]
    fn bit_rle_word_boundaries_early_abort_and_rans_compat() {
        let mut enc = Vec::new();

        // Word-aligned transitions, bit-0 mismatch, bit-63 mismatch, 2-byte and 3-byte runs.
        let mut pixels = vec![0u16; 20_000];
        for p in &mut pixels[64..128] {
            *p = 1; // clean 64-bit inverted word boundary
        }
        pixels[191] = 1; // bit 63 of word 2
        pixels[192] = 0; // bit 0 of word 3
        for p in &mut pixels[256..17_000] {
            *p = 5; // 3-byte varint run (> 16383)
        }
        pixels[17_000] = 0;
        pixels[17_001] = 5;
        let (mask, valid) = extract_zero_mask(&pixels, 0);
        compress_zero_mask(&mask, pixels.len(), valid, true, &mut enc);
        assert_eq!(enc[0], MASK_BIT_RLE, "compact RLE should skip rANS");
        assert_eq!(decompress_zero_mask(&enc, pixels.len(), valid).unwrap(), mask);

        // Alternating bits force RLE early-abort and fall back to MASK_RAW.
        let alt: Vec<u16> = (0..1031).map(|i| (i & 1) as u16).collect();
        let (alt_mask, alt_valid) = extract_zero_mask(&alt, 0);
        compress_zero_mask(&alt_mask, alt.len(), alt_valid, false, &mut enc);
        assert_eq!(enc[0], MASK_RAW);
        assert_eq!(decompress_zero_mask(&enc, alt.len(), alt_valid).unwrap(), alt_mask);

        // Explicit mode 3 (MASK_RANS_BYTES) decode compatibility.
        let mut rans_enc = vec![MASK_RANS_BYTES];
        encode_rans_bytes(&mask, &mut rans_enc);
        assert_eq!(
            decompress_zero_mask(&rans_enc, pixels.len(), valid).unwrap(),
            mask
        );
    }
}
