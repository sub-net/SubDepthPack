//! Stages 2 & 3: Optional quantization, adaptive I/P-scan temporal prediction,
//! spatial predictors (Horizontal Delta & branchless 2D MED), and streaming reconstruction.

use alloc::vec;
use alloc::vec::Vec;

use crate::mask::mask_is_valid;
use crate::pfor::PforResidualDecoder;
use crate::rans::{RansResidualDecoder, RANS_LUT_LEN};
use crate::types::DepthError;

/// Stack chunk size for streaming residual decoding (multiple of both 128 and 4; 4 KiB L1-resident).
pub(crate) const STREAM_CHUNK: usize = 1024;

/// Unified streaming signed-residual cursor (borrows caller stack storage; zero heap allocs).
pub(crate) struct ResidualCursor<'a> {
    inner: ResidualInner<'a>,
    buf: &'a mut [u32; STREAM_CHUNK],
    pos: usize,
    len: usize,
}

enum ResidualInner<'a> {
    Pfor(PforResidualDecoder<'a>),
    Rans(RansResidualDecoder<'a>),
}

#[inline(never)]
fn refill_pfor(
    d: &mut PforResidualDecoder<'_>,
    buf: &mut [u32; STREAM_CHUNK],
) -> Result<usize, DepthError> {
    d.decode_chunk(buf)
}

#[inline(never)]
fn refill_rans(
    d: &mut RansResidualDecoder<'_>,
    buf: &mut [u32; STREAM_CHUNK],
) -> Result<usize, DepthError> {
    d.decode_chunk(buf)
}

impl<'a> ResidualCursor<'a> {
    pub(crate) fn new(
        bytes: &'a [u8],
        valid_count: usize,
        uses_recoil_rans: bool,
        lut_storage: &'a mut [u32; RANS_LUT_LEN],
        chunk_storage: &'a mut [u32; STREAM_CHUNK],
    ) -> Result<Self, DepthError> {
        let inner = if uses_recoil_rans {
            ResidualInner::Rans(RansResidualDecoder::new(bytes, valid_count, lut_storage)?)
        } else {
            ResidualInner::Pfor(PforResidualDecoder::new(bytes, valid_count)?)
        };
        Ok(Self {
            inner,
            buf: chunk_storage,
            pos: 0,
            len: 0,
        })
    }

    #[inline(never)]
    fn refill(&mut self) -> Result<usize, DepthError> {
        self.pos = 0;
        let n = match &mut self.inner {
            ResidualInner::Pfor(d) => refill_pfor(d, self.buf)?,
            ResidualInner::Rans(d) => refill_rans(d, self.buf)?,
        };
        self.len = n;
        Ok(n)
    }

    #[inline(always)]
    fn next_zz(&mut self) -> Result<u32, DepthError> {
        if self.pos == self.len && self.refill()? == 0 {
            return Err(DepthError::CorruptStream("residual underflow"));
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    /// Borrow a contiguous slice of `1..=max_len` residuals directly from the internal buffer.
    #[inline(always)]
    fn take_chunk(&mut self, max_len: usize) -> Result<&[u32], DepthError> {
        if self.pos == self.len && self.refill()? == 0 {
            return Err(DepthError::CorruptStream("residual underflow"));
        }
        let take = (self.len - self.pos).min(max_len);
        let start = self.pos;
        self.pos += take;
        Ok(&self.buf[start..start + take])
    }

    #[inline(always)]
    fn try_borrow_8(&mut self) -> Option<[u32; 8]> {
        if self.pos + 8 <= self.len {
            let s = &self.buf[self.pos..self.pos + 8];
            self.pos += 8;
            Some([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
        } else {
            None
        }
    }

    #[inline(always)]
    fn next_8(&mut self) -> Result<[u32; 8], DepthError> {
        if let Some(arr) = self.try_borrow_8() {
            Ok(arr)
        } else {
            Ok([
                self.next_zz()?,
                self.next_zz()?,
                self.next_zz()?,
                self.next_zz()?,
                self.next_zz()?,
                self.next_zz()?,
                self.next_zz()?,
                self.next_zz()?,
            ])
        }
    }

    pub(crate) fn finish(self) -> Result<(), DepthError> {
        if self.pos != self.len {
            return Err(DepthError::CorruptStream("unconsumed buffered residuals"));
        }
        match self.inner {
            ResidualInner::Pfor(d) => d.finish(),
            ResidualInner::Rans(d) => d.finish(),
        }
    }
}

/// Signed `i32` residual to unsigned ZigZag `u32`.
#[inline(always)]
pub(crate) fn zigzag_encode(d: i32) -> u32 {
    ((d << 1) ^ (d >> 31)) as u32
}

/// Unsigned ZigZag `u32` back to signed `i32` residual.
#[inline(always)]
pub(crate) fn zigzag_decode(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
}

/// Uniform range pre-quantization for valid samples (`quant_step >= 1`).
#[inline(always)]
pub(crate) fn quantize_sample(v: u16, quant_step: u16) -> u16 {
    if quant_step <= 1 {
        v
    } else {
        let q = quant_step as u32;
        ((v as u32 + (q >> 1)) / q) as u16
    }
}

/// Inverse quantization with clamping to `u16::MAX` (`|v - v_hat| <= quant_step / 2`).
#[inline(always)]
pub(crate) fn dequantize_sample(vq: u16, quant_step: u16) -> u16 {
    if quant_step <= 1 {
        vq
    } else {
        ((vq as u32) * (quant_step as u32)).min(u16::MAX as u32) as u16
    }
}

/// Prepare quantized frame values (only valid pixels are quantized; invalid pixels keep `zero_value`).
pub(crate) fn quantize_frame(
    pixels: &[u16],
    zero_value: u16,
    quant_step: u16,
    out: &mut Vec<u16>,
) {
    out.clear();
    out.reserve(pixels.len());
    if quant_step <= 1 {
        out.extend_from_slice(pixels);
        return;
    }
    for &p in pixels {
        if p == zero_value {
            out.push(zero_value);
        } else {
            out.push(quantize_sample(p, quant_step));
        }
    }
}

/// Apply inverse quantization in place to valid pixels after decoding.
pub(crate) fn dequantize_frame_in_place(
    pixels: &mut [u16],
    mask: Option<&[u8]>,
    zero_value: u16,
    quant_step: u16,
) {
    if quant_step <= 1 {
        return;
    }
    match mask {
        None => {
            for p in pixels.iter_mut() {
                *p = dequantize_sample(*p, quant_step);
            }
        }
        Some(m) => {
            for (idx, p) in pixels.iter_mut().enumerate() {
                if mask_is_valid(m, idx) {
                    *p = dequantize_sample(*p, quant_step);
                } else {
                    *p = zero_value;
                }
            }
        }
    }
}

/// Branchless JPEG-LS / LOCO-I Median Edge Detector: `clamp(a + (b - c), min(a, b), max(a, b))`.
/// Associates `b - c` off the `a` loop-carried critical path.
#[inline(always)]
fn med2d(a: i32, b: i32, c: i32) -> i32 {
    let lo = a.min(b);
    let hi = a.max(b);
    let bc = b - c;
    (a + bc).clamp(lo, hi)
}

#[inline(always)]
fn med2d_masked(
    frame: &[u16],
    mask: &[u8],
    width: usize,
    r: usize,
    c: usize,
    last_valid_in_row: i32,
) -> i32 {
    let row_off = r * width;
    let a_ok = c > 0 && mask_is_valid(mask, row_off + c - 1);
    let b_ok = r > 0 && mask_is_valid(mask, row_off - width + c);
    let c_ok = r > 0 && c > 0 && mask_is_valid(mask, row_off - width + c - 1);
    match (a_ok, b_ok, c_ok) {
        (true, true, true) => med2d(
            frame[row_off + c - 1] as i32,
            frame[row_off - width + c] as i32,
            frame[row_off - width + c - 1] as i32,
        ),
        (true, true, false) => {
            (frame[row_off + c - 1] as i32 + frame[row_off - width + c] as i32) >> 1
        }
        (true, false, _) => frame[row_off + c - 1] as i32,
        (false, true, _) => frame[row_off - width + c] as i32,
        (false, false, true) => frame[row_off - width + c - 1] as i32,
        (false, false, false) => last_valid_in_row,
    }
}

/// Classify a byte-aligned mask row using `u64` words:
/// `0` = all zero, `1` = all ones (`0xFF`), `2` = mixed.
#[inline(always)]
fn mask_row_state(row_mask: &[u8]) -> u8 {
    let mut all_or = 0u64;
    let mut all_and = u64::MAX;
    let mut chunks = row_mask.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        all_or |= w;
        all_and &= w;
    }
    for &b in chunks.remainder() {
        let v = b as u64;
        all_or |= v;
        all_and &= v | !0xFFu64;
    }
    if all_or == 0 {
        0
    } else if all_and == u64::MAX {
        1
    } else {
        2
    }
}

/// Return the column index of the first valid pixel in a byte-aligned mask row, or `None`.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline(always)]
fn first_valid_col(row_mask: &[u8]) -> Option<usize> {
    let mut byte_off = 0usize;
    let mut chunks = row_mask.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        if w != 0 {
            return Some((byte_off << 3) + w.trailing_zeros() as usize);
        }
        byte_off += 8;
    }
    for &b in chunks.remainder() {
        if b != 0 {
            return Some((byte_off << 3) + b.trailing_zeros() as usize);
        }
        byte_off += 1;
    }
    None
}

// =============================================================================
// x86_64 SIMD kernels (runtime AVX2 detection via CPUID+XGETBV + SSE2 fallback)
// =============================================================================

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod simd_x86 {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::arch::x86_64::*;
    use core::sync::atomic::{AtomicU8, Ordering};

    use super::{
        first_valid_col, med2d, med2d_masked, reconstruct_med2d_masked_row_scalar,
        reconstruct_med2d_unmasked_row_scalar, zigzag_decode, zigzag_encode, ResidualCursor,
    };
    use crate::mask::mask_is_valid;
    use crate::types::DepthError;

    // 0 = uninitialized, 1 = no AVX2 (use SSE2), 2 = AVX2 available
    static AVX2_STATE: AtomicU8 = AtomicU8::new(0);

    #[inline(always)]
    pub(super) fn has_avx2() -> bool {
        if cfg!(target_feature = "avx2") {
            return true;
        }
        let s = AVX2_STATE.load(Ordering::Relaxed);
        if s != 0 {
            return s == 2;
        }
        detect_avx2()
    }

    #[target_feature(enable = "xsave")]
    unsafe fn read_xcr0() -> u64 {
        _xgetbv(0)
    }

    #[cold]
    #[inline(never)]
    fn detect_avx2() -> bool {
        let ok = unsafe {
            let max_leaf = __cpuid(0).eax;
            if max_leaf < 7 {
                false
            } else {
                let leaf1 = __cpuid(1);
                // ECX bit 26 = XSAVE, bit 27 = OSXSAVE, bit 28 = AVX
                const MASK: u32 = (1 << 26) | (1 << 27) | (1 << 28);
                if (leaf1.ecx & MASK) != MASK {
                    false
                } else {
                    let xcr0 = read_xcr0();
                    if (xcr0 & 0b110) != 0b110 {
                        false
                    } else {
                        let leaf7 = __cpuid_count(7, 0);
                        // EBX bit 5 = AVX2
                        (leaf7.ebx & (1 << 5)) != 0
                    }
                }
            }
        };
        AVX2_STATE.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
        ok
    }

    // -------------------------------------------------------------------------
    // Horizontal-delta prefix sum (decode) & temporal add (decode)
    // -------------------------------------------------------------------------

    #[inline]
    pub(super) fn horiz_prefix_sum_u16(
        zz: &[u32],
        dst: &mut [u16],
        left: &mut i32,
        oor: &mut i32,
    ) {
        if has_avx2() {
            unsafe { horiz_prefix_sum_u16_avx2(zz, dst, left, oor) };
        } else {
            unsafe { horiz_prefix_sum_u16_sse2(zz, dst, left, oor) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn horiz_prefix_sum_u16_avx2(
        zz: &[u32],
        dst: &mut [u16],
        left: &mut i32,
        oor: &mut i32,
    ) {
        let n = zz.len();
        debug_assert_eq!(n, dst.len());
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi32(1);
        let sevens = _mm256_set1_epi32(7);
        let mut carry = _mm256_set1_epi32(*left);
        let mut oor_v = _mm256_setzero_si256();
        let mut i = 0usize;
        let z_ptr = zz.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 16 <= n {
            // Block 0 (8 elements)
            let z0 = _mm256_loadu_si256(z_ptr.add(i) as *const __m256i);
            let d0 = _mm256_xor_si256(
                _mm256_srli_epi32(z0, 1),
                _mm256_sub_epi32(zero, _mm256_and_si256(z0, ones)),
            );
            let t0 = _mm256_add_epi32(d0, _mm256_slli_si256(d0, 4));
            let p0 = _mm256_add_epi32(t0, _mm256_slli_si256(t0, 8));
            let s0_hi = _mm256_shuffle_epi32(_mm256_permute2x128_si256(zero, p0, 0x20), 0xFF);
            let pre0 = _mm256_add_epi32(p0, s0_hi);

            // Block 1 (8 elements) — compute local prefix in parallel with carry chain!
            let z1 = _mm256_loadu_si256(z_ptr.add(i + 8) as *const __m256i);
            let d1 = _mm256_xor_si256(
                _mm256_srli_epi32(z1, 1),
                _mm256_sub_epi32(zero, _mm256_and_si256(z1, ones)),
            );
            let t1 = _mm256_add_epi32(d1, _mm256_slli_si256(d1, 4));
            let p1 = _mm256_add_epi32(t1, _mm256_slli_si256(t1, 8));
            let s1_hi = _mm256_shuffle_epi32(_mm256_permute2x128_si256(zero, p1, 0x20), 0xFF);
            let pre1 = _mm256_add_epi32(p1, s1_hi);

            let v0 = _mm256_add_epi32(pre0, carry);
            let carry1 = _mm256_permutevar8x32_epi32(v0, sevens);
            let v1 = _mm256_add_epi32(pre1, carry1);
            carry = _mm256_permutevar8x32_epi32(v1, sevens);

            oor_v = _mm256_or_si256(oor_v, _mm256_or_si256(v0, v1));
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(v0, v1), 0xD8);
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, packed);
            i += 16;
        }

        while i + 8 <= n {
            let z0 = _mm256_loadu_si256(z_ptr.add(i) as *const __m256i);
            let d0 = _mm256_xor_si256(
                _mm256_srli_epi32(z0, 1),
                _mm256_sub_epi32(zero, _mm256_and_si256(z0, ones)),
            );
            let t0 = _mm256_add_epi32(d0, _mm256_slli_si256(d0, 4));
            let p0 = _mm256_add_epi32(t0, _mm256_slli_si256(t0, 8));
            let s0_hi = _mm256_shuffle_epi32(_mm256_permute2x128_si256(zero, p0, 0x20), 0xFF);
            let v0 = _mm256_add_epi32(_mm256_add_epi32(p0, s0_hi), carry);
            carry = _mm256_permutevar8x32_epi32(v0, sevens);
            oor_v = _mm256_or_si256(oor_v, v0);
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(v0, v0), 0xD8);
            _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, _mm256_castsi256_si128(packed));
            i += 8;
        }

        // Reduce oor_v and extract carry
        let o128 = _mm_or_si128(_mm256_castsi256_si128(oor_v), _mm256_extracti128_si256(oor_v, 1));
        let o64 = _mm_or_si128(o128, _mm_srli_si128(o128, 8));
        let o32 = _mm_or_si128(o64, _mm_srli_si128(o64, 4));
        let mut oor_s = *oor | _mm_cvtsi128_si32(o32);
        let mut l = _mm_cvtsi128_si32(_mm256_castsi256_si128(carry));

        while i < n {
            l += zigzag_decode(*z_ptr.add(i));
            oor_s |= l;
            *d_ptr.add(i) = l as u16;
            i += 1;
        }
        *left = l;
        *oor = oor_s;
    }

    #[inline(never)]
    pub(super) unsafe fn horiz_prefix_sum_u16_sse2(
        zz: &[u32],
        dst: &mut [u16],
        left: &mut i32,
        oor: &mut i32,
    ) {
        let n = zz.len();
        debug_assert_eq!(n, dst.len());
        let zero = _mm_setzero_si128();
        let ones = _mm_set1_epi32(1);
        let bias32 = _mm_set1_epi32(0x8000);
        let sign16 = _mm_set1_epi16(i16::MIN);
        let mut carry = _mm_set1_epi32(*left);
        let mut oor_v = _mm_setzero_si128();
        let mut i = 0usize;
        let z_ptr = zz.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 8 <= n {
            let z0 = _mm_loadu_si128(z_ptr.add(i) as *const __m128i);
            let d0 = _mm_xor_si128(
                _mm_srli_epi32(z0, 1),
                _mm_sub_epi32(zero, _mm_and_si128(z0, ones)),
            );
            let t0 = _mm_add_epi32(d0, _mm_slli_si128(d0, 4));
            let p0 = _mm_add_epi32(t0, _mm_slli_si128(t0, 8));

            let z1 = _mm_loadu_si128(z_ptr.add(i + 4) as *const __m128i);
            let d1 = _mm_xor_si128(
                _mm_srli_epi32(z1, 1),
                _mm_sub_epi32(zero, _mm_and_si128(z1, ones)),
            );
            let t1 = _mm_add_epi32(d1, _mm_slli_si128(d1, 4));
            let p1 = _mm_add_epi32(t1, _mm_slli_si128(t1, 8));

            let v0 = _mm_add_epi32(p0, carry);
            let carry1 = _mm_shuffle_epi32(v0, 0xFF);
            let v1 = _mm_add_epi32(p1, carry1);
            carry = _mm_shuffle_epi32(v1, 0xFF);

            oor_v = _mm_or_si128(oor_v, _mm_or_si128(v0, v1));
            let packed = _mm_xor_si128(
                _mm_packs_epi32(_mm_sub_epi32(v0, bias32), _mm_sub_epi32(v1, bias32)),
                sign16,
            );
            _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, packed);
            i += 8;
        }

        let o64 = _mm_or_si128(oor_v, _mm_srli_si128(oor_v, 8));
        let o32 = _mm_or_si128(o64, _mm_srli_si128(o64, 4));
        let mut oor_s = *oor | _mm_cvtsi128_si32(o32);
        let mut l = _mm_cvtsi128_si32(carry);

        while i < n {
            l += zigzag_decode(*z_ptr.add(i));
            oor_s |= l;
            *d_ptr.add(i) = l as u16;
            i += 1;
        }
        *left = l;
        *oor = oor_s;
    }

    #[inline]
    pub(super) fn temporal_add_u16(
        prev: &[u16],
        zz: &[u32],
        dst: &mut [u16],
        oor: &mut i32,
    ) {
        if has_avx2() {
            unsafe { temporal_add_u16_avx2(prev, zz, dst, oor) };
        } else {
            unsafe { temporal_add_u16_sse2(prev, zz, dst, oor) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn temporal_add_u16_avx2(
        prev: &[u16],
        zz: &[u32],
        dst: &mut [u16],
        oor: &mut i32,
    ) {
        let n = zz.len();
        debug_assert_eq!(n, prev.len());
        debug_assert_eq!(n, dst.len());
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi32(1);
        let mut oor_v = _mm256_setzero_si256();
        let mut i = 0usize;
        let p_ptr = prev.as_ptr();
        let z_ptr = zz.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 16 <= n {
            let p0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(i) as *const __m128i));
            let p1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(i + 8) as *const __m128i));
            let z0 = _mm256_loadu_si256(z_ptr.add(i) as *const __m256i);
            let z1 = _mm256_loadu_si256(z_ptr.add(i + 8) as *const __m256i);
            let d0 = _mm256_xor_si256(
                _mm256_srli_epi32(z0, 1),
                _mm256_sub_epi32(zero, _mm256_and_si256(z0, ones)),
            );
            let d1 = _mm256_xor_si256(
                _mm256_srli_epi32(z1, 1),
                _mm256_sub_epi32(zero, _mm256_and_si256(z1, ones)),
            );
            let v0 = _mm256_add_epi32(p0, d0);
            let v1 = _mm256_add_epi32(p1, d1);
            oor_v = _mm256_or_si256(oor_v, _mm256_or_si256(v0, v1));
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(v0, v1), 0xD8);
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, packed);
            i += 16;
        }

        while i + 8 <= n {
            let p0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(i) as *const __m128i));
            let z0 = _mm256_loadu_si256(z_ptr.add(i) as *const __m256i);
            let d0 = _mm256_xor_si256(
                _mm256_srli_epi32(z0, 1),
                _mm256_sub_epi32(zero, _mm256_and_si256(z0, ones)),
            );
            let v0 = _mm256_add_epi32(p0, d0);
            oor_v = _mm256_or_si256(oor_v, v0);
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(v0, v0), 0xD8);
            _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, _mm256_castsi256_si128(packed));
            i += 8;
        }

        let o128 = _mm_or_si128(_mm256_castsi256_si128(oor_v), _mm256_extracti128_si256(oor_v, 1));
        let o64 = _mm_or_si128(o128, _mm_srli_si128(o128, 8));
        let o32 = _mm_or_si128(o64, _mm_srli_si128(o64, 4));
        let mut oor_s = *oor | _mm_cvtsi128_si32(o32);

        while i < n {
            let v = *p_ptr.add(i) as i32 + zigzag_decode(*z_ptr.add(i));
            oor_s |= v;
            *d_ptr.add(i) = v as u16;
            i += 1;
        }
        *oor = oor_s;
    }

    #[inline(never)]
    pub(super) unsafe fn temporal_add_u16_sse2(
        prev: &[u16],
        zz: &[u32],
        dst: &mut [u16],
        oor: &mut i32,
    ) {
        let n = zz.len();
        debug_assert_eq!(n, prev.len());
        debug_assert_eq!(n, dst.len());
        let zero = _mm_setzero_si128();
        let ones = _mm_set1_epi32(1);
        let bias32 = _mm_set1_epi32(0x8000);
        let sign16 = _mm_set1_epi16(i16::MIN);
        let mut oor_v = _mm_setzero_si128();
        let mut i = 0usize;
        let p_ptr = prev.as_ptr();
        let z_ptr = zz.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 8 <= n {
            let p16 = _mm_loadu_si128(p_ptr.add(i) as *const __m128i);
            let p0 = _mm_unpacklo_epi16(p16, zero);
            let p1 = _mm_unpackhi_epi16(p16, zero);
            let z0 = _mm_loadu_si128(z_ptr.add(i) as *const __m128i);
            let z1 = _mm_loadu_si128(z_ptr.add(i + 4) as *const __m128i);
            let d0 = _mm_xor_si128(
                _mm_srli_epi32(z0, 1),
                _mm_sub_epi32(zero, _mm_and_si128(z0, ones)),
            );
            let d1 = _mm_xor_si128(
                _mm_srli_epi32(z1, 1),
                _mm_sub_epi32(zero, _mm_and_si128(z1, ones)),
            );
            let v0 = _mm_add_epi32(p0, d0);
            let v1 = _mm_add_epi32(p1, d1);
            oor_v = _mm_or_si128(oor_v, _mm_or_si128(v0, v1));
            let packed = _mm_xor_si128(
                _mm_packs_epi32(_mm_sub_epi32(v0, bias32), _mm_sub_epi32(v1, bias32)),
                sign16,
            );
            _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, packed);
            i += 8;
        }

        let o64 = _mm_or_si128(oor_v, _mm_srli_si128(oor_v, 8));
        let o32 = _mm_or_si128(o64, _mm_srli_si128(o64, 4));
        let mut oor_s = *oor | _mm_cvtsi128_si32(o32);

        while i < n {
            let v = *p_ptr.add(i) as i32 + zigzag_decode(*z_ptr.add(i));
            oor_s |= v;
            *d_ptr.add(i) = v as u16;
            i += 1;
        }
        *oor = oor_s;
    }

    // -------------------------------------------------------------------------
    // P-frame & Intra horizontal-delta encode SIMD kernels
    // -------------------------------------------------------------------------

    #[inline]
    pub(super) fn pframe_row_sar(cur: &[u16], prev: &[u16], prev_row_first: i32) -> (u64, u64) {
        if has_avx2() {
            unsafe { pframe_row_sar_avx2(cur, prev, prev_row_first) }
        } else {
            unsafe { pframe_row_sar_sse2(cur, prev, prev_row_first) }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn pframe_row_sar_avx2(
        cur: &[u16],
        prev: &[u16],
        prev_row_first: i32,
    ) -> (u64, u64) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        if width == 0 {
            return (0, 0);
        }
        let c0 = *cur.get_unchecked(0) as i32;
        let mut sar_i = (c0 - prev_row_first).unsigned_abs() as u64;
        let mut sar_t = (c0 - *prev.get_unchecked(0) as i32).unsigned_abs() as u64;

        let mask_lo16 = _mm256_set1_epi32(0x0000_FFFF);
        let c_ptr = cur.as_ptr();
        let p_ptr = prev.as_ptr();
        let mut c = 1usize;

        while c + 16 <= width {
            // Flush every 1024 iterations (16,384 px) to guarantee zero u32 overflow.
            let chunk_end = (c + 16384).min(width - ((width - c) & 15));
            let mut acc_i = _mm256_setzero_si256();
            let mut acc_t = _mm256_setzero_si256();
            while c < chunk_end {
                let x = _mm256_loadu_si256(c_ptr.add(c) as *const __m256i);
                let l = _mm256_loadu_si256(c_ptr.add(c - 1) as *const __m256i);
                let p = _mm256_loadu_si256(p_ptr.add(c) as *const __m256i);
                let di = _mm256_or_si256(_mm256_subs_epu16(x, l), _mm256_subs_epu16(l, x));
                let dt = _mm256_or_si256(_mm256_subs_epu16(x, p), _mm256_subs_epu16(p, x));
                acc_i = _mm256_add_epi32(acc_i, _mm256_and_si256(di, mask_lo16));
                acc_i = _mm256_add_epi32(acc_i, _mm256_srli_epi32(di, 16));
                acc_t = _mm256_add_epi32(acc_t, _mm256_and_si256(dt, mask_lo16));
                acc_t = _mm256_add_epi32(acc_t, _mm256_srli_epi32(dt, 16));
                c += 16;
            }
            let mut bi = [0u32; 8];
            let mut bt = [0u32; 8];
            _mm256_storeu_si256(bi.as_mut_ptr() as *mut __m256i, acc_i);
            _mm256_storeu_si256(bt.as_mut_ptr() as *mut __m256i, acc_t);
            for k in 0..8 {
                sar_i += bi[k] as u64;
                sar_t += bt[k] as u64;
            }
        }

        while c < width {
            let x = *c_ptr.add(c) as i32;
            let l = *c_ptr.add(c - 1) as i32;
            let p = *p_ptr.add(c) as i32;
            sar_i += (x - l).unsigned_abs() as u64;
            sar_t += (x - p).unsigned_abs() as u64;
            c += 1;
        }
        (sar_i, sar_t)
    }

    #[inline(never)]
    pub(super) unsafe fn pframe_row_sar_sse2(
        cur: &[u16],
        prev: &[u16],
        prev_row_first: i32,
    ) -> (u64, u64) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        if width == 0 {
            return (0, 0);
        }
        let c0 = *cur.get_unchecked(0) as i32;
        let mut sar_i = (c0 - prev_row_first).unsigned_abs() as u64;
        let mut sar_t = (c0 - *prev.get_unchecked(0) as i32).unsigned_abs() as u64;

        let mask_lo16 = _mm_set1_epi32(0x0000_FFFF);
        let c_ptr = cur.as_ptr();
        let p_ptr = prev.as_ptr();
        let mut c = 1usize;

        while c + 8 <= width {
            let chunk_end = (c + 8192).min(width - ((width - c) & 7));
            let mut acc_i = _mm_setzero_si128();
            let mut acc_t = _mm_setzero_si128();
            while c < chunk_end {
                let x = _mm_loadu_si128(c_ptr.add(c) as *const __m128i);
                let l = _mm_loadu_si128(c_ptr.add(c - 1) as *const __m128i);
                let p = _mm_loadu_si128(p_ptr.add(c) as *const __m128i);
                let di = _mm_or_si128(_mm_subs_epu16(x, l), _mm_subs_epu16(l, x));
                let dt = _mm_or_si128(_mm_subs_epu16(x, p), _mm_subs_epu16(p, x));
                acc_i = _mm_add_epi32(acc_i, _mm_and_si128(di, mask_lo16));
                acc_i = _mm_add_epi32(acc_i, _mm_srli_epi32(di, 16));
                acc_t = _mm_add_epi32(acc_t, _mm_and_si128(dt, mask_lo16));
                acc_t = _mm_add_epi32(acc_t, _mm_srli_epi32(dt, 16));
                c += 8;
            }
            let mut bi = [0u32; 4];
            let mut bt = [0u32; 4];
            _mm_storeu_si128(bi.as_mut_ptr() as *mut __m128i, acc_i);
            _mm_storeu_si128(bt.as_mut_ptr() as *mut __m128i, acc_t);
            for k in 0..4 {
                sar_i += bi[k] as u64;
                sar_t += bt[k] as u64;
            }
        }

        while c < width {
            let x = *c_ptr.add(c) as i32;
            let l = *c_ptr.add(c - 1) as i32;
            let p = *p_ptr.add(c) as i32;
            sar_i += (x - l).unsigned_abs() as u64;
            sar_t += (x - p).unsigned_abs() as u64;
            c += 1;
        }
        (sar_i, sar_t)
    }

    #[inline]
    pub(super) fn emit_horiz_row(cur: &[u16], prev_row_first: i32, out: &mut Vec<u32>) {
        if has_avx2() {
            unsafe { emit_horiz_row_avx2(cur, prev_row_first, out) };
        } else {
            unsafe { emit_horiz_row_sse2(cur, prev_row_first, out) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn emit_horiz_row_avx2(cur: &[u16], prev_row_first: i32, out: &mut Vec<u32>) {
        let width = cur.len();
        if width == 0 {
            return;
        }
        let base = out.len();
        out.reserve(width);
        let dst = out.as_mut_ptr().add(base);
        let src = cur.as_ptr();
        *dst = zigzag_encode(*src as i32 - prev_row_first);
        let mut c = 1usize;
        while c + 16 <= width {
            let x0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(src.add(c) as *const __m128i));
            let l0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(src.add(c - 1) as *const __m128i));
            let d0 = _mm256_sub_epi32(x0, l0);
            let z0 = _mm256_xor_si256(_mm256_slli_epi32(d0, 1), _mm256_srai_epi32(d0, 31));
            _mm256_storeu_si256(dst.add(c) as *mut __m256i, z0);

            let x1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(src.add(c + 8) as *const __m128i));
            let l1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(src.add(c + 7) as *const __m128i));
            let d1 = _mm256_sub_epi32(x1, l1);
            let z1 = _mm256_xor_si256(_mm256_slli_epi32(d1, 1), _mm256_srai_epi32(d1, 31));
            _mm256_storeu_si256(dst.add(c + 8) as *mut __m256i, z1);
            c += 16;
        }
        while c + 8 <= width {
            let x0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(src.add(c) as *const __m128i));
            let l0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(src.add(c - 1) as *const __m128i));
            let d0 = _mm256_sub_epi32(x0, l0);
            let z0 = _mm256_xor_si256(_mm256_slli_epi32(d0, 1), _mm256_srai_epi32(d0, 31));
            _mm256_storeu_si256(dst.add(c) as *mut __m256i, z0);
            c += 8;
        }
        while c < width {
            *dst.add(c) = zigzag_encode(*src.add(c) as i32 - *src.add(c - 1) as i32);
            c += 1;
        }
        out.set_len(base + width);
    }

    #[inline(never)]
    pub(super) unsafe fn emit_horiz_row_sse2(cur: &[u16], prev_row_first: i32, out: &mut Vec<u32>) {
        let width = cur.len();
        if width == 0 {
            return;
        }
        let base = out.len();
        out.reserve(width);
        let dst = out.as_mut_ptr().add(base);
        let src = cur.as_ptr();
        let zero = _mm_setzero_si128();
        *dst = zigzag_encode(*src as i32 - prev_row_first);
        let mut c = 1usize;
        while c + 8 <= width {
            let x16 = _mm_loadu_si128(src.add(c) as *const __m128i);
            let l16 = _mm_loadu_si128(src.add(c - 1) as *const __m128i);
            let d0 = _mm_sub_epi32(_mm_unpacklo_epi16(x16, zero), _mm_unpacklo_epi16(l16, zero));
            let d1 = _mm_sub_epi32(_mm_unpackhi_epi16(x16, zero), _mm_unpackhi_epi16(l16, zero));
            let z0 = _mm_xor_si128(_mm_slli_epi32(d0, 1), _mm_srai_epi32(d0, 31));
            let z1 = _mm_xor_si128(_mm_slli_epi32(d1, 1), _mm_srai_epi32(d1, 31));
            _mm_storeu_si128(dst.add(c) as *mut __m128i, z0);
            _mm_storeu_si128(dst.add(c + 4) as *mut __m128i, z1);
            c += 8;
        }
        while c < width {
            *dst.add(c) = zigzag_encode(*src.add(c) as i32 - *src.add(c - 1) as i32);
            c += 1;
        }
        out.set_len(base + width);
    }

    #[inline]
    pub(super) fn emit_temporal_row(cur: &[u16], prev: &[u16], out: &mut Vec<u32>) {
        if has_avx2() {
            unsafe { emit_temporal_row_avx2(cur, prev, out) };
        } else {
            unsafe { emit_temporal_row_sse2(cur, prev, out) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn emit_temporal_row_avx2(cur: &[u16], prev: &[u16], out: &mut Vec<u32>) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        let base = out.len();
        out.reserve(width);
        let dst = out.as_mut_ptr().add(base);
        let c_ptr = cur.as_ptr();
        let p_ptr = prev.as_ptr();
        let mut c = 0usize;
        while c + 16 <= width {
            let x0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(c_ptr.add(c) as *const __m128i));
            let p0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(c) as *const __m128i));
            let d0 = _mm256_sub_epi32(x0, p0);
            let z0 = _mm256_xor_si256(_mm256_slli_epi32(d0, 1), _mm256_srai_epi32(d0, 31));
            _mm256_storeu_si256(dst.add(c) as *mut __m256i, z0);

            let x1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(c_ptr.add(c + 8) as *const __m128i));
            let p1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(c + 8) as *const __m128i));
            let d1 = _mm256_sub_epi32(x1, p1);
            let z1 = _mm256_xor_si256(_mm256_slli_epi32(d1, 1), _mm256_srai_epi32(d1, 31));
            _mm256_storeu_si256(dst.add(c + 8) as *mut __m256i, z1);
            c += 16;
        }
        while c + 8 <= width {
            let x0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(c_ptr.add(c) as *const __m128i));
            let p0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(c) as *const __m128i));
            let d0 = _mm256_sub_epi32(x0, p0);
            let z0 = _mm256_xor_si256(_mm256_slli_epi32(d0, 1), _mm256_srai_epi32(d0, 31));
            _mm256_storeu_si256(dst.add(c) as *mut __m256i, z0);
            c += 8;
        }
        while c < width {
            *dst.add(c) = zigzag_encode(*c_ptr.add(c) as i32 - *p_ptr.add(c) as i32);
            c += 1;
        }
        out.set_len(base + width);
    }

    #[inline(never)]
    pub(super) unsafe fn emit_temporal_row_sse2(cur: &[u16], prev: &[u16], out: &mut Vec<u32>) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        let base = out.len();
        out.reserve(width);
        let dst = out.as_mut_ptr().add(base);
        let c_ptr = cur.as_ptr();
        let p_ptr = prev.as_ptr();
        let zero = _mm_setzero_si128();
        let mut c = 0usize;
        while c + 8 <= width {
            let x16 = _mm_loadu_si128(c_ptr.add(c) as *const __m128i);
            let p16 = _mm_loadu_si128(p_ptr.add(c) as *const __m128i);
            let d0 = _mm_sub_epi32(_mm_unpacklo_epi16(x16, zero), _mm_unpacklo_epi16(p16, zero));
            let d1 = _mm_sub_epi32(_mm_unpackhi_epi16(x16, zero), _mm_unpackhi_epi16(p16, zero));
            let z0 = _mm_xor_si128(_mm_slli_epi32(d0, 1), _mm_srai_epi32(d0, 31));
            let z1 = _mm_xor_si128(_mm_slli_epi32(d1, 1), _mm_srai_epi32(d1, 31));
            _mm_storeu_si128(dst.add(c) as *mut __m128i, z0);
            _mm_storeu_si128(dst.add(c + 4) as *mut __m128i, z1);
            c += 8;
        }
        while c < width {
            *dst.add(c) = zigzag_encode(*c_ptr.add(c) as i32 - *p_ptr.add(c) as i32);
            c += 1;
        }
        out.set_len(base + width);
    }

    // -------------------------------------------------------------------------
    // MED_2D Encode SIMD kernels (zero serial dependency across columns!)
    // -------------------------------------------------------------------------

    #[inline]
    pub(super) fn emit_med2d_unmasked_row(cur: &[u16], prev: &[u16], out: &mut Vec<u32>) {
        if has_avx2() {
            unsafe { emit_med2d_unmasked_row_avx2(cur, prev, out) };
        } else {
            unsafe { emit_med2d_unmasked_row_sse2(cur, prev, out) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn emit_med2d_unmasked_row_avx2(
        cur: &[u16],
        prev: &[u16],
        out: &mut Vec<u32>,
    ) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        if width == 0 {
            return;
        }
        let base = out.len();
        out.reserve(width);
        let dst = out.as_mut_ptr().add(base);
        let c_ptr = cur.as_ptr();
        let p_ptr = prev.as_ptr();

        *dst = zigzag_encode(*c_ptr as i32 - *p_ptr as i32);
        let sign16 = _mm256_set1_epi16(i16::MIN);
        let mut c = 1usize;

        while c + 16 <= width {
            let x16 = _mm256_loadu_si256(c_ptr.add(c) as *const __m256i);
            let a_s = _mm256_xor_si256(_mm256_loadu_si256(c_ptr.add(c - 1) as *const __m256i), sign16);
            let b_s = _mm256_xor_si256(_mm256_loadu_si256(p_ptr.add(c) as *const __m256i), sign16);
            let c_s = _mm256_xor_si256(_mm256_loadu_si256(p_ptr.add(c - 1) as *const __m256i), sign16);

            let lo = _mm256_min_epi16(a_s, b_s);
            let hi = _mm256_max_epi16(a_s, b_s);
            let clamped = _mm256_min_epi16(_mm256_max_epi16(c_s, lo), hi);
            let pred = _mm256_xor_si256(_mm256_sub_epi16(_mm256_add_epi16(a_s, b_s), clamped), sign16);

            let x_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(x16));
            let p_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(pred));
            let d_lo = _mm256_sub_epi32(x_lo, p_lo);
            let z_lo = _mm256_xor_si256(_mm256_slli_epi32(d_lo, 1), _mm256_srai_epi32(d_lo, 31));
            _mm256_storeu_si256(dst.add(c) as *mut __m256i, z_lo);

            let x_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(x16, 1));
            let p_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(pred, 1));
            let d_hi = _mm256_sub_epi32(x_hi, p_hi);
            let z_hi = _mm256_xor_si256(_mm256_slli_epi32(d_hi, 1), _mm256_srai_epi32(d_hi, 31));
            _mm256_storeu_si256(dst.add(c + 8) as *mut __m256i, z_hi);
            c += 16;
        }

        while c + 8 <= width {
            let x = _mm256_cvtepu16_epi32(_mm_loadu_si128(c_ptr.add(c) as *const __m128i));
            let a = _mm256_cvtepu16_epi32(_mm_loadu_si128(c_ptr.add(c - 1) as *const __m128i));
            let b = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(c) as *const __m128i));
            let cv = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(c - 1) as *const __m128i));
            let lo = _mm256_min_epi32(a, b);
            let hi = _mm256_max_epi32(a, b);
            let clamped = _mm256_min_epi32(_mm256_max_epi32(cv, lo), hi);
            let pred = _mm256_sub_epi32(_mm256_add_epi32(a, b), clamped);
            let d = _mm256_sub_epi32(x, pred);
            let z = _mm256_xor_si256(_mm256_slli_epi32(d, 1), _mm256_srai_epi32(d, 31));
            _mm256_storeu_si256(dst.add(c) as *mut __m256i, z);
            c += 8;
        }

        while c < width {
            let a = *c_ptr.add(c - 1) as i32;
            let b = *p_ptr.add(c) as i32;
            let cv = *p_ptr.add(c - 1) as i32;
            let x = *c_ptr.add(c) as i32;
            *dst.add(c) = zigzag_encode(x - med2d(a, b, cv));
            c += 1;
        }
        out.set_len(base + width);
    }

    #[inline(never)]
    pub(super) unsafe fn emit_med2d_unmasked_row_sse2(
        cur: &[u16],
        prev: &[u16],
        out: &mut Vec<u32>,
    ) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        if width == 0 {
            return;
        }
        let base = out.len();
        out.reserve(width);
        let dst = out.as_mut_ptr().add(base);
        let c_ptr = cur.as_ptr();
        let p_ptr = prev.as_ptr();

        *dst = zigzag_encode(*c_ptr as i32 - *p_ptr as i32);
        let sign16 = _mm_set1_epi16(i16::MIN);
        let zero = _mm_setzero_si128();
        let mut c = 1usize;

        while c + 8 <= width {
            let x16 = _mm_loadu_si128(c_ptr.add(c) as *const __m128i);
            let a_s = _mm_xor_si128(_mm_loadu_si128(c_ptr.add(c - 1) as *const __m128i), sign16);
            let b_s = _mm_xor_si128(_mm_loadu_si128(p_ptr.add(c) as *const __m128i), sign16);
            let c_s = _mm_xor_si128(_mm_loadu_si128(p_ptr.add(c - 1) as *const __m128i), sign16);

            let lo = _mm_min_epi16(a_s, b_s);
            let hi = _mm_max_epi16(a_s, b_s);
            let clamped = _mm_min_epi16(_mm_max_epi16(c_s, lo), hi);
            let pred = _mm_xor_si128(_mm_sub_epi16(_mm_add_epi16(a_s, b_s), clamped), sign16);

            let d0 = _mm_sub_epi32(_mm_unpacklo_epi16(x16, zero), _mm_unpacklo_epi16(pred, zero));
            let d1 = _mm_sub_epi32(_mm_unpackhi_epi16(x16, zero), _mm_unpackhi_epi16(pred, zero));
            let z0 = _mm_xor_si128(_mm_slli_epi32(d0, 1), _mm_srai_epi32(d0, 31));
            let z1 = _mm_xor_si128(_mm_slli_epi32(d1, 1), _mm_srai_epi32(d1, 31));
            _mm_storeu_si128(dst.add(c) as *mut __m128i, z0);
            _mm_storeu_si128(dst.add(c + 4) as *mut __m128i, z1);
            c += 8;
        }

        while c < width {
            let a = *c_ptr.add(c - 1) as i32;
            let b = *p_ptr.add(c) as i32;
            let cv = *p_ptr.add(c - 1) as i32;
            let x = *c_ptr.add(c) as i32;
            *dst.add(c) = zigzag_encode(x - med2d(a, b, cv));
            c += 1;
        }
        out.set_len(base + width);
    }

    #[inline(always)]
    unsafe fn expand_u8_mask_to_i16x8_sse2(bits: u8) -> __m128i {
        let bit_masks = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128);
        let bcast = _mm_set1_epi16(bits as i16);
        _mm_cmpeq_epi16(_mm_and_si128(bcast, bit_masks), bit_masks)
    }

    #[inline(always)]
    unsafe fn blend_sse2(a: __m128i, b: __m128i, mask: __m128i) -> __m128i {
        _mm_or_si128(_mm_and_si128(mask, b), _mm_andnot_si128(mask, a))
    }

    /// Vectorized masked MED_2D encode for row `r > 0` with `(width & 7) == 0`.
    #[inline]
    pub(super) fn emit_med2d_masked_row(
        cur: &[u16],
        prev: &[u16],
        cur_m: &[u8],
        prev_m: &[u8],
        prev_row_first: &mut i32,
        out: &mut Vec<u32>,
    ) {
        if has_avx2() {
            unsafe { emit_med2d_masked_row_avx2(cur, prev, cur_m, prev_m, prev_row_first, out) };
        } else {
            unsafe { emit_med2d_masked_row_sse2(cur, prev, cur_m, prev_m, prev_row_first, out) };
        }
    }

    // 4 KiB PSHUFB table: expands `cnt = mb.count_ones()` packed i16s into their
    // bit positions in `mb`, filling 0-bit lanes with 0x80 (PSHUFB zero).
    const fn build_expand_shuf_i16() -> [[u8; 16]; 256] {
        let mut tbl = [[0x80u8; 16]; 256];
        let mut mb = 0usize;
        while mb < 256 {
            let mut src = 0u8;
            let mut bit = 0usize;
            while bit < 8 {
                if ((mb >> bit) & 1) != 0 {
                    tbl[mb][bit * 2] = src * 2;
                    tbl[mb][bit * 2 + 1] = src * 2 + 1;
                    src += 1;
                }
                bit += 1;
            }
            mb += 1;
        }
        tbl
    }

    static EXPAND_SHUF_I16: [[u8; 16]; 256] = build_expand_shuf_i16();

    // 8 KiB VPERMD table: compresses set-bit lanes of `mb` into contiguous prefix `[0..popcnt(mb)]`.
    const fn build_compress_perm_u32() -> [[i32; 8]; 256] {
        let mut tbl = [[0i32; 8]; 256];
        let mut mb = 0usize;
        while mb < 256 {
            let mut dst = 0usize;
            let mut bit = 0usize;
            while bit < 8 {
                if ((mb >> bit) & 1) != 0 {
                    tbl[mb][dst] = bit as i32;
                    dst += 1;
                }
                bit += 1;
            }
            mb += 1;
        }
        tbl
    }

    static COMPRESS_PERM_U32: [[i32; 8]; 256] = build_compress_perm_u32();

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn emit_med2d_masked_row_avx2(
        cur: &[u16],
        prev: &[u16],
        cur_m: &[u8],
        prev_m: &[u8],
        prev_row_first: &mut i32,
        out: &mut Vec<u32>,
    ) {
        let width = cur.len();
        let n_bytes = width >> 3;
        // +8 slack allows branchless 32-byte compress-stores on mixed bytes.
        out.reserve(width + 8);
        let mut last_valid = *prev_row_first;
        let mut saw_first = false;
        let c_ptr = cur.as_ptr();
        let p_ptr = prev.as_ptr();
        let sign16 = _mm_set1_epi16(i16::MIN);
        let sign16_256 = _mm256_set1_epi16(i16::MIN);
        let mut cb = 0usize;

        while cb < n_bytes {
            let mb = *cur_m.get_unchecked(cb);
            if mb == 0 {
                cb += 1;
                continue;
            }
            let pmb = *prev_m.get_unchecked(cb);
            let c_base = cb << 3;
            let a_in = if cb > 0 { (*cur_m.get_unchecked(cb - 1) >> 7) & 1 } else { 0 };
            let c_in = if cb > 0 { (*prev_m.get_unchecked(cb - 1) >> 7) & 1 } else { 0 };

            // 16-pixel all-valid run (2 consecutive 0xFF mask bytes)
            if cb > 0
                && cb + 1 < n_bytes
                && mb == 0xFF
                && pmb == 0xFF
                && a_in != 0
                && c_in != 0
                && *cur_m.get_unchecked(cb + 1) == 0xFF
                && *prev_m.get_unchecked(cb + 1) == 0xFF
            {
                let x16 = _mm256_loadu_si256(c_ptr.add(c_base) as *const __m256i);
                let a_s = _mm256_xor_si256(
                    _mm256_loadu_si256(c_ptr.add(c_base - 1) as *const __m256i),
                    sign16_256,
                );
                let b_s = _mm256_xor_si256(
                    _mm256_loadu_si256(p_ptr.add(c_base) as *const __m256i),
                    sign16_256,
                );
                let c_s = _mm256_xor_si256(
                    _mm256_loadu_si256(p_ptr.add(c_base - 1) as *const __m256i),
                    sign16_256,
                );
                let lo = _mm256_min_epi16(a_s, b_s);
                let hi = _mm256_max_epi16(a_s, b_s);
                let clamped = _mm256_min_epi16(_mm256_max_epi16(c_s, lo), hi);
                let pred = _mm256_xor_si256(
                    _mm256_sub_epi16(_mm256_add_epi16(a_s, b_s), clamped),
                    sign16_256,
                );
                let base = out.len();
                let dst = out.as_mut_ptr().add(base);
                let x_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(x16));
                let p_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(pred));
                let d_lo = _mm256_sub_epi32(x_lo, p_lo);
                let z_lo = _mm256_xor_si256(_mm256_slli_epi32(d_lo, 1), _mm256_srai_epi32(d_lo, 31));
                _mm256_storeu_si256(dst as *mut __m256i, z_lo);

                let x_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(x16, 1));
                let p_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(pred, 1));
                let d_hi = _mm256_sub_epi32(x_hi, p_hi);
                let z_hi = _mm256_xor_si256(_mm256_slli_epi32(d_hi, 1), _mm256_srai_epi32(d_hi, 31));
                _mm256_storeu_si256(dst.add(8) as *mut __m256i, z_hi);
                out.set_len(base + 16);

                if !saw_first {
                    *prev_row_first = *c_ptr.add(c_base) as i32;
                    saw_first = true;
                }
                last_valid = *c_ptr.add(c_base + 15) as i32;
                cb += 2;
                continue;
            }

            // 8-pixel all-valid fast path
            if cb > 0 && mb == 0xFF && pmb == 0xFF && a_in != 0 && c_in != 0 {
                let x = _mm256_cvtepu16_epi32(_mm_loadu_si128(c_ptr.add(c_base) as *const __m128i));
                let a = _mm256_cvtepu16_epi32(_mm_loadu_si128(c_ptr.add(c_base - 1) as *const __m128i));
                let b = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(c_base) as *const __m128i));
                let cv = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(c_base - 1) as *const __m128i));
                let lo = _mm256_min_epi32(a, b);
                let hi = _mm256_max_epi32(a, b);
                let clamped = _mm256_min_epi32(_mm256_max_epi32(cv, lo), hi);
                let pred = _mm256_sub_epi32(_mm256_add_epi32(a, b), clamped);
                let d = _mm256_sub_epi32(x, pred);
                let z = _mm256_xor_si256(_mm256_slli_epi32(d, 1), _mm256_srai_epi32(d, 31));
                let base = out.len();
                _mm256_storeu_si256(out.as_mut_ptr().add(base) as *mut __m256i, z);
                out.set_len(base + 8);
                if !saw_first {
                    *prev_row_first = *c_ptr.add(c_base) as i32;
                    saw_first = true;
                }
                last_valid = *c_ptr.add(c_base + 7) as i32;
                cb += 1;
                continue;
            }

            // Branchless SIMD 8-px mixed path when no pixel needs `last_valid`
            let a_ok_8 = (mb << 1) | a_in;
            let b_ok_8 = pmb;
            let c_ok_8 = (pmb << 1) | c_in;
            let needs_lv = mb & !(a_ok_8 | b_ok_8 | c_ok_8);
            if cb > 0 && needs_lv == 0 {
                let x16 = _mm_loadu_si128(c_ptr.add(c_base) as *const __m128i);
                let a_s = _mm_xor_si128(_mm_loadu_si128(c_ptr.add(c_base - 1) as *const __m128i), sign16);
                let b_s = _mm_xor_si128(_mm_loadu_si128(p_ptr.add(c_base) as *const __m128i), sign16);
                let c_s = _mm_xor_si128(_mm_loadu_si128(p_ptr.add(c_base - 1) as *const __m128i), sign16);

                let lo = _mm_min_epi16(a_s, b_s);
                let hi = _mm_max_epi16(a_s, b_s);
                let med = _mm_sub_epi16(
                    _mm_add_epi16(a_s, b_s),
                    _mm_min_epi16(_mm_max_epi16(c_s, lo), hi),
                );
                let avg = _mm_add_epi16(
                    _mm_and_si128(a_s, b_s),
                    _mm_srai_epi16(_mm_xor_si128(a_s, b_s), 1),
                );

                let m_a = expand_u8_mask_to_i16x8_sse2(a_ok_8);
                let m_b = expand_u8_mask_to_i16x8_sse2(b_ok_8);
                let m_c = expand_u8_mask_to_i16x8_sse2(c_ok_8);
                let m_ab = _mm_and_si128(m_a, m_b);
                let m_abc = _mm_and_si128(m_ab, m_c);

                let one_or_c = _mm_blendv_epi8(_mm_blendv_epi8(c_s, b_s, m_b), a_s, m_a);
                let fb = _mm_blendv_epi8(one_or_c, avg, m_ab);
                let pred = _mm_xor_si128(_mm_blendv_epi8(fb, med, m_abc), sign16);

                let d = _mm256_sub_epi32(_mm256_cvtepu16_epi32(x16), _mm256_cvtepu16_epi32(pred));
                let z = _mm256_xor_si256(_mm256_slli_epi32(d, 1), _mm256_srai_epi32(d, 31));

                let base = out.len();
                let dst = out.as_mut_ptr().add(base);
                if mb == 0xFF {
                    _mm256_storeu_si256(dst as *mut __m256i, z);
                    out.set_len(base + 8);
                } else {
                    let perm = _mm256_loadu_si256(
                        COMPRESS_PERM_U32.get_unchecked(mb as usize).as_ptr() as *const __m256i,
                    );
                    let packed = _mm256_permutevar8x32_epi32(z, perm);
                    _mm256_storeu_si256(dst as *mut __m256i, packed);
                    out.set_len(base + mb.count_ones() as usize);
                }
                if !saw_first {
                    *prev_row_first = *c_ptr.add(c_base + mb.trailing_zeros() as usize) as i32;
                    saw_first = true;
                }
                let hi_bit = 7 - mb.leading_zeros() as usize;
                last_valid = *c_ptr.add(c_base + hi_bit) as i32;
                cb += 1;
                continue;
            }

            // Scalar fallback for cb == 0 or isolated pixels needing `last_valid`
            let mut a_ok = a_in != 0;
            let mut c_ok = c_in != 0;
            let mut left = if a_ok { *c_ptr.add(c_base - 1) as i32 } else { 0 };
            let mut up_left = if c_ok { *p_ptr.add(c_base - 1) as i32 } else { 0 };
            for bit in 0..8 {
                let cur_valid = ((mb >> bit) & 1) != 0;
                let b_ok = ((pmb >> bit) & 1) != 0;
                let up = *p_ptr.add(c_base + bit) as i32;
                if cur_valid {
                    let x = *c_ptr.add(c_base + bit) as i32;
                    let pred = if a_ok && b_ok && c_ok {
                        med2d(left, up, up_left)
                    } else if a_ok && b_ok {
                        (left + up) >> 1
                    } else if a_ok {
                        left
                    } else if b_ok {
                        up
                    } else if c_ok {
                        up_left
                    } else {
                        last_valid
                    };
                    out.push(zigzag_encode(x - pred));
                    if !saw_first {
                        *prev_row_first = x;
                        saw_first = true;
                    }
                    last_valid = x;
                    left = x;
                }
                a_ok = cur_valid;
                c_ok = b_ok;
                up_left = up;
            }
            cb += 1;
        }
    }

    #[inline(never)]
    pub(super) unsafe fn emit_med2d_masked_row_sse2(
        cur: &[u16],
        prev: &[u16],
        cur_m: &[u8],
        prev_m: &[u8],
        prev_row_first: &mut i32,
        out: &mut Vec<u32>,
    ) {
        let width = cur.len();
        let n_bytes = width >> 3;
        out.reserve(width);
        let mut last_valid = *prev_row_first;
        let mut saw_first = false;
        let c_ptr = cur.as_ptr();
        let p_ptr = prev.as_ptr();
        let sign16 = _mm_set1_epi16(i16::MIN);
        let zero128 = _mm_setzero_si128();

        for cb in 0..n_bytes {
            let mb = *cur_m.get_unchecked(cb);
            if mb == 0 {
                continue;
            }
            let pmb = *prev_m.get_unchecked(cb);
            let c_base = cb << 3;
            let a_in = if cb > 0 { (*cur_m.get_unchecked(cb - 1) >> 7) & 1 } else { 0 };
            let c_in = if cb > 0 { (*prev_m.get_unchecked(cb - 1) >> 7) & 1 } else { 0 };

            if cb > 0 && mb == 0xFF && pmb == 0xFF && a_in != 0 && c_in != 0 {
                let x16 = _mm_loadu_si128(c_ptr.add(c_base) as *const __m128i);
                let a_s = _mm_xor_si128(_mm_loadu_si128(c_ptr.add(c_base - 1) as *const __m128i), sign16);
                let b_s = _mm_xor_si128(_mm_loadu_si128(p_ptr.add(c_base) as *const __m128i), sign16);
                let c_s = _mm_xor_si128(_mm_loadu_si128(p_ptr.add(c_base - 1) as *const __m128i), sign16);
                let lo = _mm_min_epi16(a_s, b_s);
                let hi = _mm_max_epi16(a_s, b_s);
                let clamped = _mm_min_epi16(_mm_max_epi16(c_s, lo), hi);
                let pred = _mm_xor_si128(_mm_sub_epi16(_mm_add_epi16(a_s, b_s), clamped), sign16);
                let d0 = _mm_sub_epi32(_mm_unpacklo_epi16(x16, zero128), _mm_unpacklo_epi16(pred, zero128));
                let d1 = _mm_sub_epi32(_mm_unpackhi_epi16(x16, zero128), _mm_unpackhi_epi16(pred, zero128));
                let z0 = _mm_xor_si128(_mm_slli_epi32(d0, 1), _mm_srai_epi32(d0, 31));
                let z1 = _mm_xor_si128(_mm_slli_epi32(d1, 1), _mm_srai_epi32(d1, 31));
                let base = out.len();
                let dst = out.as_mut_ptr().add(base);
                _mm_storeu_si128(dst as *mut __m128i, z0);
                _mm_storeu_si128(dst.add(4) as *mut __m128i, z1);
                out.set_len(base + 8);
                if !saw_first {
                    *prev_row_first = *c_ptr.add(c_base) as i32;
                    saw_first = true;
                }
                last_valid = *c_ptr.add(c_base + 7) as i32;
                continue;
            }

            let a_ok_8 = (mb << 1) | a_in;
            let b_ok_8 = pmb;
            let c_ok_8 = (pmb << 1) | c_in;
            let needs_lv = mb & !(a_ok_8 | b_ok_8 | c_ok_8);
            if cb > 0 && needs_lv == 0 {
                let x16 = _mm_loadu_si128(c_ptr.add(c_base) as *const __m128i);
                let a_s = _mm_xor_si128(_mm_loadu_si128(c_ptr.add(c_base - 1) as *const __m128i), sign16);
                let b_s = _mm_xor_si128(_mm_loadu_si128(p_ptr.add(c_base) as *const __m128i), sign16);
                let c_s = _mm_xor_si128(_mm_loadu_si128(p_ptr.add(c_base - 1) as *const __m128i), sign16);

                let lo = _mm_min_epi16(a_s, b_s);
                let hi = _mm_max_epi16(a_s, b_s);
                let med = _mm_sub_epi16(
                    _mm_add_epi16(a_s, b_s),
                    _mm_min_epi16(_mm_max_epi16(c_s, lo), hi),
                );
                let avg = _mm_add_epi16(
                    _mm_and_si128(a_s, b_s),
                    _mm_srai_epi16(_mm_xor_si128(a_s, b_s), 1),
                );

                let m_a = expand_u8_mask_to_i16x8_sse2(a_ok_8);
                let m_b = expand_u8_mask_to_i16x8_sse2(b_ok_8);
                let m_c = expand_u8_mask_to_i16x8_sse2(c_ok_8);
                let m_ab = _mm_and_si128(m_a, m_b);
                let m_abc = _mm_and_si128(m_ab, m_c);

                let one_or_c = blend_sse2(blend_sse2(c_s, b_s, m_b), a_s, m_a);
                let fb = blend_sse2(one_or_c, avg, m_ab);
                let pred = _mm_xor_si128(blend_sse2(fb, med, m_abc), sign16);

                let d0 = _mm_sub_epi32(_mm_unpacklo_epi16(x16, zero128), _mm_unpacklo_epi16(pred, zero128));
                let d1 = _mm_sub_epi32(_mm_unpackhi_epi16(x16, zero128), _mm_unpackhi_epi16(pred, zero128));
                let z0 = _mm_xor_si128(_mm_slli_epi32(d0, 1), _mm_srai_epi32(d0, 31));
                let z1 = _mm_xor_si128(_mm_slli_epi32(d1, 1), _mm_srai_epi32(d1, 31));

                let mut base = out.len();
                let dst = out.as_mut_ptr();
                if mb == 0xFF {
                    _mm_storeu_si128(dst.add(base) as *mut __m128i, z0);
                    _mm_storeu_si128(dst.add(base + 4) as *mut __m128i, z1);
                    out.set_len(base + 8);
                } else {
                    let mut tmp = [0u32; 8];
                    _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, z0);
                    _mm_storeu_si128(tmp.as_mut_ptr().add(4) as *mut __m128i, z1);
                    let mut bits = mb;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        *dst.add(base) = *tmp.get_unchecked(bit);
                        base += 1;
                        bits &= bits - 1;
                    }
                    out.set_len(base);
                }
                if !saw_first {
                    *prev_row_first = *c_ptr.add(c_base + mb.trailing_zeros() as usize) as i32;
                    saw_first = true;
                }
                let hi_bit = 7 - mb.leading_zeros() as usize;
                last_valid = *c_ptr.add(c_base + hi_bit) as i32;
                continue;
            }

            let mut a_ok = a_in != 0;
            let mut c_ok = c_in != 0;
            let mut left = if a_ok { *c_ptr.add(c_base - 1) as i32 } else { 0 };
            let mut up_left = if c_ok { *p_ptr.add(c_base - 1) as i32 } else { 0 };
            for bit in 0..8 {
                let cur_valid = ((mb >> bit) & 1) != 0;
                let b_ok = ((pmb >> bit) & 1) != 0;
                let up = *p_ptr.add(c_base + bit) as i32;
                if cur_valid {
                    let x = *c_ptr.add(c_base + bit) as i32;
                    let pred = if a_ok && b_ok && c_ok {
                        med2d(left, up, up_left)
                    } else if a_ok && b_ok {
                        (left + up) >> 1
                    } else if a_ok {
                        left
                    } else if b_ok {
                        up
                    } else if c_ok {
                        up_left
                    } else {
                        last_valid
                    };
                    out.push(zigzag_encode(x - pred));
                    if !saw_first {
                        *prev_row_first = x;
                        saw_first = true;
                    }
                    last_valid = x;
                    left = x;
                }
                a_ok = cur_valid;
                c_ok = b_ok;
                up_left = up;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Unzigzag u32 -> i16 bulk helpers (detects wide residuals >= 65536)
    // -------------------------------------------------------------------------

    #[target_feature(enable = "avx2")]
    unsafe fn unzigzag_chunk_to_i16_avx2(src: &[u32], dst: &mut [i16]) -> bool {
        let n = src.len();
        debug_assert_eq!(n, dst.len());
        let zero = _mm256_setzero_si256();
        let ones16 = _mm256_set1_epi16(1);
        let mut or_v = _mm256_setzero_si256();
        let mut i = 0usize;
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 16 <= n {
            let z0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            let z1 = _mm256_loadu_si256(s_ptr.add(i + 8) as *const __m256i);
            or_v = _mm256_or_si256(or_v, _mm256_or_si256(z0, z1));
            let u16v = _mm256_permute4x64_epi64(_mm256_packus_epi32(z0, z1), 0xD8);
            let res = _mm256_xor_si256(
                _mm256_srli_epi16(u16v, 1),
                _mm256_sub_epi16(zero, _mm256_and_si256(u16v, ones16)),
            );
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, res);
            i += 16;
        }

        let o128 = _mm_or_si128(_mm256_castsi256_si128(or_v), _mm256_extracti128_si256(or_v, 1));
        let o64 = _mm_or_si128(o128, _mm_srli_si128(o128, 8));
        let o32 = _mm_or_si128(o64, _mm_srli_si128(o64, 4));
        let mut or_s = _mm_cvtsi128_si32(o32) as u32;

        while i < n {
            let z = *s_ptr.add(i);
            or_s |= z;
            *d_ptr.add(i) = zigzag_decode(z) as i16;
            i += 1;
        }
        (or_s & !0xFFFF) == 0
    }

    #[inline(never)]
    unsafe fn unzigzag_chunk_to_i16_sse2(src: &[u32], dst: &mut [i16]) -> bool {
        let n = src.len();
        debug_assert_eq!(n, dst.len());
        let zero = _mm_setzero_si128();
        let ones16 = _mm_set1_epi16(1);
        let bias32 = _mm_set1_epi32(0x8000);
        let sign16 = _mm_set1_epi16(i16::MIN);
        let mut or_v = _mm_setzero_si128();
        let mut i = 0usize;
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 8 <= n {
            let z0 = _mm_loadu_si128(s_ptr.add(i) as *const __m128i);
            let z1 = _mm_loadu_si128(s_ptr.add(i + 4) as *const __m128i);
            or_v = _mm_or_si128(or_v, _mm_or_si128(z0, z1));
            let u16v = _mm_xor_si128(
                _mm_packs_epi32(_mm_sub_epi32(z0, bias32), _mm_sub_epi32(z1, bias32)),
                sign16,
            );
            let res = _mm_xor_si128(
                _mm_srli_epi16(u16v, 1),
                _mm_sub_epi16(zero, _mm_and_si128(u16v, ones16)),
            );
            _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, res);
            i += 8;
        }

        let o64 = _mm_or_si128(or_v, _mm_srli_si128(or_v, 8));
        let o32 = _mm_or_si128(o64, _mm_srli_si128(o64, 4));
        let mut or_s = _mm_cvtsi128_si32(o32) as u32;

        while i < n {
            let z = *s_ptr.add(i);
            or_s |= z;
            *d_ptr.add(i) = zigzag_decode(z) as i16;
            i += 1;
        }
        (or_s & !0xFFFF) == 0
    }

    // -------------------------------------------------------------------------
    // In-register 8x8 i16 transposes (AVX2 dual-lane & SSE2 single-lane)
    // -------------------------------------------------------------------------

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose8x8_i16_avx2(r: &mut [__m256i; 8]) {
        let t0 = _mm256_unpacklo_epi16(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi16(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi16(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi16(r[2], r[3]);
        let t4 = _mm256_unpacklo_epi16(r[4], r[5]);
        let t5 = _mm256_unpackhi_epi16(r[4], r[5]);
        let t6 = _mm256_unpacklo_epi16(r[6], r[7]);
        let t7 = _mm256_unpackhi_epi16(r[6], r[7]);

        let u0 = _mm256_unpacklo_epi32(t0, t2);
        let u1 = _mm256_unpackhi_epi32(t0, t2);
        let u2 = _mm256_unpacklo_epi32(t1, t3);
        let u3 = _mm256_unpackhi_epi32(t1, t3);
        let u4 = _mm256_unpacklo_epi32(t4, t6);
        let u5 = _mm256_unpackhi_epi32(t4, t6);
        let u6 = _mm256_unpacklo_epi32(t5, t7);
        let u7 = _mm256_unpackhi_epi32(t5, t7);

        r[0] = _mm256_unpacklo_epi64(u0, u4);
        r[1] = _mm256_unpackhi_epi64(u0, u4);
        r[2] = _mm256_unpacklo_epi64(u1, u5);
        r[3] = _mm256_unpackhi_epi64(u1, u5);
        r[4] = _mm256_unpacklo_epi64(u2, u6);
        r[5] = _mm256_unpackhi_epi64(u2, u6);
        r[6] = _mm256_unpacklo_epi64(u3, u7);
        r[7] = _mm256_unpackhi_epi64(u3, u7);
    }

    #[inline(always)]
    unsafe fn transpose8x8_i16_sse2(r: &mut [__m128i; 8]) {
        let t0 = _mm_unpacklo_epi16(r[0], r[1]);
        let t1 = _mm_unpackhi_epi16(r[0], r[1]);
        let t2 = _mm_unpacklo_epi16(r[2], r[3]);
        let t3 = _mm_unpackhi_epi16(r[2], r[3]);
        let t4 = _mm_unpacklo_epi16(r[4], r[5]);
        let t5 = _mm_unpackhi_epi16(r[4], r[5]);
        let t6 = _mm_unpacklo_epi16(r[6], r[7]);
        let t7 = _mm_unpackhi_epi16(r[6], r[7]);

        let u0 = _mm_unpacklo_epi32(t0, t2);
        let u1 = _mm_unpackhi_epi32(t0, t2);
        let u2 = _mm_unpacklo_epi32(t1, t3);
        let u3 = _mm_unpackhi_epi32(t1, t3);
        let u4 = _mm_unpacklo_epi32(t4, t6);
        let u5 = _mm_unpackhi_epi32(t4, t6);
        let u6 = _mm_unpacklo_epi32(t5, t7);
        let u7 = _mm_unpackhi_epi32(t5, t7);

        r[0] = _mm_unpacklo_epi64(u0, u4);
        r[1] = _mm_unpackhi_epi64(u0, u4);
        r[2] = _mm_unpacklo_epi64(u1, u5);
        r[3] = _mm_unpackhi_epi64(u1, u5);
        r[4] = _mm_unpacklo_epi64(u2, u6);
        r[5] = _mm_unpackhi_epi64(u2, u6);
        r[6] = _mm_unpacklo_epi64(u3, u7);
        r[7] = _mm_unpackhi_epi64(u3, u7);
    }

    // -------------------------------------------------------------------------
    // Unmasked MED_2D Diagonal Wavefront Decode (16-row AVX2 + 8-row SSE2)
    // -------------------------------------------------------------------------

    /// Reconstruct an unmasked MED_2D frame (rows `1..height`; row `0` already decoded).
    pub(super) fn reconstruct_med2d_unmasked_rows(
        cursor: &mut ResidualCursor<'_>,
        frame: &mut [u16],
        width: usize,
        height: usize,
        oor: &mut i32,
    ) -> Result<(), DepthError> {
        let avx2 = has_avx2();
        let mut r = 1usize;

        if avx2 && width >= 24 && height >= 17 {
            let mut strip_res = vec![0i16; 16 * width];
            while r + 16 <= height {
                let total = 16 * width;
                let mut wide_opt: Option<Vec<i32>> = None;
                let mut filled = 0usize;
                while filled < total {
                    let chunk = cursor.take_chunk(total - filled)?;
                    if let Some(ref mut wbuf) = wide_opt {
                        for &z in chunk {
                            wbuf.push(zigzag_decode(z));
                        }
                    } else if !unsafe {
                        unzigzag_chunk_to_i16_avx2(chunk, &mut strip_res[filled..filled + chunk.len()])
                    } {
                        let mut wbuf = Vec::with_capacity(total);
                        for &v in &strip_res[..filled] {
                            wbuf.push(v as i32);
                        }
                        for &z in chunk {
                            wbuf.push(zigzag_decode(z));
                        }
                        wide_opt = Some(wbuf);
                    }
                    filled += chunk.len();
                }
                if let Some(wbuf) = wide_opt {
                    reconstruct_unmasked_strip_from_i32(frame, r, 16, width, &wbuf, oor);
                } else {
                    unsafe { reconstruct_med2d_unmasked_strip_avx2_16(frame, r, width, &strip_res, oor) };
                }
                r += 16;
            }
        }

        if width >= 16 && r + 8 <= height {
            let mut strip_res = vec![0i16; 8 * width];
            while r + 8 <= height {
                let total = 8 * width;
                let mut wide_opt: Option<Vec<i32>> = None;
                let mut filled = 0usize;
                while filled < total {
                    let chunk = cursor.take_chunk(total - filled)?;
                    if let Some(ref mut wbuf) = wide_opt {
                        for &z in chunk {
                            wbuf.push(zigzag_decode(z));
                        }
                    } else {
                        let ok = if avx2 {
                            unsafe {
                                unzigzag_chunk_to_i16_avx2(
                                    chunk,
                                    &mut strip_res[filled..filled + chunk.len()],
                                )
                            }
                        } else {
                            unsafe {
                                unzigzag_chunk_to_i16_sse2(
                                    chunk,
                                    &mut strip_res[filled..filled + chunk.len()],
                                )
                            }
                        };
                        if !ok {
                            let mut wbuf = Vec::with_capacity(total);
                            for &v in &strip_res[..filled] {
                                wbuf.push(v as i32);
                            }
                            for &z in chunk {
                                wbuf.push(zigzag_decode(z));
                            }
                            wide_opt = Some(wbuf);
                        }
                    }
                    filled += chunk.len();
                }
                if let Some(wbuf) = wide_opt {
                    reconstruct_unmasked_strip_from_i32(frame, r, 8, width, &wbuf, oor);
                } else {
                    unsafe { reconstruct_med2d_unmasked_strip_sse2_8(frame, r, width, &strip_res, oor) };
                }
                r += 8;
            }
        }

        while r < height {
            reconstruct_med2d_unmasked_row_scalar(cursor, frame, r, width, oor)?;
            r += 1;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn reconstruct_unmasked_strip_from_i32(
        frame: &mut [u16],
        r0: usize,
        rows: usize,
        width: usize,
        res: &[i32],
        oor: &mut i32,
    ) {
        let mut o = *oor;
        for k in 0..rows {
            let r = r0 + k;
            let row_res = &res[k * width..(k + 1) * width];
            let (top_half, cur_half) = frame.split_at_mut(r * width);
            let prev = &top_half[(r - 1) * width..];
            let cur = &mut cur_half[..width];
            let mut up_left = prev[0] as i32;
            let mut left = up_left + row_res[0];
            o |= left;
            cur[0] = left as u16;
            for c in 1..width {
                let up = prev[c] as i32;
                let val = med2d(left, up, up_left) + row_res[c];
                o |= val;
                cur[c] = val as u16;
                left = val;
                up_left = up;
            }
        }
        *oor = o;
    }

    /// 16-row AVX2 diagonal wavefront MED_2D kernel in biased `i16` (`pixel ^ 0x8000`).
    /// Exact OOR check via `vpaddsw(pred, res) ^ val`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn reconstruct_med2d_unmasked_strip_avx2_16(
        frame: &mut [u16],
        r0: usize,
        width: usize,
        strip_res: &[i16],
        oor: &mut i32,
    ) {
        debug_assert!(r0 >= 1 && width >= 24);
        let mut o = *oor;

        // 1. Triangular prologue: row r0 + k, cols 0..=(15 - k)
        for k in 0..16usize {
            let r = r0 + k;
            let row_res = &strip_res[k * width..(k + 1) * width];
            let (top_half, cur_half) = frame.split_at_mut(r * width);
            let prev = &top_half[(r - 1) * width..];
            let cur = &mut cur_half[..width];
            let mut up_left = *prev.get_unchecked(0) as i32;
            let mut left = up_left + *row_res.get_unchecked(0) as i32;
            o |= left;
            *cur.get_unchecked_mut(0) = left as u16;
            let end_c = 16 - k;
            for c in 1..end_c {
                let up = *prev.get_unchecked(c) as i32;
                let val = med2d(left, up, up_left) + *row_res.get_unchecked(c) as i32;
                o |= val;
                *cur.get_unchecked_mut(c) = val as u16;
                left = val;
                up_left = up;
            }
        }

        // 2. Initialize diagonal state vectors `a` and `c` at d0 = 16
        let mut a_init = [0i16; 16];
        let mut c_init = [0i16; 16];
        for k in 0..16usize {
            let col = 15 - k;
            a_init[k] = (*frame.get_unchecked((r0 + k) * width + col) ^ 0x8000) as i16;
            c_init[k] = (*frame.get_unchecked((r0 + k - 1) * width + col) ^ 0x8000) as i16;
        }
        let mut a = _mm256_loadu_si256(a_init.as_ptr() as *const __m256i);
        let mut c = _mm256_loadu_si256(c_init.as_ptr() as *const __m256i);
        let sign16 = _mm256_set1_epi16(i16::MIN);
        let mut oor_v = _mm256_setzero_si256();

        let top_ptr = frame.as_ptr().add((r0 - 1) * width);
        let f_ptr = frame.as_mut_ptr().add(r0 * width);
        let res_ptr = strip_res.as_ptr();

        let mut d0 = 16usize;
        while d0 + 8 <= width {
            // Load 16 rows x 8 cols of residuals into 8 YMM registers (low=rows 0..8, high=rows 8..16)
            let mut m = [_mm256_setzero_si256(); 8];
            for (k, slot) in m.iter_mut().enumerate() {
                let lo = _mm_loadu_si128(res_ptr.add(k * width + (d0 - k)) as *const __m128i);
                let hi = _mm_loadu_si128(
                    res_ptr.add((k + 8) * width + (d0 - k - 8)) as *const __m128i,
                );
                *slot = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            }
            transpose8x8_i16_avx2(&mut m);

            let mut out_v = [_mm256_setzero_si256(); 8];
            for t in 0..8usize {
                let top_s = (*top_ptr.add(d0 + t) ^ 0x8000) as i16;
                // Place `top_s` in lane 7 of low 128-bit lane for alignr(..., 14)
                let top_vec = _mm256_castsi128_si256(_mm_slli_si128(_mm_cvtsi32_si128(top_s as i32), 14));
                let shifted = _mm256_permute2x128_si256(top_vec, a, 0x20);
                let b = _mm256_alignr_epi8(a, shifted, 14);

                let res = m[t];
                let lo = _mm256_min_epi16(a, b);
                let hi = _mm256_max_epi16(a, b);
                let ab = _mm256_add_epi16(a, b);
                let mc = _mm256_max_epi16(c, lo);
                let abr = _mm256_add_epi16(ab, res);
                let clamped = _mm256_min_epi16(mc, hi);
                let val = _mm256_sub_epi16(abr, clamped);

                // Exact OOR check off critical path
                let pred = _mm256_sub_epi16(ab, clamped);
                let sat = _mm256_adds_epi16(pred, res);
                oor_v = _mm256_or_si256(oor_v, _mm256_xor_si256(val, sat));

                out_v[t] = val;
                c = b;
                a = val;
            }

            transpose8x8_i16_avx2(&mut out_v);
            for (k, &ov) in out_v.iter().enumerate() {
                let u = _mm256_xor_si256(ov, sign16);
                _mm_storeu_si128(
                    f_ptr.add(k * width + (d0 - k)) as *mut __m128i,
                    _mm256_castsi256_si128(u),
                );
                _mm_storeu_si128(
                    f_ptr.add((k + 8) * width + (d0 - k - 8)) as *mut __m128i,
                    _mm256_extracti128_si256(u, 1),
                );
            }
            d0 += 8;
        }

        if _mm256_testz_si256(oor_v, oor_v) == 0 {
            o |= -1;
        }

        // 3. Triangular epilogue: row r0 + k, cols (d0 - k)..width
        for k in 0..16usize {
            let r = r0 + k;
            let start_c = d0 - k;
            if start_c < width {
                let row_res = &strip_res[k * width..(k + 1) * width];
                let (top_half, cur_half) = frame.split_at_mut(r * width);
                let prev = &top_half[(r - 1) * width..];
                let cur = &mut cur_half[..width];
                let mut left = *cur.get_unchecked(start_c - 1) as i32;
                let mut up_left = *prev.get_unchecked(start_c - 1) as i32;
                for col in start_c..width {
                    let up = *prev.get_unchecked(col) as i32;
                    let val = med2d(left, up, up_left) + *row_res.get_unchecked(col) as i32;
                    o |= val;
                    *cur.get_unchecked_mut(col) = val as u16;
                    left = val;
                    up_left = up;
                }
            }
        }
        *oor = o;
    }

    /// 8-row SSE2 diagonal wavefront MED_2D kernel in biased `i16` (`pixel ^ 0x8000`).
    #[inline(never)]
    pub(super) unsafe fn reconstruct_med2d_unmasked_strip_sse2_8(
        frame: &mut [u16],
        r0: usize,
        width: usize,
        strip_res: &[i16],
        oor: &mut i32,
    ) {
        debug_assert!(r0 >= 1 && width >= 16);
        let mut o = *oor;

        // 1. Prologue: row r0 + k, cols 0..=(7 - k)
        for k in 0..8usize {
            let r = r0 + k;
            let row_res = &strip_res[k * width..(k + 1) * width];
            let (top_half, cur_half) = frame.split_at_mut(r * width);
            let prev = &top_half[(r - 1) * width..];
            let cur = &mut cur_half[..width];
            let mut up_left = *prev.get_unchecked(0) as i32;
            let mut left = up_left + *row_res.get_unchecked(0) as i32;
            o |= left;
            *cur.get_unchecked_mut(0) = left as u16;
            let end_c = 8 - k;
            for col in 1..end_c {
                let up = *prev.get_unchecked(col) as i32;
                let val = med2d(left, up, up_left) + *row_res.get_unchecked(col) as i32;
                o |= val;
                *cur.get_unchecked_mut(col) = val as u16;
                left = val;
                up_left = up;
            }
        }

        let mut a_init = [0i16; 8];
        let mut c_init = [0i16; 8];
        for k in 0..8usize {
            let col = 7 - k;
            a_init[k] = (*frame.get_unchecked((r0 + k) * width + col) ^ 0x8000) as i16;
            c_init[k] = (*frame.get_unchecked((r0 + k - 1) * width + col) ^ 0x8000) as i16;
        }
        let mut a = _mm_loadu_si128(a_init.as_ptr() as *const __m128i);
        let mut c = _mm_loadu_si128(c_init.as_ptr() as *const __m128i);
        let sign16 = _mm_set1_epi16(i16::MIN);
        let mut oor_v = _mm_setzero_si128();

        let top_ptr = frame.as_ptr().add((r0 - 1) * width);
        let f_ptr = frame.as_mut_ptr().add(r0 * width);
        let res_ptr = strip_res.as_ptr();

        let mut d0 = 8usize;
        while d0 + 8 <= width {
            let mut m = [_mm_setzero_si128(); 8];
            for (k, slot) in m.iter_mut().enumerate() {
                *slot = _mm_loadu_si128(res_ptr.add(k * width + (d0 - k)) as *const __m128i);
            }
            transpose8x8_i16_sse2(&mut m);

            let mut out_v = [_mm_setzero_si128(); 8];
            for t in 0..8usize {
                let top_s = (*top_ptr.add(d0 + t) ^ 0x8000) as i32;
                let b = _mm_or_si128(_mm_slli_si128(a, 2), _mm_cvtsi32_si128(top_s));

                let res = m[t];
                let lo = _mm_min_epi16(a, b);
                let hi = _mm_max_epi16(a, b);
                let ab = _mm_add_epi16(a, b);
                let mc = _mm_max_epi16(c, lo);
                let abr = _mm_add_epi16(ab, res);
                let clamped = _mm_min_epi16(mc, hi);
                let val = _mm_sub_epi16(abr, clamped);

                let pred = _mm_sub_epi16(ab, clamped);
                let sat = _mm_adds_epi16(pred, res);
                oor_v = _mm_or_si128(oor_v, _mm_xor_si128(val, sat));

                out_v[t] = val;
                c = b;
                a = val;
            }

            transpose8x8_i16_sse2(&mut out_v);
            for (k, &ov) in out_v.iter().enumerate() {
                let u = _mm_xor_si128(ov, sign16);
                _mm_storeu_si128(f_ptr.add(k * width + (d0 - k)) as *mut __m128i, u);
            }
            d0 += 8;
        }

        if _mm_movemask_epi8(_mm_cmpeq_epi8(oor_v, _mm_setzero_si128())) != 0xFFFF {
            o |= -1;
        }

        // 3. Epilogue: row r0 + k, cols (d0 - k)..width
        for k in 0..8usize {
            let r = r0 + k;
            let start_c = d0 - k;
            if start_c < width {
                let row_res = &strip_res[k * width..(k + 1) * width];
                let (top_half, cur_half) = frame.split_at_mut(r * width);
                let prev = &top_half[(r - 1) * width..];
                let cur = &mut cur_half[..width];
                let mut left = *cur.get_unchecked(start_c - 1) as i32;
                let mut up_left = *prev.get_unchecked(start_c - 1) as i32;
                for col in start_c..width {
                    let up = *prev.get_unchecked(col) as i32;
                    let val = med2d(left, up, up_left) + *row_res.get_unchecked(col) as i32;
                    o |= val;
                    *cur.get_unchecked_mut(col) = val as u16;
                    left = val;
                    up_left = up;
                }
            }
        }
        *oor = o;
    }

    // -------------------------------------------------------------------------
    // Masked MED_2D Diagonal Wavefront Decode (16-row AVX2 + 8-row SSE2)
    // -------------------------------------------------------------------------

    #[derive(Clone, Copy)]
    pub(super) enum PrevRowSource {
        Known(i32),
        InStrip { k: usize, fc: usize },
    }

    /// Analyze whether a `STRIP_H`-row masked strip can safely run the diagonal wavefront
    /// without any unresolved cross-row `prev_row_first` dependency.
    #[inline]
    fn analyze_masked_strip<const STRIP_H: usize>(
        mask: &[u8],
        r0: usize,
        width: usize,
        prev_row_first: i32,
    ) -> (bool, [Option<usize>; STRIP_H], [PrevRowSource; STRIP_H]) {
        let row_bytes = width >> 3;
        let mut fc = [None; STRIP_H];
        let mut sources = [PrevRowSource::Known(prev_row_first); STRIP_H];
        let mut cur_src = PrevRowSource::Known(prev_row_first);
        let mut ok = true;

        for k in 0..STRIP_H {
            let r = r0 + k;
            let row_m = &mask[r * row_bytes..(r + 1) * row_bytes];
            let first = first_valid_col(row_m);
            fc[k] = first;
            sources[k] = cur_src;
            if let Some(c0) = first {
                let b_ok = mask_is_valid(mask, (r - 1) * width + c0);
                let c_ok = c0 > 0 && mask_is_valid(mask, (r - 1) * width + c0 - 1);
                if !b_ok && !c_ok {
                    if let PrevRowSource::InStrip { k: kp, fc: fcp } = cur_src {
                        if fcp >= STRIP_H - kp {
                            ok = false;
                            break;
                        }
                    }
                }
                cur_src = PrevRowSource::InStrip { k, fc: c0 };
            }
        }
        (ok, fc, sources)
    }

    /// AVX2 branchless masked-row residual expander (inlined 0xFF bulk unzigzag + PSHUFB mixed-byte scatter).
    #[target_feature(enable = "avx2")]
    unsafe fn expand_masked_row_residuals_avx2(
        cursor: &mut ResidualCursor<'_>,
        row_m: &[u8],
        dst_i16: &mut [i16],
    ) -> Result<Option<Vec<i32>>, DepthError> {
        let width = dst_i16.len();
        let n_bytes = row_m.len();
        let mut wide_opt: Option<Vec<i32>> = None;
        let zero256 = _mm256_setzero_si256();
        let ones16_256 = _mm256_set1_epi16(1);
        let zero128 = _mm_setzero_si128();
        let ones16_128 = _mm_set1_epi16(1);
        let hi_mask32 = _mm256_set1_epi32(!0xFFFFu32 as i32);
        let d_ptr = dst_i16.as_mut_ptr();
        let mut cb = 0usize;

        while cb < n_bytes {
            let mb = *row_m.get_unchecked(cb);
            if mb == 0 {
                let run_start = cb;
                while cb < n_bytes && *row_m.get_unchecked(cb) == 0 {
                    cb += 1;
                }
                let c0 = run_start << 3;
                let c1 = cb << 3;
                if let Some(ref mut w) = wide_opt {
                    w[c0..c1].fill(0);
                } else {
                    dst_i16[c0..c1].fill(0);
                }
                continue;
            }
            if mb == 0xFF {
                let run_start = cb;
                while cb < n_bytes && *row_m.get_unchecked(cb) == 0xFF {
                    cb += 1;
                }
                let mut off = run_start << 3;
                let end = cb << 3;
                while off < end {
                    let chunk = cursor.take_chunk(end - off)?;
                    let clen = chunk.len();
                    if let Some(ref mut w) = wide_opt {
                        for (i, &z) in chunk.iter().enumerate() {
                            w[off + i] = zigzag_decode(z);
                        }
                    } else {
                        // Inlined AVX2 bulk unzigzag (zero vzeroupper / call overhead!)
                        let s_ptr = chunk.as_ptr();
                        let mut or_v = zero256;
                        let mut i = 0usize;
                        while i + 16 <= clen {
                            let z0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
                            let z1 = _mm256_loadu_si256(s_ptr.add(i + 8) as *const __m256i);
                            or_v = _mm256_or_si256(or_v, _mm256_or_si256(z0, z1));
                            let u16v =
                                _mm256_permute4x64_epi64(_mm256_packus_epi32(z0, z1), 0xD8);
                            let res = _mm256_xor_si256(
                                _mm256_srli_epi16(u16v, 1),
                                _mm256_sub_epi16(zero256, _mm256_and_si256(u16v, ones16_256)),
                            );
                            _mm256_storeu_si256(d_ptr.add(off + i) as *mut __m256i, res);
                            i += 16;
                        }
                        if i + 8 <= clen {
                            let z0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
                            or_v = _mm256_or_si256(or_v, z0);
                            let u16v = _mm256_castsi256_si128(
                                _mm256_permute4x64_epi64(_mm256_packus_epi32(z0, z0), 0xD8),
                            );
                            let res = _mm_xor_si128(
                                _mm_srli_epi16(u16v, 1),
                                _mm_sub_epi16(zero128, _mm_and_si128(u16v, ones16_128)),
                            );
                            _mm_storeu_si128(d_ptr.add(off + i) as *mut __m128i, res);
                            i += 8;
                        }
                        let mut wide = _mm256_testz_si256(or_v, hi_mask32) == 0;
                        while i < clen {
                            let z = *s_ptr.add(i);
                            if (z & !0xFFFF) != 0 {
                                wide = true;
                            }
                            *d_ptr.add(off + i) = zigzag_decode(z) as i16;
                            i += 1;
                        }
                        if wide {
                            let mut w = vec![0i32; width];
                            for (dst_s, &src_s) in w[..off].iter_mut().zip(&dst_i16[..off]) {
                                *dst_s = src_s as i32;
                            }
                            for (j, &z) in chunk.iter().enumerate() {
                                w[off + j] = zigzag_decode(z);
                            }
                            wide_opt = Some(w);
                        }
                    }
                    off += clen;
                }
                continue;
            }

            // Mixed mask byte: PSHUFB 1-instruction scatter when >= 8 buffered residuals remain!
            let c_base = cb << 3;
            let cnt = mb.count_ones() as usize;
            if wide_opt.is_none() && cursor.pos + 8 <= cursor.len {
                let z = _mm256_loadu_si256(cursor.buf.as_ptr().add(cursor.pos) as *const __m256i);
                if _mm256_testz_si256(z, hi_mask32) != 0 {
                    let u16v = _mm256_castsi256_si128(
                        _mm256_permute4x64_epi64(_mm256_packus_epi32(z, z), 0xD8),
                    );
                    let res = _mm_xor_si128(
                        _mm_srli_epi16(u16v, 1),
                        _mm_sub_epi16(zero128, _mm_and_si128(u16v, ones16_128)),
                    );
                    let shuf = _mm_loadu_si128(
                        EXPAND_SHUF_I16.get_unchecked(mb as usize).as_ptr() as *const __m128i,
                    );
                    let scattered = _mm_shuffle_epi8(res, shuf);
                    _mm_storeu_si128(d_ptr.add(c_base) as *mut __m128i, scattered);
                    cursor.pos += cnt;
                    cb += 1;
                    continue;
                }
            }

            // Tail / wide-residual scalar fallback
            if let Some(ref mut w) = wide_opt {
                w[c_base..c_base + 8].fill(0);
                let mut bits = mb;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    w[c_base + bit] = zigzag_decode(cursor.next_zz()?);
                    bits &= bits - 1;
                }
            } else {
                dst_i16[c_base..c_base + 8].fill(0);
                let mut bits = mb;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    let z = cursor.next_zz()?;
                    if (z & !0xFFFF) != 0 {
                        let mut w = vec![0i32; width];
                        for (dst_s, &src_s) in
                            w[..(c_base + 8)].iter_mut().zip(&dst_i16[..(c_base + 8)])
                        {
                            *dst_s = src_s as i32;
                        }
                        w[c_base + bit] = zigzag_decode(z);
                        bits &= bits - 1;
                        while bits != 0 {
                            let b2 = bits.trailing_zeros() as usize;
                            w[c_base + b2] = zigzag_decode(cursor.next_zz()?);
                            bits &= bits - 1;
                        }
                        wide_opt = Some(w);
                        break;
                    }
                    *d_ptr.add(c_base + bit) = zigzag_decode(z) as i16;
                    bits &= bits - 1;
                }
            }
            cb += 1;
        }

        Ok(wide_opt)
    }

    /// Expand one masked row's residuals from `cursor` into `dst_i16[0..width]` (0 at invalid pixels).
    /// Returns `Ok(None)` if all fit in `i16`, or `Ok(Some(wide_row))` if any residual >= 65536.
    fn expand_masked_row_residuals(
        cursor: &mut ResidualCursor<'_>,
        row_m: &[u8],
        dst_i16: &mut [i16],
        avx2: bool,
    ) -> Result<Option<Vec<i32>>, DepthError> {
        if avx2 {
            return unsafe { expand_masked_row_residuals_avx2(cursor, row_m, dst_i16) };
        }
        let width = dst_i16.len();
        let n_bytes = row_m.len();
        let mut wide_opt: Option<Vec<i32>> = None;
        let mut cb = 0usize;

        while cb < n_bytes {
            let mb = row_m[cb];
            if mb == 0 {
                let run_start = cb;
                while cb < n_bytes && row_m[cb] == 0 {
                    cb += 1;
                }
                let c0 = run_start << 3;
                let c1 = cb << 3;
                if let Some(ref mut w) = wide_opt {
                    w[c0..c1].fill(0);
                } else {
                    dst_i16[c0..c1].fill(0);
                }
                continue;
            }
            if mb == 0xFF {
                let run_start = cb;
                while cb < n_bytes && row_m[cb] == 0xFF {
                    cb += 1;
                }
                let mut off = run_start << 3;
                let end = cb << 3;
                while off < end {
                    let chunk = cursor.take_chunk(end - off)?;
                    let clen = chunk.len();
                    if let Some(ref mut w) = wide_opt {
                        for (i, &z) in chunk.iter().enumerate() {
                            w[off + i] = zigzag_decode(z);
                        }
                    } else {
                        let ok = if avx2 {
                            unsafe {
                                unzigzag_chunk_to_i16_avx2(chunk, &mut dst_i16[off..off + clen])
                            }
                        } else {
                            unsafe {
                                unzigzag_chunk_to_i16_sse2(chunk, &mut dst_i16[off..off + clen])
                            }
                        };
                        if !ok {
                            let mut w = vec![0i32; width];
                            for i in 0..off {
                                w[i] = dst_i16[i] as i32;
                            }
                            for (i, &z) in chunk.iter().enumerate() {
                                w[off + i] = zigzag_decode(z);
                            }
                            wide_opt = Some(w);
                        }
                    }
                    off += clen;
                }
                continue;
            }

            // Mixed mask byte
            let c_base = cb << 3;
            let cnt = mb.count_ones() as usize;
            if wide_opt.is_none() && cursor.pos + cnt <= cursor.len {
                // Fast buffered path: zero refill checks, single wide check per byte!
                dst_i16[c_base..c_base + 8].fill(0);
                let src = &cursor.buf[cursor.pos..cursor.pos + cnt];
                let mut or_z = 0u32;
                let mut bits = mb;
                let mut k = 0usize;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    let z = src[k];
                    or_z |= z;
                    dst_i16[c_base + bit] = zigzag_decode(z) as i16;
                    k += 1;
                    bits &= bits - 1;
                }
                if (or_z & !0xFFFF) != 0 {
                    let mut w = vec![0i32; width];
                    for i in 0..c_base {
                        w[i] = dst_i16[i] as i32;
                    }
                    let mut bits2 = mb;
                    let mut k2 = 0usize;
                    while bits2 != 0 {
                        let bit = bits2.trailing_zeros() as usize;
                        w[c_base + bit] = zigzag_decode(src[k2]);
                        k2 += 1;
                        bits2 &= bits2 - 1;
                    }
                    wide_opt = Some(w);
                }
                cursor.pos += cnt;
                cb += 1;
                continue;
            }

            if let Some(ref mut w) = wide_opt {
                w[c_base..c_base + 8].fill(0);
                let mut bits = mb;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    w[c_base + bit] = zigzag_decode(cursor.next_zz()?);
                    bits &= bits - 1;
                }
            } else {
                dst_i16[c_base..c_base + 8].fill(0);
                let mut bits = mb;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    let z = cursor.next_zz()?;
                    if (z & !0xFFFF) != 0 {
                        let mut w = vec![0i32; width];
                        for i in 0..(c_base + 8) {
                            w[i] = dst_i16[i] as i32;
                        }
                        w[c_base + bit] = zigzag_decode(z);
                        bits &= bits - 1;
                        while bits != 0 {
                            let b2 = bits.trailing_zeros() as usize;
                            w[c_base + b2] = zigzag_decode(cursor.next_zz()?);
                            bits &= bits - 1;
                        }
                        wide_opt = Some(w);
                        break;
                    }
                    dst_i16[c_base + bit] = zigzag_decode(z) as i16;
                    bits &= bits - 1;
                }
            }
            cb += 1;
        }

        Ok(wide_opt)
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn reconstruct_masked_strip_from_i32(
        frame: &mut [u16],
        mask: &[u8],
        r0: usize,
        rows: usize,
        width: usize,
        res: &[i32],
        prev_row_first: &mut i32,
        oor: &mut i32,
    ) {
        let mut o = *oor;
        for k in 0..rows {
            let r = r0 + k;
            let row_off = r * width;
            let row_res = &res[k * width..(k + 1) * width];
            let mut last_valid = *prev_row_first;
            let mut saw_first = false;
            for c in 0..width {
                if mask_is_valid(mask, row_off + c) {
                    let pred = med2d_masked(frame, mask, width, r, c, last_valid);
                    let val = pred + row_res[c];
                    o |= val;
                    frame[row_off + c] = val as u16;
                    if !saw_first {
                        *prev_row_first = val;
                        saw_first = true;
                    }
                    last_valid = val;
                }
            }
        }
        *oor = o;
    }

    /// Reconstruct a masked MED_2D frame (rows `1..height`, byte-aligned width).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reconstruct_med2d_masked_rows(
        cursor: &mut ResidualCursor<'_>,
        frame: &mut [u16],
        mask: &[u8],
        width: usize,
        height: usize,
        zero_value: u16,
        prev_row_first: &mut i32,
        oor: &mut i32,
    ) -> Result<(), DepthError> {
        debug_assert!((width & 7) == 0);
        let avx2 = has_avx2();
        let row_bytes = width >> 3;
        let mut r = 1usize;

        if avx2 && width >= 24 && height >= 17 {
            let mut strip_res = vec![0i16; 16 * width];
            while r + 16 <= height {
                let (can_wave, fc, sources) =
                    analyze_masked_strip::<16>(mask, r, width, *prev_row_first);
                if fc.iter().all(Option::is_none) {
                    r += 16;
                    continue;
                }
                if !can_wave {
                    reconstruct_med2d_masked_row_scalar(
                        cursor,
                        frame,
                        mask,
                        r,
                        width,
                        prev_row_first,
                        oor,
                    )?;
                    r += 1;
                    continue;
                }

                // Expand all 16 rows' residuals into strip_res
                let mut wide_strip: Option<Vec<i32>> = None;
                for k in 0..16usize {
                    let row_m = &mask[(r + k) * row_bytes..(r + k + 1) * row_bytes];
                    if fc[k].is_none() {
                        strip_res[k * width..(k + 1) * width].fill(0);
                        if let Some(ref mut ws) = wide_strip {
                            ws[k * width..(k + 1) * width].fill(0);
                        }
                        continue;
                    }
                    let row_wide = expand_masked_row_residuals(
                        cursor,
                        row_m,
                        &mut strip_res[k * width..(k + 1) * width],
                        true,
                    )?;
                    if let Some(rw) = row_wide {
                        let ws = wide_strip.get_or_insert_with(|| {
                            let mut v = vec![0i32; 16 * width];
                            for j in 0..k {
                                for c in 0..width {
                                    v[j * width + c] = strip_res[j * width + c] as i32;
                                }
                            }
                            v
                        });
                        ws[k * width..(k + 1) * width].copy_from_slice(&rw);
                    } else if let Some(ref mut ws) = wide_strip {
                        for c in 0..width {
                            ws[k * width + c] = strip_res[k * width + c] as i32;
                        }
                    }
                }

                if let Some(ws) = wide_strip {
                    reconstruct_masked_strip_from_i32(frame, mask, r, 16, width, &ws, prev_row_first, oor);
                } else {
                    unsafe {
                        reconstruct_med2d_masked_strip_avx2_16(
                            frame,
                            mask,
                            r,
                            width,
                            zero_value,
                            &strip_res,
                            &fc,
                            &sources,
                            prev_row_first,
                            oor,
                        );
                    }
                }
                r += 16;
            }
        }

        if width >= 16 && r + 8 <= height {
            let mut strip_res = vec![0i16; 8 * width];
            while r + 8 <= height {
                let (can_wave, fc, sources) =
                    analyze_masked_strip::<8>(mask, r, width, *prev_row_first);
                if fc.iter().all(Option::is_none) {
                    r += 8;
                    continue;
                }
                if !can_wave {
                    reconstruct_med2d_masked_row_scalar(
                        cursor,
                        frame,
                        mask,
                        r,
                        width,
                        prev_row_first,
                        oor,
                    )?;
                    r += 1;
                    continue;
                }

                let mut wide_strip: Option<Vec<i32>> = None;
                for k in 0..8usize {
                    let row_m = &mask[(r + k) * row_bytes..(r + k + 1) * row_bytes];
                    if fc[k].is_none() {
                        strip_res[k * width..(k + 1) * width].fill(0);
                        if let Some(ref mut ws) = wide_strip {
                            ws[k * width..(k + 1) * width].fill(0);
                        }
                        continue;
                    }
                    let row_wide = expand_masked_row_residuals(
                        cursor,
                        row_m,
                        &mut strip_res[k * width..(k + 1) * width],
                        avx2,
                    )?;
                    if let Some(rw) = row_wide {
                        let ws = wide_strip.get_or_insert_with(|| {
                            let mut v = vec![0i32; 8 * width];
                            for j in 0..k {
                                for c in 0..width {
                                    v[j * width + c] = strip_res[j * width + c] as i32;
                                }
                            }
                            v
                        });
                        ws[k * width..(k + 1) * width].copy_from_slice(&rw);
                    } else if let Some(ref mut ws) = wide_strip {
                        for c in 0..width {
                            ws[k * width + c] = strip_res[k * width + c] as i32;
                        }
                    }
                }

                if let Some(ws) = wide_strip {
                    reconstruct_masked_strip_from_i32(frame, mask, r, 8, width, &ws, prev_row_first, oor);
                } else {
                    unsafe {
                        reconstruct_med2d_masked_strip_sse2_8(
                            frame,
                            mask,
                            r,
                            width,
                            zero_value,
                            &strip_res,
                            &fc,
                            &sources,
                            prev_row_first,
                            oor,
                        );
                    }
                }
                r += 8;
            }
        }

        while r < height {
            reconstruct_med2d_masked_row_scalar(cursor, frame, mask, r, width, prev_row_first, oor)?;
            r += 1;
        }
        Ok(())
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn expand_u16_mask_to_i16x16_avx2(bits: u16, bit_masks: __m256i) -> __m256i {
        let bcast = _mm256_set1_epi16(bits as i16);
        _mm256_cmpeq_epi16(_mm256_and_si256(bcast, bit_masks), bit_masks)
    }

    /// 16-row AVX2 masked diagonal wavefront MED_2D kernel in biased `i16`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn reconstruct_med2d_masked_strip_avx2_16(
        frame: &mut [u16],
        mask: &[u8],
        r0: usize,
        width: usize,
        zero_value: u16,
        strip_res: &[i16],
        fc: &[Option<usize>; 16],
        sources: &[PrevRowSource; 16],
        prev_row_first: &mut i32,
        oor: &mut i32,
    ) {
        debug_assert!(r0 >= 1 && width >= 24 && (width & 7) == 0);
        let row_bytes = width >> 3;
        let mut o = *oor;
        let mut lv_init = [0i16; 16];

        // 1. Triangular prologue: row r0 + k, cols 0..=(15 - k)
        for k in 0..16usize {
            let r = r0 + k;
            let row_off = r * width;
            let row_res = &strip_res[k * width..(k + 1) * width];
            let mut last_valid = match sources[k] {
                PrevRowSource::Known(v) => v,
                PrevRowSource::InStrip { k: kp, fc: fcp } => {
                    if fcp < 16 - kp {
                        *frame.get_unchecked((r0 + kp) * width + fcp) as i32
                    } else {
                        0
                    }
                }
            };
            let end_c = 16 - k;
            for col in 0..end_c {
                if mask_is_valid(mask, row_off + col) {
                    let pred = med2d_masked(frame, mask, width, r, col, last_valid);
                    let val = pred + *row_res.get_unchecked(col) as i32;
                    o |= val;
                    *frame.get_unchecked_mut(row_off + col) = val as u16;
                    last_valid = val;
                }
            }
            lv_init[k] = ((last_valid as u16) ^ 0x8000) as i16;
        }

        // 2. Initialize diagonal state vectors and bitmasks at d0 = 16
        let mut a_init = [0i16; 16];
        let mut c_init = [0i16; 16];
        let mut a_ok_bits = 0u16;
        let mut c_ok_bits = 0u16;
        for k in 0..16usize {
            let col = 15 - k;
            a_init[k] = (*frame.get_unchecked((r0 + k) * width + col) ^ 0x8000) as i16;
            c_init[k] = (*frame.get_unchecked((r0 + k - 1) * width + col) ^ 0x8000) as i16;
            if mask_is_valid(mask, (r0 + k) * width + col) {
                a_ok_bits |= 1u16 << k;
            }
            if mask_is_valid(mask, (r0 + k - 1) * width + col) {
                c_ok_bits |= 1u16 << k;
            }
        }

        let mut a = _mm256_loadu_si256(a_init.as_ptr() as *const __m256i);
        let mut c = _mm256_loadu_si256(c_init.as_ptr() as *const __m256i);
        let mut last_valid_v = _mm256_loadu_si256(lv_init.as_ptr() as *const __m256i);
        let sign16 = _mm256_set1_epi16(i16::MIN);
        let zero_val_v = _mm256_set1_epi16(zero_value as i16);
        let bit_masks = _mm256_setr_epi16(
            1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, i16::MIN,
        );
        let mut oor_v = _mm256_setzero_si256();

        let top_ptr = frame.as_ptr().add((r0 - 1) * width);
        let f_ptr = frame.as_mut_ptr().add(r0 * width);
        let res_ptr = strip_res.as_ptr();
        let m_ptr = mask.as_ptr();

        let mut d0 = 16usize;
        while d0 + 8 <= width {
            let q = d0 >> 3;
            let top_m = *m_ptr.add((r0 - 1) * row_bytes + q);

            // Extract 16 bytes (one 8-pixel window per row at col d0 - k)
            let mut row_mb = [0u8; 16];
            row_mb[0] = *m_ptr.add(r0 * row_bytes + q);
            for (k, slot) in row_mb.iter_mut().enumerate().take(8).skip(1) {
                let p = m_ptr.add((r0 + k) * row_bytes + q - 1);
                let w = u16::from_le_bytes([*p, *p.add(1)]);
                *slot = (w >> (8 - k)) as u8;
            }
            row_mb[8] = *m_ptr.add((r0 + 8) * row_bytes + q - 1);
            for (k, slot) in row_mb.iter_mut().enumerate().skip(9) {
                let p = m_ptr.add((r0 + k) * row_bytes + q - 2);
                let w = u16::from_le_bytes([*p, *p.add(1)]);
                *slot = (w >> (16 - k)) as u8;
            }

            let mb_vec = _mm_loadu_si128(row_mb.as_ptr() as *const __m128i);
            let mb_w0 = _mm_cvtsi128_si64(mb_vec) as u64;
            let mb_w1 = _mm_cvtsi128_si64(_mm_srli_si128(mb_vec, 8)) as u64;

            // Fast skip: completely empty 16x8 tile (e.g., sky band)
            if (mb_w0 | mb_w1) == 0 && top_m == 0 && a_ok_bits == 0 && c_ok_bits == 0 {
                d0 += 8;
                continue;
            }

            // Load and transpose 16x8 residuals
            let mut m = [_mm256_setzero_si256(); 8];
            for (k, slot) in m.iter_mut().enumerate() {
                let lo = _mm_loadu_si128(res_ptr.add(k * width + (d0 - k)) as *const __m128i);
                let hi = _mm_loadu_si128(
                    res_ptr.add((k + 8) * width + (d0 - k - 8)) as *const __m128i,
                );
                *slot = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            }
            transpose8x8_i16_avx2(&mut m);

            let mut out_v = [_mm256_setzero_si256(); 8];

            // Fast path: 100% valid tile (all 16 rows + top + incoming edges valid)
            if (mb_w0 & mb_w1) == u64::MAX
                && top_m == 0xFF
                && a_ok_bits == 0xFFFF
                && c_ok_bits == 0xFFFF
            {
                for t in 0..8usize {
                    let top_s = (*top_ptr.add(d0 + t) ^ 0x8000) as i16;
                    let top_vec =
                        _mm256_castsi128_si256(_mm_slli_si128(_mm_cvtsi32_si128(top_s as i32), 14));
                    let shifted = _mm256_permute2x128_si256(top_vec, a, 0x20);
                    let b = _mm256_alignr_epi8(a, shifted, 14);

                    let res = m[t];
                    let lo = _mm256_min_epi16(a, b);
                    let hi = _mm256_max_epi16(a, b);
                    let ab = _mm256_add_epi16(a, b);
                    let mc = _mm256_max_epi16(c, lo);
                    let abr = _mm256_add_epi16(ab, res);
                    let clamped = _mm256_min_epi16(mc, hi);
                    let val = _mm256_sub_epi16(abr, clamped);

                    let pred = _mm256_sub_epi16(ab, clamped);
                    let sat = _mm256_adds_epi16(pred, res);
                    oor_v = _mm256_or_si256(oor_v, _mm256_xor_si256(val, sat));

                    out_v[t] = _mm256_xor_si256(val, sign16);
                    c = b;
                    a = val;
                }
                last_valid_v = a;
            } else {
                // Transpose 16x8 mask bits into 8 x u16 step_bits[0..8] via pmovmskb
                let mut step_bits = [0u16; 8];
                let mut mv = mb_vec;
                for t in (0..8usize).rev() {
                    step_bits[t] = _mm_movemask_epi8(mv) as u16;
                    mv = _mm_add_epi8(mv, mv);
                }

                let mut m_a = expand_u16_mask_to_i16x16_avx2(a_ok_bits, bit_masks);
                let mut m_c = expand_u16_mask_to_i16x16_avx2(c_ok_bits, bit_masks);

                for t in 0..8usize {
                    let top_s = (*top_ptr.add(d0 + t) ^ 0x8000) as i16;
                    let top_vec =
                        _mm256_castsi128_si256(_mm_slli_si128(_mm_cvtsi32_si128(top_s as i32), 14));
                    let shifted = _mm256_permute2x128_si256(top_vec, a, 0x20);
                    let b = _mm256_alignr_epi8(a, shifted, 14);

                    let top_ok = ((top_m >> t) & 1) as u16;
                    let b_ok_bits = (a_ok_bits << 1) | top_ok;
                    let cur_ok_bits = step_bits[t];

                    let m_b = expand_u16_mask_to_i16x16_avx2(b_ok_bits, bit_masks);
                    let m_cur = expand_u16_mask_to_i16x16_avx2(cur_ok_bits, bit_masks);
                    let m_ab = _mm256_and_si256(m_a, m_b);
                    let m_abc = _mm256_and_si256(m_ab, m_c);

                    let res = m[t];
                    // MED_2D prediction
                    let lo = _mm256_min_epi16(a, b);
                    let hi = _mm256_max_epi16(a, b);
                    let ab = _mm256_add_epi16(a, b);
                    let mc = _mm256_max_epi16(c, lo);
                    let clamped = _mm256_min_epi16(mc, hi);
                    let med_pred = _mm256_sub_epi16(ab, clamped);

                    // Fallback 5-case prediction (parallel with MED_2D!)
                    let avg = _mm256_add_epi16(
                        _mm256_and_si256(a, b),
                        _mm256_srai_epi16(_mm256_xor_si256(a, b), 1),
                    );
                    let no_ab = _mm256_blendv_epi8(last_valid_v, c, m_c);
                    let one_or_none = _mm256_blendv_epi8(_mm256_blendv_epi8(no_ab, b, m_b), a, m_a);
                    let fb_pred = _mm256_blendv_epi8(one_or_none, avg, m_ab);

                    let pred = _mm256_blendv_epi8(fb_pred, med_pred, m_abc);
                    let val = _mm256_add_epi16(pred, res);

                    // Exact OOR check off critical path (invalid lanes have res==0 -> sat==val!)
                    let sat = _mm256_adds_epi16(pred, res);
                    oor_v = _mm256_or_si256(oor_v, _mm256_xor_si256(val, sat));

                    last_valid_v = _mm256_blendv_epi8(last_valid_v, val, m_cur);
                    out_v[t] = _mm256_blendv_epi8(zero_val_v, _mm256_xor_si256(val, sign16), m_cur);

                    c = b;
                    a = val;
                    c_ok_bits = b_ok_bits;
                    a_ok_bits = cur_ok_bits;
                    m_c = m_b;
                    m_a = m_cur;
                }
            }

            transpose8x8_i16_avx2(&mut out_v);
            for (k, &ov) in out_v.iter().enumerate() {
                _mm_storeu_si128(
                    f_ptr.add(k * width + (d0 - k)) as *mut __m128i,
                    _mm256_castsi256_si128(ov),
                );
                _mm_storeu_si128(
                    f_ptr.add((k + 8) * width + (d0 - k - 8)) as *mut __m128i,
                    _mm256_extracti128_si256(ov, 1),
                );
            }
            d0 += 8;
        }

        if _mm256_testz_si256(oor_v, oor_v) == 0 {
            o |= -1;
        }

        // 3. Epilogue: row r0 + k, cols (d0 - k)..width
        let mut lv_end = [0i16; 16];
        _mm256_storeu_si256(lv_end.as_mut_ptr() as *mut __m256i, last_valid_v);
        for k in 0..16usize {
            let r = r0 + k;
            let start_c = d0 - k;
            if start_c < width {
                let row_off = r * width;
                let row_res = &strip_res[k * width..(k + 1) * width];
                let mut last_valid = ((lv_end[k] as u16) ^ 0x8000) as i32;
                for col in start_c..width {
                    if mask_is_valid(mask, row_off + col) {
                        let pred = med2d_masked(frame, mask, width, r, col, last_valid);
                        let val = pred + *row_res.get_unchecked(col) as i32;
                        o |= val;
                        *frame.get_unchecked_mut(row_off + col) = val as u16;
                        last_valid = val;
                    }
                }
            }
        }

        // Update prev_row_first from the last non-empty row in this strip
        for k in (0..16usize).rev() {
            if let Some(c0) = fc[k] {
                *prev_row_first = *frame.get_unchecked((r0 + k) * width + c0) as i32;
                break;
            }
        }
        *oor = o;
    }

    /// 8-row SSE2 masked diagonal wavefront MED_2D kernel in biased `i16`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn reconstruct_med2d_masked_strip_sse2_8(
        frame: &mut [u16],
        mask: &[u8],
        r0: usize,
        width: usize,
        zero_value: u16,
        strip_res: &[i16],
        fc: &[Option<usize>; 8],
        sources: &[PrevRowSource; 8],
        prev_row_first: &mut i32,
        oor: &mut i32,
    ) {
        debug_assert!(r0 >= 1 && width >= 16 && (width & 7) == 0);
        let row_bytes = width >> 3;
        let mut o = *oor;
        let mut lv_init = [0i16; 8];

        // 1. Prologue: row r0 + k, cols 0..=(7 - k)
        for k in 0..8usize {
            let r = r0 + k;
            let row_off = r * width;
            let row_res = &strip_res[k * width..(k + 1) * width];
            let mut last_valid = match sources[k] {
                PrevRowSource::Known(v) => v,
                PrevRowSource::InStrip { k: kp, fc: fcp } => {
                    if fcp < 8 - kp {
                        *frame.get_unchecked((r0 + kp) * width + fcp) as i32
                    } else {
                        0
                    }
                }
            };
            let end_c = 8 - k;
            for col in 0..end_c {
                if mask_is_valid(mask, row_off + col) {
                    let pred = med2d_masked(frame, mask, width, r, col, last_valid);
                    let val = pred + *row_res.get_unchecked(col) as i32;
                    o |= val;
                    *frame.get_unchecked_mut(row_off + col) = val as u16;
                    last_valid = val;
                }
            }
            lv_init[k] = ((last_valid as u16) ^ 0x8000) as i16;
        }

        let mut a_init = [0i16; 8];
        let mut c_init = [0i16; 8];
        let mut a_ok_bits = 0u8;
        let mut c_ok_bits = 0u8;
        for k in 0..8usize {
            let col = 7 - k;
            a_init[k] = (*frame.get_unchecked((r0 + k) * width + col) ^ 0x8000) as i16;
            c_init[k] = (*frame.get_unchecked((r0 + k - 1) * width + col) ^ 0x8000) as i16;
            if mask_is_valid(mask, (r0 + k) * width + col) {
                a_ok_bits |= 1u8 << k;
            }
            if mask_is_valid(mask, (r0 + k - 1) * width + col) {
                c_ok_bits |= 1u8 << k;
            }
        }

        let mut a = _mm_loadu_si128(a_init.as_ptr() as *const __m128i);
        let mut c = _mm_loadu_si128(c_init.as_ptr() as *const __m128i);
        let mut last_valid_v = _mm_loadu_si128(lv_init.as_ptr() as *const __m128i);
        let sign16 = _mm_set1_epi16(i16::MIN);
        let zero_val_v = _mm_set1_epi16(zero_value as i16);
        let mut oor_v = _mm_setzero_si128();

        let top_ptr = frame.as_ptr().add((r0 - 1) * width);
        let f_ptr = frame.as_mut_ptr().add(r0 * width);
        let res_ptr = strip_res.as_ptr();
        let m_ptr = mask.as_ptr();

        let mut d0 = 8usize;
        while d0 + 8 <= width {
            let q = d0 >> 3;
            let top_m = *m_ptr.add((r0 - 1) * row_bytes + q);

            let mut row_mb = [0u8; 8];
            row_mb[0] = *m_ptr.add(r0 * row_bytes + q);
            for (k, slot) in row_mb.iter_mut().enumerate().skip(1) {
                let p = m_ptr.add((r0 + k) * row_bytes + q - 1);
                let w = u16::from_le_bytes([*p, *p.add(1)]);
                *slot = (w >> (8 - k)) as u8;
            }
            let mb_u64 = u64::from_le_bytes(row_mb);

            if mb_u64 == 0 && top_m == 0 && a_ok_bits == 0 && c_ok_bits == 0 {
                d0 += 8;
                continue;
            }

            let mut m = [_mm_setzero_si128(); 8];
            for (k, slot) in m.iter_mut().enumerate() {
                *slot = _mm_loadu_si128(res_ptr.add(k * width + (d0 - k)) as *const __m128i);
            }
            transpose8x8_i16_sse2(&mut m);

            let mut out_v = [_mm_setzero_si128(); 8];
            if mb_u64 == u64::MAX && top_m == 0xFF && a_ok_bits == 0xFF && c_ok_bits == 0xFF {
                for t in 0..8usize {
                    let top_s = (*top_ptr.add(d0 + t) ^ 0x8000) as i32;
                    let b = _mm_or_si128(_mm_slli_si128(a, 2), _mm_cvtsi32_si128(top_s));

                    let res = m[t];
                    let lo = _mm_min_epi16(a, b);
                    let hi = _mm_max_epi16(a, b);
                    let ab = _mm_add_epi16(a, b);
                    let mc = _mm_max_epi16(c, lo);
                    let abr = _mm_add_epi16(ab, res);
                    let clamped = _mm_min_epi16(mc, hi);
                    let val = _mm_sub_epi16(abr, clamped);

                    let pred = _mm_sub_epi16(ab, clamped);
                    let sat = _mm_adds_epi16(pred, res);
                    oor_v = _mm_or_si128(oor_v, _mm_xor_si128(val, sat));

                    out_v[t] = _mm_xor_si128(val, sign16);
                    c = b;
                    a = val;
                }
                last_valid_v = a;
            } else {
                let mut step_bits = [0u8; 8];
                let mut mv = _mm_cvtsi64_si128(mb_u64 as i64);
                for t in (0..8usize).rev() {
                    step_bits[t] = _mm_movemask_epi8(mv) as u8;
                    mv = _mm_add_epi8(mv, mv);
                }

                let mut m_a = expand_u8_mask_to_i16x8_sse2(a_ok_bits);
                let mut m_c = expand_u8_mask_to_i16x8_sse2(c_ok_bits);

                for t in 0..8usize {
                    let top_s = (*top_ptr.add(d0 + t) ^ 0x8000) as i32;
                    let b = _mm_or_si128(_mm_slli_si128(a, 2), _mm_cvtsi32_si128(top_s));

                    let top_ok = (top_m >> t) & 1;
                    let b_ok_bits = (a_ok_bits << 1) | top_ok;
                    let cur_ok_bits = step_bits[t];

                    let m_b = expand_u8_mask_to_i16x8_sse2(b_ok_bits);
                    let m_cur = expand_u8_mask_to_i16x8_sse2(cur_ok_bits);
                    let m_ab = _mm_and_si128(m_a, m_b);
                    let m_abc = _mm_and_si128(m_ab, m_c);

                    let res = m[t];
                    let lo = _mm_min_epi16(a, b);
                    let hi = _mm_max_epi16(a, b);
                    let ab = _mm_add_epi16(a, b);
                    let mc = _mm_max_epi16(c, lo);
                    let clamped = _mm_min_epi16(mc, hi);
                    let med_pred = _mm_sub_epi16(ab, clamped);

                    let avg = _mm_add_epi16(
                        _mm_and_si128(a, b),
                        _mm_srai_epi16(_mm_xor_si128(a, b), 1),
                    );
                    let no_ab = blend_sse2(last_valid_v, c, m_c);
                    let one_or_none = blend_sse2(blend_sse2(no_ab, b, m_b), a, m_a);
                    let fb_pred = blend_sse2(one_or_none, avg, m_ab);

                    let pred = blend_sse2(fb_pred, med_pred, m_abc);
                    let val = _mm_add_epi16(pred, res);

                    let sat = _mm_adds_epi16(pred, res);
                    oor_v = _mm_or_si128(oor_v, _mm_xor_si128(val, sat));

                    last_valid_v = blend_sse2(last_valid_v, val, m_cur);
                    out_v[t] = blend_sse2(zero_val_v, _mm_xor_si128(val, sign16), m_cur);

                    c = b;
                    a = val;
                    c_ok_bits = b_ok_bits;
                    a_ok_bits = cur_ok_bits;
                    m_c = m_b;
                    m_a = m_cur;
                }
            }

            transpose8x8_i16_sse2(&mut out_v);
            for (k, &ov) in out_v.iter().enumerate() {
                _mm_storeu_si128(f_ptr.add(k * width + (d0 - k)) as *mut __m128i, ov);
            }
            d0 += 8;
        }

        if _mm_movemask_epi8(_mm_cmpeq_epi8(oor_v, _mm_setzero_si128())) != 0xFFFF {
            o |= -1;
        }

        let mut lv_end = [0i16; 8];
        _mm_storeu_si128(lv_end.as_mut_ptr() as *mut __m128i, last_valid_v);
        for k in 0..8usize {
            let r = r0 + k;
            let start_c = d0 - k;
            if start_c < width {
                let row_off = r * width;
                let row_res = &strip_res[k * width..(k + 1) * width];
                let mut last_valid = ((lv_end[k] as u16) ^ 0x8000) as i32;
                for col in start_c..width {
                    if mask_is_valid(mask, row_off + col) {
                        let pred = med2d_masked(frame, mask, width, r, col, last_valid);
                        let val = pred + *row_res.get_unchecked(col) as i32;
                        o |= val;
                        *frame.get_unchecked_mut(row_off + col) = val as u16;
                        last_valid = val;
                    }
                }
            }
        }

        for k in (0..8usize).rev() {
            if let Some(c0) = fc[k] {
                *prev_row_first = *frame.get_unchecked((r0 + k) * width + c0) as i32;
                break;
            }
        }
        *oor = o;
    }
}

// =============================================================================
// Scalar helpers shared across intra/P-frame paths
// =============================================================================

#[cfg(any(test, not(all(feature = "simd", target_arch = "x86_64"))))]
#[inline(always)]
fn horiz_prefix_sum_u16_scalar(zz: &[u32], dst: &mut [u16], left: &mut i32, oor: &mut i32) {
    let mut l = *left;
    let mut o = *oor;
    for (&z, slot) in zz.iter().zip(dst.iter_mut()) {
        l += zigzag_decode(z);
        o |= l;
        *slot = l as u16;
    }
    *left = l;
    *oor = o;
}

#[cfg(any(test, not(all(feature = "simd", target_arch = "x86_64"))))]
#[inline(always)]
fn temporal_add_u16_scalar(prev: &[u16], zz: &[u32], dst: &mut [u16], oor: &mut i32) {
    let mut o = *oor;
    for ((&p, &z), slot) in prev.iter().zip(zz.iter()).zip(dst.iter_mut()) {
        let v = p as i32 + zigzag_decode(z);
        o |= v;
        *slot = v as u16;
    }
    *oor = o;
}

#[inline(always)]
fn horiz_prefix_sum_row_stream(
    cursor: &mut ResidualCursor<'_>,
    dst: &mut [u16],
    left: &mut i32,
    oor: &mut i32,
) -> Result<(), DepthError> {
    let mut off = 0usize;
    let n = dst.len();
    while off < n {
        let zz = cursor.take_chunk(n - off)?;
        let len = zz.len();
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        simd_x86::horiz_prefix_sum_u16(zz, &mut dst[off..off + len], left, oor);
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        horiz_prefix_sum_u16_scalar(zz, &mut dst[off..off + len], left, oor);
        off += len;
    }
    Ok(())
}

#[inline(always)]
fn temporal_add_row_stream(
    cursor: &mut ResidualCursor<'_>,
    prev: &[u16],
    dst: &mut [u16],
    oor: &mut i32,
) -> Result<(), DepthError> {
    let mut off = 0usize;
    let n = dst.len();
    while off < n {
        let zz = cursor.take_chunk(n - off)?;
        let len = zz.len();
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        simd_x86::temporal_add_u16(&prev[off..off + len], zz, &mut dst[off..off + len], oor);
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        temporal_add_u16_scalar(&prev[off..off + len], zz, &mut dst[off..off + len], oor);
        off += len;
    }
    Ok(())
}

#[inline]
fn reconstruct_med2d_unmasked_row_scalar(
    cursor: &mut ResidualCursor<'_>,
    frame: &mut [u16],
    r: usize,
    width: usize,
    oor: &mut i32,
) -> Result<(), DepthError> {
    let (top_half, cur_half) = frame.split_at_mut(r * width);
    let prev = &top_half[(r - 1) * width..];
    let cur = &mut cur_half[..width];
    let mut o = *oor;

    let mut up_left = prev[0] as i32;
    let mut left = up_left + zigzag_decode(cursor.next_zz()?);
    o |= left;
    cur[0] = left as u16;

    let mut c = 1usize;
    while c < width {
        let zz = cursor.take_chunk(width - c)?;
        let ps = &prev[c..c + zz.len()];
        let cs = &mut cur[c..c + zz.len()];
        for k in 0..zz.len() {
            let up = ps[k] as i32;
            let val = med2d(left, up, up_left) + zigzag_decode(zz[k]);
            o |= val;
            cs[k] = val as u16;
            left = val;
            up_left = up;
        }
        c += zz.len();
    }
    *oor = o;
    Ok(())
}

#[inline]
fn reconstruct_med2d_masked_row_scalar(
    cursor: &mut ResidualCursor<'_>,
    frame: &mut [u16],
    m: &[u8],
    r: usize,
    width: usize,
    prev_row_first: &mut i32,
    oor: &mut i32,
) -> Result<(), DepthError> {
    let row_off = r * width;
    let row_byte_off = row_off >> 3;
    let prev_byte_off = (row_off - width) >> 3;
    let mut last_valid = *prev_row_first;
    let mut saw_first = false;
    let mut o = *oor;

    for cb in 0..(width >> 3) {
        let mb = m[row_byte_off + cb];
        if mb == 0 {
            continue;
        }
        let c_base = cb * 8;
        let pmb = m[prev_byte_off + cb];
        let a_in = cb > 0 && (m[row_byte_off + cb - 1] & 0x80) != 0;
        let c_in = cb > 0 && (m[prev_byte_off + cb - 1] & 0x80) != 0;

        if mb == 0xFF && pmb == 0xFF && a_in && c_in {
            let zs = cursor.next_8()?;
            let (top_half, cur_half) = frame.split_at_mut(row_off);
            let prev_row = &top_half[row_off - width..];
            let mut left = cur_half[c_base - 1] as i32;
            let mut up_left = prev_row[c_base - 1] as i32;
            let ps = &prev_row[c_base..c_base + 8];
            let cs = &mut cur_half[c_base..c_base + 8];
            for k in 0..8 {
                let up = ps[k] as i32;
                let val = med2d(left, up, up_left) + zigzag_decode(zs[k]);
                o |= val;
                cs[k] = val as u16;
                left = val;
                up_left = up;
            }
            if !saw_first {
                *prev_row_first = cs[0] as i32;
                saw_first = true;
            }
            last_valid = left;
        } else {
            let mut a_ok = a_in;
            let mut c_ok = c_in;
            let mut left = if a_ok {
                frame[row_off + c_base - 1] as i32
            } else {
                0
            };
            let mut up_left = if c_ok {
                frame[row_off - width + c_base - 1] as i32
            } else {
                0
            };
            for bit in 0..8 {
                let cur_valid = ((mb >> bit) & 1) != 0;
                let b_ok = ((pmb >> bit) & 1) != 0;
                let up = frame[row_off - width + c_base + bit] as i32;
                if cur_valid {
                    let pred = if a_ok && b_ok && c_ok {
                        med2d(left, up, up_left)
                    } else if a_ok && b_ok {
                        (left + up) >> 1
                    } else if a_ok {
                        left
                    } else if b_ok {
                        up
                    } else if c_ok {
                        up_left
                    } else {
                        last_valid
                    };
                    let val = pred + zigzag_decode(cursor.next_zz()?);
                    o |= val;
                    frame[row_off + c_base + bit] = val as u16;
                    if !saw_first {
                        *prev_row_first = val;
                        saw_first = true;
                    }
                    last_valid = val;
                    left = val;
                }
                a_ok = cur_valid;
                c_ok = b_ok;
                up_left = up;
            }
        }
    }
    *oor = o;
    Ok(())
}

#[cfg(any(test, not(all(feature = "simd", target_arch = "x86_64"))))]
#[inline(always)]
fn emit_horiz_row_scalar(cur: &[u16], prev_row_first: i32, out: &mut Vec<u32>) {
    if cur.is_empty() {
        return;
    }
    out.reserve(cur.len());
    let mut left = prev_row_first;
    for &v in cur {
        let x = v as i32;
        out.push(zigzag_encode(x - left));
        left = x;
    }
}

#[cfg(any(test, not(all(feature = "simd", target_arch = "x86_64"))))]
#[inline(always)]
fn emit_temporal_row_scalar(cur: &[u16], prev: &[u16], out: &mut Vec<u32>) {
    out.reserve(cur.len());
    for (&x, &p) in cur.iter().zip(prev.iter()) {
        out.push(zigzag_encode(x as i32 - p as i32));
    }
}

#[cfg(any(test, not(all(feature = "simd", target_arch = "x86_64"))))]
#[inline(always)]
fn pframe_row_sar_scalar(cur: &[u16], prev: &[u16], prev_row_first: i32) -> (u64, u64) {
    let mut sar_i = 0u64;
    let mut sar_t = 0u64;
    let mut left = prev_row_first;
    for (&v, &p) in cur.iter().zip(prev.iter()) {
        let x = v as i32;
        sar_i += (x - left).unsigned_abs() as u64;
        sar_t += (x - p as i32).unsigned_abs() as u64;
        left = x;
    }
    (sar_i, sar_t)
}

// =============================================================================
// Public crate API: intra_sar, predict_intra_encode, predict_pframe_encode,
// reconstruct_intra_stream, reconstruct_pframe_stream
// =============================================================================

/// Evaluate sum-of-absolute-residuals (SAR) for an I-frame using `use_med2d` without allocating.
pub(crate) fn intra_sar(
    frame: &[u16],
    mask: Option<&[u8]>,
    width: usize,
    height: usize,
    use_med2d: bool,
) -> u64 {
    let mut sar = 0u64;
    let mut prev_row_first = 0i32;

    match (mask, use_med2d) {
        (None, false) => {
            for r in 0..height {
                let row = &frame[r * width..(r + 1) * width];
                let mut left = prev_row_first;
                prev_row_first = row[0] as i32;
                for &v in row {
                    let x = v as i32;
                    sar += (x - left).unsigned_abs() as u64;
                    left = x;
                }
            }
        }
        (None, true) => {
            let row0 = &frame[0..width];
            sar += row0[0] as u64;
            for c in 1..width {
                sar += (row0[c] as i32 - row0[c - 1] as i32).unsigned_abs() as u64;
            }
            for r in 1..height {
                let prev = &frame[(r - 1) * width..r * width];
                let cur = &frame[r * width..(r + 1) * width];
                sar += (cur[0] as i32 - prev[0] as i32).unsigned_abs() as u64;
                let mut left = cur[0] as i32;
                let mut up_left = prev[0] as i32;
                for c in 1..width {
                    let up = prev[c] as i32;
                    let x = cur[c] as i32;
                    sar += (x - med2d(left, up, up_left)).unsigned_abs() as u64;
                    left = x;
                    up_left = up;
                }
            }
        }
        (Some(m), false) => {
            for r in 0..height {
                let row_off = r * width;
                let mut left = prev_row_first;
                let mut saw_first = false;
                for c in 0..width {
                    let idx = row_off + c;
                    if mask_is_valid(m, idx) {
                        let x = frame[idx] as i32;
                        sar += (x - left).unsigned_abs() as u64;
                        if !saw_first {
                            prev_row_first = x;
                            saw_first = true;
                        }
                        left = x;
                    }
                }
            }
        }
        (Some(m), true) => {
            for r in 0..height {
                let row_off = r * width;
                let mut last_valid = prev_row_first;
                let mut saw_first = false;
                for c in 0..width {
                    let idx = row_off + c;
                    if mask_is_valid(m, idx) {
                        let x = frame[idx] as i32;
                        let pred = med2d_masked(frame, m, width, r, c, last_valid);
                        sar += (x - pred).unsigned_abs() as u64;
                        if !saw_first {
                            prev_row_first = x;
                            saw_first = true;
                        }
                        last_valid = x;
                    }
                }
            }
        }
    }
    sar
}

/// Encode intra-frame ZigZag residuals into `zz_out`.
pub(crate) fn predict_intra_encode(
    frame: &[u16],
    mask: Option<&[u8]>,
    width: usize,
    height: usize,
    use_med2d: bool,
    zz_out: &mut Vec<u32>,
) {
    zz_out.clear();
    let mut prev_row_first = 0i32;

    match (mask, use_med2d) {
        (None, false) => {
            zz_out.reserve(width * height);
            for r in 0..height {
                let row = &frame[r * width..(r + 1) * width];
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                simd_x86::emit_horiz_row(row, prev_row_first, zz_out);
                #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                emit_horiz_row_scalar(row, prev_row_first, zz_out);
                prev_row_first = row[0] as i32;
            }
        }
        (None, true) => {
            zz_out.reserve(width * height);
            let row0 = &frame[0..width];
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            simd_x86::emit_horiz_row(row0, 0, zz_out);
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            emit_horiz_row_scalar(row0, 0, zz_out);

            for r in 1..height {
                let prev = &frame[(r - 1) * width..r * width];
                let cur = &frame[r * width..(r + 1) * width];
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                simd_x86::emit_med2d_unmasked_row(cur, prev, zz_out);
                #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                {
                    zz_out.push(zigzag_encode(cur[0] as i32 - prev[0] as i32));
                    let mut left = cur[0] as i32;
                    let mut up_left = prev[0] as i32;
                    for c in 1..width {
                        let up = prev[c] as i32;
                        let x = cur[c] as i32;
                        zz_out.push(zigzag_encode(x - med2d(left, up, up_left)));
                        left = x;
                        up_left = up;
                    }
                }
            }
        }
        (Some(m), false) => {
            let byte_aligned = (width & 7) == 0;
            if byte_aligned {
                let row_bytes = width >> 3;
                for r in 0..height {
                    let row_off = r * width;
                    let row_m = &m[r * row_bytes..(r + 1) * row_bytes];
                    let state = mask_row_state(row_m);
                    if state == 0 {
                        continue;
                    }
                    if state == 1 {
                        let row = &frame[row_off..row_off + width];
                        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                        simd_x86::emit_horiz_row(row, prev_row_first, zz_out);
                        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                        emit_horiz_row_scalar(row, prev_row_first, zz_out);
                        prev_row_first = row[0] as i32;
                        continue;
                    }
                    let mut left = prev_row_first;
                    let mut saw_first = false;
                    for (cb, &mb) in row_m.iter().enumerate() {
                        if mb == 0 {
                            continue;
                        }
                        let c_base = cb * 8;
                        if mb == 0xFF {
                            let row_slice = &frame[row_off + c_base..row_off + c_base + 8];
                            if !saw_first {
                                prev_row_first = row_slice[0] as i32;
                                saw_first = true;
                            }
                            for &v in row_slice {
                                let x = v as i32;
                                zz_out.push(zigzag_encode(x - left));
                                left = x;
                            }
                        } else {
                            let mut bits = mb;
                            while bits != 0 {
                                let bit = bits.trailing_zeros() as usize;
                                let x = frame[row_off + c_base + bit] as i32;
                                zz_out.push(zigzag_encode(x - left));
                                if !saw_first {
                                    prev_row_first = x;
                                    saw_first = true;
                                }
                                left = x;
                                bits &= bits - 1;
                            }
                        }
                    }
                }
            } else {
                for r in 0..height {
                    let row_off = r * width;
                    let mut left = prev_row_first;
                    let mut saw_first = false;
                    for c in 0..width {
                        let idx = row_off + c;
                        if mask_is_valid(m, idx) {
                            let x = frame[idx] as i32;
                            zz_out.push(zigzag_encode(x - left));
                            if !saw_first {
                                prev_row_first = x;
                                saw_first = true;
                            }
                            left = x;
                        }
                    }
                }
            }
        }
        (Some(m), true) => {
            let byte_aligned = (width & 7) == 0;
            if byte_aligned {
                let row_bytes = width >> 3;
                // Row 0
                if height > 0 {
                    let mut last_valid = prev_row_first;
                    let mut saw_first = false;
                    let row_m0 = &m[0..row_bytes];
                    for (cb, &mb) in row_m0.iter().enumerate() {
                        let mut bits = mb;
                        let c_base = cb << 3;
                        while bits != 0 {
                            let bit = bits.trailing_zeros() as usize;
                            let c = c_base + bit;
                            let x = frame[c] as i32;
                            let pred = if c > 0 && mask_is_valid(m, c - 1) {
                                frame[c - 1] as i32
                            } else {
                                last_valid
                            };
                            zz_out.push(zigzag_encode(x - pred));
                            if !saw_first {
                                prev_row_first = x;
                                saw_first = true;
                            }
                            last_valid = x;
                            bits &= bits - 1;
                        }
                    }
                }

                // Rows 1..height
                for r in 1..height {
                    let cur_m = &m[r * row_bytes..(r + 1) * row_bytes];
                    let prev_m = &m[(r - 1) * row_bytes..r * row_bytes];
                    let cur_state = mask_row_state(cur_m);
                    if cur_state == 0 {
                        continue;
                    }
                    let cur_row = &frame[r * width..(r + 1) * width];
                    let prev_row = &frame[(r - 1) * width..r * width];
                    if cur_state == 1 && mask_row_state(prev_m) == 1 {
                        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                        simd_x86::emit_med2d_unmasked_row(cur_row, prev_row, zz_out);
                        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                        {
                            zz_out.push(zigzag_encode(cur_row[0] as i32 - prev_row[0] as i32));
                            let mut left = cur_row[0] as i32;
                            let mut up_left = prev_row[0] as i32;
                            for c in 1..width {
                                let up = prev_row[c] as i32;
                                let x = cur_row[c] as i32;
                                zz_out.push(zigzag_encode(x - med2d(left, up, up_left)));
                                left = x;
                                up_left = up;
                            }
                        }
                        prev_row_first = cur_row[0] as i32;
                        continue;
                    }

                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    simd_x86::emit_med2d_masked_row(
                        cur_row,
                        prev_row,
                        cur_m,
                        prev_m,
                        &mut prev_row_first,
                        zz_out,
                    );

                    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                    {
                        let mut last_valid = prev_row_first;
                        let mut saw_first = false;
                        for cb in 0..row_bytes {
                            let mb = cur_m[cb];
                            if mb == 0 {
                                continue;
                            }
                            let c_base = cb << 3;
                            let pmb = prev_m[cb];
                            let a_in = cb > 0 && (cur_m[cb - 1] & 0x80) != 0;
                            let c_in = cb > 0 && (prev_m[cb - 1] & 0x80) != 0;
                            if mb == 0xFF && pmb == 0xFF && a_in && c_in {
                                let cur_s = &cur_row[c_base..c_base + 8];
                                let prev_s = &prev_row[c_base..c_base + 8];
                                let mut left = cur_row[c_base - 1] as i32;
                                let mut up_left = prev_row[c_base - 1] as i32;
                                for k in 0..8 {
                                    let up = prev_s[k] as i32;
                                    let x = cur_s[k] as i32;
                                    zz_out.push(zigzag_encode(x - med2d(left, up, up_left)));
                                    left = x;
                                    up_left = up;
                                }
                                if !saw_first {
                                    prev_row_first = cur_s[0] as i32;
                                    saw_first = true;
                                }
                                last_valid = left;
                            } else {
                                let mut a_ok = a_in;
                                let mut c_ok = c_in;
                                let mut left = if a_ok { cur_row[c_base - 1] as i32 } else { 0 };
                                let mut up_left = if c_ok { prev_row[c_base - 1] as i32 } else { 0 };
                                for bit in 0..8 {
                                    let cur_valid = ((mb >> bit) & 1) != 0;
                                    let b_ok = ((pmb >> bit) & 1) != 0;
                                    let up = prev_row[c_base + bit] as i32;
                                    if cur_valid {
                                        let x = cur_row[c_base + bit] as i32;
                                        let pred = if a_ok && b_ok && c_ok {
                                            med2d(left, up, up_left)
                                        } else if a_ok && b_ok {
                                            (left + up) >> 1
                                        } else if a_ok {
                                            left
                                        } else if b_ok {
                                            up
                                        } else if c_ok {
                                            up_left
                                        } else {
                                            last_valid
                                        };
                                        zz_out.push(zigzag_encode(x - pred));
                                        if !saw_first {
                                            prev_row_first = x;
                                            saw_first = true;
                                        }
                                        last_valid = x;
                                        left = x;
                                    }
                                    a_ok = cur_valid;
                                    c_ok = b_ok;
                                    up_left = up;
                                }
                            }
                        }
                    }
                }
            } else {
                for r in 0..height {
                    let row_off = r * width;
                    let mut last_valid = prev_row_first;
                    let mut saw_first = false;
                    for c in 0..width {
                        let idx = row_off + c;
                        if mask_is_valid(m, idx) {
                            let x = frame[idx] as i32;
                            let pred = med2d_masked(frame, m, width, r, c, last_valid);
                            zz_out.push(zigzag_encode(x - pred));
                            if !saw_first {
                                prev_row_first = x;
                                saw_first = true;
                            }
                            last_valid = x;
                        }
                    }
                }
            }
        }
    }
}

/// Encode a P-frame with per-row adaptive intra vs temporal selection by minimum SAR.
/// Evaluates SAR first (SIMD on whole-valid horizontal rows) and emits ONLY the winning row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_pframe_encode(
    frame: &[u16],
    mask: Option<&[u8]>,
    prev_frame: &[u16],
    prev_mask: Option<&[u8]>,
    width: usize,
    height: usize,
    use_med2d: bool,
    row_modes_out: &mut Vec<u8>,
    zz_out: &mut Vec<u32>,
) {
    zz_out.clear();
    row_modes_out.clear();
    row_modes_out.resize(height.div_ceil(8), 0);

    let mut prev_row_first = 0i32;
    let byte_aligned = (width & 7) == 0;

    // Fast SAR-first path for horizontal-delta P-frames (both unmasked and byte-aligned masked).
    if !use_med2d && (mask.is_none() || byte_aligned) && (prev_mask.is_none() || byte_aligned) {
        let row_bytes = width >> 3;
        for r in 0..height {
            let row_off = r * width;
            let cur_row = &frame[row_off..row_off + width];
            let prev_row = &prev_frame[row_off..row_off + width];

            let cur_state = match mask {
                None => 1u8,
                Some(m) => mask_row_state(&m[r * row_bytes..(r + 1) * row_bytes]),
            };
            if cur_state == 0 {
                continue;
            }
            let prev_state = match prev_mask {
                None => 1u8,
                Some(pm) => mask_row_state(&pm[r * row_bytes..(r + 1) * row_bytes]),
            };

            // Whole-row all-valid current row
            if cur_state == 1 {
                if prev_state == 0 {
                    // No valid reference pixels -> sar_temp == sar_intra -> intra wins strictly
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    simd_x86::emit_horiz_row(cur_row, prev_row_first, zz_out);
                    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                    emit_horiz_row_scalar(cur_row, prev_row_first, zz_out);
                    prev_row_first = cur_row[0] as i32;
                    continue;
                }
                if prev_state == 1 {
                    // Both current and previous rows are 100% valid (primary LiDAR hot path!)
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    let (sar_intra, sar_temp) =
                        simd_x86::pframe_row_sar(cur_row, prev_row, prev_row_first);
                    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                    let (sar_intra, sar_temp) =
                        pframe_row_sar_scalar(cur_row, prev_row, prev_row_first);

                    if sar_temp < sar_intra {
                        row_modes_out[r >> 3] |= 1u8 << (r & 7);
                        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                        simd_x86::emit_temporal_row(cur_row, prev_row, zz_out);
                        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                        emit_temporal_row_scalar(cur_row, prev_row, zz_out);
                    } else {
                        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                        simd_x86::emit_horiz_row(cur_row, prev_row_first, zz_out);
                        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                        emit_horiz_row_scalar(cur_row, prev_row_first, zz_out);
                    }
                    prev_row_first = cur_row[0] as i32;
                    continue;
                }
            }

            // Mixed row: pass 1 evaluates SAR without allocating temp buffers; pass 2 emits winner.
            let cur_m = mask.map(|m| &m[r * row_bytes..(r + 1) * row_bytes]);
            let prev_m = prev_mask.map(|pm| &pm[r * row_bytes..(r + 1) * row_bytes]);

            let mut sar_intra = 0u64;
            let mut sar_temp = 0u64;
            let mut left = prev_row_first;
            for cb in 0..row_bytes {
                let mb = cur_m.map_or(0xFF, |cm| cm[cb]);
                if mb == 0 {
                    continue;
                }
                let pmb = prev_m.map_or(0xFF, |pm| pm[cb]);
                let c_base = cb << 3;
                if mb == 0xFF && pmb == 0xFF {
                    for k in 0..8 {
                        let x = cur_row[c_base + k] as i32;
                        sar_intra += (x - left).unsigned_abs() as u64;
                        sar_temp += (x - prev_row[c_base + k] as i32).unsigned_abs() as u64;
                        left = x;
                    }
                } else {
                    let mut bits = mb;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        let c = c_base + bit;
                        let x = cur_row[c] as i32;
                        let d_i = x - left;
                        let d_t = if ((pmb >> bit) & 1) != 0 {
                            x - prev_row[c] as i32
                        } else {
                            d_i
                        };
                        sar_intra += d_i.unsigned_abs() as u64;
                        sar_temp += d_t.unsigned_abs() as u64;
                        left = x;
                        bits &= bits - 1;
                    }
                }
            }

            let use_temp = sar_temp < sar_intra;
            if use_temp {
                row_modes_out[r >> 3] |= 1u8 << (r & 7);
            }
            let mut left = prev_row_first;
            let mut saw_first = false;
            for cb in 0..row_bytes {
                let mb = cur_m.map_or(0xFF, |cm| cm[cb]);
                if mb == 0 {
                    continue;
                }
                let pmb = prev_m.map_or(0xFF, |pm| pm[cb]);
                let c_base = cb << 3;
                if mb == 0xFF {
                    if !saw_first {
                        prev_row_first = cur_row[c_base] as i32;
                        saw_first = true;
                    }
                    if use_temp && pmb == 0xFF {
                        for k in 0..8 {
                            let x = cur_row[c_base + k] as i32;
                            zz_out.push(zigzag_encode(x - prev_row[c_base + k] as i32));
                        }
                        left = cur_row[c_base + 7] as i32;
                    } else if !use_temp {
                        for k in 0..8 {
                            let x = cur_row[c_base + k] as i32;
                            zz_out.push(zigzag_encode(x - left));
                            left = x;
                        }
                    } else {
                        for bit in 0..8 {
                            let c = c_base + bit;
                            let x = cur_row[c] as i32;
                            let d = if ((pmb >> bit) & 1) != 0 {
                                x - prev_row[c] as i32
                            } else {
                                x - left
                            };
                            zz_out.push(zigzag_encode(d));
                            left = x;
                        }
                    }
                } else {
                    let mut bits = mb;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        let c = c_base + bit;
                        let x = cur_row[c] as i32;
                        let d = if use_temp && ((pmb >> bit) & 1) != 0 {
                            x - prev_row[c] as i32
                        } else {
                            x - left
                        };
                        zz_out.push(zigzag_encode(d));
                        if !saw_first {
                            prev_row_first = x;
                            saw_first = true;
                        }
                        left = x;
                        bits &= bits - 1;
                    }
                }
            }
        }
        return;
    }

    // General path (MED_2D P-frames or non-byte-aligned horizontal P-frames): SAR pass then emit winner.
    for r in 0..height {
        let row_off = r * width;
        let mut sar_intra = 0u64;
        let mut sar_temp = 0u64;
        let mut last_valid = prev_row_first;

        for c in 0..width {
            let idx = row_off + c;
            let cur_valid = match mask {
                None => true,
                Some(m) => mask_is_valid(m, idx),
            };
            if !cur_valid {
                continue;
            }
            let x = frame[idx] as i32;
            let spatial_pred = if use_med2d {
                match mask {
                    None => {
                        if r == 0 && c == 0 {
                            0
                        } else if r == 0 {
                            frame[row_off + c - 1] as i32
                        } else if c == 0 {
                            frame[row_off - width] as i32
                        } else {
                            med2d(
                                frame[row_off + c - 1] as i32,
                                frame[row_off - width + c] as i32,
                                frame[row_off - width + c - 1] as i32,
                            )
                        }
                    }
                    Some(m) => med2d_masked(frame, m, width, r, c, last_valid),
                }
            } else {
                last_valid
            };

            let d_intra = x - spatial_pred;
            sar_intra += d_intra.unsigned_abs() as u64;

            let prev_valid = match prev_mask {
                None => true,
                Some(pm) => mask_is_valid(pm, idx),
            };
            let d_temp = if prev_valid {
                x - prev_frame[idx] as i32
            } else {
                d_intra
            };
            sar_temp += d_temp.unsigned_abs() as u64;
            last_valid = x;
        }

        let use_temp = sar_temp < sar_intra;
        if use_temp {
            row_modes_out[r >> 3] |= 1u8 << (r & 7);
        }

        let mut last_valid = prev_row_first;
        let mut saw_first = false;
        for c in 0..width {
            let idx = row_off + c;
            let cur_valid = match mask {
                None => true,
                Some(m) => mask_is_valid(m, idx),
            };
            if !cur_valid {
                continue;
            }
            let x = frame[idx] as i32;
            let prev_valid = match prev_mask {
                None => true,
                Some(pm) => mask_is_valid(pm, idx),
            };
            let pred = if use_temp && prev_valid {
                prev_frame[idx] as i32
            } else if use_med2d {
                match mask {
                    None => {
                        if r == 0 && c == 0 {
                            0
                        } else if r == 0 {
                            frame[row_off + c - 1] as i32
                        } else if c == 0 {
                            frame[row_off - width] as i32
                        } else {
                            med2d(
                                frame[row_off + c - 1] as i32,
                                frame[row_off - width + c] as i32,
                                frame[row_off - width + c - 1] as i32,
                            )
                        }
                    }
                    Some(m) => med2d_masked(frame, m, width, r, c, last_valid),
                }
            } else {
                last_valid
            };
            zz_out.push(zigzag_encode(x - pred));
            if !saw_first {
                prev_row_first = x;
                saw_first = true;
            }
            last_valid = x;
        }
    }
}

#[inline(always)]
fn reconstruct_u16(pred: i32, zz: u32) -> Result<u16, DepthError> {
    let val = pred + zigzag_decode(zz);
    if (val & !0xFFFF) != 0 {
        return Err(DepthError::CorruptStream(
            "reconstructed pixel out of u16 range",
        ));
    }
    Ok(val as u16)
}

/// Reconstruct an intra-frame directly from a streaming residual cursor.
pub(crate) fn reconstruct_intra_stream(
    cursor: &mut ResidualCursor<'_>,
    mask: Option<&[u8]>,
    width: usize,
    height: usize,
    zero_value: u16,
    use_med2d: bool,
) -> Result<Vec<u16>, DepthError> {
    let pixel_count = width * height;
    let mut frame = vec![zero_value; pixel_count];
    let mut prev_row_first = 0i32;
    let mut oor = 0i32;

    match (mask, use_med2d) {
        (None, false) => {
            for r in 0..height {
                let row = &mut frame[r * width..(r + 1) * width];
                let mut left = prev_row_first;
                horiz_prefix_sum_row_stream(cursor, row, &mut left, &mut oor)?;
                prev_row_first = row[0] as i32;
            }
        }
        (None, true) => {
            // Row 0: horizontal prefix sum starting from 0
            let mut left0 = 0i32;
            horiz_prefix_sum_row_stream(cursor, &mut frame[..width], &mut left0, &mut oor)?;

            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            simd_x86::reconstruct_med2d_unmasked_rows(cursor, &mut frame, width, height, &mut oor)?;

            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            {
                for r in 1..height {
                    reconstruct_med2d_unmasked_row_scalar(cursor, &mut frame, r, width, &mut oor)?;
                }
            }
        }
        (Some(m), false) => {
            let byte_aligned = (width & 7) == 0;
            if byte_aligned {
                let row_bytes = width >> 3;
                for r in 0..height {
                    let row_off = r * width;
                    let row_m = &m[r * row_bytes..(r + 1) * row_bytes];
                    let state = mask_row_state(row_m);
                    if state == 0 {
                        continue;
                    }
                    if state == 1 {
                        let row = &mut frame[row_off..row_off + width];
                        let mut left = prev_row_first;
                        horiz_prefix_sum_row_stream(cursor, row, &mut left, &mut oor)?;
                        prev_row_first = row[0] as i32;
                        continue;
                    }
                    let mut left = prev_row_first;
                    let mut saw_first = false;
                    let mut cb = 0usize;
                    while cb < row_bytes {
                        let mb = row_m[cb];
                        if mb == 0 {
                            cb += 1;
                            continue;
                        }
                        if mb == 0xFF {
                            let run_start = cb;
                            while cb < row_bytes && row_m[cb] == 0xFF {
                                cb += 1;
                            }
                            let c0 = run_start << 3;
                            let c1 = cb << 3;
                            let dst = &mut frame[row_off + c0..row_off + c1];
                            horiz_prefix_sum_row_stream(cursor, dst, &mut left, &mut oor)?;
                            if !saw_first {
                                prev_row_first = dst[0] as i32;
                                saw_first = true;
                            }
                            continue;
                        }
                        let c_base = cb << 3;
                        let mut bits = mb;
                        while bits != 0 {
                            let bit = bits.trailing_zeros() as usize;
                            left += zigzag_decode(cursor.next_zz()?);
                            oor |= left;
                            frame[row_off + c_base + bit] = left as u16;
                            if !saw_first {
                                prev_row_first = left;
                                saw_first = true;
                            }
                            bits &= bits - 1;
                        }
                        cb += 1;
                    }
                }
            } else {
                for r in 0..height {
                    let row_off = r * width;
                    let mut left = prev_row_first;
                    let mut saw_first = false;
                    for c in 0..width {
                        let idx = row_off + c;
                        if mask_is_valid(m, idx) {
                            left += zigzag_decode(cursor.next_zz()?);
                            oor |= left;
                            frame[idx] = left as u16;
                            if !saw_first {
                                prev_row_first = left;
                                saw_first = true;
                            }
                        }
                    }
                }
            }
        }
        (Some(m), true) => {
            let byte_aligned = (width & 7) == 0;
            if byte_aligned {
                let row_bytes = width >> 3;
                // Row 0
                if height > 0 {
                    let mut last_valid = prev_row_first;
                    let mut saw_first = false;
                    let row_m0 = &m[0..row_bytes];
                    for (cb, &mb) in row_m0.iter().enumerate() {
                        let mut bits = mb;
                        let c_base = cb << 3;
                        while bits != 0 {
                            let bit = bits.trailing_zeros() as usize;
                            let c = c_base + bit;
                            let pred = if c > 0 && mask_is_valid(m, c - 1) {
                                frame[c - 1] as i32
                            } else {
                                last_valid
                            };
                            let val = pred + zigzag_decode(cursor.next_zz()?);
                            oor |= val;
                            frame[c] = val as u16;
                            if !saw_first {
                                prev_row_first = val;
                                saw_first = true;
                            }
                            last_valid = val;
                            bits &= bits - 1;
                        }
                    }
                }

                // Rows 1..height
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                simd_x86::reconstruct_med2d_masked_rows(
                    cursor,
                    &mut frame,
                    m,
                    width,
                    height,
                    zero_value,
                    &mut prev_row_first,
                    &mut oor,
                )?;

                #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                {
                    for r in 1..height {
                        reconstruct_med2d_masked_row_scalar(
                            cursor,
                            &mut frame,
                            m,
                            r,
                            width,
                            &mut prev_row_first,
                            &mut oor,
                        )?;
                    }
                }
            } else {
                for r in 0..height {
                    let row_off = r * width;
                    let mut last_valid = prev_row_first;
                    let mut saw_first = false;
                    for c in 0..width {
                        let idx = row_off + c;
                        if mask_is_valid(m, idx) {
                            let pred = med2d_masked(&frame, m, width, r, c, last_valid);
                            let val = pred + zigzag_decode(cursor.next_zz()?);
                            oor |= val;
                            frame[idx] = val as u16;
                            if !saw_first {
                                prev_row_first = val;
                                saw_first = true;
                            }
                            last_valid = val;
                        }
                    }
                }
            }
        }
    }

    if (oor & !0xFFFF) != 0 {
        return Err(DepthError::CorruptStream(
            "reconstructed pixel out of u16 range",
        ));
    }
    Ok(frame)
}

/// Reconstruct a P-frame directly from a streaming residual cursor.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct_pframe_stream(
    cursor: &mut ResidualCursor<'_>,
    mask: Option<&[u8]>,
    row_modes: &[u8],
    prev_frame: &[u16],
    prev_mask: Option<&[u8]>,
    width: usize,
    height: usize,
    zero_value: u16,
    use_med2d: bool,
) -> Result<Vec<u16>, DepthError> {
    let expected_row_bytes = height.div_ceil(8);
    if row_modes.len() != expected_row_bytes {
        return Err(DepthError::CorruptStream("row_mode length mismatch"));
    }
    let rem = height & 7;
    if rem != 0 {
        let tail_mask = (1u8 << rem) - 1;
        if (row_modes[expected_row_bytes - 1] & !tail_mask) != 0 {
            return Err(DepthError::CorruptStream(
                "nonzero padding bits in row_mode mask",
            ));
        }
    }

    let pixel_count = width * height;
    let mut frame = vec![zero_value; pixel_count];
    let mut prev_row_first = 0i32;
    let byte_aligned = (width & 7) == 0;
    let row_bytes = width >> 3;
    let mut oor = 0i32;

    for r in 0..height {
        let row_off = r * width;
        let is_temporal = ((row_modes[r >> 3] >> (r & 7)) & 1) != 0;

        // Whole-row fast paths for unmasked or byte-aligned masked frames
        let cur_state = match mask {
            None => 1u8,
            Some(m) if byte_aligned => mask_row_state(&m[r * row_bytes..(r + 1) * row_bytes]),
            Some(_) => 2u8,
        };
        if cur_state == 0 {
            continue;
        }
        let prev_state = match prev_mask {
            None => 1u8,
            Some(pm) if byte_aligned => mask_row_state(&pm[r * row_bytes..(r + 1) * row_bytes]),
            Some(_) => 2u8,
        };

        // 1. Whole-row all-valid temporal row (both current & prev valid)
        if cur_state == 1 && is_temporal && prev_state == 1 {
            let prev_row = &prev_frame[row_off..row_off + width];
            let cur_row = &mut frame[row_off..row_off + width];
            temporal_add_row_stream(cursor, prev_row, cur_row, &mut oor)?;
            prev_row_first = cur_row[0] as i32;
            continue;
        }

        // 2. Whole-row all-valid horizontal-delta intra row (59.4% of LiDAR P-frames!)
        if cur_state == 1 && !use_med2d && (!is_temporal || prev_state == 0) {
            let cur_row = &mut frame[row_off..row_off + width];
            let mut left = prev_row_first;
            horiz_prefix_sum_row_stream(cursor, cur_row, &mut left, &mut oor)?;
            prev_row_first = cur_row[0] as i32;
            continue;
        }

        // 3. Whole-row all-valid MED_2D intra row (unmasked or all-valid prev row)
        if cur_state == 1 && use_med2d && (!is_temporal || prev_state == 0) {
            if r == 0 {
                let cur_row = &mut frame[0..width];
                let mut left = 0i32;
                horiz_prefix_sum_row_stream(cursor, cur_row, &mut left, &mut oor)?;
                prev_row_first = cur_row[0] as i32;
                continue;
            }
            let prev_cur_row_all_valid = match mask {
                None => true,
                Some(m) => mask_row_state(&m[(r - 1) * row_bytes..r * row_bytes]) == 1,
            };
            if prev_cur_row_all_valid {
                reconstruct_med2d_unmasked_row_scalar(cursor, &mut frame, r, width, &mut oor)?;
                prev_row_first = frame[row_off] as i32;
                continue;
            }
        }

        // 4. Byte-aligned mixed-mask fast paths for horizontal-delta intra & temporal rows
        if byte_aligned {
            if !is_temporal && !use_med2d {
                if let Some(m) = mask {
                    let row_m = &m[r * row_bytes..(r + 1) * row_bytes];
                    let mut left = prev_row_first;
                    let mut saw_first = false;
                    let mut cb = 0usize;
                    while cb < row_bytes {
                        let mb = row_m[cb];
                        if mb == 0 {
                            cb += 1;
                            continue;
                        }
                        if mb == 0xFF {
                            let run_start = cb;
                            while cb < row_bytes && row_m[cb] == 0xFF {
                                cb += 1;
                            }
                            let c0 = run_start << 3;
                            let c1 = cb << 3;
                            let dst = &mut frame[row_off + c0..row_off + c1];
                            horiz_prefix_sum_row_stream(cursor, dst, &mut left, &mut oor)?;
                            if !saw_first {
                                prev_row_first = dst[0] as i32;
                                saw_first = true;
                            }
                            continue;
                        }
                        let c_base = cb << 3;
                        let mut bits = mb;
                        while bits != 0 {
                            let bit = bits.trailing_zeros() as usize;
                            left += zigzag_decode(cursor.next_zz()?);
                            oor |= left;
                            frame[row_off + c_base + bit] = left as u16;
                            if !saw_first {
                                prev_row_first = left;
                                saw_first = true;
                            }
                            bits &= bits - 1;
                        }
                        cb += 1;
                    }
                    continue;
                }
            }

            if !is_temporal && use_med2d && r > 0 {
                if let Some(m) = mask {
                    reconstruct_med2d_masked_row_scalar(
                        cursor,
                        &mut frame,
                        m,
                        r,
                        width,
                        &mut prev_row_first,
                        &mut oor,
                    )?;
                    continue;
                }
            }

            if is_temporal {
                if let (Some(m), Some(pm)) = (mask, prev_mask) {
                    let row_m = &m[r * row_bytes..(r + 1) * row_bytes];
                    let prev_m = &pm[r * row_bytes..(r + 1) * row_bytes];
                    let mut last_valid = prev_row_first;
                    let mut saw_first = false;
                    let mut cb = 0usize;
                    while cb < row_bytes {
                        let mb = row_m[cb];
                        if mb == 0 {
                            cb += 1;
                            continue;
                        }
                        if mb == 0xFF && prev_m[cb] == 0xFF {
                            let run_start = cb;
                            while cb < row_bytes && row_m[cb] == 0xFF && prev_m[cb] == 0xFF {
                                cb += 1;
                            }
                            let c0 = run_start << 3;
                            let c1 = cb << 3;
                            let ps = &prev_frame[row_off + c0..row_off + c1];
                            let cs = &mut frame[row_off + c0..row_off + c1];
                            temporal_add_row_stream(cursor, ps, cs, &mut oor)?;
                            if !saw_first {
                                prev_row_first = cs[0] as i32;
                                saw_first = true;
                            }
                            last_valid = cs[cs.len() - 1] as i32;
                            continue;
                        }
                        let pmb = prev_m[cb];
                        let c_base = cb << 3;
                        let mut bits = mb;
                        while bits != 0 {
                            let bit = bits.trailing_zeros() as usize;
                            let c = c_base + bit;
                            let idx = row_off + c;
                            let pred = if ((pmb >> bit) & 1) != 0 {
                                prev_frame[idx] as i32
                            } else if use_med2d {
                                med2d_masked(&frame, m, width, r, c, last_valid)
                            } else {
                                last_valid
                            };
                            let val = pred + zigzag_decode(cursor.next_zz()?);
                            oor |= val;
                            frame[idx] = val as u16;
                            if !saw_first {
                                prev_row_first = val;
                                saw_first = true;
                            }
                            last_valid = val;
                            bits &= bits - 1;
                        }
                        cb += 1;
                    }
                    continue;
                }
            }
        }

        // 5. General fallback (non-byte-aligned or mixed Option masks)
        let mut last_valid = prev_row_first;
        let mut saw_first = false;
        for c in 0..width {
            let idx = row_off + c;
            let cur_valid = match mask {
                None => true,
                Some(m) => mask_is_valid(m, idx),
            };
            if !cur_valid {
                continue;
            }

            let z = cursor.next_zz()?;
            let pred = if is_temporal
                && match prev_mask {
                    None => true,
                    Some(pm) => mask_is_valid(pm, idx),
                } {
                prev_frame[idx] as i32
            } else if use_med2d {
                match mask {
                    None => {
                        if r == 0 && c == 0 {
                            0
                        } else if r == 0 {
                            frame[row_off + c - 1] as i32
                        } else if c == 0 {
                            frame[row_off - width] as i32
                        } else {
                            med2d(
                                frame[row_off + c - 1] as i32,
                                frame[row_off - width + c] as i32,
                                frame[row_off - width + c - 1] as i32,
                            )
                        }
                    }
                    Some(m) => med2d_masked(&frame, m, width, r, c, last_valid),
                }
            } else {
                last_valid
            };

            let v = reconstruct_u16(pred, z)?;
            frame[idx] = v;
            let x = v as i32;
            if !saw_first {
                prev_row_first = x;
                saw_first = true;
            }
            last_valid = x;
        }
    }

    if (oor & !0xFFFF) != 0 {
        return Err(DepthError::CorruptStream(
            "reconstructed pixel out of u16 range",
        ));
    }
    Ok(frame)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mask::extract_zero_mask;

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 32) as u32
    }

    fn ref_intra_encode_scalar(
        frame: &[u16],
        mask: Option<&[u8]>,
        width: usize,
        height: usize,
        use_med2d: bool,
    ) -> Vec<u32> {
        let mut zz = Vec::new();
        let mut prev_row_first = 0i32;
        for r in 0..height {
            let row_off = r * width;
            let mut last_valid = prev_row_first;
            let mut saw_first = false;
            for c in 0..width {
                let idx = row_off + c;
                if let Some(m) = mask {
                    if !mask_is_valid(m, idx) {
                        continue;
                    }
                }
                let x = frame[idx] as i32;
                let pred = if use_med2d {
                    match mask {
                        None => {
                            if r == 0 && c == 0 {
                                0
                            } else if r == 0 {
                                frame[row_off + c - 1] as i32
                            } else if c == 0 {
                                frame[row_off - width] as i32
                            } else {
                                med2d(
                                    frame[row_off + c - 1] as i32,
                                    frame[row_off - width + c] as i32,
                                    frame[row_off - width + c - 1] as i32,
                                )
                            }
                        }
                        Some(m) => med2d_masked(frame, m, width, r, c, last_valid),
                    }
                } else {
                    last_valid
                };
                zz.push(zigzag_encode(x - pred));
                if !saw_first {
                    prev_row_first = x;
                    saw_first = true;
                }
                last_valid = x;
            }
        }
        zz
    }

    fn ref_pframe_encode_scalar(
        frame: &[u16],
        mask: Option<&[u8]>,
        prev_frame: &[u16],
        prev_mask: Option<&[u8]>,
        width: usize,
        height: usize,
        use_med2d: bool,
    ) -> (Vec<u8>, Vec<u32>) {
        let mut row_modes = vec![0u8; height.div_ceil(8)];
        let mut zz_out = Vec::new();
        let mut prev_row_first = 0i32;
        for r in 0..height {
            let row_off = r * width;
            let mut intra = Vec::new();
            let mut temp = Vec::new();
            let mut sar_i = 0u64;
            let mut sar_t = 0u64;
            let mut last_valid = prev_row_first;
            let mut saw_first = false;
            for c in 0..width {
                let idx = row_off + c;
                if let Some(m) = mask {
                    if !mask_is_valid(m, idx) {
                        continue;
                    }
                }
                let x = frame[idx] as i32;
                let sp = if use_med2d {
                    match mask {
                        None => {
                            if r == 0 && c == 0 {
                                0
                            } else if r == 0 {
                                frame[row_off + c - 1] as i32
                            } else if c == 0 {
                                frame[row_off - width] as i32
                            } else {
                                med2d(
                                    frame[row_off + c - 1] as i32,
                                    frame[row_off - width + c] as i32,
                                    frame[row_off - width + c - 1] as i32,
                                )
                            }
                        }
                        Some(m) => med2d_masked(frame, m, width, r, c, last_valid),
                    }
                } else {
                    last_valid
                };
                let di = x - sp;
                sar_i += di.unsigned_abs() as u64;
                intra.push(zigzag_encode(di));
                let pv = prev_mask.is_none_or(|pm| mask_is_valid(pm, idx));
                let dt = if pv { x - prev_frame[idx] as i32 } else { di };
                sar_t += dt.unsigned_abs() as u64;
                temp.push(zigzag_encode(dt));
                if !saw_first {
                    prev_row_first = x;
                    saw_first = true;
                }
                last_valid = x;
            }
            if sar_t < sar_i {
                row_modes[r >> 3] |= 1u8 << (r & 7);
                zz_out.extend_from_slice(&temp);
            } else {
                zz_out.extend_from_slice(&intra);
            }
        }
        (row_modes, zz_out)
    }

    #[test]
    fn intra_and_pframe_bit_exact_against_reference() {
        let mut seed = 0xDEAD_BEEF_1234_5678u64;
        let shapes = [
            (1, 1),
            (7, 5),
            (8, 9),
            (16, 17),
            (24, 18),
            (32, 33),
            (40, 25),
            (64, 48),
            (137, 23),
        ];

        for &(w, h) in &shapes {
            let n = w * h;
            for mode in 0..5 {
                let mut f0 = vec![0u16; n];
                let mut f1 = vec![0u16; n];
                let zero_val = if mode == 4 { 65535u16 } else { 0u16 };
                for r in 0..h {
                    for c in 0..w {
                        let idx = r * w + c;
                        let roll = lcg(&mut seed) % 100;
                        let v0 = match mode {
                            0 => ((r * 31 + c * 7 + (lcg(&mut seed) % 15) as usize) % 65534 + 1) as u16,
                            // Extreme values testing wide +/-65535 residuals!
                            1 => if (r + c) & 1 == 0 { 65535 } else { 1 },
                            // 2% random dropouts + top sky band
                            2 => if r < 3 || roll < 2 { 0 } else { (1000 + r * 20 + c * 3) as u16 },
                            // 50% Swiss-cheese holes + delayed first_col
                            3 => if (r == 5 && c < 20) || roll < 50 { 0 } else { (500 + (lcg(&mut seed) % 4000)) as u16 },
                            // Custom zero_value = 65535
                            _ => if roll < 20 { 65535 } else { (lcg(&mut seed) % 65535) as u16 },
                        };
                        f0[idx] = v0;
                        f1[idx] = if v0 == zero_val {
                            zero_val
                        } else if mode == 1 {
                            65535 - v0
                        } else {
                            let d = (lcg(&mut seed) % 11) as i32 - 5;
                            let cand = (v0 as i32 + d).clamp(0, 65535) as u16;
                            if cand == zero_val { v0 } else { cand }
                        };
                    }
                }

                let (m0_vec, vc0) = extract_zero_mask(&f0, zero_val);
                let (m1_vec, vc1) = extract_zero_mask(&f1, zero_val);
                let m0 = if vc0 as usize == n { None } else { Some(m0_vec.as_slice()) };
                let m1 = if vc1 as usize == n { None } else { Some(m1_vec.as_slice()) };

                for &use_med2d in &[false, true] {
                    // 1. Intra encode equivalence
                    let ref_zz = ref_intra_encode_scalar(&f0, m0, w, h, use_med2d);
                    let mut got_zz = Vec::new();
                    predict_intra_encode(&f0, m0, w, h, use_med2d, &mut got_zz);
                    assert_eq!(got_zz, ref_zz, "intra encode mismatch {w}x{h} mode={mode} med={use_med2d}");

                    // 2. Intra decode equivalence via PFOR cursor
                    let mut pfor_bytes = Vec::new();
                    crate::pfor::encode_pfor_residuals(&got_zz, &mut pfor_bytes);
                    let mut lut = [0u32; RANS_LUT_LEN];
                    let mut chunk = [0u32; STREAM_CHUNK];
                    let mut cursor = ResidualCursor::new(&pfor_bytes, got_zz.len(), false, &mut lut, &mut chunk).unwrap();
                    let dec0 = reconstruct_intra_stream(&mut cursor, m0, w, h, zero_val, use_med2d).unwrap();
                    cursor.finish().unwrap();
                    assert_eq!(dec0, f0, "intra decode mismatch {w}x{h} mode={mode} med={use_med2d}");

                    // 3. P-frame encode equivalence
                    let (ref_rm, ref_pzz) = ref_pframe_encode_scalar(&f1, m1, &f0, m0, w, h, use_med2d);
                    let mut got_rm = Vec::new();
                    let mut got_pzz = Vec::new();
                    predict_pframe_encode(&f1, m1, &f0, m0, w, h, use_med2d, &mut got_rm, &mut got_pzz);
                    assert_eq!(got_rm, ref_rm, "pframe row_modes mismatch {w}x{h} mode={mode} med={use_med2d}");
                    assert_eq!(got_pzz, ref_pzz, "pframe zz mismatch {w}x{h} mode={mode} med={use_med2d}");

                    // 4. P-frame decode equivalence
                    pfor_bytes.clear();
                    crate::pfor::encode_pfor_residuals(&got_pzz, &mut pfor_bytes);
                    let mut cursor = ResidualCursor::new(&pfor_bytes, got_pzz.len(), false, &mut lut, &mut chunk).unwrap();
                    let dec1 = reconstruct_pframe_stream(&mut cursor, m1, &got_rm, &f0, m0, w, h, zero_val, use_med2d).unwrap();
                    cursor.finish().unwrap();
                    assert_eq!(dec1, f1, "pframe decode mismatch {w}x{h} mode={mode} med={use_med2d}");
                }
            }
        }
    }

    #[test]
    fn oor_corrupt_residuals_rejected_in_all_paths() {
        let w = 32usize;
        let h = 20usize;
        let n = w * h;
        let mut pixels = vec![100u16; n];
        pixels[3 * w + 19] = 0; // mask hole for masked test
        let (mask_vec, vc) = extract_zero_mask(&pixels, 0);

        for &use_med2d in &[false, true] {
            for &masked in &[false, true] {
                let m = if masked { Some(mask_vec.as_slice()) } else { None };
                let mut zz = Vec::new();
                predict_intra_encode(&pixels, m, w, h, use_med2d, &mut zz);
                assert_eq!(zz.len(), if masked { vc as usize } else { n });

                // Corrupt pixel in middle of wavefront strip to underflow (< 0) and overflow (> 65535)
                for &bad_delta in &[-200i32, 65500i32, -40000i32, 70000i32] {
                    let mut bad_zz = zz.clone();
                    let target = bad_zz.len() / 2;
                    bad_zz[target] = zigzag_encode(bad_delta);
                    let mut pfor_bytes = Vec::new();
                    crate::pfor::encode_pfor_residuals(&bad_zz, &mut pfor_bytes);
                    let mut lut = [0u32; RANS_LUT_LEN];
                    let mut chunk = [0u32; STREAM_CHUNK];
                    let mut cursor = ResidualCursor::new(&pfor_bytes, bad_zz.len(), false, &mut lut, &mut chunk).unwrap();
                    let res = reconstruct_intra_stream(&mut cursor, m, w, h, 0, use_med2d);
                    assert!(
                        matches!(res, Err(DepthError::CorruptStream(_))),
                        "expected OOR error for med={use_med2d} masked={masked} delta={bad_delta}"
                    );
                }
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[test]
    fn sse2_and_avx2_kernels_match_scalar_exactly() {
        let mut seed = 0x1122_3344_5566_7788u64;
        let w = 64usize;
        let h = 25usize;
        let n = w * h;
        let mut cur = vec![0u16; n];
        let mut prev = vec![0u16; n];
        for i in 0..n {
            cur[i] = ((lcg(&mut seed) % 65534) + 1) as u16;
            prev[i] = ((lcg(&mut seed) % 65534) + 1) as u16;
        }
        // Test SSE2 vs AVX2 vs scalar on row helpers
        let (sc_i, sc_t) = pframe_row_sar_scalar(&cur[..w], &prev[..w], 1234);
        let (s2_i, s2_t) = unsafe { simd_x86::pframe_row_sar_sse2(&cur[..w], &prev[..w], 1234) };
        assert_eq!((s2_i, s2_t), (sc_i, sc_t));

        let mut sc_h = Vec::new();
        let mut s2_h = Vec::new();
        emit_horiz_row_scalar(&cur[..w], 1234, &mut sc_h);
        unsafe { simd_x86::emit_horiz_row_sse2(&cur[..w], 1234, &mut s2_h) };
        assert_eq!(s2_h, sc_h);

        let mut sc_tvec = Vec::new();
        let mut s2_tvec = Vec::new();
        emit_temporal_row_scalar(&cur[..w], &prev[..w], &mut sc_tvec);
        unsafe { simd_x86::emit_temporal_row_sse2(&cur[..w], &prev[..w], &mut s2_tvec) };
        assert_eq!(s2_tvec, sc_tvec);

        let mut out_sc = vec![0u16; w];
        let mut out_s2 = vec![0u16; w];
        let (mut l1, mut o1) = (1234i32, 0i32);
        let (mut l2, mut o2) = (1234i32, 0i32);
        horiz_prefix_sum_u16_scalar(&sc_h, &mut out_sc, &mut l1, &mut o1);
        unsafe { simd_x86::horiz_prefix_sum_u16_sse2(&sc_h, &mut out_s2, &mut l2, &mut o2) };
        assert_eq!(out_s2, cur[..w]);
        assert_eq!((out_s2, l2), (out_sc, l1));
        assert_eq!(o2 & !0xFFFF, 0);

        let mut tout_sc = vec![0u16; w];
        let mut to1 = 0i32;
        temporal_add_u16_scalar(&prev[..w], &sc_tvec, &mut tout_sc, &mut to1);
        let mut tout_s2 = vec![0u16; w];
        let mut to2 = 0i32;
        unsafe { simd_x86::temporal_add_u16_sse2(&prev[..w], &sc_tvec, &mut tout_s2, &mut to2) };
        assert_eq!(tout_s2, tout_sc);
        assert_eq!(tout_s2, cur[..w]);
        assert_eq!(to2 & !0xFFFF, 0);

        // Test SSE2 unmasked MED_2D encode + 8-row wavefront decode directly
        let mut m2_s2 = Vec::new();
        unsafe { simd_x86::emit_med2d_unmasked_row_sse2(&cur[w..2 * w], &cur[..w], &mut m2_s2) };
        let ref_m2 = ref_intra_encode_scalar(&cur[..2 * w], None, w, 2, true);
        assert_eq!(m2_s2, ref_m2[w..]);

        // Unmasked 8-row SSE2 strip decode
        let mut strip_res = Vec::with_capacity(8 * w);
        let all_zz = ref_intra_encode_scalar(&cur, None, w, h, true);
        for &z in &all_zz[w..9 * w] {
            strip_res.push(zigzag_decode(z) as i16);
        }
        // Only run i16 strip test if all deltas fit in i16
        if all_zz[w..9 * w].iter().all(|&z| (z & !0xFFFF) == 0) {
            let mut dec = vec![0u16; h * w];
            dec[..w].copy_from_slice(&cur[..w]);
            let mut oor = 0i32;
            unsafe { simd_x86::reconstruct_med2d_unmasked_strip_sse2_8(&mut dec, 1, w, &strip_res, &mut oor) };
            assert_eq!(oor & !0xFFFF, 0);
            assert_eq!(&dec[w..9 * w], &cur[w..9 * w]);
        }

        if simd_x86::has_avx2() {
            let (a2_i, a2_t) = unsafe { simd_x86::pframe_row_sar_avx2(&cur[..w], &prev[..w], 1234) };
            assert_eq!((a2_i, a2_t), (sc_i, sc_t));
            let mut a2_h = Vec::new();
            unsafe { simd_x86::emit_horiz_row_avx2(&cur[..w], 1234, &mut a2_h) };
            assert_eq!(a2_h, sc_h);
            let mut a2_tvec = Vec::new();
            unsafe { simd_x86::emit_temporal_row_avx2(&cur[..w], &prev[..w], &mut a2_tvec) };
            assert_eq!(a2_tvec, sc_tvec);
            let mut m2_a2 = Vec::new();
            unsafe { simd_x86::emit_med2d_unmasked_row_avx2(&cur[w..2 * w], &cur[..w], &mut m2_a2) };
            assert_eq!(m2_a2, ref_m2[w..]);
        }
    }
}
