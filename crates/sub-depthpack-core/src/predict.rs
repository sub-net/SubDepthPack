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
    buf: &'a mut [i32; STREAM_CHUNK],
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
    buf: &mut [i32; STREAM_CHUNK],
) -> Result<usize, DepthError> {
    d.decode_chunk_i32(buf)
}

#[inline(never)]
fn refill_rans(
    d: &mut RansResidualDecoder<'_>,
    buf: &mut [i32; STREAM_CHUNK],
) -> Result<usize, DepthError> {
    d.decode_chunk_i32(buf)
}

impl<'a> ResidualCursor<'a> {
    pub(crate) fn new(
        bytes: &'a [u8],
        valid_count: usize,
        uses_recoil_rans: bool,
        lut_storage: &'a mut [u32; RANS_LUT_LEN],
        chunk_storage: &'a mut [i32; STREAM_CHUNK],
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
    fn next_res(&mut self) -> Result<i32, DepthError> {
        if self.pos == self.len && self.refill()? == 0 {
            return Err(DepthError::CorruptStream("residual underflow"));
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    /// Borrow a contiguous slice of `1..=max_len` signed `i32` residuals directly from the internal buffer.
    #[inline(always)]
    fn take_chunk(&mut self, max_len: usize) -> Result<&[i32], DepthError> {
        if self.pos == self.len && self.refill()? == 0 {
            return Err(DepthError::CorruptStream("residual underflow"));
        }
        let take = (self.len - self.pos).min(max_len);
        let start = self.pos;
        self.pos += take;
        Ok(&self.buf[start..start + take])
    }

    #[inline(always)]
    fn try_borrow_8(&mut self) -> Option<[i32; 8]> {
        if self.pos + 8 <= self.len {
            let s = &self.buf[self.pos..self.pos + 8];
            self.pos += 8;
            Some([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
        } else {
            None
        }
    }

    #[inline(always)]
    fn next_8(&mut self) -> Result<[i32; 8], DepthError> {
        if let Some(arr) = self.try_borrow_8() {
            Ok(arr)
        } else {
            Ok([
                self.next_res()?,
                self.next_res()?,
                self.next_res()?,
                self.next_res()?,
                self.next_res()?,
                self.next_res()?,
                self.next_res()?,
                self.next_res()?,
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
    let bc = b.wrapping_sub(c);
    a.wrapping_add(bc).clamp(lo, hi)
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
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if row_mask.len() >= 32 && simd_x86::has_avx2() {
        return unsafe { simd_x86::mask_row_state_avx2(row_mask) };
    }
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
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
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
// Shared SIMD helpers (x86_64, aarch64 NEON, wasm32 simd128)
// =============================================================================

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[inline(always)]
fn fits_i16(d: i32) -> bool {
    (d.wrapping_add(0x8000) & !0xFFFF) == 0
}

// 4 KiB byte-shuffle table: expands `cnt = mb.count_ones()` packed i16s into their
// bit positions in `mb`, filling 0-bit lanes with 0x80 (zero on PSHUFB / TBL / swizzle).
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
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

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
static EXPAND_SHUF_I16: [[u8; 16]; 256] = build_expand_shuf_i16();

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
const fn build_popcnt_u8() -> [u8; 256] {
    let mut tbl = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        tbl[i] = (i as u8).count_ones() as u8;
        i += 1;
    }
    tbl
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
static POPCNT_U8: [u8; 256] = build_popcnt_u8();

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
const fn build_mask8_to_i16x8() -> [[i16; 8]; 256] {
    let mut tbl = [[0i16; 8]; 256];
    let mut mb = 0usize;
    while mb < 256 {
        let mut bit = 0usize;
        while bit < 8 {
            tbl[mb][bit] = if ((mb >> bit) & 1) != 0 { -1 } else { 0 };
            bit += 1;
        }
        mb += 1;
    }
    tbl
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
static MASK8_TO_I16X8: [[i16; 8]; 256] = build_mask8_to_i16x8();

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[derive(Clone, Copy)]
enum PrevRowSource {
    Known(i32),
    InStrip { k: usize, fc: usize },
}

/// Analyze whether a `STRIP_H`-row masked strip can safely run the diagonal wavefront
/// without any unresolved cross-row `prev_row_first` dependency.
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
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
                    let kp_end = if STRIP_H == 16 && kp < 8 {
                        24 - kp
                    } else {
                        STRIP_H - kp
                    };
                    if fcp >= kp_end {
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

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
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
        let mut left = up_left.wrapping_add(row_res[0]);
        o |= left;
        cur[0] = left as u16;
        for c in 1..width {
            let up = prev[c] as i32;
            let val = med2d(left, up, up_left).wrapping_add(row_res[c]);
            o |= val;
            cur[c] = val as u16;
            left = val;
            up_left = up;
        }
    }
    *oor = o;
}

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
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
                let val = pred.wrapping_add(row_res[c]);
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

/// Branchless 8x8 bit-matrix transpose on `u64`: byte `k` bit `t` -> `out[t]` bit `k`.
#[cfg(any(test, all(feature = "simd", target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
fn transpose_8x8_bits_u64(mut x: u64) -> [u8; 8] {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AAu64;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCCu64;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0u64;
    x ^= t ^ (t << 28);
    x.to_le_bytes()
}

// =============================================================================
// x86_64 SIMD kernels (runtime AVX2 detection via CPUID+XGETBV + SSE2 fallback)
// =============================================================================

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
use simd_x86 as simd_arch;

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod simd_x86 {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::arch::x86_64::*;
    use core::sync::atomic::{AtomicU8, Ordering};

    use super::{
        analyze_masked_strip, first_valid_col, fits_i16, med2d, med2d_masked,
        reconstruct_masked_strip_from_i32, reconstruct_med2d_masked_row_scalar,
        reconstruct_med2d_unmasked_row_scalar, reconstruct_unmasked_strip_from_i32, zigzag_encode,
        PrevRowSource, ResidualCursor, EXPAND_SHUF_I16, MASK8_TO_I16X8, POPCNT_U8,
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

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn mask_row_state_avx2(row_mask: &[u8]) -> u8 {
        let len = row_mask.len();
        let ptr = row_mask.as_ptr();
        let mut v_or = _mm256_setzero_si256();
        let mut v_and = _mm256_set1_epi8(-1);
        let mut i = 0usize;
        while i + 32 <= len {
            let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            v_or = _mm256_or_si256(v_or, v);
            v_and = _mm256_and_si256(v_and, v);
            i += 32;
        }
        if i < len {
            let v = _mm256_loadu_si256(ptr.add(len - 32) as *const __m256i);
            v_or = _mm256_or_si256(v_or, v);
            v_and = _mm256_and_si256(v_and, v);
        }
        if _mm256_testz_si256(v_or, v_or) != 0 {
            0
        } else if _mm256_testc_si256(v_and, _mm256_set1_epi8(-1)) != 0 {
            1
        } else {
            2
        }
    }

    // -------------------------------------------------------------------------
    // Horizontal-delta prefix sum (decode) & temporal add (decode) on signed i32
    // -------------------------------------------------------------------------

    #[inline]
    pub(super) fn horiz_prefix_sum_u16(
        res: &[i32],
        dst: &mut [u16],
        left: &mut i32,
        oor: &mut i32,
    ) {
        if has_avx2() {
            unsafe { horiz_prefix_sum_u16_avx2(res, dst, left, oor) };
        } else {
            unsafe { horiz_prefix_sum_u16_sse2(res, dst, left, oor) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn horiz_prefix_sum_u16_avx2(
        res: &[i32],
        dst: &mut [u16],
        left: &mut i32,
        oor: &mut i32,
    ) {
        let n = res.len();
        debug_assert_eq!(n, dst.len());
        let zero = _mm256_setzero_si256();
        let sevens = _mm256_set1_epi32(7);
        let mut carry = _mm256_set1_epi32(*left);
        let mut oor_v = _mm256_setzero_si256();
        let mut i = 0usize;
        let r_ptr = res.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 16 <= n {
            // Block 0 (8 elements)
            let d0 = _mm256_loadu_si256(r_ptr.add(i) as *const __m256i);
            let t0 = _mm256_add_epi32(d0, _mm256_slli_si256(d0, 4));
            let p0 = _mm256_add_epi32(t0, _mm256_slli_si256(t0, 8));
            let s0_hi = _mm256_shuffle_epi32(_mm256_permute2x128_si256(zero, p0, 0x20), 0xFF);
            let pre0 = _mm256_add_epi32(p0, s0_hi);

            // Block 1 (8 elements) — compute local prefix and block sums off carry critical path!
            let d1 = _mm256_loadu_si256(r_ptr.add(i + 8) as *const __m256i);
            let t1 = _mm256_add_epi32(d1, _mm256_slli_si256(d1, 4));
            let p1 = _mm256_add_epi32(t1, _mm256_slli_si256(t1, 8));
            let s1_hi = _mm256_shuffle_epi32(_mm256_permute2x128_si256(zero, p1, 0x20), 0xFF);
            let pre1 = _mm256_add_epi32(p1, s1_hi);

            let sum0 = _mm256_permutevar8x32_epi32(pre0, sevens);
            let sum1 = _mm256_permutevar8x32_epi32(pre1, sevens);
            let sum01 = _mm256_add_epi32(sum0, sum1);

            let v0 = _mm256_add_epi32(pre0, carry);
            let carry1 = _mm256_add_epi32(carry, sum0);
            let v1 = _mm256_add_epi32(pre1, carry1);
            carry = _mm256_add_epi32(carry, sum01);

            oor_v = _mm256_or_si256(oor_v, _mm256_or_si256(v0, v1));
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(v0, v1), 0xD8);
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, packed);
            i += 16;
        }

        if i + 8 <= n {
            let d0 = _mm256_loadu_si256(r_ptr.add(i) as *const __m256i);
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

        let o128 = _mm_or_si128(_mm256_castsi256_si128(oor_v), _mm256_extracti128_si256(oor_v, 1));
        let o64 = _mm_or_si128(o128, _mm_srli_si128(o128, 8));
        let o32 = _mm_or_si128(o64, _mm_srli_si128(o64, 4));
        let mut oor_s = *oor | _mm_cvtsi128_si32(o32);
        let mut l = _mm_cvtsi128_si32(_mm256_castsi256_si128(carry));

        while i < n {
            l = l.wrapping_add(*r_ptr.add(i));
            oor_s |= l;
            *d_ptr.add(i) = l as u16;
            i += 1;
        }
        *left = l;
        *oor = oor_s;
    }

    #[inline(never)]
    pub(super) unsafe fn horiz_prefix_sum_u16_sse2(
        res: &[i32],
        dst: &mut [u16],
        left: &mut i32,
        oor: &mut i32,
    ) {
        let n = res.len();
        debug_assert_eq!(n, dst.len());
        let bias32 = _mm_set1_epi32(0x8000);
        let sign16 = _mm_set1_epi16(i16::MIN);
        let mut carry = _mm_set1_epi32(*left);
        let mut oor_v = _mm_setzero_si128();
        let mut i = 0usize;
        let r_ptr = res.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 8 <= n {
            let d0 = _mm_loadu_si128(r_ptr.add(i) as *const __m128i);
            let t0 = _mm_add_epi32(d0, _mm_slli_si128(d0, 4));
            let p0 = _mm_add_epi32(t0, _mm_slli_si128(t0, 8));

            let d1 = _mm_loadu_si128(r_ptr.add(i + 4) as *const __m128i);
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
            l = l.wrapping_add(*r_ptr.add(i));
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
        res: &[i32],
        dst: &mut [u16],
        oor: &mut i32,
    ) {
        if has_avx2() {
            unsafe { temporal_add_u16_avx2(prev, res, dst, oor) };
        } else {
            unsafe { temporal_add_u16_sse2(prev, res, dst, oor) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn temporal_add_u16_avx2(
        prev: &[u16],
        res: &[i32],
        dst: &mut [u16],
        oor: &mut i32,
    ) {
        let n = res.len();
        debug_assert_eq!(n, prev.len());
        debug_assert_eq!(n, dst.len());
        let mut oor_v = _mm256_setzero_si256();
        let mut i = 0usize;
        let p_ptr = prev.as_ptr();
        let r_ptr = res.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 16 <= n {
            let p0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(i) as *const __m128i));
            let p1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(i + 8) as *const __m128i));
            let d0 = _mm256_loadu_si256(r_ptr.add(i) as *const __m256i);
            let d1 = _mm256_loadu_si256(r_ptr.add(i + 8) as *const __m256i);
            let v0 = _mm256_add_epi32(p0, d0);
            let v1 = _mm256_add_epi32(p1, d1);
            oor_v = _mm256_or_si256(oor_v, _mm256_or_si256(v0, v1));
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(v0, v1), 0xD8);
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, packed);
            i += 16;
        }

        while i + 8 <= n {
            let p0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.add(i) as *const __m128i));
            let d0 = _mm256_loadu_si256(r_ptr.add(i) as *const __m256i);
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
            let v = (*p_ptr.add(i) as i32).wrapping_add(*r_ptr.add(i));
            oor_s |= v;
            *d_ptr.add(i) = v as u16;
            i += 1;
        }
        *oor = oor_s;
    }

    #[inline(never)]
    pub(super) unsafe fn temporal_add_u16_sse2(
        prev: &[u16],
        res: &[i32],
        dst: &mut [u16],
        oor: &mut i32,
    ) {
        let n = res.len();
        debug_assert_eq!(n, prev.len());
        debug_assert_eq!(n, dst.len());
        let zero = _mm_setzero_si128();
        let bias32 = _mm_set1_epi32(0x8000);
        let sign16 = _mm_set1_epi16(i16::MIN);
        let mut oor_v = _mm_setzero_si128();
        let mut i = 0usize;
        let p_ptr = prev.as_ptr();
        let r_ptr = res.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 8 <= n {
            let p16 = _mm_loadu_si128(p_ptr.add(i) as *const __m128i);
            let p0 = _mm_unpacklo_epi16(p16, zero);
            let p1 = _mm_unpackhi_epi16(p16, zero);
            let d0 = _mm_loadu_si128(r_ptr.add(i) as *const __m128i);
            let d1 = _mm_loadu_si128(r_ptr.add(i + 4) as *const __m128i);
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
            let v = (*p_ptr.add(i) as i32).wrapping_add(*r_ptr.add(i));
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

        let ones16 = _mm256_set1_epi16(1);
        let sign16 = _mm256_set1_epi16(i16::MIN);
        let mask_lo16 = _mm256_set1_epi32(0x0000_FFFF);
        let c_ptr = cur.as_ptr();
        let p_ptr = prev.as_ptr();
        let mut c = 1usize;

        while c + 16 <= width {
            // Flush every 16,384 px to guarantee zero i32/u32 overflow.
            // Fast path uses `vpmaddwd(diff, 1)` (valid whenever all |diff| <= 32767, verified via `hi_or`).
            let chunk_start = c;
            let chunk_end = (c + 16384).min(width - ((width - c) & 15));
            let mut acc_i0 = _mm256_setzero_si256();
            let mut acc_i1 = _mm256_setzero_si256();
            let mut acc_t0 = _mm256_setzero_si256();
            let mut acc_t1 = _mm256_setzero_si256();
            let mut hi_or = _mm256_setzero_si256();

            while c + 32 <= chunk_end {
                let x0 = _mm256_loadu_si256(c_ptr.add(c) as *const __m256i);
                let l0 = _mm256_loadu_si256(c_ptr.add(c - 1) as *const __m256i);
                let p0 = _mm256_loadu_si256(p_ptr.add(c) as *const __m256i);
                let di0 = _mm256_or_si256(_mm256_subs_epu16(x0, l0), _mm256_subs_epu16(l0, x0));
                let dt0 = _mm256_or_si256(_mm256_subs_epu16(x0, p0), _mm256_subs_epu16(p0, x0));

                let x1 = _mm256_loadu_si256(c_ptr.add(c + 16) as *const __m256i);
                let l1 = _mm256_loadu_si256(c_ptr.add(c + 15) as *const __m256i);
                let p1 = _mm256_loadu_si256(p_ptr.add(c + 16) as *const __m256i);
                let di1 = _mm256_or_si256(_mm256_subs_epu16(x1, l1), _mm256_subs_epu16(l1, x1));
                let dt1 = _mm256_or_si256(_mm256_subs_epu16(x1, p1), _mm256_subs_epu16(p1, x1));

                hi_or = _mm256_or_si256(
                    hi_or,
                    _mm256_or_si256(_mm256_or_si256(di0, dt0), _mm256_or_si256(di1, dt1)),
                );
                acc_i0 = _mm256_add_epi32(acc_i0, _mm256_madd_epi16(di0, ones16));
                acc_i1 = _mm256_add_epi32(acc_i1, _mm256_madd_epi16(di1, ones16));
                acc_t0 = _mm256_add_epi32(acc_t0, _mm256_madd_epi16(dt0, ones16));
                acc_t1 = _mm256_add_epi32(acc_t1, _mm256_madd_epi16(dt1, ones16));
                c += 32;
            }
            while c < chunk_end {
                let x = _mm256_loadu_si256(c_ptr.add(c) as *const __m256i);
                let l = _mm256_loadu_si256(c_ptr.add(c - 1) as *const __m256i);
                let p = _mm256_loadu_si256(p_ptr.add(c) as *const __m256i);
                let di = _mm256_or_si256(_mm256_subs_epu16(x, l), _mm256_subs_epu16(l, x));
                let dt = _mm256_or_si256(_mm256_subs_epu16(x, p), _mm256_subs_epu16(p, x));
                hi_or = _mm256_or_si256(hi_or, _mm256_or_si256(di, dt));
                acc_i0 = _mm256_add_epi32(acc_i0, _mm256_madd_epi16(di, ones16));
                acc_t0 = _mm256_add_epi32(acc_t0, _mm256_madd_epi16(dt, ones16));
                c += 16;
            }

            let (acc_i, acc_t) = if _mm256_testz_si256(hi_or, sign16) != 0 {
                (_mm256_add_epi32(acc_i0, acc_i1), _mm256_add_epi32(acc_t0, acc_t1))
            } else {
                // Rare: at least one |diff| >= 32768 -> exact unsigned u32 sum for this chunk
                let mut ai = _mm256_setzero_si256();
                let mut at = _mm256_setzero_si256();
                let mut k = chunk_start;
                while k < chunk_end {
                    let x = _mm256_loadu_si256(c_ptr.add(k) as *const __m256i);
                    let l = _mm256_loadu_si256(c_ptr.add(k - 1) as *const __m256i);
                    let p = _mm256_loadu_si256(p_ptr.add(k) as *const __m256i);
                    let di = _mm256_or_si256(_mm256_subs_epu16(x, l), _mm256_subs_epu16(l, x));
                    let dt = _mm256_or_si256(_mm256_subs_epu16(x, p), _mm256_subs_epu16(p, x));
                    ai = _mm256_add_epi32(
                        ai,
                        _mm256_add_epi32(_mm256_and_si256(di, mask_lo16), _mm256_srli_epi32(di, 16)),
                    );
                    at = _mm256_add_epi32(
                        at,
                        _mm256_add_epi32(_mm256_and_si256(dt, mask_lo16), _mm256_srli_epi32(dt, 16)),
                    );
                    k += 16;
                }
                (ai, at)
            };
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
        // +16 slack allows branchless pairs of 32-byte compress-stores on mixed/0xFF bytes.
        out.reserve(width + 16);
        let mut out_len = out.len();
        let dst_ptr = out.as_mut_ptr();
        let mut last_valid = *prev_row_first;
        let mut last_valid_known = true;
        let mut saw_first = false;
        let c_ptr = cur.as_ptr();
        let p_ptr = prev.as_ptr();
        let sign16_256 = _mm256_set1_epi16(i16::MIN);
        let mask8_tbl = MASK8_TO_I16X8.as_ptr();
        let perm_tbl = COMPRESS_PERM_U32.as_ptr();
        let pop_tbl = POPCNT_U8.as_ptr();
        let mut cb = 0usize;

        while cb < n_bytes {
            // Branchless 16-pixel AVX2 path (handles all-valid, mixed, and zero pairs with zero branch mispredicts!)
            if cb > 0 && cb + 1 < n_bytes {
                let mb0 = *cur_m.get_unchecked(cb);
                let mb1 = *cur_m.get_unchecked(cb + 1);
                let mb16 = (mb0 as u16) | ((mb1 as u16) << 8);
                if mb16 == 0 {
                    cb += 2;
                    continue;
                }
                let pmb0 = *prev_m.get_unchecked(cb);
                let pmb1 = *prev_m.get_unchecked(cb + 1);
                let a_in = ((*cur_m.get_unchecked(cb - 1) >> 7) & 1) as u16;
                let c_in = ((*prev_m.get_unchecked(cb - 1) >> 7) & 1) as u16;
                let a_ok_16 = (mb16 << 1) | a_in;
                let b_ok_16 = (pmb0 as u16) | ((pmb1 as u16) << 8);
                let c_ok_16 = (b_ok_16 << 1) | c_in;
                let needs_lv = mb16 & !(a_ok_16 | b_ok_16 | c_ok_16);

                if needs_lv == 0 {
                    let c_base = cb << 3;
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
                    let med = _mm256_sub_epi16(
                        _mm256_add_epi16(a_s, b_s),
                        _mm256_min_epi16(_mm256_max_epi16(c_s, lo), hi),
                    );
                    let avg = _mm256_add_epi16(
                        _mm256_and_si256(a_s, b_s),
                        _mm256_srai_epi16(_mm256_xor_si256(a_s, b_s), 1),
                    );

                    let m_a = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_loadu_si128(
                            (*mask8_tbl.add((a_ok_16 & 0xFF) as usize)).as_ptr() as *const __m128i,
                        )),
                        _mm_loadu_si128(
                            (*mask8_tbl.add((a_ok_16 >> 8) as usize)).as_ptr() as *const __m128i,
                        ),
                        1,
                    );
                    let m_b = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_loadu_si128(
                            (*mask8_tbl.add(pmb0 as usize)).as_ptr() as *const __m128i,
                        )),
                        _mm_loadu_si128(
                            (*mask8_tbl.add(pmb1 as usize)).as_ptr() as *const __m128i,
                        ),
                        1,
                    );
                    let m_c = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_loadu_si128(
                            (*mask8_tbl.add((c_ok_16 & 0xFF) as usize)).as_ptr() as *const __m128i,
                        )),
                        _mm_loadu_si128(
                            (*mask8_tbl.add((c_ok_16 >> 8) as usize)).as_ptr() as *const __m128i,
                        ),
                        1,
                    );
                    let m_ab = _mm256_and_si256(m_a, m_b);
                    let m_abc = _mm256_and_si256(m_ab, m_c);

                    let one_or_c =
                        _mm256_blendv_epi8(_mm256_blendv_epi8(c_s, b_s, m_b), a_s, m_a);
                    let fb = _mm256_blendv_epi8(one_or_c, avg, m_ab);
                    let pred = _mm256_xor_si256(_mm256_blendv_epi8(fb, med, m_abc), sign16_256);

                    let d_lo = _mm256_sub_epi32(
                        _mm256_cvtepu16_epi32(_mm256_castsi256_si128(x16)),
                        _mm256_cvtepu16_epi32(_mm256_castsi256_si128(pred)),
                    );
                    let z_lo = _mm256_xor_si256(
                        _mm256_slli_epi32(d_lo, 1),
                        _mm256_srai_epi32(d_lo, 31),
                    );
                    let d_hi = _mm256_sub_epi32(
                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(x16, 1)),
                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(pred, 1)),
                    );
                    let z_hi = _mm256_xor_si256(
                        _mm256_slli_epi32(d_hi, 1),
                        _mm256_srai_epi32(d_hi, 31),
                    );

                    let perm0 = _mm256_loadu_si256(
                        (*perm_tbl.add(mb0 as usize)).as_ptr() as *const __m256i,
                    );
                    let perm1 = _mm256_loadu_si256(
                        (*perm_tbl.add(mb1 as usize)).as_ptr() as *const __m256i,
                    );
                    let cnt0 = *pop_tbl.add(mb0 as usize) as usize;
                    let cnt1 = *pop_tbl.add(mb1 as usize) as usize;
                    _mm256_storeu_si256(
                        dst_ptr.add(out_len) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(z_lo, perm0),
                    );
                    out_len += cnt0;
                    _mm256_storeu_si256(
                        dst_ptr.add(out_len) as *mut __m256i,
                        _mm256_permutevar8x32_epi32(z_hi, perm1),
                    );
                    out_len += cnt1;

                    if !saw_first {
                        *prev_row_first =
                            *c_ptr.add(c_base + mb16.trailing_zeros() as usize) as i32;
                        saw_first = true;
                    }
                    last_valid_known = false;
                    cb += 2;
                    continue;
                }
            }

            // Scalar fallback for cb == 0, odd last byte, or rare isolated pixel needing `last_valid`
            let mb = *cur_m.get_unchecked(cb);
            if mb == 0 {
                cb += 1;
                continue;
            }
            if !last_valid_known {
                let mut j = cb;
                while j > 0 {
                    j -= 1;
                    let prev_mb = *cur_m.get_unchecked(j);
                    if prev_mb != 0 {
                        let hi_bit = 7 - prev_mb.leading_zeros() as usize;
                        last_valid = *c_ptr.add((j << 3) + hi_bit) as i32;
                        break;
                    }
                }
                last_valid_known = true;
            }
            let pmb = *prev_m.get_unchecked(cb);
            let c_base = cb << 3;
            let mut a_ok = cb > 0 && (*cur_m.get_unchecked(cb - 1) & 0x80) != 0;
            let mut c_ok = cb > 0 && (*prev_m.get_unchecked(cb - 1) & 0x80) != 0;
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
                        left.wrapping_add(up) >> 1
                    } else if a_ok {
                        left
                    } else if b_ok {
                        up
                    } else if c_ok {
                        up_left
                    } else {
                        last_valid
                    };
                    *dst_ptr.add(out_len) = zigzag_encode(x - pred);
                    out_len += 1;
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
        out.set_len(out_len);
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
                        left.wrapping_add(up) >> 1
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
    // Signed i32 -> i16 bulk pack helpers (detects wide residuals outside i16)
    // -------------------------------------------------------------------------

    #[target_feature(enable = "avx2")]
    unsafe fn pack_i32_to_i16_avx2(src: &[i32], dst: &mut [i16]) -> bool {
        let n = src.len();
        debug_assert_eq!(n, dst.len());
        let bias32 = _mm256_set1_epi32(0x8000);
        let hi_mask32 = _mm256_set1_epi32(!0xFFFFu32 as i32);
        let mut or_v = _mm256_setzero_si256();
        let mut i = 0usize;
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 16 <= n {
            let d0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            let d1 = _mm256_loadu_si256(s_ptr.add(i + 8) as *const __m256i);
            or_v = _mm256_or_si256(
                or_v,
                _mm256_or_si256(_mm256_add_epi32(d0, bias32), _mm256_add_epi32(d1, bias32)),
            );
            let p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(d0, d1), 0xD8);
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, p16);
            i += 16;
        }

        if i + 8 <= n {
            let d0 = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            or_v = _mm256_or_si256(or_v, _mm256_add_epi32(d0, bias32));
            let p16 = _mm256_castsi256_si128(
                _mm256_permute4x64_epi64(_mm256_packs_epi32(d0, d0), 0xD8),
            );
            _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, p16);
            i += 8;
        }

        let mut ok = _mm256_testz_si256(or_v, hi_mask32) != 0;
        while i < n {
            let d = *s_ptr.add(i);
            if !fits_i16(d) {
                ok = false;
            }
            *d_ptr.add(i) = d as i16;
            i += 1;
        }
        ok
    }

    #[inline(never)]
    unsafe fn pack_i32_to_i16_sse2(src: &[i32], dst: &mut [i16]) -> bool {
        let n = src.len();
        debug_assert_eq!(n, dst.len());
        let bias32 = _mm_set1_epi32(0x8000);
        let mut or_v = _mm_setzero_si128();
        let mut i = 0usize;
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 8 <= n {
            let d0 = _mm_loadu_si128(s_ptr.add(i) as *const __m128i);
            let d1 = _mm_loadu_si128(s_ptr.add(i + 4) as *const __m128i);
            or_v = _mm_or_si128(
                or_v,
                _mm_or_si128(_mm_add_epi32(d0, bias32), _mm_add_epi32(d1, bias32)),
            );
            _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, _mm_packs_epi32(d0, d1));
            i += 8;
        }

        let o64 = _mm_or_si128(or_v, _mm_srli_si128(or_v, 8));
        let o32 = _mm_or_si128(o64, _mm_srli_si128(o64, 4));
        let mut or_s = _mm_cvtsi128_si32(o32);

        while i < n {
            let d = *s_ptr.add(i);
            or_s |= d.wrapping_add(0x8000);
            *d_ptr.add(i) = d as i16;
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

        if avx2 && width >= 32 && height >= 17 {
            let mut strip_res = vec![0i16; 16 * width];
            while r + 16 <= height {
                let total = 16 * width;
                let mut wide_opt: Option<Vec<i32>> = None;
                let mut filled = 0usize;
                while filled < total {
                    let chunk = cursor.take_chunk(total - filled)?;
                    if let Some(ref mut wbuf) = wide_opt {
                        wbuf.extend_from_slice(chunk);
                    } else if !unsafe {
                        pack_i32_to_i16_avx2(chunk, &mut strip_res[filled..filled + chunk.len()])
                    } {
                        let mut wbuf = Vec::with_capacity(total);
                        for &v in &strip_res[..filled] {
                            wbuf.push(v as i32);
                        }
                        wbuf.extend_from_slice(chunk);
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
            // Padded AVX2 16-row tail for remaining 5..=15 rows when caller padded `frame`
            let rem = height - r;
            if (5..16).contains(&rem) && frame.len() >= (r + 16) * width {
                let total = rem * width;
                let mut wide_opt: Option<Vec<i32>> = None;
                let mut filled = 0usize;
                while filled < total {
                    let chunk = cursor.take_chunk(total - filled)?;
                    if let Some(ref mut wbuf) = wide_opt {
                        wbuf.extend_from_slice(chunk);
                    } else if !unsafe {
                        pack_i32_to_i16_avx2(chunk, &mut strip_res[filled..filled + chunk.len()])
                    } {
                        let mut wbuf = Vec::with_capacity(total);
                        for &v in &strip_res[..filled] {
                            wbuf.push(v as i32);
                        }
                        wbuf.extend_from_slice(chunk);
                        wide_opt = Some(wbuf);
                    }
                    filled += chunk.len();
                }
                if let Some(wbuf) = wide_opt {
                    reconstruct_unmasked_strip_from_i32(frame, r, rem, width, &wbuf, oor);
                } else {
                    strip_res[total..16 * width].fill(0);
                    unsafe { reconstruct_med2d_unmasked_strip_avx2_16(frame, r, width, &strip_res, oor) };
                }
                r = height;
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
                        wbuf.extend_from_slice(chunk);
                    } else {
                        let ok = if avx2 {
                            unsafe {
                                pack_i32_to_i16_avx2(
                                    chunk,
                                    &mut strip_res[filled..filled + chunk.len()],
                                )
                            }
                        } else {
                            unsafe {
                                pack_i32_to_i16_sse2(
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
                            wbuf.extend_from_slice(chunk);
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

    /// 16-row AVX2 staggered dual-lane (8+8) diagonal wavefront MED_2D kernel in biased `i16`.
    /// Decouples low 128-bit lane (rows `r0..r0+8` at `d0`) and high 128-bit lane (rows `r0+8..r0+16`
    /// at `d0 - 16`) so `b` is formed by a single 1-cycle in-lane `vpalignr` (zero cross-lane `vperm2i128`!).
    /// Exact OOR check via `vpaddsw(pred, res) ^ val`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn reconstruct_med2d_unmasked_strip_avx2_16(
        frame: &mut [u16],
        r0: usize,
        width: usize,
        strip_res: &[i16],
        oor: &mut i32,
    ) {
        debug_assert!(r0 >= 1 && width >= 32);
        let mut o = *oor;

        // 1. Staggered triangular prologue:
        //    Half A (k = 0..8):  row r0 + k, cols 0..(24 - k)
        //    Half B (k = 8..16): row r0 + k, cols 0..(16 - k)
        for k in 0..16usize {
            let r = r0 + k;
            let row_res = &strip_res[k * width..(k + 1) * width];
            let (top_half, cur_half) = frame.split_at_mut(r * width);
            let prev = &top_half[(r - 1) * width..];
            let cur = &mut cur_half[..width];
            let mut up_left = *prev.get_unchecked(0) as i32;
            let mut left = up_left.wrapping_add(*row_res.get_unchecked(0) as i32);
            o |= left;
            *cur.get_unchecked_mut(0) = left as u16;
            let end_c = if k < 8 { 24 - k } else { 16 - k };
            for c in 1..end_c {
                let up = *prev.get_unchecked(c) as i32;
                let val = med2d(left, up, up_left).wrapping_add(*row_res.get_unchecked(c) as i32);
                o |= val;
                *cur.get_unchecked_mut(c) = val as u16;
                left = val;
                up_left = up;
            }
        }

        // 2. Initialize staggered diagonal state vectors `a` and `c` at d0 = 24 / d_b = 8
        let mut a_init = [0i16; 16];
        let mut c_init = [0i16; 16];
        for k in 0..8usize {
            let col_a = 23 - k;
            a_init[k] = (*frame.get_unchecked((r0 + k) * width + col_a) ^ 0x8000) as i16;
            c_init[k] = (*frame.get_unchecked((r0 + k - 1) * width + col_a) ^ 0x8000) as i16;
            let col_b = 7 - k;
            a_init[8 + k] = (*frame.get_unchecked((r0 + 8 + k) * width + col_b) ^ 0x8000) as i16;
            c_init[8 + k] =
                (*frame.get_unchecked((r0 + 7 + k) * width + col_b) ^ 0x8000) as i16;
        }
        let mut a = _mm256_loadu_si256(a_init.as_ptr() as *const __m256i);
        let mut c = _mm256_loadu_si256(c_init.as_ptr() as *const __m256i);
        let sign16 = _mm256_set1_epi16(i16::MIN);
        let mut oor_v = _mm256_setzero_si256();

        let frame_ptr = frame.as_mut_ptr();
        let top_a_ptr = frame_ptr.add((r0 - 1) * width) as *const u16;
        let top_b_ptr = frame_ptr.add((r0 + 7) * width) as *const u16;
        let f_ptr = frame_ptr.add(r0 * width);
        let res_ptr = strip_res.as_ptr();
        let diag_stride = width - 1;

        let mut d0 = 24usize;
        while d0 + 8 <= width {
            let d_b = d0 - 16;
            // Load 16 rows x 8 cols of residuals via constant diagonal stride `width - 1`
            let mut m = [_mm256_setzero_si256(); 8];
            let rp0 = res_ptr.add(d0);
            let rp1 = res_ptr.add(8 * width + d_b);
            for (k, slot) in m.iter_mut().enumerate() {
                let off = k * diag_stride;
                let lo = _mm_loadu_si128(rp0.add(off) as *const __m128i);
                let hi = _mm_loadu_si128(rp1.add(off) as *const __m128i);
                *slot = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            }
            transpose8x8_i16_avx2(&mut m);

            let top_a8 = _mm_loadu_si128(top_a_ptr.add(d0) as *const __m128i);
            let top_b8 = _mm_loadu_si128(top_b_ptr.add(d_b) as *const __m128i);
            let mut top_pair = _mm256_xor_si256(
                _mm256_inserti128_si256(_mm256_castsi128_si256(top_a8), top_b8, 1),
                sign16,
            );

            for slot in &mut m {
                let top_s = _mm256_slli_si256(top_pair, 14);
                top_pair = _mm256_srli_si256(top_pair, 2);
                let b = _mm256_alignr_epi8(a, top_s, 14);

                let res = *slot;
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

                *slot = val;
                c = b;
                a = val;
            }

            transpose8x8_i16_avx2(&mut m);
            let fp0 = f_ptr.add(d0);
            let fp1 = f_ptr.add(8 * width + d_b);
            for (k, &ov) in m.iter().enumerate() {
                let off = k * diag_stride;
                let u = _mm256_xor_si256(ov, sign16);
                _mm_storeu_si128(fp0.add(off) as *mut __m128i, _mm256_castsi256_si128(u));
                _mm_storeu_si128(fp1.add(off) as *mut __m128i, _mm256_extracti128_si256(u, 1));
            }
            d0 += 8;
        }

        if _mm256_testz_si256(oor_v, oor_v) == 0 {
            o |= -1;
        }

        // 3. Staggered triangular epilogue (row r0+7 finishes before r0+8 starts)
        for k in 0..16usize {
            let r = r0 + k;
            let start_c = if k < 8 { d0 - k } else { d0 - 16 - (k - 8) };
            if start_c < width {
                let row_res = &strip_res[k * width..(k + 1) * width];
                let (top_half, cur_half) = frame.split_at_mut(r * width);
                let prev = &top_half[(r - 1) * width..];
                let cur = &mut cur_half[..width];
                let mut left = *cur.get_unchecked(start_c - 1) as i32;
                let mut up_left = *prev.get_unchecked(start_c - 1) as i32;
                for col in start_c..width {
                    let up = *prev.get_unchecked(col) as i32;
                    let val = med2d(left, up, up_left).wrapping_add(*row_res.get_unchecked(col) as i32);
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
            let mut left = up_left.wrapping_add(*row_res.get_unchecked(0) as i32);
            o |= left;
            *cur.get_unchecked_mut(0) = left as u16;
            let end_c = 8 - k;
            for col in 1..end_c {
                let up = *prev.get_unchecked(col) as i32;
                let val = med2d(left, up, up_left).wrapping_add(*row_res.get_unchecked(col) as i32);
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
                    let val = med2d(left, up, up_left).wrapping_add(*row_res.get_unchecked(col) as i32);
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

    /// Analyze a 16-row masked strip for AVX2 staggered wavefront with adaptive `d0_start` prologue.
    /// Returns `(d0_start, fc, sources)` where `d0_start == 0` means scalar fallback is required.
    #[inline]
    fn analyze_masked_strip_avx2(
        mask: &[u8],
        r0: usize,
        width: usize,
        prev_row_first: i32,
    ) -> (usize, [Option<usize>; 16], [PrevRowSource; 16]) {
        let row_bytes = width >> 3;
        let mut fc = [None; 16];
        let mut sources = [PrevRowSource::Known(prev_row_first); 16];
        let mut cur_src = PrevRowSource::Known(prev_row_first);
        let mut d0_start = 24usize;

        for k in 0..16usize {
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
                        let need_d0 = if kp < 8 { fcp + 1 + kp } else { fcp + 9 + kp };
                        let aligned = (need_d0 + 7) & !7;
                        if aligned > d0_start {
                            d0_start = aligned;
                            if d0_start + 32 > width {
                                return (0, fc, sources);
                            }
                        }
                    }
                }
                cur_src = PrevRowSource::InStrip { k, fc: c0 };
            }
        }
        if d0_start + 8 > width {
            return (0, fc, sources);
        }
        (d0_start, fc, sources)
    }

    /// AVX2 single-pass branchless masked-row residual expander (256-bit `vpackssdw` + `vpshufb`,
    /// zero intermediate `i16` cache, zero per-byte `0xFF`/`0x00` branches).
    #[target_feature(enable = "avx2")]
    unsafe fn expand_masked_row_residuals_avx2(
        cursor: &mut ResidualCursor<'_>,
        row_m: &[u8],
        dst_i16: &mut [i16],
    ) -> Result<Option<Vec<i32>>, DepthError> {
        let width = dst_i16.len();
        let n_bytes = row_m.len();
        let mut wide_opt: Option<Vec<i32>> = None;
        let d_ptr = dst_i16.as_mut_ptr();
        let shuf_base = EXPAND_SHUF_I16.as_ptr();
        let pop_ptr = POPCNT_U8.as_ptr();
        let bias32 = _mm256_set1_epi32(0x8000);
        let hi_mask32 = _mm256_set1_epi32(!0xFFFFu32 as i32);
        let mut cb = 0usize;

        while cb < n_bytes {
            if wide_opt.is_none() && cursor.pos < cursor.len {
                let rem = cursor.len - cursor.pos;
                // Each pair of mask bytes consumes <= 16 residuals and reads [pos..pos+c0+8] <= pos+16.
                let safe_pairs = ((n_bytes - cb) >> 1).min(rem >> 4);
                if safe_pairs > 0 {
                    let saved_cb = cb;
                    let mut pos = cursor.pos;
                    let end_cb = cb + (safe_pairs << 1);
                    let buf_ptr = cursor.buf.as_ptr();
                    let mut or_v = _mm256_setzero_si256();

                    while cb + 4 <= end_cb {
                        let mb0 = *row_m.get_unchecked(cb) as usize;
                        let mb1 = *row_m.get_unchecked(cb + 1) as usize;
                        let mb2 = *row_m.get_unchecked(cb + 2) as usize;
                        let mb3 = *row_m.get_unchecked(cb + 3) as usize;
                        let c0 = *pop_ptr.add(mb0) as usize;
                        let c1 = *pop_ptr.add(mb1) as usize;
                        let c2 = *pop_ptr.add(mb2) as usize;
                        let c3 = *pop_ptr.add(mb3) as usize;
                        let pos1 = pos + c0;
                        let pos2 = pos1 + c1;
                        let pos3 = pos2 + c2;

                        let d0 = _mm256_loadu_si256(buf_ptr.add(pos) as *const __m256i);
                        let d1 = _mm256_loadu_si256(buf_ptr.add(pos1) as *const __m256i);
                        let d2 = _mm256_loadu_si256(buf_ptr.add(pos2) as *const __m256i);
                        let d3 = _mm256_loadu_si256(buf_ptr.add(pos3) as *const __m256i);
                        let o01 = _mm256_or_si256(
                            _mm256_add_epi32(d0, bias32),
                            _mm256_add_epi32(d1, bias32),
                        );
                        let o23 = _mm256_or_si256(
                            _mm256_add_epi32(d2, bias32),
                            _mm256_add_epi32(d3, bias32),
                        );
                        or_v = _mm256_or_si256(or_v, _mm256_or_si256(o01, o23));

                        let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(d0, d1), 0xD8);
                        let s0 = _mm_loadu_si128((*shuf_base.add(mb0)).as_ptr() as *const __m128i);
                        let s1 = _mm_loadu_si128((*shuf_base.add(mb1)).as_ptr() as *const __m128i);
                        let shuf01 = _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
                        _mm256_storeu_si256(
                            d_ptr.add(cb << 3) as *mut __m256i,
                            _mm256_shuffle_epi8(p01, shuf01),
                        );

                        let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(d2, d3), 0xD8);
                        let s2 = _mm_loadu_si128((*shuf_base.add(mb2)).as_ptr() as *const __m128i);
                        let s3 = _mm_loadu_si128((*shuf_base.add(mb3)).as_ptr() as *const __m128i);
                        let shuf23 = _mm256_inserti128_si256(_mm256_castsi128_si256(s2), s3, 1);
                        _mm256_storeu_si256(
                            d_ptr.add((cb + 2) << 3) as *mut __m256i,
                            _mm256_shuffle_epi8(p23, shuf23),
                        );

                        pos = pos3 + c3;
                        cb += 4;
                    }
                    while cb < end_cb {
                        let mb0 = *row_m.get_unchecked(cb) as usize;
                        let mb1 = *row_m.get_unchecked(cb + 1) as usize;
                        let c0 = *pop_ptr.add(mb0) as usize;
                        let c1 = *pop_ptr.add(mb1) as usize;
                        let pos1 = pos + c0;

                        let d0 = _mm256_loadu_si256(buf_ptr.add(pos) as *const __m256i);
                        let d1 = _mm256_loadu_si256(buf_ptr.add(pos1) as *const __m256i);
                        or_v = _mm256_or_si256(
                            or_v,
                            _mm256_or_si256(
                                _mm256_add_epi32(d0, bias32),
                                _mm256_add_epi32(d1, bias32),
                            ),
                        );
                        let p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(d0, d1), 0xD8);
                        let s0 = _mm_loadu_si128((*shuf_base.add(mb0)).as_ptr() as *const __m128i);
                        let s1 = _mm_loadu_si128((*shuf_base.add(mb1)).as_ptr() as *const __m128i);
                        let shuf = _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
                        _mm256_storeu_si256(
                            d_ptr.add(cb << 3) as *mut __m256i,
                            _mm256_shuffle_epi8(p16, shuf),
                        );
                        pos = pos1 + c1;
                        cb += 2;
                    }

                    if _mm256_testz_si256(or_v, hi_mask32) != 0 {
                        cursor.pos = pos;
                        continue;
                    }
                    // Cold: at least one loaded residual exceeded i16; rewind to exact scalar path
                    cb = saved_cb;
                } else if rem >= 8 {
                    let mb0 = *row_m.get_unchecked(cb) as usize;
                    let d0 = _mm256_loadu_si256(cursor.buf.as_ptr().add(cursor.pos) as *const __m256i);
                    if _mm256_testz_si256(_mm256_add_epi32(d0, bias32), hi_mask32) != 0 {
                        let p16 = _mm256_castsi256_si128(
                            _mm256_permute4x64_epi64(_mm256_packs_epi32(d0, d0), 0xD8),
                        );
                        let s0 = _mm_loadu_si128((*shuf_base.add(mb0)).as_ptr() as *const __m128i);
                        _mm_storeu_si128(
                            d_ptr.add(cb << 3) as *mut __m128i,
                            _mm_shuffle_epi8(p16, s0),
                        );
                        cursor.pos += *pop_ptr.add(mb0) as usize;
                        cb += 1;
                        continue;
                    }
                }
            }

            let mb = *row_m.get_unchecked(cb);
            let c_base = cb << 3;
            if mb == 0 {
                if let Some(ref mut w) = wide_opt {
                    w[c_base..c_base + 8].fill(0);
                } else {
                    _mm_storeu_si128(d_ptr.add(c_base) as *mut __m128i, _mm_setzero_si128());
                }
                cb += 1;
                continue;
            }
            if wide_opt.is_none() && cursor.pos == cursor.len {
                if cursor.refill()? == 0 {
                    return Err(DepthError::CorruptStream("residual underflow"));
                }
                continue;
            }

            // Boundary-straddling byte (<= once per 1024 residuals) or wide chunk fallback
            if let Some(ref mut w) = wide_opt {
                w[c_base..c_base + 8].fill(0);
                let mut bits = mb;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    w[c_base + bit] = cursor.next_res()?;
                    bits &= bits - 1;
                }
            } else {
                _mm_storeu_si128(d_ptr.add(c_base) as *mut __m128i, _mm_setzero_si128());
                let mut bits = mb;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    let d = cursor.next_res()?;
                    if !fits_i16(d) {
                        let mut w = vec![0i32; width];
                        for (dst_s, &src_s) in
                            w[..(c_base + 8)].iter_mut().zip(&dst_i16[..(c_base + 8)])
                        {
                            *dst_s = src_s as i32;
                        }
                        w[c_base + bit] = d;
                        bits &= bits - 1;
                        while bits != 0 {
                            let b2 = bits.trailing_zeros() as usize;
                            w[c_base + b2] = cursor.next_res()?;
                            bits &= bits - 1;
                        }
                        wide_opt = Some(w);
                        break;
                    }
                    *d_ptr.add(c_base + bit) = d as i16;
                    bits &= bits - 1;
                }
            }
            cb += 1;
        }

        Ok(wide_opt)
    }

    /// Expand one masked row's residuals from `cursor` into `dst_i16[0..width]` (0 at invalid pixels).
    /// Returns `Ok(None)` if all fit in `i16`, or `Ok(Some(wide_row))` if any residual falls outside `i16`.
    fn expand_masked_row_residuals_sse2(
        cursor: &mut ResidualCursor<'_>,
        row_m: &[u8],
        dst_i16: &mut [i16],
    ) -> Result<Option<Vec<i32>>, DepthError> {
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
                        w[off..off + clen].copy_from_slice(chunk);
                    } else {
                        let ok = unsafe {
                            pack_i32_to_i16_sse2(chunk, &mut dst_i16[off..off + clen])
                        };
                        if !ok {
                            let mut w = vec![0i32; width];
                            for i in 0..off {
                                w[i] = dst_i16[i] as i32;
                            }
                            w[off..off + clen].copy_from_slice(chunk);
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
                dst_i16[c_base..c_base + 8].fill(0);
                let src = &cursor.buf[cursor.pos..cursor.pos + cnt];
                let mut or_b = 0i32;
                let mut bits = mb;
                let mut k = 0usize;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    let d = src[k];
                    or_b |= d.wrapping_add(0x8000);
                    dst_i16[c_base + bit] = d as i16;
                    k += 1;
                    bits &= bits - 1;
                }
                if (or_b & !0xFFFF) != 0 {
                    let mut w = vec![0i32; width];
                    for i in 0..c_base {
                        w[i] = dst_i16[i] as i32;
                    }
                    let mut bits2 = mb;
                    let mut k2 = 0usize;
                    while bits2 != 0 {
                        let bit = bits2.trailing_zeros() as usize;
                        w[c_base + bit] = src[k2];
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
                    w[c_base + bit] = cursor.next_res()?;
                    bits &= bits - 1;
                }
            } else {
                dst_i16[c_base..c_base + 8].fill(0);
                let mut bits = mb;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    let d = cursor.next_res()?;
                    if !fits_i16(d) {
                        let mut w = vec![0i32; width];
                        for i in 0..(c_base + 8) {
                            w[i] = dst_i16[i] as i32;
                        }
                        w[c_base + bit] = d;
                        bits &= bits - 1;
                        while bits != 0 {
                            let b2 = bits.trailing_zeros() as usize;
                            w[c_base + b2] = cursor.next_res()?;
                            bits &= bits - 1;
                        }
                        wide_opt = Some(w);
                        break;
                    }
                    dst_i16[c_base + bit] = d as i16;
                    bits &= bits - 1;
                }
            }
            cb += 1;
        }

        Ok(wide_opt)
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

        if avx2 && width >= 32 && height >= 17 {
            let mut strip_res = vec![0i16; 16 * width];
            while r + 16 <= height {
                let (d0_start, fc, sources) =
                    analyze_masked_strip_avx2(mask, r, width, *prev_row_first);
                if fc.iter().all(Option::is_none) {
                    r += 16;
                    continue;
                }
                if d0_start == 0 {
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
                    let row_wide = unsafe {
                        expand_masked_row_residuals_avx2(
                            cursor,
                            row_m,
                            &mut strip_res[k * width..(k + 1) * width],
                        )?
                    };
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
                            d0_start,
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
            // Padded AVX2 16-row tail for remaining 5..=15 rows when caller padded `frame`
            let rem = height - r;
            if (5..16).contains(&rem) && frame.len() >= (r + 16) * width {
                let mut pad_mask = vec![0u8; 17 * row_bytes];
                pad_mask[..(rem + 1) * row_bytes]
                    .copy_from_slice(&mask[(r - 1) * row_bytes..height * row_bytes]);
                let (d0_start, fc, sources) =
                    analyze_masked_strip_avx2(&pad_mask, 1, width, *prev_row_first);
                if fc.iter().all(Option::is_none) {
                    r = height;
                } else if d0_start != 0 {
                    let mut wide_strip: Option<Vec<i32>> = None;
                    for k in 0..rem {
                        let row_m = &pad_mask[(1 + k) * row_bytes..(2 + k) * row_bytes];
                        if fc[k].is_none() {
                            strip_res[k * width..(k + 1) * width].fill(0);
                            if let Some(ref mut ws) = wide_strip {
                                ws[k * width..(k + 1) * width].fill(0);
                            }
                            continue;
                        }
                        let row_wide = unsafe {
                            expand_masked_row_residuals_avx2(
                                cursor,
                                row_m,
                                &mut strip_res[k * width..(k + 1) * width],
                            )?
                        };
                        if let Some(rw) = row_wide {
                            let ws = wide_strip.get_or_insert_with(|| {
                                let mut v = vec![0i32; rem * width];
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
                        reconstruct_masked_strip_from_i32(
                            frame,
                            mask,
                            r,
                            rem,
                            width,
                            &ws,
                            prev_row_first,
                            oor,
                        );
                    } else {
                        strip_res[rem * width..16 * width].fill(0);
                        unsafe {
                            reconstruct_med2d_masked_strip_avx2_16(
                                &mut frame[(r - 1) * width..(r + 16) * width],
                                &pad_mask,
                                1,
                                width,
                                zero_value,
                                d0_start,
                                &strip_res,
                                &fc,
                                &sources,
                                prev_row_first,
                                oor,
                            );
                        }
                    }
                    r = height;
                }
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
                    let row_wide = if avx2 {
                        unsafe {
                            expand_masked_row_residuals_avx2(
                                cursor,
                                row_m,
                                &mut strip_res[k * width..(k + 1) * width],
                            )?
                        }
                    } else {
                        expand_masked_row_residuals_sse2(
                            cursor,
                            row_m,
                            &mut strip_res[k * width..(k + 1) * width],
                        )?
                    };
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

    /// 16-row AVX2 staggered dual-lane (8+8) masked diagonal wavefront MED_2D kernel in biased `i16`.
    /// Decouples low 128-bit lane (rows `r0..r0+8` at `d0`) and high 128-bit lane (rows `r0+8..r0+16`
    /// at `d0 - 16`) for 1-cycle in-lane `vpalignr` `b` and `m_b` formation, folds `last_valid` into `a`
    /// on invalid lanes (eliminating the separate `last_valid_v` register and blend chain), and generates
    /// `m_cur` purely in YMM via `vpmovzxbw` + `vpsllw`/`vpsraw` (zero GPR-to-XMM transfers).
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn reconstruct_med2d_masked_strip_avx2_16(
        frame: &mut [u16],
        mask: &[u8],
        r0: usize,
        width: usize,
        zero_value: u16,
        d0_start: usize,
        strip_res: &[i16],
        fc: &[Option<usize>; 16],
        sources: &[PrevRowSource; 16],
        prev_row_first: &mut i32,
        oor: &mut i32,
    ) {
        debug_assert!(r0 >= 1 && width >= 32 && (width & 7) == 0 && d0_start >= 24 && (d0_start & 7) == 0);
        let row_bytes = width >> 3;
        let mut o = *oor;
        let mut lv_init = [0i16; 16];

        // 1. Staggered triangular prologue:
        //    Half A (k = 0..8):  row r0 + k, cols 0..(d0_start - k)
        //    Half B (k = 8..16): row r0 + k, cols 0..(d0_start - 8 - k)
        for k in 0..16usize {
            let r = r0 + k;
            let row_off = r * width;
            let row_res = &strip_res[k * width..(k + 1) * width];
            let mut last_valid = match sources[k] {
                PrevRowSource::Known(v) => v,
                PrevRowSource::InStrip { k: kp, fc: fcp } => {
                    let kp_end = if kp < 8 { d0_start - kp } else { d0_start - 8 - kp };
                    if fcp < kp_end {
                        *frame.get_unchecked((r0 + kp) * width + fcp) as i32
                    } else {
                        0
                    }
                }
            };
            let end_c = if k < 8 { d0_start - k } else { d0_start - 8 - k };
            let start_c = fc[k].unwrap_or(end_c).min(end_c);
            for col in start_c..end_c {
                if mask_is_valid(mask, row_off + col) {
                    let pred = med2d_masked(frame, mask, width, r, col, last_valid);
                    let val = pred.wrapping_add(*row_res.get_unchecked(col) as i32);
                    o |= val;
                    *frame.get_unchecked_mut(row_off + col) = val as u16;
                    last_valid = val;
                }
            }
            lv_init[k] = ((last_valid as u16) ^ 0x8000) as i16;
        }

        // 2. Initialize staggered diagonal state vectors and SIMD masks at d0 = d0_start / d_b = d0_start - 16.
        //    Invariant: `a[k]` equals `last_valid` of row `k` (which equals pixel `(r0+k, col)` when `m_a[k] != 0`).
        let mut c_init = [0i16; 16];
        let mut a_ok_bits = 0u16;
        let mut c_ok_bits = 0u16;
        let d_b_start = d0_start - 16;
        for k in 0..8usize {
            let col_a = d0_start - 1 - k;
            c_init[k] = (*frame.get_unchecked((r0 + k - 1) * width + col_a) ^ 0x8000) as i16;
            if mask_is_valid(mask, (r0 + k) * width + col_a) {
                a_ok_bits |= 1u16 << k;
            }
            if mask_is_valid(mask, (r0 + k - 1) * width + col_a) {
                c_ok_bits |= 1u16 << k;
            }
            let col_b = d_b_start - 1 - k;
            c_init[8 + k] =
                (*frame.get_unchecked((r0 + 7 + k) * width + col_b) ^ 0x8000) as i16;
            if mask_is_valid(mask, (r0 + 8 + k) * width + col_b) {
                a_ok_bits |= 1u16 << (8 + k);
            }
            if mask_is_valid(mask, (r0 + 7 + k) * width + col_b) {
                c_ok_bits |= 1u16 << (8 + k);
            }
        }

        let bit_masks = _mm256_setr_epi16(
            1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, i16::MIN,
        );
        let mut a = _mm256_loadu_si256(lv_init.as_ptr() as *const __m256i);
        let mut c = _mm256_loadu_si256(c_init.as_ptr() as *const __m256i);
        let mut m_a = expand_u16_mask_to_i16x16_avx2(a_ok_bits, bit_masks);
        let mut m_c = expand_u16_mask_to_i16x16_avx2(c_ok_bits, bit_masks);
        let sign16 = _mm256_set1_epi16(i16::MIN);
        let zero_val_biased = _mm256_set1_epi16((zero_value ^ 0x8000) as i16);
        let mut oor_v = _mm256_setzero_si256();
        let mask8_tbl = MASK8_TO_I16X8.as_ptr();

        let frame_ptr = frame.as_mut_ptr();
        let top_a_ptr = frame_ptr.add((r0 - 1) * width) as *const u16;
        let top_b_ptr = frame_ptr.add((r0 + 7) * width) as *const u16;
        let f_ptr = frame_ptr.add(r0 * width);
        let res_ptr = strip_res.as_ptr();
        let m_ptr = mask.as_ptr();
        let diag_stride = width - 1;

        let mut d0 = d0_start;
        while d0 + 8 <= width {
            let d_b = d0 - 16;
            let q = d0 >> 3;
            let q_b = q - 2;
            let top_m_a = *m_ptr.add((r0 - 1) * row_bytes + q);
            let top_m_b = *m_ptr.add((r0 + 7) * row_bytes + q_b);

            // Pack 16 staggered mask bytes using a single advancing pointer per half (no 16x offset spills!)
            let mut mp0 = m_ptr.add(r0 * row_bytes + q - 1);
            let mut mb_w0 = *mp0.add(1) as u64;
            for k in 1..8usize {
                mp0 = mp0.add(row_bytes);
                let w = u16::from_le_bytes([*mp0, *mp0.add(1)]);
                mb_w0 |= ((w >> (8 - k)) as u8 as u64) << (k * 8);
            }
            let mut mp1 = m_ptr.add((r0 + 8) * row_bytes + q_b - 1);
            let mut mb_w1 = *mp1.add(1) as u64;
            for j in 1..8usize {
                mp1 = mp1.add(row_bytes);
                let w = u16::from_le_bytes([*mp1, *mp1.add(1)]);
                mb_w1 |= ((w >> (8 - j)) as u8 as u64) << (j * 8);
            }

            // Fast skip: completely empty 16x8 tile (e.g., sky band)
            if (mb_w0 | mb_w1) == 0
                && top_m_a == 0
                && top_m_b == 0
                && _mm256_movemask_epi8(_mm256_or_si256(m_a, m_c)) == 0
            {
                d0 += 8;
                continue;
            }

            // Load and transpose 16x8 residuals via constant diagonal stride `width - 1`
            let mut m = [_mm256_setzero_si256(); 8];
            let rp0 = res_ptr.add(d0);
            let rp1 = res_ptr.add(8 * width + d_b);
            for (k, slot) in m.iter_mut().enumerate() {
                let off = k * diag_stride;
                let lo = _mm_loadu_si128(rp0.add(off) as *const __m128i);
                let hi = _mm_loadu_si128(rp1.add(off) as *const __m128i);
                *slot = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            }
            transpose8x8_i16_avx2(&mut m);

            let top_a8 = _mm_loadu_si128(top_a_ptr.add(d0) as *const __m128i);
            let top_b8 = _mm_loadu_si128(top_b_ptr.add(d_b) as *const __m128i);
            let mut top_pair = _mm256_xor_si256(
                _mm256_inserti128_si256(_mm256_castsi128_si256(top_a8), top_b8, 1),
                sign16,
            );

            // Fast path: 100% valid tile (all 16 rows + both top rows + incoming edges valid)
            if (mb_w0 & mb_w1) == u64::MAX
                && top_m_a == 0xFF
                && top_m_b == 0xFF
                && _mm256_movemask_epi8(_mm256_and_si256(m_a, m_c)) == -1i32
            {
                for slot in &mut m {
                    let top_s = _mm256_slli_si256(top_pair, 14);
                    top_pair = _mm256_srli_si256(top_pair, 2);
                    let b = _mm256_alignr_epi8(a, top_s, 14);

                    let res = *slot;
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

                    *slot = val;
                    c = b;
                    a = val;
                }
            } else {
                // Bit-reverse all 16 mask bytes into both bytes of each i16 lane so bit `t` sits
                // directly at bit 7 (`vpblendvb` sign bit) and advances via a single `vpaddb` per step.
                let mv = _mm_set_epi64x(mb_w1 as i64, mb_w0 as i64);
                let nib_mask = _mm_set1_epi8(0x0F);
                let rev_lo_tbl = _mm_setr_epi8(
                    0x00, -128, 0x40, -64, 0x20, -96, 0x60, -32, 0x10, -112, 0x50, -48, 0x30,
                    -80, 0x70, -16,
                );
                let rev_hi_tbl = _mm_setr_epi8(
                    0x00, 0x08, 0x04, 0x0C, 0x02, 0x0A, 0x06, 0x0E, 0x01, 0x09, 0x05, 0x0D, 0x03,
                    0x0B, 0x07, 0x0F,
                );
                let lo_nib = _mm_and_si128(mv, nib_mask);
                let hi_nib = _mm_and_si128(_mm_srli_epi16(mv, 4), nib_mask);
                let mv_rev = _mm_or_si128(
                    _mm_shuffle_epi8(rev_lo_tbl, lo_nib),
                    _mm_shuffle_epi8(rev_hi_tbl, hi_nib),
                );
                let mut m_cur_bits = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_unpacklo_epi8(mv_rev, mv_rev)),
                    _mm_unpackhi_epi8(mv_rev, mv_rev),
                    1,
                );
                let m_top_a = _mm_loadu_si128((*mask8_tbl.add(top_m_a as usize)).as_ptr() as *const __m128i);
                let m_top_b = _mm_loadu_si128((*mask8_tbl.add(top_m_b as usize)).as_ptr() as *const __m128i);
                let mut m_top_pair = _mm256_inserti128_si256(_mm256_castsi128_si256(m_top_a), m_top_b, 1);

                for slot in &mut m {
                    let top_s = _mm256_slli_si256(top_pair, 14);
                    top_pair = _mm256_srli_si256(top_pair, 2);
                    let b = _mm256_alignr_epi8(a, top_s, 14);

                    let m_top_s = _mm256_slli_si256(m_top_pair, 14);
                    m_top_pair = _mm256_srli_si256(m_top_pair, 2);
                    let m_b = _mm256_alignr_epi8(m_a, m_top_s, 14);

                    let m_cur = m_cur_bits;
                    m_cur_bits = _mm256_add_epi8(m_cur_bits, m_cur_bits);
                    let m_ab_cur = _mm256_and_si256(_mm256_and_si256(m_a, m_b), m_cur);
                    let m_abc_cur = _mm256_and_si256(m_ab_cur, m_c);
                    let not_a_cur = _mm256_andnot_si256(m_a, m_cur);
                    let m_use_b = _mm256_and_si256(not_a_cur, m_b);
                    let m_use_c = _mm256_and_si256(not_a_cur, m_c);

                    let lo = _mm256_min_epi16(a, b);
                    let hi = _mm256_max_epi16(a, b);
                    let ab = _mm256_add_epi16(a, b);
                    let clamped = _mm256_min_epi16(_mm256_max_epi16(c, lo), hi);
                    let med = _mm256_sub_epi16(ab, clamped);

                    let ac = _mm256_blendv_epi8(a, c, m_use_c);
                    let one_or_none = _mm256_blendv_epi8(ac, b, m_use_b);
                    let avg = _mm256_add_epi16(
                        _mm256_and_si256(a, b),
                        _mm256_srai_epi16(_mm256_xor_si256(a, b), 1),
                    );
                    let fb = _mm256_blendv_epi8(one_or_none, avg, m_ab_cur);
                    let pred = _mm256_blendv_epi8(fb, med, m_abc_cur);

                    let res = *slot;
                    let val = _mm256_add_epi16(pred, res);
                    let sat = _mm256_adds_epi16(pred, res);
                    oor_v = _mm256_or_si256(oor_v, _mm256_xor_si256(val, sat));

                    *slot = _mm256_blendv_epi8(zero_val_biased, val, m_cur);

                    c = b;
                    a = val;
                    m_c = m_b;
                    m_a = m_cur;
                }
            }

            transpose8x8_i16_avx2(&mut m);
            let fp0 = f_ptr.add(d0);
            let fp1 = f_ptr.add(8 * width + d_b);
            for (k, &ov) in m.iter().enumerate() {
                let off = k * diag_stride;
                let u = _mm256_xor_si256(ov, sign16);
                _mm_storeu_si128(fp0.add(off) as *mut __m128i, _mm256_castsi256_si128(u));
                _mm_storeu_si128(fp1.add(off) as *mut __m128i, _mm256_extracti128_si256(u, 1));
            }
            d0 += 8;
        }

        if _mm256_testz_si256(oor_v, oor_v) == 0 {
            o |= -1;
        }

        // 3. Staggered triangular epilogue (row r0+7 finishes before r0+8 starts)
        let mut lv_end = [0i16; 16];
        _mm256_storeu_si256(lv_end.as_mut_ptr() as *mut __m256i, a);
        for k in 0..16usize {
            let r = r0 + k;
            let start_c = if k < 8 { d0 - k } else { d0 - 16 - (k - 8) };
            if start_c < width {
                let row_off = r * width;
                let row_res = &strip_res[k * width..(k + 1) * width];
                let mut last_valid = ((lv_end[k] as u16) ^ 0x8000) as i32;
                for col in start_c..width {
                    if mask_is_valid(mask, row_off + col) {
                        let pred = med2d_masked(frame, mask, width, r, col, last_valid);
                        let val = pred.wrapping_add(*row_res.get_unchecked(col) as i32);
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
                    let val = pred.wrapping_add(*row_res.get_unchecked(col) as i32);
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
                        let val = pred.wrapping_add(*row_res.get_unchecked(col) as i32);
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
// aarch64 NEON SIMD kernels (mandatory baseline NEON)
// =============================================================================

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
use simd_neon as simd_arch;

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
mod simd_neon {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::arch::aarch64::*;

    use super::{
        analyze_masked_strip, fits_i16, med2d, med2d_masked, reconstruct_masked_strip_from_i32,
        reconstruct_med2d_masked_row_scalar, reconstruct_med2d_unmasked_row_scalar,
        reconstruct_unmasked_strip_from_i32, transpose_8x8_bits_u64, zigzag_encode, PrevRowSource,
        ResidualCursor, EXPAND_SHUF_I16,
    };
    use crate::mask::mask_is_valid;
    use crate::types::DepthError;

    static BIT_MASKS_U16: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

    // -------------------------------------------------------------------------
    // Horizontal prefix sum & temporal add (LiDAR / HorizDelta decode hot path)
    // -------------------------------------------------------------------------

    #[inline(never)]
    pub(super) fn horiz_prefix_sum_u16(
        res: &[i32],
        dst: &mut [u16],
        left: &mut i32,
        oor: &mut i32,
    ) {
        let n = res.len();
        debug_assert_eq!(n, dst.len());
        // SAFETY: NEON is baseline on aarch64; slice bounds are enforced by loop conditions.
        unsafe {
            let zero = vdupq_n_s32(0);
            let mut carry = vdupq_n_s32(*left);
            let mut oor_v = zero;
            let mut i = 0usize;
            let r_ptr = res.as_ptr();
            let d_ptr = dst.as_mut_ptr();

            while i + 8 <= n {
                let d0 = vld1q_s32(r_ptr.add(i));
                let t0 = vaddq_s32(d0, vextq_s32::<3>(zero, d0));
                let p0 = vaddq_s32(t0, vextq_s32::<2>(zero, t0));

                let d1 = vld1q_s32(r_ptr.add(i + 4));
                let t1 = vaddq_s32(d1, vextq_s32::<3>(zero, d1));
                let p1 = vaddq_s32(t1, vextq_s32::<2>(zero, t1));

                let v0 = vaddq_s32(p0, carry);
                let carry1 = vdupq_laneq_s32::<3>(v0);
                let v1 = vaddq_s32(p1, carry1);
                carry = vdupq_laneq_s32::<3>(v1);

                oor_v = vorrq_s32(oor_v, vorrq_s32(v0, v1));
                let packed = vcombine_u16(
                    vmovn_u32(vreinterpretq_u32_s32(v0)),
                    vmovn_u32(vreinterpretq_u32_s32(v1)),
                );
                vst1q_u16(d_ptr.add(i), packed);
                i += 8;
            }

            let o32 = vgetq_lane_s32::<0>(oor_v)
                | vgetq_lane_s32::<1>(oor_v)
                | vgetq_lane_s32::<2>(oor_v)
                | vgetq_lane_s32::<3>(oor_v);
            let mut oor_s = *oor | o32;
            let mut l = vgetq_lane_s32::<0>(carry);

            while i < n {
                l = l.wrapping_add(*r_ptr.add(i));
                oor_s |= l;
                *d_ptr.add(i) = l as u16;
                i += 1;
            }
            *left = l;
            *oor = oor_s;
        }
    }

    #[inline(never)]
    pub(super) fn temporal_add_u16(
        prev: &[u16],
        res: &[i32],
        dst: &mut [u16],
        oor: &mut i32,
    ) {
        let n = res.len();
        debug_assert_eq!(n, prev.len());
        debug_assert_eq!(n, dst.len());
        // SAFETY: NEON is baseline on aarch64; slice bounds are enforced by loop conditions.
        unsafe {
            let mut oor_v = vdupq_n_s32(0);
            let mut i = 0usize;
            let p_ptr = prev.as_ptr();
            let r_ptr = res.as_ptr();
            let d_ptr = dst.as_mut_ptr();

            while i + 8 <= n {
                let p16 = vld1q_u16(p_ptr.add(i));
                let p0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(p16)));
                let p1 = vreinterpretq_s32_u32(vmovl_high_u16(p16));
                let d0 = vld1q_s32(r_ptr.add(i));
                let d1 = vld1q_s32(r_ptr.add(i + 4));
                let v0 = vaddq_s32(p0, d0);
                let v1 = vaddq_s32(p1, d1);
                oor_v = vorrq_s32(oor_v, vorrq_s32(v0, v1));
                let packed = vcombine_u16(
                    vmovn_u32(vreinterpretq_u32_s32(v0)),
                    vmovn_u32(vreinterpretq_u32_s32(v1)),
                );
                vst1q_u16(d_ptr.add(i), packed);
                i += 8;
            }

            let o32 = vgetq_lane_s32::<0>(oor_v)
                | vgetq_lane_s32::<1>(oor_v)
                | vgetq_lane_s32::<2>(oor_v)
                | vgetq_lane_s32::<3>(oor_v);
            let mut oor_s = *oor | o32;

            while i < n {
                let v = (*p_ptr.add(i) as i32).wrapping_add(*r_ptr.add(i));
                oor_s |= v;
                *d_ptr.add(i) = v as u16;
                i += 1;
            }
            *oor = oor_s;
        }
    }

    // -------------------------------------------------------------------------
    // P-frame SAR & horizontal/temporal row encode kernels
    // -------------------------------------------------------------------------

    #[inline(never)]
    pub(super) fn pframe_row_sar(cur: &[u16], prev: &[u16], prev_row_first: i32) -> (u64, u64) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        if width == 0 {
            return (0, 0);
        }
        // SAFETY: NEON is baseline on aarch64; `width > 0` checked above.
        unsafe {
            let c0 = *cur.get_unchecked(0) as i32;
            let mut sar_i = (c0 - prev_row_first).unsigned_abs() as u64;
            let mut sar_t = (c0 - *prev.get_unchecked(0) as i32).unsigned_abs() as u64;

            let c_ptr = cur.as_ptr();
            let p_ptr = prev.as_ptr();
            let mut c = 1usize;

            while c + 8 <= width {
                // Flush every 8,192 px (1,024 iters) to prevent u32 lane overflow.
                let chunk_end = (c + 8192).min(width - ((width - c) & 7));
                let mut acc_i = vdupq_n_u32(0);
                let mut acc_t = vdupq_n_u32(0);
                while c < chunk_end {
                    let x = vld1q_u16(c_ptr.add(c));
                    let l = vld1q_u16(c_ptr.add(c - 1));
                    let p = vld1q_u16(p_ptr.add(c));
                    acc_i = vpadalq_u16(acc_i, vabdq_u16(x, l));
                    acc_t = vpadalq_u16(acc_t, vabdq_u16(x, p));
                    c += 8;
                }
                sar_i += vaddvq_u32(acc_i) as u64;
                sar_t += vaddvq_u32(acc_t) as u64;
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
    }

    #[inline(never)]
    pub(super) fn emit_horiz_row(cur: &[u16], prev_row_first: i32, out: &mut Vec<u32>) {
        let width = cur.len();
        if width == 0 {
            return;
        }
        let base = out.len();
        out.reserve(width);
        // SAFETY: NEON is baseline on aarch64; `reserve(width)` guarantees writable capacity.
        unsafe {
            let dst = out.as_mut_ptr().add(base);
            let src = cur.as_ptr();
            *dst = zigzag_encode(*src as i32 - prev_row_first);
            let mut c = 1usize;
            while c + 8 <= width {
                let x16 = vld1q_u16(src.add(c));
                let l16 = vld1q_u16(src.add(c - 1));
                let d0 = vsubq_s32(
                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(x16))),
                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(l16))),
                );
                let d1 = vsubq_s32(
                    vreinterpretq_s32_u32(vmovl_high_u16(x16)),
                    vreinterpretq_s32_u32(vmovl_high_u16(l16)),
                );
                let z0 = veorq_u32(
                    vreinterpretq_u32_s32(vshlq_n_s32::<1>(d0)),
                    vreinterpretq_u32_s32(vshrq_n_s32::<31>(d0)),
                );
                let z1 = veorq_u32(
                    vreinterpretq_u32_s32(vshlq_n_s32::<1>(d1)),
                    vreinterpretq_u32_s32(vshrq_n_s32::<31>(d1)),
                );
                vst1q_u32(dst.add(c), z0);
                vst1q_u32(dst.add(c + 4), z1);
                c += 8;
            }
            while c < width {
                *dst.add(c) = zigzag_encode(*src.add(c) as i32 - *src.add(c - 1) as i32);
                c += 1;
            }
            out.set_len(base + width);
        }
    }

    #[inline(never)]
    pub(super) fn emit_temporal_row(cur: &[u16], prev: &[u16], out: &mut Vec<u32>) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        let base = out.len();
        out.reserve(width);
        // SAFETY: NEON is baseline on aarch64; `reserve(width)` guarantees writable capacity.
        unsafe {
            let dst = out.as_mut_ptr().add(base);
            let c_ptr = cur.as_ptr();
            let p_ptr = prev.as_ptr();
            let mut c = 0usize;
            while c + 8 <= width {
                let x16 = vld1q_u16(c_ptr.add(c));
                let p16 = vld1q_u16(p_ptr.add(c));
                let d0 = vsubq_s32(
                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(x16))),
                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(p16))),
                );
                let d1 = vsubq_s32(
                    vreinterpretq_s32_u32(vmovl_high_u16(x16)),
                    vreinterpretq_s32_u32(vmovl_high_u16(p16)),
                );
                let z0 = veorq_u32(
                    vreinterpretq_u32_s32(vshlq_n_s32::<1>(d0)),
                    vreinterpretq_u32_s32(vshrq_n_s32::<31>(d0)),
                );
                let z1 = veorq_u32(
                    vreinterpretq_u32_s32(vshlq_n_s32::<1>(d1)),
                    vreinterpretq_u32_s32(vshrq_n_s32::<31>(d1)),
                );
                vst1q_u32(dst.add(c), z0);
                vst1q_u32(dst.add(c + 4), z1);
                c += 8;
            }
            while c < width {
                *dst.add(c) = zigzag_encode(*c_ptr.add(c) as i32 - *p_ptr.add(c) as i32);
                c += 1;
            }
            out.set_len(base + width);
        }
    }

    // -------------------------------------------------------------------------
    // MED_2D Encode NEON kernels (unmasked & masked)
    // -------------------------------------------------------------------------

    #[inline(always)]
    unsafe fn expand_u8_mask_to_u16x8_neon(bits: u8, bit_masks: uint16x8_t) -> uint16x8_t {
        vtstq_u16(vdupq_n_u16(bits as u16), bit_masks)
    }

    #[inline(always)]
    unsafe fn blend_neon(if_false: int16x8_t, if_true: int16x8_t, mask: uint16x8_t) -> int16x8_t {
        vbslq_s16(mask, if_true, if_false)
    }

    #[inline(never)]
    pub(super) fn emit_med2d_unmasked_row(cur: &[u16], prev: &[u16], out: &mut Vec<u32>) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        if width == 0 {
            return;
        }
        let base = out.len();
        out.reserve(width);
        // SAFETY: NEON is baseline on aarch64; `reserve(width)` guarantees writable capacity.
        unsafe {
            let dst = out.as_mut_ptr().add(base);
            let c_ptr = cur.as_ptr();
            let p_ptr = prev.as_ptr();
            *dst = zigzag_encode(*c_ptr as i32 - *p_ptr as i32);
            let sign16 = vdupq_n_s16(i16::MIN);
            let mut c = 1usize;

            while c + 8 <= width {
                let x16 = vld1q_u16(c_ptr.add(c));
                let a_s = veorq_s16(vreinterpretq_s16_u16(vld1q_u16(c_ptr.add(c - 1))), sign16);
                let b_s = veorq_s16(vreinterpretq_s16_u16(vld1q_u16(p_ptr.add(c))), sign16);
                let c_s = veorq_s16(vreinterpretq_s16_u16(vld1q_u16(p_ptr.add(c - 1))), sign16);

                let lo = vminq_s16(a_s, b_s);
                let hi = vmaxq_s16(a_s, b_s);
                let clamped = vminq_s16(vmaxq_s16(c_s, lo), hi);
                let pred = vreinterpretq_u16_s16(veorq_s16(
                    vsubq_s16(vaddq_s16(a_s, b_s), clamped),
                    sign16,
                ));

                let d0 = vsubq_s32(
                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(x16))),
                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(pred))),
                );
                let d1 = vsubq_s32(
                    vreinterpretq_s32_u32(vmovl_high_u16(x16)),
                    vreinterpretq_s32_u32(vmovl_high_u16(pred)),
                );
                let z0 = veorq_u32(
                    vreinterpretq_u32_s32(vshlq_n_s32::<1>(d0)),
                    vreinterpretq_u32_s32(vshrq_n_s32::<31>(d0)),
                );
                let z1 = veorq_u32(
                    vreinterpretq_u32_s32(vshlq_n_s32::<1>(d1)),
                    vreinterpretq_u32_s32(vshrq_n_s32::<31>(d1)),
                );
                vst1q_u32(dst.add(c), z0);
                vst1q_u32(dst.add(c + 4), z1);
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
    }

    #[inline(never)]
    pub(super) fn emit_med2d_masked_row(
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
        // SAFETY: NEON is baseline on aarch64; `(width & 7) == 0` and `reserve(width)` holds.
        unsafe {
            let c_ptr = cur.as_ptr();
            let p_ptr = prev.as_ptr();
            let sign16 = vdupq_n_s16(i16::MIN);
            let bit_masks = vld1q_u16(BIT_MASKS_U16.as_ptr());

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
                    let x16 = vld1q_u16(c_ptr.add(c_base));
                    let a_s =
                        veorq_s16(vreinterpretq_s16_u16(vld1q_u16(c_ptr.add(c_base - 1))), sign16);
                    let b_s =
                        veorq_s16(vreinterpretq_s16_u16(vld1q_u16(p_ptr.add(c_base))), sign16);
                    let c_s =
                        veorq_s16(vreinterpretq_s16_u16(vld1q_u16(p_ptr.add(c_base - 1))), sign16);
                    let lo = vminq_s16(a_s, b_s);
                    let hi = vmaxq_s16(a_s, b_s);
                    let clamped = vminq_s16(vmaxq_s16(c_s, lo), hi);
                    let pred = vreinterpretq_u16_s16(veorq_s16(
                        vsubq_s16(vaddq_s16(a_s, b_s), clamped),
                        sign16,
                    ));
                    let d0 = vsubq_s32(
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(x16))),
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(pred))),
                    );
                    let d1 = vsubq_s32(
                        vreinterpretq_s32_u32(vmovl_high_u16(x16)),
                        vreinterpretq_s32_u32(vmovl_high_u16(pred)),
                    );
                    let z0 = veorq_u32(
                        vreinterpretq_u32_s32(vshlq_n_s32::<1>(d0)),
                        vreinterpretq_u32_s32(vshrq_n_s32::<31>(d0)),
                    );
                    let z1 = veorq_u32(
                        vreinterpretq_u32_s32(vshlq_n_s32::<1>(d1)),
                        vreinterpretq_u32_s32(vshrq_n_s32::<31>(d1)),
                    );
                    let base = out.len();
                    let dst = out.as_mut_ptr().add(base);
                    vst1q_u32(dst, z0);
                    vst1q_u32(dst.add(4), z1);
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
                    let x16 = vld1q_u16(c_ptr.add(c_base));
                    let a_s =
                        veorq_s16(vreinterpretq_s16_u16(vld1q_u16(c_ptr.add(c_base - 1))), sign16);
                    let b_s =
                        veorq_s16(vreinterpretq_s16_u16(vld1q_u16(p_ptr.add(c_base))), sign16);
                    let c_s =
                        veorq_s16(vreinterpretq_s16_u16(vld1q_u16(p_ptr.add(c_base - 1))), sign16);

                    let lo = vminq_s16(a_s, b_s);
                    let hi = vmaxq_s16(a_s, b_s);
                    let med = vsubq_s16(vaddq_s16(a_s, b_s), vminq_s16(vmaxq_s16(c_s, lo), hi));
                    let avg = vaddq_s16(
                        vandq_s16(a_s, b_s),
                        vshrq_n_s16::<1>(veorq_s16(a_s, b_s)),
                    );

                    let m_a = expand_u8_mask_to_u16x8_neon(a_ok_8, bit_masks);
                    let m_b = expand_u8_mask_to_u16x8_neon(b_ok_8, bit_masks);
                    let m_c = expand_u8_mask_to_u16x8_neon(c_ok_8, bit_masks);
                    let m_ab = vandq_u16(m_a, m_b);
                    let m_abc = vandq_u16(m_ab, m_c);

                    let one_or_c = blend_neon(blend_neon(c_s, b_s, m_b), a_s, m_a);
                    let fb = blend_neon(one_or_c, avg, m_ab);
                    let pred = vreinterpretq_u16_s16(veorq_s16(blend_neon(fb, med, m_abc), sign16));

                    let d0 = vsubq_s32(
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(x16))),
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(pred))),
                    );
                    let d1 = vsubq_s32(
                        vreinterpretq_s32_u32(vmovl_high_u16(x16)),
                        vreinterpretq_s32_u32(vmovl_high_u16(pred)),
                    );
                    let z0 = veorq_u32(
                        vreinterpretq_u32_s32(vshlq_n_s32::<1>(d0)),
                        vreinterpretq_u32_s32(vshrq_n_s32::<31>(d0)),
                    );
                    let z1 = veorq_u32(
                        vreinterpretq_u32_s32(vshlq_n_s32::<1>(d1)),
                        vreinterpretq_u32_s32(vshrq_n_s32::<31>(d1)),
                    );

                    let mut base = out.len();
                    let dst = out.as_mut_ptr();
                    if mb == 0xFF {
                        vst1q_u32(dst.add(base), z0);
                        vst1q_u32(dst.add(base + 4), z1);
                        out.set_len(base + 8);
                    } else {
                        let mut tmp = [0u32; 8];
                        vst1q_u32(tmp.as_mut_ptr(), z0);
                        vst1q_u32(tmp.as_mut_ptr().add(4), z1);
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
                            left.wrapping_add(up) >> 1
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
    }

    // -------------------------------------------------------------------------
    // Signed i32 -> i16 pack & 8x8 i16 in-register transpose (NEON)
    // -------------------------------------------------------------------------

    #[inline(never)]
    unsafe fn pack_i32_to_i16_neon(src: &[i32], dst: &mut [i16]) -> bool {
        let n = src.len();
        debug_assert_eq!(n, dst.len());
        let bias32 = vdupq_n_s32(0x8000);
        let mut or_v = vdupq_n_s32(0);
        let mut i = 0usize;
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 8 <= n {
            let d0 = vld1q_s32(s_ptr.add(i));
            let d1 = vld1q_s32(s_ptr.add(i + 4));
            or_v = vorrq_s32(
                or_v,
                vorrq_s32(vaddq_s32(d0, bias32), vaddq_s32(d1, bias32)),
            );
            vst1q_s16(d_ptr.add(i), vcombine_s16(vqmovn_s32(d0), vqmovn_s32(d1)));
            i += 8;
        }

        let mut or_s = vgetq_lane_s32::<0>(or_v)
            | vgetq_lane_s32::<1>(or_v)
            | vgetq_lane_s32::<2>(or_v)
            | vgetq_lane_s32::<3>(or_v);
        while i < n {
            let d = *s_ptr.add(i);
            or_s |= d.wrapping_add(0x8000);
            *d_ptr.add(i) = d as i16;
            i += 1;
        }
        (or_s & !0xFFFF) == 0
    }

    #[inline(always)]
    unsafe fn transpose8x8_i16_neon(r: &mut [int16x8_t; 8]) {
        let t0 = vzip1q_s16(r[0], r[1]);
        let t1 = vzip2q_s16(r[0], r[1]);
        let t2 = vzip1q_s16(r[2], r[3]);
        let t3 = vzip2q_s16(r[2], r[3]);
        let t4 = vzip1q_s16(r[4], r[5]);
        let t5 = vzip2q_s16(r[4], r[5]);
        let t6 = vzip1q_s16(r[6], r[7]);
        let t7 = vzip2q_s16(r[6], r[7]);

        let u0 = vzip1q_s32(vreinterpretq_s32_s16(t0), vreinterpretq_s32_s16(t2));
        let u1 = vzip2q_s32(vreinterpretq_s32_s16(t0), vreinterpretq_s32_s16(t2));
        let u2 = vzip1q_s32(vreinterpretq_s32_s16(t1), vreinterpretq_s32_s16(t3));
        let u3 = vzip2q_s32(vreinterpretq_s32_s16(t1), vreinterpretq_s32_s16(t3));
        let u4 = vzip1q_s32(vreinterpretq_s32_s16(t4), vreinterpretq_s32_s16(t6));
        let u5 = vzip2q_s32(vreinterpretq_s32_s16(t4), vreinterpretq_s32_s16(t6));
        let u6 = vzip1q_s32(vreinterpretq_s32_s16(t5), vreinterpretq_s32_s16(t7));
        let u7 = vzip2q_s32(vreinterpretq_s32_s16(t5), vreinterpretq_s32_s16(t7));

        r[0] = vreinterpretq_s16_s64(vzip1q_s64(
            vreinterpretq_s64_s32(u0),
            vreinterpretq_s64_s32(u4),
        ));
        r[1] = vreinterpretq_s16_s64(vzip2q_s64(
            vreinterpretq_s64_s32(u0),
            vreinterpretq_s64_s32(u4),
        ));
        r[2] = vreinterpretq_s16_s64(vzip1q_s64(
            vreinterpretq_s64_s32(u1),
            vreinterpretq_s64_s32(u5),
        ));
        r[3] = vreinterpretq_s16_s64(vzip2q_s64(
            vreinterpretq_s64_s32(u1),
            vreinterpretq_s64_s32(u5),
        ));
        r[4] = vreinterpretq_s16_s64(vzip1q_s64(
            vreinterpretq_s64_s32(u2),
            vreinterpretq_s64_s32(u6),
        ));
        r[5] = vreinterpretq_s16_s64(vzip2q_s64(
            vreinterpretq_s64_s32(u2),
            vreinterpretq_s64_s32(u6),
        ));
        r[6] = vreinterpretq_s16_s64(vzip1q_s64(
            vreinterpretq_s64_s32(u3),
            vreinterpretq_s64_s32(u7),
        ));
        r[7] = vreinterpretq_s16_s64(vzip2q_s64(
            vreinterpretq_s64_s32(u3),
            vreinterpretq_s64_s32(u7),
        ));
    }

    // -------------------------------------------------------------------------
    // Unmasked 8-row NEON Diagonal Wavefront MED_2D Decode
    // -------------------------------------------------------------------------

    pub(super) fn reconstruct_med2d_unmasked_rows(
        cursor: &mut ResidualCursor<'_>,
        frame: &mut [u16],
        width: usize,
        height: usize,
        oor: &mut i32,
    ) -> Result<(), DepthError> {
        let mut r = 1usize;

        if width >= 16 && r + 8 <= height {
            let mut strip_res = vec![0i16; 8 * width];
            while r + 8 <= height {
                let total = 8 * width;
                let mut wide_opt: Option<Vec<i32>> = None;
                let mut filled = 0usize;
                while filled < total {
                    let chunk = cursor.take_chunk(total - filled)?;
                    if let Some(ref mut wbuf) = wide_opt {
                        wbuf.extend_from_slice(chunk);
                    } else if !unsafe {
                        pack_i32_to_i16_neon(chunk, &mut strip_res[filled..filled + chunk.len()])
                    } {
                        let mut wbuf = Vec::with_capacity(total);
                        for &v in &strip_res[..filled] {
                            wbuf.push(v as i32);
                        }
                        wbuf.extend_from_slice(chunk);
                        wide_opt = Some(wbuf);
                    }
                    filled += chunk.len();
                }
                if let Some(wbuf) = wide_opt {
                    reconstruct_unmasked_strip_from_i32(frame, r, 8, width, &wbuf, oor);
                } else {
                    unsafe {
                        reconstruct_med2d_unmasked_strip_neon_8(frame, r, width, &strip_res, oor);
                    }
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

    #[inline(never)]
    unsafe fn reconstruct_med2d_unmasked_strip_neon_8(
        frame: &mut [u16],
        r0: usize,
        width: usize,
        strip_res: &[i16],
        oor: &mut i32,
    ) {
        debug_assert!(r0 >= 1 && width >= 16);
        let mut o = *oor;

        // 1. Prologue: row r0 + k, cols 0..(8 - k)
        for k in 0..8usize {
            let r = r0 + k;
            let row_res = &strip_res[k * width..(k + 1) * width];
            let (top_half, cur_half) = frame.split_at_mut(r * width);
            let prev = &top_half[(r - 1) * width..];
            let cur = &mut cur_half[..width];
            let mut up_left = *prev.get_unchecked(0) as i32;
            let mut left = up_left.wrapping_add(*row_res.get_unchecked(0) as i32);
            o |= left;
            *cur.get_unchecked_mut(0) = left as u16;
            let end_c = 8 - k;
            for col in 1..end_c {
                let up = *prev.get_unchecked(col) as i32;
                let val = med2d(left, up, up_left).wrapping_add(*row_res.get_unchecked(col) as i32);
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
        let mut a = vld1q_s16(a_init.as_ptr());
        let mut c = vld1q_s16(c_init.as_ptr());
        let sign16 = vdupq_n_s16(i16::MIN);
        let mut oor_v = vdupq_n_s16(0);

        let frame_ptr = frame.as_mut_ptr();
        let top_ptr = frame_ptr.add((r0 - 1) * width) as *const u16;
        let f_ptr = frame_ptr.add(r0 * width);
        let res_ptr = strip_res.as_ptr();

        let mut d0 = 8usize;
        while d0 + 8 <= width {
            let mut m = [vdupq_n_s16(0); 8];
            for (k, slot) in m.iter_mut().enumerate() {
                *slot = vld1q_s16(res_ptr.add(k * width + (d0 - k)));
            }
            transpose8x8_i16_neon(&mut m);

            let mut out_v = [vdupq_n_s16(0); 8];
            for t in 0..8usize {
                let top_s = (*top_ptr.add(d0 + t) ^ 0x8000) as i16;
                let b = vextq_s16::<7>(vdupq_n_s16(top_s), a);

                let res = m[t];
                let lo = vminq_s16(a, b);
                let hi = vmaxq_s16(a, b);
                let ab = vaddq_s16(a, b);
                let mc = vmaxq_s16(c, lo);
                let abr = vaddq_s16(ab, res);
                let clamped = vminq_s16(mc, hi);
                let val = vsubq_s16(abr, clamped);

                let pred = vsubq_s16(ab, clamped);
                let sat = vqaddq_s16(pred, res);
                oor_v = vorrq_s16(oor_v, veorq_s16(val, sat));

                out_v[t] = val;
                c = b;
                a = val;
            }

            transpose8x8_i16_neon(&mut out_v);
            for (k, &ov) in out_v.iter().enumerate() {
                let u = vreinterpretq_u16_s16(veorq_s16(ov, sign16));
                vst1q_u16(f_ptr.add(k * width + (d0 - k)), u);
            }
            d0 += 8;
        }

        if vmaxvq_u32(vreinterpretq_u32_s16(oor_v)) != 0 {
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
                    let val = med2d(left, up, up_left).wrapping_add(*row_res.get_unchecked(col) as i32);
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
    // Masked 8-row NEON Diagonal Wavefront MED_2D Decode
    // -------------------------------------------------------------------------

    unsafe fn expand_masked_row_residuals_neon(
        cursor: &mut ResidualCursor<'_>,
        row_m: &[u8],
        dst_i16: &mut [i16],
    ) -> Result<Option<Vec<i32>>, DepthError> {
        let width = dst_i16.len();
        let n_bytes = row_m.len();
        let mut wide_opt: Option<Vec<i32>> = None;
        let zero16 = vdupq_n_s16(0);
        let bias32 = vdupq_n_s32(0x8000);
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
                    let mut z = c0;
                    while z < c1 {
                        vst1q_s16(d_ptr.add(z), zero16);
                        z += 8;
                    }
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
                        w[off..off + clen].copy_from_slice(chunk);
                    } else if !pack_i32_to_i16_neon(chunk, &mut dst_i16[off..off + clen]) {
                        let mut w = vec![0i32; width];
                        for (dst_s, &src_s) in w[..off].iter_mut().zip(&dst_i16[..off]) {
                            *dst_s = src_s as i32;
                        }
                        w[off..off + clen].copy_from_slice(chunk);
                        wide_opt = Some(w);
                    }
                    off += clen;
                }
                continue;
            }

            // Mixed mask byte: 1-instruction TBL scatter when >= 8 buffered residuals remain
            let c_base = cb << 3;
            let cnt = mb.count_ones() as usize;
            if wide_opt.is_none() && cursor.pos + 8 <= cursor.len {
                let d0 = vld1q_s32(cursor.buf.as_ptr().add(cursor.pos));
                let d1 = vld1q_s32(cursor.buf.as_ptr().add(cursor.pos + 4));
                let or_v = vorrq_s32(vaddq_s32(d0, bias32), vaddq_s32(d1, bias32));
                let or_s = vgetq_lane_s32::<0>(or_v)
                    | vgetq_lane_s32::<1>(or_v)
                    | vgetq_lane_s32::<2>(or_v)
                    | vgetq_lane_s32::<3>(or_v);
                if (or_s & !0xFFFF) == 0 {
                    let p16 = vcombine_s16(vqmovn_s32(d0), vqmovn_s32(d1));
                    let shuf = vld1q_u8(EXPAND_SHUF_I16.get_unchecked(mb as usize).as_ptr());
                    let scattered = vreinterpretq_s16_u8(vqtbl1q_u8(
                        vreinterpretq_u8_s16(p16),
                        shuf,
                    ));
                    vst1q_s16(d_ptr.add(c_base), scattered);
                    cursor.pos += cnt;
                    cb += 1;
                    continue;
                }
            }

            if let Some(ref mut w) = wide_opt {
                w[c_base..c_base + 8].fill(0);
                let mut bits = mb;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    w[c_base + bit] = cursor.next_res()?;
                    bits &= bits - 1;
                }
            } else {
                vst1q_s16(d_ptr.add(c_base), zero16);
                let mut bits = mb;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    let d = cursor.next_res()?;
                    if !fits_i16(d) {
                        let mut w = vec![0i32; width];
                        for (dst_s, &src_s) in
                            w[..(c_base + 8)].iter_mut().zip(&dst_i16[..(c_base + 8)])
                        {
                            *dst_s = src_s as i32;
                        }
                        w[c_base + bit] = d;
                        bits &= bits - 1;
                        while bits != 0 {
                            let b2 = bits.trailing_zeros() as usize;
                            w[c_base + b2] = cursor.next_res()?;
                            bits &= bits - 1;
                        }
                        wide_opt = Some(w);
                        break;
                    }
                    *d_ptr.add(c_base + bit) = d as i16;
                    bits &= bits - 1;
                }
            }
            cb += 1;
        }

        Ok(wide_opt)
    }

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
        let row_bytes = width >> 3;
        let mut r = 1usize;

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
                    let row_wide = unsafe {
                        expand_masked_row_residuals_neon(
                            cursor,
                            row_m,
                            &mut strip_res[k * width..(k + 1) * width],
                        )?
                    };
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
                    reconstruct_masked_strip_from_i32(
                        frame,
                        mask,
                        r,
                        8,
                        width,
                        &ws,
                        prev_row_first,
                        oor,
                    );
                } else {
                    unsafe {
                        reconstruct_med2d_masked_strip_neon_8(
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

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn reconstruct_med2d_masked_strip_neon_8(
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

        // 1. Prologue: row r0 + k, cols 0..(8 - k)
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
                    let val = pred.wrapping_add(*row_res.get_unchecked(col) as i32);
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

        let mut a = vld1q_s16(a_init.as_ptr());
        let mut c = vld1q_s16(c_init.as_ptr());
        let mut last_valid_v = vld1q_s16(lv_init.as_ptr());
        let sign16 = vdupq_n_s16(i16::MIN);
        let zero_val_v = vdupq_n_s16(zero_value as i16);
        let bit_masks = vld1q_u16(BIT_MASKS_U16.as_ptr());
        let mut oor_v = vdupq_n_s16(0);

        let frame_ptr = frame.as_mut_ptr();
        let top_ptr = frame_ptr.add((r0 - 1) * width) as *const u16;
        let f_ptr = frame_ptr.add(r0 * width);
        let res_ptr = strip_res.as_ptr();
        let m_ptr = mask.as_ptr();

        let mut d0 = 8usize;
        while d0 + 8 <= width {
            let q = d0 >> 3;
            let top_m = *m_ptr.add((r0 - 1) * row_bytes + q);

            let mut mb_u64 = *m_ptr.add(r0 * row_bytes + q) as u64;
            for k in 1..8usize {
                let p = m_ptr.add((r0 + k) * row_bytes + q - 1);
                let w = u16::from_le_bytes([*p, *p.add(1)]);
                mb_u64 |= ((w >> (8 - k)) as u8 as u64) << (k * 8);
            }

            if mb_u64 == 0 && top_m == 0 && a_ok_bits == 0 && c_ok_bits == 0 {
                d0 += 8;
                continue;
            }

            let mut m = [vdupq_n_s16(0); 8];
            for (k, slot) in m.iter_mut().enumerate() {
                *slot = vld1q_s16(res_ptr.add(k * width + (d0 - k)));
            }
            transpose8x8_i16_neon(&mut m);

            let mut out_v = [vdupq_n_s16(0); 8];
            if mb_u64 == u64::MAX && top_m == 0xFF && a_ok_bits == 0xFF && c_ok_bits == 0xFF {
                for t in 0..8usize {
                    let top_s = (*top_ptr.add(d0 + t) ^ 0x8000) as i16;
                    let b = vextq_s16::<7>(vdupq_n_s16(top_s), a);

                    let res = m[t];
                    let lo = vminq_s16(a, b);
                    let hi = vmaxq_s16(a, b);
                    let ab = vaddq_s16(a, b);
                    let mc = vmaxq_s16(c, lo);
                    let abr = vaddq_s16(ab, res);
                    let clamped = vminq_s16(mc, hi);
                    let val = vsubq_s16(abr, clamped);

                    let pred = vsubq_s16(ab, clamped);
                    let sat = vqaddq_s16(pred, res);
                    oor_v = vorrq_s16(oor_v, veorq_s16(val, sat));

                    out_v[t] = veorq_s16(val, sign16);
                    c = b;
                    a = val;
                }
                last_valid_v = a;
            } else {
                let step_bits = transpose_8x8_bits_u64(mb_u64);
                let mut m_a = expand_u8_mask_to_u16x8_neon(a_ok_bits, bit_masks);
                let mut m_c = expand_u8_mask_to_u16x8_neon(c_ok_bits, bit_masks);

                for t in 0..8usize {
                    let top_s = (*top_ptr.add(d0 + t) ^ 0x8000) as i16;
                    let b = vextq_s16::<7>(vdupq_n_s16(top_s), a);

                    let top_ok = (top_m >> t) & 1;
                    let b_ok_bits = (a_ok_bits << 1) | top_ok;
                    let cur_ok_bits = step_bits[t];

                    let m_b = expand_u8_mask_to_u16x8_neon(b_ok_bits, bit_masks);
                    let m_cur = expand_u8_mask_to_u16x8_neon(cur_ok_bits, bit_masks);
                    let m_ab = vandq_u16(m_a, m_b);
                    let m_abc = vandq_u16(m_ab, m_c);

                    let res = m[t];
                    let lo = vminq_s16(a, b);
                    let hi = vmaxq_s16(a, b);
                    let ab = vaddq_s16(a, b);
                    let mc = vmaxq_s16(c, lo);
                    let abr = vaddq_s16(ab, res);
                    let clamped = vminq_s16(mc, hi);
                    let med_val = vsubq_s16(abr, clamped);

                    let avg_val = vaddq_s16(
                        vaddq_s16(vandq_s16(a, b), res),
                        vshrq_n_s16::<1>(veorq_s16(a, b)),
                    );
                    let no_ab = blend_neon(last_valid_v, c, m_c);
                    let one_or_none = blend_neon(blend_neon(no_ab, b, m_b), a, m_a);
                    let oon_val = vaddq_s16(one_or_none, res);
                    let fb_val = blend_neon(oon_val, avg_val, m_ab);

                    let val = blend_neon(fb_val, med_val, m_abc);

                    let pred = vsubq_s16(val, res);
                    let sat = vqaddq_s16(pred, res);
                    oor_v = vorrq_s16(oor_v, veorq_s16(val, sat));

                    last_valid_v = blend_neon(last_valid_v, val, m_cur);
                    out_v[t] = blend_neon(zero_val_v, veorq_s16(val, sign16), m_cur);

                    c = b;
                    a = val;
                    c_ok_bits = b_ok_bits;
                    a_ok_bits = cur_ok_bits;
                    m_c = m_b;
                    m_a = m_cur;
                }
            }

            transpose8x8_i16_neon(&mut out_v);
            for (k, &ov) in out_v.iter().enumerate() {
                vst1q_u16(f_ptr.add(k * width + (d0 - k)), vreinterpretq_u16_s16(ov));
            }
            d0 += 8;
        }

        if vmaxvq_u32(vreinterpretq_u32_s16(oor_v)) != 0 {
            o |= -1;
        }

        let mut lv_end = [0i16; 8];
        vst1q_s16(lv_end.as_mut_ptr(), last_valid_v);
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
                        let val = pred.wrapping_add(*row_res.get_unchecked(col) as i32);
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
// wasm32 simd128 kernels (`target_feature = "simd128"`)
// =============================================================================

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
use simd_wasm as simd_arch;

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod simd_wasm {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::arch::wasm32::*;

    use super::{
        analyze_masked_strip, fits_i16, med2d, med2d_masked, reconstruct_masked_strip_from_i32,
        reconstruct_med2d_masked_row_scalar, reconstruct_med2d_unmasked_row_scalar,
        reconstruct_unmasked_strip_from_i32, zigzag_encode, PrevRowSource, ResidualCursor,
        EXPAND_SHUF_I16,
    };
    use crate::mask::mask_is_valid;
    use crate::types::DepthError;

    // -------------------------------------------------------------------------
    // Horizontal prefix sum & temporal add (LiDAR / HorizDelta decode hot path)
    // -------------------------------------------------------------------------

    #[inline(never)]
    pub(super) fn horiz_prefix_sum_u16(
        res: &[i32],
        dst: &mut [u16],
        left: &mut i32,
        oor: &mut i32,
    ) {
        let n = res.len();
        debug_assert_eq!(n, dst.len());
        // SAFETY: `simd128` is enabled via `target_feature`; slice bounds enforced by loops.
        unsafe {
            let zero = i32x4_splat(0);
            let mut carry = i32x4_splat(*left);
            let mut oor_v = zero;
            let mut i = 0usize;
            let r_ptr = res.as_ptr();
            let d_ptr = dst.as_mut_ptr();

            while i + 8 <= n {
                let d0 = v128_load(r_ptr.add(i).cast());
                let t0 = i32x4_add(d0, i32x4_shuffle::<3, 4, 5, 6>(zero, d0));
                let p0 = i32x4_add(t0, i32x4_shuffle::<2, 3, 4, 5>(zero, t0));

                let d1 = v128_load(r_ptr.add(i + 4).cast());
                let t1 = i32x4_add(d1, i32x4_shuffle::<3, 4, 5, 6>(zero, d1));
                let p1 = i32x4_add(t1, i32x4_shuffle::<2, 3, 4, 5>(zero, t1));

                let v0 = i32x4_add(p0, carry);
                let carry1 = i32x4_shuffle::<3, 3, 3, 3>(v0, v0);
                let v1 = i32x4_add(p1, carry1);
                carry = i32x4_shuffle::<3, 3, 3, 3>(v1, v1);

                oor_v = v128_or(oor_v, v128_or(v0, v1));
                v128_store(d_ptr.add(i).cast(), u16x8_narrow_i32x4(v0, v1));
                i += 8;
            }

            let o32 = i32x4_extract_lane::<0>(oor_v)
                | i32x4_extract_lane::<1>(oor_v)
                | i32x4_extract_lane::<2>(oor_v)
                | i32x4_extract_lane::<3>(oor_v);
            let mut oor_s = *oor | o32;
            let mut l = i32x4_extract_lane::<0>(carry);

            while i < n {
                l = l.wrapping_add(*r_ptr.add(i));
                oor_s |= l;
                *d_ptr.add(i) = l as u16;
                i += 1;
            }
            *left = l;
            *oor = oor_s;
        }
    }

    #[inline(never)]
    pub(super) fn temporal_add_u16(
        prev: &[u16],
        res: &[i32],
        dst: &mut [u16],
        oor: &mut i32,
    ) {
        let n = res.len();
        debug_assert_eq!(n, prev.len());
        debug_assert_eq!(n, dst.len());
        // SAFETY: `simd128` is enabled via `target_feature`; slice bounds enforced by loops.
        unsafe {
            let mut oor_v = i32x4_splat(0);
            let mut i = 0usize;
            let p_ptr = prev.as_ptr();
            let r_ptr = res.as_ptr();
            let d_ptr = dst.as_mut_ptr();

            while i + 8 <= n {
                let p16 = v128_load(p_ptr.add(i).cast());
                let p0 = i32x4_extend_low_u16x8(p16);
                let p1 = i32x4_extend_high_u16x8(p16);
                let d0 = v128_load(r_ptr.add(i).cast());
                let d1 = v128_load(r_ptr.add(i + 4).cast());
                let v0 = i32x4_add(p0, d0);
                let v1 = i32x4_add(p1, d1);
                oor_v = v128_or(oor_v, v128_or(v0, v1));
                v128_store(d_ptr.add(i).cast(), u16x8_narrow_i32x4(v0, v1));
                i += 8;
            }

            let o32 = i32x4_extract_lane::<0>(oor_v)
                | i32x4_extract_lane::<1>(oor_v)
                | i32x4_extract_lane::<2>(oor_v)
                | i32x4_extract_lane::<3>(oor_v);
            let mut oor_s = *oor | o32;

            while i < n {
                let v = (*p_ptr.add(i) as i32).wrapping_add(*r_ptr.add(i));
                oor_s |= v;
                *d_ptr.add(i) = v as u16;
                i += 1;
            }
            *oor = oor_s;
        }
    }

    // -------------------------------------------------------------------------
    // P-frame SAR & horizontal/temporal row encode kernels
    // -------------------------------------------------------------------------

    #[inline(never)]
    pub(super) fn pframe_row_sar(cur: &[u16], prev: &[u16], prev_row_first: i32) -> (u64, u64) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        if width == 0 {
            return (0, 0);
        }
        // SAFETY: `simd128` is enabled via `target_feature`; `width > 0` checked above.
        unsafe {
            let c0 = *cur.get_unchecked(0) as i32;
            let mut sar_i = (c0 - prev_row_first).unsigned_abs() as u64;
            let mut sar_t = (c0 - *prev.get_unchecked(0) as i32).unsigned_abs() as u64;

            let c_ptr = cur.as_ptr();
            let p_ptr = prev.as_ptr();
            let mut c = 1usize;

            while c + 8 <= width {
                let chunk_end = (c + 8192).min(width - ((width - c) & 7));
                let mut acc_i = u32x4_splat(0);
                let mut acc_t = u32x4_splat(0);
                while c < chunk_end {
                    let x = v128_load(c_ptr.add(c).cast());
                    let l = v128_load(c_ptr.add(c - 1).cast());
                    let p = v128_load(p_ptr.add(c).cast());
                    let di = v128_or(u16x8_sub_sat(x, l), u16x8_sub_sat(l, x));
                    let dt = v128_or(u16x8_sub_sat(x, p), u16x8_sub_sat(p, x));
                    acc_i = i32x4_add(acc_i, i32x4_extadd_pairwise_u16x8(di));
                    acc_t = i32x4_add(acc_t, i32x4_extadd_pairwise_u16x8(dt));
                    c += 8;
                }
                sar_i += u32x4_extract_lane::<0>(acc_i) as u64
                    + u32x4_extract_lane::<1>(acc_i) as u64
                    + u32x4_extract_lane::<2>(acc_i) as u64
                    + u32x4_extract_lane::<3>(acc_i) as u64;
                sar_t += u32x4_extract_lane::<0>(acc_t) as u64
                    + u32x4_extract_lane::<1>(acc_t) as u64
                    + u32x4_extract_lane::<2>(acc_t) as u64
                    + u32x4_extract_lane::<3>(acc_t) as u64;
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
    }

    #[inline(never)]
    pub(super) fn emit_horiz_row(cur: &[u16], prev_row_first: i32, out: &mut Vec<u32>) {
        let width = cur.len();
        if width == 0 {
            return;
        }
        let base = out.len();
        out.reserve(width);
        // SAFETY: `simd128` is enabled via `target_feature`; `reserve(width)` guarantees capacity.
        unsafe {
            let dst = out.as_mut_ptr().add(base);
            let src = cur.as_ptr();
            *dst = zigzag_encode(*src as i32 - prev_row_first);
            let mut c = 1usize;
            while c + 8 <= width {
                let x16 = v128_load(src.add(c).cast());
                let l16 = v128_load(src.add(c - 1).cast());
                let d0 = i32x4_sub(i32x4_extend_low_u16x8(x16), i32x4_extend_low_u16x8(l16));
                let d1 = i32x4_sub(i32x4_extend_high_u16x8(x16), i32x4_extend_high_u16x8(l16));
                let z0 = v128_xor(i32x4_shl(d0, 1), i32x4_shr(d0, 31));
                let z1 = v128_xor(i32x4_shl(d1, 1), i32x4_shr(d1, 31));
                v128_store(dst.add(c).cast(), z0);
                v128_store(dst.add(c + 4).cast(), z1);
                c += 8;
            }
            while c < width {
                *dst.add(c) = zigzag_encode(*src.add(c) as i32 - *src.add(c - 1) as i32);
                c += 1;
            }
            out.set_len(base + width);
        }
    }

    #[inline(never)]
    pub(super) fn emit_temporal_row(cur: &[u16], prev: &[u16], out: &mut Vec<u32>) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        let base = out.len();
        out.reserve(width);
        // SAFETY: `simd128` is enabled via `target_feature`; `reserve(width)` guarantees capacity.
        unsafe {
            let dst = out.as_mut_ptr().add(base);
            let c_ptr = cur.as_ptr();
            let p_ptr = prev.as_ptr();
            let mut c = 0usize;
            while c + 8 <= width {
                let x16 = v128_load(c_ptr.add(c).cast());
                let p16 = v128_load(p_ptr.add(c).cast());
                let d0 = i32x4_sub(i32x4_extend_low_u16x8(x16), i32x4_extend_low_u16x8(p16));
                let d1 = i32x4_sub(i32x4_extend_high_u16x8(x16), i32x4_extend_high_u16x8(p16));
                let z0 = v128_xor(i32x4_shl(d0, 1), i32x4_shr(d0, 31));
                let z1 = v128_xor(i32x4_shl(d1, 1), i32x4_shr(d1, 31));
                v128_store(dst.add(c).cast(), z0);
                v128_store(dst.add(c + 4).cast(), z1);
                c += 8;
            }
            while c < width {
                *dst.add(c) = zigzag_encode(*c_ptr.add(c) as i32 - *p_ptr.add(c) as i32);
                c += 1;
            }
            out.set_len(base + width);
        }
    }

    // -------------------------------------------------------------------------
    // MED_2D Encode WASM128 kernels (unmasked & masked)
    // -------------------------------------------------------------------------

    #[inline(always)]
    fn expand_u8_mask_to_i16x8_wasm(bits: u8, bit_masks: v128) -> v128 {
        i16x8_eq(v128_and(u16x8_splat(bits as u16), bit_masks), bit_masks)
    }

    #[inline(always)]
    fn blend_wasm(if_false: v128, if_true: v128, mask: v128) -> v128 {
        v128_bitselect(if_true, if_false, mask)
    }

    #[inline(never)]
    pub(super) fn emit_med2d_unmasked_row(cur: &[u16], prev: &[u16], out: &mut Vec<u32>) {
        let width = cur.len();
        debug_assert_eq!(width, prev.len());
        if width == 0 {
            return;
        }
        let base = out.len();
        out.reserve(width);
        // SAFETY: `simd128` is enabled via `target_feature`; `reserve(width)` guarantees capacity.
        unsafe {
            let dst = out.as_mut_ptr().add(base);
            let c_ptr = cur.as_ptr();
            let p_ptr = prev.as_ptr();
            *dst = zigzag_encode(*c_ptr as i32 - *p_ptr as i32);
            let sign16 = i16x8_splat(i16::MIN);
            let mut c = 1usize;

            while c + 8 <= width {
                let x16 = v128_load(c_ptr.add(c).cast());
                let a_s = v128_xor(v128_load(c_ptr.add(c - 1).cast()), sign16);
                let b_s = v128_xor(v128_load(p_ptr.add(c).cast()), sign16);
                let c_s = v128_xor(v128_load(p_ptr.add(c - 1).cast()), sign16);

                let lo = i16x8_min(a_s, b_s);
                let hi = i16x8_max(a_s, b_s);
                let clamped = i16x8_min(i16x8_max(c_s, lo), hi);
                let pred = v128_xor(i16x8_sub(i16x8_add(a_s, b_s), clamped), sign16);

                let d0 = i32x4_sub(i32x4_extend_low_u16x8(x16), i32x4_extend_low_u16x8(pred));
                let d1 = i32x4_sub(i32x4_extend_high_u16x8(x16), i32x4_extend_high_u16x8(pred));
                let z0 = v128_xor(i32x4_shl(d0, 1), i32x4_shr(d0, 31));
                let z1 = v128_xor(i32x4_shl(d1, 1), i32x4_shr(d1, 31));
                v128_store(dst.add(c).cast(), z0);
                v128_store(dst.add(c + 4).cast(), z1);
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
    }

    #[inline(never)]
    pub(super) fn emit_med2d_masked_row(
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
        let sign16 = i16x8_splat(i16::MIN);
        let bit_masks = u16x8(1, 2, 4, 8, 16, 32, 64, 128);
        // SAFETY: `simd128` is enabled via `target_feature`; `(width & 7) == 0` and `reserve(width)` holds.
        unsafe {
            let c_ptr = cur.as_ptr();
            let p_ptr = prev.as_ptr();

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
                    let x16 = v128_load(c_ptr.add(c_base).cast());
                    let a_s = v128_xor(v128_load(c_ptr.add(c_base - 1).cast()), sign16);
                    let b_s = v128_xor(v128_load(p_ptr.add(c_base).cast()), sign16);
                    let c_s = v128_xor(v128_load(p_ptr.add(c_base - 1).cast()), sign16);
                    let lo = i16x8_min(a_s, b_s);
                    let hi = i16x8_max(a_s, b_s);
                    let clamped = i16x8_min(i16x8_max(c_s, lo), hi);
                    let pred = v128_xor(i16x8_sub(i16x8_add(a_s, b_s), clamped), sign16);
                    let d0 = i32x4_sub(i32x4_extend_low_u16x8(x16), i32x4_extend_low_u16x8(pred));
                    let d1 = i32x4_sub(i32x4_extend_high_u16x8(x16), i32x4_extend_high_u16x8(pred));
                    let z0 = v128_xor(i32x4_shl(d0, 1), i32x4_shr(d0, 31));
                    let z1 = v128_xor(i32x4_shl(d1, 1), i32x4_shr(d1, 31));
                    let base = out.len();
                    let dst = out.as_mut_ptr().add(base);
                    v128_store(dst.cast(), z0);
                    v128_store(dst.add(4).cast(), z1);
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
                    let x16 = v128_load(c_ptr.add(c_base).cast());
                    let a_s = v128_xor(v128_load(c_ptr.add(c_base - 1).cast()), sign16);
                    let b_s = v128_xor(v128_load(p_ptr.add(c_base).cast()), sign16);
                    let c_s = v128_xor(v128_load(p_ptr.add(c_base - 1).cast()), sign16);

                    let lo = i16x8_min(a_s, b_s);
                    let hi = i16x8_max(a_s, b_s);
                    let med = i16x8_sub(i16x8_add(a_s, b_s), i16x8_min(i16x8_max(c_s, lo), hi));
                    let avg = i16x8_add(v128_and(a_s, b_s), i16x8_shr(v128_xor(a_s, b_s), 1));

                    let m_a = expand_u8_mask_to_i16x8_wasm(a_ok_8, bit_masks);
                    let m_b = expand_u8_mask_to_i16x8_wasm(b_ok_8, bit_masks);
                    let m_c = expand_u8_mask_to_i16x8_wasm(c_ok_8, bit_masks);
                    let m_ab = v128_and(m_a, m_b);
                    let m_abc = v128_and(m_ab, m_c);

                    let one_or_c = blend_wasm(blend_wasm(c_s, b_s, m_b), a_s, m_a);
                    let fb = blend_wasm(one_or_c, avg, m_ab);
                    let pred = v128_xor(blend_wasm(fb, med, m_abc), sign16);

                    let d0 = i32x4_sub(i32x4_extend_low_u16x8(x16), i32x4_extend_low_u16x8(pred));
                    let d1 = i32x4_sub(i32x4_extend_high_u16x8(x16), i32x4_extend_high_u16x8(pred));
                    let z0 = v128_xor(i32x4_shl(d0, 1), i32x4_shr(d0, 31));
                    let z1 = v128_xor(i32x4_shl(d1, 1), i32x4_shr(d1, 31));

                    let mut base = out.len();
                    let dst = out.as_mut_ptr();
                    if mb == 0xFF {
                        v128_store(dst.add(base).cast(), z0);
                        v128_store(dst.add(base + 4).cast(), z1);
                        out.set_len(base + 8);
                    } else {
                        let mut tmp = [0u32; 8];
                        v128_store(tmp.as_mut_ptr().cast(), z0);
                        v128_store(tmp.as_mut_ptr().add(4).cast(), z1);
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
                            left.wrapping_add(up) >> 1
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
    }

    // -------------------------------------------------------------------------
    // Signed i32 -> i16 pack & 8x8 i16 in-register transpose (WASM128)
    // -------------------------------------------------------------------------

    #[inline(never)]
    unsafe fn pack_i32_to_i16_wasm(src: &[i32], dst: &mut [i16]) -> bool {
        let n = src.len();
        debug_assert_eq!(n, dst.len());
        let bias32 = i32x4_splat(0x8000);
        let mut or_v = i32x4_splat(0);
        let mut i = 0usize;
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();

        while i + 8 <= n {
            let d0 = v128_load(s_ptr.add(i).cast());
            let d1 = v128_load(s_ptr.add(i + 4).cast());
            or_v = v128_or(or_v, v128_or(i32x4_add(d0, bias32), i32x4_add(d1, bias32)));
            v128_store(d_ptr.add(i).cast(), i16x8_narrow_i32x4(d0, d1));
            i += 8;
        }

        let mut or_s = i32x4_extract_lane::<0>(or_v)
            | i32x4_extract_lane::<1>(or_v)
            | i32x4_extract_lane::<2>(or_v)
            | i32x4_extract_lane::<3>(or_v);
        while i < n {
            let d = *s_ptr.add(i);
            or_s |= d.wrapping_add(0x8000);
            *d_ptr.add(i) = d as i16;
            i += 1;
        }
        (or_s & !0xFFFF) == 0
    }

    #[inline(always)]
    fn transpose8x8_i16_wasm(r: &mut [v128; 8]) {
        let t0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(r[0], r[1]);
        let t1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(r[0], r[1]);
        let t2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(r[2], r[3]);
        let t3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(r[2], r[3]);
        let t4 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(r[4], r[5]);
        let t5 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(r[4], r[5]);
        let t6 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(r[6], r[7]);
        let t7 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(r[6], r[7]);

        let u0 = i32x4_shuffle::<0, 4, 1, 5>(t0, t2);
        let u1 = i32x4_shuffle::<2, 6, 3, 7>(t0, t2);
        let u2 = i32x4_shuffle::<0, 4, 1, 5>(t1, t3);
        let u3 = i32x4_shuffle::<2, 6, 3, 7>(t1, t3);
        let u4 = i32x4_shuffle::<0, 4, 1, 5>(t4, t6);
        let u5 = i32x4_shuffle::<2, 6, 3, 7>(t4, t6);
        let u6 = i32x4_shuffle::<0, 4, 1, 5>(t5, t7);
        let u7 = i32x4_shuffle::<2, 6, 3, 7>(t5, t7);

        r[0] = i64x2_shuffle::<0, 2>(u0, u4);
        r[1] = i64x2_shuffle::<1, 3>(u0, u4);
        r[2] = i64x2_shuffle::<0, 2>(u1, u5);
        r[3] = i64x2_shuffle::<1, 3>(u1, u5);
        r[4] = i64x2_shuffle::<0, 2>(u2, u6);
        r[5] = i64x2_shuffle::<1, 3>(u2, u6);
        r[6] = i64x2_shuffle::<0, 2>(u3, u7);
        r[7] = i64x2_shuffle::<1, 3>(u3, u7);
    }

    // -------------------------------------------------------------------------
    // Unmasked 8-row WASM128 Diagonal Wavefront MED_2D Decode
    // -------------------------------------------------------------------------

    pub(super) fn reconstruct_med2d_unmasked_rows(
        cursor: &mut ResidualCursor<'_>,
        frame: &mut [u16],
        width: usize,
        height: usize,
        oor: &mut i32,
    ) -> Result<(), DepthError> {
        let mut r = 1usize;

        if width >= 16 && r + 8 <= height {
            let mut strip_res = vec![0i16; 8 * width];
            while r + 8 <= height {
                let total = 8 * width;
                let mut wide_opt: Option<Vec<i32>> = None;
                let mut filled = 0usize;
                while filled < total {
                    let chunk = cursor.take_chunk(total - filled)?;
                    if let Some(ref mut wbuf) = wide_opt {
                        wbuf.extend_from_slice(chunk);
                    } else if !unsafe {
                        pack_i32_to_i16_wasm(chunk, &mut strip_res[filled..filled + chunk.len()])
                    } {
                        let mut wbuf = Vec::with_capacity(total);
                        for &v in &strip_res[..filled] {
                            wbuf.push(v as i32);
                        }
                        wbuf.extend_from_slice(chunk);
                        wide_opt = Some(wbuf);
                    }
                    filled += chunk.len();
                }
                if let Some(wbuf) = wide_opt {
                    reconstruct_unmasked_strip_from_i32(frame, r, 8, width, &wbuf, oor);
                } else {
                    unsafe {
                        reconstruct_med2d_unmasked_strip_wasm_8(frame, r, width, &strip_res, oor);
                    }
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

    #[inline(never)]
    unsafe fn reconstruct_med2d_unmasked_strip_wasm_8(
        frame: &mut [u16],
        r0: usize,
        width: usize,
        strip_res: &[i16],
        oor: &mut i32,
    ) {
        debug_assert!(r0 >= 1 && width >= 16);
        let mut o = *oor;

        // 1. Prologue: row r0 + k, cols 0..(8 - k)
        for k in 0..8usize {
            let r = r0 + k;
            let row_res = &strip_res[k * width..(k + 1) * width];
            let (top_half, cur_half) = frame.split_at_mut(r * width);
            let prev = &top_half[(r - 1) * width..];
            let cur = &mut cur_half[..width];
            let mut up_left = *prev.get_unchecked(0) as i32;
            let mut left = up_left.wrapping_add(*row_res.get_unchecked(0) as i32);
            o |= left;
            *cur.get_unchecked_mut(0) = left as u16;
            let end_c = 8 - k;
            for col in 1..end_c {
                let up = *prev.get_unchecked(col) as i32;
                let val = med2d(left, up, up_left).wrapping_add(*row_res.get_unchecked(col) as i32);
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
        let mut a = v128_load(a_init.as_ptr().cast());
        let mut c = v128_load(c_init.as_ptr().cast());
        let sign16 = i16x8_splat(i16::MIN);
        let mut oor_v = i16x8_splat(0);

        let frame_ptr = frame.as_mut_ptr();
        let top_ptr = frame_ptr.add((r0 - 1) * width) as *const u16;
        let f_ptr = frame_ptr.add(r0 * width);
        let res_ptr = strip_res.as_ptr();

        let mut d0 = 8usize;
        while d0 + 8 <= width {
            let mut m = [i16x8_splat(0); 8];
            for (k, slot) in m.iter_mut().enumerate() {
                *slot = v128_load(res_ptr.add(k * width + (d0 - k)).cast());
            }
            transpose8x8_i16_wasm(&mut m);

            let mut top_cur = v128_xor(v128_load(top_ptr.add(d0).cast()), sign16);
            let mut out_v = [i16x8_splat(0); 8];
            for t in 0..8usize {
                let b = i16x8_shuffle::<0, 8, 9, 10, 11, 12, 13, 14>(top_cur, a);
                top_cur = i16x8_shuffle::<1, 2, 3, 4, 5, 6, 7, 7>(top_cur, top_cur);

                let res = m[t];
                let lo = i16x8_min(a, b);
                let hi = i16x8_max(a, b);
                let ab = i16x8_add(a, b);
                let mc = i16x8_max(c, lo);
                let abr = i16x8_add(ab, res);
                let clamped = i16x8_min(mc, hi);
                let val = i16x8_sub(abr, clamped);

                let pred = i16x8_sub(ab, clamped);
                let sat = i16x8_add_sat(pred, res);
                oor_v = v128_or(oor_v, v128_xor(val, sat));

                out_v[t] = val;
                c = b;
                a = val;
            }

            transpose8x8_i16_wasm(&mut out_v);
            for (k, &ov) in out_v.iter().enumerate() {
                v128_store(f_ptr.add(k * width + (d0 - k)).cast(), v128_xor(ov, sign16));
            }
            d0 += 8;
        }

        if v128_any_true(oor_v) {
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
                    let val = med2d(left, up, up_left).wrapping_add(*row_res.get_unchecked(col) as i32);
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
    // Masked 8-row WASM128 Diagonal Wavefront MED_2D Decode
    // -------------------------------------------------------------------------

    unsafe fn expand_masked_row_residuals_wasm(
        cursor: &mut ResidualCursor<'_>,
        row_m: &[u8],
        dst_i16: &mut [i16],
    ) -> Result<Option<Vec<i32>>, DepthError> {
        let width = dst_i16.len();
        let n_bytes = row_m.len();
        let mut wide_opt: Option<Vec<i32>> = None;
        let zero16 = i16x8_splat(0);
        let bias32 = i32x4_splat(0x8000);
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
                    let mut z = c0;
                    while z < c1 {
                        v128_store(d_ptr.add(z).cast(), zero16);
                        z += 8;
                    }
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
                        w[off..off + clen].copy_from_slice(chunk);
                    } else if !pack_i32_to_i16_wasm(chunk, &mut dst_i16[off..off + clen]) {
                        let mut w = vec![0i32; width];
                        for (dst_s, &src_s) in w[..off].iter_mut().zip(&dst_i16[..off]) {
                            *dst_s = src_s as i32;
                        }
                        w[off..off + clen].copy_from_slice(chunk);
                        wide_opt = Some(w);
                    }
                    off += clen;
                }
                continue;
            }

            // Mixed mask byte: 1-instruction `i8x16_swizzle` scatter when >= 8 buffered residuals remain
            let c_base = cb << 3;
            let cnt = mb.count_ones() as usize;
            if wide_opt.is_none() && cursor.pos + 8 <= cursor.len {
                let d0 = v128_load(cursor.buf.as_ptr().add(cursor.pos).cast());
                let d1 = v128_load(cursor.buf.as_ptr().add(cursor.pos + 4).cast());
                let or_v = v128_or(i32x4_add(d0, bias32), i32x4_add(d1, bias32));
                let or_s = i32x4_extract_lane::<0>(or_v)
                    | i32x4_extract_lane::<1>(or_v)
                    | i32x4_extract_lane::<2>(or_v)
                    | i32x4_extract_lane::<3>(or_v);
                if (or_s & !0xFFFF) == 0 {
                    let p16 = i16x8_narrow_i32x4(d0, d1);
                    let shuf = v128_load(EXPAND_SHUF_I16.get_unchecked(mb as usize).as_ptr().cast());
                    v128_store(d_ptr.add(c_base).cast(), i8x16_swizzle(p16, shuf));
                    cursor.pos += cnt;
                    cb += 1;
                    continue;
                }
            }

            if let Some(ref mut w) = wide_opt {
                w[c_base..c_base + 8].fill(0);
                let mut bits = mb;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    w[c_base + bit] = cursor.next_res()?;
                    bits &= bits - 1;
                }
            } else {
                v128_store(d_ptr.add(c_base).cast(), zero16);
                let mut bits = mb;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    let d = cursor.next_res()?;
                    if !fits_i16(d) {
                        let mut w = vec![0i32; width];
                        for (dst_s, &src_s) in
                            w[..(c_base + 8)].iter_mut().zip(&dst_i16[..(c_base + 8)])
                        {
                            *dst_s = src_s as i32;
                        }
                        w[c_base + bit] = d;
                        bits &= bits - 1;
                        while bits != 0 {
                            let b2 = bits.trailing_zeros() as usize;
                            w[c_base + b2] = cursor.next_res()?;
                            bits &= bits - 1;
                        }
                        wide_opt = Some(w);
                        break;
                    }
                    *d_ptr.add(c_base + bit) = d as i16;
                    bits &= bits - 1;
                }
            }
            cb += 1;
        }

        Ok(wide_opt)
    }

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
        let row_bytes = width >> 3;
        let mut r = 1usize;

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
                    let row_wide = unsafe {
                        expand_masked_row_residuals_wasm(
                            cursor,
                            row_m,
                            &mut strip_res[k * width..(k + 1) * width],
                        )?
                    };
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
                    reconstruct_masked_strip_from_i32(
                        frame,
                        mask,
                        r,
                        8,
                        width,
                        &ws,
                        prev_row_first,
                        oor,
                    );
                } else {
                    unsafe {
                        reconstruct_med2d_masked_strip_wasm_8(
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

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn reconstruct_med2d_masked_strip_wasm_8(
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

        // 1. Prologue: row r0 + k, cols 0..(8 - k)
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
                    let val = pred.wrapping_add(*row_res.get_unchecked(col) as i32);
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

        let mut a = v128_load(a_init.as_ptr().cast());
        let mut c = v128_load(c_init.as_ptr().cast());
        let mut last_valid_v = v128_load(lv_init.as_ptr().cast());
        let sign16 = i16x8_splat(i16::MIN);
        let zero_val_v = i16x8_splat(zero_value as i16);
        let bit_masks = u16x8(1, 2, 4, 8, 16, 32, 64, 128);
        let mut oor_v = i16x8_splat(0);

        let frame_ptr = frame.as_mut_ptr();
        let top_ptr = frame_ptr.add((r0 - 1) * width) as *const u16;
        let f_ptr = frame_ptr.add(r0 * width);
        let res_ptr = strip_res.as_ptr();
        let m_ptr = mask.as_ptr();

        let mut d0 = 8usize;
        while d0 + 8 <= width {
            let q = d0 >> 3;
            let top_m = *m_ptr.add((r0 - 1) * row_bytes + q);

            let mut mb_u64 = *m_ptr.add(r0 * row_bytes + q) as u64;
            for k in 1..8usize {
                let p = m_ptr.add((r0 + k) * row_bytes + q - 1);
                let w = u16::from_le_bytes([*p, *p.add(1)]);
                mb_u64 |= ((w >> (8 - k)) as u8 as u64) << (k * 8);
            }

            if mb_u64 == 0 && top_m == 0 && a_ok_bits == 0 && c_ok_bits == 0 {
                d0 += 8;
                continue;
            }

            let mut m = [i16x8_splat(0); 8];
            for (k, slot) in m.iter_mut().enumerate() {
                *slot = v128_load(res_ptr.add(k * width + (d0 - k)).cast());
            }
            transpose8x8_i16_wasm(&mut m);

            let mut top_cur = v128_xor(v128_load(top_ptr.add(d0).cast()), sign16);
            let mut out_v = [i16x8_splat(0); 8];

            if mb_u64 == u64::MAX && top_m == 0xFF && a_ok_bits == 0xFF && c_ok_bits == 0xFF {
                for t in 0..8usize {
                    let b = i16x8_shuffle::<0, 8, 9, 10, 11, 12, 13, 14>(top_cur, a);
                    top_cur = i16x8_shuffle::<1, 2, 3, 4, 5, 6, 7, 7>(top_cur, top_cur);

                    let res = m[t];
                    let lo = i16x8_min(a, b);
                    let hi = i16x8_max(a, b);
                    let ab = i16x8_add(a, b);
                    let mc = i16x8_max(c, lo);
                    let abr = i16x8_add(ab, res);
                    let clamped = i16x8_min(mc, hi);
                    let val = i16x8_sub(abr, clamped);

                    let pred = i16x8_sub(ab, clamped);
                    let sat = i16x8_add_sat(pred, res);
                    oor_v = v128_or(oor_v, v128_xor(val, sat));

                    out_v[t] = v128_xor(val, sign16);
                    c = b;
                    a = val;
                }
                last_valid_v = a;
            } else {
                let mut step_bits = [0u8; 8];
                let mut mv = u64x2_replace_lane::<0>(u64x2_splat(0), mb_u64);
                for t in (0..8usize).rev() {
                    step_bits[t] = i8x16_bitmask(mv) as u8;
                    mv = i8x16_add(mv, mv);
                }

                let mut m_a = expand_u8_mask_to_i16x8_wasm(a_ok_bits, bit_masks);
                let mut m_c = expand_u8_mask_to_i16x8_wasm(c_ok_bits, bit_masks);

                for t in 0..8usize {
                    let b = i16x8_shuffle::<0, 8, 9, 10, 11, 12, 13, 14>(top_cur, a);
                    top_cur = i16x8_shuffle::<1, 2, 3, 4, 5, 6, 7, 7>(top_cur, top_cur);

                    let top_ok = (top_m >> t) & 1;
                    let b_ok_bits = (a_ok_bits << 1) | top_ok;
                    let cur_ok_bits = step_bits[t];

                    let m_b = expand_u8_mask_to_i16x8_wasm(b_ok_bits, bit_masks);
                    let m_cur = expand_u8_mask_to_i16x8_wasm(cur_ok_bits, bit_masks);
                    let m_ab = v128_and(m_a, m_b);
                    let m_abc = v128_and(m_ab, m_c);

                    let res = m[t];
                    let lo = i16x8_min(a, b);
                    let hi = i16x8_max(a, b);
                    let ab = i16x8_add(a, b);
                    let mc = i16x8_max(c, lo);
                    let abr = i16x8_add(ab, res);
                    let clamped = i16x8_min(mc, hi);
                    let med_val = i16x8_sub(abr, clamped);

                    let avg_val = i16x8_add(
                        i16x8_add(v128_and(a, b), res),
                        i16x8_shr(v128_xor(a, b), 1),
                    );
                    let no_ab = blend_wasm(last_valid_v, c, m_c);
                    let one_or_none = blend_wasm(blend_wasm(no_ab, b, m_b), a, m_a);
                    let oon_val = i16x8_add(one_or_none, res);
                    let fb_val = blend_wasm(oon_val, avg_val, m_ab);

                    let val = blend_wasm(fb_val, med_val, m_abc);

                    let pred = i16x8_sub(val, res);
                    let sat = i16x8_add_sat(pred, res);
                    oor_v = v128_or(oor_v, v128_xor(val, sat));

                    last_valid_v = blend_wasm(last_valid_v, val, m_cur);
                    out_v[t] = blend_wasm(zero_val_v, v128_xor(val, sign16), m_cur);

                    c = b;
                    a = val;
                    c_ok_bits = b_ok_bits;
                    a_ok_bits = cur_ok_bits;
                    m_c = m_b;
                    m_a = m_cur;
                }
            }

            transpose8x8_i16_wasm(&mut out_v);
            for (k, &ov) in out_v.iter().enumerate() {
                v128_store(f_ptr.add(k * width + (d0 - k)).cast(), ov);
            }
            d0 += 8;
        }

        if v128_any_true(oor_v) {
            o |= -1;
        }

        let mut lv_end = [0i16; 8];
        v128_store(lv_end.as_mut_ptr().cast(), last_valid_v);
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
                        let val = pred.wrapping_add(*row_res.get_unchecked(col) as i32);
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

#[cfg(any(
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
#[inline(always)]
fn horiz_prefix_sum_u16_scalar(res: &[i32], dst: &mut [u16], left: &mut i32, oor: &mut i32) {
    let mut l = *left;
    let mut o = *oor;
    for (&d, slot) in res.iter().zip(dst.iter_mut()) {
        l = l.wrapping_add(d);
        o |= l;
        *slot = l as u16;
    }
    *left = l;
    *oor = o;
}

#[cfg(any(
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
#[inline(always)]
fn temporal_add_u16_scalar(prev: &[u16], res: &[i32], dst: &mut [u16], oor: &mut i32) {
    let mut o = *oor;
    for ((&p, &d), slot) in prev.iter().zip(res.iter()).zip(dst.iter_mut()) {
        let v = (p as i32).wrapping_add(d);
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
        let res = cursor.take_chunk(n - off)?;
        let len = res.len();
        #[cfg(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        ))]
        simd_arch::horiz_prefix_sum_u16(res, &mut dst[off..off + len], left, oor);
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        )))]
        horiz_prefix_sum_u16_scalar(res, &mut dst[off..off + len], left, oor);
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
        let res = cursor.take_chunk(n - off)?;
        let len = res.len();
        #[cfg(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        ))]
        simd_arch::temporal_add_u16(&prev[off..off + len], res, &mut dst[off..off + len], oor);
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        )))]
        temporal_add_u16_scalar(&prev[off..off + len], res, &mut dst[off..off + len], oor);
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
    let mut left = up_left.wrapping_add(cursor.next_res()?);
    o |= left;
    cur[0] = left as u16;

    let mut c = 1usize;
    while c < width {
        let res = cursor.take_chunk(width - c)?;
        let ps = &prev[c..c + res.len()];
        let cs = &mut cur[c..c + res.len()];
        for k in 0..res.len() {
            let up = ps[k] as i32;
            let val = med2d(left, up, up_left).wrapping_add(res[k]);
            o |= val;
            cs[k] = val as u16;
            left = val;
            up_left = up;
        }
        c += res.len();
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
            let ds = cursor.next_8()?;
            let (top_half, cur_half) = frame.split_at_mut(row_off);
            let prev_row = &top_half[row_off - width..];
            let mut left = cur_half[c_base - 1] as i32;
            let mut up_left = prev_row[c_base - 1] as i32;
            let ps = &prev_row[c_base..c_base + 8];
            let cs = &mut cur_half[c_base..c_base + 8];
            for k in 0..8 {
                let up = ps[k] as i32;
                let val = med2d(left, up, up_left).wrapping_add(ds[k]);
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
                        left.wrapping_add(up) >> 1
                    } else if a_ok {
                        left
                    } else if b_ok {
                        up
                    } else if c_ok {
                        up_left
                    } else {
                        last_valid
                    };
                    let val = pred.wrapping_add(cursor.next_res()?);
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

#[cfg(any(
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

#[cfg(any(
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
#[inline(always)]
fn emit_temporal_row_scalar(cur: &[u16], prev: &[u16], out: &mut Vec<u32>) {
    out.reserve(cur.len());
    for (&x, &p) in cur.iter().zip(prev.iter()) {
        out.push(zigzag_encode(x as i32 - p as i32));
    }
}

#[cfg(any(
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
                #[cfg(all(
                    feature = "simd",
                    any(
                        all(target_arch = "x86_64", target_feature = "sse2"),
                        all(target_arch = "aarch64", target_feature = "neon"),
                        all(target_arch = "wasm32", target_feature = "simd128")
                    )
                ))]
                simd_arch::emit_horiz_row(row, prev_row_first, zz_out);
                #[cfg(not(all(
                    feature = "simd",
                    any(
                        all(target_arch = "x86_64", target_feature = "sse2"),
                        all(target_arch = "aarch64", target_feature = "neon"),
                        all(target_arch = "wasm32", target_feature = "simd128")
                    )
                )))]
                emit_horiz_row_scalar(row, prev_row_first, zz_out);
                prev_row_first = row[0] as i32;
            }
        }
        (None, true) => {
            zz_out.reserve(width * height);
            let row0 = &frame[0..width];
            #[cfg(all(
                feature = "simd",
                any(
                    all(target_arch = "x86_64", target_feature = "sse2"),
                    all(target_arch = "aarch64", target_feature = "neon"),
                    all(target_arch = "wasm32", target_feature = "simd128")
                )
            ))]
            simd_arch::emit_horiz_row(row0, 0, zz_out);
            #[cfg(not(all(
                feature = "simd",
                any(
                    all(target_arch = "x86_64", target_feature = "sse2"),
                    all(target_arch = "aarch64", target_feature = "neon"),
                    all(target_arch = "wasm32", target_feature = "simd128")
                )
            )))]
            emit_horiz_row_scalar(row0, 0, zz_out);

            for r in 1..height {
                let prev = &frame[(r - 1) * width..r * width];
                let cur = &frame[r * width..(r + 1) * width];
                #[cfg(all(
                    feature = "simd",
                    any(
                        all(target_arch = "x86_64", target_feature = "sse2"),
                        all(target_arch = "aarch64", target_feature = "neon"),
                        all(target_arch = "wasm32", target_feature = "simd128")
                    )
                ))]
                simd_arch::emit_med2d_unmasked_row(cur, prev, zz_out);
                #[cfg(not(all(
                    feature = "simd",
                    any(
                        all(target_arch = "x86_64", target_feature = "sse2"),
                        all(target_arch = "aarch64", target_feature = "neon"),
                        all(target_arch = "wasm32", target_feature = "simd128")
                    )
                )))]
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
                        #[cfg(all(
                            feature = "simd",
                            any(
                                all(target_arch = "x86_64", target_feature = "sse2"),
                                all(target_arch = "aarch64", target_feature = "neon"),
                                all(target_arch = "wasm32", target_feature = "simd128")
                            )
                        ))]
                        simd_arch::emit_horiz_row(row, prev_row_first, zz_out);
                        #[cfg(not(all(
                            feature = "simd",
                            any(
                                all(target_arch = "x86_64", target_feature = "sse2"),
                                all(target_arch = "aarch64", target_feature = "neon"),
                                all(target_arch = "wasm32", target_feature = "simd128")
                            )
                        )))]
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
                        #[cfg(all(
                            feature = "simd",
                            any(
                                all(target_arch = "x86_64", target_feature = "sse2"),
                                all(target_arch = "aarch64", target_feature = "neon"),
                                all(target_arch = "wasm32", target_feature = "simd128")
                            )
                        ))]
                        simd_arch::emit_med2d_unmasked_row(cur_row, prev_row, zz_out);
                        #[cfg(not(all(
                            feature = "simd",
                            any(
                                all(target_arch = "x86_64", target_feature = "sse2"),
                                all(target_arch = "aarch64", target_feature = "neon"),
                                all(target_arch = "wasm32", target_feature = "simd128")
                            )
                        )))]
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

                    #[cfg(all(
                        feature = "simd",
                        any(
                            all(target_arch = "x86_64", target_feature = "sse2"),
                            all(target_arch = "aarch64", target_feature = "neon"),
                            all(target_arch = "wasm32", target_feature = "simd128")
                        )
                    ))]
                    simd_arch::emit_med2d_masked_row(
                        cur_row,
                        prev_row,
                        cur_m,
                        prev_m,
                        &mut prev_row_first,
                        zz_out,
                    );

                    #[cfg(not(all(
                        feature = "simd",
                        any(
                            all(target_arch = "x86_64", target_feature = "sse2"),
                            all(target_arch = "aarch64", target_feature = "neon"),
                            all(target_arch = "wasm32", target_feature = "simd128")
                        )
                    )))]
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
                                            left.wrapping_add(up) >> 1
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
                    #[cfg(all(
                        feature = "simd",
                        any(
                            all(target_arch = "x86_64", target_feature = "sse2"),
                            all(target_arch = "aarch64", target_feature = "neon"),
                            all(target_arch = "wasm32", target_feature = "simd128")
                        )
                    ))]
                    simd_arch::emit_horiz_row(cur_row, prev_row_first, zz_out);
                    #[cfg(not(all(
                        feature = "simd",
                        any(
                            all(target_arch = "x86_64", target_feature = "sse2"),
                            all(target_arch = "aarch64", target_feature = "neon"),
                            all(target_arch = "wasm32", target_feature = "simd128")
                        )
                    )))]
                    emit_horiz_row_scalar(cur_row, prev_row_first, zz_out);
                    prev_row_first = cur_row[0] as i32;
                    continue;
                }
                if prev_state == 1 {
                    // Both current and previous rows are 100% valid (primary LiDAR hot path!)
                    #[cfg(all(
                        feature = "simd",
                        any(
                            all(target_arch = "x86_64", target_feature = "sse2"),
                            all(target_arch = "aarch64", target_feature = "neon"),
                            all(target_arch = "wasm32", target_feature = "simd128")
                        )
                    ))]
                    let (sar_intra, sar_temp) =
                        simd_arch::pframe_row_sar(cur_row, prev_row, prev_row_first);
                    #[cfg(not(all(
                        feature = "simd",
                        any(
                            all(target_arch = "x86_64", target_feature = "sse2"),
                            all(target_arch = "aarch64", target_feature = "neon"),
                            all(target_arch = "wasm32", target_feature = "simd128")
                        )
                    )))]
                    let (sar_intra, sar_temp) =
                        pframe_row_sar_scalar(cur_row, prev_row, prev_row_first);

                    if sar_temp < sar_intra {
                        row_modes_out[r >> 3] |= 1u8 << (r & 7);
                        #[cfg(all(
                            feature = "simd",
                            any(
                                all(target_arch = "x86_64", target_feature = "sse2"),
                                all(target_arch = "aarch64", target_feature = "neon"),
                                all(target_arch = "wasm32", target_feature = "simd128")
                            )
                        ))]
                        simd_arch::emit_temporal_row(cur_row, prev_row, zz_out);
                        #[cfg(not(all(
                            feature = "simd",
                            any(
                                all(target_arch = "x86_64", target_feature = "sse2"),
                                all(target_arch = "aarch64", target_feature = "neon"),
                                all(target_arch = "wasm32", target_feature = "simd128")
                            )
                        )))]
                        emit_temporal_row_scalar(cur_row, prev_row, zz_out);
                    } else {
                        #[cfg(all(
                            feature = "simd",
                            any(
                                all(target_arch = "x86_64", target_feature = "sse2"),
                                all(target_arch = "aarch64", target_feature = "neon"),
                                all(target_arch = "wasm32", target_feature = "simd128")
                            )
                        ))]
                        simd_arch::emit_horiz_row(cur_row, prev_row_first, zz_out);
                        #[cfg(not(all(
                            feature = "simd",
                            any(
                                all(target_arch = "x86_64", target_feature = "sse2"),
                                all(target_arch = "aarch64", target_feature = "neon"),
                                all(target_arch = "wasm32", target_feature = "simd128")
                            )
                        )))]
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
fn reconstruct_u16(pred: i32, delta: i32) -> Result<u16, DepthError> {
    let val = pred.wrapping_add(delta);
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
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    let pad_rows = if use_med2d && width >= 32 && height >= 17 {
        let rem = (height - 1) & 15;
        if rem >= 5 { 16 - rem } else { 0 }
    } else {
        0
    };
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    let pad_rows = 0usize;
    let mut frame = vec![zero_value; pixel_count + pad_rows * width];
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

            #[cfg(all(
                feature = "simd",
                any(
                    all(target_arch = "x86_64", target_feature = "sse2"),
                    all(target_arch = "aarch64", target_feature = "neon"),
                    all(target_arch = "wasm32", target_feature = "simd128")
                )
            ))]
            simd_arch::reconstruct_med2d_unmasked_rows(cursor, &mut frame, width, height, &mut oor)?;

            #[cfg(not(all(
                feature = "simd",
                any(
                    all(target_arch = "x86_64", target_feature = "sse2"),
                    all(target_arch = "aarch64", target_feature = "neon"),
                    all(target_arch = "wasm32", target_feature = "simd128")
                )
            )))]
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
                            left = left.wrapping_add(cursor.next_res()?);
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
                            left = left.wrapping_add(cursor.next_res()?);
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
                            let val = pred.wrapping_add(cursor.next_res()?);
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
                #[cfg(all(
                    feature = "simd",
                    any(
                        all(target_arch = "x86_64", target_feature = "sse2"),
                        all(target_arch = "aarch64", target_feature = "neon"),
                        all(target_arch = "wasm32", target_feature = "simd128")
                    )
                ))]
                simd_arch::reconstruct_med2d_masked_rows(
                    cursor,
                    &mut frame,
                    m,
                    width,
                    height,
                    zero_value,
                    &mut prev_row_first,
                    &mut oor,
                )?;

                #[cfg(not(all(
                    feature = "simd",
                    any(
                        all(target_arch = "x86_64", target_feature = "sse2"),
                        all(target_arch = "aarch64", target_feature = "neon"),
                        all(target_arch = "wasm32", target_feature = "simd128")
                    )
                )))]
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
                            let val = pred.wrapping_add(cursor.next_res()?);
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
    frame.truncate(pixel_count);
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
        let prev_state = if !is_temporal {
            0u8
        } else {
            match prev_mask {
                None => 1u8,
                Some(pm) if byte_aligned => mask_row_state(&pm[r * row_bytes..(r + 1) * row_bytes]),
                Some(_) => 2u8,
            }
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
                            left = left.wrapping_add(cursor.next_res()?);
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
                            let val = pred.wrapping_add(cursor.next_res()?);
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

            let d = cursor.next_res()?;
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

            let v = reconstruct_u16(pred, d)?;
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
                    let mut chunk = [0i32; STREAM_CHUNK];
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
                    let mut chunk = [0i32; STREAM_CHUNK];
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

    #[test]
    fn transpose_8x8_bits_matches_naive() {
        let mut seed = 0xCAFE_BABE_1337_4242u64;
        for case in 0..64 {
            let x = match case {
                0 => 0u64,
                1 => u64::MAX,
                2 => 0x0102_0408_1020_4080u64,
                3 => 0x8040_2010_0804_0201u64,
                _ => ((lcg(&mut seed) as u64) << 32) | (lcg(&mut seed) as u64),
            };
            let rows = x.to_le_bytes();
            let mut expected = [0u8; 8];
            for (k, &row) in rows.iter().enumerate() {
                for (t, dst) in expected.iter_mut().enumerate() {
                    if ((row >> t) & 1) != 0 {
                        *dst |= 1u8 << k;
                    }
                }
            }
            assert_eq!(transpose_8x8_bits_u64(x), expected);
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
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

        let sc_h_i32: Vec<i32> = sc_h.iter().map(|&z| zigzag_decode(z)).collect();
        let sc_t_i32: Vec<i32> = sc_tvec.iter().map(|&z| zigzag_decode(z)).collect();

        let mut out_sc = vec![0u16; w];
        let mut out_s2 = vec![0u16; w];
        let (mut l1, mut o1) = (1234i32, 0i32);
        let (mut l2, mut o2) = (1234i32, 0i32);
        horiz_prefix_sum_u16_scalar(&sc_h_i32, &mut out_sc, &mut l1, &mut o1);
        unsafe { simd_x86::horiz_prefix_sum_u16_sse2(&sc_h_i32, &mut out_s2, &mut l2, &mut o2) };
        assert_eq!(out_s2, cur[..w]);
        assert_eq!((out_s2, l2), (out_sc, l1));
        assert_eq!(o2 & !0xFFFF, 0);

        let mut tout_sc = vec![0u16; w];
        let mut to1 = 0i32;
        temporal_add_u16_scalar(&prev[..w], &sc_t_i32, &mut tout_sc, &mut to1);
        let mut tout_s2 = vec![0u16; w];
        let mut to2 = 0i32;
        unsafe { simd_x86::temporal_add_u16_sse2(&prev[..w], &sc_t_i32, &mut tout_s2, &mut to2) };
        assert_eq!(tout_s2, tout_sc);
        assert_eq!(tout_s2, cur[..w]);
        assert_eq!(to2 & !0xFFFF, 0);

        // Test SSE2 unmasked MED_2D encode + 8-row wavefront decode directly
        let mut m2_s2 = Vec::new();
        unsafe { simd_x86::emit_med2d_unmasked_row_sse2(&cur[w..2 * w], &cur[..w], &mut m2_s2) };
        let ref_m2 = ref_intra_encode_scalar(&cur[..2 * w], None, w, 2, true);
        assert_eq!(m2_s2, ref_m2[w..]);

        // Unmasked 8-row SSE2 strip decode (construct smooth i16-fitting deltas so the kernel always executes)
        let mut smooth_cur = vec![0u16; h * w];
        for r in 0..h {
            for c in 0..w {
                smooth_cur[r * w + c] = (1000 + r * 37 + c * 5 + ((r * 7 + c * 11) % 23)) as u16;
            }
        }
        let all_zz = ref_intra_encode_scalar(&smooth_cur, None, w, h, true);
        assert!(
            all_zz[w..9 * w].iter().all(|&z| (z & !0xFFFF) == 0),
            "smooth test frame MED_2D deltas must fit in i16"
        );
        let strip_res: Vec<i16> = all_zz[w..9 * w]
            .iter()
            .map(|&z| zigzag_decode(z) as i16)
            .collect();
        let mut dec = vec![0u16; h * w];
        dec[..w].copy_from_slice(&smooth_cur[..w]);
        let mut oor = 0i32;
        unsafe {
            simd_x86::reconstruct_med2d_unmasked_strip_sse2_8(
                &mut dec, 1, w, &strip_res, &mut oor,
            );
        }
        assert_eq!(oor & !0xFFFF, 0);
        assert_eq!(&dec[w..9 * w], &smooth_cur[w..9 * w]);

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

    #[test]
    fn adaptive_prologue_padded_tail_and_wide_sar_exact() {
        let mut seed = 0x51A7_E026_9988_7766u64;
        // Left-sloping sky edge (triggers d0_start > 24) + 2% dropouts + heights with 5..=15 tail rows
        for &(w, h, zero_val) in &[(128usize, 32usize, 0u16), (96, 24, 65535), (64, 32, 0)] {
            let mut f = vec![zero_val; w * h];
            for r in 0..h {
                // First valid col moves left across rows (c0 < prev_fc) to force adaptive prologue
                let edge = if r < 2 { w } else { (60usize).saturating_sub(r * 2) };
                for c in edge..w {
                    #[allow(clippy::manual_is_multiple_of)]
                    if lcg(&mut seed) % 30 == 0 {
                        continue;
                    }
                    let v = (1000 + r * 37 + c * 5 + (lcg(&mut seed) % 11) as usize) as u16;
                    f[r * w + c] = if v == zero_val { v.wrapping_add(1) } else { v };
                }
            }
            let (m_vec, vc) = extract_zero_mask(&f, zero_val);
            let m = if vc as usize == w * h { None } else { Some(m_vec.as_slice()) };

            let ref_zz = ref_intra_encode_scalar(&f, m, w, h, true);
            let mut got_zz = Vec::new();
            predict_intra_encode(&f, m, w, h, true, &mut got_zz);
            assert_eq!(got_zz, ref_zz, "masked encode mismatch {w}x{h} z={zero_val}");

            let mut pfor_bytes = Vec::new();
            crate::pfor::encode_pfor_residuals(&got_zz, &mut pfor_bytes);
            let mut lut = [0u32; RANS_LUT_LEN];
            let mut chunk = [0i32; STREAM_CHUNK];
            let mut cursor = ResidualCursor::new(&pfor_bytes, got_zz.len(), false, &mut lut, &mut chunk).unwrap();
            let dec = reconstruct_intra_stream(&mut cursor, m, w, h, zero_val, true).unwrap();
            cursor.finish().unwrap();
            assert_eq!(dec, f, "masked decode mismatch {w}x{h} z={zero_val}");

            // Corrupt the very last residual (in the padded tail row) -> must reject OOR
            if !got_zz.is_empty() {
                let mut bad_zz = got_zz.clone();
                let last = bad_zz.len() - 1;
                bad_zz[last] = zigzag_encode(65500);
                pfor_bytes.clear();
                crate::pfor::encode_pfor_residuals(&bad_zz, &mut pfor_bytes);
                let mut cursor = ResidualCursor::new(&pfor_bytes, bad_zz.len(), false, &mut lut, &mut chunk).unwrap();
                let res = reconstruct_intra_stream(&mut cursor, m, w, h, zero_val, true);
                assert!(matches!(res, Err(DepthError::CorruptStream(_))));
            }
        }

        // Unmasked padded tail (height=32 -> rem=15, height=22 -> rem=5)
        for &(w, h) in &[(64usize, 32usize), (48, 22)] {
            let mut f = vec![0u16; w * h];
            for (i, slot) in f.iter_mut().enumerate() {
                *slot = ((i * 29 + 100) % 60000 + 1) as u16;
            }
            let mut zz = Vec::new();
            predict_intra_encode(&f, None, w, h, true, &mut zz);
            let mut pfor_bytes = Vec::new();
            crate::pfor::encode_pfor_residuals(&zz, &mut pfor_bytes);
            let mut lut = [0u32; RANS_LUT_LEN];
            let mut chunk = [0i32; STREAM_CHUNK];
            let mut cursor = ResidualCursor::new(&pfor_bytes, zz.len(), false, &mut lut, &mut chunk).unwrap();
            let dec = reconstruct_intra_stream(&mut cursor, None, w, h, 0, true).unwrap();
            cursor.finish().unwrap();
            assert_eq!(dec, f);
        }

        // mask_row_state boundaries across AVX2 (len >= 32) and unaligned tails
        for &len in &[1usize, 7, 16, 31, 32, 33, 63, 64, 80, 128] {
            let mut buf = vec![0u8; len];
            assert_eq!(mask_row_state(&buf), 0);
            buf[0] = 1;
            assert_eq!(mask_row_state(&buf), 2);
            buf[0] = 0;
            buf[len - 1] = 0x80;
            assert_eq!(mask_row_state(&buf), 2);
            buf.fill(0xFF);
            assert_eq!(mask_row_state(&buf), 1);
            buf[len / 2] = 0xFE;
            assert_eq!(mask_row_state(&buf), 2);
        }

        // Wide |diff| >= 32768 in pframe_row_sar (exercises unsigned u32 fallback)
        let cur: Vec<u16> = (0..128).map(|i| if i & 1 == 0 { 65535 } else { 1 }).collect();
        let prev: Vec<u16> = (0..128).map(|i| if i & 1 == 0 { 1 } else { 65535 }).collect();
        let mut rm = Vec::new();
        let mut zz = Vec::new();
        let (ref_rm, ref_zz) = ref_pframe_encode_scalar(&cur, None, &prev, None, 128, 1, false);
        predict_pframe_encode(&cur, None, &prev, None, 128, 1, false, &mut rm, &mut zz);
        assert_eq!((rm, zz), (ref_rm, ref_zz));
    }

    #[test]
    fn med2d_wavefront_boundary_40x17() {
        // 40x17 puts the AVX2 16-row wavefront at d0=32 (exact right edge d0+8==width and r0+16==height).
        let (w, h) = (40usize, 17usize);
        let mut unmasked = vec![0u16; w * h];
        for r in 0..h {
            for c in 0..w {
                unmasked[r * w + c] = (1000 + r * 31 + c * 7 + ((r * 5 + c * 3) % 19)) as u16;
            }
        }

        let mut lut = [0u32; RANS_LUT_LEN];
        let mut chunk = [0i32; STREAM_CHUNK];

        // 1. Unmasked 40x17
        let mut zz = Vec::new();
        predict_intra_encode(&unmasked, None, w, h, true, &mut zz);
        assert!(zz.iter().all(|&z| (z & !0xFFFF) == 0));
        let mut pfor_bytes = Vec::new();
        crate::pfor::encode_pfor_residuals(&zz, &mut pfor_bytes);
        let mut cursor =
            ResidualCursor::new(&pfor_bytes, zz.len(), false, &mut lut, &mut chunk).unwrap();
        let dec = reconstruct_intra_stream(&mut cursor, None, w, h, 0, true).unwrap();
        cursor.finish().unwrap();
        assert_eq!(dec, unmasked);

        // 2. Masked 40x17 with dropouts hitting the wavefront right-edge tile
        let mut masked = unmasked.clone();
        for r in 0..h {
            for c in 0..w {
                if (r * 7 + c * 11) % 19 == 0 {
                    masked[r * w + c] = 0;
                }
            }
        }
        let (mask_vec, vc) = extract_zero_mask(&masked, 0);
        assert!((vc as usize) < w * h);
        zz.clear();
        predict_intra_encode(&masked, Some(&mask_vec), w, h, true, &mut zz);
        assert!(zz.iter().all(|&z| (z & !0xFFFF) == 0));
        pfor_bytes.clear();
        crate::pfor::encode_pfor_residuals(&zz, &mut pfor_bytes);
        let mut cursor =
            ResidualCursor::new(&pfor_bytes, zz.len(), false, &mut lut, &mut chunk).unwrap();
        let dec = reconstruct_intra_stream(&mut cursor, Some(&mask_vec), w, h, 0, true).unwrap();
        cursor.finish().unwrap();
        assert_eq!(dec, masked);
    }

    #[test]
    fn corrupt_monotonic_33000_plus_65535_rejects_without_overflow_panic() {
        // 33,000 * 65,535 = 2,162,655,000 > i32::MAX (2,147,483,647); must return Err(CorruptStream),
        // never panic with debug arithmetic overflow in any scalar or SIMD decode path.
        let n = 33_000usize;
        let zz = vec![zigzag_encode(65_535); n];
        let mut pfor_bytes = Vec::new();
        crate::pfor::encode_pfor_residuals(&zz, &mut pfor_bytes);

        let mut lut = [0u32; RANS_LUT_LEN];
        let mut chunk = [0i32; STREAM_CHUNK];

        // 1. Direct scalar horizontal prefix sum
        let res_i32 = vec![65_535i32; n];
        let mut dst = vec![0u16; n];
        let (mut left, mut oor) = (0i32, 0i32);
        horiz_prefix_sum_u16_scalar(&res_i32, &mut dst, &mut left, &mut oor);
        assert_ne!(oor & !0xFFFF, 0);

        // 2. Unmasked horizontal-delta intra stream (33,000 x 1)
        let mut cursor =
            ResidualCursor::new(&pfor_bytes, n, false, &mut lut, &mut chunk).unwrap();
        assert!(matches!(
            reconstruct_intra_stream(&mut cursor, None, n, 1, 0, false),
            Err(DepthError::CorruptStream(_))
        ));

        // 3. Unmasked & masked MED_2D 2-row streams (33,000 x 2 -> row 1 alone exceeds i32::MAX!)
        let zz2 = vec![zigzag_encode(65_535); 2 * n];
        let mut pfor_bytes2 = Vec::new();
        crate::pfor::encode_pfor_residuals(&zz2, &mut pfor_bytes2);

        let mut cursor =
            ResidualCursor::new(&pfor_bytes2, 2 * n, false, &mut lut, &mut chunk).unwrap();
        assert!(matches!(
            reconstruct_intra_stream(&mut cursor, None, n, 2, 0, true),
            Err(DepthError::CorruptStream(_))
        ));

        // Masked MED_2D 2-row (33,000 x 2, all-valid and mixed-mask)
        let mask_2row = vec![0xFFu8; (2 * n) / 8];
        let mut cursor =
            ResidualCursor::new(&pfor_bytes2, 2 * n, false, &mut lut, &mut chunk).unwrap();
        assert!(matches!(
            reconstruct_intra_stream(&mut cursor, Some(&mask_2row), n, 2, 0, true),
            Err(DepthError::CorruptStream(_))
        ));

        // 4. Masked byte-aligned horizontal-delta and MED_2D (mixed mask bytes force bit loops)
        let w_aligned = 33_000usize; // divisible by 8
        let mask_mixed = vec![0xFFu8; w_aligned / 8];
        let mut mask_sparse = vec![0x7Fu8; (w_aligned / 8) + 600]; // 7 valid bits per byte
        let mut valid_count = 0usize;
        for b in &mut mask_sparse {
            let pop = b.count_ones() as usize;
            if valid_count + pop <= n {
                valid_count += pop;
            } else {
                let need = n - valid_count;
                *b = if need == 0 { 0 } else { (1u8 << need) - 1 };
                valid_count += need;
            }
        }
        assert_eq!(valid_count, n);
        let w_sparse = mask_sparse.len() * 8;

        for &use_med2d in &[false, true] {
            let mut cursor =
                ResidualCursor::new(&pfor_bytes, n, false, &mut lut, &mut chunk).unwrap();
            assert!(matches!(
                reconstruct_intra_stream(&mut cursor, Some(&mask_mixed), w_aligned, 1, 0, use_med2d),
                Err(DepthError::CorruptStream(_))
            ));

            let mut cursor =
                ResidualCursor::new(&pfor_bytes, n, false, &mut lut, &mut chunk).unwrap();
            assert!(matches!(
                reconstruct_intra_stream(&mut cursor, Some(&mask_sparse), w_sparse, 1, 0, use_med2d),
                Err(DepthError::CorruptStream(_))
            ));
        }

        // 5. Non-byte-aligned masked horizontal-delta and MED_2D (width = 33,001, 33,000 valid bits)
        let w_unaligned = 33_001usize;
        let mut mask_unaligned = vec![0xFFu8; w_unaligned.div_ceil(8)];
        mask_unaligned[w_unaligned / 8] = 0; // bit 33,000 is 0 => exactly 33,000 valid bits
        for &use_med2d in &[false, true] {
            let mut cursor =
                ResidualCursor::new(&pfor_bytes, n, false, &mut lut, &mut chunk).unwrap();
            assert!(matches!(
                reconstruct_intra_stream(
                    &mut cursor,
                    Some(&mask_unaligned),
                    w_unaligned,
                    1,
                    0,
                    use_med2d,
                ),
                Err(DepthError::CorruptStream(_))
            ));
        }
    }
}
