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
            ResidualInner::Pfor(d) => d.decode_chunk(self.buf)?,
            ResidualInner::Rans(d) => d.decode_chunk(self.buf)?,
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

    /// Borrow a contiguous slice of `n` residuals when available in the current chunk,
    /// otherwise copy into `tmp` via `next_zz`.
    #[inline(always)]
    fn next_8(&mut self) -> Result<[u32; 8], DepthError> {
        if self.pos + 8 <= self.len {
            let s = &self.buf[self.pos..self.pos + 8];
            self.pos += 8;
            Ok([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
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

/// Branchless JPEG-LS / LOCO-I Median Edge Detector: `clamp(a + b - c, min(a, b), max(a, b))`.
#[inline(always)]
fn med2d(a: i32, b: i32, c: i32) -> i32 {
    let lo = a.min(b);
    let hi = a.max(b);
    (a + b - c).clamp(lo, hi)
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
                let mut left = prev_row_first;
                prev_row_first = row[0] as i32;
                for &v in row {
                    let x = v as i32;
                    zz_out.push(zigzag_encode(x - left));
                    left = x;
                }
            }
        }
        (None, true) => {
            zz_out.reserve(width * height);
            let row0 = &frame[0..width];
            zz_out.push(zigzag_encode(row0[0] as i32));
            for c in 1..width {
                zz_out.push(zigzag_encode(row0[c] as i32 - row0[c - 1] as i32));
            }
            for r in 1..height {
                let prev = &frame[(r - 1) * width..r * width];
                let cur = &frame[r * width..(r + 1) * width];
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
        (Some(m), false) => {
            let byte_aligned = (width & 7) == 0;
            for r in 0..height {
                let row_off = r * width;
                let mut left = prev_row_first;
                let mut saw_first = false;
                if byte_aligned {
                    let row_byte_off = row_off >> 3;
                    for cb in 0..(width >> 3) {
                        let mb = m[row_byte_off + cb];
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
                            for bit in 0..8 {
                                if ((mb >> bit) & 1) != 0 {
                                    let x = frame[row_off + c_base + bit] as i32;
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
                } else {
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
            for r in 0..height {
                let row_off = r * width;
                let mut last_valid = prev_row_first;
                let mut saw_first = false;
                if byte_aligned {
                    let row_byte_off = row_off >> 3;
                    let prev_byte_off = if r > 0 { (row_off - width) >> 3 } else { 0 };
                    for cb in 0..(width >> 3) {
                        let mb = m[row_byte_off + cb];
                        if mb == 0 {
                            continue;
                        }
                        let c_base = cb * 8;
                        if mb == 0xFF
                            && r > 0
                            && cb > 0
                            && m[prev_byte_off + cb] == 0xFF
                            && (m[row_byte_off + cb - 1] & 0x80) != 0
                            && (m[prev_byte_off + cb - 1] & 0x80) != 0
                        {
                            let cur_s = &frame[row_off + c_base..row_off + c_base + 8];
                            let prev_s = &frame[row_off - width + c_base..row_off - width + c_base + 8];
                            let mut left = frame[row_off + c_base - 1] as i32;
                            let mut up_left = frame[row_off - width + c_base - 1] as i32;
                            for k in 0..8 {
                                let up = prev_s[k] as i32;
                                let x = cur_s[k] as i32;
                                zz_out.push(zigzag_encode(x - med2d(left, up, up_left)));
                                left = x;
                                up_left = up;
                            }
                            last_valid = left;
                            saw_first = true;
                        } else {
                            for bit in 0..8 {
                                if ((mb >> bit) & 1) != 0 {
                                    let c = c_base + bit;
                                    let x = frame[row_off + c] as i32;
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
                } else {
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

    let mut intra_row = Vec::with_capacity(width);
    let mut temp_row = Vec::with_capacity(width);
    let mut prev_row_first = 0i32;
    let byte_aligned = (width & 7) == 0;

    // Fast path for byte-aligned horizontal-delta masked LiDAR/depth P-frames.
    if !use_med2d && byte_aligned {
        if let (Some(m), Some(pm)) = (mask, prev_mask) {
            for r in 0..height {
                let row_off = r * width;
                let row_byte_off = row_off >> 3;
                intra_row.clear();
                temp_row.clear();
                let mut sar_intra = 0u64;
                let mut sar_temp = 0u64;
                let mut left = prev_row_first;
                let mut saw_first = false;

                for cb in 0..(width >> 3) {
                    let mb = m[row_byte_off + cb];
                    if mb == 0 {
                        continue;
                    }
                    let pmb = pm[row_byte_off + cb];
                    let c_base = cb * 8;
                    if mb == 0xFF && pmb == 0xFF {
                        let cur_s = &frame[row_off + c_base..row_off + c_base + 8];
                        let prev_s = &prev_frame[row_off + c_base..row_off + c_base + 8];
                        if !saw_first {
                            prev_row_first = cur_s[0] as i32;
                            saw_first = true;
                        }
                        for k in 0..8 {
                            let x = cur_s[k] as i32;
                            let d_i = x - left;
                            let d_t = x - prev_s[k] as i32;
                            sar_intra += d_i.unsigned_abs() as u64;
                            sar_temp += d_t.unsigned_abs() as u64;
                            intra_row.push(zigzag_encode(d_i));
                            temp_row.push(zigzag_encode(d_t));
                            left = x;
                        }
                    } else {
                        for bit in 0..8 {
                            if ((mb >> bit) & 1) != 0 {
                                let idx = row_off + c_base + bit;
                                let x = frame[idx] as i32;
                                let d_i = x - left;
                                sar_intra += d_i.unsigned_abs() as u64;
                                intra_row.push(zigzag_encode(d_i));
                                let d_t = if ((pmb >> bit) & 1) != 0 {
                                    x - prev_frame[idx] as i32
                                } else {
                                    d_i
                                };
                                sar_temp += d_t.unsigned_abs() as u64;
                                temp_row.push(zigzag_encode(d_t));
                                if !saw_first {
                                    prev_row_first = x;
                                    saw_first = true;
                                }
                                left = x;
                            }
                        }
                    }
                }

                if sar_temp < sar_intra {
                    row_modes_out[r >> 3] |= 1u8 << (r & 7);
                    zz_out.extend_from_slice(&temp_row);
                } else {
                    zz_out.extend_from_slice(&intra_row);
                }
            }
            return;
        }
    }

    for r in 0..height {
        let row_off = r * width;
        intra_row.clear();
        temp_row.clear();
        let mut sar_intra = 0u64;
        let mut sar_temp = 0u64;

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
            intra_row.push(zigzag_encode(d_intra));

            let prev_valid = match prev_mask {
                None => true,
                Some(pm) => mask_is_valid(pm, idx),
            };
            let temp_pred = if prev_valid {
                prev_frame[idx] as i32
            } else {
                spatial_pred
            };
            let d_temp = x - temp_pred;
            sar_temp += d_temp.unsigned_abs() as u64;
            temp_row.push(zigzag_encode(d_temp));

            if !saw_first {
                prev_row_first = x;
                saw_first = true;
            }
            last_valid = x;
        }

        if sar_temp < sar_intra {
            row_modes_out[r >> 3] |= 1u8 << (r & 7);
            zz_out.extend_from_slice(&temp_row);
        } else {
            zz_out.extend_from_slice(&intra_row);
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

/// Reconstruct an intra-frame directly from a streaming residual cursor (zero large temp alloc).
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

    match (mask, use_med2d) {
        (None, false) => {
            let mut oor = 0i32;
            for r in 0..height {
                let row = &mut frame[r * width..(r + 1) * width];
                let mut left = prev_row_first;
                let first = left + zigzag_decode(cursor.next_zz()?);
                oor |= first;
                row[0] = first as u16;
                prev_row_first = first;
                left = first;
                let mut c = 1usize;
                while c + 8 <= width {
                    let zs = cursor.next_8()?;
                    for (k, &z) in zs.iter().enumerate() {
                        left += zigzag_decode(z);
                        oor |= left;
                        row[c + k] = left as u16;
                    }
                    c += 8;
                }
                while c < width {
                    left += zigzag_decode(cursor.next_zz()?);
                    oor |= left;
                    row[c] = left as u16;
                    c += 1;
                }
            }
            if (oor & !0xFFFF) != 0 {
                return Err(DepthError::CorruptStream(
                    "reconstructed pixel out of u16 range",
                ));
            }
        }
        (None, true) => {
            let mut oor = 0i32;
            let first = zigzag_decode(cursor.next_zz()?);
            oor |= first;
            frame[0] = first as u16;
            let mut left0 = first;
            for slot in &mut frame[1..width] {
                left0 += zigzag_decode(cursor.next_zz()?);
                oor |= left0;
                *slot = left0 as u16;
            }
            for r in 1..height {
                let (top_half, cur_half) = frame.split_at_mut(r * width);
                let prev = &top_half[(r - 1) * width..];
                let cur = &mut cur_half[..width];

                let mut up_left = prev[0] as i32;
                let mut left = up_left + zigzag_decode(cursor.next_zz()?);
                oor |= left;
                cur[0] = left as u16;

                let mut c = 1usize;
                while c + 8 <= width {
                    let zs = cursor.next_8()?;
                    let ps = &prev[c..c + 8];
                    let cs = &mut cur[c..c + 8];
                    for k in 0..8 {
                        let up = ps[k] as i32;
                        let val = med2d(left, up, up_left) + zigzag_decode(zs[k]);
                        oor |= val;
                        cs[k] = val as u16;
                        left = val;
                        up_left = up;
                    }
                    c += 8;
                }
                while c < width {
                    let up = prev[c] as i32;
                    let val = med2d(left, up, up_left) + zigzag_decode(cursor.next_zz()?);
                    oor |= val;
                    cur[c] = val as u16;
                    left = val;
                    up_left = up;
                    c += 1;
                }
            }
            if (oor & !0xFFFF) != 0 {
                return Err(DepthError::CorruptStream(
                    "reconstructed pixel out of u16 range",
                ));
            }
        }
        (Some(m), false) => {
            let byte_aligned = (width & 7) == 0;
            let mut oor = 0i32;
            for r in 0..height {
                let row_off = r * width;
                let mut left = prev_row_first;
                let mut saw_first = false;
                if byte_aligned {
                    let row_byte_off = row_off >> 3;
                    for cb in 0..(width >> 3) {
                        let mb = m[row_byte_off + cb];
                        if mb == 0 {
                            continue;
                        }
                        let c_base = cb * 8;
                        if mb == 0xFF {
                            let zs = cursor.next_8()?;
                            let dst = &mut frame[row_off + c_base..row_off + c_base + 8];
                            for (k, &z) in zs.iter().enumerate() {
                                left += zigzag_decode(z);
                                oor |= left;
                                dst[k] = left as u16;
                            }
                            if !saw_first {
                                prev_row_first = dst[0] as i32;
                                saw_first = true;
                            }
                        } else {
                            for bit in 0..8 {
                                if ((mb >> bit) & 1) != 0 {
                                    left += zigzag_decode(cursor.next_zz()?);
                                    oor |= left;
                                    frame[row_off + c_base + bit] = left as u16;
                                    if !saw_first {
                                        prev_row_first = left;
                                        saw_first = true;
                                    }
                                }
                            }
                        }
                    }
                } else {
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
            if (oor & !0xFFFF) != 0 {
                return Err(DepthError::CorruptStream(
                    "reconstructed pixel out of u16 range",
                ));
            }
        }
        (Some(m), true) => {
            let byte_aligned = (width & 7) == 0;
            let mut oor = 0i32;
            for r in 0..height {
                let row_off = r * width;
                let mut last_valid = prev_row_first;
                let mut saw_first = false;
                if byte_aligned {
                    let row_byte_off = row_off >> 3;
                    let prev_byte_off = if r > 0 { (row_off - width) >> 3 } else { 0 };
                    for cb in 0..(width >> 3) {
                        let mb = m[row_byte_off + cb];
                        if mb == 0 {
                            continue;
                        }
                        let c_base = cb * 8;
                        if mb == 0xFF
                            && r > 0
                            && cb > 0
                            && m[prev_byte_off + cb] == 0xFF
                            && (m[row_byte_off + cb - 1] & 0x80) != 0
                            && (m[prev_byte_off + cb - 1] & 0x80) != 0
                        {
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
                                oor |= val;
                                cs[k] = val as u16;
                                left = val;
                                up_left = up;
                            }
                            last_valid = left;
                            saw_first = true;
                        } else if r > 0 {
                            let pmb = m[prev_byte_off + cb];
                            let mut a_ok = cb > 0 && (m[row_byte_off + cb - 1] & 0x80) != 0;
                            let mut c_ok = cb > 0 && (m[prev_byte_off + cb - 1] & 0x80) != 0;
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
                                    oor |= val;
                                    frame[row_off + c_base + bit] = val as u16;
                                    if !saw_first {
                                        prev_row_first = val;
                                        saw_first = true;
                                    }
                                    last_valid = val;
                                    left = val;
                                }
                                a_ok = cur_valid;
                                c_ok = b_ok;
                                up_left = up;
                            }
                        } else {
                            for bit in 0..8 {
                                if ((mb >> bit) & 1) != 0 {
                                    let c = c_base + bit;
                                    let pred = med2d_masked(&frame, m, width, r, c, last_valid);
                                    let val = pred + zigzag_decode(cursor.next_zz()?);
                                    oor |= val;
                                    frame[row_off + c] = val as u16;
                                    if !saw_first {
                                        prev_row_first = val;
                                        saw_first = true;
                                    }
                                    last_valid = val;
                                }
                            }
                        }
                    }
                } else {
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
            if (oor & !0xFFFF) != 0 {
                return Err(DepthError::CorruptStream(
                    "reconstructed pixel out of u16 range",
                ));
            }
        }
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
    let mut oor = 0i32;

    for r in 0..height {
        let row_off = r * width;
        let is_temporal = ((row_modes[r >> 3] >> (r & 7)) & 1) != 0;
        let mut last_valid = prev_row_first;
        let mut saw_first = false;

        if mask.is_none() && is_temporal && prev_mask.is_none() {
            let prev_row = &prev_frame[row_off..row_off + width];
            let cur_row = &mut frame[row_off..row_off + width];
            let mut c = 0usize;
            while c + 8 <= width {
                let zs = cursor.next_8()?;
                for k in 0..8 {
                    let val = prev_row[c + k] as i32 + zigzag_decode(zs[k]);
                    oor |= val;
                    cur_row[c + k] = val as u16;
                }
                c += 8;
            }
            while c < width {
                let val = prev_row[c] as i32 + zigzag_decode(cursor.next_zz()?);
                oor |= val;
                cur_row[c] = val as u16;
                c += 1;
            }
            prev_row_first = cur_row[0] as i32;
            continue;
        }

        // Fast byte-aligned temporal row for masked LiDAR/depth scans (both current & prev valid).
        if byte_aligned && is_temporal {
            if let (Some(m), Some(pm)) = (mask, prev_mask) {
                let row_byte_off = row_off >> 3;
                for cb in 0..(width >> 3) {
                    let mb = m[row_byte_off + cb];
                    if mb == 0 {
                        continue;
                    }
                    let c_base = cb * 8;
                    if mb == 0xFF && pm[row_byte_off + cb] == 0xFF {
                        let zs = cursor.next_8()?;
                        let ps = &prev_frame[row_off + c_base..row_off + c_base + 8];
                        let cs = &mut frame[row_off + c_base..row_off + c_base + 8];
                        for k in 0..8 {
                            let val = ps[k] as i32 + zigzag_decode(zs[k]);
                            oor |= val;
                            cs[k] = val as u16;
                        }
                        if !saw_first {
                            prev_row_first = cs[0] as i32;
                            saw_first = true;
                        }
                        last_valid = cs[7] as i32;
                        continue;
                    }
                    for bit in 0..8 {
                        if ((mb >> bit) & 1) != 0 {
                            let c = c_base + bit;
                            let idx = row_off + c;
                            let pred = if mask_is_valid(pm, idx) {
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
                        }
                    }
                }
                continue;
            }
        }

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
