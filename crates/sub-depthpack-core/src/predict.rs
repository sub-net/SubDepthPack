//! Stages 2 & 3: Optional quantization, adaptive I/P-scan temporal prediction,
//! spatial predictors (Horizontal Delta & 2D MED), and ZigZag residual mapping.

use alloc::vec;
use alloc::vec::Vec;

use crate::mask::mask_is_valid;
use crate::types::DepthError;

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

/// JPEG-LS / LOCO-I Median Edge Detector.
#[inline(always)]
fn med2d(a: i32, b: i32, c: i32) -> i32 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    if c >= hi {
        lo
    } else if c <= lo {
        hi
    } else {
        a + b - c
    }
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
            // Row 0
            let row0 = &frame[0..width];
            sar += row0[0] as u64;
            for c in 1..width {
                sar += (row0[c] as i32 - row0[c - 1] as i32).unsigned_abs() as u64;
            }
            for r in 1..height {
                let prev = &frame[(r - 1) * width..r * width];
                let cur = &frame[r * width..(r + 1) * width];
                sar += (cur[0] as i32 - prev[0] as i32).unsigned_abs() as u64;
                for c in 1..width {
                    let pred = med2d(cur[c - 1] as i32, prev[c] as i32, prev[c - 1] as i32);
                    sar += (cur[c] as i32 - pred).unsigned_abs() as u64;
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
                for c in 1..width {
                    let pred = med2d(cur[c - 1] as i32, prev[c] as i32, prev[c - 1] as i32);
                    zz_out.push(zigzag_encode(cur[c] as i32 - pred));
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
    if !(0..=u16::MAX as i32).contains(&val) {
        return Err(DepthError::CorruptStream(
            "reconstructed pixel out of u16 range",
        ));
    }
    Ok(val as u16)
}

/// Reconstruct an intra-frame from ZigZag residuals and optional mask.
pub(crate) fn reconstruct_intra(
    zz: &[u32],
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
            if zz.len() != pixel_count {
                return Err(DepthError::CorruptStream("residual count mismatch"));
            }
            for r in 0..height {
                let row_off = r * width;
                let mut left = prev_row_first;
                let first = reconstruct_u16(left, zz[row_off])?;
                frame[row_off] = first;
                prev_row_first = first as i32;
                left = first as i32;
                for c in 1..width {
                    let v = reconstruct_u16(left, zz[row_off + c])?;
                    frame[row_off + c] = v;
                    left = v as i32;
                }
            }
        }
        (None, true) => {
            if zz.len() != pixel_count {
                return Err(DepthError::CorruptStream("residual count mismatch"));
            }
            frame[0] = reconstruct_u16(0, zz[0])?;
            for c in 1..width {
                frame[c] = reconstruct_u16(frame[c - 1] as i32, zz[c])?;
            }
            for r in 1..height {
                let row_off = r * width;
                let prev_off = row_off - width;
                frame[row_off] = reconstruct_u16(frame[prev_off] as i32, zz[row_off])?;
                for c in 1..width {
                    let pred = med2d(
                        frame[row_off + c - 1] as i32,
                        frame[prev_off + c] as i32,
                        frame[prev_off + c - 1] as i32,
                    );
                    frame[row_off + c] = reconstruct_u16(pred, zz[row_off + c])?;
                }
            }
        }
        (Some(m), false) => {
            let mut zpos = 0usize;
            for r in 0..height {
                let row_off = r * width;
                let mut left = prev_row_first;
                let mut saw_first = false;
                for c in 0..width {
                    let idx = row_off + c;
                    if mask_is_valid(m, idx) {
                        let z = *zz
                            .get(zpos)
                            .ok_or(DepthError::CorruptStream("residual underflow"))?;
                        zpos += 1;
                        let v = reconstruct_u16(left, z)?;
                        frame[idx] = v;
                        let x = v as i32;
                        if !saw_first {
                            prev_row_first = x;
                            saw_first = true;
                        }
                        left = x;
                    }
                }
            }
            if zpos != zz.len() {
                return Err(DepthError::CorruptStream("residual count mismatch"));
            }
        }
        (Some(m), true) => {
            let mut zpos = 0usize;
            for r in 0..height {
                let row_off = r * width;
                let mut last_valid = prev_row_first;
                let mut saw_first = false;
                for c in 0..width {
                    let idx = row_off + c;
                    if mask_is_valid(m, idx) {
                        let z = *zz
                            .get(zpos)
                            .ok_or(DepthError::CorruptStream("residual underflow"))?;
                        zpos += 1;
                        let pred = med2d_masked(&frame, m, width, r, c, last_valid);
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
            }
            if zpos != zz.len() {
                return Err(DepthError::CorruptStream("residual count mismatch"));
            }
        }
    }

    Ok(frame)
}

/// Reconstruct a P-frame using the preceding frame and per-row intra/temporal mode mask.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct_pframe(
    zz: &[u32],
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
    let mut zpos = 0usize;

    for r in 0..height {
        let row_off = r * width;
        let is_temporal = ((row_modes[r >> 3] >> (r & 7)) & 1) != 0;
        let mut last_valid = prev_row_first;
        let mut saw_first = false;

        if mask.is_none() && is_temporal && prev_mask.is_none() {
            // Fast all-valid temporal scanline.
            for c in 0..width {
                let idx = row_off + c;
                let z = *zz
                    .get(zpos)
                    .ok_or(DepthError::CorruptStream("residual underflow"))?;
                zpos += 1;
                let v = reconstruct_u16(prev_frame[idx] as i32, z)?;
                frame[idx] = v;
            }
            prev_row_first = frame[row_off] as i32;
            continue;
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

            let z = *zz
                .get(zpos)
                .ok_or(DepthError::CorruptStream("residual underflow"))?;
            zpos += 1;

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

    if zpos != zz.len() {
        return Err(DepthError::CorruptStream("residual count mismatch"));
    }
    Ok(frame)
}
