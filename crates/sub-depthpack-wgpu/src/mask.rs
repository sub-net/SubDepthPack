//! SDP1 zero-bitmask decompression and per-scanline row metadata extraction.
//!
//! Supports all four SDP1 wire mask encodings (`MASK_ALL_ZERO`, `MASK_RAW`,
//! `MASK_BIT_RLE`, and `MASK_RANS_BYTES`) and packs decoded masks into
//! little-endian `u32` words for GPU storage upload.

use sub_depthpack_core::DepthError;

use crate::GpuRowMeta;

const MASK_ALL_ZERO: u8 = 0;
const MASK_RAW: u8 = 1;
const MASK_BIT_RLE: u8 = 2;
const MASK_RANS_BYTES: u8 = 3;

const RANS_L: u32 = 1 << 16;
const PROB_BITS: u32 = 11;
const PROB_SCALE: u32 = 1 << PROB_BITS;
const PROB_MASK: u32 = PROB_SCALE - 1;
const BYTE_ALPHABET: usize = 256;
const MODE_CONST: u8 = 0;
const MODE_RANS4: u8 = 1;

#[inline]
fn read_varint_u32(input: &[u8], pos: &mut usize) -> Result<u32, DepthError> {
    let mut val = 0u32;
    let mut shift = 0u32;
    loop {
        let b = *input
            .get(*pos)
            .ok_or(DepthError::Truncated("zero-bitmask RLE varint"))?;
        *pos += 1;
        if shift >= 28 && (b >> (32 - shift)) != 0 {
            return Err(DepthError::CorruptStream(
                "zero-bitmask RLE varint overflow",
            ));
        }
        val |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 35 {
            return Err(DepthError::CorruptStream(
                "zero-bitmask RLE varint too long",
            ));
        }
    }
}

#[inline]
fn set_one_run(mask: &mut [u8], mut bit_pos: usize, mut run: usize) {
    if run == 0 {
        return;
    }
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
    let mut valid = 0u32;
    for &b in mask {
        valid += b.count_ones();
    }
    if valid != expected_valid {
        return Err(DepthError::CorruptStream(
            "zero-bitmask valid_count mismatch",
        ));
    }
    Ok(())
}

#[inline]
fn read_freq_varint(input: &[u8], pos: &mut usize) -> Result<u16, DepthError> {
    let b0 = *input
        .get(*pos)
        .ok_or(DepthError::Truncated("rANS frequency table"))?;
    *pos += 1;
    if (b0 & 0x80) == 0 {
        Ok(b0 as u16)
    } else {
        let b1 = *input
            .get(*pos)
            .ok_or(DepthError::Truncated("rANS frequency table"))?;
        *pos += 1;
        Ok(((b0 & 0x7F) as u16) | ((b1 as u16) << 7))
    }
}

#[inline]
fn read_word(words: &[u8], idx: &mut usize) -> Result<u32, DepthError> {
    if words.len() - *idx < 2 {
        return Err(DepthError::CorruptStream("rANS word underflow"));
    }
    let v = u16::from_le_bytes([words[*idx], words[*idx + 1]]) as u32;
    *idx += 2;
    Ok(v)
}

fn decode_rans_bytes(input: &[u8], count: usize) -> Result<Vec<u8>, DepthError> {
    if count == 0 {
        if !input.is_empty() {
            return Err(DepthError::CorruptStream(
                "non-empty rANS byte stream for zero count",
            ));
        }
        return Ok(Vec::new());
    }
    let mode = *input
        .first()
        .ok_or(DepthError::Truncated("rANS byte stream mode"))?;
    let mut pos = 1usize;

    match mode {
        MODE_CONST => {
            if input.len() < 6 {
                return Err(DepthError::Truncated("rANS const byte header"));
            }
            let sym = input[pos];
            pos += 1;
            let extra_len = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if extra_len != 0 || pos != input.len() {
                return Err(DepthError::CorruptStream(
                    "invalid extra payload in rANS const byte stream",
                ));
            }
            Ok(vec![sym; count])
        }
        MODE_RANS4 => {
            let present_m1 = *input
                .get(pos)
                .ok_or(DepthError::Truncated("rANS symbol count"))?;
            pos += 1;
            let present = present_m1 as usize + 1;
            if !(2..=BYTE_ALPHABET).contains(&present) {
                return Err(DepthError::CorruptStream("invalid rANS symbol count"));
            }
            let num_splits = *input
                .get(pos)
                .ok_or(DepthError::Truncated("rANS split count"))?;
            pos += 1;

            let mut seen = [false; BYTE_ALPHABET];
            let mut freqs = [0u16; BYTE_ALPHABET];
            let mut sum = 0u32;
            for _ in 0..present {
                let sym = *input
                    .get(pos)
                    .ok_or(DepthError::Truncated("rANS symbol id"))?
                    as usize;
                pos += 1;
                if sym >= BYTE_ALPHABET || seen[sym] {
                    return Err(DepthError::CorruptStream(
                        "invalid or duplicate rANS symbol",
                    ));
                }
                seen[sym] = true;
                let f = read_freq_varint(input, &mut pos)? as u32 + 1;
                if f == 0 || f >= PROB_SCALE {
                    return Err(DepthError::CorruptStream("invalid rANS frequency"));
                }
                freqs[sym] = f as u16;
                sum += f;
            }
            if sum != PROB_SCALE {
                return Err(DepthError::CorruptStream(
                    "rANS frequency table does not sum to PROB_SCALE",
                ));
            }

            let mut lut = [0u32; PROB_SCALE as usize];
            let mut slot = 0usize;
            for (s, &f) in freqs.iter().enumerate() {
                let f_usize = f as usize;
                if f_usize == 0 {
                    continue;
                }
                let base_packed = (s as u32) | ((f as u32) << 8);
                for bias in 0..f_usize {
                    lut[slot] = base_packed | ((bias as u32) << 20);
                    slot += 1;
                }
            }

            if input.len() - pos < 24 {
                return Err(DepthError::Truncated("rANS stream header"));
            }
            let word_count = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap()) as usize;
            let extra_len =
                u32::from_le_bytes(input[pos + 4..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            if extra_len != 0 {
                return Err(DepthError::CorruptStream(
                    "nonzero extra bytes in rANS byte stream",
                ));
            }

            let mut st = [0u32; 4];
            for lane in &mut st {
                *lane = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap());
                pos += 4;
                if *lane < RANS_L {
                    return Err(DepthError::CorruptStream("initial rANS state below RANS_L"));
                }
            }

            let split_bytes = (num_splits as usize)
                .checked_mul(24)
                .ok_or(DepthError::CorruptStream("rANS split table overflow"))?;
            let split_end = pos
                .checked_add(split_bytes)
                .ok_or(DepthError::CorruptStream("rANS split table overflow"))?;
            if split_end > input.len() {
                return Err(DepthError::Truncated("rANS split table"));
            }
            pos = split_end;

            let word_bytes = word_count
                .checked_mul(2)
                .ok_or(DepthError::CorruptStream("rANS word byte length overflow"))?;
            let word_end = pos
                .checked_add(word_bytes)
                .ok_or(DepthError::CorruptStream("rANS word byte length overflow"))?;
            if word_end != input.len() {
                return Err(DepthError::CorruptStream(
                    "rANS byte stream length mismatch",
                ));
            }
            let words = &input[pos..word_end];
            let mut wpos = 0usize;
            let mut out = Vec::with_capacity(count);

            for i in 0..count {
                let lane = i & 3;
                let s = st[lane];
                let e = lut[(s & PROB_MASK) as usize];
                out.push((e & 0xFF) as u8);
                let mut next = (s >> PROB_BITS) * ((e >> 8) & PROB_MASK) + (e >> 20);
                if next < RANS_L {
                    next = (next << 16) | read_word(words, &mut wpos)?;
                }
                st[lane] = next;
            }

            if wpos != words.len() {
                return Err(DepthError::CorruptStream("unconsumed rANS words"));
            }
            if st != [RANS_L; 4] {
                return Err(DepthError::CorruptStream("final rANS state mismatch"));
            }
            Ok(out)
        }
        _ => Err(DepthError::CorruptStream("unknown rANS stream mode")),
    }
}

/// Decompress an SDP1 zero-bitmask and verify its tail padding and `valid_count`.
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
            if encoded.len() - 1 != byte_len {
                return Err(DepthError::CorruptStream(
                    "raw zero-bitmask length mismatch",
                ));
            }
            let mask = encoded[1..].to_vec();
            verify_mask_tail_and_count(&mask, pixel_count, expected_valid)?;
            Ok(mask)
        }
        MASK_BIT_RLE => {
            if encoded.len() < 2 {
                return Err(DepthError::Truncated("RLE zero-bitmask header"));
            }
            let mut cur_bit = encoded[1];
            if cur_bit > 1 {
                return Err(DepthError::CorruptStream(
                    "invalid initial bit in RLE zero-bitmask",
                ));
            }
            let mut mask = vec![0u8; byte_len];
            let mut pos = 2usize;
            let mut bit_pos = 0usize;
            let mut valid = 0u32;

            while bit_pos < pixel_count {
                let run = read_varint_u32(encoded, &mut pos)? as usize;
                if run == 0 {
                    return Err(DepthError::CorruptStream("zero-length run in bitmask RLE"));
                }
                if run > pixel_count - bit_pos {
                    return Err(DepthError::CorruptStream(
                        "bitmask RLE run exceeds frame pixels",
                    ));
                }
                if cur_bit == 1 {
                    set_one_run(&mut mask, bit_pos, run);
                    valid += run as u32;
                }
                bit_pos += run;
                cur_bit ^= 1;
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
            let mask = decode_rans_bytes(&encoded[1..], byte_len)?;
            verify_mask_tail_and_count(&mask, pixel_count, expected_valid)?;
            Ok(mask)
        }
        _ => Err(DepthError::CorruptStream("unknown zero-bitmask mode")),
    }
}

/// Pack little-endian bytes into `u32` words (zero-padded to a multiple of 4 bytes),
/// appending `extra_zero_words` trailing zero words.
pub(crate) fn pack_bytes_to_u32_words(bytes: &[u8], extra_zero_words: usize) -> Vec<u32> {
    let base_words = bytes.len().div_ceil(4);
    let mut words = Vec::with_capacity(base_words + extra_zero_words);
    let mut chunks = bytes.chunks_exact(4);
    for c in &mut chunks {
        words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 4];
        tail[..rem.len()].copy_from_slice(rem);
        words.push(u32::from_le_bytes(tail));
    }
    words.resize(base_words + extra_zero_words, 0);
    words
}

/// Build per-scanline GPU reconstruction metadata (`res_offset`, `valid_count`, `first_col`,
/// and P-frame temporal mode bit) without touching residual payloads.
pub(crate) fn build_row_meta(
    mask: Option<&[u8]>,
    row_modes: &[u8],
    width: u32,
    height: u32,
    is_p_frame: bool,
) -> Vec<GpuRowMeta> {
    let w = width as usize;
    let h = height as usize;
    let mut meta = Vec::with_capacity(h);
    let mut res_offset = 0u32;

    match mask {
        None => {
            for r in 0..h {
                let is_temp = is_p_frame && ((row_modes[r >> 3] >> (r & 7)) & 1) != 0;
                let mode_bit = if is_temp { 1u32 << 31 } else { 0u32 };
                meta.push(GpuRowMeta {
                    res_offset,
                    valid_and_mode: width | mode_bit,
                    first_col: 0,
                    seed: 0,
                });
                res_offset += width;
            }
        }
        Some(m) if (w & 7) == 0 => {
            let row_bytes = w >> 3;
            for r in 0..h {
                let row_m = &m[r * row_bytes..(r + 1) * row_bytes];
                let mut valid_cnt = 0u32;
                let mut first_col = 0u32;
                let mut found_first = false;
                for (cb, &mb) in row_m.iter().enumerate() {
                    if mb != 0 {
                        if !found_first {
                            first_col = ((cb << 3) + mb.trailing_zeros() as usize) as u32;
                            found_first = true;
                        }
                        valid_cnt += mb.count_ones();
                    }
                }
                let is_temp = is_p_frame && ((row_modes[r >> 3] >> (r & 7)) & 1) != 0;
                let mode_bit = if is_temp { 1u32 << 31 } else { 0u32 };
                meta.push(GpuRowMeta {
                    res_offset,
                    valid_and_mode: valid_cnt | mode_bit,
                    first_col,
                    seed: 0,
                });
                res_offset += valid_cnt;
            }
        }
        Some(m) => {
            for r in 0..h {
                let row_off = r * w;
                let mut valid_cnt = 0u32;
                let mut first_col = 0u32;
                let mut found_first = false;
                for c in 0..w {
                    let idx = row_off + c;
                    if ((m[idx >> 3] >> (idx & 7)) & 1) != 0 {
                        if !found_first {
                            first_col = c as u32;
                            found_first = true;
                        }
                        valid_cnt += 1;
                    }
                }
                let is_temp = is_p_frame && ((row_modes[r >> 3] >> (r & 7)) & 1) != 0;
                let mode_bit = if is_temp { 1u32 << 31 } else { 0u32 };
                meta.push(GpuRowMeta {
                    res_offset,
                    valid_and_mode: valid_cnt | mode_bit,
                    first_col,
                    seed: 0,
                });
                res_offset += valid_cnt;
            }
        }
    }

    meta
}
