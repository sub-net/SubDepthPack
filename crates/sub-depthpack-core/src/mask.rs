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

/// Extract the LSB-first validity bitmask from `pixels`, returning `(mask_bytes, valid_count)`.
pub(crate) fn extract_zero_mask(pixels: &[u16], zero_value: u16) -> (Vec<u8>, u32) {
    let n = pixels.len();
    let byte_len = n.div_ceil(8);
    let mut mask = vec![0u8; byte_len];
    let mut valid_count = 0u32;

    let full_bytes = n / 8;
    for (byte_idx, slot) in mask.iter_mut().enumerate().take(full_bytes) {
        let base = byte_idx * 8;
        let b = (u8::from(pixels[base] != zero_value))
            | (u8::from(pixels[base + 1] != zero_value) << 1)
            | (u8::from(pixels[base + 2] != zero_value) << 2)
            | (u8::from(pixels[base + 3] != zero_value) << 3)
            | (u8::from(pixels[base + 4] != zero_value) << 4)
            | (u8::from(pixels[base + 5] != zero_value) << 5)
            | (u8::from(pixels[base + 6] != zero_value) << 6)
            | (u8::from(pixels[base + 7] != zero_value) << 7);
        *slot = b;
        valid_count += b.count_ones();
    }

    let rem = n & 7;
    if rem > 0 {
        let base = full_bytes * 8;
        let mut b = 0u8;
        for bit in 0..rem {
            if pixels[base + bit] != zero_value {
                b |= 1u8 << bit;
                valid_count += 1;
            }
        }
        mask[full_bytes] = b;
    }

    (mask, valid_count)
}

#[inline]
fn push_varint_u32(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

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

/// Encode bitmask as alternating run lengths using 64-bit word scanning.
fn encode_bit_rle(mask: &[u8], pixel_count: usize, out: &mut Vec<u8>) {
    out.clear();
    out.push(MASK_BIT_RLE);
    if pixel_count == 0 {
        return;
    }

    let first_bit = mask[0] & 1;
    out.push(first_bit);

    let mut cur_bit = first_bit;
    let mut run = 0u32;
    let mut bit_idx = 0usize;

    // Fast word-at-a-time scan over aligned 64-bit chunks.
    let full_words = pixel_count / 64;
    for w_idx in 0..full_words {
        let base = w_idx * 8;
        let mut word = u64::from_le_bytes(mask[base..base + 8].try_into().unwrap());
        let mut rem_bits = 64u32;
        while rem_bits > 0 {
            let matching = if cur_bit == 0 {
                word.trailing_zeros().min(rem_bits)
            } else {
                word.trailing_ones().min(rem_bits)
            };
            if matching > 0 {
                run += matching;
                if matching == 64 {
                    word = 0;
                } else {
                    word >>= matching;
                }
                rem_bits -= matching;
            } else {
                push_varint_u32(out, run);
                cur_bit ^= 1;
                run = 0;
            }
        }
        bit_idx += 64;
    }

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

    let mut rle = Vec::with_capacity(mask.len().min(4096) + 8);
    encode_bit_rle(mask, pixel_count, &mut rle);

    let raw_len = 1 + mask.len();
    let best_is_rle = rle.len() < raw_len;
    let best_len = if best_is_rle { rle.len() } else { raw_len };

    if try_rans && best_len > 64 {
        let mut rans_buf = Vec::new();
        rans_buf.push(MASK_RANS_BYTES);
        encode_rans_bytes(mask, &mut rans_buf);
        // Only choose byte-rANS over fast RLE when it gives a meaningful size reduction (>= 15%).
        if rans_buf.len() * 20 < best_len * 17 {
            out.extend_from_slice(&rans_buf);
            return;
        }
    }

    if best_is_rle {
        out.extend_from_slice(&rle);
    } else {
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
            let mut mask = Vec::with_capacity(byte_len);
            decode_rans_bytes(&encoded[1..], byte_len, &mut mask)?;
            verify_mask_tail_and_count(&mask, pixel_count, expected_valid)?;
            Ok(mask)
        }
        _ => Err(DepthError::CorruptStream("unknown zero-bitmask mode")),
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
    let mut chunks = mask.chunks_exact(8);
    for c in &mut chunks {
        valid += u64::from_le_bytes(c.try_into().unwrap()).count_ones();
    }
    for &b in chunks.remainder() {
        valid += b.count_ones();
    }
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
}
