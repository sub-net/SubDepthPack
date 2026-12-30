//! 4-way interleaved 16-bit-renorm Recoil rANS entropy coder (arXiv:2306.12141).
//!
//! Supports:
//! - 80-symbol ZigZag residual coding (`0..63` literal, `64..79` exponent class + raw extra bits)
//! - 256-symbol byte coding (used for complex zero-bitmasks in archival mode)
//! - Streaming L1-resident chunk decoding (zero large temporary allocations)

use alloc::vec::Vec;

use crate::types::DepthError;

const RANS_L: u32 = 1 << 16;
const PROB_BITS: u32 = 11;
const PROB_SCALE: u32 = 1 << PROB_BITS; // 2048
const PROB_MASK: u32 = PROB_SCALE - 1;
const RESIDUAL_ALPHABET: usize = 80;
const BYTE_ALPHABET: usize = 256;

const MODE_CONST: u8 = 0;
const MODE_RANS4: u8 = 1;

/// Base value for each of the 80 residual symbol classes (`0..=79`).
pub(crate) const CLASS_BASE: [u32; RESIDUAL_ALPHABET] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    // Half-octave classes 64..=73 covering 64..2048
    64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536,
    // Full-octave classes 74..=79 covering 2048..131072
    2048, 4096, 8192, 16384, 32768, 65536,
];

/// Number of raw extra bits following each residual symbol class (`0..=79`).
pub(crate) const CLASS_EXTRA_BITS: [u8; RESIDUAL_ALPHABET] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // Half-octave 64..=73
    5, 5, 6, 6, 7, 7, 8, 8, 9, 9,
    // Full-octave 74..=79
    11, 12, 13, 14, 15, 16,
];

/// Map a ZigZag residual (`0..=131070`) to `(class_sym, extra_bits_len, extra_bits_val)`.
#[inline(always)]
pub(crate) fn zigzag_to_class(v: u32) -> (u8, u8, u32) {
    if v < 64 {
        return (v as u8, 0, 0);
    }
    if v < 2048 {
        let msb = 31 - v.leading_zeros();
        let sub = (v >> (msb - 1)) & 1;
        let sym = 64 + ((msb - 6) << 1) + sub;
        let extra_len = (msb - 1) as u8;
        let base = CLASS_BASE[sym as usize];
        return (sym as u8, extra_len, v - base);
    }
    let msb = 31 - v.leading_zeros();
    let sym = 74 + (msb - 11);
    let extra_len = msb as u8;
    let base = 1u32 << msb;
    (sym as u8, extra_len, v - base)
}

/// Normalize symbol counts into frequencies summing to `PROB_SCALE` (4096).
fn normalize_freqs<const ALPHA: usize>(
    counts: &[u32; ALPHA],
    total: u64,
    freqs: &mut [u16; ALPHA],
) -> (usize, Option<u8>) {
    let mut present = 0usize;
    let mut last_sym = 0u8;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            present += 1;
            last_sym = s as u8;
        }
    }
    if present <= 1 {
        freqs.fill(0);
        if present == 1 {
            freqs[last_sym as usize] = PROB_SCALE as u16;
            return (1, Some(last_sym));
        }
        return (0, None);
    }

    let mut sum = 0u32;
    let mut rem = [0u64; ALPHA];
    for s in 0..ALPHA {
        let c = counts[s] as u64;
        if c == 0 {
            freqs[s] = 0;
            continue;
        }
        let num = c * PROB_SCALE as u64;
        let q = (num / total) as u32;
        if q == 0 {
            freqs[s] = 1;
            sum += 1;
        } else {
            freqs[s] = q as u16;
            sum += q;
            rem[s] = num % total;
        }
    }

    while sum < PROB_SCALE {
        let mut best_s = 0usize;
        let mut best_rem = 0u64;
        let mut found = false;
        for s in 0..ALPHA {
            if counts[s] > 0 && (freqs[s] as u32) < PROB_SCALE - 1 && (!found || rem[s] > best_rem)
            {
                best_s = s;
                best_rem = rem[s];
                found = true;
            }
        }
        freqs[best_s] += 1;
        rem[best_s] = 0;
        sum += 1;
    }

    while sum > PROB_SCALE {
        let mut best_s = 0usize;
        let mut best_f = 0u16;
        for (s, &f) in freqs.iter().enumerate() {
            if f > 1 && f > best_f {
                best_f = f;
                best_s = s;
            }
        }
        freqs[best_s] -= 1;
        sum -= 1;
    }

    (present, None)
}

#[inline]
fn write_freq_varint(out: &mut Vec<u8>, freq_minus_1: u16) {
    if freq_minus_1 < 128 {
        out.push(freq_minus_1 as u8);
    } else {
        out.push(((freq_minus_1 & 0x7F) as u8) | 0x80);
        out.push((freq_minus_1 >> 7) as u8);
    }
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

#[inline(always)]
fn rans_encode_step(state: &mut u32, freq: u32, cum: u32, rcp: u64, words_rev: &mut Vec<u16>) {
    let x_max = freq << (32 - PROB_BITS);
    let mut x = *state;
    if x >= x_max {
        words_rev.push((x & 0xFFFF) as u16);
        x >>= 16;
    }
    let q = ((x as u128 * rcp as u128) >> 44) as u32;
    let r = x - q * freq;
    *state = (q << PROB_BITS) + r + cum;
}

/// Core 4-way rANS encoder for an arbitrary symbol slice with alphabet `<= ALPHA`.
fn encode_syms_rans4<const ALPHA: usize>(syms: &[u8], extra_bytes: &[u8], out: &mut Vec<u8>) {
    let mut counts = [0u32; ALPHA];
    for &s in syms {
        counts[s as usize] += 1;
    }
    let mut freqs = [0u16; ALPHA];
    let (present, const_sym) = normalize_freqs(&counts, syms.len() as u64, &mut freqs);

    if let Some(s0) = const_sym {
        out.push(MODE_CONST);
        out.push(s0);
        out.extend_from_slice(&(extra_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(extra_bytes);
        return;
    }

    let mut cum = [0u16; ALPHA];
    let mut rcp = [0u64; ALPHA];
    let mut acc = 0u16;
    for s in 0..ALPHA {
        cum[s] = acc;
        let f = freqs[s];
        acc += f;
        if f > 0 {
            rcp[s] = (1u64 << 44).div_ceil(f as u64);
        }
    }

    let mut st = [RANS_L; 4];
    let mut words_rev: Vec<u16> = Vec::with_capacity(syms.len() / 2 + 16);

    let mut i = syms.len();
    while i > 0 {
        i -= 1;
        let s = syms[i] as usize;
        let lane = i & 3;
        rans_encode_step(
            &mut st[lane],
            freqs[s] as u32,
            cum[s] as u32,
            rcp[s],
            &mut words_rev,
        );
    }

    out.push(MODE_RANS4);
    out.push((present - 1) as u8);
    out.push(0u8);

    for (s, &f) in freqs.iter().enumerate() {
        if f > 0 {
            out.push(s as u8);
            write_freq_varint(out, f - 1);
        }
    }

    out.extend_from_slice(&(words_rev.len() as u32).to_le_bytes());
    out.extend_from_slice(&(extra_bytes.len() as u32).to_le_bytes());
    for lane_state in st {
        out.extend_from_slice(&lane_state.to_le_bytes());
    }
    out.reserve(words_rev.len() * 2 + extra_bytes.len());
    for &w in words_rev.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(extra_bytes);
}

/// Parse the frequency table and build the 4096-entry L1-resident decode LUT.
fn parse_rans4_header<const ALPHA: usize>(
    input: &[u8],
    pos: &mut usize,
    lut: &mut [u32; PROB_SCALE as usize],
) -> Result<(usize, usize, [u32; 4]), DepthError> {
    let present_m1 = *input
        .get(*pos)
        .ok_or(DepthError::Truncated("rANS symbol count"))?;
    *pos += 1;
    let present = present_m1 as usize + 1;
    if present < 2 || present > ALPHA {
        return Err(DepthError::CorruptStream("invalid rANS symbol count"));
    }

    let num_splits = *input
        .get(*pos)
        .ok_or(DepthError::Truncated("rANS split count"))?;
    *pos += 1;

    let mut seen = [false; ALPHA];
    let mut freqs = [0u16; ALPHA];
    let mut sum = 0u32;
    for _ in 0..present {
        let sym = *input
            .get(*pos)
            .ok_or(DepthError::Truncated("rANS symbol id"))? as usize;
        *pos += 1;
        if sym >= ALPHA || seen[sym] {
            return Err(DepthError::CorruptStream(
                "invalid or duplicate rANS symbol",
            ));
        }
        seen[sym] = true;
        let f = read_freq_varint(input, pos)? as u32 + 1;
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

    if *pos + 24 > input.len() {
        return Err(DepthError::Truncated("rANS stream header"));
    }
    let word_count = u32::from_le_bytes(input[*pos..*pos + 4].try_into().unwrap()) as usize;
    let extra_len = u32::from_le_bytes(input[*pos + 4..*pos + 8].try_into().unwrap()) as usize;
    *pos += 8;

    let mut st = [0u32; 4];
    for s in &mut st {
        *s = u32::from_le_bytes(input[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        if *s < RANS_L {
            return Err(DepthError::CorruptStream("initial rANS state below RANS_L"));
        }
    }

    let split_bytes = (num_splits as usize)
        .checked_mul(24)
        .ok_or(DepthError::CorruptStream("rANS split table overflow"))?;
    if *pos + split_bytes > input.len() {
        return Err(DepthError::Truncated("rANS split table"));
    }
    *pos += split_bytes;

    Ok((word_count, extra_len, st))
}

#[inline(always)]
fn read_word(words: &[u8], idx: &mut usize) -> Result<u32, DepthError> {
    if *idx + 2 > words.len() {
        return Err(DepthError::CorruptStream("rANS word underflow"));
    }
    let v = u16::from_le_bytes([words[*idx], words[*idx + 1]]) as u32;
    *idx += 2;
    Ok(v)
}

/// LSB-first bit reader for residual extra bits.
struct BitReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        while self.bits <= 56 && self.pos < self.bytes.len() {
            self.buf |= (self.bytes[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u8) -> Result<u32, DepthError> {
        if n == 0 {
            return Ok(0);
        }
        let n32 = n as u32;
        if self.bits < n32 {
            self.refill();
            if self.bits < n32 {
                return Err(DepthError::Truncated("rANS extra bits"));
            }
        }
        let mask = (1u64 << n32) - 1;
        let val = (self.buf & mask) as u32;
        self.buf >>= n32;
        self.bits -= n32;
        Ok(val)
    }

    #[inline]
    fn finish(&self) -> Result<(), DepthError> {
        if self.pos < self.bytes.len() || self.bits >= 8 {
            return Err(DepthError::CorruptStream("trailing rANS extra bytes"));
        }
        if self.buf != 0 {
            return Err(DepthError::CorruptStream(
                "nonzero padding in rANS extra bits",
            ));
        }
        Ok(())
    }
}

/// Encode ZigZag residuals (`0..=131070`) using 4-way Recoil rANS + bit-packed extra bits.
pub(crate) fn encode_rans_residuals(zz: &[u32], out: &mut Vec<u8>) {
    if zz.is_empty() {
        return;
    }
    let mut syms = Vec::with_capacity(zz.len());
    let mut extra_bytes = Vec::with_capacity(zz.len() / 2);
    let mut bit_buf = 0u64;
    let mut bit_cnt = 0u32;

    for &v in zz {
        let (sym, nbits, extra) = zigzag_to_class(v);
        syms.push(sym);
        if nbits > 0 {
            bit_buf |= (extra as u64) << bit_cnt;
            bit_cnt += nbits as u32;
            while bit_cnt >= 8 {
                extra_bytes.push((bit_buf & 0xFF) as u8);
                bit_buf >>= 8;
                bit_cnt -= 8;
            }
        }
    }
    if bit_cnt > 0 {
        extra_bytes.push((bit_buf & 0xFF) as u8);
    }

    encode_syms_rans4::<RESIDUAL_ALPHABET>(&syms, &extra_bytes, out);
}

enum RansDecKind<'a> {
    Empty,
    Const {
        base: u32,
        nbits: u8,
        br: BitReader<'a>,
    },
    Rans4 {
        lut: &'a [u32; PROB_SCALE as usize],
        words: &'a [u8],
        wpos: usize,
        st: [u32; 4],
        br: BitReader<'a>,
    },
}

/// Streaming L1-resident Recoil rANS residual decoder (borrows caller's LUT; zero heap alloc).
pub(crate) struct RansResidualDecoder<'a> {
    kind: RansDecKind<'a>,
    remaining: usize,
}

impl<'a> RansResidualDecoder<'a> {
    pub(crate) fn new(
        input: &'a [u8],
        count: usize,
        lut_storage: &'a mut [u32; PROB_SCALE as usize],
    ) -> Result<Self, DepthError> {
        if count == 0 {
            if !input.is_empty() {
                return Err(DepthError::CorruptStream(
                    "non-empty rANS stream for zero residuals",
                ));
            }
            return Ok(Self {
                kind: RansDecKind::Empty,
                remaining: 0,
            });
        }
        let mode = *input
            .first()
            .ok_or(DepthError::Truncated("rANS mode byte"))?;
        let mut pos = 1usize;

        if mode == MODE_CONST {
            if input.len() < 6 {
                return Err(DepthError::Truncated("rANS constant stream"));
            }
            let sym = input[1] as usize;
            if sym >= RESIDUAL_ALPHABET {
                return Err(DepthError::CorruptStream("invalid constant rANS symbol"));
            }
            let extra_len = u32::from_le_bytes(input[2..6].try_into().unwrap()) as usize;
            if 6 + extra_len != input.len() {
                return Err(DepthError::CorruptStream("rANS constant length mismatch"));
            }
            let base = CLASS_BASE[sym];
            let nbits = CLASS_EXTRA_BITS[sym];
            if nbits == 0 && extra_len != 0 {
                return Err(DepthError::CorruptStream("unexpected rANS extra bytes"));
            }
            return Ok(Self {
                kind: RansDecKind::Const {
                    base,
                    nbits,
                    br: BitReader::new(&input[6..]),
                },
                remaining: count,
            });
        }

        if mode != MODE_RANS4 {
            return Err(DepthError::CorruptStream("unknown rANS mode byte"));
        }

        let (word_count, extra_len, st) =
            parse_rans4_header::<RESIDUAL_ALPHABET>(input, &mut pos, lut_storage)?;
        let word_bytes = word_count
            .checked_mul(2)
            .ok_or(DepthError::CorruptStream("rANS word count overflow"))?;
        let words_end = pos
            .checked_add(word_bytes)
            .ok_or(DepthError::CorruptStream("rANS stream length overflow"))?;
        let total_end = words_end
            .checked_add(extra_len)
            .ok_or(DepthError::CorruptStream("rANS stream length overflow"))?;
        if total_end != input.len() {
            return Err(DepthError::CorruptStream("rANS payload length mismatch"));
        }

        Ok(Self {
            kind: RansDecKind::Rans4 {
                lut: &*lut_storage,
                words: &input[pos..words_end],
                wpos: 0,
                st,
                br: BitReader::new(&input[words_end..total_end]),
            },
            remaining: count,
        })
    }

    /// Decode up to `dst.len()` residuals (must be a multiple of 4 when `remaining > dst.len()`).
    pub(crate) fn decode_chunk(&mut self, dst: &mut [u32]) -> Result<usize, DepthError> {
        let take = dst.len().min(self.remaining);
        if take == 0 {
            return Ok(0);
        }
        debug_assert!(take == self.remaining || (take & 3) == 0);
        self.remaining -= take;

        match &mut self.kind {
            RansDecKind::Empty => Ok(0),
            RansDecKind::Const { base, nbits, br } => {
                if *nbits == 0 {
                    dst[..take].fill(*base);
                } else {
                    for slot in &mut dst[..take] {
                        *slot = *base + br.read_bits(*nbits)?;
                    }
                }
                Ok(take)
            }
            RansDecKind::Rans4 {
                lut,
                words,
                wpos,
                st,
                br,
            } => {
                let full_quads = take / 4;
                let mut s0 = st[0];
                let mut s1 = st[1];
                let mut s2 = st[2];
                let mut s3 = st[3];
                let mut wp = *wpos;
                let wlen = words.len();
                let mut q = 0usize;

                // Branchless 4-way renorm with a single 64-bit load whenever >= 8 bytes remain.
                while q < full_quads && wp + 8 <= wlen {
                    let e0 = lut[(s0 & PROB_MASK) as usize];
                    let e1 = lut[(s1 & PROB_MASK) as usize];
                    let e2 = lut[(s2 & PROB_MASK) as usize];
                    let e3 = lut[(s3 & PROB_MASK) as usize];

                    s0 = (s0 >> PROB_BITS) * ((e0 >> 8) & PROB_MASK) + (e0 >> 20);
                    s1 = (s1 >> PROB_BITS) * ((e1 >> 8) & PROB_MASK) + (e1 >> 20);
                    s2 = (s2 >> PROB_BITS) * ((e2 >> 8) & PROB_MASK) + (e2 >> 20);
                    s3 = (s3 >> PROB_BITS) * ((e3 >> 8) & PROB_MASK) + (e3 >> 20);

                    let raw64 = u64::from_le_bytes(words[wp..wp + 8].try_into().unwrap());
                    let n0 = usize::from(s0 < RANS_L);
                    let n1 = usize::from(s1 < RANS_L);
                    let n2 = usize::from(s2 < RANS_L);
                    let n3 = usize::from(s3 < RANS_L);

                    let w0 = (raw64 & 0xFFFF) as u32;
                    let w1 = ((raw64 >> (n0 << 4)) & 0xFFFF) as u32;
                    let n01 = n0 + n1;
                    let w2 = ((raw64 >> (n01 << 4)) & 0xFFFF) as u32;
                    let n012 = n01 + n2;
                    let w3 = ((raw64 >> (n012 << 4)) & 0xFFFF) as u32;

                    s0 = if n0 != 0 { (s0 << 16) | w0 } else { s0 };
                    s1 = if n1 != 0 { (s1 << 16) | w1 } else { s1 };
                    s2 = if n2 != 0 { (s2 << 16) | w2 } else { s2 };
                    s3 = if n3 != 0 { (s3 << 16) | w3 } else { s3 };
                    wp += (n012 + n3) << 1;

                    let sym0 = (e0 & 0xFF) as usize;
                    let sym1 = (e1 & 0xFF) as usize;
                    let sym2 = (e2 & 0xFF) as usize;
                    let sym3 = (e3 & 0xFF) as usize;

                    let out_q = &mut dst[q * 4..q * 4 + 4];
                    if (sym0 | sym1 | sym2 | sym3) < 64 {
                        out_q[0] = sym0 as u32;
                        out_q[1] = sym1 as u32;
                        out_q[2] = sym2 as u32;
                        out_q[3] = sym3 as u32;
                    } else {
                        out_q[0] = CLASS_BASE[sym0] + br.read_bits(CLASS_EXTRA_BITS[sym0])?;
                        out_q[1] = CLASS_BASE[sym1] + br.read_bits(CLASS_EXTRA_BITS[sym1])?;
                        out_q[2] = CLASS_BASE[sym2] + br.read_bits(CLASS_EXTRA_BITS[sym2])?;
                        out_q[3] = CLASS_BASE[sym3] + br.read_bits(CLASS_EXTRA_BITS[sym3])?;
                    }
                    q += 1;
                }

                // Checked tail quads near the end of `words`.
                while q < full_quads {
                    let e0 = lut[(s0 & PROB_MASK) as usize];
                    let e1 = lut[(s1 & PROB_MASK) as usize];
                    let e2 = lut[(s2 & PROB_MASK) as usize];
                    let e3 = lut[(s3 & PROB_MASK) as usize];

                    s0 = (s0 >> PROB_BITS) * ((e0 >> 8) & PROB_MASK) + (e0 >> 20);
                    s1 = (s1 >> PROB_BITS) * ((e1 >> 8) & PROB_MASK) + (e1 >> 20);
                    s2 = (s2 >> PROB_BITS) * ((e2 >> 8) & PROB_MASK) + (e2 >> 20);
                    s3 = (s3 >> PROB_BITS) * ((e3 >> 8) & PROB_MASK) + (e3 >> 20);

                    if s0 < RANS_L {
                        s0 = (s0 << 16) | read_word(words, &mut wp)?;
                    }
                    if s1 < RANS_L {
                        s1 = (s1 << 16) | read_word(words, &mut wp)?;
                    }
                    if s2 < RANS_L {
                        s2 = (s2 << 16) | read_word(words, &mut wp)?;
                    }
                    if s3 < RANS_L {
                        s3 = (s3 << 16) | read_word(words, &mut wp)?;
                    }

                    let sym0 = (e0 & 0xFF) as usize;
                    let sym1 = (e1 & 0xFF) as usize;
                    let sym2 = (e2 & 0xFF) as usize;
                    let sym3 = (e3 & 0xFF) as usize;

                    let out_q = &mut dst[q * 4..q * 4 + 4];
                    if (sym0 | sym1 | sym2 | sym3) < 64 {
                        out_q[0] = sym0 as u32;
                        out_q[1] = sym1 as u32;
                        out_q[2] = sym2 as u32;
                        out_q[3] = sym3 as u32;
                    } else {
                        out_q[0] = CLASS_BASE[sym0] + br.read_bits(CLASS_EXTRA_BITS[sym0])?;
                        out_q[1] = CLASS_BASE[sym1] + br.read_bits(CLASS_EXTRA_BITS[sym1])?;
                        out_q[2] = CLASS_BASE[sym2] + br.read_bits(CLASS_EXTRA_BITS[sym2])?;
                        out_q[3] = CLASS_BASE[sym3] + br.read_bits(CLASS_EXTRA_BITS[sym3])?;
                    }
                    q += 1;
                }

                *st = [s0, s1, s2, s3];
                let tail_base = full_quads * 4;
                for lane in 0..(take & 3) {
                    let e = lut[(st[lane] & PROB_MASK) as usize];
                    st[lane] = (st[lane] >> PROB_BITS) * ((e >> 8) & PROB_MASK) + (e >> 20);
                    if st[lane] < RANS_L {
                        st[lane] = (st[lane] << 16) | read_word(words, &mut wp)?;
                    }
                    let sym = (e & 0xFF) as usize;
                    dst[tail_base + lane] = CLASS_BASE[sym] + br.read_bits(CLASS_EXTRA_BITS[sym])?;
                }
                *wpos = wp;
                Ok(take)
            }
        }
    }

    pub(crate) fn finish(self) -> Result<(), DepthError> {
        if self.remaining != 0 {
            return Err(DepthError::CorruptStream("unconsumed rANS residuals"));
        }
        match self.kind {
            RansDecKind::Empty => Ok(()),
            RansDecKind::Const { br, .. } => br.finish(),
            RansDecKind::Rans4 {
                words,
                wpos,
                st,
                br,
                ..
            } => {
                if wpos != words.len() {
                    return Err(DepthError::CorruptStream("trailing rANS renorm words"));
                }
                if st != [RANS_L; 4] {
                    return Err(DepthError::CorruptStream(
                        "rANS final state verification failed",
                    ));
                }
                br.finish()
            }
        }
    }
}

/// LUT table length for caller-owned stack storage.
pub(crate) const RANS_LUT_LEN: usize = PROB_SCALE as usize;

/// Decode `count` ZigZag residuals from a 4-way Recoil rANS stream into `out`.
#[cfg(test)]
pub(crate) fn decode_rans_residuals(
    input: &[u8],
    count: usize,
    out: &mut Vec<u32>,
) -> Result<(), DepthError> {
    out.clear();
    out.resize(count, 0);
    let mut lut = [0u32; RANS_LUT_LEN];
    let mut dec = RansResidualDecoder::new(input, count, &mut lut)?;
    let n = dec.decode_chunk(out)?;
    debug_assert_eq!(n, count);
    dec.finish()
}

/// Encode an arbitrary byte slice using 4-way Recoil rANS (used for bitmask compression).
pub(crate) fn encode_rans_bytes(bytes: &[u8], out: &mut Vec<u8>) {
    if bytes.is_empty() {
        return;
    }
    encode_syms_rans4::<BYTE_ALPHABET>(bytes, &[], out);
}

/// Decode `count` bytes from a 4-way Recoil rANS byte stream (with branchless renorm).
pub(crate) fn decode_rans_bytes(
    input: &[u8],
    count: usize,
    out: &mut Vec<u8>,
) -> Result<(), DepthError> {
    out.clear();
    if count == 0 {
        if !input.is_empty() {
            return Err(DepthError::CorruptStream(
                "non-empty rANS byte stream for zero bytes",
            ));
        }
        return Ok(());
    }
    let mode = *input
        .first()
        .ok_or(DepthError::Truncated("rANS byte mode"))?;
    let mut pos = 1usize;

    if mode == MODE_CONST {
        if input.len() != 6 {
            return Err(DepthError::CorruptStream(
                "invalid rANS constant byte stream",
            ));
        }
        let extra_len = u32::from_le_bytes(input[2..6].try_into().unwrap());
        if extra_len != 0 {
            return Err(DepthError::CorruptStream(
                "unexpected extra bytes in rANS byte stream",
            ));
        }
        out.resize(count, input[1]);
        return Ok(());
    }

    if mode != MODE_RANS4 {
        return Err(DepthError::CorruptStream("unknown rANS byte mode"));
    }

    let mut lut = [0u32; PROB_SCALE as usize];
    let (word_count, extra_len, mut st) =
        parse_rans4_header::<BYTE_ALPHABET>(input, &mut pos, &mut lut)?;
    if extra_len != 0 {
        return Err(DepthError::CorruptStream(
            "unexpected extra bytes in rANS byte stream",
        ));
    }
    let word_bytes = word_count
        .checked_mul(2)
        .ok_or(DepthError::CorruptStream("rANS word count overflow"))?;
    if pos.checked_add(word_bytes) != Some(input.len()) {
        return Err(DepthError::CorruptStream("rANS byte stream length mismatch"));
    }

    let words = &input[pos..];
    let wlen = words.len();
    let mut wpos = 0usize;
    out.resize(count, 0);

    let full_quads = count / 4;
    let mut s0 = st[0];
    let mut s1 = st[1];
    let mut s2 = st[2];
    let mut s3 = st[3];
    let mut q = 0usize;

    while q < full_quads && wpos + 8 <= wlen {
        let e0 = lut[(s0 & PROB_MASK) as usize];
        let e1 = lut[(s1 & PROB_MASK) as usize];
        let e2 = lut[(s2 & PROB_MASK) as usize];
        let e3 = lut[(s3 & PROB_MASK) as usize];

        s0 = (s0 >> PROB_BITS) * ((e0 >> 8) & PROB_MASK) + (e0 >> 20);
        s1 = (s1 >> PROB_BITS) * ((e1 >> 8) & PROB_MASK) + (e1 >> 20);
        s2 = (s2 >> PROB_BITS) * ((e2 >> 8) & PROB_MASK) + (e2 >> 20);
        s3 = (s3 >> PROB_BITS) * ((e3 >> 8) & PROB_MASK) + (e3 >> 20);

        let raw64 = u64::from_le_bytes(words[wpos..wpos + 8].try_into().unwrap());
        let n0 = usize::from(s0 < RANS_L);
        let n1 = usize::from(s1 < RANS_L);
        let n2 = usize::from(s2 < RANS_L);
        let n3 = usize::from(s3 < RANS_L);

        let w0 = (raw64 & 0xFFFF) as u32;
        let w1 = ((raw64 >> (n0 << 4)) & 0xFFFF) as u32;
        let n01 = n0 + n1;
        let w2 = ((raw64 >> (n01 << 4)) & 0xFFFF) as u32;
        let n012 = n01 + n2;
        let w3 = ((raw64 >> (n012 << 4)) & 0xFFFF) as u32;

        s0 = if n0 != 0 { (s0 << 16) | w0 } else { s0 };
        s1 = if n1 != 0 { (s1 << 16) | w1 } else { s1 };
        s2 = if n2 != 0 { (s2 << 16) | w2 } else { s2 };
        s3 = if n3 != 0 { (s3 << 16) | w3 } else { s3 };
        wpos += (n012 + n3) << 1;

        let dst_q = &mut out[q * 4..q * 4 + 4];
        dst_q[0] = (e0 & 0xFF) as u8;
        dst_q[1] = (e1 & 0xFF) as u8;
        dst_q[2] = (e2 & 0xFF) as u8;
        dst_q[3] = (e3 & 0xFF) as u8;
        q += 1;
    }

    while q < full_quads {
        let e0 = lut[(s0 & PROB_MASK) as usize];
        let e1 = lut[(s1 & PROB_MASK) as usize];
        let e2 = lut[(s2 & PROB_MASK) as usize];
        let e3 = lut[(s3 & PROB_MASK) as usize];

        s0 = (s0 >> PROB_BITS) * ((e0 >> 8) & PROB_MASK) + (e0 >> 20);
        s1 = (s1 >> PROB_BITS) * ((e1 >> 8) & PROB_MASK) + (e1 >> 20);
        s2 = (s2 >> PROB_BITS) * ((e2 >> 8) & PROB_MASK) + (e2 >> 20);
        s3 = (s3 >> PROB_BITS) * ((e3 >> 8) & PROB_MASK) + (e3 >> 20);

        if s0 < RANS_L {
            s0 = (s0 << 16) | read_word(words, &mut wpos)?;
        }
        if s1 < RANS_L {
            s1 = (s1 << 16) | read_word(words, &mut wpos)?;
        }
        if s2 < RANS_L {
            s2 = (s2 << 16) | read_word(words, &mut wpos)?;
        }
        if s3 < RANS_L {
            s3 = (s3 << 16) | read_word(words, &mut wpos)?;
        }

        let dst_q = &mut out[q * 4..q * 4 + 4];
        dst_q[0] = (e0 & 0xFF) as u8;
        dst_q[1] = (e1 & 0xFF) as u8;
        dst_q[2] = (e2 & 0xFF) as u8;
        dst_q[3] = (e3 & 0xFF) as u8;
        q += 1;
    }

    st = [s0, s1, s2, s3];
    let tail_base = full_quads * 4;
    for lane in 0..(count & 3) {
        let e = lut[(st[lane] & PROB_MASK) as usize];
        st[lane] = (st[lane] >> PROB_BITS) * ((e >> 8) & PROB_MASK) + (e >> 20);
        if st[lane] < RANS_L {
            st[lane] = (st[lane] << 16) | read_word(words, &mut wpos)?;
        }
        out[tail_base + lane] = (e & 0xFF) as u8;
    }

    if wpos != words.len() {
        return Err(DepthError::CorruptStream("trailing rANS byte words"));
    }
    if st != [RANS_L; 4] {
        return Err(DepthError::CorruptStream(
            "rANS byte final state verification failed",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use super::*;

    #[test]
    fn zigzag_class_bijection() {
        for v in 0..=131_070u32 {
            let (sym, nbits, extra) = zigzag_to_class(v);
            assert!((sym as usize) < RESIDUAL_ALPHABET);
            assert_eq!(nbits, CLASS_EXTRA_BITS[sym as usize]);
            assert!(extra < (1u32 << nbits));
            assert_eq!(CLASS_BASE[sym as usize] + extra, v);
        }
    }

    #[test]
    fn reciprocal_division_exact_across_boundaries() {
        for f in 1..PROB_SCALE {
            let rcp = (1u64 << 44).div_ceil(f as u64);
            let x_max = f << (32 - PROB_BITS);
            for &x in &[
                0u32,
                1,
                f - 1,
                f,
                f + 1,
                x_max - 1,
                x_max - f,
                x_max - f - 1,
            ] {
                if x < x_max {
                    let q = ((x as u128 * rcp as u128) >> 44) as u32;
                    assert_eq!(q, x / f, "f={f} x={x}");
                }
            }
        }
    }

    #[test]
    fn rans_residuals_roundtrip_mixed_and_constant() {
        let mut data = Vec::new();
        for i in 0..2000u32 {
            let v = match i % 10 {
                0..=5 => i % 4,
                6 => 63,
                7 => 64 + (i % 500),
                8 => 2048 + (i * 13) % 20000,
                _ => 131_070,
            };
            data.push(v);
        }
        let mut enc = Vec::new();
        encode_rans_residuals(&data, &mut enc);
        let mut dec = Vec::new();
        decode_rans_residuals(&enc, data.len(), &mut dec).unwrap();
        assert_eq!(dec, data);

        // Also test chunked streaming decode in 128-element slices.
        let mut lut = [0u32; RANS_LUT_LEN];
        let mut streamer = RansResidualDecoder::new(&enc, data.len(), &mut lut).unwrap();
        let mut streamed = Vec::new();
        let mut buf = [0u32; 128];
        loop {
            let n = streamer.decode_chunk(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            streamed.extend_from_slice(&buf[..n]);
        }
        streamer.finish().unwrap();
        assert_eq!(streamed, data);

        let constant = vec![12345u32; 77];
        enc.clear();
        encode_rans_residuals(&constant, &mut enc);
        decode_rans_residuals(&enc, constant.len(), &mut dec).unwrap();
        assert_eq!(dec, constant);
    }
}
