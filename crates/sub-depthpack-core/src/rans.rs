//! 4-way interleaved 16-bit-renorm Recoil rANS entropy coder (arXiv:2306.12141).
//!
//! Supports:
//! - 80-symbol ZigZag residual coding (`0..63` literal, `64..79` exponent class + raw extra bits)
//! - 256-symbol byte coding (used for complex zero-bitmasks in archival mode)
//! - Streaming L1-resident chunk decoding (zero large temporary allocations)

use alloc::vec;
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

/// Flag bit (unused bit 19 of LUT entry) marking `sym >= 64` in the pre-unzigzagged `i32` LUT.
/// Bits `0..8`: signed `i8` (if `sym < 64`) or raw `sym` `64..79` (if `sym >= 64`).
/// Bits `8..19`: 11-bit frequency (`(e >> 8) & PROB_MASK` ignores bit 19).
/// Bit `19`: `1` iff `sym >= 64`.
/// Bits `20..31`: 11-bit bias (`e >> 20` ignores bit 19; bit 31 is always 0).
const LUT_SLOW_BIT: u32 = 1 << 19;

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
    5, 5, 6, 6, 7, 7, 8, 8, 9, 9, // Full-octave 74..=79
    11, 12, 13, 14, 15, 16,
];

#[inline(always)]
fn zigzag_decode_u32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
}

#[cfg(test)]
#[inline(always)]
fn zigzag_encode_i32(d: i32) -> u32 {
    ((d << 1) ^ (d >> 31)) as u32
}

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

/// Normalize symbol counts into frequencies summing to `PROB_SCALE` (2048).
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

/// 16-byte per-symbol rANS encode descriptor (Granlund-Montgomery 32-bit reciprocal).
///
/// For any `1 <= f < PROB_SCALE` and `0 <= x < (f << (32 - PROB_BITS))`:
/// `k = ceil(log2(f))` (`0..=11`), `rcp_full = ceil(2^(32+k) / f)`, `rcp32 = (rcp_full - 2^32) as u32`.
/// Then `q = ((x as u64 + ((x as u64 * rcp32 as u64) >> 32)) >> k) as u32 == x / f`,
/// and `next_state = (q << PROB_BITS) + (x - q * f) + cum = x + cum + q * (PROB_SCALE - f)`.
#[derive(Clone, Copy)]
#[repr(C)]
struct EncSym {
    x_max: u32,
    rcp32: u32,
    inv_freq: u16,
    cum: u16,
    shift: u8,
    _pad: [u8; 3],
}

impl EncSym {
    const ZERO: Self = Self {
        x_max: 0,
        rcp32: 0,
        inv_freq: 0,
        cum: 0,
        shift: 0,
        _pad: [0; 3],
    };

    #[inline]
    fn new(freq: u16, cum: u16) -> Self {
        let f = freq as u32;
        let k = 32 - (f - 1).leading_zeros();
        let rcp_full = (1u64 << (32 + k)).div_ceil(f as u64);
        let rcp32 = (rcp_full - (1u64 << 32)) as u32;
        Self {
            x_max: f << (32 - PROB_BITS),
            rcp32,
            inv_freq: (PROB_SCALE - f) as u16,
            cum,
            shift: k as u8,
            _pad: [0; 3],
        }
    }
}

#[inline(always)]
fn rans_encode_update(x: u32, e: &EncSym) -> u32 {
    let x64 = x as u64;
    let t = (x64 * e.rcp32 as u64) >> 32;
    let q = ((x64 + t) >> e.shift) as u32;
    x + e.cum as u32 + q * e.inv_freq as u32
}

#[inline(always)]
fn rans_encode_scalar(state: &mut u32, e: &EncSym, words_rev: &mut Vec<u16>) {
    let mut x = *state;
    if x >= e.x_max {
        words_rev.push(x as u16);
        x >>= 16;
    }
    *state = rans_encode_update(x, e);
}

#[inline(never)]
fn encode_rans4_block(
    table: &[EncSym; 256],
    block: &[u8],
    st: &mut [u32; 4],
    block_words: &mut [u16; 256],
) -> usize {
    let mut s0 = st[0];
    let mut s1 = st[1];
    let mut s2 = st[2];
    let mut s3 = st[3];
    let mut bw = 0usize;

    for quad in block.chunks_exact(4).rev() {
        // `block.len() <= 256` => at most 64 quads => before each lane write `bw <= 255`;
        // `& 255` proves in-bounds to LLVM with zero bounds checks.
        let e3 = &table[quad[3] as usize];
        let r3 = usize::from(s3 >= e3.x_max);
        block_words[bw & 255] = s3 as u16;
        bw += r3;
        s3 = rans_encode_update(if r3 != 0 { s3 >> 16 } else { s3 }, e3);

        let e2 = &table[quad[2] as usize];
        let r2 = usize::from(s2 >= e2.x_max);
        block_words[bw & 255] = s2 as u16;
        bw += r2;
        s2 = rans_encode_update(if r2 != 0 { s2 >> 16 } else { s2 }, e2);

        let e1 = &table[quad[1] as usize];
        let r1 = usize::from(s1 >= e1.x_max);
        block_words[bw & 255] = s1 as u16;
        bw += r1;
        s1 = rans_encode_update(if r1 != 0 { s1 >> 16 } else { s1 }, e1);

        let e0 = &table[quad[0] as usize];
        let r0 = usize::from(s0 >= e0.x_max);
        block_words[bw & 255] = s0 as u16;
        bw += r0;
        s0 = rans_encode_update(if r0 != 0 { s0 >> 16 } else { s0 }, e0);
    }

    *st = [s0, s1, s2, s3];
    bw
}

/// Core 4-way rANS encoder using precomputed symbol counts.
#[inline(never)]
fn encode_syms_rans4_with_counts<const ALPHA: usize>(
    syms: &[u8],
    counts: &[u32; ALPHA],
    extra_bytes: &[u8],
    out: &mut Vec<u8>,
) {
    let mut freqs = [0u16; ALPHA];
    let (present, const_sym) = normalize_freqs(counts, syms.len() as u64, &mut freqs);

    if let Some(s0) = const_sym {
        out.push(MODE_CONST);
        out.push(s0);
        out.extend_from_slice(&(extra_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(extra_bytes);
        return;
    }

    // 256-entry table guarantees zero bounds checks when indexing by `u8 as usize`.
    let mut table = [EncSym::ZERO; 256];
    let mut acc = 0u16;
    for s in 0..ALPHA {
        let f = freqs[s];
        if f > 0 {
            table[s] = EncSym::new(f, acc);
            acc += f;
        }
    }

    let mut st = [RANS_L; 4];
    // Estimate ~0.25 words/sym to avoid both reallocation and >128 KiB mmap overhead on typical frames.
    let mut words_rev: Vec<u16> = Vec::with_capacity(syms.len() / 4 + 64);

    // Encode trailing `syms.len() % 4` symbols first (highest index down to `full_len`).
    let full_len = syms.len() & !3;
    let mut tail_i = syms.len();
    while tail_i > full_len {
        tail_i -= 1;
        let e = &table[syms[tail_i] as usize];
        rans_encode_scalar(&mut st[tail_i & 3], e, &mut words_rev);
    }

    // 4-way register-resident reverse encoding in blocks of 64 quads (256 symbols -> <= 256 words).
    // Branchless speculative emission into stack `block_words` eliminates per-word push checks
    // and unpredictable renorm branch mispredictions.
    let mut block_words = [0u16; 256];
    for block in syms[..full_len].rchunks(256) {
        let bw = encode_rans4_block(&table, block, &mut st, &mut block_words);
        words_rev.extend_from_slice(&block_words[..bw]);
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

    let word_bytes = words_rev.len() * 2;
    out.reserve(24 + word_bytes + extra_bytes.len());
    out.extend_from_slice(&(words_rev.len() as u32).to_le_bytes());
    out.extend_from_slice(&(extra_bytes.len() as u32).to_le_bytes());
    for lane_state in st {
        out.extend_from_slice(&lane_state.to_le_bytes());
    }

    // Write reversed `u16` words 4 at a time without per-word capacity checks.
    let start = out.len();
    out.resize(start + word_bytes, 0);
    let rem = words_rev.len() & 3;
    let (head_words, quad_words) = words_rev.split_at(rem);
    let (dst_quads, dst_tail) = out[start..].split_at_mut(quad_words.len() * 2);
    for (dst, w) in dst_quads
        .chunks_exact_mut(8)
        .zip(quad_words.chunks_exact(4).rev())
    {
        let packed =
            (w[3] as u64) | ((w[2] as u64) << 16) | ((w[1] as u64) << 32) | ((w[0] as u64) << 48);
        dst.copy_from_slice(&packed.to_le_bytes());
    }
    for (dst, &w) in dst_tail.chunks_exact_mut(2).zip(head_words.iter().rev()) {
        dst.copy_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(extra_bytes);
}

/// Parse the frequency table and build the 2048-entry L1-resident decode LUT.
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

#[cold]
#[inline(never)]
fn convert_lut_to_signed(lut: &mut [u32; PROB_SCALE as usize]) {
    for entry in lut.iter_mut() {
        let e = *entry;
        let sym = e & 0xFF;
        if sym < 64 {
            let signed_byte = (zigzag_decode_u32(sym) as i8 as u8) as u32;
            *entry = (e & !0xFF) | signed_byte;
        } else {
            *entry = e | LUT_SLOW_BIT;
        }
    }
}

#[cold]
#[inline(never)]
#[cfg(test)]
fn convert_lut_to_zigzag(lut: &mut [u32; PROB_SCALE as usize]) {
    for entry in lut.iter_mut() {
        let e = *entry;
        if (e & LUT_SLOW_BIT) == 0 {
            let zz = zigzag_encode_i32((e as i8) as i32);
            *entry = (e & !0xFF) | zz;
        } else {
            *entry = e & !LUT_SLOW_BIT;
        }
    }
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

    #[inline]
    fn refill(&mut self) {
        while self.bits <= 56 && self.pos < self.bytes.len() {
            self.buf |= (self.bytes[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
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

#[cold]
#[inline(never)]
fn classify_slow_quad(
    zq: &[u32],
    sq: &mut [u8],
    counts: &mut [u32; RESIDUAL_ALPHABET],
    bit_buf: &mut u64,
    bit_cnt: &mut u32,
    extra_bytes: &mut Vec<u8>,
) {
    for (&v, slot) in zq.iter().zip(sq.iter_mut()) {
        let (sym, nbits, extra) = zigzag_to_class(v);
        *slot = sym;
        counts[sym as usize] += 1;
        if nbits > 0 {
            *bit_buf |= (extra as u64) << *bit_cnt;
            *bit_cnt += nbits as u32;
            while *bit_cnt >= 8 {
                extra_bytes.push((*bit_buf & 0xFF) as u8);
                *bit_buf >>= 8;
                *bit_cnt -= 8;
            }
        }
    }
}

/// Encode ZigZag residuals (`0..=131070`) using 4-way Recoil rANS + bit-packed extra bits.
pub(crate) fn encode_rans_residuals(zz: &[u32], out: &mut Vec<u8>) {
    if zz.is_empty() {
        return;
    }
    let mut syms = vec![0u8; zz.len()];
    let mut extra_bytes = Vec::new();
    let mut bit_buf = 0u64;
    let mut bit_cnt = 0u32;

    // 4-way unrolled histograms avoid store-to-load forwarding stalls on repeated small symbols.
    let mut c0 = [0u32; RESIDUAL_ALPHABET];
    let mut c1 = [0u32; RESIDUAL_ALPHABET];
    let mut c2 = [0u32; RESIDUAL_ALPHABET];
    let mut c3 = [0u32; RESIDUAL_ALPHABET];

    let full_len = zz.len() & !3;
    for (zq, sq) in zz[..full_len]
        .chunks_exact(4)
        .zip(syms[..full_len].chunks_exact_mut(4))
    {
        let (v0, v1, v2, v3) = (zq[0], zq[1], zq[2], zq[3]);
        if (v0 | v1 | v2 | v3) < 64 {
            let (s0, s1, s2, s3) = (v0 as usize, v1 as usize, v2 as usize, v3 as usize);
            sq[0] = s0 as u8;
            sq[1] = s1 as u8;
            sq[2] = s2 as u8;
            sq[3] = s3 as u8;
            c0[s0] += 1;
            c1[s1] += 1;
            c2[s2] += 1;
            c3[s3] += 1;
        } else {
            classify_slow_quad(
                zq,
                sq,
                &mut c0,
                &mut bit_buf,
                &mut bit_cnt,
                &mut extra_bytes,
            );
        }
    }
    if full_len < zz.len() {
        classify_slow_quad(
            &zz[full_len..],
            &mut syms[full_len..],
            &mut c0,
            &mut bit_buf,
            &mut bit_cnt,
            &mut extra_bytes,
        );
    }
    if bit_cnt > 0 {
        extra_bytes.push((bit_buf & 0xFF) as u8);
    }

    for s in 0..RESIDUAL_ALPHABET {
        c0[s] += c1[s] + c2[s] + c3[s];
    }

    encode_syms_rans4_with_counts::<RESIDUAL_ALPHABET>(&syms, &c0, &extra_bytes, out);
}

#[cfg(test)]
#[cold]
#[inline(never)]
fn decode_slow_quad_u32_inplace(
    out_q: &mut [u32; 4],
    br: &mut BitReader<'_>,
) -> Result<(), DepthError> {
    for slot in out_q.iter_mut() {
        let sym = *slot as usize;
        if sym >= 64 {
            *slot = CLASS_BASE[sym] + br.read_bits(CLASS_EXTRA_BITS[sym])?;
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn decode_slow_quad_i32_inplace(
    out_q: &mut [i32; 4],
    br: &mut BitReader<'_>,
) -> Result<(), DepthError> {
    for slot in out_q.iter_mut() {
        if *slot >= 64 {
            let sym = *slot as usize;
            *slot = zigzag_decode_u32(CLASS_BASE[sym] + br.read_bits(CLASS_EXTRA_BITS[sym])?);
        }
    }
    Ok(())
}

#[cfg(test)]
#[inline(never)]
fn decode_rans4_quads_u32(
    lut: &[u32; PROB_SCALE as usize],
    words: &[u8],
    wpos: &mut usize,
    st: &mut [u32; 4],
    br: &mut BitReader<'_>,
    quads_dst: &mut [u32],
) -> Result<(), DepthError> {
    let mut quad_iter = quads_dst.chunks_exact_mut(4);
    let mut s0 = st[0];
    let mut s1 = st[1];
    let mut s2 = st[2];
    let mut s3 = st[3];
    let mut w = &words[*wpos..];

    // Branchless 4-way renorm with a single 64-bit load whenever >= 8 bytes remain.
    while let Some(w8) = w.first_chunk::<8>() {
        let Some(out_slice) = quad_iter.next() else {
            break;
        };
        let out_q: &mut [u32; 4] = out_slice.try_into().unwrap();

        let e0 = lut[(s0 & PROB_MASK) as usize];
        s0 = (s0 >> PROB_BITS) * ((e0 >> 8) & PROB_MASK) + (e0 >> 20);
        let o0 = e0 & 0xFF;
        out_q[0] = o0;
        let mut or_sym = o0;

        let e1 = lut[(s1 & PROB_MASK) as usize];
        s1 = (s1 >> PROB_BITS) * ((e1 >> 8) & PROB_MASK) + (e1 >> 20);
        let o1 = e1 & 0xFF;
        out_q[1] = o1;
        or_sym |= o1;

        let e2 = lut[(s2 & PROB_MASK) as usize];
        s2 = (s2 >> PROB_BITS) * ((e2 >> 8) & PROB_MASK) + (e2 >> 20);
        let o2 = e2 & 0xFF;
        out_q[2] = o2;
        or_sym |= o2;

        let e3 = lut[(s3 & PROB_MASK) as usize];
        s3 = (s3 >> PROB_BITS) * ((e3 >> 8) & PROB_MASK) + (e3 >> 20);
        let o3 = e3 & 0xFF;
        out_q[3] = o3;
        or_sym |= o3;

        let raw64 = u64::from_le_bytes(*w8);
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
        w = &w[(n012 + n3) << 1..];

        if (or_sym & 0xC0) != 0 {
            decode_slow_quad_u32_inplace(out_q, br)?;
        }
    }

    let mut wp = words.len() - w.len();

    // Checked tail quads near the end of `words`.
    for out_slice in quad_iter {
        let out_q: &mut [u32; 4] = out_slice.try_into().unwrap();
        let e0 = lut[(s0 & PROB_MASK) as usize];
        s0 = (s0 >> PROB_BITS) * ((e0 >> 8) & PROB_MASK) + (e0 >> 20);
        let o0 = e0 & 0xFF;
        out_q[0] = o0;
        let mut or_sym = o0;

        let e1 = lut[(s1 & PROB_MASK) as usize];
        s1 = (s1 >> PROB_BITS) * ((e1 >> 8) & PROB_MASK) + (e1 >> 20);
        let o1 = e1 & 0xFF;
        out_q[1] = o1;
        or_sym |= o1;

        let e2 = lut[(s2 & PROB_MASK) as usize];
        s2 = (s2 >> PROB_BITS) * ((e2 >> 8) & PROB_MASK) + (e2 >> 20);
        let o2 = e2 & 0xFF;
        out_q[2] = o2;
        or_sym |= o2;

        let e3 = lut[(s3 & PROB_MASK) as usize];
        s3 = (s3 >> PROB_BITS) * ((e3 >> 8) & PROB_MASK) + (e3 >> 20);
        let o3 = e3 & 0xFF;
        out_q[3] = o3;
        or_sym |= o3;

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

        if (or_sym & 0xC0) != 0 {
            decode_slow_quad_u32_inplace(out_q, br)?;
        }
    }

    *st = [s0, s1, s2, s3];
    *wpos = wp;
    Ok(())
}

#[allow(dead_code)]
#[inline(never)]
fn decode_rans4_quads_i32(
    lut: &[u32; PROB_SCALE as usize],
    words: &[u8],
    wpos: &mut usize,
    st: &mut [u32; 4],
    br: &mut BitReader<'_>,
    quads_dst: &mut [i32],
) -> Result<(), DepthError> {
    let mut quad_iter = quads_dst.chunks_exact_mut(4);
    let mut s0 = st[0];
    let mut s1 = st[1];
    let mut s2 = st[2];
    let mut s3 = st[3];
    let mut w = &words[*wpos..];

    // Branchless 4-way renorm with pre-unzigzagged `i8` fast path (`LUT_SLOW_BIT == 0`).
    while let Some(w8) = w.first_chunk::<8>() {
        let Some(out_slice) = quad_iter.next() else {
            break;
        };
        let out_q: &mut [i32; 4] = out_slice.try_into().unwrap();

        let e0 = lut[(s0 & PROB_MASK) as usize];
        s0 = (s0 >> PROB_BITS) * ((e0 >> 8) & PROB_MASK) + (e0 >> 20);
        out_q[0] = (e0 as i8) as i32;
        let mut or_e = e0;

        let e1 = lut[(s1 & PROB_MASK) as usize];
        s1 = (s1 >> PROB_BITS) * ((e1 >> 8) & PROB_MASK) + (e1 >> 20);
        out_q[1] = (e1 as i8) as i32;
        or_e |= e1;

        let e2 = lut[(s2 & PROB_MASK) as usize];
        s2 = (s2 >> PROB_BITS) * ((e2 >> 8) & PROB_MASK) + (e2 >> 20);
        out_q[2] = (e2 as i8) as i32;
        or_e |= e2;

        let e3 = lut[(s3 & PROB_MASK) as usize];
        s3 = (s3 >> PROB_BITS) * ((e3 >> 8) & PROB_MASK) + (e3 >> 20);
        out_q[3] = (e3 as i8) as i32;
        or_e |= e3;

        let raw64 = u64::from_le_bytes(*w8);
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
        w = &w[(n012 + n3) << 1..];

        if (or_e & LUT_SLOW_BIT) != 0 {
            decode_slow_quad_i32_inplace(out_q, br)?;
        }
    }

    let mut wp = words.len() - w.len();

    // Checked tail quads near the end of `words`.
    for out_slice in quad_iter {
        let out_q: &mut [i32; 4] = out_slice.try_into().unwrap();
        let e0 = lut[(s0 & PROB_MASK) as usize];
        s0 = (s0 >> PROB_BITS) * ((e0 >> 8) & PROB_MASK) + (e0 >> 20);
        out_q[0] = (e0 as i8) as i32;
        let mut or_e = e0;

        let e1 = lut[(s1 & PROB_MASK) as usize];
        s1 = (s1 >> PROB_BITS) * ((e1 >> 8) & PROB_MASK) + (e1 >> 20);
        out_q[1] = (e1 as i8) as i32;
        or_e |= e1;

        let e2 = lut[(s2 & PROB_MASK) as usize];
        s2 = (s2 >> PROB_BITS) * ((e2 >> 8) & PROB_MASK) + (e2 >> 20);
        out_q[2] = (e2 as i8) as i32;
        or_e |= e2;

        let e3 = lut[(s3 & PROB_MASK) as usize];
        s3 = (s3 >> PROB_BITS) * ((e3 >> 8) & PROB_MASK) + (e3 >> 20);
        out_q[3] = (e3 as i8) as i32;
        or_e |= e3;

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

        if (or_e & LUT_SLOW_BIT) != 0 {
            decode_slow_quad_i32_inplace(out_q, br)?;
        }
    }

    *st = [s0, s1, s2, s3];
    *wpos = wp;
    Ok(())
}

#[inline(never)]
fn decode_rans4_quads_bytes(
    lut: &[u32; PROB_SCALE as usize],
    words: &[u8],
    wpos: &mut usize,
    st: &mut [u32; 4],
    quads_dst: &mut [u8],
) -> Result<(), DepthError> {
    let mut quad_iter = quads_dst.chunks_exact_mut(4);
    let mut s0 = st[0];
    let mut s1 = st[1];
    let mut s2 = st[2];
    let mut s3 = st[3];
    let mut w = &words[*wpos..];

    while let Some(w8) = w.first_chunk::<8>() {
        let Some(dst_q) = quad_iter.next() else {
            break;
        };

        let e0 = lut[(s0 & PROB_MASK) as usize];
        s0 = (s0 >> PROB_BITS) * ((e0 >> 8) & PROB_MASK) + (e0 >> 20);
        dst_q[0] = e0 as u8;

        let e1 = lut[(s1 & PROB_MASK) as usize];
        s1 = (s1 >> PROB_BITS) * ((e1 >> 8) & PROB_MASK) + (e1 >> 20);
        dst_q[1] = e1 as u8;

        let e2 = lut[(s2 & PROB_MASK) as usize];
        s2 = (s2 >> PROB_BITS) * ((e2 >> 8) & PROB_MASK) + (e2 >> 20);
        dst_q[2] = e2 as u8;

        let e3 = lut[(s3 & PROB_MASK) as usize];
        s3 = (s3 >> PROB_BITS) * ((e3 >> 8) & PROB_MASK) + (e3 >> 20);
        dst_q[3] = e3 as u8;

        let raw64 = u64::from_le_bytes(*w8);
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
        w = &w[(n012 + n3) << 1..];
    }

    let mut wp = words.len() - w.len();

    for dst_q in quad_iter {
        let e0 = lut[(s0 & PROB_MASK) as usize];
        s0 = (s0 >> PROB_BITS) * ((e0 >> 8) & PROB_MASK) + (e0 >> 20);
        dst_q[0] = e0 as u8;

        let e1 = lut[(s1 & PROB_MASK) as usize];
        s1 = (s1 >> PROB_BITS) * ((e1 >> 8) & PROB_MASK) + (e1 >> 20);
        dst_q[1] = e1 as u8;

        let e2 = lut[(s2 & PROB_MASK) as usize];
        s2 = (s2 >> PROB_BITS) * ((e2 >> 8) & PROB_MASK) + (e2 >> 20);
        dst_q[2] = e2 as u8;

        let e3 = lut[(s3 & PROB_MASK) as usize];
        s3 = (s3 >> PROB_BITS) * ((e3 >> 8) & PROB_MASK) + (e3 >> 20);
        dst_q[3] = e3 as u8;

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
    }

    *st = [s0, s1, s2, s3];
    *wpos = wp;
    Ok(())
}

enum RansDecKind<'a> {
    Empty,
    Const {
        base: u32,
        nbits: u8,
        br: BitReader<'a>,
    },
    Rans4 {
        lut: &'a mut [u32; PROB_SCALE as usize],
        lut_signed: bool,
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
                lut: lut_storage,
                lut_signed: false,
                words: &input[pos..words_end],
                wpos: 0,
                st,
                br: BitReader::new(&input[words_end..total_end]),
            },
            remaining: count,
        })
    }

    /// Decode up to `dst.len()` ZigZag residuals (must be a multiple of 4 when `remaining > dst.len()`).
    #[cfg(test)]
    #[inline(never)]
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
                lut_signed,
                words,
                wpos,
                st,
                br,
            } => {
                if *lut_signed {
                    convert_lut_to_zigzag(lut);
                    *lut_signed = false;
                }
                let lut_ref: &[u32; PROB_SCALE as usize] = lut;
                let words_slice: &[u8] = words;
                let full_len = take & !3;
                let (quads_dst, tail_dst) = dst[..take].split_at_mut(full_len);
                if !quads_dst.is_empty() {
                    decode_rans4_quads_u32(lut_ref, words_slice, wpos, st, br, quads_dst)?;
                }

                let mut wp = *wpos;
                for (lane, slot) in tail_dst.iter_mut().enumerate() {
                    let e = lut_ref[(st[lane] & PROB_MASK) as usize];
                    st[lane] = (st[lane] >> PROB_BITS) * ((e >> 8) & PROB_MASK) + (e >> 20);
                    if st[lane] < RANS_L {
                        st[lane] = (st[lane] << 16) | read_word(words_slice, &mut wp)?;
                    }
                    let sym = (e & 0xFF) as usize;
                    *slot = CLASS_BASE[sym] + br.read_bits(CLASS_EXTRA_BITS[sym])?;
                }
                *wpos = wp;
                Ok(take)
            }
        }
    }

    /// Decode up to `dst.len()` signed `i32` residuals directly using a pre-unzigzagged LUT.
    #[inline(never)]
    pub(crate) fn decode_chunk_i32(&mut self, dst: &mut [i32]) -> Result<usize, DepthError> {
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
                    dst[..take].fill(zigzag_decode_u32(*base));
                } else {
                    for slot in &mut dst[..take] {
                        *slot = zigzag_decode_u32(*base + br.read_bits(*nbits)?);
                    }
                }
                Ok(take)
            }
            RansDecKind::Rans4 {
                lut,
                lut_signed,
                words,
                wpos,
                st,
                br,
            } => {
                if !*lut_signed {
                    convert_lut_to_signed(lut);
                    *lut_signed = true;
                }
                let lut_ref: &[u32; PROB_SCALE as usize] = lut;
                let words_slice: &[u8] = words;
                let full_len = take & !3;
                let (quads_dst, tail_dst) = dst[..take].split_at_mut(full_len);
                if !quads_dst.is_empty() {
                    decode_rans4_quads_i32(lut_ref, words_slice, wpos, st, br, quads_dst)?;
                }

                let mut wp = *wpos;
                for (lane, slot) in tail_dst.iter_mut().enumerate() {
                    let e = lut_ref[(st[lane] & PROB_MASK) as usize];
                    st[lane] = (st[lane] >> PROB_BITS) * ((e >> 8) & PROB_MASK) + (e >> 20);
                    if st[lane] < RANS_L {
                        st[lane] = (st[lane] << 16) | read_word(words_slice, &mut wp)?;
                    }
                    *slot = if (e & LUT_SLOW_BIT) == 0 {
                        (e as i8) as i32
                    } else {
                        let sym = (e & 0xFF) as usize;
                        zigzag_decode_u32(CLASS_BASE[sym] + br.read_bits(CLASS_EXTRA_BITS[sym])?)
                    };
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
    let mut c0 = [0u32; BYTE_ALPHABET];
    let mut c1 = [0u32; BYTE_ALPHABET];
    let mut c2 = [0u32; BYTE_ALPHABET];
    let mut c3 = [0u32; BYTE_ALPHABET];
    let full_len = bytes.len() & !3;
    for q in bytes[..full_len].chunks_exact(4) {
        c0[q[0] as usize] += 1;
        c1[q[1] as usize] += 1;
        c2[q[2] as usize] += 1;
        c3[q[3] as usize] += 1;
    }
    for &b in &bytes[full_len..] {
        c0[b as usize] += 1;
    }
    for s in 0..BYTE_ALPHABET {
        c0[s] += c1[s] + c2[s] + c3[s];
    }
    encode_syms_rans4_with_counts::<BYTE_ALPHABET>(bytes, &c0, &[], out);
}

/// Decode `count` bytes from a 4-way Recoil rANS byte stream (with branchless renorm).
#[inline(never)]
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
        return Err(DepthError::CorruptStream(
            "rANS byte stream length mismatch",
        ));
    }

    let words = &input[pos..];
    let mut wpos = 0usize;
    out.resize(count, 0);

    let full_len = count & !3;
    let (quads_dst, tail_dst) = out[..count].split_at_mut(full_len);
    if !quads_dst.is_empty() {
        decode_rans4_quads_bytes(&lut, words, &mut wpos, &mut st, quads_dst)?;
    }

    for (lane, slot) in tail_dst.iter_mut().enumerate() {
        let e = lut[(st[lane] & PROB_MASK) as usize];
        st[lane] = (st[lane] >> PROB_BITS) * ((e >> 8) & PROB_MASK) + (e >> 20);
        if st[lane] < RANS_L {
            st[lane] = (st[lane] << 16) | read_word(words, &mut wpos)?;
        }
        *slot = e as u8;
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
    use super::*;
    use alloc::vec;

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
            let e = EncSym::new(f as u16, 0);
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
                    let t = (x as u64 * e.rcp32 as u64) >> 32;
                    let q = ((x as u64 + t) >> e.shift) as u32;
                    assert_eq!(q, x / f, "f={f} x={x}");
                    let next = rans_encode_update(x, &e);
                    let expected = ((x / f) << PROB_BITS) + (x % f);
                    assert_eq!(next, expected, "next_state f={f} x={x}");
                }
            }
        }
    }

    #[test]
    fn rans_residuals_roundtrip_mixed_and_constant() {
        let mut data = Vec::new();
        for i in 0..2003u32 {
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

        // Verify pre-unzigzagged `decode_chunk_i32` matches `zigzag_decode_u32` identically.
        let expected_i32: Vec<i32> = data.iter().map(|&v| zigzag_decode_u32(v)).collect();
        let mut streamer_i32 = RansResidualDecoder::new(&enc, data.len(), &mut lut).unwrap();
        let mut streamed_i32 = Vec::new();
        let mut buf_i32 = [0i32; 128];
        loop {
            let n = streamer_i32.decode_chunk_i32(&mut buf_i32).unwrap();
            if n == 0 {
                break;
            }
            streamed_i32.extend_from_slice(&buf_i32[..n]);
        }
        streamer_i32.finish().unwrap();
        assert_eq!(streamed_i32, expected_i32);

        // Verify alternating `decode_chunk_i32` and `decode_chunk` on the same decoder.
        let mut mixed = RansResidualDecoder::new(&enc, data.len(), &mut lut).unwrap();
        let mut first = [0i32; 128];
        let n1 = mixed.decode_chunk_i32(&mut first).unwrap();
        assert_eq!(n1, 128);
        assert_eq!(&first[..], &expected_i32[..128]);
        let mut rest = vec![0u32; data.len() - 128];
        let n2 = mixed.decode_chunk(&mut rest).unwrap();
        assert_eq!(n2, data.len() - 128);
        assert_eq!(&rest[..], &data[128..]);
        mixed.finish().unwrap();

        let constant = vec![12345u32; 77];
        enc.clear();
        encode_rans_residuals(&constant, &mut enc);
        decode_rans_residuals(&enc, constant.len(), &mut dec).unwrap();
        assert_eq!(dec, constant);

        let mut const_dec = RansResidualDecoder::new(&enc, constant.len(), &mut lut).unwrap();
        let mut const_i32 = vec![0i32; constant.len()];
        assert_eq!(const_dec.decode_chunk_i32(&mut const_i32).unwrap(), 77);
        const_dec.finish().unwrap();
        assert!(const_i32.iter().all(|&x| x == zigzag_decode_u32(12345)));
    }

    #[test]
    fn rans_bytes_roundtrip_edge_lengths() {
        for &len in &[0usize, 1, 2, 3, 4, 5, 7, 15, 255, 256, 257, 1029] {
            let data: Vec<u8> = (0..len)
                .map(|i| match i % 5 {
                    0..=2 => 0xFF,
                    3 => 0x00,
                    _ => (i as u8).wrapping_mul(37),
                })
                .collect();
            let mut enc = Vec::new();
            encode_rans_bytes(&data, &mut enc);
            let mut dec = Vec::new();
            decode_rans_bytes(&enc, len, &mut dec).unwrap();
            assert_eq!(dec, data, "len={len}");
        }
    }
}
