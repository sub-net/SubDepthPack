//! 4-way interleaved entropy coder:
//! - `MODE_TANS4` (`2`): 4-way 11-bit table-driven ANS (FSE, zero `imul`, default encoder)
//! - `MODE_RANS4` (`1`): 4-way 16-bit-renorm Recoil rANS (v0.1.0 backward-compatible decoder)
//! - `MODE_CONST` (`0`): single-symbol fast path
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
const PROB_MASK_USIZE: usize = PROB_MASK as usize;
const RESIDUAL_ALPHABET: usize = 80;
const BYTE_ALPHABET: usize = 256;

const MODE_CONST: u8 = 0;
const MODE_RANS4: u8 = 1;
const MODE_TANS4: u8 = 2;

/// Canonical FSE spread step (`(TABLE_SIZE >> 1) + (TABLE_SIZE >> 3) + 3 = 1283`, coprime to 2048).
const TANS_STEP: usize = (PROB_SCALE as usize >> 1) + (PROB_SCALE as usize >> 3) + 3;

/// Flag bit (unused bit 19 of rANS LUT entry) marking `sym >= 64` in the pre-unzigzagged `i32` LUT.
/// Bits `0..8`: signed `i8` (if `sym < 64`) or raw `sym` `64..79` (if `sym >= 64`).
/// Bits `8..19`: 11-bit frequency (`(e >> 8) & PROB_MASK` ignores bit 19).
/// Bit `19`: `1` iff `sym >= 64`.
/// Bits `20..31`: 11-bit bias (`e >> 20` ignores bit 19; bit 31 is always 0).
const LUT_SLOW_BIT: u32 = 1 << 19;

/// Packed 32-bit tANS decode LUT entry layout (8 KiB L1-resident):
/// - Bits `0..8`: signed `i8` (residuals `< 64` when signed) or raw symbol (`64..79` / bytes).
/// - Bit `16`: `TANS_SLOW_BIT` (`1` iff residual `sym >= 64`).
/// - Bits `17..28`: 11-bit `new_state_base` (`0..=2047`).
/// - Bits `28..32`: 4-bit `nb_bits` (`0..=11`, extracted as `e >> 28` in 1 op with zero mask).
///
/// Since `e >> 17 == new_state_base + (nb_bits << 11)` and `nb_bits << 11` is a multiple of 2048,
/// `((e >> 17) + bits) & PROB_MASK` computes `new_state` AND proves `< 2048` in one mask!
const TANS_SLOW_BIT: u32 = 1 << 16;
const TANS_BASE_SHIFT: u32 = 17;
const TANS_NB_SHIFT: u32 = 28;

/// Branchless bit masks for `0..=11` bits (16 entries so `e >> 28` is bounds-check free).
const TANS_BIT_MASK: [u32; 16] = [
    0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 0, 0, 0, 0,
];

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
/// Kept under `#[cfg(test)]` to generate v0.1.0 `MODE_RANS4` streams for backward-compatibility tests.
#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
#[inline(always)]
fn rans_encode_update(x: u32, e: &EncSym) -> u32 {
    let x64 = x as u64;
    let t = (x64 * e.rcp32 as u64) >> 32;
    let q = ((x64 + t) >> e.shift) as u32;
    x + e.cum as u32 + q * e.inv_freq as u32
}

#[cfg(test)]
#[inline(always)]
fn rans_encode_scalar(state: &mut u32, e: &EncSym, words_rev: &mut Vec<u16>) {
    let mut x = *state;
    if x >= e.x_max {
        words_rev.push(x as u16);
        x >>= 16;
    }
    *state = rans_encode_update(x, e);
}

#[cfg(test)]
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

/// Core 4-way rANS encoder using precomputed symbol counts (kept for legacy `MODE_RANS4` tests).
#[cfg(test)]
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
    let mut words_rev: Vec<u16> = Vec::with_capacity(syms.len() / 4 + 64);

    let full_len = syms.len() & !3;
    let mut tail_i = syms.len();
    while tail_i > full_len {
        tail_i -= 1;
        let e = &table[syms[tail_i] as usize];
        rans_encode_scalar(&mut st[tail_i & 3], e, &mut words_rev);
    }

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

/// 8-byte per-symbol 11-bit tANS (FSE) encode descriptor (zero multiply, zero branches).
#[derive(Clone, Copy)]
#[repr(C)]
struct TansEncSym {
    /// `(hi_bits << 16) - split`, so `nb = (state + delta_nb_bits) >> 16` is branchless.
    delta_nb_bits: u32,
    /// `(cum - freq) & PROB_MASK`, so `state_table[(((state + 2048) >> nb) + delta_find) & 2047]`
    /// maps directly to the next state in `0..2048`.
    delta_find: u32,
}

impl TansEncSym {
    const ZERO: Self = Self {
        delta_nb_bits: 0,
        delta_find: 0,
    };
}

#[inline(never)]
fn encode_tans4_block(
    table: &[TansEncSym; 256],
    state_table: &[u16; PROB_SCALE as usize],
    block: &[u8],
    st: &mut [u32; 4],
    acc: &mut u64,
    acc_bits: &mut u32,
    block_bytes: &mut [u8; 520],
) -> usize {
    let mut s0 = st[0];
    let mut s1 = st[1];
    let mut s2 = st[2];
    let mut s3 = st[3];
    let mut a = *acc;
    let mut ab = *acc_bits & 7;
    let mut bw = 0usize;

    // Prior `ab <= 7` + 4 lanes (`<= 44` bits) => `ab <= 51 < 64`: single branchless byte-granularity
    // flush per quad (at most 6 bytes/quad * 64 quads = 384 bytes <= 512).
    for quad in block.chunks_exact(4).rev() {
        let e3 = table[quad[3] as usize];
        let nb3 = (s3 + e3.delta_nb_bits) >> 16;
        a = (a << nb3) | ((s3 & TANS_BIT_MASK[(nb3 & 15) as usize]) as u64);
        ab += nb3;
        s3 =
            state_table[((((s3 + PROB_SCALE) >> nb3) + e3.delta_find) & PROB_MASK) as usize] as u32;

        let e2 = table[quad[2] as usize];
        let nb2 = (s2 + e2.delta_nb_bits) >> 16;
        a = (a << nb2) | ((s2 & TANS_BIT_MASK[(nb2 & 15) as usize]) as u64);
        ab += nb2;
        s2 =
            state_table[((((s2 + PROB_SCALE) >> nb2) + e2.delta_find) & PROB_MASK) as usize] as u32;

        let e1 = table[quad[1] as usize];
        let nb1 = (s1 + e1.delta_nb_bits) >> 16;
        a = (a << nb1) | ((s1 & TANS_BIT_MASK[(nb1 & 15) as usize]) as u64);
        ab += nb1;
        s1 =
            state_table[((((s1 + PROB_SCALE) >> nb1) + e1.delta_find) & PROB_MASK) as usize] as u32;

        let e0 = table[quad[0] as usize];
        let nb0 = (s0 + e0.delta_nb_bits) >> 16;
        a = (a << nb0) | ((s0 & TANS_BIT_MASK[(nb0 & 15) as usize]) as u64);
        ab += nb0;
        s0 =
            state_table[((((s0 + PROB_SCALE) >> nb0) + e0.delta_find) & PROB_MASK) as usize] as u32;

        let aligned = a << (64u32.wrapping_sub(ab) & 63);
        let off = bw & 511;
        block_bytes[off..off + 8].copy_from_slice(&aligned.to_be_bytes());
        bw += (ab >> 3) as usize;
        ab &= 7;
    }

    *st = [s0, s1, s2, s3];
    *acc = a;
    *acc_bits = ab;
    bw
}

/// Core 4-way 11-bit tANS (FSE) encoder using precomputed symbol counts.
#[inline(never)]
fn encode_syms_tans4_with_counts<const ALPHA: usize>(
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

    // Canonical two-pass FSE spread so state `u` preserves `1/(u + 2048)` stationary density.
    let mut table_symbol = [0u8; PROB_SCALE as usize];
    let mut table = [TansEncSym::ZERO; 256];
    let mut sym_pos = [0u16; 256];
    let mut pos = 0usize;
    let mut cum = 0usize;
    for s in 0..ALPHA {
        let f = freqs[s] as usize;
        if f == 0 {
            continue;
        }
        let k = 31 - (f as u32).leading_zeros();
        let hi_bits = PROB_BITS - k;
        let split = ((f as u32) << hi_bits) - PROB_SCALE;
        table[s] = TansEncSym {
            delta_nb_bits: (hi_bits << 16) - split,
            delta_find: (cum.wrapping_sub(f) as u32) & PROB_MASK,
        };
        sym_pos[s] = cum as u16;
        for _ in 0..f {
            table_symbol[pos] = s as u8;
            pos = (pos + TANS_STEP) & PROB_MASK_USIZE;
        }
        cum += f;
    }

    let mut state_table = [0u16; PROB_SCALE as usize];
    for (u, &sym_u8) in table_symbol.iter().enumerate() {
        let s = sym_u8 as usize;
        let idx = sym_pos[s] as usize;
        sym_pos[s] = (idx + 1) as u16;
        state_table[idx & PROB_MASK_USIZE] = u as u16;
    }

    let mut st = [0u32; 4];
    let mut acc = 0u64;
    let mut acc_bits = 0u32;
    let mut bytes_rev: Vec<u8> = Vec::with_capacity(syms.len() / 2 + 64);

    // Encode trailing `syms.len() % 4` symbols first (highest index down to `full_len`).
    let full_len = syms.len() & !3;
    let mut tail_i = syms.len();
    while tail_i > full_len {
        tail_i -= 1;
        let lane = tail_i & 3;
        let e = table[syms[tail_i] as usize];
        let s = st[lane];
        let nb = (s + e.delta_nb_bits) >> 16;
        acc = (acc << nb) | ((s & TANS_BIT_MASK[(nb & 15) as usize]) as u64);
        acc_bits += nb;
        while acc_bits >= 8 {
            acc_bits -= 8;
            bytes_rev.push((acc >> acc_bits) as u8);
        }
        st[lane] =
            state_table[((((s + PROB_SCALE) >> nb) + e.delta_find) & PROB_MASK) as usize] as u32;
    }

    let mut block_bytes = [0u8; 520];
    for block in syms[..full_len].rchunks(256) {
        let bw = encode_tans4_block(
            &table,
            &state_table,
            block,
            &mut st,
            &mut acc,
            &mut acc_bits,
            &mut block_bytes,
        );
        bytes_rev.extend_from_slice(&block_bytes[..bw]);
    }

    let pad_bits = if acc_bits > 0 {
        let pad = 8 - acc_bits;
        let mask = (1u64 << acc_bits) - 1;
        bytes_rev.push(((acc & mask) << pad) as u8);
        pad
    } else {
        0
    };
    let stream_len = bytes_rev.len();

    out.push(MODE_TANS4);
    out.push((present - 1) as u8);
    out.push(pad_bits as u8);

    for (s, &f) in freqs.iter().enumerate() {
        if f > 0 {
            out.push(s as u8);
            write_freq_varint(out, f - 1);
        }
    }

    out.reserve(16 + stream_len + extra_bytes.len());
    out.extend_from_slice(&(stream_len as u32).to_le_bytes());
    out.extend_from_slice(&(extra_bytes.len() as u32).to_le_bytes());
    for lane_state in st {
        out.extend_from_slice(&(lane_state as u16).to_le_bytes());
    }

    // Reverse `bytes_rev` into `out` 8 bytes at a time via `swap_bytes`.
    let start = out.len();
    out.resize(start + stream_len, 0);
    let rem = stream_len & 7;
    let (head_bytes, chunk_bytes) = bytes_rev.split_at(rem);
    let (dst_chunks, dst_tail) = out[start..].split_at_mut(chunk_bytes.len());
    for (dst, src) in dst_chunks
        .chunks_exact_mut(8)
        .zip(chunk_bytes.chunks_exact(8).rev())
    {
        let v = u64::from_le_bytes(src.try_into().unwrap()).swap_bytes();
        dst.copy_from_slice(&v.to_le_bytes());
    }
    for (dst, &b) in dst_tail.iter_mut().zip(head_bytes.iter().rev()) {
        *dst = b;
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

/// Parse a `MODE_TANS4` frequency table and build the 2048-entry L1-resident decode LUT in one pass.
/// When `SIGNED_RESIDUAL` is true, pre-unzigzags `sym < 64` to signed `i8` and sets `TANS_SLOW_BIT`
/// for `sym >= 64`.
fn parse_tans4_header<const ALPHA: usize, const SIGNED_RESIDUAL: bool>(
    input: &[u8],
    pos: &mut usize,
    lut: &mut [u32; PROB_SCALE as usize],
) -> Result<(u32, usize, usize, [u32; 4]), DepthError> {
    let present_m1 = *input
        .get(*pos)
        .ok_or(DepthError::Truncated("tANS symbol count"))?;
    *pos += 1;
    let present = present_m1 as usize + 1;
    if present < 2 || present > ALPHA {
        return Err(DepthError::CorruptStream("invalid tANS symbol count"));
    }

    let flags = *input
        .get(*pos)
        .ok_or(DepthError::Truncated("tANS flags byte"))?;
    *pos += 1;
    if flags > 7 {
        return Err(DepthError::CorruptStream("invalid tANS padding flags"));
    }
    let pad_bits = flags as u32;

    let mut seen = [false; ALPHA];
    let mut freqs = [0u16; ALPHA];
    let mut sum = 0u32;
    for _ in 0..present {
        let sym = *input
            .get(*pos)
            .ok_or(DepthError::Truncated("tANS symbol id"))? as usize;
        *pos += 1;
        if sym >= ALPHA || seen[sym] {
            return Err(DepthError::CorruptStream(
                "invalid or duplicate tANS symbol",
            ));
        }
        seen[sym] = true;
        let f = read_freq_varint(input, pos)? as u32 + 1;
        if f == 0 || f >= PROB_SCALE {
            return Err(DepthError::CorruptStream("invalid tANS frequency"));
        }
        freqs[sym] = f as u16;
        sum += f;
    }
    if sum != PROB_SCALE {
        return Err(DepthError::CorruptStream(
            "tANS frequency table does not sum to PROB_SCALE",
        ));
    }

    // Canonical two-pass FSE spread + linear decode LUT construction (< 2 us).
    let mut table_symbol = [0u8; PROB_SCALE as usize];
    let mut sym_next = [0u16; 256];
    let mut sym_packed = [0u32; 256];
    let mut slot = 0usize;
    for (s, &freq) in freqs.iter().enumerate() {
        let f = freq as usize;
        if f == 0 {
            continue;
        }
        sym_next[s] = freq;
        sym_packed[s] = if SIGNED_RESIDUAL {
            if s < 64 {
                (zigzag_decode_u32(s as u32) as i8 as u8) as u32
            } else {
                (s as u32) | TANS_SLOW_BIT
            }
        } else {
            s as u32
        };
        for _ in 0..f {
            table_symbol[slot] = s as u8;
            slot = (slot + TANS_STEP) & PROB_MASK_USIZE;
        }
    }

    for (dst, &sym_u8) in lut.iter_mut().zip(table_symbol.iter()) {
        let s = sym_u8 as usize;
        let x = sym_next[s] as u32;
        sym_next[s] = (x + 1) as u16;
        let nb = x.leading_zeros() - (31 - PROB_BITS);
        let base = (x << nb) - PROB_SCALE;
        *dst = sym_packed[s] | (nb << TANS_NB_SHIFT) | (base << TANS_BASE_SHIFT);
    }

    if *pos + 16 > input.len() {
        return Err(DepthError::Truncated("tANS stream header"));
    }
    let stream_len = u32::from_le_bytes(input[*pos..*pos + 4].try_into().unwrap()) as usize;
    let extra_len = u32::from_le_bytes(input[*pos + 4..*pos + 8].try_into().unwrap()) as usize;
    *pos += 8;

    let mut st = [0u32; 4];
    for s in &mut st {
        let v = u16::from_le_bytes(input[*pos..*pos + 2].try_into().unwrap()) as u32;
        *pos += 2;
        if v >= PROB_SCALE {
            return Err(DepthError::CorruptStream("initial tANS state out of range"));
        }
        *s = v;
    }

    Ok((pad_bits, stream_len, extra_len, st))
}

#[cold]
#[inline(never)]
fn convert_tans_lut_to_signed(lut: &mut [u32; PROB_SCALE as usize]) {
    for entry in lut.iter_mut() {
        let e = *entry;
        if (e & TANS_SLOW_BIT) == 0 {
            let signed_byte = (zigzag_decode_u32(e & 0xFF) as i8 as u8) as u32;
            *entry = (e & !0xFF) | signed_byte;
        }
    }
}

#[cold]
#[inline(never)]
#[cfg(test)]
fn convert_tans_lut_to_zigzag(lut: &mut [u32; PROB_SCALE as usize]) {
    for entry in lut.iter_mut() {
        let e = *entry;
        if (e & TANS_SLOW_BIT) == 0 {
            let zz = zigzag_encode_i32((e as i8) as i32);
            *entry = (e & !0xFF) | zz;
        }
    }
}

#[inline(always)]
fn tans_read_bits_checked(
    stream: &[u8],
    wpos: &mut usize,
    bit_off: &mut u32,
    nb: u32,
) -> Result<u32, DepthError> {
    if nb == 0 {
        return Ok(0);
    }
    let rem_bytes = stream.len() - *wpos;
    let total_bits = *bit_off + nb;
    let need_bytes = total_bits.div_ceil(8) as usize;
    if need_bytes > rem_bytes {
        return Err(DepthError::Truncated("tANS bitstream"));
    }
    let mut raw = 0u32;
    for i in 0..need_bytes {
        raw |= (stream[*wpos + i] as u32) << (i * 8);
    }
    let val = (raw >> *bit_off) & ((1u32 << nb) - 1);
    *wpos += (total_bits >> 3) as usize;
    *bit_off = total_bits & 7;
    Ok(val)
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

    encode_syms_tans4_with_counts::<RESIDUAL_ALPHABET>(&syms, &c0, &extra_bytes, out);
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

#[cfg(test)]
#[inline(never)]
fn decode_tans4_quads_u32(
    lut: &[u32; PROB_SCALE as usize],
    stream: &[u8],
    wpos: &mut usize,
    bit_off: &mut u32,
    st: &mut [u32; 4],
    br: &mut BitReader<'_>,
    quads_dst: &mut [u32],
) -> Result<(), DepthError> {
    let mut quad_iter = quads_dst.chunks_exact_mut(4);
    let mut s0 = st[0];
    let mut s1 = st[1];
    let mut s2 = st[2];
    let mut s3 = st[3];
    let mut bo = *bit_off & 7;
    let mut w = &stream[*wpos..];

    while let Some(w8) = w.first_chunk::<8>() {
        let Some(out_slice) = quad_iter.next() else {
            break;
        };
        let out_q: &mut [u32; 4] = out_slice.try_into().unwrap();
        let mut raw = u64::from_le_bytes(*w8) >> bo;

        let e0 = lut[(s0 & PROB_MASK) as usize];
        let nb0 = e0 >> TANS_NB_SHIFT;
        s0 = ((e0 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb0 as usize])) & PROB_MASK;
        raw >>= nb0;
        bo += nb0;
        out_q[0] = e0 & 0xFF;

        let e1 = lut[(s1 & PROB_MASK) as usize];
        let nb1 = e1 >> TANS_NB_SHIFT;
        s1 = ((e1 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb1 as usize])) & PROB_MASK;
        raw >>= nb1;
        bo += nb1;
        out_q[1] = e1 & 0xFF;

        let e2 = lut[(s2 & PROB_MASK) as usize];
        let nb2 = e2 >> TANS_NB_SHIFT;
        s2 = ((e2 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb2 as usize])) & PROB_MASK;
        raw >>= nb2;
        bo += nb2;
        out_q[2] = e2 & 0xFF;

        let e3 = lut[(s3 & PROB_MASK) as usize];
        let nb3 = e3 >> TANS_NB_SHIFT;
        s3 = ((e3 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb3 as usize])) & PROB_MASK;
        bo += nb3;
        out_q[3] = e3 & 0xFF;

        w = &w[(bo >> 3) as usize..];
        bo &= 7;

        if ((e0 | e1 | e2 | e3) & TANS_SLOW_BIT) != 0 {
            decode_slow_quad_u32_inplace(out_q, br)?;
        }
    }

    let mut wp = stream.len() - w.len();

    for out_slice in quad_iter {
        let out_q: &mut [u32; 4] = out_slice.try_into().unwrap();
        let e0 = lut[(s0 & PROB_MASK) as usize];
        let e1 = lut[(s1 & PROB_MASK) as usize];
        let e2 = lut[(s2 & PROB_MASK) as usize];
        let e3 = lut[(s3 & PROB_MASK) as usize];

        out_q[0] = e0 & 0xFF;
        out_q[1] = e1 & 0xFF;
        out_q[2] = e2 & 0xFF;
        out_q[3] = e3 & 0xFF;

        let b0 = tans_read_bits_checked(stream, &mut wp, &mut bo, e0 >> TANS_NB_SHIFT)?;
        let b1 = tans_read_bits_checked(stream, &mut wp, &mut bo, e1 >> TANS_NB_SHIFT)?;
        let b2 = tans_read_bits_checked(stream, &mut wp, &mut bo, e2 >> TANS_NB_SHIFT)?;
        let b3 = tans_read_bits_checked(stream, &mut wp, &mut bo, e3 >> TANS_NB_SHIFT)?;

        s0 = ((e0 >> TANS_BASE_SHIFT) + b0) & PROB_MASK;
        s1 = ((e1 >> TANS_BASE_SHIFT) + b1) & PROB_MASK;
        s2 = ((e2 >> TANS_BASE_SHIFT) + b2) & PROB_MASK;
        s3 = ((e3 >> TANS_BASE_SHIFT) + b3) & PROB_MASK;

        if ((e0 | e1 | e2 | e3) & TANS_SLOW_BIT) != 0 {
            decode_slow_quad_u32_inplace(out_q, br)?;
        }
    }

    *st = [s0, s1, s2, s3];
    *wpos = wp;
    *bit_off = bo;
    Ok(())
}

#[inline(never)]
fn decode_tans4_fast_run_i32(
    lut: &[u32; PROB_SCALE as usize],
    stream: &[u8],
    wpos: &mut usize,
    bit_off: &mut u32,
    st: &mut [u32; 4],
    quads_dst: &mut [i32],
) -> (usize, bool) {
    let mut s0 = (st[0] & PROB_MASK) as usize;
    let mut s1 = (st[1] & PROB_MASK) as usize;
    let mut s2 = (st[2] & PROB_MASK) as usize;
    let mut s3 = (st[3] & PROB_MASK) as usize;
    let mut bo = *bit_off & 7;
    let mut w = &stream[*wpos..];
    let mut iter = quads_dst.chunks_exact_mut(4);
    let total_quads = iter.len();
    let mut hit_slow = false;

    // Zero-call, zero-Result inner loop: `e >> 28` gives `nb` in 1 op, and
    // `((e >> 17) + b) & PROB_MASK` computes the next state AND proves `< 2048` in 1 mask.
    while let Some(w8) = w.first_chunk::<8>() {
        let Some(out_slice) = iter.next() else {
            break;
        };
        let out_q: &mut [i32; 4] = out_slice.try_into().unwrap();
        let mut raw = u64::from_le_bytes(*w8) >> bo;

        let e0 = lut[s0];
        let nb0 = e0 >> TANS_NB_SHIFT;
        s0 = (((e0 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb0 as usize])) & PROB_MASK)
            as usize;
        raw >>= nb0;
        bo += nb0;
        out_q[0] = (e0 as i8) as i32;

        let e1 = lut[s1];
        let nb1 = e1 >> TANS_NB_SHIFT;
        s1 = (((e1 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb1 as usize])) & PROB_MASK)
            as usize;
        raw >>= nb1;
        bo += nb1;
        out_q[1] = (e1 as i8) as i32;

        let e2 = lut[s2];
        let nb2 = e2 >> TANS_NB_SHIFT;
        s2 = (((e2 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb2 as usize])) & PROB_MASK)
            as usize;
        raw >>= nb2;
        bo += nb2;
        out_q[2] = (e2 as i8) as i32;

        let e3 = lut[s3];
        let nb3 = e3 >> TANS_NB_SHIFT;
        s3 = (((e3 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb3 as usize])) & PROB_MASK)
            as usize;
        bo += nb3;
        out_q[3] = (e3 as i8) as i32;

        w = &w[(bo >> 3) as usize..];
        bo &= 7;

        if ((e0 | e1 | e2 | e3) & TANS_SLOW_BIT) != 0 {
            hit_slow = true;
            break;
        }
    }

    *st = [s0 as u32, s1 as u32, s2 as u32, s3 as u32];
    *wpos = stream.len() - w.len();
    *bit_off = bo;
    ((total_quads - iter.len()) << 2, hit_slow)
}

#[inline(never)]
fn decode_tans4_quads_i32(
    lut: &[u32; PROB_SCALE as usize],
    stream: &[u8],
    wpos: &mut usize,
    bit_off: &mut u32,
    st: &mut [u32; 4],
    br: &mut BitReader<'_>,
    quads_dst: &mut [i32],
) -> Result<(), DepthError> {
    let mut done = 0usize;
    let total_len = quads_dst.len() & !3;
    while done < total_len {
        let (n, hit_slow) =
            decode_tans4_fast_run_i32(lut, stream, wpos, bit_off, st, &mut quads_dst[done..]);
        done += n;
        if hit_slow {
            let out_q: &mut [i32; 4] = (&mut quads_dst[done - 4..done]).try_into().unwrap();
            decode_slow_quad_i32_inplace(out_q, br)?;
        } else {
            break;
        }
    }

    if done == total_len {
        return Ok(());
    }

    let mut s0 = st[0];
    let mut s1 = st[1];
    let mut s2 = st[2];
    let mut s3 = st[3];
    let mut wp = *wpos;
    let mut bo = *bit_off & 7;

    for out_slice in quads_dst[done..total_len].chunks_exact_mut(4) {
        let out_q: &mut [i32; 4] = out_slice.try_into().unwrap();
        let e0 = lut[(s0 & PROB_MASK) as usize];
        let e1 = lut[(s1 & PROB_MASK) as usize];
        let e2 = lut[(s2 & PROB_MASK) as usize];
        let e3 = lut[(s3 & PROB_MASK) as usize];

        out_q[0] = (e0 as i8) as i32;
        out_q[1] = (e1 as i8) as i32;
        out_q[2] = (e2 as i8) as i32;
        out_q[3] = (e3 as i8) as i32;

        let b0 = tans_read_bits_checked(stream, &mut wp, &mut bo, e0 >> TANS_NB_SHIFT)?;
        let b1 = tans_read_bits_checked(stream, &mut wp, &mut bo, e1 >> TANS_NB_SHIFT)?;
        let b2 = tans_read_bits_checked(stream, &mut wp, &mut bo, e2 >> TANS_NB_SHIFT)?;
        let b3 = tans_read_bits_checked(stream, &mut wp, &mut bo, e3 >> TANS_NB_SHIFT)?;

        s0 = ((e0 >> TANS_BASE_SHIFT) + b0) & PROB_MASK;
        s1 = ((e1 >> TANS_BASE_SHIFT) + b1) & PROB_MASK;
        s2 = ((e2 >> TANS_BASE_SHIFT) + b2) & PROB_MASK;
        s3 = ((e3 >> TANS_BASE_SHIFT) + b3) & PROB_MASK;

        if ((e0 | e1 | e2 | e3) & TANS_SLOW_BIT) != 0 {
            decode_slow_quad_i32_inplace(out_q, br)?;
        }
    }

    *st = [s0, s1, s2, s3];
    *wpos = wp;
    *bit_off = bo;
    Ok(())
}

#[inline(never)]
fn decode_tans4_quads_bytes(
    lut: &[u32; PROB_SCALE as usize],
    stream: &[u8],
    wpos: &mut usize,
    bit_off: &mut u32,
    st: &mut [u32; 4],
    quads_dst: &mut [u8],
) -> Result<(), DepthError> {
    let mut quad_iter = quads_dst.chunks_exact_mut(4);
    let mut s0 = (st[0] & PROB_MASK) as usize;
    let mut s1 = (st[1] & PROB_MASK) as usize;
    let mut s2 = (st[2] & PROB_MASK) as usize;
    let mut s3 = (st[3] & PROB_MASK) as usize;
    let mut bo = *bit_off & 7;
    let mut w = &stream[*wpos..];

    while let Some(w8) = w.first_chunk::<8>() {
        let Some(dst_q) = quad_iter.next() else {
            break;
        };
        let mut raw = u64::from_le_bytes(*w8) >> bo;

        let e0 = lut[s0];
        let nb0 = e0 >> TANS_NB_SHIFT;
        s0 = (((e0 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb0 as usize])) & PROB_MASK)
            as usize;
        raw >>= nb0;
        bo += nb0;
        dst_q[0] = e0 as u8;

        let e1 = lut[s1];
        let nb1 = e1 >> TANS_NB_SHIFT;
        s1 = (((e1 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb1 as usize])) & PROB_MASK)
            as usize;
        raw >>= nb1;
        bo += nb1;
        dst_q[1] = e1 as u8;

        let e2 = lut[s2];
        let nb2 = e2 >> TANS_NB_SHIFT;
        s2 = (((e2 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb2 as usize])) & PROB_MASK)
            as usize;
        raw >>= nb2;
        bo += nb2;
        dst_q[2] = e2 as u8;

        let e3 = lut[s3];
        let nb3 = e3 >> TANS_NB_SHIFT;
        s3 = (((e3 >> TANS_BASE_SHIFT) + ((raw as u32) & TANS_BIT_MASK[nb3 as usize])) & PROB_MASK)
            as usize;
        bo += nb3;
        dst_q[3] = e3 as u8;

        w = &w[(bo >> 3) as usize..];
        bo &= 7;
    }

    let mut wp = stream.len() - w.len();
    let mut s0 = s0 as u32;
    let mut s1 = s1 as u32;
    let mut s2 = s2 as u32;
    let mut s3 = s3 as u32;

    for dst_q in quad_iter {
        let e0 = lut[(s0 & PROB_MASK) as usize];
        let e1 = lut[(s1 & PROB_MASK) as usize];
        let e2 = lut[(s2 & PROB_MASK) as usize];
        let e3 = lut[(s3 & PROB_MASK) as usize];

        dst_q[0] = e0 as u8;
        dst_q[1] = e1 as u8;
        dst_q[2] = e2 as u8;
        dst_q[3] = e3 as u8;

        let b0 = tans_read_bits_checked(stream, &mut wp, &mut bo, e0 >> TANS_NB_SHIFT)?;
        let b1 = tans_read_bits_checked(stream, &mut wp, &mut bo, e1 >> TANS_NB_SHIFT)?;
        let b2 = tans_read_bits_checked(stream, &mut wp, &mut bo, e2 >> TANS_NB_SHIFT)?;
        let b3 = tans_read_bits_checked(stream, &mut wp, &mut bo, e3 >> TANS_NB_SHIFT)?;

        s0 = ((e0 >> TANS_BASE_SHIFT) + b0) & PROB_MASK;
        s1 = ((e1 >> TANS_BASE_SHIFT) + b1) & PROB_MASK;
        s2 = ((e2 >> TANS_BASE_SHIFT) + b2) & PROB_MASK;
        s3 = ((e3 >> TANS_BASE_SHIFT) + b3) & PROB_MASK;
    }

    *st = [s0, s1, s2, s3];
    *wpos = wp;
    *bit_off = bo;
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
    Tans4 {
        lut: &'a mut [u32; PROB_SCALE as usize],
        lut_signed: bool,
        stream: &'a [u8],
        wpos: usize,
        bit_off: u32,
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

        if mode == MODE_TANS4 {
            let (pad_bits, stream_len, extra_len, st) =
                parse_tans4_header::<RESIDUAL_ALPHABET, true>(input, &mut pos, lut_storage)?;
            let stream_end = pos
                .checked_add(stream_len)
                .ok_or(DepthError::CorruptStream("tANS stream length overflow"))?;
            let total_end = stream_end
                .checked_add(extra_len)
                .ok_or(DepthError::CorruptStream("tANS stream length overflow"))?;
            if total_end != input.len() {
                return Err(DepthError::CorruptStream("tANS payload length mismatch"));
            }
            let stream = &input[pos..stream_end];
            if pad_bits > 0 {
                let first = *stream
                    .first()
                    .ok_or(DepthError::CorruptStream("tANS padding on empty stream"))?;
                if (first & ((1u8 << pad_bits) - 1)) != 0 {
                    return Err(DepthError::CorruptStream(
                        "nonzero padding bits in tANS stream",
                    ));
                }
            }
            return Ok(Self {
                kind: RansDecKind::Tans4 {
                    lut: lut_storage,
                    lut_signed: true,
                    stream,
                    wpos: 0,
                    bit_off: pad_bits,
                    st,
                    br: BitReader::new(&input[stream_end..total_end]),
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
            RansDecKind::Tans4 {
                lut,
                lut_signed,
                stream,
                wpos,
                bit_off,
                st,
                br,
            } => {
                if *lut_signed {
                    convert_tans_lut_to_zigzag(lut);
                    *lut_signed = false;
                }
                let lut_ref: &[u32; PROB_SCALE as usize] = lut;
                let stream_slice: &[u8] = stream;
                let full_len = take & !3;
                let (quads_dst, tail_dst) = dst[..take].split_at_mut(full_len);
                if !quads_dst.is_empty() {
                    decode_tans4_quads_u32(
                        lut_ref,
                        stream_slice,
                        wpos,
                        bit_off,
                        st,
                        br,
                        quads_dst,
                    )?;
                }

                let mut wp = *wpos;
                let mut bo = *bit_off;
                for (lane, slot) in tail_dst.iter_mut().enumerate() {
                    let e = lut_ref[(st[lane] & PROB_MASK) as usize];
                    let b =
                        tans_read_bits_checked(stream_slice, &mut wp, &mut bo, e >> TANS_NB_SHIFT)?;
                    st[lane] = ((e >> TANS_BASE_SHIFT) + b) & PROB_MASK;
                    let sym = (e & 0xFF) as usize;
                    *slot = CLASS_BASE[sym] + br.read_bits(CLASS_EXTRA_BITS[sym])?;
                }
                *wpos = wp;
                *bit_off = bo;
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
            RansDecKind::Tans4 {
                lut,
                lut_signed,
                stream,
                wpos,
                bit_off,
                st,
                br,
            } => {
                if !*lut_signed {
                    convert_tans_lut_to_signed(lut);
                    *lut_signed = true;
                }
                let lut_ref: &[u32; PROB_SCALE as usize] = lut;
                let stream_slice: &[u8] = stream;
                let full_len = take & !3;
                let (quads_dst, tail_dst) = dst[..take].split_at_mut(full_len);
                if !quads_dst.is_empty() {
                    decode_tans4_quads_i32(
                        lut_ref,
                        stream_slice,
                        wpos,
                        bit_off,
                        st,
                        br,
                        quads_dst,
                    )?;
                }

                let mut wp = *wpos;
                let mut bo = *bit_off;
                for (lane, slot) in tail_dst.iter_mut().enumerate() {
                    let e = lut_ref[(st[lane] & PROB_MASK) as usize];
                    let b =
                        tans_read_bits_checked(stream_slice, &mut wp, &mut bo, e >> TANS_NB_SHIFT)?;
                    st[lane] = ((e >> TANS_BASE_SHIFT) + b) & PROB_MASK;
                    *slot = if (e & TANS_SLOW_BIT) == 0 {
                        (e as i8) as i32
                    } else {
                        let sym = (e & 0xFF) as usize;
                        zigzag_decode_u32(CLASS_BASE[sym] + br.read_bits(CLASS_EXTRA_BITS[sym])?)
                    };
                }
                *wpos = wp;
                *bit_off = bo;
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
            RansDecKind::Tans4 {
                stream,
                wpos,
                bit_off,
                st,
                br,
                ..
            } => {
                if wpos != stream.len() || bit_off != 0 {
                    return Err(DepthError::CorruptStream("trailing tANS bitstream data"));
                }
                if st != [0; 4] {
                    return Err(DepthError::CorruptStream(
                        "tANS final state verification failed",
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
    encode_syms_tans4_with_counts::<BYTE_ALPHABET>(bytes, &c0, &[], out);
}

/// Decode `count` bytes from a 4-way tANS or Recoil rANS byte stream.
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

    if mode == MODE_TANS4 {
        let mut lut = [0u32; PROB_SCALE as usize];
        let (pad_bits, stream_len, extra_len, mut st) =
            parse_tans4_header::<BYTE_ALPHABET, false>(input, &mut pos, &mut lut)?;
        if extra_len != 0 {
            return Err(DepthError::CorruptStream(
                "unexpected extra bytes in tANS byte stream",
            ));
        }
        if pos.checked_add(stream_len) != Some(input.len()) {
            return Err(DepthError::CorruptStream(
                "tANS byte stream length mismatch",
            ));
        }
        let stream = &input[pos..];
        if pad_bits > 0 {
            let first = *stream
                .first()
                .ok_or(DepthError::CorruptStream("tANS padding on empty stream"))?;
            if (first & ((1u8 << pad_bits) - 1)) != 0 {
                return Err(DepthError::CorruptStream(
                    "nonzero padding bits in tANS byte stream",
                ));
            }
        }

        let mut wpos = 0usize;
        let mut bit_off = pad_bits;
        out.resize(count, 0);

        let full_len = count & !3;
        let (quads_dst, tail_dst) = out[..count].split_at_mut(full_len);
        if !quads_dst.is_empty() {
            decode_tans4_quads_bytes(&lut, stream, &mut wpos, &mut bit_off, &mut st, quads_dst)?;
        }

        for (lane, slot) in tail_dst.iter_mut().enumerate() {
            let e = lut[(st[lane] & PROB_MASK) as usize];
            let b = tans_read_bits_checked(stream, &mut wpos, &mut bit_off, e >> TANS_NB_SHIFT)?;
            st[lane] = ((e >> TANS_BASE_SHIFT) + b) & PROB_MASK;
            *slot = e as u8;
        }

        if wpos != stream.len() || bit_off != 0 {
            return Err(DepthError::CorruptStream("trailing tANS byte stream data"));
        }
        if st != [0; 4] {
            return Err(DepthError::CorruptStream(
                "tANS byte final state verification failed",
            ));
        }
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
        for &len in &[
            0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 64, 255, 256, 257, 1029, 2000,
        ] {
            let data: Vec<u8> = (0..len)
                .map(|i| match i % 5 {
                    0..=2 => 0xFF,
                    3 => 0x00,
                    _ => (i as u8).wrapping_mul(37),
                })
                .collect();
            let mut enc = Vec::new();
            encode_rans_bytes(&data, &mut enc);
            if len >= 4 {
                assert_eq!(enc[0], MODE_TANS4, "len={len}");
            } else if len >= 1 {
                assert_eq!(enc[0], MODE_CONST, "len={len}");
            }
            let mut dec = Vec::new();
            decode_rans_bytes(&enc, len, &mut dec).unwrap();
            assert_eq!(dec, data, "len={len}");
        }

        // Skewed byte stream (>95% 0xFF -> freq > 1024 -> nb_bits == 0 transitions)
        let mut skewed = vec![0xFFu8; 1027];
        for i in (0..skewed.len()).step_by(37) {
            skewed[i] = (i & 0xFF) as u8;
        }
        let mut enc = Vec::new();
        encode_rans_bytes(&skewed, &mut enc);
        assert_eq!(enc[0], MODE_TANS4);
        let mut dec = Vec::new();
        decode_rans_bytes(&enc, skewed.len(), &mut dec).unwrap();
        assert_eq!(dec, skewed);

        // Uniform all-256-symbol byte stream
        let uniform: Vec<u8> = (0..2048).map(|i| (i & 0xFF) as u8).collect();
        enc.clear();
        encode_rans_bytes(&uniform, &mut enc);
        assert_eq!(enc[0], MODE_TANS4);
        decode_rans_bytes(&enc, uniform.len(), &mut dec).unwrap();
        assert_eq!(dec, uniform);

        // Single-byte constant stream emits MODE_CONST
        let constant = vec![0xA5u8; 313];
        enc.clear();
        encode_rans_bytes(&constant, &mut enc);
        assert_eq!(enc[0], MODE_CONST);
        decode_rans_bytes(&enc, constant.len(), &mut dec).unwrap();
        assert_eq!(dec, constant);
    }

    #[test]
    fn tans4_residuals_roundtrip_distributions_and_edges() {
        let mut lut = [0u32; RANS_LUT_LEN];
        let mut enc = Vec::new();
        let mut dec_u32 = Vec::new();

        // 1. Edge lengths 1..=2000 (mixed small + slow + extreme 131070)
        for &len in &[
            1usize, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255,
            256, 257, 511, 512, 513, 1023, 1024, 1025, 1999, 2000,
        ] {
            let data: Vec<u32> = (0..len)
                .map(|i| match i % 11 {
                    0..=5 => (i % 5) as u32,
                    6 => 63,
                    7 => 64 + ((i * 7) % 1900) as u32,
                    8 => 2048 + ((i * 97) % 60_000) as u32,
                    9 => 131_070,
                    _ => 0,
                })
                .collect();
            enc.clear();
            encode_rans_residuals(&data, &mut enc);
            if len == 1 {
                assert_eq!(enc[0], MODE_CONST);
            } else {
                assert_eq!(enc[0], MODE_TANS4, "len={len}");
            }
            decode_rans_residuals(&enc, len, &mut dec_u32).unwrap();
            assert_eq!(dec_u32, data, "u32 roundtrip len={len}");

            let expected_i32: Vec<i32> = data.iter().map(|&v| zigzag_decode_u32(v)).collect();
            let mut dec = RansResidualDecoder::new(&enc, len, &mut lut).unwrap();
            let mut got_i32 = Vec::with_capacity(len);
            let mut chunk = [0i32; 128];
            loop {
                let n = dec.decode_chunk_i32(&mut chunk).unwrap();
                if n == 0 {
                    break;
                }
                got_i32.extend_from_slice(&chunk[..n]);
            }
            dec.finish().unwrap();
            assert_eq!(got_i32, expected_i32, "i32 roundtrip len={len}");
        }

        // 2. Heavily skewed (freq > 1024 -> nb_bits == 0 AND freq == 1 -> nb_bits == 11 in same table!)
        let mut ultra_skewed = vec![0u32; 2048];
        ultra_skewed[0] = 131_070;
        ultra_skewed[1023] = 1;
        enc.clear();
        encode_rans_residuals(&ultra_skewed, &mut enc);
        assert_eq!(enc[0], MODE_TANS4);
        decode_rans_residuals(&enc, ultra_skewed.len(), &mut dec_u32).unwrap();
        assert_eq!(dec_u32, ultra_skewed);

        let mut dec = RansResidualDecoder::new(&enc, ultra_skewed.len(), &mut lut).unwrap();
        let mut got_i32 = vec![0i32; ultra_skewed.len()];
        assert_eq!(
            dec.decode_chunk_i32(&mut got_i32).unwrap(),
            ultra_skewed.len()
        );
        dec.finish().unwrap();
        let expected_i32: Vec<i32> = ultra_skewed.iter().map(|&v| zigzag_decode_u32(v)).collect();
        assert_eq!(got_i32, expected_i32);

        // 3. Uniform across all 80 residual classes including extreme 131070
        let mut uniform = Vec::with_capacity(1600);
        for rep in 0..20u32 {
            for cls in 0..RESIDUAL_ALPHABET {
                let base = CLASS_BASE[cls];
                let eb = CLASS_EXTRA_BITS[cls];
                let extra = if eb == 0 {
                    0
                } else {
                    (rep * 131) & ((1u32 << eb) - 1)
                };
                uniform.push((base + extra).min(131_070));
            }
        }
        enc.clear();
        encode_rans_residuals(&uniform, &mut enc);
        assert_eq!(enc[0], MODE_TANS4);
        decode_rans_residuals(&enc, uniform.len(), &mut dec_u32).unwrap();
        assert_eq!(dec_u32, uniform);

        // 4. Constant streams (fast class and slow extreme 131070 class)
        for &val in &[0u32, 63, 64, 131_070] {
            let constant = vec![val; 133];
            enc.clear();
            encode_rans_residuals(&constant, &mut enc);
            assert_eq!(enc[0], MODE_CONST);
            decode_rans_residuals(&enc, constant.len(), &mut dec_u32).unwrap();
            assert_eq!(dec_u32, constant);
        }
    }

    #[test]
    fn legacy_rans4_decode_compatibility() {
        // Construct legacy v0.1.0 MODE_RANS4 residual stream and verify both u32 and i32 decode.
        let mut data = Vec::with_capacity(1029);
        for i in 0..1029u32 {
            let v = match i % 9 {
                0..=4 => i % 6,
                5 => 63,
                6 => 64 + (i % 400),
                7 => 4096 + (i * 19) % 10_000,
                _ => 131_070,
            };
            data.push(v);
        }
        let mut syms = vec![0u8; data.len()];
        let mut extra = Vec::new();
        let mut bit_buf = 0u64;
        let mut bit_cnt = 0u32;
        let mut counts = [0u32; RESIDUAL_ALPHABET];
        classify_slow_quad(
            &data,
            &mut syms,
            &mut counts,
            &mut bit_buf,
            &mut bit_cnt,
            &mut extra,
        );
        if bit_cnt > 0 {
            extra.push((bit_buf & 0xFF) as u8);
        }

        let mut legacy_res = Vec::new();
        encode_syms_rans4_with_counts::<RESIDUAL_ALPHABET>(&syms, &counts, &extra, &mut legacy_res);
        assert_eq!(legacy_res[0], MODE_RANS4);

        let mut dec_u32 = Vec::new();
        decode_rans_residuals(&legacy_res, data.len(), &mut dec_u32).unwrap();
        assert_eq!(dec_u32, data);

        let expected_i32: Vec<i32> = data.iter().map(|&v| zigzag_decode_u32(v)).collect();
        let mut lut = [0u32; RANS_LUT_LEN];
        let mut dec = RansResidualDecoder::new(&legacy_res, data.len(), &mut lut).unwrap();
        let mut got_i32 = Vec::new();
        let mut buf = [0i32; 128];
        loop {
            let n = dec.decode_chunk_i32(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            got_i32.extend_from_slice(&buf[..n]);
        }
        dec.finish().unwrap();
        assert_eq!(got_i32, expected_i32);

        // Construct legacy v0.1.0 MODE_RANS4 byte stream and verify decode_rans_bytes.
        let bytes: Vec<u8> = (0..517)
            .map(|i| if i % 4 == 0 { 0x00 } else { (i * 29) as u8 })
            .collect();
        let mut bcounts = [0u32; BYTE_ALPHABET];
        for &b in &bytes {
            bcounts[b as usize] += 1;
        }
        let mut legacy_bytes = Vec::new();
        encode_syms_rans4_with_counts::<BYTE_ALPHABET>(&bytes, &bcounts, &[], &mut legacy_bytes);
        assert_eq!(legacy_bytes[0], MODE_RANS4);
        let mut dec_bytes = Vec::new();
        decode_rans_bytes(&legacy_bytes, bytes.len(), &mut dec_bytes).unwrap();
        assert_eq!(dec_bytes, bytes);
    }

    #[test]
    fn tans4_adversarial_corrupt_and_truncated_streams() {
        let mut lut = [0u32; RANS_LUT_LEN];

        // Helper: decode full residual stream with decode_chunk_i32 + finish.
        let try_dec_res =
            |buf: &[u8], count: usize, lut: &mut [u32; RANS_LUT_LEN]| -> Result<(), DepthError> {
                let mut dec = RansResidualDecoder::new(buf, count, lut)?;
                let mut tmp = [0i32; 64];
                let mut rem = count;
                while rem > 0 {
                    let n = dec.decode_chunk_i32(&mut tmp)?;
                    if n == 0 {
                        break;
                    }
                    rem -= n;
                }
                dec.finish()
            };

        // Valid residual stream for mutation tests
        let data: Vec<u32> = (0..131u32)
            .map(|i| if i % 7 == 0 { 100 + i * 3 } else { i % 9 })
            .collect();
        let mut enc_res = Vec::new();
        encode_rans_residuals(&data, &mut enc_res);
        assert_eq!(enc_res[0], MODE_TANS4);

        // Every strict prefix truncation must cleanly return Err (never panic).
        for cut in 0..enc_res.len() {
            assert!(
                try_dec_res(&enc_res[..cut], data.len(), &mut lut).is_err(),
                "expected Err on truncated residual stream cut={cut}/{}",
                enc_res.len()
            );
        }

        // Trailing garbage byte
        let mut with_trail = enc_res.clone();
        with_trail.push(0);
        assert!(try_dec_res(&with_trail, data.len(), &mut lut).is_err());

        // Unknown mode byte
        let mut bad_mode = enc_res.clone();
        bad_mode[0] = 3;
        assert!(try_dec_res(&bad_mode, data.len(), &mut lut).is_err());

        // Invalid padding flags (> 7)
        let mut bad_flags = enc_res.clone();
        bad_flags[2] = 8;
        assert!(try_dec_res(&bad_flags, data.len(), &mut lut).is_err());

        // Nonzero padding bits when pad_bits > 0: craft a stream with pad_bits = 1..7 and flip LSB
        let mut found_pad = false;
        for len in 5..30usize {
            let sample: Vec<u32> = (0..len as u32).map(|i| i % 5).collect();
            let mut s = Vec::new();
            encode_rans_residuals(&sample, &mut s);
            if s[0] == MODE_TANS4 && s[2] > 0 {
                // Locate stream start (skip mode, present_m1, flags, freq table, 16-byte header)
                let present = s[1] as usize + 1;
                let mut p = 3usize;
                for _ in 0..present {
                    p += 1;
                    let _ = read_freq_varint(&s, &mut p).unwrap();
                }
                p += 16;
                let mut bad_pad = s.clone();
                bad_pad[p] |= 1; // bit 0 is guaranteed inside pad_bits since pad_bits >= 1
                assert!(try_dec_res(&bad_pad, sample.len(), &mut lut).is_err());
                found_pad = true;
                break;
            }
        }
        assert!(found_pad, "expected at least one sample with pad_bits > 0");

        // Bit-flip in bitstream payload must fail final-state or length verification
        let present = enc_res[1] as usize + 1;
        let mut hdr_end = 3usize;
        for _ in 0..present {
            hdr_end += 1;
            let _ = read_freq_varint(&enc_res, &mut hdr_end).unwrap();
        }
        let stream_start = hdr_end + 16;
        let mut flipped = enc_res.clone();
        flipped[stream_start + 5] ^= 0x80;
        assert!(try_dec_res(&flipped, data.len(), &mut lut).is_err());

        // Initial state >= PROB_SCALE (2048)
        let mut bad_state = enc_res.clone();
        bad_state[hdr_end + 8..hdr_end + 10].copy_from_slice(&2048u16.to_le_bytes());
        assert!(try_dec_res(&bad_state, data.len(), &mut lut).is_err());

        // Wrong symbol count (too few / too many)
        assert!(try_dec_res(&enc_res, data.len() - 1, &mut lut).is_err());
        assert!(try_dec_res(&enc_res, data.len() + 4, &mut lut).is_err());
        assert!(try_dec_res(&enc_res, 0, &mut lut).is_err());

        // Corrupt frequency tables: present < 2, duplicate sym, out-of-range sym, wrong sum
        let bad_present = [MODE_TANS4, 0, 0, 0, 0];
        assert!(try_dec_res(&bad_present, 4, &mut lut).is_err());
        let bad_dup = [MODE_TANS4, 1, 0, 0, 0xFF, 0x07, 0, 0xFF, 0x07];
        assert!(try_dec_res(&bad_dup, 4, &mut lut).is_err());
        let bad_sym = [MODE_TANS4, 1, 0, 80, 0xFF, 0x07, 0, 0xFF, 0x07];
        assert!(try_dec_res(&bad_sym, 4, &mut lut).is_err());
        let bad_sum = [MODE_TANS4, 1, 0, 0, 10, 1, 10];
        assert!(try_dec_res(&bad_sum, 4, &mut lut).is_err());

        // Byte stream truncations and corruptions
        let bdata: Vec<u8> = (0..129).map(|i| (i * 17) as u8).collect();
        let mut enc_b = Vec::new();
        encode_rans_bytes(&bdata, &mut enc_b);
        assert_eq!(enc_b[0], MODE_TANS4);
        let mut out_b = Vec::new();
        for cut in 0..enc_b.len() {
            assert!(
                decode_rans_bytes(&enc_b[..cut], bdata.len(), &mut out_b).is_err(),
                "expected Err on truncated byte stream cut={cut}/{}",
                enc_b.len()
            );
        }
        let mut bad_bmode = enc_b.clone();
        bad_bmode[0] = 9;
        assert!(decode_rans_bytes(&bad_bmode, bdata.len(), &mut out_b).is_err());
        let mut bad_btrail = enc_b.clone();
        bad_btrail.push(0x42);
        assert!(decode_rans_bytes(&bad_btrail, bdata.len(), &mut out_b).is_err());
    }
}
