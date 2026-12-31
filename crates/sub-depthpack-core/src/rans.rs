//! Interleaved entropy coder:
//! - `MODE_TANS8` (`3`): 2-stream 8-way 11-bit table-driven ANS (default for `>= 256` symbols)
//! - `MODE_TANS4` (`2`): 4-way 11-bit table-driven ANS (default for `< 256` symbols, v0.2.0 compat)
//! - `MODE_RANS4` (`1`): 4-way 16-bit-renorm Recoil rANS (v0.1.0 backward-compatible decoder)
//! - `MODE_CONST` (`0`): single-symbol fast path
//!
//! Supports:
//! - 80-symbol ZigZag residual coding (`0..63` literal, `64..79` exponent class + raw extra bits)
//! - 256-symbol byte coding (used for complex zero-bitmasks in archival mode)
//! - Streaming L1-resident chunk decoding (zero large temporary allocations)

#[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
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
const MODE_TANS8: u8 = 3;

/// Minimum symbol count to emit `MODE_TANS8` (tiny streams `< 256` use `MODE_TANS4` to avoid
/// extra 12-byte multi-stream header overhead).
const TANS8_MIN_SYMS: usize = 256;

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

/// Packed 32-bit L1-resident decode LUT entry for `MODE_TANS8` (8 KiB total for 2048 states,
/// stored directly in the caller's `&mut [u32; PROB_SCALE as usize]` with zero heap allocation):
/// - Bits `0..16` (LE `u16` at `+0`): 11-bit `base = (x << nb) - PROB_SCALE` (`0..=2047`; upper
///   5 bits are ALWAYS `0`, and low `nb` bits are ALWAYS `0`, so `base + bits` is strictly
///   `< 2048` with zero mask and zero shift!).
/// - Bits `16..24` (LE `i8` at `+2`): `sym` (`-32..=31` fast residual, `64..=79` slow class, or
///   raw byte as `u8`).
/// - Bits `24..32` (LE `u8` at `+3`): 4-bit `nb` (`0..=11`; upper 4 bits are ALWAYS `0`, so byte
///   `+3` feeds BMI2 `bzhi`, `shrx`, and `bpa += nb` directly with zero shift and zero mask!).
const TANS8_SYM_SHIFT: u32 = 16;
const TANS8_NB_SHIFT: u32 = 24;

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

/// Reverse `src` into `out` 8 bytes at a time via `u64::swap_bytes`.
#[inline]
fn extend_reversed(out: &mut Vec<u8>, src: &[u8]) {
    let start = out.len();
    out.resize(start + src.len(), 0);
    let rem = src.len() & 7;
    let (head_bytes, chunk_bytes) = src.split_at(rem);
    let (dst_chunks, dst_tail) = out[start..].split_at_mut(chunk_bytes.len());
    for (dst, s) in dst_chunks
        .chunks_exact_mut(8)
        .zip(chunk_bytes.chunks_exact(8).rev())
    {
        let v = u64::from_le_bytes(s.try_into().unwrap()).swap_bytes();
        dst.copy_from_slice(&v.to_le_bytes());
    }
    for (dst, &b) in dst_tail.iter_mut().zip(head_bytes.iter().rev()) {
        *dst = b;
    }
}

/// Compact 4-byte per-symbol 11-bit tANS8 encode descriptor (1 KiB total for 256 symbols).
#[derive(Clone, Copy)]
#[repr(C)]
struct Tans8EncSym {
    delta_nb_bits: u16,
    delta_find: i16,
}

impl Tans8EncSym {
    const ZERO: Self = Self {
        delta_nb_bits: 0,
        delta_find: 0,
    };
}

/// Zero-spill 4-lane half-stream reverse encoder for `MODE_TANS8` (`OFF = 0` for `stream_a`,
/// `OFF = 4` for `stream_b`). States and `state_table_biased` are pre-biased by `+PROB_SCALE`
/// (`2048..4096`), eliminating `+ PROB_SCALE` and `TANS_BIT_MASK` loads via `s ^ (q << nb)`.
#[inline(never)]
fn encode_tans8_half<const OFF: usize>(
    table: &[Tans8EncSym; 256],
    state_table_biased: &[u16; PROB_SCALE as usize],
    block: &[u8],
    st: &mut [u32; 4],
    acc: &mut u64,
    acc_bits: &mut u32,
    out_bytes: &mut [u8; 1032],
) -> usize {
    let mut s0 = st[0];
    let mut s1 = st[1];
    let mut s2 = st[2];
    let mut s3 = st[3];
    let mut a = *acc;
    let mut ab = *acc_bits & 7;
    let mut bw = 0usize;

    // `block.len() <= 1024` => `<= 128` octets => `<= 128` quads per half => at most `128 * 6 = 768 <= 1024`
    // bytes written; `bw & 1023` proves in-bounds to LLVM with zero bounds checks.
    for oct in block.chunks_exact(8).rev() {
        let e3 = table[oct[OFF + 3] as usize];
        let nb3 = (s3 + e3.delta_nb_bits as u32) >> 12;
        let q3 = s3 >> nb3;
        a = (a << nb3) | ((s3 ^ (q3 << nb3)) as u64);
        ab += nb3;
        s3 = state_table_biased[(q3.wrapping_add(e3.delta_find as i32 as u32) & PROB_MASK) as usize]
            as u32;

        let e2 = table[oct[OFF + 2] as usize];
        let nb2 = (s2 + e2.delta_nb_bits as u32) >> 12;
        let q2 = s2 >> nb2;
        a = (a << nb2) | ((s2 ^ (q2 << nb2)) as u64);
        ab += nb2;
        s2 = state_table_biased[(q2.wrapping_add(e2.delta_find as i32 as u32) & PROB_MASK) as usize]
            as u32;

        let e1 = table[oct[OFF + 1] as usize];
        let nb1 = (s1 + e1.delta_nb_bits as u32) >> 12;
        let q1 = s1 >> nb1;
        a = (a << nb1) | ((s1 ^ (q1 << nb1)) as u64);
        ab += nb1;
        s1 = state_table_biased[(q1.wrapping_add(e1.delta_find as i32 as u32) & PROB_MASK) as usize]
            as u32;

        let e0 = table[oct[OFF] as usize];
        let nb0 = (s0 + e0.delta_nb_bits as u32) >> 12;
        let q0 = s0 >> nb0;
        a = (a << nb0) | ((s0 ^ (q0 << nb0)) as u64);
        ab += nb0;
        s0 = state_table_biased[(q0.wrapping_add(e0.delta_find as i32 as u32) & PROB_MASK) as usize]
            as u32;

        let aligned = a << (64u32.wrapping_sub(ab) & 63);
        let off = bw & 1023;
        out_bytes[off..off + 8].copy_from_slice(&aligned.to_be_bytes());
        bw += (ab >> 3) as usize;
        ab &= 7;
    }

    *st = [s0, s1, s2, s3];
    *acc = a;
    *acc_bits = ab;
    bw
}

/// Core 2-stream 8-way 11-bit tANS (FSE) encoder using precomputed symbol counts.
#[inline(never)]
fn encode_syms_tans8_with_counts<const ALPHA: usize>(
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

    // Canonical two-pass FSE spread + pre-biased (+PROB_SCALE) encode tables.
    let mut table_symbol = [0u8; PROB_SCALE as usize];
    let mut table = [Tans8EncSym::ZERO; 256];
    let mut sym_pos = [0u16; 256];
    let mut pos = 0usize;
    let mut cum = 0usize;
    for (s, &freq) in freqs.iter().enumerate() {
        let f = freq as usize;
        if f == 0 {
            continue;
        }
        let k = 31 - (f as u32).leading_zeros();
        let hi_bits = PROB_BITS - k;
        let split = ((f as u32) << hi_bits) - PROB_SCALE;
        table[s] = Tans8EncSym {
            delta_nb_bits: (((hi_bits << 12) - split) - PROB_SCALE) as u16,
            delta_find: (cum as i32 - f as i32) as i16,
        };
        sym_pos[s] = cum as u16;
        for _ in 0..f {
            table_symbol[pos] = s as u8;
            pos = (pos + TANS_STEP) & PROB_MASK_USIZE;
        }
        cum += f;
    }

    let mut state_table_biased = [0u16; PROB_SCALE as usize];
    for (u, &sym_u8) in table_symbol.iter().enumerate() {
        let s = sym_u8 as usize;
        let idx = sym_pos[s] as usize;
        sym_pos[s] = (idx + 1) as u16;
        state_table_biased[idx & PROB_MASK_USIZE] = (u + PROB_SCALE as usize) as u16;
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if bmi2_x86::has_bmi2() {
        // Single uninit allocation for both forward-ordered streams (written backwards from end,
        // eliminating `bswap` in the encode loop and `extend_reversed` copy).
        // Max bytes per half = ceil(((syms.len() + 7) / 2) * 11 / 8) + 1 pad + 16 slack.
        let half_cap = (syms.len() * 11) / 16 + 48;
        let mut buf: Vec<u8> = Vec::with_capacity(half_cap * 2);
        // SAFETY: `buf` has capacity `>= half_cap * 2`; `cur_a` stays in `[base + 16, base + half_cap]`
        // and `cur_b` stays in `[base + half_cap + 16, base + 2 * half_cap]`; we only read back
        // `[cur_a..end_a]` and `[cur_b..end_b]` after writing every byte in those ranges.
        let (stream_a_len, stream_b_len, pad_a, pad_b, sta, stb, cur_a_off, cur_b_off) = unsafe {
            let base = buf.as_mut_ptr();
            let end_a = base.add(half_cap);
            let end_b = base.add(half_cap * 2);
            let mut cur_a = end_a;
            let mut cur_b = end_b;

            let mut sta = [PROB_SCALE; 4];
            let mut stb = [PROB_SCALE; 4];
            let mut acc_a = 0u64;
            let mut ab_a = 0u32;
            let mut acc_b = 0u64;
            let mut ab_b = 0u32;

            // Encode trailing `syms.len() % 8` symbols first (highest index down to `full_len`).
            let full_len = syms.len() & !7;
            let mut tail_i = syms.len();
            while tail_i > full_len {
                tail_i -= 1;
                let lane = tail_i & 7;
                let e = table[syms[tail_i] as usize];
                if lane < 4 {
                    let s = sta[lane];
                    let nb = (s + e.delta_nb_bits as u32) >> 12;
                    let q = s >> nb;
                    acc_a = (acc_a << nb) | ((s ^ (q << nb)) as u64);
                    ab_a += nb;
                    while ab_a >= 8 {
                        ab_a -= 8;
                        cur_a = cur_a.sub(1);
                        *cur_a = (acc_a >> ab_a) as u8;
                    }
                    sta[lane] = state_table_biased
                        [(q.wrapping_add(e.delta_find as i32 as u32) & PROB_MASK) as usize]
                        as u32;
                } else {
                    let s = stb[lane - 4];
                    let nb = (s + e.delta_nb_bits as u32) >> 12;
                    let q = s >> nb;
                    acc_b = (acc_b << nb) | ((s ^ (q << nb)) as u64);
                    ab_b += nb;
                    while ab_b >= 8 {
                        ab_b -= 8;
                        cur_b = cur_b.sub(1);
                        *cur_b = (acc_b >> ab_b) as u8;
                    }
                    stb[lane - 4] = state_table_biased
                        [(q.wrapping_add(e.delta_find as i32 as u32) & PROB_MASK) as usize]
                        as u32;
                }
            }

            if full_len > 0 {
                cur_b = bmi2_x86::encode_tans8_half_bmi2::<4>(
                    &table,
                    &state_table_biased,
                    &syms[..full_len],
                    &mut stb,
                    &mut acc_b,
                    &mut ab_b,
                    cur_b,
                );
                cur_a = bmi2_x86::encode_tans8_half_bmi2::<0>(
                    &table,
                    &state_table_biased,
                    &syms[..full_len],
                    &mut sta,
                    &mut acc_a,
                    &mut ab_a,
                    cur_a,
                );
            }

            let pad_a = if ab_a > 0 {
                let pad = 8 - ab_a;
                let mask = (1u64 << ab_a) - 1;
                cur_a = cur_a.sub(1);
                *cur_a = ((acc_a & mask) << pad) as u8;
                pad
            } else {
                0
            };
            let pad_b = if ab_b > 0 {
                let pad = 8 - ab_b;
                let mask = (1u64 << ab_b) - 1;
                cur_b = cur_b.sub(1);
                *cur_b = ((acc_b & mask) << pad) as u8;
                pad
            } else {
                0
            };

            let len_a = end_a.offset_from(cur_a) as usize;
            let len_b = end_b.offset_from(cur_b) as usize;
            let off_a = cur_a.offset_from(base) as usize;
            let off_b = cur_b.offset_from(base) as usize;
            (len_a, len_b, pad_a, pad_b, sta, stb, off_a, off_b)
        };

        out.push(MODE_TANS8);
        out.push((present - 1) as u8);
        out.push((pad_a as u8) | ((pad_b as u8) << 4));

        for (s, &f) in freqs.iter().enumerate() {
            if f > 0 {
                out.push(s as u8);
                write_freq_varint(out, f - 1);
            }
        }

        out.reserve(28 + stream_a_len + stream_b_len + extra_bytes.len());
        out.extend_from_slice(&(stream_a_len as u32).to_le_bytes());
        out.extend_from_slice(&(stream_b_len as u32).to_le_bytes());
        out.extend_from_slice(&(extra_bytes.len() as u32).to_le_bytes());
        for lane_state in sta {
            out.extend_from_slice(&((lane_state - PROB_SCALE) as u16).to_le_bytes());
        }
        for lane_state in stb {
            out.extend_from_slice(&((lane_state - PROB_SCALE) as u16).to_le_bytes());
        }
        // SAFETY: `[cur_a_off..cur_a_off+stream_a_len]` and `[cur_b_off..cur_b_off+stream_b_len]`
        // were completely initialized above inside `buf`'s capacity.
        unsafe {
            let base = buf.as_ptr();
            out.extend_from_slice(core::slice::from_raw_parts(
                base.add(cur_a_off),
                stream_a_len,
            ));
            out.extend_from_slice(core::slice::from_raw_parts(
                base.add(cur_b_off),
                stream_b_len,
            ));
        }
        out.extend_from_slice(extra_bytes);
        return;
    }

    let mut sta = [PROB_SCALE; 4];
    let mut stb = [PROB_SCALE; 4];
    let mut acc_a = 0u64;
    let mut ab_a = 0u32;
    let mut acc_b = 0u64;
    let mut ab_b = 0u32;
    let cap = syms.len() / 4 + 64;
    let mut rev_a: Vec<u8> = Vec::with_capacity(cap);
    let mut rev_b: Vec<u8> = Vec::with_capacity(cap);

    // Encode trailing `syms.len() % 8` symbols first (highest index down to `full_len`).
    let full_len = syms.len() & !7;
    let mut tail_i = syms.len();
    while tail_i > full_len {
        tail_i -= 1;
        let lane = tail_i & 7;
        let e = table[syms[tail_i] as usize];
        if lane < 4 {
            let s = sta[lane];
            let nb = (s + e.delta_nb_bits as u32) >> 12;
            let q = s >> nb;
            acc_a = (acc_a << nb) | ((s ^ (q << nb)) as u64);
            ab_a += nb;
            while ab_a >= 8 {
                ab_a -= 8;
                rev_a.push((acc_a >> ab_a) as u8);
            }
            sta[lane] = state_table_biased
                [(q.wrapping_add(e.delta_find as i32 as u32) & PROB_MASK) as usize]
                as u32;
        } else {
            let s = stb[lane - 4];
            let nb = (s + e.delta_nb_bits as u32) >> 12;
            let q = s >> nb;
            acc_b = (acc_b << nb) | ((s ^ (q << nb)) as u64);
            ab_b += nb;
            while ab_b >= 8 {
                ab_b -= 8;
                rev_b.push((acc_b >> ab_b) as u8);
            }
            stb[lane - 4] = state_table_biased
                [(q.wrapping_add(e.delta_find as i32 as u32) & PROB_MASK) as usize]
                as u32;
        }
    }

    let mut buf_a = [0u8; 1032];
    let mut buf_b = [0u8; 1032];
    for block in syms[..full_len].rchunks(1024) {
        let nb = encode_tans8_half::<4>(
            &table,
            &state_table_biased,
            block,
            &mut stb,
            &mut acc_b,
            &mut ab_b,
            &mut buf_b,
        );
        let na = encode_tans8_half::<0>(
            &table,
            &state_table_biased,
            block,
            &mut sta,
            &mut acc_a,
            &mut ab_a,
            &mut buf_a,
        );
        rev_b.extend_from_slice(&buf_b[..nb]);
        rev_a.extend_from_slice(&buf_a[..na]);
    }

    let pad_a = if ab_a > 0 {
        let pad = 8 - ab_a;
        let mask = (1u64 << ab_a) - 1;
        rev_a.push(((acc_a & mask) << pad) as u8);
        pad
    } else {
        0
    };
    let pad_b = if ab_b > 0 {
        let pad = 8 - ab_b;
        let mask = (1u64 << ab_b) - 1;
        rev_b.push(((acc_b & mask) << pad) as u8);
        pad
    } else {
        0
    };

    out.push(MODE_TANS8);
    out.push((present - 1) as u8);
    out.push((pad_a as u8) | ((pad_b as u8) << 4));

    for (s, &f) in freqs.iter().enumerate() {
        if f > 0 {
            out.push(s as u8);
            write_freq_varint(out, f - 1);
        }
    }

    out.reserve(28 + rev_a.len() + rev_b.len() + extra_bytes.len());
    out.extend_from_slice(&(rev_a.len() as u32).to_le_bytes());
    out.extend_from_slice(&(rev_b.len() as u32).to_le_bytes());
    out.extend_from_slice(&(extra_bytes.len() as u32).to_le_bytes());
    for lane_state in sta {
        out.extend_from_slice(&((lane_state - PROB_SCALE) as u16).to_le_bytes());
    }
    for lane_state in stb {
        out.extend_from_slice(&((lane_state - PROB_SCALE) as u16).to_le_bytes());
    }

    extend_reversed(out, &rev_a);
    extend_reversed(out, &rev_b);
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

    if input.len() - *pos < 24 {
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
    if split_bytes > input.len() - *pos {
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

    if input.len() - *pos < 16 {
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

struct Tans8Header {
    pad_a: u32,
    pad_b: u32,
    stream_a_len: usize,
    stream_b_len: usize,
    extra_len: usize,
    st: [u32; 8],
}

/// Parse a `MODE_TANS8` frequency table and build the 2048-entry 8 KiB packed `u32` decode LUT
/// directly inside caller-borrowed `lut` (zero heap allocation).
fn parse_tans8_header<const ALPHA: usize, const SIGNED_RESIDUAL: bool>(
    input: &[u8],
    pos: &mut usize,
    lut: &mut [u32; PROB_SCALE as usize],
) -> Result<Tans8Header, DepthError> {
    let present_m1 = *input
        .get(*pos)
        .ok_or(DepthError::Truncated("tANS8 symbol count"))?;
    *pos += 1;
    let present = present_m1 as usize + 1;
    if present < 2 || present > ALPHA {
        return Err(DepthError::CorruptStream("invalid tANS8 symbol count"));
    }

    let flags = *input
        .get(*pos)
        .ok_or(DepthError::Truncated("tANS8 flags byte"))?;
    *pos += 1;
    if (flags & 0x88) != 0 {
        return Err(DepthError::CorruptStream("invalid tANS8 padding flags"));
    }
    let pad_a = (flags & 0x07) as u32;
    let pad_b = ((flags >> 4) & 0x07) as u32;

    let mut seen = [false; ALPHA];
    let mut freqs = [0u16; ALPHA];
    let mut sum = 0u32;
    for _ in 0..present {
        let sym = *input
            .get(*pos)
            .ok_or(DepthError::Truncated("tANS8 symbol id"))? as usize;
        *pos += 1;
        if sym >= ALPHA || seen[sym] {
            return Err(DepthError::CorruptStream(
                "invalid or duplicate tANS8 symbol",
            ));
        }
        seen[sym] = true;
        let f = read_freq_varint(input, pos)? as u32 + 1;
        if f == 0 || f >= PROB_SCALE {
            return Err(DepthError::CorruptStream("invalid tANS8 frequency"));
        }
        freqs[sym] = f as u16;
        sum += f;
    }
    if sum != PROB_SCALE {
        return Err(DepthError::CorruptStream(
            "tANS8 frequency table does not sum to PROB_SCALE",
        ));
    }

    // Canonical two-pass FSE spread + linear packed-`u32` LUT construction (~1.5 us, 8 KiB).
    let mut table_symbol = [0u8; PROB_SCALE as usize];
    let mut sym_next = [0u16; 256];
    let mut sym_val = [0u8; 256];
    let mut slot = 0usize;
    for (s, &freq) in freqs.iter().enumerate() {
        let f = freq as usize;
        if f == 0 {
            continue;
        }
        sym_next[s] = freq;
        sym_val[s] = if SIGNED_RESIDUAL {
            if s < 64 {
                zigzag_decode_u32(s as u32) as i8 as u8
            } else {
                s as u8
            }
        } else {
            s as u8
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
        *dst = base | ((sym_val[s] as u32) << TANS8_SYM_SHIFT) | (nb << TANS8_NB_SHIFT);
    }

    if input.len() - *pos < 28 {
        return Err(DepthError::Truncated("tANS8 stream header"));
    }
    let stream_a_len = u32::from_le_bytes(input[*pos..*pos + 4].try_into().unwrap()) as usize;
    let stream_b_len = u32::from_le_bytes(input[*pos + 4..*pos + 8].try_into().unwrap()) as usize;
    let extra_len = u32::from_le_bytes(input[*pos + 8..*pos + 12].try_into().unwrap()) as usize;
    *pos += 12;

    let mut st = [0u32; 8];
    for s in &mut st {
        let v = u16::from_le_bytes(input[*pos..*pos + 2].try_into().unwrap()) as u32;
        *pos += 2;
        if v >= PROB_SCALE {
            return Err(DepthError::CorruptStream(
                "initial tANS8 state out of range",
            ));
        }
        *s = v;
    }

    Ok(Tans8Header {
        pad_a,
        pad_b,
        stream_a_len,
        stream_b_len,
        extra_len,
        st,
    })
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
    if words.len() - *idx < 2 {
        return Err(DepthError::CorruptStream("rANS word underflow"));
    }
    let v = u16::from_le_bytes([words[*idx], words[*idx + 1]]) as u32;
    *idx += 2;
    Ok(v)
}

/// LSB-first single-peek 64-bit reader for residual extra bits (zero `unsafe`).
///
/// Hot path loads one unaligned LE `u64` at `self.pos` whenever `>= 8` bytes remain (all
/// `CLASS_EXTRA_BITS` widths are `<= 16`, so `bit_off (0..=7) + n (0..=16) <= 23 <= 64`),
/// eliminating the byte-by-byte refill loop and register-spilling bit buffer.
struct BitReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    bit_off: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            bit_off: 0,
        }
    }

    #[cold]
    #[inline(never)]
    fn read_bits_tail(&mut self, n: u8) -> Result<u32, DepthError> {
        let rem = &self.bytes[self.pos..];
        let n_usize = n as usize;
        if rem.is_empty() || rem.len() * 8 - (self.bit_off as usize) < n_usize {
            return Err(DepthError::Truncated("rANS extra bits"));
        }
        let mut word = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            word |= (b as u64) << (i * 8);
        }
        let mask = (1u64 << n) - 1;
        let val = ((word >> self.bit_off) & mask) as u32;
        let nb = self.bit_off + n as u32;
        self.pos += (nb >> 3) as usize;
        self.bit_off = nb & 7;
        Ok(val)
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u8) -> Result<u32, DepthError> {
        if n == 0 {
            return Ok(0);
        }
        if let Some(chunk) = self
            .bytes
            .get(self.pos..)
            .and_then(|s| s.first_chunk::<8>())
        {
            let word = u64::from_le_bytes(*chunk) >> self.bit_off;
            let val = (word & ((1u64 << n) - 1)) as u32;
            let nb = self.bit_off + n as u32;
            self.pos += (nb >> 3) as usize;
            self.bit_off = nb & 7;
            Ok(val)
        } else {
            self.read_bits_tail(n)
        }
    }

    #[inline]
    fn finish(&self) -> Result<(), DepthError> {
        if self.bit_off == 0 {
            if self.pos < self.bytes.len() {
                return Err(DepthError::CorruptStream("trailing rANS extra bytes"));
            }
            return Ok(());
        }
        if self.pos + 1 < self.bytes.len() {
            return Err(DepthError::CorruptStream("trailing rANS extra bytes"));
        }
        if (self.bytes[self.pos] >> self.bit_off) != 0 {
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
    let mut extra_bytes = Vec::new();
    let mut c0 = [0u32; RESIDUAL_ALPHABET];

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    let syms = {
        // SAFETY: SSE2 is guaranteed by `target_feature = "sse2"`.
        unsafe { bmi2_x86::classify_residuals_sse2(zz, &mut c0, &mut extra_bytes) }
    };
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    let syms = {
        let mut syms = vec![0u8; zz.len()];
        let mut bit_buf = 0u64;
        let mut bit_cnt = 0u32;

        // 4-way unrolled histograms avoid store-to-load forwarding stalls on repeated small symbols.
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
        syms
    };

    if syms.len() >= TANS8_MIN_SYMS {
        encode_syms_tans8_with_counts::<RESIDUAL_ALPHABET>(&syms, &c0, &extra_bytes, out);
    } else {
        encode_syms_tans4_with_counts::<RESIDUAL_ALPHABET>(&syms, &c0, &extra_bytes, out);
    }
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

#[inline(always)]
fn load_u64_520(blk: &[u8; 520], byte_off: usize) -> u64 {
    let i = byte_off & 511;
    u64::from_le_bytes([
        blk[i],
        blk[i + 1],
        blk[i + 2],
        blk[i + 3],
        blk[i + 4],
        blk[i + 5],
        blk[i + 6],
        blk[i + 7],
    ])
}

#[inline(always)]
fn load_u64_264(blk: &[u8; 264], byte_off: usize) -> u64 {
    let i = byte_off & 255;
    u64::from_le_bytes([
        blk[i],
        blk[i + 1],
        blk[i + 2],
        blk[i + 3],
        blk[i + 4],
        blk[i + 5],
        blk[i + 6],
        blk[i + 7],
    ])
}

/// Register-resident mutable cursor for 5-arg SysV ABI `MODE_TANS8` decode kernels.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
struct Tans8Cursor {
    st: [u32; 8],
    bpa: usize,
    bpb: usize,
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod bmi2_x86 {
    pub(super) use crate::x86::has_bmi2;
    use alloc::vec::Vec;
    use core::arch::x86_64::{
        __m128i, _bzhi_u32, _mm_cmpgt_epi16, _mm_loadu_si128, _mm_max_epi16, _mm_movemask_epi8,
        _mm_set1_epi16,
    };

    use super::{
        classify_slow_quad, tans_read_bits_checked, DepthError, Tans8Cursor, Tans8EncSym,
        PROB_MASK, PROB_SCALE, RESIDUAL_ALPHABET, TANS8_NB_SHIFT, TANS8_SYM_SHIFT,
    };

    /// Fast 4-way residual classifier + histogram without zero-initializing `syms`.
    #[inline(never)]
    pub(super) unsafe fn classify_residuals_sse2(
        zz: &[u32],
        c0: &mut [u32; RESIDUAL_ALPHABET],
        extra_bytes: &mut Vec<u8>,
    ) -> Vec<u8> {
        unsafe {
            let len = zz.len();
            let mut syms: Vec<u8> = Vec::with_capacity(len);
            let dst_base = syms.as_mut_ptr();
            let src_base = zz.as_ptr();

            let mut c1 = [0u32; RESIDUAL_ALPHABET];
            let mut c2 = [0u32; RESIDUAL_ALPHABET];
            let mut c3 = [0u32; RESIDUAL_ALPHABET];
            let mut bit_buf = 0u64;
            let mut bit_cnt = 0u32;

            let full4 = len & !3;
            let mut i = 0usize;
            while i < full4 {
                let v0 = *src_base.add(i);
                let v1 = *src_base.add(i + 1);
                let v2 = *src_base.add(i + 2);
                let v3 = *src_base.add(i + 3);
                if (v0 | v1 | v2 | v3) < 64 {
                    let packed = v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
                    (dst_base.add(i) as *mut u32).write_unaligned(packed);
                    *c0.get_unchecked_mut(v0 as usize) += 1;
                    *c1.get_unchecked_mut(v1 as usize) += 1;
                    *c2.get_unchecked_mut(v2 as usize) += 1;
                    *c3.get_unchecked_mut(v3 as usize) += 1;
                } else {
                    let mut tmp = [0u8; 4];
                    classify_slow_quad(
                        &zz[i..i + 4],
                        &mut tmp,
                        c0,
                        &mut bit_buf,
                        &mut bit_cnt,
                        extra_bytes,
                    );
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst_base.add(i), 4);
                }
                i += 4;
            }
            if full4 < len {
                let rem = len - full4;
                let mut tmp = [0u8; 4];
                classify_slow_quad(
                    &zz[full4..],
                    &mut tmp[..rem],
                    c0,
                    &mut bit_buf,
                    &mut bit_cnt,
                    extra_bytes,
                );
                core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst_base.add(full4), rem);
            }
            if bit_cnt > 0 {
                extra_bytes.push((bit_buf & 0xFF) as u8);
            }
            syms.set_len(len);
            for s in 0..RESIDUAL_ALPHABET {
                c0[s] += c1[s] + c2[s] + c3[s];
            }
            syms
        }
    }

    /// BMI2 zero-state-spill 4-lane half-stream reverse encoder for `MODE_TANS8`.
    /// Uses `Tans8EncSym` (1 KiB), `shrx` + `bzhi` + `shlx`, and writes native LE `u64`
    /// backwards from `cur` (zero `bswap`, zero `extend_reversed`, 1 fewer GPR than `out + bw`).
    #[target_feature(enable = "bmi2")]
    #[inline(never)]
    pub(super) unsafe fn encode_tans8_half_bmi2<const OFF: usize>(
        table: &[Tans8EncSym; 256],
        state_table_biased: &[u16; PROB_SCALE as usize],
        block: &[u8],
        st: &mut [u32; 4],
        acc: &mut u64,
        acc_bits: &mut u32,
        mut cur: *mut u8,
    ) -> *mut u8 {
        unsafe {
            let mut s0 = st[0];
            let mut s1 = st[1];
            let mut s2 = st[2];
            let mut s3 = st[3];
            let mut a = *acc;
            let mut ab = *acc_bits & 7;
            let st_ptr = state_table_biased.as_ptr();
            let tab_ptr = table.as_ptr();

            let full = block.len() & !7;
            let mut ptr = block.as_ptr().add(full);
            let start = block.as_ptr();
            while ptr != start {
                ptr = ptr.sub(8);

                let e3 = *tab_ptr.add(*ptr.add(OFF + 3) as usize);
                let nb3 = s3.wrapping_add(e3.delta_nb_bits as u32) >> 12;
                let q3 = s3.wrapping_shr(nb3);
                let b3 = _bzhi_u32(s3, nb3);
                s3 = *st_ptr.add(q3.wrapping_add(e3.delta_find as i32 as u32) as usize) as u32;
                a = a.wrapping_shl(nb3) | (b3 as u64);
                ab = ab.wrapping_add(nb3);

                let e2 = *tab_ptr.add(*ptr.add(OFF + 2) as usize);
                let nb2 = s2.wrapping_add(e2.delta_nb_bits as u32) >> 12;
                let q2 = s2.wrapping_shr(nb2);
                let b2 = _bzhi_u32(s2, nb2);
                s2 = *st_ptr.add(q2.wrapping_add(e2.delta_find as i32 as u32) as usize) as u32;
                a = a.wrapping_shl(nb2) | (b2 as u64);
                ab = ab.wrapping_add(nb2);

                let e1 = *tab_ptr.add(*ptr.add(OFF + 1) as usize);
                let nb1 = s1.wrapping_add(e1.delta_nb_bits as u32) >> 12;
                let q1 = s1.wrapping_shr(nb1);
                let b1 = _bzhi_u32(s1, nb1);
                s1 = *st_ptr.add(q1.wrapping_add(e1.delta_find as i32 as u32) as usize) as u32;
                a = a.wrapping_shl(nb1) | (b1 as u64);
                ab = ab.wrapping_add(nb1);

                let e0 = *tab_ptr.add(*ptr.add(OFF) as usize);
                let nb0 = s0.wrapping_add(e0.delta_nb_bits as u32) >> 12;
                let q0 = s0.wrapping_shr(nb0);
                let b0 = _bzhi_u32(s0, nb0);
                s0 = *st_ptr.add(q0.wrapping_add(e0.delta_find as i32 as u32) as usize) as u32;
                a = a.wrapping_shl(nb0) | (b0 as u64);
                ab = ab.wrapping_add(nb0);

                let aligned = a.wrapping_shl(64u32.wrapping_sub(ab)).to_le();
                (cur.sub(8) as *mut u64).write_unaligned(aligned);
                cur = cur.sub((ab >> 3) as usize);
                ab &= 7;
            }

            *st = [s0, s1, s2, s3];
            *acc = a;
            *acc_bits = ab;
            cur
        }
    }

    /// Fast SSE2 check for any slow residual (`>= 64`) in an L1-hot `i32` block (len % 16 == 0).
    /// Fast symbols are `-32..=31` (both `i16` halves `<= 31`); slow symbols are `64..=79` (low `i16` `> 63`).
    #[target_feature(enable = "sse2")]
    #[inline]
    unsafe fn has_slow_i32_sse2(ptr: *const i32, len: usize) -> bool {
        unsafe {
            let mut m0 = _mm_set1_epi16(i16::MIN);
            let mut m1 = m0;
            let mut m2 = m0;
            let mut m3 = m0;
            let mut i = 0usize;
            while i + 16 <= len {
                m0 = _mm_max_epi16(m0, _mm_loadu_si128(ptr.add(i) as *const __m128i));
                m1 = _mm_max_epi16(m1, _mm_loadu_si128(ptr.add(i + 4) as *const __m128i));
                m2 = _mm_max_epi16(m2, _mm_loadu_si128(ptr.add(i + 8) as *const __m128i));
                m3 = _mm_max_epi16(m3, _mm_loadu_si128(ptr.add(i + 12) as *const __m128i));
                i += 16;
            }
            let m = _mm_max_epi16(_mm_max_epi16(m0, m1), _mm_max_epi16(m2, m3));
            _mm_movemask_epi8(_mm_cmpgt_epi16(m, _mm_set1_epi16(63))) != 0
        }
    }

    /// BMI2 5-arg interleaved 8-lane (2-stream) decoder for 1024-symbol blocks (`128` octets).
    /// Uses the 8 KiB byte-aligned packed `u32` LUT (`+0: u16 base`, `+2: i8 sym`, `+3: u8 nb`):
    /// zero `& PROB_MASK` on `base`, zero `shr` on `nb`, zero `& 511` on `bpa >> 3`, 1-cycle
    /// `shrx` + `bzhi`, and a ~12 ns L1-hot SSE2 `pmaxsw` check for slow symbols (`>= 64`).
    #[target_feature(enable = "bmi2")]
    #[inline(never)]
    pub(super) unsafe fn decode_tans8_block_1024_bmi2(
        lut: &[u32; PROB_SCALE as usize],
        sa: &[u8; 712],
        sb: &[u8; 712],
        cur: &mut Tans8Cursor,
        dst: &mut [i32; 1024],
    ) -> bool {
        unsafe {
            let mut s0 = (cur.st[0] & PROB_MASK) as usize;
            let mut s1 = (cur.st[1] & PROB_MASK) as usize;
            let mut s2 = (cur.st[2] & PROB_MASK) as usize;
            let mut s3 = (cur.st[3] & PROB_MASK) as usize;
            let mut s4 = (cur.st[4] & PROB_MASK) as usize;
            let mut s5 = (cur.st[5] & PROB_MASK) as usize;
            let mut s6 = (cur.st[6] & PROB_MASK) as usize;
            let mut s7 = (cur.st[7] & PROB_MASK) as usize;
            let mut bpa = cur.bpa;
            let mut bpb = cur.bpb;
            let lut_b = lut.as_ptr() as *const u8;
            let sa_ptr = sa.as_ptr();
            let sb_ptr = sb.as_ptr();
            let mut out_ptr = dst.as_mut_ptr();
            let end_ptr = out_ptr.add(1024);

            while out_ptr != end_ptr {
                let mut ra = (sa_ptr.add(bpa >> 3) as *const u64)
                    .read_unaligned()
                    .to_le()
                    .wrapping_shr((bpa & 7) as u32);

                let p0 = lut_b.add(s0 * 4);
                *out_ptr = *(p0.add(2) as *const i8) as i32;
                let nb0 = *p0.add(3) as u32;
                s0 = (*(p0 as *const u16) as u32 + _bzhi_u32(ra as u32, nb0)) as usize;
                ra = ra.wrapping_shr(nb0);
                bpa += nb0 as usize;

                let p1 = lut_b.add(s1 * 4);
                *out_ptr.add(1) = *(p1.add(2) as *const i8) as i32;
                let nb1 = *p1.add(3) as u32;
                s1 = (*(p1 as *const u16) as u32 + _bzhi_u32(ra as u32, nb1)) as usize;
                ra = ra.wrapping_shr(nb1);
                bpa += nb1 as usize;

                let p2 = lut_b.add(s2 * 4);
                *out_ptr.add(2) = *(p2.add(2) as *const i8) as i32;
                let nb2 = *p2.add(3) as u32;
                s2 = (*(p2 as *const u16) as u32 + _bzhi_u32(ra as u32, nb2)) as usize;
                ra = ra.wrapping_shr(nb2);
                bpa += nb2 as usize;

                let p3 = lut_b.add(s3 * 4);
                *out_ptr.add(3) = *(p3.add(2) as *const i8) as i32;
                let nb3 = *p3.add(3) as u32;
                s3 = (*(p3 as *const u16) as u32 + _bzhi_u32(ra as u32, nb3)) as usize;
                bpa += nb3 as usize;

                let mut rb = (sb_ptr.add(bpb >> 3) as *const u64)
                    .read_unaligned()
                    .to_le()
                    .wrapping_shr((bpb & 7) as u32);

                let p4 = lut_b.add(s4 * 4);
                *out_ptr.add(4) = *(p4.add(2) as *const i8) as i32;
                let nb4 = *p4.add(3) as u32;
                s4 = (*(p4 as *const u16) as u32 + _bzhi_u32(rb as u32, nb4)) as usize;
                rb = rb.wrapping_shr(nb4);
                bpb += nb4 as usize;

                let p5 = lut_b.add(s5 * 4);
                *out_ptr.add(5) = *(p5.add(2) as *const i8) as i32;
                let nb5 = *p5.add(3) as u32;
                s5 = (*(p5 as *const u16) as u32 + _bzhi_u32(rb as u32, nb5)) as usize;
                rb = rb.wrapping_shr(nb5);
                bpb += nb5 as usize;

                let p6 = lut_b.add(s6 * 4);
                *out_ptr.add(6) = *(p6.add(2) as *const i8) as i32;
                let nb6 = *p6.add(3) as u32;
                s6 = (*(p6 as *const u16) as u32 + _bzhi_u32(rb as u32, nb6)) as usize;
                rb = rb.wrapping_shr(nb6);
                bpb += nb6 as usize;

                let p7 = lut_b.add(s7 * 4);
                *out_ptr.add(7) = *(p7.add(2) as *const i8) as i32;
                let nb7 = *p7.add(3) as u32;
                s7 = (*(p7 as *const u16) as u32 + _bzhi_u32(rb as u32, nb7)) as usize;
                bpb += nb7 as usize;

                out_ptr = out_ptr.add(8);
            }

            cur.st = [
                s0 as u32, s1 as u32, s2 as u32, s3 as u32, s4 as u32, s5 as u32, s6 as u32,
                s7 as u32,
            ];
            cur.bpa = bpa;
            cur.bpb = bpb;
            has_slow_i32_sse2(out_ptr.sub(1024), 1024)
        }
    }

    /// BMI2 5-arg interleaved 8-lane (2-stream) decoder for 256-symbol blocks (`32` octets).
    #[target_feature(enable = "bmi2")]
    #[inline(never)]
    pub(super) unsafe fn decode_tans8_block_256_bmi2(
        lut: &[u32; PROB_SCALE as usize],
        sa: &[u8; 184],
        sb: &[u8; 184],
        cur: &mut Tans8Cursor,
        dst: &mut [i32; 256],
    ) -> bool {
        unsafe {
            let mut s0 = (cur.st[0] & PROB_MASK) as usize;
            let mut s1 = (cur.st[1] & PROB_MASK) as usize;
            let mut s2 = (cur.st[2] & PROB_MASK) as usize;
            let mut s3 = (cur.st[3] & PROB_MASK) as usize;
            let mut s4 = (cur.st[4] & PROB_MASK) as usize;
            let mut s5 = (cur.st[5] & PROB_MASK) as usize;
            let mut s6 = (cur.st[6] & PROB_MASK) as usize;
            let mut s7 = (cur.st[7] & PROB_MASK) as usize;
            let mut bpa = cur.bpa;
            let mut bpb = cur.bpb;
            let lut_b = lut.as_ptr() as *const u8;
            let sa_ptr = sa.as_ptr();
            let sb_ptr = sb.as_ptr();
            let mut out_ptr = dst.as_mut_ptr();
            let end_ptr = out_ptr.add(256);

            while out_ptr != end_ptr {
                let mut ra = (sa_ptr.add(bpa >> 3) as *const u64)
                    .read_unaligned()
                    .to_le()
                    .wrapping_shr((bpa & 7) as u32);

                let p0 = lut_b.add(s0 * 4);
                *out_ptr = *(p0.add(2) as *const i8) as i32;
                let nb0 = *p0.add(3) as u32;
                s0 = (*(p0 as *const u16) as u32 + _bzhi_u32(ra as u32, nb0)) as usize;
                ra = ra.wrapping_shr(nb0);
                bpa += nb0 as usize;

                let p1 = lut_b.add(s1 * 4);
                *out_ptr.add(1) = *(p1.add(2) as *const i8) as i32;
                let nb1 = *p1.add(3) as u32;
                s1 = (*(p1 as *const u16) as u32 + _bzhi_u32(ra as u32, nb1)) as usize;
                ra = ra.wrapping_shr(nb1);
                bpa += nb1 as usize;

                let p2 = lut_b.add(s2 * 4);
                *out_ptr.add(2) = *(p2.add(2) as *const i8) as i32;
                let nb2 = *p2.add(3) as u32;
                s2 = (*(p2 as *const u16) as u32 + _bzhi_u32(ra as u32, nb2)) as usize;
                ra = ra.wrapping_shr(nb2);
                bpa += nb2 as usize;

                let p3 = lut_b.add(s3 * 4);
                *out_ptr.add(3) = *(p3.add(2) as *const i8) as i32;
                let nb3 = *p3.add(3) as u32;
                s3 = (*(p3 as *const u16) as u32 + _bzhi_u32(ra as u32, nb3)) as usize;
                bpa += nb3 as usize;

                let mut rb = (sb_ptr.add(bpb >> 3) as *const u64)
                    .read_unaligned()
                    .to_le()
                    .wrapping_shr((bpb & 7) as u32);

                let p4 = lut_b.add(s4 * 4);
                *out_ptr.add(4) = *(p4.add(2) as *const i8) as i32;
                let nb4 = *p4.add(3) as u32;
                s4 = (*(p4 as *const u16) as u32 + _bzhi_u32(rb as u32, nb4)) as usize;
                rb = rb.wrapping_shr(nb4);
                bpb += nb4 as usize;

                let p5 = lut_b.add(s5 * 4);
                *out_ptr.add(5) = *(p5.add(2) as *const i8) as i32;
                let nb5 = *p5.add(3) as u32;
                s5 = (*(p5 as *const u16) as u32 + _bzhi_u32(rb as u32, nb5)) as usize;
                rb = rb.wrapping_shr(nb5);
                bpb += nb5 as usize;

                let p6 = lut_b.add(s6 * 4);
                *out_ptr.add(6) = *(p6.add(2) as *const i8) as i32;
                let nb6 = *p6.add(3) as u32;
                s6 = (*(p6 as *const u16) as u32 + _bzhi_u32(rb as u32, nb6)) as usize;
                rb = rb.wrapping_shr(nb6);
                bpb += nb6 as usize;

                let p7 = lut_b.add(s7 * 4);
                *out_ptr.add(7) = *(p7.add(2) as *const i8) as i32;
                let nb7 = *p7.add(3) as u32;
                s7 = (*(p7 as *const u16) as u32 + _bzhi_u32(rb as u32, nb7)) as usize;
                bpb += nb7 as usize;

                out_ptr = out_ptr.add(8);
            }

            cur.st = [
                s0 as u32, s1 as u32, s2 as u32, s3 as u32, s4 as u32, s5 as u32, s6 as u32,
                s7 as u32,
            ];
            cur.bpa = bpa;
            cur.bpb = bpb;
            has_slow_i32_sse2(out_ptr.sub(256), 256)
        }
    }

    /// BMI2 variable-length 8-way 2-stream fast loop down to `< 8` bytes remaining in either stream.
    #[target_feature(enable = "bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn decode_tans8_var_i32_bmi2(
        lut: &[u32; PROB_SCALE as usize],
        sa: &[u8],
        sb: &[u8],
        st: &mut [u32; 8],
        wpa: &mut usize,
        wpb: &mut usize,
        boa: &mut u32,
        bob: &mut u32,
        dst: &mut [i32],
    ) -> (usize, bool) {
        unsafe {
            let mut s0 = (st[0] & PROB_MASK) as usize;
            let mut s1 = (st[1] & PROB_MASK) as usize;
            let mut s2 = (st[2] & PROB_MASK) as usize;
            let mut s3 = (st[3] & PROB_MASK) as usize;
            let mut s4 = (st[4] & PROB_MASK) as usize;
            let mut s5 = (st[5] & PROB_MASK) as usize;
            let mut s6 = (st[6] & PROB_MASK) as usize;
            let mut s7 = (st[7] & PROB_MASK) as usize;
            let mut ba = *boa & 7;
            let mut bb = *bob & 7;
            let mut wa = &sa[*wpa..];
            let mut wb = &sb[*wpb..];
            let lut_b = lut.as_ptr() as *const u8;
            let mut slow = 0u32;
            let mut done = 0usize;

            for o_slice in dst.chunks_exact_mut(8) {
                let (Some(wa8), Some(wb8)) = (wa.first_chunk::<8>(), wb.first_chunk::<8>()) else {
                    break;
                };
                let o = o_slice.as_mut_ptr();

                let mut ra = u64::from_le_bytes(*wa8).wrapping_shr(ba);
                let p0 = lut_b.add(s0 * 4);
                let nb0 = *p0.add(3) as u32;
                let sym0 = *(p0.add(2) as *const i8) as i32;
                *o = sym0;
                s0 = (*(p0 as *const u16) as u32 + _bzhi_u32(ra as u32, nb0)) as usize;
                ra = ra.wrapping_shr(nb0);
                ba += nb0;

                let p1 = lut_b.add(s1 * 4);
                let nb1 = *p1.add(3) as u32;
                let sym1 = *(p1.add(2) as *const i8) as i32;
                *o.add(1) = sym1;
                s1 = (*(p1 as *const u16) as u32 + _bzhi_u32(ra as u32, nb1)) as usize;
                ra = ra.wrapping_shr(nb1);
                ba += nb1;

                let p2 = lut_b.add(s2 * 4);
                let nb2 = *p2.add(3) as u32;
                let sym2 = *(p2.add(2) as *const i8) as i32;
                *o.add(2) = sym2;
                s2 = (*(p2 as *const u16) as u32 + _bzhi_u32(ra as u32, nb2)) as usize;
                ra = ra.wrapping_shr(nb2);
                ba += nb2;

                let p3 = lut_b.add(s3 * 4);
                let nb3 = *p3.add(3) as u32;
                let sym3 = *(p3.add(2) as *const i8) as i32;
                *o.add(3) = sym3;
                s3 = (*(p3 as *const u16) as u32 + _bzhi_u32(ra as u32, nb3)) as usize;
                ba += nb3;

                wa = wa.get_unchecked((ba >> 3) as usize..);
                ba &= 7;

                let mut rb = u64::from_le_bytes(*wb8).wrapping_shr(bb);
                let p4 = lut_b.add(s4 * 4);
                let nb4 = *p4.add(3) as u32;
                let sym4 = *(p4.add(2) as *const i8) as i32;
                *o.add(4) = sym4;
                s4 = (*(p4 as *const u16) as u32 + _bzhi_u32(rb as u32, nb4)) as usize;
                rb = rb.wrapping_shr(nb4);
                bb += nb4;

                let p5 = lut_b.add(s5 * 4);
                let nb5 = *p5.add(3) as u32;
                let sym5 = *(p5.add(2) as *const i8) as i32;
                *o.add(5) = sym5;
                s5 = (*(p5 as *const u16) as u32 + _bzhi_u32(rb as u32, nb5)) as usize;
                rb = rb.wrapping_shr(nb5);
                bb += nb5;

                let p6 = lut_b.add(s6 * 4);
                let nb6 = *p6.add(3) as u32;
                let sym6 = *(p6.add(2) as *const i8) as i32;
                *o.add(6) = sym6;
                s6 = (*(p6 as *const u16) as u32 + _bzhi_u32(rb as u32, nb6)) as usize;
                rb = rb.wrapping_shr(nb6);
                bb += nb6;

                let p7 = lut_b.add(s7 * 4);
                let nb7 = *p7.add(3) as u32;
                let sym7 = *(p7.add(2) as *const i8) as i32;
                *o.add(7) = sym7;
                s7 = (*(p7 as *const u16) as u32 + _bzhi_u32(rb as u32, nb7)) as usize;
                bb += nb7;

                wb = wb.get_unchecked((bb >> 3) as usize..);
                bb &= 7;

                slow |= sym0.wrapping_add(32) as u32
                    | sym1.wrapping_add(32) as u32
                    | sym2.wrapping_add(32) as u32
                    | sym3.wrapping_add(32) as u32
                    | sym4.wrapping_add(32) as u32
                    | sym5.wrapping_add(32) as u32
                    | sym6.wrapping_add(32) as u32
                    | sym7.wrapping_add(32) as u32;
                done += 8;
            }

            *st = [
                s0 as u32, s1 as u32, s2 as u32, s3 as u32, s4 as u32, s5 as u32, s6 as u32,
                s7 as u32,
            ];
            *wpa = sa.len() - wa.len();
            *wpb = sb.len() - wb.len();
            *boa = ba;
            *bob = bb;
            (done, (slow & !63u32) != 0)
        }
    }

    /// BMI2 2-stream 8-way tANS byte decoder (fast path + checked tail).
    #[target_feature(enable = "bmi2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn decode_tans8_octets_bytes_bmi2(
        lut: &[u32; PROB_SCALE as usize],
        sa: &[u8],
        sb: &[u8],
        st: &mut [u32; 8],
        wpa: &mut usize,
        wpb: &mut usize,
        boa: &mut u32,
        bob: &mut u32,
        octets_dst: &mut [u8],
    ) -> Result<(), DepthError> {
        unsafe {
            let mut s0 = (st[0] & PROB_MASK) as usize;
            let mut s1 = (st[1] & PROB_MASK) as usize;
            let mut s2 = (st[2] & PROB_MASK) as usize;
            let mut s3 = (st[3] & PROB_MASK) as usize;
            let mut s4 = (st[4] & PROB_MASK) as usize;
            let mut s5 = (st[5] & PROB_MASK) as usize;
            let mut s6 = (st[6] & PROB_MASK) as usize;
            let mut s7 = (st[7] & PROB_MASK) as usize;
            let mut ba = *boa & 7;
            let mut bb = *bob & 7;
            let mut wa = &sa[*wpa..];
            let mut wb = &sb[*wpb..];
            let lut_b = lut.as_ptr() as *const u8;
            let mut iter = octets_dst.chunks_exact_mut(8);

            while let (Some(wa8), Some(wb8)) = (wa.first_chunk::<8>(), wb.first_chunk::<8>()) {
                let Some(o_slice) = iter.next() else {
                    break;
                };
                let o = o_slice.as_mut_ptr();

                let mut ra = u64::from_le_bytes(*wa8).wrapping_shr(ba);
                let p0 = lut_b.add(s0 * 4);
                let nb0 = *p0.add(3) as u32;
                *o = *p0.add(2);
                s0 = (*(p0 as *const u16) as u32 + _bzhi_u32(ra as u32, nb0)) as usize;
                ra = ra.wrapping_shr(nb0);
                ba += nb0;

                let p1 = lut_b.add(s1 * 4);
                let nb1 = *p1.add(3) as u32;
                *o.add(1) = *p1.add(2);
                s1 = (*(p1 as *const u16) as u32 + _bzhi_u32(ra as u32, nb1)) as usize;
                ra = ra.wrapping_shr(nb1);
                ba += nb1;

                let p2 = lut_b.add(s2 * 4);
                let nb2 = *p2.add(3) as u32;
                *o.add(2) = *p2.add(2);
                s2 = (*(p2 as *const u16) as u32 + _bzhi_u32(ra as u32, nb2)) as usize;
                ra = ra.wrapping_shr(nb2);
                ba += nb2;

                let p3 = lut_b.add(s3 * 4);
                let nb3 = *p3.add(3) as u32;
                *o.add(3) = *p3.add(2);
                s3 = (*(p3 as *const u16) as u32 + _bzhi_u32(ra as u32, nb3)) as usize;
                ba += nb3;

                wa = wa.get_unchecked((ba >> 3) as usize..);
                ba &= 7;

                let mut rb = u64::from_le_bytes(*wb8).wrapping_shr(bb);
                let p4 = lut_b.add(s4 * 4);
                let nb4 = *p4.add(3) as u32;
                *o.add(4) = *p4.add(2);
                s4 = (*(p4 as *const u16) as u32 + _bzhi_u32(rb as u32, nb4)) as usize;
                rb = rb.wrapping_shr(nb4);
                bb += nb4;

                let p5 = lut_b.add(s5 * 4);
                let nb5 = *p5.add(3) as u32;
                *o.add(5) = *p5.add(2);
                s5 = (*(p5 as *const u16) as u32 + _bzhi_u32(rb as u32, nb5)) as usize;
                rb = rb.wrapping_shr(nb5);
                bb += nb5;

                let p6 = lut_b.add(s6 * 4);
                let nb6 = *p6.add(3) as u32;
                *o.add(6) = *p6.add(2);
                s6 = (*(p6 as *const u16) as u32 + _bzhi_u32(rb as u32, nb6)) as usize;
                rb = rb.wrapping_shr(nb6);
                bb += nb6;

                let p7 = lut_b.add(s7 * 4);
                let nb7 = *p7.add(3) as u32;
                *o.add(7) = *p7.add(2);
                s7 = (*(p7 as *const u16) as u32 + _bzhi_u32(rb as u32, nb7)) as usize;
                bb += nb7;

                wb = wb.get_unchecked((bb >> 3) as usize..);
                bb &= 7;
            }

            let mut cur_wpa = sa.len() - wa.len();
            let mut cur_wpb = sb.len() - wb.len();
            let mut states = [
                s0 as u32, s1 as u32, s2 as u32, s3 as u32, s4 as u32, s5 as u32, s6 as u32,
                s7 as u32,
            ];

            for o in iter {
                for (l, slot) in o[0..4].iter_mut().enumerate() {
                    let e = lut[(states[l] & PROB_MASK) as usize];
                    *slot = (e >> TANS8_SYM_SHIFT) as u8;
                    let b = tans_read_bits_checked(sa, &mut cur_wpa, &mut ba, e >> TANS8_NB_SHIFT)?;
                    states[l] = ((e & PROB_MASK) + b) & PROB_MASK;
                }
                for (idx, slot) in o[4..8].iter_mut().enumerate() {
                    let l = idx + 4;
                    let e = lut[(states[l] & PROB_MASK) as usize];
                    *slot = (e >> TANS8_SYM_SHIFT) as u8;
                    let b = tans_read_bits_checked(sb, &mut cur_wpb, &mut bb, e >> TANS8_NB_SHIFT)?;
                    states[l] = ((e & PROB_MASK) + b) & PROB_MASK;
                }
            }

            *st = states;
            *wpa = cur_wpa;
            *wpb = cur_wpb;
            *boa = ba;
            *bob = bb;
            Ok(())
        }
    }
}

// Slow classes are sparse on smooth surfaces. Locate them in order so
// that the extra-bit reader advances exactly as in the scalar decoder.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn fix_slow_avx2<'a>(
    dst: &'a mut [i32],
    br: &mut BitReader<'_>,
) -> Result<&'a mut [i32], DepthError> {
    use core::arch::x86_64::*;
    let limit = _mm256_set1_epi32(63);
    let mut blocks = dst.chunks_exact_mut(16);
    for block in &mut blocks {
        // SAFETY: two unaligned loads of eight i32 from a complete block.
        let (lo, hi) = unsafe {
            (
                _mm256_loadu_si256(block.as_ptr().cast()),
                _mm256_loadu_si256(block.as_ptr().add(8).cast()),
            )
        };
        let mask = |x| _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(x, limit))) as u32;
        let mut bits = mask(lo) | (mask(hi) << 8);
        while bits != 0 {
            let slot = &mut block[bits.trailing_zeros() as usize];
            let s = *slot as usize;
            *slot = zigzag_decode_u32(CLASS_BASE[s] + br.read_bits(CLASS_EXTRA_BITS[s])?);
            bits &= bits - 1;
        }
    }
    Ok(blocks.into_remainder())
}

/// Cold slow-symbol fixer for a `MODE_TANS8` block where bit 12+ of `bpa | bpb` indicated
/// at least one residual symbol `>= 64`. Scans 16 elements at a time with SSE2-friendly range check.
#[cold]
#[inline(never)]
fn fix_slow_slice_i32(dst: &mut [i32], br: &mut BitReader<'_>) -> Result<(), DepthError> {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    let dst = if dst.len() >= 16 && crate::x86::has_avx2() {
        // SAFETY: only complete 16-element groups use the vector scan.
        unsafe { fix_slow_avx2(dst, br)? }
    } else {
        dst
    };
    let mut chunks = dst.chunks_exact_mut(16);
    for c in chunks.by_ref() {
        let mut m = 0u32;
        for &v in c.iter() {
            m |= v.wrapping_add(32) as u32;
        }
        if (m & !63u32) != 0 {
            for slot in c.iter_mut() {
                if *slot >= 64 {
                    let s = *slot as usize;
                    *slot = zigzag_decode_u32(CLASS_BASE[s] + br.read_bits(CLASS_EXTRA_BITS[s])?);
                }
            }
        }
    }
    for slot in chunks.into_remainder() {
        if *slot >= 64 {
            let s = *slot as usize;
            *slot = zigzag_decode_u32(CLASS_BASE[s] + br.read_bits(CLASS_EXTRA_BITS[s])?);
        }
    }
    Ok(())
}

/// Safe scalar zero-spill 4-lane half-stream decoder for 512-symbol blocks (`64` quads = `256` syms).
/// Returns `(bp, had_slow)`.
#[inline(never)]
fn decode_tans8_half_512_scalar<const OFF: usize>(
    lut: &[u32; PROB_SCALE as usize],
    stream: &[u8; 520],
    st: &mut [u32; 4],
    mut bp: usize,
    dst: &mut [i32; 512],
) -> (usize, bool) {
    let mut s0 = (st[0] & PROB_MASK) as usize;
    let mut s1 = (st[1] & PROB_MASK) as usize;
    let mut s2 = (st[2] & PROB_MASK) as usize;
    let mut s3 = (st[3] & PROB_MASK) as usize;
    let mut slow = 0u32;
    for o_slice in dst.chunks_exact_mut(8) {
        let o: &mut [i32; 8] = o_slice.try_into().unwrap();
        let mut r = load_u64_520(stream, bp >> 3) >> (bp & 7);

        let e0 = lut[s0];
        let sym0 = ((e0 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[OFF] = sym0;
        let nb0 = (e0 >> TANS8_NB_SHIFT) & 15;
        let m0 = TANS_BIT_MASK[nb0 as usize];
        s0 = (((e0 & PROB_MASK) + ((r as u32) & m0)) & PROB_MASK) as usize;
        r >>= nb0;
        bp += nb0 as usize;

        let e1 = lut[s1];
        let sym1 = ((e1 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[OFF + 1] = sym1;
        let nb1 = (e1 >> TANS8_NB_SHIFT) & 15;
        let m1 = TANS_BIT_MASK[nb1 as usize];
        s1 = (((e1 & PROB_MASK) + ((r as u32) & m1)) & PROB_MASK) as usize;
        r >>= nb1;
        bp += nb1 as usize;

        let e2 = lut[s2];
        let sym2 = ((e2 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[OFF + 2] = sym2;
        let nb2 = (e2 >> TANS8_NB_SHIFT) & 15;
        let m2 = TANS_BIT_MASK[nb2 as usize];
        s2 = (((e2 & PROB_MASK) + ((r as u32) & m2)) & PROB_MASK) as usize;
        r >>= nb2;
        bp += nb2 as usize;

        let e3 = lut[s3];
        let sym3 = ((e3 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[OFF + 3] = sym3;
        let nb3 = (e3 >> TANS8_NB_SHIFT) & 15;
        let m3 = TANS_BIT_MASK[nb3 as usize];
        s3 = (((e3 & PROB_MASK) + ((r as u32) & m3)) & PROB_MASK) as usize;
        bp += nb3 as usize;

        slow |= sym0.wrapping_add(32) as u32
            | sym1.wrapping_add(32) as u32
            | sym2.wrapping_add(32) as u32
            | sym3.wrapping_add(32) as u32;
    }
    *st = [s0 as u32, s1 as u32, s2 as u32, s3 as u32];
    (bp, (slow & !63u32) != 0)
}

/// Safe scalar zero-spill 4-lane half-stream decoder for 256-symbol blocks (`32` quads = `128` syms).
/// Returns `(bp, had_slow)`.
#[inline(never)]
fn decode_tans8_half_256_scalar<const OFF: usize>(
    lut: &[u32; PROB_SCALE as usize],
    stream: &[u8; 264],
    st: &mut [u32; 4],
    mut bp: usize,
    dst: &mut [i32; 256],
) -> (usize, bool) {
    let mut s0 = (st[0] & PROB_MASK) as usize;
    let mut s1 = (st[1] & PROB_MASK) as usize;
    let mut s2 = (st[2] & PROB_MASK) as usize;
    let mut s3 = (st[3] & PROB_MASK) as usize;
    let mut slow = 0u32;
    for o_slice in dst.chunks_exact_mut(8) {
        let o: &mut [i32; 8] = o_slice.try_into().unwrap();
        let mut r = load_u64_264(stream, bp >> 3) >> (bp & 7);

        let e0 = lut[s0];
        let sym0 = ((e0 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[OFF] = sym0;
        let nb0 = (e0 >> TANS8_NB_SHIFT) & 15;
        let m0 = TANS_BIT_MASK[nb0 as usize];
        s0 = (((e0 & PROB_MASK) + ((r as u32) & m0)) & PROB_MASK) as usize;
        r >>= nb0;
        bp += nb0 as usize;

        let e1 = lut[s1];
        let sym1 = ((e1 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[OFF + 1] = sym1;
        let nb1 = (e1 >> TANS8_NB_SHIFT) & 15;
        let m1 = TANS_BIT_MASK[nb1 as usize];
        s1 = (((e1 & PROB_MASK) + ((r as u32) & m1)) & PROB_MASK) as usize;
        r >>= nb1;
        bp += nb1 as usize;

        let e2 = lut[s2];
        let sym2 = ((e2 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[OFF + 2] = sym2;
        let nb2 = (e2 >> TANS8_NB_SHIFT) & 15;
        let m2 = TANS_BIT_MASK[nb2 as usize];
        s2 = (((e2 & PROB_MASK) + ((r as u32) & m2)) & PROB_MASK) as usize;
        r >>= nb2;
        bp += nb2 as usize;

        let e3 = lut[s3];
        let sym3 = ((e3 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[OFF + 3] = sym3;
        let nb3 = (e3 >> TANS8_NB_SHIFT) & 15;
        let m3 = TANS_BIT_MASK[nb3 as usize];
        s3 = (((e3 & PROB_MASK) + ((r as u32) & m3)) & PROB_MASK) as usize;
        bp += nb3 as usize;

        slow |= sym0.wrapping_add(32) as u32
            | sym1.wrapping_add(32) as u32
            | sym2.wrapping_add(32) as u32
            | sym3.wrapping_add(32) as u32;
    }
    *st = [s0 as u32, s1 as u32, s2 as u32, s3 as u32];
    (bp, (slow & !63u32) != 0)
}

/// Variable-length 8-way 2-stream fast loop for medium chunks and near-end stream tails
/// (runs until `< 8` bytes remain in either stream).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_tans8_var_i32_scalar(
    lut: &[u32; PROB_SCALE as usize],
    sa: &[u8],
    sb: &[u8],
    st: &mut [u32; 8],
    wpa: &mut usize,
    wpb: &mut usize,
    boa: &mut u32,
    bob: &mut u32,
    dst: &mut [i32],
) -> (usize, bool) {
    let mut s0 = (st[0] & PROB_MASK) as usize;
    let mut s1 = (st[1] & PROB_MASK) as usize;
    let mut s2 = (st[2] & PROB_MASK) as usize;
    let mut s3 = (st[3] & PROB_MASK) as usize;
    let mut s4 = (st[4] & PROB_MASK) as usize;
    let mut s5 = (st[5] & PROB_MASK) as usize;
    let mut s6 = (st[6] & PROB_MASK) as usize;
    let mut s7 = (st[7] & PROB_MASK) as usize;
    let mut ba = *boa & 7;
    let mut bb = *bob & 7;
    let mut wa = &sa[*wpa..];
    let mut wb = &sb[*wpb..];
    let mut slow = 0u32;
    let mut done = 0usize;
    for o_slice in dst.chunks_exact_mut(8) {
        let (Some(wa8), Some(wb8)) = (wa.first_chunk::<8>(), wb.first_chunk::<8>()) else {
            break;
        };
        let o: &mut [i32; 8] = o_slice.try_into().unwrap();
        let mut ra = u64::from_le_bytes(*wa8) >> ba;
        let e0 = lut[s0];
        let sym0 = ((e0 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[0] = sym0;
        let nb0 = (e0 >> TANS8_NB_SHIFT) & 15;
        s0 =
            (((e0 & PROB_MASK) + ((ra as u32) & TANS_BIT_MASK[nb0 as usize])) & PROB_MASK) as usize;
        ra >>= nb0;
        ba += nb0;

        let e1 = lut[s1];
        let sym1 = ((e1 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[1] = sym1;
        let nb1 = (e1 >> TANS8_NB_SHIFT) & 15;
        s1 =
            (((e1 & PROB_MASK) + ((ra as u32) & TANS_BIT_MASK[nb1 as usize])) & PROB_MASK) as usize;
        ra >>= nb1;
        ba += nb1;

        let e2 = lut[s2];
        let sym2 = ((e2 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[2] = sym2;
        let nb2 = (e2 >> TANS8_NB_SHIFT) & 15;
        s2 =
            (((e2 & PROB_MASK) + ((ra as u32) & TANS_BIT_MASK[nb2 as usize])) & PROB_MASK) as usize;
        ra >>= nb2;
        ba += nb2;

        let e3 = lut[s3];
        let sym3 = ((e3 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[3] = sym3;
        let nb3 = (e3 >> TANS8_NB_SHIFT) & 15;
        s3 =
            (((e3 & PROB_MASK) + ((ra as u32) & TANS_BIT_MASK[nb3 as usize])) & PROB_MASK) as usize;
        ba += nb3;
        wa = &wa[(ba >> 3) as usize..];
        ba &= 7;

        let mut rb = u64::from_le_bytes(*wb8) >> bb;
        let e4 = lut[s4];
        let sym4 = ((e4 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[4] = sym4;
        let nb4 = (e4 >> TANS8_NB_SHIFT) & 15;
        s4 =
            (((e4 & PROB_MASK) + ((rb as u32) & TANS_BIT_MASK[nb4 as usize])) & PROB_MASK) as usize;
        rb >>= nb4;
        bb += nb4;

        let e5 = lut[s5];
        let sym5 = ((e5 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[5] = sym5;
        let nb5 = (e5 >> TANS8_NB_SHIFT) & 15;
        s5 =
            (((e5 & PROB_MASK) + ((rb as u32) & TANS_BIT_MASK[nb5 as usize])) & PROB_MASK) as usize;
        rb >>= nb5;
        bb += nb5;

        let e6 = lut[s6];
        let sym6 = ((e6 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[6] = sym6;
        let nb6 = (e6 >> TANS8_NB_SHIFT) & 15;
        s6 =
            (((e6 & PROB_MASK) + ((rb as u32) & TANS_BIT_MASK[nb6 as usize])) & PROB_MASK) as usize;
        rb >>= nb6;
        bb += nb6;

        let e7 = lut[s7];
        let sym7 = ((e7 >> TANS8_SYM_SHIFT) as i8) as i32;
        o[7] = sym7;
        let nb7 = (e7 >> TANS8_NB_SHIFT) & 15;
        s7 =
            (((e7 & PROB_MASK) + ((rb as u32) & TANS_BIT_MASK[nb7 as usize])) & PROB_MASK) as usize;
        bb += nb7;
        wb = &wb[(bb >> 3) as usize..];
        bb &= 7;

        slow |= sym0.wrapping_add(32) as u32
            | sym1.wrapping_add(32) as u32
            | sym2.wrapping_add(32) as u32
            | sym3.wrapping_add(32) as u32
            | sym4.wrapping_add(32) as u32
            | sym5.wrapping_add(32) as u32
            | sym6.wrapping_add(32) as u32
            | sym7.wrapping_add(32) as u32;
        done += 8;
    }
    *st = [
        s0 as u32, s1 as u32, s2 as u32, s3 as u32, s4 as u32, s5 as u32, s6 as u32, s7 as u32,
    ];
    *wpa = sa.len() - wa.len();
    *wpb = sb.len() - wb.len();
    *boa = ba;
    *bob = bb;
    (done, (slow & !63u32) != 0)
}

/// 2-stream 8-way tANS byte decoder (safe scalar fast path + checked tail).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_tans8_octets_bytes_scalar(
    lut: &[u32; PROB_SCALE as usize],
    sa: &[u8],
    sb: &[u8],
    st: &mut [u32; 8],
    wpa: &mut usize,
    wpb: &mut usize,
    boa: &mut u32,
    bob: &mut u32,
    octets_dst: &mut [u8],
) -> Result<(), DepthError> {
    let mut s0 = (st[0] & PROB_MASK) as usize;
    let mut s1 = (st[1] & PROB_MASK) as usize;
    let mut s2 = (st[2] & PROB_MASK) as usize;
    let mut s3 = (st[3] & PROB_MASK) as usize;
    let mut s4 = (st[4] & PROB_MASK) as usize;
    let mut s5 = (st[5] & PROB_MASK) as usize;
    let mut s6 = (st[6] & PROB_MASK) as usize;
    let mut s7 = (st[7] & PROB_MASK) as usize;
    let mut ba = *boa & 7;
    let mut bb = *bob & 7;
    let mut wa = &sa[*wpa..];
    let mut wb = &sb[*wpb..];
    let mut iter = octets_dst.chunks_exact_mut(8);

    while let (Some(wa8), Some(wb8)) = (wa.first_chunk::<8>(), wb.first_chunk::<8>()) {
        let Some(o) = iter.next() else {
            break;
        };
        let mut ra = u64::from_le_bytes(*wa8) >> ba;
        let e0 = lut[s0];
        o[0] = (e0 >> TANS8_SYM_SHIFT) as u8;
        let nb0 = (e0 >> TANS8_NB_SHIFT) & 15;
        s0 =
            (((e0 & PROB_MASK) + ((ra as u32) & TANS_BIT_MASK[nb0 as usize])) & PROB_MASK) as usize;
        ra >>= nb0;
        ba += nb0;

        let e1 = lut[s1];
        o[1] = (e1 >> TANS8_SYM_SHIFT) as u8;
        let nb1 = (e1 >> TANS8_NB_SHIFT) & 15;
        s1 =
            (((e1 & PROB_MASK) + ((ra as u32) & TANS_BIT_MASK[nb1 as usize])) & PROB_MASK) as usize;
        ra >>= nb1;
        ba += nb1;

        let e2 = lut[s2];
        o[2] = (e2 >> TANS8_SYM_SHIFT) as u8;
        let nb2 = (e2 >> TANS8_NB_SHIFT) & 15;
        s2 =
            (((e2 & PROB_MASK) + ((ra as u32) & TANS_BIT_MASK[nb2 as usize])) & PROB_MASK) as usize;
        ra >>= nb2;
        ba += nb2;

        let e3 = lut[s3];
        o[3] = (e3 >> TANS8_SYM_SHIFT) as u8;
        let nb3 = (e3 >> TANS8_NB_SHIFT) & 15;
        s3 =
            (((e3 & PROB_MASK) + ((ra as u32) & TANS_BIT_MASK[nb3 as usize])) & PROB_MASK) as usize;
        ba += nb3;
        wa = &wa[(ba >> 3) as usize..];
        ba &= 7;

        let mut rb = u64::from_le_bytes(*wb8) >> bb;
        let e4 = lut[s4];
        o[4] = (e4 >> TANS8_SYM_SHIFT) as u8;
        let nb4 = (e4 >> TANS8_NB_SHIFT) & 15;
        s4 =
            (((e4 & PROB_MASK) + ((rb as u32) & TANS_BIT_MASK[nb4 as usize])) & PROB_MASK) as usize;
        rb >>= nb4;
        bb += nb4;

        let e5 = lut[s5];
        o[5] = (e5 >> TANS8_SYM_SHIFT) as u8;
        let nb5 = (e5 >> TANS8_NB_SHIFT) & 15;
        s5 =
            (((e5 & PROB_MASK) + ((rb as u32) & TANS_BIT_MASK[nb5 as usize])) & PROB_MASK) as usize;
        rb >>= nb5;
        bb += nb5;

        let e6 = lut[s6];
        o[6] = (e6 >> TANS8_SYM_SHIFT) as u8;
        let nb6 = (e6 >> TANS8_NB_SHIFT) & 15;
        s6 =
            (((e6 & PROB_MASK) + ((rb as u32) & TANS_BIT_MASK[nb6 as usize])) & PROB_MASK) as usize;
        rb >>= nb6;
        bb += nb6;

        let e7 = lut[s7];
        o[7] = (e7 >> TANS8_SYM_SHIFT) as u8;
        let nb7 = (e7 >> TANS8_NB_SHIFT) & 15;
        s7 =
            (((e7 & PROB_MASK) + ((rb as u32) & TANS_BIT_MASK[nb7 as usize])) & PROB_MASK) as usize;
        bb += nb7;
        wb = &wb[(bb >> 3) as usize..];
        bb &= 7;
    }

    let mut cur_wpa = sa.len() - wa.len();
    let mut cur_wpb = sb.len() - wb.len();
    let mut states = [
        s0 as u32, s1 as u32, s2 as u32, s3 as u32, s4 as u32, s5 as u32, s6 as u32, s7 as u32,
    ];

    for o in iter {
        for (l, slot) in o[0..4].iter_mut().enumerate() {
            let e = lut[(states[l] & PROB_MASK) as usize];
            *slot = (e >> TANS8_SYM_SHIFT) as u8;
            let b = tans_read_bits_checked(sa, &mut cur_wpa, &mut ba, (e >> TANS8_NB_SHIFT) & 15)?;
            states[l] = ((e & PROB_MASK) + b) & PROB_MASK;
        }
        for (idx, slot) in o[4..8].iter_mut().enumerate() {
            let l = idx + 4;
            let e = lut[(states[l] & PROB_MASK) as usize];
            *slot = (e >> TANS8_SYM_SHIFT) as u8;
            let b = tans_read_bits_checked(sb, &mut cur_wpb, &mut bb, (e >> TANS8_NB_SHIFT) & 15)?;
            states[l] = ((e & PROB_MASK) + b) & PROB_MASK;
        }
    }

    *st = states;
    *wpa = cur_wpa;
    *wpb = cur_wpb;
    *boa = ba;
    *bob = bb;
    Ok(())
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tans8_step_checked_i32(
    lut: &[u32; PROB_SCALE as usize],
    sa: &[u8],
    sb: &[u8],
    st: &mut [u32; 8],
    wpa: &mut usize,
    wpb: &mut usize,
    boa: &mut u32,
    bob: &mut u32,
    lane: usize,
    br: &mut BitReader<'_>,
) -> Result<i32, DepthError> {
    let e = lut[(st[lane] & PROB_MASK) as usize];
    let nb = (e >> TANS8_NB_SHIFT) & 15;
    let b = if lane < 4 {
        tans_read_bits_checked(sa, wpa, boa, nb)?
    } else {
        tans_read_bits_checked(sb, wpb, bob, nb)?
    };
    st[lane] = ((e & PROB_MASK) + b) & PROB_MASK;
    let sym_i32 = ((e >> TANS8_SYM_SHIFT) as i8) as i32;
    if sym_i32 >= 64 {
        let sym = sym_i32 as usize;
        Ok(zigzag_decode_u32(
            CLASS_BASE[sym] + br.read_bits(CLASS_EXTRA_BITS[sym])?,
        ))
    } else {
        Ok(sym_i32)
    }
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
    Tans8 {
        lut: &'a [u32; PROB_SCALE as usize],
        stream_a: &'a [u8],
        stream_b: &'a [u8],
        wpa: usize,
        wpb: usize,
        boa: u32,
        bob: u32,
        st: [u32; 8],
        lane: usize,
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
            if extra_len != input.len() - 6 {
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

        if mode == MODE_TANS8 {
            let Tans8Header {
                pad_a,
                pad_b,
                stream_a_len,
                stream_b_len,
                extra_len,
                st,
            } = parse_tans8_header::<RESIDUAL_ALPHABET, true>(input, &mut pos, lut_storage)?;
            let stream_a_end = pos
                .checked_add(stream_a_len)
                .ok_or(DepthError::CorruptStream("tANS8 stream length overflow"))?;
            let stream_b_end = stream_a_end
                .checked_add(stream_b_len)
                .ok_or(DepthError::CorruptStream("tANS8 stream length overflow"))?;
            let total_end = stream_b_end
                .checked_add(extra_len)
                .ok_or(DepthError::CorruptStream("tANS8 stream length overflow"))?;
            if total_end != input.len() {
                return Err(DepthError::CorruptStream("tANS8 payload length mismatch"));
            }
            let stream_a = &input[pos..stream_a_end];
            let stream_b = &input[stream_a_end..stream_b_end];
            if pad_a > 0 {
                let first = *stream_a
                    .first()
                    .ok_or(DepthError::CorruptStream("tANS8 padding on empty stream_a"))?;
                if (first & ((1u8 << pad_a) - 1)) != 0 {
                    return Err(DepthError::CorruptStream(
                        "nonzero padding bits in tANS8 stream_a",
                    ));
                }
            }
            if pad_b > 0 {
                let first = *stream_b
                    .first()
                    .ok_or(DepthError::CorruptStream("tANS8 padding on empty stream_b"))?;
                if (first & ((1u8 << pad_b) - 1)) != 0 {
                    return Err(DepthError::CorruptStream(
                        "nonzero padding bits in tANS8 stream_b",
                    ));
                }
            }
            return Ok(Self {
                kind: RansDecKind::Tans8 {
                    lut: lut_storage,
                    stream_a,
                    stream_b,
                    wpa: 0,
                    wpb: 0,
                    boa: pad_a,
                    bob: pad_b,
                    st,
                    lane: 0,
                    br: BitReader::new(&input[stream_b_end..total_end]),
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
            RansDecKind::Tans8 {
                lut,
                stream_a,
                stream_b,
                wpa,
                wpb,
                boa,
                bob,
                st,
                lane,
                br,
            } => {
                let lut_ref: &[u32; PROB_SCALE as usize] = lut;
                let sa: &[u8] = stream_a;
                let sb: &[u8] = stream_b;
                for slot in &mut dst[..take] {
                    let e = lut_ref[(st[*lane] & PROB_MASK) as usize];
                    let nb = (e >> TANS8_NB_SHIFT) & 15;
                    let b = if *lane < 4 {
                        tans_read_bits_checked(sa, wpa, boa, nb)?
                    } else {
                        tans_read_bits_checked(sb, wpb, bob, nb)?
                    };
                    st[*lane] = ((e & PROB_MASK) + b) & PROB_MASK;
                    let sym_i32 = ((e >> TANS8_SYM_SHIFT) as i8) as i32;
                    *slot = if sym_i32 >= 64 {
                        let sym = sym_i32 as usize;
                        CLASS_BASE[sym] + br.read_bits(CLASS_EXTRA_BITS[sym])?
                    } else {
                        zigzag_encode_i32(sym_i32)
                    };
                    *lane = (*lane + 1) & 7;
                }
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
            RansDecKind::Tans8 {
                lut,
                stream_a,
                stream_b,
                wpa,
                wpb,
                boa,
                bob,
                st,
                lane,
                br,
            } => {
                let lut_ref: &[u32; PROB_SCALE as usize] = lut;
                let sa: &[u8] = stream_a;
                let sb: &[u8] = stream_b;
                let out = &mut dst[..take];
                let mut off = 0usize;

                // Align to lane 0 if a previous call ended on a non-multiple-of-8 chunk.
                while off < take && *lane != 0 {
                    out[off] =
                        tans8_step_checked_i32(lut_ref, sa, sb, st, wpa, wpb, boa, bob, *lane, br)?;
                    off += 1;
                    *lane = (*lane + 1) & 7;
                }

                #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
                let use_bmi2 = bmi2_x86::has_bmi2();

                #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
                if use_bmi2 {
                    // Hot path 1 (BMI2): full 1024-symbol blocks (exact STREAM_CHUNK match, 712-byte
                    // stream window, zero bit-offset mask, 8 KiB byte-aligned LUT).
                    while take - off >= 1024 && sa.len() - *wpa >= 712 && sb.len() - *wpb >= 712 {
                        let sa_blk: &[u8; 712] = sa[*wpa..*wpa + 712].try_into().unwrap();
                        let sb_blk: &[u8; 712] = sb[*wpb..*wpb + 712].try_into().unwrap();
                        let sub: &mut [i32; 1024] = (&mut out[off..off + 1024]).try_into().unwrap();
                        let mut cur = Tans8Cursor {
                            st: *st,
                            bpa: (*boa & 7) as usize,
                            bpb: (*bob & 7) as usize,
                        };
                        // SAFETY: `has_bmi2()` confirmed BMI2 support; `lut_ref` was constructed by
                        // `parse_tans8_header` (every `nb <= 11`, every `base + bzhi(r, nb) < 2048`),
                        // and `7 + 508 * 11 = 5595` bits => max byte offset `699 + 8 <= 707 < 712`.
                        let had_slow = unsafe {
                            bmi2_x86::decode_tans8_block_1024_bmi2(
                                lut_ref, sa_blk, sb_blk, &mut cur, sub,
                            )
                        };
                        *st = cur.st;
                        *wpa += cur.bpa >> 3;
                        *boa = (cur.bpa & 7) as u32;
                        *wpb += cur.bpb >> 3;
                        *bob = (cur.bpb & 7) as u32;
                        if had_slow {
                            fix_slow_slice_i32(sub, br)?;
                        }
                        off += 1024;
                    }

                    // Hot path 2 (BMI2): 256-symbol blocks (`184`-byte stream window).
                    while take - off >= 256 && sa.len() - *wpa >= 184 && sb.len() - *wpb >= 184 {
                        let sa_blk: &[u8; 184] = sa[*wpa..*wpa + 184].try_into().unwrap();
                        let sb_blk: &[u8; 184] = sb[*wpb..*wpb + 184].try_into().unwrap();
                        let sub: &mut [i32; 256] = (&mut out[off..off + 256]).try_into().unwrap();
                        let mut cur = Tans8Cursor {
                            st: *st,
                            bpa: (*boa & 7) as usize,
                            bpb: (*bob & 7) as usize,
                        };
                        // SAFETY: `has_bmi2()` confirmed BMI2 support; `7 + 124 * 11 = 1371` bits =>
                        // max byte offset `171 + 8 <= 179 < 184`.
                        let had_slow = unsafe {
                            bmi2_x86::decode_tans8_block_256_bmi2(
                                lut_ref, sa_blk, sb_blk, &mut cur, sub,
                            )
                        };
                        *st = cur.st;
                        *wpa += cur.bpa >> 3;
                        *boa = (cur.bpa & 7) as u32;
                        *wpb += cur.bpb >> 3;
                        *bob = (cur.bpb & 7) as u32;
                        if had_slow {
                            fix_slow_slice_i32(sub, br)?;
                        }
                        off += 256;
                    }

                    // Hot path 3 (BMI2): variable 8-symbol loop down to `< 8` bytes remaining.
                    if take - off >= 8 {
                        // SAFETY: `has_bmi2()` confirmed BMI2 support; `first_chunk::<8>()` ensures `ba >> 3 <= 6 < 8`.
                        let (done, had_slow) = unsafe {
                            bmi2_x86::decode_tans8_var_i32_bmi2(
                                lut_ref,
                                sa,
                                sb,
                                st,
                                wpa,
                                wpb,
                                boa,
                                bob,
                                &mut out[off..],
                            )
                        };
                        if had_slow {
                            fix_slow_slice_i32(&mut out[off..off + done], br)?;
                        }
                        off += done;
                    }
                } else {
                    while take - off >= 512 && sa.len() - *wpa >= 520 && sb.len() - *wpb >= 520 {
                        let sa_blk: &[u8; 520] = sa[*wpa..*wpa + 520].try_into().unwrap();
                        let sb_blk: &[u8; 520] = sb[*wpb..*wpb + 520].try_into().unwrap();
                        let sub: &mut [i32; 512] = (&mut out[off..off + 512]).try_into().unwrap();
                        let mut sta = [st[0], st[1], st[2], st[3]];
                        let mut stb = [st[4], st[5], st[6], st[7]];
                        let (ba, sa_slow) = decode_tans8_half_512_scalar::<0>(
                            lut_ref,
                            sa_blk,
                            &mut sta,
                            (*boa & 7) as usize,
                            sub,
                        );
                        let (bb, sb_slow) = decode_tans8_half_512_scalar::<4>(
                            lut_ref,
                            sb_blk,
                            &mut stb,
                            (*bob & 7) as usize,
                            sub,
                        );
                        *st = [
                            sta[0], sta[1], sta[2], sta[3], stb[0], stb[1], stb[2], stb[3],
                        ];
                        *wpa += ba >> 3;
                        *boa = (ba & 7) as u32;
                        *wpb += bb >> 3;
                        *bob = (bb & 7) as u32;
                        if sa_slow || sb_slow {
                            fix_slow_slice_i32(sub, br)?;
                        }
                        off += 512;
                    }
                    while take - off >= 256 && sa.len() - *wpa >= 264 && sb.len() - *wpb >= 264 {
                        let sa_blk: &[u8; 264] = sa[*wpa..*wpa + 264].try_into().unwrap();
                        let sb_blk: &[u8; 264] = sb[*wpb..*wpb + 264].try_into().unwrap();
                        let sub: &mut [i32; 256] = (&mut out[off..off + 256]).try_into().unwrap();
                        let mut sta = [st[0], st[1], st[2], st[3]];
                        let mut stb = [st[4], st[5], st[6], st[7]];
                        let (ba, sa_slow) = decode_tans8_half_256_scalar::<0>(
                            lut_ref,
                            sa_blk,
                            &mut sta,
                            (*boa & 7) as usize,
                            sub,
                        );
                        let (bb, sb_slow) = decode_tans8_half_256_scalar::<4>(
                            lut_ref,
                            sb_blk,
                            &mut stb,
                            (*bob & 7) as usize,
                            sub,
                        );
                        *st = [
                            sta[0], sta[1], sta[2], sta[3], stb[0], stb[1], stb[2], stb[3],
                        ];
                        *wpa += ba >> 3;
                        *boa = (ba & 7) as u32;
                        *wpb += bb >> 3;
                        *bob = (bb & 7) as u32;
                        if sa_slow || sb_slow {
                            fix_slow_slice_i32(sub, br)?;
                        }
                        off += 256;
                    }
                    if take - off >= 8 {
                        let (done, had_slow) = decode_tans8_var_i32_scalar(
                            lut_ref,
                            sa,
                            sb,
                            st,
                            wpa,
                            wpb,
                            boa,
                            bob,
                            &mut out[off..],
                        );
                        if had_slow {
                            fix_slow_slice_i32(&mut out[off..off + done], br)?;
                        }
                        off += done;
                    }
                }

                #[cfg(not(all(
                    feature = "simd",
                    target_arch = "x86_64",
                    target_feature = "sse2"
                )))]
                {
                    while take - off >= 512 && sa.len() - *wpa >= 520 && sb.len() - *wpb >= 520 {
                        let sa_blk: &[u8; 520] = sa[*wpa..*wpa + 520].try_into().unwrap();
                        let sb_blk: &[u8; 520] = sb[*wpb..*wpb + 520].try_into().unwrap();
                        let sub: &mut [i32; 512] = (&mut out[off..off + 512]).try_into().unwrap();
                        let mut sta = [st[0], st[1], st[2], st[3]];
                        let mut stb = [st[4], st[5], st[6], st[7]];
                        let (ba, sa_slow) = decode_tans8_half_512_scalar::<0>(
                            lut_ref,
                            sa_blk,
                            &mut sta,
                            (*boa & 7) as usize,
                            sub,
                        );
                        let (bb, sb_slow) = decode_tans8_half_512_scalar::<4>(
                            lut_ref,
                            sb_blk,
                            &mut stb,
                            (*bob & 7) as usize,
                            sub,
                        );
                        *st = [
                            sta[0], sta[1], sta[2], sta[3], stb[0], stb[1], stb[2], stb[3],
                        ];
                        *wpa += ba >> 3;
                        *boa = (ba & 7) as u32;
                        *wpb += bb >> 3;
                        *bob = (bb & 7) as u32;
                        if sa_slow || sb_slow {
                            fix_slow_slice_i32(sub, br)?;
                        }
                        off += 512;
                    }
                    while take - off >= 256 && sa.len() - *wpa >= 264 && sb.len() - *wpb >= 264 {
                        let sa_blk: &[u8; 264] = sa[*wpa..*wpa + 264].try_into().unwrap();
                        let sb_blk: &[u8; 264] = sb[*wpb..*wpb + 264].try_into().unwrap();
                        let sub: &mut [i32; 256] = (&mut out[off..off + 256]).try_into().unwrap();
                        let mut sta = [st[0], st[1], st[2], st[3]];
                        let mut stb = [st[4], st[5], st[6], st[7]];
                        let (ba, sa_slow) = decode_tans8_half_256_scalar::<0>(
                            lut_ref,
                            sa_blk,
                            &mut sta,
                            (*boa & 7) as usize,
                            sub,
                        );
                        let (bb, sb_slow) = decode_tans8_half_256_scalar::<4>(
                            lut_ref,
                            sb_blk,
                            &mut stb,
                            (*bob & 7) as usize,
                            sub,
                        );
                        *st = [
                            sta[0], sta[1], sta[2], sta[3], stb[0], stb[1], stb[2], stb[3],
                        ];
                        *wpa += ba >> 3;
                        *boa = (ba & 7) as u32;
                        *wpb += bb >> 3;
                        *bob = (bb & 7) as u32;
                        if sa_slow || sb_slow {
                            fix_slow_slice_i32(sub, br)?;
                        }
                        off += 256;
                    }
                    if take - off >= 8 {
                        let (done, had_slow) = decode_tans8_var_i32_scalar(
                            lut_ref,
                            sa,
                            sb,
                            st,
                            wpa,
                            wpb,
                            boa,
                            bob,
                            &mut out[off..],
                        );
                        if had_slow {
                            fix_slow_slice_i32(&mut out[off..off + done], br)?;
                        }
                        off += done;
                    }
                }

                // Checked tail (final `< 8` bytes or trailing `< 8` symbols).
                while off < take {
                    out[off] =
                        tans8_step_checked_i32(lut_ref, sa, sb, st, wpa, wpb, boa, bob, *lane, br)?;
                    off += 1;
                    *lane = (*lane + 1) & 7;
                }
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
            RansDecKind::Tans8 {
                stream_a,
                stream_b,
                wpa,
                wpb,
                boa,
                bob,
                st,
                br,
                ..
            } => {
                if wpa != stream_a.len() || boa != 0 || wpb != stream_b.len() || bob != 0 {
                    return Err(DepthError::CorruptStream("trailing tANS8 bitstream data"));
                }
                if st != [0; 8] {
                    return Err(DepthError::CorruptStream(
                        "tANS8 final state verification failed",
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
    if bytes.len() >= TANS8_MIN_SYMS {
        encode_syms_tans8_with_counts::<BYTE_ALPHABET>(bytes, &c0, &[], out);
    } else {
        encode_syms_tans4_with_counts::<BYTE_ALPHABET>(bytes, &c0, &[], out);
    }
}

/// Decode `count` bytes from a tANS8, tANS4, or Recoil rANS byte stream.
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

    if mode == MODE_TANS8 {
        let mut lut = [0u32; PROB_SCALE as usize];
        let Tans8Header {
            pad_a,
            pad_b,
            stream_a_len,
            stream_b_len,
            extra_len,
            mut st,
        } = parse_tans8_header::<BYTE_ALPHABET, false>(input, &mut pos, &mut lut)?;
        if extra_len != 0 {
            return Err(DepthError::CorruptStream(
                "unexpected extra bytes in tANS8 byte stream",
            ));
        }
        let stream_a_end = pos
            .checked_add(stream_a_len)
            .ok_or(DepthError::CorruptStream("tANS8 byte stream overflow"))?;
        if stream_a_end.checked_add(stream_b_len) != Some(input.len()) {
            return Err(DepthError::CorruptStream(
                "tANS8 byte stream length mismatch",
            ));
        }
        let stream_a = &input[pos..stream_a_end];
        let stream_b = &input[stream_a_end..];
        if pad_a > 0 {
            let first = *stream_a
                .first()
                .ok_or(DepthError::CorruptStream("tANS8 padding on empty stream_a"))?;
            if (first & ((1u8 << pad_a) - 1)) != 0 {
                return Err(DepthError::CorruptStream(
                    "nonzero padding bits in tANS8 byte stream_a",
                ));
            }
        }
        if pad_b > 0 {
            let first = *stream_b
                .first()
                .ok_or(DepthError::CorruptStream("tANS8 padding on empty stream_b"))?;
            if (first & ((1u8 << pad_b) - 1)) != 0 {
                return Err(DepthError::CorruptStream(
                    "nonzero padding bits in tANS8 byte stream_b",
                ));
            }
        }

        let mut wpa = 0usize;
        let mut wpb = 0usize;
        let mut boa = pad_a;
        let mut bob = pad_b;
        out.resize(count, 0);

        let full_len = count & !7;
        let (octets_dst, tail_dst) = out[..count].split_at_mut(full_len);
        if !octets_dst.is_empty() {
            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            if bmi2_x86::has_bmi2() {
                // SAFETY: `has_bmi2()` confirmed BMI2 support; `lut` was constructed by
                // `parse_tans8_header`, and `first_chunk::<8>()` guarantees `adv <= 6 < 8`.
                unsafe {
                    bmi2_x86::decode_tans8_octets_bytes_bmi2(
                        &lut, stream_a, stream_b, &mut st, &mut wpa, &mut wpb, &mut boa, &mut bob,
                        octets_dst,
                    )?;
                }
            } else {
                decode_tans8_octets_bytes_scalar(
                    &lut, stream_a, stream_b, &mut st, &mut wpa, &mut wpb, &mut boa, &mut bob,
                    octets_dst,
                )?;
            }
            #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
            decode_tans8_octets_bytes_scalar(
                &lut, stream_a, stream_b, &mut st, &mut wpa, &mut wpb, &mut boa, &mut bob,
                octets_dst,
            )?;
        }

        for (lane, slot) in tail_dst.iter_mut().enumerate() {
            let e = lut[(st[lane] & PROB_MASK) as usize];
            let nb = (e >> TANS8_NB_SHIFT) & 15;
            let b = if lane < 4 {
                tans_read_bits_checked(stream_a, &mut wpa, &mut boa, nb)?
            } else {
                tans_read_bits_checked(stream_b, &mut wpb, &mut bob, nb)?
            };
            st[lane] = ((e & PROB_MASK) + b) & PROB_MASK;
            *slot = (e >> TANS8_SYM_SHIFT) as u8;
        }

        if wpa != stream_a.len() || boa != 0 || wpb != stream_b.len() || bob != 0 {
            return Err(DepthError::CorruptStream("trailing tANS8 byte stream data"));
        }
        if st != [0; 8] {
            return Err(DepthError::CorruptStream(
                "tANS8 byte final state verification failed",
            ));
        }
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
            if len >= TANS8_MIN_SYMS {
                assert_eq!(enc[0], MODE_TANS8, "len={len}");
            } else if len >= 4 {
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
        assert_eq!(enc[0], MODE_TANS8);
        let mut dec = Vec::new();
        decode_rans_bytes(&enc, skewed.len(), &mut dec).unwrap();
        assert_eq!(dec, skewed);

        // Uniform all-256-symbol byte stream
        let uniform: Vec<u8> = (0..2048).map(|i| (i & 0xFF) as u8).collect();
        enc.clear();
        encode_rans_bytes(&uniform, &mut enc);
        assert_eq!(enc[0], MODE_TANS8);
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
            } else if len >= TANS8_MIN_SYMS {
                assert_eq!(enc[0], MODE_TANS8, "len={len}");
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
        assert_eq!(enc[0], MODE_TANS8);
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
        assert_eq!(enc[0], MODE_TANS8);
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
        bad_mode[0] = 4;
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

    #[test]
    fn tans8_roundtrip_lengths_chunks_and_all_slow() {
        let mut lut = [0u32; RANS_LUT_LEN];
        let mut enc = Vec::new();
        let mut dec_u32 = Vec::new();

        // Sweep edge/tail lengths from 1..=2049, covering every mod-8 tail around 256, 512, 1024, 2048.
        let mut lengths: Vec<usize> = (1..=33).collect();
        lengths.extend([
            63, 64, 65, 127, 128, 129, 250, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264,
            511, 512, 513, 1023, 1024, 1025, 1031, 1032, 1033, 2047, 2048, 2049,
        ]);
        for &len in &lengths {
            let data: Vec<u32> = (0..len)
                .map(|i| match i % 13 {
                    0..=6 => (i % 6) as u32,
                    7 => 63,
                    8 => 64 + ((i * 11) % 1900) as u32,
                    9 => 2048 + ((i * 73) % 50_000) as u32,
                    10 => 131_070,
                    _ => 0,
                })
                .collect();
            enc.clear();
            encode_rans_residuals(&data, &mut enc);
            if len == 1 {
                assert_eq!(enc[0], MODE_CONST);
            } else if len >= TANS8_MIN_SYMS {
                assert_eq!(enc[0], MODE_TANS8, "len={len}");
            } else {
                assert_eq!(enc[0], MODE_TANS4, "len={len}");
            }
            decode_rans_residuals(&enc, len, &mut dec_u32).unwrap();
            assert_eq!(dec_u32, data, "u32 roundtrip len={len}");

            let expected_i32: Vec<i32> = data.iter().map(|&v| zigzag_decode_u32(v)).collect();
            // Exercise multiple chunk sizes (4, 12, 256, 1024) including non-multiples of 8.
            for &chunk_sz in &[4usize, 12, 256, 1024] {
                let mut dec = RansResidualDecoder::new(&enc, len, &mut lut).unwrap();
                let mut got_i32 = Vec::with_capacity(len);
                let mut buf = vec![0i32; chunk_sz];
                loop {
                    let n = dec.decode_chunk_i32(&mut buf).unwrap();
                    if n == 0 {
                        break;
                    }
                    got_i32.extend_from_slice(&buf[..n]);
                }
                dec.finish().unwrap();
                assert_eq!(got_i32, expected_i32, "len={len} chunk_sz={chunk_sz}");
            }
        }

        // Stress bit-13 piggyback with 100% slow symbols where both streams exceed 1032 B so
        // decode_tans8_block_1024, decode_tans8_block_256, decode_tans8_var_i32, and checked tail
        // all execute and invoke fix_slow_slice_i32.
        let all_slow: Vec<u32> = (0..12_301u32)
            .map(|i| 64 + ((i * 997) % (131_070 - 64)))
            .collect();
        enc.clear();
        encode_rans_residuals(&all_slow, &mut enc);
        assert_eq!(enc[0], MODE_TANS8);
        let present = enc[1] as usize + 1;
        let mut hdr_end = 3usize;
        for _ in 0..present {
            hdr_end += 1;
            let _ = read_freq_varint(&enc, &mut hdr_end).unwrap();
        }
        let sa_len = u32::from_le_bytes(enc[hdr_end..hdr_end + 4].try_into().unwrap()) as usize;
        let sb_len = u32::from_le_bytes(enc[hdr_end + 4..hdr_end + 8].try_into().unwrap()) as usize;
        assert!(
            sa_len >= 1032 && sb_len >= 1032,
            "expected both streams >= 1032 B to exercise 1024-symbol kernel, got sa={sa_len} sb={sb_len}"
        );
        let expected_slow: Vec<i32> = all_slow.iter().map(|&v| zigzag_decode_u32(v)).collect();
        let mut dec = RansResidualDecoder::new(&enc, all_slow.len(), &mut lut).unwrap();
        let mut got_slow = Vec::with_capacity(all_slow.len());
        let mut buf = [0i32; 1024];
        loop {
            let n = dec.decode_chunk_i32(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            got_slow.extend_from_slice(&buf[..n]);
        }
        dec.finish().unwrap();
        assert_eq!(got_slow, expected_slow);
    }

    #[test]
    fn legacy_tans4_large_stream_decode_compatibility() {
        // Explicitly construct a v0.2.0 MODE_TANS4 stream with >= 256 symbols and verify decode.
        let data: Vec<u32> = (0..1037u32)
            .map(|i| match i % 10 {
                0..=5 => i % 5,
                6 => 63,
                7 => 64 + (i * 5) % 1000,
                8 => 4096 + (i * 31) % 20_000,
                _ => 131_070,
            })
            .collect();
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

        let mut legacy_tans4 = Vec::new();
        encode_syms_tans4_with_counts::<RESIDUAL_ALPHABET>(
            &syms,
            &counts,
            &extra,
            &mut legacy_tans4,
        );
        assert_eq!(legacy_tans4[0], MODE_TANS4);

        let mut dec_u32 = Vec::new();
        decode_rans_residuals(&legacy_tans4, data.len(), &mut dec_u32).unwrap();
        assert_eq!(dec_u32, data);

        let expected_i32: Vec<i32> = data.iter().map(|&v| zigzag_decode_u32(v)).collect();
        let mut lut = [0u32; RANS_LUT_LEN];
        let mut dec = RansResidualDecoder::new(&legacy_tans4, data.len(), &mut lut).unwrap();
        let mut got_i32 = Vec::new();
        let mut buf = [0i32; 1024];
        loop {
            let n = dec.decode_chunk_i32(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            got_i32.extend_from_slice(&buf[..n]);
        }
        dec.finish().unwrap();
        assert_eq!(got_i32, expected_i32);

        // Large legacy MODE_TANS4 byte stream
        let bytes: Vec<u8> = (0..1029)
            .map(|i| if i % 3 == 0 { 0xFF } else { (i * 41) as u8 })
            .collect();
        let mut bcounts = [0u32; BYTE_ALPHABET];
        for &b in &bytes {
            bcounts[b as usize] += 1;
        }
        let mut legacy_bytes = Vec::new();
        encode_syms_tans4_with_counts::<BYTE_ALPHABET>(&bytes, &bcounts, &[], &mut legacy_bytes);
        assert_eq!(legacy_bytes[0], MODE_TANS4);
        let mut dec_bytes = Vec::new();
        decode_rans_bytes(&legacy_bytes, bytes.len(), &mut dec_bytes).unwrap();
        assert_eq!(dec_bytes, bytes);
    }

    #[test]
    fn tans8_adversarial_corrupt_and_truncated_streams() {
        let mut lut = [0u32; RANS_LUT_LEN];

        let try_dec_res =
            |buf: &[u8], count: usize, lut: &mut [u32; RANS_LUT_LEN]| -> Result<(), DepthError> {
                let mut dec = RansResidualDecoder::new(buf, count, lut)?;
                let mut tmp = [0i32; 1024];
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

        let data: Vec<u32> = (0..1100u32)
            .map(|i| if i % 9 == 0 { 100 + i * 7 } else { i % 11 })
            .collect();
        let mut enc_res = Vec::new();
        encode_rans_residuals(&data, &mut enc_res);
        assert_eq!(enc_res[0], MODE_TANS8);

        // Every strict prefix truncation must cleanly return Err (never panic).
        for cut in 0..enc_res.len() {
            assert!(
                try_dec_res(&enc_res[..cut], data.len(), &mut lut).is_err(),
                "expected Err on truncated tANS8 residual stream cut={cut}/{}",
                enc_res.len()
            );
        }

        // Trailing garbage byte
        let mut with_trail = enc_res.clone();
        with_trail.push(0);
        assert!(try_dec_res(&with_trail, data.len(), &mut lut).is_err());

        // Invalid padding flags (bit 3 or bit 7 set)
        for &bad_f in &[0x08u8, 0x80u8, 0xFFu8] {
            let mut bad_flags = enc_res.clone();
            bad_flags[2] = bad_f;
            assert!(try_dec_res(&bad_flags, data.len(), &mut lut).is_err());
        }

        // Locate header end, stream_a start, and stream_b start
        let present = enc_res[1] as usize + 1;
        let mut hdr_end = 3usize;
        for _ in 0..present {
            hdr_end += 1;
            let _ = read_freq_varint(&enc_res, &mut hdr_end).unwrap();
        }
        let sa_len = u32::from_le_bytes(enc_res[hdr_end..hdr_end + 4].try_into().unwrap()) as usize;
        let sb_len =
            u32::from_le_bytes(enc_res[hdr_end + 4..hdr_end + 8].try_into().unwrap()) as usize;
        let sa_start = hdr_end + 28;
        let sb_start = sa_start + sa_len;

        // Nonzero padding bits in stream_a and stream_b
        let mut found_pad_a = false;
        let mut found_pad_b = false;
        for len in 256..310usize {
            let sample: Vec<u32> = (0..len as u32).map(|i| i % 7).collect();
            let mut s = Vec::new();
            encode_rans_residuals(&sample, &mut s);
            assert_eq!(s[0], MODE_TANS8);
            let pa = s[2] & 0x07;
            let pb = (s[2] >> 4) & 0x07;
            let p_cnt = s[1] as usize + 1;
            let mut h = 3usize;
            for _ in 0..p_cnt {
                h += 1;
                let _ = read_freq_varint(&s, &mut h).unwrap();
            }
            let la = u32::from_le_bytes(s[h..h + 4].try_into().unwrap()) as usize;
            if pa > 0 && !found_pad_a {
                let mut bad = s.clone();
                bad[h + 28] |= 1;
                assert!(try_dec_res(&bad, sample.len(), &mut lut).is_err());
                found_pad_a = true;
            }
            if pb > 0 && !found_pad_b {
                let mut bad = s.clone();
                bad[h + 28 + la] |= 1;
                assert!(try_dec_res(&bad, sample.len(), &mut lut).is_err());
                found_pad_b = true;
            }
            if found_pad_a && found_pad_b {
                break;
            }
        }
        assert!(found_pad_a && found_pad_b);

        // Corrupting the tail byte of stream_a or stream_b must fail final-state or length verification
        let mut flip_a = enc_res.clone();
        flip_a[sa_start + sa_len - 1] ^= 0xFF;
        assert!(try_dec_res(&flip_a, data.len(), &mut lut).is_err());

        let mut flip_b = enc_res.clone();
        flip_b[sb_start + sb_len - 1] ^= 0xFF;
        assert!(try_dec_res(&flip_b, data.len(), &mut lut).is_err());

        // Out-of-range initial state (>= PROB_SCALE) in lane 0 and lane 7
        let mut bad_st0 = enc_res.clone();
        bad_st0[hdr_end + 12..hdr_end + 14].copy_from_slice(&2048u16.to_le_bytes());
        assert!(try_dec_res(&bad_st0, data.len(), &mut lut).is_err());

        let mut bad_st7 = enc_res.clone();
        bad_st7[hdr_end + 26..hdr_end + 28].copy_from_slice(&2048u16.to_le_bytes());
        assert!(try_dec_res(&bad_st7, data.len(), &mut lut).is_err());

        // Wrong symbol counts
        assert!(try_dec_res(&enc_res, data.len() - 1, &mut lut).is_err());
        assert!(try_dec_res(&enc_res, data.len() + 8, &mut lut).is_err());
        assert!(try_dec_res(&enc_res, 0, &mut lut).is_err());

        // Corrupt frequency tables for MODE_TANS8
        assert!(try_dec_res(&[MODE_TANS8, 0, 0, 0, 0], 8, &mut lut).is_err());
        assert!(try_dec_res(
            &[MODE_TANS8, 1, 0, 0, 0xFF, 0x07, 0, 0xFF, 0x07],
            8,
            &mut lut
        )
        .is_err());
        assert!(try_dec_res(
            &[MODE_TANS8, 1, 0, 80, 0xFF, 0x07, 0, 0xFF, 0x07],
            8,
            &mut lut
        )
        .is_err());
        assert!(try_dec_res(&[MODE_TANS8, 1, 0, 0, 10, 1, 10], 8, &mut lut).is_err());

        // Crafted MODE_CONST with extra_len near u32::MAX (would wrap `6 + extra_len` on 32-bit wasm32)
        for &bad_extra in &[u32::MAX, u32::MAX - 5, u32::MAX - 6] {
            let mut crafted = vec![MODE_CONST, 64];
            crafted.extend_from_slice(&bad_extra.to_le_bytes());
            assert!(try_dec_res(&crafted, 8, &mut lut).is_err());
        }

        // Byte stream truncations and corruptions for MODE_TANS8
        let bdata: Vec<u8> = (0..521).map(|i| (i * 23) as u8).collect();
        let mut enc_b = Vec::new();
        encode_rans_bytes(&bdata, &mut enc_b);
        assert_eq!(enc_b[0], MODE_TANS8);
        let mut out_b = Vec::new();
        for cut in 0..enc_b.len() {
            assert!(
                decode_rans_bytes(&enc_b[..cut], bdata.len(), &mut out_b).is_err(),
                "expected Err on truncated tANS8 byte stream cut={cut}/{}",
                enc_b.len()
            );
        }
        let mut bad_btrail = enc_b.clone();
        bad_btrail.push(0x99);
        assert!(decode_rans_bytes(&bad_btrail, bdata.len(), &mut out_b).is_err());
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    #[test]
    fn tans8_bmi2_matches_scalar_bit_identically() {
        if !bmi2_x86::has_bmi2() {
            return;
        }
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };
        // Build mixed fast + slow residual streams covering 1024-block, 256-block, var, and tail.
        for &(name, len, slow_pct) in &[
            ("all_fast_2300", 2300usize, 0u32),
            ("mixed_rgbd_2573", 2573, 5),
            ("heavy_slow_1541", 1541, 45),
            ("all_slow_1300", 1300, 100),
        ] {
            let mut seed = 0xB120_C0DEu64 ^ (len as u64) ^ ((slow_pct as u64) << 24);
            let mut zz = Vec::with_capacity(len);
            for _ in 0..len {
                let r = next_u32(&mut seed) % 100;
                if r < slow_pct {
                    zz.push(64 + (next_u32(&mut seed) % 6000));
                } else {
                    zz.push(next_u32(&mut seed) % 12);
                }
            }

            // 1. Verify classify_residuals_sse2 matches scalar classification + histogram.
            let mut c_simd = [0u32; RESIDUAL_ALPHABET];
            let mut extra_simd = Vec::new();
            let syms_simd =
                unsafe { bmi2_x86::classify_residuals_sse2(&zz, &mut c_simd, &mut extra_simd) };

            let mut c_ref = [0u32; RESIDUAL_ALPHABET];
            let mut extra_ref = Vec::new();
            let mut syms_ref = vec![0u8; len];
            let mut bb = 0u64;
            let mut bc = 0u32;
            classify_slow_quad(
                &zz,
                &mut syms_ref,
                &mut c_ref,
                &mut bb,
                &mut bc,
                &mut extra_ref,
            );
            if bc > 0 {
                extra_ref.push((bb & 0xFF) as u8);
            }
            assert_eq!(syms_simd, syms_ref, "{name}: syms mismatch");
            assert_eq!(c_simd, c_ref, "{name}: histogram mismatch");
            assert_eq!(extra_simd, extra_ref, "{name}: extra_bytes mismatch");

            // 2. Verify BMI2 backwards-LE encoder matches scalar encode_tans8_half + extend_reversed byte-for-byte.
            let mut enc_bmi2 = Vec::new();
            encode_syms_tans8_with_counts::<RESIDUAL_ALPHABET>(
                &syms_ref,
                &c_ref,
                &extra_ref,
                &mut enc_bmi2,
            );
            assert_eq!(enc_bmi2[0], MODE_TANS8, "{name}: expected MODE_TANS8");

            // Re-encode with the scalar half-stream encoder and verify exact byte-for-byte match.
            let mut freqs = [0u16; RESIDUAL_ALPHABET];
            let (present, const_sym) = normalize_freqs(&c_ref, syms_ref.len() as u64, &mut freqs);
            assert!(const_sym.is_none());
            let mut table_symbol = [0u8; PROB_SCALE as usize];
            let mut table = [Tans8EncSym::ZERO; 256];
            let mut sym_pos = [0u16; 256];
            let mut pos = 0usize;
            let mut cum = 0usize;
            for (s, &freq) in freqs.iter().enumerate() {
                let f = freq as usize;
                if f == 0 {
                    continue;
                }
                let k = 31 - (f as u32).leading_zeros();
                let hi_bits = PROB_BITS - k;
                let split = ((f as u32) << hi_bits) - PROB_SCALE;
                table[s] = Tans8EncSym {
                    delta_nb_bits: (((hi_bits << 12) - split) - PROB_SCALE) as u16,
                    delta_find: (cum as i32 - f as i32) as i16,
                };
                sym_pos[s] = cum as u16;
                for _ in 0..f {
                    table_symbol[pos] = s as u8;
                    pos = (pos + TANS_STEP) & PROB_MASK_USIZE;
                }
                cum += f;
            }
            let mut state_table_biased = [0u16; PROB_SCALE as usize];
            for (u, &sym_u8) in table_symbol.iter().enumerate() {
                let s = sym_u8 as usize;
                let idx = sym_pos[s] as usize;
                sym_pos[s] = (idx + 1) as u16;
                state_table_biased[idx & PROB_MASK_USIZE] = (u + PROB_SCALE as usize) as u16;
            }
            let mut sta = [PROB_SCALE; 4];
            let mut stb = [PROB_SCALE; 4];
            let mut acc_a = 0u64;
            let mut ab_a = 0u32;
            let mut acc_b = 0u64;
            let mut ab_b = 0u32;
            let mut rev_a = Vec::new();
            let mut rev_b = Vec::new();
            let full_len = syms_ref.len() & !7;
            let mut tail_i = syms_ref.len();
            while tail_i > full_len {
                tail_i -= 1;
                let lane = tail_i & 7;
                let e = table[syms_ref[tail_i] as usize];
                if lane < 4 {
                    let s = sta[lane];
                    let nb = (s + e.delta_nb_bits as u32) >> 12;
                    let q = s >> nb;
                    acc_a = (acc_a << nb) | ((s ^ (q << nb)) as u64);
                    ab_a += nb;
                    while ab_a >= 8 {
                        ab_a -= 8;
                        rev_a.push((acc_a >> ab_a) as u8);
                    }
                    sta[lane] = state_table_biased
                        [(q.wrapping_add(e.delta_find as i32 as u32) & PROB_MASK) as usize]
                        as u32;
                } else {
                    let s = stb[lane - 4];
                    let nb = (s + e.delta_nb_bits as u32) >> 12;
                    let q = s >> nb;
                    acc_b = (acc_b << nb) | ((s ^ (q << nb)) as u64);
                    ab_b += nb;
                    while ab_b >= 8 {
                        ab_b -= 8;
                        rev_b.push((acc_b >> ab_b) as u8);
                    }
                    stb[lane - 4] = state_table_biased
                        [(q.wrapping_add(e.delta_find as i32 as u32) & PROB_MASK) as usize]
                        as u32;
                }
            }
            let mut buf_a = [0u8; 1032];
            let mut buf_b = [0u8; 1032];
            for block in syms_ref[..full_len].rchunks(1024) {
                let nb = encode_tans8_half::<4>(
                    &table,
                    &state_table_biased,
                    block,
                    &mut stb,
                    &mut acc_b,
                    &mut ab_b,
                    &mut buf_b,
                );
                let na = encode_tans8_half::<0>(
                    &table,
                    &state_table_biased,
                    block,
                    &mut sta,
                    &mut acc_a,
                    &mut ab_a,
                    &mut buf_a,
                );
                rev_b.extend_from_slice(&buf_b[..nb]);
                rev_a.extend_from_slice(&buf_a[..na]);
            }
            let pad_a = if ab_a > 0 {
                let pad = 8 - ab_a;
                rev_a.push(((acc_a & ((1u64 << ab_a) - 1)) << pad) as u8);
                pad
            } else {
                0
            };
            let pad_b = if ab_b > 0 {
                let pad = 8 - ab_b;
                rev_b.push(((acc_b & ((1u64 << ab_b) - 1)) << pad) as u8);
                pad
            } else {
                0
            };
            let mut enc_scalar = Vec::new();
            enc_scalar.push(MODE_TANS8);
            enc_scalar.push((present - 1) as u8);
            enc_scalar.push((pad_a as u8) | ((pad_b as u8) << 4));
            for (s, &f) in freqs.iter().enumerate() {
                if f > 0 {
                    enc_scalar.push(s as u8);
                    write_freq_varint(&mut enc_scalar, f - 1);
                }
            }
            enc_scalar.extend_from_slice(&(rev_a.len() as u32).to_le_bytes());
            enc_scalar.extend_from_slice(&(rev_b.len() as u32).to_le_bytes());
            enc_scalar.extend_from_slice(&(extra_ref.len() as u32).to_le_bytes());
            for lane_state in sta {
                enc_scalar.extend_from_slice(&((lane_state - PROB_SCALE) as u16).to_le_bytes());
            }
            for lane_state in stb {
                enc_scalar.extend_from_slice(&((lane_state - PROB_SCALE) as u16).to_le_bytes());
            }
            extend_reversed(&mut enc_scalar, &rev_a);
            extend_reversed(&mut enc_scalar, &rev_b);
            enc_scalar.extend_from_slice(&extra_ref);
            assert_eq!(
                enc_bmi2, enc_scalar,
                "{name}: BMI2 and scalar MODE_TANS8 encoded streams differ"
            );

            // 3. Verify BMI2 decode kernels match scalar kernels bit-identically.
            let mut lut = [0u32; PROB_SCALE as usize];
            let mut hdr_pos = 1usize;
            let hdr =
                parse_tans8_header::<RESIDUAL_ALPHABET, true>(&enc_bmi2, &mut hdr_pos, &mut lut)
                    .unwrap();
            let sa = &enc_bmi2[hdr_pos..hdr_pos + hdr.stream_a_len];
            let sb = &enc_bmi2
                [hdr_pos + hdr.stream_a_len..hdr_pos + hdr.stream_a_len + hdr.stream_b_len];
            let extra = &enc_bmi2[hdr_pos + hdr.stream_a_len + hdr.stream_b_len..];

            // Decode full stream via BMI2 path (RansResidualDecoder).
            let mut out_bmi2 = vec![0i32; len];
            {
                let mut lut_d = [0u32; RANS_LUT_LEN];
                let mut dec = RansResidualDecoder::new(&enc_bmi2, len, &mut lut_d).unwrap();
                let n = dec.decode_chunk_i32(&mut out_bmi2).unwrap();
                assert_eq!(n, len);
                dec.finish().unwrap();
            }

            // Decode full stream via explicit scalar kernels (512 + 256 + var + checked tail).
            let mut out_scalar = vec![0i32; len];
            let mut st_s = hdr.st;
            let mut wpa = 0usize;
            let mut wpb = 0usize;
            let mut boa = hdr.pad_a;
            let mut bob = hdr.pad_b;
            let mut br = BitReader::new(extra);
            let mut off = 0usize;
            while len - off >= 512 && sa.len() - wpa >= 520 && sb.len() - wpb >= 520 {
                let sa_blk: &[u8; 520] = sa[wpa..wpa + 520].try_into().unwrap();
                let sb_blk: &[u8; 520] = sb[wpb..wpb + 520].try_into().unwrap();
                let sub: &mut [i32; 512] = (&mut out_scalar[off..off + 512]).try_into().unwrap();
                let mut sta_d = [st_s[0], st_s[1], st_s[2], st_s[3]];
                let mut stb_d = [st_s[4], st_s[5], st_s[6], st_s[7]];
                let (ba, sa_slow) =
                    decode_tans8_half_512_scalar::<0>(&lut, sa_blk, &mut sta_d, boa as usize, sub);
                let (bb, sb_slow) =
                    decode_tans8_half_512_scalar::<4>(&lut, sb_blk, &mut stb_d, bob as usize, sub);
                st_s = [
                    sta_d[0], sta_d[1], sta_d[2], sta_d[3], stb_d[0], stb_d[1], stb_d[2], stb_d[3],
                ];
                wpa += ba >> 3;
                boa = (ba & 7) as u32;
                wpb += bb >> 3;
                bob = (bb & 7) as u32;
                if sa_slow || sb_slow {
                    fix_slow_slice_i32(sub, &mut br).unwrap();
                }
                off += 512;
            }
            while len - off >= 256 && sa.len() - wpa >= 264 && sb.len() - wpb >= 264 {
                let sa_blk: &[u8; 264] = sa[wpa..wpa + 264].try_into().unwrap();
                let sb_blk: &[u8; 264] = sb[wpb..wpb + 264].try_into().unwrap();
                let sub: &mut [i32; 256] = (&mut out_scalar[off..off + 256]).try_into().unwrap();
                let mut sta_d = [st_s[0], st_s[1], st_s[2], st_s[3]];
                let mut stb_d = [st_s[4], st_s[5], st_s[6], st_s[7]];
                let (ba, sa_slow) =
                    decode_tans8_half_256_scalar::<0>(&lut, sa_blk, &mut sta_d, boa as usize, sub);
                let (bb, sb_slow) =
                    decode_tans8_half_256_scalar::<4>(&lut, sb_blk, &mut stb_d, bob as usize, sub);
                st_s = [
                    sta_d[0], sta_d[1], sta_d[2], sta_d[3], stb_d[0], stb_d[1], stb_d[2], stb_d[3],
                ];
                wpa += ba >> 3;
                boa = (ba & 7) as u32;
                wpb += bb >> 3;
                bob = (bb & 7) as u32;
                if sa_slow || sb_slow {
                    fix_slow_slice_i32(sub, &mut br).unwrap();
                }
                off += 256;
            }
            if len - off >= 8 {
                let (done, had_slow) = decode_tans8_var_i32_scalar(
                    &lut,
                    sa,
                    sb,
                    &mut st_s,
                    &mut wpa,
                    &mut wpb,
                    &mut boa,
                    &mut bob,
                    &mut out_scalar[off..],
                );
                if had_slow {
                    fix_slow_slice_i32(&mut out_scalar[off..off + done], &mut br).unwrap();
                }
                off += done;
            }
            let mut lane = 0usize;
            while off < len {
                out_scalar[off] = tans8_step_checked_i32(
                    &lut, sa, sb, &mut st_s, &mut wpa, &mut wpb, &mut boa, &mut bob, lane, &mut br,
                )
                .unwrap();
                off += 1;
                lane = (lane + 1) & 7;
            }
            assert_eq!(st_s, [0; 8], "{name}: scalar final state mismatch");
            assert_eq!(wpa, sa.len());
            assert_eq!(wpb, sb.len());
            assert_eq!(boa, 0);
            assert_eq!(bob, 0);
            br.finish().unwrap();
            assert_eq!(
                out_bmi2, out_scalar,
                "{name}: BMI2 and scalar decoded residuals differ"
            );
            let expected_i32: Vec<i32> = zz.iter().map(|&v| zigzag_decode_u32(v)).collect();
            assert_eq!(out_bmi2, expected_i32, "{name}: decoded != ground truth");
        }

        // 4. Verify BMI2 vs scalar byte decoder bit-identity.
        let bdata: Vec<u8> = (0..1037)
            .map(|i| ((i * 37 + (i >> 3)) & 0xFF) as u8)
            .collect();
        let mut enc_b = Vec::new();
        encode_rans_bytes(&bdata, &mut enc_b);
        assert_eq!(enc_b[0], MODE_TANS8);
        let mut lut_b = [0u32; PROB_SCALE as usize];
        let mut bpos = 1usize;
        let bhdr =
            parse_tans8_header::<BYTE_ALPHABET, false>(&enc_b, &mut bpos, &mut lut_b).unwrap();
        let bsa = &enc_b[bpos..bpos + bhdr.stream_a_len];
        let bsb = &enc_b[bpos + bhdr.stream_a_len..bpos + bhdr.stream_a_len + bhdr.stream_b_len];
        let full_b = bdata.len() & !7;

        let mut dst_bmi2 = vec![0u8; full_b];
        let mut st_b = bhdr.st;
        let (mut wpa_b, mut wpb_b, mut boa_b, mut bob_b) = (0usize, 0usize, bhdr.pad_a, bhdr.pad_b);
        unsafe {
            bmi2_x86::decode_tans8_octets_bytes_bmi2(
                &lut_b,
                bsa,
                bsb,
                &mut st_b,
                &mut wpa_b,
                &mut wpb_b,
                &mut boa_b,
                &mut bob_b,
                &mut dst_bmi2,
            )
            .unwrap();
        }

        let mut dst_scalar = vec![0u8; full_b];
        let mut st_bs = bhdr.st;
        let (mut wpa_bs, mut wpb_bs, mut boa_bs, mut bob_bs) =
            (0usize, 0usize, bhdr.pad_a, bhdr.pad_b);
        decode_tans8_octets_bytes_scalar(
            &lut_b,
            bsa,
            bsb,
            &mut st_bs,
            &mut wpa_bs,
            &mut wpb_bs,
            &mut boa_bs,
            &mut bob_bs,
            &mut dst_scalar,
        )
        .unwrap();

        assert_eq!(dst_bmi2, dst_scalar);
        assert_eq!(dst_bmi2, &bdata[..full_b]);
        assert_eq!(st_b, st_bs);
        assert_eq!(
            (wpa_b, wpb_b, boa_b, bob_b),
            (wpa_bs, wpb_bs, boa_bs, bob_bs)
        );
    }

    #[test]
    fn bit_reader_single_peek_fast_tail_and_errors() {
        // Pack mixed widths (0..=16 bits) crossing both the >=8-byte fast path and <8-byte tail.
        let widths_and_vals: &[(u8, u32)] = &[
            (0, 0),
            (5, 0x1A),
            (16, 0xBEEF),
            (1, 1),
            (11, 0x5A3),
            (7, 0x7F),
            (16, 0xCAFE),
            (9, 0x155),
            (13, 0x1ABC),
            (6, 0x2D),
            (15, 0x7001),
            (3, 5),
        ];
        let mut bytes = Vec::new();
        let mut acc = 0u64;
        let mut bits = 0u32;
        for &(w, v) in widths_and_vals {
            acc |= (v as u64) << bits;
            bits += w as u32;
            while bits >= 8 {
                bytes.push((acc & 0xFF) as u8);
                acc >>= 8;
                bits -= 8;
            }
        }
        if bits > 0 {
            bytes.push((acc & 0xFF) as u8);
        }

        // Exact roundtrip
        let mut br = BitReader::new(&bytes);
        for &(w, expected) in widths_and_vals {
            assert_eq!(br.read_bits(w).unwrap(), expected);
        }
        br.finish().unwrap();

        // Nonzero padding bit in final partial byte must fail
        if bits > 0 {
            let mut bad_pad = bytes.clone();
            *bad_pad.last_mut().unwrap() |= 1u8 << bits;
            let mut br_pad = BitReader::new(&bad_pad);
            for &(w, expected) in widths_and_vals {
                assert_eq!(br_pad.read_bits(w).unwrap(), expected);
            }
            assert!(matches!(br_pad.finish(), Err(DepthError::CorruptStream(_))));
        }

        // Trailing zero byte must fail
        let mut trailing = bytes.clone();
        trailing.push(0);
        let mut br_trail = BitReader::new(&trailing);
        for &(w, expected) in widths_and_vals {
            assert_eq!(br_trail.read_bits(w).unwrap(), expected);
        }
        assert!(matches!(
            br_trail.finish(),
            Err(DepthError::CorruptStream(_))
        ));

        // Truncated stream must return Truncated on final read
        let mut br_trunc = BitReader::new(&bytes[..bytes.len() - 1]);
        let mut saw_trunc = false;
        for &(w, _) in widths_and_vals {
            if let Err(DepthError::Truncated(_)) = br_trunc.read_bits(w) {
                saw_trunc = true;
                break;
            }
        }
        assert!(saw_trunc, "expected Truncated error on shortened buffer");

        // Empty stream with 0-bit read succeeds; 1-bit read returns Truncated
        let mut br_empty = BitReader::new(&[]);
        assert_eq!(br_empty.read_bits(0).unwrap(), 0);
        br_empty.finish().unwrap();
        assert!(matches!(
            br_empty.read_bits(1),
            Err(DepthError::Truncated(_))
        ));
    }
}
