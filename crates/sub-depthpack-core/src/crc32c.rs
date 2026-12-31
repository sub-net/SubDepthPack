//! CRC32C (Castagnoli) with hardware acceleration and a slicing-by-four fallback.

const POLY: u32 = 0x82F6_3B78;

const fn make_tables() -> [[u32; 256]; 4] {
    let mut tables = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut t = 1usize;
    while t < 4 {
        let mut idx = 0usize;
        while idx < 256 {
            let prev = tables[t - 1][idx];
            tables[t][idx] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            idx += 1;
        }
        t += 1;
    }
    tables
}

static TABLES: [[u32; 256]; 4] = make_tables();

/// Compute the Castagnoli CRC32C over `data`.
pub fn crc32c(data: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if crate::x86::has_sse42() {
        // SAFETY: SSE4.2 provides CRC32 on x86_64.
        return unsafe { x86_crc(data) };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        #[cfg(feature = "std")]
        let crc = std::arch::is_aarch64_feature_detected!("crc");
        #[cfg(not(feature = "std"))]
        let crc = cfg!(target_feature = "crc");
        if crc {
            // SAFETY: the CPU supports the CRC extension.
            return unsafe { arm_crc(data) };
        }
    }
    scalar(data)
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "crc")]
unsafe fn arm_crc(data: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32cb, __crc32cd};
    let mut crc = !0;
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        crc = __crc32cd(crc, u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    for &b in chunks.remainder() {
        crc = __crc32cb(crc, b);
    }
    !crc
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "sse4.2")]
unsafe fn x86_crc(mut data: &[u8]) -> u32 {
    use core::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let mut crc = u32::MAX as u64;
    if data.len() >= 512 && crate::x86::has_avx512f() && crate::x86::has_vpclmul() {
        let mut lanes = [0u64; 8];
        let n = data.len() & !63;
        // SAFETY: the feature checks cover ZMM state and VPCLMULQDQ. Each
        // iteration reads exactly one full 64-byte chunk and writes 8 u64s.
        unsafe { fold_512(&data[..n], &mut lanes) };
        crc = 0;
        for word in lanes {
            crc = _mm_crc32_u64(crc, word);
        }
        data = &data[n..];
    }
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        crc = _mm_crc32_u64(crc, u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    let mut crc = crc as u32;
    for &b in chunks.remainder() {
        crc = _mm_crc32_u8(crc, b);
    }
    !crc
}

// Carry-less multiplication shifts four independent 128-bit lanes forward by
// 512 bits. In reflected bit order the high half already starts 64 bits later.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
unsafe fn fold_512(data: &[u8], lanes: &mut [u64; 8]) {
    const fn shift(n: usize) -> u64 {
        let mut v = 1u32;
        let mut i = 0;
        while i < n {
            v = (v >> 1) ^ ((v & 1).wrapping_neg() & POLY);
            i += 1;
        }
        v as u64
    }
    const K: [u64; 2] = [shift(512), shift(448)];
    assert!(data.len() >= 128 && data.len() & 63 == 0);
    // SAFETY: see caller. Explicit ZMM registers allow building with Rust 1.87.
    unsafe {
        core::arch::asm!(
            "vbroadcasti32x4 zmm1, [{k}]",
            "vmovd xmm0, {seed:e}",
            "vpxord zmm0, zmm0, [{src}]",
            "add {src}, 64",
            "2:",
            "vpclmulqdq zmm2, zmm0, zmm1, 0",
            "vpclmulqdq zmm0, zmm0, zmm1, 17",
            "vpternlogd zmm0, zmm2, [{src}], 0x96",
            "add {src}, 64",
            "cmp {src}, {end}",
            "jb 2b",
            "vmovdqu64 [{dst}], zmm0",
            src = inout(reg) data.as_ptr() => _,
            end = in(reg) data.as_ptr().add(data.len()),
            seed = in(reg) u32::MAX, k = in(reg) K.as_ptr(), dst = in(reg) lanes.as_mut_ptr(),
            out("zmm0") _, out("zmm1") _, out("zmm2") _, options(nostack)
        );
    }
}

fn scalar(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    let mut chunks = data.chunks_exact(4);
    for chunk in &mut chunks {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        crc = TABLES[3][(word & 0xFF) as usize]
            ^ TABLES[2][((word >> 8) & 0xFF) as usize]
            ^ TABLES[1][((word >> 16) & 0xFF) as usize]
            ^ TABLES[0][((word >> 24) & 0xFF) as usize];
    }
    for &b in chunks.remainder() {
        crc = TABLES[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::crc32c;

    #[test]
    fn unaligned_crc_and_fold_boundaries() {
        let data: alloc::vec::Vec<_> = (0..2050).map(|i| (i * 193 + i / 7) as u8).collect();
        for n in (0..=640).chain(1984..=2048) {
            assert_eq!(crc32c(&data[1..=n]), super::scalar(&data[1..=n]), "len={n}");
        }
    }

    #[test]
    fn standard_check_vector() {
        // RFC 3720 / iSCSI check vector for "123456789".
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b""), 0x0000_0000);
    }
}
