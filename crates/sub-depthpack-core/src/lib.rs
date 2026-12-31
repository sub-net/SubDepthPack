//! `sub-depthpack-core`: `#![no_std]` + `alloc` lossless (and optional bounded-quantization)
//! 16-bit depth, thermal, and LiDAR range scan codec (`SDP1`).
//!
//! # Spatial Orientation Contract
//! - Buffers are row-major `u16` slices indexed as `pixels[row * width + col]`.
//! - Origin is top-left: `row = 0` is the top scanline / top elevation ring (`+Y` downward),
//!   and `col = 0` is the leftmost pixel / azimuth `0` (`+X` rightward).
//! - Encode and decode preserve this exact coordinate frame without flips or transposes.

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86;

#[cfg(feature = "alice-lri")]
pub mod alice_lri;
mod codec;
mod crc32c;
mod mask;
mod pfor;
mod predict;
mod rans;
mod types;

#[cfg(feature = "alice-lri")]
pub use alice_lri::{
    decode_alri_frame, encode_alri, estimate_intrinsics, extract_sdp1_slice, project_frame,
    read_alri_header, unproject_frame, AliceLriConfig, AliceLriModel, AlriHeader, BeamIntrinsics,
    FidelityMode, ProjectedRangeFrame, ALRI_CALIB_ENTRY_LEN, ALRI_FLAG_HAS_COLLISIONS,
    ALRI_FLAG_HAS_DROPPED_PTS, ALRI_FLAG_HAS_RESIDUALS, ALRI_HEADER_LEN, ALRI_MAGIC, ALRI_VERSION,
    BEAM_FLAG_ESTIMATED_FALLBACK, MAX_AZIMUTH_COLS, MAX_BEAMS, MAX_COLLISION_POINTS,
    MIN_POINTS_FOR_HORIZ_FIT,
};
pub use codec::{
    decode_all, decode_all_into, decode_frame, decode_frame_into, encode_frame, encode_sequence,
    read_frame_index, read_header, DecodedFrameMeta,
};
pub use crc32c::crc32c;
pub use types::{
    ChannelKind, DecodedFrame, DepthError, DepthSpec, EncodeOptions, EntropyBackend,
    FrameIndexEntry, Predictor, SdpHeader, FLAG_ALL_VALID, FLAG_IS_P_FRAME, FLAG_USES_MED_2D,
    FLAG_USES_RECOIL_RANS, FRAME_HEADER_LEN, FRAME_INDEX_ENTRY_LEN, HEADER_LEN, MAGIC,
    MAX_PIXELS_PER_FRAME, VERSION,
};

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 32) as u32
    }

    #[test]
    fn lossless_roundtrip_all_modes_and_edge_shapes() {
        let cases: &[(&str, u32, u32, Vec<u16>)] = &[
            ("1x1_zero", 1, 1, vec![0]),
            ("1x1_max", 1, 1, vec![u16::MAX]),
            ("all_zero_7x5", 7, 5, vec![0; 35]),
            (
                "all_valid_edge_vals",
                8,
                2,
                vec![
                    1, 2, 32767, 32768, 65534, 65535, 1, 65535, 65535, 1, 32768, 32767, 2, 1,
                    65534, 3,
                ],
            ),
            ("non_mult_128_137x19", 137, 19, {
                let mut s = 0x1234_5678u64;
                let mut v = Vec::with_capacity(137 * 19);
                for r in 0..19u32 {
                    for c in 0..137u32 {
                        let roll = lcg(&mut s) % 10;
                        if roll < 5 {
                            v.push(0); // 50% Swiss-cheese invalid holes
                        } else {
                            let base = 2000 + r * 40 + c * 7;
                            let jitter = (lcg(&mut s) % 9) as i32 - 4;
                            v.push((base as i32 + jitter).clamp(1, 65535) as u16);
                        }
                    }
                }
                v
            }),
        ];

        for &(name, w, h, ref pixels) in cases {
            let spec = DepthSpec::new(w, h);
            for &pred in &[Predictor::HorizDelta, Predictor::Med2D, Predictor::Auto] {
                for &backend in &[
                    EntropyBackend::SimdPfor,
                    EntropyBackend::RecoilRans,
                    EntropyBackend::AutoSmallest,
                ] {
                    let opts = EncodeOptions {
                        predictor: pred,
                        backend,
                        quant_step: 1,
                        keyframe_interval: 1,
                    };
                    let sdp = encode_frame(&spec, pixels, &opts).unwrap_or_else(|e| {
                        panic!("encode failed for {name} {pred:?}/{backend:?}: {e}")
                    });
                    let decoded = decode_frame(&sdp, 0).unwrap_or_else(|e| {
                        panic!("decode failed for {name} {pred:?}/{backend:?}: {e}")
                    });
                    assert_eq!(
                        decoded.pixels, *pixels,
                        "mismatch for {name} {pred:?}/{backend:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn sequence_30_frames_ip_lossless_and_random_access() {
        let w = 131u32;
        let h = 23u32;
        let n = (w * h) as usize;
        let mut frames: Vec<Vec<u16>> = Vec::with_capacity(30);
        let mut seed = 0xCAFE_BABEu64;

        for t in 0..30u32 {
            let mut f = vec![0u16; n];
            for r in 0..h {
                for c in 0..w {
                    // Moving sky band + smooth surface + object edge
                    if r < 4 || ((c + t) % 29 == 0 && r > 10) {
                        f[(r * w + c) as usize] = 0;
                    } else {
                        let obj = if c > 40 + t / 2 && c < 70 + t / 2 && r > 8 {
                            1200u32
                        } else {
                            4500u32 + r * 35 + c * 3
                        };
                        let noise = (lcg(&mut seed) % 5) as i32 - 2;
                        f[(r * w + c) as usize] = (obj as i32 + noise).clamp(1, 65535) as u16;
                    }
                }
            }
            frames.push(f);
        }
        let refs: Vec<&[u16]> = frames.iter().map(|v| v.as_slice()).collect();
        let spec = DepthSpec {
            width: w,
            height: h,
            channel_kind: ChannelKind::LidarRangeMm,
            zero_value: 0,
            unit_scale_num: 1,
            unit_scale_den: 1000,
            unit_offset: 0,
        };

        for &pred in &[Predictor::HorizDelta, Predictor::Med2D] {
            for &backend in &[EntropyBackend::SimdPfor, EntropyBackend::RecoilRans] {
                let opts = EncodeOptions {
                    predictor: pred,
                    backend,
                    quant_step: 1,
                    keyframe_interval: 10,
                };
                let sdp = encode_sequence(&spec, &refs, &opts).unwrap();
                let all = decode_all(&sdp).unwrap();
                assert_eq!(all.len(), 30);
                for t in 0..30 {
                    assert_eq!(all[t].pixels, frames[t], "decode_all mismatch frame {t}");
                    assert_eq!(all[t].is_p_frame, t % 10 != 0);
                }
                // Random access to I-frame, mid-GOP P-frame, and last frame
                for &idx in &[0u32, 7, 10, 19, 29] {
                    let single = decode_frame(&sdp, idx).unwrap();
                    assert_eq!(single.pixels, frames[idx as usize]);
                }
            }
        }
    }

    #[test]
    fn orientation_asymmetric_landmarks_preserved() {
        // Verify row-major top-left origin (+X right, +Y down) using >= 3 asymmetric landmarks.
        let w = 16u32;
        let h = 12u32;
        let mut pixels = vec![0u16; (w * h) as usize];
        // Landmark 1: top-left (r=0, c=0)
        pixels[0] = 1111;
        // Landmark 2: top-right (r=0, c=15)
        pixels[15] = 2222;
        // Landmark 3: bottom-left (r=11, c=0)
        pixels[(11 * w) as usize] = 3333;
        // Landmark 4: off-center asymmetric L-shape near bottom-right
        pixels[(9 * w + 12) as usize] = 4444;
        pixels[(9 * w + 13) as usize] = 4455;
        pixels[(10 * w + 12) as usize] = 4466;

        let spec = DepthSpec::new(w, h);
        for &pred in &[Predictor::HorizDelta, Predictor::Med2D] {
            for &backend in &[EntropyBackend::SimdPfor, EntropyBackend::RecoilRans] {
                let opts = EncodeOptions {
                    predictor: pred,
                    backend,
                    quant_step: 1,
                    keyframe_interval: 1,
                };
                let sdp = encode_frame(&spec, &pixels, &opts).unwrap();
                let dec = decode_frame(&sdp, 0).unwrap();
                assert_eq!(dec.pixels[0], 1111);
                assert_eq!(dec.pixels[15], 2222);
                assert_eq!(dec.pixels[(11 * w) as usize], 3333);
                assert_eq!(dec.pixels[(9 * w + 12) as usize], 4444);
                assert_eq!(dec.pixels[(9 * w + 13) as usize], 4455);
                assert_eq!(dec.pixels[(10 * w + 12) as usize], 4466);
                // Confirm no transpose/flip placed landmarks at mirrored corners
                assert_eq!(dec.pixels[(11 * w + 15) as usize], 0);
            }
        }
    }

    #[test]
    fn quantized_error_bound_and_zero_preservation() {
        let w = 64u32;
        let h = 32u32;
        let mut f0 = vec![0u16; (w * h) as usize];
        let mut f1 = vec![0u16; (w * h) as usize];
        for i in 0..f0.len() {
            if i % 7 == 0 {
                f0[i] = 0;
                f1[i] = 0;
            } else {
                f0[i] = ((i * 37) % 65535 + 1) as u16;
                f1[i] = (f0[i] as i32 + (i % 5) as i32 - 2).clamp(1, 65535) as u16;
            }
        }
        let spec = DepthSpec::new(w, h);
        for &q in &[2u16, 4, 8, 16, 17, 100] {
            let opts = EncodeOptions {
                predictor: Predictor::Med2D,
                backend: EntropyBackend::SimdPfor,
                quant_step: q,
                keyframe_interval: 10,
            };
            let sdp = encode_sequence(&spec, &[&f0, &f1], &opts).unwrap();
            let dec = decode_all(&sdp).unwrap();
            let max_err = (q / 2) as i32;
            for (orig, rec) in [(&f0, &dec[0].pixels), (&f1, &dec[1].pixels)] {
                for (&v, &vhat) in orig.iter().zip(rec.iter()) {
                    if v == 0 {
                        assert_eq!(vhat, 0, "zero pixel not preserved for q={q}");
                    } else {
                        let err = (v as i32 - vhat as i32).abs();
                        assert!(
                            err <= max_err,
                            "quant error {err} > {max_err} for v={v} vhat={vhat} q={q}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn custom_zero_value_preserved() {
        let spec = DepthSpec {
            width: 16,
            height: 8,
            channel_kind: ChannelKind::ThermalMk,
            zero_value: 65535,
            unit_scale_num: 1,
            unit_scale_den: 100,
            unit_offset: -27315,
        };
        let mut pixels = vec![30000u16; 128];
        pixels[0] = 65535;
        pixels[63] = 0;
        pixels[127] = 65535;
        let opts = EncodeOptions::default();
        let sdp = encode_frame(&spec, &pixels, &opts).unwrap();
        let dec = decode_frame(&sdp, 0).unwrap();
        assert_eq!(dec.pixels, pixels);
        assert_eq!(dec.valid_count, 126);
    }

    #[test]
    fn adversarial_inputs_return_clean_errors() {
        let spec = DepthSpec::new(32, 16);
        let mut pixels = vec![1000u16; 512];
        pixels[0] = 0;
        pixels[17] = 0;
        let valid_pfor = encode_frame(
            &spec,
            &pixels,
            &EncodeOptions {
                predictor: Predictor::HorizDelta,
                backend: EntropyBackend::SimdPfor,
                quant_step: 1,
                keyframe_interval: 1,
            },
        )
        .unwrap();
        let valid_rans = encode_frame(
            &spec,
            &pixels,
            &EncodeOptions {
                predictor: Predictor::Med2D,
                backend: EntropyBackend::RecoilRans,
                quant_step: 1,
                keyframe_interval: 1,
            },
        )
        .unwrap();

        // 1. Corrupted header CRC32C
        let mut bad_crc = valid_pfor.clone();
        bad_crc[44] ^= 0xFF;
        assert!(matches!(
            decode_frame(&bad_crc, 0),
            Err(DepthError::InvalidHeader(_))
        ));

        // 2. unit_scale_den == 0 (with recomputed CRC)
        let mut bad_den = valid_pfor.clone();
        bad_den[28..32].copy_from_slice(&0u32.to_le_bytes());
        let crc = crc32c(&bad_den[0..44]);
        bad_den[44..48].copy_from_slice(&crc.to_le_bytes());
        assert!(matches!(
            decode_frame(&bad_den, 0),
            Err(DepthError::InvalidHeader(_))
        ));

        // 3. Out-of-range frame_idx
        assert_eq!(
            decode_frame(&valid_pfor, 1),
            Err(DepthError::FrameOutOfRange)
        );

        // 4. Truncated PFOR and rANS streams
        for stream in [&valid_pfor, &valid_rans] {
            for cut in [0, 10, 47, 48, 55, stream.len() - 1] {
                assert!(decode_frame(&stream[..cut], 0).is_err());
            }
        }

        // 5. valid_count > width * height
        let mut bad_vc = valid_pfor.clone();
        let fstart = HEADER_LEN + FRAME_INDEX_ENTRY_LEN;
        bad_vc[fstart + 1..fstart + 5].copy_from_slice(&9999u32.to_le_bytes());
        assert!(matches!(
            decode_frame(&bad_vc, 0),
            Err(DepthError::CorruptStream(_))
        ));

        // 6. Frame 0 marked as P-frame (referencing missing I-frame)
        let mut bad_p0 = valid_pfor.clone();
        bad_p0[fstart] |= FLAG_IS_P_FRAME;
        assert!(matches!(
            decode_frame(&bad_p0, 0),
            Err(DepthError::CorruptStream(_))
        ));
    }

    #[test]
    fn decode_frame_into_matches_decode_frame_and_reuses_buffer() {
        let w = 64u32;
        let h = 24u32;
        let n = (w * h) as usize;
        let mut f0 = vec![0u16; n];
        let mut f1 = vec![0u16; n];
        let mut f2 = vec![0u16; n];
        let mut seed = 0x5151_A2A2u64;
        for i in 0..n {
            if i % 11 == 0 {
                f0[i] = 0;
                f1[i] = 0;
                f2[i] = 0;
            } else {
                let base = 2000 + ((i * 13) % 4000) as u16;
                f0[i] = base;
                f1[i] = base.saturating_add((lcg(&mut seed) % 7) as u16);
                f2[i] = base.saturating_sub((lcg(&mut seed) % 5) as u16).max(1);
            }
        }
        let spec = DepthSpec::new(w, h);

        for &quant_step in &[1u16, 4] {
            for &backend in &[EntropyBackend::SimdPfor, EntropyBackend::RecoilRans] {
                let opts = EncodeOptions {
                    predictor: Predictor::Med2D,
                    backend,
                    quant_step,
                    keyframe_interval: 2,
                };
                let sdp = encode_sequence(&spec, &[&f0, &f1, &f2], &opts).unwrap();

                // Reuse a pre-allocated buffer across all frames and verify exact equivalence.
                let mut buf = Vec::with_capacity(n + 32);
                buf.extend_from_slice(&[999u16; 16]);
                let orig_ptr = buf.as_ptr();
                let orig_cap = buf.capacity();

                for idx in 0..3u32 {
                    let expected = decode_frame(&sdp, idx).unwrap();
                    let meta = decode_frame_into(&sdp, idx, &mut buf).unwrap();
                    assert_eq!(meta.spec, expected.spec);
                    assert_eq!(meta.frame_idx, expected.frame_idx);
                    assert_eq!(meta.is_p_frame, expected.is_p_frame);
                    assert_eq!(meta.uses_med_2d, expected.uses_med_2d);
                    assert_eq!(meta.uses_recoil_rans, expected.uses_recoil_rans);
                    assert_eq!(meta.valid_count, expected.valid_count);
                    assert_eq!(meta.quant_step, expected.quant_step);
                    assert_eq!(buf, expected.pixels);
                    assert_eq!(
                        buf.as_ptr(),
                        orig_ptr,
                        "expected buffer reuse without realloc"
                    );
                    assert_eq!(buf.capacity(), orig_cap);
                }

                // Empty destination also works and moves directly without extra copy.
                let mut empty_buf = Vec::new();
                let meta0 = decode_frame_into(&sdp, 1, &mut empty_buf).unwrap();
                let expected1 = decode_frame(&sdp, 1).unwrap();
                assert_eq!(meta0.valid_count, expected1.valid_count);
                assert_eq!(empty_buf, expected1.pixels);

                // Error path leaves caller buffer untouched.
                let snap = buf.clone();
                assert_eq!(
                    decode_frame_into(&sdp, 99, &mut buf),
                    Err(DepthError::FrameOutOfRange)
                );
                assert_eq!(buf, snap);
            }
        }
    }

    #[test]
    fn decode_all_into_matches_decode_all_and_reuses_buffers() {
        let w = 64u32;
        let h = 24u32;
        let n = (w * h) as usize;
        let mut frames: Vec<Vec<u16>> = Vec::with_capacity(5);
        let mut seed = 0x9E37_79B9u64;
        for t in 0..5u16 {
            let mut f = vec![0u16; n];
            for (i, px) in f.iter_mut().enumerate() {
                #[allow(clippy::manual_is_multiple_of)]
                if (i + t as usize) % 13 == 0 {
                    *px = 0;
                } else {
                    let base = 1800 + ((i * 17) % 5000) as u16;
                    *px = base.saturating_add((lcg(&mut seed) % 9) as u16 + t);
                }
            }
            frames.push(f);
        }
        let refs: Vec<&[u16]> = frames.iter().map(|v| v.as_slice()).collect();
        let spec = DepthSpec::new(w, h);

        for &quant_step in &[1u16, 4] {
            for &backend in &[EntropyBackend::SimdPfor, EntropyBackend::RecoilRans] {
                let opts = EncodeOptions {
                    predictor: Predictor::Med2D,
                    backend,
                    quant_step,
                    keyframe_interval: 3,
                };
                let sdp = encode_sequence(&spec, &refs, &opts).unwrap();
                let expected = decode_all(&sdp).unwrap();

                // 1. Cold empty outer Vec allocates exact frame count.
                let mut dst: Vec<Vec<u16>> = Vec::new();
                let metas1 = decode_all_into(&sdp, &mut dst).unwrap();
                assert_eq!(metas1.len(), expected.len());
                assert_eq!(dst.len(), expected.len());
                for (i, (m, exp)) in metas1.iter().zip(expected.iter()).enumerate() {
                    assert_eq!(m.spec, exp.spec);
                    assert_eq!(m.frame_idx, exp.frame_idx);
                    assert_eq!(m.is_p_frame, exp.is_p_frame);
                    assert_eq!(m.uses_med_2d, exp.uses_med_2d);
                    assert_eq!(m.uses_recoil_rans, exp.uses_recoil_rans);
                    assert_eq!(m.valid_count, exp.valid_count);
                    assert_eq!(m.quant_step, exp.quant_step);
                    assert_eq!(
                        dst[i], exp.pixels,
                        "cold decode_all_into mismatch frame {i}"
                    );
                }

                // 2. Second call reuses every inner Vec<u16> allocation in place (pointer-stable).
                let orig_outer_ptr = dst.as_ptr();
                let orig_ptrs: Vec<(*const u16, usize)> =
                    dst.iter().map(|b| (b.as_ptr(), b.capacity())).collect();
                for b in &mut dst {
                    b.fill(0xBEEF);
                }
                let metas2 = decode_all_into(&sdp, &mut dst).unwrap();
                assert_eq!(metas2, metas1);
                assert_eq!(dst.as_ptr(), orig_outer_ptr, "outer Vec reallocated");
                for (i, (&(ptr, cap), exp)) in orig_ptrs.iter().zip(expected.iter()).enumerate() {
                    assert_eq!(dst[i].as_ptr(), ptr, "frame {i} buffer reallocated");
                    assert_eq!(dst[i].capacity(), cap, "frame {i} capacity changed");
                    assert_eq!(
                        dst[i], exp.pixels,
                        "reused decode_all_into mismatch frame {i}"
                    );
                }

                // 3. Shorter sequence reuses prefix buffers and truncates trailing frames.
                let sdp_short = encode_sequence(&spec, &refs[..2], &opts).unwrap();
                let expected_short = decode_all(&sdp_short).unwrap();
                let metas_short = decode_all_into(&sdp_short, &mut dst).unwrap();
                assert_eq!(metas_short.len(), 2);
                assert_eq!(dst.len(), 2);
                for i in 0..2 {
                    assert_eq!(
                        dst[i].as_ptr(),
                        orig_ptrs[i].0,
                        "short prefix {i} reallocated"
                    );
                    assert_eq!(dst[i], expected_short[i].pixels);
                }

                // 4. Header/index validation error leaves dst unmodified.
                let snap = dst.clone();
                let mut bad = sdp.clone();
                bad[44] ^= 0xFF;
                assert!(matches!(
                    decode_all_into(&bad, &mut dst),
                    Err(DepthError::InvalidHeader(_))
                ));
                assert_eq!(dst, snap);
            }
        }
    }
}
