use sub_depthpack_core::{
    crc32c, encode_frame, encode_sequence, ChannelKind, DepthError, DepthSpec, EncodeOptions,
    EntropyBackend, Predictor, FLAG_ALL_VALID, MAGIC, VERSION,
};
use sub_depthpack_wgpu::{prepare_pfor_frame, prepare_pfor_sequence};

/// Build a valid single-frame SDP1 container with custom raw frame payload sections.
fn build_raw_single_frame_sdp(
    width: u32,
    height: u32,
    flags: u8,
    valid_count: u32,
    mask_payload: &[u8],
    residual_payload: &[u8],
) -> Vec<u8> {
    let mut frame = Vec::with_capacity(17 + mask_payload.len() + residual_payload.len());
    frame.push(flags);
    frame.extend_from_slice(&valid_count.to_le_bytes());
    frame.extend_from_slice(&(mask_payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(&0u32.to_le_bytes()); // row_mode_len = 0 (I-frame)
    frame.extend_from_slice(&(residual_payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(mask_payload);
    frame.extend_from_slice(residual_payload);

    let mut sdp = Vec::with_capacity(48 + 12 + frame.len());
    sdp.extend_from_slice(MAGIC);
    sdp.push(VERSION);
    sdp.push(ChannelKind::DepthMm as u8);
    sdp.push(Predictor::HorizDelta as u8);
    sdp.push(EntropyBackend::SimdPfor as u8);
    sdp.extend_from_slice(&width.to_le_bytes());
    sdp.extend_from_slice(&height.to_le_bytes());
    sdp.extend_from_slice(&1u32.to_le_bytes()); // frame_count = 1
    sdp.extend_from_slice(&1u16.to_le_bytes()); // quant_step = 1
    sdp.extend_from_slice(&0u16.to_le_bytes()); // zero_value = 0
    sdp.extend_from_slice(&1u32.to_le_bytes()); // unit_scale_num
    sdp.extend_from_slice(&1000u32.to_le_bytes()); // unit_scale_den
    sdp.extend_from_slice(&0i32.to_le_bytes()); // unit_offset
    sdp.extend_from_slice(&(frame.len() as u64).to_le_bytes());
    let crc = crc32c(&sdp[0..44]);
    sdp.extend_from_slice(&crc.to_le_bytes());
    // Frame index entry 0: offset=0, len=frame.len()
    sdp.extend_from_slice(&0u64.to_le_bytes());
    sdp.extend_from_slice(&(frame.len() as u32).to_le_bytes());
    sdp.extend_from_slice(&frame);
    sdp
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 32) as u32
}

#[test]
#[allow(clippy::manual_is_multiple_of)]
fn prepare_pfor_frame_validates_blocks_exceptions_masks_and_non_mult_128_widths() {
    // Non-multiple-of-128 width (137x19 = 2603 pixels), 50% masked holes + extreme outlier spikes
    // to guarantee full BP128 blocks, trailing partial block, and patched exceptions.
    let w = 137u32;
    let h = 19u32;
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut pixels = Vec::with_capacity((w * h) as usize);
    let mut expected_valid = 0u32;

    for r in 0..h {
        for c in 0..w {
            if r == 2 || (lcg(&mut seed) % 10) < 4 {
                pixels.push(0);
            } else {
                expected_valid += 1;
                let v = if (r * w + c) % 53 == 0 {
                    65_500u16 // Large spike to trigger patched PFOR exceptions
                } else {
                    (2000 + r * 30 + c * 3 + (lcg(&mut seed) % 7)) as u16
                };
                pixels.push(v);
            }
        }
    }

    let spec = DepthSpec::new(w, h);
    let opts = EncodeOptions {
        predictor: Predictor::HorizDelta,
        backend: EntropyBackend::SimdPfor,
        quant_step: 1,
        keyframe_interval: 1,
    };
    let sdp = encode_frame(&spec, &pixels, &opts).unwrap();

    let prep = prepare_pfor_frame(&sdp, 0).unwrap();
    assert_eq!(prep.spec(), spec);
    assert_eq!(prep.frame_idx(), 0);
    assert!(!prep.is_p_frame());
    assert!(!prep.all_valid());
    assert_eq!(prep.valid_count(), expected_valid);
    assert_eq!(prep.blocks().len(), (expected_valid as usize).div_ceil(128));
    assert_eq!(prep.row_meta().len(), h as usize);
    assert_eq!(prep.row_meta()[2].valid_count(), 0);

    // Verify block descriptor invariants: offsets strictly monotonic, tail flagged, exceptions present.
    let mut sum_elems = 0u32;
    let mut saw_exc = false;
    let mut saw_tail = false;
    let mut prev_off = 0u32;
    for (i, blk) in prep.blocks().iter().enumerate() {
        assert_eq!(blk.out_offset, (i * 128) as u32);
        assert!(blk.bit_width() <= 17);
        assert!((1..=128).contains(&blk.elem_count()));
        assert!(blk.packed_byte_off > prev_off || i == 0);
        assert!((blk.packed_byte_off as usize) <= prep.payload_byte_len());
        prev_off = blk.packed_byte_off;
        if blk.exc_count() > 0 {
            saw_exc = true;
            assert!(blk.exc_idx_off >= blk.packed_byte_off);
            assert!(blk.exc_fmt() <= 2);
        }
        if blk.is_tail() {
            saw_tail = true;
            assert_eq!(i, prep.blocks().len() - 1);
            assert!(blk.elem_count() < 128);
        } else {
            assert_eq!(blk.elem_count(), 128);
        }
        sum_elems += blk.elem_count();
    }
    assert_eq!(sum_elems, expected_valid);
    assert!(
        saw_exc,
        "expected at least one PFOR block with patched exceptions"
    );
    if expected_valid % 128 != 0 {
        assert!(saw_tail, "expected trailing partial PFOR block");
    }

    // Verify row_meta valid_count sum equals frame valid_count.
    let row_valid_sum: u32 = prep.row_meta().iter().map(|r| r.valid_count()).sum();
    assert_eq!(row_valid_sum, expected_valid);
}

#[test]
fn prepare_pfor_sequence_handles_ip_frames_and_rejects_med2d_or_rans() {
    let w = 64u32;
    let h = 24u32;
    let n = (w * h) as usize;
    let mut frames = Vec::new();
    for t in 0..4u32 {
        let mut f = vec![0u16; n];
        for r in 0..h {
            for c in 0..w {
                if r < 3 {
                    f[(r * w + c) as usize] = 0;
                } else {
                    f[(r * w + c) as usize] = (3000 + r * 20 + c * 4 + t) as u16;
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

    let sdp = encode_sequence(
        &spec,
        &refs,
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 10,
        },
    )
    .unwrap();

    let seq = prepare_pfor_sequence(&sdp).unwrap();
    assert_eq!(seq.len(), 4);
    assert!(!seq[0].is_p_frame());
    assert!(seq[1].is_p_frame());
    assert!(seq[2].is_p_frame());
    assert!(seq[3].is_p_frame());
    assert!(
        seq[1].row_meta().iter().any(|r| r.is_temporal()),
        "expected temporal rows in P-frame"
    );

    // Out-of-range frame index rejected cleanly.
    assert_eq!(
        prepare_pfor_frame(&sdp, 4),
        Err(DepthError::FrameOutOfRange)
    );

    // MED_2D stream rejected with InvalidArgument.
    let sdp_med = encode_frame(
        &spec,
        &frames[0],
        &EncodeOptions {
            predictor: Predictor::Med2D,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 1,
        },
    )
    .unwrap();
    assert!(matches!(
        prepare_pfor_frame(&sdp_med, 0),
        Err(DepthError::InvalidArgument(_))
    ));

    // RECOIL_RANS stream rejected with InvalidArgument.
    let sdp_rans = encode_frame(
        &spec,
        &frames[0],
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::RecoilRans,
            quant_step: 1,
            keyframe_interval: 1,
        },
    )
    .unwrap();
    assert!(matches!(
        prepare_pfor_frame(&sdp_rans, 0),
        Err(DepthError::InvalidArgument(_))
    ));
}

#[test]
fn prepare_pfor_handles_all_zero_and_all_valid_edge_frames() {
    let spec = DepthSpec::new(15, 7);
    let opts = EncodeOptions {
        predictor: Predictor::HorizDelta,
        backend: EntropyBackend::SimdPfor,
        quant_step: 1,
        keyframe_interval: 1,
    };

    let all_zero = vec![0u16; 105];
    let sdp_zero = encode_frame(&spec, &all_zero, &opts).unwrap();
    let prep_zero = prepare_pfor_frame(&sdp_zero, 0).unwrap();
    assert_eq!(prep_zero.valid_count(), 0);
    assert!(prep_zero.blocks().is_empty());
    assert!(!prep_zero.all_valid());

    let all_valid: Vec<u16> = (1..=105u16).map(|v| v * 10).collect();
    let sdp_valid = encode_frame(&spec, &all_valid, &opts).unwrap();
    let prep_valid = prepare_pfor_frame(&sdp_valid, 0).unwrap();
    assert_eq!(prep_valid.valid_count(), 105);
    assert!(prep_valid.all_valid());
    assert!(prep_valid.mask_words().is_empty());
    assert_eq!(prep_valid.blocks().len(), 1);
    assert!(prep_valid.blocks()[0].is_tail());
    assert_eq!(prep_valid.blocks()[0].elem_count(), 105);
}

#[test]
fn prepare_pfor_rejects_duplicate_oob_and_overflow_exceptions() {
    // 1. Duplicate exception index inside a tail block (4 elements, b=0, has_exc=1, fmt=0 (1B)).
    //    hdr = 0x20 (has_exc=1, b=0, fmt=0), exc_count_m1 = 1 (2 exceptions), indices = [1, 1], hi = [5, 6].
    let dup_res = [0x20u8, 1, 1, 1, 5, 6];
    let sdp_dup = build_raw_single_frame_sdp(4, 1, FLAG_ALL_VALID, 4, &[], &dup_res);
    assert_eq!(
        prepare_pfor_frame(&sdp_dup, 0),
        Err(DepthError::CorruptStream("duplicate PFOR exception index"))
    );

    // 2. Out-of-range exception index (`idx = 4 >= elem_count = 4` in tail block).
    let oob_tail_res = [0x20u8, 0, 4, 5];
    let sdp_oob_tail = build_raw_single_frame_sdp(4, 1, FLAG_ALL_VALID, 4, &[], &oob_tail_res);
    assert_eq!(
        prepare_pfor_frame(&sdp_oob_tail, 0),
        Err(DepthError::CorruptStream(
            "PFOR exception index out of range"
        ))
    );

    // 3. Out-of-range exception index (`idx = 128 >= 128`) in a full BP128 block (b=0).
    let oob_full_res = [0x20u8, 0, 128, 1];
    let sdp_oob_full = build_raw_single_frame_sdp(128, 1, FLAG_ALL_VALID, 128, &[], &oob_full_res);
    assert_eq!(
        prepare_pfor_frame(&sdp_oob_full, 0),
        Err(DepthError::CorruptStream(
            "PFOR exception index out of range"
        ))
    );

    // 4. Patched value > 131_070 via `hi << b > 131_070` (b=1, fmt=2 (3B), hi=65536 -> 131_072).
    //    hdr = 1 | 0x20 | (2 << 6) = 0xA1; packed tail for 4 elems * 1 bit = 1 byte (0x00).
    let mut hi_over = vec![0xA1u8, 0x00, 0, 0];
    hi_over.extend_from_slice(&65_536u32.to_le_bytes()[..3]);
    let sdp_hi_over = build_raw_single_frame_sdp(4, 1, FLAG_ALL_VALID, 4, &[], &hi_over);
    assert_eq!(
        prepare_pfor_frame(&sdp_hi_over, 0),
        Err(DepthError::CorruptStream(
            "PFOR patched residual out of 17-bit range"
        ))
    );

    // 5. Exact boundary `patched == 131_071` via `b=1, hi=65535 (hi<<1 = 131_070), low_v=1`:
    //    must be rejected (matching CPU `apply_exceptions`), whereas `low_v=0` (`131_070`) passes.
    //    hdr = 1 | 0x20 | (1 << 6) = 0x61 (b=1, has_exc=1, fmt=1 (2B)).
    let mut bound_bad = vec![0x61u8, 0x01, 0, 0]; // slot 0 low bit = 1 -> 131_070 | 1 = 131_071
    bound_bad.extend_from_slice(&65_535u16.to_le_bytes());
    let sdp_bound_bad = build_raw_single_frame_sdp(4, 1, FLAG_ALL_VALID, 4, &[], &bound_bad);
    assert_eq!(
        prepare_pfor_frame(&sdp_bound_bad, 0),
        Err(DepthError::CorruptStream(
            "PFOR patched residual out of 17-bit range"
        ))
    );

    let mut bound_ok = vec![0x61u8, 0x00, 0, 0]; // slot 0 low bit = 0 -> 131_070 | 0 = 131_070
    bound_ok.extend_from_slice(&65_535u16.to_le_bytes());
    let sdp_bound_ok = build_raw_single_frame_sdp(4, 1, FLAG_ALL_VALID, 4, &[], &bound_ok);
    assert!(prepare_pfor_frame(&sdp_bound_ok, 0).is_ok());
}

#[test]
fn prepare_pfor_fails_fast_on_malformed_tall_frame_before_row_meta_alloc() {
    // `1 x 67_108_864` frame with valid_count=1 and empty (truncated) PFOR stream:
    // must fail immediately in `scan_pfor_blocks` without allocating ~1 GiB `row_meta`.
    let mask_dummy = [0x01u8]; // would also be invalid mask, but PFOR scan runs first
    let sdp_tall_bad = build_raw_single_frame_sdp(1, 67_108_864, 0, 1, &mask_dummy, &[]);
    assert_eq!(
        prepare_pfor_frame(&sdp_tall_bad, 0),
        Err(DepthError::Truncated("PFOR tail block header"))
    );
}
