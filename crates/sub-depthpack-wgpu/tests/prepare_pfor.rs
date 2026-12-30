use sub_depthpack_core::{
    encode_frame, encode_sequence, ChannelKind, DepthError, DepthSpec, EncodeOptions,
    EntropyBackend, Predictor,
};
use sub_depthpack_wgpu::{prepare_pfor_frame, prepare_pfor_sequence};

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
    assert_eq!(prep.spec, spec);
    assert_eq!(prep.frame_idx, 0);
    assert!(!prep.is_p_frame);
    assert!(!prep.all_valid);
    assert_eq!(prep.valid_count, expected_valid);
    assert_eq!(prep.blocks.len(), (expected_valid as usize).div_ceil(128));
    assert_eq!(prep.row_meta.len(), h as usize);
    assert_eq!(prep.row_meta[2].valid_count(), 0);

    // Verify block descriptor invariants: offsets strictly monotonic, tail flagged, exceptions present.
    let mut sum_elems = 0u32;
    let mut saw_exc = false;
    let mut saw_tail = false;
    let mut prev_off = 0u32;
    for (i, blk) in prep.blocks.iter().enumerate() {
        assert_eq!(blk.out_offset, (i * 128) as u32);
        assert!(blk.bit_width() <= 17);
        assert!((1..=128).contains(&blk.elem_count()));
        assert!(blk.packed_byte_off > prev_off || i == 0);
        assert!((blk.packed_byte_off as usize) <= prep.payload_byte_len);
        prev_off = blk.packed_byte_off;
        if blk.exc_count() > 0 {
            saw_exc = true;
            assert!(blk.exc_idx_off >= blk.packed_byte_off);
            assert!(blk.exc_fmt() <= 2);
        }
        if blk.is_tail() {
            saw_tail = true;
            assert_eq!(i, prep.blocks.len() - 1);
            assert!(blk.elem_count() < 128);
        } else {
            assert_eq!(blk.elem_count(), 128);
        }
        sum_elems += blk.elem_count();
    }
    assert_eq!(sum_elems, expected_valid);
    assert!(saw_exc, "expected at least one PFOR block with patched exceptions");
    if expected_valid % 128 != 0 {
        assert!(saw_tail, "expected trailing partial PFOR block");
    }

    // Verify row_meta valid_count sum equals frame valid_count.
    let row_valid_sum: u32 = prep.row_meta.iter().map(|r| r.valid_count()).sum();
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
    assert!(!seq[0].is_p_frame);
    assert!(seq[1].is_p_frame);
    assert!(seq[2].is_p_frame);
    assert!(seq[3].is_p_frame);
    assert!(
        seq[1].row_meta.iter().any(|r| r.is_temporal()),
        "expected temporal rows in P-frame"
    );

    // Out-of-range frame index rejected cleanly.
    assert_eq!(prepare_pfor_frame(&sdp, 4), Err(DepthError::FrameOutOfRange));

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
    assert_eq!(prep_zero.valid_count, 0);
    assert!(prep_zero.blocks.is_empty());
    assert!(!prep_zero.all_valid);

    let all_valid: Vec<u16> = (1..=105u16).map(|v| v * 10).collect();
    let sdp_valid = encode_frame(&spec, &all_valid, &opts).unwrap();
    let prep_valid = prepare_pfor_frame(&sdp_valid, 0).unwrap();
    assert_eq!(prep_valid.valid_count, 105);
    assert!(prep_valid.all_valid);
    assert!(prep_valid.mask_words.is_empty());
    assert_eq!(prep_valid.blocks.len(), 1);
    assert!(prep_valid.blocks[0].is_tail());
    assert_eq!(prep_valid.blocks[0].elem_count(), 105);
}
