use sub_depthpack_core::{
    decode_all, encode_sequence, DepthSpec, EncodeOptions, EntropyBackend, Predictor,
};

// One row spans both SIMD vectors and cursor refills. Mix sparse masks,
// full-scale edges, and temporally correlated rows across I/P transitions.
#[test]
fn masked_and_dense_wire_parity() {
    let spec = DepthSpec::new(1032, 35);
    let mut frames = Vec::new();
    for t in 0..4 {
        let mut pixels = Vec::new();
        for r in 0..spec.height {
            for c in 0..spec.width {
                let v = match (c + 17 * r + t) % 97 {
                    0..=10 if t != 0 && r < 22 => 0,
                    11 if r < 16 => 65535,
                    12 if r < 16 => 1,
                    _ => 1200 + (r * 11 + c * 3 + t * 5) % 4096,
                };
                pixels.push(v as u16);
            }
        }
        frames.push(pixels);
    }
    let refs: Vec<_> = frames.iter().map(Vec::as_slice).collect();
    // SDP v1 index + payload fingerprints from v0.4.0, before any
    // tuning. A round trip alone would miss matching encoder/decoder bugs.
    use EntropyBackend::{RecoilRans, SimdPfor};
    use Predictor::{HorizDelta, Med2D};
    for (predictor, backend, expected_crc) in [
        (HorizDelta, SimdPfor, 0x02ca_b8b1),
        (HorizDelta, RecoilRans, 0xb60f_9f2d),
        (Med2D, SimdPfor, 0xff98_24e0),
        (Med2D, RecoilRans, 0x86d6_c1a5),
    ] {
        let options = EncodeOptions {
            predictor,
            backend,
            quant_step: 1,
            keyframe_interval: 3,
        };
        let encoded = encode_sequence(&spec, &refs, &options).unwrap();
        assert_eq!(
            sub_depthpack_core::crc32c(&encoded[sub_depthpack_core::HEADER_LEN..]),
            expected_crc
        );
        for (frame, expected) in decode_all(&encoded).unwrap().iter().zip(&frames) {
            assert_eq!(&frame.pixels, expected);
        }
    }
}
