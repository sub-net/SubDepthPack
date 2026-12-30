use std::time::Instant;

use sub_depthpack_core::{
    decode_all, encode_frame, encode_sequence, ChannelKind, DepthSpec, EncodeOptions,
    EntropyBackend, Predictor,
};
use sub_depthpack_wgpu::{
    prepare_pfor_frame, prepare_pfor_sequence, readback_f32_buffer, readback_u16_buffer,
    GpuOutputFormat, SdpGpuPipeline,
};

fn request_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))?;
    let info = adapter.get_info();
    eprintln!(
        "Using headless wgpu adapter: {} ({:?}, {:?})",
        info.name, info.device_type, info.backend
    );
    pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("sdp-headless-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .ok()
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 32) as u32
}

fn assert_metric_f32_matches(gpu: &[f32], cpu_u16: &[u16], spec: &DepthSpec, ctx: &str) {
    assert_eq!(gpu.len(), cpu_u16.len(), "{ctx}: length mismatch");
    let scale_f32 = (spec.unit_scale_num as f64 / spec.unit_scale_den as f64) as f32;
    let offset_f32 = spec.unit_offset as f32;
    for (idx, (&g, &raw)) in gpu.iter().zip(cpu_u16.iter()).enumerate() {
        if raw == spec.zero_value {
            assert_eq!(
                g.to_bits(),
                0u32,
                "{ctx}: invalid pixel {idx} expected exact 0.0, got {g}"
            );
        } else {
            let expected_mul_add = (raw as f32) * scale_f32 + offset_f32;
            let expected_fma = (raw as f32).mul_add(scale_f32, offset_f32);
            let ulp_mul_add = (g.to_bits() as i64 - expected_mul_add.to_bits() as i64).abs();
            let ulp_fma = (g.to_bits() as i64 - expected_fma.to_bits() as i64).abs();
            assert!(
                ulp_mul_add <= 1 || ulp_fma <= 1,
                "{ctx}: pixel {idx} (raw={raw}) gpu={g} expected={expected_mul_add} (fma={expected_fma}, ulp={ulp_mul_add}/{ulp_fma})"
            );
        }
    }
}

#[test]
#[allow(clippy::manual_is_multiple_of)]
fn gpu_bit_exact_parity_64x48_masked_and_128x1024_lidar_ip_sequences() {
    let Some((device, queue)) = request_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU parity test.");
        return;
    };

    let pipeline = SdpGpuPipeline::new(&device);
    let mut seed = 0x5EED_CAFE_1234_ABCDu64;

    // -------------------------------------------------------------------------
    // Case 1: 64x48 masked RGB-D depth I+P sequence (sky holes, Swiss-cheese
    // dropouts, moving foreground object, outlier exceptions, I + P frames).
    // -------------------------------------------------------------------------
    let spec_64 = DepthSpec {
        width: 64,
        height: 48,
        channel_kind: ChannelKind::DepthMm,
        zero_value: 0,
        unit_scale_num: 1,
        unit_scale_den: 1000,
        unit_offset: 0,
    };
    let n_64 = (spec_64.width * spec_64.height) as usize;
    let mut frames_64 = Vec::with_capacity(6);
    for t in 0..6u32 {
        let mut f = vec![0u16; n_64];
        for r in 0..spec_64.height {
            for c in 0..spec_64.width {
                let idx = (r * spec_64.width + c) as usize;
                // Empty sky band, completely empty mid-row, and moving holes.
                if r < 6 || r == 20 || ((r + c + t) % 19 == 0) {
                    f[idx] = 0;
                } else if c >= 20 + t && c < 36 + t && (14..34).contains(&r) {
                    // Foreground object with sharp depth edge + jitter
                    let jitter = (lcg(&mut seed) % 7) as i32 - 3;
                    f[idx] = (1200 + jitter).clamp(1, 65535) as u16;
                } else if (idx + t as usize) % 97 == 0 {
                    // Outlier spike forcing PFOR patched exceptions (1B/2B/3B)
                    f[idx] = 65_000;
                } else {
                    let base = 4000 + r * 45 + c * 5;
                    let jitter = (lcg(&mut seed) % 5) as i32 - 2;
                    f[idx] = (base as i32 + jitter).clamp(1, 65535) as u16;
                }
            }
        }
        frames_64.push(f);
    }
    let refs_64: Vec<&[u16]> = frames_64.iter().map(|v| v.as_slice()).collect();
    let sdp_64 = encode_sequence(
        &spec_64,
        &refs_64,
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 4,
        },
    )
    .unwrap();

    let cpu_64 = decode_all(&sdp_64).unwrap();
    let prep_64 = prepare_pfor_sequence(&sdp_64).unwrap();

    let t0 = Instant::now();
    let gpu_u16_bufs_64 = pipeline
        .decode_sequence_to_buffers(&device, &queue, &prep_64, GpuOutputFormat::PackedU16)
        .unwrap();
    device.poll(wgpu::Maintain::Wait);
    let dt_64_u16 = t0.elapsed();

    let gpu_f32_bufs_64 = pipeline
        .decode_sequence_to_buffers(&device, &queue, &prep_64, GpuOutputFormat::MetricF32)
        .unwrap();
    device.poll(wgpu::Maintain::Wait);

    for i in 0..cpu_64.len() {
        let gpu_u16 = readback_u16_buffer(&device, &queue, &gpu_u16_bufs_64[i], n_64).unwrap();
        assert_eq!(
            gpu_u16, cpu_64[i].pixels,
            "64x48 masked u16 mismatch on frame {i} (is_p={})",
            cpu_64[i].is_p_frame
        );
        let gpu_f32 = readback_f32_buffer(&device, &queue, &gpu_f32_bufs_64[i], n_64).unwrap();
        assert_metric_f32_matches(
            &gpu_f32,
            &cpu_64[i].pixels,
            &spec_64,
            &format!("64x48 masked frame {i}"),
        );
    }
    eprintln!(
        "64x48 masked (6 I+P frames): bit-exact u16 + f32 parity OK, GPU dispatch = {:.3} ms",
        dt_64_u16.as_secs_f64() * 1000.0
    );

    // -------------------------------------------------------------------------
    // Case 2: 128x1024 spinning LiDAR range scan I+P sequence (1024 azimuths x
    // 128 elevation rings, 6 frames: I, P, P, P, I, P) + GPU timing.
    // -------------------------------------------------------------------------
    let spec_lidar = DepthSpec {
        width: 1024,
        height: 128,
        channel_kind: ChannelKind::LidarRangeMm,
        zero_value: 0,
        unit_scale_num: 1,
        unit_scale_den: 1000,
        unit_offset: 0,
    };
    let n_lidar = (spec_lidar.width * spec_lidar.height) as usize;
    let mut frames_lidar = Vec::with_capacity(6);
    for t in 0..6u32 {
        let mut f = vec![0u16; n_lidar];
        for r in 0..spec_lidar.height {
            for c in 0..spec_lidar.width {
                let idx = (r * spec_lidar.width + c) as usize;
                // Upper elevation rings hit sky (no return) + sparse dropouts.
                if r < 18 || (r < 32 && (c + t * 7) % 13 == 0) {
                    f[idx] = 0;
                } else {
                    let ring_range = 3500 + (128 - r) * 180;
                    let az_wave = ((c.wrapping_add(t * 2) & 63) as i32 - 32).unsigned_abs() * 8;
                    let jitter = (lcg(&mut seed) % 9) as i32 - 4;
                    let v = (ring_range + az_wave) as i32 + jitter;
                    f[idx] = v.clamp(1, 65535) as u16;
                }
            }
        }
        frames_lidar.push(f);
    }
    let refs_lidar: Vec<&[u16]> = frames_lidar.iter().map(|v| v.as_slice()).collect();
    let sdp_lidar = encode_sequence(
        &spec_lidar,
        &refs_lidar,
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 4,
        },
    )
    .unwrap();

    let cpu_lidar = decode_all(&sdp_lidar).unwrap();
    let prep_lidar = prepare_pfor_sequence(&sdp_lidar).unwrap();

    // Warm-up single I-frame dispatch before timing the sequence.
    let _warm = pipeline
        .decode_to_buffer(&device, &queue, &prep_lidar[0], GpuOutputFormat::PackedU16)
        .unwrap();
    device.poll(wgpu::Maintain::Wait);

    let t_u16 = Instant::now();
    let gpu_u16_lidar = pipeline
        .decode_sequence_to_buffers(&device, &queue, &prep_lidar, GpuOutputFormat::PackedU16)
        .unwrap();
    device.poll(wgpu::Maintain::Wait);
    let dt_lidar_u16 = t_u16.elapsed();

    let t_f32 = Instant::now();
    let gpu_f32_lidar = pipeline
        .decode_sequence_to_buffers(&device, &queue, &prep_lidar, GpuOutputFormat::MetricF32)
        .unwrap();
    device.poll(wgpu::Maintain::Wait);
    let dt_lidar_f32 = t_f32.elapsed();

    for i in 0..cpu_lidar.len() {
        let gpu_u16 = readback_u16_buffer(&device, &queue, &gpu_u16_lidar[i], n_lidar).unwrap();
        assert_eq!(
            gpu_u16, cpu_lidar[i].pixels,
            "128x1024 LiDAR u16 mismatch on frame {i} (is_p={})",
            cpu_lidar[i].is_p_frame
        );
        let gpu_f32 = readback_f32_buffer(&device, &queue, &gpu_f32_lidar[i], n_lidar).unwrap();
        assert_metric_f32_matches(
            &gpu_f32,
            &cpu_lidar[i].pixels,
            &spec_lidar,
            &format!("128x1024 LiDAR frame {i}"),
        );
    }

    let total_mpx = (n_lidar * cpu_lidar.len()) as f64 / 1e6;
    eprintln!(
        "128x1024 LiDAR (6 I+P frames, {:.2} Mpx): bit-exact u16 + f32 parity OK | u16={:.3} ms ({:.1} Mpx/s), f32={:.3} ms ({:.1} Mpx/s)",
        total_mpx,
        dt_lidar_u16.as_secs_f64() * 1000.0,
        total_mpx / dt_lidar_u16.as_secs_f64(),
        dt_lidar_f32.as_secs_f64() * 1000.0,
        total_mpx / dt_lidar_f32.as_secs_f64(),
    );
}

#[test]
#[allow(clippy::manual_is_multiple_of)]
fn gpu_odd_widths_custom_zero_quantized_and_spatial_orientation_landmarks() {
    let Some((device, queue)) = request_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU edge-case test.");
        return;
    };
    let pipeline = SdpGpuPipeline::new(&device);

    // 1. Spatial orientation verification (>= 4 asymmetric landmarks, odd width 17x13).
    let w = 17u32;
    let h = 13u32;
    let mut landmarks = vec![0u16; (w * h) as usize];
    landmarks[0] = 1111; // top-left (r=0, c=0)
    landmarks[(w - 1) as usize] = 2222; // top-right (r=0, c=16)
    landmarks[((h - 1) * w) as usize] = 3333; // bottom-left (r=12, c=0)
    landmarks[(9 * w + 12) as usize] = 4444; // off-center L-shape
    landmarks[(9 * w + 13) as usize] = 4455;
    landmarks[(10 * w + 12) as usize] = 4466;

    let spec_lm = DepthSpec::new(w, h);
    let sdp_lm = encode_frame(
        &spec_lm,
        &landmarks,
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 1,
        },
    )
    .unwrap();
    let prep_lm = prepare_pfor_frame(&sdp_lm, 0).unwrap();
    let buf_u16 = pipeline
        .decode_to_buffer(&device, &queue, &prep_lm, GpuOutputFormat::PackedU16)
        .unwrap();
    let buf_f32 = pipeline
        .decode_to_buffer(&device, &queue, &prep_lm, GpuOutputFormat::MetricF32)
        .unwrap();
    let got_u16 = readback_u16_buffer(&device, &queue, &buf_u16, (w * h) as usize).unwrap();
    let got_f32 = readback_f32_buffer(&device, &queue, &buf_f32, (w * h) as usize).unwrap();
    assert_eq!(got_u16, landmarks);
    assert_eq!(got_u16[(12 * w + 16) as usize], 0);
    assert_metric_f32_matches(&got_f32, &landmarks, &spec_lm, "17x13 landmarks");

    // 2. Odd-width (137x19) + custom thermal zero_value=65535 + negative unit_offset + quant_step=4 I+P sequence.
    let spec_th = DepthSpec {
        width: 137,
        height: 19,
        channel_kind: ChannelKind::ThermalMk,
        zero_value: 65_535,
        unit_scale_num: 1,
        unit_scale_den: 100,
        unit_offset: -273,
    };
    let n_th = (spec_th.width * spec_th.height) as usize;
    let mut seed = 0xAA55_1122_3344_5566u64;
    let mut f0 = vec![65_535u16; n_th];
    let mut f1 = vec![65_535u16; n_th];
    for r in 0..spec_th.height {
        for c in 0..spec_th.width {
            let idx = (r * spec_th.width + c) as usize;
            if r != 5 && (lcg(&mut seed) % 7) != 0 {
                let v0 = (29_500 + r * 25 + c * 3) as u16;
                f0[idx] = v0;
                f1[idx] = (v0 as i32 + (lcg(&mut seed) % 9) as i32 - 4).clamp(1, 65_534) as u16;
            }
        }
    }
    let sdp_th = encode_sequence(
        &spec_th,
        &[&f0, &f1],
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 4,
            keyframe_interval: 10,
        },
    )
    .unwrap();
    let cpu_th = decode_all(&sdp_th).unwrap();
    let gpu_th_u16 = pipeline
        .decode_sdp_sequence_to_buffers(&device, &queue, &sdp_th, GpuOutputFormat::PackedU16)
        .unwrap();
    let gpu_th_f32 = pipeline
        .decode_sdp_sequence_to_buffers(&device, &queue, &sdp_th, GpuOutputFormat::MetricF32)
        .unwrap();

    for i in 0..2 {
        let got_u = readback_u16_buffer(&device, &queue, &gpu_th_u16[i], n_th).unwrap();
        assert_eq!(got_u, cpu_th[i].pixels, "thermal odd-width quantized u16 mismatch frame {i}");
        let got_f = readback_f32_buffer(&device, &queue, &gpu_th_f32[i], n_th).unwrap();
        assert_metric_f32_matches(
            &got_f,
            &cpu_th[i].pixels,
            &spec_th,
            &format!("thermal odd-width quantized frame {i}"),
        );
    }

    // 3. Multi-tile height (> 256 rows: 320x31) I+P sequence exercising multi-tile `compute_row_seeds`.
    let spec_tall = DepthSpec::new(31, 320);
    let n_tall = (spec_tall.width * spec_tall.height) as usize;
    let mut tall0 = vec![0u16; n_tall];
    let mut tall1 = vec![0u16; n_tall];
    for r in 0..spec_tall.height {
        for c in 0..spec_tall.width {
            let idx = (r * spec_tall.width + c) as usize;
            if r == 255 || r == 256 || (r + c) % 17 == 0 {
                tall0[idx] = 0;
                tall1[idx] = 0;
            } else {
                let v0 = (1500 + r * 11 + c * 7) as u16;
                tall0[idx] = v0;
                // Alternate temporal-friendly and intra-friendly rows across the 256-row boundary.
                tall1[idx] = if (r & 3) == 0 {
                    (v0 as i32 + ((c % 3) as i32 - 1)).clamp(1, 65535) as u16
                } else {
                    (3000 + r * 9 + c * 2) as u16
                };
            }
        }
    }
    let sdp_tall = encode_sequence(
        &spec_tall,
        &[&tall0, &tall1],
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 10,
        },
    )
    .unwrap();
    let cpu_tall = decode_all(&sdp_tall).unwrap();
    let gpu_tall = pipeline
        .decode_sdp_sequence_to_buffers(&device, &queue, &sdp_tall, GpuOutputFormat::PackedU16)
        .unwrap();
    for i in 0..2 {
        let got = readback_u16_buffer(&device, &queue, &gpu_tall[i], n_tall).unwrap();
        assert_eq!(got, cpu_tall[i].pixels, "tall 31x320 multi-tile mismatch frame {i}");
    }

    // 4. 1x1 and all-zero frames.
    for &(w1, h1, ref px) in &[
        (1u32, 1u32, vec![0u16]),
        (1u32, 1u32, vec![65_535u16]),
        (7u32, 5u32, vec![0u16; 35]),
    ] {
        let spec = DepthSpec::new(w1, h1);
        let sdp = encode_frame(
            &spec,
            px,
            &EncodeOptions {
                predictor: Predictor::HorizDelta,
                backend: EntropyBackend::SimdPfor,
                quant_step: 1,
                keyframe_interval: 1,
            },
        )
        .unwrap();
        let prep = prepare_pfor_frame(&sdp, 0).unwrap();
        let bu = pipeline
            .decode_to_buffer(&device, &queue, &prep, GpuOutputFormat::PackedU16)
            .unwrap();
        let bf = pipeline
            .decode_to_buffer(&device, &queue, &prep, GpuOutputFormat::MetricF32)
            .unwrap();
        assert_eq!(readback_u16_buffer(&device, &queue, &bu, px.len()).unwrap(), *px);
        let got_f = readback_f32_buffer(&device, &queue, &bf, px.len()).unwrap();
        assert_metric_f32_matches(&got_f, px, &spec, &format!("edge {w1}x{h1}"));
    }
}
