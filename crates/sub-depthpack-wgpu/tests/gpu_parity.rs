use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use sub_depthpack_core::{
    crc32c, decode_all, encode_frame, encode_sequence, ChannelKind, DepthError, DepthSpec,
    EncodeOptions, EntropyBackend, Predictor, FLAG_ALL_VALID, MAGIC, VERSION,
};
use sub_depthpack_wgpu::{
    prepare_pfor_frame, prepare_pfor_sequence, readback_f32_buffer, readback_points_buffer,
    readback_u16_buffer, readback_u16_buffers, GpuDecodeError, GpuOutputFormat, PinholeIntrinsics,
    SdpGpuPipeline,
};

struct SharedGpu {
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: SdpGpuPipeline,
}

/// Serialize all headless wgpu/Vulkan access across test threads and share one
/// `Instance`/`Adapter`/`Device`/`Queue`/`SdpGpuPipeline`. Mesa lavapipe's LLVM JIT
/// and Vulkan device/instance teardown are prone to SIGSEGV under concurrent
/// multi-thread creation/destruction on many-core headless runners.
static GPU_LOCK: Mutex<()> = Mutex::new(());
static SHARED_GPU: OnceLock<Option<SharedGpu>> = OnceLock::new();

fn shared_headless_gpu() -> Option<&'static SharedGpu> {
    SHARED_GPU
        .get_or_init(|| {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
                ..Default::default()
            });
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                }))?;
            let info = adapter.get_info();
            eprintln!(
                "Using headless wgpu adapter: {} ({:?}, {:?})",
                info.name, info.device_type, info.backend
            );
            let (dev, q) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("sdp-headless-test"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .ok()?;
            let pipeline = SdpGpuPipeline::new(&dev);
            Some(SharedGpu {
                _instance: instance,
                adapter,
                device: dev,
                queue: q,
                pipeline,
            })
        })
        .as_ref()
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
    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = shared_headless_gpu() else {
        eprintln!("No headless GPU adapter available; skipping live GPU parity test.");
        return;
    };
    let (device, queue, pipeline) = (&gpu.device, &gpu.queue, &gpu.pipeline);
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
        .decode_sequence_to_buffers(device, queue, &prep_64, GpuOutputFormat::PackedU16)
        .unwrap();
    device.poll(wgpu::Maintain::Wait);
    let dt_64_u16 = t0.elapsed();

    let gpu_f32_bufs_64 = pipeline
        .decode_sequence_to_buffers(device, queue, &prep_64, GpuOutputFormat::MetricF32)
        .unwrap();
    device.poll(wgpu::Maintain::Wait);

    for i in 0..cpu_64.len() {
        let gpu_u16 = readback_u16_buffer(device, queue, &gpu_u16_bufs_64[i], n_64).unwrap();
        assert_eq!(
            gpu_u16, cpu_64[i].pixels,
            "64x48 masked u16 mismatch on frame {i} (is_p={})",
            cpu_64[i].is_p_frame
        );
        let gpu_f32 = readback_f32_buffer(device, queue, &gpu_f32_bufs_64[i], n_64).unwrap();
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
        .decode_to_buffer(device, queue, &prep_lidar[0], GpuOutputFormat::PackedU16)
        .unwrap();
    device.poll(wgpu::Maintain::Wait);

    let t_u16 = Instant::now();
    let gpu_u16_lidar = pipeline
        .decode_sequence_to_buffers(device, queue, &prep_lidar, GpuOutputFormat::PackedU16)
        .unwrap();
    device.poll(wgpu::Maintain::Wait);
    let dt_lidar_u16 = t_u16.elapsed();

    let t_f32 = Instant::now();
    let gpu_f32_lidar = pipeline
        .decode_sequence_to_buffers(device, queue, &prep_lidar, GpuOutputFormat::MetricF32)
        .unwrap();
    device.poll(wgpu::Maintain::Wait);
    let dt_lidar_f32 = t_f32.elapsed();

    for i in 0..cpu_lidar.len() {
        let gpu_u16 = readback_u16_buffer(device, queue, &gpu_u16_lidar[i], n_lidar).unwrap();
        assert_eq!(
            gpu_u16, cpu_lidar[i].pixels,
            "128x1024 LiDAR u16 mismatch on frame {i} (is_p={})",
            cpu_lidar[i].is_p_frame
        );
        let gpu_f32 = readback_f32_buffer(device, queue, &gpu_f32_lidar[i], n_lidar).unwrap();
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
    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = shared_headless_gpu() else {
        eprintln!("No headless GPU adapter available; skipping live GPU edge-case test.");
        return;
    };
    let (device, queue, pipeline) = (&gpu.device, &gpu.queue, &gpu.pipeline);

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
        .decode_to_buffer(device, queue, &prep_lm, GpuOutputFormat::PackedU16)
        .unwrap();
    let buf_f32 = pipeline
        .decode_to_buffer(device, queue, &prep_lm, GpuOutputFormat::MetricF32)
        .unwrap();
    let got_u16 = readback_u16_buffer(device, queue, &buf_u16, (w * h) as usize).unwrap();
    let got_f32 = readback_f32_buffer(device, queue, &buf_f32, (w * h) as usize).unwrap();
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
        .decode_sdp_sequence_to_buffers(device, queue, &sdp_th, GpuOutputFormat::PackedU16)
        .unwrap();
    let gpu_th_f32 = pipeline
        .decode_sdp_sequence_to_buffers(device, queue, &sdp_th, GpuOutputFormat::MetricF32)
        .unwrap();

    for i in 0..2 {
        let got_u = readback_u16_buffer(device, queue, &gpu_th_u16[i], n_th).unwrap();
        assert_eq!(
            got_u, cpu_th[i].pixels,
            "thermal odd-width quantized u16 mismatch frame {i}"
        );
        let got_f = readback_f32_buffer(device, queue, &gpu_th_f32[i], n_th).unwrap();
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
        .decode_sdp_sequence_to_buffers(device, queue, &sdp_tall, GpuOutputFormat::PackedU16)
        .unwrap();
    for i in 0..2 {
        let got = readback_u16_buffer(device, queue, &gpu_tall[i], n_tall).unwrap();
        assert_eq!(
            got, cpu_tall[i].pixels,
            "tall 31x320 multi-tile mismatch frame {i}"
        );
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
            .decode_to_buffer(device, queue, &prep, GpuOutputFormat::PackedU16)
            .unwrap();
        let bf = pipeline
            .decode_to_buffer(device, queue, &prep, GpuOutputFormat::MetricF32)
            .unwrap();
        assert_eq!(
            readback_u16_buffer(device, queue, &bu, px.len()).unwrap(),
            *px
        );
        let got_f = readback_f32_buffer(device, queue, &bf, px.len()).unwrap();
        assert_metric_f32_matches(&got_f, px, &spec, &format!("edge {w1}x{h1}"));
    }

    // 5. Multi-tile wide frames (> 1024 px/row): odd width 1301x9 (masked I+P) and even 2048x8
    //    (all-valid I+P), verifying carry_val and tile_res_off handoff across 1024-pixel tiles.
    {
        let spec_wide_odd = DepthSpec::new(1301, 9);
        let n_wo = (spec_wide_odd.width * spec_wide_odd.height) as usize;
        let mut wo0 = vec![0u16; n_wo];
        let mut wo1 = vec![0u16; n_wo];
        for r in 0..spec_wide_odd.height {
            for c in 0..spec_wide_odd.width {
                let idx = (r * spec_wide_odd.width + c) as usize;
                // Deliberately put holes right on the 1023/1024 tile boundary and at row edges.
                if r == 4 || c == 1023 || c == 1024 || (r + c) % 23 == 0 {
                    wo0[idx] = 0;
                    wo1[idx] = 0;
                } else {
                    let v0 = (2500 + r * 70 + (c % 257) * 5) as u16;
                    wo0[idx] = v0;
                    wo1[idx] = if (r & 1) == 0 {
                        (v0 as i32 + ((c % 5) as i32 - 2)).clamp(1, 65535) as u16
                    } else {
                        (5000 + r * 50 + (c % 193) * 7) as u16
                    };
                }
            }
        }
        let sdp_wo = encode_sequence(
            &spec_wide_odd,
            &[&wo0, &wo1],
            &EncodeOptions {
                predictor: Predictor::HorizDelta,
                backend: EntropyBackend::SimdPfor,
                quant_step: 1,
                keyframe_interval: 10,
            },
        )
        .unwrap();
        let cpu_wo = decode_all(&sdp_wo).unwrap();
        let gpu_wo = pipeline
            .decode_sdp_sequence_to_buffers(device, queue, &sdp_wo, GpuOutputFormat::PackedU16)
            .unwrap();
        for i in 0..2 {
            let got = readback_u16_buffer(device, queue, &gpu_wo[i], n_wo).unwrap();
            assert_eq!(got, cpu_wo[i].pixels, "wide odd 1301x9 mismatch frame {i}");
        }

        let spec_wide_even = DepthSpec::new(2048, 8);
        let n_we = (spec_wide_even.width * spec_wide_even.height) as usize;
        let mut we0 = vec![0u16; n_we];
        let mut we1 = vec![0u16; n_we];
        for r in 0..spec_wide_even.height {
            for c in 0..spec_wide_even.width {
                let idx = (r * spec_wide_even.width + c) as usize;
                let v0 = (3000 + r * 120 + (c % 512) * 3) as u16;
                we0[idx] = v0;
                we1[idx] = (v0 as i32 + ((c % 3) as i32 - 1)).clamp(1, 65535) as u16;
            }
        }
        let sdp_we = encode_sequence(
            &spec_wide_even,
            &[&we0, &we1],
            &EncodeOptions {
                predictor: Predictor::HorizDelta,
                backend: EntropyBackend::SimdPfor,
                quant_step: 1,
                keyframe_interval: 10,
            },
        )
        .unwrap();
        let cpu_we = decode_all(&sdp_we).unwrap();
        let gpu_we_u16 = pipeline
            .decode_sdp_sequence_to_buffers(device, queue, &sdp_we, GpuOutputFormat::PackedU16)
            .unwrap();
        let gpu_we_f32 = pipeline
            .decode_sdp_sequence_to_buffers(device, queue, &sdp_we, GpuOutputFormat::MetricF32)
            .unwrap();
        for i in 0..2 {
            let got_u = readback_u16_buffer(device, queue, &gpu_we_u16[i], n_we).unwrap();
            assert_eq!(
                got_u, cpu_we[i].pixels,
                "wide even 2048x8 u16 mismatch frame {i}"
            );
            let got_f = readback_f32_buffer(device, queue, &gpu_we_f32[i], n_we).unwrap();
            assert_metric_f32_matches(
                &got_f,
                &cpu_we[i].pixels,
                &spec_wide_even,
                &format!("wide even 2048x8 frame {i}"),
            );
        }
    }
}

fn assert_points_match_cpu(
    gpu_pts: &[[f32; 4]],
    cpu_u16: &[u16],
    width: u32,
    height: u32,
    intrinsics: &PinholeIntrinsics,
    tol_m: f32,
    ctx: &str,
) {
    assert_eq!(
        gpu_pts.len(),
        (width * height) as usize,
        "{ctx}: length mismatch"
    );
    for r in 0..height {
        for c in 0..width {
            let idx = (r * width + c) as usize;
            let got = gpu_pts[idx];
            let exp = intrinsics.unproject_u16_pixel(c, r, cpu_u16[idx]);
            if exp[3] == 0.0 {
                assert_eq!(
                    got.map(f32::to_bits),
                    [0u32; 4],
                    "{ctx}: invalid pixel ({c},{r}) expected exact (0,0,0,0), got {got:?}"
                );
            } else {
                assert_eq!(
                    got[3], 1.0,
                    "{ctx}: valid pixel ({c},{r}) expected w=1.0, got {}",
                    got[3]
                );
                for axis in 0..3 {
                    let diff = (got[axis] - exp[axis]).abs();
                    assert!(
                        diff <= tol_m,
                        "{ctx}: pixel ({c},{r}) axis {axis} gpu={} exp={} diff={diff}",
                        got[axis],
                        exp[axis]
                    );
                }
            }
        }
    }
}

#[test]
fn gpu_depth_to_points_unprojection_asymmetric_landmarks_and_parity() {
    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = shared_headless_gpu() else {
        eprintln!("No headless GPU adapter available; skipping 3D point-cloud GPU test.");
        return;
    };
    let (device, queue, pipeline) = (&gpu.device, &gpu.queue, &gpu.pipeline);

    // 1. Asymmetric landmark orientation check on odd-width 17x13 depth image:
    //    top-left, top-right, bottom-left, center, plus invalid zero pixels.
    let w = 17u32;
    let h = 13u32;
    let cx = 8.0f32;
    let cy = 6.0f32;
    let fx = 10.0f32;
    let fy = 20.0f32;
    let spec = DepthSpec::new(w, h);
    let intr = PinholeIntrinsics::from_depth_spec(&spec, fx, fy, cx, cy);

    let mut depth = vec![0u16; (w * h) as usize];
    depth[0] = 2000; // top-left (0, 0), Z = 2.0 m -> X = -1.6 m, Y = -0.6 m
    depth[(w - 1) as usize] = 3000; // top-right (16, 0), Z = 3.0 m -> X = +2.4 m, Y = -0.9 m
    depth[((h - 1) * w) as usize] = 4000; // bottom-left (0, 12), Z = 4.0 m -> X = -3.2 m, Y = +1.2 m
    depth[(6 * w + 8) as usize] = 5000; // center (8, 6), Z = 5.0 m -> X = 0.0 m, Y = 0.0 m
    depth[(9 * w + 12) as usize] = 2500; // asymmetric off-center (12, 9) -> X = +1.0 m, Y = +0.375 m

    let sdp = encode_frame(
        &spec,
        &depth,
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 1,
        },
    )
    .unwrap();
    let prep = prepare_pfor_frame(&sdp, 0).unwrap();

    // Unproject directly from decoded GPU PackedU16 buffer.
    let buf_u16 = pipeline
        .decode_to_buffer(device, queue, &prep, GpuOutputFormat::PackedU16)
        .unwrap();
    let pts_from_u16_buf = pipeline
        .unproject_to_points(
            device,
            queue,
            &buf_u16,
            GpuOutputFormat::PackedU16,
            w,
            h,
            &intr,
        )
        .unwrap();
    let pts_u16 =
        readback_points_buffer(device, queue, &pts_from_u16_buf, (w * h) as usize).unwrap();
    assert_points_match_cpu(&pts_u16, &depth, w, h, &intr, 1e-6, "17x13 from PackedU16");

    // Verify explicit sign/quadrant orientation landmarks (+X right, +Y down, +Z forward):
    let p_tl = pts_u16[0];
    let p_tr = pts_u16[(w - 1) as usize];
    let p_bl = pts_u16[((h - 1) * w) as usize];
    let p_center = pts_u16[(6 * w + 8) as usize];
    let p_invalid = pts_u16[(12 * w + 16) as usize];
    assert!(p_tl[0] < 0.0 && p_tl[1] < 0.0 && (p_tl[2] - 2.0).abs() < 1e-6 && p_tl[3] == 1.0);
    assert!(p_tr[0] > 0.0 && p_tr[1] < 0.0 && (p_tr[2] - 3.0).abs() < 1e-6 && p_tr[3] == 1.0);
    assert!(p_bl[0] < 0.0 && p_bl[1] > 0.0 && (p_bl[2] - 4.0).abs() < 1e-6 && p_bl[3] == 1.0);
    assert!(
        p_center[0].abs() < 1e-6
            && p_center[1].abs() < 1e-6
            && (p_center[2] - 5.0).abs() < 1e-6
            && p_center[3] == 1.0
    );
    assert_eq!(p_invalid.map(f32::to_bits), [0u32; 4]);

    // Unproject directly from decoded GPU MetricF32 buffer.
    let buf_f32 = pipeline
        .decode_to_buffer(device, queue, &prep, GpuOutputFormat::MetricF32)
        .unwrap();
    let pts_from_f32_buf = pipeline
        .unproject_to_points(
            device,
            queue,
            &buf_f32,
            GpuOutputFormat::MetricF32,
            w,
            h,
            &intr,
        )
        .unwrap();
    let pts_f32 =
        readback_points_buffer(device, queue, &pts_from_f32_buf, (w * h) as usize).unwrap();
    assert_points_match_cpu(&pts_f32, &depth, w, h, &intr, 1e-5, "17x13 from MetricF32");

    // 2. Custom zero_value (65535) + unit scale (1/100) + offset (+1 m) on 64x48 masked frame.
    let spec_custom = DepthSpec {
        width: 64,
        height: 48,
        channel_kind: ChannelKind::DepthMm,
        zero_value: 65_535,
        unit_scale_num: 1,
        unit_scale_den: 100,
        unit_offset: 1,
    };
    let intr_custom = PinholeIntrinsics::from_depth_spec(&spec_custom, 60.0, 55.0, 32.0, 24.0);
    let mut custom_px = vec![65_535u16; 64 * 48];
    for r in 0..48u32 {
        for c in 0..64u32 {
            if (r + c) % 5 != 0 {
                custom_px[(r * 64 + c) as usize] = (100 + r * 10 + c * 3) as u16;
            }
        }
    }
    let sdp_c = encode_frame(
        &spec_custom,
        &custom_px,
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 1,
        },
    )
    .unwrap();
    let prep_c = prepare_pfor_frame(&sdp_c, 0).unwrap();
    let bu_c = pipeline
        .decode_to_buffer(device, queue, &prep_c, GpuOutputFormat::PackedU16)
        .unwrap();
    let pts_c_buf = pipeline
        .unproject_to_points(
            device,
            queue,
            &bu_c,
            GpuOutputFormat::PackedU16,
            64,
            48,
            &intr_custom,
        )
        .unwrap();
    let pts_c = readback_points_buffer(device, queue, &pts_c_buf, 64 * 48).unwrap();
    assert_points_match_cpu(
        &pts_c,
        &custom_px,
        64,
        48,
        &intr_custom,
        1e-5,
        "64x48 custom",
    );

    // 3. Non-finite (`+Inf`, `-Inf`, `NaN`) and non-positive (`-1.5`, `-0.0`, `0.0`) MetricF32
    //    parity check: GPU must emit exact `(0, 0, 0, 0)` matching CPU `unproject_f32_pixel`.
    let special_f32: [f32; 8] = [
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -1.5,
        -0.0,
        0.0,
        2.5,
        4.0,
    ];
    let intr_sp = PinholeIntrinsics {
        fx: 10.0,
        fy: 20.0,
        cx: 2.0,
        cy: 1.0,
        unit_scale_num: 1,
        unit_scale_den: 1000,
        unit_offset: 0,
        zero_value: 0,
    };
    let sp_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdp-test-nonfinite-f32"),
        size: (special_f32.len() * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    {
        let mut view = sp_buf.slice(..).get_mapped_range_mut();
        for (i, &val) in special_f32.iter().enumerate() {
            view[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    sp_buf.unmap();
    let sp_pts_buf = pipeline
        .unproject_to_points(
            device,
            queue,
            &sp_buf,
            GpuOutputFormat::MetricF32,
            4,
            2,
            &intr_sp,
        )
        .unwrap();
    let sp_pts = readback_points_buffer(device, queue, &sp_pts_buf, 8).unwrap();
    for (idx, &z) in special_f32.iter().enumerate() {
        let col = (idx % 4) as u32;
        let row = (idx / 4) as u32;
        let exp = intr_sp.unproject_f32_pixel(col, row, z);
        if exp[3] == 0.0 {
            assert_eq!(
                sp_pts[idx].map(f32::to_bits),
                [0u32; 4],
                "non-finite/non-positive f32 pixel {idx} (z={z}) expected exact (0,0,0,0), got {:?}",
                sp_pts[idx]
            );
        } else {
            assert_eq!(sp_pts[idx][3], 1.0);
            for axis in 0..3 {
                assert!(
                    (sp_pts[idx][axis] - exp[axis]).abs() < 1e-6,
                    "special f32 pixel {idx} axis {axis}: gpu={} exp={}",
                    sp_pts[idx][axis],
                    exp[axis]
                );
            }
        }
    }
}

fn build_raw_i_frame_sdp(width: u32, height: u32, residual_payload: &[u8]) -> Vec<u8> {
    let valid_count = width * height;
    let mut frame = Vec::with_capacity(17 + residual_payload.len());
    frame.push(FLAG_ALL_VALID);
    frame.extend_from_slice(&valid_count.to_le_bytes());
    frame.extend_from_slice(&0u32.to_le_bytes()); // mask_len = 0
    frame.extend_from_slice(&0u32.to_le_bytes()); // row_mode_len = 0
    frame.extend_from_slice(&(residual_payload.len() as u32).to_le_bytes());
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
    sdp.extend_from_slice(&1u32.to_le_bytes());
    sdp.extend_from_slice(&1000u32.to_le_bytes());
    sdp.extend_from_slice(&0i32.to_le_bytes());
    sdp.extend_from_slice(&(frame.len() as u64).to_le_bytes());
    let crc = crc32c(&sdp[0..44]);
    sdp.extend_from_slice(&crc.to_le_bytes());
    sdp.extend_from_slice(&0u64.to_le_bytes());
    sdp.extend_from_slice(&(frame.len() as u32).to_le_bytes());
    sdp.extend_from_slice(&frame);
    sdp
}

#[test]
fn gpu_detects_oor_samples_mismatched_quant_step_and_unproject_limits() {
    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = shared_headless_gpu() else {
        eprintln!("No headless GPU adapter available; skipping GPU validation/OOR test.");
        return;
    };
    let (device, queue, pipeline) = (&gpu.device, &gpu.queue, &gpu.pipeline);

    // 1. F10: Adversarial 1x1 horizontal I-frame with residual `-1` (ZigZag = 1, b = 1, byte = 0x01).
    let sdp_neg1 = build_raw_i_frame_sdp(1, 1, &[1u8, 0x01]);
    assert!(matches!(
        decode_all(&sdp_neg1),
        Err(DepthError::CorruptStream(_))
    ));
    let prep_neg1 = prepare_pfor_frame(&sdp_neg1, 0).unwrap();
    let err_single = pipeline.decode_to_u16_checked(device, queue, &prep_neg1);
    assert_eq!(
        err_single,
        Err(GpuDecodeError::Depth(DepthError::CorruptStream(
            "reconstructed sample out of u16 range"
        )))
    );
    let uploaded_neg1 = pipeline
        .upload_sequence(
            device,
            std::slice::from_ref(&prep_neg1),
            GpuOutputFormat::PackedU16,
        )
        .unwrap();
    pipeline.dispatch_uploaded_sequence(device, queue, &uploaded_neg1);
    assert_eq!(
        uploaded_neg1.check_status(device, queue),
        Err(GpuDecodeError::Depth(DepthError::CorruptStream(
            "reconstructed sample out of u16 range"
        )))
    );

    // Positive overflow: 2x1 frame with residuals [+40000, +30000] -> raw = 70000 > 65535.
    // ZigZag(+40000) = 80000 (0x13880), ZigZag(+30000) = 60000 (0x0EA60), b = 17 (5 bytes LSB-first).
    let bits: u64 = 80_000u64 | (60_000u64 << 17);
    let mut res_over = vec![17u8];
    res_over.extend_from_slice(&bits.to_le_bytes()[..5]);
    let sdp_over = build_raw_i_frame_sdp(2, 1, &res_over);
    let prep_over = prepare_pfor_frame(&sdp_over, 0).unwrap();
    assert_eq!(
        pipeline.decode_sequence_to_u16_checked(device, queue, &[prep_over]),
        Err(GpuDecodeError::Depth(DepthError::CorruptStream(
            "reconstructed sample out of u16 range"
        )))
    );

    // Valid 1x1 frame (`[65535]`) must pass checked decode cleanly.
    let sdp_ok = encode_frame(
        &DepthSpec::new(1, 1),
        &[65_535],
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 1,
        },
    )
    .unwrap();
    let prep_ok = prepare_pfor_frame(&sdp_ok, 0).unwrap();
    assert_eq!(
        pipeline
            .decode_to_u16_checked(device, queue, &prep_ok)
            .unwrap(),
        vec![65_535]
    );

    // 2. F12: Mismatched `quant_step` across frames in a sequence is rejected cleanly
    //    (using legitimately prepared frames since `PreparedGpuFrame` fields are encapsulated).
    let sdp_q2 = encode_frame(
        &DepthSpec::new(1, 1),
        &[65_535],
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 2,
            keyframe_interval: 1,
        },
    )
    .unwrap();
    let prep_q2 = prepare_pfor_frame(&sdp_q2, 0).unwrap();
    assert_eq!(prep_ok.quant_step(), 1);
    assert_eq!(prep_q2.quant_step(), 2);
    assert!(matches!(
        pipeline.upload_sequence(
            device,
            &[prep_ok.clone(), prep_q2],
            GpuOutputFormat::PackedU16
        ),
        Err(GpuDecodeError::InvalidInput(_))
    ));
    // Verify `SdpGpuPipeline::try_new` succeeds on a baseline WebGPU device (>= 8 storage buffers)
    // and cleanly rejects a device limited to < 8 storage buffers per shader stage.
    assert!(SdpGpuPipeline::try_new(device).is_ok());
    {
        let low_limits = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 7,
            ..wgpu::Limits::default()
        };
        if let Ok((low_dev, _low_q)) = pollster::block_on(gpu.adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("sdp-low-storage-limit-test"),
                required_features: wgpu::Features::empty(),
                required_limits: low_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )) {
            assert!(matches!(
                SdpGpuPipeline::try_new(&low_dev),
                Err(GpuDecodeError::InvalidInput(_))
            ));
            low_dev.poll(wgpu::Maintain::Wait);
        }
    }

    // 3. F11 + Grok #1: Unproject dimensions, overflow, buffer size, and usage validation.
    let intr = PinholeIntrinsics::from_depth_spec(&DepthSpec::new(4, 4), 10.0, 10.0, 2.0, 2.0);
    let tiny_storage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdp-tiny-storage"),
        size: 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let non_storage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdp-non-storage"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // Dimensions exceeding MAX_PIXELS_PER_FRAME or overflowing u32/u64.
    assert!(matches!(
        pipeline.unproject_to_points(
            device,
            queue,
            &tiny_storage,
            GpuOutputFormat::PackedU16,
            1_048_576,
            65,
            &intr,
        ),
        Err(GpuDecodeError::InvalidInput(_))
    ));
    assert!(matches!(
        pipeline.unproject_to_points(
            device,
            queue,
            &tiny_storage,
            GpuOutputFormat::PackedU16,
            u32::MAX,
            2,
            &intr,
        ),
        Err(GpuDecodeError::InvalidInput(_))
    ));
    // Undersized depth_buffer and missing STORAGE usage in encode_unproject_to_points.
    let pts_ok = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdp-pts-4x4"),
        size: 16 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    assert!(matches!(
        pipeline.encode_unproject_to_points(
            device,
            &mut enc,
            &tiny_storage,
            GpuOutputFormat::PackedU16,
            4,
            4,
            &intr,
            &pts_ok,
        ),
        Err(GpuDecodeError::InvalidInput(_))
    ));
    assert!(matches!(
        pipeline.encode_unproject_to_points(
            device,
            &mut enc,
            &non_storage,
            GpuOutputFormat::PackedU16,
            4,
            4,
            &intr,
            &pts_ok,
        ),
        Err(GpuDecodeError::InvalidInput(_))
    ));
    assert!(matches!(
        pipeline.encode_unproject_to_points(
            device,
            &mut enc,
            &pts_ok,
            GpuOutputFormat::PackedU16,
            4,
            4,
            &intr,
            &tiny_storage,
        ),
        Err(GpuDecodeError::InvalidInput(_))
    ));
}

#[test]
#[allow(clippy::manual_is_multiple_of)]
fn gpu_warmed_30_frame_128x1024_lidar_throughput_and_parity() {
    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = shared_headless_gpu() else {
        eprintln!("No headless GPU adapter available; skipping warmed 30-frame LiDAR benchmark.");
        return;
    };
    let (device, queue, pipeline) = (&gpu.device, &gpu.queue, &gpu.pipeline);

    const NUM_FRAMES: usize = 30;
    let spec = DepthSpec {
        width: 1024,
        height: 128,
        channel_kind: ChannelKind::LidarRangeMm,
        zero_value: 0,
        unit_scale_num: 1,
        unit_scale_den: 1000,
        unit_offset: 0,
    };
    let n_px = (spec.width * spec.height) as usize;
    let total_px = (n_px * NUM_FRAMES) as f64;
    let total_gpx = total_px / 1e9;
    let intr = PinholeIntrinsics::from_depth_spec(&spec, 512.0, 256.0, 512.0, 64.0);

    for &(label, masked) in &[("masked_sky_lidar", true), ("dense_all_valid_lidar", false)] {
        let mut seed = 0x1234_9876_CAFE_BEEFu64;
        let mut frames = Vec::with_capacity(NUM_FRAMES);
        for t in 0..NUM_FRAMES as u32 {
            let mut f = vec![0u16; n_px];
            for r in 0..spec.height {
                for c in 0..spec.width {
                    let idx = (r * spec.width + c) as usize;
                    if masked && (r < 18 || (r < 32 && (c + t * 7) % 13 == 0)) {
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
            frames.push(f);
        }
        let refs: Vec<&[u16]> = frames.iter().map(|v| v.as_slice()).collect();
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
        let cpu = decode_all(&sdp).unwrap();
        let prep = prepare_pfor_sequence(&sdp).unwrap();

        // 1. Pre-upload 30-frame sequence into VRAM, warm up, then measure pure warmed GPU
        //    compute dispatch throughput (single submission, zero staging readback).
        let uploaded_u16 = pipeline
            .upload_sequence(device, &prep, GpuOutputFormat::PackedU16)
            .unwrap();
        let uploaded_f32 = pipeline
            .upload_sequence(device, &prep, GpuOutputFormat::MetricF32)
            .unwrap();

        // Warmup runs so Vulkan pipeline caches and GPU clocks settle.
        for _ in 0..3 {
            pipeline.dispatch_uploaded_sequence(device, queue, &uploaded_u16);
            pipeline.dispatch_uploaded_sequence(device, queue, &uploaded_f32);
            device.poll(wgpu::Maintain::Wait);
        }

        const ITERS: usize = 10;
        let mut best_compute_u16 = f64::INFINITY;
        let mut sum_compute_u16 = 0.0;
        for _ in 0..ITERS {
            let t0 = Instant::now();
            pipeline.dispatch_uploaded_sequence(device, queue, &uploaded_u16);
            device.poll(wgpu::Maintain::Wait);
            let dt = t0.elapsed().as_secs_f64();
            best_compute_u16 = best_compute_u16.min(dt);
            sum_compute_u16 += dt;
        }
        let mean_compute_u16 = sum_compute_u16 / ITERS as f64;

        let mut best_compute_f32 = f64::INFINITY;
        let mut sum_compute_f32 = 0.0;
        for _ in 0..ITERS {
            let t0 = Instant::now();
            pipeline.dispatch_uploaded_sequence(device, queue, &uploaded_f32);
            device.poll(wgpu::Maintain::Wait);
            let dt = t0.elapsed().as_secs_f64();
            best_compute_f32 = best_compute_f32.min(dt);
            sum_compute_f32 += dt;
        }
        let mean_compute_f32 = sum_compute_f32 / ITERS as f64;

        // 2. Verify bit-exact u16 + f32 + 3D point-cloud parity against CPU reference.
        for (i, cpu_frame) in cpu.iter().enumerate().take(NUM_FRAMES) {
            let got_u16 =
                readback_u16_buffer(device, queue, &uploaded_u16.output_buffers()[i], n_px)
                    .unwrap();
            assert_eq!(
                got_u16, cpu_frame.pixels,
                "{label} 30-frame u16 mismatch on frame {i}"
            );
            let got_f32 =
                readback_f32_buffer(device, queue, &uploaded_f32.output_buffers()[i], n_px)
                    .unwrap();
            assert_metric_f32_matches(
                &got_f32,
                &cpu_frame.pixels,
                &spec,
                &format!("{label} 30-frame f32 frame {i}"),
            );
        }
        // Verify 3D point-cloud unprojection on frame 0 (I-frame) and frame 29 (last P-frame).
        for &fi in &[0usize, NUM_FRAMES - 1] {
            let pts_buf = pipeline
                .unproject_to_points(
                    device,
                    queue,
                    &uploaded_u16.output_buffers()[fi],
                    GpuOutputFormat::PackedU16,
                    spec.width,
                    spec.height,
                    &intr,
                )
                .unwrap();
            let pts = readback_points_buffer(device, queue, &pts_buf, n_px).unwrap();
            assert_points_match_cpu(
                &pts,
                &cpu[fi].pixels,
                spec.width,
                spec.height,
                &intr,
                1e-4,
                &format!("{label} 3D points frame {fi}"),
            );
        }

        // 3. Warmed upload + compute (zero readback) and end-to-end (upload + compute + batched
        //    staging readback).
        let t_up_comp = Instant::now();
        let e2e_bufs = pipeline
            .decode_sequence_to_buffers(device, queue, &prep, GpuOutputFormat::PackedU16)
            .unwrap();
        device.poll(wgpu::Maintain::Wait);
        let dt_up_comp = t_up_comp.elapsed().as_secs_f64();

        let t_e2e = Instant::now();
        let e2e_bufs2 = pipeline
            .decode_sequence_to_buffers(device, queue, &prep, GpuOutputFormat::PackedU16)
            .unwrap();
        let readback_frames = readback_u16_buffers(device, queue, &e2e_bufs2, n_px).unwrap();
        let dt_e2e = t_e2e.elapsed().as_secs_f64();
        assert_eq!(e2e_bufs.len(), NUM_FRAMES);
        assert_eq!(readback_frames.len(), NUM_FRAMES);
        assert_eq!(readback_frames[0], cpu[0].pixels);
        assert_eq!(readback_frames[NUM_FRAMES - 1], cpu[NUM_FRAMES - 1].pixels);

        // 4. Direct-to-VRAM 3D point-cloud unprojection throughput (30 frames chained in one submit).
        let pts_out: Vec<wgpu::Buffer> = (0..NUM_FRAMES)
            .map(|i| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("sdp-bench-pts-{i}")),
                    size: (n_px * 16) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
            .collect();
        // Warmup unproject
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdp-bench-unproject-warm"),
            });
            for (i, dst) in pts_out.iter().enumerate() {
                pipeline
                    .encode_unproject_to_points(
                        device,
                        &mut enc,
                        &uploaded_u16.output_buffers()[i],
                        GpuOutputFormat::PackedU16,
                        spec.width,
                        spec.height,
                        &intr,
                        dst,
                    )
                    .unwrap();
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
        }
        let t_pts = Instant::now();
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sdp-bench-unproject"),
            });
            for (i, dst) in pts_out.iter().enumerate() {
                pipeline
                    .encode_unproject_to_points(
                        device,
                        &mut enc,
                        &uploaded_u16.output_buffers()[i],
                        GpuOutputFormat::PackedU16,
                        spec.width,
                        spec.height,
                        &intr,
                        dst,
                    )
                    .unwrap();
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
        }
        let dt_pts = t_pts.elapsed().as_secs_f64();

        eprintln!(
            "[30x 128x1024 {label}] Pure warmed GPU compute (VRAM, 0 readback):\n  \
             PackedU16: mean={:.3} ms ({:.0} scans/s, {:.2} Gpx/s) | best={:.3} ms ({:.0} scans/s, {:.2} Gpx/s)\n  \
             MetricF32: mean={:.3} ms ({:.0} scans/s, {:.2} Gpx/s) | best={:.3} ms ({:.0} scans/s, {:.2} Gpx/s)\n  \
             3D Point-Cloud Unproject (VRAM): {:.3} ms ({:.0} scans/s, {:.2} Gpx/s)\n  \
             Upload+Compute (0 readback): {:.3} ms ({:.0} scans/s, {:.2} Gpx/s)\n  \
             End-to-end (upload+compute+batched readback): {:.3} ms ({:.0} scans/s, {:.2} Gpx/s)",
            mean_compute_u16 * 1000.0,
            NUM_FRAMES as f64 / mean_compute_u16,
            total_gpx / mean_compute_u16,
            best_compute_u16 * 1000.0,
            NUM_FRAMES as f64 / best_compute_u16,
            total_gpx / best_compute_u16,
            mean_compute_f32 * 1000.0,
            NUM_FRAMES as f64 / mean_compute_f32,
            total_gpx / mean_compute_f32,
            best_compute_f32 * 1000.0,
            NUM_FRAMES as f64 / best_compute_f32,
            total_gpx / best_compute_f32,
            dt_pts * 1000.0,
            NUM_FRAMES as f64 / dt_pts,
            total_gpx / dt_pts,
            dt_up_comp * 1000.0,
            NUM_FRAMES as f64 / dt_up_comp,
            total_gpx / dt_up_comp,
            dt_e2e * 1000.0,
            NUM_FRAMES as f64 / dt_e2e,
            total_gpx / dt_e2e,
        );
    }
}

#[test]
#[allow(clippy::manual_is_multiple_of)]
fn gpu_wave_batch_subwave_chunking_masked_subset_and_pframe_oor() {
    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = shared_headless_gpu() else {
        eprintln!("No headless GPU adapter available; skipping wave-batch edge-case test.");
        return;
    };
    let (device, queue, pipeline) = (&gpu.device, &gpu.queue, &gpu.pipeline);

    // 1. >32 I-frames in wave 0 (35 frames, keyframe_interval=1) exercising sub-wave chunking
    //    across MAX_WAVE_FRAMES=32 on even-width `reconstruct_intra_even` + batched `bp128_unpack`.
    let spec_35 = DepthSpec::new(34, 12); // even width NOT divisible by 4 (34 % 4 == 2)
    let n_35 = (spec_35.width * spec_35.height) as usize;
    let frames_35: Vec<Vec<u16>> = (0..35u32)
        .map(|t| {
            (0..n_35)
                .map(|i| {
                    let r = i as u32 / spec_35.width;
                    let c = i as u32 % spec_35.width;
                    if (r + c + t) % 11 == 0 {
                        0
                    } else {
                        (1000 + t * 50 + r * 17 + c * 3) as u16
                    }
                })
                .collect()
        })
        .collect();
    let refs_35: Vec<&[u16]> = frames_35.iter().map(|v| v.as_slice()).collect();
    let sdp_35 = encode_sequence(
        &spec_35,
        &refs_35,
        &EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 1,
        },
    )
    .unwrap();
    let cpu_35 = decode_all(&sdp_35).unwrap();
    let prep_35 = prepare_pfor_sequence(&sdp_35).unwrap();
    let gpu_35 = pipeline
        .decode_sequence_to_u16_checked(device, queue, &prep_35)
        .unwrap();
    for i in 0..35 {
        assert_eq!(
            gpu_35[i], cpu_35[i].pixels,
            "35-I-frame sub-wave mismatch on frame {i}"
        );
    }

    // 2. Masked static-hole P-frame sequence (`cur_mask` subset of `prev_mask`, exercising
    //    masked `all_temporal` zero-scan + skipped `compute_row_seeds`) and quant_step=3.
    let spec_sub = DepthSpec::new(40, 16);
    let n_sub = (spec_sub.width * spec_sub.height) as usize;
    let mut sub_frames = Vec::with_capacity(5);
    for t in 0..5u32 {
        let mut f = vec![0u16; n_sub];
        for r in 0..spec_sub.height {
            for c in 0..spec_sub.width {
                // Static sky + monotonically shrinking valid mask (`cur` is always subset of `prev`).
                if r < 2 + t || (c % 9 == 0) {
                    continue;
                }
                f[(r * spec_sub.width + c) as usize] = (3000 + r * 40 + c * 5 + t * 2) as u16;
            }
        }
        sub_frames.push(f);
    }
    let refs_sub: Vec<&[u16]> = sub_frames.iter().map(|v| v.as_slice()).collect();
    for &qs in &[1u16, 3u16] {
        let sdp_sub = encode_sequence(
            &spec_sub,
            &refs_sub,
            &EncodeOptions {
                predictor: Predictor::HorizDelta,
                backend: EntropyBackend::SimdPfor,
                quant_step: qs,
                keyframe_interval: 10,
            },
        )
        .unwrap();
        let cpu_sub = decode_all(&sdp_sub).unwrap();
        let prep_sub = prepare_pfor_sequence(&sdp_sub).unwrap();
        let got_u16 = pipeline
            .decode_sequence_to_u16_checked(device, queue, &prep_sub)
            .unwrap();
        let got_f32_bufs = pipeline
            .decode_sequence_to_buffers(device, queue, &prep_sub, GpuOutputFormat::MetricF32)
            .unwrap();
        for i in 0..5 {
            assert_eq!(
                got_u16[i], cpu_sub[i].pixels,
                "masked subset q={qs} u16 mismatch frame {i}"
            );
            let got_f32 = readback_f32_buffer(device, queue, &got_f32_bufs[i], n_sub).unwrap();
            assert_metric_f32_matches(
                &got_f32,
                &cpu_sub[i].pixels,
                &spec_sub,
                &format!("masked subset q={qs} frame {i}"),
            );
        }
    }

    // 3. OOR detection inside `reconstruct_all_temporal_even`: 2x2 all-valid I-frame `[65535; 4]`
    //    followed by an all-temporal P-frame with residual `+1` -> `65536 > 65535`.
    let mut f0 = Vec::new();
    // I-frame: ALL_VALID, valid=4, b=17, pixels=[65535, 65535, 65535, 65535] -> residuals=[65535, 0, 0, 0]
    // ZigZag(65535) = 131070 (17 bits), remaining 3 = 0 -> 4*17 = 68 bits = 9 bytes LSB-first.
    let mut res0 = vec![17u8];
    res0.extend_from_slice(&131_070u64.to_le_bytes());
    res0.push(0u8);
    f0.push(FLAG_ALL_VALID);
    f0.extend_from_slice(&4u32.to_le_bytes());
    f0.extend_from_slice(&0u32.to_le_bytes());
    f0.extend_from_slice(&0u32.to_le_bytes());
    f0.extend_from_slice(&(res0.len() as u32).to_le_bytes());
    f0.extend_from_slice(&res0);

    // P-frame: FLAG_IS_P_FRAME | FLAG_ALL_VALID, row_modes=[0b11] (both rows temporal),
    // residuals=[+1, 0, 0, 0] -> ZigZag(+1)=2, b=2, 4*2=8 bits -> 1 byte = 0x02.
    let mut f1 = Vec::new();
    let res1 = [2u8, 0x02u8];
    f1.push(sub_depthpack_core::FLAG_IS_P_FRAME | FLAG_ALL_VALID);
    f1.extend_from_slice(&4u32.to_le_bytes());
    f1.extend_from_slice(&0u32.to_le_bytes());
    f1.extend_from_slice(&1u32.to_le_bytes()); // row_mode_len = ceil(2/8) = 1
    f1.extend_from_slice(&(res1.len() as u32).to_le_bytes());
    f1.push(0b11u8); // both rows temporal -> triggers `reconstruct_all_temporal_even`
    f1.extend_from_slice(&res1);

    let mut sdp_p_oor = Vec::new();
    sdp_p_oor.extend_from_slice(MAGIC);
    sdp_p_oor.push(VERSION);
    sdp_p_oor.push(ChannelKind::DepthMm as u8);
    sdp_p_oor.push(Predictor::HorizDelta as u8);
    sdp_p_oor.push(EntropyBackend::SimdPfor as u8);
    sdp_p_oor.extend_from_slice(&2u32.to_le_bytes()); // width = 2 (even!)
    sdp_p_oor.extend_from_slice(&2u32.to_le_bytes()); // height = 2
    sdp_p_oor.extend_from_slice(&2u32.to_le_bytes()); // frame_count = 2
    sdp_p_oor.extend_from_slice(&1u16.to_le_bytes()); // quant_step = 1
    sdp_p_oor.extend_from_slice(&0u16.to_le_bytes()); // zero_value = 0
    sdp_p_oor.extend_from_slice(&1u32.to_le_bytes());
    sdp_p_oor.extend_from_slice(&1000u32.to_le_bytes());
    sdp_p_oor.extend_from_slice(&0i32.to_le_bytes());
    sdp_p_oor.extend_from_slice(&((f0.len() + f1.len()) as u64).to_le_bytes());
    let crc = crc32c(&sdp_p_oor[0..44]);
    sdp_p_oor.extend_from_slice(&crc.to_le_bytes());
    sdp_p_oor.extend_from_slice(&0u64.to_le_bytes());
    sdp_p_oor.extend_from_slice(&(f0.len() as u32).to_le_bytes());
    sdp_p_oor.extend_from_slice(&(f0.len() as u64).to_le_bytes());
    sdp_p_oor.extend_from_slice(&(f1.len() as u32).to_le_bytes());
    sdp_p_oor.extend_from_slice(&f0);
    sdp_p_oor.extend_from_slice(&f1);

    assert!(matches!(
        decode_all(&sdp_p_oor),
        Err(DepthError::CorruptStream(_))
    ));
    let prep_p_oor = prepare_pfor_sequence(&sdp_p_oor).unwrap();
    assert_eq!(
        pipeline.decode_sequence_to_u16_checked(device, queue, &prep_p_oor),
        Err(GpuDecodeError::Depth(DepthError::CorruptStream(
            "reconstructed sample out of u16 range"
        )))
    );
}
