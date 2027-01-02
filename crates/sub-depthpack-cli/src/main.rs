//! `sub-depthpack` CLI: pack, unpack, info, verify, measure.

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{self, Write};
use std::process::{self, Command, Stdio};
use std::time::Instant;

use sub_depthpack_core::{
    decode_all, decode_alri_frame, decode_frame, encode_alri, encode_frame, encode_sequence,
    estimate_intrinsics, extract_sdp1_slice, read_alri_header, read_frame_index, AliceLriConfig,
    ChannelKind, DepthSpec, EncodeOptions, EntropyBackend, FidelityMode, Predictor, FLAG_ALL_VALID,
    FLAG_IS_P_FRAME, FLAG_USES_MED_2D, FLAG_USES_RECOIL_RANS, FRAME_INDEX_ENTRY_LEN, HEADER_LEN,
    MAGIC,
};

fn main() {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_usage();
        process::exit(2);
    };
    let rest: Vec<String> = args.collect();
    let result = match cmd.as_str() {
        "pack" => cmd_pack(&rest),
        "unpack" => cmd_unpack(&rest),
        "info" => cmd_info(&rest),
        "verify" => cmd_verify(&rest),
        "measure" => cmd_measure(&rest),
        "lidar-project" => cmd_lidar_project(&rest),
        "lidar-unproject" => cmd_lidar_unproject(&rest),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("sub-depthpack {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => Err(format!("unknown command '{other}'")),
    };
    if let Err(e) = result {
        let _ = writeln!(io::stderr(), "sub-depthpack: {e}");
        process::exit(1);
    }
}

fn print_usage() {
    println!(
        "sub-depthpack {} — lossless 16-bit depth, thermal, and LiDAR range codec (SDP1)

USAGE:
  sub-depthpack pack --width W --height H [OPTIONS] <in.raw>... <out.sdp>
  sub-depthpack unpack [--frame IDX] <in.sdp> <out.raw>
  sub-depthpack info <in.sdp>
  sub-depthpack verify <in.sdp>
  sub-depthpack verify --width W --height H [OPTIONS] <in.raw>...
  sub-depthpack lidar-project [ALICE_OPTIONS] <in.xyz.f32> <out.alri>
  sub-depthpack lidar-unproject [--frame IDX] <in.alri> <out.xyz.f32>
  sub-depthpack measure [--rounds N] [--check-gates]

OPTIONS (pack / verify):
  --width W              Frame width in pixels (required for raw u16 input)
  --height H             Frame height in pixels (required for raw u16 input)
  --channel KIND         depth | thermal | lidar | nir | generic (default: depth)
  --predictor PRED       horiz | med2d | auto (default: med2d)
  --backend BACKEND      pfor | rans | auto (default: rans)
  --quant STEP           1 = lossless, >1 = uniform range step P_q (default: 1)
  --zero VAL             Invalid/no-return sentinel value (default: 0)
  --keyframe N           Keyframe interval for sequences (default: 30)
  --scale-num N          Physical unit scale numerator (default: 1)
  --scale-den D          Physical unit scale denominator (default: 1000)
  --offset O             Physical unit signed offset (default: 0)

OPTIONS (lidar-project):
  --quant-m F            Nominal coordinate quantization step in metres (default: 0.001)
  --max-offset-m F       Max absolute optical offset in metres (default: 0.15)
  --min-horiz N          Minimum candidate azimuth resolution (default: 256)
  --max-horiz N          Maximum candidate azimuth resolution (default: 4096)
  --max-cols N           Maximum LCM azimuth columns before overflow fallback (default: 8192)
  --range-scale-mm N     Range step in mm per u16 LSB (default: 1)
  --fidelity MODE        geometric | exact (default: geometric)
  --predictor PRED       horiz | med2d | auto (default: horiz)
  --backend BACKEND      pfor | rans | auto (default: pfor)",
        env!("CARGO_PKG_VERSION")
    );
}

struct PackArgs {
    spec: DepthSpec,
    opts: EncodeOptions,
    positionals: Vec<String>,
}

fn parse_channel(s: &str) -> Result<ChannelKind, String> {
    match s.to_ascii_lowercase().as_str() {
        "depth" | "depth_mm" | "0" => Ok(ChannelKind::DepthMm),
        "thermal" | "thermal_mk" | "1" => Ok(ChannelKind::ThermalMk),
        "lidar" | "lidar_range_mm" | "2" => Ok(ChannelKind::LidarRangeMm),
        "nir" | "near_ir" | "near_ir_u16" | "3" => Ok(ChannelKind::NearIrU16),
        "generic" | "generic_u16" | "4" => Ok(ChannelKind::GenericU16),
        _ => Err(format!("unknown channel kind '{s}'")),
    }
}

fn parse_predictor(s: &str) -> Result<Predictor, String> {
    match s.to_ascii_lowercase().as_str() {
        "horiz" | "horiz_delta" | "jiffy" | "0" => Ok(Predictor::HorizDelta),
        "med2d" | "med_2d" | "med" | "1" => Ok(Predictor::Med2D),
        "auto" | "2" => Ok(Predictor::Auto),
        _ => Err(format!("unknown predictor '{s}'")),
    }
}

fn parse_backend(s: &str) -> Result<EntropyBackend, String> {
    match s.to_ascii_lowercase().as_str() {
        "pfor" | "simd_pfor" | "fast" | "0" => Ok(EntropyBackend::SimdPfor),
        "rans" | "recoil" | "recoil_rans" | "archival" | "1" => Ok(EntropyBackend::RecoilRans),
        "auto" | "auto_smallest" | "2" => Ok(EntropyBackend::AutoSmallest),
        _ => Err(format!("unknown backend '{s}'")),
    }
}

fn parse_pack_args(args: &[String]) -> Result<PackArgs, String> {
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut channel_kind = ChannelKind::DepthMm;
    let mut zero_value = 0u16;
    let mut unit_scale_num = 1u32;
    let mut unit_scale_den = 1000u32;
    let mut unit_offset = 0i32;
    let mut opts = EncodeOptions::default();
    let mut positionals = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match a {
            "--width" | "-w" => {
                width = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --width".to_string())?,
                );
            }
            "--height" | "-h" => {
                height = Some(
                    next_val(&mut i, a)?
                        .parse()
                        .map_err(|_| "invalid --height".to_string())?,
                );
            }
            "--channel" => channel_kind = parse_channel(next_val(&mut i, a)?)?,
            "--predictor" => opts.predictor = parse_predictor(next_val(&mut i, a)?)?,
            "--backend" => opts.backend = parse_backend(next_val(&mut i, a)?)?,
            "--quant" => {
                opts.quant_step = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --quant".to_string())?;
            }
            "--zero" => {
                zero_value = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --zero".to_string())?;
            }
            "--keyframe" => {
                opts.keyframe_interval = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --keyframe".to_string())?;
            }
            "--scale-num" => {
                unit_scale_num = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --scale-num".to_string())?;
            }
            "--scale-den" => {
                unit_scale_den = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --scale-den".to_string())?;
            }
            "--offset" => {
                unit_offset = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --offset".to_string())?;
            }
            _ if a.starts_with('-') => return Err(format!("unknown option '{a}'")),
            _ => positionals.push(a.to_string()),
        }
        i += 1;
    }

    let w = width.ok_or_else(|| "missing required --width".to_string())?;
    let h = height.ok_or_else(|| "missing required --height".to_string())?;
    let spec = DepthSpec {
        width: w,
        height: h,
        channel_kind,
        zero_value,
        unit_scale_num,
        unit_scale_den,
        unit_offset,
    };
    spec.validate().map_err(|e| e.to_string())?;
    Ok(PackArgs {
        spec,
        opts,
        positionals,
    })
}

fn load_raw_u16_frames(paths: &[String], per_frame: usize) -> Result<Vec<Vec<u16>>, String> {
    let frame_bytes = per_frame
        .checked_mul(2)
        .ok_or_else(|| "frame byte size overflow".to_string())?;
    let mut frames = Vec::new();
    for path in paths {
        let bytes = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
        if bytes.is_empty() || bytes.len() % frame_bytes != 0 {
            return Err(format!(
                "{path}: byte size {} is not a positive multiple of frame size {} ({} u16 pixels)",
                bytes.len(),
                frame_bytes,
                per_frame
            ));
        }
        for chunk in bytes.chunks_exact(frame_bytes) {
            let mut px = Vec::with_capacity(per_frame);
            for pair in chunk.chunks_exact(2) {
                px.push(u16::from_le_bytes([pair[0], pair[1]]));
            }
            frames.push(px);
        }
    }
    Ok(frames)
}

fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    use std::path::Path;
    let target = Path::new(path);
    let file_name = target
        .file_name()
        .ok_or_else(|| format!("invalid output path {path}"))?;
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let pid = std::process::id();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut tmp = None;
    for attempt in 0..16u32 {
        let cand = parent.join(format!(
            ".{}.tmp.{pid}.{stamp}.{attempt}",
            file_name.to_string_lossy()
        ));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&cand)
        {
            Ok(f) => {
                tmp = Some((cand, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("failed to write {path}: {e}")),
        }
    }
    let (tmp_path, mut file) =
        tmp.ok_or_else(|| format!("failed to allocate temp file for {path}"))?;
    if let Err(e) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed to write {path}: {e}"));
    }
    drop(file);
    if let Err(e) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed to write {path}: {e}"));
    }
    Ok(())
}

fn write_raw_u16(path: &str, frames: &[Vec<u16>]) -> Result<(), String> {
    let total_bytes: usize = frames.iter().map(|f| f.len() * 2).sum();
    let mut buf = Vec::with_capacity(total_bytes);
    for frame in frames {
        for &px in frame {
            buf.extend_from_slice(&px.to_le_bytes());
        }
    }
    write_atomic(path, &buf)
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let parsed = parse_pack_args(args)?;
    if parsed.positionals.len() < 2 {
        return Err("pack requires at least one <in.raw> and <out.sdp>".into());
    }
    let out_path = parsed.positionals.last().unwrap();
    let in_paths = &parsed.positionals[..parsed.positionals.len() - 1];
    let per_frame = (parsed.spec.width as usize) * (parsed.spec.height as usize);
    let frames = load_raw_u16_frames(in_paths, per_frame)?;
    let refs: Vec<&[u16]> = frames.iter().map(|f| f.as_slice()).collect();
    let sdp = encode_sequence(&parsed.spec, &refs, &parsed.opts).map_err(|e| e.to_string())?;
    let raw_bytes = frames.len() * per_frame * 2;
    write_atomic(out_path, &sdp)?;
    let ratio = raw_bytes as f64 / sdp.len() as f64;
    println!(
        "packed {} frames ({}x{}) {} -> {} bytes ({:.2}x)",
        frames.len(),
        parsed.spec.width,
        parsed.spec.height,
        raw_bytes,
        sdp.len(),
        ratio
    );
    Ok(())
}

fn cmd_unpack(args: &[String]) -> Result<(), String> {
    let mut frame_idx: Option<u32> = None;
    let mut pos = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--frame" {
            i += 1;
            let val = args
                .get(i)
                .ok_or_else(|| "missing value for --frame".to_string())?;
            frame_idx = Some(val.parse().map_err(|_| "invalid --frame".to_string())?);
        } else if args[i].starts_with('-') {
            return Err(format!("unknown option '{}'", args[i]));
        } else {
            pos.push(args[i].clone());
        }
        i += 1;
    }
    if pos.len() != 2 {
        return Err("unpack requires <in.sdp> <out.raw>".into());
    }
    let sdp = fs::read(&pos[0]).map_err(|e| format!("failed to read {}: {e}", pos[0]))?;
    if let Some(idx) = frame_idx {
        let f = decode_frame(&sdp, idx).map_err(|e| e.to_string())?;
        write_raw_u16(&pos[1], &[f.pixels])?;
        println!(
            "unpacked frame {idx} ({}x{}) -> {}",
            f.spec.width, f.spec.height, pos[1]
        );
    } else {
        let frames = decode_all(&sdp).map_err(|e| e.to_string())?;
        let w = frames[0].spec.width;
        let h = frames[0].spec.height;
        let count = frames.len();
        let bufs: Vec<Vec<u16>> = frames.into_iter().map(|f| f.pixels).collect();
        write_raw_u16(&pos[1], &bufs)?;
        println!("unpacked {count} frames ({w}x{h}) -> {}", pos[1]);
    }
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    if args.len() != 1 {
        return Err("info requires <in.sdp>".into());
    }
    let data = fs::read(&args[0]).map_err(|e| format!("failed to read {}: {e}", args[0]))?;
    if data.starts_with(b"ALRI") {
        let hdr = read_alri_header(&data).map_err(|e| e.to_string())?;
        let sdp = extract_sdp1_slice(&data).map_err(|e| e.to_string())?;
        println!("path {}", args[0]);
        println!("bytes {}", data.len());
        println!("magic ALRI");
        println!("version {}", hdr.version);
        println!("flags 0x{:02x}", hdr.flags);
        println!("beams {}", hdr.beam_count);
        println!("azimuth_cols {}", hdr.azimuth_cols);
        println!("frame_count {}", hdr.frame_count);
        println!("sdp1_bytes {}", sdp.len());
        println!("sdp1_offset {}", hdr.sdp1_offset);
        println!("extra_crc32 0x{:08x}", hdr.extra_crc32);
        println!("header_crc32 0x{:08x}", hdr.header_crc32);
        return Ok(());
    }
    let sdp = data;
    let (hdr, entries) = read_frame_index(&sdp).map_err(|e| e.to_string())?;
    let raw_bytes = (hdr.width as u64) * (hdr.height as u64) * (hdr.frame_count as u64) * 2;
    let ratio = raw_bytes as f64 / sdp.len() as f64;
    let payload_start = HEADER_LEN + entries.len() * FRAME_INDEX_ENTRY_LEN;

    println!("path {}", args[0]);
    println!("bytes {}", sdp.len());
    println!("raw_u16_bytes {raw_bytes}");
    println!("ratio {ratio:.3}x");
    println!("magic {}", String::from_utf8_lossy(MAGIC));
    println!("version {}", hdr.version);
    println!("channel_kind {}", hdr.channel_kind.as_str());
    println!("predictor {}", hdr.predictor.as_str());
    println!("entropy_backend {}", hdr.entropy_backend.as_str());
    println!("dimensions {}x{}", hdr.width, hdr.height);
    println!("frame_count {}", hdr.frame_count);
    println!("quant_step {}", hdr.quant_step);
    println!("zero_value {}", hdr.zero_value);
    println!(
        "unit_scale {}/{} + {}",
        hdr.unit_scale_num, hdr.unit_scale_den, hdr.unit_offset
    );
    println!("total_payload {}", hdr.total_payload);
    println!("header_crc32 0x{:08x}", hdr.header_crc32);

    let show = entries.len().min(8);
    for (idx, e) in entries.iter().take(show).enumerate() {
        let off = payload_start + e.frame_offset as usize;
        let flags = sdp[off];
        let valid = u32::from_le_bytes(sdp[off + 1..off + 5].try_into().unwrap());
        let kind = if (flags & FLAG_IS_P_FRAME) != 0 {
            "P"
        } else {
            "I"
        };
        let pred = if (flags & FLAG_USES_MED_2D) != 0 {
            "MED_2D"
        } else {
            "HORIZ"
        };
        let back = if (flags & FLAG_USES_RECOIL_RANS) != 0 {
            "RANS"
        } else {
            "PFOR"
        };
        let mask = if (flags & FLAG_ALL_VALID) != 0 {
            "ALL_VALID"
        } else {
            "MASKED"
        };
        println!(
            "frame[{idx}] type={kind} pred={pred} backend={back} mask={mask} valid={valid} bytes={}",
            e.frame_len
        );
    }
    if entries.len() > show {
        println!("... ({} more frames)", entries.len() - show);
    }
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    if args.len() == 1 && !args[0].starts_with('-') {
        let data = fs::read(&args[0]).map_err(|e| format!("failed to read {}: {e}", args[0]))?;
        if data.starts_with(b"ALRI") {
            let hdr = read_alri_header(&data).map_err(|e| e.to_string())?;
            let sdp = extract_sdp1_slice(&data).map_err(|e| e.to_string())?;
            let _ = decode_all(sdp).map_err(|e| e.to_string())?;
            let pts = decode_alri_frame(&data, hdr.frame_count - 1).map_err(|e| e.to_string())?;
            println!(
                "verify PASS: {} (ALRI v{}, {} frames, {}x{}, last_frame_pts={})",
                args[0],
                hdr.version,
                hdr.frame_count,
                hdr.azimuth_cols,
                hdr.beam_count,
                pts.len()
            );
            return Ok(());
        }
        let sdp = data;
        let frames = decode_all(&sdp).map_err(|e| e.to_string())?;
        // Also spot-check random access on the final frame.
        let last = decode_frame(&sdp, (frames.len() - 1) as u32).map_err(|e| e.to_string())?;
        if last.pixels != frames.last().unwrap().pixels {
            return Err("random-access decode mismatch on final frame".into());
        }
        println!(
            "verify PASS: {} ({} frames, {}x{}, quant_step={})",
            args[0],
            frames.len(),
            frames[0].spec.width,
            frames[0].spec.height,
            frames[0].quant_step
        );
        return Ok(());
    }

    let parsed = parse_pack_args(args)?;
    if parsed.positionals.is_empty() {
        return Err("verify requires <in.sdp> or --width W --height H <in.raw>...".into());
    }
    let per_frame = (parsed.spec.width as usize) * (parsed.spec.height as usize);
    let frames = load_raw_u16_frames(&parsed.positionals, per_frame)?;
    let refs: Vec<&[u16]> = frames.iter().map(|f| f.as_slice()).collect();
    let sdp = encode_sequence(&parsed.spec, &refs, &parsed.opts).map_err(|e| e.to_string())?;
    let decoded = decode_all(&sdp).map_err(|e| e.to_string())?;

    let max_allowed = (parsed.opts.quant_step / 2) as i32;
    let mut worst_err = 0i32;
    for (t, (orig, dec)) in frames.iter().zip(decoded.iter()).enumerate() {
        for (i, (&v, &vh)) in orig.iter().zip(dec.pixels.iter()).enumerate() {
            if v == parsed.spec.zero_value {
                if vh != parsed.spec.zero_value {
                    return Err(format!(
                        "frame {t} pixel {i}: zero_value {} changed to {vh}",
                        parsed.spec.zero_value
                    ));
                }
            } else {
                let err = (v as i32 - vh as i32).abs();
                if err > worst_err {
                    worst_err = err;
                }
                if err > max_allowed {
                    return Err(format!(
                        "frame {t} pixel {i}: error {err} > max {max_allowed} (orig={v}, dec={vh})"
                    ));
                }
            }
        }
    }

    let raw_bytes = frames.len() * per_frame * 2;
    println!(
        "verify PASS: {} frames ({}x{}), {} -> {} bytes ({:.2}x), max_err={} (limit={})",
        frames.len(),
        parsed.spec.width,
        parsed.spec.height,
        raw_bytes,
        sdp.len(),
        raw_bytes as f64 / sdp.len() as f64,
        worst_err,
        max_allowed
    );
    Ok(())
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 32) as u32
}

/// Synthetic 640x480 16-bit RGB-D depth frame with ~25% sky/occlusion zeros,
/// smooth surfaces, foreground object occlusions, and realistic millimetre noise.
fn gen_rgbd_depth_640x480() -> (DepthSpec, Vec<u16>) {
    let w = 640u32;
    let h = 480u32;
    let mut px = vec![0u16; (w * h) as usize];
    let mut seed = 0xD3B7_0640u64;

    for r in 0..h {
        let rf = r as f64;
        for c in 0..w {
            let cf = c as f64;
            // Top sky region + occlusion shadow holes (~25% zeros total)
            let sky_line = 95.0 + 18.0 * (cf / 55.0).sin() + 10.0 * (cf / 23.0).cos();
            if rf < sky_line {
                continue;
            }
            // Shadow strip to the right of foreground pillars
            let in_pillar1 = (140..200).contains(&c) && (130..430).contains(&r);
            let in_shadow1 = (200..216).contains(&c) && (135..425).contains(&r);
            let in_pillar2 = (410..475).contains(&c) && (160..440).contains(&r);
            let in_shadow2 = (475..490).contains(&c) && (165..435).contains(&r);
            let in_box = (270..360).contains(&c) && (290..410).contains(&r);
            if in_shadow1 || in_shadow2 {
                continue;
            }
            // Sparse invalid stereo dropouts (~2%)
            #[allow(clippy::manual_is_multiple_of)]
            if lcg(&mut seed) % 50 == 0 {
                continue;
            }

            let base_mm: i32 = if in_pillar1 {
                let dx = cf - 170.0;
                1800 + (dx * dx * 0.18) as i32
            } else if in_pillar2 {
                let dx = cf - 442.0;
                2350 + (dx * dx * 0.14) as i32
            } else if in_box {
                1450 + ((c - 270) as i32) * 2
            } else if r >= 320 {
                // Sloped ground plane receding into distance
                let dy = (h - r) as f64;
                (1600.0 + dy * 28.0 + 0.4 * (cf - 320.0)) as i32
            } else {
                // Background wall with gentle curvature
                (6200.0 + 220.0 * (cf / 110.0).cos() + (320.0 - rf) * 6.0) as i32
            };

            let noise = ((lcg(&mut seed) % 3) as i32) - 1;
            px[(r * w + c) as usize] = (base_mm + noise).clamp(1, 65535) as u16;
        }
    }

    (DepthSpec::new(w, h), px)
}

/// Synthetic 320x256 16-bit radiometric thermal frame (0.01 K units around 295 K).
fn gen_thermal_320x256() -> (DepthSpec, Vec<u16>) {
    let w = 320u32;
    let h = 256u32;
    let mut px = vec![0u16; (w * h) as usize];
    let mut seed = 0x74E2_0320u64;

    for r in 0..h {
        let rf = r as f64;
        for c in 0..w {
            let cf = c as f64;
            let bg = 29450.0 + 180.0 * (cf / 60.0).sin() + 140.0 * (rf / 50.0).cos();
            let dx1 = cf - 110.0;
            let dy1 = rf - 125.0;
            let warm1 = 420.0 * (-((dx1 * dx1 + dy1 * dy1) / 1400.0)).exp();
            let dx2 = cf - 225.0;
            let dy2 = rf - 150.0;
            let cool2 = -280.0 * (-((dx2 * dx2 + dy2 * dy2) / 900.0)).exp();
            let noise = ((lcg(&mut seed) % 3) as i32) - 1;
            let val = (bg + warm1 + cool2) as i32 + noise;
            px[(r * w + c) as usize] = val.clamp(1, 65535) as u16;
        }
    }

    let spec = DepthSpec {
        width: w,
        height: h,
        channel_kind: ChannelKind::ThermalMk,
        zero_value: 0,
        unit_scale_num: 1,
        unit_scale_den: 100,
        unit_offset: 0,
    };
    (spec, px)
}

/// Synthetic 30-frame 128x1024 16-bit spinning LiDAR range sequence (20% sky zeros,
/// smooth azimuth continuity, gradual platform motion, +/- 1-2 mm noise).
fn gen_lidar_sequence_30x128x1024() -> (DepthSpec, Vec<Vec<u16>>) {
    let w = 1024u32;
    let h = 128u32;
    let frame_count = 30usize;
    let mut frames = Vec::with_capacity(frame_count);
    let mut seed = 0x11DA_2128u64;

    // Precompute azimuth wall profile
    let mut wall_profile = vec![0i32; w as usize];
    for (c, slot) in wall_profile.iter_mut().enumerate() {
        let az = (c as f64) * std::f64::consts::TAU / (w as f64);
        let d = 14000.0 + 3500.0 * (2.0 * az).cos() + 1200.0 * (5.0 * az).sin();
        *slot = d as i32;
    }

    for t in 0..frame_count {
        let mut px = vec![0u16; (w * h) as usize];
        let shift = (t as i32) * 3; // subtle forward motion
        for r in 0..h {
            // Top 26 elevation rings (~20%) point at sky -> invalid returns
            if r < 26 {
                continue;
            }
            let row_off = (r * w) as usize;
            let is_ground = r >= 78;
            let ground_base = if is_ground {
                2200 + ((127 - r) as i32) * 210
            } else {
                0
            };

            for c in 0..w {
                // Vertical structure pole moving slowly across azimuth
                let pole_center = (320 + t * 2) as u32;
                let base = if (pole_center..pole_center + 14).contains(&c) && (34..110).contains(&r)
                {
                    3800 - shift
                } else if is_ground {
                    ground_base + ((c as i32 & 1023) / 64) - shift
                } else {
                    wall_profile[c as usize] + ((r as i32 - 50) * 18) - shift
                };
                let noise = ((lcg(&mut seed) % 3) as i32) - 1;
                px[row_off + c as usize] = (base + noise).clamp(1, 65535) as u16;
            }
        }
        frames.push(px);
    }

    let spec = DepthSpec {
        width: w,
        height: h,
        channel_kind: ChannelKind::LidarRangeMm,
        zero_value: 0,
        unit_scale_num: 1,
        unit_scale_den: 1000,
        unit_offset: 0,
    };
    (spec, frames)
}

fn raw_u16_to_le_bytes(pixels: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 2);
    for &p in pixels {
        out.extend_from_slice(&p.to_le_bytes());
    }
    out
}

fn measure_zstd19_bytes(raw: &[u8]) -> Option<usize> {
    let mut child = Command::new("zstd")
        .args(["-19", "-c", "--no-progress"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(raw).ok()?;
    }
    let output = child.wait_with_output().ok()?;
    if output.status.success() {
        Some(output.stdout.len())
    } else {
        None
    }
}

/// Measure 16-bit PNG (zlib level 9) size and C decode time via Pillow (libpng/C zlib)
/// when available, falling back to C `zlib.decompress` over PNG-Sub-filtered IDAT bytes.
/// Returns `(png_bytes, dec_ms, used_full_png_decoder)`.
fn measure_png16_python(w: u32, h: u32, raw_le: &[u8]) -> Option<(usize, f64, bool)> {
    let script = r#"
import io, sys, time, zlib
w, h = int(sys.argv[1]), int(sys.argv[2])
raw_le = sys.stdin.buffer.read()
try:
    from PIL import Image
    im = Image.frombytes("I;16", (w, h), raw_le)
    bio = io.BytesIO()
    im.save(bio, format="PNG", compress_level=9)
    png_bytes = bio.getvalue()
    for _ in range(3):
        Image.open(io.BytesIO(png_bytes)).load()
    times = []
    for _ in range(21):
        t0 = time.perf_counter()
        Image.open(io.BytesIO(png_bytes)).load()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    print(f"{len(png_bytes)} {times[len(times)//2]:.4f} 1")
except ImportError:
    be = bytearray(len(raw_le))
    be[0::2] = raw_le[1::2]
    be[1::2] = raw_le[0::2]
    stride = w * 2
    filtered = bytearray()
    for r in range(h):
        row = be[r*stride:(r+1)*stride]
        filtered.append(1)
        filtered.extend(row[:2])
        filtered.extend((row[i] - row[i-2]) & 0xFF for i in range(2, stride))
    idat = zlib.compress(bytes(filtered), 9)
    png_bytes = 57 + len(idat)
    for _ in range(3):
        zlib.decompress(idat)
    times = []
    for _ in range(21):
        t0 = time.perf_counter()
        zlib.decompress(idat)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    print(f"{png_bytes} {times[len(times)//2]:.4f} 0")
"#;
    let mut child = Command::new("python3")
        .args(["-c", script, &w.to_string(), &h.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(raw_le).ok()?;
    }
    let output = child.wait_with_output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let mut parts = text.split_whitespace();
    let bytes: usize = parts.next()?.parse().ok()?;
    let dec_ms: f64 = parts.next()?.parse().ok()?;
    let full: bool = parts.next()? == "1";
    Some((bytes, dec_ms, full))
}

fn median_ms<F: FnMut()>(rounds: usize, mut f: F) -> f64 {
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn cmd_measure(args: &[String]) -> Result<(), String> {
    let mut rounds = 15usize;
    let mut check_gates = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--rounds" => {
                i += 1;
                rounds = args
                    .get(i)
                    .ok_or("missing value for --rounds")?
                    .parse()
                    .map_err(|_| "invalid --rounds")?;
                if rounds == 0 {
                    rounds = 1;
                }
            }
            "--check-gates" => check_gates = true,
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let mut gate_failures: Vec<String> = Vec::new();

    // 1. 640x480 RGB-D depth frame (MED_2D + RECOIL_RANS & SIMD_PFOR)
    let (depth_spec, depth_px) = gen_rgbd_depth_640x480();
    let depth_raw_bytes = depth_px.len() * 2;
    let depth_rans_opts = EncodeOptions {
        predictor: Predictor::Med2D,
        backend: EntropyBackend::RecoilRans,
        quant_step: 1,
        keyframe_interval: 1,
    };
    let depth_sdp = encode_frame(&depth_spec, &depth_px, &depth_rans_opts).unwrap();
    let dec_check = decode_frame(&depth_sdp, 0).unwrap();
    assert_eq!(dec_check.pixels, depth_px);

    // Warmup + median timing for RECOIL_RANS encode/decode
    for _ in 0..3 {
        black_box(encode_frame(&depth_spec, &depth_px, &depth_rans_opts).unwrap());
        black_box(decode_frame(&depth_sdp, 0).unwrap());
    }
    let depth_enc_ms = median_ms(rounds, || {
        black_box(encode_frame(&depth_spec, &depth_px, &depth_rans_opts).unwrap());
    });
    let depth_dec_ms = median_ms(rounds, || {
        black_box(decode_frame(&depth_sdp, 0).unwrap());
    });

    let depth_ratio = depth_raw_bytes as f64 / depth_sdp.len() as f64;
    let depth_dec_msamp = (depth_px.len() as f64 / 1e6) / (depth_dec_ms / 1000.0);
    println!(
        "rgbd_640x480_med2d_rans: raw={} sdp={} ratio={:.2}x enc={:.2}ms dec={:.2}ms ({:.1} Msamp/s)",
        depth_raw_bytes,
        depth_sdp.len(),
        depth_ratio,
        depth_enc_ms,
        depth_dec_ms,
        depth_dec_msamp
    );

    let depth_raw_le = raw_u16_to_le_bytes(&depth_px);
    if let Some(zstd_bytes) = measure_zstd19_bytes(&depth_raw_le) {
        let advantage = zstd_bytes as f64 / depth_sdp.len() as f64;
        println!(
            "  vs zstd-19: zstd={} sdp={} ({:.2}x smaller than zstd-19)",
            zstd_bytes,
            depth_sdp.len(),
            advantage
        );
        if check_gates && advantage < 1.3 {
            gate_failures.push(format!(
                "640x480 depth vs zstd-19 ratio {:.2}x < 1.30x",
                advantage
            ));
        }
    }
    if let Some((png_bytes, png_dec_ms, full_png)) = measure_png16_python(640, 480, &depth_raw_le) {
        let speedup = png_dec_ms / depth_dec_ms;
        let label = if full_png {
            "png16(PIL/zlib-9)"
        } else {
            "png16(zlib-9 inflate only)"
        };
        println!(
            "  vs {label}: png={} sdp={} (sdp is {:.2}x smaller), dec_speedup={:.2}x (ref={:.2}ms)",
            png_bytes,
            depth_sdp.len(),
            png_bytes as f64 / depth_sdp.len() as f64,
            speedup,
            png_dec_ms
        );
        if check_gates && depth_sdp.len() >= png_bytes {
            gate_failures.push(format!(
                "640x480 depth sdp {} >= png16 {}",
                depth_sdp.len(),
                png_bytes
            ));
        }
    }

    // 2. 320x256 radiometric thermal frame (MED_2D + RECOIL_RANS)
    let (therm_spec, therm_px) = gen_thermal_320x256();
    let therm_raw_bytes = therm_px.len() * 2;
    let therm_sdp = encode_frame(&therm_spec, &therm_px, &depth_rans_opts).unwrap();
    assert_eq!(decode_frame(&therm_sdp, 0).unwrap().pixels, therm_px);
    let therm_dec_ms = median_ms(rounds, || {
        black_box(decode_frame(&therm_sdp, 0).unwrap());
    });
    println!(
        "thermal_320x256_med2d_rans: raw={} sdp={} ratio={:.2}x dec={:.2}ms",
        therm_raw_bytes,
        therm_sdp.len(),
        therm_raw_bytes as f64 / therm_sdp.len() as f64,
        therm_dec_ms
    );

    // 3. 30-frame 128x1024 LiDAR sequence (HORIZ_DELTA + SIMD_PFOR I/P-scan)
    let (lidar_spec, lidar_frames) = gen_lidar_sequence_30x128x1024();
    let lidar_refs: Vec<&[u16]> = lidar_frames.iter().map(|f| f.as_slice()).collect();
    let lidar_raw_bytes = lidar_frames.len() * lidar_frames[0].len() * 2;
    let lidar_opts = EncodeOptions {
        predictor: Predictor::HorizDelta,
        backend: EntropyBackend::SimdPfor,
        quant_step: 1,
        keyframe_interval: 30,
    };
    let lidar_sdp = encode_sequence(&lidar_spec, &lidar_refs, &lidar_opts).unwrap();
    let lidar_dec = decode_all(&lidar_sdp).unwrap();
    for (a, b) in lidar_frames.iter().zip(lidar_dec.iter()) {
        assert_eq!(*a, b.pixels);
    }

    // Warmup + median timing for LiDAR sequence throughput
    for _ in 0..2 {
        black_box(encode_sequence(&lidar_spec, &lidar_refs, &lidar_opts).unwrap());
        black_box(decode_all(&lidar_sdp).unwrap());
    }
    let seq_rounds = (rounds / 3).max(5);
    let lidar_enc_sec = median_ms(seq_rounds, || {
        black_box(encode_sequence(&lidar_spec, &lidar_refs, &lidar_opts).unwrap());
    }) / 1000.0;
    let lidar_dec_sec = median_ms(seq_rounds, || {
        black_box(decode_all(&lidar_sdp).unwrap());
    }) / 1000.0;

    let lidar_ratio = lidar_raw_bytes as f64 / lidar_sdp.len() as f64;
    let enc_scans_s = lidar_frames.len() as f64 / lidar_enc_sec;
    let dec_scans_s = lidar_frames.len() as f64 / lidar_dec_sec;
    let dec_msamp_s =
        (lidar_frames.len() as f64 * lidar_frames[0].len() as f64 / 1e6) / lidar_dec_sec;

    println!(
        "lidar_30x128x1024_horiz_pfor: raw={} sdp={} ratio={:.2}x enc={:.0} scans/s dec={:.0} scans/s ({:.1} Msamp/s)",
        lidar_raw_bytes,
        lidar_sdp.len(),
        lidar_ratio,
        enc_scans_s,
        dec_scans_s,
        dec_msamp_s
    );

    if check_gates {
        if lidar_ratio < 4.0 {
            gate_failures.push(format!("LiDAR lossless ratio {:.2}x < 4.00x", lidar_ratio));
        }
        if enc_scans_s < 400.0 {
            gate_failures.push(format!(
                "LiDAR encode {:.0} scans/s < 400 scans/s",
                enc_scans_s
            ));
        }
        if dec_scans_s < 600.0 {
            gate_failures.push(format!(
                "LiDAR decode {:.0} scans/s < 600 scans/s",
                dec_scans_s
            ));
        }
        if !gate_failures.is_empty() {
            return Err(format!(
                "benchmark gate failures: {}",
                gate_failures.join("; ")
            ));
        }
        println!("benchmark gates: PASS");
    }

    Ok(())
}

fn cmd_lidar_project(args: &[String]) -> Result<(), String> {
    let mut cfg = AliceLriConfig::default();
    let mut opts = EncodeOptions {
        predictor: Predictor::HorizDelta,
        backend: EntropyBackend::SimdPfor,
        quant_step: 1,
        keyframe_interval: 10,
    };
    let mut pos = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match a {
            "--quant-m" => {
                cfg.coord_quant_m = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --quant-m".to_string())?;
            }
            "--max-offset-m" => {
                cfg.max_offset_m = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --max-offset-m".to_string())?;
            }
            "--min-horiz" => {
                cfg.min_horiz_res = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --min-horiz".to_string())?;
            }
            "--max-horiz" => {
                cfg.max_horiz_res = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --max-horiz".to_string())?;
            }
            "--max-cols" => {
                cfg.max_azimuth_cols = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --max-cols".to_string())?;
            }
            "--range-scale-mm" => {
                cfg.range_scale_mm = next_val(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --range-scale-mm".to_string())?;
            }
            "--fidelity" => {
                cfg.fidelity = match next_val(&mut i, a)?.to_ascii_lowercase().as_str() {
                    "geometric" | "geo" | "0" => FidelityMode::Geometric,
                    "exact" | "bit-exact" | "bitexact" | "1" => FidelityMode::BitExactF32,
                    other => return Err(format!("unknown fidelity '{other}'")),
                };
            }
            "--predictor" => opts.predictor = parse_predictor(next_val(&mut i, a)?)?,
            "--backend" => opts.backend = parse_backend(next_val(&mut i, a)?)?,
            _ if a.starts_with('-') => return Err(format!("unknown option '{a}'")),
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }
    if pos.len() != 2 {
        return Err("lidar-project requires <in.xyz.f32> <out.alri>".into());
    }
    cfg.validate().map_err(|e| e.to_string())?;
    let raw = fs::read(&pos[0]).map_err(|e| format!("failed to read {}: {e}", pos[0]))?;
    #[allow(clippy::manual_is_multiple_of)]
    if raw.is_empty() || raw.len() % 12 != 0 {
        return Err(format!(
            "{}: byte size {} is not a positive multiple of 12 (f32[3])",
            pos[0],
            raw.len()
        ));
    }
    let mut pts = Vec::with_capacity(raw.len() / 12);
    for tri in raw.chunks_exact(12) {
        let x = f32::from_le_bytes(tri[0..4].try_into().unwrap());
        let y = f32::from_le_bytes(tri[4..8].try_into().unwrap());
        let z = f32::from_le_bytes(tri[8..12].try_into().unwrap());
        pts.push([x, y, z]);
    }
    let model = estimate_intrinsics(&pts, &cfg).map_err(|e| e.to_string())?;
    let alri = encode_alri(&model, &[pts.as_slice()], &cfg, &opts).map_err(|e| e.to_string())?;
    let sdp_len = extract_sdp1_slice(&alri).map_err(|e| e.to_string())?.len();
    write_atomic(&pos[1], &alri)?;
    println!(
        "projected {} pts -> {}x{} ALRI ({} -> {} bytes, sdp1={} bytes, {:.2}x)",
        pts.len(),
        model.beams.len(),
        model.azimuth_cols,
        raw.len(),
        alri.len(),
        sdp_len,
        raw.len() as f64 / alri.len() as f64
    );
    Ok(())
}

fn cmd_lidar_unproject(args: &[String]) -> Result<(), String> {
    let mut frame_idx = 0u32;
    let mut pos = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--frame" {
            i += 1;
            frame_idx = args
                .get(i)
                .ok_or_else(|| "missing value for --frame".to_string())?
                .parse()
                .map_err(|_| "invalid --frame".to_string())?;
        } else if args[i].starts_with('-') {
            return Err(format!("unknown option '{}'", args[i]));
        } else {
            pos.push(args[i].clone());
        }
        i += 1;
    }
    if pos.len() != 2 {
        return Err("lidar-unproject requires <in.alri> <out.xyz.f32>".into());
    }
    let alri = fs::read(&pos[0]).map_err(|e| format!("failed to read {}: {e}", pos[0]))?;
    let pts = decode_alri_frame(&alri, frame_idx).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(pts.len() * 12);
    for p in &pts {
        for c in p {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    write_atomic(&pos[1], &out)?;
    println!(
        "unprojected frame {frame_idx} ({} pts) -> {}",
        pts.len(),
        pos[1]
    );
    Ok(())
}
