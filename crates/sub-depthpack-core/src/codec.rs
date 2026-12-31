//! Top-level SDP1 container encoder and decoder.

use alloc::vec::Vec;

use crate::crc32c::crc32c;
use crate::mask::{compress_zero_mask, decompress_zero_mask_into, extract_zero_mask_into};
use crate::pfor::encode_pfor_residuals;
use crate::predict::{
    dequantize_frame_in_place, intra_sar, predict_intra_encode, predict_pframe_encode,
    quantize_frame, reconstruct_intra_stream_into, reconstruct_pframe_stream_into, ResidualCursor,
    STREAM_CHUNK,
};
use crate::rans::{encode_rans_residuals, RANS_LUT_LEN};
use crate::types::{
    ChannelKind, DecodedFrame, DepthError, DepthSpec, EncodeOptions, EntropyBackend,
    FrameIndexEntry, Predictor, SdpHeader, FLAG_ALL_VALID, FLAG_IS_P_FRAME, FLAG_USES_MED_2D,
    FLAG_USES_RECOIL_RANS, FRAME_FLAGS_MASK, FRAME_HEADER_LEN, FRAME_INDEX_ENTRY_LEN, HEADER_LEN,
    MAGIC, MAX_TOTAL_DECODE_PIXELS, VERSION,
};

/// Parse and validate the 48-byte `SDP1` header (including CRC32C and dimensions).
pub fn read_header(sdp: &[u8]) -> Result<SdpHeader, DepthError> {
    if sdp.len() < HEADER_LEN {
        return Err(DepthError::Truncated("SDP1 header"));
    }
    if &sdp[0..4] != MAGIC {
        return Err(DepthError::InvalidHeader("bad magic (expected SDP1)"));
    }
    let version = sdp[4];
    if version != VERSION {
        return Err(DepthError::InvalidHeader("unsupported SDP1 version"));
    }
    let channel_kind = ChannelKind::from_u8(sdp[5])?;
    let predictor = Predictor::from_u8(sdp[6])?;
    let entropy_backend = EntropyBackend::from_u8(sdp[7])?;
    let width = u32::from_le_bytes(sdp[8..12].try_into().unwrap());
    let height = u32::from_le_bytes(sdp[12..16].try_into().unwrap());
    let frame_count = u32::from_le_bytes(sdp[16..20].try_into().unwrap());
    let quant_step = u16::from_le_bytes(sdp[20..22].try_into().unwrap());
    let zero_value = u16::from_le_bytes(sdp[22..24].try_into().unwrap());
    let unit_scale_num = u32::from_le_bytes(sdp[24..28].try_into().unwrap());
    let unit_scale_den = u32::from_le_bytes(sdp[28..32].try_into().unwrap());
    let unit_offset = i32::from_le_bytes(sdp[32..36].try_into().unwrap());
    let total_payload = u64::from_le_bytes(sdp[36..44].try_into().unwrap());
    let header_crc32 = u32::from_le_bytes(sdp[44..48].try_into().unwrap());

    let computed_crc = crc32c(&sdp[0..44]);
    if header_crc32 != computed_crc {
        return Err(DepthError::InvalidHeader("header CRC32C mismatch"));
    }
    if frame_count == 0 {
        return Err(DepthError::InvalidHeader("frame_count must be >= 1"));
    }
    if quant_step == 0 {
        return Err(DepthError::InvalidHeader("quant_step must be >= 1"));
    }

    let hdr = SdpHeader {
        version,
        channel_kind,
        predictor,
        entropy_backend,
        width,
        height,
        frame_count,
        quant_step,
        zero_value,
        unit_scale_num,
        unit_scale_den,
        unit_offset,
        total_payload,
        header_crc32,
    };
    hdr.spec().validate()?;
    Ok(hdr)
}

fn validate_container_bounds(sdp: &[u8], hdr: &SdpHeader) -> Result<usize, DepthError> {
    let index_bytes = (hdr.frame_count as u64)
        .checked_mul(FRAME_INDEX_ENTRY_LEN as u64)
        .ok_or(DepthError::InvalidHeader("frame index size overflow"))?;
    let payload_start = (HEADER_LEN as u64)
        .checked_add(index_bytes)
        .ok_or(DepthError::InvalidHeader("payload start overflow"))?;
    let expected_total = payload_start
        .checked_add(hdr.total_payload)
        .ok_or(DepthError::InvalidHeader("total payload overflow"))?;
    if (sdp.len() as u64) < expected_total {
        return Err(DepthError::Truncated("SDP1 container payload"));
    }
    if (sdp.len() as u64) != expected_total {
        return Err(DepthError::CorruptStream(
            "SDP1 container length does not match header total_payload",
        ));
    }
    Ok(payload_start as usize)
}

#[inline(always)]
fn parse_index_entry(sdp: &[u8], idx: usize) -> FrameIndexEntry {
    let pos = HEADER_LEN + idx * FRAME_INDEX_ENTRY_LEN;
    let frame_offset = u64::from_le_bytes(sdp[pos..pos + 8].try_into().unwrap());
    let frame_len = u32::from_le_bytes(sdp[pos + 8..pos + 12].try_into().unwrap());
    FrameIndexEntry {
        frame_offset,
        frame_len,
    }
}

/// Validate header, container length, and every frame index entry directly on `sdp` without
/// allocating a `Vec<FrameIndexEntry>`. Rejects overlapping or non-monotonic frame ranges.
fn validate_container_and_index(sdp: &[u8]) -> Result<(SdpHeader, usize), DepthError> {
    let hdr = read_header(sdp)?;
    let payload_start = validate_container_bounds(sdp, &hdr)?;
    let mut prev_end = 0u64;
    for chunk in sdp[HEADER_LEN..payload_start].chunks_exact(FRAME_INDEX_ENTRY_LEN) {
        let frame_offset = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let frame_len = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
        if (frame_len as usize) < FRAME_HEADER_LEN {
            return Err(DepthError::CorruptStream(
                "frame_len smaller than frame header",
            ));
        }
        if frame_offset < prev_end {
            return Err(DepthError::CorruptStream(
                "overlapping or non-monotonic frame index entry",
            ));
        }
        let end = frame_offset
            .checked_add(frame_len as u64)
            .ok_or(DepthError::CorruptStream("frame offset overflow"))?;
        if end > hdr.total_payload {
            return Err(DepthError::CorruptStream("frame exceeds total_payload"));
        }
        prev_end = end;
    }
    Ok((hdr, payload_start))
}

/// Enforce the aggregate multi-frame pixel cap (`MAX_TOTAL_DECODE_PIXELS`) for `decode_all*`.
fn check_aggregate_decode_budget(hdr: &SdpHeader) -> Result<(), DepthError> {
    let per_frame = (hdr.width as u64) * (hdr.height as u64);
    let total = per_frame
        .checked_mul(hdr.frame_count as u64)
        .ok_or(DepthError::CorruptStream(
            "total decoded pixel count overflow",
        ))?;
    if total > MAX_TOTAL_DECODE_PIXELS {
        return Err(DepthError::CorruptStream(
            "sequence exceeds MAX_TOTAL_DECODE_PIXELS",
        ));
    }
    Ok(())
}

/// Parse the header and validate the complete frame index table and total container size.
pub fn read_frame_index(sdp: &[u8]) -> Result<(SdpHeader, Vec<FrameIndexEntry>), DepthError> {
    let hdr = read_header(sdp)?;
    let payload_start = validate_container_bounds(sdp, &hdr)?;

    let mut entries = Vec::new();
    entries
        .try_reserve_exact(hdr.frame_count as usize)
        .map_err(|_| DepthError::CorruptStream("frame index allocation failed"))?;
    let mut prev_end = 0u64;
    for chunk in sdp[HEADER_LEN..payload_start].chunks_exact(FRAME_INDEX_ENTRY_LEN) {
        let frame_offset = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let frame_len = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
        if (frame_len as usize) < FRAME_HEADER_LEN {
            return Err(DepthError::CorruptStream(
                "frame_len smaller than frame header",
            ));
        }
        if frame_offset < prev_end {
            return Err(DepthError::CorruptStream(
                "overlapping or non-monotonic frame index entry",
            ));
        }
        let end = frame_offset
            .checked_add(frame_len as u64)
            .ok_or(DepthError::CorruptStream("frame offset overflow"))?;
        if end > hdr.total_payload {
            return Err(DepthError::CorruptStream("frame exceeds total_payload"));
        }
        prev_end = end;
        entries.push(FrameIndexEntry {
            frame_offset,
            frame_len,
        });
    }

    Ok((hdr, entries))
}

fn validate_encode_options(opts: &EncodeOptions) -> Result<(), DepthError> {
    if opts.quant_step == 0 {
        return Err(DepthError::InvalidArgument("quant_step must be >= 1"));
    }
    Ok(())
}

/// Encode a single 16-bit frame into an `SDP1` container.
pub fn encode_frame(
    spec: &DepthSpec,
    pixels: &[u16],
    opts: &EncodeOptions,
) -> Result<Vec<u8>, DepthError> {
    encode_sequence(spec, &[pixels], opts)
}

/// Encode a sequence of 16-bit frames into an `SDP1` container with adaptive I/P-scan coding.
pub fn encode_sequence(
    spec: &DepthSpec,
    frames: &[&[u16]],
    opts: &EncodeOptions,
) -> Result<Vec<u8>, DepthError> {
    let pixel_count = spec.validate()?;
    validate_encode_options(opts)?;
    if frames.is_empty() {
        return Err(DepthError::InvalidArgument(
            "frames slice must not be empty",
        ));
    }
    let frame_count =
        u32::try_from(frames.len()).map_err(|_| DepthError::InvalidArgument("too many frames"))?;
    for frame in frames {
        if frame.len() != pixel_count {
            return Err(DepthError::InvalidArgument(
                "frame pixel slice length does not match width * height",
            ));
        }
    }

    let width = spec.width as usize;
    let height = spec.height as usize;
    let keyframe_interval = opts.keyframe_interval.max(1);

    let payload_start = HEADER_LEN + frames.len() * FRAME_INDEX_ENTRY_LEN;
    let est_payload = (frames.len().saturating_mul(pixel_count) / 2).min(4 * 1024 * 1024);
    let mut out = Vec::with_capacity(payload_start + est_payload);
    out.resize(payload_start, 0);

    let mut prev_quant: Vec<u16> = Vec::new();
    let mut cur_mask_buf: Vec<u8> = Vec::new();
    let mut prev_mask_buf: Vec<u8> = Vec::new();
    let mut prev_has_mask = false;
    let mut cur_quant: Vec<u16> = Vec::new();
    let mut mask_enc: Vec<u8> = Vec::new();
    let mut row_modes: Vec<u8> = Vec::new();
    let mut zz: Vec<u32> = Vec::with_capacity(pixel_count);
    let mut res_pfor: Vec<u8> = Vec::new();
    let mut res_rans: Vec<u8> = Vec::new();
    let mut active_med2d = matches!(opts.predictor, Predictor::Med2D);
    let lossless = opts.quant_step <= 1;

    for (f_idx, &raw_pixels) in frames.iter().enumerate() {
        #[allow(clippy::manual_is_multiple_of)]
        let is_p_frame = f_idx > 0 && (f_idx as u32) % keyframe_interval != 0;
        let valid_count = extract_zero_mask_into(raw_pixels, spec.zero_value, &mut cur_mask_buf);
        let all_valid = valid_count as usize == pixel_count;
        let cur_mask_opt = if all_valid {
            None
        } else {
            Some(cur_mask_buf.as_slice())
        };

        let cur_frame: &[u16] = if lossless {
            raw_pixels
        } else {
            quantize_frame(raw_pixels, spec.zero_value, opts.quant_step, &mut cur_quant);
            &cur_quant
        };

        // Select spatial predictor on keyframes when Auto is requested.
        if !is_p_frame {
            active_med2d = match opts.predictor {
                Predictor::HorizDelta => false,
                Predictor::Med2D => true,
                Predictor::Auto => {
                    let sar_h = intra_sar(cur_frame, cur_mask_opt, width, height, false);
                    let sar_m = intra_sar(cur_frame, cur_mask_opt, width, height, true);
                    sar_m < sar_h
                }
            };
        }

        row_modes.clear();
        if is_p_frame {
            let prev_frame: &[u16] = if lossless {
                frames[f_idx - 1]
            } else {
                &prev_quant
            };
            let prev_mask_opt = prev_has_mask.then_some(prev_mask_buf.as_slice());
            predict_pframe_encode(
                cur_frame,
                cur_mask_opt,
                prev_frame,
                prev_mask_opt,
                width,
                height,
                active_med2d,
                &mut row_modes,
                &mut zz,
            );
        } else {
            predict_intra_encode(
                cur_frame,
                cur_mask_opt,
                width,
                height,
                active_med2d,
                &mut zz,
            );
        }

        // A fixed backend can append straight to the container. Only
        // AutoSmallest needs both candidate payloads alive for comparison.
        let (uses_recoil, candidate): (bool, Option<&[u8]>) = match opts.backend {
            EntropyBackend::SimdPfor => (false, None),
            EntropyBackend::RecoilRans => (true, None),
            EntropyBackend::AutoSmallest => {
                res_pfor.clear();
                res_rans.clear();
                encode_pfor_residuals(&zz, &mut res_pfor);
                encode_rans_residuals(&zz, &mut res_rans);
                if res_rans.len() < res_pfor.len() {
                    (true, Some(&res_rans))
                } else {
                    (false, Some(&res_pfor))
                }
            }
        };

        mask_enc.clear();
        if !all_valid {
            compress_zero_mask(
                &cur_mask_buf,
                pixel_count,
                valid_count,
                uses_recoil,
                &mut mask_enc,
            );
        }

        let mut flags = 0u8;
        if is_p_frame {
            flags |= FLAG_IS_P_FRAME;
        }
        if all_valid {
            flags |= FLAG_ALL_VALID;
        }
        if active_med2d {
            flags |= FLAG_USES_MED_2D;
        }
        if uses_recoil {
            flags |= FLAG_USES_RECOIL_RANS;
        }

        let frame_offset = (out.len() - payload_start) as u64;
        let frame_start = out.len();
        out.reserve(
            FRAME_HEADER_LEN + mask_enc.len() + row_modes.len() + candidate.map_or(0, <[u8]>::len),
        );
        out.push(flags);
        out.extend_from_slice(&valid_count.to_le_bytes());
        out.extend_from_slice(&(mask_enc.len() as u32).to_le_bytes());
        out.extend_from_slice(&(row_modes.len() as u32).to_le_bytes());
        let length_offset = out.len();
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&mask_enc);
        out.extend_from_slice(&row_modes);
        let residual_start = out.len();
        if let Some(bytes) = candidate {
            out.extend_from_slice(bytes);
        } else if uses_recoil {
            encode_rans_residuals(&zz, &mut out);
        } else {
            encode_pfor_residuals(&zz, &mut out);
        }
        let frame_len = u32::try_from(out.len() - frame_start)
            .map_err(|_| DepthError::InvalidArgument("encoded frame exceeds u32 length"))?;
        let residual_len = (out.len() - residual_start) as u32;
        out[length_offset..length_offset + 4].copy_from_slice(&residual_len.to_le_bytes());

        let idx_off = HEADER_LEN + f_idx * FRAME_INDEX_ENTRY_LEN;
        out[idx_off..idx_off + 8].copy_from_slice(&frame_offset.to_le_bytes());
        out[idx_off + 8..idx_off + 12].copy_from_slice(&frame_len.to_le_bytes());

        // Keep quantized frame + mask as reference for the next P-frame.
        if f_idx + 1 < frames.len() {
            if !lossless {
                core::mem::swap(&mut prev_quant, &mut cur_quant);
            }
            if all_valid {
                prev_has_mask = false;
            } else {
                core::mem::swap(&mut prev_mask_buf, &mut cur_mask_buf);
                prev_has_mask = true;
            }
        }
    }

    let total_payload = (out.len() - payload_start) as u64;
    out[0..4].copy_from_slice(MAGIC);
    out[4] = VERSION;
    out[5] = spec.channel_kind as u8;
    out[6] = opts.predictor as u8;
    out[7] = opts.backend as u8;
    out[8..12].copy_from_slice(&spec.width.to_le_bytes());
    out[12..16].copy_from_slice(&spec.height.to_le_bytes());
    out[16..20].copy_from_slice(&frame_count.to_le_bytes());
    out[20..22].copy_from_slice(&opts.quant_step.to_le_bytes());
    out[22..24].copy_from_slice(&spec.zero_value.to_le_bytes());
    out[24..28].copy_from_slice(&spec.unit_scale_num.to_le_bytes());
    out[28..32].copy_from_slice(&spec.unit_scale_den.to_le_bytes());
    out[32..36].copy_from_slice(&spec.unit_offset.to_le_bytes());
    out[36..44].copy_from_slice(&total_payload.to_le_bytes());
    let crc = crc32c(&out[0..44]);
    out[44..48].copy_from_slice(&crc.to_le_bytes());

    Ok(out)
}

struct RawFrameMeta {
    is_p_frame: bool,
    uses_med_2d: bool,
    uses_recoil_rans: bool,
    valid_count: u32,
    has_mask: bool,
}

fn frame_slice(
    sdp: &[u8],
    payload_start: usize,
    entry: FrameIndexEntry,
) -> Result<&[u8], DepthError> {
    let start = payload_start
        .checked_add(entry.frame_offset as usize)
        .ok_or(DepthError::CorruptStream("frame slice start overflow"))?;
    let end = start
        .checked_add(entry.frame_len as usize)
        .ok_or(DepthError::CorruptStream("frame slice end overflow"))?;
    sdp.get(start..end)
        .ok_or(DepthError::Truncated("frame slice"))
}

fn decode_single_raw_into(
    hdr: &SdpHeader,
    frame_bytes: &[u8],
    prev: Option<(&[u16], Option<&[u8]>)>,
    mask_buf: &mut Vec<u8>,
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    chunk_storage: &mut [i32; STREAM_CHUNK],
    dst: &mut Vec<u16>,
) -> Result<RawFrameMeta, DepthError> {
    if frame_bytes.len() < FRAME_HEADER_LEN {
        return Err(DepthError::Truncated("per-frame header"));
    }
    let flags = frame_bytes[0];
    if (flags & !FRAME_FLAGS_MASK) != 0 {
        return Err(DepthError::CorruptStream("unknown frame flag bits"));
    }
    let is_p_frame = (flags & FLAG_IS_P_FRAME) != 0;
    let all_valid = (flags & FLAG_ALL_VALID) != 0;
    let uses_med_2d = (flags & FLAG_USES_MED_2D) != 0;
    let uses_recoil_rans = (flags & FLAG_USES_RECOIL_RANS) != 0;

    let valid_count = u32::from_le_bytes(frame_bytes[1..5].try_into().unwrap());
    let mask_len = u32::from_le_bytes(frame_bytes[5..9].try_into().unwrap()) as usize;
    let row_mode_len = u32::from_le_bytes(frame_bytes[9..13].try_into().unwrap()) as usize;
    let residual_len = u32::from_le_bytes(frame_bytes[13..17].try_into().unwrap()) as usize;

    let width = hdr.width as usize;
    let height = hdr.height as usize;
    let pixel_count = width * height;

    if valid_count as usize > pixel_count {
        return Err(DepthError::CorruptStream(
            "valid_count exceeds width * height",
        ));
    }
    if all_valid {
        if valid_count as usize != pixel_count || mask_len != 0 {
            return Err(DepthError::CorruptStream(
                "ALL_VALID flag inconsistent with valid_count or mask_len",
            ));
        }
    } else if mask_len == 0 {
        return Err(DepthError::CorruptStream("missing zero-bitmask payload"));
    }

    if is_p_frame {
        if prev.is_none() {
            return Err(DepthError::CorruptStream(
                "P-frame has no preceding reference frame",
            ));
        }
        if row_mode_len != height.div_ceil(8) {
            return Err(DepthError::CorruptStream(
                "P-frame row_mode_len does not match ceil(height / 8)",
            ));
        }
    } else if row_mode_len != 0 {
        return Err(DepthError::CorruptStream(
            "I-frame has nonzero row_mode_len",
        ));
    }

    let mask_end = FRAME_HEADER_LEN
        .checked_add(mask_len)
        .ok_or(DepthError::CorruptStream("mask_len overflow"))?;
    let row_end = mask_end
        .checked_add(row_mode_len)
        .ok_or(DepthError::CorruptStream("row_mode_len overflow"))?;
    let res_end = row_end
        .checked_add(residual_len)
        .ok_or(DepthError::CorruptStream("residual_len overflow"))?;
    if res_end != frame_bytes.len() {
        return Err(DepthError::CorruptStream(
            "frame section sizes do not sum to frame_len",
        ));
    }

    let mask_slice = &frame_bytes[FRAME_HEADER_LEN..mask_end];
    let row_mode_slice = &frame_bytes[mask_end..row_end];
    let residual_slice = &frame_bytes[row_end..res_end];

    let has_mask = !all_valid;
    let mask_opt = if has_mask {
        decompress_zero_mask_into(mask_slice, pixel_count, valid_count, mask_buf)?;
        Some(mask_buf.as_slice())
    } else {
        None
    };

    if uses_recoil_rans {
        decode_residuals_rans_into(
            hdr,
            is_p_frame,
            uses_med_2d,
            valid_count,
            mask_opt,
            row_mode_slice,
            residual_slice,
            prev,
            #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
            chunk_storage,
            dst,
        )?;
    } else {
        decode_residuals_pfor_into(
            hdr,
            is_p_frame,
            uses_med_2d,
            valid_count,
            mask_opt,
            row_mode_slice,
            residual_slice,
            prev,
            #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
            chunk_storage,
            dst,
        )?;
    }

    Ok(RawFrameMeta {
        is_p_frame,
        uses_med_2d,
        uses_recoil_rans,
        valid_count,
        has_mask,
    })
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_residuals_pfor_into(
    hdr: &SdpHeader,
    is_p_frame: bool,
    uses_med_2d: bool,
    valid_count: u32,
    mask: Option<&[u8]>,
    row_mode_slice: &[u8],
    residual_slice: &[u8],
    prev: Option<(&[u16], Option<&[u8]>)>,
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    chunk_storage: &mut [i32; STREAM_CHUNK],
    dst: &mut Vec<u16>,
) -> Result<(), DepthError> {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    let (mut i16_storage, mut i32_storage) = (
        [core::mem::MaybeUninit::<i16>::uninit(); STREAM_CHUNK],
        [core::mem::MaybeUninit::<i32>::uninit(); STREAM_CHUNK],
    );
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    let mut cursor = ResidualCursor::new_pfor_adaptive(
        residual_slice,
        valid_count as usize,
        &mut i16_storage,
        &mut i32_storage,
    )?;
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    let mut cursor = ResidualCursor::new_pfor(residual_slice, valid_count as usize, chunk_storage)?;

    reconstruct_from_cursor_into(
        hdr,
        &mut cursor,
        is_p_frame,
        uses_med_2d,
        mask,
        row_mode_slice,
        prev,
        dst,
    )?;
    cursor.finish()
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_residuals_rans_into(
    hdr: &SdpHeader,
    is_p_frame: bool,
    uses_med_2d: bool,
    valid_count: u32,
    mask: Option<&[u8]>,
    row_mode_slice: &[u8],
    residual_slice: &[u8],
    prev: Option<(&[u16], Option<&[u8]>)>,
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    chunk_storage: &mut [i32; STREAM_CHUNK],
    dst: &mut Vec<u16>,
) -> Result<(), DepthError> {
    let mut lut_storage = [0u32; RANS_LUT_LEN];
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    let mut chunk_storage_local = [0i32; STREAM_CHUNK];
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    let chunk_storage = &mut chunk_storage_local;

    let mut cursor = ResidualCursor::new_rans(
        residual_slice,
        valid_count as usize,
        &mut lut_storage,
        chunk_storage,
    )?;
    reconstruct_from_cursor_into(
        hdr,
        &mut cursor,
        is_p_frame,
        uses_med_2d,
        mask,
        row_mode_slice,
        prev,
        dst,
    )?;
    cursor.finish()
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn reconstruct_from_cursor_into(
    hdr: &SdpHeader,
    cursor: &mut ResidualCursor<'_>,
    is_p_frame: bool,
    uses_med_2d: bool,
    mask: Option<&[u8]>,
    row_mode_slice: &[u8],
    prev: Option<(&[u16], Option<&[u8]>)>,
    dst: &mut Vec<u16>,
) -> Result<(), DepthError> {
    let width = hdr.width as usize;
    let height = hdr.height as usize;
    if is_p_frame {
        let (prev_px, prev_m) = prev.unwrap();
        reconstruct_pframe_stream_into(
            cursor,
            mask,
            row_mode_slice,
            prev_px,
            prev_m,
            width,
            height,
            hdr.zero_value,
            uses_med_2d,
            dst,
        )
    } else {
        reconstruct_intra_stream_into(
            cursor,
            mask,
            width,
            height,
            hdr.zero_value,
            uses_med_2d,
            dst,
        )
    }
}

/// Metadata for a decoded 16-bit frame (returned alongside a caller-owned pixel buffer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedFrameMeta {
    pub spec: DepthSpec,
    pub frame_idx: u32,
    pub is_p_frame: bool,
    pub uses_med_2d: bool,
    pub uses_recoil_rans: bool,
    pub valid_count: u32,
    pub quant_step: u16,
}

fn decode_frame_parts(
    sdp: &[u8],
    frame_idx: u32,
    mut dst_opt: Option<&mut Vec<u16>>,
) -> Result<(DecodedFrameMeta, Vec<u16>), DepthError> {
    let (hdr, payload_start) = validate_container_and_index(sdp)?;
    if frame_idx >= hdr.frame_count {
        return Err(DepthError::FrameOutOfRange);
    }

    // Walk backwards from `frame_idx` directly over the index slice to locate the nearest I-frame.
    let mut start_idx = frame_idx as usize;
    loop {
        let entry = parse_index_entry(sdp, start_idx);
        let slice = frame_slice(sdp, payload_start, entry)?;
        let flags = slice[0];
        if (flags & FLAG_IS_P_FRAME) == 0 {
            break;
        }
        if start_idx == 0 {
            return Err(DepthError::CorruptStream(
                "frame 0 cannot be a P-frame (no preceding I-frame)",
            ));
        }
        start_idx -= 1;
    }

    let pixel_count = (hdr.width as usize) * (hdr.height as usize);
    // Only write directly into a caller-supplied buffer when it is already empty AND has enough
    // capacity for the decoded frame. That guarantees `FrameBuf` never reallocates `dst`, so on
    // any error `dst.clear()` restores both length (0) and capacity completely unchanged.
    // When `dst` is non-empty or undersized (including cold `Vec::new()`), decode into `cur_pixels`
    // and only update `dst` after all fallible decode steps succeed.
    let use_direct = dst_opt
        .as_ref()
        .is_some_and(|d| d.is_empty() && d.capacity() >= pixel_count);

    let mut cur_meta: Option<RawFrameMeta> = None;
    let mut prev_pixels: Vec<u16> = Vec::new();
    let mut cur_pixels: Vec<u16> = Vec::new();
    let mut cur_mask_buf: Vec<u8> = Vec::new();
    let mut prev_mask_buf: Vec<u8> = Vec::new();
    let mut prev_has_mask = false;
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    let mut chunk_storage = [0i32; STREAM_CHUNK];

    let target_idx = frame_idx as usize;
    for idx in start_idx..=target_idx {
        let entry = parse_index_entry(sdp, idx);
        let slice = frame_slice(sdp, payload_start, entry)?;
        let prev_ref = cur_meta.as_ref().map(|_| {
            let m = prev_has_mask.then_some(prev_mask_buf.as_slice());
            (prev_pixels.as_slice(), m)
        });
        let writing_direct = idx == target_idx && use_direct;
        let target_buf: &mut Vec<u16> = if writing_direct {
            dst_opt.as_mut().unwrap()
        } else {
            &mut cur_pixels
        };
        let decoded = match decode_single_raw_into(
            &hdr,
            slice,
            prev_ref,
            &mut cur_mask_buf,
            #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
            &mut chunk_storage,
            target_buf,
        ) {
            Ok(decoded) => decoded,
            Err(err) => {
                if writing_direct {
                    dst_opt.unwrap().clear();
                }
                return Err(err);
            }
        };
        if idx < target_idx {
            core::mem::swap(&mut prev_pixels, &mut cur_pixels);
            core::mem::swap(&mut prev_mask_buf, &mut cur_mask_buf);
            prev_has_mask = decoded.has_mask;
        }
        cur_meta = Some(decoded);
    }

    let final_meta = cur_meta.unwrap();
    let final_mask = final_meta.has_mask.then_some(cur_mask_buf.as_slice());
    let out_pixels = if use_direct {
        let d = dst_opt.unwrap();
        dequantize_frame_in_place(d, final_mask, hdr.zero_value, hdr.quant_step);
        Vec::new()
    } else {
        dequantize_frame_in_place(&mut cur_pixels, final_mask, hdr.zero_value, hdr.quant_step);
        if let Some(d) = dst_opt {
            if d.capacity() >= cur_pixels.len() {
                d.clear();
                d.extend_from_slice(&cur_pixels);
            } else {
                *d = cur_pixels;
            }
            Vec::new()
        } else {
            cur_pixels
        }
    };

    let meta = DecodedFrameMeta {
        spec: hdr.spec(),
        frame_idx,
        is_p_frame: final_meta.is_p_frame,
        uses_med_2d: final_meta.uses_med_2d,
        uses_recoil_rans: final_meta.uses_recoil_rans,
        valid_count: final_meta.valid_count,
        quant_step: hdr.quant_step,
    };
    Ok((meta, out_pixels))
}

/// Decode a single frame at `frame_idx` (walking back to the nearest keyframe if P-frame).
pub fn decode_frame(sdp: &[u8], frame_idx: u32) -> Result<DecodedFrame, DepthError> {
    let (meta, pixels) = decode_frame_parts(sdp, frame_idx, None)?;
    Ok(DecodedFrame {
        spec: meta.spec,
        frame_idx: meta.frame_idx,
        is_p_frame: meta.is_p_frame,
        uses_med_2d: meta.uses_med_2d,
        uses_recoil_rans: meta.uses_recoil_rans,
        valid_count: meta.valid_count,
        quant_step: meta.quant_step,
        pixels,
    })
}

/// Decode a single frame at `frame_idx` into a caller-supplied pixel buffer `dst`,
/// reusing its allocation when it already has sufficient capacity.
///
/// On error, `dst` is left unmodified.
pub fn decode_frame_into(
    sdp: &[u8],
    frame_idx: u32,
    dst: &mut Vec<u16>,
) -> Result<DecodedFrameMeta, DepthError> {
    let (meta, _) = decode_frame_parts(sdp, frame_idx, Some(dst))?;
    Ok(meta)
}

/// Decode all frames in an `SDP1` container sequentially into caller-owned pixel buffers
/// `dst_frames`, reusing existing `Vec<u16>` allocations across calls when their capacity
/// is sufficient.
///
/// On success, `dst_frames.len()` equals `hdr.frame_count` and the returned metadata vector
/// matches `dst_frames` 1:1.
///
/// Error guarantees:
/// - If container header, index, or aggregate pixel budget (`MAX_TOTAL_DECODE_PIXELS`)
///   validation fails, `dst_frames` is left completely unmodified.
/// - If a later frame fails mid-decode after prefix frames have been written in place, any
///   newly pushed slots are truncated back to the original length and all inner frame buffers
///   are cleared (preserving their capacities for subsequent calls while ensuring no partial
///   or mixed pixel data remains readable).
pub fn decode_all_into(
    sdp: &[u8],
    dst_frames: &mut Vec<Vec<u16>>,
) -> Result<Vec<DecodedFrameMeta>, DepthError> {
    let (hdr, payload_start) = validate_container_and_index(sdp)?;
    check_aggregate_decode_budget(&hdr)?;
    let frame_count = hdr.frame_count as usize;
    let lossless = hdr.quant_step <= 1;
    let spec = hdr.spec();

    let mut metas = Vec::new();
    metas
        .try_reserve_exact(frame_count)
        .map_err(|_| DepthError::CorruptStream("metadata allocation failed"))?;
    let orig_len = dst_frames.len();
    if frame_count > orig_len {
        dst_frames
            .try_reserve(frame_count - orig_len)
            .map_err(|_| DepthError::CorruptStream("frame buffer vector allocation failed"))?;
    }

    let mut prev_quant: Vec<u16> = Vec::new();
    let mut cur_quant: Vec<u16> = Vec::new();
    let mut cur_mask_buf: Vec<u8> = Vec::new();
    let mut prev_mask_buf: Vec<u8> = Vec::new();
    let mut prev_has_mask = false;
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    let mut chunk_storage = [0i32; STREAM_CHUNK];

    let decode_res: Result<(), DepthError> = (|| {
        for idx in 0..frame_count {
            let entry = parse_index_entry(sdp, idx);
            let slice = frame_slice(sdp, payload_start, entry)?;
            if idx == dst_frames.len() {
                dst_frames.push(Vec::new());
            }

            let raw = if lossless {
                let (prev_ref, target_slot) = if idx == 0 {
                    (None, &mut dst_frames[0])
                } else {
                    let prev_mask = prev_has_mask.then_some(prev_mask_buf.as_slice());
                    let (prev_part, cur_part) = dst_frames.split_at_mut(idx);
                    (
                        Some((prev_part[idx - 1].as_slice(), prev_mask)),
                        &mut cur_part[0],
                    )
                };
                let raw = decode_single_raw_into(
                    &hdr,
                    slice,
                    prev_ref,
                    &mut cur_mask_buf,
                    #[cfg(not(all(
                        feature = "simd",
                        target_arch = "x86_64",
                        target_feature = "sse2"
                    )))]
                    &mut chunk_storage,
                    target_slot,
                )?;
                if idx + 1 < frame_count {
                    core::mem::swap(&mut prev_mask_buf, &mut cur_mask_buf);
                    prev_has_mask = raw.has_mask;
                }
                raw
            } else {
                let prev_ref = if idx == 0 {
                    None
                } else {
                    let prev_mask = prev_has_mask.then_some(prev_mask_buf.as_slice());
                    Some((prev_quant.as_slice(), prev_mask))
                };
                let next_is_p_frame = idx + 1 < frame_count
                    && frame_slice(sdp, payload_start, parse_index_entry(sdp, idx + 1))
                        .is_ok_and(|s| !s.is_empty() && (s[0] & FLAG_IS_P_FRAME) != 0);
                if !next_is_p_frame {
                    let raw = decode_single_raw_into(
                        &hdr,
                        slice,
                        prev_ref,
                        &mut cur_mask_buf,
                        #[cfg(not(all(
                            feature = "simd",
                            target_arch = "x86_64",
                            target_feature = "sse2"
                        )))]
                        &mut chunk_storage,
                        &mut dst_frames[idx],
                    )?;
                    let cur_mask_opt = raw.has_mask.then_some(cur_mask_buf.as_slice());
                    dequantize_frame_in_place(
                        &mut dst_frames[idx],
                        cur_mask_opt,
                        hdr.zero_value,
                        hdr.quant_step,
                    );
                    prev_has_mask = false;
                    raw
                } else {
                    let raw = decode_single_raw_into(
                        &hdr,
                        slice,
                        prev_ref,
                        &mut cur_mask_buf,
                        #[cfg(not(all(
                            feature = "simd",
                            target_arch = "x86_64",
                            target_feature = "sse2"
                        )))]
                        &mut chunk_storage,
                        &mut cur_quant,
                    )?;
                    let cur_mask_opt = raw.has_mask.then_some(cur_mask_buf.as_slice());
                    let slot = &mut dst_frames[idx];
                    if slot.capacity() >= cur_quant.len() {
                        slot.clear();
                        slot.extend_from_slice(&cur_quant);
                    } else {
                        *slot = cur_quant.clone();
                    }
                    dequantize_frame_in_place(slot, cur_mask_opt, hdr.zero_value, hdr.quant_step);
                    core::mem::swap(&mut prev_quant, &mut cur_quant);
                    core::mem::swap(&mut prev_mask_buf, &mut cur_mask_buf);
                    prev_has_mask = raw.has_mask;
                    raw
                }
            };

            metas.push(DecodedFrameMeta {
                spec,
                frame_idx: idx as u32,
                is_p_frame: raw.is_p_frame,
                uses_med_2d: raw.uses_med_2d,
                uses_recoil_rans: raw.uses_recoil_rans,
                valid_count: raw.valid_count,
                quant_step: hdr.quant_step,
            });
        }
        Ok(())
    })();

    if let Err(err) = decode_res {
        dst_frames.truncate(orig_len);
        for slot in dst_frames.iter_mut() {
            slot.clear();
        }
        return Err(err);
    }

    dst_frames.truncate(frame_count);
    Ok(metas)
}

/// Decode all frames in an `SDP1` container sequentially.
pub fn decode_all(sdp: &[u8]) -> Result<Vec<DecodedFrame>, DepthError> {
    let (hdr, payload_start) = validate_container_and_index(sdp)?;
    check_aggregate_decode_budget(&hdr)?;
    let frame_count = hdr.frame_count as usize;
    let lossless = hdr.quant_step <= 1;
    let spec = hdr.spec();

    let mut out: Vec<DecodedFrame> = Vec::new();
    out.try_reserve_exact(frame_count)
        .map_err(|_| DepthError::CorruptStream("decode_all frame list allocation failed"))?;
    let mut prev_quant: Vec<u16> = Vec::new();
    let mut cur_mask_buf: Vec<u8> = Vec::new();
    let mut prev_mask_buf: Vec<u8> = Vec::new();
    let mut prev_has_mask = false;
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    let mut chunk_storage = [0i32; STREAM_CHUNK];

    for idx in 0..frame_count {
        let entry = parse_index_entry(sdp, idx);
        let slice = frame_slice(sdp, payload_start, entry)?;
        let prev_ref = if idx == 0 {
            None
        } else {
            let prev_mask = prev_has_mask.then_some(prev_mask_buf.as_slice());
            if lossless {
                Some((out[idx - 1].pixels.as_slice(), prev_mask))
            } else {
                Some((prev_quant.as_slice(), prev_mask))
            }
        };
        let mut quant_pixels = Vec::new();
        let raw = decode_single_raw_into(
            &hdr,
            slice,
            prev_ref,
            &mut cur_mask_buf,
            #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
            &mut chunk_storage,
            &mut quant_pixels,
        )?;

        let output_pixels = if lossless {
            if idx + 1 < frame_count {
                core::mem::swap(&mut prev_mask_buf, &mut cur_mask_buf);
                prev_has_mask = raw.has_mask;
            }
            quant_pixels
        } else {
            let cur_mask_opt = raw.has_mask.then_some(cur_mask_buf.as_slice());
            let next_is_p_frame = idx + 1 < frame_count
                && frame_slice(sdp, payload_start, parse_index_entry(sdp, idx + 1))
                    .is_ok_and(|s| !s.is_empty() && (s[0] & FLAG_IS_P_FRAME) != 0);
            if !next_is_p_frame {
                dequantize_frame_in_place(
                    &mut quant_pixels,
                    cur_mask_opt,
                    hdr.zero_value,
                    hdr.quant_step,
                );
                prev_has_mask = false;
                quant_pixels
            } else {
                let mut frame_pixels = quant_pixels.clone();
                dequantize_frame_in_place(
                    &mut frame_pixels,
                    cur_mask_opt,
                    hdr.zero_value,
                    hdr.quant_step,
                );
                prev_quant = quant_pixels;
                core::mem::swap(&mut prev_mask_buf, &mut cur_mask_buf);
                prev_has_mask = raw.has_mask;
                frame_pixels
            }
        };

        out.push(DecodedFrame {
            spec,
            frame_idx: idx as u32,
            is_p_frame: raw.is_p_frame,
            uses_med_2d: raw.uses_med_2d,
            uses_recoil_rans: raw.uses_recoil_rans,
            valid_count: raw.valid_count,
            quant_step: hdr.quant_step,
            pixels: output_pixels,
        });
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    fn patch_header_crc(sdp: &mut [u8]) {
        let crc = crc32c(&sdp[0..44]);
        sdp[44..48].copy_from_slice(&crc.to_le_bytes());
    }

    #[test]
    fn rejects_overlapping_and_non_monotonic_frame_index() {
        let spec = DepthSpec::new(16, 8);
        let f0 = vec![1000u16; 128];
        let f1 = vec![1005u16; 128];
        let opts = EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 1,
        };
        let valid = encode_sequence(&spec, &[&f0, &f1], &opts).unwrap();

        // 1. Overlapping index: point frame 1 at frame 0's exact offset (0).
        let mut overlap = valid.clone();
        let entry1 = HEADER_LEN + FRAME_INDEX_ENTRY_LEN;
        let f0_len =
            u32::from_le_bytes(overlap[HEADER_LEN + 8..HEADER_LEN + 12].try_into().unwrap());
        overlap[entry1..entry1 + 8].copy_from_slice(&0u64.to_le_bytes());
        overlap[entry1 + 8..entry1 + 12].copy_from_slice(&f0_len.to_le_bytes());
        assert!(matches!(
            read_frame_index(&overlap),
            Err(DepthError::CorruptStream(_))
        ));
        assert!(matches!(
            decode_all(&overlap),
            Err(DepthError::CorruptStream(_))
        ));
        let mut dst = Vec::new();
        assert!(matches!(
            decode_all_into(&overlap, &mut dst),
            Err(DepthError::CorruptStream(_))
        ));
        assert!(matches!(
            decode_frame(&overlap, 0),
            Err(DepthError::CorruptStream(_))
        ));

        // 2. Non-monotonic index: swap frame 0 and frame 1 entries.
        let mut swapped = valid.clone();
        let e0 = swapped[HEADER_LEN..HEADER_LEN + FRAME_INDEX_ENTRY_LEN].to_vec();
        let e1 = swapped[entry1..entry1 + FRAME_INDEX_ENTRY_LEN].to_vec();
        swapped[HEADER_LEN..HEADER_LEN + FRAME_INDEX_ENTRY_LEN].copy_from_slice(&e1);
        swapped[entry1..entry1 + FRAME_INDEX_ENTRY_LEN].copy_from_slice(&e0);
        assert!(matches!(
            read_frame_index(&swapped),
            Err(DepthError::CorruptStream(_))
        ));
        assert!(matches!(
            decode_all(&swapped),
            Err(DepthError::CorruptStream(_))
        ));
    }

    #[test]
    fn rejects_aggregate_decode_budget_overflow() {
        // Craft a tiny 5-frame 8192x8192 container header + minimal valid-looking index entries
        // (5 * 67,108,864 = 335,544,320 > MAX_TOTAL_DECODE_PIXELS = 268,435,456).
        let frame_count = 5u32;
        let payload_len = (frame_count as usize) * FRAME_HEADER_LEN;
        let mut sdp =
            vec![0u8; HEADER_LEN + (frame_count as usize) * FRAME_INDEX_ENTRY_LEN + payload_len];
        sdp[0..4].copy_from_slice(MAGIC);
        sdp[4] = VERSION;
        sdp[5] = ChannelKind::DepthMm as u8;
        sdp[6] = Predictor::HorizDelta as u8;
        sdp[7] = EntropyBackend::RecoilRans as u8;
        sdp[8..12].copy_from_slice(&8192u32.to_le_bytes());
        sdp[12..16].copy_from_slice(&8192u32.to_le_bytes());
        sdp[16..20].copy_from_slice(&frame_count.to_le_bytes());
        sdp[20..22].copy_from_slice(&1u16.to_le_bytes());
        sdp[22..24].copy_from_slice(&0u16.to_le_bytes());
        sdp[24..28].copy_from_slice(&1u32.to_le_bytes());
        sdp[28..32].copy_from_slice(&1000u32.to_le_bytes());
        sdp[32..36].copy_from_slice(&0i32.to_le_bytes());
        sdp[36..44].copy_from_slice(&(payload_len as u64).to_le_bytes());
        patch_header_crc(&mut sdp);

        for i in 0..frame_count as usize {
            let pos = HEADER_LEN + i * FRAME_INDEX_ENTRY_LEN;
            let off = (i * FRAME_HEADER_LEN) as u64;
            sdp[pos..pos + 8].copy_from_slice(&off.to_le_bytes());
            sdp[pos + 8..pos + 12].copy_from_slice(&(FRAME_HEADER_LEN as u32).to_le_bytes());
        }

        // Index parses cleanly, but decode_all / decode_all_into reject before allocating frames.
        assert!(read_frame_index(&sdp).is_ok());
        assert!(matches!(
            decode_all(&sdp),
            Err(DepthError::CorruptStream(_))
        ));
        let mut dst = vec![vec![7u16; 4]];
        let snap = dst.clone();
        assert!(matches!(
            decode_all_into(&sdp, &mut dst),
            Err(DepthError::CorruptStream(_))
        ));
        assert_eq!(dst, snap, "budget error must leave dst_frames untouched");
    }

    #[test]
    fn decode_all_into_clears_partial_output_on_mid_stream_error() {
        let spec = DepthSpec::new(16, 8);
        let f0 = vec![1234u16; 128];
        let f1 = vec![2345u16; 128];
        let opts = EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 1,
        };
        let mut sdp = encode_sequence(&spec, &[&f0, &f1], &opts).unwrap();
        let (_, entries) = read_frame_index(&sdp).unwrap();
        let payload_start = HEADER_LEN + 2 * FRAME_INDEX_ENTRY_LEN;
        // Corrupt frame 1's flag bits so frame 0 succeeds and frame 1 fails mid-decode.
        let f1_start = payload_start + entries[1].frame_offset as usize;
        sdp[f1_start] = 0xFF;

        // Pre-populated dst: preserves buffer capacities but leaves no partial pixels readable.
        let mut dst = vec![vec![99u16; 128], vec![88u16; 128]];
        let p0 = dst[0].as_ptr();
        let p1 = dst[1].as_ptr();
        assert!(matches!(
            decode_all_into(&sdp, &mut dst),
            Err(DepthError::CorruptStream(_))
        ));
        assert_eq!(dst.len(), 2);
        assert!(dst[0].is_empty() && dst[1].is_empty());
        assert_eq!(dst[0].as_ptr(), p0);
        assert_eq!(dst[1].as_ptr(), p1);

        // Cold empty dst: truncates newly pushed frame 0 back to empty.
        let mut empty = Vec::new();
        assert!(matches!(
            decode_all_into(&sdp, &mut empty),
            Err(DepthError::CorruptStream(_))
        ));
        assert!(empty.is_empty());
    }

    #[test]
    fn decode_all_into_overwrites_every_pixel_from_poisoned_buffers() {
        // Poison pre-allocated buffers with 0xBEEF to catch any uninitialized/skipped pixel
        // across all-valid, masked empty/mixed/all-valid rows, padded MED_2D tails, P-frames,
        // non-byte-aligned widths, and custom zero_value.
        let configs: &[(u32, u32, u16, Predictor, EntropyBackend)] = &[
            (128, 32, 0, Predictor::HorizDelta, EntropyBackend::SimdPfor),
            (
                128,
                32,
                0x5555,
                Predictor::HorizDelta,
                EntropyBackend::SimdPfor,
            ),
            (64, 24, 0, Predictor::Med2D, EntropyBackend::RecoilRans),
            (64, 24, 65535, Predictor::Med2D, EntropyBackend::SimdPfor),
            (137, 19, 0, Predictor::Med2D, EntropyBackend::SimdPfor),
            (
                137,
                19,
                0x1234,
                Predictor::HorizDelta,
                EntropyBackend::RecoilRans,
            ),
        ];
        for &(w, h, zv, predictor, backend) in configs {
            let n = (w * h) as usize;
            let mut f0 = vec![zv; n];
            let mut f1 = vec![zv; n];
            for r in 0..h as usize {
                // Leave top 4 rows completely empty (AllZero) and rows 4..8 mixed
                if r < 4 {
                    continue;
                }
                for c in 0..w as usize {
                    let idx = r * w as usize + c;
                    if r < 8 && ((r + c) % 3 == 0) {
                        continue;
                    }
                    let v0 = (2000 + r * 31 + c * 5) as u16;
                    let v1 = (2003 + r * 31 + c * 5) as u16;
                    f0[idx] = if v0 == zv { v0.wrapping_add(1) } else { v0 };
                    f1[idx] = if v1 == zv { v1.wrapping_add(1) } else { v1 };
                }
            }
            let spec = DepthSpec {
                width: w,
                height: h,
                zero_value: zv,
                ..DepthSpec::new(w, h)
            };
            let opts = EncodeOptions {
                predictor,
                backend,
                quant_step: 1,
                keyframe_interval: 4,
            };
            let sdp = encode_sequence(&spec, &[&f0, &f1], &opts).unwrap();

            // Pre-poison exact-capacity buffers with 0xBEEF
            let mut dst = vec![vec![0xBEEFu16; n], vec![0xBEEFu16; n]];
            decode_all_into(&sdp, &mut dst).unwrap();
            assert_eq!(
                dst[0], f0,
                "frame 0 poison leak for {w}x{h} z={zv} {predictor:?}/{backend:?}"
            );
            assert_eq!(
                dst[1], f1,
                "frame 1 poison leak for {w}x{h} z={zv} {predictor:?}/{backend:?}"
            );

            // Also verify decode_frame_into on empty pre-reserved buffer poisoned with 0xBEEF
            let mut single = vec![0xBEEFu16; n];
            single.clear();
            decode_frame_into(&sdp, 1, &mut single).unwrap();
            assert_eq!(single, f1);
        }
    }

    #[test]
    fn decode_frame_into_leaves_empty_dst_empty_on_trailing_residual_byte() {
        // 1x1 all-valid PFOR I-frame with an extra trailing residual byte so reconstruction
        // writes pixels before `cursor.finish()` rejects trailing bytes.
        let spec = DepthSpec::new(1, 1);
        let opts = EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 1,
        };
        let mut sdp = encode_frame(&spec, &[1u16], &opts).unwrap();
        let payload_start = HEADER_LEN + FRAME_INDEX_ENTRY_LEN;
        sdp.push(0x00);

        let new_total_payload = (sdp.len() - payload_start) as u64;
        let new_frame_len = new_total_payload as u32;
        sdp[36..44].copy_from_slice(&new_total_payload.to_le_bytes());
        patch_header_crc(&mut sdp);
        sdp[HEADER_LEN + 8..HEADER_LEN + 12].copy_from_slice(&new_frame_len.to_le_bytes());
        let res_len_off = payload_start + 13;
        let old_res_len = u32::from_le_bytes(sdp[res_len_off..res_len_off + 4].try_into().unwrap());
        sdp[res_len_off..res_len_off + 4].copy_from_slice(&(old_res_len + 1).to_le_bytes());

        // Cold empty dst must stay empty with unchanged 0 capacity on error.
        let mut cold = Vec::new();
        assert!(matches!(
            decode_frame_into(&sdp, 0, &mut cold),
            Err(DepthError::CorruptStream(_))
        ));
        assert!(cold.is_empty(), "cold empty dst must stay empty on error");
        assert_eq!(
            cold.capacity(),
            0,
            "cold empty dst must not allocate on error"
        );

        // Pre-reserved empty dst must also stay empty (and keep its capacity) on error.
        let mut pre = Vec::with_capacity(16);
        let cap = pre.capacity();
        assert!(matches!(
            decode_frame_into(&sdp, 0, &mut pre),
            Err(DepthError::CorruptStream(_))
        ));
        assert!(
            pre.is_empty(),
            "pre-reserved empty dst must stay empty on error"
        );
        assert_eq!(pre.capacity(), cap);

        // Non-empty dst must remain completely unmodified on error.
        let mut populated = vec![42u16, 99u16];
        let pop_cap = populated.capacity();
        assert!(matches!(
            decode_frame_into(&sdp, 0, &mut populated),
            Err(DepthError::CorruptStream(_))
        ));
        assert_eq!(populated, vec![42u16, 99u16]);
        assert_eq!(populated.capacity(), pop_cap);
    }
}
