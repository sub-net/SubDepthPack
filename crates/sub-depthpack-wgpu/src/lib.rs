//! Portable `wgpu` WGSL GPU compute decoder for SubDepthPack (`SDP1`) `SIMD_PFOR + HORIZ_DELTA`
//! streams.
//!
//! # Pipeline
//! 1. **Host framing (`prepare_pfor_frame` / `prepare_pfor_sequence`)**: validates the `SDP1`
//!    container via [`sub_depthpack_core`], decompresses the zero-bitmask (if present), and
//!    performs a lightweight `O(blocks)` scan of PFOR block headers without unpacking BP128
//!    payloads or reconstructing scanlines on the CPU.
//! 2. **GPU Stage 1 (`bp128_unpack.wgsl`)**: 128-thread workgroups unpack full 4-lane BP128
//!    blocks and trailing partial blocks in parallel, patch high-bit exceptions, and ZigZag-decode
//!    directly into signed `i32` residuals in VRAM.
//! 3. **GPU Stage 2 (`horiz_reconstruct.wgsl`)**: computes per-scanline `prev_row_first` seeds
//!    via a tiled segmented prefix scan (`compute_row_seeds`) and reconstructs all scanlines in
//!    parallel (`reconstruct_rows`) for both I-frames and adaptive I/P-scan P-frames, writing
//!    packed `u16` pairs and/or metric `f32` depth directly to GPU storage buffers.
//!
//! # Spatial Orientation Contract
//! - Buffers are row-major with top-left origin (`row = 0` top scanline, `col = 0` leftmost column).
//! - Packed `u16` buffers store `(pixels[2*k] | (pixels[2*k + 1] << 16))` in `u32` word `k`.
//! - Metric `f32` buffers store `(raw * unit_scale_num) / unit_scale_den + unit_offset` at
//!   `row * width + col`, mapping invalid / `zero_value` samples to `0.0`.

#![forbid(unsafe_code)]

use std::fmt;
use std::mem::size_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use sub_depthpack_core::{
    read_frame_index, DepthError, DepthSpec, FLAG_ALL_VALID, FLAG_IS_P_FRAME, FLAG_USES_MED_2D,
    FLAG_USES_RECOIL_RANS, FRAME_HEADER_LEN, FRAME_INDEX_ENTRY_LEN, HEADER_LEN,
};

mod mask;

use mask::{build_row_meta, decompress_zero_mask, pack_bytes_to_u32_words};

/// WGSL compute shader source: workgroup-parallel SDP1 SIMD-PFOR BP128 + exception unpacker.
pub const BP128_UNPACK_WGSL: &str = include_str!("../shaders/bp128_unpack.wgsl");

/// WGSL compute shader source: parallel per-scanline HORIZ_DELTA I/P-frame reconstructor.
pub const HORIZ_RECONSTRUCT_WGSL: &str = include_str!("../shaders/horiz_reconstruct.wgsl");

/// All WGSL shader modules bundled in this crate (`(filename, source)`).
pub const SHADER_MODULES: &[(&str, &str)] = &[
    ("bp128_unpack.wgsl", BP128_UNPACK_WGSL),
    ("horiz_reconstruct.wgsl", HORIZ_RECONSTRUCT_WGSL),
];

const BLOCK_LEN: usize = 128;
const MAX_BITS: usize = 17;
const HDR_HAS_EXC: u8 = 0x20;
const FRAME_FLAGS_MASK: u8 =
    FLAG_IS_P_FRAME | FLAG_ALL_VALID | FLAG_USES_MED_2D | FLAG_USES_RECOIL_RANS;
const MAX_WG_PER_DIM: u32 = 65_535;
const RECONSTRUCT_WG_SIZE: u32 = 64;
const DEQUANT_WG_SIZE: u32 = 256;

const HORIZ_FLAG_IS_P_FRAME: u32 = 1 << 0;
const HORIZ_FLAG_ALL_VALID: u32 = 1 << 1;
const HORIZ_FLAG_PREV_ALL_VALID: u32 = 1 << 2;
const HORIZ_FLAG_WRITE_F32: u32 = 1 << 3;
const HORIZ_FLAG_WRITE_U16: u32 = 1 << 4;

/// Error returned by GPU pipeline dispatch or staging readback operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuDecodeError {
    /// SDP1 container parsing or validation error.
    Depth(DepthError),
    /// Invalid frame metadata or sequence layout supplied to the GPU pipeline.
    InvalidInput(&'static str),
    /// Attempted to decode a P-frame without a preceding decoded reference frame.
    MissingReferenceFrame,
    /// GPU staging buffer map or readback failed.
    ReadbackFailed(&'static str),
}

impl From<DepthError> for GpuDecodeError {
    fn from(err: DepthError) -> Self {
        Self::Depth(err)
    }
}

impl fmt::Display for GpuDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Depth(e) => write!(f, "{e}"),
            Self::InvalidInput(msg) => write!(f, "invalid GPU decode input: {msg}"),
            Self::MissingReferenceFrame => {
                write!(f, "P-frame decode requires a preceding reference frame")
            }
            Self::ReadbackFailed(msg) => write!(f, "GPU readback failed: {msg}"),
        }
    }
}

impl std::error::Error for GpuDecodeError {}

/// Desired output storage format for GPU-decoded frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuOutputFormat {
    /// Packed little-endian `u16` pairs in a `u32` storage buffer (`ceil(width * height / 2)` words).
    PackedU16,
    /// Metric `f32` depth buffer (`width * height` floats) with invalid / `zero_value` mapped to `0.0`.
    MetricF32,
}

/// 16-byte GPU descriptor for a single SIMD-PFOR residual block (full BP128 or partial tail).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct PforBlockDesc {
    /// Byte offset of packed bit-stream payload (immediately after the 1-byte block header).
    pub packed_byte_off: u32,
    /// Byte offset of exception indices (immediately after `exc_count_m1`), or `0` when absent.
    pub exc_idx_off: u32,
    /// Packed bitfields:
    /// - bits `0..8`: base bit-width `b` (`0..=17`)
    /// - bits `8..16`: `elem_count` (`1..=128`)
    /// - bits `16..24`: `exc_count` (`0..=128`)
    /// - bits `24..26`: `exc_fmt` (`0` = 1B, `1` = 2B, `2` = 3B)
    /// - bit `26`: `is_tail` (`0` = full 4-lane BP128, `1` = trailing partial block)
    pub flags_and_counts: u32,
    /// Starting output index in the unpacked `residuals: array<i32>` buffer (`block_idx * 128`).
    pub out_offset: u32,
}

impl PforBlockDesc {
    /// Base bit-width `b` (`0..=17`).
    #[inline]
    pub const fn bit_width(self) -> u32 {
        self.flags_and_counts & 0xff
    }

    /// Number of elements decoded by this block (`1..=128`).
    #[inline]
    pub const fn elem_count(self) -> u32 {
        (self.flags_and_counts >> 8) & 0xff
    }

    /// Number of patched exceptions in this block (`0..=128`).
    #[inline]
    pub const fn exc_count(self) -> u32 {
        (self.flags_and_counts >> 16) & 0xff
    }

    /// Exception high-bit byte format (`0` = 1B, `1` = 2B, `2` = 3B).
    #[inline]
    pub const fn exc_fmt(self) -> u32 {
        (self.flags_and_counts >> 24) & 0x3
    }

    /// Whether this descriptor is a trailing partial block (`< 128` elements).
    #[inline]
    pub const fn is_tail(self) -> bool {
        (self.flags_and_counts & (1 << 26)) != 0
    }
}

/// 16-byte per-scanline GPU reconstruction descriptor.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuRowMeta {
    /// Starting index into the unpacked `residuals: array<i32>` buffer for this scanline.
    pub res_offset: u32,
    /// Bits `0..31`: valid pixel count in this scanline; bit `31`: `1` if temporal P-frame row.
    pub valid_and_mode: u32,
    /// Column index of the first valid pixel in this scanline (`0` if empty).
    pub first_col: u32,
    /// Incoming `prev_row_first` seed written on GPU by `compute_row_seeds`.
    pub seed: i32,
}

impl GpuRowMeta {
    /// Number of valid pixels in this scanline.
    #[inline]
    pub const fn valid_count(self) -> u32 {
        self.valid_and_mode & 0x7fff_ffff
    }

    /// Whether this scanline uses temporal prediction against the previous frame.
    #[inline]
    pub const fn is_temporal(self) -> bool {
        (self.valid_and_mode >> 31) != 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Bp128Params {
    block_count: u32,
    dispatch_wg_x: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct HorizParams {
    width: u32,
    height: u32,
    zero_value: u32,
    flags: u32,
    quant_step: u32,
    unit_scale: f32,
    unit_offset: f32,
    _pad0: u32,
}

const _: () = {
    assert!(size_of::<PforBlockDesc>() == 16);
    assert!(size_of::<GpuRowMeta>() == 16);
    assert!(size_of::<Bp128Params>() == 16);
    assert!(size_of::<HorizParams>() == 32);
};

/// CPU-framed metadata and compressed payload ready for single-shot GPU upload and decode.
///
/// Built by [`prepare_pfor_frame`] or [`prepare_pfor_sequence`] with an `O(blocks)` header
/// scan — zero BP128 payload unpacking or scanline reconstruction occurs on the CPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedGpuFrame {
    pub spec: DepthSpec,
    pub frame_idx: u32,
    pub is_p_frame: bool,
    pub all_valid: bool,
    pub valid_count: u32,
    pub quant_step: u16,
    /// Compressed SIMD-PFOR residual payload packed into little-endian `u32` words
    /// (with two trailing zero words for branch-free unaligned GPU reads).
    pub payload_words: Vec<u32>,
    /// Original compressed SIMD-PFOR residual payload length in bytes.
    pub payload_byte_len: usize,
    /// Per-block GPU descriptors (`ceil(valid_count / 128)` blocks).
    pub blocks: Vec<PforBlockDesc>,
    /// Unpacked LSB-first zero-bitmask packed into little-endian `u32` words
    /// (empty when `all_valid == true`).
    pub mask_words: Vec<u32>,
    /// Per-scanline metadata (`spec.height` entries).
    pub row_meta: Vec<GpuRowMeta>,
}

impl PreparedGpuFrame {
    /// Total pixel count (`width * height`).
    #[inline]
    pub const fn pixel_count(&self) -> usize {
        (self.spec.width as usize) * (self.spec.height as usize)
    }

    /// Number of `u32` words in a packed `u16` output buffer (`ceil(width * height / 2)`).
    #[inline]
    pub const fn packed_u16_words(&self) -> usize {
        self.pixel_count().div_ceil(2)
    }
}

/// Scan SIMD-PFOR block headers in `O(blocks)` without unpacking BP128 bit payloads.
fn scan_pfor_blocks(residual_slice: &[u8], valid_count: usize) -> Result<Vec<PforBlockDesc>, DepthError> {
    if valid_count == 0 {
        if !residual_slice.is_empty() {
            return Err(DepthError::CorruptStream(
                "non-empty PFOR stream for zero residuals",
            ));
        }
        return Ok(Vec::new());
    }

    let full_blocks = valid_count / BLOCK_LEN;
    let rem = valid_count % BLOCK_LEN;
    let total_blocks = full_blocks + usize::from(rem > 0);
    let mut blocks = Vec::with_capacity(total_blocks);
    let mut pos = 0usize;

    for blk in 0..total_blocks {
        let is_full = blk < full_blocks;
        let elem_count = if is_full { BLOCK_LEN } else { rem };

        let hdr = *residual_slice.get(pos).ok_or(DepthError::Truncated(if is_full {
            "PFOR block header"
        } else {
            "PFOR tail block header"
        }))?;
        pos += 1;

        let b = (hdr & 0x1F) as usize;
        if b > MAX_BITS {
            return Err(DepthError::CorruptStream(if is_full {
                "PFOR bit-width exceeds 17"
            } else {
                "PFOR tail bit-width exceeds 17"
            }));
        }
        let has_exc = (hdr & HDR_HAS_EXC) != 0;
        let exc_fmt = (hdr >> 6) & 0x03;
        if !has_exc && exc_fmt != 0 {
            return Err(DepthError::CorruptStream(
                "nonzero PFOR exception format without exception flag",
            ));
        }

        let packed_byte_off = u32::try_from(pos)
            .map_err(|_| DepthError::CorruptStream("PFOR payload exceeds 4 GiB"))?;
        let packed_len = if is_full {
            16 * b
        } else {
            (elem_count * b).div_ceil(8)
        };
        if residual_slice.len() - pos < packed_len {
            return Err(DepthError::Truncated(if is_full {
                "PFOR packed block"
            } else {
                "PFOR packed tail block"
            }));
        }

        // Validate trailing unused bits in partial tail block are zero (matches core decoder).
        if !is_full && b > 0 {
            let used_bits = elem_count * b;
            let rem_bits = used_bits & 7;
            if rem_bits != 0 {
                let last_byte = residual_slice[pos + packed_len - 1];
                let pad_mask = !((1u8 << rem_bits) - 1);
                if (last_byte & pad_mask) != 0 {
                    return Err(DepthError::CorruptStream("nonzero padding in PFOR tail"));
                }
            }
        }
        pos += packed_len;

        let (exc_idx_off, exc_count) = if has_exc {
            let exc_count_m1 = *residual_slice
                .get(pos)
                .ok_or(DepthError::Truncated("PFOR exception count"))?;
            pos += 1;
            let exc_count = exc_count_m1 as usize + 1;
            if exc_count > elem_count {
                return Err(DepthError::CorruptStream(
                    "PFOR exception count exceeds block size",
                ));
            }
            let hi_bytes = match exc_fmt {
                0 => 1usize,
                1 => 2usize,
                2 => 3usize,
                _ => return Err(DepthError::CorruptStream("invalid PFOR exception format")),
            };
            let exc_payload_len = exc_count * (1 + hi_bytes);
            if residual_slice.len() - pos < exc_payload_len {
                return Err(DepthError::Truncated("PFOR exception payload"));
            }
            let idx_off = u32::try_from(pos)
                .map_err(|_| DepthError::CorruptStream("PFOR exception offset exceeds 4 GiB"))?;
            pos += exc_payload_len;
            (idx_off, exc_count)
        } else {
            (0u32, 0usize)
        };

        let is_tail_bit = if is_full { 0u32 } else { 1u32 << 26 };
        let flags_and_counts = (b as u32)
            | ((elem_count as u32) << 8)
            | ((exc_count as u32) << 16)
            | ((exc_fmt as u32) << 24)
            | is_tail_bit;

        blocks.push(PforBlockDesc {
            packed_byte_off,
            exc_idx_off,
            flags_and_counts,
            out_offset: (blk * BLOCK_LEN) as u32,
        });
    }

    if pos != residual_slice.len() {
        return Err(DepthError::CorruptStream("trailing bytes in PFOR stream"));
    }
    Ok(blocks)
}

fn prepare_single_frame_from_slice(
    spec: DepthSpec,
    quant_step: u16,
    frame_idx: u32,
    frame_bytes: &[u8],
) -> Result<PreparedGpuFrame, DepthError> {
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

    if uses_recoil_rans {
        return Err(DepthError::InvalidArgument(
            "GPU decode requires SIMD_PFOR entropy backend (frame uses RECOIL_RANS)",
        ));
    }
    if uses_med_2d {
        return Err(DepthError::InvalidArgument(
            "GPU decode requires HORIZ_DELTA predictor (frame uses MED_2D)",
        ));
    }

    let valid_count = u32::from_le_bytes(frame_bytes[1..5].try_into().unwrap());
    let mask_len = u32::from_le_bytes(frame_bytes[5..9].try_into().unwrap()) as usize;
    let row_mode_len = u32::from_le_bytes(frame_bytes[9..13].try_into().unwrap()) as usize;
    let residual_len = u32::from_le_bytes(frame_bytes[13..17].try_into().unwrap()) as usize;

    let width = spec.width as usize;
    let height = spec.height as usize;
    let pixel_count = width * height;

    if valid_count as usize > pixel_count {
        return Err(DepthError::CorruptStream("valid_count exceeds width * height"));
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
        if frame_idx == 0 {
            return Err(DepthError::CorruptStream(
                "frame 0 cannot be a P-frame (no preceding I-frame)",
            ));
        }
        if row_mode_len != height.div_ceil(8) {
            return Err(DepthError::CorruptStream(
                "P-frame row_mode_len does not match ceil(height / 8)",
            ));
        }
    } else if row_mode_len != 0 {
        return Err(DepthError::CorruptStream("I-frame has nonzero row_mode_len"));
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

    if is_p_frame {
        let rem_rows = height & 7;
        if rem_rows != 0 {
            let tail_mask = (1u8 << rem_rows) - 1;
            if (row_mode_slice[row_mode_len - 1] & !tail_mask) != 0 {
                return Err(DepthError::CorruptStream(
                    "nonzero padding bits in row_mode mask",
                ));
            }
        }
    }

    let mask_bytes = if all_valid {
        None
    } else {
        Some(decompress_zero_mask(mask_slice, pixel_count, valid_count)?)
    };

    let row_meta = build_row_meta(
        mask_bytes.as_deref(),
        row_mode_slice,
        spec.width,
        spec.height,
        is_p_frame,
    );
    let blocks = scan_pfor_blocks(residual_slice, valid_count as usize)?;
    // Two trailing zero words guarantee branch-free unaligned `u32` reads stay in bounds.
    let payload_words = pack_bytes_to_u32_words(residual_slice, 2);
    let mask_words = match mask_bytes.as_deref() {
        Some(bytes) => pack_bytes_to_u32_words(bytes, 0),
        None => Vec::new(),
    };

    Ok(PreparedGpuFrame {
        spec,
        frame_idx,
        is_p_frame,
        all_valid,
        valid_count,
        quant_step,
        payload_words,
        payload_byte_len: residual_slice.len(),
        blocks,
        mask_words,
        row_meta,
    })
}

/// Parse an `SDP1` container and prepare a single `SIMD_PFOR + HORIZ_DELTA` frame for GPU decode.
///
/// Validates container integrity and builds the `O(blocks)` GPU block descriptor table without
/// unpacking BP128 bitstreams or reconstructing scanlines on the CPU.
pub fn prepare_pfor_frame(sdp: &[u8], frame_idx: u32) -> Result<PreparedGpuFrame, DepthError> {
    let (hdr, entries) = read_frame_index(sdp)?;
    if frame_idx >= hdr.frame_count {
        return Err(DepthError::FrameOutOfRange);
    }
    let payload_start = HEADER_LEN + entries.len() * FRAME_INDEX_ENTRY_LEN;
    let entry = entries[frame_idx as usize];
    let start = payload_start
        .checked_add(entry.frame_offset as usize)
        .ok_or(DepthError::CorruptStream("frame slice start overflow"))?;
    let end = start
        .checked_add(entry.frame_len as usize)
        .ok_or(DepthError::CorruptStream("frame slice end overflow"))?;
    let frame_bytes = sdp
        .get(start..end)
        .ok_or(DepthError::Truncated("frame slice"))?;

    prepare_single_frame_from_slice(hdr.spec(), hdr.quant_step, frame_idx, frame_bytes)
}

/// Parse an `SDP1` container and prepare every frame in sequence order for chained VRAM decode.
pub fn prepare_pfor_sequence(sdp: &[u8]) -> Result<Vec<PreparedGpuFrame>, DepthError> {
    let (hdr, entries) = read_frame_index(sdp)?;
    let payload_start = HEADER_LEN + entries.len() * FRAME_INDEX_ENTRY_LEN;
    let spec = hdr.spec();
    let mut out = Vec::with_capacity(entries.len());

    for (idx, entry) in entries.iter().enumerate() {
        let start = payload_start
            .checked_add(entry.frame_offset as usize)
            .ok_or(DepthError::CorruptStream("frame slice start overflow"))?;
        let end = start
            .checked_add(entry.frame_len as usize)
            .ok_or(DepthError::CorruptStream("frame slice end overflow"))?;
        let frame_bytes = sdp
            .get(start..end)
            .ok_or(DepthError::Truncated("frame slice"))?;
        out.push(prepare_single_frame_from_slice(
            spec,
            hdr.quant_step,
            idx as u32,
            frame_bytes,
        )?);
    }
    Ok(out)
}

#[inline]
fn compute_dispatch_2d(workgroups: u32) -> (u32, u32) {
    let total = workgroups.max(1);
    let wg_x = total.min(MAX_WG_PER_DIM);
    let wg_y = total.div_ceil(wg_x);
    (wg_x, wg_y)
}

fn create_init_buffer(
    device: &wgpu::Device,
    label: &str,
    usage: wgpu::BufferUsages,
    data: &[u8],
) -> wgpu::Buffer {
    let size = (data.len() as u64).max(4);
    let aligned_size = (size + 3) & !3;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: aligned_size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    {
        let mut view = buf.slice(..).get_mapped_range_mut();
        view[..data.len()].copy_from_slice(data);
        if aligned_size as usize > data.len() {
            view[data.len()..].fill(0);
        }
    }
    buf.unmap();
    buf
}

fn create_empty_buffer(
    device: &wgpu::Device,
    label: &str,
    usage: wgpu::BufferUsages,
    bytes: u64,
) -> wgpu::Buffer {
    let size = bytes.max(4);
    let aligned_size = (size + 3) & !3;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: aligned_size,
        usage,
        mapped_at_creation: false,
    })
}

/// Reusable `wgpu` compute pipeline for decoding `SDP1` `SIMD_PFOR + HORIZ_DELTA` frames
/// directly into GPU-resident VRAM storage buffers.
pub struct SdpGpuPipeline {
    bp128_bgl: wgpu::BindGroupLayout,
    bp128_pipeline: wgpu::ComputePipeline,
    horiz_bgl: wgpu::BindGroupLayout,
    seeds_pipeline: wgpu::ComputePipeline,
    reconstruct_pipeline: wgpu::ComputePipeline,
    dequant_pipeline: wgpu::ComputePipeline,
    dummy_ro_u32_buf: wgpu::Buffer,
    dummy_rw_meta_buf: wgpu::Buffer,
    dummy_rw_u32_buf: wgpu::Buffer,
    dummy_rw_f32_buf: wgpu::Buffer,
}

impl SdpGpuPipeline {
    /// Compile the bundled WGSL compute shaders and create reusable compute pipelines.
    pub fn new(device: &wgpu::Device) -> Self {
        let bp128_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdp-bp128-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<Bp128Params>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let bp128_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sdp-bp128-layout"),
            bind_group_layouts: &[&bp128_bgl],
            push_constant_ranges: &[],
        });
        let bp128_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdp-bp128-shader"),
            source: wgpu::ShaderSource::Wgsl(BP128_UNPACK_WGSL.into()),
        });
        let bp128_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdp-bp128-unpack"),
            layout: Some(&bp128_layout),
            module: &bp128_module,
            entry_point: Some("bp128_unpack"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let horiz_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdp-horiz-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<HorizParams>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let horiz_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sdp-horiz-layout"),
            bind_group_layouts: &[&horiz_bgl],
            push_constant_ranges: &[],
        });
        let horiz_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdp-horiz-shader"),
            source: wgpu::ShaderSource::Wgsl(HORIZ_RECONSTRUCT_WGSL.into()),
        });
        let seeds_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdp-horiz-compute-seeds"),
            layout: Some(&horiz_layout),
            module: &horiz_module,
            entry_point: Some("compute_row_seeds"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let reconstruct_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("sdp-horiz-reconstruct-rows"),
                layout: Some(&horiz_layout),
                module: &horiz_module,
                entry_point: Some("reconstruct_rows"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let dequant_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdp-horiz-dequant-convert"),
            layout: Some(&horiz_layout),
            module: &horiz_module,
            entry_point: Some("dequant_convert"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let dummy_ro_u32_buf = create_init_buffer(
            device,
            "sdp-dummy-ro-u32",
            wgpu::BufferUsages::STORAGE,
            &0u32.to_le_bytes(),
        );
        let dummy_rw_meta_buf = create_init_buffer(
            device,
            "sdp-dummy-rw-meta",
            wgpu::BufferUsages::STORAGE,
            bytemuck::bytes_of(&GpuRowMeta::zeroed()),
        );
        let dummy_rw_u32_buf = create_init_buffer(
            device,
            "sdp-dummy-rw-u32",
            wgpu::BufferUsages::STORAGE,
            &0u32.to_le_bytes(),
        );
        let dummy_rw_f32_buf = create_init_buffer(
            device,
            "sdp-dummy-rw-f32",
            wgpu::BufferUsages::STORAGE,
            &0f32.to_le_bytes(),
        );

        Self {
            bp128_bgl,
            bp128_pipeline,
            horiz_bgl,
            seeds_pipeline,
            reconstruct_pipeline,
            dequant_pipeline,
            dummy_ro_u32_buf,
            dummy_rw_meta_buf,
            dummy_rw_u32_buf,
            dummy_rw_f32_buf,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_frame_passes(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        frame: &PreparedGpuFrame,
        prev_u16: Option<&wgpu::Buffer>,
        prev_mask: Option<&wgpu::Buffer>,
        prev_all_valid: bool,
        cur_mask_buf: &wgpu::Buffer,
        residuals_buf: &wgpu::Buffer,
        out_u16_buf: &wgpu::Buffer,
        out_f32_buf: &wgpu::Buffer,
        apply_quant_step: u16,
        write_f32: bool,
    ) {
        let block_count = frame.blocks.len() as u32;
        if block_count > 0 {
            let (wg_x, wg_y) = compute_dispatch_2d(block_count);
            let bp_params = Bp128Params {
                block_count,
                dispatch_wg_x: wg_x,
                _pad0: 0,
                _pad1: 0,
            };
            let bp_params_buf = create_init_buffer(
                device,
                "sdp-bp128-params",
                wgpu::BufferUsages::UNIFORM,
                bytemuck::bytes_of(&bp_params),
            );
            let blocks_buf = create_init_buffer(
                device,
                "sdp-bp128-blocks",
                wgpu::BufferUsages::STORAGE,
                bytemuck::cast_slice(&frame.blocks),
            );
            let payload_buf = create_init_buffer(
                device,
                "sdp-bp128-payload",
                wgpu::BufferUsages::STORAGE,
                bytemuck::cast_slice(&frame.payload_words),
            );
            let bp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sdp-bp128-bg"),
                layout: &self.bp128_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: bp_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: blocks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: payload_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: residuals_buf.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdp-bp128-unpack-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bp128_pipeline);
            pass.set_bind_group(0, &bp_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Odd frame widths share boundary `u32` words across adjacent rows via `atomicOr`.
        if (frame.spec.width & 1) != 0 {
            encoder.clear_buffer(out_u16_buf, 0, None);
        }

        let mut flags = HORIZ_FLAG_WRITE_U16;
        if frame.is_p_frame {
            flags |= HORIZ_FLAG_IS_P_FRAME;
        }
        if frame.all_valid {
            flags |= HORIZ_FLAG_ALL_VALID;
        }
        if prev_all_valid {
            flags |= HORIZ_FLAG_PREV_ALL_VALID;
        }
        if write_f32 {
            flags |= HORIZ_FLAG_WRITE_F32;
        }

        let h_params = HorizParams {
            width: frame.spec.width,
            height: frame.spec.height,
            zero_value: frame.spec.zero_value as u32,
            flags,
            quant_step: apply_quant_step as u32,
            unit_scale: (frame.spec.unit_scale_num as f64 / frame.spec.unit_scale_den as f64)
                as f32,
            unit_offset: frame.spec.unit_offset as f32,
            _pad0: 0,
        };
        let h_params_buf = create_init_buffer(
            device,
            "sdp-horiz-params",
            wgpu::BufferUsages::UNIFORM,
            bytemuck::bytes_of(&h_params),
        );
        let row_meta_buf = create_init_buffer(
            device,
            "sdp-row-meta",
            wgpu::BufferUsages::STORAGE,
            bytemuck::cast_slice(&frame.row_meta),
        );

        let horiz_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdp-horiz-bg"),
            layout: &self.horiz_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: h_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: residuals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cur_mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: prev_u16
                        .unwrap_or(&self.dummy_ro_u32_buf)
                        .as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: prev_mask
                        .unwrap_or(&self.dummy_ro_u32_buf)
                        .as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: row_meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_u16_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_f32_buf.as_entire_binding(),
                },
            ],
        });

        // Pass 1: resolve per-scanline incoming `prev_row_first` seeds.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdp-horiz-seeds-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.seeds_pipeline);
            pass.set_bind_group(0, &horiz_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // Pass 2: parallel per-scanline reconstruction.
        {
            let row_wgs = frame.spec.height.div_ceil(RECONSTRUCT_WG_SIZE).max(1);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sdp-horiz-reconstruct-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reconstruct_pipeline);
            pass.set_bind_group(0, &horiz_bg, &[]);
            pass.dispatch_workgroups(row_wgs, 1, 1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dequant_pass(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        frame: &PreparedGpuFrame,
        quant_u16_buf: &wgpu::Buffer,
        cur_mask_buf: &wgpu::Buffer,
        out_u16_buf: &wgpu::Buffer,
        out_f32_buf: &wgpu::Buffer,
        write_u16: bool,
        write_f32: bool,
    ) {
        let mut flags = 0u32;
        if frame.all_valid {
            flags |= HORIZ_FLAG_ALL_VALID;
        }
        if write_f32 {
            flags |= HORIZ_FLAG_WRITE_F32;
        }
        if write_u16 {
            flags |= HORIZ_FLAG_WRITE_U16;
        }
        let h_params = HorizParams {
            width: frame.spec.width,
            height: frame.spec.height,
            zero_value: frame.spec.zero_value as u32,
            flags,
            quant_step: frame.quant_step as u32,
            unit_scale: (frame.spec.unit_scale_num as f64 / frame.spec.unit_scale_den as f64)
                as f32,
            unit_offset: frame.spec.unit_offset as f32,
            _pad0: 0,
        };
        let h_params_buf = create_init_buffer(
            device,
            "sdp-dequant-params",
            wgpu::BufferUsages::UNIFORM,
            bytemuck::bytes_of(&h_params),
        );
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdp-dequant-bg"),
            layout: &self.horiz_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: h_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.dummy_ro_u32_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cur_mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: quant_u16_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.dummy_ro_u32_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.dummy_rw_meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_u16_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_f32_buf.as_entire_binding(),
                },
            ],
        });

        let word_count = frame.packed_u16_words() as u32;
        let total_wg = word_count.div_ceil(DEQUANT_WG_SIZE).max(1);
        let (wg_x, wg_y) = compute_dispatch_2d(total_wg);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sdp-dequant-convert-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.dequant_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    /// Decode a single prepared I-frame directly into a GPU storage `wgpu::Buffer` with zero CPU
    /// readback.
    ///
    /// Returned buffer usage includes `STORAGE | COPY_SRC | COPY_DST` for direct consumption
    /// by visualization or perception shaders.
    pub fn decode_to_buffer(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &PreparedGpuFrame,
        format: GpuOutputFormat,
    ) -> Result<wgpu::Buffer, GpuDecodeError> {
        frame.spec.validate()?;
        if frame.is_p_frame {
            return Err(GpuDecodeError::MissingReferenceFrame);
        }
        if frame.row_meta.len() != frame.spec.height as usize {
            return Err(GpuDecodeError::InvalidInput(
                "row_meta length does not match frame height",
            ));
        }

        let u16_bytes = (frame.packed_u16_words() * 4) as u64;
        let f32_bytes = (frame.pixel_count() * 4) as u64;
        let res_bytes = (frame.valid_count as u64 * 4).max(4);
        let out_usage =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;

        let residuals_buf = create_empty_buffer(
            device,
            "sdp-residuals",
            wgpu::BufferUsages::STORAGE,
            res_bytes,
        );
        let cur_mask_buf = if frame.all_valid {
            None
        } else {
            Some(create_init_buffer(
                device,
                "sdp-cur-mask",
                wgpu::BufferUsages::STORAGE,
                bytemuck::cast_slice(&frame.mask_words),
            ))
        };
        let out_u16_buf = create_empty_buffer(device, "sdp-out-u16", out_usage, u16_bytes);
        let out_f32_buf = match format {
            GpuOutputFormat::PackedU16 => None,
            GpuOutputFormat::MetricF32 => {
                Some(create_empty_buffer(device, "sdp-out-f32", out_usage, f32_bytes))
            }
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdp-decode-single-frame"),
        });
        self.encode_frame_passes(
            device,
            &mut encoder,
            frame,
            None,
            None,
            true,
            cur_mask_buf.as_ref().unwrap_or(&self.dummy_ro_u32_buf),
            &residuals_buf,
            &out_u16_buf,
            out_f32_buf.as_ref().unwrap_or(&self.dummy_rw_f32_buf),
            frame.quant_step,
            matches!(format, GpuOutputFormat::MetricF32),
        );
        queue.submit(Some(encoder.finish()));

        Ok(match format {
            GpuOutputFormat::PackedU16 => out_u16_buf,
            GpuOutputFormat::MetricF32 => out_f32_buf.unwrap(),
        })
    }

    /// Decode an entire prepared I+P frame sequence chained in VRAM inside a single GPU command
    /// submission with zero CPU round-trips between frames.
    pub fn decode_sequence_to_buffers(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frames: &[PreparedGpuFrame],
        format: GpuOutputFormat,
    ) -> Result<Vec<wgpu::Buffer>, GpuDecodeError> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let first_spec = frames[0].spec;
        first_spec.validate()?;
        if frames[0].is_p_frame {
            return Err(GpuDecodeError::MissingReferenceFrame);
        }

        let mut max_valid = 0u32;
        for f in frames {
            if f.spec != first_spec {
                return Err(GpuDecodeError::InvalidInput(
                    "all frames in a sequence must share identical DepthSpec",
                ));
            }
            if f.row_meta.len() != first_spec.height as usize {
                return Err(GpuDecodeError::InvalidInput(
                    "row_meta length does not match frame height",
                ));
            }
            max_valid = max_valid.max(f.valid_count);
        }

        let u16_bytes = (frames[0].packed_u16_words() * 4) as u64;
        let f32_bytes = (frames[0].pixel_count() * 4) as u64;
        let res_bytes = (max_valid as u64 * 4).max(4);
        let out_usage =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;

        let residuals_buf = create_empty_buffer(
            device,
            "sdp-seq-residuals",
            wgpu::BufferUsages::STORAGE,
            res_bytes,
        );

        let needs_ref_pingpong =
            matches!(format, GpuOutputFormat::MetricF32) || frames.iter().any(|f| f.quant_step > 1);
        let ref_ping = if needs_ref_pingpong {
            Some([
                create_empty_buffer(device, "sdp-seq-ref-0", out_usage, u16_bytes),
                create_empty_buffer(device, "sdp-seq-ref-1", out_usage, u16_bytes),
            ])
        } else {
            None
        };

        let mut mask_bufs: Vec<Option<wgpu::Buffer>> = Vec::with_capacity(frames.len());
        let mut out_buffers: Vec<wgpu::Buffer> = Vec::with_capacity(frames.len());
        for (i, f) in frames.iter().enumerate() {
            let mb = if f.all_valid {
                None
            } else {
                Some(create_init_buffer(
                    device,
                    &format!("sdp-seq-mask-{i}"),
                    wgpu::BufferUsages::STORAGE,
                    bytemuck::cast_slice(&f.mask_words),
                ))
            };
            mask_bufs.push(mb);

            let out_buf = match format {
                GpuOutputFormat::PackedU16 => {
                    create_empty_buffer(device, &format!("sdp-seq-u16-{i}"), out_usage, u16_bytes)
                }
                GpuOutputFormat::MetricF32 => {
                    create_empty_buffer(device, &format!("sdp-seq-f32-{i}"), out_usage, f32_bytes)
                }
            };
            out_buffers.push(out_buf);
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdp-decode-sequence"),
        });

        for (i, f) in frames.iter().enumerate() {
            let cur_mask_ref = mask_bufs[i].as_ref().unwrap_or(&self.dummy_ro_u32_buf);
            let (prev_u16_ref, prev_mask_ref, prev_all_valid) = if i > 0 && f.is_p_frame {
                let prev_u16 = match &ref_ping {
                    Some(ping) => &ping[(i - 1) & 1],
                    None => &out_buffers[i - 1],
                };
                let prev_m = mask_bufs[i - 1].as_ref().unwrap_or(&self.dummy_ro_u32_buf);
                (Some(prev_u16), Some(prev_m), frames[i - 1].all_valid)
            } else {
                (None, None, true)
            };

            match (format, f.quant_step > 1) {
                (GpuOutputFormat::PackedU16, false) => {
                    // Lossless packed u16: write directly into `out_buffers[i]`, which also serves
                    // as the reference buffer for frame `i + 1`.
                    self.encode_frame_passes(
                        device,
                        &mut encoder,
                        f,
                        prev_u16_ref,
                        prev_mask_ref,
                        prev_all_valid,
                        cur_mask_ref,
                        &residuals_buf,
                        &out_buffers[i],
                        &self.dummy_rw_f32_buf,
                        1,
                        false,
                    );
                }
                (GpuOutputFormat::MetricF32, false) => {
                    // Lossless metric f32: reconstruct into ping-pong u16 reference buffer while
                    // emitting metric f32 directly into `out_buffers[i]`.
                    let cur_ref = &ref_ping.as_ref().unwrap()[i & 1];
                    self.encode_frame_passes(
                        device,
                        &mut encoder,
                        f,
                        prev_u16_ref,
                        prev_mask_ref,
                        prev_all_valid,
                        cur_mask_ref,
                        &residuals_buf,
                        cur_ref,
                        &out_buffers[i],
                        1,
                        true,
                    );
                }
                (GpuOutputFormat::PackedU16, true) => {
                    // Quantized packed u16: keep quantized reference in ping-pong buffer, then
                    // dequantize into `out_buffers[i]`.
                    let cur_ref = &ref_ping.as_ref().unwrap()[i & 1];
                    self.encode_frame_passes(
                        device,
                        &mut encoder,
                        f,
                        prev_u16_ref,
                        prev_mask_ref,
                        prev_all_valid,
                        cur_mask_ref,
                        &residuals_buf,
                        cur_ref,
                        &self.dummy_rw_f32_buf,
                        1,
                        false,
                    );
                    self.encode_dequant_pass(
                        device,
                        &mut encoder,
                        f,
                        cur_ref,
                        cur_mask_ref,
                        &out_buffers[i],
                        &self.dummy_rw_f32_buf,
                        true,
                        false,
                    );
                }
                (GpuOutputFormat::MetricF32, true) => {
                    // Quantized metric f32: keep quantized reference in ping-pong buffer, then
                    // dequantize + scale directly into `out_buffers[i]`.
                    let cur_ref = &ref_ping.as_ref().unwrap()[i & 1];
                    self.encode_frame_passes(
                        device,
                        &mut encoder,
                        f,
                        prev_u16_ref,
                        prev_mask_ref,
                        prev_all_valid,
                        cur_mask_ref,
                        &residuals_buf,
                        cur_ref,
                        &self.dummy_rw_f32_buf,
                        1,
                        false,
                    );
                    self.encode_dequant_pass(
                        device,
                        &mut encoder,
                        f,
                        cur_ref,
                        cur_mask_ref,
                        &self.dummy_rw_u32_buf,
                        &out_buffers[i],
                        false,
                        true,
                    );
                }
            }
        }

        queue.submit(Some(encoder.finish()));
        Ok(out_buffers)
    }

    /// Convenience helper: parse `sdp` via [`prepare_pfor_sequence`] and decode every frame
    /// directly in VRAM via [`Self::decode_sequence_to_buffers`].
    pub fn decode_sdp_sequence_to_buffers(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sdp: &[u8],
        format: GpuOutputFormat,
    ) -> Result<Vec<wgpu::Buffer>, GpuDecodeError> {
        let frames = prepare_pfor_sequence(sdp)?;
        self.decode_sequence_to_buffers(device, queue, &frames, format)
    }
}

/// Synchronously read back a packed `u16` GPU buffer (`array<u32>`) into a host `Vec<u16>`.
#[cfg(not(target_arch = "wasm32"))]
pub fn readback_u16_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    pixel_count: usize,
) -> Result<Vec<u16>, GpuDecodeError> {
    let words = pixel_count.div_ceil(2);
    let byte_len = (words * 4) as u64;
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdp-readback-u16"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sdp-copy-u16-readback"),
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, byte_len);
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|_| GpuDecodeError::ReadbackFailed("staging map callback dropped"))?
        .map_err(|_| GpuDecodeError::ReadbackFailed("staging buffer map failed"))?;

    let data = slice.get_mapped_range();
    let mut out = Vec::with_capacity(pixel_count);
    for chunk in data.chunks_exact(2).take(pixel_count) {
        out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    drop(data);
    staging.unmap();
    Ok(out)
}

/// Synchronously read back a metric `f32` GPU buffer (`array<f32>`) into a host `Vec<f32>`.
#[cfg(not(target_arch = "wasm32"))]
pub fn readback_f32_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    pixel_count: usize,
) -> Result<Vec<f32>, GpuDecodeError> {
    let byte_len = (pixel_count * 4) as u64;
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdp-readback-f32"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sdp-copy-f32-readback"),
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, byte_len);
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|_| GpuDecodeError::ReadbackFailed("staging map callback dropped"))?
        .map_err(|_| GpuDecodeError::ReadbackFailed("staging buffer map failed"))?;

    let data = slice.get_mapped_range();
    let mut out = Vec::with_capacity(pixel_count);
    for chunk in data.chunks_exact(4).take(pixel_count) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    drop(data);
    staging.unmap();
    Ok(out)
}
