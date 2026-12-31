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
//!    via a tiled segmented prefix scan (`compute_row_seeds`) and reconstructs all scanlines with
//!    workgroup-parallel per-row prefix scans (`reconstruct_rows`, 256 threads/row, 1024 px/tile)
//!    for both I-frames and adaptive I/P-scan P-frames, writing packed `u16` pairs and/or metric
//!    `f32` depth directly to GPU storage buffers.
//! 4. **Optional GPU Stage 3 (`depth_to_points.wgsl`)**: unprojects a GPU-resident packed `u16`
//!    or metric `f32` depth buffer directly into a packed `array<vec4<f32>>` XYZ+valid 3D point
//!    cloud in VRAM using pinhole camera intrinsics.
//!
//! # Spatial Orientation Contract
//! - Buffers are row-major with top-left origin (`row = 0` top scanline, `col = 0` leftmost column).
//! - Packed `u16` buffers store `(pixels[2*k] | (pixels[2*k + 1] << 16))` in `u32` word `k`.
//! - Metric `f32` buffers store `(raw * unit_scale_num) / unit_scale_den + unit_offset` at
//!   `row * width + col`, mapping invalid / `zero_value` samples to `0.0`.
//! - Unprojected 3D point-cloud buffers store `vec4<f32>(x, y, z, valid)` in SI metres with
//!   optical-center origin, `+X` right, `+Y` down, `+Z` forward, and `(0, 0, 0, 0)` for invalid
//!   samples.

#![forbid(unsafe_code)]

use std::fmt;
use std::mem::size_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use sub_depthpack_core::{
    read_frame_index, DepthError, DepthSpec, FLAG_ALL_VALID, FLAG_IS_P_FRAME, FLAG_USES_MED_2D,
    FLAG_USES_RECOIL_RANS, FRAME_HEADER_LEN, FRAME_INDEX_ENTRY_LEN, HEADER_LEN,
    MAX_PIXELS_PER_FRAME,
};

mod mask;

use mask::{build_row_meta, decompress_zero_mask, pack_bytes_to_u32_words};

/// WGSL compute shader source: workgroup-parallel SDP1 SIMD-PFOR BP128 + exception unpacker.
pub const BP128_UNPACK_WGSL: &str = include_str!("../shaders/bp128_unpack.wgsl");

/// WGSL compute shader source: workgroup-parallel per-scanline HORIZ_DELTA I/P-frame reconstructor.
pub const HORIZ_RECONSTRUCT_WGSL: &str = include_str!("../shaders/horiz_reconstruct.wgsl");

/// WGSL compute shader source: direct-to-VRAM pinhole 3D point-cloud unprojector (`vec4<f32>`).
pub const DEPTH_TO_POINTS_WGSL: &str = include_str!("../shaders/depth_to_points.wgsl");

/// WGSL compute shader source: calibrated spinning LiDAR (`ALRI` v1) unprojector (`vec4<f32>`).
pub const ALICE_UNPROJECT_WGSL: &str = include_str!("../shaders/alice_unproject.wgsl");

/// All WGSL shader modules bundled in this crate (`(filename, source)`).
pub const SHADER_MODULES: &[(&str, &str)] = &[
    ("bp128_unpack.wgsl", BP128_UNPACK_WGSL),
    ("horiz_reconstruct.wgsl", HORIZ_RECONSTRUCT_WGSL),
    ("depth_to_points.wgsl", DEPTH_TO_POINTS_WGSL),
    ("alice_unproject.wgsl", ALICE_UNPROJECT_WGSL),
];

const BLOCK_LEN: usize = 128;
const MAX_BITS: usize = 17;
const HDR_HAS_EXC: u8 = 0x20;
const FRAME_FLAGS_MASK: u8 =
    FLAG_IS_P_FRAME | FLAG_ALL_VALID | FLAG_USES_MED_2D | FLAG_USES_RECOIL_RANS;
const MAX_WG_PER_DIM: u32 = 65_535;
const MAX_WAVE_FRAMES: usize = 32;
const MIN_REQUIRED_STORAGE_BUFFERS: u32 = 8;
const DEQUANT_WG_SIZE: u32 = 256;
const POINTS_WG_SIZE: u32 = 256;
const MAX_PATCHED_ZIGZAG: u64 = 131_070;

const HORIZ_FLAG_IS_P_FRAME: u32 = 1 << 0;
const HORIZ_FLAG_ALL_VALID: u32 = 1 << 1;
const HORIZ_FLAG_PREV_ALL_VALID: u32 = 1 << 2;
const HORIZ_FLAG_WRITE_F32: u32 = 1 << 3;
const HORIZ_FLAG_WRITE_U16: u32 = 1 << 4;
const HORIZ_FLAG_ALL_TEMPORAL: u32 = 1 << 5;

const POINTS_FLAG_INPUT_F32: u32 = 1 << 0;
const POINTS_FLAG_DISPATCH_2D_ROWS: u32 = 1 << 1;
#[cfg(not(target_arch = "wasm32"))]
const STATUS_FLAG_OOR: u32 = 1 << 0;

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

/// Pinhole camera intrinsics and physical depth scaling for direct-to-VRAM 3D point-cloud
/// unprojection (`depth_to_points.wgsl`).
///
/// # Spatial Orientation Contract
/// - **Source 2D image frame**: row-major `pixels[row * width + col]`, top-left origin
///   (`row = 0` top, `col = 0` left, `+col` right, `+row` down).
/// - **Destination 3D camera frame** (SI metres): origin at optical center `(0, 0, 0)`,
///   `+X` right, `+Y` down, `+Z` forward:
///   - `Z = (raw * unit_scale_num) / unit_scale_den + unit_offset` (or metric `f32` depth directly)
///   - `X = ((col - cx) * Z) / fx`
///   - `Y = ((row - cy) * Z) / fy`
///   - `W = 1.0` for valid samples; invalid samples (`raw == zero_value` or `Z <= 0.0`) emit
///     `[0.0, 0.0, 0.0, 0.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PinholeIntrinsics {
    /// Horizontal focal length in pixels (must be finite and `> 0.0`).
    pub fx: f32,
    /// Vertical focal length in pixels (must be finite and `> 0.0`).
    pub fy: f32,
    /// Principal point X coordinate in pixels (must be finite).
    pub cx: f32,
    /// Principal point Y coordinate in pixels (must be finite).
    pub cy: f32,
    /// Physical depth unit scale numerator (`unit_scale_num / unit_scale_den`, metres per tick).
    pub unit_scale_num: u32,
    /// Physical depth unit scale denominator (must be nonzero).
    pub unit_scale_den: u32,
    /// Additive physical depth offset in metres.
    pub unit_offset: i32,
    /// Raw `u16` sentinel value indicating an invalid / missing depth sample.
    pub zero_value: u16,
}

impl PinholeIntrinsics {
    /// Build pinhole intrinsics inheriting unit scaling and `zero_value` from a [`DepthSpec`].
    #[inline]
    pub const fn from_depth_spec(spec: &DepthSpec, fx: f32, fy: f32, cx: f32, cy: f32) -> Self {
        Self {
            fx,
            fy,
            cx,
            cy,
            unit_scale_num: spec.unit_scale_num,
            unit_scale_den: spec.unit_scale_den,
            unit_offset: spec.unit_offset,
            zero_value: spec.zero_value,
        }
    }

    /// Validate focal lengths, principal point, and scale denominator.
    pub fn validate(&self) -> Result<(), GpuDecodeError> {
        if !self.fx.is_finite() || self.fx <= 0.0 {
            return Err(GpuDecodeError::InvalidInput("fx must be finite and > 0"));
        }
        if !self.fy.is_finite() || self.fy <= 0.0 {
            return Err(GpuDecodeError::InvalidInput("fy must be finite and > 0"));
        }
        if !self.cx.is_finite() || !self.cy.is_finite() {
            return Err(GpuDecodeError::InvalidInput("cx and cy must be finite"));
        }
        if self.unit_scale_den == 0 {
            return Err(GpuDecodeError::InvalidInput(
                "unit_scale_den must be nonzero",
            ));
        }
        Ok(())
    }

    /// CPU reference unprojection for a single raw `u16` depth pixel at `(col, row)`.
    #[inline]
    pub fn unproject_u16_pixel(&self, col: u32, row: u32, raw: u16) -> [f32; 4] {
        if raw == self.zero_value {
            return [0.0, 0.0, 0.0, 0.0];
        }
        let z = (raw as f32 * self.unit_scale_num as f32) / self.unit_scale_den as f32
            + self.unit_offset as f32;
        self.unproject_f32_pixel(col, row, z)
    }

    /// CPU reference unprojection for a single metric `f32` depth pixel (SI metres) at `(col, row)`.
    #[inline]
    pub fn unproject_f32_pixel(&self, col: u32, row: u32, z: f32) -> [f32; 4] {
        if !z.is_finite() || z <= 0.0 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        let x = ((col as f32 - self.cx) * z) / self.fx;
        let y = ((row as f32 - self.cy) * z) / self.fy;
        [x, y, z, 1.0]
    }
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
struct WaveFrameDesc {
    src_offsets: [u32; 4],
    dst_offsets_and_flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct HorizParams {
    width: u32,
    height: u32,
    zero_value: u32,
    frame_count: u32,
    quant_step: u32,
    unit_scale: f32,
    unit_offset: f32,
    row_wg_x: u32,
    frames: [WaveFrameDesc; MAX_WAVE_FRAMES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DepthToPointsParams {
    width: u32,
    height: u32,
    zero_value: u32,
    flags: u32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    unit_scale_num: f32,
    unit_scale_den: f32,
    unit_offset: f32,
    _pad0: u32,
}

const _: () = {
    assert!(size_of::<PforBlockDesc>() == 16);
    assert!(size_of::<GpuRowMeta>() == 16);
    assert!(size_of::<Bp128Params>() == 16);
    assert!(size_of::<WaveFrameDesc>() == 32);
    assert!(size_of::<HorizParams>() == 32 + 32 * MAX_WAVE_FRAMES);
    assert!(size_of::<DepthToPointsParams>() == 48);
};

/// CPU-framed metadata and compressed payload ready for single-shot GPU upload and decode.
///
/// Built by [`prepare_pfor_frame`] or [`prepare_pfor_sequence`] with an `O(blocks)` header
/// scan — zero BP128 payload unpacking or scanline reconstruction occurs on the CPU.
///
/// Fields are encapsulated behind read-only getters so validated PFOR block descriptors,
/// exception index uniqueness, and `DepthSpec` bounds cannot be mutated after preparation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedGpuFrame {
    spec: DepthSpec,
    frame_idx: u32,
    is_p_frame: bool,
    all_valid: bool,
    valid_count: u32,
    quant_step: u16,
    payload_words: Vec<u32>,
    payload_byte_len: usize,
    blocks: Vec<PforBlockDesc>,
    mask_words: Vec<u32>,
    row_meta: Vec<GpuRowMeta>,
}

impl PreparedGpuFrame {
    /// Frame geometry and physical unit metadata.
    #[inline]
    pub const fn spec(&self) -> DepthSpec {
        self.spec
    }

    /// Zero-based frame index within the source `SDP1` container.
    #[inline]
    pub const fn frame_idx(&self) -> u32 {
        self.frame_idx
    }

    /// Whether this frame uses adaptive temporal prediction against the previous frame.
    #[inline]
    pub const fn is_p_frame(&self) -> bool {
        self.is_p_frame
    }

    /// Whether every pixel in this frame is valid (no zero-bitmask payload).
    #[inline]
    pub const fn all_valid(&self) -> bool {
        self.all_valid
    }

    /// Number of valid pixels encoded in this frame.
    #[inline]
    pub const fn valid_count(&self) -> u32 {
        self.valid_count
    }

    /// Quantization step (`>= 1`; `1` means lossless).
    #[inline]
    pub const fn quant_step(&self) -> u16 {
        self.quant_step
    }

    /// Compressed SIMD-PFOR residual payload packed into little-endian `u32` words
    /// (with two trailing zero words for branch-free unaligned GPU reads).
    #[inline]
    pub fn payload_words(&self) -> &[u32] {
        &self.payload_words
    }

    /// Original compressed SIMD-PFOR residual payload length in bytes.
    #[inline]
    pub const fn payload_byte_len(&self) -> usize {
        self.payload_byte_len
    }

    /// Validated per-block GPU descriptors (`ceil(valid_count / 128)` blocks).
    #[inline]
    pub fn blocks(&self) -> &[PforBlockDesc] {
        &self.blocks
    }

    /// Unpacked LSB-first zero-bitmask packed into little-endian `u32` words
    /// (empty when `all_valid() == true`).
    #[inline]
    pub fn mask_words(&self) -> &[u32] {
        &self.mask_words
    }

    /// Per-scanline GPU reconstruction metadata (`spec().height` entries).
    #[inline]
    pub fn row_meta(&self) -> &[GpuRowMeta] {
        &self.row_meta
    }

    /// Total pixel count (`width * height`, guaranteed `<= MAX_PIXELS_PER_FRAME`).
    #[inline]
    pub const fn pixel_count(&self) -> usize {
        (self.spec.width as usize).saturating_mul(self.spec.height as usize)
    }

    /// Number of `u32` words in a packed `u16` output buffer (`ceil(width * height / 2)`).
    #[inline]
    pub const fn packed_u16_words(&self) -> usize {
        self.pixel_count().div_ceil(2)
    }
}

/// Extract the packed `b`-bit base value for slot `idx` inside one SIMD-PFOR block.
///
/// Only called on the rare boundary where `(hi << b) | ((1 << b) - 1) > 131_070` to match the
/// CPU decoder's exact 17-bit patched ZigZag range check (`patched <= 131_070`).
#[inline]
fn extract_packed_low_bits(packed: &[u8], b: usize, idx: usize, is_full: bool) -> u32 {
    if b == 0 {
        return 0;
    }
    let mask = (1u32 << b) - 1;
    if is_full {
        let lane = idx & 3;
        let group = idx >> 2;
        let bit_total = group * b;
        let word_idx = bit_total >> 5;
        let bit_pos = bit_total & 31;
        let off0 = word_idx * 16 + lane * 4;
        let w0 = u32::from_le_bytes(packed[off0..off0 + 4].try_into().unwrap());
        let mut v = w0 >> bit_pos;
        if bit_pos + b > 32 {
            let off1 = off0 + 16;
            let w1 = u32::from_le_bytes(packed[off1..off1 + 4].try_into().unwrap());
            v |= w1 << (32 - bit_pos);
        }
        v & mask
    } else {
        let bit_total = idx * b;
        let byte_off = bit_total >> 3;
        let bit_shift = bit_total & 7;
        let mut tmp = [0u8; 4];
        let avail = (packed.len() - byte_off).min(4);
        tmp[..avail].copy_from_slice(&packed[byte_off..byte_off + avail]);
        (u32::from_le_bytes(tmp) >> bit_shift) & mask
    }
}

/// Scan SIMD-PFOR block headers in `O(blocks)` without unpacking BP128 bit payloads,
/// validating exception index uniqueness/bounds and 17-bit patched range (`<= 131_070`)
/// so the GPU `bp128_unpack` shader is guaranteed data-race free and matches CPU rejection.
fn scan_pfor_blocks(
    residual_slice: &[u8],
    valid_count: usize,
) -> Result<Vec<PforBlockDesc>, DepthError> {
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

        let hdr = *residual_slice
            .get(pos)
            .ok_or(DepthError::Truncated(if is_full {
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

        let packed_start = pos;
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
        let packed_slice = &residual_slice[packed_start..packed_start + packed_len];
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

            // Validate every exception index is in `0..elem_count` and unique (eliminating
            // non-atomic shared-memory races in `bp128_unpack.wgsl`), and verify the patched
            // ZigZag residual fits in `0..=131_070` (matching CPU `apply_exceptions`).
            let indices = &residual_slice[pos..pos + exc_count];
            let hi_slice = &residual_slice[pos + exc_count..pos + exc_payload_len];
            let low_max = (1u64 << b) - 1;
            let mut seen = [0u64; 2];
            for (k, &idx_u8) in indices.iter().enumerate() {
                let idx = idx_u8 as usize;
                if idx >= elem_count {
                    return Err(DepthError::CorruptStream(
                        "PFOR exception index out of range",
                    ));
                }
                let word = idx >> 6;
                let bit = 1u64 << (idx & 63);
                if (seen[word] & bit) != 0 {
                    return Err(DepthError::CorruptStream("duplicate PFOR exception index"));
                }
                seen[word] |= bit;

                let hi: u64 = match exc_fmt {
                    0 => hi_slice[k] as u64,
                    1 => u16::from_le_bytes([hi_slice[2 * k], hi_slice[2 * k + 1]]) as u64,
                    _ => u32::from_le_bytes([
                        hi_slice[3 * k],
                        hi_slice[3 * k + 1],
                        hi_slice[3 * k + 2],
                        0,
                    ]) as u64,
                };
                let hi_shifted = hi << b;
                if hi_shifted > MAX_PATCHED_ZIGZAG {
                    return Err(DepthError::CorruptStream(
                        "PFOR patched residual out of 17-bit range",
                    ));
                }
                if (hi_shifted | low_max) > MAX_PATCHED_ZIGZAG {
                    let low_v = extract_packed_low_bits(packed_slice, b, idx, is_full) as u64;
                    if (low_v | hi_shifted) > MAX_PATCHED_ZIGZAG {
                        return Err(DepthError::CorruptStream(
                            "PFOR patched residual out of 17-bit range",
                        ));
                    }
                }
            }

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

    // Validate PFOR block descriptors BEFORE decompressing the mask or allocating `row_meta`
    // so malformed tall frames (e.g. `1 x 67_108_864`) fail fast without large allocations.
    let blocks = scan_pfor_blocks(residual_slice, valid_count as usize)?;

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
fn compute_dispatch_2d_checked(
    device: &wgpu::Device,
    workgroups: u32,
) -> Result<(u32, u32), GpuDecodeError> {
    let max_dim = device
        .limits()
        .max_compute_workgroups_per_dimension
        .min(MAX_WG_PER_DIM);
    if max_dim == 0 {
        return Err(GpuDecodeError::InvalidInput(
            "device max_compute_workgroups_per_dimension is zero",
        ));
    }
    let total = workgroups.max(1);
    let wg_x = total.min(max_dim);
    let wg_y = total.div_ceil(wg_x);
    if wg_y > max_dim {
        return Err(GpuDecodeError::InvalidInput(
            "compute dispatch exceeds device max_compute_workgroups_per_dimension",
        ));
    }
    Ok((wg_x, wg_y))
}

#[inline]
fn validate_storage_binding_size(device: &wgpu::Device, bytes: u64) -> Result<(), GpuDecodeError> {
    let limits = device.limits();
    if bytes > limits.max_buffer_size {
        return Err(GpuDecodeError::InvalidInput(
            "buffer size exceeds device max_buffer_size",
        ));
    }
    if bytes > limits.max_storage_buffer_binding_size as u64 {
        return Err(GpuDecodeError::InvalidInput(
            "storage binding size exceeds device max_storage_buffer_binding_size",
        ));
    }
    Ok(())
}

#[inline]
fn validate_unproject_dims(width: u32, height: u32) -> Result<u64, GpuDecodeError> {
    if width == 0 || height == 0 {
        return Err(GpuDecodeError::InvalidInput("zero width or height"));
    }
    let pixel_count = (width as u64)
        .checked_mul(height as u64)
        .ok_or(GpuDecodeError::InvalidInput("frame dimensions overflow"))?;
    if pixel_count > MAX_PIXELS_PER_FRAME as u64 {
        return Err(GpuDecodeError::InvalidInput(
            "frame dimensions exceed MAX_PIXELS_PER_FRAME",
        ));
    }
    Ok(pixel_count)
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

struct PackedStaging {
    data: Vec<u8>,
    align: usize,
}

impl PackedStaging {
    fn new(align: usize) -> Self {
        Self {
            data: Vec::new(),
            align: align.max(4),
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) -> (u64, u64) {
        let mask = self.align - 1;
        let off = (self.data.len() + mask) & !mask;
        self.data.resize(off, 0);
        self.data.extend_from_slice(bytes);
        let len = (bytes.len() as u64).max(4);
        let padded_len = (len + 3) & !3;
        let end = off + padded_len as usize;
        if self.data.len() < end {
            self.data.resize(end, 0);
        }
        (off as u64, padded_len)
    }

    fn finish(self, device: &wgpu::Device, label: &str, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        create_init_buffer(device, label, usage, &self.data)
    }
}

#[inline]
fn slice_binding(buffer: &wgpu::Buffer, offset: u64, size: u64) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer,
        offset,
        size: NonZeroU64::new(size),
    })
}

#[inline]
fn mask_bit_u32(mask_words: &[u32], pixel_idx: usize) -> bool {
    let w = pixel_idx >> 5;
    if w >= mask_words.len() {
        return false;
    }
    ((mask_words[w] >> (pixel_idx & 31)) & 1) != 0
}

#[inline]
fn frame_cur_subset_of_prev(cur: &PreparedGpuFrame, prev: &PreparedGpuFrame) -> bool {
    if prev.all_valid || cur.valid_count == 0 {
        return true;
    }
    if cur.all_valid {
        return prev.valid_count == cur.valid_count;
    }
    cur.mask_words
        .iter()
        .zip(prev.mask_words.iter())
        .all(|(&c, &p)| (c & !p) == 0)
}

#[inline]
fn frame_needs_seeds(
    f: &PreparedGpuFrame,
    prev: Option<&PreparedGpuFrame>,
    all_temporal: bool,
) -> bool {
    if all_temporal || f.valid_count == 0 || f.spec.height <= 1 {
        return false;
    }
    if !f.is_p_frame {
        return true;
    }
    let Some(prev) = prev else {
        return true;
    };
    let width = f.spec.width as usize;
    let mut seen_prev_nonempty = false;
    for (r, rm) in f.row_meta.iter().enumerate() {
        if rm.valid_count() == 0 {
            continue;
        }
        let row_resets = rm.is_temporal()
            && (prev.all_valid
                || mask_bit_u32(&prev.mask_words, r * width + rm.first_col as usize));
        if seen_prev_nonempty && !row_resets {
            return true;
        }
        seen_prev_nonempty = true;
    }
    false
}

#[derive(Clone, Copy)]
enum ReconstructKind {
    AllTemporalEven,
    IntraEven,
    PFrameEven,
    OddAtomic,
}

struct WaveDispatch {
    kind: ReconstructKind,
    bg: wgpu::BindGroup,
    wg: (u32, u32, u32),
}

struct UploadedWave {
    seeds_dispatches: Vec<(wgpu::BindGroup, u32)>,
    reconstruct_dispatches: Vec<WaveDispatch>,
}

struct DequantDispatch {
    bg: wgpu::BindGroup,
    wg: (u32, u32, u32),
}

#[derive(Clone, Copy)]
enum OutputCopySource {
    Bank0,
    Bank1,
    F32Out,
    DequantU16Out,
}

struct OutputCopy {
    src_kind: OutputCopySource,
    src_offset: u64,
    dst_frame_idx: usize,
}

struct UploadedBatch {
    _uniform_buf: wgpu::Buffer,
    _bp_blocks_buf: Option<wgpu::Buffer>,
    _bp_payload_buf: Option<wgpu::Buffer>,
    _masks_buf: Option<wgpu::Buffer>,
    _row_meta_buf: wgpu::Buffer,
    _residuals_buf: wgpu::Buffer,
    u16_bank: [wgpu::Buffer; 2],
    f32_out_buf: Option<wgpu::Buffer>,
    dequant_u16_buf: Option<wgpu::Buffer>,
    clear_u16_banks: bool,
    carry_from_prev_batch: Option<(usize, usize, u64)>,
    bp128_bg: Option<wgpu::BindGroup>,
    bp128_wg: (u32, u32),
    waves: Vec<UploadedWave>,
    dequant_dispatches: Vec<DequantDispatch>,
    output_copies: Vec<OutputCopy>,
    last_frame_u16_loc: (usize, u64),
    u16_frame_bytes: u64,
    out_frame_bytes: u64,
}

/// Pre-uploaded VRAM-resident sequence ready for zero-allocation single-submission GPU compute
/// dispatch via [`SdpGpuPipeline::dispatch_uploaded_sequence`] or
/// [`SdpGpuPipeline::encode_uploaded_sequence`].
///
/// All compressed PFOR payloads, block descriptors, zero-bitmasks, row metadata, and uniforms
/// are packed into coalesced GPU buffers with pre-built `wgpu::BindGroup`s. All BP128 blocks
/// across the batch unpack in a single compute dispatch, independent GOPs execute in parallel
/// waves inside a single `ComputePass`, and the sequence can be dispatched repeatedly without
/// re-uploading.
pub struct UploadedGpuSequence {
    spec: DepthSpec,
    format: GpuOutputFormat,
    status_buf: wgpu::Buffer,
    out_buffers: Vec<wgpu::Buffer>,
    batches: Vec<UploadedBatch>,
}

impl UploadedGpuSequence {
    /// Shared [`DepthSpec`] of every frame in this uploaded sequence.
    #[inline]
    pub const fn spec(&self) -> DepthSpec {
        self.spec
    }

    /// Output storage format of [`Self::output_buffers`].
    #[inline]
    pub const fn format(&self) -> GpuOutputFormat {
        self.format
    }

    /// Number of frames in this sequence.
    #[inline]
    pub fn frame_count(&self) -> usize {
        self.out_buffers.len()
    }

    /// Borrow the VRAM-resident decoded output buffers (one per frame).
    #[inline]
    pub fn output_buffers(&self) -> &[wgpu::Buffer] {
        &self.out_buffers
    }

    /// Borrow the 4-byte GPU status buffer (`atomic<u32>`; bit 0 set if any reconstructed
    /// sample fell outside `0..=65535`).
    #[inline]
    pub fn status_buffer(&self) -> &wgpu::Buffer {
        &self.status_buf
    }

    /// Synchronously inspect the GPU status flag written by the most recent dispatch of this
    /// sequence, returning `Err(GpuDecodeError::Depth(DepthError::CorruptStream(_)))` if any
    /// valid sample reconstructed outside `0..=65535`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn check_status(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(), GpuDecodeError> {
        check_status_buffer(device, queue, &self.status_buf)
    }

    /// Consume the uploaded sequence handle and return the decoded output buffers.
    #[inline]
    pub fn into_output_buffers(self) -> Vec<wgpu::Buffer> {
        self.out_buffers
    }
}

/// Reusable `wgpu` compute pipeline for decoding `SDP1` `SIMD_PFOR + HORIZ_DELTA` frames
/// directly into GPU-resident VRAM storage buffers and optionally unprojecting them into
/// 3D point clouds.
///
/// Requires WebGPU 1.0 baseline `max_storage_buffers_per_shader_stage >= 8`. All methods on
/// `&self` are stateless with respect to per-decode GPU status buffers and safe to invoke
/// concurrently without cross-call status races.
pub struct SdpGpuPipeline {
    bp128_bgl: wgpu::BindGroupLayout,
    bp128_pipeline: wgpu::ComputePipeline,
    horiz_bgl: wgpu::BindGroupLayout,
    seeds_pipeline: wgpu::ComputePipeline,
    reconstruct_all_temporal_even_pipeline: wgpu::ComputePipeline,
    reconstruct_intra_even_pipeline: wgpu::ComputePipeline,
    reconstruct_pframe_even_pipeline: wgpu::ComputePipeline,
    reconstruct_pipeline: wgpu::ComputePipeline,
    dequant_pipeline: wgpu::ComputePipeline,
    points_bgl: wgpu::BindGroupLayout,
    points_pipeline: wgpu::ComputePipeline,
    dummy_ro_u32_buf: wgpu::Buffer,
    dummy_ro_f32_buf: wgpu::Buffer,
    dummy_rw_meta_buf: wgpu::Buffer,
    dummy_rw_u32_buf: wgpu::Buffer,
    dummy_rw_f32_buf: wgpu::Buffer,
}

fn validate_pipeline_limits(limits: &wgpu::Limits) -> Result<(), GpuDecodeError> {
    if limits.max_storage_buffers_per_shader_stage < MIN_REQUIRED_STORAGE_BUFFERS {
        return Err(GpuDecodeError::InvalidInput(
            "device requires max_storage_buffers_per_shader_stage >= 8",
        ));
    }
    if limits.max_buffer_size < size_of::<HorizParams>() as u64 {
        return Err(GpuDecodeError::InvalidInput(
            "device max_buffer_size is too small for wave uniforms",
        ));
    }
    if (limits.max_uniform_buffer_binding_size as usize) < size_of::<HorizParams>() {
        return Err(GpuDecodeError::InvalidInput(
            "device max_uniform_buffer_binding_size is too small for wave uniforms",
        ));
    }
    Ok(())
}

#[inline]
fn wave_chunk_size(max_wg_dim: u32) -> usize {
    MAX_WAVE_FRAMES.min(max_wg_dim as usize).max(1)
}

impl SdpGpuPipeline {
    /// Compile the bundled WGSL compute shaders and create reusable compute pipelines.
    ///
    /// # Panics
    /// Panics if `device.limits().max_storage_buffers_per_shader_stage < 8` (below the
    /// WebGPU 1.0 baseline default). Use [`Self::try_new`] for fallible initialization.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::try_new(device).expect(
            "SdpGpuPipeline requires WebGPU baseline max_storage_buffers_per_shader_stage >= 8",
        )
    }

    /// Fallible version of [`Self::new`] that checks required device limits
    /// (`max_storage_buffers_per_shader_stage >= 8`) before creating bind group layouts
    /// and compute pipelines.
    pub fn try_new(device: &wgpu::Device) -> Result<Self, GpuDecodeError> {
        let limits = device.limits();
        validate_pipeline_limits(&limits)?;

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
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(4),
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
        let reconstruct_all_temporal_even_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("sdp-horiz-reconstruct-all-temporal-even"),
                layout: Some(&horiz_layout),
                module: &horiz_module,
                entry_point: Some("reconstruct_all_temporal_even"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let reconstruct_intra_even_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("sdp-horiz-reconstruct-intra-even"),
                layout: Some(&horiz_layout),
                module: &horiz_module,
                entry_point: Some("reconstruct_intra_even"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let reconstruct_pframe_even_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("sdp-horiz-reconstruct-pframe-even"),
                layout: Some(&horiz_layout),
                module: &horiz_module,
                entry_point: Some("reconstruct_pframe_even"),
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

        let points_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdp-depth-to-points-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<DepthToPointsParams>() as u64),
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
        let points_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sdp-depth-to-points-layout"),
            bind_group_layouts: &[&points_bgl],
            push_constant_ranges: &[],
        });
        let points_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdp-depth-to-points-shader"),
            source: wgpu::ShaderSource::Wgsl(DEPTH_TO_POINTS_WGSL.into()),
        });
        let points_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sdp-depth-to-points"),
            layout: Some(&points_layout),
            module: &points_module,
            entry_point: Some("depth_to_points"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let dummy_ro_u32_buf = create_init_buffer(
            device,
            "sdp-dummy-ro-u32",
            wgpu::BufferUsages::STORAGE,
            &0u32.to_le_bytes(),
        );
        let dummy_ro_f32_buf = create_init_buffer(
            device,
            "sdp-dummy-ro-f32",
            wgpu::BufferUsages::STORAGE,
            &0f32.to_le_bytes(),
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

        Ok(Self {
            bp128_bgl,
            bp128_pipeline,
            horiz_bgl,
            seeds_pipeline,
            reconstruct_all_temporal_even_pipeline,
            reconstruct_intra_even_pipeline,
            reconstruct_pframe_even_pipeline,
            reconstruct_pipeline,
            dequant_pipeline,
            points_bgl,
            points_pipeline,
            dummy_ro_u32_buf,
            dummy_ro_f32_buf,
            dummy_rw_meta_buf,
            dummy_rw_u32_buf,
            dummy_rw_f32_buf,
        })
    }

    #[inline]
    fn reconstruct_pipeline_for(&self, kind: ReconstructKind) -> &wgpu::ComputePipeline {
        match kind {
            ReconstructKind::AllTemporalEven => &self.reconstruct_all_temporal_even_pipeline,
            ReconstructKind::IntraEven => &self.reconstruct_intra_even_pipeline,
            ReconstructKind::PFrameEven => &self.reconstruct_pframe_even_pipeline,
            ReconstructKind::OddAtomic => &self.reconstruct_pipeline,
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
        status_buf: &wgpu::Buffer,
        apply_quant_step: u16,
        write_f32: bool,
    ) -> Result<(), GpuDecodeError> {
        let block_count = frame.blocks.len() as u32;
        let bp_dispatch = if block_count > 0 {
            let (wg_x, wg_y) = compute_dispatch_2d_checked(device, block_count)?;
            let blocks_bytes = bytemuck::cast_slice::<PforBlockDesc, u8>(&frame.blocks);
            let payload_bytes = bytemuck::cast_slice::<u32, u8>(&frame.payload_words);
            validate_storage_binding_size(device, (blocks_bytes.len() as u64).max(4))?;
            validate_storage_binding_size(device, (payload_bytes.len() as u64).max(4))?;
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
                blocks_bytes,
            );
            let payload_buf = create_init_buffer(
                device,
                "sdp-bp128-payload",
                wgpu::BufferUsages::STORAGE,
                payload_bytes,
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
            Some((bp_bg, wg_x, wg_y))
        } else {
            None
        };

        let even_width = (frame.spec.width & 1) == 0;
        let row_meta_bytes = bytemuck::cast_slice::<GpuRowMeta, u8>(&frame.row_meta);
        validate_storage_binding_size(device, (row_meta_bytes.len() as u64).max(4))?;

        // Odd frame widths share boundary `u32` words across adjacent rows via `atomicOr`.
        if !even_width {
            encoder.clear_buffer(out_u16_buf, 0, None);
        }

        let all_temporal = frame.is_p_frame
            && prev_all_valid
            && frame
                .row_meta
                .iter()
                .all(|rm| rm.is_temporal() || rm.valid_count() == 0);
        let run_seeds = !all_temporal && frame.valid_count > 0 && frame.spec.height > 1;

        let (recon_kind, (recon_wg_x, recon_wg_y)) = if !even_width {
            (
                ReconstructKind::OddAtomic,
                compute_dispatch_2d_checked(device, frame.spec.height)?,
            )
        } else if all_temporal && frame.all_valid {
            let words = (frame.packed_u16_words() as u32).div_ceil(256).max(1);
            (
                ReconstructKind::AllTemporalEven,
                compute_dispatch_2d_checked(device, words)?,
            )
        } else if !frame.is_p_frame {
            (
                ReconstructKind::IntraEven,
                compute_dispatch_2d_checked(device, frame.spec.height)?,
            )
        } else {
            (
                ReconstructKind::PFrameEven,
                compute_dispatch_2d_checked(device, frame.spec.height)?,
            )
        };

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
        if all_temporal {
            flags |= HORIZ_FLAG_ALL_TEMPORAL;
        }

        let mut wave_frames = [WaveFrameDesc::zeroed(); MAX_WAVE_FRAMES];
        wave_frames[0] = WaveFrameDesc {
            src_offsets: [0, 0, 0, 0],
            dst_offsets_and_flags: [0, 0, 0, flags],
        };
        let h_params = HorizParams {
            width: frame.spec.width,
            height: frame.spec.height,
            zero_value: frame.spec.zero_value as u32,
            frame_count: 1,
            quant_step: apply_quant_step as u32,
            unit_scale: (frame.spec.unit_scale_num as f64 / frame.spec.unit_scale_den as f64)
                as f32,
            unit_offset: frame.spec.unit_offset as f32,
            row_wg_x: recon_wg_x,
            frames: wave_frames,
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
            row_meta_bytes,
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
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: status_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sdp-single-frame-pass"),
            timestamp_writes: None,
        });
        if let Some((bp_bg, wg_x, wg_y)) = &bp_dispatch {
            pass.set_pipeline(&self.bp128_pipeline);
            pass.set_bind_group(0, bp_bg, &[]);
            pass.dispatch_workgroups(*wg_x, *wg_y, 1);
        }
        if run_seeds {
            pass.set_pipeline(&self.seeds_pipeline);
            pass.set_bind_group(0, &horiz_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        pass.set_pipeline(self.reconstruct_pipeline_for(recon_kind));
        pass.set_bind_group(0, &horiz_bg, &[]);
        pass.dispatch_workgroups(recon_wg_x, recon_wg_y, 1);
        Ok(())
    }

    /// Upload a prepared I+P frame sequence into coalesced VRAM buffers and pre-build all
    /// `wgpu::BindGroup`s for zero-allocation single-submission GPU compute dispatch.
    ///
    /// All BP128 blocks across the sequence (or per device-limit chunk) are batched into a
    /// single `bp128_unpack` dispatch, independent GOPs execute concurrently in dependency
    /// waves inside one `ComputePass`, and `compute_row_seeds` is skipped automatically on
    /// temporal P-frames whose first valid pixel per scanline resets temporally.
    pub fn upload_sequence(
        &self,
        device: &wgpu::Device,
        frames: &[PreparedGpuFrame],
        format: GpuOutputFormat,
    ) -> Result<UploadedGpuSequence, GpuDecodeError> {
        if frames.is_empty() {
            return Err(GpuDecodeError::InvalidInput(
                "cannot upload an empty frame sequence",
            ));
        }
        let first_spec = frames[0].spec;
        let pixel_count = first_spec.validate()?;
        let first_quant_step = frames[0].quant_step;
        if first_quant_step == 0 {
            return Err(GpuDecodeError::InvalidInput("quant_step must be nonzero"));
        }
        if frames[0].is_p_frame {
            return Err(GpuDecodeError::MissingReferenceFrame);
        }

        for f in frames {
            if f.spec != first_spec {
                return Err(GpuDecodeError::InvalidInput(
                    "all frames in a sequence must share identical DepthSpec",
                ));
            }
            if f.quant_step != first_quant_step {
                return Err(GpuDecodeError::InvalidInput(
                    "all frames in a sequence must share identical quant_step",
                ));
            }
            if f.row_meta.len() != first_spec.height as usize {
                return Err(GpuDecodeError::InvalidInput(
                    "row_meta length does not match frame height",
                ));
            }
            if f.valid_count as usize > pixel_count {
                return Err(GpuDecodeError::InvalidInput(
                    "valid_count exceeds frame pixel count",
                ));
            }
        }

        let limits = device.limits();
        let max_bind = (limits.max_storage_buffer_binding_size as u64)
            .min(limits.max_buffer_size)
            .min(u32::MAX as u64 - 4096);
        let align = (limits.min_uniform_buffer_offset_alignment as usize)
            .max(limits.min_storage_buffer_offset_alignment as usize)
            .max(256);

        let u16_words = frames[0].packed_u16_words();
        let u16_bytes = (u16_words as u64)
            .checked_mul(4)
            .ok_or(GpuDecodeError::InvalidInput("u16 buffer size overflow"))?;
        let f32_bytes = (pixel_count as u64)
            .checked_mul(4)
            .ok_or(GpuDecodeError::InvalidInput("f32 buffer size overflow"))?;
        validate_storage_binding_size(device, u16_bytes)?;
        if matches!(format, GpuOutputFormat::MetricF32) {
            validate_storage_binding_size(device, f32_bytes)?;
        }
        let out_frame_bytes = match format {
            GpuOutputFormat::PackedU16 => u16_bytes,
            GpuOutputFormat::MetricF32 => f32_bytes,
        };

        let even_width = (first_spec.width & 1) == 0;
        let has_dequant = first_quant_step > 1;
        let use_pingpong_u16 =
            even_width && matches!(format, GpuOutputFormat::MetricF32) && !has_dequant;

        let row_wg = compute_dispatch_2d_checked(device, first_spec.height)?;
        let mut word_wg_opt: Option<(u32, u32)> = None;
        let dequant_wg = if has_dequant {
            compute_dispatch_2d_checked(
                device,
                (u16_words as u32).div_ceil(DEQUANT_WG_SIZE).max(1),
            )?
        } else {
            (0, 0)
        };

        let max_wg_dim = limits
            .max_compute_workgroups_per_dimension
            .min(MAX_WG_PER_DIM);
        let max_wave_frames = wave_chunk_size(max_wg_dim);
        let max_blocks_dispatch = (max_wg_dim as u64) * (max_wg_dim as u64);

        let out_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let status_buf = create_empty_buffer(
            device,
            "sdp-seq-status",
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            4,
        );
        let mut out_buffers: Vec<wgpu::Buffer> = Vec::with_capacity(frames.len());
        for i in 0..frames.len() {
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

        let unit_scale =
            (first_spec.unit_scale_num as f64 / first_spec.unit_scale_den as f64) as f32;
        let unit_offset = first_spec.unit_offset as f32;

        // Partition sequence into batches guaranteed to fit within `device.limits()` storage
        // binding sizes and `u32` offsets (nearly always 1 single batch for <= ~250 frames).
        let mut batches: Vec<UploadedBatch> = Vec::new();
        let mut batch_start = 0usize;

        while batch_start < frames.len() {
            let carry_prev = batch_start > 0 && frames[batch_start].is_p_frame;
            let carry_mask_bytes = if carry_prev && !frames[batch_start - 1].all_valid {
                (frames[batch_start - 1].mask_words.len() as u64) * 4
            } else {
                0
            };

            let mut batch_end = batch_start;
            let mut sum_res_bytes = 0u64;
            let mut sum_blocks_count = 0u64;
            let mut sum_payload_bytes = 0u64;
            let mut sum_mask_bytes = carry_mask_bytes;
            let mut sum_row_meta_bytes = 0u64;
            let mut bank0_slots = 0u64;
            let mut bank1_slots = if carry_prev { 1u64 } else { 0u64 };
            let mut gop_count = 0u64;
            let mut cur_depth = 0usize;

            while batch_end < frames.len() {
                let f = &frames[batch_end];
                let local_idx = batch_end - batch_start;
                let (next_depth, next_gop_count) = if local_idx == 0 {
                    (0usize, 1u64)
                } else if f.is_p_frame {
                    (cur_depth + 1, gop_count)
                } else {
                    (0usize, gop_count + 1)
                };

                let add_res = (f.valid_count as u64) * 4;
                let add_blocks = f.blocks.len() as u64;
                let add_payload = (f.payload_words.len() as u64) * 4;
                let add_mask = if f.all_valid {
                    0
                } else {
                    (f.mask_words.len() as u64) * 4
                };
                let add_meta = (f.row_meta.len() as u64) * (size_of::<GpuRowMeta>() as u64);

                let (next_b0, next_b1) = if use_pingpong_u16 {
                    let b0 = next_gop_count;
                    let b1 = next_gop_count.max(u64::from(carry_prev));
                    (b0, b1)
                } else if (next_depth & 1) == 0 {
                    (bank0_slots + 1, bank1_slots)
                } else {
                    (bank0_slots, bank1_slots + 1)
                };

                let next_count = (local_idx + 1) as u64;
                let next_res = sum_res_bytes.saturating_add(add_res);
                let next_blocks = sum_blocks_count.saturating_add(add_blocks);
                let next_blocks_bytes =
                    next_blocks.saturating_mul(size_of::<PforBlockDesc>() as u64);
                let next_payload = sum_payload_bytes.saturating_add(add_payload);
                let next_mask = sum_mask_bytes.saturating_add(add_mask);
                let next_meta = sum_row_meta_bytes.saturating_add(add_meta);
                let next_b0_bytes = next_b0.saturating_mul(u16_bytes);
                let next_b1_bytes = next_b1.saturating_mul(u16_bytes);
                let next_f32_bytes = if matches!(format, GpuOutputFormat::MetricF32) {
                    next_count.saturating_mul(f32_bytes)
                } else {
                    0
                };
                let next_dq_bytes = if has_dequant && matches!(format, GpuOutputFormat::PackedU16) {
                    next_count.saturating_mul(u16_bytes)
                } else {
                    0
                };

                let fits = next_res <= max_bind
                    && next_blocks <= max_blocks_dispatch
                    && next_blocks <= u32::MAX as u64
                    && next_blocks_bytes <= max_bind
                    && next_payload <= max_bind
                    && next_mask <= max_bind
                    && next_meta <= max_bind
                    && next_b0_bytes <= max_bind
                    && next_b1_bytes <= max_bind
                    && next_f32_bytes <= max_bind
                    && next_dq_bytes <= max_bind;

                if !fits {
                    if batch_end == batch_start {
                        return Err(GpuDecodeError::InvalidInput(
                            "frame exceeds device max_storage_buffer_binding_size",
                        ));
                    }
                    break;
                }

                sum_res_bytes = next_res;
                sum_blocks_count = next_blocks;
                sum_payload_bytes = next_payload;
                sum_mask_bytes = next_mask;
                sum_row_meta_bytes = next_meta;
                bank0_slots = next_b0;
                bank1_slots = next_b1;
                gop_count = next_gop_count;
                cur_depth = next_depth;
                batch_end += 1;
            }

            let slice_frames = &frames[batch_start..batch_end];
            let batch_len = slice_frames.len();

            // 1. Concatenate all PFOR block descriptors, payloads, masks, and row metadata
            //    for this batch into coalesced buffers.
            let mut batch_blocks: Vec<PforBlockDesc> =
                Vec::with_capacity(sum_blocks_count as usize);
            let mut batch_payload_words: Vec<u32> =
                Vec::with_capacity((sum_payload_bytes / 4) as usize);
            let mut batch_mask_words: Vec<u32> = Vec::with_capacity((sum_mask_bytes / 4) as usize);
            let mut batch_row_meta: Vec<GpuRowMeta> =
                Vec::with_capacity((sum_row_meta_bytes / 16) as usize);

            let carry_prev_mask_base: u32 = if carry_prev && !frames[batch_start - 1].all_valid {
                let off = batch_mask_words.len() as u32;
                batch_mask_words.extend_from_slice(&frames[batch_start - 1].mask_words);
                off
            } else {
                0
            };

            struct LocalFrameInfo {
                global_idx: usize,
                depth: usize,
                bank: usize,
                u16_slot: usize,
                prev_u16_slot: usize,
                res_base: u32,
                cur_mask_base: u32,
                prev_mask_base: u32,
                row_meta_base: u32,
                flags: u32,
                all_temporal: bool,
                needs_seeds: bool,
            }

            let mut local_infos: Vec<LocalFrameInfo> = Vec::with_capacity(batch_len);
            let mut res_cursor: u32 = 0;
            let mut b0_alloc = 0usize;
            let mut b1_alloc = usize::from(carry_prev);
            let mut gop_idx = 0usize;
            let mut max_depth = 0usize;

            for (li, f) in slice_frames.iter().enumerate() {
                let global_idx = batch_start + li;
                let depth = if li == 0 {
                    0
                } else if f.is_p_frame {
                    local_infos[li - 1].depth + 1
                } else {
                    gop_idx += 1;
                    0
                };
                max_depth = max_depth.max(depth);
                let bank = depth & 1;

                let u16_slot = if use_pingpong_u16 {
                    gop_idx
                } else if bank == 0 {
                    let s = b0_alloc;
                    b0_alloc += 1;
                    s
                } else {
                    let s = b1_alloc;
                    b1_alloc += 1;
                    s
                };
                let prev_u16_slot = if li == 0 {
                    0 // carried-over prev frame resides in bank 1 slot 0 if `carry_prev`
                } else if f.is_p_frame {
                    local_infos[li - 1].u16_slot
                } else {
                    0
                };

                let payload_byte_base = (batch_payload_words.len() * 4) as u32;
                batch_payload_words.extend_from_slice(&f.payload_words);
                for &blk in &f.blocks {
                    batch_blocks.push(PforBlockDesc {
                        packed_byte_off: blk.packed_byte_off + payload_byte_base,
                        exc_idx_off: if blk.exc_count() > 0 {
                            blk.exc_idx_off + payload_byte_base
                        } else {
                            0
                        },
                        flags_and_counts: blk.flags_and_counts,
                        out_offset: blk.out_offset + res_cursor,
                    });
                }

                let cur_mask_base = if f.all_valid {
                    0
                } else {
                    let off = batch_mask_words.len() as u32;
                    batch_mask_words.extend_from_slice(&f.mask_words);
                    off
                };
                let prev_frame = if f.is_p_frame && global_idx > 0 {
                    Some(&frames[global_idx - 1])
                } else {
                    None
                };
                let prev_all_valid = prev_frame.is_none_or(|p| p.all_valid);
                let prev_mask_base = if !f.is_p_frame || prev_all_valid {
                    0
                } else if li == 0 {
                    carry_prev_mask_base
                } else {
                    local_infos[li - 1].cur_mask_base
                };

                let row_meta_base = batch_row_meta.len() as u32;
                batch_row_meta.extend_from_slice(&f.row_meta);

                let all_temporal = match prev_frame {
                    Some(prev) => {
                        frame_cur_subset_of_prev(f, prev)
                            && f.row_meta
                                .iter()
                                .all(|rm| rm.is_temporal() || rm.valid_count() == 0)
                    }
                    None => false,
                };
                let needs_seeds = frame_needs_seeds(f, prev_frame, all_temporal);
                let write_f32_direct = matches!(format, GpuOutputFormat::MetricF32) && !has_dequant;

                let mut h_flags = HORIZ_FLAG_WRITE_U16;
                if f.is_p_frame {
                    h_flags |= HORIZ_FLAG_IS_P_FRAME;
                }
                if f.all_valid {
                    h_flags |= HORIZ_FLAG_ALL_VALID;
                }
                if prev_all_valid {
                    h_flags |= HORIZ_FLAG_PREV_ALL_VALID;
                }
                if write_f32_direct {
                    h_flags |= HORIZ_FLAG_WRITE_F32;
                }
                if all_temporal {
                    h_flags |= HORIZ_FLAG_ALL_TEMPORAL;
                }

                local_infos.push(LocalFrameInfo {
                    global_idx,
                    depth,
                    bank,
                    u16_slot,
                    prev_u16_slot,
                    res_base: res_cursor,
                    cur_mask_base,
                    prev_mask_base,
                    row_meta_base,
                    flags: h_flags,
                    all_temporal,
                    needs_seeds,
                });
                res_cursor += f.valid_count;
            }

            // 2. Allocate batch storage buffers.
            let residuals_buf = create_empty_buffer(
                device,
                "sdp-batch-residuals",
                wgpu::BufferUsages::STORAGE,
                sum_res_bytes.max(4),
            );
            let bp_blocks_buf = if !batch_blocks.is_empty() {
                Some(create_init_buffer(
                    device,
                    "sdp-batch-bp128-blocks",
                    wgpu::BufferUsages::STORAGE,
                    bytemuck::cast_slice(&batch_blocks),
                ))
            } else {
                None
            };
            let bp_payload_buf = if !batch_blocks.is_empty() {
                Some(create_init_buffer(
                    device,
                    "sdp-batch-bp128-payload",
                    wgpu::BufferUsages::STORAGE,
                    bytemuck::cast_slice(&batch_payload_words),
                ))
            } else {
                None
            };
            let masks_buf = if !batch_mask_words.is_empty() {
                Some(create_init_buffer(
                    device,
                    "sdp-batch-masks",
                    wgpu::BufferUsages::STORAGE,
                    bytemuck::cast_slice(&batch_mask_words),
                ))
            } else {
                None
            };
            let row_meta_buf = create_init_buffer(
                device,
                "sdp-batch-row-meta",
                wgpu::BufferUsages::STORAGE,
                bytemuck::cast_slice(&batch_row_meta),
            );

            let bank0_bytes = (bank0_slots.max(1) * u16_bytes).max(4);
            let bank1_bytes = (bank1_slots.max(1) * u16_bytes).max(4);
            let u16_bank = [
                create_empty_buffer(device, "sdp-batch-u16-bank0", out_usage, bank0_bytes),
                create_empty_buffer(device, "sdp-batch-u16-bank1", out_usage, bank1_bytes),
            ];
            let f32_out_buf = if matches!(format, GpuOutputFormat::MetricF32) {
                Some(create_empty_buffer(
                    device,
                    "sdp-batch-f32-out",
                    out_usage,
                    (batch_len as u64 * f32_bytes).max(4),
                ))
            } else {
                None
            };
            let dequant_u16_buf = if has_dequant && matches!(format, GpuOutputFormat::PackedU16) {
                Some(create_empty_buffer(
                    device,
                    "sdp-batch-dequant-u16",
                    out_usage,
                    (batch_len as u64 * u16_bytes).max(4),
                ))
            } else {
                None
            };

            // 3. Build wave uniform descriptors packed into one `uniform_stage`.
            let mut uniform_stage = PackedStaging::new(align);

            let bp128_uniform = if !batch_blocks.is_empty() {
                let total_blks = batch_blocks.len() as u32;
                let (wg_x, wg_y) = compute_dispatch_2d_checked(device, total_blks)?;
                let p = Bp128Params {
                    block_count: total_blks,
                    dispatch_wg_x: wg_x,
                    _pad0: 0,
                    _pad1: 0,
                };
                Some((
                    uniform_stage.push_bytes(bytemuck::bytes_of(&p)),
                    (wg_x, wg_y),
                ))
            } else {
                None
            };

            // Group frames by dependency depth `0..=max_depth`.
            let mut depth_buckets: Vec<Vec<usize>> = vec![Vec::new(); max_depth + 1];
            for (li, info) in local_infos.iter().enumerate() {
                depth_buckets[info.depth].push(li);
            }

            struct PendingSeeds {
                uniform_slice: (u64, u64),
                bank: usize,
                count: u32,
            }
            struct PendingDequant {
                uniform_slice: (u64, u64),
                src_bank: usize,
                wg: (u32, u32, u32),
            }
            struct PendingWaveDispatch {
                kind: ReconstructKind,
                uniform_slice: (u64, u64),
                bank: usize,
                wg: (u32, u32, u32),
            }
            struct PendingWave {
                seeds: Vec<PendingSeeds>,
                recon: Vec<PendingWaveDispatch>,
            }
            let mut pending_waves: Vec<PendingWave> = Vec::with_capacity(depth_buckets.len());

            for (d, bucket) in depth_buckets.iter().enumerate() {
                if bucket.is_empty() {
                    continue;
                }
                let bank = d & 1;

                // Collect frames in this wave that need `compute_row_seeds`.
                let mut seed_frames: Vec<usize> = Vec::new();
                for &li in bucket {
                    if local_infos[li].needs_seeds {
                        seed_frames.push(li);
                    }
                }
                let mut pending_seeds = Vec::new();
                for chunk in seed_frames.chunks(max_wave_frames) {
                    let mut wf = [WaveFrameDesc::zeroed(); MAX_WAVE_FRAMES];
                    for (slot, &li) in chunk.iter().enumerate() {
                        let inf = &local_infos[li];
                        wf[slot] = WaveFrameDesc {
                            src_offsets: [
                                inf.res_base,
                                inf.cur_mask_base,
                                (inf.prev_u16_slot * u16_words) as u32,
                                inf.prev_mask_base,
                            ],
                            dst_offsets_and_flags: [
                                inf.row_meta_base,
                                (inf.u16_slot * u16_words) as u32,
                                if matches!(format, GpuOutputFormat::MetricF32) {
                                    (li * pixel_count) as u32
                                } else {
                                    0
                                },
                                inf.flags,
                            ],
                        };
                    }
                    let hp = HorizParams {
                        width: first_spec.width,
                        height: first_spec.height,
                        zero_value: first_spec.zero_value as u32,
                        frame_count: chunk.len() as u32,
                        quant_step: 1,
                        unit_scale,
                        unit_offset,
                        row_wg_x: row_wg.0,
                        frames: wf,
                    };
                    let sl = uniform_stage.push_bytes(bytemuck::bytes_of(&hp));
                    pending_seeds.push(PendingSeeds {
                        uniform_slice: sl,
                        bank,
                        count: chunk.len() as u32,
                    });
                }

                // Partition reconstruction sub-waves (clamped to device max_wg_dim).
                let mut pending_recon = Vec::new();
                for chunk in bucket.chunks(max_wave_frames) {
                    let kind = if !even_width {
                        ReconstructKind::OddAtomic
                    } else if chunk
                        .iter()
                        .all(|&li| local_infos[li].all_temporal && slice_frames[li].all_valid)
                    {
                        ReconstructKind::AllTemporalEven
                    } else if chunk.iter().all(|&li| !slice_frames[li].is_p_frame) {
                        ReconstructKind::IntraEven
                    } else {
                        ReconstructKind::PFrameEven
                    };
                    let (wg_x, wg_y) = match kind {
                        ReconstructKind::AllTemporalEven => {
                            if let Some(wg) = word_wg_opt {
                                wg
                            } else {
                                let wg = compute_dispatch_2d_checked(
                                    device,
                                    (u16_words as u32).div_ceil(256).max(1),
                                )?;
                                word_wg_opt = Some(wg);
                                wg
                            }
                        }
                        _ => row_wg,
                    };
                    let mut wf = [WaveFrameDesc::zeroed(); MAX_WAVE_FRAMES];
                    for (slot, &li) in chunk.iter().enumerate() {
                        let inf = &local_infos[li];
                        wf[slot] = WaveFrameDesc {
                            src_offsets: [
                                inf.res_base,
                                inf.cur_mask_base,
                                (inf.prev_u16_slot * u16_words) as u32,
                                inf.prev_mask_base,
                            ],
                            dst_offsets_and_flags: [
                                inf.row_meta_base,
                                (inf.u16_slot * u16_words) as u32,
                                if matches!(format, GpuOutputFormat::MetricF32) {
                                    (li * pixel_count) as u32
                                } else {
                                    0
                                },
                                inf.flags,
                            ],
                        };
                    }
                    let hp = HorizParams {
                        width: first_spec.width,
                        height: first_spec.height,
                        zero_value: first_spec.zero_value as u32,
                        frame_count: chunk.len() as u32,
                        quant_step: 1,
                        unit_scale,
                        unit_offset,
                        row_wg_x: wg_x,
                        frames: wf,
                    };
                    let sl = uniform_stage.push_bytes(bytemuck::bytes_of(&hp));
                    pending_recon.push(PendingWaveDispatch {
                        kind,
                        uniform_slice: sl,
                        bank,
                        wg: (wg_x, wg_y, chunk.len() as u32),
                    });
                }

                pending_waves.push(PendingWave {
                    seeds: pending_seeds,
                    recon: pending_recon,
                });
            }

            // Optional batched dequant_convert dispatches (grouped by source bank 0 / 1).
            let mut pending_dequant: Vec<PendingDequant> = Vec::new();
            if has_dequant {
                for src_bank in 0..2usize {
                    let bank_frames: Vec<usize> = local_infos
                        .iter()
                        .enumerate()
                        .filter_map(|(li, inf)| (inf.bank == src_bank).then_some(li))
                        .collect();
                    for chunk in bank_frames.chunks(max_wave_frames) {
                        let mut wf = [WaveFrameDesc::zeroed(); MAX_WAVE_FRAMES];
                        for (slot, &li) in chunk.iter().enumerate() {
                            let inf = &local_infos[li];
                            let mut dq_flags = 0u32;
                            if slice_frames[li].all_valid {
                                dq_flags |= HORIZ_FLAG_ALL_VALID;
                            }
                            match format {
                                GpuOutputFormat::PackedU16 => dq_flags |= HORIZ_FLAG_WRITE_U16,
                                GpuOutputFormat::MetricF32 => dq_flags |= HORIZ_FLAG_WRITE_F32,
                            }
                            wf[slot] = WaveFrameDesc {
                                src_offsets: [
                                    0,
                                    inf.cur_mask_base,
                                    (inf.u16_slot * u16_words) as u32,
                                    0,
                                ],
                                dst_offsets_and_flags: [
                                    0,
                                    (li * u16_words) as u32,
                                    (li * pixel_count) as u32,
                                    dq_flags,
                                ],
                            };
                        }
                        let dq_hp = HorizParams {
                            width: first_spec.width,
                            height: first_spec.height,
                            zero_value: first_spec.zero_value as u32,
                            frame_count: chunk.len() as u32,
                            quant_step: first_quant_step as u32,
                            unit_scale,
                            unit_offset,
                            row_wg_x: dequant_wg.0,
                            frames: wf,
                        };
                        let sl = uniform_stage.push_bytes(bytemuck::bytes_of(&dq_hp));
                        pending_dequant.push(PendingDequant {
                            uniform_slice: sl,
                            src_bank,
                            wg: (dequant_wg.0, dequant_wg.1, chunk.len() as u32),
                        });
                    }
                }
            }

            if uniform_stage.data.len() as u64 > limits.max_buffer_size {
                return Err(GpuDecodeError::InvalidInput(
                    "sequence uniform payload exceeds device max_buffer_size",
                ));
            }
            let uniform_buf =
                uniform_stage.finish(device, "sdp-batch-uniforms", wgpu::BufferUsages::UNIFORM);

            // 4. Create pre-built bind groups.
            let (bp128_bg, bp128_wg) = match (bp128_uniform, &bp_blocks_buf, &bp_payload_buf) {
                (Some(((po, ps), wg)), Some(blks), Some(pay)) => {
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("sdp-batch-bp128-bg"),
                        layout: &self.bp128_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: slice_binding(&uniform_buf, po, ps),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: blks.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: pay.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: residuals_buf.as_entire_binding(),
                            },
                        ],
                    });
                    (Some(bg), wg)
                }
                _ => (None, (0, 0)),
            };

            let mask_ref = masks_buf.as_ref().unwrap_or(&self.dummy_ro_u32_buf);
            let f32_recon_target = if matches!(format, GpuOutputFormat::MetricF32) && !has_dequant {
                f32_out_buf.as_ref().unwrap()
            } else {
                &self.dummy_rw_f32_buf
            };

            let make_horiz_bg = |label: &str, u_off: u64, u_sz: u64, dst_bank: usize| {
                let prev_bank = 1 - dst_bank;
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &self.horiz_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: slice_binding(&uniform_buf, u_off, u_sz),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: residuals_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: mask_ref.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: u16_bank[prev_bank].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: mask_ref.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: row_meta_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: u16_bank[dst_bank].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: f32_recon_target.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: status_buf.as_entire_binding(),
                        },
                    ],
                })
            };

            let mut waves = Vec::with_capacity(pending_waves.len());
            for pw in pending_waves {
                let mut seeds_dispatches = Vec::with_capacity(pw.seeds.len());
                for ps in pw.seeds {
                    let bg = make_horiz_bg(
                        "sdp-batch-seeds-bg",
                        ps.uniform_slice.0,
                        ps.uniform_slice.1,
                        ps.bank,
                    );
                    seeds_dispatches.push((bg, ps.count));
                }
                let mut reconstruct_dispatches = Vec::with_capacity(pw.recon.len());
                for pr in pw.recon {
                    let bg = make_horiz_bg(
                        "sdp-batch-recon-bg",
                        pr.uniform_slice.0,
                        pr.uniform_slice.1,
                        pr.bank,
                    );
                    reconstruct_dispatches.push(WaveDispatch {
                        kind: pr.kind,
                        bg,
                        wg: pr.wg,
                    });
                }
                waves.push(UploadedWave {
                    seeds_dispatches,
                    reconstruct_dispatches,
                });
            }

            let mut dequant_dispatches = Vec::with_capacity(pending_dequant.len());
            for pd in pending_dequant {
                let (uo, us) = pd.uniform_slice;
                let src_bank = pd.src_bank;
                let wg = pd.wg;
                let dq_u16_target = dequant_u16_buf.as_ref().unwrap_or(&self.dummy_rw_u32_buf);
                let dq_f32_target = if matches!(format, GpuOutputFormat::MetricF32) {
                    f32_out_buf.as_ref().unwrap()
                } else {
                    &self.dummy_rw_f32_buf
                };
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sdp-batch-dequant-bg"),
                    layout: &self.horiz_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: slice_binding(&uniform_buf, uo, us),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.dummy_ro_u32_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: mask_ref.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: u16_bank[src_bank].as_entire_binding(),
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
                            resource: dq_u16_target.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: dq_f32_target.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: status_buf.as_entire_binding(),
                        },
                    ],
                });
                dequant_dispatches.push(DequantDispatch { bg, wg });
            }

            let mut output_copies = Vec::with_capacity(batch_len);
            for (li, inf) in local_infos.iter().enumerate() {
                let (src_kind, src_offset) = match (format, has_dequant) {
                    (GpuOutputFormat::PackedU16, false) => (
                        if inf.bank == 0 {
                            OutputCopySource::Bank0
                        } else {
                            OutputCopySource::Bank1
                        },
                        inf.u16_slot as u64 * u16_bytes,
                    ),
                    (GpuOutputFormat::MetricF32, _) => {
                        (OutputCopySource::F32Out, li as u64 * f32_bytes)
                    }
                    (GpuOutputFormat::PackedU16, true) => {
                        (OutputCopySource::DequantU16Out, li as u64 * u16_bytes)
                    }
                };
                output_copies.push(OutputCopy {
                    src_kind,
                    src_offset,
                    dst_frame_idx: inf.global_idx,
                });
            }

            let last_inf = local_infos.last().unwrap();
            let last_frame_u16_loc = (last_inf.bank, last_inf.u16_slot as u64 * u16_bytes);
            let carry_from_prev_batch = if carry_prev {
                let prev_idx = batches.len() - 1;
                let (pb, poff) = batches[prev_idx].last_frame_u16_loc;
                Some((prev_idx, pb, poff))
            } else {
                None
            };

            batches.push(UploadedBatch {
                _uniform_buf: uniform_buf,
                _bp_blocks_buf: bp_blocks_buf,
                _bp_payload_buf: bp_payload_buf,
                _masks_buf: masks_buf,
                _row_meta_buf: row_meta_buf,
                _residuals_buf: residuals_buf,
                u16_bank,
                f32_out_buf,
                dequant_u16_buf,
                clear_u16_banks: !even_width,
                carry_from_prev_batch,
                bp128_bg,
                bp128_wg,
                waves,
                dequant_dispatches,
                output_copies,
                last_frame_u16_loc,
                u16_frame_bytes: u16_bytes,
                out_frame_bytes,
            });

            batch_start = batch_end;
        }

        Ok(UploadedGpuSequence {
            spec: first_spec,
            format,
            status_buf,
            out_buffers,
            batches,
        })
    }

    /// Encode all chained I+P compute passes for an [`UploadedGpuSequence`] into `encoder`
    /// with zero buffer allocations or host-to-device uploads.
    pub fn encode_uploaded_sequence(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        seq: &UploadedGpuSequence,
    ) {
        encoder.clear_buffer(&seq.status_buf, 0, None);
        for batch in &seq.batches {
            if batch.clear_u16_banks {
                encoder.clear_buffer(&batch.u16_bank[0], 0, None);
                encoder.clear_buffer(&batch.u16_bank[1], 0, None);
            }
            if let Some((prev_batch_idx, prev_bank, prev_off)) = batch.carry_from_prev_batch {
                encoder.copy_buffer_to_buffer(
                    &seq.batches[prev_batch_idx].u16_bank[prev_bank],
                    prev_off,
                    &batch.u16_bank[1],
                    0,
                    batch.u16_frame_bytes,
                );
            }

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sdp-batch-compute-pass"),
                    timestamp_writes: None,
                });
                if let Some(bp_bg) = &batch.bp128_bg {
                    pass.set_pipeline(&self.bp128_pipeline);
                    pass.set_bind_group(0, bp_bg, &[]);
                    pass.dispatch_workgroups(batch.bp128_wg.0, batch.bp128_wg.1, 1);
                }

                for wave in &batch.waves {
                    for (seeds_bg, count) in &wave.seeds_dispatches {
                        pass.set_pipeline(&self.seeds_pipeline);
                        pass.set_bind_group(0, seeds_bg, &[]);
                        pass.dispatch_workgroups(*count, 1, 1);
                    }
                    for recon in &wave.reconstruct_dispatches {
                        pass.set_pipeline(self.reconstruct_pipeline_for(recon.kind));
                        pass.set_bind_group(0, &recon.bg, &[]);
                        pass.dispatch_workgroups(recon.wg.0, recon.wg.1, recon.wg.2);
                    }
                }

                for dq in &batch.dequant_dispatches {
                    pass.set_pipeline(&self.dequant_pipeline);
                    pass.set_bind_group(0, &dq.bg, &[]);
                    pass.dispatch_workgroups(dq.wg.0, dq.wg.1, dq.wg.2);
                }
            }

            for cp in &batch.output_copies {
                let src = match cp.src_kind {
                    OutputCopySource::Bank0 => &batch.u16_bank[0],
                    OutputCopySource::Bank1 => &batch.u16_bank[1],
                    OutputCopySource::F32Out => batch.f32_out_buf.as_ref().unwrap(),
                    OutputCopySource::DequantU16Out => batch.dequant_u16_buf.as_ref().unwrap(),
                };
                encoder.copy_buffer_to_buffer(
                    src,
                    cp.src_offset,
                    &seq.out_buffers[cp.dst_frame_idx],
                    0,
                    batch.out_frame_bytes,
                );
            }
        }
    }

    /// Submit a single GPU command buffer executing every chained I+P frame of an
    /// [`UploadedGpuSequence`] in VRAM with zero host allocations or staging readbacks.
    pub fn dispatch_uploaded_sequence(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        seq: &UploadedGpuSequence,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdp-dispatch-uploaded-sequence"),
        });
        self.encode_uploaded_sequence(&mut encoder, seq);
        queue.submit(Some(encoder.finish()));
    }

    /// Encode a direct-to-VRAM 3D point-cloud unprojection pass (`depth_to_points.wgsl`) into
    /// `encoder`, writing `width * height` packed `vec4<f32>` XYZ+valid points into `out_points`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_unproject_to_points(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth_buffer: &wgpu::Buffer,
        input_format: GpuOutputFormat,
        width: u32,
        height: u32,
        intrinsics: &PinholeIntrinsics,
        out_points: &wgpu::Buffer,
    ) -> Result<(), GpuDecodeError> {
        let pixel_count = validate_unproject_dims(width, height)?;
        intrinsics.validate()?;

        let in_bytes = match input_format {
            GpuOutputFormat::PackedU16 => pixel_count
                .div_ceil(2)
                .checked_mul(4)
                .ok_or(GpuDecodeError::InvalidInput("depth buffer size overflow"))?,
            GpuOutputFormat::MetricF32 => pixel_count
                .checked_mul(4)
                .ok_or(GpuDecodeError::InvalidInput("depth buffer size overflow"))?,
        };
        let out_bytes = pixel_count
            .checked_mul(16)
            .ok_or(GpuDecodeError::InvalidInput("point buffer size overflow"))?;

        validate_storage_binding_size(device, in_bytes)?;
        validate_storage_binding_size(device, out_bytes)?;
        if !depth_buffer.usage().contains(wgpu::BufferUsages::STORAGE) {
            return Err(GpuDecodeError::InvalidInput(
                "depth_buffer must have BufferUsages::STORAGE",
            ));
        }
        if !out_points.usage().contains(wgpu::BufferUsages::STORAGE) {
            return Err(GpuDecodeError::InvalidInput(
                "out_points must have BufferUsages::STORAGE",
            ));
        }
        if depth_buffer.size() < in_bytes {
            return Err(GpuDecodeError::InvalidInput(
                "depth_buffer is smaller than required for width x height",
            ));
        }
        if out_points.size() < out_bytes {
            return Err(GpuDecodeError::InvalidInput(
                "out_points is smaller than width * height * 16 bytes",
            ));
        }

        let max_dim = device
            .limits()
            .max_compute_workgroups_per_dimension
            .min(MAX_WG_PER_DIM);
        let row_wg_x = width.div_ceil(POINTS_WG_SIZE).max(1);
        let (use_2d_rows, wg_x, wg_y) = if row_wg_x <= max_dim && height <= max_dim {
            (true, row_wg_x, height)
        } else {
            let total_wg = (pixel_count as u32).div_ceil(POINTS_WG_SIZE).max(1);
            let (x, y) = compute_dispatch_2d_checked(device, total_wg)?;
            (false, x, y)
        };

        let mut flags = match input_format {
            GpuOutputFormat::PackedU16 => 0u32,
            GpuOutputFormat::MetricF32 => POINTS_FLAG_INPUT_F32,
        };
        if use_2d_rows {
            flags |= POINTS_FLAG_DISPATCH_2D_ROWS;
        }
        let params = DepthToPointsParams {
            width,
            height,
            zero_value: intrinsics.zero_value as u32,
            flags,
            fx: intrinsics.fx,
            fy: intrinsics.fy,
            cx: intrinsics.cx,
            cy: intrinsics.cy,
            unit_scale_num: intrinsics.unit_scale_num as f32,
            unit_scale_den: intrinsics.unit_scale_den as f32,
            unit_offset: intrinsics.unit_offset as f32,
            _pad0: 0,
        };
        let params_buf = create_init_buffer(
            device,
            "sdp-depth-to-points-params",
            wgpu::BufferUsages::UNIFORM,
            bytemuck::bytes_of(&params),
        );
        let (u16_res, f32_res) = match input_format {
            GpuOutputFormat::PackedU16 => (
                slice_binding(depth_buffer, 0, in_bytes),
                self.dummy_ro_f32_buf.as_entire_binding(),
            ),
            GpuOutputFormat::MetricF32 => (
                self.dummy_ro_u32_buf.as_entire_binding(),
                slice_binding(depth_buffer, 0, in_bytes),
            ),
        };
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdp-depth-to-points-bg"),
            layout: &self.points_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: u16_res,
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: f32_res,
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: slice_binding(out_points, 0, out_bytes),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sdp-depth-to-points-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.points_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(())
    }

    /// Unproject a GPU-resident decoded depth buffer (`PackedU16` or `MetricF32`) directly into
    /// a VRAM `array<vec4<f32>>` XYZ+valid point-cloud buffer (`width * height * 16` bytes)
    /// with zero CPU readback.
    #[allow(clippy::too_many_arguments)]
    pub fn unproject_to_points(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        depth_buffer: &wgpu::Buffer,
        input_format: GpuOutputFormat,
        width: u32,
        height: u32,
        intrinsics: &PinholeIntrinsics,
    ) -> Result<wgpu::Buffer, GpuDecodeError> {
        let pixel_count = validate_unproject_dims(width, height)?;
        intrinsics.validate()?;
        let out_bytes = pixel_count
            .checked_mul(16)
            .ok_or(GpuDecodeError::InvalidInput("point buffer size overflow"))?;
        validate_storage_binding_size(device, out_bytes)?;
        let out_points = create_empty_buffer(
            device,
            "sdp-out-points-vec4",
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            out_bytes,
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdp-unproject-to-points"),
        });
        self.encode_unproject_to_points(
            device,
            &mut encoder,
            depth_buffer,
            input_format,
            width,
            height,
            intrinsics,
            &out_points,
        )?;
        queue.submit(Some(encoder.finish()));
        Ok(out_points)
    }

    /// Decode a single prepared I-frame directly into a GPU storage `wgpu::Buffer` with zero CPU
    /// readback.
    ///
    /// Returned buffer usage includes `STORAGE | COPY_SRC | COPY_DST` for direct consumption
    /// by visualization or perception shaders. Use [`Self::decode_to_u16_checked`] or
    /// [`Self::upload_sequence`] + [`UploadedGpuSequence::check_status`] when host-side
    /// out-of-range sample verification is required.
    pub fn decode_to_buffer(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &PreparedGpuFrame,
        format: GpuOutputFormat,
    ) -> Result<wgpu::Buffer, GpuDecodeError> {
        let pixel_count = frame.spec.validate()?;
        if frame.quant_step == 0 {
            return Err(GpuDecodeError::InvalidInput("quant_step must be nonzero"));
        }
        if frame.is_p_frame {
            return Err(GpuDecodeError::MissingReferenceFrame);
        }
        if frame.row_meta.len() != frame.spec.height as usize {
            return Err(GpuDecodeError::InvalidInput(
                "row_meta length does not match frame height",
            ));
        }
        if frame.valid_count as usize > pixel_count {
            return Err(GpuDecodeError::InvalidInput(
                "valid_count exceeds frame pixel count",
            ));
        }

        let u16_bytes = (frame.packed_u16_words() as u64)
            .checked_mul(4)
            .ok_or(GpuDecodeError::InvalidInput("u16 buffer size overflow"))?;
        let f32_bytes = (pixel_count as u64)
            .checked_mul(4)
            .ok_or(GpuDecodeError::InvalidInput("f32 buffer size overflow"))?;
        let res_bytes = (frame.valid_count as u64)
            .checked_mul(4)
            .ok_or(GpuDecodeError::InvalidInput(
                "residuals buffer size overflow",
            ))?
            .max(4);
        validate_storage_binding_size(device, u16_bytes)?;
        if matches!(format, GpuOutputFormat::MetricF32) {
            validate_storage_binding_size(device, f32_bytes)?;
        }
        validate_storage_binding_size(device, res_bytes)?;
        if !frame.all_valid {
            let mask_bytes = (frame.mask_words.len() as u64)
                .checked_mul(4)
                .ok_or(GpuDecodeError::InvalidInput("mask buffer size overflow"))?
                .max(4);
            validate_storage_binding_size(device, mask_bytes)?;
        }

        let out_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;

        let residuals_buf = create_empty_buffer(
            device,
            "sdp-residuals",
            wgpu::BufferUsages::STORAGE,
            res_bytes,
        );
        let status_buf = create_empty_buffer(
            device,
            "sdp-frame-status",
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            4,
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
            GpuOutputFormat::MetricF32 => Some(create_empty_buffer(
                device,
                "sdp-out-f32",
                out_usage,
                f32_bytes,
            )),
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdp-decode-single-frame"),
        });
        encoder.clear_buffer(&status_buf, 0, None);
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
            &status_buf,
            frame.quant_step,
            matches!(format, GpuOutputFormat::MetricF32),
        )?;
        queue.submit(Some(encoder.finish()));

        Ok(match format {
            GpuOutputFormat::PackedU16 => out_u16_buf,
            GpuOutputFormat::MetricF32 => out_f32_buf.unwrap(),
        })
    }

    /// Decode a single prepared I-frame on GPU, check its dedicated per-call GPU out-of-range
    /// status flag, and read back the decoded `Vec<u16>` in a single GPU submission.
    ///
    /// Returns `Err(GpuDecodeError::Depth(DepthError::CorruptStream(_)))` if any valid pixel
    /// reconstructed outside `0..=65535`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_to_u16_checked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &PreparedGpuFrame,
    ) -> Result<Vec<u16>, GpuDecodeError> {
        let pixel_count = frame.spec.validate()?;
        if frame.quant_step == 0 {
            return Err(GpuDecodeError::InvalidInput("quant_step must be nonzero"));
        }
        if frame.is_p_frame {
            return Err(GpuDecodeError::MissingReferenceFrame);
        }
        if frame.row_meta.len() != frame.spec.height as usize {
            return Err(GpuDecodeError::InvalidInput(
                "row_meta length does not match frame height",
            ));
        }
        if frame.valid_count as usize > pixel_count {
            return Err(GpuDecodeError::InvalidInput(
                "valid_count exceeds frame pixel count",
            ));
        }

        let u16_bytes = (pixel_count as u64)
            .div_ceil(2)
            .checked_mul(4)
            .ok_or(GpuDecodeError::InvalidInput("u16 buffer size overflow"))?;
        let res_bytes = (frame.valid_count as u64)
            .checked_mul(4)
            .ok_or(GpuDecodeError::InvalidInput(
                "residuals buffer size overflow",
            ))?
            .max(4);
        validate_storage_binding_size(device, u16_bytes)?;
        validate_storage_binding_size(device, res_bytes)?;
        if !frame.all_valid {
            let mask_bytes = (frame.mask_words.len() as u64)
                .checked_mul(4)
                .ok_or(GpuDecodeError::InvalidInput("mask buffer size overflow"))?
                .max(4);
            validate_storage_binding_size(device, mask_bytes)?;
        }

        let out_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let residuals_buf = create_empty_buffer(
            device,
            "sdp-checked-residuals",
            wgpu::BufferUsages::STORAGE,
            res_bytes,
        );
        let status_buf = create_empty_buffer(
            device,
            "sdp-checked-status",
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            4,
        );
        let cur_mask_buf = if frame.all_valid {
            None
        } else {
            Some(create_init_buffer(
                device,
                "sdp-checked-cur-mask",
                wgpu::BufferUsages::STORAGE,
                bytemuck::cast_slice(&frame.mask_words),
            ))
        };
        let out_u16_buf = create_empty_buffer(device, "sdp-checked-out-u16", out_usage, u16_bytes);
        let staging_u16 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdp-checked-staging-u16"),
            size: u16_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_status = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdp-checked-staging-status"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdp-decode-single-checked"),
        });
        encoder.clear_buffer(&status_buf, 0, None);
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
            &self.dummy_rw_f32_buf,
            &status_buf,
            frame.quant_step,
            false,
        )?;
        encoder.copy_buffer_to_buffer(&out_u16_buf, 0, &staging_u16, 0, u16_bytes);
        encoder.copy_buffer_to_buffer(&status_buf, 0, &staging_status, 0, 4);
        queue.submit(Some(encoder.finish()));

        let status_slice = staging_status.slice(..);
        let data_slice = staging_u16.slice(..);
        let (st_tx, st_rx) = std::sync::mpsc::channel();
        let (dt_tx, dt_rx) = std::sync::mpsc::channel();
        status_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = st_tx.send(res);
        });
        data_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = dt_tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        st_rx
            .recv()
            .map_err(|_| GpuDecodeError::ReadbackFailed("status staging map callback dropped"))?
            .map_err(|_| GpuDecodeError::ReadbackFailed("status staging buffer map failed"))?;
        dt_rx
            .recv()
            .map_err(|_| GpuDecodeError::ReadbackFailed("u16 staging map callback dropped"))?
            .map_err(|_| GpuDecodeError::ReadbackFailed("u16 staging buffer map failed"))?;

        let st_bytes = status_slice.get_mapped_range();
        let status_flags = u32::from_le_bytes([st_bytes[0], st_bytes[1], st_bytes[2], st_bytes[3]]);
        drop(st_bytes);
        staging_status.unmap();
        if (status_flags & STATUS_FLAG_OOR) != 0 {
            staging_u16.unmap();
            return Err(GpuDecodeError::Depth(DepthError::CorruptStream(
                "reconstructed sample out of u16 range",
            )));
        }

        let data = data_slice.get_mapped_range();
        let mut out = Vec::with_capacity(pixel_count);
        for chunk in data.chunks_exact(2).take(pixel_count) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        drop(data);
        staging_u16.unmap();
        Ok(out)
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
        let uploaded = self.upload_sequence(device, frames, format)?;
        self.dispatch_uploaded_sequence(device, queue, &uploaded);
        Ok(uploaded.into_output_buffers())
    }

    /// Decode a prepared I+P sequence on GPU, check its dedicated per-sequence GPU out-of-range
    /// status flag, and read back every frame's `Vec<u16>` in a single GPU submission.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_sequence_to_u16_checked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frames: &[PreparedGpuFrame],
    ) -> Result<Vec<Vec<u16>>, GpuDecodeError> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let pixel_count = frames[0].spec.validate()?;
        let frame_bytes =
            (pixel_count as u64)
                .div_ceil(2)
                .checked_mul(4)
                .ok_or(GpuDecodeError::InvalidInput(
                    "batched readback frame size overflow",
                ))?;
        let total_bytes =
            frame_bytes
                .checked_mul(frames.len() as u64)
                .ok_or(GpuDecodeError::InvalidInput(
                    "batched readback size overflow",
                ))?;
        if total_bytes > device.limits().max_buffer_size {
            return Err(GpuDecodeError::InvalidInput(
                "batched readback exceeds device max_buffer_size",
            ));
        }

        let uploaded = self.upload_sequence(device, frames, GpuOutputFormat::PackedU16)?;
        let staging_u16 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdp-checked-seq-staging-u16"),
            size: total_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_status = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdp-checked-seq-staging-status"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sdp-decode-sequence-checked"),
        });
        self.encode_uploaded_sequence(&mut encoder, &uploaded);
        for (i, buf) in uploaded.out_buffers.iter().enumerate() {
            encoder.copy_buffer_to_buffer(
                buf,
                0,
                &staging_u16,
                i as u64 * frame_bytes,
                frame_bytes,
            );
        }
        encoder.copy_buffer_to_buffer(&uploaded.status_buf, 0, &staging_status, 0, 4);
        queue.submit(Some(encoder.finish()));

        let status_slice = staging_status.slice(..);
        let data_slice = staging_u16.slice(..);
        let (st_tx, st_rx) = std::sync::mpsc::channel();
        let (dt_tx, dt_rx) = std::sync::mpsc::channel();
        status_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = st_tx.send(res);
        });
        data_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = dt_tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        st_rx
            .recv()
            .map_err(|_| GpuDecodeError::ReadbackFailed("status staging map callback dropped"))?
            .map_err(|_| GpuDecodeError::ReadbackFailed("status staging buffer map failed"))?;
        dt_rx
            .recv()
            .map_err(|_| GpuDecodeError::ReadbackFailed("u16 staging map callback dropped"))?
            .map_err(|_| GpuDecodeError::ReadbackFailed("u16 staging buffer map failed"))?;

        let st_bytes = status_slice.get_mapped_range();
        let status_flags = u32::from_le_bytes([st_bytes[0], st_bytes[1], st_bytes[2], st_bytes[3]]);
        drop(st_bytes);
        staging_status.unmap();
        if (status_flags & STATUS_FLAG_OOR) != 0 {
            staging_u16.unmap();
            return Err(GpuDecodeError::Depth(DepthError::CorruptStream(
                "reconstructed sample out of u16 range",
            )));
        }

        let data = data_slice.get_mapped_range();
        let stride = frame_bytes as usize;
        let mut out_frames = Vec::with_capacity(frames.len());
        for i in 0..frames.len() {
            let slice_bytes = &data[i * stride..(i + 1) * stride];
            let mut out = Vec::with_capacity(pixel_count);
            for chunk in slice_bytes.chunks_exact(2).take(pixel_count) {
                out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            out_frames.push(out);
        }
        drop(data);
        staging_u16.unmap();
        Ok(out_frames)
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

/// Read back a 4-byte GPU status buffer and fail with `DepthError::CorruptStream` if bit 0
/// (`STATUS_FLAG_OOR`) is set.
#[cfg(not(target_arch = "wasm32"))]
pub fn check_status_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    status_buf: &wgpu::Buffer,
) -> Result<(), GpuDecodeError> {
    if status_buf.size() < 4 || !status_buf.usage().contains(wgpu::BufferUsages::COPY_SRC) {
        return Err(GpuDecodeError::InvalidInput(
            "status buffer must be >= 4 bytes with BufferUsages::COPY_SRC",
        ));
    }
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdp-readback-status"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sdp-copy-status-readback"),
    });
    encoder.copy_buffer_to_buffer(status_buf, 0, &staging, 0, 4);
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
    let flags = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    drop(data);
    staging.unmap();

    if (flags & STATUS_FLAG_OOR) != 0 {
        return Err(GpuDecodeError::Depth(DepthError::CorruptStream(
            "reconstructed sample out of u16 range",
        )));
    }
    Ok(())
}

/// Synchronously read back a packed `u16` GPU buffer (`array<u32>`) into a host `Vec<u16>`.
#[cfg(not(target_arch = "wasm32"))]
pub fn readback_u16_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    pixel_count: usize,
) -> Result<Vec<u16>, GpuDecodeError> {
    let words = (pixel_count as u64).div_ceil(2);
    let byte_len = words.checked_mul(4).ok_or(GpuDecodeError::InvalidInput(
        "readback u16 byte length overflow",
    ))?;
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    if byte_len > buffer.size() || !buffer.usage().contains(wgpu::BufferUsages::COPY_SRC) {
        return Err(GpuDecodeError::InvalidInput(
            "source buffer too small or missing BufferUsages::COPY_SRC",
        ));
    }
    if byte_len > device.limits().max_buffer_size {
        return Err(GpuDecodeError::InvalidInput(
            "readback buffer exceeds device max_buffer_size",
        ));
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

/// Synchronously read back a batch of packed `u16` GPU buffers in a single copy submission and
/// a single staging map (avoiding per-frame GPU sync fence overhead).
#[cfg(not(target_arch = "wasm32"))]
pub fn readback_u16_buffers(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffers: &[wgpu::Buffer],
    pixel_count_per_frame: usize,
) -> Result<Vec<Vec<u16>>, GpuDecodeError> {
    if buffers.is_empty() {
        return Ok(Vec::new());
    }
    let words = (pixel_count_per_frame as u64).div_ceil(2);
    let frame_bytes = words.checked_mul(4).ok_or(GpuDecodeError::InvalidInput(
        "batched readback frame size overflow",
    ))?;
    if frame_bytes == 0 {
        return Ok(vec![Vec::new(); buffers.len()]);
    }
    let total_bytes =
        frame_bytes
            .checked_mul(buffers.len() as u64)
            .ok_or(GpuDecodeError::InvalidInput(
                "batched readback size overflow",
            ))?;
    if total_bytes > device.limits().max_buffer_size {
        return Err(GpuDecodeError::InvalidInput(
            "batched readback exceeds device max_buffer_size",
        ));
    }
    for buf in buffers {
        if frame_bytes > buf.size() || !buf.usage().contains(wgpu::BufferUsages::COPY_SRC) {
            return Err(GpuDecodeError::InvalidInput(
                "source buffer too small or missing BufferUsages::COPY_SRC",
            ));
        }
    }
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdp-readback-u16-batch"),
        size: total_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sdp-copy-u16-batch-readback"),
    });
    for (i, buf) in buffers.iter().enumerate() {
        encoder.copy_buffer_to_buffer(buf, 0, &staging, i as u64 * frame_bytes, frame_bytes);
    }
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
    let stride = frame_bytes as usize;
    let mut frames = Vec::with_capacity(buffers.len());
    for i in 0..buffers.len() {
        let slice_bytes = &data[i * stride..(i + 1) * stride];
        let mut out = Vec::with_capacity(pixel_count_per_frame);
        for chunk in slice_bytes.chunks_exact(2).take(pixel_count_per_frame) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        frames.push(out);
    }
    drop(data);
    staging.unmap();
    Ok(frames)
}

/// Synchronously read back a metric `f32` GPU buffer (`array<f32>`) into a host `Vec<f32>`.
#[cfg(not(target_arch = "wasm32"))]
pub fn readback_f32_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    pixel_count: usize,
) -> Result<Vec<f32>, GpuDecodeError> {
    let byte_len = (pixel_count as u64)
        .checked_mul(4)
        .ok_or(GpuDecodeError::InvalidInput(
            "readback f32 byte length overflow",
        ))?;
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    if byte_len > buffer.size() || !buffer.usage().contains(wgpu::BufferUsages::COPY_SRC) {
        return Err(GpuDecodeError::InvalidInput(
            "source buffer too small or missing BufferUsages::COPY_SRC",
        ));
    }
    if byte_len > device.limits().max_buffer_size {
        return Err(GpuDecodeError::InvalidInput(
            "readback buffer exceeds device max_buffer_size",
        ));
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

/// Synchronously read back a 3D point-cloud GPU buffer (`array<vec4<f32>>`, XYZ+valid)
/// into a host `Vec<[f32; 4]>`.
#[cfg(not(target_arch = "wasm32"))]
pub fn readback_points_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    pixel_count: usize,
) -> Result<Vec<[f32; 4]>, GpuDecodeError> {
    let byte_len = (pixel_count as u64)
        .checked_mul(16)
        .ok_or(GpuDecodeError::InvalidInput(
            "readback points byte length overflow",
        ))?;
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    if byte_len > buffer.size() || !buffer.usage().contains(wgpu::BufferUsages::COPY_SRC) {
        return Err(GpuDecodeError::InvalidInput(
            "source buffer too small or missing BufferUsages::COPY_SRC",
        ));
    }
    if byte_len > device.limits().max_buffer_size {
        return Err(GpuDecodeError::InvalidInput(
            "readback buffer exceeds device max_buffer_size",
        ));
    }
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdp-readback-points"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("sdp-copy-points-readback"),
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
    for chunk in data.chunks_exact(16).take(pixel_count) {
        out.push([
            f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
            f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
        ]);
    }
    drop(data);
    staging.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinhole_intrinsics_orientation_landmarks_and_validation() {
        let spec = DepthSpec::new(640, 480);
        let intr = PinholeIntrinsics::from_depth_spec(&spec, 500.0, 500.0, 320.0, 240.0);
        assert!(intr.validate().is_ok());

        // Asymmetric orientation landmarks (+X right, +Y down, +Z forward, SI metres):
        let tl = intr.unproject_u16_pixel(0, 0, 2000);
        assert_eq!(tl, [-1.28, -0.96, 2.0, 1.0]);

        let tr = intr.unproject_u16_pixel(639, 0, 3000);
        assert!((tr[0] - 1.914).abs() < 1e-6 && tr[0] > 0.0);
        assert!((tr[1] + 1.44).abs() < 1e-6 && tr[1] < 0.0);
        assert_eq!(tr[2], 3.0);
        assert_eq!(tr[3], 1.0);

        let bl = intr.unproject_u16_pixel(0, 479, 4000);
        assert!((bl[0] + 2.56).abs() < 1e-6 && bl[0] < 0.0);
        assert!((bl[1] - 1.912).abs() < 1e-6 && bl[1] > 0.0);
        assert_eq!(bl[2], 4.0);
        assert_eq!(bl[3], 1.0);

        let center = intr.unproject_u16_pixel(320, 240, 5000);
        assert_eq!(center, [0.0, 0.0, 5.0, 1.0]);

        // Invalid / zero pixel emits exact (0, 0, 0, 0).
        assert_eq!(intr.unproject_u16_pixel(100, 100, 0), [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            intr.unproject_f32_pixel(100, 100, 0.0),
            [0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            intr.unproject_f32_pixel(100, 100, f32::NAN),
            [0.0, 0.0, 0.0, 0.0]
        );

        // Validation catches degenerate intrinsics.
        let mut bad = intr;
        bad.fx = 0.0;
        assert!(bad.validate().is_err());
        bad = intr;
        bad.fy = -1.0;
        assert!(bad.validate().is_err());
        bad = intr;
        bad.cx = f32::NAN;
        assert!(bad.validate().is_err());
        bad = intr;
        bad.unit_scale_den = 0;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn pipeline_limits_and_wave_chunk_clamping() {
        let mut lim = wgpu::Limits::downlevel_defaults();
        lim.max_storage_buffers_per_shader_stage = MIN_REQUIRED_STORAGE_BUFFERS;
        lim.max_uniform_buffer_binding_size = size_of::<HorizParams>() as u32;
        lim.max_buffer_size = (size_of::<HorizParams>() as u64) - 1;
        assert!(validate_pipeline_limits(&lim).is_err());

        lim.max_buffer_size = size_of::<HorizParams>() as u64;
        assert!(validate_pipeline_limits(&lim).is_ok());

        lim.max_uniform_buffer_binding_size = (size_of::<HorizParams>() as u32) - 1;
        assert!(validate_pipeline_limits(&lim).is_err());

        // Wave chunking clamps to device max_compute_workgroups_per_dimension.
        assert_eq!(wave_chunk_size(1), 1);
        assert_eq!(wave_chunk_size(16), 16);
        assert_eq!(wave_chunk_size(32), MAX_WAVE_FRAMES);
        assert_eq!(wave_chunk_size(65535), MAX_WAVE_FRAMES);
    }
}
