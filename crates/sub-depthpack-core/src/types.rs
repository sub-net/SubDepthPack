//! Error types and wire metadata definitions for the SDP1 container format.

use core::fmt;

/// Fixed 4-byte SDP1 container magic.
pub const MAGIC: &[u8; 4] = b"SDP1";
/// Supported SDP1 wire format version.
pub const VERSION: u8 = 1;
/// Fixed header size in bytes.
pub const HEADER_LEN: usize = 48;
/// Size of one frame index record (`u64 offset + u32 len`).
pub const FRAME_INDEX_ENTRY_LEN: usize = 12;
/// Fixed per-frame header size in bytes.
pub const FRAME_HEADER_LEN: usize = 17;
/// Maximum allowed pixels per frame (`8192 x 8192`).
pub const MAX_PIXELS_PER_FRAME: u32 = 67_108_864;
/// Maximum aggregate pixels decoded in a single `decode_all` / `decode_all_into` call
/// (`268_435_456` samples = 512 MiB of `u16` pixel data).
pub const MAX_TOTAL_DECODE_PIXELS: u64 = 268_435_456;

/// Per-frame flag: frame uses adaptive temporal prediction against `frame[t - 1]`.
pub const FLAG_IS_P_FRAME: u8 = 1 << 0;
/// Per-frame flag: every pixel is valid, so the zero-bitmask payload is omitted.
pub const FLAG_ALL_VALID: u8 = 1 << 1;
/// Per-frame flag: spatial predictor is 2D MED (otherwise horizontal delta).
pub const FLAG_USES_MED_2D: u8 = 1 << 2;
/// Per-frame flag: entropy backend is Recoil rANS (otherwise SIMD-PFOR).
pub const FLAG_USES_RECOIL_RANS: u8 = 1 << 3;
/// Mask of all defined per-frame flag bits.
pub const FRAME_FLAGS_MASK: u8 =
    FLAG_IS_P_FRAME | FLAG_ALL_VALID | FLAG_USES_MED_2D | FLAG_USES_RECOIL_RANS;

/// Physical sensor channel semantics stored in the SDP1 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ChannelKind {
    /// 16-bit depth in millimetres.
    DepthMm = 0,
    /// 16-bit radiometric thermal temperature in millikelvin (or scaled Kelvin).
    ThermalMk = 1,
    /// 16-bit spinning LiDAR range in millimetres.
    LidarRangeMm = 2,
    /// 16-bit near-infrared intensity.
    NearIrU16 = 3,
    /// Generic unsigned 16-bit single-channel frame.
    GenericU16 = 4,
}

impl ChannelKind {
    /// Decode a wire `u8` channel kind.
    pub fn from_u8(v: u8) -> Result<Self, DepthError> {
        match v {
            0 => Ok(Self::DepthMm),
            1 => Ok(Self::ThermalMk),
            2 => Ok(Self::LidarRangeMm),
            3 => Ok(Self::NearIrU16),
            4 => Ok(Self::GenericU16),
            _ => Err(DepthError::InvalidHeader("unknown channel_kind")),
        }
    }

    /// Human-readable short name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DepthMm => "DEPTH_MM",
            Self::ThermalMk => "THERMAL_MK",
            Self::LidarRangeMm => "LIDAR_RANGE_MM",
            Self::NearIrU16 => "NEAR_IR_U16",
            Self::GenericU16 => "GENERIC_U16",
        }
    }
}

/// Spatial predictor selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Predictor {
    /// Horizontal delta along each scanline between valid samples.
    HorizDelta = 0,
    /// JPEG-LS / LOCO-I 2D Median Edge Detector with masked-neighbor fallback.
    Med2D = 1,
    /// Pick per-keyframe by minimum sum-of-absolute-residuals.
    Auto = 2,
}

impl Predictor {
    /// Decode a wire `u8` predictor identifier.
    pub fn from_u8(v: u8) -> Result<Self, DepthError> {
        match v {
            0 => Ok(Self::HorizDelta),
            1 => Ok(Self::Med2D),
            2 => Ok(Self::Auto),
            _ => Err(DepthError::InvalidHeader("unknown predictor")),
        }
    }

    /// Human-readable short name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HorizDelta => "HORIZ_DELTA",
            Self::Med2D => "MED_2D",
            Self::Auto => "AUTO",
        }
    }
}

/// Entropy coding backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EntropyBackend {
    /// 128-element 4-lane SIMD-PFOR bit-packing with patched exceptions.
    SimdPfor = 0,
    /// 4-way interleaved 16-bit-renorm Recoil rANS over symbol classes + extra bits.
    RecoilRans = 1,
    /// Evaluate both backends per frame and keep the smaller stream.
    AutoSmallest = 2,
}

impl EntropyBackend {
    /// Decode a wire `u8` entropy backend identifier.
    pub fn from_u8(v: u8) -> Result<Self, DepthError> {
        match v {
            0 => Ok(Self::SimdPfor),
            1 => Ok(Self::RecoilRans),
            2 => Ok(Self::AutoSmallest),
            _ => Err(DepthError::InvalidHeader("unknown entropy_backend")),
        }
    }

    /// Human-readable short name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SimdPfor => "SIMD_PFOR",
            Self::RecoilRans => "RECOIL_RANS",
            Self::AutoSmallest => "AUTO_SMALLEST",
        }
    }
}

/// Error returned by encoding, header parsing, or decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthError {
    /// Input buffer is shorter than required.
    Truncated(&'static str),
    /// Header magic, version, CRC, dimensions, or metadata are invalid.
    InvalidHeader(&'static str),
    /// Caller-provided arguments or frame lengths are invalid.
    InvalidArgument(&'static str),
    /// Requested frame index is outside `0..frame_count`.
    FrameOutOfRange,
    /// Frame index table or compressed stream payload is malformed.
    CorruptStream(&'static str),
}

impl fmt::Display for DepthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated(msg) => write!(f, "truncated input: {msg}"),
            Self::InvalidHeader(msg) => write!(f, "invalid header: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::FrameOutOfRange => write!(f, "frame index out of range"),
            Self::CorruptStream(msg) => write!(f, "corrupt stream: {msg}"),
        }
    }
}

impl core::error::Error for DepthError {}

/// Frame geometry and physical unit metadata.
///
/// Pixels are stored row-major as `pixels[row * width + col]` with top-left
/// origin (`row = 0` top scanline, `col = 0` leftmost column). Physical values
/// map from raw `u16` samples via `(raw * unit_scale_num / unit_scale_den) + unit_offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthSpec {
    pub width: u32,
    pub height: u32,
    pub channel_kind: ChannelKind,
    pub zero_value: u16,
    pub unit_scale_num: u32,
    pub unit_scale_den: u32,
    pub unit_offset: i32,
}

impl DepthSpec {
    /// Create a default millimetre depth specification for `width x height`.
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            channel_kind: ChannelKind::DepthMm,
            zero_value: 0,
            unit_scale_num: 1,
            unit_scale_den: 1000,
            unit_offset: 0,
        }
    }

    /// Validate geometry and scale metadata, returning total pixel count per frame.
    pub fn validate(&self) -> Result<usize, DepthError> {
        if self.width == 0 || self.height == 0 {
            return Err(DepthError::InvalidHeader("zero width or height"));
        }
        if self.unit_scale_den == 0 {
            return Err(DepthError::InvalidHeader("unit_scale_den must be nonzero"));
        }
        let pixels = (self.width as u64)
            .checked_mul(self.height as u64)
            .ok_or(DepthError::InvalidHeader("frame dimensions overflow"))?;
        if pixels > MAX_PIXELS_PER_FRAME as u64 {
            return Err(DepthError::InvalidHeader(
                "frame exceeds MAX_PIXELS_PER_FRAME",
            ));
        }
        usize::try_from(pixels).map_err(|_| DepthError::InvalidHeader("frame too large"))
    }
}

/// Encoder options controlling predictor, entropy backend, quantization, and GOP cadence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    pub predictor: Predictor,
    pub backend: EntropyBackend,
    /// `1` = strictly bit-exact lossless; `> 1` = uniform range quantization step `P_q`.
    pub quant_step: u16,
    /// Keyframe cadence (`1` = all I-frames; `>= 2` = I-frame every `keyframe_interval` frames).
    pub keyframe_interval: u32,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            predictor: Predictor::Med2D,
            backend: EntropyBackend::RecoilRans,
            quant_step: 1,
            keyframe_interval: 30,
        }
    }
}

/// Parsed 48-byte `SDP1` container header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdpHeader {
    pub version: u8,
    pub channel_kind: ChannelKind,
    pub predictor: Predictor,
    pub entropy_backend: EntropyBackend,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub quant_step: u16,
    pub zero_value: u16,
    pub unit_scale_num: u32,
    pub unit_scale_den: u32,
    pub unit_offset: i32,
    pub total_payload: u64,
    pub header_crc32: u32,
}

impl SdpHeader {
    /// Convert header metadata into a `DepthSpec`.
    pub const fn spec(&self) -> DepthSpec {
        DepthSpec {
            width: self.width,
            height: self.height,
            channel_kind: self.channel_kind,
            zero_value: self.zero_value,
            unit_scale_num: self.unit_scale_num,
            unit_scale_den: self.unit_scale_den,
            unit_offset: self.unit_offset,
        }
    }
}

/// Entry in the SDP1 frame index table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameIndexEntry {
    pub frame_offset: u64,
    pub frame_len: u32,
}

/// Decoded 16-bit frame with metadata and pixel buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedFrame {
    pub spec: DepthSpec,
    pub frame_idx: u32,
    pub is_p_frame: bool,
    pub uses_med_2d: bool,
    pub uses_recoil_rans: bool,
    pub valid_count: u32,
    pub quant_step: u16,
    pub pixels: alloc::vec::Vec<u16>,
}
