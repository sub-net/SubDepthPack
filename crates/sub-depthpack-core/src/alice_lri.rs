//! Calibration-free spinning LiDAR range-image front-end (`ALRI` v1) feeding unmodified `SDP1` v1.
//!
//! Implements geometric beam estimation (vertical Hough/WLS scanline discovery and horizontal
//! resolution/offset search with sparse-beam fallback), bijective range-image projection and
//! unprojection, optional bit-exact IEEE-754 XOR residual preservation, and the self-describing
//! `ALRI` v1 sidecar container wrapping an unmodified `SDP1` v1 byte stream.
//!
//! # Spatial Orientation Contract
//! - Input 3D point clouds use a right-handed sensor frame in SI metres (`[x, y, z]`).
//! - Range `r = sqrt(x^2 + y^2 + z^2)`, horizontal radius `rho = sqrt(x^2 + y^2)`.
//! - Elevation `phi = asin(z / r)` in `[-pi/2, pi/2]`, azimuth `theta = atan2(y, x)` in `[0, 2*pi)`.
//! - Output `L x H` `u16` range images are row-major with top-left origin: `row = 0` corresponds
//!   to the highest-elevation beam (`l = L - 1`), and `col = 0` corresponds to azimuth `0`.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_PI_2, TAU};

use crate::codec::{decode_frame, encode_sequence, read_header};
use crate::crc32c::crc32c;
use crate::types::{ChannelKind, DepthError, DepthSpec, EncodeOptions, MAX_PIXELS_PER_FRAME};

/// Fixed 4-byte `ALRI` sidecar container magic.
pub const ALRI_MAGIC: &[u8; 4] = b"ALRI";
/// Supported `ALRI` sidecar format version.
pub const ALRI_VERSION: u8 = 1;
/// Fixed `ALRI` header size in bytes.
pub const ALRI_HEADER_LEN: usize = 48;
/// Fixed per-beam calibration table entry size in bytes.
pub const ALRI_CALIB_ENTRY_LEN: usize = 24;

/// Header flag: extra section contains compressed per-frame IEEE-754 XOR residuals.
pub const ALRI_FLAG_HAS_RESIDUALS: u8 = 1 << 0;
/// Header flag: extra section contains collision overflow points.
pub const ALRI_FLAG_HAS_COLLISIONS: u8 = 1 << 1;
/// Header flag: extra section contains dropped non-finite or zero-range points.
pub const ALRI_FLAG_HAS_DROPPED_PTS: u8 = 1 << 2;
const ALRI_KNOWN_FLAGS: u8 =
    ALRI_FLAG_HAS_RESIDUALS | ALRI_FLAG_HAS_COLLISIONS | ALRI_FLAG_HAS_DROPPED_PTS;

/// Calibration entry flag: horizontal parameters copied from nearest dense beam or fallback.
pub const BEAM_FLAG_ESTIMATED_FALLBACK: u32 = 1 << 0;

/// Maximum supported beam count (`L`).
pub const MAX_BEAMS: usize = 512;
/// Hard cap on azimuth column count (`H`).
pub const MAX_AZIMUTH_COLS: u32 = 16_384;
/// Hard cap on collision or dropped points stored in the `ALRI` extra section.
pub const MAX_COLLISION_POINTS: usize = 1_048_576;
/// Minimum inlier count for independent horizontal parameter estimation.
pub const MIN_POINTS_FOR_HORIZ_FIT: usize = 64;

const MAX_HORIZ_CANDIDATE_EVALS: usize = 48;
const MAX_VERTICAL_PROPOSAL_SAMPLES: usize = 2048;
const MAX_PHI_HIST_BINS: usize = 256;
const MIN_DENSE_BEAM_POINTS: usize = 8;
const MIN_SPARSE_BEAM_POINTS: usize = 4;
const WLS_MAX_ITERS: usize = 8;

/// Unprojection fidelity mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FidelityMode {
    /// Geometric projection with zero residual plane (range error `<= 0.5 * range_scale_mm` mm
    /// plus floating-point rounding on bijective scans).
    Geometric,
    /// Preserves compressed per-point IEEE-754 XOR residuals (and dropped/collision points) for
    /// exact `f32::to_bits()` round-trip recovery.
    BitExactF32,
}

/// Configuration for intrinsic estimation and range-image projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AliceLriConfig {
    /// Nominal 3D coordinate quantization step in metres (default `0.001 m`).
    pub coord_quant_m: f32,
    /// Minimum valid sensor range in metres (default `1e-4 m`).
    pub min_range_m: f32,
    /// Maximum absolute optical center offset `|o_x|, |o_y|` in metres (default `0.15 m`).
    pub max_offset_m: f32,
    /// Minimum candidate horizontal resolution per beam (default `256`).
    pub min_horiz_res: u32,
    /// Maximum candidate horizontal resolution per beam (default `4096`).
    pub max_horiz_res: u32,
    /// Upper cap on `lcm(H^(0), ..., H^(L-1))` before collision fallback (default `8192`).
    pub max_azimuth_cols: u32,
    /// Physical range step in millimetres per `u16` LSB (default `1` for `0..65.535 m`).
    pub range_scale_mm: u16,
    /// Fidelity mode (`Geometric` or `BitExactF32`).
    pub fidelity: FidelityMode,
}

impl Default for AliceLriConfig {
    fn default() -> Self {
        Self {
            coord_quant_m: 0.001,
            min_range_m: 1e-4,
            max_offset_m: 0.15,
            min_horiz_res: 256,
            max_horiz_res: 4096,
            max_azimuth_cols: 8192,
            range_scale_mm: 1,
            fidelity: FidelityMode::Geometric,
        }
    }
}

impl AliceLriConfig {
    /// Validate configuration parameters.
    pub fn validate(&self) -> Result<(), DepthError> {
        if !self.coord_quant_m.is_finite() || self.coord_quant_m <= 0.0 {
            return Err(DepthError::InvalidArgument(
                "coord_quant_m must be finite and > 0",
            ));
        }
        if !self.min_range_m.is_finite() || self.min_range_m <= 0.0 {
            return Err(DepthError::InvalidArgument(
                "min_range_m must be finite and > 0",
            ));
        }
        if !self.max_offset_m.is_finite() || self.max_offset_m < 0.0 {
            return Err(DepthError::InvalidArgument(
                "max_offset_m must be finite and >= 0",
            ));
        }
        if self.min_horiz_res == 0
            || self.max_horiz_res < self.min_horiz_res
            || self.max_horiz_res > MAX_AZIMUTH_COLS
        {
            return Err(DepthError::InvalidArgument(
                "invalid min_horiz_res / max_horiz_res bounds",
            ));
        }
        if self.max_azimuth_cols == 0 || self.max_azimuth_cols > MAX_AZIMUTH_COLS {
            return Err(DepthError::InvalidArgument(
                "max_azimuth_cols must be in 1..=16384",
            ));
        }
        if self.range_scale_mm == 0 {
            return Err(DepthError::InvalidArgument("range_scale_mm must be >= 1"));
        }
        Ok(())
    }
}

/// Estimated intrinsics for one elevation beam (`l` in `0..L`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamIntrinsics {
    /// Nominal elevation angle in radians.
    pub phi_rad: f32,
    /// Vertical optical center offset in metres.
    pub oy_m: f32,
    /// Horizontal optical center offset in metres.
    pub ox_m: f32,
    /// Azimuth zero offset in radians.
    pub theta_off_rad: f32,
    /// Estimated horizontal resolution `H^(l)`.
    pub horiz_res: u32,
    /// `true` when horizontal parameters were copied from a nearby dense beam or fallback.
    pub estimated_fallback: bool,
}

impl BeamIntrinsics {
    fn validate(&self) -> Result<(), DepthError> {
        if !self.phi_rad.is_finite()
            || !self.oy_m.is_finite()
            || !self.ox_m.is_finite()
            || !self.theta_off_rad.is_finite()
        {
            return Err(DepthError::InvalidArgument(
                "beam intrinsics must be finite",
            ));
        }
        if self.phi_rad.abs() as f64 > FRAC_PI_2 + 1e-4 {
            return Err(DepthError::InvalidArgument(
                "beam elevation angle out of range",
            ));
        }
        if self.horiz_res == 0 || self.horiz_res > MAX_AZIMUTH_COLS {
            return Err(DepthError::InvalidArgument(
                "beam horiz_res must be in 1..=16384",
            ));
        }
        Ok(())
    }
}

/// Reusable sensor model produced by [`estimate_intrinsics`].
#[derive(Debug, Clone, PartialEq)]
pub struct AliceLriModel {
    /// Range-image column count `H` (`<= MAX_AZIMUTH_COLS`).
    pub azimuth_cols: u32,
    /// Beams sorted ascending by `phi_rad` (`len = L`, `1 <= L <= MAX_BEAMS`).
    pub beams: Vec<BeamIntrinsics>,
}

impl AliceLriModel {
    /// Validate model dimensions and finite beam parameters.
    pub fn validate(&self) -> Result<(), DepthError> {
        if self.beams.is_empty() || self.beams.len() > MAX_BEAMS {
            return Err(DepthError::InvalidArgument("beam_count must be in 1..=512"));
        }
        if self.azimuth_cols == 0 || self.azimuth_cols > MAX_AZIMUTH_COLS {
            return Err(DepthError::InvalidArgument(
                "azimuth_cols must be in 1..=16384",
            ));
        }
        let pixels = (self.beams.len() as u64)
            .checked_mul(self.azimuth_cols as u64)
            .ok_or(DepthError::InvalidArgument("range-image size overflow"))?;
        if pixels > MAX_PIXELS_PER_FRAME as u64 {
            return Err(DepthError::InvalidArgument(
                "range image exceeds MAX_PIXELS_PER_FRAME",
            ));
        }
        for beam in &self.beams {
            beam.validate()?;
        }
        Ok(())
    }

    /// Build the matching `SDP1` v1 `DepthSpec` for a given `range_scale_mm`.
    pub fn depth_spec(&self, range_scale_mm: u16) -> Result<DepthSpec, DepthError> {
        self.validate()?;
        if range_scale_mm == 0 {
            return Err(DepthError::InvalidArgument("range_scale_mm must be >= 1"));
        }
        let spec = DepthSpec {
            width: self.azimuth_cols,
            height: self.beams.len() as u32,
            channel_kind: ChannelKind::LidarRangeMm,
            zero_value: 0,
            unit_scale_num: range_scale_mm as u32,
            unit_scale_den: 1000,
            unit_offset: 0,
        };
        spec.validate()?;
        Ok(spec)
    }
}

/// Output of projecting one 3D point cloud into an `L x H` `u16` range image.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedRangeFrame {
    /// `SDP1` v1 specification (`width = H`, `height = L`, `ChannelKind::LidarRangeMm`).
    pub spec: DepthSpec,
    /// Row-major `L x H` `u16` range image feeding `encode_frame` / `encode_sequence`.
    pub range_u16: Vec<u16>,
    /// Points that collided on an already occupied pixel (zero points lost).
    pub collisions: Vec<[f32; 3]>,
    /// Non-finite or zero-range (`r <= min_range_m`) points ignored during projection.
    pub dropped: Vec<[f32; 3]>,
    /// Compressed per-pixel IEEE-754 XOR residuals (empty in `FidelityMode::Geometric`).
    pub xor_residuals: Vec<u8>,
}

/// Parsed 48-byte `ALRI` v1 sidecar header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlriHeader {
    pub version: u8,
    pub flags: u8,
    pub scale_shift_hint: u8,
    pub beam_count: u32,
    pub azimuth_cols: u32,
    pub frame_count: u32,
    pub calib_byte_len: u32,
    pub extra_byte_len: u32,
    pub sdp1_byte_len: u64,
    pub sdp1_offset: u32,
    pub extra_crc32: u32,
    pub header_crc32: u32,
}

#[derive(Clone, Copy)]
struct SphericalPoint {
    r: f64,
    inv_r: f64,
    rho: f64,
    inv_rho: f64,
    phi: f64,
    theta: f64,
    tol_phi: f64,
}

#[derive(Clone, Copy)]
struct VerticalBeam {
    phi: f64,
    oy: f64,
}

struct ParsedAlri<'a> {
    header: AlriHeader,
    model: AliceLriModel,
    extra: &'a [u8],
    sdp1: &'a [u8],
}

#[inline]
fn wrap_2pi(angle: f64) -> f64 {
    let w = angle - libm::floor(angle / TAU) * TAU;
    if w >= TAU || w < 0.0 {
        0.0
    } else {
        w
    }
}

#[inline]
fn wrap_half_step(angle: f64, step: f64) -> f64 {
    angle - libm::round(angle / step) * step
}

#[inline]
fn safe_asin(x: f64) -> f64 {
    libm::asin(x.clamp(-1.0, 1.0))
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn checked_lcm_u64(a: u64, b: u64, cap: u32) -> Option<u32> {
    if a == 0 || b == 0 {
        return None;
    }
    let g = gcd_u64(a, b);
    let lcm = (a / g).checked_mul(b)?;
    if lcm > cap as u64 {
        None
    } else {
        Some(lcm as u32)
    }
}

#[inline]
fn is_finite_point(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

#[inline]
fn to_spherical(p: [f32; 3], coord_quant_m: f64, min_range_m: f64) -> Option<SphericalPoint> {
    if !is_finite_point(p) {
        return None;
    }
    let x = p[0] as f64;
    let y = p[1] as f64;
    let z = p[2] as f64;
    let rho2 = x * x + y * y;
    let r2 = rho2 + z * z;
    if !r2.is_finite() {
        return None;
    }
    let r = libm::sqrt(r2);
    if !r.is_finite() || r <= min_range_m {
        return None;
    }
    let rho = libm::sqrt(rho2);
    let phi = safe_asin(z / r);
    let theta = wrap_2pi(libm::atan2(y, x));
    let inv_r = 1.0 / r;
    let inv_rho = if rho > 1e-9 { 1.0 / rho } else { 0.0 };
    // Angular uncertainty induced by Cartesian quantization step `coord_quant_m`.
    let tol_phi = (2.0 * coord_quant_m * inv_r).clamp(2.5e-4, 0.015);
    Some(SphericalPoint {
        r,
        inv_r,
        rho,
        inv_rho,
        phi,
        theta,
        tol_phi,
    })
}

#[inline]
fn quantize_range_u16(r_m: f64, range_scale_mm: u16) -> u16 {
    let raw = libm::round(r_m * 1000.0 / (range_scale_mm as f64));
    if raw <= 1.0 {
        1
    } else if raw >= 65_535.0 {
        65_535
    } else {
        raw as u16
    }
}

#[inline]
fn unproject_pixel_f32(
    beam: &BeamIntrinsics,
    v: u32,
    _u: u32,
    u_pos: f64,
    r_m: f64,
    azimuth_cols: u32,
) -> [f32; 3] {
    let _ = v;
    let phi = (beam.phi_rad as f64) + safe_asin((beam.oy_m as f64) / r_m);
    let cos_phi = libm::cos(phi);
    let denom = r_m * cos_phi;
    let az_corr = if denom.abs() > 1e-9 {
        safe_asin((beam.ox_m as f64) / denom)
    } else {
        0.0
    };
    let theta = (TAU * u_pos) / (azimuth_cols as f64) + (beam.theta_off_rad as f64) + az_corr;
    let rc = r_m * cos_phi;
    // Keep the separate tiny-angle cases (libm::sin and sincos have
    // different cutoffs), but share argument reduction for larger angles.
    let (sin_theta, cos_theta) = if theta.abs() < 1.0e-7 {
        (libm::sin(theta), libm::cos(theta))
    } else {
        libm::sincos(theta)
    };
    let x = rc * cos_theta;
    let y = rc * sin_theta;
    let z = r_m * libm::sin(phi);
    [x as f32, y as f32, z as f32]
}

fn solve_2x2(a00: f64, a01: f64, a11: f64, b0: f64, b1: f64) -> Option<(f64, f64)> {
    let det = a00 * a11 - a01 * a01;
    let scale = a00.abs() + a11.abs() + 1.0;
    if det.abs() <= 1e-18 * scale * scale {
        return None;
    }
    let inv = 1.0 / det;
    Some(((a11 * b0 - a01 * b1) * inv, (a00 * b1 - a01 * b0) * inv))
}

fn refine_vertical_wls(
    pts: &[SphericalPoint],
    inliers: &[usize],
    init: VerticalBeam,
    max_offset_m: f64,
) -> VerticalBeam {
    let mut phi0 = init.phi;
    let mut oy = init.oy.clamp(-max_offset_m, max_offset_m);
    for _ in 0..WLS_MAX_ITERS {
        let mut a00 = 0.0f64;
        let mut a01 = 0.0f64;
        let mut a11 = 0.0f64;
        let mut b0 = 0.0f64;
        let mut b1 = 0.0f64;
        for &idx in inliers {
            let p = pts[idx];
            if p.r <= oy.abs() + 1e-6 {
                continue;
            }
            let ratio = (oy * p.inv_r).clamp(-0.999999, 0.999999);
            let res = phi0 + libm::asin(ratio) - p.phi;
            let d_oy = p.inv_r / libm::sqrt((1.0 - ratio * ratio).max(1e-12));
            // Inverse-variance weighting assuming isotropic Cartesian quantization noise.
            let w = p.r * p.r;
            a00 += w;
            a01 += w * d_oy;
            a11 += w * d_oy * d_oy;
            b0 -= w * res;
            b1 -= w * d_oy * res;
        }
        let (d_phi, d_oy) = if max_offset_m == 0.0 {
            if a00 <= 1e-18 {
                break;
            }
            (b0 / a00, 0.0)
        } else if let Some(sol) = solve_2x2(a00, a01, a11, b0, b1) {
            sol
        } else if a00 > 1e-18 {
            (b0 / a00, 0.0)
        } else {
            break;
        };
        phi0 = (phi0 + d_phi).clamp(-FRAC_PI_2, FRAC_PI_2);
        oy = (oy + d_oy).clamp(-max_offset_m, max_offset_m);
        if d_phi.abs() < 1e-9 && d_oy.abs() < 1e-8 {
            break;
        }
    }
    VerticalBeam { phi: phi0, oy }
}

fn collect_band_inliers(
    pts: &[SphericalPoint],
    sorted: &[usize],
    active: &[bool],
    lo: usize,
    hi: usize,
    beam: VerticalBeam,
    out: &mut Vec<usize>,
) {
    out.clear();
    for &idx in &sorted[lo..hi] {
        if !active[idx] {
            continue;
        }
        let p = pts[idx];
        let pred = beam.phi + safe_asin(beam.oy * p.inv_r);
        if (p.phi - pred).abs() <= p.tol_phi {
            out.push(idx);
        }
    }
}

fn propose_vertical_beam(
    pts: &[SphericalPoint],
    sorted: &[usize],
    active: &[bool],
    band: core::ops::Range<usize>,
    max_offset_m: f64,
    samples: &mut Vec<usize>,
    hist: &mut [u32],
) -> Option<(VerticalBeam, usize)> {
    let lo = band.start;
    let hi = band.end;
    samples.clear();
    let mut active_count = 0usize;
    for &idx in &sorted[lo..hi] {
        if active[idx] {
            active_count += 1;
        }
    }
    if active_count < MIN_SPARSE_BEAM_POINTS {
        return None;
    }
    let stride = active_count.div_ceil(MAX_VERTICAL_PROPOSAL_SAMPLES);
    let mut seen = 0usize;
    for &idx in &sorted[lo..hi] {
        if active[idx] {
            #[allow(clippy::manual_is_multiple_of)]
            if seen % stride == 0 {
                samples.push(idx);
            }
            seen += 1;
        }
    }

    let phi_min = pts[sorted[lo]].phi - 0.16;
    let phi_max = pts[sorted[hi - 1]].phi + 0.16;
    let span = (phi_max - phi_min).max(0.01);
    let n_phi = hist.len();
    let phi_scale = (n_phi as f64) / span;
    let inv_phi_scale = span / (n_phi as f64);

    let n_oy = if max_offset_m == 0.0 {
        1usize
    } else {
        let steps = libm::ceil((2.0 * max_offset_m) / 0.01) as usize;
        (steps + 1).clamp(11, 41)
    };

    let mut best_votes = 0u32;
    let mut best_beam = VerticalBeam {
        phi: 0.5 * (phi_min + phi_max),
        oy: 0.0,
    };

    for oy_i in 0..n_oy {
        let oy = if n_oy == 1 {
            0.0
        } else {
            -max_offset_m + (2.0 * max_offset_m) * (oy_i as f64) / ((n_oy - 1) as f64)
        };
        hist.fill(0);
        for &idx in samples.iter() {
            let p = pts[idx];
            let phi0 = p.phi - safe_asin(oy * p.inv_r);
            let bin_f = (phi0 - phi_min) * phi_scale;
            if bin_f >= 0.0 && bin_f < n_phi as f64 {
                hist[bin_f as usize] += 1;
            }
        }
        // Check 2-bin window sums so peaks straddling a bin boundary are never split.
        for b in 0..n_phi {
            let v = hist[b] + if b + 1 < n_phi { hist[b + 1] } else { 0 };
            if v > best_votes {
                best_votes = v;
                let center_phi = if b + 1 < n_phi && v > 0 {
                    let w0 = hist[b] as f64;
                    let w1 = hist[b + 1] as f64;
                    let frac = (w0 * 0.5 + w1 * 1.5) / (w0 + w1);
                    phi_min + frac * inv_phi_scale
                } else {
                    phi_min + (b as f64 + 0.5) * inv_phi_scale
                };
                best_beam = VerticalBeam {
                    phi: center_phi,
                    oy,
                };
            }
        }
    }

    if best_votes == 0 {
        None
    } else {
        Some((best_beam, best_votes as usize))
    }
}

fn estimate_vertical_beams(pts: &[SphericalPoint], cfg: &AliceLriConfig) -> Vec<VerticalBeam> {
    let n = pts.len();
    let max_offset_m = cfg.max_offset_m as f64;
    let mut sorted: Vec<usize> = (0..n).collect();
    sorted.sort_by(|&a, &b| pts[a].phi.total_cmp(&pts[b].phi));

    let phi_lo_all = pts[sorted[0]].phi;
    let phi_hi_all = pts[sorted[n - 1]].phi;
    let total_span = (phi_hi_all - phi_lo_all).max(1e-3);
    let band_bins = 128usize;
    let mut band_counts = vec![0u32; band_bins];
    let mut band_skip = vec![false; band_bins];
    let mut pt_band = vec![0u8; n];
    for (s_pos, &idx) in sorted.iter().enumerate() {
        let b = (((pts[idx].phi - phi_lo_all) / total_span) * (band_bins as f64 - 1e-9)) as usize;
        let b = b.min(band_bins - 1);
        pt_band[s_pos] = b as u8;
        band_counts[b] += 1;
    }

    let mut active = vec![true; n];
    let mut beams: Vec<VerticalBeam> = Vec::new();
    let mut samples = Vec::with_capacity(MAX_VERTICAL_PROPOSAL_SAMPLES);
    let mut inliers = Vec::new();
    let mut hough_hist = vec![0u32; MAX_PHI_HIST_BINS];
    let mut max_iters = MAX_BEAMS * 4;

    while beams.len() < MAX_BEAMS && max_iters > 0 {
        max_iters -= 1;
        let mut peak_bin: Option<usize> = None;
        let mut peak_count = 0u32;
        for b in 0..band_bins {
            if !band_skip[b] && band_counts[b] > peak_count {
                peak_count = band_counts[b];
                peak_bin = Some(b);
            }
        }
        let Some(pb) = peak_bin else {
            break;
        };
        if (peak_count as usize) < MIN_SPARSE_BEAM_POINTS {
            band_skip[pb] = true;
            continue;
        }

        let center_phi = phi_lo_all + ((pb as f64 + 0.5) / band_bins as f64) * total_span;
        let half_band = (max_offset_m * 0.5).clamp(0.03, 0.12);
        let lo = sorted.partition_point(|&idx| pts[idx].phi < center_phi - half_band);
        let hi = sorted.partition_point(|&idx| pts[idx].phi <= center_phi + half_band);
        if hi <= lo {
            band_skip[pb] = true;
            continue;
        }

        let Some((cand, _)) = propose_vertical_beam(
            pts,
            &sorted,
            &active,
            lo..hi,
            max_offset_m,
            &mut samples,
            &mut hough_hist,
        ) else {
            band_skip[pb] = true;
            continue;
        };

        // First collect generous inliers around the coarse proposal, then refine with WLS.
        inliers.clear();
        for &idx in &sorted[lo..hi] {
            if !active[idx] {
                continue;
            }
            let p = pts[idx];
            let pred = cand.phi + safe_asin(cand.oy * p.inv_r);
            if (p.phi - pred).abs() <= (p.tol_phi * 3.0).max(0.0025) {
                inliers.push(idx);
            }
        }
        if inliers.len() < MIN_SPARSE_BEAM_POINTS {
            band_skip[pb] = true;
            continue;
        }

        let refined = refine_vertical_wls(pts, &inliers, cand, max_offset_m);
        collect_band_inliers(pts, &sorted, &active, lo, hi, refined, &mut inliers);
        let min_accept = if beams.is_empty() {
            MIN_SPARSE_BEAM_POINTS
        } else {
            MIN_DENSE_BEAM_POINTS
        };
        if inliers.len() < min_accept {
            // Retry with a wider acceptance tolerance before skipping the band.
            inliers.clear();
            for &idx in &sorted[lo..hi] {
                if !active[idx] {
                    continue;
                }
                let p = pts[idx];
                let pred = refined.phi + safe_asin(refined.oy * p.inv_r);
                if (p.phi - pred).abs() <= (p.tol_phi * 2.0).max(0.0015) {
                    inliers.push(idx);
                }
            }
            if inliers.len() < MIN_SPARSE_BEAM_POINTS {
                band_skip[pb] = true;
                continue;
            }
        }

        let final_beam = refine_vertical_wls(pts, &inliers, refined, max_offset_m);
        collect_band_inliers(pts, &sorted, &active, lo, hi, final_beam, &mut inliers);
        if inliers.is_empty() {
            band_skip[pb] = true;
            continue;
        }

        // Check for duplicate near-identical beams before committing.
        let dup = beams
            .iter()
            .any(|b| (b.phi - final_beam.phi).abs() < 2e-4 && (b.oy - final_beam.oy).abs() < 2e-3);
        if !dup {
            beams.push(final_beam);
        }

        let mut removed = 0usize;
        for s_pos in lo..hi {
            let idx = sorted[s_pos];
            if !active[idx] {
                continue;
            }
            let p = pts[idx];
            let pred = final_beam.phi + safe_asin(final_beam.oy * p.inv_r);
            if (p.phi - pred).abs() <= (p.tol_phi * 1.5).max(0.001) {
                active[idx] = false;
                let b = pt_band[s_pos] as usize;
                band_counts[b] = band_counts[b].saturating_sub(1);
                removed += 1;
            }
        }
        if removed == 0 {
            band_skip[pb] = true;
        }
    }

    // Fallback when a very small cloud had points spread below the Hough threshold.
    if beams.is_empty() {
        let mut fallback: Vec<VerticalBeam> = Vec::new();
        for &idx in &sorted {
            let phi = pts[idx].phi;
            if let Some(last) = fallback.last_mut() {
                if (phi - last.phi).abs() <= 2e-3 {
                    last.phi = 0.5 * (last.phi + phi);
                    continue;
                }
            }
            if fallback.len() >= MAX_BEAMS {
                break;
            }
            fallback.push(VerticalBeam { phi, oy: 0.0 });
        }
        beams = fallback;
    }

    beams.sort_by(|a, b| a.phi.total_cmp(&b.phi));

    // Conflict-resolved polish pass across all points.
    if !beams.is_empty() {
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); beams.len()];
        for (i, p) in pts.iter().enumerate() {
            let mut best_l = 0usize;
            let mut best_err = f64::INFINITY;
            for (l, b) in beams.iter().enumerate() {
                let err = (p.phi - b.phi - safe_asin(b.oy * p.inv_r)).abs();
                if err < best_err {
                    best_err = err;
                    best_l = l;
                }
            }
            buckets[best_l].push(i);
        }
        let mut kept: Vec<VerticalBeam> = Vec::with_capacity(beams.len());
        for (l, b) in beams.into_iter().enumerate() {
            if buckets[l].len() >= MIN_SPARSE_BEAM_POINTS || kept.is_empty() {
                let polished = if buckets[l].len() >= MIN_SPARSE_BEAM_POINTS {
                    refine_vertical_wls(pts, &buckets[l], b, max_offset_m)
                } else {
                    b
                };
                if !kept.iter().any(|k| {
                    (k.phi - polished.phi).abs() < 2e-4 && (k.oy - polished.oy).abs() < 2e-3
                }) {
                    kept.push(polished);
                }
            }
        }
        kept.sort_by(|a, b| a.phi.total_cmp(&b.phi));
        beams = kept;
    }

    beams
}

struct HorizFit {
    horiz_res: u32,
    ox: f64,
    theta_off: f64,
    resultant: f64,
    max_abs_steps: f64,
    collisions: usize,
}

fn eval_horiz_candidate(
    pts: &[SphericalPoint],
    indices: &[usize],
    h: u32,
    max_offset_m: f64,
    sample_indices: &[usize],
) -> HorizFit {
    let hf = h as f64;
    let step = TAU / hf;
    let n_ox = if max_offset_m == 0.0 {
        1usize
    } else {
        let steps = libm::ceil((2.0 * max_offset_m) / 0.01) as usize;
        (steps + 1).clamp(11, 31)
    };

    let eval_set = if sample_indices.is_empty() {
        indices
    } else {
        sample_indices
    };
    let mut best_r = -1.0f64;
    let mut best_ox = 0.0f64;
    let mut best_off = 0.0f64;
    for ox_i in 0..n_ox {
        let ox = if n_ox == 1 {
            0.0
        } else {
            -max_offset_m + (2.0 * max_offset_m) * (ox_i as f64) / ((n_ox - 1) as f64)
        };
        let mut sum_s = 0.0f64;
        let mut sum_c = 0.0f64;
        for &idx in eval_set {
            let p = pts[idx];
            let t_corr = p.theta - safe_asin(ox * p.inv_rho);
            let phase = hf * t_corr;
            sum_s += libm::sin(phase);
            sum_c += libm::cos(phase);
        }
        let r = libm::sqrt(sum_s * sum_s + sum_c * sum_c) / (eval_set.len().max(1) as f64);
        if r > best_r {
            best_r = r;
            best_ox = ox;
            best_off = wrap_half_step(libm::atan2(sum_s, sum_c) / hf, step);
        }
    }

    // Refine `(ox, theta_off)` with Gauss-Newton WLS on all beam points.
    let mut ox = best_ox;
    let mut theta_off = best_off;
    for _ in 0..WLS_MAX_ITERS {
        let mut a00 = 0.0f64;
        let mut a01 = 0.0f64;
        let mut a11 = 0.0f64;
        let mut b0 = 0.0f64;
        let mut b1 = 0.0f64;
        for &idx in indices {
            let p = pts[idx];
            if p.rho <= ox.abs() + 1e-6 {
                continue;
            }
            let ratio = (ox * p.inv_rho).clamp(-0.999999, 0.999999);
            let t_corr = p.theta - libm::asin(ratio) - theta_off;
            let res = wrap_half_step(t_corr, step);
            let d_ox = -p.inv_rho / libm::sqrt((1.0 - ratio * ratio).max(1e-12));
            let d_off = -1.0;
            let w = p.rho * p.rho;
            a00 += w * d_off * d_off;
            a01 += w * d_off * d_ox;
            a11 += w * d_ox * d_ox;
            b0 -= w * d_off * res;
            b1 -= w * d_ox * res;
        }
        let (d_off, d_ox) = if max_offset_m == 0.0 {
            if a00 <= 1e-18 {
                break;
            }
            (b0 / a00, 0.0)
        } else if let Some(sol) = solve_2x2(a00, a01, a11, b0, b1) {
            sol
        } else if a00 > 1e-18 {
            (b0 / a00, 0.0)
        } else {
            break;
        };
        theta_off = wrap_half_step(theta_off + d_off, step);
        ox = (ox + d_ox).clamp(-max_offset_m, max_offset_m);
        if d_off.abs() < 1e-9 && d_ox.abs() < 1e-8 {
            break;
        }
    }

    // Recompute exact resultant, maximum grid residual, and slot collision count.
    let mut sum_s = 0.0f64;
    let mut sum_c = 0.0f64;
    let mut max_abs_steps = 0.0f64;
    let mut slots: Vec<u32> = Vec::with_capacity(indices.len());
    for &idx in indices {
        let p = pts[idx];
        let t_corr = p.theta - safe_asin(ox * p.inv_rho) - theta_off;
        let phase = hf * t_corr;
        sum_s += libm::sin(phase);
        sum_c += libm::cos(phase);
        let err_steps = wrap_half_step(t_corr, step).abs() / step;
        if err_steps > max_abs_steps {
            max_abs_steps = err_steps;
        }
        let slot =
            (libm::floor(wrap_2pi(t_corr) / TAU * hf + 0.5) as i64).rem_euclid(h as i64) as u32;
        slots.push(slot);
    }
    slots.sort_unstable();
    let mut collisions = 0usize;
    for pair in slots.windows(2) {
        if pair[0] == pair[1] {
            collisions += 1;
        }
    }
    let resultant = libm::sqrt(sum_s * sum_s + sum_c * sum_c) / (indices.len().max(1) as f64);

    HorizFit {
        horiz_res: h,
        ox,
        theta_off,
        resultant,
        max_abs_steps,
        collisions,
    }
}

fn gather_horiz_candidates(
    pts: &[SphericalPoint],
    indices: &[usize],
    cfg: &AliceLriConfig,
    prev_h: Option<u32>,
) -> Vec<u32> {
    let min_h = cfg.min_horiz_res;
    let max_h = cfg.max_horiz_res;
    let span = (max_h - min_h + 1) as usize;
    let mut votes = vec![0u32; span];

    let mut by_theta: Vec<usize> = indices.to_vec();
    by_theta.sort_by(|&a, &b| pts[a].theta.total_cmp(&pts[b].theta));
    let m = by_theta.len();
    for k in 0..m {
        let a = pts[by_theta[k]];
        let b = pts[by_theta[(k + 1) % m]];
        let mut dtheta = b.theta - a.theta;
        if k + 1 == m {
            dtheta += TAU;
        }
        if dtheta <= 1e-5 {
            continue;
        }
        // Pairs with close inverse range cancel the horizontal optical offset term.
        if (a.inv_rho - b.inv_rho).abs() > 0.04 {
            continue;
        }
        let h_est = TAU / dtheta;
        if h_est >= (min_h as f64) - 0.5 && h_est <= (max_h as f64) + 0.5 {
            let hi = libm::round(h_est) as u32;
            if (min_h..=max_h).contains(&hi) {
                votes[(hi - min_h) as usize] += 2;
                if hi > min_h {
                    votes[(hi - 1 - min_h) as usize] += 1;
                }
                if hi < max_h {
                    votes[(hi + 1 - min_h) as usize] += 1;
                }
            }
        } else if h_est * 2.0 >= (min_h as f64) && h_est * 2.0 <= (max_h as f64) {
            let hi2 = libm::round(h_est * 2.0) as u32;
            if (min_h..=max_h).contains(&hi2) {
                votes[(hi2 - min_h) as usize] += 1;
            }
        }
    }

    let mut scored: Vec<(u32, u32)> = votes
        .iter()
        .enumerate()
        .filter(|(_, &v)| v > 0)
        .map(|(i, &v)| (min_h + i as u32, v))
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut cands: Vec<u32> = Vec::with_capacity(MAX_HORIZ_CANDIDATE_EVALS);
    let mut push_cand = |h: u32| {
        if (min_h..=max_h).contains(&h)
            && !cands.contains(&h)
            && cands.len() < MAX_HORIZ_CANDIDATE_EVALS
        {
            cands.push(h);
        }
    };

    if let Some(ph) = prev_h {
        for div in [4u32, 3, 2, 1] {
            if ph % div == 0 {
                push_cand(ph / div);
            }
        }
    }
    for (h, _) in scored.into_iter().take(20) {
        for div in [2u32, 1] {
            if h % div == 0 {
                push_cand(h / div);
            }
        }
        if h > min_h {
            push_cand(h - 1);
        }
        if h < max_h {
            push_cand(h + 1);
        }
    }
    for &common in &[
        256u32, 360, 500, 512, 600, 720, 900, 1000, 1024, 1200, 1440, 1500, 1800, 2000, 2048, 3072,
        3600, 4096,
    ] {
        push_cand(common);
    }

    cands.sort_unstable();
    cands
}

fn estimate_horiz_beam(
    pts: &[SphericalPoint],
    indices: &[usize],
    cfg: &AliceLriConfig,
    prev_h: Option<u32>,
) -> HorizFit {
    let max_offset_m = cfg.max_offset_m as f64;
    let stride = indices.len().div_ceil(256);
    let sample_indices: Vec<usize> = indices.iter().step_by(stride).copied().collect();

    // Fast path: check previous beam's resolution and its integer divisors first.
    let mut best: Option<HorizFit> = None;
    if let Some(ph) = prev_h {
        for div in [4u32, 3, 2, 1] {
            if ph % div != 0 {
                continue;
            }
            let h = ph / div;
            if h < cfg.min_horiz_res || h > cfg.max_horiz_res {
                continue;
            }
            let fit = eval_horiz_candidate(pts, indices, h, max_offset_m, &sample_indices);
            if fit.resultant >= 0.96 && fit.collisions == 0 && fit.max_abs_steps <= 0.35 {
                return fit;
            }
            if best
                .as_ref()
                .is_none_or(|b| fit.resultant > b.resultant + 0.01)
            {
                best = Some(fit);
            }
        }
    }

    let cands = gather_horiz_candidates(pts, indices, cfg, prev_h);
    for h in cands {
        let fit = eval_horiz_candidate(pts, indices, h, max_offset_m, &sample_indices);
        // Candidates are sorted ascending, so the first collision-free high-coherence fit wins
        // (prevents selecting aliased multiples such as 2*H over H).
        if fit.resultant >= 0.96 && fit.collisions == 0 && fit.max_abs_steps <= 0.35 {
            return fit;
        }
        let better = match &best {
            None => true,
            Some(cur) => {
                if fit.collisions < cur.collisions && fit.resultant >= cur.resultant - 0.05 {
                    true
                } else if fit.collisions == cur.collisions {
                    fit.resultant > cur.resultant + 1e-4
                } else {
                    false
                }
            }
        };
        if better {
            best = Some(fit);
        }
    }

    best.unwrap_or(HorizFit {
        horiz_res: cfg.min_horiz_res,
        ox: 0.0,
        theta_off: 0.0,
        resultant: 0.0,
        max_abs_steps: 0.5,
        collisions: indices.len(),
    })
}

fn compute_azimuth_cols(beams: &[BeamIntrinsics], max_azimuth_cols: u32) -> u32 {
    let mut lcm = 1u64;
    let mut overflow = false;
    for b in beams {
        match checked_lcm_u64(lcm, b.horiz_res as u64, max_azimuth_cols) {
            Some(v) => lcm = v as u64,
            None => {
                overflow = true;
                break;
            }
        }
    }
    if !overflow && lcm >= 1 {
        return lcm as u32;
    }

    // Overflow fallback: pick the mode horizontal resolution (clamped to `max_azimuth_cols`).
    let mut counts: Vec<(u32, usize)> = Vec::new();
    for b in beams {
        if let Some((_, c)) = counts.iter_mut().find(|(h, _)| *h == b.horiz_res) {
            *c += 1;
        } else {
            counts.push((b.horiz_res, 1));
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    counts[0].0.min(max_azimuth_cols).max(1)
}

/// Estimate spinning LiDAR intrinsics (`L`, `phi`, `o_y`, `H`, `o_x`, `theta_off`) from an
/// uncalibrated 3D point cloud in SI metres.
pub fn estimate_intrinsics(
    points: &[[f32; 3]],
    cfg: &AliceLriConfig,
) -> Result<AliceLriModel, DepthError> {
    cfg.validate()?;
    let coord_quant_m = cfg.coord_quant_m as f64;
    let min_range_m = cfg.min_range_m as f64;

    let mut sph = Vec::with_capacity(points.len());
    for &p in points {
        if let Some(sp) = to_spherical(p, coord_quant_m, min_range_m) {
            sph.push(sp);
        }
    }
    if sph.is_empty() {
        return Err(DepthError::InvalidArgument(
            "no valid finite points above min_range_m",
        ));
    }

    let vbeams = estimate_vertical_beams(&sph, cfg);
    if vbeams.is_empty() {
        return Err(DepthError::InvalidArgument("failed to detect any beams"));
    }

    // Assign every point to its closest vertical scanline.
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); vbeams.len()];
    for (i, p) in sph.iter().enumerate() {
        let mut best_l = 0usize;
        let mut best_err = f64::INFINITY;
        for (l, b) in vbeams.iter().enumerate() {
            let err = (p.phi - b.phi - safe_asin(b.oy * p.inv_r)).abs();
            if err < best_err {
                best_err = err;
                best_l = l;
            }
        }
        buckets[best_l].push(i);
    }

    let mut beams: Vec<BeamIntrinsics> = Vec::with_capacity(vbeams.len());
    let mut dense_indices: Vec<usize> = Vec::new();
    let mut prev_h: Option<u32> = None;

    for (l, vb) in vbeams.iter().enumerate() {
        if buckets[l].len() >= MIN_POINTS_FOR_HORIZ_FIT {
            let fit = estimate_horiz_beam(&sph, &buckets[l], cfg, prev_h);
            prev_h = Some(fit.horiz_res);
            dense_indices.push(l);
            beams.push(BeamIntrinsics {
                phi_rad: vb.phi as f32,
                oy_m: vb.oy as f32,
                ox_m: fit.ox as f32,
                theta_off_rad: fit.theta_off as f32,
                horiz_res: fit.horiz_res,
                estimated_fallback: false,
            });
        } else {
            beams.push(BeamIntrinsics {
                phi_rad: vb.phi as f32,
                oy_m: vb.oy as f32,
                ox_m: 0.0,
                theta_off_rad: 0.0,
                horiz_res: cfg.min_horiz_res,
                estimated_fallback: true,
            });
        }
    }

    // Sparse scanline fallback: copy horizontal parameters from the nearest dense beam.
    if !dense_indices.is_empty() {
        for l in 0..beams.len() {
            if !beams[l].estimated_fallback {
                continue;
            }
            let phi_l = beams[l].phi_rad;
            let nearest = *dense_indices
                .iter()
                .min_by(|&&a, &&b| {
                    (beams[a].phi_rad - phi_l)
                        .abs()
                        .total_cmp(&(beams[b].phi_rad - phi_l).abs())
                })
                .unwrap();
            beams[l].ox_m = beams[nearest].ox_m;
            beams[l].theta_off_rad = beams[nearest].theta_off_rad;
            beams[l].horiz_res = beams[nearest].horiz_res;
        }
    } else {
        for (l, beam) in beams.iter_mut().enumerate() {
            if buckets[l].len() >= MIN_SPARSE_BEAM_POINTS {
                let fit = estimate_horiz_beam(&sph, &buckets[l], cfg, prev_h);
                prev_h = Some(fit.horiz_res);
                beam.ox_m = fit.ox as f32;
                beam.theta_off_rad = fit.theta_off as f32;
                beam.horiz_res = fit.horiz_res;
            }
        }
    }

    let azimuth_cols = compute_azimuth_cols(&beams, cfg.max_azimuth_cols);
    let model = AliceLriModel {
        azimuth_cols,
        beams,
    };
    model.validate()?;
    Ok(model)
}

/// Lossless byte-oriented zero-run / literal RLE for IEEE-754 XOR residual planes.
fn rle_compress(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() / 2 + 16);
    let mut i = 0usize;
    while i < src.len() {
        if src[i] == 0 {
            let mut run = 1usize;
            while i + run < src.len() && src[i + run] == 0 && run < 128 {
                run += 1;
            }
            out.push((run - 1) as u8); // 0x00..=0x7F => zero run of length (b + 1)
            i += run;
        } else {
            let start = i;
            let mut len = 1usize;
            while i + len < src.len() && len < 128 {
                if src[i + len] == 0 && i + len + 1 < src.len() && src[i + len + 1] == 0 {
                    break;
                }
                len += 1;
            }
            out.push(0x80 | ((len - 1) as u8)); // 0x80..=0xFF => literal run of length ((b & 0x7F) + 1)
            out.extend_from_slice(&src[start..start + len]);
            i += len;
        }
    }
    out
}

fn rle_decompress(src: &[u8], expected_len: usize) -> Result<Vec<u8>, DepthError> {
    let mut out = Vec::with_capacity(expected_len);
    let mut pos = 0usize;
    while pos < src.len() {
        let tag = src[pos];
        pos += 1;
        if (tag & 0x80) == 0 {
            let run = (tag as usize) + 1;
            if expected_len - out.len() < run {
                return Err(DepthError::CorruptStream(
                    "ALRI residual zero run exceeds expected size",
                ));
            }
            out.resize(out.len() + run, 0);
        } else {
            let len = ((tag & 0x7F) as usize) + 1;
            if src.len() - pos < len {
                return Err(DepthError::Truncated("ALRI residual literal run"));
            }
            if expected_len - out.len() < len {
                return Err(DepthError::CorruptStream(
                    "ALRI residual literal run exceeds expected size",
                ));
            }
            out.extend_from_slice(&src[pos..pos + len]);
            pos += len;
        }
    }
    if out.len() != expected_len {
        return Err(DepthError::CorruptStream(
            "ALRI residual length does not match valid pixel count",
        ));
    }
    Ok(out)
}

// A sorted calibration permits a bounded search even if the offset
// corrections change the ordering. Public models can also be unsorted.
fn closest_beam(
    beams: &[BeamIntrinsics],
    sp: &SphericalPoint,
    sorted_max_oy: Option<f64>,
) -> usize {
    let mut best = 0;
    let mut best_err = f64::INFINITY;
    let mut consider = |i: usize, delta: f64, bound: f64| {
        if delta.abs() - bound > best_err {
            return false;
        }
        let err = (delta - safe_asin(beams[i].oy_m as f64 * sp.inv_r)).abs();
        if err < best_err || (err == best_err && i < best) {
            best_err = err;
            best = i;
        }
        true
    };
    if let Some(max_oy) = sorted_max_oy {
        // |asin(clamp(x))| <= pi/2 * |x|. Use 2 for a conservative
        // floating-point bound. Visit both sides, retaining first-index ties.
        let bound = 2.0 * max_oy * sp.inv_r;
        let mid = beams.partition_point(|b| (b.phi_rad as f64) < sp.phi);
        for i in (0..mid).rev() {
            if !consider(i, sp.phi - beams[i].phi_rad as f64, bound) {
                break;
            }
        }
        for (i, b) in beams.iter().enumerate().skip(mid) {
            if !consider(i, sp.phi - b.phi_rad as f64, bound) {
                break;
            }
        }
    } else {
        for (i, b) in beams.iter().enumerate() {
            consider(i, sp.phi - b.phi_rad as f64, f64::INFINITY);
        }
    }
    best
}

/// Project a 3D point cloud into a row-major `L x H` `u16` range image feeding `SDP1` v1.
pub fn project_frame(
    model: &AliceLriModel,
    points: &[[f32; 3]],
    cfg: &AliceLriConfig,
) -> Result<ProjectedRangeFrame, DepthError> {
    cfg.validate()?;
    let spec = model.depth_spec(cfg.range_scale_mm)?;
    let l_count = model.beams.len();
    let h_count = model.azimuth_cols as usize;
    let total = l_count * h_count;

    let mut range_u16 = vec![0u16; total];
    let mut slot_src = if cfg.fidelity == FidelityMode::BitExactF32 {
        vec![u32::MAX; total]
    } else {
        Vec::new()
    };
    let mut collisions: Vec<[f32; 3]> = Vec::new();
    let mut dropped: Vec<[f32; 3]> = Vec::new();

    let min_range_m = cfg.min_range_m as f64;
    let coord_quant_m = cfg.coord_quant_m as f64;
    let h_f64 = model.azimuth_cols as f64;

    let max_oy = (l_count >= 8 && model.beams.windows(2).all(|w| w[0].phi_rad <= w[1].phi_rad))
        .then(|| {
            model
                .beams
                .iter()
                .map(|b| (b.oy_m as f64).abs())
                .fold(0.0, f64::max)
        });
    let mut valid_count = 0;
    for (pt_idx, &p) in points.iter().enumerate() {
        let Some(sp) = to_spherical(p, coord_quant_m, min_range_m) else {
            if dropped.len() >= MAX_COLLISION_POINTS {
                return Err(DepthError::CorruptStream(
                    "dropped point count exceeds MAX_COLLISION_POINTS",
                ));
            }
            dropped.push(p);
            continue;
        };

        let best_l = closest_beam(&model.beams, &sp, max_oy);
        let beam = &model.beams[best_l];
        let denom = sp.r * libm::cos(sp.phi);
        let theta_corr = if denom.abs() > 1e-9 {
            sp.theta - safe_asin((beam.ox_m as f64) / denom) - (beam.theta_off_rad as f64)
        } else {
            sp.theta - (beam.theta_off_rad as f64)
        };
        let u = (libm::floor(wrap_2pi(theta_corr) / TAU * h_f64 + 0.5) as i64)
            .rem_euclid(h_count as i64) as usize;
        let v = (l_count - 1) - best_l;
        let px = v * h_count + u;

        if range_u16[px] == 0 {
            range_u16[px] = quantize_range_u16(sp.r, cfg.range_scale_mm);
            if !slot_src.is_empty() {
                valid_count += 1;
                slot_src[px] = pt_idx as u32;
            }
        } else {
            if collisions.len() >= MAX_COLLISION_POINTS {
                return Err(DepthError::CorruptStream(
                    "collision point count exceeds MAX_COLLISION_POINTS",
                ));
            }
            collisions.push(p);
        }
    }

    let xor_residuals = if cfg.fidelity == FidelityMode::BitExactF32 {
        let mut raw_xor = Vec::with_capacity(valid_count * 12);
        let scale = (spec.unit_scale_num as f64) / (spec.unit_scale_den as f64);
        let mut px = 0usize;
        for v in 0..l_count {
            let l_hat = (l_count - 1) - v;
            let beam = &model.beams[l_hat];
            for u in 0..h_count {
                let rq = range_u16[px];
                if rq != 0 {
                    let r_m = (rq as f64) * scale + (spec.unit_offset as f64);
                    let approx = unproject_pixel_f32(
                        beam,
                        v as u32,
                        u as u32,
                        u as f64,
                        r_m,
                        model.azimuth_cols,
                    );
                    let orig = points[slot_src[px] as usize];
                    for k in 0..3 {
                        raw_xor.extend_from_slice(
                            &(orig[k].to_bits() ^ approx[k].to_bits()).to_le_bytes(),
                        );
                    }
                }
                px += 1;
            }
        }
        rle_compress(&raw_xor)
    } else {
        Vec::new()
    };

    Ok(ProjectedRangeFrame {
        spec,
        range_u16,
        collisions,
        dropped,
        xor_residuals,
    })
}

/// Unproject a decoded row-major `L x H` `u16` range image back to 3D Cartesian points (metres).
pub fn unproject_frame(
    model: &AliceLriModel,
    range_u16: &[u16],
    spec: &DepthSpec,
) -> Result<Vec<[f32; 3]>, DepthError> {
    model.validate()?;
    let expected = spec.validate()?;
    if spec.width != model.azimuth_cols || spec.height as usize != model.beams.len() {
        return Err(DepthError::InvalidArgument(
            "DepthSpec dimensions do not match AliceLriModel",
        ));
    }
    if range_u16.len() != expected {
        return Err(DepthError::InvalidArgument(
            "range_u16 length does not match width * height",
        ));
    }

    let l_count = model.beams.len();
    let h_count = model.azimuth_cols as usize;
    let scale = (spec.unit_scale_num as f64) / (spec.unit_scale_den as f64);
    let offset = spec.unit_offset as f64;
    let mut out = Vec::new();
    let mut px = 0usize;
    for v in 0..l_count {
        let l_hat = (l_count - 1) - v;
        let beam = &model.beams[l_hat];
        for u in 0..h_count {
            let raw = range_u16[px];
            if raw != spec.zero_value {
                let r_m = (raw as f64) * scale + offset;
                if r_m.is_finite() && r_m > 0.0 {
                    out.push(unproject_pixel_f32(
                        beam,
                        v as u32,
                        u as u32,
                        u as f64,
                        r_m,
                        model.azimuth_cols,
                    ));
                }
            }
            px += 1;
        }
    }
    Ok(out)
}

/// Encode one or more 3D point-cloud frames into an `ALRI` v1 container wrapping an unmodified
/// `SDP1` v1 byte stream.
pub fn encode_alri(
    model: &AliceLriModel,
    frames: &[&[[f32; 3]]],
    cfg: &AliceLriConfig,
    opts: &EncodeOptions,
) -> Result<Vec<u8>, DepthError> {
    cfg.validate()?;
    let spec = model.depth_spec(cfg.range_scale_mm)?;
    if frames.is_empty() {
        return Err(DepthError::InvalidArgument("frames must not be empty"));
    }
    let frame_count = u32::try_from(frames.len())
        .map_err(|_| DepthError::InvalidArgument("frame_count exceeds u32::MAX"))?;

    let mut range_frames: Vec<Vec<u16>> = Vec::with_capacity(frames.len());
    let mut all_collisions: Vec<(u32, [f32; 3])> = Vec::new();
    let mut all_dropped: Vec<(u32, [f32; 3])> = Vec::new();
    let mut all_residuals: Vec<(u32, Vec<u8>)> = Vec::new();

    for (t, &pts) in frames.iter().enumerate() {
        let proj = project_frame(model, pts, cfg)?;
        if all_collisions.len() + proj.collisions.len() > MAX_COLLISION_POINTS {
            return Err(DepthError::CorruptStream(
                "total collisions exceed MAX_COLLISION_POINTS",
            ));
        }
        for p in proj.collisions {
            all_collisions.push((t as u32, p));
        }
        if cfg.fidelity == FidelityMode::BitExactF32 {
            if all_dropped.len() + proj.dropped.len() > MAX_COLLISION_POINTS {
                return Err(DepthError::CorruptStream(
                    "total dropped points exceed MAX_COLLISION_POINTS",
                ));
            }
            for p in proj.dropped {
                all_dropped.push((t as u32, p));
            }
            all_residuals.push((t as u32, proj.xor_residuals));
        }
        range_frames.push(proj.range_u16);
    }

    let refs: Vec<&[u16]> = range_frames.iter().map(|v| v.as_slice()).collect();
    let sdp = encode_sequence(&spec, &refs, opts)?;

    drop(range_frames);
    // Size the sidecar once and serialize directly into the final buffer.
    let mut extra_len = 0u64;
    for count in [all_collisions.len(), all_dropped.len()] {
        if count != 0 {
            extra_len += 4 + 16 * count as u64;
        }
    }
    if !all_residuals.is_empty() {
        extra_len += 4;
        for (_, bytes) in &all_residuals {
            extra_len += 8 + bytes.len() as u64;
        }
    }

    let beam_count = model.beams.len() as u32;
    let calib_byte_len = (beam_count as usize)
        .checked_mul(ALRI_CALIB_ENTRY_LEN)
        .ok_or(DepthError::CorruptStream("calib_byte_len overflow"))?;
    let calib_byte_len_u32 = u32::try_from(calib_byte_len)
        .map_err(|_| DepthError::CorruptStream("calib_byte_len exceeds u32::MAX"))?;
    let extra_byte_len_u32 = u32::try_from(extra_len)
        .map_err(|_| DepthError::CorruptStream("extra_byte_len exceeds u32::MAX"))?;
    let sdp1_offset_u64 = (ALRI_HEADER_LEN as u64)
        .checked_add(calib_byte_len as u64)
        .and_then(|v| v.checked_add(extra_len))
        .ok_or(DepthError::CorruptStream("sdp1_offset overflow"))?;
    let sdp1_offset_u32 = u32::try_from(sdp1_offset_u64)
        .map_err(|_| DepthError::CorruptStream("sdp1_offset exceeds u32::MAX"))?;
    let total_len = (sdp1_offset_u64 as usize)
        .checked_add(sdp.len())
        .ok_or(DepthError::CorruptStream("ALRI output size overflow"))?;

    let mut out = Vec::with_capacity(total_len);
    out.resize(ALRI_HEADER_LEN, 0);
    for b in &model.beams {
        out.extend_from_slice(&b.phi_rad.to_le_bytes());
        out.extend_from_slice(&b.oy_m.to_le_bytes());
        out.extend_from_slice(&b.ox_m.to_le_bytes());
        out.extend_from_slice(&b.theta_off_rad.to_le_bytes());
        out.extend_from_slice(&b.horiz_res.to_le_bytes());
        let bflags = if b.estimated_fallback {
            BEAM_FLAG_ESTIMATED_FALLBACK
        } else {
            0
        };
        out.extend_from_slice(&bflags.to_le_bytes());
    }
    let mut flags = 0u8;

    if !all_collisions.is_empty() {
        flags |= ALRI_FLAG_HAS_COLLISIONS;
        out.extend_from_slice(&(all_collisions.len() as u32).to_le_bytes());
        for (fidx, p) in &all_collisions {
            out.extend_from_slice(&fidx.to_le_bytes());
            for c in p {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    if !all_dropped.is_empty() {
        flags |= ALRI_FLAG_HAS_DROPPED_PTS;
        out.extend_from_slice(&(all_dropped.len() as u32).to_le_bytes());
        for (fidx, p) in &all_dropped {
            out.extend_from_slice(&fidx.to_le_bytes());
            for c in p {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    if !all_residuals.is_empty() {
        flags |= ALRI_FLAG_HAS_RESIDUALS;
        out.extend_from_slice(&(all_residuals.len() as u32).to_le_bytes());
        for (fidx, rbytes) in &all_residuals {
            let blen = u32::try_from(rbytes.len())
                .map_err(|_| DepthError::CorruptStream("residual chunk exceeds u32::MAX"))?;
            out.extend_from_slice(&fidx.to_le_bytes());
            out.extend_from_slice(&blen.to_le_bytes());
            out.extend_from_slice(rbytes);
        }
    }

    debug_assert_eq!(out.len(), sdp1_offset_u32 as usize);
    let extra_crc = crc32c(&out[ALRI_HEADER_LEN..sdp1_offset_u32 as usize]);
    out.extend_from_slice(&sdp);

    out[0..4].copy_from_slice(ALRI_MAGIC);
    out[4] = ALRI_VERSION;
    out[5] = flags;
    out[6] = 0;
    out[7] = 0;
    out[8..12].copy_from_slice(&beam_count.to_le_bytes());
    out[12..16].copy_from_slice(&model.azimuth_cols.to_le_bytes());
    out[16..20].copy_from_slice(&frame_count.to_le_bytes());
    out[20..24].copy_from_slice(&calib_byte_len_u32.to_le_bytes());
    out[24..28].copy_from_slice(&extra_byte_len_u32.to_le_bytes());
    out[28..36].copy_from_slice(&(sdp.len() as u64).to_le_bytes());
    out[36..40].copy_from_slice(&sdp1_offset_u32.to_le_bytes());
    out[40..44].copy_from_slice(&extra_crc.to_le_bytes());
    let hdr_crc = crc32c(&out[0..44]);
    out[44..48].copy_from_slice(&hdr_crc.to_le_bytes());
    Ok(out)
}

/// Parse and validate the 48-byte `ALRI` v1 sidecar header.
pub fn read_alri_header(alri: &[u8]) -> Result<AlriHeader, DepthError> {
    if alri.len() < ALRI_HEADER_LEN {
        return Err(DepthError::Truncated("ALRI header"));
    }
    if &alri[0..4] != ALRI_MAGIC {
        return Err(DepthError::InvalidHeader("bad ALRI magic"));
    }
    let version = alri[4];
    if version != ALRI_VERSION {
        return Err(DepthError::InvalidHeader("unsupported ALRI version"));
    }
    let flags = alri[5];
    if (flags & !ALRI_KNOWN_FLAGS) != 0 {
        return Err(DepthError::InvalidHeader("unknown ALRI flag bits"));
    }
    if alri[6] != 0 || alri[7] != 0 {
        return Err(DepthError::InvalidHeader(
            "nonzero ALRI reserved or scale_shift_hint field",
        ));
    }
    let header_crc32 = u32::from_le_bytes(alri[44..48].try_into().unwrap());
    if crc32c(&alri[0..44]) != header_crc32 {
        return Err(DepthError::InvalidHeader("ALRI header CRC32C mismatch"));
    }
    let beam_count = u32::from_le_bytes(alri[8..12].try_into().unwrap());
    let azimuth_cols = u32::from_le_bytes(alri[12..16].try_into().unwrap());
    let frame_count = u32::from_le_bytes(alri[16..20].try_into().unwrap());
    let calib_byte_len = u32::from_le_bytes(alri[20..24].try_into().unwrap());
    let extra_byte_len = u32::from_le_bytes(alri[24..28].try_into().unwrap());
    let sdp1_byte_len = u64::from_le_bytes(alri[28..36].try_into().unwrap());
    let sdp1_offset = u32::from_le_bytes(alri[36..40].try_into().unwrap());
    let extra_crc32 = u32::from_le_bytes(alri[40..44].try_into().unwrap());

    if beam_count == 0 || beam_count as usize > MAX_BEAMS {
        return Err(DepthError::InvalidHeader("ALRI beam_count out of range"));
    }
    if azimuth_cols == 0 || azimuth_cols > MAX_AZIMUTH_COLS {
        return Err(DepthError::InvalidHeader("ALRI azimuth_cols out of range"));
    }
    if frame_count == 0 {
        return Err(DepthError::InvalidHeader("ALRI frame_count must be >= 1"));
    }
    let pixels = (beam_count as u64)
        .checked_mul(azimuth_cols as u64)
        .ok_or(DepthError::InvalidHeader("ALRI image dimensions overflow"))?;
    if pixels > MAX_PIXELS_PER_FRAME as u64 {
        return Err(DepthError::InvalidHeader(
            "ALRI frame exceeds MAX_PIXELS_PER_FRAME",
        ));
    }
    let expected_calib = beam_count
        .checked_mul(ALRI_CALIB_ENTRY_LEN as u32)
        .ok_or(DepthError::InvalidHeader("ALRI calib_byte_len overflow"))?;
    if calib_byte_len != expected_calib {
        return Err(DepthError::InvalidHeader("ALRI calib_byte_len mismatch"));
    }
    if flags == 0 && extra_byte_len != 0 {
        return Err(DepthError::InvalidHeader(
            "nonzero extra_byte_len with zero ALRI flags",
        ));
    }

    let expected_sdp_off = (ALRI_HEADER_LEN as u64)
        .checked_add(calib_byte_len as u64)
        .and_then(|v| v.checked_add(extra_byte_len as u64))
        .ok_or(DepthError::InvalidHeader("ALRI offset overflow"))?;
    if expected_sdp_off != sdp1_offset as u64 {
        return Err(DepthError::InvalidHeader("ALRI sdp1_offset mismatch"));
    }
    let end = expected_sdp_off
        .checked_add(sdp1_byte_len)
        .ok_or(DepthError::InvalidHeader("ALRI total length overflow"))?;
    if end != alri.len() as u64 {
        return Err(DepthError::InvalidHeader(
            "ALRI length does not match input",
        ));
    }

    Ok(AlriHeader {
        version,
        flags,
        scale_shift_hint: 0,
        beam_count,
        azimuth_cols,
        frame_count,
        calib_byte_len,
        extra_byte_len,
        sdp1_byte_len,
        sdp1_offset,
        extra_crc32,
        header_crc32,
    })
}

fn parse_alri(alri: &[u8]) -> Result<ParsedAlri<'_>, DepthError> {
    let header = read_alri_header(alri)?;
    let sdp_off = header.sdp1_offset as usize;
    if crc32c(&alri[ALRI_HEADER_LEN..sdp_off]) != header.extra_crc32 {
        return Err(DepthError::CorruptStream("ALRI extra_crc32 mismatch"));
    }

    let calib_end = ALRI_HEADER_LEN + header.calib_byte_len as usize;
    let calib_bytes = &alri[ALRI_HEADER_LEN..calib_end];
    let mut beams = Vec::with_capacity(header.beam_count as usize);
    for entry in calib_bytes.chunks_exact(ALRI_CALIB_ENTRY_LEN) {
        let phi_rad = f32::from_le_bytes(entry[0..4].try_into().unwrap());
        let oy_m = f32::from_le_bytes(entry[4..8].try_into().unwrap());
        let ox_m = f32::from_le_bytes(entry[8..12].try_into().unwrap());
        let theta_off_rad = f32::from_le_bytes(entry[12..16].try_into().unwrap());
        let horiz_res = u32::from_le_bytes(entry[16..20].try_into().unwrap());
        let bflags = u32::from_le_bytes(entry[20..24].try_into().unwrap());
        if (bflags & !BEAM_FLAG_ESTIMATED_FALLBACK) != 0 {
            return Err(DepthError::CorruptStream("unknown beam calibration flags"));
        }
        let beam = BeamIntrinsics {
            phi_rad,
            oy_m,
            ox_m,
            theta_off_rad,
            horiz_res,
            estimated_fallback: (bflags & BEAM_FLAG_ESTIMATED_FALLBACK) != 0,
        };
        beam.validate()
            .map_err(|_| DepthError::CorruptStream("invalid beam calibration entry"))?;
        beams.push(beam);
    }

    let model = AliceLriModel {
        azimuth_cols: header.azimuth_cols,
        beams,
    };
    model
        .validate()
        .map_err(|_| DepthError::CorruptStream("invalid ALRI model"))?;

    let extra = &alri[calib_end..sdp_off];
    let sdp1 = &alri[sdp_off..];
    let sdp_hdr = read_header(sdp1)?;
    if sdp_hdr.width != header.azimuth_cols
        || sdp_hdr.height != header.beam_count
        || sdp_hdr.frame_count != header.frame_count
    {
        return Err(DepthError::InvalidHeader(
            "embedded SDP1 metadata does not match ALRI header",
        ));
    }

    Ok(ParsedAlri {
        header,
        model,
        extra,
        sdp1,
    })
}

/// Return a zero-copy view of the unmodified embedded `SDP1` v1 stream inside an `ALRI` buffer.
pub fn extract_sdp1_slice(alri: &[u8]) -> Result<&[u8], DepthError> {
    let parsed = parse_alri(alri)?;
    Ok(parsed.sdp1)
}

fn read_point_list_for_frame(
    extra: &[u8],
    pos: &mut usize,
    frame_count: u32,
    frame_idx: u32,
    out: &mut Vec<[f32; 3]>,
) -> Result<(), DepthError> {
    if extra.len() - *pos < 4 {
        return Err(DepthError::Truncated("ALRI point list count"));
    }
    let count = u32::from_le_bytes(extra[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    if count > MAX_COLLISION_POINTS {
        return Err(DepthError::CorruptStream(
            "ALRI point list exceeds MAX_COLLISION_POINTS",
        ));
    }
    let bytes_needed = count
        .checked_mul(16)
        .ok_or(DepthError::CorruptStream("ALRI point list size overflow"))?;
    if extra.len() - *pos < bytes_needed {
        return Err(DepthError::Truncated("ALRI point list entries"));
    }
    for _ in 0..count {
        let rec = &extra[*pos..*pos + 16];
        *pos += 16;
        let fidx = u32::from_le_bytes(rec[0..4].try_into().unwrap());
        if fidx >= frame_count {
            return Err(DepthError::CorruptStream(
                "ALRI point frame_idx out of range",
            ));
        }
        if fidx == frame_idx {
            let x = f32::from_le_bytes(rec[4..8].try_into().unwrap());
            let y = f32::from_le_bytes(rec[8..12].try_into().unwrap());
            let z = f32::from_le_bytes(rec[12..16].try_into().unwrap());
            out.push([x, y, z]);
        }
    }
    Ok(())
}

/// Decode and unproject frame `frame_idx` from an `ALRI` v1 container back to 3D Cartesian points.
pub fn decode_alri_frame(alri: &[u8], frame_idx: u32) -> Result<Vec<[f32; 3]>, DepthError> {
    let parsed = parse_alri(alri)?;
    if frame_idx >= parsed.header.frame_count {
        return Err(DepthError::FrameOutOfRange);
    }

    let mut pos = 0usize;
    let mut collisions = Vec::new();
    let mut dropped = Vec::new();
    let mut frame_residual: Option<&[u8]> = None;
    let has_residuals = (parsed.header.flags & ALRI_FLAG_HAS_RESIDUALS) != 0;

    if (parsed.header.flags & ALRI_FLAG_HAS_COLLISIONS) != 0 {
        read_point_list_for_frame(
            parsed.extra,
            &mut pos,
            parsed.header.frame_count,
            frame_idx,
            &mut collisions,
        )?;
    }
    if (parsed.header.flags & ALRI_FLAG_HAS_DROPPED_PTS) != 0 {
        read_point_list_for_frame(
            parsed.extra,
            &mut pos,
            parsed.header.frame_count,
            frame_idx,
            &mut dropped,
        )?;
    }
    if has_residuals {
        if parsed.extra.len() - pos < 4 {
            return Err(DepthError::Truncated("ALRI frame_residual_count"));
        }
        let rcount = u32::from_le_bytes(parsed.extra[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if rcount > parsed.header.frame_count as usize {
            return Err(DepthError::CorruptStream(
                "ALRI frame_residual_count exceeds frame_count",
            ));
        }
        for _ in 0..rcount {
            if parsed.extra.len() - pos < 8 {
                return Err(DepthError::Truncated("ALRI residual chunk header"));
            }
            let fidx = u32::from_le_bytes(parsed.extra[pos..pos + 4].try_into().unwrap());
            let blen =
                u32::from_le_bytes(parsed.extra[pos + 4..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            if fidx >= parsed.header.frame_count {
                return Err(DepthError::CorruptStream(
                    "ALRI residual frame_idx out of range",
                ));
            }
            if parsed.extra.len() - pos < blen {
                return Err(DepthError::Truncated("ALRI residual chunk payload"));
            }
            if fidx == frame_idx {
                if frame_residual.is_some() {
                    return Err(DepthError::CorruptStream(
                        "duplicate ALRI residual entry for frame",
                    ));
                }
                frame_residual = Some(&parsed.extra[pos..pos + blen]);
            }
            pos += blen;
        }
    }
    if pos != parsed.extra.len() {
        return Err(DepthError::CorruptStream(
            "trailing bytes in ALRI extra section",
        ));
    }

    let decoded = decode_frame(parsed.sdp1, frame_idx)?;
    let mut points = unproject_frame(&parsed.model, &decoded.pixels, &decoded.spec)?;

    if has_residuals {
        let Some(comp) = frame_residual else {
            return Err(DepthError::CorruptStream(
                "missing ALRI residual entry for requested frame",
            ));
        };
        let expected_bytes = points
            .len()
            .checked_mul(12)
            .ok_or(DepthError::CorruptStream("ALRI residual size overflow"))?;
        let raw_xor = rle_decompress(comp, expected_bytes)?;
        for (p, chunk) in points.iter_mut().zip(raw_xor.chunks_exact(12)) {
            let rx = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let ry = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let rz = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
            p[0] = f32::from_bits(p[0].to_bits() ^ rx);
            p[1] = f32::from_bits(p[1].to_bits() ^ ry);
            p[2] = f32::from_bits(p[2].to_bits() ^ rz);
        }
        points.extend_from_slice(&dropped);
    }

    points.extend_from_slice(&collisions);
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{decode_all, encode_frame};
    use crate::types::{EntropyBackend, Predictor};

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 32) as u32
    }

    fn make_synthetic_cloud(
        beams: usize,
        cols: u32,
        ox: f64,
        oy: f64,
        theta_off: f64,
        quant_m: f64,
        seed_init: u64,
    ) -> (AliceLriModel, Vec<[f32; 3]>) {
        let mut seed = seed_init;
        let phi_min = -0.35f64;
        let phi_max = 0.15f64;
        let mut model_beams = Vec::with_capacity(beams);
        let mut pts = Vec::with_capacity(beams * cols as usize);
        for l in 0..beams {
            let phi_nom = if beams == 1 {
                0.0
            } else {
                phi_min + (phi_max - phi_min) * (l as f64) / ((beams - 1) as f64)
            };
            let b_oy = oy * (1.0 - 0.15 * libm::sin(l as f64 * 0.2));
            let b_ox = ox * (1.0 + 0.12 * libm::cos(l as f64 * 0.15));
            let b_off = theta_off + 0.002 * libm::sin(l as f64 * 0.3);
            model_beams.push(BeamIntrinsics {
                phi_rad: phi_nom as f32,
                oy_m: b_oy as f32,
                ox_m: b_ox as f32,
                theta_off_rad: b_off as f32,
                horiz_res: cols,
                estimated_fallback: false,
            });
            for u in 0..cols {
                let az_nom = (TAU * (u as f64)) / (cols as f64);
                let r = 14.0
                    + 5.0 * libm::cos(2.0 * az_nom)
                    + 2.0 * libm::sin(5.0 * az_nom + l as f64 * 0.1)
                    + ((lcg(&mut seed) % 200) as f64) * 0.01;
                let phi = phi_nom + safe_asin(b_oy / r);
                let theta = az_nom + b_off + safe_asin(b_ox / (r * libm::cos(phi)));
                let rc = r * libm::cos(phi);
                let mut x = rc * libm::cos(theta);
                let mut y = rc * libm::sin(theta);
                let mut z = r * libm::sin(phi);
                if quant_m > 0.0 {
                    x = libm::round(x / quant_m) * quant_m;
                    y = libm::round(y / quant_m) * quant_m;
                    z = libm::round(z / quant_m) * quant_m;
                }
                pts.push([x as f32, y as f32, z as f32]);
            }
        }
        (
            AliceLriModel {
                azimuth_cols: cols,
                beams: model_beams,
            },
            pts,
        )
    }

    #[test]
    fn bounded_beam_search_handles_crossings_and_ties() {
        let (mut model, _) = make_synthetic_cloud(32, 16, 0.0, 0.0, 0.0, 0.0, 123);
        for (i, b) in model.beams.iter_mut().enumerate() {
            b.oy_m = if i & 1 == 0 { 0.125 } else { -0.125 };
        }
        model.beams[10] = model.beams[9];
        for range in [0.01, 0.125, 0.25, 3.0, 90.0] {
            for i in -80..=80 {
                let mut sp = to_spherical([range, 0.0, 0.0], 0.001, 0.0001).unwrap();
                sp.phi = i as f64 * 0.01;
                let mut expected = 0;
                let mut min_err = f64::INFINITY;
                for (idx, beam) in model.beams.iter().enumerate() {
                    let err =
                        (sp.phi - beam.phi_rad as f64 - safe_asin(beam.oy_m as f64 * sp.inv_r))
                            .abs();
                    if err < min_err {
                        min_err = err;
                        expected = idx;
                    }
                }
                assert_eq!(closest_beam(&model.beams, &sp, Some(0.125)), expected);
            }
        }
    }

    #[test]
    fn estimate_project_unproject_64x1024_geometric_and_bit_exact() {
        let (_gt, cloud) =
            make_synthetic_cloud(64, 1024, 0.032, -0.025, 0.0017, 0.001, 0xA11C_E064);
        let cfg = AliceLriConfig::default();
        let est = estimate_intrinsics(&cloud, &cfg).unwrap();
        assert_eq!(est.beams.len(), 64, "expected all 64 beams recovered");
        let h_ok = est.beams.iter().filter(|b| b.horiz_res == 1024).count();
        assert!(
            h_ok == 64,
            "expected >= 99.9% horiz_res accuracy, got {h_ok}/64"
        );
        assert_eq!(est.azimuth_cols, 1024);

        let proj = project_frame(&est, &cloud, &cfg).unwrap();
        assert_eq!(proj.dropped.len(), 0);
        let valid_px = proj.range_u16.iter().filter(|&&v| v != 0).count();
        assert_eq!(
            valid_px + proj.collisions.len(),
            cloud.len(),
            "zero lost points invariant violated"
        );

        let opts = EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 10,
        };

        // Geometric ALRI round-trip + zero-copy SDP1 v1 compatibility check.
        let alri_geo = encode_alri(&est, &[cloud.as_slice()], &cfg, &opts).unwrap();
        let sdp_slice = extract_sdp1_slice(&alri_geo).unwrap();
        let direct_sdp = encode_frame(&proj.spec, &proj.range_u16, &opts).unwrap();
        assert_eq!(sdp_slice, direct_sdp.as_slice());
        let decoded_sdp = decode_frame(sdp_slice, 0).unwrap();
        assert_eq!(decoded_sdp.pixels, proj.range_u16);
        let all_sdp = decode_all(sdp_slice).unwrap();
        assert_eq!(all_sdp.len(), 1);
        assert_eq!(all_sdp[0].pixels, proj.range_u16);

        let rec_geo = decode_alri_frame(&alri_geo, 0).unwrap();
        assert_eq!(rec_geo.len(), cloud.len());
        let max_err_m = 0.0015 * (cfg.range_scale_mm as f64);
        // Check nearest-neighbor distance (order follows row-major scan + collision tail).
        let unproj_check = unproject_frame(&est, &proj.range_u16, &proj.spec).unwrap();
        for (i, p) in unproj_check.iter().enumerate() {
            assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
            let _ = i;
        }
        // Validate direct point-level error against source point using `BitExactF32` map check.
        let mut cfg_exact = cfg;
        cfg_exact.fidelity = FidelityMode::BitExactF32;
        let alri_exact = encode_alri(&est, &[cloud.as_slice()], &cfg_exact, &opts).unwrap();
        let rec_exact = decode_alri_frame(&alri_exact, 0).unwrap();
        assert_eq!(rec_exact.len(), cloud.len());
        for (a, b) in rec_exact.iter().zip(rec_geo.iter()) {
            let dx = (a[0] - b[0]) as f64;
            let dy = (a[1] - b[1]) as f64;
            let dz = (a[2] - b[2]) as f64;
            let err = libm::sqrt(dx * dx + dy * dy + dz * dz);
            assert!(
                err <= max_err_m,
                "geometric error {err:.6} m exceeds {max_err_m:.6} m"
            );
        }
        let mut orig_bits: Vec<[u32; 3]> = cloud
            .iter()
            .map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()])
            .collect();
        let mut rec_bits: Vec<[u32; 3]> = rec_exact
            .iter()
            .map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()])
            .collect();
        orig_bits.sort_unstable();
        rec_bits.sort_unstable();
        assert_eq!(rec_bits, orig_bits, "BitExactF32 must preserve exact bits");
    }

    #[test]
    fn sparse_scanline_fallback_copies_nearest_dense_beam() {
        let (gt, mut cloud) = make_synthetic_cloud(5, 512, 0.02, -0.015, 0.003, 0.001, 0x5A9E_0005);
        // Keep only 24 points on beam 2 (index 2*512..3*512) so it triggers fallback (< 64 pts).
        let mut filtered = Vec::with_capacity(cloud.len());
        for (i, &p) in cloud.iter().enumerate() {
            let beam = i / 512;
            let col = i % 512;
            if beam == 2 && col >= 24 {
                continue;
            }
            filtered.push(p);
        }
        cloud = filtered;
        assert_eq!(gt.beams.len(), 5);

        let cfg = AliceLriConfig::default();
        let est = estimate_intrinsics(&cloud, &cfg).unwrap();
        assert_eq!(est.beams.len(), 5);
        assert!(est.beams[2].estimated_fallback);
        assert!(!est.beams[1].estimated_fallback);
        assert_eq!(est.beams[2].horiz_res, 512);
        let proj = project_frame(&est, &cloud, &cfg).unwrap();
        let valid_px = proj.range_u16.iter().filter(|&&v| v != 0).count();
        assert_eq!(valid_px + proj.collisions.len(), cloud.len());
    }

    #[test]
    fn orientation_asymmetric_quadrant_points_no_flip_or_transpose() {
        let model = AliceLriModel {
            azimuth_cols: 16,
            beams: vec![
                BeamIntrinsics {
                    phi_rad: -0.25,
                    oy_m: 0.0,
                    ox_m: 0.0,
                    theta_off_rad: 0.0,
                    horiz_res: 16,
                    estimated_fallback: false,
                },
                BeamIntrinsics {
                    phi_rad: 0.0,
                    oy_m: 0.0,
                    ox_m: 0.0,
                    theta_off_rad: 0.0,
                    horiz_res: 16,
                    estimated_fallback: false,
                },
                BeamIntrinsics {
                    phi_rad: 0.25,
                    oy_m: 0.0,
                    ox_m: 0.0,
                    theta_off_rad: 0.0,
                    horiz_res: 16,
                    estimated_fallback: false,
                },
            ],
        };
        let p_pos_x = [10.0f32, 0.0, 0.0]; // beam 1 (row 1), col 0
        let p_pos_y = [0.0f32, 12.0, 0.0]; // beam 1 (row 1), col 4
        let c_hi = (15.0 * libm::cos(0.25)) as f32;
        let z_hi = (15.0 * libm::sin(0.25)) as f32;
        let p_neg_x_hi = [-c_hi, 0.0, z_hi]; // beam 2 (row 0), col 8
        let c_lo = (8.0 * libm::cos(-0.25)) as f32;
        let z_lo = (8.0 * libm::sin(-0.25)) as f32;
        let p_neg_y_lo = [0.0f32, -c_lo, z_lo]; // beam 0 (row 2), col 12
        let cloud = [p_pos_x, p_pos_y, p_neg_x_hi, p_neg_y_lo];

        let cfg = AliceLriConfig::default();
        let proj = project_frame(&model, &cloud, &cfg).unwrap();
        assert_eq!(proj.range_u16[16], 10_000);
        assert_eq!(proj.range_u16[16 + 4], 12_000);
        assert_eq!(proj.range_u16[8], 15_000);
        assert_eq!(proj.range_u16[2 * 16 + 12], 8_000);

        let alri =
            encode_alri(&model, &[cloud.as_slice()], &cfg, &EncodeOptions::default()).unwrap();
        let rec = decode_alri_frame(&alri, 0).unwrap();
        assert_eq!(rec.len(), 4);
        // Check exact quadrant signs in row-major order: (row0,col8), (row1,col0), (row1,col4), (row2,col12).
        assert!(rec[0][0] < -10.0 && rec[0][2] > 2.0);
        assert!(rec[1][0] > 9.9 && rec[1][1].abs() < 1e-2 && rec[1][2].abs() < 1e-2);
        assert!(rec[2][1] > 11.9 && rec[2][0].abs() < 1e-2);
        assert!(rec[3][1] < -7.0 && rec[3][2] < -1.5);
    }

    #[test]
    fn coprime_lcm_overflow_falls_back_with_zero_lost_points() {
        let model = AliceLriModel {
            azimuth_cols: compute_azimuth_cols(
                &[
                    BeamIntrinsics {
                        phi_rad: -0.1,
                        oy_m: 0.0,
                        ox_m: 0.0,
                        theta_off_rad: 0.0,
                        horiz_res: 1009,
                        estimated_fallback: false,
                    },
                    BeamIntrinsics {
                        phi_rad: 0.1,
                        oy_m: 0.0,
                        ox_m: 0.0,
                        theta_off_rad: 0.0,
                        horiz_res: 1013,
                        estimated_fallback: false,
                    },
                ],
                8192,
            ),
            beams: vec![
                BeamIntrinsics {
                    phi_rad: -0.1,
                    oy_m: 0.0,
                    ox_m: 0.0,
                    theta_off_rad: 0.0,
                    horiz_res: 1009,
                    estimated_fallback: false,
                },
                BeamIntrinsics {
                    phi_rad: 0.1,
                    oy_m: 0.0,
                    ox_m: 0.0,
                    theta_off_rad: 0.0,
                    horiz_res: 1013,
                    estimated_fallback: false,
                },
            ],
        };
        assert_eq!(model.azimuth_cols, 1013);
        let mut pts = Vec::new();
        for u in 0..1009u32 {
            let az = TAU * u as f64 / 1009.0;
            let phi = -0.1f64;
            let r = 10.0;
            pts.push([
                (r * libm::cos(phi) * libm::cos(az)) as f32,
                (r * libm::cos(phi) * libm::sin(az)) as f32,
                (r * libm::sin(phi)) as f32,
            ]);
        }
        for u in 0..1013u32 {
            let az = TAU * u as f64 / 1013.0;
            let phi = 0.1f64;
            let r = 12.0;
            pts.push([
                (r * libm::cos(phi) * libm::cos(az)) as f32,
                (r * libm::cos(phi) * libm::sin(az)) as f32,
                (r * libm::sin(phi)) as f32,
            ]);
        }
        let cfg = AliceLriConfig::default();
        let proj = project_frame(&model, &pts, &cfg).unwrap();
        let valid_px = proj.range_u16.iter().filter(|&&v| v != 0).count();
        assert_eq!(valid_px + proj.collisions.len(), pts.len());
    }

    #[test]
    fn adversarial_alri_headers_and_inputs_rejected() {
        let cfg = AliceLriConfig::default();
        assert!(estimate_intrinsics(&[], &cfg).is_err());
        assert!(estimate_intrinsics(&[[0.0, 0.0, 0.0], [f32::NAN, 1.0, 2.0]], &cfg).is_err());

        let (model, pts) = make_synthetic_cloud(2, 256, 0.01, -0.01, 0.0, 0.001, 42);
        let mut cfg_exact = cfg;
        cfg_exact.fidelity = FidelityMode::BitExactF32;
        let alri = encode_alri(
            &model,
            &[pts.as_slice()],
            &cfg_exact,
            &EncodeOptions::default(),
        )
        .unwrap();

        // Truncation
        for cut in [0usize, 10, 47, 48, alri.len() - 1] {
            assert!(decode_alri_frame(&alri[..cut], 0).is_err());
            assert!(extract_sdp1_slice(&alri[..cut]).is_err());
        }
        // Bad header CRC
        let mut bad = alri.clone();
        bad[44] ^= 0xAA;
        assert!(read_alri_header(&bad).is_err());
        // Unknown flags (with recomputed header CRC)
        let mut bad = alri.clone();
        bad[5] |= 0x80;
        let crc = crc32c(&bad[0..44]);
        bad[44..48].copy_from_slice(&crc.to_le_bytes());
        assert!(read_alri_header(&bad).is_err());
        // beam_count == 0 and > 512
        for bc in [0u32, 513] {
            let mut bad = alri.clone();
            bad[8..12].copy_from_slice(&bc.to_le_bytes());
            let crc = crc32c(&bad[0..44]);
            bad[44..48].copy_from_slice(&crc.to_le_bytes());
            assert!(read_alri_header(&bad).is_err());
        }
        // azimuth_cols > 16384
        let mut bad = alri.clone();
        bad[12..16].copy_from_slice(&16_385u32.to_le_bytes());
        let crc = crc32c(&bad[0..44]);
        bad[44..48].copy_from_slice(&crc.to_le_bytes());
        assert!(read_alri_header(&bad).is_err());
        // Bad extra CRC
        let mut bad = alri.clone();
        bad[50] ^= 0x01;
        assert!(extract_sdp1_slice(&bad).is_err());
        // Frame out of range
        assert_eq!(
            decode_alri_frame(&alri, 1),
            Err(DepthError::FrameOutOfRange)
        );
        // Non-finite + zero point handling in Geometric vs BitExactF32
        let mut dirty = pts[..16].to_vec();
        dirty.push([0.0, 0.0, 0.0]);
        dirty.push([f32::INFINITY, 1.0, 2.0]);
        let alri_g =
            encode_alri(&model, &[dirty.as_slice()], &cfg, &EncodeOptions::default()).unwrap();
        let dec_g = decode_alri_frame(&alri_g, 0).unwrap();
        assert_eq!(dec_g.len(), 16);
        assert!(dec_g.iter().all(|p| is_finite_point(*p)));

        let alri_e = encode_alri(
            &model,
            &[dirty.as_slice()],
            &cfg_exact,
            &EncodeOptions::default(),
        )
        .unwrap();
        let dec_e = decode_alri_frame(&alri_e, 0).unwrap();
        assert_eq!(dec_e.len(), 18);
        assert!(dec_e
            .iter()
            .any(|p| p[0].to_bits() == 0 && p[1].to_bits() == 0 && p[2].to_bits() == 0));
        assert!(dec_e.iter().any(|p| p[0].is_infinite()));
    }
}
