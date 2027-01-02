//! Panic-safe C99 ABI for SubDepthPack (`libsub_depthpack.so.0`).

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_depthpack_core::{
    decode_alri_frame, decode_frame, encode_alri, encode_sequence, estimate_intrinsics,
    extract_sdp1_slice, read_header, AliceLriConfig, AliceLriModel, ChannelKind, DepthSpec,
    EncodeOptions, EntropyBackend, FidelityMode, Predictor,
};

pub const SUB_DEPTHPACK_OK: i32 = 0;
pub const SUB_DEPTHPACK_ERR_NULL: i32 = -1;
pub const SUB_DEPTHPACK_ERR_ARG: i32 = -2;
pub const SUB_DEPTHPACK_ERR_CODEC: i32 = -3;
pub const SUB_DEPTHPACK_ERR_PANIC: i32 = -4;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_CSTR: &[u8] = b"internal panic\0";

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubDepthpackEncodeOpts {
    pub channel_kind: u8,
    pub predictor: u8,
    pub backend: u8,
    pub quant_step: u16,
    pub zero_value: u16,
    pub unit_scale_num: u32,
    pub unit_scale_den: u32,
    pub unit_offset: i32,
    pub keyframe_interval: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubDepthpackInfo {
    pub version: u8,
    pub channel_kind: u8,
    pub predictor: u8,
    pub entropy_backend: u8,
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

enum Slot {
    Empty,
    Static(&'static [u8]),
    Owned(CString),
}

thread_local! {
    static LAST_ERROR: RefCell<Slot> = const { RefCell::new(Slot::Empty) };
    static LAST_CODE: RefCell<i32> = const { RefCell::new(0) };
}

fn clear_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = Slot::Empty;
        }
    });
    set_code(SUB_DEPTHPACK_OK);
}

fn set_code(code: i32) {
    let _ = LAST_CODE.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = code;
        }
    });
}

fn set_static(msg: &'static [u8]) {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = Slot::Static(msg);
        }
    });
}

fn set_error(code: i32, msg: impl Into<String>) {
    set_code(code);
    let mut text = msg.into();
    if text.as_bytes().contains(&0) {
        text = text.replace('\0', " ");
    }
    let slot = match CString::new(text) {
        Ok(c) => Slot::Owned(c),
        Err(_) => Slot::Static(b"codec error\0"),
    };
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut g) = cell.try_borrow_mut() {
            *g = slot;
        }
    });
}

fn record_panic(payload: Box<dyn std::any::Any + Send>) {
    set_code(SUB_DEPTHPACK_ERR_PANIC);
    set_static(PANIC_CSTR);
    let _ = catch_unwind(AssertUnwindSafe(move || {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("internal panic: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("internal panic: {s}")
        } else {
            "internal panic".to_string()
        };
        set_error(SUB_DEPTHPACK_ERR_PANIC, msg);
        drop(payload);
    }));
}

#[no_mangle]
pub extern "C" fn sub_depthpack_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

#[no_mangle]
pub extern "C" fn sub_depthpack_error() -> *const c_char {
    let res = catch_unwind(|| {
        LAST_ERROR
            .try_with(|slot| match slot.try_borrow() {
                Ok(g) => match &*g {
                    Slot::Empty => EMPTY_CSTR.as_ptr().cast::<c_char>(),
                    Slot::Static(b) => b.as_ptr().cast::<c_char>(),
                    Slot::Owned(c) => c.as_ptr(),
                },
                Err(_) => EMPTY_CSTR.as_ptr().cast::<c_char>(),
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
    });
    match res {
        Ok(p) => p,
        Err(payload) => {
            record_panic(payload);
            PANIC_CSTR.as_ptr().cast::<c_char>()
        }
    }
}

#[no_mangle]
pub extern "C" fn sub_depthpack_error_code() -> i32 {
    LAST_CODE
        .try_with(|slot| {
            slot.try_borrow()
                .map(|g| *g)
                .unwrap_or(SUB_DEPTHPACK_ERR_PANIC)
        })
        .unwrap_or(SUB_DEPTHPACK_ERR_PANIC)
}

/// # Safety
/// - `pixels` must be non-null, properly aligned for `u16`, and point to
///   `width * height * frame_count` initialized `u16` samples valid for reads for the
///   duration of the call.
/// - `opts` may be NULL; if non-null, it must be properly aligned and point to an
///   initialized `SubDepthpackEncodeOpts` valid for reads for the duration of the call.
/// - `out` and `out_len` must be non-null, properly aligned, writable pointers that do
///   not alias each other or any input buffer (`pixels`, `opts`).
/// - On `SUB_DEPTHPACK_OK`, ownership of the `*out_len`-byte buffer written to `*out`
///   transfers to the caller, who must release it exactly once with
///   [`sub_depthpack_free`]`(*out, *out_len)`.
#[no_mangle]
pub unsafe extern "C" fn sub_depthpack_encode_u16(
    pixels: *const u16,
    width: u32,
    height: u32,
    frame_count: u32,
    opts: *const SubDepthpackEncodeOpts,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if pixels.is_null() || out.is_null() || out_len.is_null() {
            set_error(SUB_DEPTHPACK_ERR_NULL, "null pointer argument");
            return SUB_DEPTHPACK_ERR_NULL;
        }
        if !pixels.is_aligned()
            || !out.is_aligned()
            || !out_len.is_aligned()
            || (!opts.is_null() && !opts.is_aligned())
        {
            set_error(SUB_DEPTHPACK_ERR_ARG, "misaligned pointer argument");
            return SUB_DEPTHPACK_ERR_ARG;
        }
        if frame_count == 0 {
            set_error(SUB_DEPTHPACK_ERR_ARG, "frame_count must be >= 1");
            return SUB_DEPTHPACK_ERR_ARG;
        }

        let (spec, enc_opts) = if opts.is_null() {
            (DepthSpec::new(width, height), EncodeOptions::default())
        } else {
            let raw = unsafe { *opts };
            let channel_kind = match ChannelKind::from_u8(raw.channel_kind) {
                Ok(v) => v,
                Err(e) => {
                    set_error(SUB_DEPTHPACK_ERR_ARG, e.to_string());
                    return SUB_DEPTHPACK_ERR_ARG;
                }
            };
            let predictor = match Predictor::from_u8(raw.predictor) {
                Ok(v) => v,
                Err(e) => {
                    set_error(SUB_DEPTHPACK_ERR_ARG, e.to_string());
                    return SUB_DEPTHPACK_ERR_ARG;
                }
            };
            let backend = match EntropyBackend::from_u8(raw.backend) {
                Ok(v) => v,
                Err(e) => {
                    set_error(SUB_DEPTHPACK_ERR_ARG, e.to_string());
                    return SUB_DEPTHPACK_ERR_ARG;
                }
            };
            let spec = DepthSpec {
                width,
                height,
                channel_kind,
                zero_value: raw.zero_value,
                unit_scale_num: raw.unit_scale_num,
                unit_scale_den: raw.unit_scale_den,
                unit_offset: raw.unit_offset,
            };
            let enc_opts = EncodeOptions {
                predictor,
                backend,
                quant_step: raw.quant_step,
                keyframe_interval: raw.keyframe_interval,
            };
            (spec, enc_opts)
        };

        let per_frame = match spec.validate() {
            Ok(n) => n,
            Err(e) => {
                set_error(SUB_DEPTHPACK_ERR_ARG, e.to_string());
                return SUB_DEPTHPACK_ERR_ARG;
            }
        };
        let total_samples = match per_frame.checked_mul(frame_count as usize) {
            Some(n) if n <= (isize::MAX as usize) / 2 => n,
            _ => {
                set_error(SUB_DEPTHPACK_ERR_ARG, "total sample count overflow");
                return SUB_DEPTHPACK_ERR_ARG;
            }
        };

        let all_pixels = unsafe { slice::from_raw_parts(pixels, total_samples) };
        let frames: Vec<&[u16]> = all_pixels.chunks_exact(per_frame).collect();
        match encode_sequence(&spec, &frames, &enc_opts) {
            Ok(bytes) => {
                let mut boxed = bytes.into_boxed_slice();
                let len = boxed.len();
                let ptr = boxed.as_mut_ptr();
                core::mem::forget(boxed);
                unsafe {
                    out.write(ptr);
                    out_len.write(len);
                }
                clear_error();
                SUB_DEPTHPACK_OK
            }
            Err(e) => {
                set_error(SUB_DEPTHPACK_ERR_CODEC, e.to_string());
                SUB_DEPTHPACK_ERR_CODEC
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_DEPTHPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// - `sdp` must be non-null and point to `sdp_len` initialized bytes (`1 <= sdp_len <= isize::MAX`)
///   valid for reads for the duration of the call.
/// - `out_pixels` and `out_count` must be non-null, properly aligned, writable pointers.
/// - `out_width` and `out_height` may be NULL; if non-null, each must be properly aligned
///   and writable.
/// - All non-null output pointers must be mutually non-aliasing and must not overlap `sdp`.
/// - On `SUB_DEPTHPACK_OK`, ownership of the `*out_count`-element `u16` buffer written to
///   `*out_pixels` transfers to the caller, who must release it exactly once with
///   [`sub_depthpack_free_u16`]`(*out_pixels, *out_count)`.
#[no_mangle]
pub unsafe extern "C" fn sub_depthpack_decode_u16(
    sdp: *const u8,
    sdp_len: usize,
    frame_idx: u32,
    out_pixels: *mut *mut u16,
    out_count: *mut usize,
    out_width: *mut u32,
    out_height: *mut u32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if sdp.is_null() || out_pixels.is_null() || out_count.is_null() {
            set_error(SUB_DEPTHPACK_ERR_NULL, "null pointer argument");
            return SUB_DEPTHPACK_ERR_NULL;
        }
        if !out_pixels.is_aligned()
            || !out_count.is_aligned()
            || (!out_width.is_null() && !out_width.is_aligned())
            || (!out_height.is_null() && !out_height.is_aligned())
        {
            set_error(SUB_DEPTHPACK_ERR_ARG, "misaligned pointer argument");
            return SUB_DEPTHPACK_ERR_ARG;
        }
        if sdp_len == 0 || sdp_len > isize::MAX as usize {
            set_error(SUB_DEPTHPACK_ERR_ARG, "invalid sdp_len");
            return SUB_DEPTHPACK_ERR_ARG;
        }
        let bytes = unsafe { slice::from_raw_parts(sdp, sdp_len) };
        match decode_frame(bytes, frame_idx) {
            Ok(frame) => {
                let width = frame.spec.width;
                let height = frame.spec.height;
                let mut boxed = frame.pixels.into_boxed_slice();
                let count = boxed.len();
                let ptr = boxed.as_mut_ptr();
                core::mem::forget(boxed);
                unsafe {
                    out_pixels.write(ptr);
                    out_count.write(count);
                    if !out_width.is_null() {
                        out_width.write(width);
                    }
                    if !out_height.is_null() {
                        out_height.write(height);
                    }
                }
                clear_error();
                SUB_DEPTHPACK_OK
            }
            Err(e) => {
                set_error(SUB_DEPTHPACK_ERR_CODEC, e.to_string());
                SUB_DEPTHPACK_ERR_CODEC
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_DEPTHPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// - `sdp` must be non-null and point to `sdp_len` initialized bytes (`1 <= sdp_len <= isize::MAX`)
///   valid for reads for the duration of the call.
/// - `out_info` must be non-null, properly aligned, writable, and must not overlap `sdp`.
#[no_mangle]
pub unsafe extern "C" fn sub_depthpack_info(
    sdp: *const u8,
    sdp_len: usize,
    out_info: *mut SubDepthpackInfo,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if sdp.is_null() || out_info.is_null() {
            set_error(SUB_DEPTHPACK_ERR_NULL, "null pointer argument");
            return SUB_DEPTHPACK_ERR_NULL;
        }
        if !out_info.is_aligned() {
            set_error(SUB_DEPTHPACK_ERR_ARG, "misaligned out_info pointer");
            return SUB_DEPTHPACK_ERR_ARG;
        }
        if sdp_len == 0 || sdp_len > isize::MAX as usize {
            set_error(SUB_DEPTHPACK_ERR_ARG, "invalid sdp_len");
            return SUB_DEPTHPACK_ERR_ARG;
        }
        let bytes = unsafe { slice::from_raw_parts(sdp, sdp_len) };
        match read_header(bytes) {
            Ok(hdr) => {
                let info = SubDepthpackInfo {
                    version: hdr.version,
                    channel_kind: hdr.channel_kind as u8,
                    predictor: hdr.predictor as u8,
                    entropy_backend: hdr.entropy_backend as u8,
                    width: hdr.width,
                    height: hdr.height,
                    frame_count: hdr.frame_count,
                    quant_step: hdr.quant_step,
                    zero_value: hdr.zero_value,
                    unit_scale_num: hdr.unit_scale_num,
                    unit_scale_den: hdr.unit_scale_den,
                    unit_offset: hdr.unit_offset,
                    total_payload: hdr.total_payload,
                    header_crc32: hdr.header_crc32,
                };
                unsafe {
                    out_info.write(info);
                }
                clear_error();
                SUB_DEPTHPACK_OK
            }
            Err(e) => {
                set_error(SUB_DEPTHPACK_ERR_CODEC, e.to_string());
                SUB_DEPTHPACK_ERR_CODEC
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_DEPTHPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// - `buf` may be NULL (in which case this function is a no-op).
/// - If non-null, `buf` must be the exact pointer returned via `*out` by
///   [`sub_depthpack_encode_u16`] with the exact matching `len` (`*out_len`).
/// - Each returned buffer must be freed at most once (no double-free, interior pointer,
///   use-after-free, or foreign allocator pointer), and must never be passed to C `free()`
///   or [`sub_depthpack_free_u16`].
#[no_mangle]
pub unsafe extern "C" fn sub_depthpack_free(buf: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() || len > isize::MAX as usize {
            return;
        }
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(buf, len)));
        }
    }));
}

/// # Safety
/// - `buf` may be NULL (in which case this function is a no-op).
/// - If non-null, `buf` must be the exact pointer returned via `*out_pixels` by
///   [`sub_depthpack_decode_u16`] with the exact matching `count` (`*out_count`).
/// - Each returned buffer must be freed at most once (no double-free, interior pointer,
///   use-after-free, or foreign allocator pointer), and must never be passed to C `free()`
///   or [`sub_depthpack_free`].
#[no_mangle]
pub unsafe extern "C" fn sub_depthpack_free_u16(buf: *mut u16, count: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null()
            || !buf.is_aligned()
            || count > (isize::MAX as usize) / core::mem::size_of::<u16>()
        {
            return;
        }
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(buf, count)));
        }
    }));
}

pub const SUB_DEPTHPACK_ALICE_FIDELITY_GEOMETRIC: u8 = 0;
pub const SUB_DEPTHPACK_ALICE_FIDELITY_BIT_EXACT_F32: u8 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubDepthpackAliceConfig {
    pub coord_quant_m: f32,
    pub min_range_m: f32,
    pub max_offset_m: f32,
    pub min_horiz_res: u32,
    pub max_horiz_res: u32,
    pub max_azimuth_cols: u32,
    pub range_scale_mm: u16,
    pub fidelity: u8,
    pub reserved: u8,
}

pub struct SubDepthpackAliceModel {
    inner: AliceLriModel,
}

fn parse_alice_config(
    cfg: *const SubDepthpackAliceConfig,
) -> Result<AliceLriConfig, (i32, String)> {
    if cfg.is_null() {
        return Ok(AliceLriConfig::default());
    }
    if !cfg.is_aligned() {
        return Err((SUB_DEPTHPACK_ERR_ARG, "misaligned cfg pointer".to_string()));
    }
    let raw = unsafe { *cfg };
    if raw.reserved != 0 {
        return Err((
            SUB_DEPTHPACK_ERR_ARG,
            "reserved field in SubDepthpackAliceConfig must be 0".to_string(),
        ));
    }
    let fidelity = match raw.fidelity {
        SUB_DEPTHPACK_ALICE_FIDELITY_GEOMETRIC => FidelityMode::Geometric,
        SUB_DEPTHPACK_ALICE_FIDELITY_BIT_EXACT_F32 => FidelityMode::BitExactF32,
        _ => {
            return Err((
                SUB_DEPTHPACK_ERR_ARG,
                "invalid ALICE fidelity mode".to_string(),
            ))
        }
    };
    let parsed = AliceLriConfig {
        coord_quant_m: raw.coord_quant_m,
        min_range_m: raw.min_range_m,
        max_offset_m: raw.max_offset_m,
        min_horiz_res: raw.min_horiz_res,
        max_horiz_res: raw.max_horiz_res,
        max_azimuth_cols: raw.max_azimuth_cols,
        range_scale_mm: raw.range_scale_mm,
        fidelity,
    };
    parsed
        .validate()
        .map_err(|e| (SUB_DEPTHPACK_ERR_ARG, e.to_string()))?;
    Ok(parsed)
}

fn parse_encode_opts_only(
    opts: *const SubDepthpackEncodeOpts,
) -> Result<EncodeOptions, (i32, String)> {
    if opts.is_null() {
        return Ok(EncodeOptions {
            predictor: Predictor::HorizDelta,
            backend: EntropyBackend::SimdPfor,
            quant_step: 1,
            keyframe_interval: 10,
        });
    }
    if !opts.is_aligned() {
        return Err((SUB_DEPTHPACK_ERR_ARG, "misaligned opts pointer".to_string()));
    }
    let raw = unsafe { *opts };
    let predictor =
        Predictor::from_u8(raw.predictor).map_err(|e| (SUB_DEPTHPACK_ERR_ARG, e.to_string()))?;
    let backend =
        EntropyBackend::from_u8(raw.backend).map_err(|e| (SUB_DEPTHPACK_ERR_ARG, e.to_string()))?;
    Ok(EncodeOptions {
        predictor,
        backend,
        quant_step: raw.quant_step,
        keyframe_interval: raw.keyframe_interval,
    })
}

fn read_xyz_points(xyz: *const f32, point_count: usize) -> Result<Vec<[f32; 3]>, (i32, String)> {
    if xyz.is_null() {
        return Err((SUB_DEPTHPACK_ERR_NULL, "null xyz pointer".to_string()));
    }
    if !xyz.is_aligned() {
        return Err((SUB_DEPTHPACK_ERR_ARG, "misaligned xyz pointer".to_string()));
    }
    if point_count == 0 {
        return Err((
            SUB_DEPTHPACK_ERR_ARG,
            "point_count must be >= 1".to_string(),
        ));
    }
    let floats = point_count
        .checked_mul(3)
        .filter(|&n| n <= (isize::MAX as usize) / 4)
        .ok_or_else(|| (SUB_DEPTHPACK_ERR_ARG, "point_count overflow".to_string()))?;
    let slice = unsafe { slice::from_raw_parts(xyz, floats) };
    let mut pts = Vec::with_capacity(point_count);
    for tri in slice.chunks_exact(3) {
        pts.push([tri[0], tri[1], tri[2]]);
    }
    Ok(pts)
}

/// # Safety
/// - `buf` may be NULL (no-op).
/// - If non-null, `buf` must be the exact pointer returned via `*out_xyz` by
///   [`sub_depthpack_alice_decode_xyz`] with `count == *out_point_count * 3`, freed at most once.
#[no_mangle]
pub unsafe extern "C" fn sub_depthpack_free_f32(buf: *mut f32, count: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null()
            || !buf.is_aligned()
            || count > (isize::MAX as usize) / core::mem::size_of::<f32>()
        {
            return;
        }
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(buf, count)));
        }
    }));
}

/// # Safety
/// - `xyz` must be non-null, aligned for `f32`, and point to `point_count * 3` initialized floats.
/// - `cfg` may be NULL; if non-null, it must be aligned and point to an initialized config.
/// - `out_model` must be non-null, aligned, writable, and disjoint from inputs.
/// - `out_beam_count` and `out_azimuth_cols` may be NULL; if non-null, each must be aligned and
///   writable.
/// - On `SUB_DEPTHPACK_OK`, caller owns `*out_model` and must free it with
///   [`sub_depthpack_alice_model_free`].
#[no_mangle]
pub unsafe extern "C" fn sub_depthpack_alice_estimate(
    xyz: *const f32,
    point_count: usize,
    cfg: *const SubDepthpackAliceConfig,
    out_model: *mut *mut SubDepthpackAliceModel,
    out_beam_count: *mut u32,
    out_azimuth_cols: *mut u32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if out_model.is_null() {
            set_error(SUB_DEPTHPACK_ERR_NULL, "null out_model pointer");
            return SUB_DEPTHPACK_ERR_NULL;
        }
        if !out_model.is_aligned()
            || (!out_beam_count.is_null() && !out_beam_count.is_aligned())
            || (!out_azimuth_cols.is_null() && !out_azimuth_cols.is_aligned())
        {
            set_error(SUB_DEPTHPACK_ERR_ARG, "misaligned pointer argument");
            return SUB_DEPTHPACK_ERR_ARG;
        }
        let parsed_cfg = match parse_alice_config(cfg) {
            Ok(c) => c,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let pts = match read_xyz_points(xyz, point_count) {
            Ok(p) => p,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        match estimate_intrinsics(&pts, &parsed_cfg) {
            Ok(model) => {
                let beam_count = model.beams.len() as u32;
                let azimuth_cols = model.azimuth_cols;
                let ptr = Box::into_raw(Box::new(SubDepthpackAliceModel { inner: model }));
                unsafe {
                    out_model.write(ptr);
                    if !out_beam_count.is_null() {
                        out_beam_count.write(beam_count);
                    }
                    if !out_azimuth_cols.is_null() {
                        out_azimuth_cols.write(azimuth_cols);
                    }
                }
                clear_error();
                SUB_DEPTHPACK_OK
            }
            Err(e) => {
                set_error(SUB_DEPTHPACK_ERR_CODEC, e.to_string());
                SUB_DEPTHPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_DEPTHPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// - `model` may be NULL (no-op).
/// - If non-null, `model` must be the exact pointer returned by [`sub_depthpack_alice_estimate`]
///   and freed at most once.
#[no_mangle]
pub unsafe extern "C" fn sub_depthpack_alice_model_free(model: *mut SubDepthpackAliceModel) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if model.is_null() || !model.is_aligned() {
            return;
        }
        unsafe {
            drop(Box::from_raw(model));
        }
    }));
}

/// # Safety
/// - `model` must be a valid pointer returned by [`sub_depthpack_alice_estimate`].
/// - `xyz` must be non-null, aligned for `f32`, and point to `point_count * 3` initialized floats.
/// - `cfg` and `opts` may be NULL; if non-null, each must be aligned and initialized.
/// - `out` and `out_len` must be non-null, aligned, writable, and disjoint from inputs.
/// - On `SUB_DEPTHPACK_OK`, caller owns `*out` (`*out_len` bytes) and must release it with
///   [`sub_depthpack_free`].
#[no_mangle]
pub unsafe extern "C" fn sub_depthpack_alice_project_encode(
    model: *const SubDepthpackAliceModel,
    xyz: *const f32,
    point_count: usize,
    cfg: *const SubDepthpackAliceConfig,
    opts: *const SubDepthpackEncodeOpts,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if model.is_null() || out.is_null() || out_len.is_null() {
            set_error(SUB_DEPTHPACK_ERR_NULL, "null pointer argument");
            return SUB_DEPTHPACK_ERR_NULL;
        }
        if !model.is_aligned() || !out.is_aligned() || !out_len.is_aligned() {
            set_error(SUB_DEPTHPACK_ERR_ARG, "misaligned pointer argument");
            return SUB_DEPTHPACK_ERR_ARG;
        }
        let parsed_cfg = match parse_alice_config(cfg) {
            Ok(c) => c,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let enc_opts = match parse_encode_opts_only(opts) {
            Ok(o) => o,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let pts = match read_xyz_points(xyz, point_count) {
            Ok(p) => p,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let m = unsafe { &(*model).inner };
        match encode_alri(m, &[pts.as_slice()], &parsed_cfg, &enc_opts) {
            Ok(bytes) => {
                let mut boxed = bytes.into_boxed_slice();
                let len = boxed.len();
                let ptr = boxed.as_mut_ptr();
                core::mem::forget(boxed);
                unsafe {
                    out.write(ptr);
                    out_len.write(len);
                }
                clear_error();
                SUB_DEPTHPACK_OK
            }
            Err(e) => {
                set_error(SUB_DEPTHPACK_ERR_CODEC, e.to_string());
                SUB_DEPTHPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_DEPTHPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// - `alri` must be non-null and point to `alri_len` initialized bytes (`1 <= alri_len <= isize::MAX`).
/// - `out_xyz` and `out_point_count` must be non-null, aligned, writable, and disjoint from `alri`.
/// - On `SUB_DEPTHPACK_OK`, caller owns `*out_xyz` (`*out_point_count * 3` floats) and must
///   release it with [`sub_depthpack_free_f32`]`(*out_xyz, *out_point_count * 3)`.
#[no_mangle]
pub unsafe extern "C" fn sub_depthpack_alice_decode_xyz(
    alri: *const u8,
    alri_len: usize,
    frame_idx: u32,
    out_xyz: *mut *mut f32,
    out_point_count: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if alri.is_null() || out_xyz.is_null() || out_point_count.is_null() {
            set_error(SUB_DEPTHPACK_ERR_NULL, "null pointer argument");
            return SUB_DEPTHPACK_ERR_NULL;
        }
        if !out_xyz.is_aligned() || !out_point_count.is_aligned() {
            set_error(SUB_DEPTHPACK_ERR_ARG, "misaligned pointer argument");
            return SUB_DEPTHPACK_ERR_ARG;
        }
        if alri_len == 0 || alri_len > isize::MAX as usize {
            set_error(SUB_DEPTHPACK_ERR_ARG, "invalid alri_len");
            return SUB_DEPTHPACK_ERR_ARG;
        }
        let bytes = unsafe { slice::from_raw_parts(alri, alri_len) };
        match decode_alri_frame(bytes, frame_idx) {
            Ok(pts) => {
                let count = pts.len();
                let floats = match count
                    .checked_mul(3)
                    .filter(|&n| n <= (isize::MAX as usize) / core::mem::size_of::<f32>())
                {
                    Some(n) => n,
                    None => {
                        set_error(SUB_DEPTHPACK_ERR_CODEC, "decoded point count overflow");
                        return SUB_DEPTHPACK_ERR_CODEC;
                    }
                };
                let mut flat = Vec::new();
                if flat.try_reserve_exact(floats).is_err() {
                    set_error(SUB_DEPTHPACK_ERR_CODEC, "out of memory allocating xyz");
                    return SUB_DEPTHPACK_ERR_CODEC;
                }
                for p in pts {
                    flat.extend_from_slice(&p);
                }
                let mut boxed = flat.into_boxed_slice();
                let ptr = boxed.as_mut_ptr();
                core::mem::forget(boxed);
                unsafe {
                    out_xyz.write(ptr);
                    out_point_count.write(count);
                }
                clear_error();
                SUB_DEPTHPACK_OK
            }
            Err(e) => {
                set_error(SUB_DEPTHPACK_ERR_CODEC, e.to_string());
                SUB_DEPTHPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_DEPTHPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// - `alri` must be non-null and point to `alri_len` initialized bytes (`1 <= alri_len <= isize::MAX`).
/// - `out_sdp1` and `out_sdp1_len` must be non-null, aligned, writable, and disjoint from `alri`.
/// - On `SUB_DEPTHPACK_OK`, `*out_sdp1` borrows directly from `alri` (zero-copy) and must NOT be
///   freed; it remains valid while `alri` stays alive and unmodified.
#[no_mangle]
pub unsafe extern "C" fn sub_depthpack_alice_extract_sdp1(
    alri: *const u8,
    alri_len: usize,
    out_sdp1: *mut *const u8,
    out_sdp1_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if alri.is_null() || out_sdp1.is_null() || out_sdp1_len.is_null() {
            set_error(SUB_DEPTHPACK_ERR_NULL, "null pointer argument");
            return SUB_DEPTHPACK_ERR_NULL;
        }
        if !out_sdp1.is_aligned() || !out_sdp1_len.is_aligned() {
            set_error(SUB_DEPTHPACK_ERR_ARG, "misaligned pointer argument");
            return SUB_DEPTHPACK_ERR_ARG;
        }
        if alri_len == 0 || alri_len > isize::MAX as usize {
            set_error(SUB_DEPTHPACK_ERR_ARG, "invalid alri_len");
            return SUB_DEPTHPACK_ERR_ARG;
        }
        let bytes = unsafe { slice::from_raw_parts(alri, alri_len) };
        match extract_sdp1_slice(bytes) {
            Ok(sdp) => {
                unsafe {
                    out_sdp1.write(sdp.as_ptr());
                    out_sdp1_len.write(sdp.len());
                }
                clear_error();
                SUB_DEPTHPACK_OK
            }
            Err(e) => {
                set_error(SUB_DEPTHPACK_ERR_CODEC, e.to_string());
                SUB_DEPTHPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_DEPTHPACK_ERR_PANIC
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_roundtrip_and_error_handling() {
        let mut out: *mut u8 = ptr::null_mut();
        let mut out_len: usize = 0;
        let rc = unsafe {
            sub_depthpack_encode_u16(ptr::null(), 4, 4, 1, ptr::null(), &mut out, &mut out_len)
        };
        assert_eq!(rc, SUB_DEPTHPACK_ERR_NULL);
        assert_eq!(sub_depthpack_error_code(), SUB_DEPTHPACK_ERR_NULL);

        let pixels: Vec<u16> = (0..64)
            .map(|i| if i % 9 == 0 { 0 } else { 1000 + i })
            .collect();
        let rc = unsafe {
            sub_depthpack_encode_u16(
                pixels.as_ptr(),
                8,
                8,
                1,
                ptr::null(),
                &mut out,
                &mut out_len,
            )
        };
        assert_eq!(rc, SUB_DEPTHPACK_OK);
        assert!(!out.is_null());

        let mut info = SubDepthpackInfo {
            version: 0,
            channel_kind: 0,
            predictor: 0,
            entropy_backend: 0,
            width: 0,
            height: 0,
            frame_count: 0,
            quant_step: 0,
            zero_value: 0,
            unit_scale_num: 0,
            unit_scale_den: 0,
            unit_offset: 0,
            total_payload: 0,
            header_crc32: 0,
        };
        let rc = unsafe { sub_depthpack_info(out, out_len, &mut info) };
        assert_eq!(rc, SUB_DEPTHPACK_OK);
        assert_eq!(info.width, 8);
        assert_eq!(info.height, 8);
        assert_eq!(info.frame_count, 1);

        let mut dec_ptr: *mut u16 = ptr::null_mut();
        let mut dec_count: usize = 0;
        let mut dec_w: u32 = 0;
        let mut dec_h: u32 = 0;
        let rc = unsafe {
            sub_depthpack_decode_u16(
                out,
                out_len,
                0,
                &mut dec_ptr,
                &mut dec_count,
                &mut dec_w,
                &mut dec_h,
            )
        };
        assert_eq!(rc, SUB_DEPTHPACK_OK);
        assert_eq!(dec_w, 8);
        assert_eq!(dec_h, 8);
        assert_eq!(dec_count, 64);
        let decoded = unsafe { slice::from_raw_parts(dec_ptr, dec_count) };
        assert_eq!(decoded, pixels.as_slice());

        unsafe {
            sub_depthpack_free_u16(dec_ptr, dec_count);
            sub_depthpack_free(out, out_len);
        }
    }

    #[test]
    fn ffi_alice_lri_roundtrip_and_zero_copy_extract() {
        let mut xyz = Vec::with_capacity(2 * 256 * 3);
        for &phi in &[-0.12f64, 0.12f64] {
            for u in 0..256u32 {
                let th = core::f64::consts::TAU * (u as f64) / 256.0;
                let r = 10.0 + 2.0 * th.cos();
                xyz.push((r * phi.cos() * th.cos()) as f32);
                xyz.push((r * phi.cos() * th.sin()) as f32);
                xyz.push((r * phi.sin()) as f32);
            }
        }
        let mut model: *mut SubDepthpackAliceModel = ptr::null_mut();
        let mut beams = 0u32;
        let mut cols = 0u32;
        let rc = unsafe {
            sub_depthpack_alice_estimate(
                xyz.as_ptr(),
                xyz.len() / 3,
                ptr::null(),
                &mut model,
                &mut beams,
                &mut cols,
            )
        };
        assert_eq!(rc, SUB_DEPTHPACK_OK);
        assert_eq!(beams, 2);
        assert_eq!(cols, 256);

        let mut alri: *mut u8 = ptr::null_mut();
        let mut alri_len = 0usize;
        let rc = unsafe {
            sub_depthpack_alice_project_encode(
                model,
                xyz.as_ptr(),
                xyz.len() / 3,
                ptr::null(),
                ptr::null(),
                &mut alri,
                &mut alri_len,
            )
        };
        assert_eq!(rc, SUB_DEPTHPACK_OK);

        let mut sdp_ptr: *const u8 = ptr::null();
        let mut sdp_len = 0usize;
        let rc =
            unsafe { sub_depthpack_alice_extract_sdp1(alri, alri_len, &mut sdp_ptr, &mut sdp_len) };
        assert_eq!(rc, SUB_DEPTHPACK_OK);
        let sdp_magic = unsafe { slice::from_raw_parts(sdp_ptr, 4) };
        assert_eq!(sdp_magic, b"SDP1");

        let mut dec_xyz: *mut f32 = ptr::null_mut();
        let mut dec_pts = 0usize;
        let rc = unsafe {
            sub_depthpack_alice_decode_xyz(alri, alri_len, 0, &mut dec_xyz, &mut dec_pts)
        };
        assert_eq!(rc, SUB_DEPTHPACK_OK);
        assert_eq!(dec_pts, xyz.len() / 3);

        unsafe {
            sub_depthpack_free_f32(dec_xyz, dec_pts * 3);
            sub_depthpack_free(alri, alri_len);
            sub_depthpack_alice_model_free(model);
        }
    }
}
