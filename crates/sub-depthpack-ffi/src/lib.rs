//! Panic-safe C99 ABI for SubDepthPack (`libsub_depthpack.so.0`).

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_depthpack_core::{
    decode_frame, encode_sequence, read_header, ChannelKind, DepthSpec, EncodeOptions,
    EntropyBackend, Predictor,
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
        if buf.is_null() {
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
        if buf.is_null() {
            return;
        }
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(buf, count)));
        }
    }));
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

        let pixels: Vec<u16> = (0..64).map(|i| if i % 9 == 0 { 0 } else { 1000 + i }).collect();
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
}
