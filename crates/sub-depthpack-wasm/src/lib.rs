//! WebAssembly (`wasm-bindgen`) encoder and decoder for SubDepthPack.
//!
//! Backed directly by the `#![no_std]` + `alloc` core.

#![forbid(unsafe_code)]

use sub_depthpack_core::{
    decode_frame, encode_frame, read_header, DepthSpec, EncodeOptions, EntropyBackend, Predictor,
};
use wasm_bindgen::prelude::*;

/// Return the `sub-depthpack-wasm` crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Decode frame `frame_idx` from an `SDP1` stream into a row-major `Uint16Array`.
#[wasm_bindgen]
pub fn decode_frame_u16(sdp: &[u8], frame_idx: u32) -> Result<Vec<u16>, JsValue> {
    decode_frame(sdp, frame_idx)
        .map(|f| f.pixels)
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Encode a single row-major `u16` frame into an `SDP1` byte buffer.
///
/// `predictor`: `0` = HorizDelta, `1` = Med2D, `2` = Auto.
/// `backend`: `0` = SimdPfor, `1` = RecoilRans, `2` = AutoSmallest.
#[wasm_bindgen]
pub fn encode_frame_u16(
    w: u32,
    h: u32,
    pixels: &[u16],
    predictor: u8,
    backend: u8,
) -> Result<Vec<u8>, JsValue> {
    let pred = Predictor::from_u8(predictor).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let back = EntropyBackend::from_u8(backend).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let spec = DepthSpec::new(w, h);
    let opts = EncodeOptions {
        predictor: pred,
        backend: back,
        quant_step: 1,
        keyframe_interval: 1,
    };
    encode_frame(&spec, pixels, &opts).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Parse the 48-byte `SDP1` header and return its metadata as a JSON string.
#[wasm_bindgen]
pub fn read_header_json(sdp: &[u8]) -> Result<String, JsValue> {
    let hdr = read_header(sdp).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(format!(
        "{{\"version\":{},\"channel_kind\":\"{}\",\"predictor\":\"{}\",\"entropy_backend\":\"{}\",\"width\":{},\"height\":{},\"frame_count\":{},\"quant_step\":{},\"zero_value\":{},\"unit_scale_num\":{},\"unit_scale_den\":{},\"unit_offset\":{},\"total_payload\":{},\"header_crc32\":{}}}",
        hdr.version,
        hdr.channel_kind.as_str(),
        hdr.predictor.as_str(),
        hdr.entropy_backend.as_str(),
        hdr.width,
        hdr.height,
        hdr.frame_count,
        hdr.quant_step,
        hdr.zero_value,
        hdr.unit_scale_num,
        hdr.unit_scale_den,
        hdr.unit_offset,
        hdr.total_payload,
        hdr.header_crc32,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_helpers_roundtrip_on_host() {
        let pixels: Vec<u16> = (0..64).map(|i| if i % 7 == 0 { 0 } else { 2000 + i }).collect();
        let spec = DepthSpec::new(8, 8);
        let opts = EncodeOptions::default();
        let sdp = encode_frame(&spec, &pixels, &opts).unwrap();
        let json = read_header_json(&sdp).unwrap();
        assert!(json.contains("\"width\":8"));
        assert!(json.contains("\"height\":8"));
        assert!(json.contains("\"channel_kind\":\"DEPTH_MM\""));
    }
}
