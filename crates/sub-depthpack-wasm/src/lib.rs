//! WebAssembly (`wasm-bindgen`) encoder and decoder for SubDepthPack.
//!
//! Backed directly by the `#![no_std]` + `alloc` core.

#![forbid(unsafe_code)]

use sub_depthpack_core::{
    decode_alri_frame, decode_frame, encode_alri, encode_frame, estimate_intrinsics, read_header,
    AliceLriConfig, DepthSpec, EncodeOptions, EntropyBackend, FidelityMode, Predictor,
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

fn xyz_to_points(xyz_f32: &[f32]) -> Result<Vec<[f32; 3]>, JsValue> {
    #[allow(clippy::manual_is_multiple_of)]
    if xyz_f32.is_empty() || xyz_f32.len() % 3 != 0 {
        return Err(JsValue::from_str(
            "xyz_f32 length must be a positive multiple of 3",
        ));
    }
    let mut pts = Vec::with_capacity(xyz_f32.len() / 3);
    for tri in xyz_f32.chunks_exact(3) {
        pts.push([tri[0], tri[1], tri[2]]);
    }
    Ok(pts)
}

fn parse_alice_cfg_json(cfg_json: &str) -> Result<AliceLriConfig, JsValue> {
    let mut cfg = AliceLriConfig::default();
    let trimmed = cfg_json.trim();
    if trimmed.is_empty() || trimmed == "{}" {
        return Ok(cfg);
    }
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(JsValue::from_str("cfg_json must be a JSON object"));
    }
    let inner = trimmed[1..trimmed.len() - 1].trim();
    if inner.is_empty() {
        return Ok(cfg);
    }
    for pair in inner.split(',') {
        let Some((k_raw, v_raw)) = pair.split_once(':') else {
            return Err(JsValue::from_str("invalid key:value entry in cfg_json"));
        };
        let key = k_raw.trim().trim_matches('"');
        let val = v_raw.trim().trim_matches('"');
        match key {
            "coord_quant_m" => {
                cfg.coord_quant_m = val
                    .parse()
                    .map_err(|_| JsValue::from_str("invalid coord_quant_m"))?;
            }
            "min_range_m" => {
                cfg.min_range_m = val
                    .parse()
                    .map_err(|_| JsValue::from_str("invalid min_range_m"))?;
            }
            "max_offset_m" => {
                cfg.max_offset_m = val
                    .parse()
                    .map_err(|_| JsValue::from_str("invalid max_offset_m"))?;
            }
            "min_horiz_res" => {
                cfg.min_horiz_res = val
                    .parse()
                    .map_err(|_| JsValue::from_str("invalid min_horiz_res"))?;
            }
            "max_horiz_res" => {
                cfg.max_horiz_res = val
                    .parse()
                    .map_err(|_| JsValue::from_str("invalid max_horiz_res"))?;
            }
            "max_azimuth_cols" => {
                cfg.max_azimuth_cols = val
                    .parse()
                    .map_err(|_| JsValue::from_str("invalid max_azimuth_cols"))?;
            }
            "range_scale_mm" => {
                cfg.range_scale_mm = val
                    .parse()
                    .map_err(|_| JsValue::from_str("invalid range_scale_mm"))?;
            }
            "fidelity" => {
                cfg.fidelity = match val {
                    "geometric" | "Geometric" | "0" => FidelityMode::Geometric,
                    "exact" | "BitExactF32" | "1" => FidelityMode::BitExactF32,
                    _ => return Err(JsValue::from_str("invalid fidelity")),
                };
            }
            other => {
                return Err(JsValue::from_str(&format!(
                    "unknown cfg_json key '{other}'"
                )));
            }
        }
    }
    cfg.validate()
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(cfg)
}

/// Estimate spinning LiDAR intrinsics from `[x, y, z, ...]` floats (SI metres) and return JSON.
#[wasm_bindgen]
pub fn alice_estimate_json(xyz_f32: &[f32], cfg_json: &str) -> Result<String, JsValue> {
    let pts = xyz_to_points(xyz_f32)?;
    let cfg = parse_alice_cfg_json(cfg_json)?;
    let model = estimate_intrinsics(&pts, &cfg).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut beams_json = String::from("[");
    for (i, b) in model.beams.iter().enumerate() {
        if i > 0 {
            beams_json.push(',');
        }
        beams_json.push_str(&format!(
            "{{\"phi_rad\":{},\"oy_m\":{},\"ox_m\":{},\"theta_off_rad\":{},\"horiz_res\":{},\"estimated_fallback\":{}}}",
            b.phi_rad, b.oy_m, b.ox_m, b.theta_off_rad, b.horiz_res, b.estimated_fallback
        ));
    }
    beams_json.push(']');
    Ok(format!(
        "{{\"beam_count\":{},\"azimuth_cols\":{},\"beams\":{beams_json}}}",
        model.beams.len(),
        model.azimuth_cols
    ))
}

/// Estimate intrinsics, project `[x, y, z, ...]` floats, and encode an `ALRI` v1 stream.
#[wasm_bindgen]
pub fn alice_encode_xyz(xyz_f32: &[f32], predictor: u8, backend: u8) -> Result<Vec<u8>, JsValue> {
    let pred = Predictor::from_u8(predictor).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let back = EntropyBackend::from_u8(backend).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let pts = xyz_to_points(xyz_f32)?;
    let cfg = AliceLriConfig::default();
    let model = estimate_intrinsics(&pts, &cfg).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let opts = EncodeOptions {
        predictor: pred,
        backend: back,
        quant_step: 1,
        keyframe_interval: 10,
    };
    encode_alri(&model, &[pts.as_slice()], &cfg, &opts)
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Decode frame `frame_idx` from an `ALRI` v1 stream into flat `[x, y, z, ...]` floats.
#[wasm_bindgen]
pub fn alice_decode_xyz(alri: &[u8], frame_idx: u32) -> Result<Vec<f32>, JsValue> {
    let pts = decode_alri_frame(alri, frame_idx).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut flat = Vec::with_capacity(pts.len() * 3);
    for p in pts {
        flat.extend_from_slice(&p);
    }
    Ok(flat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_helpers_roundtrip_on_host() {
        let pixels: Vec<u16> = (0..64)
            .map(|i| if i % 7 == 0 { 0 } else { 2000 + i })
            .collect();
        let spec = DepthSpec::new(8, 8);
        let opts = EncodeOptions::default();
        let sdp = encode_frame(&spec, &pixels, &opts).unwrap();
        let json = read_header_json(&sdp).unwrap();
        assert!(json.contains("\"width\":8"));
        assert!(json.contains("\"height\":8"));
        assert!(json.contains("\"channel_kind\":\"DEPTH_MM\""));
    }

    #[test]
    fn wasm_alice_helpers_roundtrip_on_host() {
        let mut xyz = Vec::with_capacity(2 * 256 * 3);
        for &phi in &[-0.1f64, 0.1f64] {
            for u in 0..256u32 {
                let th = core::f64::consts::TAU * (u as f64) / 256.0;
                let r = 10.0 + 1.5 * th.sin();
                xyz.push((r * phi.cos() * th.cos()) as f32);
                xyz.push((r * phi.cos() * th.sin()) as f32);
                xyz.push((r * phi.sin()) as f32);
            }
        }
        let cfg =
            parse_alice_cfg_json("{\"range_scale_mm\":1,\"fidelity\":\"geometric\"}").unwrap();
        let model = estimate_intrinsics(&xyz_to_points(&xyz).unwrap(), &cfg).unwrap();
        assert_eq!(model.beams.len(), 2);
        let pts = xyz_to_points(&xyz).unwrap();
        let alri = encode_alri(&model, &[pts.as_slice()], &cfg, &EncodeOptions::default()).unwrap();
        let flat = decode_alri_frame(&alri, 0).unwrap();
        assert_eq!(flat.len(), pts.len());
    }
}
