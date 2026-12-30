// Portable WGSL compute shader for direct-to-VRAM 3D point-cloud unprojection.
//
// Converts a GPU-resident decoded depth buffer (packed `u16` pairs in `array<u32>` or
// metric `f32` depth passed as raw IEEE-754 bit patterns in `array<u32>`) directly into
// a packed `array<vec4<f32>>` XYZ+valid point cloud in VRAM without CPU readback.
//
// Spatial orientation contract:
//   - Source 2D depth frame: row-major `pixels[row * width + col]`, top-left origin
//     (`row = 0` top, `col = 0` left, `+col` right, `+row` down).
//   - Destination 3D camera frame (SI metres): optical center at `(0, 0, 0)`,
//     `+X` right, `+Y` down, `+Z` forward:
//       Z = (raw * unit_scale_num) / unit_scale_den + unit_offset   (or `in_f32_bits[idx]`)
//       X = ((f32(col) - cx) * Z) / fx
//       Y = ((f32(row) - cy) * Z) / fy
//       W = 1.0  (valid)
//   - Invalid pixels (`raw == zero_value`, `Z <= 0.0`, `NaN`, or `+/-Inf`) emit
//     `vec4<f32>(0.0, 0.0, 0.0, 0.0)`.
//
// Uses 100% baseline WebGPU 1.0 WGSL (`naga::Capabilities::empty()`), validating raw
// IEEE-754 `f32` bit patterns in pure integer arithmetic before `bitcast<f32>` to comply
// with WGSL §15.7.2 finite-float assumptions on strict backends.

struct DepthToPointsParams {
    width: u32,
    height: u32,
    zero_value: u32,
    // Bitfields:
    //   bit 0 (1u): input_is_f32 (0 = packed u16 in `in_u16_packed`, 1 = metric f32 bits in `in_f32_bits`)
    //   bit 1 (2u): dispatch_2d_rows (1 = `gid.x = col`, `gid.y = row`, avoiding integer division)
    flags: u32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    unit_scale_num: f32,
    unit_scale_den: f32,
    unit_offset: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: DepthToPointsParams;
@group(0) @binding(1) var<storage, read> in_u16_packed: array<u32>;
@group(0) @binding(2) var<storage, read> in_f32_bits: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_points: array<vec4<f32>>;

// Pure-integer IEEE-754 check for strictly positive finite `f32` bits (WGSL §15.7.2 safe):
//   - sign bit (bit 31) == 0
//   - exponent (bits 23..30) != 0xFF (not NaN / +Inf)
//   - magnitude (bits 0..30) != 0 (not +0.0)
fn is_positive_finite_f32_bits(bits: u32) -> bool {
    return (bits & 0x80000000u) == 0u
        && (bits & 0x7f800000u) != 0x7f800000u
        && (bits & 0x7fffffffu) != 0u;
}

@compute @workgroup_size(256)
fn depth_to_points(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let dispatch_2d_rows = (params.flags & 2u) != 0u;
    var row: u32 = 0u;
    var col: u32 = 0u;
    var idx: u32 = 0u;
    if (dispatch_2d_rows) {
        col = gid.x;
        row = gid.y;
        if (col >= params.width || row >= params.height) {
            return;
        }
        idx = row * params.width + col;
    } else {
        let pixel_count = params.width * params.height;
        idx = gid.y * (num_wg.x * 256u) + gid.x;
        if (idx >= pixel_count) {
            return;
        }
        row = idx / params.width;
        col = idx - row * params.width;
    }

    let input_is_f32 = (params.flags & 1u) != 0u;

    var z: f32 = 0.0;
    var valid: bool = false;
    if (input_is_f32) {
        let bits = in_f32_bits[idx];
        if (is_positive_finite_f32_bits(bits)) {
            let z_cand = bitcast<f32>(bits);
            if (z_cand > 0.0) {
                z = z_cand;
                valid = true;
            }
        }
    } else {
        let word = in_u16_packed[idx >> 1u];
        let raw = (word >> ((idx & 1u) * 16u)) & 0xffffu;
        if (raw != params.zero_value) {
            let z_cand = (f32(raw) * params.unit_scale_num) / params.unit_scale_den + params.unit_offset;
            if (is_positive_finite_f32_bits(bitcast<u32>(z_cand)) && z_cand > 0.0) {
                z = z_cand;
                valid = true;
            }
        }
    }

    if (!valid) {
        out_points[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let x = ((f32(col) - params.cx) * z) / params.fx;
    let y = ((f32(row) - params.cy) * z) / params.fy;
    out_points[idx] = vec4<f32>(x, y, z, 1.0);
}
