// Portable WGSL compute shader for direct-to-VRAM 3D point-cloud unprojection.
//
// Converts a GPU-resident decoded depth buffer (packed `u16` pairs in `array<u32>` or
// metric `f32` depth in `array<f32>`) directly into a packed `array<vec4<f32>>` XYZ+valid
// point cloud in VRAM without CPU readback.
//
// Spatial orientation contract:
//   - Source 2D depth frame: row-major `pixels[row * width + col]`, top-left origin
//     (`row = 0` top, `col = 0` left, `+col` right, `+row` down).
//   - Destination 3D camera frame (SI metres): optical center at `(0, 0, 0)`,
//     `+X` right, `+Y` down, `+Z` forward:
//       Z = (raw * unit_scale_num) / unit_scale_den + unit_offset   (or `in_f32[idx]`)
//       X = ((f32(col) - cx) * Z) / fx
//       Y = ((f32(row) - cy) * Z) / fy
//       W = 1.0  (valid)
//   - Invalid pixels (`raw == zero_value` or `Z <= 0.0`) emit `vec4<f32>(0.0, 0.0, 0.0, 0.0)`.
//
// Uses 100% baseline WebGPU 1.0 WGSL (`naga::Capabilities::empty()`).

struct DepthToPointsParams {
    width: u32,
    height: u32,
    zero_value: u32,
    // Bitfields:
    //   bit 0 (1u): input_is_f32 (0 = packed u16 in `in_u16_packed`, 1 = metric f32 in `in_f32`)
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
@group(0) @binding(2) var<storage, read> in_f32: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_points: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn depth_to_points(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (col >= params.width || row >= params.height) {
        return;
    }

    let idx = row * params.width + col;
    let input_is_f32 = (params.flags & 1u) != 0u;

    var z: f32 = 0.0;
    var valid: bool = false;
    if (input_is_f32) {
        z = in_f32[idx];
        valid = z > 0.0;
    } else {
        let word = in_u16_packed[idx >> 1u];
        let raw = (word >> ((idx & 1u) * 16u)) & 0xffffu;
        if (raw != params.zero_value) {
            z = (f32(raw) * params.unit_scale_num) / params.unit_scale_den + params.unit_offset;
            valid = z > 0.0;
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
