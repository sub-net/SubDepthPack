// Portable WGSL compute shader for calibrated spinning LiDAR (ALRI v1) unprojection.
//
// Converts a GPU-resident decoded `SDP1` range image (packed `u16` pairs in `array<u32>` or
// metric `f32` range passed as raw IEEE-754 bit patterns in `array<u32>`) plus per-beam
// `ALRI` intrinsics (`phi_rad`, `oy_m`, `ox_m`, `theta_off_rad`) directly into packed
// `array<vec4<f32>>` XYZ+valid 3D points in VRAM without CPU readback.
//
// Spatial orientation contract:
//   - Source 2D range image: row-major `range[row * width + col]`, top-left origin
//     (`row = 0` is highest-elevation beam `l = L - 1`, `col = 0` is azimuth `0`).
//   - Destination 3D sensor frame (right-handed, SI metres):
//       l_hat = height - row - 1
//       phi   = phi_rad + asin(clamp(oy_m / r, -1.0, 1.0))
//       theta = (2*pi * col) / width + theta_off_rad + asin(clamp(ox_m / (r * cos(phi)), -1.0, 1.0))
//       (x, y, z, w) = (r * cos(phi) * cos(theta), r * cos(phi) * sin(theta), r * sin(phi), 1.0)
//   - Invalid pixels (`raw == zero_value`, `r <= 0.0`, `NaN`, or `+/-Inf`) emit
//     `vec4<f32>(0.0, 0.0, 0.0, 0.0)`.
//
// Uses 100% baseline WebGPU 1.0 WGSL (`naga::Capabilities::empty()`, zero `SHADER_F64`).

const TAU_F32: f32 = 6.283185307179586;

struct AliceUnprojectParams {
    width: u32,
    height: u32,
    zero_value: u32,
    // Bitfields:
    //   bit 0 (1u): input_is_f32 (0 = packed u16, 1 = metric f32 bits)
    //   bit 1 (2u): dispatch_2d_rows (1 = `gid.x = col`, `gid.y = row`)
    flags: u32,
    unit_scale_num: f32,
    unit_scale_den: f32,
    unit_offset: f32,
    _pad0: u32,
};

struct AliceBeamGpu {
    phi_rad: f32,
    oy_m: f32,
    ox_m: f32,
    theta_off_rad: f32,
};

@group(0) @binding(0) var<uniform> params: AliceUnprojectParams;
@group(0) @binding(1) var<storage, read> beams: array<AliceBeamGpu>;
@group(0) @binding(2) var<storage, read> in_u16_packed: array<u32>;
@group(0) @binding(3) var<storage, read> in_f32_bits: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_points: array<vec4<f32>>;

fn is_positive_finite_f32_bits(bits: u32) -> bool {
    return (bits & 0x80000000u) == 0u
        && (bits & 0x7f800000u) != 0x7f800000u
        && (bits & 0x7fffffffu) != 0u;
}

@compute @workgroup_size(256)
fn alice_unproject(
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
    var r: f32 = 0.0;
    var valid: bool = false;
    if (input_is_f32) {
        let bits = in_f32_bits[idx];
        if (is_positive_finite_f32_bits(bits)) {
            let r_cand = bitcast<f32>(bits);
            if (r_cand > 0.0) {
                r = r_cand;
                valid = true;
            }
        }
    } else {
        let word = in_u16_packed[idx >> 1u];
        let raw = (word >> ((idx & 1u) * 16u)) & 0xffffu;
        if (raw != params.zero_value) {
            let r_cand = (f32(raw) * params.unit_scale_num) / params.unit_scale_den + params.unit_offset;
            if (is_positive_finite_f32_bits(bitcast<u32>(r_cand)) && r_cand > 0.0) {
                r = r_cand;
                valid = true;
            }
        }
    }

    if (!valid) {
        out_points[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let l_hat = params.height - row - 1u;
    let beam = beams[l_hat];
    let phi = beam.phi_rad + asin(clamp(beam.oy_m / r, -1.0, 1.0));
    let cos_phi = cos(phi);
    let denom = r * cos_phi;
    var az_corr: f32 = 0.0;
    if (abs(denom) > 1e-6) {
        az_corr = asin(clamp(beam.ox_m / denom, -1.0, 1.0));
    }
    let theta = (TAU_F32 * f32(col)) / f32(params.width) + beam.theta_off_rad + az_corr;
    let rc = r * cos_phi;
    out_points[idx] = vec4<f32>(rc * cos(theta), rc * sin(theta), r * sin(phi), 1.0);
}
