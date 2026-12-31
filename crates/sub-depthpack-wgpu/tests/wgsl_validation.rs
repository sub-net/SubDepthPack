use naga::valid::{Capabilities, ValidationFlags, Validator};
use sub_depthpack_wgpu::{
    ALICE_UNPROJECT_WGSL, BP128_UNPACK_WGSL, DEPTH_TO_POINTS_WGSL, HORIZ_RECONSTRUCT_WGSL,
    SHADER_MODULES,
};

#[test]
fn all_wgsl_modules_parse_and_validate_with_full_and_baseline_capabilities() {
    assert_eq!(SHADER_MODULES.len(), 4);
    assert!(
        SHADER_MODULES
            .iter()
            .any(|&(name, src)| name == "bp128_unpack.wgsl" && src == BP128_UNPACK_WGSL),
        "SHADER_MODULES must include bp128_unpack.wgsl"
    );
    assert!(
        SHADER_MODULES
            .iter()
            .any(|&(name, src)| name == "horiz_reconstruct.wgsl" && src == HORIZ_RECONSTRUCT_WGSL),
        "SHADER_MODULES must include horiz_reconstruct.wgsl"
    );
    assert!(
        SHADER_MODULES
            .iter()
            .any(|&(name, src)| name == "depth_to_points.wgsl" && src == DEPTH_TO_POINTS_WGSL),
        "SHADER_MODULES must include depth_to_points.wgsl"
    );
    assert!(
        SHADER_MODULES
            .iter()
            .any(|&(name, src)| name == "alice_unproject.wgsl" && src == ALICE_UNPROJECT_WGSL),
        "SHADER_MODULES must include alice_unproject.wgsl"
    );

    for &(cap_label, caps) in &[
        ("baseline", Capabilities::empty()),
        ("all", Capabilities::all()),
    ] {
        let mut validator = Validator::new(ValidationFlags::all(), caps);
        for &(name, src) in SHADER_MODULES {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|err| {
                panic!("WGSL parse failed for {name}:\n{}", err.emit_to_string(src))
            });
            let info = validator.validate(&module).unwrap_or_else(|err| {
                panic!(
                    "WGSL validation ({cap_label}) failed for {name}:\n{}",
                    err.emit_to_string(src)
                )
            });
            assert!(
                !module.entry_points.is_empty(),
                "{name} must define at least one compute entry point"
            );
            for (idx, ep) in module.entry_points.iter().enumerate() {
                assert_eq!(
                    ep.stage,
                    naga::ShaderStage::Compute,
                    "{name}::{} must be a compute shader",
                    ep.name
                );
                let _ = info.get_entry_point(idx);
            }
        }
    }
}
