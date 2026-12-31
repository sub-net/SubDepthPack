//! Hosted callers opt into std's cached CPUID + OS register state checks.
//! Freestanding builds only use instructions enabled by the target.
macro_rules! detect {
    ($name:ident, $feature:tt) => {
        #[inline]
        pub(crate) fn $name() -> bool {
            #[cfg(feature = "std")]
            {
                std::is_x86_feature_detected!($feature)
            }
            #[cfg(not(feature = "std"))]
            {
                cfg!(target_feature = $feature)
            }
        }
    };
}

detect!(has_avx2, "avx2");
detect!(has_bmi2, "bmi2");
detect!(has_popcnt, "popcnt");
detect!(has_sse41, "sse4.1");
detect!(has_sse42, "sse4.2");
detect!(has_avx512f, "avx512f");
detect!(has_avx512bw, "avx512bw");
detect!(has_avx512vl, "avx512vl");
detect!(has_vbmi2, "avx512vbmi2");
detect!(has_vpclmul, "vpclmulqdq");
detect!(has_gfni, "gfni");
