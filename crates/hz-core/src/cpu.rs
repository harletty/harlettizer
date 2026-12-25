//! What the processor offers beyond the target's baseline.

/// Whether this CPU takes the kernels built for AVX-512: those that enable no
/// more than `avx512f`, `avx512bw`, `avx512dq`, `avx512vl` and `avx512vnni`.
///
/// It asks for `avx512vbmi2` too, which no kernel uses: the first server
/// processors with AVX-512 lower their clock for wide multiplies, and those of
/// them that have `avx512vnni` do not have this. They stay on AVX2. The kernels
/// were timed on one processor, which does not slow down for them.
#[inline]
pub fn wide_vectors() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx512vbmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}
