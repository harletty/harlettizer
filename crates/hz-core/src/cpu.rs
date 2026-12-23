//! What the processor offers beyond the target's baseline.

/// Whether this CPU takes the kernels built for AVX-512: those that enable no
/// more than `avx512f`, `avx512bw`, `avx512dq`, `avx512vl` and `avx512vnni`.
///
/// The last are the sixteen-bit dot products. Asking for them everywhere also
/// leaves out the first processors to have AVX-512, those that slow down for
/// it.
#[inline]
pub fn wide_vectors() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}
