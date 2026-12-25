// Whether the batched analysis is built: on x86-64, unless the portable
// arithmetic was asked for.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(hz_avx512)");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
        && std::env::var_os("CARGO_FEATURE_SCALAR").is_none()
    {
        println!("cargo::rustc-cfg=hz_avx512");
    }
}
