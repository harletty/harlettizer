// AVX-512F intrinsics became stable in Rust 1.89. Keep the workspace
// minimum toolchain usable without enabling unstable features.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(hz_avx512)");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
        || std::env::var_os("CARGO_FEATURE_SCALAR").is_some()
    {
        return;
    }
    let rustc = std::env::var_os("RUSTC").expect("Cargo sets RUSTC");
    let Ok(output) = std::process::Command::new(rustc).arg("--version").output() else {
        return;
    };
    let version = String::from_utf8_lossy(&output.stdout);
    let mut parts = version
        .split_whitespace()
        .nth(1)
        .unwrap_or_default()
        .split('.');
    let mut next = || parts.next()?.parse::<u32>().ok();
    let (Some(major), Some(minor)) = (next(), next()) else {
        return;
    };
    if output.status.success() && (major, minor) >= (1, 89) {
        println!("cargo::rustc-cfg=hz_avx512");
    }
}
