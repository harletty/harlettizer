// SPDX-License-Identifier: GPL-3.0-or-later
// Included from the three codec crates and the CLI. Keep selection separate
// from the codec-facing cfg. A build chooses one native implementation of
// each C ABI, and an individual encoder still has to request it.
fn main() {
    println!("cargo:rustc-check-cfg=cfg(hz_gpu)");
    println!("cargo:rerun-if-changed=../gpu/build.rs");
    #[cfg(feature = "hip")]
    {
        println!("cargo:rustc-cfg=hz_gpu");
        if env!("CARGO_PKG_NAME") != "hz-cli" {
            hip();
        }
    }
}

#[cfg(feature = "hip")]
fn hip() {
    use std::{env, path::PathBuf, process::Command};
    fn run(cmd: &mut Command) {
        let status = cmd.status().unwrap_or_else(|e| {
            panic!(
                "Could not execute {cmd:?} ({e}). Check ROCM_PATH or build without --features hip."
            )
        });
        assert!(
            status.success(),
            "{cmd:?} failed. Check HZ_ARCH and the ROCm toolchain."
        );
    }
    assert_eq!(
        env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("linux"),
        "The HIP backend currently requires Linux"
    );
    for path in ["kernel.hip", "../gpu/runtime.hpp"] {
        println!("cargo:rerun-if-changed={path}");
    }
    for key in ["ROCM_PATH", "HZ_ARCH"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let library = env!("CARGO_PKG_NAME").replace('-', "_");
    let rocm = PathBuf::from(env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into()));
    let arch = env::var("HZ_ARCH").unwrap_or_else(|_| "native".into());
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let obj = dir.join("kernel.o");
    run(Command::new(rocm.join("llvm/bin/clang++"))
        .args([
            "-O3",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-fwrapv",
            "-std=c++17",
            "-fPIC",
            "-c",
            "kernel.hip",
        ])
        .arg(format!("--rocm-path={}", rocm.display()))
        .arg(format!("--offload-arch={arch}"))
        .arg("-o")
        .arg(&obj));
    run(Command::new(rocm.join("llvm/bin/llvm-ar"))
        .arg("rcs")
        .arg(dir.join(format!("lib{library}.a")))
        .arg(obj));
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!(
        "cargo:rustc-link-search=native={}",
        rocm.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static={library}");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
