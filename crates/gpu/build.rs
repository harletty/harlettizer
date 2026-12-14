// SPDX-License-Identifier: GPL-3.0-or-later
// Included from the three codec crates and the CLI. Select a single native
// implementation of each C ABI. An encoder still has to request it.
#[cfg(all(feature = "cuda", feature = "hip"))]
compile_error!("choose one GPU backend per build: --features cuda or --features hip");

use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(hz_gpu)");
    println!("cargo:rerun-if-changed=../gpu/build.rs");
    let backend = if cfg!(feature = "cuda") {
        "CUDA"
    } else if cfg!(feature = "hip") {
        "HIP"
    } else {
        return;
    };
    println!("cargo:rustc-cfg=hz_gpu");
    println!("cargo:rustc-env=HZ_BACKEND={backend}");
    if env!("CARGO_PKG_NAME") == "hz-cli" {
        return;
    }
    assert_eq!(
        env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("linux"),
        "The {backend} backend currently requires Linux"
    );
    for path in ["kernel.hip", "../gpu/runtime.hpp"] {
        println!("cargo:rerun-if-changed={path}");
    }

    let (mut compiler, archiver, lib, runtime) = if cfg!(feature = "cuda") {
        cuda()
    } else {
        hip()
    };
    if env::var_os("CARGO_FEATURE_GPU_GRAPHS").is_some() {
        compiler.arg("-DHZ_GPU_GRAPHS");
    }
    let library = env!("CARGO_PKG_NAME").replace('-', "_");
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let obj = dir.join("kernel.o");
    run(compiler
        .args(["-O3", "-std=c++17", "-c", "kernel.hip", "-o"])
        .arg(&obj));
    run(Command::new(archiver)
        .arg("rcs")
        .arg(dir.join(format!("lib{library}.a")))
        .arg(obj));
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static={library}");
    println!("cargo:rustc-link-lib=dylib={runtime}");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

fn run(cmd: &mut Command) {
    let status=cmd.status().unwrap_or_else(|e|panic!("Could not execute {cmd:?} ({e}). Check the GPU toolkit path or build without GPU features."));
    assert!(
        status.success(),
        "{cmd:?} failed. Check the target architecture and toolchain."
    );
}

type Toolchain = (Command, PathBuf, PathBuf, &'static str);

fn hip() -> Toolchain {
    for key in ["ROCM_PATH", "HZ_ARCH"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let root = PathBuf::from(env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into()));
    let arch = env::var("HZ_ARCH").unwrap_or_else(|_| "native".into());
    let mut cmd = Command::new(root.join("llvm/bin/clang++"));
    cmd.args(["-ffp-contract=off", "-fno-fast-math", "-fwrapv", "-fPIC"])
        .arg(format!("--rocm-path={}", root.display()))
        .arg(format!("--offload-arch={arch}"));
    (
        cmd,
        root.join("llvm/bin/llvm-ar"),
        root.join("lib"),
        "amdhip64",
    )
}

fn cuda() -> Toolchain {
    println!("cargo:rerun-if-changed=../gpu/cuda.hpp");
    for key in ["CUDA_PATH", "HZ_CUDA_ARCH", "NVCC_CCBIN"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let root = PathBuf::from(env::var_os("CUDA_PATH").unwrap_or_else(|| "/usr/local/cuda".into()));
    // A real architecture also emits forward-compatible PTX, even on a
    // build machine that has no NVIDIA driver.
    let arch = env::var("HZ_CUDA_ARCH").unwrap_or_else(|_| "sm_75".into());
    let mut cmd = Command::new(root.join("bin/nvcc"));
    cmd.args([
        "-x",
        "cu",
        "-DHZ_CUDA",
        "--fmad=false",
        "--ftz=false",
        "--prec-div=true",
        "--prec-sqrt=true",
        "-Xcompiler=-fPIC,-fwrapv,-ffp-contract=off,-fno-fast-math",
    ])
    .arg(format!("--gpu-architecture={arch}"));
    let lib = [
        root.join("lib64"),
        root.join("lib"),
        root.join("targets/x86_64-linux/lib"),
        root.join("targets/sbsa-linux/lib"),
    ]
    .into_iter()
    .find(|p| p.join("libcudart.so").is_file())
    .unwrap_or_else(|| {
        panic!(
            "Cannot find libcudart.so under {}. Set CUDA_PATH to the CUDA toolkit root.",
            root.display()
        )
    });
    (cmd, "ar".into(), lib, "cudart")
}
