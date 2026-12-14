// SPDX-License-Identifier: GPL-3.0-or-later
//! Verify the opt-in boundary and compare the entire elementary stream.
#[allow(dead_code)]
#[path = "../src/fixtures.rs"]
mod fixtures;

use std::fs;
use std::path::Path;
use std::process::Command;

fn encode(master: &Path, args: &[&str], extra: &[&str]) -> (Vec<u8>, String) {
    let path = master.with_file_name("stream.bin");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_harlettizer"));
    if extra.is_empty() {
        // An old experiment's environment must never opt in.
        cmd.env("HIP_VISIBLE_DEVICES", "-1")
            .env("HZ_GPU", "16")
            .env("HZ_VERIFY", "1");
    }
    let out = cmd
        .args(args)
        .args(extra)
        .arg("--config")
        .arg(if cfg!(windows) { "NUL" } else { "/dev/null" })
        .arg(master)
        .arg("--out")
        .arg(&path)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{args:?} {extra:?}\n{log}");
    let bytes = fs::read(&path).unwrap();
    fs::remove_file(path).unwrap();
    assert!(!bytes.is_empty());
    (bytes, log)
}

#[test]
fn cpu_is_the_default_even_without_a_visible_device() {
    let dir = fixtures::scratch("acceleration", "default");
    let master = fixtures::master(&dir, 6879);
    let (_, log) = encode(&master, &["encode", "--cluster", "16"], &[]);
    assert!(!log.contains("HIP "), "{log}");
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(hz_gpu)]
#[test]
#[ignore = "requires a supported AMD GPU"]
fn hip_matches_cpu() {
    let dir = fixtures::scratch("acceleration", "hardware");
    let master = fixtures::master(&dir, 54319);
    for (args, marker) in [
        (&["encode", "--cluster", "16"][..], "HIP MLP units="),
        (&["encode", "--cluster", "16", "--fast"], "HIP MLP units="),
        (&["dts"], "HIP DTS frames="),
        (
            &["ac3", "--eac3", "--joc", "--bitrate", "768"],
            "HIP JOC frames=",
        ),
    ] {
        let (reference, _) = encode(&master, args, &[]);
        for extra in [&["--gpu", "hip"][..], &["--gpu", "hip", "--gpu-verify"]] {
            let (bytes, log) = encode(&master, args, extra);
            assert!(
                reference == bytes,
                "different stream for {args:?} {extra:?}"
            );
            if extra.contains(&"--gpu-verify") {
                assert!(log.contains(marker), "{log}");
                if args[0] == "encode" {
                    assert!(
                        log.split_whitespace().any(|field| field
                            .strip_prefix("packed=")
                            .and_then(|v| v.parse::<usize>().ok())
                            .is_some_and(|n| n > 0)),
                        "{log}"
                    );
                }
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
