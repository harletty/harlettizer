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
            .env("CUDA_VISIBLE_DEVICES", "-1")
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
    assert!(!log.contains("HIP ") && !log.contains("CUDA "), "{log}");
    fs::remove_dir_all(dir).unwrap();
}

/// How a front end learns the backends of a build, on any machine: by the
/// exit status, of every command that takes one.
#[test]
fn a_backend_is_asked_for_with_help_and_only_the_builds_own_is_offered() {
    let built = [
        ("hip", cfg!(feature = "hip")),
        ("cuda", cfg!(feature = "cuda")),
    ];
    for command in ["encode", "dts", "ac3"] {
        for (backend, has) in built {
            let out = Command::new(env!("CARGO_BIN_EXE_harlettizer"))
                .args([command, "--gpu", backend, "--help"])
                .output()
                .unwrap();
            let status = if has { 0 } else { 2 };
            assert_eq!(out.status.code(), Some(status), "{command} {backend}");
        }
        let help = Command::new(env!("CARGO_BIN_EXE_harlettizer"))
            .args([command, "--help"])
            .output()
            .unwrap();
        let help = String::from_utf8_lossy(&help.stdout).into_owned();
        let line = help.lines().find(|l| l.contains("Explicit GPU backend"));
        let line = line.expect("--gpu is always described");
        for (backend, has) in built {
            assert_eq!(line.contains(backend), has, "{line}");
        }
        let refused = Command::new(env!("CARGO_BIN_EXE_harlettizer"))
            .args([command, "--gpu", "vulkan", "in.atmos", "--out", "out"])
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&refused.stderr).into_owned();
        assert!(said.contains("unknown GPU backend"), "{said}");
        for (backend, has) in built {
            assert_eq!(said.contains(backend), has, "{said}");
        }
    }
}

#[cfg(hz_gpu)]
#[test]
#[ignore = "requires a GPU matching the selected backend"]
fn gpu_matches_cpu() {
    let backend = env!("HZ_BACKEND").to_ascii_lowercase();
    let dir = fixtures::scratch("acceleration", "hardware");
    // Fill and reuse all six slots, then close an incomplete pair.
    let master = fixtures::master(&dir, 410_137);
    for (args, marker) in [
        (&["encode", "--cluster", "16"][..], "MLP units="),
        (&["encode", "--cluster", "16", "--fast"], "MLP units="),
        (
            &["encode", "--cluster", "12", "--presentations"],
            "MLP units=",
        ),
        (&["dts"], "DTS frames="),
        (&["dts", "--adpcm"], "DTS frames="),
        (
            &["ac3", "--eac3", "--joc", "--bitrate", "768"],
            "JOC frames=",
        ),
    ] {
        let (reference, _) = encode(&master, args, &[]);
        for extra in [
            &["--gpu", backend.as_str()][..],
            &["--gpu", backend.as_str(), "--gpu-verify"],
        ] {
            let (bytes, log) = encode(&master, args, extra);
            assert!(
                reference == bytes,
                "different stream for {args:?} {extra:?}"
            );
            if extra.contains(&"--gpu-verify") {
                assert!(
                    log.contains(&format!("{} {marker}", env!("HZ_BACKEND"))),
                    "{log}"
                );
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

#[cfg(hz_gpu)]
#[test]
fn unavailable_device_preserves_output() {
    let dir = fixtures::scratch("acceleration", "unavailable");
    let master = fixtures::master(&dir, 6879);
    let path = dir.join("existing.bin");
    fs::write(&path, b"preserve").unwrap();
    let backend = env!("HZ_BACKEND").to_ascii_lowercase();
    for args in [
        &["encode", "--cluster", "16"][..],
        &["dts"],
        &["ac3", "--eac3", "--joc", "--bitrate", "768"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_harlettizer"))
            .env("HIP_VISIBLE_DEVICES", "-1")
            .env("ROCR_VISIBLE_DEVICES", "")
            .env("CUDA_VISIBLE_DEVICES", "-1")
            .args(args)
            .args(["--gpu", &backend, "--config", "/dev/null"])
            .arg(&master)
            .arg("--out")
            .arg(&path)
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{args:?} {log}");
        assert!(log.contains("GPU"), "{args:?} {log}");
        assert_eq!(fs::read(&path).unwrap(), b"preserve");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn batch_reports_errors_and_continues_with_an_independent_file() {
    use std::io::Write;
    use std::process::Stdio;

    let dir = fixtures::scratch("acceleration", "batch");
    let master = fixtures::master(&dir, 6879);
    let (reference, _) = encode(&master, &["encode", "--cluster", "16"], &[]);
    let output = dir.join("second file.bin");
    let mut child = Command::new(env!("CARGO_BIN_EXE_harlettizer"))
        .args([
            "encode-batch",
            "--config",
            if cfg!(windows) { "NUL" } else { "/dev/null" },
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    writeln!(input, "invalid").unwrap();
    writeln!(input, "[\"encode-batch\"]").unwrap();
    writeln!(
        input,
        "{}",
        serde_json::json!(["encode", master, "--cluster", "16", "--out", output])
    )
    .unwrap();
    drop(input);
    let response = child.wait_with_output().unwrap();
    assert!(!response.status.success());
    for pipe in [response.stdout, response.stderr] {
        let text = String::from_utf8_lossy(&pipe);
        let markers: Vec<_> = text
            .lines()
            .filter_map(|s| s.strip_prefix("\0HZB1 "))
            .collect();
        assert_eq!(markers, ["ERROR", "ERROR", "OK"]);
    }
    assert!(fs::read(output).unwrap() == reference);
    fs::remove_dir_all(dir).unwrap();
}
