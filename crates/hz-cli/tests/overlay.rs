//! `--overlay-passages` end to end, in the two commands that take it: what
//! the list says of a programme's end and of two sources wrong at once, and
//! what neither it nor the block report may cost — the stream, or the
//! refusal.
#[allow(dead_code)]
#[path = "../src/fixtures.rs"]
mod fixtures;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Each command that writes an overlay, and what its stream is called.
const COMMANDS: [(&str, &[&str], &str); 2] = [
    ("encode", &["encode"], "out.thd"),
    ("iamf", &["iamf", "--objects"], "out.iamf"),
];

/// The objects the master has beside its 7.1 bed, the last two of them the
/// sources: enough elements left for a TrueHD object programme.
const OBJECTS: usize = 6;

/// Every bound but the cost, declined: the one these tests are about.
const DECLINED: [&str; 10] = [
    "--overlay-drift",
    "0",
    "--overlay-spread",
    "0",
    "--overlay-wobble",
    "0",
    "--overlay-level",
    "0",
    "--overlay-masking",
    "0",
];

fn run(command: &[&str], master: &Path, out: &Path, extra: &[&str]) -> Output {
    // Settings that set nothing, whatever this machine has.
    let settings = master.with_file_name("settings.yaml");
    fs::write(&settings, "evolution_key: null\n").unwrap();
    run_with(&settings, command, master, out, extra)
}

fn run_with(
    settings: &Path,
    command: &[&str],
    master: &Path,
    out: &Path,
    extra: &[&str],
) -> Output {
    Command::new(env!("CARGO_BIN_EXE_harlettizer"))
        .args(command)
        .args(["--overlay", "2"])
        .args(extra)
        .arg("--config")
        .arg(settings)
        .arg(master)
        .arg("--out")
        .arg(out)
        .output()
        .unwrap()
}

fn said(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// The list's lines, split, without their heading.
fn listed(path: &Path) -> Vec<Vec<String>> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .skip(1)
        .map(|line| line.split('\t').map(str::to_string).collect())
        .collect()
}

/// The stream, the block report and the list are three files. Two of them
/// under one path, however it is spelt, is refused before any is opened:
/// what was there is still there.
#[test]
fn outputs_that_are_one_file_are_refused_before_any_is_opened() {
    for (name, command, stream) in COMMANDS {
        let dir = fixtures::scratch("overlay", &format!("one-file-{name}"));
        let master = fixtures::master_with(&dir, 4800, OBJECTS);
        fs::create_dir(dir.join("sub")).unwrap();
        let out = dir.join(stream);
        let other = dir.join("other.txt");
        let spelt =
            |path: &Path| -> PathBuf { dir.join("sub").join("..").join(path.file_name().unwrap()) };
        let refused = |extra: &[(&str, &Path)], there: &Path| {
            let args: Vec<&str> = extra
                .iter()
                .flat_map(|(flag, path)| [*flag, path.to_str().unwrap()])
                .collect();
            // As much when the file is yet to be made as when it is there.
            for before in [None, Some(&b"what was there"[..])] {
                for path in [&out, &other] {
                    let _ = fs::remove_file(path);
                }
                if let Some(before) = before {
                    fs::write(there, before).unwrap();
                }
                let output = run(command, &master, &out, &args);
                let said = said(&output);
                assert!(!output.status.success(), "{name} {args:?}");
                assert!(said.contains("the same file"), "{name} {args:?}: {said}");
                assert_eq!(fs::read(there).ok().as_deref(), before, "{name} {args:?}");
            }
        };
        refused(&[("--overlay-passages", &out)], &out);
        refused(&[("--overlay-passages", &spelt(&out))], &out);
        refused(&[("--overlay-report", &spelt(&out))], &out);
        refused(
            &[
                ("--overlay-passages", &other),
                ("--overlay-report", &spelt(&other)),
            ],
            &other,
        );
        // Two names for a file yet to be made are one on a volume that does
        // not tell their case apart, which nothing says beforehand.
        let shouted = dir.join(stream.to_uppercase());
        for flag in ["--overlay-passages", "--overlay-report"] {
            for path in [&out, &other] {
                let _ = fs::remove_file(path);
            }
            let output = run(command, &master, &out, &[flag, shouted.to_str().unwrap()]);
            assert!(said(&output).contains("the same file"), "{name} {flag}");
            assert!(!out.exists() && !shouted.exists(), "{name} {flag}");
        }

        // A second name of its own, for a file that is there.
        fs::write(&out, "what was there").unwrap();
        let hard = dir.join("hard.tsv");
        fs::hard_link(&out, &hard).unwrap();
        for flag in ["--overlay-passages", "--overlay-report"] {
            let output = run(command, &master, &out, &[flag, hard.to_str().unwrap()]);
            assert!(said(&output).contains("the same file"), "{name} {flag}");
            assert_eq!(fs::read(&out).unwrap(), b"what was there");
        }
        fs::remove_file(&hard).unwrap();

        #[cfg(unix)]
        {
            // Through a link to a file that may not be there yet.
            let link = dir.join("link.tsv");
            std::os::unix::fs::symlink(stream, &link).unwrap();
            refused(&[("--overlay-passages", &link)], &out);

            // A device keeps nothing to overwrite, the settings' own included.
            let mut args = DECLINED.to_vec();
            args.extend(["--overlay-cost", "0"]);
            args.extend(["--overlay-passages", "/dev/null"]);
            args.extend(["--overlay-report", "/dev/null"]);
            let output = run_with(Path::new("/dev/null"), command, &master, &out, &args);
            assert!(output.status.success(), "{name}: {}", said(&output));
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

/// One directory under two paths no link explains — a bind mount here, the
/// case of a directory's name on a volume that does not tell it — is one
/// directory: two new names in it are compared as in any other.
///
/// The mount is in a namespace of the test's own, which takes no privilege
/// but which a system may refuse: the test then says so and passes.
#[cfg(target_os = "linux")]
#[test]
fn one_directory_under_two_paths_is_one_directory() {
    for (name, command, stream) in COMMANDS {
        let dir = fixtures::scratch("overlay", &format!("two-paths-{name}"));
        let master = fixtures::master_with(&dir, 4800, OBJECTS);
        let (here, there) = (dir.join("here"), dir.join("there"));
        fs::create_dir(&here).unwrap();
        fs::create_dir(&there).unwrap();
        let mounted = |then: &[&str]| {
            Command::new("unshare")
                .args(["--user", "--map-root-user", "--mount", "sh", "-c"])
                .arg("mount --bind \"$1\" \"$2\" || exit 99; shift 2; exec \"$@\"")
                .arg("sh")
                .args([&here, &there])
                .args(then)
                .output()
        };
        if !mounted(&["true"]).is_ok_and(|output| output.status.success()) {
            eprintln!("no mount namespace to be had: not tested");
            return;
        }
        let out = here.join(stream);
        for beside in [stream.to_string(), stream.to_uppercase()] {
            for flag in ["--overlay-passages", "--overlay-report"] {
                let mut args = vec![env!("CARGO_BIN_EXE_harlettizer")];
                args.extend(command);
                args.extend(["--config", "/dev/null", "--overlay", "2", flag]);
                let beside = there.join(&beside);
                args.extend([&beside, &master].map(|path| path.to_str().unwrap()));
                args.extend(["--out", out.to_str().unwrap()]);
                let output = mounted(&args).unwrap();
                let said = said(&output);
                assert!(said.contains("the same file"), "{name} {flag}: {said}");
                assert_eq!(fs::read_dir(&here).unwrap().count(), 0, "{name} {flag}");
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

/// Neither the list nor the block report is written over anything the encode
/// reads — the master's config, metadata and audio, and the settings — under
/// its own name or another, and no output is opened before that is known.
#[test]
fn nothing_the_encode_reads_is_overwritten() {
    for (name, command, stream) in COMMANDS {
        let dir = fixtures::scratch("overlay", &format!("inputs-{name}"));
        let master = fixtures::master_with(&dir, 4800, OBJECTS);
        let settings = dir.join("settings.yaml");
        fs::write(&settings, "evolution_key: null\n").unwrap();
        let mut inputs = vec![
            master.clone(),
            dir.join("m.atmos.metadata"),
            dir.join("m.atmos.audio"),
        ];
        // Only `encode` signs what it writes, and so reads them.
        if name == "encode" {
            inputs.push(settings.clone());
        }
        let out = dir.join(stream);
        for input in &inputs {
            let before = fs::read(input).unwrap();
            let hard = dir.join("hard.tsv");
            fs::hard_link(input, &hard).unwrap();
            #[cfg(unix)]
            let link = dir.join("link.tsv");
            #[cfg(unix)]
            {
                let _ = fs::remove_file(&link);
                std::os::unix::fs::symlink(input, &link).unwrap();
            }
            let names = [
                input,
                &hard,
                #[cfg(unix)]
                &link,
            ];
            for path in names {
                for flag in ["--overlay-passages", "--overlay-report"] {
                    let output = run_with(
                        &settings,
                        command,
                        &master,
                        &out,
                        &[flag, path.to_str().unwrap()],
                    );
                    let said = said(&output);
                    let case = format!("{name} {flag} {}", path.display());
                    assert!(fs::read(input).unwrap() == before, "{case}: overwritten");
                    assert!(!output.status.success(), "{case}");
                    assert!(said.contains("which this reads"), "{case}: {said}");
                    assert!(!out.exists(), "{case}: the stream was opened");
                }
            }
            fs::remove_file(&hard).unwrap();
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

/// What `HZ_IAMF_TRACE` writes is written while the encode runs, beside its
/// outputs: none of them may be one of its files, whether or not they, or
/// the trace's directory, are there yet.
#[test]
fn no_output_is_a_file_of_the_trace() {
    let dir = fixtures::scratch("overlay", "trace");
    let master = fixtures::master_with(&dir, 4800, OBJECTS);
    let settings = dir.join("settings.yaml");
    let trace = dir.join("trace");
    let run = |overlay: &[&str], out: &Path, extra: &[&str]| {
        fs::write(&settings, "evolution_key: null\n").unwrap();
        Command::new(env!("CARGO_BIN_EXE_harlettizer"))
            .env("HZ_IAMF_TRACE", &trace)
            .args(["iamf", "--objects"])
            .args(overlay)
            .args(extra)
            .arg("--config")
            .arg(&settings)
            .arg(&master)
            .arg("--out")
            .arg(out)
            .output()
            .unwrap()
    };
    let overlay = [&["--overlay", "2", "--overlay-cost", "0"], &DECLINED[..]].concat();
    let out = dir.join("out.iamf");

    // Beside them, it is written as it always was.
    let list = dir.join("passages.tsv");
    let apart = ["--overlay-passages", list.to_str().unwrap()];
    let output = run(&overlay, &out, &apart);
    assert!(output.status.success(), "{}", said(&output));
    let last = fs::read_dir(&trace).unwrap().count() - 2;
    let files = [
        "element-0.f32",
        &format!("element-{last}.f32"),
        "positions.csv",
    ]
    .map(|file| trace.join(file));
    assert!(files.iter().all(|file| file.exists()), "{files:?}");

    for file in &files {
        for before in [None, Some(&b"what was there"[..])] {
            for (overlay, flag) in [
                (&[][..], "--out"),
                (&overlay, "--out"),
                (&overlay, "--overlay-report"),
                (&overlay, "--overlay-passages"),
            ] {
                let _ = fs::remove_dir_all(&trace);
                let _ = fs::remove_file(&out);
                if let Some(before) = before {
                    fs::create_dir(&trace).unwrap();
                    fs::write(file, before).unwrap();
                }
                let output = if flag == "--out" {
                    run(overlay, file, &[])
                } else {
                    run(overlay, &out, &[flag, file.to_str().unwrap()])
                };
                let said = said(&output);
                let case = format!("{overlay:?} {flag} {}", file.display());
                assert!(!output.status.success(), "{case}");
                assert!(said.contains("the same file"), "{case}: {said}");
                assert_eq!(fs::read(file).ok().as_deref(), before, "{case}");
                assert!(!out.exists(), "{case}: the stream was opened");
            }
        }
    }

    // An output through the trace's directory names the master once the
    // directory is made, and nothing before.
    let config = fs::read(&master).unwrap();
    let through = trace.join("..").join(master.file_name().unwrap());
    let through = through.to_str().unwrap();
    for (overlay, flag) in [
        (&[][..], "--out"),
        (&overlay, "--out"),
        (&overlay, "--overlay-report"),
        (&overlay, "--overlay-passages"),
    ] {
        let _ = fs::remove_dir_all(&trace);
        let _ = fs::remove_file(&out);
        let output = if flag == "--out" {
            run(overlay, Path::new(through), &[])
        } else {
            run(overlay, &out, &[flag, through])
        };
        let case = format!("{overlay:?} {flag}");
        assert!(fs::read(&master).unwrap() == config, "{case}: overwritten");
        assert!(said(&output).contains("which this reads"), "{case}");
        assert!(!out.exists(), "{case}: the stream was opened");
    }

    // Without an overlay its accounts are not written, whatever they name.
    for flag in ["--overlay-report", "--overlay-passages"] {
        for unwritten in [&out, &files[0]] {
            let output = run(&[], &out, &[flag, unwritten.to_str().unwrap()]);
            assert!(output.status.success(), "{flag}: {}", said(&output));
        }
    }
    fs::remove_file(&out).unwrap();

    // Nor is it written over what the encode reads.
    let audio = dir.join("m.atmos.audio");
    let before = fs::read(&audio).unwrap();
    let _ = fs::remove_dir_all(&trace);
    fs::create_dir(&trace).unwrap();
    fs::hard_link(&audio, &files[0]).unwrap();
    let output = run(&[], &out, &[]);
    assert!(
        fs::read(&audio).unwrap() == before,
        "the input was overwritten"
    );
    assert!(
        said(&output).contains("which this reads"),
        "{}",
        said(&output)
    );
    assert!(!out.exists(), "the stream was opened");
    fs::remove_dir_all(dir).unwrap();
}

/// A programme that ends part way through a block ends its last passage
/// there: at `--frames`, and at its own end.
#[test]
fn a_passage_ends_no_later_than_the_programme() {
    for (name, command, stream) in COMMANDS {
        for (samples, frames, end) in [(4800, Some("480"), 0.010), (4801, None, 4801.0 / 48_000.0)]
        {
            let dir = fixtures::scratch("overlay", &format!("end-{name}-{samples}"));
            let master = fixtures::master_with(&dir, samples, OBJECTS);
            let list = dir.join("passages.tsv");
            let mut args = DECLINED.to_vec();
            args.extend(["--overlay-cost", "0.000001"]);
            args.extend(["--overlay-passages", list.to_str().unwrap()]);
            args.extend(frames.iter().flat_map(|frames| ["--frames", *frames]));
            run(command, &master, &dir.join(stream), &args);
            let lines = listed(&list);
            let last = lines
                .iter()
                .map(|line| line[3].parse::<f64>().unwrap())
                .fold(0.0, f64::max);
            assert!((last - end).abs() < 1e-6, "{name}: to {last}, not {end}");
            for line in &lines {
                let [from, to, past, at] =
                    [2, 3, 4, 6].map(|field: usize| line[field].parse::<f64>().unwrap());
                assert!(past <= to - from + 2e-6, "{name}: {line:?}");
                assert!(from <= at && at < to, "{name}: {line:?}");
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }
}

/// The list contradicts nothing it is about: a passage of ten samples lasts
/// ten samples, and what was measured past a bound reads as past it, however
/// close the two are.
#[test]
fn a_passage_reads_as_long_and_as_far_as_it_was() {
    for (name, command, stream) in COMMANDS {
        let dir = fixtures::scratch("overlay", &format!("precision-{name}"));
        let list = dir.join("passages.tsv");
        let lines = |samples: usize, cost: &str| {
            let master = fixtures::master_with(&dir, samples, OBJECTS);
            let mut args = DECLINED.to_vec();
            args.extend(["--overlay-cost", cost]);
            args.extend(["--overlay-passages", list.to_str().unwrap()]);
            run(command, &master, &dir.join(stream), &args);
            listed(&list)
        };
        let ten = lines(10, "0.000001");
        assert!(!ten.is_empty(), "{name}");
        for line in &ten {
            let samples = |field: usize| (line[field].parse::<f64>().unwrap() * 48_000.0).round();
            assert_eq!(
                [2, 3, 4].map(samples),
                [0.0, 10.0, 10.0],
                "{name}: {line:?}"
            );
        }

        // A bound a hair under what was measured, which three decimals would
        // write as the lesser of the two.
        let measured = |line: &Vec<String>| line[5].parse::<f64>().unwrap();
        let (rounded, worst) = lines(4800, "0.000001")
            .iter()
            .map(|line| ((measured(line) * 1000.0).round() / 1000.0, measured(line)))
            .find(|(rounded, worst)| rounded < worst)
            .expect("a measure that rounds down");
        let limit = (rounded + worst) / 2.0;
        let close = lines(4800, &limit.to_string());
        assert!(close.iter().any(|line| measured(line) == worst), "{name}");
        for line in &close {
            assert_eq!(line[7].parse::<f64>().unwrap(), limit, "{name}");
            assert!(measured(line) > limit, "{name}: {line:?}");
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

/// A list that cannot be written takes nothing away from the refusal: both
/// are said. On its own it is a failure too, and not a refusal.
#[test]
fn a_list_that_cannot_be_written_leaves_the_refusal_said() {
    for (name, command, stream) in COMMANDS {
        let dir = fixtures::scratch("overlay", &format!("unwritten-{name}"));
        let master = fixtures::master_with(&dir, 4800, OBJECTS);
        let list = dir.join("missing").join("passages.tsv");
        for (cost, refused) in [("0.01", true), ("0", false)] {
            let out = dir.join(stream);
            let mut args = DECLINED.to_vec();
            args.extend(["--overlay-cost", cost]);
            args.extend(["--overlay-passages", list.to_str().unwrap()]);
            let output = run(command, &master, &out, &args);
            let said = said(&output);
            assert!(!output.status.success(), "{name}: {said}");
            assert!(said.contains("passages.tsv"), "{name}: {said}");
            assert_eq!(said.contains("error: overlay: "), refused, "{name}: {said}");
            assert!(fs::metadata(&out).unwrap().len() > 0, "{name}: a stream");
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

/// Two sources past the cost at once are each listed, for as long as each
/// was, whichever of them fared worse: the second the whole programme, the
/// first all of it but the block it ends at the centre speaker's place.
#[test]
fn every_source_past_the_cost_is_listed() {
    for (name, command, stream) in COMMANDS {
        let dir = fixtures::scratch("overlay", &format!("cost-{name}"));
        let master = fixtures::master_with(&dir, 4800, OBJECTS);
        let list = dir.join("passages.tsv");
        let mut args = DECLINED.to_vec();
        args.extend(["--overlay-cost", "0.000001"]);
        args.extend(["--overlay-passages", list.to_str().unwrap()]);
        run(command, &master, &dir.join(stream), &args);
        let lines = listed(&list);
        let told: Vec<_> = lines.iter().map(|line| line[..5].join(" ")).collect();
        let whole = [
            "cost 1 0.000000 0.100000 0.073333",
            "cost 2 0.000000 0.100000 0.100000",
        ];
        assert_eq!(told, whole, "{name}");
        fs::remove_dir_all(dir).unwrap();
    }
}
