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
    Command::new(env!("CARGO_BIN_EXE_harlettizer"))
        .args(command)
        .args(["--overlay", "2"])
        .args(extra)
        .arg("--config")
        .arg(if cfg!(windows) { "NUL" } else { "/dev/null" })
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
        #[cfg(unix)]
        {
            // Through a link to a file that may not be there yet.
            let link = dir.join("link.tsv");
            std::os::unix::fs::symlink(stream, &link).unwrap();
            refused(&[("--overlay-passages", &link)], &out);

            // And under a second name of its own.
            let _ = fs::remove_file(&out);
            fs::write(&out, "what was there").unwrap();
            let hard = dir.join("hard.tsv");
            fs::hard_link(&out, &hard).unwrap();
            let output = run(
                command,
                &master,
                &out,
                &["--overlay-passages", hard.to_str().unwrap()],
            );
            assert!(said(&output).contains("the same file"), "{name}");
            assert_eq!(fs::read(&out).unwrap(), b"what was there");
            fs::remove_file(&hard).unwrap();

            // A device keeps nothing to overwrite.
            let mut args = DECLINED.to_vec();
            args.extend(["--overlay-cost", "0"]);
            args.extend(["--overlay-passages", "/dev/null"]);
            args.extend(["--overlay-report", "/dev/null"]);
            let output = run(command, &master, &out, &args);
            assert!(output.status.success(), "{name}: {}", said(&output));
        }
        fs::remove_dir_all(dir).unwrap();
    }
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
            assert!((last - end).abs() < 6e-4, "{name}: to {last}, not {end}");
            for line in &lines {
                let [from, to, past, at] =
                    [2, 3, 4, 6].map(|field: usize| line[field].parse::<f64>().unwrap());
                assert!(past <= to - from + 1.1e-3, "{name}: {line:?}");
                assert!(from <= at && at < to, "{name}: {line:?}");
            }
            fs::remove_dir_all(dir).unwrap();
        }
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
        let whole = ["cost 1 0.000 0.100 0.073", "cost 2 0.000 0.100 0.100"];
        assert_eq!(told, whole, "{name}");
        fs::remove_dir_all(dir).unwrap();
    }
}
