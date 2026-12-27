//! Where a trace goes, for the two encodes that write one: `HZ_IAMF_TRACE`
//! and `HZ_JOC_TRACE`, each a directory and the same names in it.

use hz_core::{Error, Result};
use std::path::{Path, PathBuf};

/// The files of a trace into `dir`: the positions, and the samples of each
/// of `channels`.
pub fn files(dir: &Path, channels: usize) -> (PathBuf, Vec<PathBuf>) {
    let samples = (0..channels).map(|n| dir.join(format!("element-{n}.f32")));
    (dir.join("positions.csv"), samples.collect())
}

/// Make `dir`, which `variable` names, and refuse a trace there when one of
/// its files, or of `written`, which the encode writes beside it, is one it
/// reads, or when two of them are one: before any of them is opened.
///
/// The directory comes first, since a path through one that is not there yet
/// is compared with nothing. So `written` is compared again with what is
/// read: `<dir>/../master.atmos` names the master only now.
pub fn check(
    variable: &'static str,
    dir: &Path,
    channels: usize,
    read: &[PathBuf],
    mut written: Vec<(&'static str, PathBuf)>,
) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|e| Error::io(dir, e))?;
    let (positions, samples) = files(dir, channels);
    let trace = std::iter::once(positions).chain(samples);
    written.extend(trace.map(|file| (variable, file)));
    for (_, file) in &written {
        hz_io::paths::refuse_inputs(read, file)?;
    }
    hz_io::paths::refuse_shared(&written)
}
