//! An output that takes its place once it is whole.
//!
//! A command that can still fail after it has started to write would leave
//! part of a file, and where there was one before, nothing of that.

use hz_core::{Error, Result};
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, ErrorKind};
#[cfg(unix)]
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// The place of an output that is written beside it, and put there by
/// [`Staged::keep`]. Dropped before that, what was written is removed and what
/// was there is as it was. Drop the file first: what it has yet to write would
/// come too late.
///
/// On Unix a file that is there is written over, not moved onto: it stays the
/// same file, with its owner, its group, its permissions and any access list,
/// none of which a new file could be given for certain. So another hard link to
/// it has the new content too. Until then what is written is for its owner
/// alone.
///
/// Elsewhere a file that is there is refused: none can be replaced without
/// opening it to others. So is a device that does not say it is one, as `NUL` may
/// not. A new file takes the access list of its folder, as any new file does.
///
/// A file that has appeared meanwhile where there was none is not replaced. It is
/// looked for just before the move: one that comes between the two is.
///
/// The folder has to take a new file, also where the one that is there could be
/// written without.
///
/// A link is followed, one that leads nowhere yet too. What is there and is no
/// regular file, a FIFO or a device, holds nothing to keep and is written as it is.
#[derive(Debug)]
pub struct Staged {
    /// As it was named, for what is said of it.
    out: PathBuf,
    /// None once it is in its place, or if it is written in place.
    beside: Option<Beside>,
}

/// Nobody was told that it would be replaced.
const APPEARED: &str = "a file has appeared there meanwhile";

#[derive(Debug)]
struct Beside {
    /// What is written, as who writes it has it: a second handle would not be told
    /// of what went wrong before it was opened.
    file: File,
    /// Where it is written.
    path: PathBuf,
    /// Where it is to be.
    place: PathBuf,
    /// The file that was there, open to be written over: the one looked at,
    /// whatever its name has come to lead to since.
    #[cfg(unix)]
    over: Option<File>,
}

impl Staged {
    /// Whether `out` can be written, to be asked before anything else is done:
    /// see [`Staged`] for what cannot.
    pub fn check(out: &Path) -> Result<()> {
        let looked = || found(std::fs::metadata(out)).map_err(|e| Error::io(out, e));
        if cfg!(not(unix)) && looked()?.is_some_and(|there| there.is_file()) {
            let why = "is there already, and here a file cannot be replaced without opening \
                       it to others; remove it or name another";
            return Err(Error::refused(out, why));
        }
        // Else it would be found out once all is written.
        let named = out.to_string_lossy();
        let named = named.strip_suffix('.').unwrap_or(&named);
        if named.ends_with(std::path::is_separator) || out.file_name().is_none() {
            return Err(Error::refused(out, "names a directory, not a file"));
        }
        Ok(())
    }

    /// A file to write what `out` is to be.
    pub fn create(out: &Path) -> Result<(File, Self)> {
        Self::check(out)?;
        let staged = |beside| Self {
            out: out.to_path_buf(),
            beside,
        };
        let failed = |e| Error::io(out, e);
        let in_place = || Ok((File::create(out).map_err(failed)?, staged(None)));
        let (place, over) = match found(std::fs::metadata(out)).map_err(failed)? {
            // Only on Unix: [`Staged::check`].
            Some(there) if there.is_file() => {
                // Said before anything is written, not after all of it.
                let place = std::fs::canonicalize(out).map_err(failed)?;
                let over = OpenOptions::new().write(true).open(&place);
                (place, Some(over.map_err(failed)?))
            }
            // Nothing, or a link that leads nowhere yet.
            None => match found(out.symlink_metadata()).map_err(failed)? {
                None => (out.to_path_buf(), None),
                Some(link) if link.is_symlink() => (led_to(out)?, None),
                Some(_) => return Err(failed(io::Error::other(APPEARED))),
            },
            Some(_) => return in_place(),
        };
        let (path, file) = beside(&place, over.is_some()).map_err(failed)?;
        let kept = file.try_clone().map_err(|e| {
            let _ = std::fs::remove_file(&path);
            failed(e)
        })?;
        let beside = Beside {
            file: kept,
            path,
            place,
            #[cfg(unix)]
            over,
        };
        Ok((file, staged(Some(beside))))
    }

    /// Put what was written in its place. The file has to be closed. It is seen
    /// written first: where that fails, as on a share that is full, it is not whole,
    /// and is removed. Where it cannot take its place it stays beside, and the error
    /// says where. A file to be written over is as it was if there is no room for
    /// what it gains, and nothing is written if its name has come to lead elsewhere.
    pub fn keep(mut self) -> Result<()> {
        if let Some(beside) = &self.beside {
            let written = beside.file.sync_all();
            written.map_err(|e| Error::io(&self.out, e))?;
        }
        let Some(beside) = self.beside.take() else {
            return Ok(());
        };
        let kept = beside.path.display().to_string();
        put(beside, &self.out).map_err(|e| {
            let why = format!("could not be replaced ({e}); what was written is in {kept}");
            Error::refused(&self.out, why)
        })
    }
}

/// Put what is written at `beside` where `out` asked for it.
#[cfg(unix)]
fn put(beside: Beside, out: &Path) -> io::Result<()> {
    let Beside {
        path, place, over, ..
    } = beside;
    let Some(mut to) = over else {
        return put_where_nothing_was(&path, &place);
    };
    let mut from = File::open(&path)?;
    // Both: a link may have been led elsewhere, or what it led to moved. Else
    // it would go to a file set aside, or to none.
    let there = |path: &Path| crate::paths::still_names(path, &to);
    if !(there(&place)? && there(out)?) {
        return Err(io::Error::other("it is no longer the file that was there"));
    }
    write_over(&mut from, &mut to)?;
    // The output is whole, so one left over is no failure.
    let _ = std::fs::remove_file(&path);
    Ok(())
}

/// Put what is written at `beside` where nothing was.
#[cfg(not(unix))]
fn put(beside: Beside, _out: &Path) -> io::Result<()> {
    let Beside { file, path, place } = beside;
    // Windows may not move one that is open.
    drop(file);
    put_where_nothing_was(&path, &place)
}

/// What was looked for, or none where it is not there. That it could not be seen is no
/// reason to take it for either: what is there would be lost.
fn found(looked: io::Result<Metadata>) -> io::Result<Option<Metadata>> {
    match looked {
        Ok(there) => Ok(Some(there)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Where the file is to be that a link names, which leads nowhere yet.
fn led_to(link: &Path) -> Result<PathBuf> {
    let mut place = link.to_path_buf();
    // One in a circle has been refused: looking for its file is an error of its own.
    while let Ok(next) = std::fs::read_link(&place) {
        place.set_file_name(next);
    }
    Staged::check(&place)?;
    Ok(place)
}

fn put_where_nothing_was(path: &Path, place: &Path) -> io::Result<()> {
    // Nobody was told that one that has appeared meanwhile would be replaced.
    if found(place.symlink_metadata())?.is_some() {
        return Err(io::Error::other(APPEARED));
    }
    std::fs::rename(path, place)
}

impl Drop for Staged {
    fn drop(&mut self) {
        if let Some(Beside { file, path, .. }) = self.beside.take() {
            // Windows may not remove one that is open.
            drop(file);
            // Whatever stopped the command is what there is to say.
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Give `to` the content of `from`, and see it written. What `to` gains in
/// length is written first, behind what it has: that fails on a full disk with
/// nothing of the old content touched. What follows is written where there was
/// content already, which on most file systems takes no room.
#[cfg(unix)]
fn write_over(from: &mut (impl Read + Seek), to: &mut File) -> io::Result<()> {
    let old = to.metadata()?.len();
    let new = from.seek(SeekFrom::End(0))?;
    if new > old {
        from.seek(SeekFrom::Start(old))?;
        to.seek(SeekFrom::Start(old))?;
        let gained = io::copy(from, to).and_then(|_| to.sync_all());
        if let Err(e) = gained {
            to.set_len(old)?;
            return Err(e);
        }
    }
    from.rewind()?;
    to.rewind()?;
    let rest = io::copy(&mut from.take(old.min(new)), to)
        .and_then(|_| to.set_len(new))
        .and_then(|()| to.sync_all());
    rest.map_err(|e| io::Error::other(format!("{e}; that file is left part old, part new")))
}

/// A new file in the directory of `place`, by a name nothing there has;
/// `private` to make it readable by its owner alone, which only Unix is asked.
fn beside(place: &Path, private: bool) -> std::io::Result<(PathBuf, File)> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    if private {
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    }
    #[cfg(not(unix))]
    let _ = private;
    let mut n = 0u32;
    loop {
        let name = format!(".harlettizer-{}-{n}.partial", std::process::id());
        let path = place.with_file_name(name);
        match options.open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => n += 1,
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A fresh directory of its own for each test, removed when it ends.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let name = format!("hz-io-staged-{name}-{}", std::process::id());
            let dir = std::env::temp_dir().join(name);
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn files(&self) -> usize {
            std::fs::read_dir(&self.0).unwrap().count()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write(out: &Path, keep: bool) {
        let (mut file, staged) = Staged::create(out).unwrap();
        file.write_all(b"new").unwrap();
        drop(file);
        if keep {
            staged.keep().unwrap();
        }
    }

    #[test]
    fn an_output_is_there_once_it_is_kept() {
        let scratch = Scratch::new("kept");
        let out = scratch.0.join("out");
        write(&out, false);
        assert_eq!(scratch.files(), 0);
        write(&out, true);
        assert_eq!(std::fs::read(&out).unwrap(), b"new");
        assert_eq!(scratch.files(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn an_output_that_is_there_is_replaced_once_kept() {
        let scratch = Scratch::new("over");
        let out = scratch.0.join("out");
        std::fs::write(&out, "earlier").unwrap();
        // Two at a time do not share a file.
        let (_file, _other) = Staged::create(&out).unwrap();
        write(&out, false);
        assert_eq!(std::fs::read(&out).unwrap(), b"earlier");
        write(&out, true);
        assert_eq!(std::fs::read(&out).unwrap(), b"new");
        assert_eq!(scratch.files(), 2);
    }

    #[cfg(not(unix))]
    #[test]
    fn an_output_that_is_there_is_refused_and_left_as_it_is() {
        let scratch = Scratch::new("there");
        let (to, link) = (scratch.0.join("to"), scratch.0.join("link"));
        std::fs::write(&to, "earlier").unwrap();
        let mut names = vec![to.clone()];
        // A link takes a right that not every account has.
        if std::os::windows::fs::symlink_file(&to, &link).is_ok() {
            names.push(link);
        }
        for out in &names {
            let said = Staged::create(out).unwrap_err().to_string();
            assert!(said.contains("remove it or name another"), "{said}");
        }
        assert_eq!(std::fs::read(&to).unwrap(), b"earlier");
        assert_eq!(scratch.files(), names.len());
    }

    #[test]
    fn a_file_that_appears_meanwhile_is_not_replaced() {
        let scratch = Scratch::new("appeared");
        let out = scratch.0.join("out");
        let (mut file, staged) = Staged::create(&out).unwrap();
        file.write_all(b"new").unwrap();
        drop(file);
        std::fs::write(&out, "another").unwrap();
        staged.keep().unwrap_err();
        assert_eq!(std::fs::read(&out).unwrap(), b"another");
        assert_eq!(scratch.files(), 2);
    }

    #[test]
    fn an_output_where_there_is_no_directory_is_an_error() {
        let scratch = Scratch::new("nowhere");
        let said = Staged::create(&scratch.0.join("no/out")).unwrap_err();
        assert!(said.to_string().contains("out"), "{said}");
        assert_eq!(scratch.files(), 0);
        // A directory is no output, and nor is what is named as one.
        Staged::create(&scratch.0).unwrap_err();
        for end in ["/", "/.", "/.."] {
            let named = format!("{}{end}", scratch.0.join("out").display());
            let said = Staged::create(Path::new(&named)).unwrap_err().to_string();
            assert!(said.contains("names a directory"), "{said}");
        }
        assert_eq!(scratch.files(), 0);
    }

    #[test]
    fn what_cannot_be_seen_is_not_taken_for_gone() {
        let scratch = Scratch::new("unseen");
        assert!(found(std::fs::metadata(&scratch.0)).unwrap().is_some());
        let nothing = std::fs::metadata(scratch.0.join("out"));
        assert!(found(nothing).unwrap().is_none());
        for kind in [ErrorKind::Other, ErrorKind::PermissionDenied] {
            assert_eq!(found(Err(kind.into())).unwrap_err().kind(), kind);
        }
    }

    #[test]
    fn what_cannot_take_its_place_is_not_thrown_away() {
        let scratch = Scratch::new("stuck");
        let out = scratch.0.join("out");
        let (mut file, staged) = Staged::create(&out).unwrap();
        file.write_all(b"new").unwrap();
        drop(file);
        // A directory has come where the file was to go.
        std::fs::create_dir(&out).unwrap();
        let said = staged.keep().unwrap_err().to_string();
        let entries = std::fs::read_dir(&scratch.0).unwrap();
        let kept = entries
            .map(|entry| entry.as_ref().unwrap().path())
            .find(|path| *path != out)
            .expect("kept");
        assert!(said.contains(&kept.display().to_string()), "{said}");
        assert_eq!(std::fs::read(kept).unwrap(), b"new");
    }

    /// The file stays the one it was, so what restricts it stays too, and what
    /// is written beside it is its owner's alone.
    #[cfg(unix)]
    #[test]
    fn what_replaces_a_file_is_no_wider_open() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let scratch = Scratch::new("open");
        let out = scratch.0.join("out");
        std::fs::write(&out, "earlier and longer").unwrap();
        std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o640)).unwrap();
        let before = std::fs::metadata(&out).unwrap();
        let (mut file, staged) = Staged::create(&out).unwrap();
        assert_eq!(file.metadata().unwrap().mode() & 0o077, 0);
        file.write_all(b"new").unwrap();
        drop(file);
        staged.keep().unwrap();
        let after = std::fs::metadata(&out).unwrap();
        assert_eq!(after.ino(), before.ino());
        assert_eq!(after.mode() & 0o777, 0o640);
        assert_eq!(std::fs::read(&out).unwrap(), b"new");
        assert_eq!(scratch.files(), 1);
    }

    /// Reads as far as `left` bytes, then fails as a full disk would.
    #[cfg(unix)]
    struct Failing {
        content: std::io::Cursor<Vec<u8>>,
        left: usize,
    }

    #[cfg(unix)]
    impl Read for Failing {
        fn read(&mut self, into: &mut [u8]) -> io::Result<usize> {
            if self.left == 0 {
                return Err(io::Error::other("no room"));
            }
            let most = into.len().min(self.left);
            let read = self.content.read(&mut into[..most])?;
            self.left -= read;
            Ok(read)
        }
    }

    #[cfg(unix)]
    impl Seek for Failing {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            self.content.seek(to)
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_file_stays_as_it_was_where_there_is_no_room_for_what_it_gains() {
        let scratch = Scratch::new("full");
        let out = scratch.0.join("out");
        std::fs::write(&out, "earlier").unwrap();
        let mut to = OpenOptions::new().write(true).open(&out).unwrap();
        let mut from = Failing {
            content: std::io::Cursor::new(b"what is longer".to_vec()),
            left: 3,
        };
        write_over(&mut from, &mut to).unwrap_err();
        assert_eq!(std::fs::read(&out).unwrap(), b"earlier");
    }

    #[cfg(unix)]
    #[test]
    fn a_file_written_over_is_as_long_as_what_was_written() {
        let scratch = Scratch::new("lengths");
        let out = scratch.0.join("out");
        for content in ["earlier", "n", "what is longer", "", "new"] {
            let (mut file, staged) = Staged::create(&out).unwrap();
            file.write_all(content.as_bytes()).unwrap();
            drop(file);
            staged.keep().unwrap();
            assert_eq!(std::fs::read(&out).unwrap(), content.as_bytes());
        }
    }

    #[cfg(unix)]
    #[test]
    fn nothing_is_lost_where_the_output_has_moved_meanwhile() {
        for replaced in [false, true] {
            let scratch = Scratch::new(if replaced { "swapped" } else { "moved" });
            let (out, aside) = (scratch.0.join("out"), scratch.0.join("aside"));
            std::fs::write(&out, "earlier").unwrap();
            let (mut file, staged) = Staged::create(&out).unwrap();
            file.write_all(b"new").unwrap();
            drop(file);
            std::fs::rename(&out, &aside).unwrap();
            if replaced {
                std::fs::write(&out, "another").unwrap();
            }
            let said = staged.keep().unwrap_err().to_string();
            assert_eq!(std::fs::read(&aside).unwrap(), b"earlier");
            assert_eq!(out.exists(), replaced);
            let entries = std::fs::read_dir(&scratch.0).unwrap();
            let kept = entries
                .map(|entry| entry.unwrap().path())
                .find(|path| *path != out && *path != aside)
                .expect("kept");
            assert!(said.contains(&kept.display().to_string()), "{said}");
            assert_eq!(std::fs::read(kept).unwrap(), b"new");
        }
    }

    #[cfg(unix)]
    #[test]
    fn nothing_is_written_through_a_link_led_elsewhere_meanwhile() {
        use std::os::unix::fs::symlink;
        let scratch = Scratch::new("retargeted");
        let [out, first, second] = ["out", "first", "second"].map(|name| scratch.0.join(name));
        std::fs::write(&first, "first").unwrap();
        std::fs::write(&second, "second").unwrap();
        symlink("first", &out).unwrap();
        let (mut file, staged) = Staged::create(&out).unwrap();
        file.write_all(b"new").unwrap();
        drop(file);
        std::fs::remove_file(&out).unwrap();
        symlink("second", &out).unwrap();
        staged.keep().unwrap_err();
        assert_eq!(std::fs::read(&first).unwrap(), b"first");
        assert_eq!(std::fs::read(&second).unwrap(), b"second");
    }

    /// The link stays, and who may read what it leads to.
    #[cfg(unix)]
    #[test]
    fn what_a_link_leads_to_is_replaced() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let scratch = Scratch::new("link");
        let (to, out) = (scratch.0.join("to"), scratch.0.join("out"));
        symlink("to", &out).unwrap();
        // There is nothing there yet, and nothing is left there of what is not kept.
        write(&out, false);
        assert!(!to.exists());
        assert_eq!(scratch.files(), 1);
        write(&out, true);
        assert_eq!(std::fs::read(&to).unwrap(), b"new");
        std::fs::write(&to, "earlier").unwrap();
        std::fs::set_permissions(&to, std::fs::Permissions::from_mode(0o600)).unwrap();
        write(&out, false);
        assert_eq!(std::fs::read(&to).unwrap(), b"earlier");
        write(&out, true);
        assert_eq!(std::fs::read(&to).unwrap(), b"new");
        assert!(out.is_symlink());
        let mode = std::fs::metadata(&to).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        assert_eq!(scratch.files(), 2);
    }

    /// By way of others, into another directory, and to a whole path.
    #[cfg(unix)]
    #[test]
    fn a_link_that_leads_nowhere_yet_is_followed_to_its_end() {
        use std::os::unix::fs::symlink;
        let scratch = Scratch::new("links");
        let [out, next, dir] = ["out", "next", "dir"].map(|name| scratch.0.join(name));
        std::fs::create_dir(&dir).unwrap();
        symlink("next", &out).unwrap();
        symlink("dir/last", &next).unwrap();
        symlink(scratch.0.join("to"), dir.join("last")).unwrap();
        write(&out, true);
        assert_eq!(std::fs::read(scratch.0.join("to")).unwrap(), b"new");
        assert!(out.is_symlink() && next.is_symlink() && dir.join("last").is_symlink());
        assert_eq!(scratch.files(), 4);
        // None that goes in a circle, nor into a directory that is not there.
        let ends = ["circle", "no/out", "to/", "dir/."];
        for (n, end) in ends.into_iter().enumerate() {
            let link = scratch.0.join(if n == 0 {
                "circle".into()
            } else {
                format!("{n}")
            });
            symlink(end, &link).unwrap();
            Staged::create(&link).unwrap_err();
        }
        assert_eq!(scratch.files(), 4 + ends.len());
    }

    #[cfg(unix)]
    #[test]
    fn a_fifo_is_written_and_stays() {
        use std::os::unix::fs::FileTypeExt;
        let scratch = Scratch::new("fifo");
        let out = scratch.0.join("out");
        let made = std::process::Command::new("mkfifo").arg(&out).status();
        assert!(made.unwrap().success());
        let from = out.clone();
        let reader = std::thread::spawn(move || std::fs::read(from).unwrap());
        write(&out, true);
        assert_eq!(reader.join().unwrap(), b"new");
        assert!(std::fs::metadata(&out).unwrap().file_type().is_fifo());
        assert_eq!(scratch.files(), 1);
    }
}
