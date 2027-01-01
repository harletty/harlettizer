//! The frames of a stream on their way to its file: they wait for the dialogue level
//! they are to state, and go into an MP4 or out as sync frames.

use super::level::{Level, Measuring};
use hz_ac4::presentation::Dialnorm;
use hz_ac4::toc::Toc;
use hz_ac4::{FRAME_LENGTH, OUTPUT_DELAY, SAMPLE_RATE, dsi, encoder, frame};
use hz_core::{Error, Result};
use hz_io::staged::Staged;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// The bytes of frames that wait for the level before the encode waits too: those of
/// 20 minutes at 448 kb/s, in which hours are measured.
pub(super) const MOST_WAITING: usize = 64 << 20;

/// The dialogue level that every frame says, and nothing in it depends on.
pub(super) enum Stated {
    /// This, with what it was measured by if it was.
    As(Dialnorm, Option<Level>),
    /// What is being measured still.
    Later(Measuring, Waiting),
}

/// Frames made before there is a level to state.
pub(super) struct Waiting {
    /// Each with where it says the level, and whether it is independent.
    frames: Vec<(Vec<u8>, usize, bool)>,
    bytes: usize,
    /// From so many on the next frame waits for the level itself.
    most: usize,
}

impl Waiting {
    pub(super) fn up_to(most: usize) -> Self {
        Self {
            frames: Vec::new(),
            bytes: 0,
            most,
        }
    }
}

impl Stated {
    pub(super) fn measured(level: Level, out: &Path) -> Result<Self> {
        let dialnorm = Dialnorm::from_dbfs(level.stated());
        let dialnorm = dialnorm.map_err(|refused| Error::unsupported(out, refused.0))?;
        Ok(Self::As(dialnorm, Some(level)))
    }

    /// How many of the frames to measure are done.
    pub(super) fn measured_of(&self, all: u64) -> u64 {
        match self {
            Self::As(..) => all,
            Self::Later(measuring, _) => measuring.frames(),
        }
    }

    /// Write a frame that says a level at `at`, or keep it until there is one.
    pub(super) fn frame(
        &mut self,
        raw: &mut [u8],
        at: usize,
        independent: bool,
        output: &mut Output,
    ) -> Result<()> {
        if let Self::Later(measuring, waiting) = self {
            let level = match waiting.bytes < waiting.most {
                true => measuring.ready(),
                false => Some(measuring.wait()),
            };
            match level {
                Some(level) => self.settle(level?, output)?,
                None => {
                    waiting.bytes += raw.len();
                    waiting.frames.push((raw.to_vec(), at, independent));
                }
            }
        }
        if let Self::As(dialnorm, _) = self {
            encoder::restate(raw, at, *dialnorm);
            output.frame(raw, independent)?;
        }
        Ok(())
    }

    /// Write the frames that waited for the level.
    fn settle(&mut self, level: Level, output: &mut Output) -> Result<()> {
        let stated = Self::measured(level, &output.path)?;
        if let (Self::Later(_, waiting), Self::As(dialnorm, _)) = (&mut *self, &stated) {
            for (raw, at, independent) in &mut waiting.frames {
                encoder::restate(raw, *at, *dialnorm);
                output.frame(raw, *independent)?;
            }
        }
        *self = stated;
        Ok(())
    }

    /// The level that all frames say by now.
    pub(super) fn finish(mut self, output: &mut Output) -> Result<(Dialnorm, Option<Level>)> {
        if let Self::Later(measuring, _) = &mut self {
            let level = measuring.wait()?;
            self.settle(level, output)?;
        }
        match self {
            Self::As(dialnorm, level) => Ok((dialnorm, level)),
            Self::Later(..) => unreachable!("a level was waited for"),
        }
    }
}

/// What the frames go into.
#[derive(Clone, Copy)]
pub(super) enum Container {
    Mp4,
    SyncFrames,
}

impl Container {
    pub(super) fn of(out: &Path) -> Result<Self> {
        match out.extension().and_then(|e| e.to_str()) {
            Some(e) if e.eq_ignore_ascii_case("mp4") => Ok(Self::Mp4),
            Some(e) if e.eq_ignore_ascii_case("ac4") => Ok(Self::SyncFrames),
            _ => Err(Error::unsupported(
                out,
                "an AC-4 stream is written as `.mp4` or `.ac4`",
            )),
        }
    }
}

/// The file being written, which is where it was asked for once it is whole: a
/// fold can fail at any frame, where more classes of objects sound than it has
/// elements.
pub(super) struct Output {
    /// Closed before the place is given up.
    stream: Stream,
    place: Staged,
    path: PathBuf,
}

enum Stream {
    Mp4(hz_mp4::Writer<BufWriter<File>>),
    SyncFrames(BufWriter<File>, Vec<u8>),
}

impl Output {
    /// For a stream of this table of contents, of so many samples of a master.
    pub(super) fn create(
        container: Container,
        path: &Path,
        toc: &Toc,
        samples: u64,
    ) -> Result<Self> {
        // Before it is opened, which waits for who reads it.
        #[cfg(unix)]
        if let (Container::Mp4, Ok(there)) = (container, std::fs::metadata(path)) {
            use std::os::unix::fs::FileTypeExt;
            if there.file_type().is_fifo() {
                let why =
                    "is a FIFO, and its start is what an MP4 has written last; name an `.ac4`";
                return Err(Error::refused(path, why));
            }
        }
        let (file, place) = Staged::create(path)?;
        let stream = Stream::new(container, file, toc, samples).map_err(|e| Error::io(path, e))?;
        Ok(Self {
            stream,
            place,
            path: path.to_path_buf(),
        })
    }

    pub(super) fn frame(&mut self, raw: &[u8], independent: bool) -> Result<()> {
        let written = self.stream.frame(raw, independent);
        written.map_err(|e| Error::io(&self.path, e))
    }

    pub(super) fn finish(self) -> Result<()> {
        self.stream.finish().map_err(|e| Error::io(&self.path, e))?;
        self.place.keep()
    }
}

impl Stream {
    fn new(container: Container, file: File, toc: &Toc, samples: u64) -> std::io::Result<Self> {
        let file = BufWriter::new(file);
        Ok(match container {
            Container::SyncFrames => Self::SyncFrames(file, Vec::new()),
            Container::Mp4 => Self::Mp4(hz_mp4::Writer::new(
                file,
                hz_mp4::Track {
                    entry: dsi::SAMPLE_ENTRY,
                    setup: (
                        dsi::SPECIFIC_BOX,
                        dsi::write(toc).map_err(std::io::Error::other)?,
                    ),
                    channels: 2,
                    sample_rate: SAMPLE_RATE,
                    frame_length: FRAME_LENGTH,
                    // Without which a player is a tenth of a second behind a picture.
                    programme: Some(hz_mp4::Programme {
                        late: OUTPUT_DELAY as u32,
                        samples,
                    }),
                },
            )?),
        })
    }

    fn frame(&mut self, raw: &[u8], independent: bool) -> std::io::Result<()> {
        match self {
            Self::Mp4(writer) => writer.frame(raw, independent),
            Self::SyncFrames(file, room) => {
                room.clear();
                frame::sync_frame(raw, room).map_err(std::io::Error::other)?;
                file.write_all(room)
            }
        }
    }

    fn finish(self) -> std::io::Result<()> {
        match self {
            Self::Mp4(writer) => writer.finish().map(drop),
            Self::SyncFrames(mut file, _) => file.flush(),
        }
    }
}
