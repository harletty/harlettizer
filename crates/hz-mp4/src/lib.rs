//! The least of the ISO base media file format (ISO/IEC 14496-12) that carries
//! one audio track: every frame the same length, media data first, the index
//! after it.
//!
//! The codec gives the name of its sample entry and the one box that goes in
//! it. Nothing here knows what they mean.
//!
//! No date is written, so that the same frames make the same file.

#![forbid(unsafe_code)]

use std::io::{self, Seek, SeekFrom, Write};

/// What a track is, before its first frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Track {
    /// The four characters of the sample entry: `ac-4`.
    pub entry: [u8; 4],
    /// The box in the sample entry that sets the decoder up: its name, `dac4`,
    /// and its content.
    pub setup: ([u8; 4], Vec<u8>),
    /// `channelcount`. A codec that states its own layout has readers ignore
    /// it, and 2 is what the format's template has.
    pub channels: u16,
    /// Samples a second, which is also the timescale. Below 65536.
    pub sample_rate: u32,
    /// Samples a frame lasts.
    pub frame_length: u32,
    /// Which of the samples that a decoder puts out are the programme; None for all.
    pub programme: Option<Programme>,
}

/// The samples of a programme among those of the frames that carry it: a decoder's
/// come late, and the last frame is filled up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Programme {
    /// How many come before its first.
    pub late: u32,
    pub samples: u64,
}

/// Writes a file as its frames come. It is not one until [`Writer::finish`].
///
/// After an error nothing more can be written: every call that follows fails,
/// [`Writer::finish`] too. A write that fails may have left part of a frame,
/// which no index accounts for.
pub struct Writer<W> {
    out: W,
    track: Track,
    /// Where the media data box starts in `out`.
    start: u64,
    /// Where the next frame goes.
    end: u64,
    sizes: Vec<u32>,
    /// Counted from 1, as the box does.
    sync: Vec<u32>,
    chunks: Vec<u64>,
    /// Whether a frame was not taken, or only in part.
    failed: bool,
}

/// A box of this name, its content by `fill`.
fn boxed(out: &mut Vec<u8>, name: &[u8; 4], fill: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend([0; 4]);
    out.extend(name);
    fill(out);
    // The largest holds at most 16 bytes a frame, for `MOST_FRAMES` of them.
    let size = (out.len() - start) as u32;
    out[start..start + 4].copy_from_slice(&size.to_be_bytes());
}

/// A box that starts with a version and flags.
fn full(
    out: &mut Vec<u8>,
    name: &[u8; 4],
    version: u8,
    flags: u32,
    fill: impl FnOnce(&mut Vec<u8>),
) {
    boxed(out, name, |out| {
        words(out, &[u32::from(version) << 24 | flags]);
        fill(out);
    });
}

fn words(out: &mut Vec<u8>, words: &[u32]) {
    words.iter().for_each(|w| out.extend(w.to_be_bytes()));
}

fn halves(out: &mut Vec<u8>, halves: &[u16]) {
    halves.iter().for_each(|h| out.extend(h.to_be_bytes()));
}

/// A count of entries, then each.
fn list(out: &mut Vec<u8>, entries: &[u32]) {
    words(out, &[entries.len() as u32]);
    words(out, entries);
}

/// The identity of `matrix`, in `tkhd` and `mvhd`.
const MATRIX: [u32; 9] = [0x1_0000, 0, 0, 0, 0x1_0000, 0, 0, 0, 0x4000_0000];

/// `und`: no language is stated, §8.4.2.
const UNDETERMINED: u16 = 0x55C4;

/// Frames past which a box might not say its own size.
const MOST_FRAMES: usize = 1 << 27;

impl<W: Write + Seek> Writer<W> {
    /// Start a file where `out` stands.
    ///
    /// A write has to go where the last seek went, as the size of the media data is
    /// only known at the end. An output that puts every write at its end, such as a
    /// file opened to append, is refused here.
    pub fn new(mut out: W, track: Track) -> io::Result<Self> {
        if !(1..1 << 16).contains(&track.sample_rate) || track.frame_length == 0 {
            return Err(refused("a sampling rate or frame length it cannot say"));
        }
        let mut head = Vec::new();
        boxed(&mut head, b"ftyp", |out| {
            out.extend(b"mp42\0\0\0\0mp42isom");
        });
        let start = out.stream_position()? + head.len() as u64;
        // `mdat` with a 64-bit size, which is known at the end.
        words(&mut head, &[1]);
        head.extend(b"mdat");
        head.extend([0; 8]);
        out.write_all(&head)?;
        // The size once more, where it will have to go: what only appends has it
        // at its end instead, and would say so after the last frame.
        out.seek(SeekFrom::Start(start + 8))?;
        out.write_all(&[0; 8])?;
        out.flush()?;
        if out.stream_position()? != start + 16 {
            return Err(refused(
                "an output that cannot be written to but at its end",
            ));
        }
        Ok(Self {
            out,
            track,
            start,
            end: start + 16,
            sizes: Vec::new(),
            sync: Vec::new(),
            chunks: Vec::new(),
            failed: false,
        })
    }

    /// Frames kept together: a second's worth.
    fn chunk_length(&self) -> usize {
        self.track.sample_rate.div_ceil(self.track.frame_length) as usize
    }

    /// Add a frame, and say whether decoding can start at it.
    pub fn frame(&mut self, frame: &[u8], sync: bool) -> io::Result<()> {
        self.usable()?;
        // Until all of it is taken.
        self.failed = true;
        let size = u32::try_from(frame.len()).map_err(|_| refused("a frame of 4 GiB"))?;
        if self.sizes.len() == MOST_FRAMES {
            return Err(refused("too many frames"));
        }
        self.out.write_all(frame)?;
        if self.sizes.len().is_multiple_of(self.chunk_length()) {
            self.chunks.push(self.end);
        }
        self.end += u64::from(size);
        self.sizes.push(size);
        if sync {
            self.sync.push(self.sizes.len() as u32);
        }
        self.failed = false;
        Ok(())
    }

    fn usable(&self) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("a file that a frame failed to go into"));
        }
        Ok(())
    }

    /// Write the index, and give the output back, standing where the file ends.
    ///
    /// Nothing after that is touched: an output that was longer still has the rest
    /// of what was in it, which is not of this file and is the caller's to cut off.
    pub fn finish(mut self) -> io::Result<W> {
        self.usable()?;
        if self.sync.first() != Some(&1) {
            return Err(refused("a track that cannot be decoded from its start"));
        }
        if let Some(Programme { late, samples }) = self.track.programme {
            let end = samples.checked_add(late.into());
            if samples == 0 || end.is_none_or(|end| end > self.media()) {
                return Err(refused("a programme that is not in its frames"));
            }
        }
        let index = self.index();
        self.out.write_all(&index)?;
        self.out.seek(SeekFrom::Start(self.start + 8))?;
        self.out.write_all(&(self.end - self.start).to_be_bytes())?;
        let end = self.end + index.len() as u64;
        self.out.seek(SeekFrom::Start(end))?;
        self.out.flush()?;
        Ok(self.out)
    }

    /// The samples of all frames.
    fn media(&self) -> u64 {
        self.sizes.len() as u64 * u64::from(self.track.frame_length)
    }

    fn index(&self) -> Vec<u8> {
        let rate = self.track.sample_rate;
        let duration = self.media();
        // What is played of it.
        let programme = self.track.programme;
        let played = programme.map_or(duration, |programme| programme.samples);
        // Version 1 of these boxes has 64-bit times. That of an edit has a sign.
        let late = programme.map_or(0, |programme| programme.late);
        // All ones in 32 bits is a time that is not known.
        let narrow = duration < u64::from(u32::MAX) && i32::try_from(late).is_ok();
        let version = u8::from(!narrow);
        let time = |out: &mut Vec<u8>, value: u64| match version {
            0 => words(out, &[value as u32]),
            _ => out.extend(value.to_be_bytes()),
        };
        let dates = |out: &mut Vec<u8>| {
            time(out, 0);
            time(out, 0);
        };
        let mut out = Vec::new();
        boxed(&mut out, b"moov", |out| {
            full(out, b"mvhd", version, 0, |out| {
                dates(out);
                words(out, &[rate]);
                time(out, played);
                words(out, &[0x1_0000, 0x0100_0000, 0, 0]); // rate, volume
                words(out, &MATRIX);
                words(out, &[0; 6]);
                words(out, &[2]); // next_track_ID
            });
            boxed(out, b"trak", |out| {
                // Enabled, in the movie, in the preview.
                full(out, b"tkhd", version, 7, |out| {
                    dates(out);
                    words(out, &[1, 0]); // track_ID
                    time(out, played);
                    words(out, &[0, 0, 0, 0x0100_0000]); // volume
                    words(out, &MATRIX);
                    words(out, &[0, 0]);
                });
                if let Some(Programme { late, samples }) = programme {
                    boxed(out, b"edts", |out| {
                        full(out, b"elst", version, 0, |out| {
                            words(out, &[1]);
                            time(out, samples);
                            time(out, late.into()); // media_time
                            words(out, &[0x1_0000]); // media_rate
                        });
                    });
                }
                boxed(out, b"mdia", |out| {
                    full(out, b"mdhd", version, 0, |out| {
                        dates(out);
                        words(out, &[rate]);
                        time(out, duration);
                        halves(out, &[UNDETERMINED, 0]);
                    });
                    full(out, b"hdlr", 0, 0, |out| {
                        out.extend(b"\0\0\0\0soun\0\0\0\0\0\0\0\0\0\0\0\0\0");
                    });
                    boxed(out, b"minf", |out| {
                        full(out, b"smhd", 0, 0, |out| words(out, &[0]));
                        boxed(out, b"dinf", |out| {
                            full(out, b"dref", 0, 0, |out| {
                                words(out, &[1]);
                                full(out, b"url ", 0, 1, |_| {}); // this file
                            });
                        });
                        boxed(out, b"stbl", |out| self.tables(out));
                    });
                });
            });
        });
        out
    }

    fn tables(&self, out: &mut Vec<u8>) {
        let frames = self.sizes.len() as u32;
        let track = &self.track;
        full(out, b"stsd", 0, 0, |out| {
            words(out, &[1]);
            boxed(out, &track.entry, |out| {
                halves(out, &[0, 0, 0, 1]); // data_reference_index
                words(out, &[0, 0]);
                halves(out, &[track.channels, 16, 0, 0]);
                words(out, &[track.sample_rate << 16]);
                boxed(out, &track.setup.0, |out| out.extend(&track.setup.1));
            });
        });
        full(out, b"stts", 0, 0, |out| {
            words(out, &[1, frames, track.frame_length]);
        });
        if self.sync.len() < self.sizes.len() {
            full(out, b"stss", 0, 0, |out| list(out, &self.sync));
        }
        full(out, b"stsc", 0, 0, |out| {
            let chunk = self.chunk_length() as u32;
            let (whole, rest) = (frames / chunk, frames % chunk);
            let mut runs = Vec::new();
            if whole > 0 {
                runs.push([1, chunk, 1]);
            }
            if rest > 0 {
                runs.push([whole + 1, rest, 1]);
            }
            words(out, &[runs.len() as u32]);
            words(out, runs.as_flattened());
        });
        full(out, b"stsz", 0, 0, |out| {
            words(out, &[0]); // no size in common
            list(out, &self.sizes);
        });
        full(out, b"co64", 0, 0, |out| {
            words(out, &[self.chunks.len() as u32]);
            self.chunks.iter().for_each(|c| out.extend(c.to_be_bytes()));
        });
    }
}

fn refused(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn track() -> Track {
        Track {
            entry: *b"ac-4",
            setup: (*b"dac4", vec![1, 2, 3]),
            channels: 2,
            sample_rate: 48_000,
            frame_length: 16_000,
            programme: None,
        }
    }

    /// The content of the box at this path, in what is a list of boxes.
    fn find<'a>(mut content: &'a [u8], path: &[&[u8; 4]]) -> Option<&'a [u8]> {
        let (name, rest) = path.split_first()?;
        while !content.is_empty() {
            let mut size = u32::from_be_bytes(content[..4].try_into().unwrap()) as usize;
            let mut header = 8;
            if size == 1 {
                size = u64::from_be_bytes(content[8..16].try_into().unwrap()) as usize;
                header = 16;
            }
            let (this, others) = content.split_at(size);
            if this[4..8] == **name {
                return match rest {
                    [] => Some(&this[header..]),
                    _ => find(&this[header..], rest),
                };
            }
            content = others;
        }
        None
    }

    fn table(file: &[u8], name: &[u8; 4]) -> Option<Vec<u32>> {
        let path: [&[u8; 4]; 6] = [b"moov", b"trak", b"mdia", b"minf", b"stbl", name];
        let content = find(file, &path)?;
        let (words, []) = content.as_chunks() else {
            panic!("not whole words");
        };
        Some(words.iter().map(|&w| u32::from_be_bytes(w)).collect())
    }

    fn file(frames: &[(&[u8], bool)]) -> Vec<u8> {
        // Something before it, which offsets have to count.
        let mut out = Cursor::new(vec![0, 0, 0, 8, b'f', b'r', b'e', b'e']);
        out.set_position(8);
        let mut writer = Writer::new(out, track()).unwrap();
        for (frame, sync) in frames {
            writer.frame(frame, *sync).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    #[test]
    fn every_frame_is_where_the_index_says() {
        let frames: [&[u8]; 7] = [b"a", b"bb", b"ccc", b"dddd", b"", b"e", b"ff"];
        let written: Vec<_> = (0..7).map(|i| (frames[i], i % 4 == 0)).collect();
        let file = file(&written);
        assert_eq!(find(&file, &[b"mdat"]).unwrap(), frames.concat());
        assert_eq!(table(&file, b"stts").unwrap(), [0, 1, 7, 16_000]);
        assert_eq!(table(&file, b"stss").unwrap(), [0, 2, 1, 5]);
        assert_eq!(
            table(&file, b"stsz").unwrap(),
            [0, 0, 7, 1, 2, 3, 4, 0, 1, 2]
        );
        // Three frames a second: two whole chunks and one of a frame.
        assert_eq!(table(&file, b"stsc").unwrap(), [0, 2, 1, 3, 1, 3, 1, 1]);
        let chunks = table(&file, b"co64").unwrap();
        assert_eq!(chunks[..2], [0, 3]);
        for (&[high, low], start) in chunks[2..].as_chunks().0.iter().zip([0, 3, 6]) {
            assert_eq!(high, 0);
            let content = frames[start..(start + 3).min(7)].concat();
            assert_eq!(file[low as usize..][..content.len()], content);
        }
    }

    #[test]
    fn the_sample_entry_is_an_audio_one_with_the_codecs_box_in_it() {
        let file = file(&[(b"a", true)]);
        let path: [&[u8; 4]; 6] = [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"];
        let entries = find(&file, &path).unwrap();
        let entry = find(&entries[8..], &[b"ac-4"]).unwrap();
        // ISO/IEC 14496-12 §12.2.3.
        let expected = [
            &[0, 0, 0, 0, 0, 0, 0, 1][..],
            &[0, 0, 0, 0, 0, 0, 0, 0],
            &[0, 2, 0, 16, 0, 0, 0, 0],
            &[0xBB, 0x80, 0, 0],
            b"\0\0\0\x0Bdac4\x01\x02\x03",
        ];
        assert_eq!(entry, expected.concat());
    }

    #[test]
    fn a_track_of_only_sync_frames_does_not_list_them() {
        assert_eq!(table(&file(&[(b"a", true), (b"b", true)]), b"stss"), None);
    }

    fn of_programme(late: u32, samples: u64) -> io::Result<Vec<u8>> {
        let track = Track {
            programme: Some(Programme { late, samples }),
            ..track()
        };
        let mut writer = Writer::new(Cursor::new(Vec::new()), track).unwrap();
        for _ in 0..3 {
            writer.frame(b"a", true).unwrap();
        }
        Ok(writer.finish()?.into_inner())
    }

    /// The media is as long as its frames, and the track and the movie as what is
    /// played of it.
    #[test]
    fn a_programme_is_cut_out_of_its_frames() {
        let file = of_programme(5409, 40_000).unwrap();
        let trak: [&[u8; 4]; 2] = [b"moov", b"trak"];
        let edits = find(&file, &[trak[0], trak[1], b"edts", b"elst"]).unwrap();
        let expected = [0, 1, 40_000, 5409, 0x1_0000].map(u32::to_be_bytes);
        assert_eq!(edits, expected.concat());
        let word = |path: &[&[u8; 4]], at: usize| find(&file, path).unwrap()[at..][..4].to_vec();
        assert_eq!(word(&[b"moov", b"mvhd"], 16), 40_000u32.to_be_bytes());
        assert_eq!(
            word(&[b"moov", b"trak", b"tkhd"], 20),
            40_000u32.to_be_bytes()
        );
        let media = word(&[b"moov", b"trak", b"mdia", b"mdhd"], 16);
        assert_eq!(media, 48_000u32.to_be_bytes());
        // All of it at the most, and something.
        assert!(of_programme(5409, 48_000 - 5409).is_ok());
        for (late, samples) in [(5409, 48_000 - 5408), (0, 0), (1, u64::MAX)] {
            assert!(of_programme(late, samples).is_err(), "{late}, {samples}");
        }
    }

    #[test]
    fn a_long_track_has_64_bit_times() {
        let mut writer = Writer::new(Cursor::new(Vec::new()), track()).unwrap();
        writer.track.frame_length = 1 << 31;
        writer.track.programme = Some(Programme {
            late: 5,
            samples: (3 << 31) - 6,
        });
        for _ in 0..3 {
            writer.frame(b"a", true).unwrap();
        }
        let file = writer.finish().unwrap().into_inner();
        let duration = (3u64 << 31).to_be_bytes();
        let media = find(&file, &[b"moov", b"trak", b"mdia", b"mdhd"]).unwrap();
        assert_eq!(
            (media.len(), media[0], &media[24..32]),
            (36, 1, &duration[..])
        );
        let played = ((3u64 << 31) - 6).to_be_bytes();
        let movie = find(&file, &[b"moov", b"mvhd"]).unwrap();
        assert_eq!((movie.len(), &movie[24..32]), (112, &played[..]));
        let track = find(&file, &[b"moov", b"trak", b"tkhd"]).unwrap();
        assert_eq!((track.len(), &track[28..36]), (96, &played[..]));
        let edits = find(&file, &[b"moov", b"trak", b"edts", b"elst"]).unwrap();
        let ones = [1u32, 0x1_0000].map(u32::to_be_bytes);
        let expected = [
            &[1, 0, 0, 0],
            &ones[0],
            &played[..],
            &5u64.to_be_bytes(),
            &ones[1],
        ];
        assert_eq!(edits, expected.concat());
    }

    /// All ones in 32 bits says that a duration is not known, §8.4.2.
    #[test]
    fn the_duration_that_would_read_as_unknown_is_wide() {
        const UNKNOWN: u64 = u32::MAX as u64;
        for (frame_length, frames, version) in [
            (u32::MAX - 1, 1, 0),
            (u32::MAX, 1, 1),
            (65_535, 65_537, 1),
            (1 << 31, 2, 1),
        ] {
            let mut writer = Writer::new(Cursor::new(Vec::new()), track()).unwrap();
            writer.track.frame_length = frame_length;
            for _ in 0..frames {
                writer.frame(b"", true).unwrap();
            }
            let duration = u64::from(frame_length) * frames;
            assert_eq!(duration >= UNKNOWN, version == 1);
            let file = writer.finish().unwrap().into_inner();
            let of = |path: &[&[u8; 4]], narrow: usize, wide: usize| {
                let content = find(&file, path).unwrap();
                let said = match content[0] {
                    0 => u32::from_be_bytes(content[narrow..][..4].try_into().unwrap()).into(),
                    _ => u64::from_be_bytes(content[wide..][..8].try_into().unwrap()),
                };
                assert_eq!((content[0], said), (version, duration));
            };
            of(&[b"moov", b"mvhd"], 16, 24);
            of(&[b"moov", b"trak", b"tkhd"], 20, 28);
            of(&[b"moov", b"trak", b"mdia", b"mdhd"], 16, 24);
        }
    }

    #[test]
    fn a_time_that_a_sign_would_make_negative_is_wide() {
        let mut writer = Writer::new(Cursor::new(Vec::new()), track()).unwrap();
        writer.track.frame_length = 1 << 30;
        let late = 1 << 31;
        writer.track.programme = Some(Programme { late, samples: 9 });
        for _ in 0..3 {
            writer.frame(b"a", true).unwrap();
        }
        let file = writer.finish().unwrap().into_inner();
        let edits = find(&file, &[b"moov", b"trak", b"edts", b"elst"]).unwrap();
        assert_eq!(
            (edits[0], &edits[16..24]),
            (1, &u64::from(late).to_be_bytes()[..])
        );
    }

    /// Past 4 GiB, where the size of the media and the places of what is late in it
    /// take more than 32 bits.
    #[test]
    fn a_large_file_is_indexed_to_its_end() {
        /// Keeps what is written after the media data, and none of that.
        struct Large {
            at: u64,
            end: u64,
            size: [u8; 8],
            index: Vec<u8>,
        }
        impl Write for Large {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                match bytes.len() {
                    8 => self.size.copy_from_slice(bytes),
                    _ if bytes[4..8] == *b"moov" => self.index = bytes.to_vec(),
                    _ => {}
                }
                self.at += bytes.len() as u64;
                self.end = self.end.max(self.at);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        impl Seek for Large {
            fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
                self.at = match to {
                    SeekFrom::Start(at) => at,
                    SeekFrom::Current(0) => self.at,
                    _ => unreachable!(),
                };
                Ok(self.at)
            }
        }
        let out = Large {
            at: 0,
            end: 0,
            size: [0; 8],
            index: Vec::new(),
        };
        let mut writer = Writer::new(out, track()).unwrap();
        let frame = vec![0; 1 << 24];
        let frames = 300u64;
        for _ in 0..frames {
            writer.frame(&frame, true).unwrap();
        }
        let out = writer.finish().unwrap();
        let bytes = frames << 24;
        assert!(bytes > 1 << 32);
        assert_eq!(u64::from_be_bytes(out.size), 16 + bytes);
        let path: [&[u8; 4]; 6] = [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"co64"];
        let chunks = find(&out.index, &path).unwrap();
        // Three frames in each, after `ftyp` and the head of `mdat`.
        let last = u64::from_be_bytes(chunks[chunks.len() - 8..].try_into().unwrap());
        assert_eq!(last, 24 + 16 + bytes - (3 << 24));
        assert_eq!(out.end, 24 + 16 + bytes + out.index.len() as u64);
    }

    /// Takes `room` bytes, fails once, and then takes everything.
    struct Faulty {
        out: Cursor<Vec<u8>>,
        room: Option<usize>,
    }

    impl Write for Faulty {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let Some(room) = &mut self.room else {
                return self.out.write(bytes);
            };
            if *room == 0 {
                self.room = None;
                return Err(io::Error::other("full"));
            }
            let taken = bytes.len().min(*room);
            *room -= taken;
            self.out.write(&bytes[..taken])
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Seek for Faulty {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            self.out.seek(to)
        }
    }

    #[test]
    fn nothing_follows_a_frame_that_failed() {
        // Nothing of the second frame gets in, or a part of it.
        for part in [0, 1] {
            let failed = || {
                let out = Faulty {
                    out: Cursor::new(Vec::new()),
                    room: None,
                };
                let mut writer = Writer::new(out, track()).unwrap();
                writer.frame(b"aa", true).unwrap();
                writer.out.room = Some(part);
                assert!(writer.frame(b"bb", true).is_err());
                writer
            };
            assert!(failed().finish().is_err());
            // The output works again, and it is still too late.
            let mut writer = failed();
            assert!(writer.frame(b"cc", true).is_err());
            assert!(writer.frame(b"cc", true).is_err());
            assert!(writer.finish().is_err());
        }
    }

    /// Not where the output does, which may have been longer.
    #[test]
    fn what_is_given_back_stands_where_the_file_ends() {
        fn write<W: Write + Seek>(mut out: W, start: u64) -> W {
            out.seek(SeekFrom::Start(start)).unwrap();
            let mut writer = Writer::new(out, track()).unwrap();
            writer.frame(b"abc", true).unwrap();
            writer.finish().unwrap()
        }
        let alone = write(Cursor::new(Vec::new()), 0);
        let length = alone.position();
        let alone = alone.into_inner();
        assert_eq!(length, alone.len() as u64);

        // A buffer of one size.
        let mut buffer = [0xAA; 8192];
        for start in [0, 100] {
            let end = write(Cursor::new(&mut buffer[..]), start).position();
            assert_eq!(end, start + length);
            let (written, rest) = buffer[start as usize..].split_at(length as usize);
            assert!(rest.iter().all(|&byte| byte == 0xAA));
            assert_eq!(find(written, &[b"mdat"]), Some(&b"abc"[..]));
            // The places the index gives count what is before the file.
            assert_eq!(start == 0, written == alone);
            buffer.fill(0xAA);
        }

        // A longer file, written over, and cut where this one ends.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-fixtures/hz-mp4");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("longer.mp4");
        std::fs::write(&path, [0xAA; 8192]).unwrap();
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        let mut file = write(io::BufWriter::new(file), 0).into_inner().unwrap();
        assert_eq!(file.stream_position().unwrap(), length);
        assert_eq!(file.metadata().unwrap().len(), 8192);
        file.set_len(length).unwrap();
        drop(file);
        assert_eq!(std::fs::read(&path).unwrap(), alone);
    }

    /// Puts every write at its end, as a file opened to append does.
    struct Appends(Cursor<Vec<u8>>);

    impl Write for Appends {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.seek(SeekFrom::End(0))?;
            self.0.write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Seek for Appends {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            self.0.seek(to)
        }
    }

    #[test]
    fn an_output_that_only_appends_is_refused_at_the_start() {
        let out = Appends(Cursor::new(Vec::new()));
        let error = Writer::new(out, track()).map(|_| ()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn a_track_no_one_could_start_is_refused() {
        let start = || Writer::new(Cursor::new(Vec::new()), track()).unwrap();
        assert!(start().finish().is_err());
        let mut writer = start();
        writer.frame(b"a", false).unwrap();
        writer.frame(b"b", true).unwrap();
        assert!(writer.finish().is_err());
        for (sample_rate, frame_length) in [(96_000, 1), (0, 1), (48_000, 0)] {
            let bad = Track {
                sample_rate,
                frame_length,
                ..track()
            };
            assert!(Writer::new(Cursor::new(Vec::new()), bad).is_err());
        }
    }
}
