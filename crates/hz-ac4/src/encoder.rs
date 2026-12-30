//! Frames of a whole stream: what one has to know of those before it.
//!
//! The metadata and the matrices are written first, and the downmix is coded to
//! fit what they leave. At a constant rate every frame has the size the caller
//! asked for, and zeros fill the rest: `fill_bits` inside `audio_size` (TS 103
//! 190-2 §6.2.2.2). With a reserve that size is the most of their mean
//! ([`Settings::reserve_frames`]), and only what there is no room to save is filled.

use crate::ajoc::{self, Matrices};
use crate::aspx::{Groups, Interval};
use crate::downmix::{Budget, Downmix, Place, Signals};
use crate::extension::{Above, Extension};
use crate::frame::raw_frame_into;
use crate::oamd::{self, MAX_UPDATES, Track, Update};
use crate::presentation::{self, Dialnorm, Profile};
pub use crate::reserve::MOST_RESERVE;
use crate::reserve::Reserve;
use crate::scratch::Scratch;
use crate::toc::{MAX_SEQUENCE, Toc, Wait};
use crate::{FRAME_LENGTH, Refused, SAMPLE_RATE, Shape};
use hz_core::bits::BitWriter;

/// What holds for a stream from its first frame to its last.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    pub shape: Shape,
    pub dialnorm: Dialnorm,
    /// The curves for a decoder that controls the dynamic range; None says none.
    pub profile: Option<Profile>,
    /// Frames from one that can be decoded on its own to the next.
    pub independent_every: u32,
    /// For each object, the downmix signal that carries it.
    pub routing: Vec<usize>,
    /// The size of a frame, without [`crate::frame::sync_frame`]:
    /// [`frame_bytes`] for a bit rate, [`least_frame_bytes`] or more. More than
    /// some 32 kB, or 6 Mbit/s, is not written.
    pub frame_bytes: usize,
    /// How many times that the frames before can leave for one that needs more,
    /// to [`MOST_RESERVE`]; a decoder then waits for as many frames. With 0 every
    /// frame has the same size, and with more that is the most of their mean.
    pub reserve_frames: u8,
    /// The most updates either track of metadata has in a frame, 1 to 7. Their
    /// bits come before the audio's, so the smallest frame depends on them.
    pub most_updates: usize,
    /// Code the spectrum up to a crossover only, and extend it from there.
    pub extension: Option<Extension>,
}

/// The largest whole frame that keeps a stream within a bit rate, before
/// [`crate::frame::sync_frame`].
pub fn frame_bytes(bits_per_second: u32) -> usize {
    let bits = u64::from(bits_per_second) * u64::from(FRAME_LENGTH) / u64::from(SAMPLE_RATE);
    (bits / 8) as usize
}

/// The smallest frame that holds whatever metadata there may be with so many
/// updates of each track, and a silent downmix. Refuses a number of updates
/// that is not 1 to [`MAX_UPDATES`], as [`Encoder::new`] does. An `extension` and a
/// `profile` are those of [`Settings`].
pub fn least_frame_bytes(
    shape: Shape,
    most_updates: usize,
    extension: Option<Extension>,
    profile: Option<Profile>,
) -> Result<usize, Refused> {
    if !(1..=MAX_UPDATES).contains(&most_updates) {
        return Err(Refused(format!(
            "{most_updates} updates a frame; 1 to {MAX_UPDATES} can be written"
        )));
    }
    let bits = least_beside_matrices(shape, most_updates, extension) + routing_bits(shape);
    let content = bits.div_ceil(8) + Beside::new(Dialnorm::default(), profile).extra();
    // No frame of 2^16 bytes is written, whatever is in it.
    (content..1 << 16)
        .find(|&frame| {
            Sizes::of(shape, frame, WAITING).is_some_and(|sizes| sizes.content >= content)
        })
        .ok_or_else(|| Refused(format!("{content} bytes of metadata in a frame")))
}

/// The bits of `audio_data_ajoc()` without its `ajoc()`, for the most metadata
/// that so many updates make and a silent downmix.
fn least_beside_matrices(shape: Shape, most_updates: usize, extension: Option<Extension>) -> usize {
    FLAGS
        + Downmix::least_bits(shape, extension)
        + oamd::most_bits(shape.downmix(), shape.lfe(), most_updates)
        + oamd::most_bits(shape.objects(), shape.lfe(), most_updates)
}

/// The bits of the `ajoc()` of a routing, the same whichever it is.
fn routing_bits(shape: Shape) -> usize {
    let mut out = BitWriter::new();
    ajoc::write_routing(shape.downmix(), &vec![0; shape.objects()], &mut out);
    out.bit_position()
}

/// The flags of `audio_data_ajoc()` behind the downmix, between its other
/// parts, one bit each.
const FLAGS: usize = 5;

/// Any wait but that of a constant rate, which takes two bits less to say.
const WAITING: Wait = Wait {
    frames: 1,
    rate_code: 0,
};

/// How a frame of a size divides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sizes {
    /// `audio_size`: bytes of `audio_data_ajoc()` and of what fills up after it.
    content: usize,
    /// The whole audio substream.
    substream: usize,
}

impl Sizes {
    /// None if the frame is too small for an audio substream, or that is larger
    /// than the 15 bits of `audio_size_value` say. The field has an escape, for
    /// more than 6 Mbit/s, which is not written.
    fn of(shape: Shape, frame: usize, wait: Wait) -> Option<Self> {
        let beside = Beside::new(Dialnorm::default(), None);
        let sizes = beside.of(false).map(<[u8]>::len);
        let room = frame.checked_sub(sizes.iter().sum())?;
        // The table of contents says the size of the substream, and is a byte
        // longer from some sizes on. Where that leaves a byte over, the frame
        // ends in fill_area.
        let whole = |audio: usize| {
            let mut table = BitWriter::with_capacity(48);
            let [presentation, metadata] = sizes.map(|size| size as u32);
            table_of_contents(shape, 0, wait, true)
                .write([presentation, metadata, audio as u32], &mut table);
            table.byte_position() + audio
        };
        let substream = (0..=room.min(1 << 16))
            .rev()
            .find(|&audio| whole(audio) <= room)?;
        let content = substream.checked_sub(AUDIO_SIZE_BYTES + end_of_audio().len())?;
        (content <= MOST_CONTENT).then_some(Self { content, substream })
    }
}

const AUDIO_SIZE_BYTES: usize = 2;
/// What the 15 bits of `audio_size_value` hold.
const MOST_CONTENT: usize = (1 << 15) - 1;

/// The substreams beside the audio's, that say the same in every frame but for
/// what there is in independent ones alone.
#[derive(Clone, Debug)]
struct Beside {
    /// The presentation's: in a frame, and in an independent one, which is longer.
    presentation: [Vec<u8>; 2],
    /// What the objects have in common.
    metadata: Vec<u8>,
}

impl Beside {
    fn new(dialnorm: Dialnorm, profile: Option<Profile>) -> Self {
        let presentation = [false, true].map(|independent| {
            let mut out = BitWriter::with_capacity(8);
            presentation::write(dialnorm, profile, independent, &mut out);
            out.finish()
        });
        let mut metadata = BitWriter::with_capacity(4);
        oamd::write_common(&mut metadata);
        Self {
            presentation,
            metadata: metadata.finish(),
        }
    }

    fn of(&self, independent: bool) -> [&[u8]; 2] {
        [&self.presentation[usize::from(independent)], &self.metadata]
    }

    /// The bytes that an independent frame has more of, and less of audio.
    fn extra(&self) -> usize {
        self.presentation[1].len() - self.presentation[0].len()
    }
}

fn table_of_contents(shape: Shape, sequence_counter: u16, wait: Wait, independent: bool) -> Toc {
    Toc {
        shape,
        sequence_counter,
        wait: Some(wait),
        independent,
        payload_base: 0,
        presentation_id: Some(0),
        content: Some(0),
    }
}

/// Have a frame say another dialogue level than it was made with, `at` being what
/// [`Encoder::level_at`] said of it: it is then the frame of a stream with that level
/// in its [`Settings`], as nothing else depends on it.
///
/// # Panics
/// If `raw` ends before what is said there does. That it is a frame is not checked.
pub fn restate(raw: &mut [u8], at: usize, dialnorm: Dialnorm) {
    presentation::restate(dialnorm, &mut raw[at..]);
}

/// A frame as a container holds it, before [`crate::frame::sync_frame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub raw: Vec<u8>,
    /// Whether decoding can start here.
    pub independent: bool,
}

/// Writes the frames of one stream: a coded downmix, with a matrix that makes
/// each object one of its signals.
///
/// What is given with a frame is not of the same time for a decoder: it plays the
/// audio [`crate::OUTPUT_DELAY`] samples later, and has the metadata take hold of what
/// went in [`crate::METADATA_LEAD`] samples before.
#[derive(Clone, Debug)]
pub struct Encoder {
    settings: Settings,
    /// Bytes of the largest frame that are not its [`Sizes::content`]; others may
    /// have one or two fewer. An independent one has [`Beside::extra`] more of them
    /// and less of content.
    beside_content: usize,
    /// Of the largest frame.
    room: Sizes,
    reserve: Reserve,
    routing_bits: usize,
    most_reserve: usize,
    beside_audio: Beside,
    end_of_audio: Vec<u8>,
    sequence_counter: u16,
    /// Frames since the last independent one; none before the first.
    since_independent: Option<u32>,
    signals: Downmix,
    /// Whether the signals of the next frame are analysed: [`Encoder::look_ahead`].
    ahead: bool,
    downmix: Track,
    objects: Track,
    /// What a frame is put together in, kept for its room: the table of
    /// contents, and what comes between the downmix and the matrices in
    /// `audio_data_ajoc()`.
    table: Scratch,
    before: Scratch,
    /// Frames that were finished, for their room: with those begun and not yet
    /// finished, as many as ever were begun at a time.
    done: Vec<Begun>,
    waiting: usize,
    most_waiting: usize,
}

/// A frame with all but its matrices: [`Encoder::begin`].
#[derive(Clone, Debug)]
pub struct Begun {
    /// The audio substream as far as the matrices, and what comes after them,
    /// with its bits.
    audio: Scratch,
    after: Scratch,
    after_bits: usize,
    /// The bits left for the matrices.
    reserve: usize,
    /// What it was begun for: the stream's shape, its largest frame, and
    /// [`Settings::frame_bytes`] with [`Settings::reserve_frames`]. Streams of
    /// several rates can have the same largest. The level is stated beside the
    /// audio, by the encoder that finishes the frame.
    shape: Shape,
    room: Sizes,
    rate: (usize, u8),
    says: (Dialnorm, Option<Profile>),
    /// [`Sizes::content`] of this frame, the bytes of all of it, and what it says
    /// of the reserve after it. All are settled before the matrices are known.
    content: usize,
    bytes: usize,
    wait: Wait,
    sequence_counter: u16,
    independent: bool,
}

impl Begun {
    fn new(settings: &Settings, room: Sizes) -> Self {
        Self {
            shape: settings.shape,
            room,
            rate: (settings.frame_bytes, settings.reserve_frames),
            says: (settings.dialnorm, settings.profile),
            content: 0,
            bytes: 0,
            wait: Wait::CONSTANT_RATE,
            audio: Scratch::new(room.substream),
            after: Scratch::new(room.content),
            after_bits: 0,
            reserve: 0,
            sequence_counter: 0,
            independent: false,
        }
    }

    fn matrices(&mut self, write: impl FnOnce(&mut BitWriter)) {
        let start = self.audio.bit_position();
        write(&mut self.audio);
        let (taken, reserve) = (self.audio.bit_position() - start, self.reserve);
        assert!(taken <= reserve, "{taken} bits of matrices, not {reserve}");
    }

    /// Whether decoding can start at the frame: its matrices then refer to no
    /// other's.
    pub fn independent(&self) -> bool {
        self.independent
    }

    /// The bits there are for its matrices.
    pub fn reserve(&self) -> usize {
        self.reserve
    }
}

/// Room for any table of contents.
const TABLE_ROOM: usize = 64;

impl Encoder {
    pub fn new(settings: Settings) -> Result<Self, Refused> {
        let Settings {
            shape,
            ref routing,
            most_updates,
            frame_bytes,
            extension,
            profile,
            ..
        } = settings;
        if settings.independent_every == 0 {
            return Err(Refused("no frame that decoding can start at".into()));
        }
        if routing.len() != shape.objects() || routing.iter().any(|&s| s >= shape.downmix()) {
            return Err(Refused(format!(
                "a routing {routing:?} of {} objects from {} signals",
                shape.objects(),
                shape.downmix()
            )));
        }
        if settings.reserve_frames > MOST_RESERVE {
            return Err(Refused(format!(
                "a reserve of {} frames; a decoder has room for {MOST_RESERVE}",
                settings.reserve_frames
            )));
        }
        let reserve = Reserve::new(frame_bytes, settings.reserve_frames);
        let least = least_frame_bytes(shape, most_updates, extension, profile)?;
        let beside_audio = Beside::new(settings.dialnorm, profile);
        let extra = beside_audio.extra();
        if frame_bytes < least {
            return Err(Refused(format!(
                "frames of {frame_bytes} bytes: this downmix and its metadata need {least}, \
                 which is {} kbit/s",
                (least * 3).div_ceil(16)
            )));
        }
        let Some(share) = Sizes::of(shape, frame_bytes, reserve.wait()) else {
            return Err(Refused(format!(
                "frames of {frame_bytes} bytes: more than is written"
            )));
        };
        let least_content = (least_beside_matrices(shape, most_updates, extension)
            + routing_bits(shape))
        .div_ceil(8)
            + extra;
        // The largest frame there can be, as far as the field of its size goes, and
        // where that field takes no more than the smallest frames can spare.
        let largest = frame_bytes * (1 + usize::from(settings.reserve_frames));
        let (largest, room) = match reserve.constant() {
            true => (frame_bytes, share),
            false => (frame_bytes..=largest.min(MOST_CONTENT + TABLE_ROOM))
                .rev()
                .filter_map(|frame| Some((frame, Sizes::of(shape, frame, WAITING)?)))
                .find(|(frame, sizes)| frame - sizes.content + least_content <= frame_bytes)
                .unwrap_or((frame_bytes, share)),
        };
        let beside_content = largest - room.content;
        let begun = Begun::new(&settings, room);
        let signals = Downmix::new(shape, extension);
        Ok(Self {
            beside_content,
            room,
            reserve,
            routing_bits: routing_bits(shape),
            most_reserve: 8 * (frame_bytes - beside_content - extra)
                - least_beside_matrices(shape, most_updates, extension),
            beside_audio,
            end_of_audio: end_of_audio(),
            settings,
            sequence_counter: 0,
            since_independent: None,
            signals,
            ahead: false,
            downmix: Track::default(),
            objects: Track::default(),
            table: Scratch::new(TABLE_ROOM),
            before: Scratch::new(room.content),
            done: vec![begun],
            waiting: 0,
            most_waiting: 0,
        })
    }

    /// A table of contents as of an independent frame: all that a container has
    /// to say of the stream. It is not that of the next frame as it will be
    /// written: with a bit reserve, how long a decoder is to wait is settled
    /// with each frame, and may differ from what this states.
    pub fn toc(&self) -> Toc {
        table_of_contents(
            self.settings.shape,
            self.sequence_counter,
            self.reserve.wait(),
            true,
        )
    }

    /// Whether the next frame will be independent, and so need an update of
    /// both tracks.
    pub fn next_is_independent(&self) -> bool {
        self.since_independent
            .is_none_or(|frames| frames + 1 >= self.settings.independent_every)
    }

    /// Whether the frame after the next will be.
    fn next_but_one_is_independent(&self) -> bool {
        let frames = match self.since_independent {
            Some(frames) if !self.next_is_independent() => frames + 1,
            _ => 0,
        };
        frames + 1 >= self.settings.independent_every
    }

    /// Write the next frame, with the updates that fall in it: `downmix` for
    /// the downmix signals, which a decoder plays when it does not make the
    /// objects, and `objects` for the objects.
    ///
    /// The last samples of a programme come out of a decoder up to 5409 samples
    /// late (docs/ac4-notes.md): three more frames, which can be silent.
    ///
    /// After an error the encoder is as it was.
    pub fn frame(
        &mut self,
        signals: &Signals,
        downmix: &[Update],
        objects: &[Update],
    ) -> Result<Frame, Refused> {
        let mut raw = Vec::new();
        let independent = self.frame_into(signals, downmix, objects, &mut raw)?;
        Ok(Frame { raw, independent })
    }

    /// [`Self::frame`] in place of what `raw` holds, whose room is used again:
    /// nothing is allocated once it has held a frame. Gives
    /// [`Frame::independent`].
    ///
    /// After an error `raw` is as it was, too.
    pub fn frame_into(
        &mut self,
        signals: &Signals,
        downmix: &[Update],
        objects: &[Update],
        raw: &mut Vec<u8>,
    ) -> Result<bool, Refused> {
        let inputs = self.settings.shape.downmix();
        let bits = self.routing_bits;
        // Out of the settings while the frame borrows them, and back.
        let routing = std::mem::take(&mut self.settings.routing);
        let write = |_: &Decoded, out: &mut BitWriter| ajoc::write_routing(inputs, &routing, out);
        let written = self.frame_with(signals, downmix, objects, bits, write, raw);
        self.settings.routing = routing;
        written
    }

    /// The most bits that [`Self::frame_with`] reserves for matrices, in any
    /// frame: a silent downmix and the most metadata there may be fit beside
    /// them.
    pub fn most_reserve(&self) -> usize {
        self.most_reserve
    }

    /// [`Self::frame_into`] with an `ajoc()` of the caller's in place of the
    /// routing, made for what a decoder will have of the downmix.
    ///
    /// The downmix is coded first, in what `reserve` bits leave of the frame;
    /// `write` is then given it as a decoder does before its filter bank, and
    /// writes `ajoc()` in those bits or fewer. A reserve over
    /// [`Self::most_reserve`] is refused.
    ///
    /// What is decoded is [`crate::DELAY`] samples behind what was given: its
    /// first sample is that many before the first of `signals`.
    ///
    /// # Panics
    /// If `write` writes more than it reserved. The encoder is of no use after
    /// that, nor after a panic in `write`: part of it is a frame ahead.
    pub fn frame_with(
        &mut self,
        signals: &Signals,
        downmix: &[Update],
        objects: &[Update],
        reserve: usize,
        write: impl FnOnce(&Decoded, &mut BitWriter),
        raw: &mut Vec<u8>,
    ) -> Result<bool, Refused> {
        let mut begun = self.begin(signals, downmix, objects, reserve)?;
        begun.matrices(|out| write(&Decoded(&self.signals), out));
        Ok(self.finish_into(begun, raw))
    }

    /// The first part of a frame: all of it but its matrices, which are written
    /// with [`Self::finish`] in `reserve` bits or fewer. The next frame can be
    /// begun before that, and more: what matrices are best depends on the
    /// downmix of the frames after theirs, which [`Self::decoded`] gives, with
    /// [`Self::over`] over a crossover.
    ///
    /// After an error the encoder is as it was.
    pub fn begin(
        &mut self,
        signals: &Signals,
        downmix: &[Update],
        objects: &[Update],
        reserve: usize,
    ) -> Result<Begun, Refused> {
        self.check(signals, downmix, objects, reserve)?;
        Ok(self.begin_checked(signals, downmix, objects, reserve))
    }

    /// Whether [`Self::begin`] takes these.
    pub(crate) fn check(
        &self,
        signals: &Signals,
        downmix: &[Update],
        objects: &[Update],
        reserve: usize,
    ) -> Result<(), Refused> {
        let shape = self.settings.shape;
        let independent = self.next_is_independent();
        self.signals.check(signals)?;
        for (updates, count) in [(downmix, shape.downmix()), (objects, shape.objects())] {
            oamd::check(updates, count, shape, independent)?;
            if updates.len() > self.settings.most_updates {
                return Err(Refused(format!(
                    "{} updates in a frame, in a stream made for {}",
                    updates.len(),
                    self.settings.most_updates
                )));
            }
        }
        if reserve > self.most_reserve {
            return Err(Refused(format!(
                "{reserve} bits of matrices, where {} are left at most",
                self.most_reserve
            )));
        }
        Ok(())
    }

    /// [`Self::begin`] with what [`Self::check`] accepts.
    pub(crate) fn begin_checked(
        &mut self,
        signals: &Signals,
        downmix: &[Update],
        objects: &[Update],
        reserve: usize,
    ) -> Begun {
        let independent = self.next_is_independent();
        let new = || Begun::new(&self.settings, self.room);
        let mut begun = self.done.pop().unwrap_or_else(new);
        self.waiting += 1;
        self.most_waiting = self.most_waiting.max(self.waiting);
        begun.reserve = reserve;
        begun.independent = independent;
        begun.sequence_counter = self.sequence_counter;
        self.begin_audio(signals, downmix, objects, &mut begun);
        // The frame's size does not depend on how long the wait is, nor on what
        // its matrices take of their bits: the next frame can be begun.
        let smallest = self.reserve.smallest();
        let beside = self.beside_content + self.extra(independent);
        begun.bytes = (begun.content + beside).max(smallest);
        self.reserve.take(begun.bytes);
        begun.wait = self.reserve.wait();

        self.sequence_counter = match self.sequence_counter {
            MAX_SEQUENCE => 1,
            counter => counter + 1,
        };
        self.since_independent = Some(match self.since_independent {
            Some(frames) if !independent => frames + 1,
            _ => 0,
        });
        begun
    }

    /// Do of the next frame what no other waits for: [`Self::begin`] is to be given
    /// the same signals then, and does not look at their samples again. Signals that
    /// it would refuse are left to it.
    ///
    /// [`Self::decoded`] and [`Self::over`] stay those of the frame last begun, but
    /// [`Self::intervals`] and [`Self::bits_above`] do not.
    pub(crate) fn look_ahead(&mut self, signals: &Signals) {
        if !self.ahead && self.signals.check(signals).is_ok() {
            self.signals.analyse(signals, self.place());
            self.ahead = true;
        }
    }

    /// Where the next frame is.
    fn place(&self) -> Place {
        Place {
            independent: self.next_is_independent(),
            closes: self.next_but_one_is_independent(),
        }
    }

    /// The bytes that a frame has beside its content and
    /// [`Self::beside_content`].
    fn extra(&self, independent: bool) -> usize {
        match independent {
            true => self.beside_audio.extra(),
            false => 0,
        }
    }

    /// The rest of a frame, into `raw` in place of what that holds. Frames can
    /// be finished in any order; a decoder has them in that of their beginning.
    /// Gives [`Frame::independent`].
    ///
    /// `before` has to be the matrices of the frame begun just before this one:
    /// others of the same shape are not noticed, and a decoder makes something
    /// else of rows coded in time.
    ///
    /// Any encoder like the one that began a frame can finish it. Only where that
    /// one does is the frame's room used again, and nothing allocated once as many
    /// frames have waited as ever do: finished elsewhere, it is lost to the encoder
    /// that began it, which allocates for the next.
    ///
    /// # Panics
    /// If the matrices take more bits than the frame has for them, if they or
    /// the frame are not of this stream's shape, size, level and profile, if they
    /// hold what cannot be written, or if there is a `before` for an independent
    /// frame.
    pub fn finish(
        &mut self,
        mut begun: Begun,
        matrices: &Matrices,
        before: Option<&Matrices>,
        raw: &mut Vec<u8>,
    ) -> bool {
        let shape = self.settings.shape;
        let made_for = (begun.shape, begun.room, begun.rate, begun.says);
        let rate = (self.settings.frame_bytes, self.settings.reserve_frames);
        let says = (self.settings.dialnorm, self.settings.profile);
        assert!(
            made_for == (shape, self.room, rate, says),
            "a frame of this stream"
        );
        assert!(matrices.objects.len() == shape.objects(), "every object");
        let mut objects = matrices.objects.iter();
        assert!(objects.all(|object| object.rows.len() == shape.downmix()));
        assert!(!begun.independent || before.is_none());
        begun.matrices(|out| matrices.write(before, out));
        self.finish_into(begun, raw)
    }

    /// Hold room for so many frames to come back, as those that wait do once no other
    /// is begun.
    pub(crate) fn hold(&mut self, frames: usize) {
        self.done.reserve(frames.saturating_sub(self.done.len()));
    }

    /// A frame that has its matrices.
    fn finish_into(&mut self, mut begun: Begun, raw: &mut Vec<u8>) -> bool {
        let Begun {
            content,
            bytes,
            wait,
            audio,
            after,
            after_bits,
            ..
        } = &mut begun;
        let (content, bytes, wait) = (*content, *bytes, *wait);
        audio.put_bits(after.bytes(), *after_bits);
        let end = 8 * (AUDIO_SIZE_BYTES + content);
        debug_assert!(audio.bit_position() <= end);
        audio.align_to(end); // fill_bits
        audio.put_bytes(&self.end_of_audio);

        let independent = begun.independent;
        let toc = table_of_contents(
            self.settings.shape,
            begun.sequence_counter,
            wait,
            independent,
        );
        let [presentation, metadata] = self.beside_audio.of(independent);
        let substreams = [presentation, metadata, begun.audio.bytes()];
        // Room for the largest at once.
        raw.reserve((self.beside_content + self.room.content).saturating_sub(raw.len()));
        raw_frame_into(&toc, substreams, &mut self.table, raw).expect("sizes that were checked");
        debug_assert!(raw.len() <= bytes);
        raw.resize(bytes, 0); // fill_area
        // Copies of a frame would add more than are taken.
        self.waiting = self.waiting.saturating_sub(1);
        if self.done.len() + self.waiting < self.most_waiting {
            self.done.push(begun);
        }
        independent
    }

    /// Where the frame last finished says the dialogue level, for [`restate`]:
    /// nowhere before there is one, and this is then 0.
    pub fn level_at(&self) -> usize {
        // The table is the first thing in it, and the presentation's substream next.
        self.table.byte_position()
    }

    /// What was over the crossover of each full-band signal of the downmix, in the
    /// frame last begun and at the time of [`Self::decoded`], where there is one:
    /// a decoder makes something of the same energy there, but not of the same
    /// samples.
    pub fn over(&self) -> impl Iterator<Item = &[f32]> {
        self.signals.over()
    }

    /// What the frame last begun says of each of the full-band signals over the
    /// crossover, in the same order, and the groups it is about; None for a
    /// stream without one. It is of the time that a decoder has the matrices of
    /// the frame at, [`crate::MATRIX_LEAD`] into its downmix.
    pub fn intervals(&self) -> Option<(&Groups, impl Iterator<Item = &Interval>)> {
        let above = self.signals.above()?;
        Some((above.groups(), above.intervals()))
    }

    /// The bits that what is over the crossover took of the frame last begun.
    pub fn bits_above(&self) -> usize {
        self.signals.above().map_or(0, Above::bits)
    }

    /// What a decoder makes of the downmix in the frame last begun, before
    /// its filter bank: the full-band signals in the order of the inputs of
    /// A-JOC, then the LFE.
    pub fn decoded(&self) -> impl Iterator<Item = &[f32]> {
        self.signals.decoded()
    }

    /// `ac4_substream()`, TS 103 190-2 §6.2.2.2, as far as `ajoc()`, and what
    /// comes after that in `audio_data_ajoc()`.
    fn begin_audio(
        &mut self,
        signals: &Signals,
        downmix: &[Update],
        objects: &[Update],
        begun: &mut Begun,
    ) {
        let independent = begun.independent;
        // audio_data_ajoc(), §6.2.3.4, from behind var_channel_element(): what
        // is before ajoc(), and what is after it.
        let before = &mut self.before;
        before.clear();
        before.put(1, 1); // b_dmx_timing
        oamd::write_timing(downmix, before);
        self.downmix.write(downmix, independent, before);
        before.put(1, 0); // b_oamd_extension_present
        let after = &mut begun.after;
        after.clear();
        // ajoc_dmx_de_data(): no dialogue object, so no coefficient follows.
        after.put(1, 0); // b_dmx_de_cfg
        after.put(1, 0); // b_keep_dmx_de_coeffs
        after.put(1, 1); // b_umx_timing
        oamd::write_timing(objects, after);
        self.objects.write(objects, independent, after);
        let before_bits = before.bit_position();
        begun.after_bits = after.bit_position();
        before.align_to(8);
        after.align_to(8);

        let beside = before_bits + begun.reserve + begun.after_bits;
        let extra = self.extra(independent);
        // The bits for the downmix in a frame of so many bytes.
        let other = self.beside_content + extra;
        let left = |frame: usize| (8 * frame.saturating_sub(other)).saturating_sub(beside);
        let largest = self.room.content - extra;
        let budget = Budget {
            most: left(self.reserve.largest()).min(8 * largest - beside),
            least: left(self.reserve.smallest()),
        };
        let place = self.place();
        if !std::mem::take(&mut self.ahead) {
            self.signals.analyse(signals, place);
        }
        let bits = self.signals.code(budget, place);
        let content = match self.reserve.constant() {
            true => largest,
            // What is reserved for the matrices is spent now: they can take less.
            false => (beside + bits).div_ceil(8),
        };
        begun.content = content;

        let out = &mut begun.audio;
        out.clear();
        out.put(15, content as u32); // audio_size_value
        out.put(1, 0); // b_more_bits
        self.signals.write(out);
        out.put_bits(self.before.bytes(), before_bits);
    }
}

/// The downmix of a frame as a decoder has it before its filter bank.
pub struct Decoded<'a>(&'a Downmix);

impl Decoded<'_> {
    /// Each full-band signal, in the order of the inputs of A-JOC.
    pub fn full_band(&self) -> impl Iterator<Item = &[f32]> {
        self.0.decoded().take(self.0.full_band())
    }
}

/// `metadata()`, §6.2.7.1, for objects in a version-1 presentation, with
/// nothing to say. Dynamic range control is in the presentation substream.
fn end_of_audio() -> Vec<u8> {
    let mut out = BitWriter::with_capacity(4);
    out.put(1, 0); // b_more_basic_metadata
    out.put(1, 0); // b_dialog
    out.put(1, 0); // b_channels_classifier
    out.put(1, 0); // b_event_probability
    // tools_metadata_size_value, in bits: the flag of dialogue enhancement. That
    // it cannot be 0 is a shared reading, docs/ac4-notes.md.
    out.put(7, 1);
    out.put(1, 0); // b_more_bits
    out.put(1, 0); // b_de_data_present
    out.put(1, 0); // b_emdf_payloads_substream
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::raw_frame;
    use crate::oamd::{Level, Object, Zones};
    use crate::testing::Noise;
    use hz_core::bits_read::BitReader;
    use std::collections::BTreeSet;

    /// It takes some bytes of independent frames.
    const PROFILE: Option<Profile> = Some(Profile::FilmLight);

    fn settings(downmix: usize, objects: usize, lfe: bool) -> Settings {
        Settings {
            shape: Shape::new(downmix, objects, lfe).unwrap(),
            dialnorm: Dialnorm::from_dbfs(-31.0).unwrap(),
            profile: PROFILE,
            independent_every: 10,
            routing: (0..objects).map(|o| o % downmix).collect(),
            frame_bytes: 4096,
            reserve_frames: 0,
            most_updates: MAX_UPDATES,
            extension: None,
        }
    }

    /// A frame of noise, or of silence at level 0.
    fn write(
        encoder: &mut Encoder,
        level: f64,
        downmix: &[Update],
        objects: &[Update],
    ) -> Result<Frame, Refused> {
        let shape = encoder.settings.shape;
        let mut source = Noise::new(u64::from(encoder.sequence_counter));
        let samples: Vec<f32> = (0..FRAME_LENGTH)
            .map(|_| (level * source.next()) as f32)
            .collect();
        let signals = Signals {
            full_band: &vec![&samples[..]; shape.downmix()],
            lfe: shape.lfe().then_some(&samples),
        };
        encoder.frame(&signals, downmix, objects)
    }

    fn update(count: usize, lfe: bool) -> Vec<Update> {
        vec![Update {
            at: 0,
            ramp: 2048,
            lfe: lfe.then(Level::default),
            objects: vec![Object::default(); count],
        }]
    }

    /// The frame last finished.
    fn last(encoder: &Encoder) -> &Begun {
        encoder.done.last().unwrap()
    }

    fn counter(frame: &Frame) -> u32 {
        BitReader::at_bit(&frame.raw, 2).get(10).unwrap()
    }

    /// A frame is finished by the encoder that began it, or by one like it, and
    /// an independent one without another's matrices.
    #[test]
    fn a_frame_of_another_stream_is_not_finished() {
        let samples = [0.0; FRAME_LENGTH as usize];
        let finish = |frame_bytes, signals, profile, before: Option<&Matrices>| {
            let of = |signals, frame_bytes, profile| Settings {
                frame_bytes,
                profile,
                ..settings(signals, 5, false)
            };
            let mut encoder = Encoder::new(of(3, 4096, PROFILE)).unwrap();
            let signals_in = Signals {
                full_band: &[&samples[..]; 3],
                lfe: None,
            };
            let (downmix, objects) = (update(3, false), update(5, false));
            let begun = encoder.begin(&signals_in, &downmix, &objects, 1000);
            let mut other = Encoder::new(of(signals, frame_bytes, profile)).unwrap();
            let matrices = Matrices::silent(signals, 5);
            let begun = begun.unwrap();
            let finish = || other.finish(begun, &matrices, before, &mut Vec::new());
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(finish)).is_ok()
        };
        assert!(finish(4096, 3, PROFILE, None));
        assert!(!finish(2048, 3, PROFILE, None));
        assert!(!finish(4096, 1, PROFILE, None));
        assert!(!finish(4096, 3, None, None));
        assert!(!finish(4096, 3, PROFILE, Some(&Matrices::silent(3, 5))));
    }

    /// Every bit of some frames, put together again from their parts.
    #[test]
    fn a_frame_is_its_parts_in_the_order_of_the_syntax() {
        for extension in [None, Some(Extension::above(9_000))] {
            let mut encoder = Encoder::new(Settings {
                independent_every: 3,
                extension,
                ..settings(3, 5, true)
            })
            .unwrap();
            let shape = encoder.settings.shape;
            let [mut of_downmix, mut of_objects] = [(); 2].map(|_| Track::default());
            for frame in 0..8 {
                // Decoding starts at each third, and what is before one ends with it.
                let independent = frame % 3 == 0;
                assert_eq!(encoder.place().independent, independent);
                assert_eq!(encoder.place().closes, frame % 3 == 2);
                // What has not changed is left to the frame before, if there is one.
                let (downmix, objects) = (update(3, true), update(5, true));
                let written = write(&mut encoder, 1.0, &downmix, &objects).unwrap();
                assert_eq!(written.independent, independent);

                let mut data = BitWriter::new();
                encoder.signals.write(&mut data);
                data.put(1, 1); // b_dmx_timing
                oamd::write_timing(&downmix, &mut data);
                of_downmix.write(&downmix, independent, &mut data);
                data.put(1, 0); // b_oamd_extension_present
                ajoc::write_routing(3, &[0, 1, 2, 0, 1], &mut data);
                data.put(2, 0); // b_dmx_de_cfg, b_keep_dmx_de_coeffs
                data.put(1, 1); // b_umx_timing
                oamd::write_timing(&objects, &mut data);
                of_objects.write(&objects, independent, &mut data);

                let mut presentation = BitWriter::new();
                let dialnorm = encoder.settings.dialnorm;
                presentation::write(dialnorm, PROFILE, independent, &mut presentation);
                let mut metadata = BitWriter::new();
                oamd::write_common(&mut metadata);
                let [presentation, metadata] = [presentation, metadata].map(BitWriter::finish);
                let toc = Toc {
                    shape,
                    sequence_counter: frame,
                    wait: Some(Wait::CONSTANT_RATE),
                    independent,
                    payload_base: 0,
                    presentation_id: Some(0),
                    content: Some(0),
                };
                // The bytes of the audio are those that are left of the frame.
                let beside = raw_frame(&toc, [&presentation, &metadata, &[0; 4000]]).unwrap();
                let size = 4096 - (beside.len() - 4000);
                let content = size - 4;
                let fill = 8 * content - data.bit_position();
                // The sound starts late in the first frame.
                assert!(frame < 2 || fill < 256, "{fill} bits are not used");
                let mut audio = BitWriter::new();
                audio.put(15, content as u32); // audio_size_value
                audio.put(1, 0); // b_more_bits
                let bits = data.bit_position();
                data.align_to(8);
                audio.put_bits(data.bytes(), bits);
                audio.align_to(8 * (2 + content)); // fill_bits
                // Four flags, a size of 1, and four more: metadata().
                audio.put(16, 0b0000_0000001_0_0_0_00);
                let raw = raw_frame(&toc, [&presentation, &metadata, audio.bytes()]).unwrap();
                assert!(written.raw == raw, "frame {frame}, {extension:?}");
            }
            assert_eq!(encoder.bits_above() > 0, extension.is_some());
        }
    }

    /// Signals can be analysed before their frame is begun, some or all.
    #[test]
    fn looking_ahead_changes_no_frame() {
        let mut encoder = Encoder::new(settings(2, 2, false)).unwrap();
        let mut ahead = encoder.clone();
        let updates = update(2, false);
        let mut source = Noise::new(5);
        for frame in 0..8 {
            let samples: Vec<f32> = (0..FRAME_LENGTH).map(|_| source.next() as f32).collect();
            let signals = Signals {
                full_band: &[&samples[..]; 2],
                lfe: None,
            };
            if frame % 3 > 0 {
                ahead.look_ahead(&signals);
            }
            let [one, other] = [&mut encoder, &mut ahead]
                .map(|encoder| encoder.frame(&signals, &updates, &updates).unwrap());
            assert!(one == other, "frame {frame}");
        }
    }

    /// The room of a frame is kept, but not that of its copies.
    #[test]
    fn copies_of_a_frame_leave_nothing_behind() {
        let mut encoder = Encoder::new(settings(1, 1, false)).unwrap();
        let samples = [0.0; FRAME_LENGTH as usize];
        let signals = Signals {
            full_band: &[&samples[..]],
            lfe: None,
        };
        let updates = update(1, false);
        let begun = encoder.begin(&signals, &updates, &updates, 1000).unwrap();
        for _ in 0..5 {
            encoder.finish(
                begun.clone(),
                &Matrices::silent(1, 1),
                None,
                &mut Vec::new(),
            );
        }
        assert_eq!(encoder.done.len(), 1);
        // Nor does one that never comes back.
        let room = encoder.done.capacity();
        for _ in 0..20 {
            drop(encoder.begin(&signals, &updates, &updates, 1000).unwrap());
        }
        assert_eq!(encoder.done.capacity(), room);
    }

    #[test]
    fn a_level_can_be_stated_once_a_frame_is_made() {
        let [mut one, mut other] = [-31.0, -20.5].map(|dbfs| {
            Encoder::new(Settings {
                dialnorm: Dialnorm::from_dbfs(dbfs).unwrap(),
                reserve_frames: 4,
                ..settings(3, 5, true)
            })
            .unwrap()
        });
        let (downmix, objects) = (update(3, true), update(5, true));
        for level in [1.0, 0.0, 1e-3, 1.0, 1.0] {
            let mut frame = write(&mut one, level, &downmix, &objects).unwrap();
            restate(&mut frame.raw, one.level_at(), other.settings.dialnorm);
            assert_eq!(frame, write(&mut other, level, &downmix, &objects).unwrap());
        }
    }

    /// Frames begun ahead of the matrices of those before them are the frames
    /// there would be one at a time, of one size or, with a reserve, of many.
    #[test]
    fn matrices_can_come_frames_later() {
        let sizes = |reserve_frames| -> BTreeSet<usize> {
            matrices_later(reserve_frames).into_iter().collect()
        };
        assert_eq!(sizes(0), [4096].into());
        assert!(sizes(MOST_RESERVE).len() > 4);
    }

    /// Which would state its own level of it.
    #[test]
    #[should_panic(expected = "a frame of this stream")]
    fn a_frame_of_a_stream_of_another_level_is_not_finished() {
        let of = |level| {
            Encoder::new(Settings {
                dialnorm: Dialnorm::from_dbfs(level).unwrap(),
                ..settings(1, 1, false)
            })
            .unwrap()
        };
        let samples = vec![0.0; FRAME_LENGTH as usize];
        let signals = Signals {
            full_band: &[&samples[..]],
            lfe: None,
        };
        let updates = update(1, false);
        let begun = of(-31.0).begin(&signals, &updates, &updates, 1000).unwrap();
        of(-24.0).finish(begun, &Matrices::silent(1, 1), None, &mut Vec::new());
    }

    /// With a reserve both have the largest frame a stream can have.
    #[test]
    #[should_panic(expected = "a frame of this stream")]
    fn a_frame_of_a_stream_of_another_rate_is_not_finished() {
        let of = |kilobits: u32| {
            Encoder::new(Settings {
                reserve_frames: MOST_RESERVE,
                frame_bytes: frame_bytes(1000 * kilobits),
                ..settings(1, 1, false)
            })
            .unwrap()
        };
        let (mut one, mut other) = (of(1536), of(1344));
        assert!(one.room == other.room);
        let samples = vec![0.0; FRAME_LENGTH as usize];
        let signals = Signals {
            full_band: &[&samples[..]],
            lfe: None,
        };
        let updates = update(1, false);
        let begun = one.begin(&signals, &updates, &updates, 1000).unwrap();
        other.finish(begun, &Matrices::silent(1, 1), None, &mut Vec::new());
    }

    fn matrices_later(reserve_frames: u8) -> Vec<usize> {
        let mut together = Encoder::new(Settings {
            reserve_frames,
            ..settings(3, 5, true)
        })
        .unwrap();
        let constant = together.toc().wait == Some(Wait::CONSTANT_RATE);
        assert_eq!(constant, reserve_frames == 0);
        let (downmix, objects) = (update(3, true), update(5, true));
        let mut source = Noise::new(3);
        let mut matrices = Matrices::silent(3, 5);
        matrices.objects[1].rows[2] = Some(ajoc::Row {
            values: std::array::from_fn(|band| band as i8 - 5),
            in_time: false,
        });
        // The same again, against the frame before where there can be one.
        let mut in_time = matrices.clone();
        in_time.objects[1].rows[2].as_mut().unwrap().in_time = true;
        let coded = |independent: bool| match independent {
            true => (&matrices, None),
            false => (&in_time, Some(&matrices)),
        };
        let bits = 1000;
        let mut later = together.clone();
        let (mut waiting, mut expected) = (Vec::new(), Vec::new());
        for frame in 0..12 {
            // Two of three frames are silent.
            let level = f64::from(u8::from(frame % 3 == 0));
            let samples = (0..FRAME_LENGTH).map(|_| (level * source.next()) as f32);
            let samples: Vec<f32> = samples.collect();
            let signals = Signals {
                full_band: &[&samples[..]; 3],
                lfe: Some(&samples),
            };
            let mut raw = Vec::new();
            let (now, before) = coded(together.next_is_independent());
            let write = |_: &Decoded, out: &mut BitWriter| now.write(before, out);
            together
                .frame_with(&signals, &downmix, &objects, bits, write, &mut raw)
                .unwrap();
            expected.push(raw);
            let begun = later.begin(&signals, &downmix, &objects, bits).unwrap();
            assert_eq!(
                (begun.independent(), begun.reserve()),
                (frame % 10 == 0, bits)
            );
            // Copies have what was begun.
            waiting.push(begun.clone());
            later.done.push(begun);
            if frame == 6 {
                later = later.clone();
            }
        }
        for (begun, expected) in waiting.into_iter().zip(&expected).rev() {
            let mut raw = Vec::new();
            let (now, before) = coded(begun.independent());
            later.finish(begun, now, before, &mut raw);
            assert!(raw == *expected);
        }
        assert!(matrices.bits(None) > in_time.bits(Some(&matrices)));
        expected.iter().map(Vec::len).collect()
    }

    #[test]
    fn the_counter_starts_at_nothing_and_never_comes_back_to_it() {
        let mut encoder = Encoder::new(settings(2, 3, false)).unwrap();
        let (downmix, objects) = (update(2, false), update(3, false));
        for expected in (0..=1020).chain(1..=3) {
            let first = expected % 10 == 0;
            let frame = write(&mut encoder, 0.0, &downmix, &objects).unwrap();
            assert_eq!(counter(&frame), expected);
            if expected > 3 {
                assert_eq!(frame.independent, first);
            }
        }
    }

    /// Every shape says of a silent downmix that each full-band signal is, and
    /// nothing of the LFE.
    #[test]
    fn the_silence_of_the_downmix_is_signalled() {
        for downmix in 1..=9 {
            for lfe in [false, true] {
                let mut encoder = Encoder::new(settings(downmix, 15, lfe)).unwrap();
                let (signals, objects) = (update(downmix, lfe), update(15, lfe));
                write(&mut encoder, 0.0, &signals, &objects).unwrap();
                // Behind audio_size_value and b_more_bits.
                let mut read = BitReader::at_bit(last(&encoder).audio.bytes(), 16);
                assert!(read.get_bit().unwrap(), "b_some_signals_inactive");
                assert_eq!(read.get(downmix as u32).unwrap(), 0, "the mask");
                assert_eq!(read.get(1).unwrap(), 0, "var_codec_mode");
                // And nothing of any when all sound, which is a frame later.
                for _ in 0..2 {
                    write(&mut encoder, 1.0, &signals, &objects).unwrap();
                }
                let mut read = BitReader::at_bit(last(&encoder).audio.bytes(), 16);
                assert_eq!(read.get(2).unwrap(), 0);
            }
        }
    }

    #[test]
    fn a_buffer_used_again_holds_only_the_frame() {
        let mut encoder = Encoder::new(settings(4, 5, true)).unwrap();
        let mut other = encoder.clone();
        let (downmix, objects) = (update(4, true), update(5, true));
        let samples = [0.25; FRAME_LENGTH as usize];
        let signals = Signals {
            full_band: &[&samples[..]; 4],
            lfe: Some(&samples),
        };
        let mut raw = vec![0xFF; 5000];
        for _ in 0..12 {
            let frame = encoder.frame(&signals, &downmix, &objects).unwrap();
            let independent = other
                .frame_into(&signals, &downmix, &objects, &mut raw)
                .unwrap();
            assert_eq!((&raw, independent), (&frame.raw, frame.independent));
        }
        let last = raw.clone();
        let refused = other.frame_into(&signals, &objects, &downmix, &mut raw);
        assert!(refused.is_err());
        assert_eq!(raw, last);
    }

    /// The matrices of a caller see the downmix of their own frame, and what
    /// they leave of their reserve is filled.
    #[test]
    fn matrices_are_written_for_the_downmix_of_their_frame() {
        let mut encoder = Encoder::new(settings(4, 4, true)).unwrap();
        let mut other = encoder.clone();
        let updates = update(4, true);
        let mut source = Noise::new(9);
        let bits = routing_bits(encoder.settings.shape);
        let mut raw = Vec::new();
        for _ in 0..3 {
            let samples: Vec<f32> = (0..FRAME_LENGTH).map(|_| source.next() as f32).collect();
            let signals = Signals {
                full_band: &[&samples[..]; 4],
                lfe: Some(&samples),
            };
            let mut frame = |encoder: &mut Encoder, reserve| {
                let mut seen = Vec::new();
                let write = |decoded: &Decoded, out: &mut BitWriter| {
                    seen = decoded.full_band().map(<[f32]>::to_vec).collect();
                    ajoc::write_routing(4, &[0, 1, 2, 3], out);
                };
                encoder
                    .frame_with(&signals, &updates, &updates, reserve, write, &mut raw)
                    .unwrap();
                assert!(seen.iter().map(Vec::as_slice).eq(encoder.decoded().take(4)));
                raw.clone()
            };
            let whole = frame(&mut encoder, bits);
            assert_eq!(
                whole,
                other.frame(&signals, &updates, &updates).unwrap().raw
            );
            // What is not used of a reserve comes after everything else.
            const MARK: u32 = 0x5A3C_96E1;
            let write = |_: &Decoded, out: &mut BitWriter| out.put(32, MARK);
            encoder
                .frame_with(&signals, &updates, &updates, 5000, write, &mut raw)
                .unwrap();
            let audio = last(&encoder).audio.bytes();
            let behind = (0..8 * audio.len() - 32)
                .find(|&at| BitReader::at_bit(audio, at).get(32) == Ok(MARK))
                .expect("the matrices")
                + 32;
            let mut read = BitReader::at_bit(audio, behind);
            let mut after = BitReader::at_bit(last(&encoder).after.bytes(), 0);
            for _ in 0..8 * last(&encoder).after.bytes().len() - 7 {
                assert_eq!(read.get_bit().unwrap(), after.get_bit().unwrap());
            }
            other = encoder.clone();
        }
    }

    /// The most that may be reserved is refused by one bit more, and holds
    /// whatever else a frame may have to say.
    #[test]
    fn a_reserve_leaves_room_for_the_rest() {
        for updates in [1, 7] {
            let mut encoder = Encoder::new(Settings {
                most_updates: updates,
                ..settings(9, 15, true)
            })
            .unwrap();
            let (downmix, objects) = (full(9, updates as u32), full(15, updates as u32));
            let most = encoder.most_reserve();
            let samples = [0.9; FRAME_LENGTH as usize];
            let signals = Signals {
                full_band: &[&samples[..]; 9],
                lfe: Some(&samples),
            };
            let mut raw = Vec::new();
            let mut with = |reserve: usize| {
                let write = |_: &Decoded, out: &mut BitWriter| {
                    (0..reserve).for_each(|_| out.put(1, 1));
                };
                encoder.frame_with(&signals, &downmix, &objects, reserve, write, &mut raw)
            };
            assert!(with(most + 1).is_err() && with(usize::MAX).is_err());
            // A frame codes what was given the call before.
            assert!(with(0).is_ok());
            assert!(with(most).is_ok());
            assert_eq!(raw.len(), 4096);
        }
    }

    #[test]
    fn a_refused_frame_leaves_no_trace() {
        let mut encoder = Encoder::new(settings(2, 2, true)).unwrap();
        let mut other = encoder.clone();
        let good = update(2, true);
        let mut bad = good.clone();
        bad[0].objects[1].position[0] = 2.0;
        for _ in 0..2 {
            assert!(write(&mut encoder, 1.0, &good, &bad).is_err());
            let wrong = Signals {
                full_band: &[&[0.0; 2048]],
                lfe: None,
            };
            assert!(encoder.frame(&wrong, &good, &good).is_err());
            assert_eq!(
                write(&mut encoder, 0.5, &good, &good).unwrap(),
                write(&mut other, 0.5, &good, &good).unwrap()
            );
        }
    }

    #[test]
    fn the_first_frame_needs_metadata_and_the_next_does_not() {
        let mut encoder = Encoder::new(settings(1, 1, false)).unwrap();
        assert!(write(&mut encoder, 0.0, &[], &[]).is_err());
        let one = update(1, false);
        assert!(write(&mut encoder, 0.0, &one, &one).unwrap().independent);
        assert!(!write(&mut encoder, 0.0, &[], &[]).unwrap().independent);
    }

    #[test]
    fn settings_that_make_no_stream_are_refused() {
        let good = settings(2, 3, false);
        for bad in [
            Settings {
                independent_every: 0,
                ..good.clone()
            },
            Settings {
                routing: vec![0, 1],
                ..good.clone()
            },
            Settings {
                routing: vec![0, 1, 2],
                ..good.clone()
            },
        ] {
            assert!(Encoder::new(bad).is_err());
        }
    }

    /// The most that updates can say, however they differ from each other.
    fn full(count: usize, updates: u32) -> Vec<Update> {
        (0..updates)
            .map(|block| {
                let v = f64::from(block) / 7.0;
                let level = Level {
                    gain_db: -v * 40.0 - 1.0,
                    priority: v,
                };
                Update {
                    at: 5 + 32 * block,
                    ramp: 3,
                    lfe: Some(level),
                    objects: vec![
                        Object {
                            level,
                            position: [v, v, v],
                            size: [v, 0.5, 0.1],
                            snap: block % 2 == 0,
                            elevation: false,
                            zones: [Zones::Screen, Zones::Surround][block as usize % 2],
                        };
                        count
                    ],
                }
            })
            .collect()
    }

    #[test]
    fn every_frame_has_the_size_asked_for() {
        // The first says whatever it can, and the second what it finds.
        let above = Extension::above(6_750);
        let extensions = [None, Some(above.drawn(3)), Some(above)];
        let shapes = [(1, 1, false), (9, 15, true)];
        let all = shapes.map(|shape| extensions.map(|extension| (shape, extension)));
        for ((downmix, objects, lfe), extension) in all.into_iter().flatten() {
            let shape = Shape::new(downmix, objects, lfe).unwrap();
            let least = least_frame_bytes(shape, 1, extension, PROFILE).unwrap();
            // Past the sizes where a size field gets longer.
            let sizes = (least..least + 40)
                .chain((1000..1100).step_by(3))
                .chain([4096, 5130, 5135, 5140, 21_520, 21_530, 32_700]);
            for frame_bytes in sizes {
                let mut encoder = Encoder::new(Settings {
                    frame_bytes,
                    most_updates: 1,
                    extension,
                    ..settings(downmix, objects, lfe)
                })
                .unwrap();
                let one = |count| {
                    let mut one = full(count, 1);
                    if !lfe {
                        one[0].lfe = None;
                    }
                    one
                };
                // Silence, then noise, which the frame after it codes.
                for level in [0.0, 1.0, 1.0, 1.0] {
                    let frame = write(&mut encoder, level, &one(downmix), &one(objects));
                    assert_eq!(frame.unwrap().raw.len(), frame_bytes);
                }
            }
        }
    }

    /// What is said of the range takes three bytes of a frame that decoding can start
    /// at, and none of another.
    #[test]
    fn a_profile_takes_nothing_of_most_frames() {
        let beside = |profile| Beside::new(Dialnorm::default(), profile);
        assert_eq!(beside(PROFILE).extra(), 3);
        assert_eq!(beside(None).extra(), 0);
        assert_eq!(
            beside(PROFILE).presentation[0].len(),
            beside(None).presentation[0].len()
        );
    }

    /// Silence saves what a sound then takes, up to as many frames as asked for;
    /// and over all of it there is no more than the rate.
    #[test]
    fn what_silence_leaves_a_sound_can_take() {
        for reserve_frames in 1..=MOST_RESERVE {
            let mut encoder = Encoder::new(Settings {
                reserve_frames,
                frame_bytes: 2000,
                ..settings(9, 9, true)
            })
            .unwrap();
            let (downmix, objects) = (update(9, true), update(9, true));
            let levels = [0.0, 1.0].map(|level| [level; 9]).concat();
            // What a channel of the rate has brought beyond the frames so far.
            let mut saved = 0;
            let mut sizes = Vec::new();
            for level in levels {
                let raw = write(&mut encoder, level, &downmix, &objects).unwrap().raw;
                saved = saved + 2000 - raw.len();
                // b_wait_frames, and one more than the frames to wait for.
                let wait = saved.div_ceil(2000) as u8;
                assert_eq!(raw[1] & 15, 8 | (1 + wait), "{sizes:?}");
                sizes.push(raw.len());
            }
            assert!(sizes[0] < 1000 && sizes[8] == 2000, "{sizes:?}");
            let largest = sizes.iter().max().unwrap();
            let most = 2000 * (1 + usize::from(reserve_frames));
            assert!((most * 9 / 10..=most).contains(largest), "{sizes:?}");
            for frames in 1..=sizes.len() {
                assert!(sizes[..frames].iter().sum::<usize>() <= frames * 2000);
            }
        }
        let more = Settings {
            reserve_frames: MOST_RESERVE + 1,
            ..settings(2, 2, true)
        };
        assert!(Encoder::new(more).is_err());
    }

    /// Where the field of a size says no more, a frame has no more than that.
    #[test]
    fn the_largest_frames_are_as_large_as_can_be_said() {
        let with = |frame_bytes| {
            let encoder = Encoder::new(Settings {
                reserve_frames: MOST_RESERVE,
                frame_bytes,
                ..settings(9, 9, true)
            });
            let encoder = encoder.unwrap();
            (encoder.room.content, encoder.beside_content)
        };
        assert_eq!(with(20_000).0, MOST_CONTENT);
        let (content, beside) = with(4000);
        assert_eq!(content + beside, 20_000);
    }

    /// The smallest frame holds the most metadata, with nothing left for noise
    /// at full scale; and one byte less is refused before the first frame.
    #[test]
    fn the_smallest_frame_holds_all_there_may_be_to_say() {
        for updates in [1, 2, 7] {
            let least = least_frame_bytes(Shape::new(9, 15, true).unwrap(), updates, None, PROFILE)
                .unwrap();
            let with = |frame_bytes| {
                Encoder::new(Settings {
                    frame_bytes,
                    most_updates: updates,
                    ..settings(9, 15, true)
                })
            };
            assert!(with(least - 1).is_err());
            assert!(with(1 << 16).is_err());
            let mut encoder = with(least).unwrap();
            let (downmix, objects) = (full(9, updates as u32), full(15, updates as u32));
            for _ in 0..3 {
                let frame = write(&mut encoder, 1.0, &downmix, &objects).unwrap();
                assert_eq!(frame.raw.len(), least);
            }
            if updates < 7 {
                let more = full(9, updates as u32 + 1);
                assert!(write(&mut encoder, 1.0, &more, &objects).is_err());
            }
        }
    }

    /// Nor does a reserve take of the smallest what it has to hold, whose larger
    /// frames say their size in a byte more.
    #[test]
    fn the_smallest_frame_is_enough_with_a_reserve() {
        for (shape, updates) in [((9, 9, true), 7), ((8, 8, false), 7), ((7, 7, false), 7)] {
            for reserve_frames in 0..=MOST_RESERVE {
                let (downmix, objects, lfe) = shape;
                let of = Shape::new(downmix, objects, lfe).unwrap();
                let least = least_frame_bytes(of, updates, None, PROFILE).unwrap();
                for frame_bytes in least..least + 3 {
                    let mut encoder = Encoder::new(Settings {
                        frame_bytes,
                        most_updates: updates,
                        reserve_frames,
                        ..settings(downmix, objects, lfe)
                    })
                    .unwrap();
                    assert!(encoder.most_reserve() >= routing_bits(of));
                    let [first, second] = [downmix, objects].map(|count| {
                        let mut all = full(count, 7);
                        if !lfe {
                            all.iter_mut().for_each(|update| update.lfe = None);
                        }
                        all
                    });
                    let mut bytes = 0;
                    for frames in 1..=6 {
                        let frame = write(&mut encoder, 1.0, &first, &second).unwrap();
                        bytes += frame.raw.len();
                        assert!(bytes <= frames * frame_bytes);
                    }
                }
            }
        }
        // On 32 bits there is no 1 << 40: the most there is stands for it.
        let huge = 1usize.checked_shl(40).unwrap_or(usize::MAX);
        for frame_bytes in [huge, usize::MAX / 2, usize::MAX] {
            let settings = Settings {
                frame_bytes,
                reserve_frames: MOST_RESERVE,
                ..settings(9, 9, true)
            };
            assert!(Encoder::new(settings).is_err());
        }
    }

    #[test]
    fn a_number_of_updates_no_frame_has_is_refused_before_a_size_is_looked_for() {
        for shape in [(1, 1, false), (9, 15, true)] {
            let shape = Shape::new(shape.0, shape.1, shape.2).unwrap();
            for updates in [0, MAX_UPDATES + 1, 160, usize::MAX] {
                assert!(
                    least_frame_bytes(shape, updates, None, None).is_err(),
                    "{updates}"
                );
            }
            for updates in 1..=MAX_UPDATES {
                let least = least_frame_bytes(shape, updates, None, None).unwrap();
                assert!(Sizes::of(shape, least, WAITING).is_some());
            }
        }
    }

    #[test]
    fn a_bit_rate_is_never_gone_over() {
        assert_eq!(frame_bytes(1_500_000), 8000);
        assert_eq!(frame_bytes(1_499_999), 7999);
        assert_eq!(frame_bytes(187), 0);
    }
}
