//! Streams with fewer signals than objects: the matrices of each frame are
//! fitted to the downmix as it was coded, two frames later.

use crate::ajoc::{BANDS, MAX_DECORRELATORS, Matrices};
use crate::aspx::{Groups, Interval};
use crate::encoder::{Begun, Encoder, Settings};
use crate::oamd::Update;
use crate::threads::both;
use crate::toc::Toc;
use crate::{DELAY, FRAME_LENGTH, Fitter, MATRIX_LEAD, MAX_OBJECTS, Refused, Signals};
use std::collections::VecDeque;

const FRAME: usize = FRAME_LENGTH as usize;

/// Samples of a time slot.
const SLOT: usize = 64;

/// Frames whose matrices the bits of the next are foreseen from.
const REMEMBERED: usize = 8;

/// Writes the frames of a stream whose objects are rebuilt from fewer signals.
///
/// The audio given with a frame comes out as [`Encoder`] says. The frame itself
/// comes two later: its gains are heard in it and in the next one, and are
/// fitted to what a decoder has of the downmix in both.
#[derive(Clone, Debug)]
pub struct Parametric {
    encoder: Encoder,
    fitter: Fitter,
    waiting: VecDeque<Begun>,
    /// The decoded downmix and the objects at the same time, as far as they make
    /// no whole slot.
    downmix: Vec<Vec<f32>>,
    /// What was over a crossover of that, if there is one.
    over: Vec<Vec<f32>>,
    objects: Vec<Vec<f32>>,
    /// Whether the fitter is past what comes before the first matrices.
    started: bool,
    /// Whether silence was put after the last frame.
    ended: bool,
    reserve: Reserve,
}

impl Parametric {
    /// `routing` in the settings is not used. The matrices of a frame take at
    /// most `most_bits`, or what the frame has room for if that is less. Fewer
    /// than the [`Matrices::header_bits`] of every frame are refused.
    ///
    /// They are set aside before the downmix is coded: all of them until it is known
    /// what frames want, and what is not used is lost. A downmix left with little is
    /// coded coarsely and can want as many again, so this is to be a part of the frame.
    pub fn new(settings: Settings, most_bits: usize) -> Result<Self, Refused> {
        Self::with_decorrelators(settings, most_bits, 0)
    }

    /// As [`Self::new`], with up to [`MAX_DECORRELATORS`] decorrelators to give
    /// objects the energy that no gains of the signals do.
    pub fn with_decorrelators(
        settings: Settings,
        most_bits: usize,
        decorrelators: usize,
    ) -> Result<Self, Refused> {
        if decorrelators > MAX_DECORRELATORS {
            return Err(Refused(format!(
                "{decorrelators} decorrelators; there are {MAX_DECORRELATORS} at most"
            )));
        }
        let shape = settings.shape;
        let (signals, objects) = (shape.downmix(), shape.objects());
        let least = Matrices::header_bits(signals, objects, decorrelators);
        let groups = settings.extension.map(|extension| extension.groups());
        let encoder = Encoder::new(Settings {
            routing: vec![0; objects],
            ..settings
        })?;
        let most = most_bits.min(encoder.most_reserve());
        if most < least {
            return Err(Refused(format!(
                "{most} bits for matrices; those of {objects} objects from {signals} signals \
                 take {least} at least"
            )));
        }
        // A frame of matrices starts later than one of the downmix: before the
        // first there is the rest of one that has none.
        let early = FRAME - MATRIX_LEAD;
        Ok(Self {
            encoder,
            fitter: Fitter::with_crossover(signals, objects, decorrelators, groups.as_ref()),
            waiting: VecDeque::new(),
            downmix: vec![vec![0.0; early]; signals],
            over: vec![vec![0.0; early]; if groups.is_some() { signals } else { 0 }],
            objects: vec![vec![0.0; early + DELAY]; objects],
            started: false,
            ended: false,
            reserve: Reserve {
                least,
                most,
                wanted: [(); 2].map(|()| VecDeque::with_capacity(REMEMBERED)),
            },
        })
    }

    /// [`Encoder::toc`].
    pub fn toc(&self) -> Toc {
        self.encoder.toc()
    }

    /// [`Encoder::next_is_independent`], of the frame next given.
    pub fn next_is_independent(&self) -> bool {
        self.encoder.next_is_independent()
    }

    /// [`Encoder::decoded`], of the frame last given.
    pub fn decoded(&self) -> impl Iterator<Item = &[f32]> {
        self.encoder.decoded()
    }

    /// [`Encoder::intervals`], of the frame last given.
    pub fn intervals(&self) -> Option<(&Groups, impl Iterator<Item = &Interval>)> {
        self.encoder.intervals()
    }

    /// [`Encoder::bits_above`], of the frame last given.
    pub fn bits_above(&self) -> usize {
        self.encoder.bits_above()
    }

    /// [`Encoder::level_at`].
    pub fn level_at(&self) -> usize {
        self.encoder.level_at()
    }

    /// The matrices of the frame last written.
    pub fn matrices(&self) -> &Matrices {
        self.fitter.held()
    }

    /// Take a frame: the downmix, the sound of each of its objects, and the
    /// updates of both. If there is a frame to write by now it is put in `raw`,
    /// and whether it is independent is given.
    ///
    /// A frame after [`Self::flush`] is refused. After an error the encoder is as it
    /// was.
    ///
    /// # Panics
    /// If there is not a frame of samples of every object.
    pub fn frame(
        &mut self,
        signals: &Signals,
        objects: &[&[f32]],
        downmix_updates: &[Update],
        object_updates: &[Update],
        raw: &mut Vec<u8>,
    ) -> Result<Option<bool>, Refused> {
        let updates = [downmix_updates, object_updates];
        self.frame_before(signals, objects, updates, None, raw)
    }

    /// [`Self::frame`], with the updates of the downmix and of the objects, and with
    /// the signals of the frame after it where they are known. What does not wait
    /// for this frame is then done of that one beside it, if there are other threads:
    /// the stream is the same. The next frame given has to have the same signals: these
    /// are the ones that are coded.
    ///
    /// [`Self::intervals`] and [`Self::bits_above`] say nothing of this frame after
    /// that.
    ///
    /// # Panics
    /// As [`Self::frame`].
    pub fn frame_before(
        &mut self,
        signals: &Signals,
        objects: &[&[f32]],
        [downmix_updates, object_updates]: [&[Update]; 2],
        next: Option<&Signals>,
        raw: &mut Vec<u8>,
    ) -> Result<Option<bool>, Refused> {
        assert!(objects.len() == self.objects.len());
        assert!(objects.iter().all(|object| object.len() == FRAME));
        if self.ended {
            return Err(Refused("a frame after the end of the stream".into()));
        }
        let independent = self.encoder.next_is_independent();
        let reserve = self.reserve.next(independent);
        self.encoder
            .check(signals, downmix_updates, object_updates, reserve)?;
        for (kept, object) in self.objects.iter_mut().zip(objects) {
            kept.extend_from_slice(object);
        }
        let slots = whole_slots(self.downmix[0].len() + FRAME);
        let (encoder, fitter, kept) = (&mut self.encoder, &mut self.fitter, &self.objects);
        let mut begun = None;
        // The search for a step is one thread's.
        both(
            || {
                let updates = (downmix_updates, object_updates);
                begun = Some(encoder.begin_checked(signals, updates.0, updates.1, reserve));
            },
            || push_objects(fitter, kept, slots),
        );
        self.waiting.extend(begun);
        self.encoder.hold(self.waiting.len());
        for (kept, decoded) in self.downmix.iter_mut().zip(self.encoder.decoded()) {
            kept.extend_from_slice(decoded);
        }
        for (kept, over) in self.over.iter_mut().zip(self.encoder.over()) {
            kept.extend_from_slice(over);
        }
        if let Some((_, intervals)) = self.encoder.intervals() {
            self.fitter.say(intervals);
        }
        Ok(self.written(next, raw))
    }

    /// The frames still to write once the last was given, one at a time as from
    /// [`Self::frame`]. After them the downmix is taken to be silent, and no other can
    /// be given.
    pub fn flush(&mut self, raw: &mut Vec<u8>) -> Option<bool> {
        self.ended = true;
        while !self.waiting.is_empty() {
            let signals = self.downmix.iter_mut().chain(&mut self.over);
            for kept in signals.chain(&mut self.objects) {
                kept.resize(kept.len() + FRAME, 0.0);
            }
            let slots = whole_slots(self.downmix[0].len());
            push_objects(&mut self.fitter, &self.objects, slots);
            if let Some(independent) = self.written(None, raw) {
                return Some(independent);
            }
        }
        None
    }

    /// Give the fitter the downmix, which has the objects, and write the frame that
    /// is then ready. Meanwhile, start on the next.
    fn written(&mut self, next: Option<&Signals>, raw: &mut Vec<u8>) -> Option<bool> {
        let Self {
            encoder,
            fitter,
            waiting,
            downmix,
            over,
            objects,
            started,
            reserve,
            ..
        } = self;
        let slots = whole_slots(downmix[0].len());
        fitter.push_signals(
            &first(downmix, slots)[..downmix.len()],
            &first(over, slots)[..over.len()],
        );
        for kept in downmix.iter_mut().chain(over).chain(objects) {
            kept.drain(..slots);
        }
        if !*started && fitter.ready() {
            fitter.skip();
            *started = true;
        }
        let begun = match fitter.ready() {
            true => waiting.pop_front(),
            false => None,
        };
        // Not beside what comes before: that has work for every thread, and this
        // has the most for one.
        both(
            || {
                if let Some(begun) = &begun {
                    fitter.next(begun.independent(), begun.reserve());
                    reserve.learn(begun.independent(), fitter.wanted());
                }
            },
            || {
                if let Some(next) = next {
                    encoder.look_ahead(next);
                }
            },
        );
        let begun = begun?;
        let before = (!begun.independent()).then(|| fitter.before());
        Some(encoder.finish(begun, fitter.held(), before, raw))
    }
}

/// The samples of the whole slots in so many.
fn whole_slots(samples: usize) -> usize {
    samples / SLOT * SLOT
}

/// The first samples of each.
fn first(all: &[Vec<f32>], samples: usize) -> [&[f32]; MAX_OBJECTS] {
    let mut slices: [&[f32]; MAX_OBJECTS] = Default::default();
    for (slice, all) in slices.iter_mut().zip(all) {
        *slice = &all[..samples];
    }
    slices
}

fn push_objects(fitter: &mut Fitter, objects: &[Vec<f32>], samples: usize) {
    fitter.push_objects(&first(objects, samples)[..objects.len()]);
}

/// The bits kept for the matrices of a frame before they are known.
#[derive(Clone, Debug)]
struct Reserve {
    least: usize,
    most: usize,
    /// What was last wanted, in independent frames and in others.
    wanted: [VecDeque<usize>; 2],
}

impl Reserve {
    /// The most that frames lately wanted and a little more: what is not used is
    /// lost. An independent frame wants no less than another, and there are few
    /// to know it from.
    fn next(&self, independent: bool) -> usize {
        let [others, own] = [false, true].map(|on| self.wanted[usize::from(on)].iter().max());
        let wanted = match independent {
            true => own.map(|own| own.max(others.unwrap_or(&0))),
            false => others,
        };
        let Some(wanted) = wanted else {
            return self.most;
        };
        (wanted + wanted / 16 + BANDS).clamp(self.least, self.most)
    }

    /// A frame where nothing sounds says nothing of those where something does,
    /// and what starts after it needs its gains at once.
    fn learn(&mut self, independent: bool, wanted: usize) {
        if wanted <= self.least {
            return;
        }
        let kept = &mut self.wanted[usize::from(independent)];
        if kept.len() == REMEMBERED {
            kept.pop_front();
        }
        kept.push_back(wanted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::{self, MOST_RESERVE};
    use crate::extender::Extender;
    use crate::extension::Extension;
    use crate::oamd::{Level, Object};
    use crate::presentation::{Dialnorm, Profile};
    use crate::qmf::{Analysis, Slot};
    use crate::testing::Noise;
    use crate::upmix::Upmix;
    use crate::{OUTPUT_DELAY, Shape};

    const FRAMES: usize = 12;

    fn settings() -> Settings {
        Settings {
            shape: Shape::new(2, 3, true).unwrap(),
            dialnorm: Dialnorm::from_dbfs(-31.0).unwrap(),
            profile: Some(Profile::FilmLight),
            independent_every: 5,
            routing: Vec::new(),
            frame_bytes: encoder::frame_bytes(512_000),
            reserve_frames: 0,
            most_updates: 1,
            extension: None,
        }
    }

    fn updates(count: usize) -> Vec<Update> {
        vec![Update {
            at: 0,
            ramp: 0,
            lfe: Some(Level::default()),
            objects: vec![Object::default(); count],
        }]
    }

    /// Noise in two of three objects, the third their sum; the signals are the
    /// two.
    fn sound() -> [Vec<Vec<f32>>; 2] {
        let mut source = Noise::new(6);
        let mut noise = || -> Vec<f32> {
            let samples = 0..FRAMES * FRAME;
            samples.map(|_| source.next() as f32 / 8.0).collect()
        };
        let signals = vec![noise(), noise()];
        let both = signals[0].iter().zip(&signals[1]);
        let sum = both.map(|(a, b)| (a + b) / 2.0).collect();
        let objects = vec![signals[0].clone(), signals[1].clone(), sum];
        [signals, objects]
    }

    fn part(all: &[Vec<f32>], frame: usize) -> Vec<&[f32]> {
        let range = frame * FRAME..(frame + 1) * FRAME;
        all.iter().map(|x| &x[range.clone()]).collect()
    }

    /// As many frames come out as go in, two later, and a decoder's timing of
    /// both gives the objects back where they were.
    #[test]
    fn objects_come_back_where_the_audio_does() {
        for reserve_frames in [0, MOST_RESERVE] {
            for decorrelators in [0, MAX_DECORRELATORS] {
                let settings = Settings {
                    reserve_frames,
                    ..settings()
                };
                come_back(settings.clone(), decorrelators, sound(), 20.0);
                come_back(settings, decorrelators, moving(), 15.0);
            }
        }
    }

    /// Two objects that change places in two signals, at no start of a frame, and
    /// silence.
    fn moving() -> [Vec<Vec<f32>>; 2] {
        let [mut objects, _] = sound();
        objects.push(vec![0.0; FRAMES * FRAME]);
        let signal = |signal: usize| -> Vec<f32> {
            let of = |n: usize| objects[(n / 5300 + signal) % 2][n];
            (0..FRAMES * FRAME).map(of).collect()
        };
        [vec![signal(0), signal(1)], objects]
    }

    fn come_back(
        settings: Settings,
        decorrelators: usize,
        [signals, objects]: [Vec<Vec<f32>>; 2],
        least: f64,
    ) {
        let most = 1500;
        let (share, constant) = (settings.frame_bytes, settings.reserve_frames == 0);
        let mut encoder = Parametric::with_decorrelators(settings, most, decorrelators).unwrap();
        let (mut raw, mut decoded) = (Vec::new(), vec![vec![0.0; FRAME - MATRIX_LEAD]; 2]);
        let mut frames = Vec::new();
        let mut reserve = encoder.reserve.clone();
        for frame in 0..FRAMES {
            let full_band = part(&signals, frame);
            let input = Signals {
                full_band: &full_band,
                lfe: Some(full_band[0]),
            };
            let expected = frame % 5 == 0;
            assert_eq!(encoder.next_is_independent(), expected);
            let (two, three) = (updates(2), updates(3));
            let written = encoder
                .frame(&input, &part(&objects, frame), &two, &three, &mut raw)
                .unwrap();
            assert_eq!(written.is_some(), frame >= 2);
            // The bits set aside are by what frames of either kind wanted until then.
            let set_aside = encoder.waiting.back().unwrap().reserve();
            assert_eq!(set_aside, reserve.next(expected));
            if let Some(independent) = written {
                reserve.learn(independent, encoder.fitter.wanted());
            }
            for (all, decoded) in decoded.iter_mut().zip(encoder.decoded()) {
                all.extend(decoded);
            }
            frames.extend(written.map(|on| (on, raw.len(), encoder.matrices().clone())));
        }
        while let Some(independent) = encoder.flush(&mut raw) {
            frames.push((independent, raw.len(), encoder.matrices().clone()));
        }
        assert_eq!(frames.len(), FRAMES);
        let mut rows = frames.iter().flat_map(|(_, _, m)| m.rows());
        assert!(rows.any(|row| row.in_time));
        let input = Signals {
            full_band: &part(&signals, 0),
            lfe: Some(&signals[0][..FRAME]),
        };
        let late = encoder.frame(
            &input,
            &part(&objects, 0),
            &updates(2),
            &updates(3),
            &mut raw,
        );
        assert_eq!(late.unwrap_err().0, "a frame after the end of the stream");
        let mut upmix = Upmix::with_decorrelators(2, 3, decorrelators);
        let mut heard = vec![Vec::<f32>::new(); 3];
        let silent = Matrices::silent(2, 3).with_decorrelators(decorrelators);
        let late = std::iter::once(&silent).chain(frames.iter().map(|(_, _, m)| m));
        for (frame, matrices) in late.take(FRAMES).enumerate() {
            let made = upmix.frame(&part(&decoded, frame), matrices);
            heard.iter_mut().zip(made).for_each(|(h, m)| h.extend(m));
        }
        let mut sent = 0;
        for (frame, (independent, bytes, matrices)) in frames.iter().enumerate() {
            assert_eq!(*independent, frame % 5 == 0);
            // Over a channel of the rate no frame is late.
            sent += *bytes;
            assert!(sent <= (frame + 1) * share);
            assert!(!constant || *bytes == share);
            let before = (!independent).then(|| &frames[frame - 1].2);
            assert!(matrices.bits(before) <= most);
        }
        for (heard, object) in heard.iter().zip(&objects) {
            let delay = OUTPUT_DELAY as usize;
            let (mut energy, mut error) = (0.0, 0.0);
            for n in 3 * FRAME..FRAMES * FRAME - delay {
                energy += f64::from(object[n]).powi(2);
                error += f64::from(heard[n + delay] - object[n]).powi(2);
            }
            let ratio = 10.0 * (energy / error).log10();
            assert!(ratio > least || energy == 0.0, "{ratio} dB");
        }
    }

    /// Over a crossover each object is about as loud as it was, whichever signals
    /// it was in and whenever it sounds: what it is made of is not what it was.
    #[test]
    fn objects_have_their_energies_over_a_crossover() {
        const FRAMES: usize = 40;
        let mut sources = [1, 2, 3].map(Noise::new);
        let mut objects = vec![Vec::new(); 3];
        for n in 0..FRAMES * FRAME {
            // One and the other half as loud, in turn, and one all the time.
            let turn = n / 9000 % 2;
            let levels = [[1.0, 0.25][turn], [0.25, 1.0][turn], 0.5];
            for ((object, source), level) in objects.iter_mut().zip(&mut sources).zip(levels) {
                object.push((level * source.next()) as f32 / 8.0);
            }
        }
        let mix = |a: usize, b: usize, by: f32| -> Vec<f32> {
            let both = objects[a].iter().zip(&objects[b]);
            both.map(|(a, b)| a + by * b).collect()
        };
        // The first two share a signal, and the third is in both.
        let signals = vec![mix(0, 1, 1.0), mix(2, 0, 0.0)];
        let extension = Extension::above(9_000);
        for decorrelators in [0, MAX_DECORRELATORS] {
            let settings = Settings {
                extension: Some(extension),
                ..settings()
            };
            let mut encoder =
                Parametric::with_decorrelators(settings, 3000, decorrelators).unwrap();
            let mut played = Played::new(extension, decorrelators);
            let mut raw = Vec::new();
            let mut matrices = Vec::new();
            let mut coded = Vec::new();
            for frame in 0..FRAMES {
                let full_band = part(&signals, frame);
                let input = Signals {
                    full_band: &full_band,
                    lfe: Some(full_band[0]),
                };
                let objects = part(&objects, frame);
                let written = encoder
                    .frame(&input, &objects, &updates(2), &updates(3), &mut raw)
                    .unwrap();
                let decoded = encoder.decoded().take(2).map(<[f32]>::to_vec);
                let (_, intervals) = encoder.intervals().unwrap();
                coded.push((
                    decoded.collect::<Vec<_>>(),
                    intervals.cloned().collect::<Vec<_>>(),
                ));
                matrices.extend(written.map(|_| encoder.matrices().clone()));
            }
            let mut made = vec![Vec::new(); 3];
            for (frame, matrices) in matrices.iter().enumerate() {
                let said = &coded[frame].1;
                let later = &coded[frame + 1].0;
                if frame == 0 {
                    played.frame(&coded[0].0, None, None);
                }
                let out = played.frame(later, Some(said), Some(matrices));
                made.iter_mut()
                    .zip(out)
                    .for_each(|(made, out)| made.extend(out));
            }
            // All above the crossover, and the band it is in: each is in its signal
            // as it was, not the other way round.
            for band in [10, 11] {
                for (object, signal) in [(0, 0), (1, 0), (2, 1)] {
                    let gains = matrices
                        .iter()
                        .map(|m| m.objects[object].gain(signal, band));
                    let mean = gains.sum::<f64>() / matrices.len() as f64;
                    assert!(mean > 0.3, "{decorrelators}: {object} in {band}: {mean}");
                }
            }
            // What a decoder makes is later than the objects, and begin with
            // its second frame.
            let late = OUTPUT_DELAY - FRAME;
            for turn in 2..8 {
                for (index, (made, object)) in made.iter().zip(&objects).enumerate() {
                    let slots =
                        (9000 * turn + 1500 + late) / SLOT..(9000 * (turn + 1) - 500 + late) / SLOT;
                    let mut bank = Analysis::default();
                    let from = slots.start * SLOT - late;
                    let object = object[from..][..slots.len() * SLOT].as_chunks::<SLOT>().0;
                    let energy = |slot: &Slot| -> f64 {
                        slot[26..60].iter().map(|x| x.0 * x.0 + x.1 * x.1).sum()
                    };
                    let there: f64 = object.iter().map(|pcm| energy(&bank.slot(pcm))).sum();
                    let made: f64 = made[slots].iter().map(energy).sum();
                    let off = 10.0 * (made / there).log10();
                    let quiet = index < 2 && index != turn % 2;
                    // Of one so far under another in its signal little is found.
                    let wanted = if quiet { -13.0..=3.0 } else { -1.0..=1.0 };
                    assert!(
                        wanted.contains(&off),
                        "{decorrelators}: object {index} in {turn}: {off} dB"
                    );
                }
            }
        }
    }

    /// What a decoder does with a stream of two signals, by its parts.
    struct Played {
        late: Vec<Vec<f32>>,
        banks: Vec<Analysis>,
        extenders: Vec<Extender>,
        upmix: Upmix,
    }

    impl Played {
        fn new(extension: Extension, decorrelators: usize) -> Self {
            Self {
                late: vec![vec![0.0; 352]; 2],
                banks: vec![Analysis::default(); 2],
                extenders: vec![Extender::new(&extension.groups()); 2],
                upmix: Upmix::with_decorrelators(2, 3, decorrelators),
            }
        }

        fn frame(
            &mut self,
            decoded: &[Vec<f32>],
            said: Option<&Vec<Interval>>,
            matrices: Option<&Matrices>,
        ) -> Vec<Vec<Slot>> {
            let scaled = |by: f64| move |slot: Slot| slot.map(|(re, im)| (by * re, by * im));
            let mut slots = vec![Vec::new(); 2];
            for (signal, (slots, late)) in slots.iter_mut().zip(&mut self.late).enumerate() {
                late.extend(&decoded[signal]);
                let coded = late.drain(..FRAME).collect::<Vec<_>>();
                let bank = &mut self.banks[signal];
                let coded = coded.as_chunks::<SLOT>().0.iter().map(|pcm| bank.slot(pcm));
                let coded: Vec<Slot> = coded.map(scaled(32768.0)).collect();
                let said = said.map(|said| &said[signal]);
                self.extenders[signal].frame(&coded, said, slots);
                slots
                    .iter_mut()
                    .for_each(|slot| *slot = scaled(1.0 / 32768.0)(*slot));
            }
            let Some(matrices) = matrices else {
                return Vec::new();
            };
            let slots: Vec<&[Slot]> = slots.iter().map(|slots| &slots[..]).collect();
            let made = self.upmix.subbands(&slots, matrices).iter();
            let mut banks = vec![Analysis::default(); 3];
            let of = |(made, bank): (&Vec<f32>, &mut Analysis)| -> Vec<Slot> {
                made.as_chunks::<SLOT>()
                    .0
                    .iter()
                    .map(|pcm| bank.slot(pcm))
                    .collect()
            };
            made.zip(&mut banks).map(of).collect()
        }
    }

    /// The bits given for matrices are kept to: too few for any are refused, and
    /// just enough are what silence takes.
    #[test]
    fn a_budget_no_matrices_fit_in_is_refused() {
        let least = Matrices::header_bits(2, 3, 0);
        let refused = Parametric::new(settings(), least - 1).unwrap_err();
        assert!(
            refused.0.contains(&format!("{least} at least")),
            "{refused:?}"
        );
        let refused = Parametric::with_decorrelators(settings(), 1500, 4).unwrap_err();
        assert_eq!(refused.0, "4 decorrelators; there are 3 at most");
        // More than there is room for are as many as there is.
        let encoder = Parametric::new(settings(), usize::MAX).unwrap();
        assert_eq!(encoder.reserve.most, encoder.encoder.most_reserve());
        let mut encoder = Parametric::new(settings(), least).unwrap();
        let [signals, objects] = sound();
        let mut raw = Vec::new();
        for frame in 0..FRAMES {
            let full_band = part(&signals, frame);
            let input = Signals {
                full_band: &full_band,
                lfe: Some(full_band[0]),
            };
            let (two, three) = (updates(2), updates(3));
            encoder
                .frame(&input, &part(&objects, frame), &two, &three, &mut raw)
                .unwrap();
            assert_eq!(encoder.matrices().bits(None), least);
        }
    }

    /// What is refused leaves the encoder as it was.
    #[test]
    fn a_refused_frame_changes_nothing() {
        let [signals, objects] = sound();
        let mut kept = Parametric::new(settings(), 1500).unwrap();
        let mut tried = kept.clone();
        let (two, three) = (updates(2), updates(3));
        for frame in 0..5 {
            let full_band = part(&signals, frame);
            let input = Signals {
                full_band: &full_band,
                lfe: Some(full_band[0]),
            };
            let objects = part(&objects, frame);
            let [mut a, mut b] = [Vec::new(), Vec::new()];
            assert!(
                tried
                    .frame(&input, &objects, &three, &three, &mut b)
                    .is_err()
            );
            let written = kept.frame(&input, &objects, &two, &three, &mut a).unwrap();
            let again = tried.frame(&input, &objects, &two, &three, &mut b).unwrap();
            assert_eq!((written, a), (again, b));
        }
    }

    /// Digital silence, at the start or on the way, leaves what comes after it
    /// with the matrices it has without: as many rows, or nearly.
    #[test]
    fn what_comes_after_silence_has_its_matrices() {
        let rows = |silent: std::ops::Range<usize>| -> Vec<usize> {
            let [mut signals, mut objects] = sound();
            for sound in signals.iter_mut().chain(&mut objects) {
                sound[silent.start * FRAME..silent.end * FRAME].fill(0.0);
            }
            let mut encoder = Parametric::new(settings(), 1500).unwrap();
            let mut raw = Vec::new();
            let mut rows = Vec::new();
            let count = |encoder: &Parametric| {
                let objects = encoder.matrices().objects.iter();
                objects.flat_map(|object| &object.rows).flatten().count()
            };
            for frame in 0..FRAMES {
                let full_band = part(&signals, frame);
                let input = Signals {
                    full_band: &full_band,
                    lfe: Some(full_band[0]),
                };
                let (two, three) = (updates(2), updates(3));
                let written = encoder
                    .frame(&input, &part(&objects, frame), &two, &three, &mut raw)
                    .unwrap();
                rows.extend(written.map(|_| count(&encoder)));
            }
            rows
        };
        assert!(rows(0..0).iter().all(|&rows| rows >= 4));
        for silent in [0..1, 0..3, 2..5] {
            let after = &rows(silent.clone())[silent.end..];
            assert!(after.iter().all(|&rows| rows >= 4), "{silent:?}: {after:?}");
        }
    }

    #[test]
    fn the_reserve_follows_what_frames_want() {
        let mut reserve = Reserve {
            least: 50,
            most: 2000,
            wanted: Default::default(),
        };
        assert_eq!(reserve.next(false), 2000, "nothing is known yet");
        reserve.learn(false, 800);
        assert_eq!(reserve.next(false), 800 + 50 + BANDS);
        assert_eq!(reserve.next(true), 2000, "nor of independent frames");
        reserve.learn(true, 400);
        assert_eq!(reserve.next(true), 800 + 50 + BANDS, "no less than others");
        // Silence is not learnt from, however long.
        for _ in 0..2 * REMEMBERED {
            reserve.learn(false, 50);
        }
        assert_eq!(reserve.next(false), 800 + 50 + BANDS);
        for _ in 0..REMEMBERED {
            reserve.learn(false, 160);
        }
        assert_eq!(reserve.next(false), 170 + BANDS);
        assert_eq!(reserve.next(true), 425 + BANDS);
        // Wanted at once, not a little more each time.
        reserve.learn(false, 5000);
        assert_eq!(reserve.next(false), 2000);
    }
}
