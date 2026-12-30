//! The dialogue level of a programme, measured before it is coded or beside that: a
//! stream says it from its first frame on, so what is made before it is known waits.
//!
//! The programme is rendered as `harlettizer ac3 --eac3` does, to 7.1 on the room's cube
//! and folded to 5.1, and measured by BS.1770 where a voice is in the centre
//! channel ([docs/speech.md](../../../../docs/speech.md)), or all of it where next to
//! none is.

use super::{FRAME, Master, go_on};
use crate::ac3::fold_sample;
use crate::lane::{Lane, Stage};
use hz_analysis::ChannelWeight;
use hz_analysis::speech::{Analysis, DialogueMeter};
use hz_core::{Error, Result};
use hz_programme::Part;
use hz_programme::follow::Following;
use hz_render::fold::{FoldMode, RENDERED, presentation_matrix};
use hz_render::{Keyframe, Layout, Mixdown};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The share of a programme that has to have a voice for its level to be that of the
/// voices. Less is as likely something that the gate takes for one.
const ENOUGH: f64 = 0.05;

/// What was measured, in LKFS.
#[derive(Clone, Copy, Debug)]
pub(super) struct Level {
    pub whole: f64,
    /// Of the voices alone, where there are enough of them, and the share of the
    /// programme that they are in.
    pub voices: Option<(f64, f64)>,
}

impl Level {
    /// The nearest to it that a stream can say. Silence is as quiet as that goes.
    pub fn stated(&self) -> f64 {
        let level = self.voices.map_or(self.whole, |(level, _)| level);
        level.clamp(-31.75, 0.0)
    }

    pub fn report(&self) -> String {
        let lkfs = crate::iamf::lkfs;
        match self.voices {
            Some((level, share)) => format!(
                "{} where there is a voice, {:.0}% of the programme; {} all of it",
                lkfs(level),
                100.0 * share,
                lkfs(self.whole)
            ),
            None => format!("{}, with next to no voice in it", lkfs(self.whole)),
        }
    }
}

/// A master that is to be measured, with a reader of its own for its samples.
pub(super) struct Measure {
    master: Master,
    /// Has it on `rendered`, which `fold` makes `folded` of.
    following: Following,
    rendered: Layout,
    folded: Layout,
    fold: [[f64; RENDERED]; RENDERED],
}

impl Measure {
    pub fn new(master: &Master, elements: &[Part], lfe: Option<usize>) -> Result<Self> {
        let path = &master.source.files()[0];
        let rendered = Layout::surround_7_1();
        let folded = Layout::surround_5_1();
        let fold = presentation_matrix(&folded, FoldMode::default())
            .map_err(|e| Error::unsupported(path, e.to_string()))?
            .expect("5.1 is not 7.1");
        let mut following = Following::new(Mixdown::new(&rendered)?);
        if let Some(channel) = lfe {
            let speaker = rendered.index_of("LFE1").expect("7.1 has an LFE");
            following.mixdown().speaker(channel, speaker);
        }
        for part in elements {
            match part {
                Part::Lfe { .. } => {}
                Part::Bed {
                    channel,
                    name,
                    position,
                } => {
                    let label = hz_core::speakers::by_master_name(name).map_or(*name, |s| s.label);
                    let mixdown = following.mixdown();
                    if let Some(speaker) = rendered.index_of(label) {
                        mixdown.speaker(*channel, speaker);
                    } else {
                        let index = mixdown.object(*channel);
                        let still = Keyframe {
                            position: *position,
                            ..Keyframe::default()
                        };
                        mixdown.update(index, &still);
                    }
                }
                Part::Object { channel, keyframes } => following.object(*channel, keyframes),
            }
        }
        Ok(Self {
            master: master.again()?,
            following,
            rendered,
            folded,
            fold,
        })
    }

    /// Measure every frame, `each` being told how many are done after each.
    pub fn run(self, mut each: impl FnMut(u64) -> Result<()>) -> Result<Level> {
        let Self {
            mut master,
            mut following,
            rendered,
            folded,
            fold,
        } = self;
        let labels: Vec<&str> = folded.speakers.iter().map(AsRef::as_ref).collect();
        let weights: Vec<_> = labels
            .iter()
            .map(|label| ChannelWeight::for_speaker_label(label))
            .collect();
        let analysis = Analysis::for_labels(&labels);
        let mut meter = DialogueMeter::new(master.source.sample_rate(), &weights, analysis);
        let mut samples = Vec::new();
        let mut mixed = vec![0f64; FRAME * rendered.channels()];
        let mut surround = vec![0f32; FRAME * folded.channels()];
        let mut frames = 0;
        // The 400 ms that BS.1770 measures at once.
        let block = u64::from(master.source.sample_rate()) * 2 / 5;
        let mut short = Vec::new();
        while master.read < master.total {
            let at = master.read;
            master.frame(&mut samples)?;
            let count = (master.read - at) as usize;
            mixed.fill(0.0);
            let into = &mut mixed[..count * rendered.channels()];
            following.render(&samples, master.stride, count, at, into);
            // What is over full scale is so for the encoder too.
            let into = surround.chunks_exact_mut(folded.channels());
            for (mixed, out) in mixed.chunks_exact(rendered.channels()).zip(into) {
                let channels: [f64; 6] = fold_sample(mixed, &fold);
                out.iter_mut()
                    .zip(channels)
                    .for_each(|(y, x)| *y = x as f32);
            }
            let surround = &surround[..count * folded.channels()];
            meter.push(surround);
            if master.total < block {
                short.extend_from_slice(surround);
            }
            frames += 1;
            each(frames)?;
        }
        // There is no level of less than a block. That of so little is what it has when
        // it goes on over and over.
        let mut pushed = master.total;
        while !short.is_empty() && pushed < 2 * block {
            meter.push(&short);
            pushed += master.total;
        }
        meter.flush();
        let share = meter.dialogue_fraction();
        let voices = meter.dialogue();
        let enough = share >= ENOUGH && voices.is_finite();
        Ok(Level {
            whole: meter.integrated(),
            voices: enough.then_some((voices, share)),
        })
    }
}

/// Measures a master while it is coded.
pub(super) struct Measuring {
    lane: Lane<Beside>,
    frames: Arc<AtomicU64>,
    off: Arc<AtomicBool>,
}

struct Beside {
    /// The stream it is measured for.
    out: PathBuf,
    frames: Arc<AtomicU64>,
    off: Arc<AtomicBool>,
}

impl Stage for Beside {
    type In = Measure;
    type Out = Result<Level>;

    fn run(&mut self, measure: Measure) -> Result<Level> {
        measure.run(|frames| {
            self.frames.store(frames, Ordering::Relaxed);
            match self.off.load(Ordering::Relaxed) {
                true => Err(Error::refused(&self.out, "given up")),
                false => go_on(&self.out),
            }
        })
    }
}

impl Measuring {
    /// On a thread of its own; where none can be started, it is all done here and now.
    pub fn new(measure: Measure, out: &Path) -> Self {
        let (frames, off) = (Arc::<AtomicU64>::default(), Arc::<AtomicBool>::default());
        let stage = Beside {
            out: out.to_path_buf(),
            frames: frames.clone(),
            off: off.clone(),
        };
        let mut lane = Lane::new(stage, "ac4-level", true);
        lane.send(measure);
        Self { lane, frames, off }
    }

    /// Frames measured so far.
    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }

    /// The level, if it is there.
    pub fn ready(&mut self) -> Option<Result<Level>> {
        self.lane.try_recv()
    }

    /// The level, waited for.
    pub fn wait(&mut self) -> Result<Level> {
        self.lane.recv()
    }
}

impl Drop for Measuring {
    /// Nobody waits for a level of an encode that was given up.
    fn drop(&mut self) {
        self.off.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use hz_programme::parts_of;
    use hz_programme::source::Source;

    fn level_of(input: &Path) -> Level {
        let source = Source::open(input, None).unwrap();
        let total = source.frames();
        let parts = parts_of(input, &source).unwrap();
        let master = Master::new(source, Vec::new(), total);
        let measure = || Measure::new(&master, &parts, None).unwrap();
        let mut frames = 0;
        let level = measure().run(|done| {
            frames = done;
            Ok(())
        });
        assert_eq!(frames, total.div_ceil(FRAME as u64));
        let level = level.unwrap();
        let mut beside = Measuring::new(measure(), input);
        let other = beside.wait().unwrap();
        assert_eq!(beside.frames(), frames);
        assert_eq!((other.whole, other.voices), (level.whole, level.voices));
        level
    }

    /// A tone of 151 Hz in the centre, 21.1 dB under full scale in the mean square,
    /// which the weighting takes little of; and no voice.
    #[test]
    fn a_tone_in_the_centre_has_its_level() {
        let dir = fixtures::scratch("ac4", "level");
        let input = fixtures::master_on(&dir, 3 * 48_000 + 100, &[("C", 2)], 0);
        let level = level_of(&input);
        assert!((level.whole + 21.8).abs() < 0.8, "{level:?}");
        assert!(level.voices.is_none(), "{level:?}");
        assert_eq!(level.stated(), level.whole);
    }

    /// A tone too short for a block to be measured is as loud as a longer one.
    #[test]
    fn next_to_nothing_has_its_level_too() {
        for samples in [1500, 14_000, 19_199] {
            let dir = fixtures::scratch("ac4", &format!("level-{samples}"));
            let input = fixtures::master_on(&dir, samples, &[("C", 2)], 0);
            let level = level_of(&input);
            assert!((level.whole + 21.8).abs() < 1.5, "{samples}: {level:?}");
        }
    }

    #[test]
    fn what_is_stated_is_that_of_the_voices_and_can_be_said() {
        let of = |whole, voices| Level { whole, voices }.stated();
        assert_eq!(of(-18.0, Some((-27.0, 0.4))), -27.0);
        assert_eq!(of(-18.0, None), -18.0);
        assert_eq!(of(f64::NEG_INFINITY, None), -31.75);
        assert_eq!(of(-40.0, None), -31.75);
        assert_eq!(of(2.0, None), 0.0);
    }
}
