//! More objects than signals: the objects as they are, and the downmix they are
//! folded into.
//!
//! Everything goes by blocks on the clock of the metadata, which is that of the
//! matrices too: block `f` is the sound that frame `f`'s updates and gains move
//! across, [`METADATA_LEAD`] samples before the frame's own. The weights of
//! either fold go in a line through a block, as the gains do that undo them.

use super::updates::{self, Blocks};
use super::{
    Block, Direct, FRAME, Master, Told, Weighing, channel, independent, members, next_block,
};
use hz_ac4::oamd::Update;
use hz_ac4::{INPUT_LIMIT, METADATA_LEAD, SAMPLE_RATE};
use hz_core::Result;
use hz_programme::Part;
use hz_programme::fold::{Folder, Member};
use hz_programme::mix::Mixing;
use hz_render::Mode;
use std::collections::VecDeque;

const LEAD: usize = METADATA_LEAD as usize;

/// What the signals are held under. What they have over full scale is coded; it
/// is not in the objects.
const CEILING: f64 = INPUT_LIMIT as f64;

/// The objects of a stream, and the signals they are folded into.
pub struct Refolded {
    objects: Objects,
    /// Samples still to come before the master's first.
    early: usize,
    /// Each block with the LFE's samples and the objects' updates.
    folder: Folder<Beside>,
    positions: Blocks,
    lfe: bool,
    /// Blocks of objects made, and blocks folded.
    made: u64,
    folded: u64,
    /// The samples of blocks not yet in a frame: the objects', the signals',
    /// and the LFE's if there is one.
    samples: [Vec<Vec<f32>>; 3],
    /// Samples to leave out of them, from before the programme.
    before: usize,
    /// The updates of the objects and of the signals, of frames to come, each
    /// with [`Beside::latest`].
    updates: VecDeque<([Vec<Update>; 2], u32)>,
    /// Those of frames that are done with, to be used again.
    spent: Vec<[Vec<Update>; 2]>,
    /// That of the last frame given.
    latest: u32,
    /// The samples of a block that is done with, to be used again.
    spare: Vec<Vec<f32>>,
    /// What the second fold is told of a block's objects.
    told: Vec<Told>,
    /// How each signal is said to render.
    modes: Vec<Mode>,
    /// Each object's weights, and how each renders, at the end of the block folded last.
    from: (Vec<Vec<f64>>, Vec<Mode>),
}

#[derive(Default)]
struct Beside {
    lfe: Vec<Vec<f32>>,
    updates: Vec<Update>,
    /// [`updates::Moves::latest`], as far as this block.
    latest: u32,
    /// How each object renders.
    modes: Vec<Mode>,
}

enum Objects {
    /// The master's own elements.
    Direct(Box<Direct>),
    /// The elements they are folded into, each block with the master's samples.
    Folded {
        folder: Box<Folder<Vec<f32>>>,
        positions: Blocks,
        /// Blocks read.
        read: u64,
    },
}

/// The master's sample that is a block's first.
fn start_of(block: u64) -> i64 {
    (block * FRAME as u64) as i64 - LEAD as i64
}

impl Refolded {
    /// `parts` folded into `objects` if there are more, and those into
    /// `signals`.
    pub fn new(
        parts: Vec<Part>,
        (objects, signals): (usize, usize),
        dialnorm: f64,
        lfe: bool,
        weighing: &Weighing,
    ) -> Result<Self> {
        let mixing = Mixing {
            dialnorm,
            ..Mixing::default()
        };
        let rate = f64::from(SAMPLE_RATE);
        let made = if parts.len() > objects {
            Objects::Folded {
                folder: Box::new(Folder::new(
                    members(parts, weighing),
                    objects,
                    rate,
                    &mixing,
                )?),
                positions: Blocks::new(0),
                read: 0,
            }
        } else {
            Objects::Direct(Box::new(Direct::new(parts, lfe, Some(weighing))))
        };
        // Where each is comes with each block.
        let anywhere = |index| {
            let position = [0.0; 3];
            let pinned = false;
            (index, Member::Bed { position, pinned })
        };
        let given = (0..objects).map(anywhere).collect();
        Ok(Self {
            objects: made,
            early: LEAD,
            folder: Folder::new(given, signals, rate, &mixing)?,
            positions: Blocks::new(0),
            lfe,
            made: 0,
            folded: 0,
            samples: Default::default(),
            before: LEAD,
            updates: VecDeque::new(),
            spent: Vec::new(),
            latest: 0,
            spare: Vec::new(),
            told: Vec::new(),
            modes: vec![Mode::default(); signals],
            from: Default::default(),
        })
    }

    /// The next frame.
    pub fn frame(
        &mut self,
        master: &mut Master,
        lfe: Option<usize>,
        into: &mut Block,
    ) -> Result<()> {
        while self.samples[0]
            .first()
            .is_none_or(|kept| kept.len() < self.before + FRAME)
        {
            self.block(master, lfe)?;
        }
        let before = std::mem::take(&mut self.before);
        let [objects, signals, low] = &mut self.samples;
        let take = |kept: &mut Vec<f32>, into: &mut Vec<f32>| {
            into.clear();
            into.extend(kept.drain(..before + FRAME).skip(before));
        };
        let taken = [(objects, &mut into.objects), (signals, &mut into.signals)];
        for (kept, into) in taken {
            into.resize_with(kept.len(), Vec::new);
            kept.iter_mut().zip(into).for_each(|(k, i)| take(k, i));
        }
        for kept in low {
            take(kept, into.lfe.get_or_insert_default());
        }
        let updates = self.updates.pop_front();
        let (updates, latest) = updates.expect("those of a block a frame");
        let [objects, signals] = updates;
        self.spent.push([
            std::mem::replace(&mut into.updates, objects),
            std::mem::replace(&mut into.downmix_updates, signals),
        ]);
        self.latest = latest;
        Ok(())
    }

    /// Fold a block more, once those it looks ahead at are made.
    fn block(&mut self, master: &mut Master, lfe: Option<usize>) -> Result<()> {
        while !self.folder.ready() {
            self.make(master, lfe)?;
        }
        let start = start_of(self.folded);
        let mut block = next_block(&mut self.folder, CEILING, start, master.total)?;
        let mixed = &self.folder.mixer.mixed;
        let made = [block.signals(), mixed, &block.carry.lfe];
        for (kept, made) in self.samples.iter_mut().zip(made) {
            kept.resize_with(made.len(), Vec::new);
            for (kept, made) in kept.iter_mut().zip(made) {
                kept.extend_from_slice(made);
            }
        }
        self.render(&block);
        let places = self.folder.positions().iter().zip(&self.modes);
        let places = places.map(|(&position, &mode)| updates::object(position, mode, 0.0, 1.0));
        let independent = independent(self.folded);
        let [spent, mut signals] = self.spent.pop().unwrap_or_default();
        self.positions
            .frame(places, independent, self.lfe, &mut signals);
        let objects = std::mem::replace(&mut block.carry.updates, spent);
        self.updates
            .push_back(([objects, signals], block.carry.latest));
        self.folded += 1;
        self.folder.recycle(block);
        Ok(())
    }

    /// How each signal of `block`, folded last, renders: as the objects that sound in
    /// it, if they all render alike, and as any object otherwise. A block goes from what
    /// it was at its start to what it is at its end, in the weights and in how an object
    /// renders, and both are heard in it. A signal that none sounds in stays as it was.
    ///
    /// The fold does not keep those that render differently apart, as the one into
    /// objects does: there are few signals, and a decoder that makes the objects of
    /// them has how each renders.
    fn render(&mut self, block: &hz_programme::fold::Block<Beside>) {
        let Some(placed) = self.folder.placer.previous() else {
            return;
        };
        let (from, modes) = &mut self.from;
        for (signal, mode) in self.modes.iter_mut().enumerate() {
            let has = |weights: &[Vec<f64>], object: usize| {
                weights.get(object).is_some_and(|to| to[signal] != 0.0)
            };
            let sounds = |object: &usize| block.signals()[*object].iter().any(|&x| x != 0.0);
            let mut of = (0..block.signals().len())
                .filter(|&object| has(from, object) || has(&placed.weights, object))
                .filter(sounds)
                .flat_map(|object| [modes.get(object), block.carry.modes.get(object)])
                .flatten()
                .map(|&mode| updates::carried(mode));
            if let Some(first) = of.next() {
                *mode = match of.all(|other| other == first) {
                    true => first,
                    false => Mode::default(),
                };
            }
        }
        from.clone_from(&placed.weights);
        modes.clone_from(&block.carry.modes);
    }

    /// The next block of objects, into the fold.
    fn make(&mut self, master: &mut Master, lfe: Option<usize>) -> Result<()> {
        let mut block = self.folder.block();
        let Beside {
            lfe: low,
            updates,
            latest,
            modes,
        } = &mut block.carry;
        modes.clear();
        low.resize_with(usize::from(lfe.is_some()), Vec::new);
        let stride = master.stride;
        let mut low = |samples: &[f32]| {
            for (low, from) in low.iter_mut().zip(lfe) {
                low.clear();
                low.extend(channel(samples, stride, from));
            }
        };
        // What the second fold is told of each. An element of the first is a point,
        // and matters as any: how wide and how important its objects are is in how
        // they were folded.
        let told = &mut self.told;
        told.clear();
        match &mut self.objects {
            Objects::Direct(direct) => {
                master.frame_after(&mut self.early, &mut direct.samples)?;
                low(&direct.samples);
                let start = start_of(self.made);
                direct.signals(stride, start, &mut self.spare);
                direct.told(start + FRAME as i64 - 1, told, modes);
                let [now, next] = [0, 1].map(|n| independent(self.made + n));
                *updates = direct.moves.frame(now, next);
                *latest = direct.moves.latest;
            }
            Objects::Folded {
                folder,
                positions: said,
                read,
            } => {
                while !folder.ready() {
                    let mut block = folder.block();
                    master.frame_after(&mut self.early, &mut block.carry)?;
                    folder.read(block, start_of(*read), FRAME, |samples, n, channel| {
                        f64::from(samples[n * stride + channel])
                    });
                    *read += 1;
                }
                let block = next_block(folder, 1.0, start_of(self.made), master.total)?;
                low(&block.carry);
                folder.recycle(block);
                self.spare.clone_from(&folder.mixer.mixed);
                let positions = folder.positions();
                told.extend(positions.iter().map(|&position| Told {
                    position,
                    ..Told::default()
                }));
                modes.extend_from_slice(folder.modes());
                let objects = positions.iter().zip(folder.modes());
                let objects =
                    objects.map(|(&position, &mode)| updates::object(position, mode, 0.0, 1.0));
                said.frame(objects, independent(self.made), self.lfe, updates);
            }
        }
        self.made += 1;
        self.folder.give(block, &mut self.spare, told);
        Ok(())
    }

    /// What the folds came to, into the objects if there is one, and into the signals.
    #[cfg(test)]
    pub fn into_mixers(self) -> Vec<hz_programme::mix::Mixer> {
        let objects = match self.objects {
            Objects::Direct(_) => None,
            Objects::Folded { folder, .. } => Some(folder.mixer),
        };
        objects.into_iter().chain([self.folder.mixer]).collect()
    }

    /// Say what the folds came to.
    pub fn report(&self) {
        match &self.objects {
            Objects::Direct(_) => super::report_moves(self.latest),
            Objects::Folded { folder, .. } => {
                super::report("fold", folder.modes().len(), &folder.mixer, 1.0);
            }
        }
        let signals = self.folder.positions().len();
        super::report("downmix", signals, &self.folder.mixer, CEILING);
    }
}

#[cfg(test)]
mod tests {
    use super::super::parts_of;
    use super::*;
    use crate::fixtures;
    use hz_programme::source::Source;

    /// How far the objects' changes were taken is told of the frames that were
    /// given, not of those the fold looks ahead at.
    #[test]
    fn moves_are_told_of_as_far_as_the_frames_given() {
        let dir = fixtures::scratch("ac4", "fitted-moves");
        let input = fixtures::master_of_objects(&dir, 12 * FRAME, 7);
        let source = || Source::open(&input, None).unwrap();
        let elements = || -> Vec<Part> {
            let parts = parts_of(&input, &source()).unwrap().into_iter();
            parts.filter(|p| !matches!(p, Part::Lfe { .. })).collect()
        };
        let all = Weighing::of(&elements(), &source(), 12 * FRAME as u64);
        let mut refolded = Refolded::new(elements(), (7, 5), -31.0, false, &all).unwrap();
        let mut master = Master::new(source(), Vec::new(), 12 * FRAME as u64);
        let mut direct = Direct::new(elements(), false, Some(&all));
        let mut told = Vec::new();
        for frame in 0..10 {
            let mut block = Block::default();
            refolded.frame(&mut master, None, &mut block).unwrap();
            let updates = direct
                .moves
                .frame(independent(frame), independent(frame + 1));
            assert_eq!(block.updates, updates);
            assert_eq!(refolded.latest, direct.moves.latest, "frame {frame}");
            told.push(refolded.latest);
        }
        assert!(told[0] < told[9], "{told:?}");
    }
}
