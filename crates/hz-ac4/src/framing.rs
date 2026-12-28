//! How a frame is cut into transform blocks, and those into groups:
//! `asf_transform_info()` and `asf_psy_info()`, TS 103 190-1 §4.3.6.1 and
//! §4.3.6.2.
//!
//! A frame is one block of 2048 lines, or two halves of 1024 samples, each cut
//! into blocks of one length: 1024, 512, 256 or 128. Table 187 permits every
//! pair. Blocks that follow each other and have one length may share their
//! scale factors, as a group.

use crate::asf_tables::{
    SFB_OFFSET_128, SFB_OFFSET_256, SFB_OFFSET_512, SFB_OFFSET_1024, SFB_OFFSET_2048,
};
use crate::mdct::LINES;
use hz_core::bits::BitWriter;
use std::ops::Range;

/// The length of a block, as `transf_length` has it: 128 lines and doubles of
/// it. [`Size::LONG`] is what `get_transf_length()` gives for a whole frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Size(u8);

impl Size {
    pub const COUNT: usize = 5;
    pub const LONG: Self = Self(4);
    pub const SHORTEST: Self = Self(0);
    pub const HALF: [Self; 4] = [Self(0), Self(1), Self(2), Self(3)];
    pub const ALL: [Self; Self::COUNT] = [Self(0), Self(1), Self(2), Self(3), Self(4)];

    pub fn index(self) -> usize {
        usize::from(self.0)
    }

    pub fn lines(self) -> usize {
        128 << self.0
    }

    /// Where a line of a long block is among those of one of this size.
    pub fn within(self, line: usize) -> usize {
        line >> (Self::LONG.0 - self.0)
    }

    fn offsets(self) -> &'static [u16] {
        match self.0 {
            0 => &SFB_OFFSET_128,
            1 => &SFB_OFFSET_256,
            2 => &SFB_OFFSET_512,
            3 => &SFB_OFFSET_1024,
            _ => &SFB_OFFSET_2048,
        }
    }

    /// `num_sfb`, table B.1.
    pub fn bands(self) -> usize {
        self.offsets().len() - 1
    }

    pub fn band(self, band: usize) -> Range<usize> {
        let offsets = self.offsets();
        usize::from(offsets[band])..usize::from(offsets[band + 1])
    }

    /// `n_msfb_bits`, table 106.
    fn limit_bits(self) -> u32 {
        [4, 5, 6, 6, 6][self.index()]
    }

    /// `n_sect_bits`, pseudocode 6.
    pub fn length_bits(self) -> u32 {
        if self.0 <= 2 { 3 } else { 5 }
    }
}

/// The most blocks of a frame.
pub(crate) const MOST_BLOCKS: usize = 16;

/// The most bits of `sf_info()`: sixteen blocks, or eight and four.
pub(crate) const MOST_INFO_BITS: usize = 24;

/// The most bands of all groups of a frame: sixteen of the shortest blocks.
pub(crate) const MOST_CELLS: usize = MOST_BLOCKS * (SFB_OFFSET_128.len() - 1);

/// The blocks of a frame: the length of those in each half, or one long one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Framing([Size; 2]);

impl Framing {
    pub const LONG: Self = Self([Size::LONG; 2]);

    pub fn halves(first: Size, second: Size) -> Self {
        debug_assert!(first < Size::LONG && second < Size::LONG);
        Self([first, second])
    }

    pub fn is_long(self) -> bool {
        self.0[0] == Size::LONG
    }

    pub fn first(self) -> Size {
        self.0[0]
    }

    pub fn last(self) -> Size {
        self.0[1]
    }

    /// The length of each block, and its first sample from the start of the
    /// frame's first.
    pub fn blocks(self) -> impl Iterator<Item = (Size, usize)> + Clone {
        let halves = if self.is_long() { 1 } else { 2 };
        (0..halves).flat_map(move |half| {
            let size = self.0[half];
            let count = (LINES / 2 / size.lines()).max(1);
            (0..count).map(move |block| (size, half * LINES / 2 + block * size.lines()))
        })
    }

    pub fn count(self) -> usize {
        self.blocks().count()
    }

    /// `b_different_framing`: the halves state their own `max_sfb`, and no
    /// group goes from one to the other.
    fn different(self) -> bool {
        self.0[0] != self.0[1]
    }
}

/// The lines of one band in all blocks of a group, which have one scale factor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Cell {
    /// Where its lines start among those of the frame, in the order of the
    /// stream: group by group, band by band, block by block.
    pub start: u16,
    pub band: u8,
    pub group: u8,
    /// Lines of all blocks.
    pub lines: u16,
}

impl Cell {
    pub fn range(&self) -> Range<usize> {
        let start = usize::from(self.start);
        start..start + usize::from(self.lines)
    }
}

/// Blocks that share their scale factors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Group {
    pub size: Size,
    /// Which half says how many of its bands are sent, of those that say so.
    pub half: usize,
    first_block: usize,
    blocks: usize,
    /// Its first line, block by block.
    start: usize,
    first_cell: usize,
}

impl Group {
    pub fn blocks(&self) -> Range<usize> {
        self.first_block..self.first_block + self.blocks
    }

    pub fn cells(&self) -> Range<usize> {
        self.first_cell..self.first_cell + self.size.bands()
    }
}

/// The blocks and groups of a frame, and the bands of each.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    framing: Framing,
    groups: [Group; MOST_BLOCKS],
    group_count: usize,
    cells: [Cell; MOST_CELLS],
    cell_count: usize,
}

impl Layout {
    pub fn long() -> Self {
        let none = Group {
            size: Size::LONG,
            half: 0,
            first_block: 0,
            blocks: 0,
            start: 0,
            first_cell: 0,
        };
        let mut layout = Self {
            framing: Framing::LONG,
            groups: [none; MOST_BLOCKS],
            group_count: 0,
            cells: [Cell::default(); MOST_CELLS],
            cell_count: 0,
        };
        layout.set(Size::LONG, Framing::LONG, 0);
        layout
    }

    /// Lay out a frame, after one that ends in a block of the length `before`.
    /// Bit `n` of `joined` has block `n + 1` go with the one before, which it can
    /// if they have one length and that one is not the first behind a shorter
    /// one: not every decoder reads such a group right (docs/ac4-notes.md).
    /// Where it cannot the bit is not looked at.
    pub fn set(&mut self, before: Size, framing: Framing, joined: u16) {
        self.framing = framing;
        self.group_count = 0;
        // The block before, and whether another may go with it.
        let (mut last, mut open) = (before, false);
        for (block, (size, at)) in framing.blocks().enumerate() {
            let half = usize::from(framing.different() && at >= LINES / 2);
            if open && last == size && joined >> (block - 1) & 1 == 1 {
                self.groups[self.group_count - 1].blocks += 1;
            } else {
                self.groups[self.group_count] = Group {
                    size,
                    half,
                    first_block: block,
                    blocks: 1,
                    start: at,
                    first_cell: 0,
                };
                self.group_count += 1;
                open = last >= size;
            }
            last = size;
        }
        self.cell_count = 0;
        let mut start = 0;
        for (index, group) in self.groups[..self.group_count].iter_mut().enumerate() {
            group.first_cell = self.cell_count;
            for band in 0..group.size.bands() {
                let lines = group.size.band(band).len() * group.blocks;
                self.cells[self.cell_count] = Cell {
                    start: start as u16,
                    band: band as u8,
                    group: index as u8,
                    lines: lines as u16,
                };
                self.cell_count += 1;
                start += lines;
            }
        }
        debug_assert_eq!(start, LINES);
    }

    pub fn groups(&self) -> &[Group] {
        &self.groups[..self.group_count]
    }

    pub fn cells(&self) -> &[Cell] {
        &self.cells[..self.cell_count]
    }

    /// Each block of a cell: its number, its first line among those of the
    /// frame block by block, which of its own lines the cell has, and where these
    /// are in the order of the stream (pseudocode 25).
    pub fn places(
        &self,
        cell: usize,
    ) -> impl Iterator<Item = (usize, usize, Range<usize>, usize)> + '_ {
        let cell = self.cells[cell];
        let group = &self.groups[usize::from(cell.group)];
        let lines = group.size.band(usize::from(cell.band));
        group.blocks().enumerate().map(move |(n, block)| {
            let at = usize::from(cell.start) + n * lines.len();
            let first = group.start + n * group.size.lines();
            (block, first, lines.clone(), at)
        })
    }

    /// Bits of `asf_transform_info()` and `asf_psy_info()`.
    pub fn info_bits(&self) -> usize {
        let limit = |size: Size| size.limit_bits() as usize;
        let Framing([first, second]) = self.framing;
        if self.framing.is_long() {
            return 1 + limit(first);
        }
        let blocks = self.framing.count();
        if self.framing.different() {
            1 + 4 + limit(first) + limit(second) + blocks - 2
        } else {
            1 + 4 + limit(first) + blocks - 1
        }
    }

    /// `sf_info()`, with `max_sfb` of each half that states one.
    pub fn write_info(&self, limits: [usize; 2], out: &mut BitWriter) {
        let Framing(sizes) = self.framing;
        out.put_bit(self.framing.is_long()); // b_long_frame
        if self.framing.is_long() {
            out.put(sizes[0].limit_bits(), limits[0] as u32); // max_sfb[0]
            return;
        }
        for size in sizes {
            out.put(2, size.index() as u32); // transf_length
        }
        let different = self.framing.different();
        for half in 0..1 + usize::from(different) {
            out.put(sizes[half].limit_bits(), limits[half] as u32); // max_sfb
        }
        for (index, group) in self.groups().iter().enumerate() {
            let next = self.groups().get(index + 1);
            for _ in 1..group.blocks {
                out.put(1, 1); // scale_factor_grouping_bit
            }
            // Pseudocode 3 puts the one between unequal halves in itself.
            if next.is_some_and(|next| next.size == group.size) {
                out.put(1, 0);
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use hz_core::bits_read::BitReader;

    /// Every pair of halves, and the long block.
    pub fn framings() -> impl Iterator<Item = Framing> {
        let halves = Size::HALF
            .into_iter()
            .flat_map(|first| Size::HALF.map(|second| Framing::halves(first, second)));
        std::iter::once(Framing::LONG).chain(halves)
    }

    #[test]
    fn the_bands_cover_every_line_in_fours() {
        assert_eq!(
            Size::ALL.map(Size::bands),
            [14, 20, 36, 49, 63],
            "table B.1"
        );
        for size in Size::ALL {
            assert_eq!(size.band(0).start, 0);
            assert_eq!(size.band(size.bands() - 1).end, size.lines());
            assert!(size.bands() < 1 << size.limit_bits());
            for band in 0..size.bands() {
                // Codebooks take two or four lines at a time.
                let lines = size.band(band).len();
                assert!(lines > 0 && lines % 4 == 0);
            }
        }
    }

    #[test]
    fn every_line_has_one_place() {
        let mut layout = Layout::long();
        for framing in framings() {
            for joined in [0, 0b0101_1101_1011_0110, u16::MAX] {
                layout.set(Size::LONG, framing, joined);
                let mut seen = [false; LINES];
                for cell in 0..layout.cells().len() {
                    let range = layout.cells()[cell].range();
                    let mut next = range.start;
                    for (_, first, lines, at) in layout.places(cell) {
                        assert_eq!(at, next);
                        next += lines.len();
                        for line in lines {
                            assert!(!std::mem::replace(&mut seen[first + line], true));
                        }
                    }
                    assert_eq!(next, range.end);
                }
                assert!(seen.iter().all(|&seen| seen));
            }
        }
    }

    /// How many blocks each group has, all told to go together.
    fn grouped(before: usize, first: usize, second: usize) -> Vec<usize> {
        let mut layout = Layout::long();
        let framing = Framing::halves(Size::ALL[first], Size::ALL[second]);
        layout.set(Size::ALL[before], framing, u16::MAX);
        layout.groups().iter().map(|g| g.blocks().len()).collect()
    }

    /// The first block behind a shorter one is a group of its own, and those
    /// after it may go together.
    #[test]
    fn no_group_of_several_starts_behind_a_shorter_block() {
        // In the frame: 128 lines before 256, before 512 and before 1024.
        assert_eq!(grouped(4, 0, 1), [8, 1, 3]);
        assert_eq!(grouped(4, 0, 2), [8, 1, 1]);
        assert_eq!(grouped(4, 0, 3), [8, 1]);
        // Behind a longer one there is no such thing.
        assert_eq!(grouped(4, 1, 0), [4, 8]);
        // By the last block of the frame before.
        assert_eq!(grouped(0, 1, 1), [1, 7]);
        assert_eq!(grouped(1, 1, 1), [8]);
        assert_eq!(grouped(0, 2, 0), [1, 1, 8]);
        assert_eq!(grouped(0, 0, 0), [16]);
        assert_eq!(grouped(1, 2, 3), [1, 1, 1]);
    }

    /// What tables 37 and 38 and pseudocodes 2 to 5 make of the bits: the
    /// length, the blocks and `max_sfb` of each group.
    pub fn read_info(reader: &mut BitReader) -> Vec<(usize, usize, usize)> {
        let mut get = |bits: u32| reader.get(bits).unwrap() as usize;
        let limit_bits = |transf_length: usize| [4, 5, 6, 6][transf_length];
        if get(1) == 1 {
            return vec![(2048, 1, get(6))];
        }
        let lengths = [get(2), get(2)];
        let different = lengths[0] != lengths[1];
        let mut limits = [get(limit_bits(lengths[0])); 2];
        if different {
            limits[1] = get(limit_bits(lengths[1]));
        }
        // Table 109.
        let bits = [[15, 10, 8, 7], [10, 7, 4, 3], [8, 4, 3, 1], [7, 3, 1, 1]];
        let bits = bits[lengths[0]][lengths[1]];
        let mut grouping: Vec<usize> = (0..bits).map(|_| get(1)).collect();
        let first = 1 << (3 - lengths[0]);
        let mut windows = bits + 1;
        if different {
            grouping.insert(first - 1, 0);
            windows += 1;
        }
        let mut groups: Vec<(usize, usize, usize)> = Vec::new();
        for window in 0..windows {
            if window > 0 && grouping[window - 1] == 1 {
                groups.last_mut().unwrap().1 += 1;
            } else {
                let half = usize::from(window >= first);
                groups.push((128 << lengths[half], 1, limits[half]));
            }
        }
        groups
    }

    #[test]
    fn a_reader_finds_the_groups() {
        let mut layout = Layout::long();
        for framing in framings() {
            for joined in [0, 0b0101_1101_1011_0110, u16::MAX] {
                layout.set(Size::LONG, framing, joined);
                let limits = [framing.first().bands(), framing.last().bands() - 3];
                let mut out = BitWriter::new();
                layout.write_info(limits, &mut out);
                let length = out.bit_position();
                assert_eq!(length, layout.info_bits(), "{framing:?}");
                assert!(length <= MOST_INFO_BITS);
                let bytes = out.padded();
                let mut reader = BitReader::at_bit(&bytes, 0);
                let read = read_info(&mut reader);
                let written: Vec<_> = layout
                    .groups()
                    .iter()
                    .map(|g| (g.size.lines(), g.blocks().len(), limits[g.half]))
                    .collect();
                assert_eq!(read, written, "{framing:?} {joined:b}");
            }
        }
    }
}
