//! `sf_data()` of a frame of one signal, TS 103 190-1 §4.2.7.3 and §4.2.8: quantised
//! lines in sections of one codebook each, then the scale factors.
//!
//! Which codebook covers which bands is chosen for the fewest bits, exactly:
//! [`Block::plan`]. There is no noise fill.

use crate::asf_tables::*;
use crate::framing::{Group, Layout, MOST_CELLS, Size};
use crate::huffman::{self, Codeword};
use crate::mdct::LINES;
use hz_core::bits::{BitWriter, Packed};

/// The largest quantised line, §5.1.3.1 NOTE 1.
pub(crate) const MAX_LINE: u16 = 8191;

/// The furthest apart two scale factors that follow each other can be: table
/// A.1 has 121 differences around 60.
pub(crate) const MAX_STEP: i32 = 60;

const BOOK_BITS: usize = 4;

/// One of the codebooks 1 to 11, with what annex A says of each: how many
/// lines a word codes (table A.14), whether their signs are apart (table A.15)
/// and the `cb_mod` and `cb_off` that index it.
struct Book {
    words: &'static [Codeword],
    /// Bits of each word and of the signs that follow it.
    costs: &'static [u8],
    dimension: usize,
    values: usize,
    offset: i32,
}

/// The largest magnitude of codebook 11, beyond which an extension follows.
const ESCAPE: u16 = 16;

/// The length of each word, and of the signs after it if they are apart.
const fn costs<const N: usize>(words: &[Codeword; N], values: usize, signs: bool) -> [u8; N] {
    let mut costs = [0; N];
    let mut index = 0;
    while index < N {
        costs[index] = words[index].0;
        let mut rest = index;
        while signs && rest > 0 {
            if rest % values > 0 {
                costs[index] += 1;
            }
            rest /= values;
        }
        index += 1;
    }
    costs
}

macro_rules! book {
    ($words:ident, $dimension:expr, $values:expr, $offset:expr) => {
        Book {
            words: &$words,
            costs: {
                const COSTS: [u8; $words.len()] = costs(&$words, $values, $offset == 0);
                &COSTS
            },
            dimension: $dimension,
            values: $values,
            offset: $offset,
        }
    };
}

/// Codebook `n` is `BOOKS[n - 1]`. Every signed one has an offset.
static BOOKS: [Book; 11] = [
    book!(ASF_HCB_1, 4, 3, 1),
    book!(ASF_HCB_2, 4, 3, 1),
    book!(ASF_HCB_3, 4, 3, 0),
    book!(ASF_HCB_4, 4, 3, 0),
    book!(ASF_HCB_5, 2, 9, 4),
    book!(ASF_HCB_6, 2, 9, 4),
    book!(ASF_HCB_7, 2, 8, 0),
    book!(ASF_HCB_8, 2, 8, 0),
    book!(ASF_HCB_9, 2, 13, 0),
    book!(ASF_HCB_10, 2, 13, 0),
    book!(ASF_HCB_11, 2, 17, 0),
];

/// Bits of a band with each codebook, by its number. One that does not hold the
/// band has [`NOT_HELD`], as 0 has unless all lines are nought. What is past the
/// last codebook has that too.
pub(crate) type Weights = [i16; 16];

/// Far more than any band takes with codebook 11: 256 lines of 21 bits and half
/// a word of 13 each.
const NOT_HELD: i16 = 30_000;

/// Codebooks 5 to 11, from the second place on: the last half of [`Weights`]
/// were it four places on.
type OfPairs = [i16; 8];
const PAIRS_FROM: usize = 4;

/// For magnitudes up to 1, by the four lines in base 3: codebooks 1 to 11.
static OF_ONES: [Weights; 81] = {
    let mut all = [[0; 16]; 81];
    let mut index = 0;
    while index < 81 {
        let quad = [index / 27, index / 9 % 3, index / 3 % 3, index % 3];
        let mut book = 1;
        while book <= 11 {
            all[index][book] = if book < 5 {
                BOOKS[book - 1].word_bits(&[
                    quad[0] as i32 - 1,
                    quad[1] as i32 - 1,
                    quad[2] as i32 - 1,
                    quad[3] as i32 - 1,
                ])
            } else {
                BOOKS[book - 1].word_bits(&[quad[0] as i32 - 1, quad[1] as i32 - 1])
                    + BOOKS[book - 1].word_bits(&[quad[2] as i32 - 1, quad[3] as i32 - 1])
            };
            book += 1;
        }
        index += 1;
    }
    all
};

/// For magnitudes up to 4, by the two lines in base 9.
static OF_FEW: [OfPairs; 81] = {
    let mut all = [[0; 8]; 81];
    let mut index = 0;
    while index < 81 {
        let pair = [index as i32 / 9 - 4, index as i32 % 9 - 4];
        let mut book = 5;
        while book <= 11 {
            all[index][book - PAIRS_FROM] = BOOKS[book - 1].word_bits(&pair);
            book += 1;
        }
        index += 1;
    }
    all
};

/// For any, by the two magnitudes in base 17: from codebook 7 on, whose words
/// have the signs apart. A codebook that does not hold the two has 0.
static OF_MANY: [OfPairs; 289] = {
    let mut all = [[0; 8]; 289];
    let mut index = 0;
    while index < 289 {
        let pair = [index as i32 / 17, index as i32 % 17];
        let mut book = 7;
        while book <= 11 {
            let values = BOOKS[book - 1].values as i32;
            if pair[0] < values && pair[1] < values {
                all[index][book - PAIRS_FROM] = BOOKS[book - 1].word_bits(&pair);
            }
            book += 1;
        }
        index += 1;
    }
    all
};

/// Bits of a band with every codebook at once, whose largest magnitude is given.
pub(crate) fn weights(lines: &[i16], peak: u16) -> Weights {
    let mut all = [0; 16];
    if peak == 0 {
        // A word that says four times nought, for each four.
        all = OF_ONES[40].map(|bits| bits * (lines.len() / 4) as i16);
        all[12..].fill(NOT_HELD);
        return all;
    }
    if peak == 1 {
        for quad in lines.chunks_exact(4) {
            let index = quad.iter().fold(0, |index, &x| 3 * index + i32::from(x));
            for (sum, bits) in all.iter_mut().zip(&OF_ONES[(index + 40) as usize]) {
                *sum += bits;
            }
        }
        all[0] = NOT_HELD;
        all[12..].fill(NOT_HELD);
        return all;
    }
    let mut pairs: OfPairs = [0; 8];
    if peak <= 4 {
        for pair in lines.chunks_exact(2) {
            let index = 9 * i32::from(pair[0]) + i32::from(pair[1]) + 40;
            for (sum, bits) in pairs.iter_mut().zip(&OF_FEW[index as usize]) {
                *sum += bits;
            }
        }
    } else {
        for pair in lines.chunks_exact(2) {
            let [a, b] = [0, 1].map(|n: usize| usize::from(pair[n].unsigned_abs().min(ESCAPE)));
            for (sum, bits) in pairs.iter_mut().zip(&OF_MANY[17 * a + b]) {
                *sum += bits;
            }
        }
    }
    all[PAIRS_FROM + 1..12].copy_from_slice(&pairs[1..]);
    if peak == 2 {
        (all[3], all[4]) = (BOOKS[2].cost(lines), BOOKS[3].cost(lines));
    }
    if peak >= ESCAPE {
        let extensions = lines.iter().map(|line| line.unsigned_abs());
        all[11] += extensions.map(extension_bits).sum::<u32>() as i16;
    }
    all[..first_book(peak)].fill(NOT_HELD);
    all[12..].fill(NOT_HELD);
    all
}

impl Book {
    /// Bits of the word for these lines, and of the signs after it.
    const fn word_bits(&self, lines: &[i32]) -> i16 {
        let (mut index, mut n) = (0, 0);
        while n < lines.len() {
            let value = if self.offset > 0 {
                lines[n] + self.offset
            } else {
                lines[n].abs()
            };
            index = index * self.values + value as usize;
            n += 1;
        }
        self.costs[index] as i16
    }

    fn signed(&self) -> bool {
        self.offset > 0
    }

    /// The index of the word for these lines: pseudocode 19 the other way.
    #[inline(always)]
    fn index(&self, lines: &[i16]) -> usize {
        lines.iter().fold(0, |index, &line| {
            let value = if self.signed() {
                i32::from(line) + self.offset
            } else {
                i32::from(line.unsigned_abs().min(ESCAPE))
            };
            index * self.values + value as usize
        })
    }

    /// Bits of a band, whose largest magnitude the codebook has to hold.
    fn cost(&self, lines: &[i16]) -> i16 {
        // The number of lines is a constant in each, which unrolls the index.
        let words: i16 = match self.dimension {
            4 => lines
                .chunks_exact(4)
                .map(|quad| i16::from(self.costs[self.index(quad)]))
                .sum(),
            _ => lines
                .chunks_exact(2)
                .map(|pair| i16::from(self.costs[self.index(pair)]))
                .sum(),
        };
        if self.values <= usize::from(ESCAPE) {
            return words;
        }
        let extensions = lines.iter().map(|line| line.unsigned_abs());
        words + extensions.map(extension_bits).sum::<u32>() as i16
    }

    fn write(&self, lines: &[i16], out: &mut Packed) {
        for group in lines.chunks_exact(self.dimension) {
            let (mut length, mut word) = self.words[self.index(group)];
            if !self.signed() {
                // A bit for each line that is not nought. A word has 15 at most.
                for &line in group {
                    let there = u8::from(line != 0);
                    length += there;
                    word = word << there | u32::from(line < 0);
                }
            }
            out.put(length.into(), word);
            if self.values > usize::from(ESCAPE) {
                for &line in group {
                    write_extension(line.unsigned_abs(), out);
                }
            }
        }
    }
}

/// The first codebook that holds a magnitude; so does every later one.
fn first_book(peak: u16) -> usize {
    match peak {
        0..=1 => 1,
        2 => 3,
        3..=4 => 5,
        5..=7 => 7,
        8..=12 => 9,
        _ => 11,
    }
}

/// Bits of `ext_code`, for a magnitude that codebook 11 does not hold itself.
#[inline(always)]
fn extension_bits(magnitude: u16) -> u32 {
    if magnitude < ESCAPE {
        return 0;
    }
    2 * (magnitude.ilog2() - 4) + 5
}

/// `ext_code`, pseudocode 20: in unary how many bits over four follow, then
/// those under the leading one.
fn write_extension(magnitude: u16, out: &mut Packed) {
    if magnitude < ESCAPE {
        return;
    }
    let bits = magnitude.ilog2();
    let more = bits - 4;
    let unary = ((1 << more) - 1) << 1;
    let rest = u32::from(magnitude) - (1 << bits);
    out.put(more + 1 + bits, unary << bits | rest);
}

/// Bits of `sect_cb` and `sect_len_incr` for a section of so many bands, whose
/// length is said in fields of `length_bits` (table 39).
fn section_bits(bands: usize, length_bits: u32) -> u32 {
    BOOK_BITS as u32 + length_bits * (1 + escapes(bands, length_bits) as u32)
}

/// How many times the length field is at its largest, `sect_esc_val`.
fn escapes(bands: usize, length_bits: u32) -> usize {
    (bands - 1) / ((1 << length_bits) - 1)
}

/// The most bands of a group.
const MOST_BANDS: usize = SFB_OFFSET_2048.len() - 1;

/// The cells `from..to`, of one group, with one codebook; 0 for lines that are all nought.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Section {
    book: u8,
    from: u8,
    to: u8,
}

/// The quantised lines of a frame of one signal, and how they are to be written.
#[derive(Debug, Clone)]
pub(crate) struct Block {
    pub layout: Layout,
    /// In the order of the stream.
    pub lines: Box<[i16; LINES]>,
    /// The largest magnitude of each cell.
    pub peaks: [u16; MOST_CELLS],
    /// Said only of the cells that have a line: the others have no gain.
    pub scale_factors: [u8; MOST_CELLS],
    /// What [`weights`] says of each cell.
    pub weights: [Weights; MOST_CELLS],
    /// `max_sfb` of each half that states one: every band from there on is
    /// nought. Set by [`Self::plan`], as what follows.
    limits: [usize; 2],
    sections: [Section; MOST_CELLS],
    section_count: usize,
}

impl Block {
    pub fn new() -> Self {
        Self {
            layout: Layout::long(),
            lines: vec![0; LINES].try_into().expect("as many as asked for"),
            peaks: [0; MOST_CELLS],
            scale_factors: [0; MOST_CELLS],
            weights: [[0; 16]; MOST_CELLS],
            limits: [0; 2],
            sections: [Section::default(); MOST_CELLS],
            section_count: 0,
        }
    }

    /// Whether any line is not nought.
    pub fn active(&self) -> bool {
        self.limits[0].max(self.limits[1]) > 0
    }

    /// `max_sfb[0]`, all that an LFE has of `sf_info()`.
    pub fn limit(&self) -> usize {
        self.limits[0]
    }

    /// `sf_info()`.
    pub fn write_info(&self, out: &mut BitWriter) {
        self.layout.write_info(self.limits, out);
    }

    /// The cells that are sent: of each group, those under its `max_sfb`.
    fn sent(&self) -> impl Iterator<Item = usize> + Clone + '_ {
        let groups = self.layout.groups().iter();
        groups.flat_map(|group| self.sent_of(group))
    }

    fn sent_of(&self, group: &Group) -> std::ops::Range<usize> {
        let first = group.cells().start;
        first..first + self.limits[group.half]
    }

    /// [`Self::arrange`], of the lines as they are.
    pub fn plan(&mut self) -> usize {
        for (index, cell) in self.layout.cells().iter().enumerate() {
            self.weights[index] = weights(&self.lines[cell.range()], self.peaks[index]);
        }
        self.arrange()
    }

    /// Choose the sections that take the fewest bits, and give the number of
    /// bits that [`Self::write`] will then write. The lines are not looked at,
    /// only what is said of each cell.
    pub fn arrange(&mut self) -> usize {
        self.limits = [0; 2];
        for group in self.layout.groups() {
            let cells = group.cells();
            let bands = cells.clone().rposition(|cell| self.peaks[cell] > 0);
            let limit = &mut self.limits[group.half];
            *limit = (*limit).max(bands.map_or(0, |band| band + 1));
        }
        self.section_count = 0;
        let mut bits = 0;
        for index in 0..self.layout.groups().len() {
            let group = self.layout.groups()[index];
            bits += self.plan_sections(self.sent_of(&group), group.size);
        }
        // The reference scale factor, and that there is no noise fill.
        (bits + self.scale_factor_bits() + 8 + 1) as usize
    }

    fn scale_factor_bits(&self) -> u32 {
        self.differences()
            .map(|difference| u32::from(ASF_HCB_SCALEFAC[difference].0))
            .sum()
    }

    /// Indices into table A.1, of each cell with a line but the first.
    fn differences(&self) -> impl Iterator<Item = usize> {
        let mut last = None;
        self.sent().filter_map(move |cell| {
            if self.peaks[cell] == 0 {
                return None;
            }
            let now = i32::from(self.scale_factors[cell]);
            let before = last.replace(now)?;
            Some((now - before + MAX_STEP) as usize)
        })
    }

    /// Add the sections of the cells of a group that are sent, and give their
    /// bits.
    ///
    /// The fewest bits for the bands up to each one, whatever comes after: the
    /// last section starts somewhere, and what is before it is a shorter
    /// question already answered.
    fn plan_sections(&mut self, cells: std::ops::Range<usize>, size: Size) -> u32 {
        let (first, bands, length_bits) = (cells.start, cells.len(), size.length_bits());
        /// Of every codebook at once, after a band.
        #[derive(Clone, Copy)]
        struct Open {
            /// Where the best section that is still open started.
            from: [i16; 16],
            /// Bits up to there and of the lines since, over the fewest that all
            /// before the band takes.
            over: [i16; 16],
        }
        let mut open = [Open {
            from: [0; 16],
            over: [0; 16],
        }; MOST_BANDS];
        let mut best = [0i32; MOST_BANDS + 1];
        // Of the bands where it cannot be told from what is open.
        let mut last = [None; MOST_BANDS];
        let weights = &self.weights[first..first + bands];
        let header = section_bits(1, length_bits) as i16;
        // From so many bands on the length field needs an escape.
        let long = 1 << length_bits;
        let mut now = Open {
            from: [0; 16],
            over: [0; 16],
        };
        for (band, weights) in weights.iter().enumerate() {
            let mut fewest = i16::MAX;
            for book in 0..16 {
                // Going on from an earlier start, or starting here. What a
                // codebook does not hold is so many bits that it starts again
                // after it.
                let over = now.over[book];
                let from = now.from[book];
                now.from[book] = if over < 0 { from } else { band as i16 };
                let over = over.min(0) + weights[book];
                now.over[book] = over;
                fewest = fewest.min(over);
            }
            open[band] = now;
            let to = band + 1;
            let mut all = best[band] + i32::from(fewest + header);
            let furthest = |now: &Open| now.from.iter().fold(i16::MAX, |least, &x| least.min(x));
            if to >= long && to - furthest(&now) as usize >= long {
                // Not all have the same length field.
                all = i32::MAX;
                for book in (0..=BOOKS.len()).filter(|&book| weights[book] < NOT_HELD) {
                    let mut take = |from: usize, bits: i32| {
                        let bits = bits + section_bits(to - from, length_bits) as i32;
                        if bits < all {
                            all = bits;
                            last[band] = Some((book, from));
                        }
                    };
                    let from = now.from[book] as usize;
                    take(from, best[band] + i32::from(now.over[book]));
                    // That start is the best but for the length field. Once it is
                    // so far back that the field needs an escape, a later start
                    // may win by not needing one.
                    if escapes(to - from, length_bits) > 0 {
                        let mut bits = 0;
                        for from in (from + 1..to).rev() {
                            bits += i32::from(self.weights[first + from][book]);
                            take(from, best[from] + bits);
                        }
                    }
                }
            }
            best[to] = all;
            let less = (all - best[band]) as i16;
            now.over.iter_mut().for_each(|over| *over -= less);
        }
        let before = self.section_count;
        let mut to = bands;
        while to > 0 {
            let (book, from) = last[to - 1].unwrap_or_else(|| {
                // The first of those with the fewest bits.
                let Open { from, over } = &open[to - 1];
                let few = |least: usize, book| {
                    if over[book] < over[least] {
                        book
                    } else {
                        least
                    }
                };
                let book = (0..over.len()).fold(0, few);
                (book, from[book] as usize)
            });
            self.sections[self.section_count] = Section {
                book: book as u8,
                from: (first + from) as u8,
                to: (first + to) as u8,
            };
            self.section_count += 1;
            to = from;
        }
        self.sections[before..self.section_count].reverse();
        best[bands] as u32
    }

    /// `sf_data(ASF)`, as planned.
    pub fn write(&self, out: &mut BitWriter) {
        let sections = &self.sections[..self.section_count];
        // asf_section_data()
        for section in sections {
            out.put(BOOK_BITS as u32, u32::from(section.book));
            let cell = self.layout.cells()[usize::from(section.from)];
            let bits = self.layout.groups()[usize::from(cell.group)]
                .size
                .length_bits();
            let escape = (1 << bits) - 1;
            let bands = usize::from(section.to - section.from);
            for _ in 0..escapes(bands, bits) {
                out.put(bits, escape as u32);
            }
            out.put(bits, ((bands - 1) % escape) as u32);
        }
        // asf_spectral_data()
        out.pack(|out| {
            for section in sections.iter().filter(|section| section.book > 0) {
                for cell in section.from..section.to {
                    let content = &self.lines[self.layout.cells()[usize::from(cell)].range()];
                    BOOKS[usize::from(section.book) - 1].write(content, out);
                }
            }
        });
        // asf_scalefac_data(). The first band with a line has the reference.
        let first = self.sent().find(|&cell| self.peaks[cell] > 0);
        out.put(
            8,
            first.map_or(0, |cell| u32::from(self.scale_factors[cell])),
        );
        for difference in self.differences() {
            huffman::put(&ASF_HCB_SCALEFAC, difference, out);
        }
        // asf_snf_data(): §5.1.4.2 once has the flag the wrong way round;
        // table 42 and §4.3.6.6.1 agree that 0 is "nothing follows".
        out.put(1, 0); // b_snf_data_exists
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::framing::Framing;
    use crate::framing::tests::{framings, read_info};
    use crate::testing::Noise;
    use hz_core::bits_read::BitReader;

    /// The index of the next word, a bit at a time.
    fn word(book: &[Codeword], reader: &mut BitReader) -> usize {
        let (mut length, mut bits) = (0, 0);
        loop {
            bits = bits << 1 | reader.get(1).unwrap();
            length += 1;
            if let Some(index) = book.iter().position(|&w| w == (length, bits)) {
                return index;
            }
        }
    }

    /// Tables 39 to 42 and pseudocodes 4 and 19 to 21, as a decoder goes through
    /// them, for groups of a length, a number of blocks and a `max_sfb` each:
    /// the lines in the order of [`Block`], and the scale factor of each cell
    /// that has one.
    pub fn read(
        groups: &[(usize, usize, usize)],
        reader: &mut BitReader,
    ) -> (Vec<i16>, Vec<Option<i32>>) {
        let mut books = Vec::new();
        let mut places = Vec::new();
        let mut start = 0;
        for &(length, blocks, limit) in groups {
            let size = Size::ALL.into_iter().find(|s| s.lines() == length).unwrap();
            let bits = if length <= 512 { 3 } else { 5 };
            let mut of_group = Vec::new();
            while of_group.len() < limit {
                let book = reader.get(4).unwrap() as usize;
                assert!(book <= 11);
                let mut length = 1;
                loop {
                    let increment = reader.get(bits).unwrap() as usize;
                    length += increment;
                    if increment != (1 << bits) - 1 {
                        break;
                    }
                }
                of_group.extend(std::iter::repeat_n(book, length));
            }
            assert_eq!(of_group.len(), limit);
            of_group.resize(size.bands(), 0);
            books.extend(of_group);
            for band in 0..size.bands() {
                let lines = size.band(band).len() * blocks;
                places.push(start..start + lines);
                start += lines;
            }
        }
        let mut quantised = vec![0i16; LINES];
        for (cell, &book) in books.iter().enumerate().filter(|(_, book)| **book > 0) {
            let table = &BOOKS[book - 1];
            let (dimension, modulus) = match book {
                1..=4 => (4, 3),
                5..=6 => (2, 9),
                7..=8 => (2, 8),
                9..=10 => (2, 13),
                _ => (2, 17),
            };
            let offset = match book {
                1..=2 => 1,
                5..=6 => 4,
                _ => 0,
            };
            for group in quantised[places[cell].clone()].chunks_mut(dimension) {
                let mut index = word(table.words, reader);
                for line in group.iter_mut().rev() {
                    *line = (index % modulus) as i16 - offset;
                    index /= modulus;
                }
                let mut negative = vec![false; dimension];
                for (line, negative) in group.iter().zip(&mut negative) {
                    if offset == 0 && *line != 0 {
                        *negative = reader.get(1).unwrap() == 1;
                    }
                }
                for line in group.iter_mut().filter(|l| book == 11 && **l == 16) {
                    let mut more = 0;
                    while reader.get(1).unwrap() == 1 {
                        more += 1;
                    }
                    *line = (1 << (more + 4)) + reader.get(more + 4).unwrap() as i16;
                }
                for (line, negative) in group.iter_mut().zip(negative) {
                    if negative {
                        *line = -*line;
                    }
                }
            }
        }
        let mut scale_factor = reader.get(8).unwrap() as i32;
        let mut scale_factors = vec![None; places.len()];
        for (cell, place) in places.into_iter().enumerate() {
            if quantised[place].iter().any(|&line| line != 0) {
                if scale_factors.iter().any(Option::is_some) {
                    scale_factor += word(&ASF_HCB_SCALEFAC, reader) as i32 - 60;
                }
                scale_factors[cell] = Some(scale_factor);
            }
        }
        assert_eq!(reader.get(1).unwrap(), 0, "noise fill");
        (quantised, scale_factors)
    }

    fn block(framing: Framing, joined: u16, content: impl Fn(usize) -> i16) -> Block {
        let mut block = Block::new();
        block
            .layout
            .set(crate::framing::Size::LONG, framing, joined);
        for (n, line) in block.lines.iter_mut().enumerate() {
            *line = content(n);
        }
        for (cell, peak) in block.layout.cells().iter().zip(&mut block.peaks) {
            let lines = block.lines[cell.range()].iter();
            *peak = lines.map(|line| line.unsigned_abs()).max().unwrap();
        }
        block
    }

    fn long(content: impl Fn(usize) -> i16) -> Block {
        block(Framing::LONG, 0, content)
    }

    /// Lines of about the size that each cell draws for itself.
    fn random(source: &mut Noise, framing: Framing, largest: f64) -> Block {
        let joined = (source.next() * 32768.0) as i16 as u16;
        let mut layout = Layout::long();
        layout.set(crate::framing::Size::LONG, framing, joined);
        let content: Vec<i16> = layout
            .cells()
            .iter()
            .flat_map(|cell| {
                let size = (source.next().abs() * (largest + 1.0).log2()).exp2() - 1.0;
                cell.range()
                    .map(|_| (source.next() * size).round() as i16)
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut block = block(framing, joined, |n| content[n]);
        for slot in &mut block.scale_factors {
            *slot = (130.0 + source.next() * 30.0) as u8;
        }
        block
    }

    fn assert_read_back(block: &mut Block) {
        let bits = block.plan();
        let mut out = BitWriter::new();
        block.write_info(&mut out);
        assert_eq!(out.bit_position(), block.layout.info_bits());
        block.write(&mut out);
        assert_eq!(
            out.bit_position(),
            bits + block.layout.info_bits(),
            "as announced"
        );
        let bytes = out.padded();
        let mut reader = BitReader::at_bit(&bytes, 0);
        let groups = read_info(&mut reader);
        let (quantised, scale_factors) = read(&groups, &mut reader);
        assert_eq!(quantised[..], block.lines[..]);
        for (cell, read) in scale_factors.iter().enumerate() {
            let written = (block.peaks[cell] > 0).then_some(i32::from(block.scale_factors[cell]));
            assert_eq!(*read, written, "{cell}");
        }
    }

    #[test]
    fn what_is_written_is_read_back() {
        let mut source = Noise::new(5);
        for largest in [0.0, 1.0, 2.0, 4.0, 7.0, 12.0, 15.0, 17.0, 300.0, 8191.0] {
            for framing in framings() {
                assert_read_back(&mut random(&mut source, framing, largest));
            }
        }
    }

    #[test]
    fn every_magnitude_has_a_code_of_either_sign() {
        for start in (0..=MAX_LINE as i16).step_by(LINES) {
            for sign in [1, -1] {
                assert_read_back(&mut long(|n| {
                    sign * (start + n as i16).min(MAX_LINE as i16)
                }));
            }
        }
    }

    #[test]
    fn a_silent_block_is_the_reference_and_a_flag() {
        for framing in framings() {
            let mut block = block(framing, 0, |_| 0);
            assert_eq!((block.plan(), block.active()), (9, false));
        }
    }

    /// Every way to cut the bands of a group into sections, the slow way.
    fn fewest_bits(block: &Block, group: &Group) -> u32 {
        let mut best = vec![0];
        let cells = block.sent_of(group);
        for to in 1..=cells.len() {
            let bits = (0..=BOOKS.len()).filter_map(|book| {
                let mut bits = 0;
                let mut fewest = None;
                for from in (0..to).rev() {
                    let cell = cells.start + from;
                    let peak = block.peaks[cell];
                    let holds = match book {
                        0 => peak == 0,
                        11 => true,
                        _ if BOOKS[book - 1].signed() => i32::from(peak) <= BOOKS[book - 1].offset,
                        _ => usize::from(peak) < BOOKS[book - 1].values,
                    };
                    if !holds {
                        break;
                    }
                    if book > 0 {
                        let range = block.layout.cells()[cell].range();
                        bits += BOOKS[book - 1].cost(&block.lines[range]) as u32;
                    }
                    let all = best[from] + bits + section_bits(to - from, group.size.length_bits());
                    fewest = Some(fewest.map_or(all, |fewest: u32| fewest.min(all)));
                }
                fewest
            });
            best.push(bits.min().unwrap());
        }
        best[cells.len()]
    }

    /// Which sections are taken of those with the fewest bits, a codebook and a band
    /// after the other: the first codebook, from its start that is best but for the
    /// length field, the latest of two alike.
    fn first_sections(block: &Block, group: &Group) -> Vec<Section> {
        let cells = block.sent_of(group);
        let length_bits = group.size.length_bits();
        let cost = |band: usize, book: usize| {
            let cell = cells.start + band;
            let lines = &block.lines[block.layout.cells()[cell].range()];
            match (block.peaks[cell], book) {
                (0, 0) => Some(0),
                (_, 0) => None,
                (peak, _) if book < first_book(peak) => None,
                _ => Some(BOOKS[book - 1].cost(lines) as u32),
            }
        };
        let mut best = vec![0];
        let mut last = Vec::new();
        let mut open = [None; BOOKS.len() + 1];
        for band in 0..cells.len() {
            let to = band + 1;
            let mut fewest: Option<(u32, Section)> = None;
            for (book, open) in open.iter_mut().enumerate() {
                let Some(more) = cost(band, book) else {
                    *open = None;
                    continue;
                };
                let going = open.filter(|&(_, bits)| bits < best[band]);
                let (start, bits) = going.unwrap_or((band, best[band]));
                *open = Some((start, bits + more));
                let mut take = |from: usize, bits: u32| {
                    let bits = bits + section_bits(to - from, length_bits);
                    if fewest.is_none_or(|(fewest, _)| bits < fewest) {
                        let [from, to] = [from, to].map(|band| (cells.start + band) as u8);
                        let book = book as u8;
                        fewest = Some((bits, Section { book, from, to }));
                    }
                };
                take(start, bits + more);
                if escapes(to - start, length_bits) > 0 {
                    let mut bits = 0;
                    for from in (start + 1..to).rev() {
                        bits += cost(from, book).expect("held since the start");
                        take(from, best[from] + bits);
                    }
                }
            }
            let (bits, section) = fewest.expect("the last codebook holds all");
            best.push(bits);
            last.push(section);
        }
        let mut sections = Vec::new();
        let mut to = cells.len();
        while to > 0 {
            sections.push(last[to - 1]);
            to = usize::from(last[to - 1].from) - cells.start;
        }
        sections.reverse();
        sections
    }

    /// No others take fewer bits, and of those that take as many they are the first:
    /// what is written hangs on which.
    fn assert_no_fewer(block: &mut Block) {
        block.plan();
        block.section_count = 0;
        for group in block.layout.clone().groups() {
            let before = block.section_count;
            let bits = block.plan_sections(block.sent_of(group), group.size);
            assert_eq!(bits, fewest_bits(block, group));
            let sections = &block.sections[before..block.section_count];
            assert_eq!(sections, first_sections(block, group));
        }
    }

    #[test]
    fn no_other_sections_take_fewer_bits() {
        let mut source = Noise::new(6);
        for round in 0..12 {
            for framing in framings() {
                let largest = [1.0, 3.0, 20.0, 400.0][round % 4];
                assert_no_fewer(&mut random(&mut source, framing, largest));
            }
        }
        // Long runs of one kind, where the length field escapes.
        let shortest = Framing::halves(Size::SHORTEST, Size::SHORTEST);
        for framing in [Framing::LONG, shortest] {
            let cells = block(framing, u16::MAX, |_| 0).layout;
            for (quiet, loud) in [(0, 1), (1, 1), (1, 2), (2, 9)] {
                for border in [0, 1, 6, 7, 8, 13, 30, 31, 32, 33, 61, 62] {
                    let border = border.min(cells.cells().len() - 1);
                    let first = cells.cells()[border].range().start;
                    let content = |n| if n < first { quiet } else { loud };
                    assert_no_fewer(&mut block(framing, u16::MAX, content));
                }
            }
        }
    }

    #[test]
    fn a_long_section_escapes_its_length() {
        assert_eq!(
            [1, 31, 32, 62, 63].map(|bands| section_bits(bands, 5)),
            [9, 9, 14, 14, 19],
            "table 39"
        );
        assert_eq!(
            [1, 7, 8, 14, 15].map(|bands| section_bits(bands, 3)),
            [7, 7, 10, 10, 13]
        );
        assert_eq!(
            [0, 15, 16, 31, 32, 8191].map(extension_bits),
            [0, 0, 5, 5, 7, 21]
        );
    }
}
