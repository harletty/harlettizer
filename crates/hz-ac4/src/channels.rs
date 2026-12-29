//! The coded downmix: `var_channel_element()`, TS 103 190-2 §6.2.4.4, in
//! simple mode, each signal with blocks of its own.

use crate::asf::Block;
use crate::extension::Above;
use hz_core::bits::BitWriter;

/// The input of A-JOC that each full-band signal of the element is, in the
/// order they are written: pseudocode 14a of TS 103 190-2 §5.7.2.1, the other
/// way. With more than three, the last two of the element are the first inputs,
/// or the last three if their number is odd.
pub(crate) fn inputs_as_written(signals: usize) -> impl Iterator<Item = usize> + Clone {
    let first = if signals > 3 { 2 + signals % 2 } else { 0 };
    (first..signals).chain(0..first)
}

/// Write `b_some_signals_inactive` and `dmx_active_signals_mask[]`, which come
/// before the element in `audio_data_ajoc()` (TS 103 190-2 §6.2.3.4): which of
/// its full-band signals are not coded silence, in the order it has them. That
/// is not the order of the A-JOC inputs when there are more than three.
///
/// The LFE has no flag, and no mask says that every signal is active
/// (§§6.3.4.1-2).
pub(crate) fn write_activity(active: impl Iterator<Item = bool> + Clone, out: &mut BitWriter) {
    let some_inactive = some_inactive(active.clone());
    out.put_bit(some_inactive); // b_some_signals_inactive
    if some_inactive {
        active.for_each(|active| out.put_bit(active)); // dmx_active_signals_mask
    }
}

fn some_inactive(mut active: impl Iterator<Item = bool>) -> bool {
    active.any(|active| !active)
}

/// The bits [`write_activity`] writes.
pub(crate) fn activity_bits(active: impl Iterator<Item = bool> + Clone) -> usize {
    let mask = if some_inactive(active.clone()) {
        active.count()
    } else {
        0
    };
    1 + mask
}

/// The bits of an element that are not `sf_info()` of a full-band signal, nor
/// `sf_data()`, nor what there is above a crossover.
pub(crate) fn overhead(signals: usize, lfe: bool) -> usize {
    let odd = signals % 2;
    let pairs = signals / 2;
    // var_codec_mode; the LFE's max_sfb; for each pair a flag; for the one alone
    // its front end, and var_coding_config if there are pairs.
    1 + 3 * usize::from(lfe) + pairs + odd * (1 + usize::from(pairs > 0))
}

/// Write the element: the LFE, then the full-band signals in its own order, and
/// what is above their crossover if there is one.
pub(crate) fn write(
    full_band: &[&Block],
    lfe: Option<&Block>,
    above: Option<&Above>,
    out: &mut BitWriter,
) {
    out.put_bit(above.is_some()); // var_codec_mode: SIMPLE or ASPX
    if let Some(above) = above {
        above.write_config(out);
    }
    if let Some(block) = lfe {
        // mono_data(1)
        out.put(3, block.limit() as u32); // max_sfb[0], in n_msfbl_bits (table 106 of part 1)
        block.write(out);
    }
    let odd = full_band.len() % 2 == 1;
    let pairs = full_band.len() / 2;
    for (index, pair) in full_band.chunks_exact(2).enumerate() {
        if odd && index == pairs - 1 {
            // The last three are a pair and one alone. Coded together they
            // would take a few bits less, but not every decoder reads that.
            out.put(1, 0); // var_coding_config
        }
        // two_channel_data(). Two signals with nothing in common, not even a
        // band limit: each has its sf_info().
        out.put(1, 0); // b_enable_mdct_stereo_proc
        pair.iter().for_each(|block| block.write_info(out));
        pair.iter().for_each(|block| block.write(out));
    }
    if odd {
        let block = full_band[full_band.len() - 1];
        // mono_data(0)
        out.put(1, 0); // spec_frontend: ASF
        block.write_info(out);
        block.write(out);
    }
    if let Some(above) = above {
        above.write(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mask_is_there_when_a_signal_is_silent() {
        let bits = |active: &[bool]| {
            let mut out = BitWriter::new();
            write_activity(active.iter().copied(), &mut out);
            let length = out.bit_position();
            assert_eq!(length, activity_bits(active.iter().copied()));
            out.align_to(8);
            let written: String = out.bytes().iter().map(|b| format!("{b:08b}")).collect();
            written[..length].to_owned()
        };
        assert_eq!(bits(&[true, true, true]), "0");
        assert_eq!(bits(&[true, false, true]), "1101");
        assert_eq!(bits(&[false]), "10");
    }

    #[test]
    fn silence_costs_a_known_number_of_bits() {
        let mut silent = Block::new();
        let data = silent.plan();
        let bits = |signals: usize, lfe: bool| {
            let mut out = BitWriter::new();
            write(
                &vec![&silent; signals],
                lfe.then_some(&silent),
                None,
                &mut out,
            );
            let tracks = signals + usize::from(lfe);
            let info = signals * silent.layout.info_bits();
            assert_eq!(
                out.bit_position(),
                overhead(signals, lfe) + info + tracks * data
            );
            out.bit_position()
        };
        assert_eq!(bits(1, false), 1 + 17);
        assert_eq!(bits(1, true), 1 + 12 + 17);
        assert_eq!(bits(2, false), 1 + 33);
        assert_eq!(bits(3, false), 1 + 1 + 33 + 17);
        assert_eq!(bits(4, false), 1 + 2 * 33);
        assert_eq!(bits(9, true), 1 + 12 + 4 * 33 + 1 + 17);
    }

    /// Pseudocode 14a, as it is printed, on the output of the element without
    /// its LFE.
    #[test]
    fn a_decoder_puts_the_signals_back_in_the_order_of_the_inputs() {
        for signals in 1..=9 {
            let written: Vec<usize> = inputs_as_written(signals).collect();
            let mut inputs = vec![usize::MAX; signals];
            if signals > 3 {
                let offset = 2 + signals % 2;
                for i in 0..offset {
                    inputs[i] = written[signals - offset + i];
                }
                for i in 0..signals - offset {
                    inputs[i + offset] = written[i];
                }
            } else {
                inputs.copy_from_slice(&written);
            }
            assert!(inputs.iter().copied().eq(0..signals));
        }
    }
}
