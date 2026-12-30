# AC-4: how the standard was read

What `hz-ac4` writes where ETSI TS 103 190-1 V1.4.1 (part 1) and TS 103 190-2
V1.3.1 (part 2) leave a choice or can be read in two ways. Each entry says what
is written and whose reading it is.

- **Ours**: read here from the text.
- **Shared**: the question, or the reading, was found in the notes of an
  AC-4 decoder (LEGAL.md §2). That decoder agreeing proves nothing.
- **Seen**: a decoder whose authors read the text for themselves,
  MacinDecode or baka-ac4, takes it as written. They were run as binaries on
  the streams of the whole encoder, of which this crate has a part so far.

The first rule is to not write what can be read in two ways.

## Not written, to leave nothing to a reading

| Syntax | Instead |
|---|---|
| Positions as differences, `b_diff_pos_coding` 1 | every position whole, or reused |
| Extended precision, `add_per_object_md()` | positions to 1/62, 1/62 and 1/15 |
| `object_gain_code` 0b11, "the previous object" | the gain itself |
| `b_object_not_active` | a gain of −∞, which leaves the position alone |
| `b_derive_timing_from_dmx` | the timing of each track |
| `sequence_counter` above 1020 | 1 follows 1020 (part 1 §4.3.3.2.2) |
| Presentation identifiers above 31 | refused: they need the last byte of the `dac4` presentation |
| The escape of `audio_size_value` | refused: a frame over 32767 bytes of audio, 6 Mbit/s |
| Noise fill, `b_snf_data_exists` 1 | nothing: a band without lines is silent |
| `aspx_limiter` 0, `aspx_tsg_ptr` other than none, `aspx_balance` 1, `aspx_preflat` 1, interleaved coding and companding | 1, none, 0, 0, none ([below](#above-a-crossover)) |
| A group of several blocks behind a shorter block | that first block has scale factors of its own ([above](#transform)) |
| `b_enable_mdct_stereo_proc` 1, `var_coding_config` 1 | signals coded alone, each with its own `sf_info()` |
| Time-differential matrices across a change of `ajoc_quant_select` | those rows by frequency |
| More than one A-JOC data point | one, which every frame has |
| `ajoc_object_present` 0 | an object that is there and has no signal in it |
| `ajoc_decorr_enable` 0 after 1, or another `ajoc_num_decorr` | a decorrelator that was on stays on, with no row where nothing wants it |
| More than three decorrelators | three at most, one of each filter |
| Matrices of eight numbers of bands | 12, or 1 for a routing |
| `b_keep_dmx_de_coeffs` 1 | 0, with no dialogue object to have coefficients |

## Frames and metadata

**`md_compat` counts coded signals** (part 2 table 55, "tracks"). Were they the
objects, no level could reach the 15 reconstructed objects the table lists beside
6 or 8 tracks. *Ours.* No decoder tells whether it agrees. Streams with 7
signals exist that state level 3, where the counts need 2: a level is a floor,
so both are valid.

**`group_zone_flag[]` is sent from [0] up** (part 2 §6.2.8.7): snap, no
elevation, mask present. The text says so in §3.4, "arrays in the bitstream are
sent element by element, where the element with the lowest index is sent first".
*Shared.* **MacinDecode reads it from [2] down**, and loses the rest of the
frame. So a snap is written with its mask, even when the mask says "all", and
the flags are then the same from both ends. What is left is zones without a
snap, which cannot be: those follow the text, MacinDecode refuses them, and no
independent decoder confirms either order.

**What a group leaves out takes its default** (part 2 §6.2.8.7): width is
written without screen factor, distance or divergence. The text does not say
whether those are then reset or kept. *Shared.* They are never written, so both
come to the same.

**Elevation is on by default** (§6.3.9.8.8), though table 99 has it off for an
object without render information. *Shared.* Nothing written depends on table 99
but the LFE, which has no position to render.

**The transition of 2048 samples exists** (table 95, index 15), though
`ramp_duration` stops at 2047. *Shared.* Seen: both parse it; neither says what
length it takes it for.

**Sizes of one bit** for `drc_frame()` and the tool metadata: a size of 0 would
leave no room for the flag that says there is nothing. *Shared.* Seen.

**One curve for four devices** (part 1 table 162): `drc_eac3_profile` is there once,
and each mode says that it goes by it. It is said in independent frames only, and the
three bits of `drc_data()` in all, with no reset: a decoder that starts has nothing to
reset. *Shared.* Seen: MacinDecode gives the profile of all four back.

**The object metadata substream has no timing** (part 2 §6.2.2.4). When all
objects are A-JOC coded nothing in it has a time, and each track in the audio
substream states its own. *Ours.* Seen. **Every stream made by others that was
looked at does have timing there**, so a device that expects it is a possibility
to keep in mind.

**The common metadata is sent in every frame**, not only in independent ones.
*Ours.* Seen.

**`dac4` ends without its byte of indicators** (part 2 E.10.1). It is there only
"if `bits_read()` <= (`pres_bytes` − 1) · 8", and `bits_read()` is not defined;
without the byte, `pres_bytes` is the same under either meaning. *Shared.* Seen:
MacinDecode finds the box consistent with the table of contents. Every MP4 made
by others that was looked at has the byte. The bit rate is given as unknown.

**A frame of one size** is one of constant rate, `wait_frames` 0 (part 1
§4.3.3.2.4). What is left after the audio is `fill_bits` inside `audio_size`;
where a longer size field would not fit, one byte more is `fill_area`. *Ours.*
Seen.

**Frames of any size** are of an average rate. `wait_frames` is 1 and as many
frames as the mean rate takes to bring what has been saved up to there: then no
later frame is late, over a channel of that rate (table 81 counts from 1).
`br_code` is always 0, so that a reader has the rate from the sizes alone. A
decoder's buffer is taken to hold six frames of the mean size (part 1 §6.2.4),
with the frame it is about to decode in it. *Ours.* Seen: both accept such streams;
neither keeps the time of a channel.

## Transform

**Full scale is 32768** at the output of the inverse transform (part 1
pseudocodes 60 to 64). The standard gives no level. *Shared.* Seen.

**The window's kernel is taken at `n = N` too** (part 1 §5.5.3, where it is
defined up to N − 1 and summed up to N). Without it the overlap would not be
exact. *Shared.* Seen.

**The forward transform** is not in the standard: ours is what makes its inverse
give the signal back. *Ours.* The encoder needs the next frame to know how the
last block of one ends, and gives it two frames late.

**Blocks shorter than the frame** are written with every pair of lengths table
187 allows, windows, groups and the order of lines as pseudocodes 3, 4, 25 and 60
to 64 have them. *Ours.* Seen: baka-ac4 gives what the encoder reconstructs to
132 dB; MacinDecode parses them. But **baka-ac4 loses a group** of several blocks
whose first one follows a shorter block, in the same frame or the one before.
Nothing in the text has grouping change a window; since no decoder of others
confirms it, it is not written.

## Above a crossover

What is written where a stream has a crossover (A-SPX, part 1 §4.2.12 and §5.7.6).
*Seen* is said here of what MacinDecode plays as `extender.rs`, written from the
text, has it: on streams that say everything that is written, drawn at random, to
106 dB or better of whole signals, noise and tones included. **baka-ac4 takes
every frame and plays something else**, up to noise in place of silence: it tells
of the syntax only.

**The inverse filter has the sign that makes a prediction** (part 1 pseudocode
87). As printed, `alpha0` is `(-cov01 + alpha1 · conj(cov12)) / cov11`. What
leaves the least of the signal is `-(cov01 + alpha1 · conj(cov12)) / cov11`, and
that is what is played: 110 to 140 dB from the model, where the printed sign gives
4 to 48. *Ours.* Seen.

**No noise in the subband of a tone.** Pseudocodes 94 and 102 to 104 can be read
as adding both there. MacinDecode leaves the noise out: 97 dB from the model, and
14.5 with it. *Ours.* Seen.

**`aspx_limiter` is always 1.** With 0, decoders do not agree whether the boost of
pseudocodes 99 to 101, which makes up for what the limiter took, is still applied:
groups with a tone are then 0.8 dB apart. The text has the boost follow the
limiter without saying what is left of it when that is off. *Ours.* Seen.

**An envelope's level is the mean of its slots** and subbands, and noise and tones
go on from one interval to the next where the last left them. *Ours*, from
pseudocodes 90 and 102 to 105. Seen.

**No envelope is marked as an attack.** `aspx_tsg_ptr` takes the noise out of one
envelope; what the model makes of it is 12 dB from what is played, so it is always
"none", and an attack gets its own envelope by the borders alone.

**An end that may be past its frame may also be with it.** The text says of such
ends (part 1 §5.7.6.3.3.1) that they are not at the frame's, and moved by more than
a QMF slot. `aspx_var_bord_right` and `aspx_var_bord_left` have a 0 all the same,
which no table excludes and pseudocode 76 adds like any other; and streams have it.
In the 17 elementary streams of the AC-4 Online Delivery Kit 1.6, 1231 of 4780 such
ends are at 0, and 59 of the 260 starts that independent frames tell. Without it,
envelopes of different lengths could not end with their frame unless the one before
had not. *Ours.* Seen.

**No level is below nought**, which leaves out the one form of a signal envelope
along frequency, 0 and then a negative difference, that streams were seen to be
read apart on. *Shared.*

**Silence is not exact above a crossover.** The lowest level is not nought: under
silence a decoder plays noise there, in each subband some 170 dB under a sine of
full scale.

**What rounding does.** A decoder divides by the energy of what it copies. Where
that is next to nothing, after an attack or at a rate that leaves a band without
lines, 32 bits round it differently in each decoder, and some frames of a signal
are the same to 40 dB only.

**The time of an interval** is that of the matrices of its frame. Its first slot
is 43 slots of 64 samples before the first sample of the frame it is given with,
as the encoder sees them, and it may go on for three pairs of slots into the next.
*Ours*, from table 188 and a delay of six slots. Seen.

**A frame that can be started at has a border at its start**, so the frame before
it ends one there (`FIXFIX` or `VARFIX`). A decoder that starts at it has nothing
of an envelope that came from before.

**A copy of nothing is nothing.** Where coding leaves the subbands that are copied
without a line in some frame, no gain brings the energy there that was said, and
the group is silent. Noise in place of the copy was tried against that. It is as
loud in the slots before an attack as after it, and was not kept.

**A tone in a group** has the level of one subband, while the level of a group is a
mean over its subbands. The limiter makes up for what is missing, but for all of
its own group and by 4 dB at most. So the levels of a group with a tone, and of
those the limiter has beside it, are written for what comes out behind it to be
what was there. *Ours*, from pseudocodes 94 to 101. A tone of full scale is the
loudest that can be said.

## The coded signals

**Their order** (part 2 pseudocode 14a). With more than three full-band signals,
the last two of the channel element, or three if the count is odd, come first at
the input of A-JOC. *Shared* at first; settled: with 4, 7 and 9 signals, all
different, MacinDecode puts each object out as its own signal. baka-ac4 puts out
the order of the element.

**The order of the activity mask** (part 2 §6.3.4.2). A flag for each full-band
signal in the order of the channel element, not that of the inputs; the syntax
counts no flag for the LFE. *Ours.* A signal is silent in a frame when none of
its lines is coded, for want of sound or of bits, and nothing over the crossover
has a level. Seen: streams whose signals fall
silent in turn are accepted, and baka-ac4 gives the end of each sound whole;
neither says what it read.

**The odd signal**: the last three signals are coded as a pair and one alone
(`var_coding_config` 0). baka-ac4 does not decode the other way.

## Matrices

What is written where objects are made of fewer signals. baka-ac4 gives all of it
back as the encoder has it, to 131 dB. MacinDecode parses it, and with a crossover
plays it too, as the encoder has it.

**A signal that is left out has a gain of 0** (part 2 §6.3.6.2.6, sparse matrices),
in that frame, and is what a difference in time is taken from in the next. The
text says the first and not the second. *Ours.* Seen, both.

**Differences between bands wrap** (pseudocode 16): the sum is taken modulo the
number of steps, so the book of 101 covers every change. Differences in time do
not, and their book has 201. *Ours.* Seen.

**The steps of a difference in time are those of the frame it is written in.**
An object whose quantiser changes would then take steps of one size for the
other. Not written: rows are coded along frequency in that frame.

**The gain of the routing** is 1.0009766, or 0.0085 dB. Neither quantiser has 1.
Seen.

**An independent frame** has no difference in time. The ramp into it is still from
the gains before, which a decoder that starts there has as nothing.

**Misprints** (part 2 pseudocode 16): a wet row that is not there is stored by the
index of a signal, `ch`, in a loop over decorrelators, `de`; and `diff_type` has the
same indices for a wet row as for a dry one. Each row is taken to have its own.

**The end of a matrix ramp** (part 2 pseudocode 17). As printed, a ramp takes
one step more than its length: `curr_ramp_len <= target_ramp_len`, from 0. It is
read as landing on the target. *Shared* at first; settled: on streams whose
objects change signals every third frame, both decoders give what that reading
does, to 130 dB; against what the printed one does the ratio is 0 dB. With the
ramp of one slot, the slot a matrix starts in still has the old gains, and the
next one has the new.

**A step inside a frame** (pseudocode 17): slot `ajoc_start_pos` still has the
gains of before, and the one `ajoc_ramp_len` later has the new ones, as at the end
of a ramp over the whole frame. *Ours*, from the reading of the ramp above. Seen.

**The start of a stream.** The first matrix ramps from nothing. With the routing,
whose ramp is of one slot from the start of the frame, a decoder plays the first
slot of objects, 64 samples, as silence, and is at full level from the second: no
overshoot. With a ramp over the whole frame it is there at the start of the next,
and with a point later in the frame it is silent up to that.

**The banks are not exact.** Analysis and synthesis (part 1 §5.7.3, §5.7.4) alone
leave an error 75 dB under a tone where it is worst. It is the same in
every decoder.

## Decorrelators

baka-ac4 gives back what the encoder has with its own, to 127 dB over whole
signals. The first three of these were told from the other reading by what is then
played.
MacinDecode plays streams with a crossover alone, and in those it does the
same: under it, what decorrelators make is as the encoder has it to 134 dB.

**What goes into a decorrelator** (part 2 pseudocode 18) is by the matrices of the
data points: for each, the sum over the objects of the size of their gain of the
decorrelator and their gain of a signal; and *that* goes in a line from one point to
the next. The formula of §5.7.3.6.2 can be read as that sum taken anew in each slot,
of gains that are each on their way. That is another signal, by 5 to 10 dB of error
where gains change. *Shared.* Seen.

**Which filter each is** (part 2 §5.7.3.5): the first decorrelator is D0, the second
D2 and the third D1. *Shared.* Seen.

**The ducker's "previous frame"** (part 1 pseudocode 112) is the time slot before:
the energy it is given is that of one slot (pseudocode 113). *Shared.* Seen.
That energy is of a whole parameter band. In the one a crossover falls in, what is
made up over the crossover so has a say in the gain of what is under it, and
decoders that round the first differently differ in the second.

**Its EPSILON** is stated for a scale of samples the text leaves open. Here it is
that of samples of 16 bits. baka-ac4 agrees with samples of 1 at full scale. The
two differ by under -139 dBFS over whole signals, and by -115 dBFS at the most in a
sample. *Shared.*

**A decorrelator that is turned off and on again**: whether its filters go on in
between is not said, and decoders do not all do the same. Not written, nor is
another number of decorrelators than before, which asks the same.

## Time

**When metadata meets the sound.** Part 1 table 188 delays the control data by a
frame and the downmix by 352 samples; MacinDecode delays the downmix by six more
time slots, 384 samples, whether there is A-SPX or not. So the matrix of frame *f*
starts to act 1312 samples into the downmix of frame *f*. Of what comes before in the
first frame, objects have only the end, as far as the banks spread it over that
boundary (below). The LFE goes through no matrix, and is whole. baka-ac4 delays
neither, and starts at 0.

Counted from what the encoder is given, whose transform is two frames late, the
matrix of frame *f* acts from input sample `2048·(f − 1) − 736` on, as far as its
slots go; the banks spread that over the 577 samples before it. In baka-ac4 it acts
from `2048·(f − 2)`.

**When a sound comes out.** MacinDecode plays input sample `n` at `n + 5409`: the
4096 of the transform, 352 and 384 as above, and the 577 of the filter banks.

**The time of an update** is one of three readings. Part 2 §5.9.2 counts it from
"the first PCM sample of the actual codec frame" and does not say on which side of
the filter banks that is. An update at sample 0 of frame *f* would then be about
input sample `2048·(f − 1) − 1313`, −1025 or −736. The encoder writes for the middle
one (`METADATA_LEAD`), which is at most 6 ms from the others. *Shared*, and no other
decoder gives a time to hold it to.
