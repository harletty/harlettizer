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
| Noise fill, `b_snf_data_exists` 1 | nothing: a band without lines is silent |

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
