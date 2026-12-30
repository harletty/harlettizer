# ADM, as implemented

Notes from writing the `chna` and `axml` support in
[`hz-io/src/adm`](../crates/hz-io/src/adm). The Audio Definition Model is
published — ITU-R BS.2076 for the model, BS.2088/EBU Tech 3306 for the
container — so unlike the master format this is spec work rather than
archaeology. What follows is the part that is easy to get wrong anyway.

## Validated against the reference implementation

This support was first written from the specification alone, with no
third-party ADM file to check it against, and that gap is now closed. The EBU
ADM Renderer — `ear`, BSD-licensed, the reference implementation of BS.2076 —
was installed and used from both ends:

**Reading.** `ear-utils make_test_bwf` produced a file with two objects and
three direct-speaker channels. `cargo xtask adm --check` reads it and reports
*understood everything*: every element modelled, every track resolving, and the
document surviving a pass through our own model.

**Writing.** `ear-utils regenerate` reads a file this crate wrote and rebuilds
it with no warnings, and `ear-render` renders it to 5.1. Parseable and
renderable are different claims and both now hold.

Three real defects came out of that exercise, none of which round-tripping
against ourselves could have found. They are described below.

The reader nonetheless stays tolerant where the master-format reader is strict,
and the asymmetry is deliberate:

| | Master format | ADM |
|---|---|---|
| Unknown field | hard error (`deny_unknown_fields`) | counted and reported |
| Proven by | every real file to hand | one reference file, and the spec |

One file is not many. Being as strict about ADM would mean rejecting real files
on the strength of a model that has seen one example. Being *silent* about what
it skips would be worse than either — so the reader returns an `Ignored` tally,
and a conversion that loses something says what it lost.

## What the reference implementation caught

### The fractional time form was the wrong choice

Written up at length here, and wrong. The argument was that decimal seconds
cannot state 1/48000 s exactly, so sample positions need
`hh:mm:ss.<numerator>S<denominator>`. The flaw is that the precision was never
fixed: at **nanoseconds** the error is 0.5 ns against a half-sample margin of
10.4 µs at 48 kHz and 2.6 µs at 192 kHz, so a decimal timestamp recovers the
exact sample at any rate that matters. What is not exact is the five fractional
digits documents habitually carry — and the fix for that is nine digits, not a
different form. A time that a document states in fewer is written again as it was:
with noughts after it, it would claim to be exact.

Meanwhile the fractional form is a second-edition feature that the reference
renderer rejects outright, so the file does not open at all. Times are now
written decimal, and `interpolationLength` as a number of seconds at full
precision, which multiplies back to the same sample count. Both forms are still
read.

### A `DirectSpeakers` block needs a position, not just a label

A block carrying `speakerLabel` and nothing else is refused: *"Found
coordinates {}, but expected either {azimuth,elevation,distance}…"*. Bed
channels now carry the nominal position their label stands for, taken from the
common definitions rather than recalled — a label and a position that disagree
is something a renderer may resolve either way.

### A bed label has three spellings, and all of them are read

What a reader sees in `speakerLabel` depends on who wrote the file:

- the BS.2051 label, `M+030`, which is what this crate writes;
- the same label in the URN form BS.2076 also allows,
  `urn:itu:bs:2051:0:speaker:M+030`, any version number;
- a room-centric label, `RC_L`: the master format's own ADM profile names its
  bed channels this way, so every file its tools write spells every bed
  channel so. The suffix is the master name of the channel (`RC_Lss`,
  `RC_LFE`, `RC_Lts`).

All three resolve in one place, `hz_core::speakers`, for both `convert` and
the encoders. Before that, reading only the first refused a room-centric bed
outright (*"the bed channel `RC_L`, which has no place in the room"*), and
`convert` kept the label as a channel name a master does not have. A
room-centric suffix this table does not name, such as `RC_Lc`, is not guessed
at from a block's position: the encoders refuse it, listing the spellings they
do read, and `convert` keeps the label unchanged with a note, as it does any
label it cannot name.

### Identifiers below `0x1000` are already taken

`AC_00010001` does not mean "our first bed channel". It means **front left** to
every implementation that loads the BS.2094 common definitions, and a file that
redefines it is asking the renderer to choose. The renderer said so:
*"non-common-definition element found with id AC_00010001 that overrides a
common-definition element"*. Minted identifiers now start above the reserved
range.

## What a block states

A `gain` is a linear factor, or decibels with `gainUnit="dB"`, where `-inf` is
silence. A Cartesian position may leave out Z, which is then 0, and a polar one
its distance, which is then 1.

What cannot be read of a description is refused where it would change what is
heard, or where, without a word. That is done as the file is read, by every
command, for:

- a linear gain below 0, which would turn the sound over and which a master, in
  decibels, cannot state;
- a gain, a coordinate or a `width` that is not a finite number, and an
  `importance` that is not a whole one, even where a later one replaces it; and a
  `gainUnit` other than those two;
- a flag, `jumpPosition` or `cartesian`, that is not 0, 1, `true` or `false`, the
  two words in capitals or not;
- a time of an object or a block, or an `interpolationLength`, that is not all of
  the form it is in, such as one over a denominator of 0;
- a position with neither X and Y nor azimuth and elevation, which would otherwise
  leave its object silent, or of a coordinate that is none of the six;
- a type of audio of a channel that is none;
- any of these, a `speakerLabel`, or a reference on the way from a track to its
  channel, that is there and is empty, or holds other elements;
- a description that ends before its elements do.

What nothing is made of is no reason to refuse a file. It is left out if it cannot
be read, and `convert` and `cargo xtask adm` say so: the `height`, `depth` and
`diffuse` of a block, the band limits of a channel, the `sampleRate` and
`bitDepth` of a track, for which the audio is gone by, the times of a programme,
the type of a pack, and the references that only group.

The bounds of a speaker's position, `bound="min"` and `bound="max"`, are not
modelled, and are told from the position itself.

A bed channel of a master set needs a name, which need not be one that is known.
The events of the set are held to the same as they are read: three coordinates to
a position, and finite numbers, where a `gain` of `-inf` is silence. A
`sampleRate` of 0 is refused with them. Any other changes nothing: a sample of
the metadata is one of the audio, at the audio's rate.

Refused too is a file whose samples stop before the size it states, except by
`cargo xtask adm`, which reads the description all the same and says that the
file is cut short.

A `gain` other than 1 on a `DirectSpeakers` block is refused by `convert` and the
encoders but `ac4`, which puts it on the samples: the others put no gain on a
speaker feed, and one that the description turns down would come out whole. A block
that names no speaker is refused by all.

A block starts afresh, and says nothing of a value it leaves out. A master's
events carry on from one another, so `convert` states all of them on each.

A block of an object that gives no position is passed over, by the encoders and by
`convert`, which says how many it left out. The block before it stays in force.
Before the first position, one that states a gain counts: see below.

## Polar positions convert now

BS.2127-0 §10, in `hz-core::coords`. It looks like a spherical-to-rectangular
conversion and is not: the polar and Cartesian systems describe rooms of
different shapes, a sphere and a cube, and the mapping has to agree with what a
renderer would do with each. Five corners of the horizontal plane — front at 0°,
the front pair at ∓30° and the rear pair at ±110° — a tangent law between them,
and a separate elevation warp where 30° polar reaches 45° on the cube.

Ported from the EBU renderer rather than reconstructed, and checked against it:
**zero difference over 1680 positions**, to twelve decimal places. That is what
lets somebody else's polar ADM file be converted to a master set and rendered:

```
ear_ref.wav (all polar)  ->  7.1.4  ->  5.1
  I  -22.5 LUFS    true peak  -21.1 dBTP    dialnorm 23
```

with FFmpeg reading the rendered file and agreeing on both numbers.

Reproduce all of it with:

```bash
cargo xtask make-master out.atmos --objects 4 --seconds 2
cargo run -p hz-cli -- convert out.atmos out_adm.wav
ear-utils regenerate out_adm.wav regen.wav     # reads and rebuilds ours
ear-render -s 0+5+0 out_adm.wav rendered.wav   # renders ours
```

## The channels of a master set made from a file

`convert` writes the bed first and then the objects, wherever their tracks are in
the file, and the audio in that order. A track of no element is left out of both,
and said. The objects are numbered from 10, or from past the highest ID of the bed
where it has speakers with IDs from 10 up: from 12 after a 7.1.2 bed.

## When an object sounds, and how it moves

The blocks of an `audioObject` count from its `start` (BS.2076-2 § 5.4.1,
BS.2127-0 § 6.5). Those times are added up as they are written and rounded to a
sample once: 1001/30000 s after 1001/30000 s is sample 3203, and not twice 1602.
What its tracks hold before that, or from the end of its
`duration` on, is silence, to the sample: for every encoder and for `convert`,
and for a bed as for an object. One that states neither sounds all through.

A track can be shared by several elements in ADM, and what is written has one
element for a track. A file where that would lose one is refused, by every encoder
and by `convert`, with the number of the track and the names of the two: objects
that differ in when they are heard, in a block (place, gain, move, size or
importance) or in the gain, `mute`, offset or importance of the `audioObject`, two
speakers, a speaker and an object, or any two that are heard where one is of
another type. So is one where an entry of the track table for a shared track leads
to nothing. Where nothing can be written of either, such as two HOA channels, the
encoders leave the track out with a note, as they do with one, and `convert`
refuses the file. Objects or speakers that all say the same are written once,
which is 6 dB below the two of them added up. One that is silent all through is
left out: an object with a gain of 0 in all of its blocks that sound or no
position, or anything with no time in the file. One with a `mute` is not taken for
silent.

A duration past the end of the file is to its end. So is one that is short of it
by no more than five digits of a second can be, in a file that writes its times
in decimals: over 48 kHz that is a sample or two, which would be lost.

A block without `jumpPosition`, or with it 0, is moved to all through its
`duration`; with it 1 the object is there at once, or after `interpolationLength`
(BS.2076-2 § 10.3). The first block of a channel has nothing to move from, and
neither has one that starts after a gap: the object is there at once (BS.2127-0 §
7.2). A gap is one of a sample or more, beyond what the digits of the two times can
have lost: up to 10 µs each for decimals written with five, 1 ns for nine, nothing
for a fraction. An `interpolationLength` after a gap is kept, where BS.2127 has a jump. A
block that says again where the object already is moves nothing.

Such a move lasts until its block ends, and to the start of the next one at most.
`convert` writes it into a master set as a ramp, and an update without one where the
object arrives, if no other is there: at the end of the programme too, and before
one at the same sample that has a ramp of its own. A ramp that ends at an update
without one is read as such a move from a master set as well. One that ends at an
update with a ramp is not, for many master sets have those: what mixes a block at a
time has the object at once where such an update puts it. A ramp of more than 2047
samples is mixed along its way whatever follows it, and `convert --curves`, which
cuts it in shorter ones, writes an update without a ramp where it ends.

What mixes objects a block at a time, `--cluster` and `--overlay`, has an object
that moves all through a block, or for more than 2047 samples, where it is as each
block of the mix ends. How loud an object is changes at the sample that says so,
or along its fade, whether it moves or not: the change is on its samples, but for
the objects that a TrueHD stream states itself, whose gain is in their metadata. That
stream states one ramp of at most 2047 samples for all of its objects, so `encode`
states such a move in steps of 1280 samples or less. An object that jumps while another is on such a step
takes as long; one that jumps later does not.

A payload has room for one update of an object, too, in each access unit of 40 samples
at 48 kHz, and `encode` states the last there is. An object that is put somewhere and
sent on in the same unit, or less than a unit later, can lose the place, the gain or the
size it was to start from, with `--curves` too: it then goes on from wherever it was
before.

BS.2076 has every block of an object give a position. One that does not can still
have a gain before the first that does, in a master set or in an ADM file: it is
that loud at its first position until then, and silent if that is what it says.
Where nothing is said of it before, it is as its first block says from the first
sample on.

## Two ways to say when, and only one of them is exact

BS.2076 writes a time either as `hh:mm:ss.fffffffff` or as
`hh:mm:ss.<numerator>S<denominator>`. The second form exists because the first
is a resolution, not an exactness: 1/48000 s is 20833.333… ns, which no decimal
states.

At 48 kHz the decimal form gets away with it, and it is worth being precise
about why rather than repeating folklore. Real documents carry five fractional
digits, so the rounding error is at most 5 µs against a half-sample margin of
10.4 µs, and a sample position does survive a round trip. The margin narrows at
96 kHz and is gone at 192 kHz, where writing sample 1 that way and reading it
back yields sample 2.

A master set addresses events by sample position. An encoder that moved object
updates by a sample, depending on the sample rate, would be wrong in a way
nobody would ever find. So this crate reads both forms and writes the
fractional one.

**The same argument applies to `interpolationLength`**, and it is easier to
miss there: a master set's ramp is a number of samples, and 1151/48000 s is
0.023979166… The first edition of the model wrote that attribute as plain
seconds, which moves every ramp that is not a round number. This crate writes
it as a time and still reads the old spelling.

## The chain, and the two ways to walk it

A renderer gets from a track to a position by following
`audioTrackUID → audioTrackFormat → audioStreamFormat → audioChannelFormat`.
BS.2076-2 also lets an `audioTrackUID` name its channel format directly. Both
occur, and a resolver that only walks the first edition's chain silently finds
nothing on a second-edition file — silently, because a missing reference looks
exactly like a track with no objects on it.

## `chna` is fixed-width and unforgiving

Each entry is exactly forty bytes: a one-based track index, then identifiers of
exactly 12, 14 and 11 characters, then a pad byte. The identifiers are neither
length-prefixed nor terminated, so the field boundaries are all that separates
them. A writer that pads with anything but spaces produces a file whose track
references do not match its own `axml`, and the symptom is a renderer quietly
dropping a track.

Both spellings of "this track has no ADM" occur — all spaces and all zeros —
and both have to read back as nothing rather than as whitespace or as a string
of NULs that would then be written into the XML.

## Half a description is worse than none

A file with `chna` and no `axml` maps tracks to identifiers nothing defines; a
file with `axml` and no `chna` describes audio without saying which track is
which. Both are refused here by name. The alternative is letting a renderer
discover it as tracks that go silent, which points nowhere near the cause.

## `width` is two quantities with one name

BS.2076 carries an object's extent as `width`, and what the number *is* depends
on the position beside it: for a Cartesian block it is a fraction of the room,
0 to 1, and for a polar block it is an angle in degrees. A master set's `size`
is the first of those, and this crate carries one as the other — which is right
for every file it writes, since it writes Cartesian positions, and wrong for a
polar file from somewhere else.

Nothing here converts between them, and that is deliberate: turning an angular
extent into a fraction of a room is a rendering decision BS.2127 makes with
three angles and a distance, not with one number, and inventing a divisor would
be a guess that renders plausibly and wrongly. What the renderer does instead
is **clamp** the width to the panner's domain, so a polar file's 30° object is
bounded to the widest spread there is rather than handed to a panner as a 30 it
has no meaning for. The case is named in `keyframes_of` and is open.
