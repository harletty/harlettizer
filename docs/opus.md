# Native Opus encoder

`hz-opus` encodes 48 kHz IAMF music substreams entirely in Rust with no
Cargo dependencies. Build the CLI with `--features opus`. The optional
`libopus` feature enables the test reference. See the [CLI settings](iamf.md#opus).

## Supported profiles

Create one `hz_opus::Encoder` per substream and pass successive interleaved
`f32` buffers to `encode`. The returned packet borrows the encoder until
the next call. Use `lookahead()` for the pre-skip (312 samples per channel).
A full-scale sample has magnitude 1. The input check rejects non-finite
values and magnitudes above 2 before advancing state.

| Profile | Channels | Default bitrate | Bandwidth |
| --- | ---: | ---: | --- |
| Mono | 1 | 96 kbit/s | Fullband |
| Stereo | 2 | 192 kbit/s | Fullband |
| Lfe | 1 | 24 kbit/s | Narrowband |

`Encoder::new(profile)` uses the defaults above. For fixed-duration IAMF,
`Encoder::for_iamf(profile, bitrate, frame)` takes the allocated bitrate
in bits per second for the whole substream and the frame length in samples
per channel. IAMF accepts 480, 960, 1920 and 2880 samples. The writer
allocates at least 12,000 bit/s per substream. The encoder applies the
reference limits of 750,000 bit/s per input channel and 4,000 bytes per packet.

At 10 ms the reference deducts extra framing overhead when selecting its
mode. Substreams below 13,000 bit/s normally use single-channel SILK at
16 kHz internally (8 kHz for narrowband LFE). At exactly 12,999 bit/s the
first stereo packet can select CELT through rounding in the width calculation.
The other allocations use CELT, with bandwidth detection, stereo narrowing
and mono coding at low rates. The fixed music settings and the substream
floor keep hybrid mode out of this path. This is an encoder for the IAMF
profiles above. It does not implement a general Opus decoder, speech controls
or arbitrary midstream changes of bitrate.

Both constructors use the audio application, music signal,
complexity 10, constrained VBR and 24-bit input precision. The default constructor accepts
120, 240, 480, 960, 1920 or 2880 samples per channel. The last two sizes
pack two or three CELT frames into one packet. The encoder retains its
analysis, filter memories, energy prediction and VBR state across calls.

The implementation adapts the analysis, CELT and fixed-point SILK code from
[opus1 0.3.0](https://github.com/RealEffect/opus1/tree/13eee3ecfd9fc9b6932a4d10a72f1d24d0140627)
and floating-point SILK analysis and pitch resampling from
[rusty-opus 1.2.1](https://github.com/Remade-With-Rust/rusty-opus/tree/566f9e704ba2d42a73130a58e304d102e66163f2).
Both paths use the local Rust packet writer. See the [provenance ledger](provenance.md)
and the [opus1](../LICENSES/opus1.txt) and [rusty-opus](../LICENSES/rusty-opus.txt) notices.
The x86-64 build uses SSE2 for pulse scoring and runtime detection of
AVX2 and FMA for correlation. The `scalar` feature selects portable
arithmetic on all targets.

## Reproduce the packet comparison

Run from the workspace root. The first command uses fixed fingerprints
and needs no C library. The second requires Linux, GCC, Make and the
[official 1.6.1 archive](https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz).
It checks the archive SHA-256, builds temporary shared libraries under
the Cargo target directory and runs the live tests against each build.

```sh
cargo test --locked -p hz-opus --features scalar
bash scripts/opus-packets.sh /path/to/opus-1.6.1.tar.gz
```

The reference is floating-point libopus 1.6.1 with implicit floating-point
contraction disabled. One build disables intrinsics and runtime dispatch.
On x86-64 the second enables the usual CPU dispatch, including explicit
fused operations in AVX2 correlation. The Rust and C encoders use the same
CPU for each comparison. Other builds can produce different bytes even at
the same version. In particular, the CachyOS znver4 package differs on this
corpus. The live comparison runs in a separate CI job.
The changing-duration noise test uses seed 17. We pin exact fingerprints
for the scalar encoder. The dispatched x86 build also checks lengths and
final ranges against the fixture, but its mono and stereo payloads can
vary across hosts. The live test checks every byte against the reference
running on the same CPU. Local live tests are opt-in so an arbitrary system library cannot
be mistaken for either reference. To check a local library explicitly, run

```sh
cargo test --release --locked -p hz-iamf --features libopus --lib ::native_ -- --include-ignored
```

Each build compares **366,720 packets** including the complete bytes and
`OPUS_GET_FINAL_RANGE` after each call.

- 204,480 packets cover mono, stereo and LFE at 17 allocations from 12 to
  750 kbit/s per channel. Each combination runs twelve signals for 80 calls
  each, including tones, impulses, noise, attacks and silence transitions.
  At 96 kbit/s the test also covers 2.5 ms, 5 ms and changing durations.
- 72,096 packets sweep every integer CLI bitrate from 0 through 750 kbit/s
  at all four IAMF durations, applying the writer's substream floor.
- 90,000 packets cover long sequences of 10 ms frames at 12,000, 12,250,
  12,500, 12,750 and 12,999 bit/s per substream for all three input profiles.
- 144 packets cover digital zero at the defaults across all six durations.

The script also compares 60 complete 7.1.4 IAMF sequences against a C
reference writer at fifteen bitrates and four frame lengths, including
pre-skip and the final trim. Results apply to these signals and builds.

## Component checks

- A separate scalar test exercises the stages that handle nonzero audio.
  It compares floating-point bit patterns after pre-emphasis, forward MDCT,
  band energy analysis and normalisation on 128 synthetic inputs across all
  four transform sizes, including long and interleaved short blocks.
- The entropy test checks the range and the whole and fractional bit counts
  after each of 96 operations in 256 sequences. It checks clipped Laplace
  residuals and the final bytes after patching initial flags and shrinking
  the buffer. A further 384 vectors exercise pulse search, signed pulse
  indexing and the encoded bytes, including silence and tied scores.

The scalar tests use fixed fingerprints of the reference output in the
ordinary test suite. For a direct comparison, the optional Linux driver
below emits every value from the upstream functions and the Rust test
checks them in order. The C driver is only test glue. Cargo never builds it.
The test uses the same filter memory across cases to exercise continuity.

For a direct component comparison, unpack the same archive on a
little-endian Linux host with a C compiler and GNU-compatible linker.

```sh
bash scripts/opus-reference.sh /path/to/opus-1.6.1
```

## First optimisation pass

The baseline is `bd73289`. Measurements used a Ryzen 9 9950X, one pinned
thread, Rust 1.99 release defaults and the x86-64 libopus 1.6.1 build above.
The unit is median thread CPU time in microseconds per 20 ms packet.
The harness alternated encoder order over ten trials, each with a fresh
encoder, 240 ms warm-up and 3.6 s timed PCM. It excluded generation, file
I/O, rendering and muxing. The synthetic mono signal combines pitched
notes, attacks, noise and a sweep. A recorded voice was measured separately.

| Cumulative change | Mono | Voice | Reduction vs previous mono step |
| --- | ---: | ---: | ---: |
| Baseline | 172.05 | 162.09 | |
| AVX2 correlation with explicit FMA | 77.07 | 73.22 | 55.2% |
| Score four PVQ candidates together | 65.54 | 63.02 | 15.0% |
| Four independent inner-product lanes | 55.14 | 54.91 | 15.9% |
| Precompute packed CWRS rows | 46.52 | 46.27 | 15.6% |
| Keep doubled pulse counts and reduce indices in SSE2 | 44.51 | 44.05 | 4.3% |
| Specialise DC rejection by channel count | 40.42 | 40.75 | 9.2% |

The initial mono profile attributed 58.9% of user cycles to correlation
and the two scalar FMA symbols. The new AVX2 path preserves the eight
partial sums per lag and the original reduction tree. The last group of
lags still uses the four-lane dot product. The PVQ search preserves the
first maximum per lane and the largest winning index across lanes.
CWRS generates the representable prefixes of U at compile time. Tables
and DC rejection are shared with the scalar build.

A separate confirmation ran the old and new binaries in A/B/B/A order
with five trials per block. The C column comes from the trials paired
with the final Rust build. Each row covers one temporal unit. The last
two rows measure serial encoding of all substreams.

| 20 ms input | Initial Rust | Final Rust | libopus x86-64 | Rust speedup |
| --- | ---: | ---: | ---: | ---: |
| Mono | 174.79 | 41.72 | 47.25 | 4.19× |
| Recorded voice | 166.84 | 42.28 | 45.98 | 3.95× |
| Stereo | 276.46 | 98.33 | 105.85 | 2.81× |
| LFE | 100.66 | 26.85 | 28.81 | 3.75× |
| Digital zero, mono | 18.92 | 16.93 | 14.66 | 1.12× |
| 7.1.4 bed | 1675.52 | 574.59 | 619.63 | 2.92× |
| 13 mono objects and LFE | 2369.46 | 576.24 | 644.23 | 4.11× |

All six stages passed the live x86 packet and final-range comparison.
The final build also passed the portable reference. The 26 benchmark cases
added 13,410 packet byte checks per binary. Results depend on input and CPU.
Digital zero still costs more than in the C reference. The next exact
candidates are the FFT and MDCT, together about 19% of the final mono
profile, and the remaining pulse search.

### A frame's analysis on a thread of its own

A CELT frame is coded in two parts. The first goes from the input to the
band energies: pre-emphasis, the transient and tone detectors, the pitch
pre-filter, the transform. The second decides and codes: the dynamic
allocation, the time-frequency choice, the coarse energies, the spreading,
the rate, the allocation and the bands. On the worst coupled pair of a
five-minute 7.1.4 bed the first is 296 ms of a thread's time and the second
974 ms, of which 879 ms are the bands.

The first part of a frame reads two values of the frame before it: the
constrained VBR reservoir, which bounds the frame's bytes, and the tap
shape the spreading decision chose for the comb filter. Both are settled
before the allocation, so before the bands. `Encoder::with_helper` gives a
CELT stream a second thread for the first part, with the tonality analysis
and the DC filter that precede it. `Encoder::push` queues a packet's input
and `Encoder::take` codes the oldest packet queued. With the next input
pushed before a packet is taken, frame N+1 is analysed while the bands of
frame N are coded. Two frame buffers go back and forth between the threads,
and each thread sleeps when it has to wait for the other: looking for the
hand-over for some tens of microseconds first cost several seconds of CPU
time on that bed and gained nothing measurable.

The two halves are two structs, so the compiler checks that the analysis
holds nothing the coding writes. Every statement runs in the order it ran
on one thread, on the same values, and the packets are the same:
`tests/helper.rs` compares them over the three profiles, every packet
duration and four rates. A SILK stream, a stream whose first packet has
yet to choose between SILK and CELT, a stream with packets waiting and a
thread that cannot be started keep the analysis on the caller's thread.
The pair's own thread is left with the second part, which is the floor of
this arrangement: the bands of one frame depend on the range coder's state
bit by bit.

### Later experiments outside the bit-exact path

- Try explicit FMA in complex FFT products and MDCT rotations where
  the current reference rounds twice. Check quiet tonal passages and
  impulses for changes in energy decisions and pulse allocation.
- Try wider partial sums in pitch and band-energy reductions. A different
  sum can move a close pitch decision across a threshold and influence
  subsequent packets. Check tones, bass and transitions to silence.

Neither experiment is enabled or proven inaudible. Before accepting
either, measure CPU savings, bitrate, aligned decoded differences and
distortion against the input using a common decoder. Inspect the worst
short windows as well as file averages and use blind listening tests.
Keep the bit-exact comparisons unchanged.
