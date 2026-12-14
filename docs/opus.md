# Native Opus encoder

`hz-opus` encodes 48 kHz CELT packets entirely in Rust with no Cargo
dependencies. Build the CLI with `--features opus` to use it without
libopus. Use `--features libopus` to add the optional C encoder and
reference tests. The writer chooses once per substream, before the first
packet. See the [CLI bitrate table](iamf.md#opus).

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
per channel. It returns `None` outside the supported range. The lower
bounds keep fullband music above the bandwidth detection threshold and
narrowband LFE in CELT. At 10 ms the reference deducts an extra 3 kbit/s
for mono and 5 kbit/s for stereo when choosing the mode and bandwidth.
The upper bounds are the limits tested here.

Both constructors use the audio application, music signal,
complexity 10, constrained VBR and 24-bit input precision. The default constructor accepts
120, 240, 480, 960, 1920 or 2880 samples per channel. The last two sizes
pack two or three CELT frames into one packet. The encoder retains its
analysis, filter memories, energy prediction and VBR state across calls.

The implementation adapts the analysis and CELT encoder from
[opus1 0.3.0](https://github.com/RealEffect/opus1/tree/13eee3ecfd9fc9b6932a4d10a72f1d24d0140627)
to the local FFT, MDCT, pulse ranking and Rust packet writer. See the
[provenance ledger](provenance.md) and [BSD notice](../LICENSES/opus1.txt).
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

Each build compares **114,096 packets** including the complete bytes and
`OPUS_GET_FINAL_RANGE` after each call.

- 99,840 packets cover mono, stereo and LFE at 48, 64, 80, 96, 112, 128,
  160 and 192 kbit/s per channel. Each supported IAMF combination runs
  twelve signals for 80 calls each. At 96 the test also covers 2.5 ms,
  5 ms and changing durations. The signals include tones, impulses, noise,
  ramps, a sweep with attacks, stereo phase inversion and silence transitions.
- 14,112 packets sweep each integer CLI bitrate from 45 through 192 at all
  four IAMF durations where each substream stays native.
- 144 packets cover digital zero at the default allocations across all six
  Opus durations.

The script also compares 40 complete 7.1.4 IAMF sequences with a libopus-only
writer at ten bitrates and four frame lengths, including mixed Rust/C
streams, pre-skip and the final trim. Results apply to these generated
signals and reference builds. SILK and hybrid mode remain outside the port.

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
