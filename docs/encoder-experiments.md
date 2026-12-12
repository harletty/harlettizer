# Encoder throughput experiment

This branch compares the release CLI at `d3eceec` with the experimental code
at `e4907a9`. Neither build changes the search effort, sample depth, bitrate,
metadata budget or the linked Opus library. No fast preset was used.

## Method

The benchmark measures a whole process from launch through the last write.
It alternates which executable runs first in each pair. The speed factor is
the reference median wall time divided by the candidate median. CPU time is
user plus system time summed across threads. Comparisons run outside the
timed interval and fail on an empty stream, a failed command or a differing
byte. Outputs are raw elementary streams or standalone IAMF, with an empty
configuration for both binaries.

- Linux, Ryzen 9 9950X, affinity to eight physical cores on one machine,
  low scheduling and I/O priority, active desktop, Rust 1.99.0, libopus 1.6.1.
  The primary comparison uses the default release target and repeated reads.
- A is a 48 kHz, 24-bit master with a 7.1.4 bed and three objects.
  It contains 2,368,512 frames (49.344 s). Five pairs per case.
- B uses the CLI test fixture generator with a 7.1 bed and six moving
  objects. It contains 960,137 frames at 48 kHz (20.003 s), with partial
  final units. Three pairs per case.

## Results

All 112 pairs matched byte for byte. Times are in seconds, reference → candidate.
The two time columns for A distinguish elapsed time from total CPU work.
Speed factors use the unrounded medians.

| Configuration | A wall | A CPU | A speed | B wall | B speed |
|---|---:|---:|---:|---:|---:|
| AC-3 5.1, 448 kb/s | 0.267 → 0.172 | 0.394 → 0.302 | 1.546× | 0.127 → 0.095 | 1.342× |
| AC-3 stereo, 192 kb/s | 0.110 → 0.100 | 0.200 → 0.167 | 1.106× | 0.065 → 0.063 | 1.022× |
| E-AC-3 5.1, 768 kb/s | 0.271 → 0.169 | 0.398 → 0.295 | 1.606× | 0.142 → 0.105 | 1.343× |
| E-AC-3 with JOC, 768 kb/s | 1.158 → 0.986 | 6.015 → 5.005 | 1.174× | 0.589 → 0.527 | 1.118× |
| IAMF bed, LPCM | 0.232 → 0.183 | 0.368 → 0.389 | 1.267× | 0.125 → 0.107 | 1.165× |
| IAMF bed, FLAC | 0.319 → 0.210 | 0.933 → 0.796 | 1.519× | 0.169 → 0.110 | 1.536× |
| IAMF bed, Opus | 0.515 → 0.444 | 1.655 → 1.686 | 1.162× | 0.243 → 0.194 | 1.251× |
| IAMF objects, FLAC | 0.306 → 0.229 | 1.146 → 0.850 | 1.333× | 0.140 → 0.112 | 1.258× |
| IAMF objects, LPCM | 0.222 → 0.168 | 0.445 → 0.364 | 1.324× | 0.125 → 0.106 | 1.186× |
| IAMF objects, Opus | 0.546 → 0.488 | 2.039 → 1.951 | 1.118× | 0.207 → 0.194 | 1.065× |
| DTS-HD MA 5.1, 16-bit | 0.833 → 0.602 | 5.144 → 3.172 | 1.383× | 0.374 → 0.271 | 1.381× |
| DTS-HD MA 7.1, 24-bit | 0.999 → 0.698 | 6.223 → 3.792 | 1.433× | 0.442 → 0.317 | 1.394× |
| DTS-HD MA + DTS:X 7.1.4 | 1.232 → 0.860 | 7.659 → 4.697 | 1.432× | 0.526 → 0.379 | 1.386× |
| TrueHD Atmos, 16 elements, full effort | 3.161 → 2.778 | 17.245 → 15.026 | 1.138× | 1.363 → 1.233 | 1.106× |

## TrueHD Atmos follow-up

The original `mlp` case was immersive. It used `encode --cluster 16`
without `--presentations`. Rechecking A with Harletty 0.9.0 confirmed
four substreams, 16 elements, Atmos signalling and 464 metadata payloads.
A and B both had room for all their source tracks. This left two questions
open, direct coding of existing elements and a fold with fewer output
elements than input tracks.

For the follow-up, C and D are the object presentations decoded from two
native TrueHD Atmos excerpts, each with 11 objects plus LFE. C is 31.005 s
with static positions and D is 60 s with 428 metadata events. E is a 30 s
master excerpt with 18 objects plus LFE. All are 48 kHz. The comparison
uses four alternating pairs per row on eight cores, full effort, default
release target, `d3eceec` versus `e35761b`. Decoding and inspection are
outside the timings. All 24 pairs produced byte-identical streams.

| Master | Mode | Median wall seconds, reference → candidate | Speed | Intervals carrying requested folds |
|---|---|---:|---:|---:|
| C | Direct | 1.418 → 1.114 | 1.273× | — |
| C | Direct with presentations | 1.685 → 1.351 | 1.247× | 291/291 |
| D | Direct | 2.333 → 2.030 | 1.149× | — |
| D | Direct with presentations | 2.678 → 2.335 | 1.147× | 433/563 |
| E | 19 → 16 with presentations | 1.590 → 1.405 | 1.131× | 279/282 |
| E | 19 → 12 with presentations | 1.336 → 1.142 | 1.170× | 277/282 |

Harletty reported Atmos and four substreams for every row and decoded
presentation 3 through the end. On C and D, the decoded audio files
matched the input CAF files byte for byte in both modes. E uses the usual
20-bit fold, so the quality check there compares each output to its own
reference at the same width. The 16-element run had the most timing
variation. E had many quiet objects, so the result may differ on a dense mix.

Two existing limitations apply to both builds.

- With `--presentations`, the first three substreams carry leading elements
  where the matrix cascade cannot express the requested folds. On D this
  affected 130 of 563 restart intervals, confirmed on the reference.
  The fourth substream still carries the elements and their metadata.
- Decoded metadata is identical across the two modes on C and D, but
  differs from the original masters. The position vectors matched. On C,
  all 12 initial events moved from sample 1088 to 0. The elevation flag
  differed for seven events on C and 45 on D. These differences predate
  the optimisation, as the entire streams match between builds.

To repeat the direct cases, use the script below with
`--pairs 4 --cases immersive presentations` on a pre-clustered master.
For the wider source use `--pairs 4 --cases cluster16 cluster12`.
The original `--cases mlp` comparison remains available.

## What changed

- **AC-3 and E-AC-3** (`3805212`). The original 5.1 profile spent about
  13% of CPU samples in rounding and 16% in bit allocation. Round to nearest
  even using the unit spacing of a biased float, then clamp as before.
  Reuse each channel's histogram when exponents repeat. Grouped mantissas
  still round once for the block. The test compares the fixed-point results
  with the original conversion at ties, limits and 100,000 float patterns.
- **Joint object coding** (`b48dc2d`). Count the header once with the same
  writer and count the trial matrix codes by their Huffman lengths. Only
  install the selected codes. Reuse an endpoint already known to fit when
  bracketing the price. The 24 refinement steps and the trellis stay intact.
  Test builds also serialise each trial to check the count. The gain depends
  on how often the budget binds (1,201 of 1,543 syncframes on A).
- **TrueHD** (`f8abddd`). Keep the one- and two-tap prefilter histories in
  registers. Stop on a zero-cost winner or an all-zero fitting window after
  testing the filter in force. Avoid recopying unchanged residuals. A wider
  prototype sharing forward sums between two feedback trials took 3.19 s
  versus 3.04 s on A in an early two-pair run. Specialising its feedback
  recovered some speed but the smaller change did better in the screening
  runs. The wider prototype was discarded.
- **Lossless DTS layer** (`09d0703`, uses `82eabdb`). Prediction search
  and channel pricing represented about 74% of CPU samples on A in 7.1.4.
  Precompute the sine window, accumulate independent correlation lags in
  parallel, and batch 16 adjacent integer predictions in tap order. The
  largest code alone decides if the quotient bound holds. The mean gives
  an upper starting point for the convex Rice search. Walk down, keeping
  the smaller parameter on ties. The core, layout and extension are unchanged.
- **IAMF FLAC** (`68281d7`, uses `82eabdb`). Accumulate the lags together,
  merge pairs of Rice partitions in place and solve the existing cost
  model directly. Increasing the parameter costs one bit per sample and
  saves half the previous aggregate quotient rounded up. Choose the first
  parameter where this no longer pays. Tests compare against every allowed
  parameter on both sides of each transition.
- **IAMF beds** (`17d7af9`). Render and quantise up to four units ahead on
  a dedicated thread, with ordered handoff and a synchronous fallback. The
  three extra 4096-frame 7.1.4 integer buffers cost 576 KiB. This overlaps
  work with coding and writing. It can cost more CPU time for LPCM and
  Opus. The Opus configuration and library calls are unchanged.
- **IAMF objects** (`e4907a9`). Copy directly routed bed integers when
  depths match, tracking the peak in integer units. Keep the original
  quantiser for clipping, changes of depth, and mixed signals. Objects
  still follow their gain and position paths.

## Other measurements

The table separates three additional comparisons. All speed factors are
relative to the **unmodified default release** built on this machine.
Each column uses its own paired baseline. These ratios cannot be multiplied.

1. B on two available CPUs, default build, three pairs, with the additional
   IAMF render thread still enabled.
2. A on eight CPUs, unmodified source built with
   `RUSTFLAGS="-C target-cpu=native"`, two pairs as an initial screen.
3. B on eight CPUs, experimental source with the same native option, three
   pairs. A native executable assumes this processor's instruction set. Keep
   this choice local. It does not consistently improve the portable build.

| Case in script | B, 2 CPUs | A, native only | B, changes + native |
|---|---:|---:|---:|
| `ac3` | 1.128× | 1.506× | 1.299× |
| `stereo` | 1.362× | 1.404× | 1.148× |
| `eac3` | 1.310× | 1.444× | 1.436× |
| `joc` | 1.128× | 1.225× | 1.522× |
| `lpcm` | 0.924× | 1.384× | 1.355× |
| `flac` | 1.200× | 1.247× | 1.712× |
| `opus` | 0.975× | 1.013× | 1.081× |
| `objects` | 1.186× | 0.993× | 1.356× |
| `obj-pcm` | 1.003× | — | 1.282× |
| `obj-opus` | 1.072× | — | 1.094× |
| `ma51` | 1.587× | 1.228× | 1.790× |
| `ma71` | 1.746× | 1.256× | 1.646× |
| `dca` | 1.682× | 1.280× | 1.788× |
| `mlp` | 1.090× | 1.010× | 1.131× |

All additional pairs also matched. On two CPUs the extra render thread
slowed down the LPCM bed in all three pairs. Commit `2252f88` runs the bed
render inline with a single buffer when at most two CPUs are available.
A repeat on B with five pairs gave the following results.

| Bed codec | Two CPUs, reference → inline (s) | Speed | Eight CPUs, A recheck (3 pairs) |
|---|---:|---:|---:|
| LPCM | 0.175 → 0.165 | 1.059× | 1.285× |
| FLAC | 0.391 → 0.343 | 1.141× | 1.593× |
| Opus | 0.718 → 0.739 | 0.972× | 1.215× |

LPCM and Opus on two CPUs had overlapping timing ranges. Treat these
as inconclusive. The two-CPU cutoff is an experimental choice based on
this machine. It has not been tuned on processors with three or four cores.

## Priorities for review

1. The lossless DTS search and AC-3 changes produce substantial CPU savings
   without adding workers. The shared correlation helper is needed by both
   the lossless DTS change and FLAC.
2. The FLAC partition search and IAMF object routing are independent of
   scheduling. Test those separately from the extra render thread on any
   new target. For Opus, the experiment speeds up the path around libopus.
3. The JOC change helps when payloads exceed their budget. Test at more
   bitrates before extrapolating. The smaller TrueHD change helps at full
   effort and leaves the search space intact.

At `2252f88` the release workspace suite with Opus enabled passed 837 tests. The
additional checks cover price ties, grouped prediction, sample rounding,
filter recurrence and clipping. The existing IAMF tests exercise partial
units, short reads, write failures and threaded versus inline output.

Eleven additional comparisons against the reference on the first 192,137
frames of B also matched byte for byte. These covered uncoupled AC-3,
stereo E-AC-3, JOC at 448 kb/s, 32-bit LPCM, 16-bit FLAC with and without
objects, 480-sample Opus frames, 24-bit 5.1 and 16-bit 7.1 lossless DTS,
and TrueHD with `--fast` or `--presentations` separately. These were
correctness checks only.


## Limits

Byte equality covers encoded audio, metadata, size and timing for these
inputs. It preserves any existing processing including clipping. A's
original 5.1 render for AC-3 and its 7.1.4 render for IAMF each reported
116 clipped samples. This is a relative quality check against the same
encoder. It does not establish decoder conformance or quality relative to
the master. No listening test, receiver test or long programme was used.
The sample size and shared machine make small differences uncertain.
The measurements cover the indicated configurations, excluding custom
overlays and container overhead.

## Reproduction

Build the reference and candidate from their respective revisions with
`cargo build --release --locked -p hz-cli --features opus`. Save each
executable separately. From this checkout use the following command
with paths to both binaries and a local master.

```sh
export RAYON_NUM_THREADS=6 OMP_NUM_THREADS=1
nice -n 19 ionice -c3 taskset -c 0-7 python3 scripts/compare-encoders.py \
    "$REFERENCE" "$CANDIDATE" "$MASTER" --pairs 5 --raw
```

The script uses Python 3 on Linux. Use `--cases` to select cases and
`--frames` to limit the input. Outputs are temporary files under `target/`.
To generate B after a clean candidate build, run the following from the
repository root and use `target/experiment/m.atmos` with `--pairs 3`.

```sh
mkdir -p target/experiment
export TMPDIR="$PWD/target/experiment"
cat >target/experiment/generate.rs <<'RS'
#[path = "../../crates/hz-cli/src/fixtures.rs"]
mod fixtures;
fn main() {
    fixtures::master_with(std::path::Path::new("target/experiment"), 960137, 6);
}
RS
CARGO_MANIFEST_DIR="$PWD/crates/hz-cli" nice -n 19 ionice -c3 taskset -c 0-7 \
    rustc --edition 2024 -O -A dead_code -L dependency=target/release/deps \
    --extern hz_io="$(find target/release/deps -name 'libhz_io-*.rlib' -print -quit)" \
    target/experiment/generate.rs -o target/experiment/generate
nice -n 19 ionice -c3 taskset -c 0-7 target/experiment/generate
```
