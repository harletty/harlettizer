# Encoder performance, twelfth pass

Compared with the [eleventh pass](encoder-eleventh-pass.md), the two
targeted modes together gained **0.81% throughput** and used **0.93% less CPU**
in the paired file run. The gains were small. The JOC
candidate finished first in all ten pairs and the TrueHD candidate
in seven. CPU time fell on both inputs in both modes.

## Changes

- **TrueHD** (`b93ccda`). Select AVX2 at runtime on supported x86-64
  CPUs for the entire entropy search. The portable and AVX2 builds
  use the same Rust function, including the width bounds, book order,
  budget and tie handling. Inline the per-book cost loop into the sweep.
  The release executable uses packed integer minima and maxima on
  256-bit registers. The [third pass](encoder-third-pass.md) tried a
  special case for forty samples. This version covers all lengths.
- **E-AC-3 JOC** (`d085372`). Save the codes of the most recent
  successful bisection step by swapping two preallocated vectors.
  A subsequent failure changes only the lower bound. If no step fits,
  recompute the existing upper bound just as before. This keeps all
  24 trials and the same payload budget. The spare buffer costs 24
  bytes per object per downmix channel plus one vector header per
  estimator, with no new allocation per frame.

## Selection

A profile of a 16-element encode on A attributed 25.75% of sampled
cycles to `choose_prepared` and 18.25% to `best_entropy_within`.
The AVX2 prototype gained 1.77% throughput and saved 1.45% CPU in
four file pairs per input. Adding the accepted-code buffer to that
prototype gained 1.07% in JOC and saved 0.82% CPU in six discard
pairs per input. These exploratory builds preceded the final tests.

We left out a residual-width bound, shared input scratch, a different
coefficient rounding implementation, a four-order predictor warm-up
and a fixed Welch window. Each gave mixed or negligible results or
was sensitive to file stalls. A smaller JOC cost table increased CPU
time on both inputs. Halving the minimum parallel job size cost 1.04%
in throughput and 1.23% in CPU.

## Measurements

Times in milliseconds sum the input medians for the paired file run.
Each percentage pair shows throughput change and CPU time saved,
using `reference wall / candidate wall - 1` and `1 - candidate CPU / reference CPU`.
CPU times include user and system time across threads. Positive values
indicate improvements. Longer jobs contribute more to the total.

| Mode | File wall (ms) | Files | Discard | Repeat | Two cores |
|---|---:|---:|---:|---:|---:|
| TrueHD, 16 elements | 1968.88 → 1954.96 | 0.71% / 0.74% | 0.58% / 1.08% | 1.05% / 1.03% | 2.84% / 1.25% |
| E-AC-3 JOC | 1291.95 → 1279.66 | 0.96% / 1.22% | 2.58% / 1.52% | 0.94% / 1.12% | 2.32% / 1.01% |
| **Both** | 3260.83 → 3234.61 | 0.81% / 0.93% | 1.38% / 1.25% | 1.01% / 1.06% | 2.65% / 1.16% |
| Native Atmos | 1497.01 → 1494.25 | 0.18% / 0.90% | 0.23% / 1.01% | — | — |
| Native with presentations | 2036.92 → 2023.37 | 0.67% / 0.50% | 0.67% / 0.70% | — | — |

The first JOC discard run gained 5.39% on B, where reference times
ranged from 0.474 to 0.541 s. The repeat gained 0.91% there. The
repeat and file results suggest about 1% on these inputs. The short
two-core runs used different excerpts from the full runs.

C and D were decoded from native TrueHD Atmos with eleven objects
and LFE. The native run with presentations gained 0.67% both with
and without writes. The default mode's wall change was smaller
than normal run-to-run variation despite a small CPU saving. The
clustered runs with presentations were also close to flat, +0.15%
with 12 elements on A and −0.03% with 16 elements on B. They saved
0.78% and 0.54% CPU respectively.

### Cross-codec control

The 14-mode file comparisons validated the streams. We exclude that
run from throughput estimates because I/O stalls dominated several
medians. For example, the unchanged DTS 5.1 reference on B took
0.157, 7.860, 12.393 and 0.156 s. In the native file series, single
encodes on C also took up to 11.93 s. We report the native medians
above alongside the separate discard run.

The 14-mode discard run used four pairs per mode on B then A. The
sum of the wall medians fell from 7.0387 to 7.0238 s (**+0.21%**
throughput) and CPU from 29.2616 to 29.1714 s (**0.31%** saved).
TrueHD gained 0.59% in throughput and JOC gained 1.18%. Unchanged
modes ranged from −2.63% to +1.48% in throughput. This spread makes
the small aggregate wall change inconclusive.

### DTS CPU cost

The 14-mode discard run showed more CPU time in all three unchanged
DTS modes. A dedicated repeat with five discard pairs per input on B
then A reproduced this result. The combined wall time was almost flat
(1.4819 → 1.4798 s, +0.14% throughput) while CPU rose **1.29%**
(5.7494 → 5.8236 s). The increases were 1.31% for 5.1, 1.05% for 7.1
and 1.47% for 7.1.4.

In two additional 7.1.4 comparisons with five discard pairs per input,
the AVX2-only prototype used 0.26% more CPU than the reference and the
final build used 0.96% more than the prototype. The corresponding
throughput changes were +0.61% and −0.20%. These builds do not change
the DTS source. Sampled functions had the same sizes and different
addresses in the executables.

Six 7.1.4 runs of A per build with `perf record -e cycles:u -c 310019`
showed more samples in lossless worker threads (79,253 → 82,302),
especially `search_prediction` (12,663 → 14,452). Core analysis
was stable (34,917 → 34,912). These are sums from flat reports with
a 0.1% reporting threshold. They locate extra work in this profile
without establishing its cause.

## Reproduction and verification

Build `98aa549` (same tree as merge `79b16f6`) and `d085372` at the
same path with `cargo build --release --locked -p hz-cli --features opus`.
Keep the executables separately. Use the [fifth-pass inputs A–D](encoder-fifth-pass.md#protocol)
on Linux with Rust 1.99 and a Ryzen 9 9950X, CPUs 8–15, six Rayon
workers, one OpenMP thread, nice 19 and idle I/O priority.
The machine was in use. No other CPU architecture was timed.

Use `scripts/compare-encoders.py` with `--raw` and six decimal places
for the wall and CPU medians. Each pair alternates which executable
runs first. Counts below are per mode per input.

- On A and B run `--cases mlp joc`. Use five file pairs in input order
  B, A. Restrict affinity to CPUs 8–9 for four file pairs on the first
  480,137 samples per channel of A and B.
- For the discard timings, set the output to `/dev/null` and keep
  the exit check while omitting the file size and comparison checks.
  Use seven pairs on A then B. Repeat with five pairs on B then A
  and `--cases joc mlp`. Discard runs check timing only.
- On C and D use `--cases immersive presentations` with five file
  pairs each. Reverse input order for five discard pairs each.
- Add three file pairs of `cluster12` on A and three of `cluster16`
  on B. Run the default 14 cases with four file pairs on A and B.

All **174 complete file pairs** matched byte for byte, including
20 targeted, 16 two-core, 20 native, six additional clustered and
112 cross-codec comparisons.

The release workspace suite with Opus passed 872 tests. The two
changed crates passed 186 release tests without parallelism and
187 debug tests with it. Parallel release tests passed on Rust 1.87
for `hz-joc` (38) and on Rust 1.88 for `hz-mlp` (149). No tests
were ignored. The bounded entropy test checks the portable and
dispatched paths against the exhaustive search, including exact
budget ties. JOC tests recompute the final codes from the chosen
price and compare them to the saved rows. Formatting and diff checks
passed. Clippy reported seven warnings on unchanged lines of `hz-mlp`.
