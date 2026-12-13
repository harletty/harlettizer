# Encoder performance, fourth pass

The reference is `503b4b4`, the merge of [pass three](encoder-third-pass.md).
The candidate is `d7f1d2d`. Both release builds include Opus and use the same
encoder settings. The comparison covers complete CLI runs and checks the
entire elementary stream or standalone IAMF file after timing.

## Results

Across the 14 configurations on A and B, the sum of median times fell
from **8.485 to 8.153 seconds**, or **4.1% higher throughput** and
**3.9% less elapsed time**. CPU time fell by **5.8%**. Longer runs weigh
more heavily in this total. It describes these inputs and this mix of jobs.

The speed columns give percentage changes in throughput. The last column
uses the first 480,137 samples per channel of B on two cores. Its total
time fell from 3.520 to 3.329 seconds. The other columns use eight cores.

| Case | A speed | B speed | A + B wall (s) | Speed | A + B CPU (s) | CPU saved | 2 cores |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ac3` | 5.1% | 4.4% | 0.231 → 0.221 | 4.8% | 0.398 → 0.389 | 2.3% | 0.8% |
| `stereo` | 0.5% | 1.9% | 0.142 → 0.141 | 1.1% | 0.220 → 0.216 | 1.9% | 0.8% |
| `eac3` | 6.4% | 0.8% | 0.233 → 0.224 | 3.9% | 0.402 → 0.387 | 3.7% | 2.6% |
| `joc` | 3.1% | 1.4% | 1.429 → 1.395 | 2.5% | 7.053 → 6.883 | 2.4% | 4.8% |
| `lpcm` | 29.0% | 0.4% | 0.260 → 0.223 | 16.6% | 0.430 → 0.392 | 8.9% | 5.2% |
| `flac` | 20.2% | 7.1% | 0.256 → 0.222 | 15.0% | 0.882 → 0.727 | 17.6% | 4.5% |
| `opus` | 0.1% | 4.6% | 0.525 → 0.517 | 1.7% | 2.283 → 2.246 | 1.6% | -1.6% |
| `objects` | 20.4% | 5.8% | 0.300 → 0.263 | 14.2% | 1.042 → 0.865 | 17.0% | 27.3% |
| `obj-pcm` | 2.9% | 1.1% | 0.280 → 0.274 | 2.1% | 0.526 → 0.506 | 3.8% | 3.1% |
| `obj-opus` | 2.0% | -3.8% | 0.623 → 0.621 | 0.3% | 2.619 → 2.582 | 1.4% | 2.2% |
| `ma51` | -0.4% | -0.8% | 0.493 → 0.496 | -0.5% | 2.098 → 1.992 | 5.0% | 0.3% |
| `ma71` | -1.9% | -1.1% | 0.537 → 0.546 | -1.7% | 2.545 → 2.405 | 5.5% | 5.5% |
| `dca` | 0.8% | -0.9% | 0.647 → 0.646 | 0.2% | 3.329 → 3.154 | 5.3% | 3.6% |
| `mlp` | 7.4% | 5.7% | 2.528 → 2.366 | 6.9% | 13.269 → 12.197 | 8.1% | 10.0% |
| **Total** | 5.0% | 2.3% | 8.485 → 8.153 | 4.1% | 37.095 → 34.940 | 5.8% | 5.7% |

Both FLAC modes improved on A and B. The LPCM bed result depends heavily
on the input. All ten 16-element TrueHD pairs were faster. The smaller
AC-3 and JOC differences are less conclusive.

For object Opus on B, the reference ranged from 0.187 to 3.534 seconds
and the candidate from 0.183 to 3.277 seconds. Using those medians would
give an implausible 21.8% overall gain. We repeated this case with 12 pairs
on each input and used those medians for the entire `obj-opus` row on
eight cores. The combined result is essentially flat. The Opus library
is unchanged.

Across the three DTS modes the main run saved 5.3% CPU time and lost
0.6% throughput. A separate ten-pair repeat per case and input saved
5.3% CPU time and gained 1.4% throughput (1.708 → 1.685 s). We retained
the original timings in the table. The CPU saving is reproducible.
The eight-core throughput difference is inconclusive.

## Native TrueHD Atmos and folding

These timings sit outside the primary total. C and D use pre-clustered
elements with full search. The extra case on A folds to 12 elements with
presentations enabled.

| Input | Mode | Wall (s) | Speed | CPU (s) | CPU saved |
|---|---|---:|---:|---:|---:|
| C | `immersive` | 0.689 → 0.650 | 5.9% | 3.945 → 3.694 | 6.4% |
| C | `presentations` | 0.918 → 0.886 | 3.6% | 4.994 → 4.767 | 4.5% |
| D | `immersive` | 1.271 → 1.162 | 9.3% | 7.214 → 6.522 | 9.6% |
| D | `presentations` | 1.587 → 1.486 | 6.8% | 8.489 → 7.771 | 8.5% |
| A | `cluster12` | 1.768 → 1.667 | 6.0% | 9.401 → 8.771 | 6.7% |
| C + D | `immersive` | 1.959 → 1.812 | 8.1% | 11.159 → 10.217 | 8.4% |
| C + D | `presentations` | 2.506 → 2.372 | 5.6% | 13.483 → 12.538 | 7.0% |

Harletty 0.9.0 decoded presentation 3 from all four candidate streams
on C and D. Each decoded audio file matched its source byte for byte.
The stream comparison also covers metadata and the other presentations.
Existing limitations, including [#78](https://github.com/harletty/harlettizer/issues/78),
still apply. Equality with the reference preserves existing clipping and
coding decisions on these inputs. We did not perform listening tests or
test a receiver.

## Changes

- `ce7f381` shares CRC-16 updates across AC-3, E-AC-3, FLAC and DTS.
  Each polynomial uses a 4 KiB table built at compile time. Eight byte
  contributions can be read independently. The tail uses the one-byte
  recurrence. FLAC also dispatches the model search to an AVX2 build
  when available. It keeps the portable arithmetic and model order.
- `e7b31cb` avoids true-peak interpolation on a channel when even twice
  the largest sample magnitude cannot exceed the previous peak. The
  absolute taps of each phase sum to less than 1.6. Both the check
  and the next chunk include the filter history, even across a peak reset.
  The work saved depends on the dynamics of the input.
- `f9aaeb0` reuses the previous adaptive DTS prediction when a zero
  reflection adds a zero tap and leaves the other coefficients unchanged.
  It updates the extra warm-up sample and prices the new split. A failed
  prediction cannot be reused. Checking the rounded sum against the signed
  48-bit range precedes narrowing the prediction. The last group can
  overlap the previous one because both read the original signal.
- `6793055` runs the TrueHD prefilters of four trial windows side by side.
  Each window still starts from rest. The decisions that depend on the
  previous block run in order. A fully silent trial including its context
  has a known cost. The shorter fits need at most eight autocorrelation
  sums. The same OR of coefficient magnitudes gives both the field width
  and the common shift.
- `d7f1d2d` keeps the minimum incoming JOC cost before adding each band's
  error. Traceback stops at the first predecessor that gives that cost.
  Adding the error first could hide a difference through rounding.
  The ordered fallback still handles non-plain values.

## Experiments left out

A fixed output stride in the renderer slowed stereo on both inputs in the
screening runs. An eight-channel loudness loop combined with a full scan for
the largest magnitude did more CPU work on B. The retained peak guard exits
on the first sample over the threshold. Specialising all 15 adaptive DTS
orders added about 55 KiB to the executable and increased CPU time by 2–4%
on A in screening. These timings are excluded from the main comparison.

## Protocol and checks

Linux on a Ryzen 9 9950X, Rust 1.99.0, release profile, low CPU and I/O
priorities. The machine was in use. The primary run alternates which build
goes first, with six pairs per case on A and four on B. Each time is the
median for that input. The combined times sum the two medians. Speed is
reference elapsed time divided by candidate elapsed time. CPU time is
user plus system time across threads. Changes of a few percent can move
with scheduling. No other CPU family was timed.

An earlier run overlapped workspace tests on separate cores. On A the
reference `mlp` wall times ranged from 1.92 to 3.28 s. We repeated the
whole series after the tests finished, with an even number of pairs for
each input. The earlier main run gained 5.0% in throughput and saved
7.4% in CPU time. Its 169 comparisons are excluded from the timing tables.

All 488 comparisons of these builds matched byte for byte. There were
140 main pairs, 20 additional Atmos pairs, 56 two-core pairs, 24 object Opus
repeats, 60 DTS repeats, the 169 earlier pairs and 19 additional settings
on the first 192,137
samples per channel of B. These include uncoupled AC-3, alternate
stereo rates, JOC at 448 and 1024 kb/s, 16- and 32-bit LPCM, 16-bit
FLAC with and without objects, FLAC blocks of 576, 4096 and 4608 samples,
480- and 2880-sample Opus packets, alternate lossless DTS bit depths
and 12-, 14- and 16-element TrueHD modes with fast search or presentations.

The workspace passed 852 release tests with Opus and 847 default debug
tests. The serial JOC and MLP release suites passed 179 tests combined.
New tests compare the CRC tables with a bit-at-a-time recurrence,
check quiet chunks across a peak reset, exercise prediction overflow
on overlapping groups, compare FLAC plans and residuals with the portable
search, and compare complete trial costs with separate fits.

Rust 1.87 checks passed for `hz-core`, `hz-analysis`, `hz-ac3`,
`hz-iamf`, `hz-dca` and `hz-joc`. The reference and candidate both
failed the `hz-mlp` check on the same five existing let chains.
The candidate passed that check on Rust 1.88.

## Reproduction

Use the [build instructions and helper](encoder-second-pass.md#reproduction)
with the revisions above. The [first pass](encoder-experiments.md) describes
the four 48 kHz inputs and how to generate B. A is a 49.344 s bed with
three objects and B is 20.003 s of synthetic audio with six moving objects.
C and D have 11 objects plus LFE and last 31.005 s and 60 s respectively.
For the tables we printed both time columns to six decimal places before
aggregation.

```sh
compare_encoders 8-15 "$A" --pairs 6
compare_encoders 8-15 "$B" --pairs 4
compare_encoders 8-15 "$C" --cases immersive presentations --pairs 4
compare_encoders 8-15 "$D" --cases immersive presentations --pairs 4
compare_encoders 8-15 "$A" --cases cluster12 --pairs 4
compare_encoders 8-9 "$B" --frames 480137 --pairs 4
for input in "$A" "$B"; do
    compare_encoders 8-15 "$input" --cases obj-opus --pairs 12
    compare_encoders 8-15 "$input" --cases ma51 ma71 dca --pairs 10
done
```
