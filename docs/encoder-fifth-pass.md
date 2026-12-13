# Encoder performance, fifth pass

We compared candidate `1db2669` with `cd6ac98` on 14 CLI configurations.
The sum of median CPU times fell by **2.1%** on the first run and **2.2%**
on a full repeat. Throughput rose by **3.0%** and **1.5%** respectively.
The five directly changed modes alone saved 2.8% CPU in both runs.
Longer encodes contribute more to these totals. All 403 comparisons
matched byte for byte.

## Results

The first run used six pairs on A and four on B. The repeat used six
pairs on each, starting with B. Both used eight cores. Each time in the
table is the sum of the A and B medians from the first run. On the repeat,
the overall wall time went from 7.916 to 7.797 s and CPU time from
34.375 to 33.628 s. The two-core column shows throughput on the first
480,137 samples per channel of B, four pairs per case. The final column
counts faster candidate runs across the 22 eight-core pairs per case,
using wall times printed to 0.1 ms.

| Case | Wall (s) | Speed | CPU (s) | CPU saved | Repeat speed | Repeat CPU saved | 2 cores | Faster |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ac3` | 0.220 → 0.219 | 0.7% | 0.385 → 0.383 | 0.3% | -0.2% | 0.0% | 0.0% | 8/22 |
| `stereo` | 0.139 → 0.139 | -0.3% | 0.214 → 0.215 | -0.3% | -0.1% | -0.2% | -0.6% | 11/22 |
| `eac3` | 0.219 → 0.217 | 1.1% | 0.384 → 0.382 | 0.5% | 3.5% | 0.0% | -0.7% | 13/22 |
| `joc` | 1.381 → 1.364 | 1.3% | 6.823 → 6.703 | 1.8% | 1.2% | 1.8% | 1.9% | 18/22 |
| `lpcm` | 0.256 → 0.223 | 15.0% | 0.397 → 0.403 | -1.5% | -4.4% | 0.1% | 3.3% | 12/22 |
| `flac` | 0.195 → 0.195 | -0.1% | 0.722 → 0.726 | -0.6% | 2.7% | -0.3% | -9.7% | 15/22 |
| `opus` | 0.483 → 0.483 | 0.0% | 2.197 → 2.187 | 0.5% | 0.6% | 0.5% | -4.4% | 14/22 |
| `objects` | 0.241 → 0.245 | -1.5% | 0.857 → 0.860 | -0.4% | -2.9% | -0.3% | -5.2% | 6/22 |
| `obj-pcm` | 0.253 → 0.258 | -1.7% | 0.498 → 0.502 | -0.9% | 11.5% | 0.2% | 1.6% | 13/22 |
| `obj-opus` | 0.543 → 0.541 | 0.4% | 2.572 → 2.569 | 0.1% | -0.5% | 0.1% | 1.0% | 10/22 |
| `ma51` | 0.498 → 0.495 | 0.5% | 1.948 → 1.918 | 1.6% | 1.1% | 1.6% | 4.4% | 14/22 |
| `ma71` | 0.544 → 0.553 | -1.6% | 2.351 → 2.307 | 1.9% | -0.7% | 2.0% | -1.0% | 9/22 |
| `dca` | 0.812 → 0.669 | 21.4% | 3.121 → 2.904 | 7.0% | 5.0% | 6.3% | 2.5% | 21/22 |
| `mlp` | 2.317 → 2.266 | 2.3% | 11.997 → 11.682 | 2.6% | 2.1% | 2.9% | 3.4% | 21/22 |
| **Total** | 8.102 → 7.867 | 3.0% | 34.467 → 33.740 | 2.1% | 1.5% | 2.2% | 1.1% |  |

- **DTS 7.1.4** (`dca`) was faster in 21 pairs. On A alone the reference
  median went from 0.601 s to 0.434 s between runs. The CPU savings
  of 7.0% and 6.3% are more consistent than the throughput figures.
  The median speed gain across individual pairs was 9.3%.
- **DTS 5.1 and 7.1** both saved CPU time. The 7.1 mode lost 1.6% and
  0.7% in throughput. We kept the shared path for the CPU reduction and
  the simpler routing. There is no evidence for a 7.1 speedup.
- **TrueHD** with 16 elements (`mlp`) improved in 21 pairs. **JOC**
  improved in 18, with the same 1.8% CPU saving in both runs.
- The other nine modes are controls. The candidate LPCM times on A
  ranged from 0.108 to 1.406 s in the first run. The apparent 15.0%
  gain became a 4.4% loss on the repeat. Object FLAC (`objects`) was
  slightly slower in both runs. Its CPU change stayed below 0.5%.
  No changes to the IAMF, plain AC-3 or plain E-AC-3 paths are claimed.
- On two cores the total fell from 3.311 to 3.276 s, with 2.0% less CPU
  time. The short FLAC and Opus bed runs lost throughput in that sample.

## Native Atmos and additional TrueHD modes

All eight direct encodes of C and D and seven of the eight encodes with
additional presentations finished sooner. Across both modes, the sum of
medians went from 4.147 to 4.065 seconds, a 2.0% throughput gain with
2.8% less CPU time. The 12-element fold of A is a separate check.

| Input | Case | Wall (s) | Speed | CPU (s) | CPU saved |
|---|---|---:|---:|---:|---:|
| C | `immersive` | 0.653 → 0.645 | 1.1% | 3.672 → 3.572 | 2.7% |
| C | `presentations` | 0.887 → 0.870 | 2.0% | 4.709 → 4.611 | 2.1% |
| D | `immersive` | 1.140 → 1.106 | 3.0% | 6.433 → 6.241 | 3.0% |
| D | `presentations` | 1.468 → 1.444 | 1.6% | 7.689 → 7.459 | 3.0% |
| A | `cluster12` | 1.639 → 1.599 | 2.5% | 8.650 → 8.455 | 2.3% |
| C + D | `immersive` | 1.792 → 1.752 | 2.3% | 10.105 → 9.813 | 2.9% |
| C + D | `presentations` | 2.355 → 2.314 | 1.8% | 12.398 → 12.070 | 2.7% |

## What changed

- `9021f32` replaces the dense 7.1 and 7.1.4 selection matrices with
  channel indexing. Non-finite samples still take the original dense
  path. The limiter sees the height composite formed in double precision
  before rounding. The 5.1 path accumulates six sums in source order.
  All three modes reuse the render buffer for block quantisation.
- `a3f2951` reuses the second filter's taps while its design and shift
  stay fixed. The integer predictor skips inactive feedback and adds
  the newest feedback term last. Coefficients keep the same rounding
  and saturation. The entropy search reduces the entire block for its
  extrema. For the third book and positive widths, folding around
  −½ before adding half a bin gives the same distance. Width zero
  still measures distance from zero.
- `1db2669` keeps the codes from a successful final JOC budget trial.
  If that trial fails, it recomputes the successful upper bound as
  before. The parallel search groups at least four channel trades per
  split. The search still takes all 24 bisection steps.

Screening also covered a six-channel AC-3 fold, a different rounding path
for PCM, and two changes to FLAC Rice planning. The AC-3 timing differences
were small. The PCM change increased CPU time on both inputs. Neither FLAC
experiment showed a consistent gain across modes. These changes were dropped.

## Protocol

The [input descriptions](encoder-experiments.md) and
[build instructions](encoder-second-pass.md#reproduction) apply here.
The reference executable was built from `71085ea`, whose tree is identical
to the [fourth-pass](encoder-fourth-pass.md) merge `cd6ac98`. Both release
builds include Opus. The tests use complete CLI processes on a Ryzen 9 9950X
under Linux with Rust 1.99, low CPU and I/O priorities and fixed CPU
affinity. The environment sets `RAYON_NUM_THREADS=6` and `OMP_NUM_THREADS=1`.
Workspace tests finished before the timed runs. The computer
was in use. No other processor was timed.

A is a 49.344 s bed with three objects. B is a 20.003 s synthetic input
with six moving objects. C and D are 31.005 s and 60 s native immersive
inputs with 11 objects plus LFE. All four use 48 kHz. Each pair alternates
which build runs first. The comparison helper checks each complete output
after timing. The tables use medians for each input, printed to six decimal
places before aggregation. CPU time includes user and system time across
all threads. Speed is the percentage change in throughput.

Run these commands from the candidate checkout with `REFERENCE` and
`CANDIDATE` set to the saved executables. The local copy prints both wall
and CPU medians to six decimal places. The raw wall pairs retain four
decimal places for the faster-run counts.

```sh
export RAYON_NUM_THREADS=6 OMP_NUM_THREADS=1
mkdir -p target/experiment
sed 's/:7.3f/:10.6f/g' scripts/compare-encoders.py > target/experiment/compare.py
compare_encoders() {
    cores=$1
    shift
    nice -n 19 ionice -c3 taskset -c "$cores" python3 target/experiment/compare.py \
        "$REFERENCE" "$CANDIDATE" "$@" --raw
}
compare_encoders 8-15 "$A" --pairs 6
compare_encoders 8-15 "$B" --pairs 4
compare_encoders 8-15 "$C" --cases immersive presentations --pairs 4
compare_encoders 8-15 "$D" --cases immersive presentations --pairs 4
compare_encoders 8-15 "$A" --cases cluster12 --pairs 4
compare_encoders 8-9 "$B" --frames 480137 --pairs 4
compare_encoders 8-15 "$B" --pairs 6
compare_encoders 8-15 "$A" --pairs 6
```

## Correctness

All **403 comparisons** of the selected implementation with the reference
matched byte for byte. There were 140 primary pairs, 20 extra TrueHD pairs,
56 two-core pairs, 168 repeat pairs and 19 additional settings.

The 19 extra settings cover uncoupled AC-3, alternate stereo rates,
JOC at 448 and 1024 kb/s, 16- and 32-bit LPCM, 16-bit FLAC with and
without objects, 576/4096/4608-sample FLAC frames, 480/2880-sample
Opus packets, the other DTS bit depths for 5.1 and 7.1, and 12-, 14-
and 16-element TrueHD encodes with fast search or presentations. These
checks use the first 192,137 samples per channel of B.

For C and D, decoding presentation 3 from both modes reproduced the source
PCM byte for byte in all four cases. For lossy formats the byte comparison
checks that the encoder has kept the reference output on these inputs.

The workspace passed 854 release tests with Opus and 849 default debug
tests. The serial JOC and MLP release suites passed 180 tests. New tests
compare the DTS limiter inputs against dense routing on all three layouts,
including non-finite inputs, and check both sides of each half-bin in the
third Huffman book against the checked cost function.

Formatting passed. Clippy completed with existing warnings outside the
changed lines. Rust 1.88 checked the CLI with Opus. Rust 1.87 checked
parallel JOC and still rejected the same five existing let chains in
`hz-mlp` as in the fourth pass.
