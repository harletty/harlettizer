# Encoder performance, seventh pass

We compared candidate `58d8f46` with the [sixth pass](encoder-sixth-pass.md)
at `650b278`. AC-3 stereo was faster in **22 of 22** eight-core pairs.
Across the 14 modes, CPU time fell by **1.3%** and **1.1%** on successive
runs. Overall throughput changed by **+0.8%** and **-0.3%**. The data
support a CPU saving, with a clear speed gain confined to specific modes.
All **403** output comparisons matched byte for byte.

## Results

The first run used six pairs on A and four on B. The repeat started
with B and used six pairs on each input. Both used eight cores.
Wall and CPU times sum the two input medians in the first run. On the
repeat, total wall time went from 7.729 to 7.751 s and total CPU time
from 32.762 to 32.394 s. Longer encodes carry more weight in the totals.

Speed is the change in throughput for the same workload. CPU saved is
the reduction in process CPU time. Percentages use unrounded times.
The two-core column reports throughput on the first 480,137 samples per
channel of B with four pairs per mode. The final column counts faster
candidate encodes across both eight-core runs at 0.1 ms resolution.

| Case | Wall (s) | Speed | CPU (s) | CPU saved | Repeat speed | Repeat CPU saved | 2 cores | Faster |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ac3` | 0.218 → 0.217 | 0.3% | 0.374 → 0.333 | 11.0% | 1.2% | 11.2% | -0.2% | 15/22 |
| `stereo` | 0.130 → 0.116 | 11.7% | 0.205 → 0.190 | 7.2% | 12.0% | 7.4% | 4.4% | 22/22 |
| `eac3` | 0.215 → 0.213 | 0.7% | 0.374 → 0.334 | 10.7% | 1.1% | 10.9% | -0.1% | 12/22 |
| `joc` | 1.378 → 1.368 | 0.7% | 6.763 → 6.721 | 0.6% | -0.3% | -0.3% | -1.0% | 14/22 |
| `lpcm` | 0.214 → 0.214 | 0.0% | 0.375 → 0.350 | 6.7% | -1.8% | 6.9% | 7.8% | 13/22 |
| `flac` | 0.205 → 0.205 | -0.3% | 0.707 → 0.673 | 4.7% | 2.0% | 4.6% | 10.0% | 12/22 |
| `opus` | 0.524 → 0.532 | -1.5% | 2.183 → 2.157 | 1.2% | -1.6% | 1.2% | -2.2% | 11/22 |
| `objects` | 0.257 → 0.255 | 0.8% | 0.840 → 0.825 | 1.9% | -1.3% | 2.4% | -0.8% | 12/22 |
| `obj-pcm` | 0.286 → 0.262 | 9.0% | 0.486 → 0.475 | 2.4% | -8.4% | 1.8% | 3.8% | 12/22 |
| `obj-opus` | 0.587 → 0.597 | -1.6% | 2.536 → 2.533 | 0.1% | 0.1% | 0.2% | -3.3% | 9/22 |
| `ma51` | 0.483 → 0.482 | 0.4% | 1.834 → 1.834 | 0.0% | -0.9% | 0.0% | 3.3% | 10/22 |
| `ma71` | 0.533 → 0.530 | 0.6% | 2.209 → 2.200 | 0.4% | -2.6% | 0.4% | -0.7% | 9/22 |
| `dca` | 0.587 → 0.591 | -0.8% | 2.778 → 2.765 | 0.5% | -0.3% | 0.5% | -0.4% | 13/22 |
| `mlp` | 2.193 → 2.167 | 1.2% | 11.125 → 10.974 | 1.4% | 0.8% | 1.3% | 1.1% | 17/22 |
| **Total** | 7.810 → 7.752 | 0.8% | 32.789 → 32.364 | 1.3% | -0.3% | 1.1% | 0.3% |  |

- **AC-3 stereo** gained 11.7% and 12.0% in throughput. In 5.1,
  AC-3 and E-AC-3 saved about 11% CPU each, with throughput gains
  of 0.3% to 1.2%. JOC showed no consistent change.
- **IAMF** with an LPCM or FLAC bed saved about 7% and 5% CPU
  respectively. Wall times varied widely. On A the first LPCM run
  ranged from 0.100 to 0.349 s for the reference. The object PCM
  throughput gain of 9.0% became an 8.4% loss on the repeat.
- **Opus** bed throughput fell in both runs and on two cores. The
  candidate won 11 of 22 eight-core pairs and the median change across
  individual pairs was +0.2%. The aggregate slowdown merits retesting
  on an idle host. There is no reliable speed gain for either Opus mode.
- **DTS** across all three layouts used 0.3% less CPU on both runs.
  Aggregate throughput was flat on the first run and down 1.3% on
  the repeat. **TrueHD** with 16 elements was faster in 17 pairs and
  used 1.4% and 1.3% less CPU.
- On **two cores**, total wall time went from 3.087 to 3.078 s,
  with 0.9% less CPU time. The short bed FLAC and LPCM runs saw the
  largest gains in that configuration.

## TrueHD and native Atmos

Across C and D the candidate finished sooner in six of eight direct
pairs and six of eight pairs with additional presentations. Together
the four medians fell from 3.857 to 3.815 seconds. The 1.1% gain is
small and limited to these inputs. The 12-element fold of A is a
separate measurement.

| Input | Mode | Wall (s) | Speed | CPU (s) | CPU saved |
|---|---|---:|---:|---:|---:|
| C | `immersive` | 0.611 → 0.601 | 1.6% | 3.353 → 3.304 | 1.4% |
| C | `presentations` | 0.830 → 0.823 | 0.9% | 4.401 → 4.345 | 1.3% |
| D | `immersive` | 1.052 → 1.039 | 1.2% | 5.893 → 5.817 | 1.3% |
| D | `presentations` | 1.363 → 1.351 | 0.9% | 7.118 → 7.062 | 0.8% |
| A | `cluster12` | 1.559 → 1.531 | 1.8% | 8.167 → 8.034 | 1.6% |
| C + D | `immersive` | 1.663 → 1.641 | 1.4% | 9.246 → 9.121 | 1.4% |
| C + D | `presentations` | 2.193 → 2.174 | 0.9% | 11.519 → 11.407 | 1.0% |

## Changes

- The AC-3 and E-AC-3 render stage now folds each frame to two or six
  channels with independent output sums. Each channel accumulates the
  same eight source products in the same order. Peaks and counts of
  samples beyond full scale are combined once per block. The encoder
  still receives the same clamped samples.
- The loudness meter uses a four-channel AVX2 build for contiguous
  groups of four active channels on supported x86-64 CPUs. Each
  recurrence runs in sample order. Excluded channels stay excluded.
  The true-peak meter skips interpolation when the entire line,
  including its history, stays within 60% of the current peak. Each
  phase has a sum of absolute taps below 1.6, so the reconstructed
  magnitude stays below 96% of the peak for a positive finite peak.
- The unit-step quantiser converts four doubles to integers at once
  on AVX2. It checks the fractional part after truncation to round
  exact ties away from zero. The peak and clipping checks still precede
  saturation. NaNs count as clipped and convert to zero. Custom grids
  outside the conversion range use the portable code.
- TrueHD predictor fitting uses a fixed-size copy for each order.
  When the maximum shift leaves at least one full coefficient unit
  of headroom, that shift already fits. The original logarithm decides
  the remaining cases, including those near a power of two.

Two partial vector conversion experiments increased CPU time on the
PCM bed. The retained version keeps the entire rounding and saturation
loop in vectors. Moving the sample subtraction inside the TrueHD feedback
shift slowed the native input in screening. Combining the first two
DTS Rice prices made little difference beyond the shared quantiser change.
Both experiments were dropped.

## Validation

The 403 comparisons include 140 primary pairs, 20 extra TrueHD pairs,
56 two-core pairs, 168 repeat pairs and the same 19 additional settings
as in the [fifth pass](encoder-fifth-pass.md#correctness). Each complete
encoded stream or IAMF file was checked after timing. For the two native
immersive masters, decoding presentation 3 from both modes reproduced the
source PCM in all four cases. For lossy formats the byte checks show that
the encoder produced the same output as the reference on those inputs.

The workspace passed 859 release tests with Opus and 854 default debug
tests. The serial release run of `hz-analysis`, `hz-programme` and
`hz-mlp` passed 228 tests. Checks include the two folds against the
previous dot products, pre-clipping peaks and counts, the interpolation
threshold and tail history, and predictor shifts at field boundaries.
Quantisation checks cover ties and their neighbours, custom scales,
random floating-point bit patterns, non-finite inputs and saturation.

Formatting passed. Clippy completed with existing warnings outside
the changes. Rust 1.88 checked the CLI with Opus and Rust 1.87 checked
`hz-analysis`. The latter toolchain still rejected five existing let
chains in `hz-mlp`.

## Reproduction

Use the [fifth-pass protocol](encoder-fifth-pass.md#protocol) with the
revisions above. Both executables are release builds with Opus and the
same encoding options. The reference was built from `ddfd41c`. Its tree
is identical to the sixth-pass merge `650b278`.

The machine was a Ryzen 9 9950X running Linux and Rust 1.99.
The workspace tests completed before timing began. The machine was in
use and the encodes ran at low CPU and I/O priorities. We did not time
other CPU families or the portable code on a machine without AVX2.
Both builds used the local system linker.

Use the [four 48 kHz inputs](encoder-experiments.md#reproduction).
A has a bed and three objects, B is synthetic with six moving objects,
and C and D are native immersive masters with 11 objects plus LFE.
Set `REFERENCE` and `CANDIDATE` to the saved executables and run the
following from the candidate checkout.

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
