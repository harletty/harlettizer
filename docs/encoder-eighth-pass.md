# Encoder performance, eighth pass

> **Follow-up.** These figures describe the initial build. See the
> [stereo regression investigation](encoder-eighth-regression.md) for
> the cause, the fix and updated measurements across all 14 modes.

Candidate `dc1fc0d` saved **3.2%** and **3.1%** of total CPU time across
14 CLI modes compared with the [seventh pass](encoder-seventh-pass.md)
at `1a4a885`. Throughput rose by **0.9%** and **0.7%**. The seven modes
directly touched by the changes saved 4.1% and 4.0% CPU. All **503**
complete output comparisons matched byte for byte.

TrueHD had the most consistent throughput gain. DTS used about 8% less
CPU with mixed wall times. **AC-3 stereo slowed down** by about 5%
even in a separate repeat. The four changes are committed separately
to allow further testing before integration.

## Results

The first run used six pairs on A and four on B. The repeat started
with B and used six pairs on each input. Both used eight cores.
Wall and CPU times sum the two input medians in the first run. On the
repeat, total wall time went from 7.632 to 7.580 s and total CPU time
from 32.309 to 31.304 s. Longer encodes carry more weight in the totals.

Speed is the change in throughput for the same workload. CPU saved is
the reduction in process CPU time. Percentages use unrounded times.
The two-core column reports throughput on the first 480,137 samples per
channel of B with four pairs per mode. The final column counts faster
candidate encodes across both eight-core runs at 0.1 ms resolution.

| Case | Wall (s) | Speed | CPU (s) | CPU saved | Repeat speed | Repeat CPU saved | 2 cores | Faster |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ac3` | 0.212 → 0.213 | -0.7% | 0.331 → 0.338 | -2.0% | -0.9% | -2.2% | -0.4% | 6/22 |
| `stereo` | 0.115 → 0.122 | -5.7% | 0.188 → 0.196 | -3.9% | -4.9% | -3.3% | -1.6% | 1/22 |
| `eac3` | 0.212 → 0.212 | 0.1% | 0.331 → 0.336 | -1.5% | 0.2% | -1.7% | 0.2% | 12/22 |
| `joc` | 1.356 → 1.343 | 1.0% | 6.656 → 6.563 | 1.4% | 0.3% | 0.9% | 1.2% | 13/22 |
| `lpcm` | 0.196 → 0.193 | 1.6% | 0.351 → 0.359 | -2.3% | 0.5% | -2.0% | -1.0% | 5/22 |
| `flac` | 0.202 → 0.196 | 2.9% | 0.685 → 0.671 | 2.1% | -0.1% | 1.4% | 3.2% | 13/22 |
| `opus` | 0.479 → 0.481 | -0.4% | 2.156 → 2.155 | 0.0% | -0.2% | 0.2% | 0.9% | 14/22 |
| `objects` | 0.232 → 0.228 | 1.3% | 0.833 → 0.813 | 2.4% | -3.4% | 1.7% | 0.1% | 11/22 |
| `obj-pcm` | 0.235 → 0.249 | -5.7% | 0.472 → 0.479 | -1.5% | -1.0% | -1.2% | 9.7% | 8/22 |
| `obj-opus` | 0.553 → 0.548 | 0.9% | 2.562 → 2.565 | -0.1% | 0.7% | -0.2% | -2.4% | 15/22 |
| `ma51` | 0.495 → 0.486 | 1.8% | 1.849 → 1.698 | 8.2% | 0.6% | 8.1% | 8.6% | 13/22 |
| `ma71` | 0.549 → 0.538 | 2.0% | 2.218 → 2.034 | 8.3% | 0.0% | 8.4% | -3.0% | 11/22 |
| `dca` | 0.599 → 0.599 | 0.0% | 2.768 → 2.554 | 7.7% | -3.9% | 7.5% | 9.4% | 6/22 |
| `mlp` | 2.180 → 2.137 | 2.0% | 10.970 → 10.581 | 3.5% | 4.1% | 3.8% | 1.2% | 21/22 |
| **Total** | 7.612 → 7.545 | 0.9% | 32.369 → 31.340 | 3.2% | 0.7% | 3.1% | 1.7% |  |

- **TrueHD** with 16 elements was faster in 21 pairs. On two cores
  the full 14-mode workload took 3.048 → 2.996 s, saving 2.6% CPU.
- **DTS** across all three layouts used 8.0% and 7.9% less CPU.
  Throughput rose 1.2% in the main run and fell 1.3% on the repeat.
  The 7.1.4 run was slower in 16 pairs, despite gaining 9.4% on two
  cores. The CPU reduction is the clearest benefit.
- **JOC** used 1.4% and 0.9% less CPU. The median throughput change
  across individual pairs was only +0.2%.
- **IAMF** FLAC saved CPU in both modes. Its wall times varied.
  Object LPCM slowed down in both main runs. Bed LPCM was faster in
  the aggregate but won only five pairs. On A its reference times
  ranged from 0.095 to 0.268 s on the repeat. Opus CPU changes stayed
  within 0.2% in both modes.

### Focused repeats

Ten more pairs per mode and input on eight cores, excluded from the
main totals, gave the following sums of A and B medians.

| Case | Wall (s) | Speed | CPU (s) | CPU saved | Faster |
|---|---:|---:|---:|---:|---:|
| `flac` | 0.192 → 0.193 | -0.7% | 0.673 → 0.666 | 1.0% | 9/20 |
| `objects` | 0.252 → 0.257 | -1.7% | 0.831 → 0.815 | 2.0% | 9/20 |
| `stereo` | 0.118 → 0.124 | -5.0% | 0.191 → 0.197 | -3.3% | 2/20 |
| `ac3` | 0.214 → 0.213 | 0.5% | 0.333 → 0.337 | -1.3% | 9/20 |
| `eac3` | 0.213 → 0.214 | -0.4% | 0.334 → 0.338 | -1.4% | 7/20 |

The AC-3 stereo regression held across the three series. The candidate
won only 3 of 42 pairs. The earlier build without the FLAC change was
within 0.5% of the reference in both main stereo runs. The AC-3 source
was unchanged throughout. The measurements do not establish the cause.

## Native Atmos and additional TrueHD modes

The candidate finished sooner in all eight direct pairs and seven of
eight pairs with extra presentations. C and D combined gained **3.7%**
in throughput directly and **1.5%** with the additional presentations.
Across both modes, total wall time fell from 3.867 to 3.776 seconds,
with 2.1% less CPU time. The 12-element fold of A is a separate test.
The candidate won all four pairs in that configuration.

| Input | Mode | Wall (s) | Speed | CPU (s) | CPU saved |
|---|---|---:|---:|---:|---:|
| C | `immersive` | 0.601 → 0.580 | 3.6% | 3.294 → 3.202 | 2.8% |
| C | `presentations` | 0.821 → 0.814 | 0.8% | 4.357 → 4.294 | 1.4% |
| D | `immersive` | 1.061 → 1.023 | 3.7% | 5.915 → 5.738 | 3.0% |
| D | `presentations` | 1.384 → 1.358 | 1.9% | 7.149 → 7.036 | 1.6% |
| A | `cluster12` | 1.545 → 1.496 | 3.3% | 8.073 → 7.811 | 3.2% |
| C + D | `immersive` | 1.662 → 1.603 | 3.7% | 9.209 → 8.940 | 2.9% |
| C + D | `presentations` | 2.205 → 2.172 | 1.5% | 11.506 → 11.330 | 1.5% |

## What changed

- **DTS lossless prediction.** On x86-64 with AVX2, each signed multiply
  takes alternating 32-bit samples straight from the signal. A second
  load one sample later supplies the odd positions. Each group of 32
  predictions keeps both sets of 64-bit sums in tap order, with the
  rounding bias included once. The middle 32 bits of each sum are
  interleaved before clipping. A signed 48-bit range check covers every
  rounded sum, including overlapping groups. Short inputs and CPUs
  without AVX2 keep the portable loop.
- **TrueHD.** The interval encoder now uses the same four independent
  prefilters as the filter trials. Each window starts at rest with its
  own 512 prior samples and 40 current samples. Only those floating-point
  inputs are prepared ahead of time. The encoder still chooses filters
  and updates residual history one block at a time in decoder order.
  The split restart, incomplete groups, short histories and other frame
  sizes keep the single-block path. The four windows take about 17 KiB of
  local storage per active channel worker.
- **E-AC-3 JOC.** Weight and transpose the synthesis basis eight samples
  and four columns at a time. The input slices are reused across rows.
  The products, their positions, the padding and the budget search stay
  the same.
- **IAMF FLAC.** Predict 16 adjacent samples together, keeping the
  original tap order. Store each Rice parameter or escape width in a
  byte and derive partition lengths from the block size and predictor
  order. The first minimum is the smallest shift for which the shifted
  sum is less than twice the sample count plus one. Aligning the top
  bits and checking that inequality once replaces the division, including
  at exact ties. The same 30-bit cap applies.

An IAMF prototype unpacked the interleaved input directly into each
worker's batch and used a bounded return channel. This eliminated a
copy but reduced bed FLAC throughput by about 4% on both A and B in
screening. We discarded it before the final measurements.

## Additional measurements

The initial build at `29c7991` touched DTS, TrueHD and JOC. In 10 extra
pairs on each input against the seventh pass, its FLAC bed throughput
fell 5.4% and object FLAC fell 2.9%. CPU costs rose by 2.6% and 2.4%.
We did not establish the cause. The final candidate includes a separate
FLAC optimisation and repeats the entire comparison.

To check the small JOC effect on that initial build, we also pinned both
encoders to one core with one Rayon thread and counted user-space
instructions and cycles using `perf stat`. Across four alternating pairs
per input on A and B, the sums of medians fell by 1.4% for instructions
and 0.7% for cycles. All eight streams matched. These prototype numbers
are excluded from the final totals.

## Verification

The 503 comparisons include 140 primary pairs, 20 extra TrueHD pairs,
56 two-core pairs, 168 repeat pairs, 40 extra FLAC pairs, 60 extra
AC-3 and E-AC-3 pairs and the same 19 additional settings as in the [fifth pass](encoder-fifth-pass.md#correctness). We compared
the complete output files after timing. For lossy formats this checks
that the encoder produced the same bytes as the reference on those inputs.
For C and D, decoding presentation 3 from both modes reproduced the source
PCM byte for byte in all four cases.

The workspace passed 863 release tests with Opus and 858 default debug
tests. The serial release run of `hz-dca`, `hz-mlp` and `hz-joc` passed
280 tests. New checks cover signed overflow in every lane, rounding,
unaligned destinations and overlapping tails, the four filter designs
at window boundaries, and every weighted matrix entry and padding column
for both channel counts. The Rice shift is compared against the division
formula on both sides of each transition at all 4,608 partition lengths.

Formatting passed. Clippy completed with existing warnings outside
the changes. Rust 1.88 checked the CLI with Opus. Rust 1.87 checked
`hz-dca`, `hz-joc` and `hz-iamf`. The same five existing let chains in
`hz-mlp` still require a newer compiler.

## Separate check of the seventh pass

The [seventh pass](encoder-seventh-pass.md) had shown lower Opus bed
throughput in both main runs. We rebuilt the sixth pass and compared it
with the seventh on A and B, using 12 alternating pairs per input and
mode on eight cores. All 48 pairs matched and are excluded from the
eighth-pass totals. Bed wall time went from 0.518 to 0.516 s (+0.4%
throughput) and CPU time from 2.182 to 2.156 s (1.2% saved). The object
mode went from 0.599 to 0.603 s (-0.5% throughput). This run did not
reproduce a consistent slowdown for the bed.

## Reproduction

Use the [fifth-pass protocol](encoder-fifth-pass.md#protocol) with the
revisions above. Both executables are release builds with Opus and the
same encoding options. The reference was built from `4ce90de`. Its tree
is identical to the seventh-pass merge `1a4a885`.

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
compare_encoders 8-15 "$A" --cases flac objects --pairs 10
compare_encoders 8-15 "$B" --cases flac objects --pairs 10
compare_encoders 8-15 "$A" --cases stereo ac3 eac3 --pairs 10
compare_encoders 8-15 "$B" --cases stereo ac3 eac3 --pairs 10
```
