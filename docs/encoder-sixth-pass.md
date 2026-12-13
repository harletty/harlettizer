# Encoder performance, sixth pass

Compared with the [fifth pass](encoder-fifth-pass.md) at `cdf914f`,
candidate `d099158` reduced CPU time by **2.9%** across 14 modes and
**3.2%** in a full repeat. Throughput rose by **1.9%** and **1.8%**.
The totals weight longer jobs more heavily. All 443 comparisons matched
byte for byte.

## Results

The main series used six pairs on A and four on B. The repeat started
with B and used six pairs on each input. Both series ran on eight cores,
alternating which executable went first. The times below sum the first
series' A and B medians. CPU time is user plus system time across threads.
Speed is the percentage change in throughput. The repeat went from
8.198 to 8.056 s of wall time and from 34.672 to 33.570 CPU seconds.
The last column counts individual wins across both series at 0.1 ms
resolution. The two-core column is separate, with four pairs on the first
480,137 samples per channel of B.

| Case | Wall (s) | Speed | CPU (s) | CPU saved | Repeat speed | Repeat CPU saved | 2 cores | Faster |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ac3` | 0.224 → 0.219 | 2.5% | 0.390 → 0.378 | 3.1% | -1.0% | 2.4% | 11.0% | 16/22 |
| `stereo` | 0.141 → 0.132 | 6.7% | 0.216 → 0.207 | 4.2% | 5.2% | 4.6% | -4.9% | 20/22 |
| `eac3` | 0.218 → 0.217 | 0.5% | 0.386 → 0.376 | 2.5% | 0.5% | 2.8% | -6.5% | 13/22 |
| `joc` | 1.394 → 1.386 | 0.6% | 6.812 → 6.786 | 0.4% | 1.7% | 1.6% | -2.6% | 15/22 |
| `lpcm` | 0.214 → 0.203 | 5.3% | 0.387 → 0.378 | 2.2% | -1.4% | 2.6% | 8.2% | 11/22 |
| `flac` | 0.228 → 0.222 | 2.8% | 0.729 → 0.721 | 1.1% | 0.6% | 0.0% | 3.4% | 13/22 |
| `opus` | 0.494 → 0.499 | -1.0% | 2.223 → 2.221 | 0.1% | -1.7% | 0.8% | 2.8% | 8/22 |
| `objects` | 0.266 → 0.260 | 2.5% | 0.860 → 0.854 | 0.6% | -2.4% | 0.0% | 5.7% | 10/22 |
| `obj-pcm` | 0.251 → 0.258 | -2.8% | 0.504 → 0.490 | 2.7% | -1.0% | 2.1% | -1.2% | 13/22 |
| `obj-opus` | 0.538 → 0.543 | -0.9% | 2.612 → 2.606 | 0.3% | 0.7% | 0.2% | -1.1% | 12/22 |
| `ma51` | 0.489 → 0.485 | 0.9% | 1.950 → 1.867 | 4.2% | -0.1% | 4.3% | 5.6% | 15/22 |
| `ma71` | 0.576 → 0.558 | 3.1% | 2.357 → 2.250 | 4.5% | 1.1% | 4.2% | 12.3% | 14/22 |
| `dca` | 0.628 → 0.627 | 0.2% | 2.921 → 2.805 | 4.0% | 2.7% | 4.4% | 9.3% | 14/22 |
| `mlp` | 2.275 → 2.179 | 4.4% | 11.716 → 11.128 | 5.0% | 4.7% | 5.1% | 7.7% | 22/22 |
| **Total** | 7.935 → 7.786 | 1.9% | 34.062 → 33.068 | 2.9% | 1.8% | 3.2% | 3.9% |  |

- TrueHD with 16 elements was faster in every pair. The two runs saved
  5.0% and 5.1% CPU time.
- The three DTS layouts together saved 4.2% and 4.3% CPU time. Aggregate
  throughput improved by 1.4% and 1.3%. The 5.1 wall times were nearly flat.
- AC-3 stereo was faster in 20 pairs. The 5.1 AC-3 speed change switched
  sign between series. The JOC transform and the Opus library are unchanged.
- The short two-core run improved overall throughput by 3.9%, from 3.423
  to 3.294 s. Stereo, E-AC-3 and JOC lost throughput on that excerpt.
- Across the six IAMF modes, CPU time fell by 0.6% in both runs. Throughput
  changed by +0.3% and −0.8%. Small wall-time changes are sensitive to
  scheduling. The first run's LPCM candidate times on B spanned 0.082 to
  0.165 s. All samples are included.

Both the Opus bed and object PCM lost throughput in both main series.
We repeated these two cases with ten more pairs per input, kept separate
from the table. The Opus bed gained 1.5% in aggregate on that check,
but finished sooner in only 7 of 20 pairs. For object PCM, elapsed time
on A varied from 0.292 to 23.058 s across the builds. The repeat saved
2.2% CPU time, but the apparent 36.5% wall-time gain is unreliable.
Neither mode has a demonstrated throughput benefit.

## TrueHD and native Atmos

The candidate finished sooner in all 16 direct and multi-presentation
pairs on C and D. The 12-element fold of A is a separate measurement.

| Input | Mode | Wall (s) | Speed | CPU (s) | CPU saved |
|---|---|---:|---:|---:|---:|
| C | `immersive` | 0.651 → 0.601 | 8.4% | 3.601 → 3.356 | 6.8% |
| C | `presentations` | 0.871 → 0.851 | 2.4% | 4.661 → 4.433 | 4.9% |
| D | `immersive` | 1.128 → 1.059 | 6.5% | 6.307 → 5.984 | 5.1% |
| D | `presentations` | 1.464 → 1.390 | 5.3% | 7.554 → 7.190 | 4.8% |
| A | `cluster12` | 1.608 → 1.549 | 3.8% | 8.525 → 8.209 | 3.7% |
| C + D | `immersive` | 1.779 → 1.659 | 7.2% | 9.908 → 9.340 | 5.7% |
| C + D | `presentations` | 2.335 → 2.241 | 4.2% | 12.215 → 11.623 | 4.8% |

## Implementation

- `hz-io` reads four packed 24-bit samples at a time on x86-64 CPUs
  with SSSE3. A byte shuffle handles either byte order and an arithmetic
  shift extends the sign. Each unaligned load requires a full 16-byte
  input window and consumes 12 bytes. The existing scalar decoder handles
  the tail, short blocks and other CPUs.
- `hz-mlp` shares strided samples and their energies across destinations
  in each held interval. The last partner still has to pass the fit.
  Its residuals are only needed if there is another partner to choose.
  Two- and three-source fits accumulate independent dot products together
  in the original sample order. Unequal lengths retain the per-pair
  common prefix and the exact single-source estimator is unchanged.
- `hz-core` skips the redundant mask on a Rice field already limited to
  its width. Ordinary packed writes still check the field width and mask
  the value.
- `hz-dca` computes 32 independent adaptive predictions per group. Tap
  order, rounding and the overflow check are unchanged. The final group
  can still overlap the previous one.

In screening, eight predictions per group raised CPU time by about a
quarter in 7.1 and 7.1.4. Splitting the first four stages of the JOC
transform into fixed-size loops increased CPU time on both inputs.
A separate PCM trial relying on automatic vectorisation still issued
individual byte loads. We dropped all three experiments.

## Verification

The first 403 comparisons cover 140 primary pairs, 20 extra TrueHD pairs,
56 two-core pairs, 168 repeat pairs and the same 19 additional settings
as in the [fifth pass](encoder-fifth-pass.md#correctness).
The separate IAMF check adds 40 comparisons. Each matched byte for byte.
For both native immersive inputs the full presentation decoded to the
original PCM in direct and multi-presentation mode. Bitstream identity
on lossy modes means the reference encoder made the same output on
these inputs.

The release workspace with Opus passed 856 tests. The default debug
workspace passed 851. After a lint cleanup of the matrix loop, the
release workspace ran again and the parallel MLP debug suite passed
146 tests. The serial release run of the four changed crates passed
390 tests. New tests cover both PCM byte orders across all 16 input
alignments and lengths from 0 to 64 samples, matrix fits against
independent dot products, and overflow near the second prediction
group boundary.

Formatting passed. Clippy completed with existing warnings outside
the changes. Rust 1.88 checked the CLI with Opus. Rust 1.87 checked
`hz-core` and `hz-dca`. It rejected existing let chains in
`hz-io` (one in `project.rs`) and `hz-mlp` (five).

## Reproduction

Use the [fifth-pass protocol](encoder-fifth-pass.md#protocol) with the
revisions above. Both executables are release builds with Opus and the
same encoding options. The reference was built from `3bd847d` before
the documentation correction in `48bf182`. The two revisions have
identical code and comparison scripts.

The machine was a Ryzen 9 9950X running Linux and Rust 1.99.
The workspace tests completed before timing began. The machine was in
use and the encodes ran at low CPU and I/O priorities. We did not time
the scalar PCM path on a non-SSSE3 CPU.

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
compare_encoders 8-15 "$A" --cases opus obj-pcm --pairs 10
compare_encoders 8-15 "$B" --cases opus obj-pcm --pairs 10
```
