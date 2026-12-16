# Encoding with additional presentations

## What changed

1. **Matrix solves** (`b549dab`). Apply each pivot swap and elimination
   step to all requested outputs of the same system. Solve for the desired
   coordinates once before trying the eight common shifts and the per-channel
   choice. Recompute the system whenever a row changes the available basis.
2. **Checked audio planes** (`64536b7`). Keep the samples checked against
   the 24-bit limit. Use those planes for the Gram matrix and apply only
   the extra decorrelation steps to test a candidate. Preparation still
   measures the original checksums. Discard the cached planes on rejection,
   a change of plan, input promotion or a different channel order.
3. **Levels and peaks** (`b939958`). Get dead bits, energy and absolute
   peaks in one pass. A sum of absolute products can certify headroom
   for every output shift. When that bound is inconclusive, measure the
   actual mix. For dynamic range, mix eight frames together across layouts
   and skip zero coefficients. Keep both the source order and the power
   reduction order. The meter follows each position update while the
   restart uses its final matrix, so these two paths cannot generally
   share the same mix. A covariance approximation would also change rounding.
4. **Grouped checks** (`b9c69d5`). Reconstruct 40 frames at a time for
   the presentation checks. Keep dependent rows in order and skip zero
   gains for a whole group. XOR commutes with shifts and masks, so apply
   them once per channel after reducing the group. Pad the final group
   with zeroes, which stay zero through every row.
5. **FIR window** (`88d4c43`). Keep the eight most recent inputs
   per device lane. Start warm-up with zeroes and initialise each
   filter trial with its actual preceding samples. Preserve the integer
   product order, clipping, shifts and entropy decisions.
6. **Packet buffer** (`c49ab6f`). Validate the channel partition at
   setup and size the shared buffer for its widest substream. Keep the
   mapped output layout and packet length checks unchanged.
7. **Autocorrelation scheduling** (`ca5eda8`). Distribute the 44
   training windows per channel consecutively for each mode. For 144
   planes this takes 198 blocks of 32 threads per mode instead of 288.
   Run the restart fit in a separate block of the final pass after mode
   selection. Keep the feedback, lag sums and reflection coefficients in
   the same arithmetic order as before.

8. **Overlap on the host** (`cd7b895`). When device acceleration and
   the parallel worker pool are available, use one task to plan the new
   interval and another to write the previous result before collecting
   the next one. This order keeps slot release separate from verification
   inside the block search pool. The caller prepares and submits the
   pending interval. The scoped join replaces three OS thread creations
   per interval and preserves the existing queue limit.

## Protocol

The reference was `807a961`. All stages were cumulative, built
with `cargo build --release --locked -p hz-cli --features hip,opus`
and `HZ_ARCH=gfx1201`. Each binary ran with the CPU default and with
`--gpu hip`. Changes five through seven modify device code.
Step eight changes only host scheduling for the accelerated path.
The shared kernels were tested on HIP. CUDA was unavailable.

- N used a 12-element native master, 2,880,137 frames at 48 kHz, including
  a partial final access unit.
- C used a bed and objects with `--cluster 16`, 1,440,000 frames at 48 kHz.
- Both used `encode --config /dev/null --presentations` with the frame
  limits above and measured dynamic range. Each run checked that the
  summary reported folds for every restart interval.
- The Ryzen 9 9950X host was in use. Each process ran on logical CPUs
  8–15, nice 19, idle I/O priority, five Rayon threads and one OpenMP
  thread in the environment. The encoder also manages its own pools.
- Timings cover complete CLI processes writing to `/dev/null`, including
  startup. The four-step series has ten runs per input, engine and version.
  The starting version rotated by one on each pass through the five builds.
  The numbers below are median elapsed seconds. The totals add the two
  input medians. A saving is one minus the new time divided by the old time.

## Eight-step result

The reference and steps seven and eight ran nine times per input and
backend at full effort, rotating the starting build after every pass.
The host was busy during two passes on N with HIP. All runs are included.
The longest took 3.548 s at baseline, 1.868 s with seven changes and
1.665 s with eight.

| Engine and input | Reference | Seven changes | Eight changes |
|---|---:|---:|---:|
| CPU N | 1.42245 | 1.21658 | 1.22004 |
| CPU C | 1.04549 | 0.89828 | 0.89622 |
| HIP N | 0.72459 | 0.49474 | 0.46177 |
| HIP C | 0.64597 | 0.47829 | 0.44899 |

| Cumulative build | CPU elapsed | CPU saving vs previous | HIP elapsed | HIP saving vs previous |
|---|---:|---:|---:|---:|
| Base `807a961` | 2.46794 s | — | 1.37056 s | — |
| Seven changes | 2.11486 s | 14.31% | 0.97303 s | 29.00% |
| Eight changes | 2.11626 s | -0.07% | 0.91076 s | 6.40% |

Overall elapsed time fell **14.25% on CPU and 33.55% with HIP**.
Throughput rose 16.6% and 50.5%, respectively. Step eight left
the CPU-only path unchanged. Its measured time differed by 1.4 ms.
With HIP, median host CPU time summed over both inputs fell from
3.2006 to 2.9315 s across threads, a saving of 8.41%.

### Longer HIP runs

Six alternating pairs per effort on N extended to 5,760,137 frames.
Both eight-step files matched the corresponding baseline CPU output.

| Effort | Seven changes | Eight changes | Time saved |
|---|---:|---:|---:|
| Full | 0.767386 s | 0.705409 s | 8.08% |
| Fast | 0.734357 s | 0.656962 s | 10.54% |

### Device timeline

In a separate ROCm trace of N per version, both builds submitted 49
batches. The median time between completion event submissions fell from
7.00 to 5.43 ms. The union of kernel execution intervals covered 88.33%
of the time between the first encoder kernel start and the last finish
before the change and 94.48% after it. This measures gaps between
kernels. It gives no information about compute unit occupancy.
Blocking event waits rose from 3.6 to 13.3 ms as the CPU got further
ahead of the device.

## Earlier seven-step series

The reference and steps six and seven ran nine times each per input
and backend. Each pass rotated the first build. Compare medians within
each series. The medians include all runs, including an outlying 3.524 s HIP run on N
with step seven and 1.554 s on C with the reference.

| Engine and input | Reference | Six changes | Autocorrelation scheduling |
|---|---:|---:|---:|
| CPU N | 1.57748 | 1.31198 | 1.35518 |
| CPU C | 1.05736 | 0.89868 | 0.90250 |
| HIP N | 0.69878 | 0.48506 | 0.46959 |
| HIP C | 0.65207 | 0.46897 | 0.47312 |

| Cumulative build | CPU elapsed | CPU saving vs previous | HIP elapsed | HIP saving vs previous |
|---|---:|---:|---:|---:|
| Base `807a961` | 2.63484 s | — | 1.35085 s | — |
| Six changes | 2.21066 s | 16.10% | 0.95403 s | 29.38% |
| Autocorrelation scheduling | 2.25768 s | -2.13% | 0.94271 s | 1.19% |

Overall elapsed time fell **14.31% on CPU and 30.21% with HIP**.
Throughput rose 16.7% and 43.3%, respectively. The last change modifies
only the device kernel and its launch. The CPU path was unchanged.
Its measured time rose 2.13% in this series. Small differences are
sensitive to host load.

On HIP, N improved by 15.47 ms and C took 4.15 ms longer. In a separate
trace on N, the number of encoder kernel dispatches fell from 533 to
484. Device and host work overlap, so time saved on the device does
not translate directly into elapsed time saved.

### Longer HIP runs

Six alternating pairs per effort on N extended to 5,760,137 frames.
Both seven-step files matched the corresponding baseline CPU output.

| Effort | Six changes | Seven changes | Time saved |
|---|---:|---:|---:|
| Full | 0.976904 s | 0.846685 s | 13.33% |
| Fast | 0.839927 s | 0.836402 s | 0.42% |

The full-effort control ranged from 0.831 to 1.338 s. An earlier six-pair
trial of the same kernel change saved 0.67% at full effort and 1.10% in
fast mode. The larger gain in this run is sensitive to load.

### Device-only checks

A local HIP harness compared the old and new window schedules on
synthetic 24-bit input, silence and partial histories. The 120 cases
covered 1, 12, 17, 144 and 192 planes, lengths from 1 to 128 units,
including the 44-unit boundary, and single, fast and full modes.
The nine raw lag slots matched bitwise across all cases. A second run
compared the final reflection coefficients and order with identical
results. The harness supplied fixed mode choices for the tail.

HIP event times below cover training, remaining fits and restart fits
for a batch of 128-unit intervals. Each median uses 16 alternating pairs
after warm-up, four iterations per measurement. They exclude scoring,
mode selection, transfer and host work.

| Effort | Planes | Six-step build | Both schedule changes | Time saved |
|---|---:|---:|---:|---:|
| Full | 144 | 2.41471 ms | 1.90030 ms | 21.30% |
| Full | 192 | 3.04947 ms | 2.51678 ms | 17.47% |
| Fast | 144 | 2.38549 ms | 2.15087 ms | 9.84% |
| Fast | 192 | 2.26150 ms | 1.82033 ms | 19.51% |

## Earlier six-step series

The reference and steps four, five and six ran eight times each per
input and backend, rotating the starting build on each pass. The
four-step control was the previous installation. The same workloads
were used for the earlier series below. Compare within each series.

| Engine and input | Reference | Four host changes | FIR window | Sized packet buffer |
|---|---:|---:|---:|---:|
| CPU N | 1.43386 | 1.22194 | 1.22719 | 1.22441 |
| CPU C | 1.05663 | 0.89998 | 0.89686 | 0.90063 |
| HIP N | 0.71077 | 0.51667 | 0.48881 | 0.48746 |
| HIP C | 0.64350 | 0.47913 | 0.47274 | 0.47593 |

| Cumulative build | CPU elapsed | CPU saving vs previous | HIP elapsed | HIP saving vs previous |
|---|---:|---:|---:|---:|
| Base `807a961` | 2.49049 s | — | 1.35427 s | — |
| Four host changes | 2.12192 s | 14.80% | 0.99580 s | 26.47% |
| FIR window | 2.12405 s | -0.10% | 0.96155 s | 3.44% |
| Sized packet buffer | 2.12504 s | -0.05% | 0.96339 s | -0.19% |

Overall elapsed time fell **14.67% on CPU and 28.86% with HIP**.
Throughput rose 17.2% and 40.6%, respectively. Together the device changes
saved 3.25% over the four-step HIP build. The CPU path is unchanged by
these last two steps. The small CPU differences are consistent with noise.

The packet buffer change reduced shared memory per workgroup from
12,288 bytes for packet data to 192 bytes per channel of the widest
substream. Its elapsed time improved slightly on N and regressed on C.
The host was in use, with individual HIP runs on C as long as 1.11 s.
There is no reliable end-to-end speedup attributable to this step alone.

### Longer HIP runs

N extended to 5,760,137 frames at 48 kHz. Six alternating pairs per
effort compared the four-step binary with the six-step binary.

| Effort | Four host changes | All six changes | Time saved |
|---|---:|---:|---:|
| Full | 0.831145 s | 0.790652 s | 4.87% |
| Fast | 0.762588 s | 0.750118 s | 1.64% |

## Earlier four-step series

| Engine and input | Reference | Matrix solves | Checked planes | Levels and peaks | Grouped checks |
|---|---:|---:|---:|---:|---:|
| CPU N | 1.44667 | 1.40495 | 1.30427 | 1.25976 | 1.23794 |
| CPU C | 1.04842 | 1.01490 | 0.94367 | 0.90349 | 0.89434 |
| HIP N | 0.71172 | 0.69659 | 0.54901 | 0.53794 | 0.51204 |
| HIP C | 0.63793 | 0.62370 | 0.52070 | 0.48819 | 0.46866 |

| Cumulative build | CPU elapsed | CPU saving vs previous | HIP elapsed | HIP saving vs previous |
|---|---:|---:|---:|---:|
| Base `807a961` | 2.495 s | — | 1.350 s | — |
| Matrix solves | 2.420 s | 3.02% | 1.320 s | 2.18% |
| Checked planes | 2.248 s | 7.10% | 1.070 s | 18.98% |
| Levels and peaks | 2.163 s | 3.77% | 1.026 s | 4.07% |
| Grouped checks | 2.132 s | 1.43% | 0.981 s | 4.43% |

Overall elapsed time fell **14.54% on CPU and 27.34% with HIP**.
Throughput rose 17.0% and 37.6%, respectively.
Host CPU time (user and system time summed across threads) changed
from 14.172 s to 12.052 s on CPU and
from 5.315 s to 3.200 s with HIP.

The timings exclude source decoding, output storage and remuxing.
Small differences are sensitive to load on this shared host. Two earlier
trials of the fourth step alone saved 2.47% and 2.63% on CPU,
and 4.30% and 5.31% with HIP (six runs per cell in each series).

## Stream checks

Separate file runs compared **all bytes** with `cmp` against the matching
CPU reference. Both inputs ran at full effort and again with `--fast`, on
CPU and HIP for each of the eight changes. All 64 candidate comparisons
matched across the series. The last series also repeated all eight
checks for step seven and the four baseline HIP comparisons.
Fast and full have independent references.

| Input | Full bytes | Fast bytes |
|---|---:|---:|
| N | 39,735,120 | 39,744,760 |
| C | 24,798,844 | 24,867,680 |

The two longer HIP encodes matched the baseline CPU build across
81,186,488 bytes at full effort and 81,201,394 bytes with `--fast`.
An overlay test used 13 mono 24-bit WAVs at 48 kHz, one trailing source
and 480,137 frames. The installed CPU and verified HIP encodes matched
the previous seven-step CPU build across all 4,558,740 bytes.

The release `hz-mlp` and `hz-cli` suites with HIP and Opus passed
264 tests including the hardware checks. The new tests cover pivot
ties, a singular basis, shifted energies, cancellation near full scale,
cascade planes with padding, changing fold levels on short units, and
grouped checks against a scalar reference for lengths from 0 to 160.

## Earlier measurements of the first three steps

These two series used eight runs per cell and four builds. They predate
the grouped checks and are included to show variation under load.

### Repeat under steadier load

| Engine and input | Reference | Matrix solves | Checked planes | Levels and peaks |
|---|---:|---:|---:|---:|
| CPU N | 1.44682 | 1.40186 | 1.30453 | 1.26320 |
| CPU C | 1.05614 | 1.04018 | 0.95185 | 0.91707 |
| HIP N | 0.71672 | 0.70689 | 0.55478 | 0.54033 |
| HIP C | 0.63572 | 0.62330 | 0.51238 | 0.48648 |

| Elapsed time saved | Matrix solves | Checked planes | Levels and peaks | All three |
|---|---:|---:|---:|---:|
| CPU | 2.43% | 7.60% | 3.37% | 12.89% |
| HIP | 1.65% | 19.77% | 3.78% | 24.08% |

Each step is relative to the preceding build. CPU processing took
2.503 s overall at baseline and 2.180 s after three changes. HIP took
1.352 s and 1.027 s respectively. The corresponding host CPU time
(user plus system across threads) fell from 14.213 to 12.256 s on CPU
and from 5.359 to 3.433 s with HIP.

### First series under variable load

| Engine and input | Reference | Matrix solves | Checked planes | Levels and peaks |
|---|---:|---:|---:|---:|
| CPU N | 1.47049 | 1.41657 | 1.34993 | 1.27909 |
| CPU C | 1.06150 | 1.06956 | 1.24840 | 1.07170 |
| HIP N | 1.18870 | 1.20992 | 0.82357 | 0.91228 |
| HIP C | 0.69259 | 0.66973 | 0.53426 | 0.55345 |

The first series saved 7.16% elapsed time on CPU and 22.09% on HIP
overall. Its baseline HIP runs on N ranged from 0.827 to 1.815 s.
The corresponding repeat spanned 0.701 to 0.749 s. C was slightly
slower on CPU in the first series. The individual small gains are
sensitive to host load. These measurements do not include source
decoding, output storage or remuxing.
