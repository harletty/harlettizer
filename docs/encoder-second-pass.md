# Encoder throughput, second pass

This experiment starts at `eed9039`, **after** the first set of speedups.
The candidate is `b87de46`. Each ratio below compares the same configuration
on those two revisions. Reporting speed as the median reference wall time
divided by the median candidate wall time keeps a throughput gain distinct
from a reduction in elapsed time.

The largest repeatable gains on these inputs came from avoiding repeated
DTS-HD MA prediction work and reducing the work inside the TrueHD filter
search. On eight cores, the former ran at 1.34–1.60× and the latter at
1.20–1.27×. The shared changes also helped several bed encoders. The
smallest effects were on JOC and on object Opus. The JOC commit is
independent and can be dropped if the extra storage is unwelcome.

## Measurement

Linux on a Ryzen 9 9950X, Rust 1.99.0, default release build with Opus.
Eight physical cores in the affinity mask, low CPU and I/O priorities,
other desktop work allowed. The two-core column uses two physical cores
of the same processor. All measurements include process launch, reading
the master and writing the complete elementary stream or IAMF file.
The CLI configuration is empty. The harness alternates which build runs
first and compares the resulting bytes outside the timed interval.

Inputs A through D are as in [the first pass](encoder-experiments.md).
A is 49.344 s of 7.1.4 plus three objects, B is the 20.003 s synthetic
7.1 fixture with six moving objects. C and D are respectively 31.005 s
and 60 s of decoded TrueHD Atmos, each with 11 objects plus LFE.
All are 48 kHz. A has five pairs per configuration, B has three.
The two-core comparison has three pairs per configuration using the
first 480,137 samples per channel of B. The additional Atmos modes have
three pairs each on eight cores. The small samples leave little certainty
about differences of a few percent.

## End-to-end measurements

Times for A are seconds. CPU is user plus system time across threads.
The case names are accepted by `scripts/compare-encoders.py`. The table
uses ratios from the unrounded medians.

| Case | A wall | A CPU | A speed | B speed | B excerpt, 2 cores |
|---|---:|---:|---:|---:|---:|
| `ac3` | 0.161 → 0.134 | 0.285 → 0.251 | 1.201× | 1.019× | 1.086× |
| `stereo` | 0.086 → 0.076 | 0.153 → 0.133 | 1.135× | 1.072× | 1.031× |
| `eac3` | 0.163 → 0.132 | 0.287 → 0.248 | 1.232× | 1.075× | 1.109× |
| `joc` | 0.926 → 0.887 | 4.837 → 4.605 | 1.044× | 1.005× | 1.054× |
| `lpcm` | 0.164 → 0.136 | 0.387 → 0.305 | 1.208× | 1.202× | 1.221× |
| `flac` | 0.190 → 0.144 | 0.778 → 0.641 | 1.320× | 1.169× | 1.152× |
| `opus` | 0.347 → 0.334 | 1.620 → 1.536 | 1.039× | 1.075× | 1.009× |
| `objects` | 0.217 → 0.190 | 0.827 → 0.743 | 1.142× | 1.039× | 1.034× |
| `obj-pcm` | 0.155 → 0.136 | 0.349 → 0.323 | 1.141× | 1.010× | 0.983× |
| `obj-opus` | 0.426 → 0.425 | 1.877 → 1.846 | 1.003× | 1.035× | 0.940× |
| `ma51` | 0.523 → 0.379 | 3.018 → 1.876 | 1.379× | 1.338× | 1.947× |
| `ma71` | 0.630 → 0.423 | 3.678 → 2.282 | 1.488× | 1.387× | 1.884× |
| `dca` | 0.789 → 0.493 | 4.576 → 2.972 | 1.602× | 1.489× | 1.784× |
| `mlp` | 2.593 → 2.081 | 14.658 → 11.430 | 1.246× | 1.235× | 1.195× |

### Additional TrueHD Atmos configurations

| Input | Case | Wall seconds | CPU seconds | Speed |
|---|---|---:|---:|---:|
| C | `immersive` | 1.087 → 0.859 | 6.264 → 4.877 | 1.266× |
| C | `presentations` | 1.310 → 1.092 | 7.281 → 5.885 | 1.199× |
| D | `immersive` | 1.956 → 1.562 | 11.364 → 8.973 | 1.253× |
| D | `presentations` | 2.289 → 1.863 | 12.601 → 10.156 | 1.229× |
| A | `cluster12` | 2.524 → 2.048 | 13.976 → 11.069 | 1.232× |

The candidate was faster in all 24 eight-core DTS-HD MA pairs and in
22 of the 23 initial Atmos pairs. One run of D with presentations took
3.346 s against 2.239 s for the reference. It is included above.
A five-pair repeat on cores 8–15 gave 2.317 → 1.897 s (1.221×), with
candidate times from 1.889 to 1.926 s. All five repeats were faster.
The cause of the outlier was not established.

### Two-core sensitivity

The short B excerpt initially gave 0.983× for object LPCM and 0.940×
for object Opus. A longer run on all of B with nine alternating pairs
gave the following results on the same two cores. The small differences
are sensitive to scheduling. A two-core affinity mask on this desktop
does not establish performance on an embedded CPU.

| Case | Wall seconds | CPU seconds | Speed |
|---|---:|---:|---:|
| `obj-pcm` | 0.123 → 0.120 | 0.187 → 0.176 | 1.024× |
| `obj-opus` | 0.543 → 0.509 | 0.700 → 0.687 | 1.066× |
| `opus` | 0.516 → 0.496 | 0.687 → 0.659 | 1.041× |
| `objects` | 0.229 → 0.217 | 0.328 → 0.311 | 1.056× |

### JOC with different payload budgets

A separate sweep using the other eight cores while debug tests ran on
cores 0–7 compared the same builds on D. Each cell represents three
pairs with `ac3 --eac3 --joc --bitrate RATE`. The first 720,137 frames
include a long nearly silent opening. These small gains should be
checked on more programmes before making a general claim.

| Rate (kb/s) | First 720,137 frames | Full D | Full D CPU seconds |
|---|---:|---:|---:|
| 448 | 1.027× | 1.029× | 5.690 → 5.531 |
| 768 | 1.026× | 1.033× | 4.591 → 4.442 |
| 1024 | 1.036× | 1.049× | 4.590 → 4.366 |

## Output checks

All **228 timed pairs** matched byte for byte. This includes 112 in the main
eight-core comparison, 15 extra Atmos pairs, five Atmos repeats, 42 pairs
with two cores, 36 in the longer two-core repeat and 18 in the JOC sweep.
Harletty decoded presentation 3 of the four direct configurations on C and D.
In all four cases the decoded audio file matched the corresponding input audio file byte
for byte. This checks audio independently of the bitstream comparison.

A further 17 settings checks matched on the first 192,137 frames of B.
These included uncoupled AC-3, lower-rate stereo, stereo E-AC-3,
JOC at 448 and 1024 kb/s, 16- and 32-bit LPCM, 16-bit object FLAC,
576- and 4608-sample FLAC blocks, 480- and 2880-sample Opus packets,
24-bit 5.1 and 16-bit 7.1 DTS-HD MA, and additional 12- and 16-element
TrueHD combinations with fast search or presentations.

Identical streams preserve the original encoder's choices, including
any clipping and [presentation fallback](https://github.com/harletty/harlettizer/issues/78).
For a clustered encode the comparison is against the same cluster width
and rounding policy. No changes were made to bitrate, search effort,
object budget or decoder behaviour. The measurements do not cover
all inputs, receiver compatibility or listening tests.

The release workspace suite with Opus and its debug counterpart each
passed 841 tests. The release JOC suite without parallelism passed all 35
tests. Extra checks compare the short filters with the original
ring implementation, verify every codebook boundary, compare both
versions of the adaptive predictor with scalar sums, re-run the search
on every reused prediction in tests and check the bit writer across
all prefix widths. The LFE stays excluded from loudness measurements.

## What paid for the change

These are screening measurements on A from intermediate binaries.
The percentages below refer to sampled user cycles or to separate paired
runs, as indicated. They overlap and cannot be added together.

- **TrueHD Atmos** (`48e0b50`). In the initial 16-element profile,
  filter selection, residual generation, entropy search and fitting
  accounted for about 35%, 20%, 19% and 10% of samples respectively.
  The common feedback designs keep two residuals in registers and read
  the FIR history from contiguous windows. Specialising the FIR length
  removes the inner tap loop. Warm-up uses the same arithmetic, with
  the saturating model retained on overflow. This first step alone ran
  at 1.12× in the 16-element case and 1.22× at 12 with presentations.
  Inverting the four codebook ranges removed the width search, including
  explicit handling of the two asymmetric zero-width cases. Computing
  the exact lengths from distance to the centre lets the compiler process
  several residuals together. Each of these last two changes saved a few
  percent in the screening runs. The trial count and tie rules are unchanged.
- **DTS-HD MA** (`b2e7200`). Prediction search and channel pricing took
  about 41% and 18% of the initial 7.1.4 profile. The encoder now reuses a
  prediction made while comparing the source with the core residual
  when the samples still match after pairing. It maps through the channel
  permutation and clears the cache on each load. Each predictor order
  extends the previous direct-form coefficients. Together these changes
  gave 1.08–1.15× across the three layouts. Checking overflow across a
  batch and selecting AVX2 at runtime added another 1.17–1.20× in
  isolation. The fallback runs the portable version of the same loop.
  Summing bounded Rice quotients in 32 bits saved roughly 5% of CPU in
  two configurations, with less change to elapsed time.
- **Writing bits** (`f4cf76f`, `46df953`, `eb7ff3b`, `b2e7200`).
  The original bit writer took 13% of sampled cycles on IAMF object FLAC.
  A 64-bit accumulator now emits whole 32-bit words for contiguous
  fields. The regular writer still owns the partial byte at both ends.
  AC-3 and E-AC-3 look up mantissa widths and explicitly distinguish
  grouped placeholders from a genuine level of 128. FLAC and the
  lossless DTS layer share a Rice writer. FLAC also caches the energy of
  its fixed window. The screening run gave 1.11× for FLAC beds and
  1.18× for FLAC objects, with mixed results on stereo AC-3.
- **Input, levels and metering** (`e9439dc`, `0fac2ed`). Read each
  24-bit sample from a three-byte chunk with the byte order chosen
  before the loop. Group up to four adjacent active channels between
  loudness sub-block boundaries. Each channel retains its own filter and
  order of additions. The IAMF bed quantiser avoids a second rounding at
  unit step and converts the peak back to full scale once per block.
  Opus itself is unchanged.
- **JOC** (`b87de46`). In the initial profile the trellis used about
  20% of cycles. Cache the static code lengths, let a job cover at least
  two rows when splitting, and write full groups of eight costs into
  padded storage. Inactive lanes are overwritten or excluded by the
  existing counts. This cost an extra 768 bytes per trellis and a shared
  4,160-byte table. It gave 1.035× on A and 1.026× on B in the isolated
  four-pair screen. This is the least compelling change to carry on a
  memory-constrained target.

## Experiments left out

- Specialising the 7.1 and 7.1.4 render loops and accumulating all output
  channels of the AC-3 fold together showed essentially unchanged CPU
  time for 5.1 and stereo. Those prototypes were removed.
- Profile-guided optimisation of the reference used one pass through all
  14 cases of B for training and three pairs on A for evaluation.
  It produced identical streams, but several ratios were below one,
  including 0.85× for JOC and 0.86× for FLAC beds. The start of this
  screen overlapped another build. These data only describe
  this training set and build. No compiler flag is required for the
  source changes.
- ThinLTO on the candidate (`CARGO_PROFILE_RELEASE_LTO=thin`) was
  compared with the standard candidate on A for three pairs each,
  using the other eight physical cores while debug tests ran separately.
  All 42 pairs matched. Twelve configurations were within 4% of
  parity. The two remaining cases were slower (0.95× for object LPCM,
  0.80× for Opus beds). There was no consistent case for a build change.

## Priorities and remaining costs

1. Review the lossless predictor changes first. Both DTS-HD MA and
   TrueHD show consistent wall and CPU savings. The new DTS predictor
   dispatch needs measurements on non-AVX2 hardware. In a second profile
   on A, channel pricing still accounted for about 24% of the 7.1.4
   encoder's sampled cycles and adaptive prediction for 18%. The two
   most promising TrueHD targets remain the short feedback recurrence
   (24%) and entropy pricing (21%). Reusing an entire trial across the
   restart is unsafe without matching histories, since the real first
   block is split and the trial's first block is not.
2. The word writer is a dependency of the DTS, AC-3 and FLAC changes.
   The common input and metering changes can be tested independently.
   On LPCM beds true peak still took about 20% of sampled cycles and
   quantisation 17%. The next useful measurements would separate
   metering from encoding on smaller CPUs.
3. Treat the JOC change as optional. Its modest gain depends on budget
   pressure and the number of active channels. The trellis still took
   about 20% of samples. Skipping search steps because nearby prices
   produce identical codes would require a proof covering ties and
   rounding. No such shortcut is assumed here.

## Recheck after the IAMF default changed

The measurements above used 4096 samples for lossless IAMF and 960
for Opus. After #81, the CLI defaults to 960 samples for all three.
A separate comparison of `31d5155` and `e011968` on B used that new
default on both sides. All 30 IAMF pairs (five per case) matched byte
for byte. A single additional pair per remaining case also matched.
The updated release workspace suite passed all 842 tests with Opus.

| Case | Wall seconds | CPU seconds | Speed |
|---|---:|---:|---:|
| `lpcm` | 0.115 → 0.097 | 0.202 → 0.166 | 1.182× |
| `flac` | 0.128 → 0.109 | 0.389 → 0.352 | 1.178× |
| `opus` | 0.236 → 0.241 | 0.765 → 0.733 | 0.980× |
| `objects` | 0.139 → 0.129 | 0.377 → 0.356 | 1.085× |
| `obj-pcm` | 0.143 → 0.138 | 0.211 → 0.200 | 1.035× |
| `obj-opus` | 0.217 → 0.209 | 0.755 → 0.750 | 1.040× |

Opus bed CPU time decreased slightly while elapsed time increased.
The effect is small enough to warrant a repeat on other hardware.
To repeat this check, build the two revisions above and run
`compare_encoders 0-7 "$B" --pairs 5 --cases lpcm flac opus objects obj-pcm obj-opus`
with the helper below.

## Reproduction

Build both revisions with `cargo build --release --locked -p hz-cli --features opus`
and save each executable separately. Generate B as in the
[first experiment](encoder-experiments.md#reproduction).
Set the binary and input variables to local files. Run from the candidate
checkout with the same affinity for both binaries.

```sh
export RAYON_NUM_THREADS=6 OMP_NUM_THREADS=1
compare_encoders() {
    cores=$1
    shift
    nice -n 19 ionice -c3 taskset -c "$cores" python3 scripts/compare-encoders.py \
        "$REFERENCE" "$CANDIDATE" "$@" --raw
}
compare_encoders 0-7 "$A" --pairs 5
compare_encoders 0-7 "$B" --pairs 3
compare_encoders 0-7 "$C" --pairs 3 --cases immersive presentations
compare_encoders 0-7 "$D" --pairs 3 --cases immersive presentations
compare_encoders 0-7 "$A" --pairs 3 --cases cluster12
compare_encoders 8-15 "$D" --pairs 5 --cases presentations
compare_encoders 0-1 "$B" --pairs 3 --frames 480137
compare_encoders 0-1 "$B" --pairs 9 --cases obj-pcm obj-opus opus objects
```

Sampling used `perf record -e cycles:u -F 1500` on separate runs.
Reported shares are approximate and reflect where the compiler inlined
the code. The byte comparisons include the entire output stream.
