# Encoder performance, third pass

The comparison starts at `0150a79`, the merge of the second pass. The candidate is `740af12`, the code retained after dropping a separate JOC experiment. Both builds use the release profile with Opus. The current IAMF default of 960 samples applies to both. Bitrates, effort, element counts and search order are unchanged.

## Results

Encoding A and B once in each of the 14 configurations below took **10.447 → 9.220 s** across the two builds. That is **13.3% more throughput**, **11.7% less elapsed time** and **16.3% less CPU time** (46.789 → 39.149 CPU seconds). These are sums of per-input medians. Longer jobs contribute more to the total. The mix describes these inputs only.

Each case name is accepted by `scripts/compare-encoders.py`. The A and B columns show reference time divided by candidate time. The combined columns sum the two inputs before division. CPU time is user plus system time across threads. The last column uses cores 8–9 for a short prefix of B.

| Case | A speed | B speed | A + B wall (s) | Speed | A + B CPU (s) | CPU saved | 2 cores |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ac3` | 1.043× | 1.031× | 0.251 → 0.242 | 1.038× | 0.426 → 0.413 | 3.2% | 1.033× |
| `stereo` | 1.116× | 1.022× | 0.162 → 0.151 | 1.076× | 0.237 → 0.231 | 2.5% | 1.017× |
| `eac3` | 1.012× | 1.005× | 0.252 → 0.250 | 1.009× | 0.428 → 0.423 | 1.2% | 1.022× |
| `joc` | 1.019× | 1.005× | 1.535 → 1.514 | 1.014× | 7.577 → 7.497 | 1.1% | 1.013× |
| `lpcm` | 1.129× | 1.105× | 0.306 → 0.273 | 1.121× | 0.535 → 0.447 | 16.5% | 1.081× |
| `flac` | 1.126× | 0.973× | 0.295 → 0.276 | 1.069× | 1.123 → 0.952 | 15.2% | 1.752× |
| `opus` | 1.004× | 1.077× | 0.668 → 0.649 | 1.030× | 2.467 → 2.389 | 3.2% | 0.938× |
| `objects` | 1.236× | 0.952× | 0.355 → 0.319 | 1.113× | 1.264 → 1.110 | 12.2% | 1.154× |
| `obj-pcm` | 1.142× | 1.122× | 0.285 → 0.252 | 1.133× | 0.587 → 0.543 | 7.5% | 1.110× |
| `obj-opus` | 0.908× | 1.028× | 0.615 → 0.652 | 0.943× | 2.783 → 2.759 | 0.9% | 0.960× |
| `ma51` | 1.172× | 1.180× | 0.632 → 0.538 | 1.174× | 2.926 → 2.193 | 25.1% | 1.278× |
| `ma71` | 1.167× | 1.236× | 0.720 → 0.605 | 1.190× | 3.590 → 2.699 | 24.8% | 1.405× |
| `dca` | 1.240× | 1.297× | 0.930 → 0.738 | 1.260× | 4.724 → 3.532 | 25.2% | 1.476× |
| `mlp` | 1.238× | 1.262× | 3.438 → 2.761 | 1.246× | 18.122 → 13.963 | 22.9% | 1.314× |

The largest savings were in lossless prediction. The candidate won 24 of the 24 main DTS pairs and 8 of the eight 16-element Atmos pairs in elapsed time. On these inputs the JOC wall times are effectively tied, and the change to CPU time is small. Changes of a few percent can move with other desktop work. The Opus library is unchanged.

The initial `obj-opus` result fell by 5.7% in throughput despite a 0.9% reduction in CPU time. In a separate twelve-pair repeat per source, A took 0.443 → 0.439 s and B took 0.175 → 0.175 s. The combined speed change in the repeat was +0.7%. There is no reliable speedup for object Opus on this evidence. The repeat is excluded from the primary total.

## TrueHD Atmos

The main `mlp` case uses 16 elements with full search. The additional measurements below are outside the total. C and D come from native immersive streams with 11 objects plus LFE. The 12-element case on A also exercises folding.

| Input | Mode | Wall (s) | Speed | CPU (s) |
|---|---|---:|---:|---:|
| C | `immersive` | 1.069 → 0.792 | 1.351× | 5.435 → 4.083 |
| C | `presentations` | 1.328 → 1.062 | 1.251× | 6.847 → 5.617 |
| D | `immersive` | 1.718 → 1.344 | 1.278× | 9.943 → 7.595 |
| D | `presentations` | 2.074 → 1.740 | 1.191× | 11.037 → 8.890 |
| A | `cluster12` | 2.205 → 1.947 | 1.133× | 12.107 → 9.840 |

Across C and D, direct encoding gained 30.5% in throughput, or 21.4% with presentations enabled. Harletty decoded presentation 3 from each of the four direct outputs. For each one, the decoded audio matched the corresponding input audio byte for byte. The comparison with the reference also covers the encoded metadata. Existing presentation limitations such as [#78](https://github.com/harletty/harlettizer/issues/78) still apply.

## Implementation

- **Autocorrelation** (`0700dae`). The predictor fits use one implementation for 9, 13 and 16 lags. AVX2 builds accumulate independent lags in parallel, with each sum kept in ascending sample order. Long windows in the MLP fit still use the chunked path.
- **TrueHD** (`d9e2ede`). Determine both extrema in one scan, then price the four books in order with the book fixed for each sweep. Calculate FIR products once for the current and newly installed histories. Each history has its own feedback, overflow flag and residuals. The current history still wins ties. No state is carried across a restart on the strength of a trial.
- **DTS-HD MA** (`91294d1`). Extend fixed differences from one order to the next, calculate each source energy once, and share the peak between binary and Rice pricing. The AVX2 subband transform uses signed widening products. The portable transform keeps the unsigned correction.
- **FLAC** (`a9d9b29`). Batch eight adjacent linear predictions and check their representability together. OR the folded magnitudes before counting the bits for a partition. Even a full block of fourth differences fits the accumulator.
- **IAMF** (`66be7ad`). Track a peak per channel before reducing across the bed. The unit-grid quantiser uses truncation and the exact fractional distance on AVX2, including ties away from zero. Stepped grids keep the scalar path.
- **AC-3 and E-AC-3** (`740af12`). Fix the seven FFT stage sizes while preserving the original butterfly products and sums.

## Experiments left out

An additional change (`4c1bd71`) specialised the JOC step search for the five- and seven-channel downmixes. We compared it separately with its parent `740af12` on cores 8–15. Four pairs per row gave a combined 4.529 → 4.521 s and 22.642 → 22.555 CPU seconds. A change of this size does not justify the extra code.

| Source | Rate (kb/s) | Wall (s) | Speed | CPU (s) |
|---|---:|---:|---:|---:|
| D | 448 | 1.207 → 1.211 | 0.997× | 5.941 → 5.934 |
| D | 768 | 0.950 → 0.943 | 1.008× | 4.768 → 4.691 |
| D | 1024 | 0.887 → 0.898 | 0.988× | 4.591 → 4.620 |
| A | 768 | 0.956 → 0.940 | 1.016× | 4.984 → 4.937 |
| B | 768 | 0.529 → 0.529 | 1.000× | 2.358 → 2.373 |

Three other experiments were left out. An AVX2 entropy search restricted to 40-sample blocks gave 0.988× and 0.999× in screening. Splitting the JOC trellis minimum into two chains gave 0.723× and 0.753× against the previous prototype. Using a fixed input width in the AC-3 fold was also dropped after the stereo screen slowed down.

## Protocol and checks

Linux on a Ryzen 9 9950X, Rust 1.99.0, low scheduling and I/O priorities. The [first pass](encoder-experiments.md) describes the 48 kHz sources and how to generate B. A is 49.344 s of 7.1.4 with three objects, B is 20.003 s of synthetic 7.1 with six moving objects. C and D are 31.005 s and 60 s. The machine was in use during timing.

The harness runs each CLI from launch to the last write, alternates the order of the two builds and checks the entire output outside the timed interval. The two-core run uses the first 480,137 samples per channel of B. It tests less available parallelism on this CPU. Other CPU families were not benchmarked.

On cores 8–9 the two-core prefix took 4.378 → 3.618 s across all 14 configurations. The main and additional Atmos runs used cores 8–15. The short two-core samples are particularly sensitive to scheduling. On this prefix both Opus modes were slower in elapsed time, and the FLAC bed result was unusually high. Concurrent workspace tests ran on cores 0–7.

All 212 reference/candidate pairs were byte-identical across the main comparison (112), additional Atmos modes (15), two-core runs (42), settings checks (19) and object Opus repeats (24). The settings checks use the first 192,137 samples per channel of B and cover disabled coupling, different bitrates, 16- and 32-bit PCM, 16-bit object FLAC, 576/4096/4608-sample FLAC frames, 480/2880-sample Opus packets, alternate lossless depths and fast or multi-presentation encodes. Identical output preserves the existing encoder decisions on these inputs, including for lossy codecs.

An earlier screen of the build including the JOC experiment on cores 0–7 saw the reference time for D in direct mode range from 1.84 to 18.20 s, even though its CPU time stayed between 9.06 and 9.24 s. We repeated the affected cases on other cores. All 239 screening pairs and the 20 isolated JOC pairs also matched. Their timings are excluded from the final results.

The retained code passed 847 release tests with Opus. The default debug suite passed 842 tests before dropping the JOC experiment. The restored JOC code passed the debug parallel suite (36 tests) and the serial release suite (35 tests). Arithmetic checks cover lag sums against scalar dot products, both feedback histories including overflow, fixed predictor orders and split segment pricing, FLAC predictions with partial batches, quantiser ties and FFT stage outputs.

## Reproduction

Use the [second pass build instructions and comparison helper](encoder-second-pass.md#reproduction) with the two revisions above. The primary table uses the unrounded medians of five alternating pairs on A and three on B. The additional modes use three pairs each.

```sh
compare_encoders 8-15 "$A" --pairs 5
compare_encoders 8-15 "$B" --pairs 3
compare_encoders 8-15 "$C" --cases immersive presentations --pairs 3
compare_encoders 8-15 "$D" --cases immersive presentations --pairs 3
compare_encoders 8-15 "$A" --cases cluster12 --pairs 3
compare_encoders 8-9 "$B" --frames 480137 --pairs 3
compare_encoders 8-15 "$A" --cases obj-opus --pairs 12
compare_encoders 8-15 "$B" --cases obj-opus --pairs 12
```
