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

## Protocol

The reference was `807a961`. All stages were cumulative, built in the same
checkout with `cargo build --release --locked -p hz-cli --features hip,opus`
and `HZ_ARCH=gfx1201`. Each binary ran with the CPU default and with
`--gpu hip`. The GPU kernels were unchanged.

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
  startup. Each series has eight runs per input, engine and version. Rotate
  the first version by one on each pass through the four builds.
  The numbers below are median elapsed seconds. The totals add the two
  input medians. A saving is one minus the new time divided by the old time.

## Repeat under steadier load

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
2.503 s overall at baseline and 2.180 s after all changes. HIP took
1.352 s and 1.027 s respectively. The corresponding host CPU time
(user plus system across threads) fell from 14.213 to 12.256 s on CPU
and from 5.359 to 3.433 s with HIP.

## First series under variable load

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

## Stream checks

Separate file runs compared **all bytes** with `cmp` against the matching
CPU reference. Both inputs ran at full effort and again with `--fast`, on
CPU and HIP for each of the three changes. All 24 candidate comparisons
matched. The four baseline HIP comparisons also matched the CPU reference.
Fast and full have independent references.

| Input | Full bytes | Fast bytes |
|---|---:|---:|
| N | 39,735,120 | 39,744,760 |
| C | 24,798,844 | 24,867,680 |

The release workspace suite with Opus passed 931 tests. The release
`hz-mlp` and `hz-cli` suites with HIP and Opus passed 263 tests including
the hardware checks. These suites overlap. The new tests cover pivot
ties, a singular basis, shifted energies, cancellation near full scale,
cascade planes with padding, and changing fold levels on short units.
