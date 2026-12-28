# Licensing, provenance and patent posture

This file is normative for the project. It decides where implementation
material may come from, and it must be settled before the first line of
encoder code is written — reversing a provenance mistake later means
rewriting the affected crate from scratch.

## 1. Project license — GPL-3.0-or-later (decided)

Rationale:

- **It unlocks FFmpeg.** FFmpeg's `libavcodec/mlpenc.c` (a working
  MLP/TrueHD encoder), `ac3enc.c` and `eac3enc.c` are LGPL-2.1-or-later.
  LGPL-2.1 code may be relicensed into a GPL-3.0 project. A permissive
  (MIT/Apache) license for this project would forbid that, and would put
  the two hardest pieces — lossless MLP framing and AC-3 bit allocation —
  back on the "write from scratch" pile.

Consequence to accept: no proprietary or permissively-licensed downstream
can absorb this code without going GPL too. Given the goal is an open
alternative to a proprietary tool, that is the intended outcome.

The permissive alternative was considered and rejected: it would have
forbidden any borrowing from FFmpeg and added roughly two months to
phases A1 and B1, which would have had to be written strictly from the
specifications.

## 2. Allowed sources of implementation material

**Published specifications** (the primary source in all cases):

| Format / topic | Document |
|---|---|
| AC-3, and the dynamic range gain words | ATSC A/52 (Digital Audio Compression Standard), §7.7 and §5.4.2.8 |
| The named DRC compression characteristics (`film_light`, `film_standard`, `music_light`, `music_standard`, `speech`) | *Dolby Metadata Guide*, the format owner's published guide, in its freely downloadable edition and without a click-through agreement. **Not** A/52, which does not contain them — see `docs/drc.md`. |
| E-AC-3 | ETSI TS 102 366 |
| Joint object coding on E-AC-3 | ETSI TS 103 420 |
| AC-4 | ETSI TS 103 190-1 / -2 |
| Loudness | ITU-R BS.1770-4, EBU R 128 / Tech 3341 |
| DTS Coherent Acoustics: the core (its dialogue normalisation included), the extension substream (its peak bit rate smoothing fields included), the lossless extension | ETSI TS 102 114 V1.6.1 |
| Matroska: the container, and a DTS track (`A_DTS`) in it | IETF RFC 9559 (Matroska Media Container), and the Matroska codec mappings' `A_DTS` entry |
| ADM | ITU-R BS.2076, EBU Tech 3285 Supplement 6 (BW64) |
| Master file layout | The publicly published master-file specification |

**GPL-compatible code**, reusable directly:

| Source | License | Use |
|---|---|---|
| FFmpeg `libavcodec` (`mlpenc.c`, `ac3enc*.c`, `eac3enc.c`, `dca.c`, `dca_exss.c`, `dca_xll.c`, `dca_core.c`, `dcadec.c`, `dcadsp.c`, `dcadct.c`, `synth_filter.c`, `dcamath.h`, `dcaenc.c`, `dcaadpcm.c`, `dcadata.c`, `dcahuff.c`) and `libavutil` (`tx_template.c`, the fixed-point MDCT `dcaenc.c` calls) | LGPL-2.1-or-later | Port to Rust; keep per-file attribution |
| `truehd` crate (Rainbaby / truehdd) | Apache-2.0 | Bitstream structures, bit IO, CRC — and the decoder used as the test oracle |
| `damf` crate (harletty-bridge) | Apache-2.0 | Master-file metadata model and writers |
| `dca` crate (harletty-bridge) | Apache-2.0 | The DTS decoder used as the test oracle, behind the harness's `dca-oracle` feature; nothing ported from it. Its measurement notes, and the order in which its reader takes the DTS:X extension's fields, are where `hz-dca` read that extension's layouts from — the navigation word, the fold matrix, the height set — each checked against the reference streams and recorded in `docs/provenance.md` |
| EBU ADM Renderer (`ear`) | BSD-3-Clause | The BS.2094 common-definition speaker positions, and the reference implementation both directions of the ADM support are checked against |
| libopus (Xiph.Org) | BSD-3-Clause, with royalty-free patent licences | Optional reference for differential tests. The native `hz-opus` encoder ports selected 1.6.1 routines and tables under the same BSD terms. See [the port status](docs/opus.md) |
| [opus1 0.3.0](https://github.com/RealEffect/opus1/tree/13eee3ecfd9fc9b6932a4d10a72f1d24d0140627) | BSD-3-Clause | Adapted Rust CELT, analysis and SILK code in `hz-opus`. The source headers and [notice](LICENSES/opus1.txt) accompany the port. |
| [rusty-opus 1.2.1](https://github.com/Remade-With-Rust/rusty-opus/tree/566f9e704ba2d42a73130a58e304d102e66163f2) | BSD-3-Clause | Adapted floating-point SILK routines and downsampling filters in `hz-opus`. See the [notice](LICENSES/rusty-opus.txt). |

**The DTS:X extension** has no published specification. What this project
writes of it comes from measurements of streams, recorded alongside the `dca`
decoder that reads them, and from nothing else — in particular from no
library, SDK or tool distributed by the format owner. A field whose meaning
those measurements do not establish is written at the value the streams carry
and documented as such, never filled in from elsewhere.

**AC-4 is written from its specification alone**, ETSI TS 103 190-1 and -2 and
the attachments published with them, with the clause cited where it is
implemented. No implementation of the format is a source for this project,
whatever its licence:

- Decoders are **black boxes**: their binaries are run on a stream and what they
  report is compared. Their sources are not read, and nothing of them — code,
  table, constant — enters this repository. `hz-ac4` depends on none, not even
  for its tests.
- A decoder's notes on ambiguous clauses may be read as a list of questions. A
  reading taken from them is marked as such, because only a decoder whose
  authors read the clause for themselves can then check it.
- `oxideav-ac4`, which earlier versions of this file listed as a base, is not
  one: nothing was taken from it.
- What the specification leaves to an encoder, such as how much noise a band may
  have, comes from published papers, cited where they are used, or is our own.
- An encoder whose tuning rests on an encoder of unknown licence is neither read
  nor run: nothing it produces could be accounted for under §3.1.

Ported code must carry the original copyright line and license notice in
the file header, and the port must be recorded in `docs/provenance.md`
(file, upstream revision, what was changed). Licences that require their
text to travel with the source — the EBU ADM Renderer's BSD 3-Clause, the
`truehd` crate's Apache-2.0, and the BSD 3-Clause notices of libopus, opus1
and rusty-opus — are reproduced in `LICENSES/`.

Binaries that include the native `hz-opus` encoder contain code ported from
all three Opus sources, so they must ship with all three notices:
[libopus](LICENSES/libopus.txt), [opus1](LICENSES/opus1.txt) and
[rusty-opus](LICENSES/rusty-opus.txt). Shipping the whole `LICENSES/`
directory next to the binary, as the releases do, meets this.

## 3. Forbidden sources

- **Cavern.** Its license forbids selling any part, imposes
  attribution-on-use conditions, and is not a free software license — it
  is incompatible with GPL and with this project. **No code, no table, no
  constant may be copied from it**, and no file here may be a
  transliteration of a Cavern file.
- Any SDK, header, sample code, or documentation obtained under NDA or a
  click-through developer agreement from the format owner.
- Any output of a large language model that reproduces the above.

### 3.1 The reference encoder has to be a licensed one

The plan relies on differential testing against the proprietary encoder —
same input in, compare the output — in two places: the compression curves
that `hz-analysis::drc` can only otherwise guess at, and the delta between
our speech gate and theirs.

Such a measurement is worth exactly what the run behind it is worth, and that
is a separate question from the ones this file is otherwise about: those are
about where implementation material may come from, and this is about whether
the run that produced a number was one its owner had licensed. The rule:

> **A measurement is only admissible here if the reference encoder that
> produced it was running under a licence its owner issued.** No number, curve,
> table or test expectation may enter this repository from any other run, and
> no document here may cite one.

This is not caution about appearances. A project whose defensible position
rests on the provenance of everything in it cannot afford a measurement it
could not account for; one such number taints every clean thing derived from
it, and there is no way to prove afterwards which numbers came from where.

No licensed run has been available to this project. Consequently:

- The speech gate's delta against the reference is **not measured**, and
  `docs/speech.md` says why rather than reporting a number. It stays open
  until a licensed run is available.

The DRC characteristics were on this list and have come off it, because the
premise was wrong rather than because the rule softened. They do not need a run
of the reference encoder at all: the format owner publishes them itself (§2),
and reading a published guide is not a measurement. What a licensed run would
still buy is a check of the *dynamics* around the characteristic — attack,
release, hold — which no public document states; those stay ours, designed and
fitted here, and `docs/drc.md` says so.

## 4. What this software is for

harlettizer is provided for **interoperability and research**: so that audio
authored with free tools can be delivered in the formats that players,
receivers and decoders already understand, and so that those formats can be
studied and implemented independently. It is written from published
specifications and from the GPL-compatible sources listed in §2, and it is
provided for no other purpose.

- **It contains no key, certificate or licence material.** Where a format
  protects its metadata with a keyed digest, this project implements the
  standard algorithm and reads the key from a file on the user's own machine.
  It does not distribute a key, does not derive one, and does not help anyone
  obtain one. A stream written without a key is a valid stream whose
  protection field verifies against nothing.
- **It is not a way around anyone's licence.** Nothing here may be used to
  circumvent a technical protection measure, to evade the licence terms of a
  product, tool or service, or to obtain a right its user does not hold.
  Whoever uses this software remains responsible for the licences, the
  patents (§5) and the contracts that apply to their own use, in their own
  jurisdiction; the project makes no claim that any given use is lawful.
- **It neither decrypts nor removes protection from any content**, and it
  respects copyright. It harms no technical protection measure, and it does
  not help others to.

This is the posture of comparable projects. The VideoLAN libraries state that
they are research projects with an interoperability purpose, that they provide
no key, and that they therefore harm no technical protection measure; it is
adopted here in the same terms, for the same reasons. A contribution that would
change this posture is a contribution to a different project.

## 5. Patents

The formats implemented here are covered by patents held by their format
owner. Writing and distributing an independent implementation is lawful in
the jurisdictions where this project is developed; *using* it may require
a license from the patent holder depending on jurisdiction and use case.

The project will:

- carry a clear patent notice in the README and in the release notes;
- make no claim that use is patent-free;
- follow the posture of comparable projects (x264, FFmpeg, opus tooling):
  ship the source, let each user assess their own obligations.

## 6. Trademarks

No third-party trademark appears in the project name, binary name, crate
names, or branch names. Format names are used only descriptively and only
where necessary (e.g. "compatible with decoders implementing ETSI TS
103 420"), never as a badge of approval. Repository branch names follow
the existing house rule: generic and descriptive (`feat/mlp-encoder`,
`fix/bw64-chna`), never a format brand.

## 7. Decisions

- [x] **License: GPL-3.0-or-later.** The FFmpeg ports (`mlpenc.c`,
      `ac3enc*.c`, `eac3enc.c`) are therefore available to this project.
- [x] **Name: `harlettizer`**, crates prefixed `hz-`, published on the
      `harletty` GitHub account next to the decoder. No third-party
      trademark in the name; branch names stay generic and descriptive.
- [x] **First track after phases 1–2: Track A** (lossless MLP, then the
      immersive TrueHD presentation).
- [x] **The panner is in-tree, and there is no git dependency.** Panning
      objects onto a layout is vector-base amplitude panning over a
      triangulated layout, and `hz-render` carries one written from the
      published method (see `docs/provenance.md`), used by the clustering
      metric to judge the immersive presentation. It was a dependency on
      an external renderer for a while; that cost a git fetch at every
      first build and the whole of that renderer's dependency tree, for a
      few hundred lines of geometry, and it is gone.
