# Taking the grid back out of a path

A delivery payload rounds an object's position to a coarse grid — one part in
62 across the room, one in 15 up it — and states an update when the code
changes. A slow movement read back from one is a staircase: the object stands
still, crosses a step in 32 ms, and stands still again. `hz_programme::curve`
looks for the movement that was rounded and draws it instead.

It is an option, `--curves`, of `encode`, `ac3`, `iamf` and `convert`, and it
is **off unless asked for**: without it no path is redrawn, and every one of them
writes the master's own updates, one for one, but for what a payload has no way to
say: see [`docs/adm.md`](adm.md). `cargo xtask curves` measures it.

## What the material looks like

On real masters:

- while an object is in the middle of a movement it stands still for about 60 %
  of the 32 ms blocks (27 % in one master);
- six holds in seven follow a move of *one* step. The staircase is
  mostly the grid's, and not updates that came too seldom, which would show as
  holds after moves of several.

The second point is what decides the method: if the holds are the grid's, the
true position was within half a step of the played one the whole time.

## The method

Each axis is rounded on its own, so each is redrawn on its own.

1. **Cut** at whatever a movement does not cross: a jump, a silence, a change
   of rendering mode, an update with no ramp, a hold much longer than the pace
   around it.
2. **Leave alone** an axis that moved by less than two steps, or in fewer than
   three moves.
3. **Redraw** the rest as the path of least acceleration that stays within half
   a step of the path played. A line does not accelerate, so what a line
   explains becomes a line.
4. **Refuse** the result when it travels further than the turns account for, or
   keeps more than half the unevenness it was meant to remove.
5. **State** it as updates again, in straight lines within a twentieth of a
   step.

So the new path is never more than 0.55 of a step from the one played, on any
axis, at any sample. Gain, size, importance and mode are the source's at every
sample.

## What each output makes of it

The redrawn path is a few long straight lines, and an update may ask an object
to take seconds. Only a format of paths can say that as it is, so
`hz_programme::cadence` restates it for the others. None of this moves the
path, but that `encode` states what several objects do in one access unit as
one thing.

With the option no output is handed a ramp it cannot state, and every ramp a
move relies on is carried. That holds of a path redrawn on the way and of one
that came in long lines, as a description that `convert --curves` wrote does:
nothing is redrawn of it a second time, since it is on no grid any more, and
its lines are restated as if they had been drawn just then.

An object nothing was redrawn of, and none of whose ramps is longer than the
2047 samples a payload can state, keeps its own updates, one for one, in a
conversion and in a render. `encode`, and `iamf --objects --overlay` for where
it pans its sources, restate every object, redrawn or not: they state or read
all of them at the same moments. Either way its path is the same.

| Output | How the path is said |
|---|---|
| `iamf --objects` | As it is: a line is a subblock. The bed render, and the voices of `--voices-to-bed`, get it in ramps of 1280 samples at most, because a render fades gains across a ramp and would otherwise fade one wall into the other |
| `convert`, to ADM | A block for each step of the grid the object crosses, for the same reason: a renderer of ADM fades gains across a block |
| `convert`, to a master set | Ramps of 2047 samples at most, which is what an encoder that reads the set can put in a payload. They fall at a different moment for each object |
| `encode` | All the objects at the same moments, one ramp for them all, since that is what a payload has: each says where everything will be at the next. At most one an access unit; every 1280 samples while anything moves. With `--cluster` nothing of the objects is stated, only read a block at a time, and they get ramps of 1280 samples as a render does. With `--overlay` the ramp is that of the sources in spare elements too |
| `ac3 --eac3 --joc` | A payload a syncframe, where each object is at its end, as without the option |

So give `--curves` again to `encode` a file or a set that was converted with
it. Without the option each payload `encode` writes has the longest ramp any object
asks for, 2047 samples at most, and each object its own updates at moments of its
own: one with a short ramp takes as long as the longest, and is late. A move that
is longer than that is in steps either way. Of a source in a spare element what counts is what
is left of its ramp: [Spare elements](encode.md#spare-elements).

An object with a block that gives no position is left as it is by `convert`,
long ramps and all: there is no path to restate.

### Positions finer than the grid

A path drawn between the steps of the grid is worth little if it is rounded to
them again on the way out. The payload has a second element for that, the
extended object element of ETSI TS 103 420 (5.5.13 to 5.5.15): up to two
fifths of a step either way on each axis, which makes 311 positions across the
room rather than 63 and 151 up and down it rather than 31. With `--curves`,
`encode` and `ac3 --joc` write it, for the elements of `--cluster` and
`--overlay` too. It is not written without the option.

The first element still holds the nearest whole step, so a decoder that steps
over the second plays the old grid, and is no further out than it was. Which
decoders read it:

- `harletty`'s TrueHD decoder does: 200 seconds of a real programme's metadata
  came back with every position on the fine grid, and 3 237 of 4 563 updates
  off the coarse one;
- its E-AC-3 decoder steps over it, and plays whole steps;
- **no receiver has been tried.** None of the masters measured below has a
  position off the coarse grid, so no stream seen here used the element.

### What the TrueHD stream costs, and where its objects are

Real masters' metadata, ten minutes at a time, the stream read back and
its objects played as a decoder ramps them, against the redrawn path:

| | |
|---|---|
| further than 0.10 of a step from the path | one reading in ten thousand |
| furthest | 1.1 steps |
| payloads a second | 10 to 48, against 9 to 16 without |
| stream | 0.3 to 18 kbit/s more |

An ADM file's description grows by about half, from 60 MB to 90 for a long
programme. This project's own reader stops at 64 MB of description, option or
not.

## What it measures

`cargo xtask curves`, on movements drawn by formula and rounded as a payload
rounds them. Error against the formula, before and after:

| Movement | Error, steps (RMS) | 95th percentile, degrees | Blocks spent still |
|---|---|---|---|
| circle in 3 s | 0.28 → 0.15 | 0.99 → 0.47 | 0 → 0 % |
| circle in 10 s | 0.28 → 0.08 | 0.99 → 0.34 | 46 → 0 % |
| circle in 40 s | 0.33 → 0.05 | 1.14 → 0.11 | 85 → 0 % |
| rising spiral | 0.34 → 0.10 | 4.94 → 0.45 | 30 → 0 % |
| line in 25 s | 0.33 → 0.05 | 2.84 → 0.08 | 88 → 2 % |
| round the walls | 0.22 → 0.10 | 0.62 → 0.23 | 34 → 0 % |
| wandering by hand | 0.36 → 0.17 | 3.31 → 1.28 | 39 → 1 % |

A still object, a trembling one, one that jumps, one that goes in steps, and a
circle too fast for the grid to have held up all come back update for update.

`cargo xtask curves --root <masters>`, on real masters:

| | Before | After |
|---|---|---|
| blocks spent still, in the stretches redrawn | 59 % | 8 % |
| change of velocity a block, over the distance covered | 1.20 | 0.51 |
| updates | 1 115 505 | 1 575 661 |

The path moved by 0.42° at the median and 1.12° at the 95th percentile. 50 247
movements were redrawn and 15 569 refused. All of it took ten seconds of one
core.

A second look at the same masters takes the redrawn path as the truth, rounds
it again and redraws that: the error goes from 0.37 to 0.30 of a step. That is
much less than the drawn movements gain, and it is the figure to be careful
with. Movements in a real programme are rarely one gesture; edits and quick moves are
mixed into them, and there the grid is a small part of the error.

## What is not settled

- **Whether it is heard.** At the 95th percentile the path moved by less than
  the localisation blur of `hz_cluster::motion`. What could be heard is the
  stop and go. No listening test has been made, which is why it is an option
  and not the default.
- **It costs updates**, 41 % more over these masters. The three axes are
  redrawn apart, so their corners fall at different times. `--chord 0.1
  --tolerance 0.6` brings that down to 12 %, for a path that may stand 0.6 of
  a step off the one played. `--chord 0.1` alone comes to 25 % and draws the
  known movements worse, the circle in 40 s at 0.24 of a step and not 0.05:
  what the lines take is then taken out of the half step the path needs.
- **A path nobody rounded is left alone.** Positions off the grid, as a mixing
  session writes them, are taken to be what was meant. No such master has been
  measured.
- **Rounding a true corner** is another matter: it would leave the half step,
  and change what the mix says. This does not do it.
