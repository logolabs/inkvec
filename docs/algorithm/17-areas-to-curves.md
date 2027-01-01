# 17 — From areas to curves

**Source:** `crates/inkvec-invert/` (the curve core), `crates/inkvec-trace/src/boundary_opt/reading.rs`
(what the picture says of every edge), `crates/inkvec-trace/src/codec_noise.rs` (how far off a JPEG
is), `crates/inkvec-cli/src/areas.rs` (junctions, and the bridge between them).
Quality mode. It does the work of [stage 11](11-fitting.md): that program is still here, and draws
[where this one has nothing to go on](#where-the-point-program-still-draws).
Theory: [`docs/theory/README.md` §3.6](../theory/README.md), proofs in
`formal/InkvecTheory/InkvecTheory/Invert/`.
Plain language: [17-areas-to-curves.html](17-areas-to-curves.html).

## What it is for

A raster is made by keeping one number per pixel: the area that a shape covers in it. Stage 11 does
not see those numbers. It sees points, one for about every pixel of outline, that earlier stages put
where the areas suggested; it can put its joints on those points and nowhere else; and it has to be
told how far each point may be off. So it could not draw the corner that lies between two points
without a short extra piece (`Fit.Joints`, `short_piece_needed`), it took a zigzag that no pixel
sees for shape, and after it ten further steps repaired its drawing, by five different rules of
what a drawing costs.

This stage goes back to what was measured and asks one question of it:

> Of all drawings that leave these areas in these pixels, which one would a person most probably
> have drawn?

```
cost = Σ over pieces −ln(how often artists draw such a piece there)
     + Σ over cells  ½·((area drawn − area read) / doubt)²
```

Both sums are in nats. There is no weight between them and nothing to tune: the first is counted,
the second measured.

## What is read

The boundary solve ([08](08-boundary-solve.md)) leaves polygons whose areas are the picture's,
nearly. `reading.rs` looks at the picture once more, against the final polygons, and asks of every
edge in every pixel how much area it still has too much or too little. With the edges `i` in a
pixel, across which the colour steps by `sᵢ`, the polygon off by up to `√fᵢ` and noise of covariance
`N` in the colours,

```
aᵢ = fᵢ·sᵢ·M⁻¹·off      doubt² = fᵢ·(1 − fᵢ·sᵢ·M⁻¹·sᵢ)      M = Σ fᵢ·sᵢ·sᵢᵀ + N
```

From black to white that is the area to a few thousandths of a pixel. Where the two sides of a hairline
share the pixel it is what they have together, and next to nothing of either.

* **Noise** is what the pixels of a face that no edge crosses are off by, there and around the
  pixel asked, and at least the rounding to 256 levels.
* **The tip of a corner** may lie in a pixel that no polygon crosses, and the solve cannot move a
  boundary into a pixel it is not in. So the pixels next to an edge are asked too. A tip takes part
  of one pixel or two.
* **JPEG.** A JPEG rounds each frequency of a block of pixels to a multiple of a step, brightness
  finely and colours coarsely. All the file says of a frequency is "between these two values". The
  marks are taken out before anything is traced ([01](01-intake.md)), but what lies within a step
  stays unknown, and `CodecNoise` works out from the file's own tables how much that is, block by
  block and channel by channel. An edge between yellow hair and a pale face, equally bright, shows
  only in the colours, and is doubted five to eight times more than the dark one next to it.
* **A renderer that samples** moves a slanting edge to the same side for several pixels in a row, and
  no pixel off the edge shows it. So the outlines are asked themselves (`noise.rs`): what the best
  smooth piece through eight cells leaves is noise, and the quieter third of all such places tells
  how much. On exact pictures it is a fifth of what was claimed, on plain renders up to 2.7 times
  as much, and the doubts are scaled by that where it is more than one.

## Cells

The polygon is cut where it passes from one pixel into the next. Between two cuts lies a *cell*, of
which one number is known. The areas are kept summed from the start of the outline, so any run of
cells costs one subtraction.

Where an outline is calm, neighbouring cells are made one (`Cells::merged`): sums of areas, sums of
squared doubts. No drawing costs more on fewer cells (`merged_le`), so what is found on them is a
**least cost** for this outline that nothing gets under. A merged cell also keeps what its pixels
say of one smooth piece through it (`Calm`), and none is made that could hide a corner worth having.
A thousand pixels of outline come down to a few dozen cells.

## Prices

`price.rs` holds logarithms of shares, counted over 1,202 SVG files by artists with 180,056 pieces,
each `A` command as one piece. Nothing in it was tuned on what comes out. What people do:

* 72 % of their pieces are curves, and more than a third of the curves arcs of a circle; seven in
  ten of those, from a certain size, are exact quarters. An arc that is all but straight is rare: a
  line is meant.
* After a line comes a corner, mostly, and another line. After a curve comes another curve, mostly
  smoothly.
* Two in three lines that carry on from a curve lie on an axis of the page. Two lines in nearly the
  same direction hardly exist.
* A curve that bends both ways, or turns by more than a right angle within a few pixels, is rare.

A number costs ln 2 more in a picture twice as large, where there are twice as many places for it.

## The search

`search.rs` goes along the outline from cut to cut and keeps, at each, the few cheapest ways to get
there, with the *state* they arrive in: where the cut is crossed, in which direction, with which bend,
and the covariance of the three. From every cut a line, a round arc and a cubic are run on cell by
cell, fitted to the areas of whole cells with both ends free (`piece.rs`, `arc.rs`; closed form for
a line, Gauss–Newton with exact derivatives for the others).

Two pieces meet somewhere inside a cell, which then belongs to neither (`meet.rs`): smoothly, one running
on into the other; in a corner, where the two cross; or across a short line. What it costs is half
the square of what is left between them over its variance, and together they have to leave the area the cell holds.
That is all a corner is here. It is never proposed beforehand, looked for, sharpened or snapped.

A closed outline is opened at its sharpest cell, searched, and opened again at a joint of what was
found (`joint_in_window`).

**What makes it fast.** The dear part is the cubics, tried from every cut to every later one.

* A curve that is run on by a cell is the same curve, only cut elsewhere, and a change of the cut is a
  linear change of its six numbers. So what the cells passed so far say of it is carried over exactly and
  one row is added, instead of all of them again (`CubicRun::carried`). They are added up afresh once the
  curve has moved by more than `DRIFT` (0.06 px) sideways, because then its derivatives have changed.
* What a piece has paid only grows with every cell. So of the forty or so cubics that end at a cut, those
  that had paid least before are tried first, and the rest are left out as soon as none of them can still
  be among the ways kept (`Found::reach`). This changes no result.

On the longest outlines of the gate's logos the search takes half the time it did, on small icons a whole
trace 10 to 25 % less.

**What is given up on the way.** A piece is dropped as soon as a corner and a fresh piece would have
been as cheap (`drop_by_corner`: nothing is lost by that). Three rules beside it are not proved,
and only save time: ways more than `HOPE` (8 nats) above the cheapest to a cut are dropped, at most
`KEEP` (4) are kept, and a cubic is tried once an arc from the same cut has something left to explain
(`WAIT`). `search_tests.rs` follows *every* chain to its end on some 400 random outlines of three to six cells
and finds none cheaper by more than 0.2 nats. On longer ones, of seven and eight cells, three of 146
had a chain cheaper by 1 to 5 nats, where one way out of several nearly alike was dropped.

## The solve

What the search leaves is a chain of pieces that nearly meet. `hang.rs` makes them meet, `whole.rs`
writes the drawing as the numbers that are free in it (neighbours share their joint, a smooth joint
has one direction, a level line one height, an arc its turn) and `solve.rs` finds all of them together,
on **all** cells: Levenberg–Marquardt with the exact derivative of every area. A piece that shrinks to
nothing is taken out; a joint that only a kink could keep smooth becomes a corner.

The drawing's cost on all cells is the **most** this outline costs, the search's the **least**. The
program prints both sums for every picture:

```
areas         271 boundaries drawn at 8581.0 nats, least possible 7735.7
```

## Junctions

Where three boundaries meet, one pixel holds the mixture of three colours and says little. `areas.rs`
first draws every boundary with loose ends. Each then says where it would have the junction, in which
direction it leaves, and how sure it is of both. Where they agree best is the junction. Two of the
boundaries often run through it as one line (three times in four where three long ones meet), and are held
to one direction if that is cheaper than letting each have its own. Then every boundary is solved
once more with its ends held.

## Where the point program still draws

* Fast mode, and a lossy file that could not be repaired: nobody has solved the boundaries there, so there
  are no areas to read.
* Boundaries that would cross another: the repair stage ([12](12-repair.md)) draws those again.
* Outlines with fewer than six cells.

`INKVEC_AREAS=0` switches this stage off altogether, and the drawing is what it was before.

## Measured

656 pictures in ten sets, at the commit that made this stage the default (`b2ee04ce`). "Before" is the program
as it was without this stage (`288cbaf7`).

| set (pictures) | flaws before → now | enlarged error | pictures better / worse | coordinates ÷ artist's, before → now |
|---|---|---|---|---|
| exact, 128 px, first (97) | 85 → 88 | ×0.836 | 35 / 7 | 0.91 → 0.84 |
| exact, 128 px, second (97) | 81 → 67 | ×0.831 | 41 / 4 | 0.97 → 0.92 |
| exact, 256 px (97) | 32 → 32 | ×0.879 | 31 / 3 | 1.00 → 0.95 |
| exact, 512 px (58) | 34 → 30 | ×0.898 | 13 / 2 | 1.07 → 1.07 |
| opaque, 512 px (31) | 1 → 1 | ×0.900 | 9 / 1 | 1.29 → 1.14 |
| JPEG (62) | 42 → 48 | ×0.877 | 22 / 1 | 1.15 → 1.01 |
| plain render, 128 px (97) | 76 → 74 | ×0.968 | 15 / 1 | 0.89 → 0.90 |
| resized, bilinear (39) | 26 → 13 | ×0.855 | 20 / 2 | 0.90 → 0.87 |
| resized, bicubic (39) | 20 → 13 | ×0.878 | 10 / 2 | 0.88 → 0.82 |
| resized, Lanczos (39) | 27 → 34 | ×0.851 | 16 / 3 | 0.88 → 0.89 |

The *enlarged error* compares both drawings with the artist's file at 1024 px, whatever the size of the picture
traced; the column is the geometric mean over the set. A *flaw* is
an edge that one has and the other has not, or that points more than 20° elsewhere, for at least 1.5 px.

On the drawings of 496 plain corners (`bench/theory`-style polygons, 128 px) the point program missed 13
and drew 81 pieces too many; this one misses none and draws 4 too many.

Time, whole trace on one thread against release 0.3.6, measured on an earlier build of this stage
(`f09705f4`) and to be repeated: ×0.94 at 128 px, ×0.93 at 512 px, ×1.04 on JPEGs.

## What the theorems were worth

They are held against the program as tests (`tests.rs`, `search_tests.rs`), and that is where most mistakes
were found: a drawing dearer than the one the outline was made from is a mistake, whatever it looks
like. Among them: merged cells hid noise that lines paid for and curves did not; the tip of a 20° corner was read with
the wrong sign, and came out 0.9 px short in this stage alone; an arc drawn as almost half a circle lost 0.1 px of its height when it was
written with two decimals; two tiny outlines ran off to millions of nats in the solve.

## What was tried and is not here

* A second search with the junctions held: no better, and it takes as long as the first.
* Looking for the tip of a corner beyond the first pixel past its polygon: changed nothing on whole icons.
* Taking short pieces out afterwards wherever that is cheaper: 2.7 % fewer pieces on JPEG logos drawn one by
  one, nothing on whole icons.
* Putting short lines that are nearly level on their axis, judged by the whole drawing: nothing.
* Leaving out tips that lie side by side in a row of pixels, and trusting pixels less that contradict the
  drawing: the same error (×1.001), and 418 and 423 flaws where there were 400.
* Trying several places for every joint inside its cell: the search then finds cheaper joints that the solve
  cannot keep, and the drawings cost more (+6 to 10 % over 5,848 outlines).

## What it cannot do

* A short side that lies wholly inside one merged cell has one number too few to be placed. The refit ([16](16-refit.md)),
  which looks at every pixel, puts most of it right.
* Text of eight pixels' height is at the limit of what a pixel holds. Where the drawing is not in the picture any
  more, the prices decide, and they know pieces, not letters.
