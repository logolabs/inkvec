# 16 — Refit to the pixels

**Source:** `crates/inkvec-trace/src/boundary_opt/refit.rs` and `refit/` (`params.rs`,
`sample.rs`, `solve.rs`, `pieces.rs`, `pieces/round.rs`); called by `refit_to_pixels` in `crates/inkvec-cli/src/pipeline/refit.rs`.
Quality mode, after the fills are final and before strokes, layers and emission.
Plain language: [16-refit.html](16-refit.html).

## What it is for

Every stage before this one fits an intermediate result: the boundary solve fits points to
the image, the curve fit fits curves to those points. The curve fit is a compression, so its
curves carry a misfit the points did not have, and nothing compared the *curves* with the
image. This stage takes the finished drawing and moves its numbers, all of them together, to
where its exact rendering is closest to the pixels. That adds no segment and no number.
Then it looks at what error is left and gives single stretches of the drawing other pieces,
where the pixels are worth it ([below](#changing-the-pieces)).

## The objective

For each independent part of the drawing (boundaries that share a pixel or a junction):

```
E(x) = ½·Σ_pixels ‖r(x)‖²
     + s²·( Σ_joins λ·(turn/θ)² + Σ_legs λ·‖ℓ − ℓ⁰‖²/‖ℓ⁰‖² + ½·Σ_i (d_i·(x_i − x_i⁰))² )
```

* `r` is the residual of the pixels the drawing cuts, rendered exactly: the band renderer of
  the boundary solve ([08](08-boundary-solve.md)) on chains of chords (`sample.rs`).
* `s²` is the residual's mean square at the start, so the terms on the right are in the fit's
  own currency, nats, with `λ` its price of one number.
* **Joins**: the fit's own price for a turn at a join it did not hold smooth.
* **Legs**: every leg of a control polygon pays for changing by much of *its own* length.
  Between two junctions a piece can be half a pixel long, and the pixels then hardly say
  which way it points. Without this term such pieces turned round: on `twemoji/1faa3` at
  128 px one outline of 35 corners went from 2436 to 3740 degrees of turning for a few grey
  levels, and the regression gate failed on its turning axis. With it the turning gap of 123
  icons went from +0.4 % to −0.1 %, and the error fell further.
* **Anchor**: one nat per pixel moved, which only decides what the pixels leave open.

## The unknowns cannot break what the fit decided

`params.rs` writes the drawing as a vector `x` in which the fit's decisions are not
constraints to be kept but things that cannot be expressed otherwise: a junction is one
point for every boundary that meets there, a smooth join is one direction and two lengths, a
level line is one coordinate, a circle is three numbers. Every map from `x` to the vertices
of the chains has an exact derivative, checked against difference quotients in the tests.

Some numbers also have a range: handle lengths stay positive, radii and the half widths of
rectangles at least `THINNEST` (0.05 px). Without the last, paper a little lighter than its
fill beside a thin rectangle pulls its sides through each other: `simple-icons/chupachups` at
128 px ended with a negative width, which the emitter cannot draw.

## The solve

`r` is differentiated by moving the boundary (Reynolds transport): the derivative of a
pixel's area is an integral over the piece of boundary inside it, closed form for a chord. A
pixel depends on the few numbers of the curves crossing it and the residuals are small, so
this is a sparse Gauss–Newton problem: Levenberg–Marquardt, at most 12 steps, each an
envelope Cholesky after a reverse Cuthill–McKee ordering, each kept only if the re-rendered
objective fell.

Chords undercut the curve they span. Inner vertices are moved off the curve by
`h²/12·B''`, the average of that bias, which lets the chains stay coarse. (The offset
`n/(12(n−1))`, which makes the total area of a quadratic exact although the ends cannot move,
was tried and made more icons worse than better, 37 against 13 of 123: the pixels see each
chord and not the total.)

## It has to earn its place, part by part

The solve proposes; the rendering decides. Both drawings, before and after, are rounded to
the digits that will be written, mirrored boundaries are made exact again, and each part is
rendered. A part is kept only if its error fell; otherwise it is taken half way, a quarter,
an eighth, then left as it was. Boundaries that would cross where none crossed before are
taken back the same way, one by one; if two still cross with nothing left to give back, their
whole part is restored. A part whose error is already under three quarters of a
grey level (`SETTLED`) is not touched: rounding coordinates to 0.01 px moves a black and
white edge's pixels by 0.74 levels, so there is nothing left to learn from them.

This loop always ends, with no new crossing and no part further from its pixels, for any
drawing, image and renderer:
`formal/InkvecTheory/InkvecTheory/Search/TakeBack.lean`. The proof earned its keep: it did not
go through for the first version of the code. Crossings were judged before rounding, so 20 of
468 icons were saved with a crossing nobody had seen; and a boundary that had given back its
whole move was not quite where it had been, because the unknowns hold a nearly level line
exactly level. Both are fixed and both failures are tests (`refit/tests.rs`). A crossing is
judged on the chains, so it is known to within their distance from the curves, `TOL`.

So the drawing cannot end further from *the pixels*. Whether it ends closer to *what the
artist drew* depends on whether the pixels can be believed, which is measured, not assumed:

| input | icons | error against the artist's file | worse than without |
|---|---|---|---|
| PNG, 128 px | 123 | −24 % | 2, by at most 9 % |
| PNG resized from 512 to 400 px | 31 | −17 % | 4, by at most 2 % |
| PNG blurred (0.2, 0.6, 0.2) at 256 px | 31 | −16 % | 1, by under 1 % |
| PNG that was once a JPEG, quality 95 / 80 / 50 | 41 | −19 % / −19 % / −24 % | 3 / 2 / 1, by at most 17 % |
| JPEG (the gate's `web` tier) | 50 | −10 % | **13, by up to 49 %** |

A curve has a few numbers for hundreds of pixels, so noise mostly averages out of them; the
boundary solve, with one number per boundary point, has no such protection. But on a JPEG
one icon in four came out worse: the fit had put a rectangle at round positions, near enough
to the truth, and the codec's error pulled its sides off by 0.02 to 0.06 px. There a smaller
pixel error is not evidence of a better drawing, so the stage does not run on a lossy file
that was not restored (`refit::wanted`), as the boundary solve does not. A JPEG whose marks were
taken out first ([01](01-intake.md), `undo.rs`) counts as restored: how far off each of its pixels may
still be is known from the file, so both stages run on it.

## One point for four shapes

The planar map is cut along pixel sides, where four faces seldom meet in one corner: it has two junctions there,
a boundary shorter than a pixel between them, and each of the four outlines a point too many. The refit moves
both, never onto each other. So before it, two such junctions become one (`refit/weld.rs`). Two things look the
same to the map. The end of a thin line that touches a shape is known by its sides, which leave side by side. Two
outlines that end on a third within a pixel of each other are not, so the pixels are asked: the drawing is refitted
both ways, and the junctions are joined where that leaves no more error within 3 px than the numbers it saves are
worth. Joining them all brought five more flaws to `noto-emoji/emoji_u1f469_1f3fe_200d_1faef_200d_1f469_1f3fd`
at 128 px. A corner where a dozen shapes meet still comes out as several points.

`synthetic/mosaic_grid6`, of 222 numbers in the artist's file, went from 1,262 to 344 at 512 px with this, the removals
below and the page taken out from between the tiles ([01](01-intake.md)), from 438 to 290 at 128 px, and from
724 to 424 as a JPEG.

## Changing the pieces

The refit moves the pieces the curve fit chose and cannot choose others. The fit chose
against measured points whose error it can only guess: where it guessed too much, one curve
stands where the image shows two, and where it guessed too little, two stand where one would
do. `pieces::improve` starts from the refitted drawing and its own per-pixel error, and does
three rounds of:

1. **Propose.** Windows of one to three consecutive pieces. Those that miss their pixels by
   more than a finer drawing would cost are fitted again at 0.4 or 0.12 times the price of a
   number, the others at 4 times, with the fit's own dynamic program on up to 48 of the points
   measured there and the window's ends where they are. No window is tried twice, and none that could
   not pay even if it left no error at all.
2. **Move.** The new pieces, and the handles of their neighbours, are solved against the
   pixels exactly as above, on that stretch alone (four steps).
3. **Judge.** Rendered as it will be written, the stretch has to come closer to the image by
   more than it costs:

   ```
   ½·(Σ‖r_before‖² − Σ‖r_after‖²)  >  λ·s²·c·( Δnumbers + 5·Δturning° )      s = 2 grey levels
   ```

   This is the fit's objective, with the image in place of the measured points. `c` is how
   many times the document writes the boundary: twice where two painted faces share it.
   Turning is priced so that a wiggle is not bought with a few grey levels. The numbers a
   change saves do not count if it makes the corners there sharper by more than 20°: a
   rounded corner cut off turns as far as before and is five numbers shorter, so without this
   rule one of the eight on `twemoji/271d` went and the other seven stayed.
4. **Verify together.** All that pay are put in one drawing, mirrored pairs made exact,
   and rendered. A change that no longer pays among the others, or is near a crossing that was
   not there, is taken back, and the rest rendered again. The old pieces go back between
   where their ends are now, not where they were: another boundary's change may have moved
   the junction they share, and the ground would show through between the two (`between`).
   The round stands only if the total, squared error plus the price of the numbers, fell.

An outline of a few pixels has too few measured points for a window: the tip of a finger, the corner of a
small button. Before the last round it is offered a round end, one round corner or all its corners
rounded (`pieces/small.rs`), which is solved and judged like any other change.

And after it, what the outline can do without is offered for removal (`pieces/tidy.rs`): a piece shorter than
2.5 px goes and its neighbours run on to where they meet, and a curve that stays within 0.3 px of its chord
becomes the chord.

So the total falls with every round that changes anything and never rises. Primitives, the
outline of the image and mirrored copies are not touched. Last, what changed is refitted, up
to three times, and with it the parts whose refit had stopped at the edge of the band: the
pixels a part is solved on are fixed when it starts, and a move that leaves them is refused.

`s` was set, on icons that are not the gate's, where the drawings are about as long as before.
That was 4.5 grey levels until the [search of the paint order](13-emit.md#whole-shapes-and-the-order-that-allows-them)
made drawings shorter; at 2 the numbers it saves are spent here, on accuracy. Two
mistakes were found by asking why single icons got longer for nothing. A shared boundary was
charged once and written twice (`simple-icons/sourcehut` on white: 107 numbers became 187).
And the emitter did not know how to tuck a face under its neighbour along an ellipse's arc,
so where the new pieces were such arcs a hairline of the page showed (`simple-icons/osano`:
the drawing's error halved, the file's more than doubled); `seams.rs` now moves them too,
which also mended seams that were there before.

## Measured

The refit alone, by the regression gate, 246 icons a condition, against the same code without
it:

| condition | colour error (dE00) | icons better / worse | outline distance (geom) | turning gap | time |
|---|---|---|---|---|---|
| 128 px | −25.0 % | 175 / 4 | −13.0 % | −0.2 % | +2.5 % |
| 512 px | −10.5 % | 169 / 18 | −7.4 % | +0.4 % | +2.0 % |
| 512 px, opaque | −9.9 % | 173 / 18 | −6.5 % | −0.1 % | +2.6 % |
| JPEG, 400 px | the same bytes | | | | 0 % |

What it leaves is still at the boundaries: on 62 icons at 128 px, 99 % of the squared error
against the artist's file lies within one pixel of a boundary, which is 11 % of the image. Of
that error the refit leaves 66 % along smooth stretches and 86 % at corners and junctions
(medians): it moves the pieces the fit chose, and cannot choose others.

Changing the pieces, against the refit alone (with the emitter's seam fix), at the `s` = 4.5 of
that time:

| condition | colour error (dE00) | icons better / worse | outline distance (geom) | turning gap | number gap | numbers | time |
|---|---|---|---|---|---|---|---|
| 128 px | −19.0 % | 153 / 4 | −7.0 % | −2.7 % | −2.7 % | +1.3 % | +17 % |
| 512 px | −10.9 % | 150 / 17 | −7.2 % | −4.3 % | −3.7 % | +0.3 % | +13 % |
| 512 px, opaque | −12.6 % | 167 / 13 | −8.0 % | −0.5 % | −0.7 % | +0.9 % | +13 % |

The two gaps are distances from the artist's own turning and count, so lower is closer.
Neither stage runs in Fast mode or on a JPEG that could not be repaired. The times are on one thread, as the gate takes
them.

## Time

Both stages work on one thread, and the stroke detection of [chapter 15](15-strokes.md) runs
beside them on the others (`together`, `crates/inkvec-cli/src/pipeline/refit.rs`): it reads the
outlines as they were fitted, so neither waits for the other. With one thread they take turns.
The bytes are the same either way. On four cores that is 8 % less time at 512 px and 5 % at
128 px (12 icons each), and leaves Quality 21 % and 12 % slower than 0.3.5: more than the gate
reads on one thread, since the rest of the trace shares its work out better.

Measured at 512 px on four cores and not kept, because nothing was gained:

* Splitting the evaluation of a band over threads below 16384 pixels: 3 % slower at 8192 and
  8 % at 1024. Waking the threads costs more than they save.
* Solving the independent parts at the same time: the largest one is 76 % of the work at
  512 px and 95 % at 128 px.
* Building the band's tables, or fitting the next few windows of a boundary, on several
  threads.

## Switches

`INKVEC_REFIT=0` turns the refit off and `INKVEC_PIECES=0` the changing of pieces;
`INKVEC_DIAG=refit` prints each part's solve and what was kept.

## What was tried and is not here

* A price per piece, so that two lines with a slight bend do not stand where the artist drew one
  curve. They do: the artists' files are 74 % curves with 0.6 such bends per icon, ours 29 % with
  11.5 (46 icons at 128 px that are not the gate's). For the price to have something to choose,
  every pair to quintuple of lines without a corner was offered one curve as well, its directions
  taken from the lines' own bending and its handles pointing to where the tangents meet. At two
  numbers per piece: 9.4 bends and 31 % curves, error 0.7 % lower, and the turning gap *wider*, 2.27
  from 2.17 (± 0.04; 13 of 49 icons further from the artist and 5 closer). A price per slight
  bend did the same. Without a price the offers changed next to nothing. Of 463 pairs still
  standing then, on 60 of the gate's images at 128 and 512 px, 138 would turn more as a curve, 122
  have too little error left to pay for one, 10 too few points, and 193 have enough of it, but
  kept their lines.
* A price on bends inside a cubic, against the turning gap: did nothing; the turning came
  from the short legs.
* Taking a whole part back when one of its boundaries crossed: most of the gain was lost on
  emoji, whose parts hold dozens of boundaries.
* Judging crossings on the curve instead of on the chords: the same boundaries were caught.
* Forbidding a change of pieces any turning, instead of pricing it: a fifth of the gain was
  lost. Turning for nothing: the least error of all, and at 128 px drawings 5 % further from
  the artist's turning than without the stage.
* Refitting the parts that had stopped early before the changes as well as after: another 2 % less
  error at 128 px, and all of the gain in turning lost (232 icons).
* Merging four, five or eight pieces at a time: no better. The fit has already chosen among
  windows of every length; what it gets wrong is local.
* Making the lines either side of a short one meet, to restore a corner cut off: no effect on
  the average, so not worth its code.
* A tiny neural network to say where the drawing was wrong: no better than looking at the
  pixels.
* An earlier stage of this kind, "polish", moved one cubic at a time against a proxy of the
  image and was removed because it made drawings worse
  ([00-overview.md](00-overview.md), S5). What differs: all boundaries move together, against
  the exact rendering, and the rendering has the last word.
