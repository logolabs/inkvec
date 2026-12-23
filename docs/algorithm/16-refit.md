# 16 — Refit to the pixels

**Source:** `crates/inkvec-trace/src/boundary_opt/refit.rs` and `refit/` (`params.rs`,
`sample.rs`, `solve.rs`); called by `refit_to_pixels` in `crates/inkvec-cli/src/pipeline.rs`.
Quality mode, after the fills are final and before strokes, layers and emission.
Plain language: [16-refit.html](16-refit.html).

## What it is for

Every stage before this one fits an intermediate result: the boundary solve fits points to
the image, the curve fit fits curves to those points. The curve fit is a compression, so its
curves carry a misfit the points did not have, and nothing compared the *curves* with the
image. This stage takes the finished drawing and moves its numbers, all of them together, to
where its exact rendering is closest to the pixels. It adds no segment and no number.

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
that was not restored (`refit::wanted`), as the boundary solve does not.

## Measured

The regression gate, 246 icons a condition, against the same code without the stage:

| condition | colour error (dE00) | icons better / worse | outline distance (geom) | turning gap | time |
|---|---|---|---|---|---|
| 128 px | −25.0 % | 175 / 4 | −13.0 % | −0.2 % | +2.5 % |
| 512 px | −10.5 % | 169 / 18 | −7.4 % | +0.4 % | +2.0 % |
| 512 px, opaque | −9.9 % | 173 / 18 | −6.5 % | −0.1 % | +2.6 % |
| JPEG, 400 px | the same bytes | | | | 0 % |

Fast mode does not run it. What is left is still at the boundaries: on 62 icons at 128 px, 99 %
of the squared error against the artist's file lies within one pixel of a boundary, which is
11 % of the image. Of that error the refit leaves 66 % along smooth stretches and 86 % at
corners and junctions (medians): it moves the pieces the fit chose, and cannot choose others.

## Switches

`INKVEC_REFIT=0` turns the stage off; `INKVEC_DIAG=refit` prints each part's solve and what
was kept.

## What was tried and is not here

* A price on bends inside a cubic, against the turning gap: did nothing; the turning came
  from the short legs.
* Taking a whole part back when one of its boundaries crossed: most of the gain was lost on
  emoji, whose parts hold dozens of boundaries.
* Judging crossings on the curve instead of on the chords: the same boundaries were caught.
* An earlier stage of this kind, "polish", moved one cubic at a time against a proxy of the
  image and was removed because it made drawings worse
  ([00-overview.md](00-overview.md), S5). What differs: all boundaries move together, against
  the exact rendering, and the rendering has the last word.
