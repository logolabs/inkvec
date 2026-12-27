# The inkvec pipeline

How a raster image becomes an SVG, stage by stage.

Every stage has two documents:

- **`NN-name.md`** — the technical reference, for someone about to change the code.
- **`NN-name.html`** — the same subject in plain language with diagrams, for someone who
  wants to understand what the tool does without reading Rust. Open it in a browser;
  `index.html` is the front door.

Beside them, [`constants.md`](constants.md) inventories every constant and threshold in the
system, where each number came from, and which of them look like they were fitted to one
example rather than derived or measured.

## The stages

| # | Stage | Source | Reference | Plain language |
|---|---|---|---|---|
| — | Overview | — | [00-overview.md](00-overview.md) | [00-overview.html](00-overview.html) |
| 1 | Intake | `trace/load.rs`, `trace/load/icc.rs`, `inkvec-cli`, `inkvec-sr` | [01-intake.md](01-intake.md) | [01-intake.html](01-intake.html) |
| 2 | Coverage | `trace/coverage.rs`, `trace/coverage/` | [02-coverage.md](02-coverage.md) | [02-coverage.html](02-coverage.html) |
| 3 | Palette | `trace/color.rs`, `trace/color/`, `trace/native/palette.rs` | [03-palette.md](03-palette.md) | [03-palette.html](03-palette.html) |
| 4 | Regions | `trace/regions.rs`, `trace/regions/components.rs` | [04-regions.md](04-regions.md) | [04-regions.html](04-regions.html) |
| 5 | Gradients | `trace/gradient.rs`, `trace/gradient/` | [05-gradients.md](05-gradients.md) | [05-gradients.html](05-gradients.html) |
| 6 | Planar map | `trace/planar.rs`, `trace/planar/cracks.rs`, `trace/planar/runs.rs` | [06-planar-map.md](06-planar-map.md) | [06-planar-map.html](06-planar-map.html) |
| 7 | Sub-pixel | `trace/planar.rs`, `trace/planar/junctions.rs` | [07-subpixel.md](07-subpixel.md) | [07-subpixel.html](07-subpixel.html) |
| 8 | Boundary solve | `trace/boundary_opt.rs` | [08-boundary-solve.md](08-boundary-solve.md) | [08-boundary-solve.html](08-boundary-solve.html) |
| 9 | Decode | `trace/decode.rs` | [09-decode.md](09-decode.md) | [09-decode.html](09-decode.html) |
| 10 | Symmetry | `trace/symmetry.rs` | [10-symmetry.md](10-symmetry.md) | [10-symmetry.html](10-symmetry.html) |
| 11 | Curve fitting | `inkvec-fit` | [11-fitting.md](11-fitting.md) | [11-fitting.html](11-fitting.html) |
| 12 | Repair | `cli/rings.rs` | [12-repair.md](12-repair.md) | [12-repair.html](12-repair.html) |
| 13 | Emit | `cli/emit.rs` | [13-emit.md](13-emit.md) | [13-emit.html](13-emit.html) |
| 14 | Fast mode | `trace/fast/`, `cli/fast.rs` | [14-fast-mode.md](14-fast-mode.md) | [14-fast-mode.html](14-fast-mode.html) |
| 15 | Stroke detection (optional) | `trace/ribbon.rs`, `trace/ribbon/`, `cli/ribbons.rs` | [15-strokes.md](15-strokes.md) | [15-strokes.html](15-strokes.html) |
| 16 | Refit to the pixels | `trace/boundary_opt/refit.rs`, `trace/boundary_opt/refit/` | [16-refit.md](16-refit.md) | [16-refit.html](16-refit.html) |
| 17 | Areas to curves | `inkvec-invert`, `trace/boundary_opt/reading.rs`, `cli/areas.rs` | [17-areas-to-curves.md](17-areas-to-curves.md) | [17-areas-to-curves.html](17-areas-to-curves.html) |

Stages 1–13 follow the default route, Quality mode. Fast mode (`--mode fast`) shares
stages 1, 6, 7, 10 and 13 with it (and stage 2's coverage reading, which the shared sub-pixel
refinement applies), replaces 3–5 and 11 with its own versions, and skips 8, 9 and 12;
stage 14 follows that route end to end. Stages 15 to 17 are Quality's too: 16 runs after 12,
15 inside 13, and **17 does the work of 11**, whose program is kept for what 17 cannot draw and
for `INKVEC_AREAS=0`.

## The one idea

An anti-aliased pixel is not a blurry approximation of a shape. It is a **measurement** of
how much of that pixel the shape covers, and it comes with a computable uncertainty.
Reading it that way rather than thresholding it away is the difference between this tracer
and the ones that came before it, and it is why the pipeline can state how confident it is
about every boundary point it emits.

Everything downstream is model selection under a description-length cost:

```
cost = 0.5 * chi2 + lambda * params
```

where `chi2` is squared error scaled by that measured uncertainty, `params` counts the
numbers that will be written into the SVG, and `lambda = ln(extent / precision)`. Each
stage either sharpens the measurement or proposes a cheaper description of it. Stage 17 puts
in the place of `lambda * params` how rare each piece is in what artists draw, counted, and
measures `chi2` on the pixels' areas instead of on points taken from them.

## Keeping these documents honest

Every factual claim in these files is supposed to be traceable to code in this repository,
cited as `file.rs:LINE`. Where a document says a number was measured, the measurement
should be named — which corpus, which set, which date. Anything that could not be
established is marked `**Unverified:**` rather than smoothed over.

If you change a stage, change its `.md`. If you change a constant, change its row in
`constants.md`. The `.html` files carry no numbers that are not also in the `.md`, so they
only need revisiting when the *concept* changes.

## Related documents

- [`../DESIGN.md`](../DESIGN.md) — the original design rationale.
- [`../M0-BASELINE.md`](../M0-BASELINE.md) — the baseline measurements this project set out
  to beat.
- `bench/quality.py` — the code-quality ratchet, including the budget of long functions and
  untested modules.
