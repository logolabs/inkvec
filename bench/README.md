# bench

Everything used to measure Inkvec, in two layers:

- **The regression gate and dev loop** (`ci_gate.py`, `full_eval.py`, `quality.py`, and
  friends) — what you run locally before and after a change. Fast, real-icon corpus,
  no external dependencies beyond the workspace itself.
- **`inkvec_bench`** — the slower, broader harness that compares Inkvec against other
  raster-to-vector tracers on fidelity, structural economy and editability, not just
  pixels. This is what produced the cross-tracer numbers cited in the top-level README.

A benchmark claim is only as good as the benchmark behind it, and the specific claim
this project makes — *more editable output at equal or better fidelity* — is not one
any published pixel-only benchmark can check. Both layers exist to make that claim
falsifiable.

## Regression gate

```bash
python bench/ci_gate.py --exe target/release/inkvec                      # everything CI judges but time
python bench/ci_gate.py --exe NEW --time-ref MAIN                        # ... and time, against another build
python bench/ci_gate.py --exe NEW --against OLD --conditions quality-web,quality-128ss   # while working
python bench/ci_gate.py --exe target/release/inkvec --sample 0.25        # a quick read, never a verdict
python bench/ci_gate.py --exe target/release/inkvec --write-baseline     # re-baseline: a decision
python bench/ci_gate.py --exe target/release/inkvec --bypass-gate "reason"   # explicit, justified override
python tools/prepush.py --gate                                           # build, hard cases, gate
```

Traces and scores the committed 246-icon screen set (under `bench/data`, so this runs from a bare
checkout) under ten conditions: Quality and Fast, each at 128 px (`128ss`), 512 px (`512ss`),
512 px flattened onto white (`512ssop`, an opaque logo), `web`, the logo as it usually reaches a
tracer: on white, resized to 400 px and saved as a JPEG at quality 80 with half-resolution colour
(`bench/build_web_tier.py`; the files are committed, so every machine reads the same bytes), and
`noise`, the opaque logo with noise of 8 grey levels on every pixel (`512ssn8`), as a scan or a
photograph has it. The noise is worked out from the icon's name (`svgeval.add_noise`), so it is the
same on every machine too; the pictures are made on first use, into `bench/data/_noisy` (112 MB).

### What it measures

One table in `bench/gate_axes.py` (`AXES`) holds every measure, its margin and what it says. Lower
is better on all that block, and the artist's own file reads 0 on every one of them: the gate
measures how far a trace is from what the artist made.

| measure | distance from the artist's file in | a change may not raise it by |
|---|---|---|
| `de00` | colour, over the picture (CIEDE2000) | 1 % |
| `geom` | where the edges are, in input pixels (`inkvec_bench/geomatch.py`) | 2 % |
| `ratio_gap` | how many coordinates the file holds, as a ratio | 3 % |
| `gradient_gap` | how many gradients, as a ratio | 5 % |
| `colour_gap` | which colours: the share that only one of the two files has (`design.palette_gap`) | 5 % |
| `steps` | shading: false steps where the artist's is smooth (`steps.py`) | 5 % |
| `holes` | solid parts: page showing through them, paint on the empty page (`holes.py`) | 5 % |
| `flaws` | what a person sees: places where an outline is missing, made up or runs the wrong way (`looks.py`) | 5 % |
| `direction` | smoothness: which way the outlines run where they can be seen, in degrees (`looks.py`) | 3 % |
| `invented` | outline of our shapes where the artist drew none, in sides of the picture (`invented.py`) | 5 % |
| `jagged` | outline that turns back and forth where the artist's does not, in sides of the picture (`jagged.py`) | 5 % |
| `time` | (the tracer's CPU time against the build of `--time-ref`) | 25 %, 40 % in Fast; twice that in any one family |
| `turning_gap` | how much all outlines turn, also the hidden ones (`turning.py`) | shown only |
| `stop_gap`, `element_gap`, `byte_gap` | gradient stops, elements, file size, as ratios | shown only |
| `turning`, `ratio`, `self_res`, `geom_far`, seconds, memory | (raw numbers, for reading a change) | shown only |

`geom` draws both files flat, without anti-aliasing, at four times the input's size, gives every
pixel the nearest of the artist's colours, and divides the area where they disagree by the length of
the artist's edges: an edge moved by `d` reads `d` in any colour, where colour error reads the
contrast as much as the displacement (`bench/theory/geom_calibration.py`).

`steps`, `holes`, `gradient_gap` and `colour_gap` joined on 2026-12-25, each for a defect that had passed everything before it.
`steps` looks at how fast the colour changes: a gradient that comes back as strips is within a few grey
levels of right everywhere, so the colour error hardly moves, and `geom` compares a few flat colours.
`holes` looks at coverage: every other measure sees the file on a white page, where a hole in a white
shape does not show, nor a shape drawn half see-through in a colour that comes out right over white. A
trace of an opaque picture or a JPEG holds a page of its own, which is taken away first, so that the
cracks between shapes show. `gradient_gap` and `colour_gap` look at what the file is made of: a flat
emoji that comes back with eight gradients, or one black that comes back as three, looks almost right
and is not what the artist drew.

`flaws` and `direction` joined on 2026-12-26 and are the nearest the gate comes to asking a person. Both
look at the two files drawn large. A hand whose fingers have melted together, or a bristle that is gone,
changes a few dozen pixels a little: the colour error hardly moves, and `flaws` counts each such place.
A round shape that comes back as straight pieces, or that wobbles, is nowhere far out of place, and
`direction` reads by how many degrees its outline runs the wrong way.

`turning_gap` was the measure of smoothness until 2026-12-28. It adds up the turning of every outline in
the file, so it also counts what lies under another shape, and it grows with every detail a trace finds.
On the change that brought the pixel refit and the area fit it called 128 icons worse at 128 px; on 106 of
them the outlines that can be seen ran closer to the artist's, and the visible flaws had gone from 3.4 to
1.1 an icon. It is shown, since a rise on hidden outlines is still worth a look, and `direction` decides.

`invented` joined on 2026-12-29. A tracer can copy soft shading with rings, shards and specks of flat
colour: the picture comes out close, and closer with every speck, but nobody would draw it so. Every
other measure looks at the picture, and praised the soap bubbles of one emoji for it. This one looks at
the shapes: how much visible outline of ours lies where the artist's file has no outline and its picture
no sharp edge. The artist's own file reads 0.

`jagged` joined with it. An outline that follows the pixels comes out in teeth, close to the artist's and
at once seen as wrong. `direction` averages over all outlines and hardly notices: a change that
took a tenth of the teeth away at 128 px read 0.281 before and 0.284 after. This one counts only outline that turns
back and forth by 40 degrees within a stretch of a pixel or two, where theirs does not.

### What blocks a change

1. **The set.** The change of every measure gets a paired, family-stratified bootstrap interval
   (`bench/gate_stats.py`), and passes when its one-sided 95 % upper bound is below the margin, or,
   where 246 icons cannot resolve that margin (a broad edit at 512 px), below the smallest change
   they can: such a pass is marked `within-noise`. Where the baseline is almost perfect 5 % of it is
   nothing, so a rise smaller than the measure's `slack` never blocks; one false gradient on one flat
   icon is more than that.
2. **One spoilt picture.** An icon whose colour error doubles, and rises by 0.1, fails the gate by
   itself: the set's mean holds it down to one 246th.
3. **One cluttered file.** So does one with more than twice the artist's gradients or shapes and
   two more, where the baseline had far fewer. (Shapes, not elements: twenty holes are twenty shapes
   whether one path cuts them out or twenty rectangles lie on top.)
4. **One shredded picture.** So does one with twice the baseline's `invented` outline, and a fifth of
   the picture's side more.
5. **An icon that no longer traces**, or whose trace cannot be read.
6. **Time**, of the set and of each family of icons.

Every run also names the icons that got worse, the families that did, the slowest icons and the
largest memory, and prints what the files are made of beside the artists' (`gate_report.py`).

The baseline is one file per platform, `bench/gate/baselines/<os>-<arch>.json`: every icon's numbers
and the hash of its SVG. It moves only by `--write-baseline` or, locally, on a demonstrable gain. A
measure that a platform's baseline was recorded before is not judged there until it is recorded
again; today that is the last four, on Windows. CI uploads every run as the `gate-baseline` artifact,
in the format to commit.

### What it does not see

Pictures over 512 px or under 128 px (small logos), `--mode balanced` and one-colour tracing; damage
other than one kind of JPEG (rescaled screenshots, palette PNGs, photographs: `bench/resampled_eval.py`,
`bench/cases.py`); how renderers other than resvg draw the file; and whether two platforms write the
same bytes (the contract tests in `cargo test`).

### What a run costs

Seconds of CPU per icon, on the machine of 2026-12-25:

| condition | trace | score, if the SVG is new |
|---|---|---|
| Quality, 128 px / 512 px / 512 px opaque / JPEG | 0.36 / 1.34 / 1.26 / 1.00 | 0.15 / 0.24 / 0.26 / 0.20 |
| Fast, the same | 0.01 / 0.03 / 0.04 / 0.04 | 0.14 / 0.24 / 0.24 / 0.23 |
| noise, Quality / Fast (2026-12-31) | 1.98 / 0.14 | 0.36 / 0.78 |

The eight conditions of that day took 9 minutes on four cores, with `--time-ref` (so every icon
traced by two builds) and 42 % of the SVGs new. Scoring one took 0.5 to 1.1 s before that day's
rewrite. The two noisy conditions add 4 minutes, less where the SVGs were scored before.

What it does not do twice: an icon whose SVG was scored before, by the baseline or by an earlier run
on this machine, takes the numbers it had then (`svgeval.SeenScores`; `--rescore` scores it anyway,
to check the scorer), and what the artist's file contributes is kept in `bench/data/_cache`. The
trace is drawn by a small resvg program of the bench's own (`bench/raster`, built on first use), which
hands over the pixels instead of a PNG; without Rust the gate falls back to `resvg_py`, slower and
with the same numbers. The scorer is a pure function of the SVG, the artist's file and the raster.

### Every commit and release, over time

The gate says whether one change is worse by more than it may be. It does not say where ten changes
that each passed have led. So CI keeps one record of every measure for each commit of `main` and each
release, per condition and per family of icons, and a page of the documentation site draws them:
[Quality history](https://logolabs.github.io/inkvec/history/). `bench/history.py` says where the
records are kept and how to draw them from a file of your own:

```bash
python bench/history.py page --out history.html
```

## Human statistics: how a trace is drawn

```bash
python bench/human_stats.py --exe target/release/inkvec                     # quality-512ssop and quality-web
python bench/human_stats.py --exe target/release/inkvec --extra-args "--editability" --base-args ""
python bench/human_stats.py --exe new/inkvec --base-exe old/inkvec --conditions fast-web
python bench/human_stats.py --from-report gate/report.json --correlate      # a gate run's numbers
```

The gate's axes ask whether a trace looks like the artist's drawing and is about as long;
none asks whether it is *built* like it. `inkvec_bench/design.py` reads a file once (paths,
primitives, transforms and inherited paint, mapped to the canvas the gate renders) and
takes a battery of statistics of its construction: the segment-kind mix, lines and handles
on the axes, smooth joins and nodes at the extrema, kinked joins, corner angles, curve
sweeps, handle lengths, segment lengths, coordinates on the artist's design grid, decimals,
repeated values, mirror symmetry, primitives, strokes, colours, nested subpaths and stacked
shapes. Each is read on the trace and on the artist's own file, and the **divergence**, the
per-icon distance between the two (a share's difference, a count's log ratio, a
distribution's Wasserstein-1, a mix's total variation), is zero for a trace drawn as the
artist drew it, whatever the family's style. The module's documentation defines each one.
`halfpx`, the share of numbers on the raster's half-pixel grid, is an artefact signal (pixel
snapping), reported but left out of the composite.

The statistics are reported, not gated. The gate takes them on every icon it traces (about
10 ms each; the artist's side is cached), prints each one's family-macro mean divergence
per condition, and writes every icon's values to `--report-json` (`human`) and to
`--artifact-dir` (`human-<platform>.json`). `bench/human_stats.py` traces without
rendering (the tracer's time plus the battery) and prints, per family, the artist's mean,
the trace's mean and the divergence of each statistic, then the oddities: the icons
farthest from their artist on each statistic and overall. With `--base-exe` or
`--base-args` it traces a second arm and compares the two icon by icon: each statistic's
family-macro divergence before and after, a paired, family-stratified bootstrap interval of
the change (`gate_stats.compare`, as the gate does), how many icons moved closer and
further, and one composite, the geometric mean of the after/before ratios, to tune against
(below 1 is closer to the artist). Traces are kept under `bench/data/_cache/traces`, keyed
by the executable's bytes and the flags, so an arm already traced costs nothing.

The battery is non-redundant by construction: `--correlate` computes the Spearman
correlation of the per-icon divergences (pooled over the conditions, with the gate's own
axes when known) and drops a statistic correlated beyond |rho| 0.7 with one kept before it;
`design.KEPT` is what survived on quality-512ssop, quality-web and fast-web.

On the 246 icons of quality-512ssop and quality-web pooled, seven of the 36 candidates went:
`grid_int` (rho 0.98 with `grid_half`), `grid_level` (0.72) and `decimals` (0.74) with it,
`wide_curves` with `sweep` (0.72), `length_gini` with `segment_lengths` (0.79), `palette`
with `colours` (0.84), and `evenodd`, nonzero on 6 of 616 icon-conditions. The 29 kept
statistics stay below |rho| 0.7 with each other (largest: `segment_lengths` with
`nodes_per_subpath`, 0.68) and below 0.57 with every gate axis (largest: `colours` with
dE00, `smooth` with geom), so none repeats what the gate already reads.

## Hard cases

```bash
python bench/cases.py --exe target/release/inkvec                    # 42 isolated cases
python bench/cases.py --exe target/release/inkvec -- --mode fast     # tracer flags after --
python bench/cases.py --exe target/release/inkvec --ratchet quality  # CI: hold the passing set
```

One property per case, against geometry written by hand. Cases may fail on the day they
are written; CI holds the *set* that passes (`cases:quality`, `cases:fast` in
`bench/quality_budget.json`): a case that passed and now fails fails the build.

## Full evaluation

```bash
python bench/full_eval.py target/release/inkvec --set screen
python bench/full_eval.py target/release/inkvec --set all --sample 0.1     # a reproducible tenth
python bench/full_eval.py A.exe --compare B.exe --set held_a              # paired before/after
```

Scores a devset split (`dev`, `held_a`, `held_b`, `full`, `screen`, or `all`) in parallel
and prints a per-family table (dE00, DISTS, parameter ratio, self-residual, turning,
mirror error) plus the worst individual icons by dE00. Uses the same scoring code as the
evolve loop and the regression gate (`bench/svgeval.py`), judged at 1024px against each
icon's ground-truth SVG.
Writes `bench/data/eval_<label>.json` — per-icon numbers, not just the aggregate.

`bench/devset.json` / `bench/devset_v2.json` define the splits; `bench/gt_diff.py`,
`bench/complexity.py`, `bench/ablate.py` and `bench/sweep.py` build on the same
`svgeval` scoring to answer narrower questions (per-face diffs against ground truth,
case complexity, per-stage cost/benefit, and parameter sweeps, respectively).

## Code quality ratchet

```bash
python bench/quality.py             # check; exit 1 on regression
python bench/quality.py --report    # every metric, no gate
python bench/quality.py --update    # re-baseline, after a deliberate decision
python bench/quality.py --coverage  # ... plus per-crate line-coverage floors (CI)
python bench/quality.py --mutants   # ... plus sampled mutation floors (weekly, hours)
```

Coverage and mutation floors are committed (`coverage:*`, `mutation:*`); a floor that
was never recorded fails. Mutation floors are sampled (every 32nd mutant of the engine's
core module trees), so they are recorded at a lower confidence bound and fail only when a
run's upper bound falls below them.

Does not analyse anything itself — `cargo clippy` and `cargo fmt` do that, configured
under `[workspace.lints]` in the workspace `Cargo.toml`. This wraps `cargo clippy
--message-format=json` and holds a budget (`bench/quality_budget.json`) that can only
fall, never rise, so a warning count is paid down deliberately rather than grandfathered
forever.

## `inkvec_bench`: comparing against other tracers

The broader harness. It measures fidelity the way the numbers above do, plus two axes
no published raster-to-vector benchmark scores at all:

| Axis | Metrics | Why |
|---|---|---|
| **Fidelity** | DISTS, LPIPS, SSIM, PSNR at 1x / 4x / 16x; dE00 mean & p95 | Multi-scale is the point. An SVG is resolution-independent, so scoring only at input resolution rewards over-fitting to that resolution's anti-aliasing. Boundary errors are near-invisible at 1x and obvious at 4x. |
| **Structure** | `n_params`, `n_anchors`, `anchor_density`, segment-type mix, `param_ratio` vs. ground truth | `anchor_density` normalises by boundary length so a genuinely complex logo isn't penalised for being complex. |
| **Editability** | `primitive_fraction`, `primitive_recall`, seam area, overdraw ratio, self-intersections, layer-tree depth & naming, `edit_spread` / `edit_tear` | What separates a document a designer can work with from a bag of anchor points that happens to render correctly. |
| **Robustness** | parameter growth under noise / JPEG / boundary warp | Reproduces the protocol from the AnchorFlow paper (see History) — a tracer that blows up its parameter count on a slightly noisy input has not actually solved vectorization. |
| **Cost** | gzipped size, runtime | |

### The seam/overdraw pair

The two structural metrics worth understanding before reading any results. When each
region is stored as an independent closed path, these trade against each other and
neither can be driven to zero:

- lay regions edge-to-edge and rounding disagreement between the two copies of each
  shared boundary opens hairline **seams**;
- overlap them generously and the seams close, but geometry is drawn twice —
  **overdraw** — so every shared boundary now exists in two places and editing it means
  editing both.

A planar map with genuinely shared edges escapes the trade: seam ~= 0 at overdraw ~= 1.
That escape is one of Inkvec's central architectural bets, so the harness plots the
plane rather than either axis alone.

### Protocol: curves, not points

Every tracer has a quality knob, so a single (fidelity, complexity) pair says as much
about which setting was picked as about the engine. Each runner declares a *grid* of
settings spanning its own quality range, and results are reported as the **Pareto
frontier** per engine — at equal parameter budget, who is more accurate, across the
whole budget range.

### Corpora

**Synthetic** (default, offline, exact ground truth). Procedurally generated SVGs where
the structural intent is known, not just the pixels: `prim_*` (does the tracer return a
`<circle>`, or 40 anchors?), `mosaic_*` (adjacent regions sharing boundary vertices
exactly — the seam/overdraw probe), `symmetry_*` (exact mirror and k-fold rotational
compositions built with `<use>`), `gradient_*` (single linear/radial gradients),
`thin_features` (strokes narrower than one pixel at the small tiers), and
`rings_concentric` / `stack_overlap` / `logo_like` (occlusion, alpha, realistic
composition). Rendered at 32 / 64 / 128 / 256 / 512 px — the small tiers matter because a
32px anti-aliased icon carries its boundary signal almost entirely in partially-covered
pixels, which is exactly what a thresholding tracer discards first.

**Bring your own.** `--svg-dir` for other ground-truth SVG sets (Twemoji, Noto Emoji,
Fluent Emoji, Material, FluentUI, VectorGym); `--image-dir` for in-the-wild rasters with
no ground truth, where fidelity is only meaningful at 1x but every structural and
editability metric still applies.

### Baselines

| Runner | Status | Role |
|---|---|---|
| `vtracer` | local, MIT | The incumbent OSS colour tracer and primary baseline. The Python bindings expose the three knobs the CLI hides (`corner_threshold`, `length_threshold`, `splice_threshold`), which is what makes a proper sweep possible. |
| `potrace` | local, via pure-Python `potracer` | Bilevel control. Its optimal-polygon DP is the anchor-economy technique VTracer dropped for speed, so it marks what that cost. |
| `vectorizer_ai` | remote, **paid**, opt-in only | The commercial ceiling. |

Potrace itself is GPL and is **not** vendored; `potracer` is a clean-room Python port.

### Usage

```bash
pip install -e bench[baselines,perceptual]

inkvec-bench status                       # what's installed and usable
inkvec-bench build                        # generate corpus, render tiers
inkvec-bench run --tiers 64 128           # sweep runners x settings
inkvec-bench report                       # Pareto plots + HTML
```

Robustness protocol:

```bash
inkvec-bench run --perturb noise jpeg boundary
```

**Against the commercial ceiling — this uploads your corpus to a third party**, and
`production` mode **spends real credits**:

```bash
export VECTORIZER_AI_ID=... VECTORIZER_AI_SECRET=...
inkvec-bench run --runners vtracer vectorizer_ai --vectorizer-ai-mode production
```

`test` mode is free but watermarked, which corrupts every pixel metric; results from it
are tagged so they can never be silently mixed into a comparison.

## History

`inkvec_bench` was built before Inkvec's own tracing code existed, as the yardstick the
project set out to beat — deliberately, since a benchmark chosen after the fact tends to
flatter whatever was built. Its structural-economy and robustness protocols reproduce
those of two published works: **AnchorFlow** (arXiv 2605.19551, May 2026) and **AdaVec**
(Zhao et al., 2025) — see `docs/DESIGN.md` for the full citations. AnchorFlow's own
reported robustness bar under noise/JPEG/boundary-warp perturbation was AnchorFlow
+2.9%, AdaVec +20.7%, VTracer +106.7% parameter growth; `n_params` in the structure table
is directly comparable to AnchorFlow's reported figures (61.2 vs. VTracer's 206.4). These
are the published baselines the harness was built to reproduce, not numbers re-measured
for this release — treat them as context for why the harness is shaped the way it is,
not as a live comparison.

## Notes

- Rendering goes through **resvg**, deliberately: it is the same renderer family the
  Rust core uses, so harness measurements and engine self-checks agree. `cairosvg` is
  not used — it needs a native cairo DLL that is absent on typical Windows installs.
- Perceptual metrics (LPIPS, DISTS) need torch and are optional; everything else
  degrades gracefully without them.
- A cell that fails is recorded as a row with an `error` field rather than aborting the
  sweep. A tracer that crashes on 3% of inputs has told us something worth keeping.
- Structural and editability metrics are Python for now. They are pure geometry and
  could move into `inkvec-core` (Rust) so the engine can use them as internal invariants
  rather than only as external scoring.
