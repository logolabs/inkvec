# Constants and thresholds

Every numeric constant and threshold in the tracing pipeline, in one place, with where it
comes from. This is the companion table [`README.md`](README.md) and the `.html` pages
refer to.

Each row gives the constant's current location as `file.rs:line` inside `crates/`, and a
one-line statement of what it controls. The **basis** column classifies how the value was
arrived at, using four labels:

- **derived** — an exact consequence of another fact (a unit conversion, a parameter count,
  a geometric identity). Changing the fact changes the constant.
- **measured** — chosen or confirmed by running the corpus and recording a number (a sweep,
  an A/B test, a regression that killed an earlier value).
- **motivated** — the existence and rough shape of the constant is explained in the source
  (why a floor or a cap is needed at all), but the specific number is not swept or derived.
- **none** — no derivation is stated anywhere in the source. This is the list of constants
  most likely to have been fitted to one example rather than measured across the corpus;
  a reader tuning the pipeline should treat these as the first candidates to re-derive.

Full context, measured numbers and quoted doc comments for every row below live in that
stage's own reference document — this table only summarizes. Paths are relative to
`crates/`.

## 01 — Intake ([01-intake.md](01-intake.md))

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `REF_EXTENT` | 128.0 px | `inkvec-cli/src/units.rs:17-31` | intake size every pixel-denominated constant was tuned at; above it `price_in_raster_units` scales `--min-area` and lambda | measured (3.54x/6.02x/11.62x the artist's parameters at 128/256/512 px, `units.rs:17-26`; the guard: 128ss objective 0.4005 -> 0.4112 without it, `inkvec-cli/src/lib.rs:470-476`) |
| `INTAKE_SCALE_FLOOR` | 1.5 | `inkvec-cli/src/lib.rs:121-123` | below this, `--intake-scale` leaves the input alone | measured (every corpus image reads 1.00) |
| `INTAKE_SCALE_CAP` | 8.0 | `inkvec-cli/src/lib.rs:124-126` | ceiling on how much `--intake-scale` discards | motivated |
| `--max-dim` default | 2048 px | `inkvec-cli/src/args.rs:254, 358-362` | ceiling on traced (not emitted) size, applied at decode and again in `intake` | motivated |
| `--time-budget` split | 0.6 merge / 0.25 boundary-solve | `inkvec-cli/src/pipeline.rs:148-156` | advisory wall-clock split between the two stages that read a clock | none |
| boundary-solve budget floor | 50 ms | `inkvec-cli/src/pipeline.rs:155` | least wall-clock budget the boundary solve gets under any `--time-budget` | none |
| `MIN_SOURCE` (`pixel_grid`) | 16 px | `inkvec-cli/src/alpha/unblock.rs:102-110` | least source size the unblock keeps on the short axis | measured motive (the old 64 px floor on both sides undid 4x wordmarks only 2x) |
| `MIN_SOURCE_LONG` (`pixel_grid`) | 64 px | `inkvec-cli/src/alpha/unblock.rs:112-118` | least source size on the long axis; a smaller source comes back as a finer lattice | motivated (the old floor) |
| `MIN_CHANGES` (`pixel_grid`) | 48 | `inkvec-cli/src/alpha/unblock.rs:120-136` | least change positions, both axes, for a lattice to be believed | derived (accidental fit below `3·n·(p+1)²·0.6^r`) |
| unblock pitch floor | 2 (`m <= n/2`) | `inkvec-cli/src/alpha/unblock.rs:69-72, 376-400` | least factor undone; adjacent changes end the scan | measured (pitches 1.2-2 fitted a native 24 px icon) |
| `SOFT_FRACTION_GATE` | 0.9 | `inkvec-trace/src/softness.rs:89-95` | least share of edges wider than native for soft intake | measured (native at most 0.18, resampled 1.00) |
| `SOFT_EDGE_VAR` / `NATIVE_EDGE_VAR` | 0.3 / 0.25 | `inkvec-trace/src/softness.rs:78-82` | an edge's spread above which it is soft / a core at or below which it is native | derived (one partial pixel: `c(1-c) <= 1/4`) |
| `CORE_SHARE` | 0.25 | `inkvec-trace/src/softness.rs:83-86` | share of its largest difference a difference needs to be in an edge's core | derived |
| `SHARP_VETO` | 0.5 | `inkvec-cli/src/soft_intake.rs:59-65` | share of native-sharp cores at which soft intake stands aside (a glow or shadow) | measured (glow/shadow >= 0.80, upscales <= 0.20) |
| `MIN_UPSCALE` | 3 | `inkvec-cli/src/soft_intake.rs:85-99` | least measured upscale soft intake reduces | measured (`down2up` 0.248 -> 0.295 when reduced) |
| `MIN_FEATURE_PX` | 3.0 px | `inkvec-cli/src/soft_intake.rs:101-108` | least width the thinnest features keep after a reduction | measured |
| `PROOF`, `FEW`, `ENOUGH` | 0.95, 4, 40 | `inkvec-cli/src/leak.rs` | share of the pixels off the mix of two inks that some page has to explain, fewest of them for a pair, fewest in the picture | motivated |
| `MOSTLY` | 0.5 | `inkvec-cli/src/leak.rs` | share of all borders the page has to show along | measured (mosaics and flags 0.58 to 1, a false find 0.07; three between, at 0.11 to 0.39, are left alone) |
| `UNLIKE`, `SHADINGS`, `SHAPES` | 0.3, 4, 16 | `inkvec-cli/src/undo.rs` | a JPEG is repaired a second time if the quick trace, damaged like it, is off by over a level in more than this part of its blocks, and has at least so many gradients, or none and at least so many shapes | measured (39 of the gate's 246 JPEGs are above 0.3; the 15 with one to three gradients gained nothing on the whole, the 8 flat ones of ten shapes or fewer 0.05°) |
| `INTAKE_PARALLEL_MIN` | 65,536 px (256 x 256) | `inkvec-cli/src/alpha.rs:826-828` | below this the transparency scan and the flatten run on the calling thread | motivated |
| `FLATTEN_CHUNK` | 16,384 px | `inkvec-cli/src/alpha.rs:829-830` | pixels per parallel job of the flatten, smallest job of the transparency scan | none |
| `PARALLEL_MIN_PIXELS` (load) | 65,536 px (256 x 256) | `inkvec-trace/src/load.rs:274-276` | below this the byte-to-float conversion runs on the calling thread | motivated |
| `CONVERT_CHUNK_PIXELS` | 65,536 px | `inkvec-trace/src/load.rs:278-280` | pixels per parallel job of the byte-to-float conversion (64 jobs at 2048 x 2048) | motivated |
| `UNIT` | `k / 255`, k = 0..=255 | `inkvec-trace/src/load.rs:282-296` | the float each 8-bit sample becomes | derived (the old division's quotients, checked bit for bit) |
| `DEFAULT_MAX_ALLOC` | 512 MiB | `inkvec-trace/src/load.rs:211-212` | decode allocation limit every uncapped decode keeps | derived (the `image` crate's own default, checked by `the_capped_limit_extends_the_library_default`, `load.rs:953-969`) |
| `CAPPED_EXTRA_ALLOC` | 768 MiB (64-bit), 0 (32-bit) | `inkvec-trace/src/load.rs:214-223` | extra allocation a decode that will be capped may make, 1.25 GiB in all | motivated (holds 16384 x 16384 RGBA 8-bit or 12000 x 12000 16-bit, still refuses the 20000 x 20000 fuzz bomb; nothing on wasm's 4 GiB) |
| `SRGB_TOLERANCE` | 1 level | `inkvec-trace/src/load/icc.rs:66-67` | largest probe-colour move for an embedded profile to count as sRGB (image left untouched) | motivated (`icc.rs:30-34`: converting would only add a level of rounding noise) |
| `ROWS_PER_JOB` | 64 rows | `inkvec-trace/src/load/icc.rs:69-70` | rows per parallel job of the ICC-to-sRGB conversion | none |
| `COMPOSITE_PARALLEL_MIN` | 65,536 px (256 x 256) | `inkvec-trace/src/coverage.rs:235-236` | below this the composite over white runs on the calling thread | motivated |
| `MARGIN` (`choose_matte`) | 10.0 (CIEDE2000) | `inkvec-cli/src/alpha.rs:417` | closeness to a matte candidate to count as "swallowed" | none |
| `SWALLOWED` | 0.33 | `inkvec-cli/src/alpha.rs:325-330` | share of drawn-and-translucent mass a matte may swallow | motivated |
| `LOST_TO_WHITE` | 0.5 | `inkvec-cli/src/alpha.rs:332-342` | share of the silhouette lost to a white matte above which the cutout is turned on (without native alpha) | measured (white marks on transparent read 1.00, no screen-set icon above 0.32; the dE00-10 margin cost `emoji_u1f5a8` 0.53 -> 0.76) |
| `DRAWN` | 0.5 | `inkvec-cli/src/alpha.rs:410-418` | alpha above which a pixel counts as silhouette, not glow | motivated |
| `DRAWN_FLOOR` | 0.05 | `inkvec-cli/src/alpha.rs:487` | alpha below which a pixel is ignored entirely | none |
| `SOFT_SHARE` | 0.05 | `inkvec-cli/src/alpha.rs:415` | glow share that keeps white without the candidate ladder | none |
| `FLAT_ALPHA` | 0.02 | `inkvec-cli/src/alpha.rs:507` | neighbour-alpha spread counted as "flat" translucency | none |
| `DEGRADED_RESIDUAL` / `--sr-threshold` | 0.5 | `inkvec-sr/src/detect.rs:13-36` | interior-residual threshold above which `--sr auto` cleans | measured (30 icons, 5 conditions) |
| `--sr-scale` default | 2 | `inkvec-cli/src/args.rs:278` | output scale of the SR pre-pass | none |
| interior-residual normalisation | `sum / 9n` | `inkvec-sr/src/detect.rs:103-110` | matches the reference Python implementation | derived (deliberate match, not a bug) |

## 02 — Coverage ([02-coverage.md](02-coverage.md))

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `DEFAULT_SIGMA_MODEL` | 0.05 px | `inkvec-trace/src/coverage.rs:63-81` | floor added in quadrature to noise-derived positional sigma; 79% of the gate set's 86,060 boundary points sit at 0.050-0.060 | measured (analytic circles, `inkvec-trace/tests/subpixel.rs:107-167`; 0.10 moves the gate like `--lambda-scale 4.0`, `coverage.rs:73-80`) |
| `MAX_SIGMA` | 4.0 px (total clamped to `[0.001, 4]`) | `inkvec-trace/src/coverage.rs:162-170` | ceiling on positional uncertainty when the gradient vanishes | none |
| plateau fraction | 0.001 | `inkvec-trace/src/coverage.rs:441-444, 460` | how much of the luminance extreme defines `fg`/`bg` | motivated |
| extreme-band tolerance | 0.15 | `inkvec-trace/src/coverage.rs:465-466` | which pixels near each extreme are averaged into `fg`/`bg` | none |
| `LAPLACIAN_KERNEL` | `[4, -1, -1, -1, -1]` | `inkvec-trace/src/coverage.rs:300-306` | the noise estimate's 4-neighbour kernel | derived (the loop's arithmetic, pinned by `coverage.rs:1229-1240`) |
| Laplacian noise gain | sqrt(20), computed from `LAPLACIAN_KERNEL` | `inkvec-trace/src/coverage.rs:395` | corrects the 4-neighbour Laplacian's noise gain | derived; a hardcoded `sqrt(6)` was a bug, fixed 2026-09-08 |
| `NOISE_QUANTILE` | 0.10 | `inkvec-trace/src/coverage.rs:409-410` | quantile of the absolute Laplacian read as the noise level (was the median) | measured (median read 53 levels on a noiseless labyrinth against 0.57; 246 icons at 128/512/1024 px byte-identical, `coverage.rs:380-392`) |
| `Z10` | 0.12566 | `inkvec-trace/src/coverage.rs:412-415` | divides the 10th percentile to give a Gaussian sigma | derived (`Phi^-1(0.55)`, the half-normal's 10% point) |
| `MAD_TO_SIGMA` | 0.6745 (test-only) | `inkvec-trace/src/coverage.rs:308-310` | the old median-to-sigma conversion, kept for the regression test | derived (standard statistical constant) |
| `REACH`, `FAR_REACH`, `STRONG` | 3 px, 5 px, 12 levels | `inkvec-trace/src/grain.rs` | how far around a pixel noise is averaged, and from what strength of noise on the farther reach is used | measured (16 pictures with noise of 30 levels in Fast: 107 flaws a picture at 3 px, 3 at 5 px; the farther reach takes 2.5 times as long and gains nothing at 8 levels) |
| `ALIKE` | 2 | `inkvec-trace/src/grain.rs` | patches that differ by this many times what noise explains get no weight | motivated (patches of one colour are at 1, give or take 0.3); no sweep |
| `REST` | 0.5 | `inkvec-trace/src/grain.rs` | the second averaging pass takes the noise left for this part of what there was | measured (91 noisy emoji in Fast, raggedness 0.20 without the pass, 0.07 at each of 0.45, 0.6 and 0.8) |
| `SAME`, `SAME_ENOUGH` | 27, 6 | `inkvec-trace/src/grain.rs` | patches less than one level apart are the same one; six of them near a pixel say it has no noise | derived for noise of 2 levels and more |
| `Cut::AT_THE_END` | 0.25 σ | `inkvec-trace/src/grain.rs` | so near white or black an average is white or black | motivated (what the average of about thirty pixels is uncertain by there) |
| `NOISE_FLOOR` | 0.5/255 | `inkvec-trace/src/coverage.rs:312-317` | minimum `estimate_noise` can return | derived (half an 8-bit quantisation step; callers divide by it; test `coverage.rs:1242-1249`) |
| `LOUD`, `TILE`, `LOUD_TILES` | 1.5/255, 32, 4 | `inkvec-trace/src/coverage.rs` | the noise that is listened for, the tiles it is looked for in, and the fewest of them that say so | measured (3,806 clean renders: none with four such tiles and more than 3.5 % of all, a tenth being the limit; noise of 4 levels: all) |
| short-input noise | 1/255 | `inkvec-trace/src/coverage.rs:365-367` | what `estimate_noise` returns under 3x3 or for a short buffer | none |
| `confidence_penalty` floor | `saturation.max(0.05)` | `inkvec-trace/src/coverage.rs:536` | prevents unbounded penalty near-zero saturation | none |
| `confidence_penalty` cap | 8.0 | `inkvec-trace/src/coverage.rs:536` | ceiling on sigma inflation from low saturation | none |
| `EDGE_FLOOR` (`ringing_score`) | 24/255 | `inkvec-trace/src/coverage.rs:628-629` | gradient above which a pixel is an edge the ring is measured around | motivated |
| `CORE_D` / `RING_IN` / `RING_OUT` | 1 / 3 / 7 px (chamfer units 3 / 9 / 21) | `inkvec-trace/src/coverage.rs:630-634` | the core band (anti-aliasing) and the ring band (ringing) of `ringing_score` | motivated (ringing comes from an 8x8 DCT block and does not scale, `inkvec-trace/src/color.rs:520-521`) |
| `MIN_SAMPLES` (`ringing_score`) | 64 | `inkvec-trace/src/coverage.rs:635-636` | fewest core, ring or hot-pair samples for a non-zero score | motivated |
| `EDGE_FLOOR` (`intake_scale`) | 2/255 | `inkvec-trace/src/coverage.rs:833-834` | minimum first difference counted as a real edge | motivated |
| `MAX_W` | 64.0 | `inkvec-trace/src/coverage.rs:835-837` | clamp on a single edge-width observation | motivated |
| `MIN_W` | 0.25 | `inkvec-trace/src/coverage.rs:839` | lower clamp on a single edge-width observation | none |
| minimum edge observations | 16 | `inkvec-trace/src/coverage.rs:876-878` | below this, `intake_scale` returns 1.0 | none |
| `OVERSAMPLE_TOL` | 3.0 (8-bit levels) | `inkvec-trace/src/coverage/oversample.rs:10-24` | absolute round-trip error threshold for `oversample_factor` | measured; only safe downstream of `intake_scale`, never as a gate alone |
| `OVERSAMPLE_KEEP` | 0.5 (of `flat_error`) | `inkvec-trace/src/coverage/oversample.rs:26-53` | largest share of the image's detail a round trip may lose and still count as lossless (relative test, so a lone small shape on an empty canvas is not read as 8x) | measured (margins, 2026-10-02: corpus icons at 512/1024 px at most 0.31/0.17, the 38 px² disc 0.36/0.77/1.60 at /2, /4, /8; the half is a choice between them) |
| min. size for `oversample_factor` | 16x16, `sw`/`sh >= 8` | `inkvec-trace/src/coverage/oversample.rs:119-128` | avoids measuring on too little data | none |

## 03 — Palette ([03-palette.md](03-palette.md))

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `SAME_INK_DE00` | 1.5 (CIEDE2000) | `inkvec-trace/src/color.rs:330-347` | perceptual floor: colours this close are one ink | measured (swept 1.0 -> 0.4140, 1.5 -> 0.4124 on the screen set) |
| `SOFT_SAME_INK_DE00` | 5.0 | `inkvec-trace/src/color.rs:575-587` | same-ink floor on soft/oversampled intake | measured (a real brand mark upscaled 4x: 76 fills where the drawing has five) |
| `SOFT_NOISE_SIGMAS` | 3.0 | `inkvec-trace/src/color.rs:491-499` | noise-merge threshold, gated on soft-intake evidence only | measured (costs 10.9% objective if run unconditionally) |
| `NOISE_SIGMAS` | 0.0 | `inkvec-trace/src/color.rs:745-762` | clean-intake noise-merge threshold, deliberately off; read at `inkvec-trace/src/lib.rs:368-372` and `inkvec-trace/src/native.rs:901-905` | measured (costs 0.4328 -> 0.4451 on the screen set if always on) |
| `SOFT_INTAKE_EDGE` | 1.75 px | `inkvec-trace/src/color.rs:480-489` | edge width above which the intake is soft | measured (980-raster corpus edge-width survey: native max 1.50) |
| `SOFT_RINGING` | 0.12 | `inkvec-trace/src/color.rs:501-516` | ringing score above which the intake is soft (images under `RINGING_MIN_DIM`) | measured (240 clean rasters at 128ss: max 0.1023, highest real artwork 0.0370) |
| `SOFT_RINGING_LARGE` | 0.05 | `inkvec-trace/src/color.rs:518-531` | the same gate when both sides are at least `RINGING_MIN_DIM` | measured (at 512 px: zero false positives, 88-89% of JPEG caught at q85/60/40) |
| `RINGING_MIN_DIM` | 256 px | `inkvec-trace/src/color.rs:533-534` | smallest side at which `SOFT_RINGING_LARGE` applies | motivated (the fixed 3-7 px ring isolates one boundary only on larger images; screen set bit-identical below it) |
| `MEASURED_SIGMA_SCALE` | 1.0 | `inkvec-trace/src/color.rs:536-545` | share of `regularize::residual_sigma` believed when the noise is raised after labelling on a soft intake | measured (78 JPEG-re-encoded-as-PNG traces) |
| `MEASURED_SIGMA_CAP` | 8.0 levels | `inkvec-trace/src/color.rs:547-573` | ceiling on that measured noise (non-binding: `residual_sigma` clamps itself to 8) | measured (791 traces across all classes) |
| `DEFAULT_MERGE_DISTANCE` | 0.035 (OKLab) | `inkvec-trace/src/color.rs:175-200` | palette merge radius | measured (swept 0.055/0.040/0.035/0.030 on the full set; 0.035 best) |
| `MIN_INK_WEIGHT` | 0.004 | `inkvec-trace/src/color.rs:202-211` | claimed share under which a candidate is rare and must be represented (`color/represent.rs`); the first ink is never rare (`color/mdl.rs:232`), and on the transparent-image walk neither is the first ink that draws something (`native/palette.rs:228-266`) | motivated |
| `MIN_VOTES` / `VOTE_SHARE` (`color/represent.rs`) | 8 px / 8 / 16384 | `inkvec-trace/src/color/represent.rs` | unexplained pixels a rare candidate needs: `max(MIN_VOTES, VOTE_SHARE · n)`, 8 px at 128², 128 px at 512² | measured (the research's share sweep: 0.001 and 0.0005 gave the same result; with the mixture test, gate quality-128ss -1.99 %, 512ss -1.37 %) |
| `MIX_INKS` (`color/represent.rs`) | 4 | `inkvec-trace/src/color/represent.rs` | most inks around a pixel (by neighbour count) its mixture is drawn from, plus the clear ground on the two-ground walk | none |
| mixture tolerance (`represent::mixture_tolerance`) | `max(3σ, 0.025)` sRGB | `inkvec-trace/src/color/represent.rs` | residual above which a pixel is not explained by the inks around it; the absorption stages' tolerance | derived (same as `regions::absorb_blend_slivers`) |
| `OVERSHOOT` (`color/represent.rs`) | 0.15 | `inkvec-trace/src/color/represent.rs` | resampling overshoot a pixel may be explained as: 15 % of a chord beyond an end, or an ink scaled by up to 1.15 | measured (Pillow `LANCZOS` 2x: hard step 10.0-10.5 %, anti-aliased 3.7-4.0 %, premultiplied rim 1.108x) |
| `SNAP_DE00` (`color/snap.rs`) | 0.5 (CIEDE2000) | `inkvec-trace/src/color/snap.rs` | a flat face this close to its ink's colour is painted it | measured (1.5 and 1.0 worse on quality-512ssop, +1.31 % / +1.30 %; 0.5 within noise) |
| `STEP` (`color/plateaus.rs`) | 6/255 | `inkvec-trace/src/color/plateaus.rs` | on a JPEG, least difference between neighbours that is a colour step | motivated |
| `REACH` | 8 px | `inkvec-trace/src/color/plateaus.rs` | how far a step damages a JPEG | derived (a block of the codec); measured (one level at most beyond it, 99 % of pixels) |
| `SPREAD`, `SAME` | 2, 3 levels | `inkvec-trace/src/color/plateaus.rs` | colours this near are one plateau; an ink this near a plateau is that plateau's | motivated |
| `FLAT`, `LEAST` | 3 px, 24 px | `inkvec-trace/src/color/plateaus.rs` | how far a plateau's pixel sees nothing else; fewest pixels of one | none |
| `MOVED` | 10, 10, 5, 3.6, 2.4, 2.4, 2 levels | `inkvec-trace/src/color/plateaus.rs` | how far a JPEG may move the colour of a region whose best pixels are 0, 1, 2 ... px from a step, chroma counted half | measured (82 icons of the `web` tier against the artists' drawings) |
| `REP_DE00` (`color/snap.rs`) | 1.5 (= `SAME_INK_DE00`) | `inkvec-trace/src/color/snap.rs` | a face counts as its palette entry's, when the ink's colour is chosen, within this | derived |
| `BLEND_INTERIOR_FRACTION` | 0.25 | `inkvec-trace/src/color.rs:213-228` | interior-fraction threshold, anti-aliasing vs. ink; also the escape rule's (`escape_needs_interior`, `color.rs:247-321`) | measured (swept against conflicting optima on two corpora; the escape rule: crest 3 inks -> 1, ring2x dE00 -2.4 %) |
| `BLEND_STRADDLE_FRACTION` | 0.5 | `inkvec-trace/src/color.rs:230-241` | straddle-fraction threshold | motivated |
| `STRADDLE_STEP` | 0.12 | `inkvec-trace/src/color.rs:242-245` | how far along the A-B axis a neighbour must sit to count as the far side (clipped to half the room left, floor 0.02, `color/mdl.rs:456-459`) | motivated |
| `BLEND_TMIN` | 0.04 | `inkvec-trace/src/color.rs:589-591` | interior-mixture band on the A-B colour axis (was the env variable `INKVEC_BLEND_TMIN`) | none |
| blend chord tolerance | 1.6 x `merge_distance` | `inkvec-trace/src/color/mdl.rs:367` | how far (OKLab) a candidate may sit from the chord between two inks and still be a blend of them (same in `native/palette.rs:440`) | none |
| `JND_FLOOR` | 0.012 (OKLab) | `inkvec-trace/src/color.rs:739-743` | below this, two colours are never treated as separate inks (gates the MDL escape, `color/mdl.rs:254`) | none |
| `PARAMS_PER_INK` | 3.0 | `inkvec-trace/src/color.rs:323-324` | one parameter per OKLab channel | derived |
| `BINS` | 24 per OKLab axis | `inkvec-trace/src/color/mdl.rs:470-471` | the candidate grid of `frequency_modes` | none |
| `STAT_PIXELS` | 65536 | `inkvec-trace/src/color.rs:784-797` | cap on per-candidate statistical pass cost (stride `color.rs:808-825`) | derived (matches the 128px tuning point) |
| `SPREAD_SAMPLES` | 8192 | `inkvec-trace/src/color/distinct.rs:196-198` | most pixels the spread's median is taken over | motivated |
| `CLEAR_INK_ALPHA` | 0.02 | `inkvec-trace/src/native.rs:376-377` | opacity at or below which a native ink is the clear ground: not counted against `max_colors`, does not use up the rarity exemption | none |
| `LEVEL_GAP` / `LEVEL_SPREAD` / `MIN_SHARE` / `CLEAR` (`split_alpha_inks`) | 0.15 / 0.06 / 0.02 / 0.05 | `inkvec-trace/src/color.rs:1006-1012` | how opacity levels of one ink are cut, kept and snapped to clear (inks with at least 16 pixels, `color.rs:1028`) | motivated |
| `ONE_COLOUR` | 0.1 | `inkvec-trace/src/color.rs:282` | share of a thin blend's pixels that must show one colour for it to be an ink | measured (470 candidates on half the corpus at 128 px) |

## 04 — Regions ([04-regions.md](04-regions.md))

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `min_region` shipped default | 2 px | `inkvec-cli/src/args.rs:251`, `inkvec-cli/src/pipeline.rs:183`, `inkvec-trace/src/lib.rs:214` | smallest component kept by despeckle; `min_region.max(2)` is the carve's minimum feature size (`inkvec-trace/src/lib.rs:679`); scaled by the oversampling factor squared above `REF_EXTENT` (`inkvec-cli/src/lib.rs:381-395`) | measured (a 9 px colour-mode floor was tried and measured worse, `inkvec-cli/src/pipeline.rs:176-181`) |
| `SADDLE_SIGMAS` | 3.0 | `inkvec-trace/src/regions.rs:40-44` | sigma a corner's coverage must clear 0.5 by before a saddle resolves (research build only) | motivated (a standard "three sigma" bar, not swept) |
| `MAX_FACES` | 65,535 (`u16::MAX`) | `inkvec-trace/src/regions.rs:205-208` | most faces a face map can number; past it `cap_components` merges the smallest components into their neighbours (`inkvec-trace/src/regions.rs:293-416`) | derived (`u16` face ids, `u16::MAX` reserved for the outside of the image) |
| absorption rounds | 2 | `inkvec-trace/src/regions.rs:768-769, 792` | rounds of whole-sliver absorption | motivated (one dissolved sliver can leave a neighbour thinner) |
| absorption thinness gate | interior < area/5 | `inkvec-trace/src/regions.rs:678-679, 704` | candidate slivers for blend absorption | motivated |
| absorption dominant-neighbour gate | top 3 neighbours >= 4/5 of foreign contacts | `inkvec-trace/src/regions.rs:680-683, 717-719` | which components are candidate slivers | motivated |
| absorption pass threshold | >= 4/5 pixels within tolerance | `inkvec-trace/src/regions.rs:684-685, 742` | whether a qualifying component is absorbed | motivated |
| translucency gate | alpha < 0.99 | `inkvec-trace/src/regions.rs:736, 1002` | when the white backdrop joins the candidate inks | none |
| `tol` (both blend passes) | `max(3*sigma_noise, 0.025)` sRGB | `inkvec-trace/src/regions.rs:764-766, 787, 959` | how close a pixel must be to a mixture hypothesis | motivated (the floor keeps near-zero sigma on clean synthetic input from rejecting blends over float rounding; 0.025 itself not derived) |
| `reassign_blend_pixels::ROUNDS` | 4 | `inkvec-trace/src/regions.rs:958` | rounds of per-pixel reassignment | none |
| reassign "beats own label" margin | residual < 0.5 * distance to own ink | `inkvec-trace/src/regions.rs:940-941, 1018` | how much better a blend hypothesis must be to move a pixel | motivated |

## 05 — Gradients ([05-gradients.md](05-gradients.md))

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `PARAMS_FLAT` | 3.0 | `inkvec-trace/src/gradient.rs:76-77` | flat-fill description length | derived |
| `PARAMS_LINEAR` | 10.0 | `inkvec-trace/src/gradient.rs:78-79` | linear-gradient description length | derived |
| `PARAMS_RADIAL` | 9.0 | `inkvec-trace/src/gradient.rs:80-81` | circular-radial description length | derived |
| `PARAMS_RADIAL_ELLIPTIC` | 11.0 | `inkvec-trace/src/gradient.rs:82-83` | elliptical-radial description length | derived |
| `PARAMS_STOP` | 4.0 | `inkvec-trace/src/gradient.rs:84-85` | cost of each interior stop | derived |
| `MAX_MID_STOPS` | 2 | `inkvec-trace/src/gradient.rs:86-88` | most interior stops fitted | measured (corpus stop-count survey) |
| `MIN_GRADIENT_PIXELS` | 16 | `inkvec-trace/src/gradient.rs:90-91` | fewest interior samples before a gradient is attempted; interior a flat component needs to keep its own colour in the merge write-back | motivated |
| `BIMODAL_MARGIN` | 0.85 | `inkvec-trace/src/gradient.rs:92-96` | ramp-vs-step decision threshold; a constant (`inkvec-trace/src/gradient.rs:1065`), the `INKVEC_BIMODAL` override removed | motivated |
| `MIN_VISIBLE_CONTRAST` | 1.5/255 | `inkvec-trace/src/gradient.rs:98-100` | floor on visible contrast for any gradient candidate | motivated |
| `MIN_RAMP_SUPPORT` | 0.10 | `inkvec-trace/src/gradient.rs:101-107` | least fraction of samples a gradient must visibly shade | motivated (concrete regressions, value not derived) |
| `QUANT_HALF_STEP` | 0.5/255 | `inkvec-trace/src/gradient.rs:109-129` | residual dead zone from 8-bit quantisation | derived |
| `MIN_SHARED_BOUNDARY` | 3 | `inkvec-trace/src/gradient/bands.rs:26-27` | fewest seam pixel pairs before a union is considered | none |
| `DISTINCT_FLATS` | 2.5/255 | `inkvec-trace/src/gradient/bands.rs:101` | two flat fills further apart are merged only if the union explains their own pixels as well as they do | motivated (`noto-emoji/emoji_u1f377`) |
| `REGION_PARAMS` | 8 | `inkvec-trace/src/gradient/bands/recut.rs:60` | numbers a region or a layer of the re-cut is charged besides its fill's | motivated; measured (4 and 16: no difference) |
| `MISFIT`, `FLAT_MISFIT` | 1.6/255, 1.01/255 | `inkvec-trace/src/gradient/bands/recut.rs:73` | how close a fill, or a flat, must come to a pixel to explain it | motivated (one level of rounding) |
| `EDGE_REACH` | 2 px | `inkvec-trace/src/gradient/bands/recut.rs:85` | how far the two flats may be whose soft edge a pixel is | motivated (the evidence radius); measured (3: no difference) |
| `SHAPE_PRICE` | 0.01 nats/px | `inkvec-trace/src/gradient/bands/recut.rs` | what a region or a layer costs per pixel of the image, besides its numbers; also the least misfit of a smooth area worth painting again | motivated (one level over a 600th of the image pays for a shape) |
| `FORGIVEN` | 1.5/255 | `inkvec-trace/src/gradient/bands/recut.rs` | difference from its pixels that costs a fill nothing | motivated (a level and the rounding) |
| `SHARP`, `BLURRED` | 1 + 1 px, 4 + 2 px | `inkvec-trace/src/gradient/bands/recut.rs` | how long the step of a real edge takes and the colour needs to be level again; the second where a codec blurred it | motivated |
| `LEAST_RAMP`, `LEAST_RAMP_LOSSY` | (3, 3) px, (9, 4) px | `inkvec-trace/src/gradient.rs` | a gradient, and a see-through layer, whose colour is level before and after a ramp shorter than this is an edge | measured (8 of 117 of the artists' opaque gradients are shorter at 128 px, none at 512 px, 8 at 400 px as JPEGs) |
| `EDGE_STEP` | 8/255 | `inkvec-trace/src/gradient.rs` | least colour change of such a ramp | motivated |
| `VERBATIM`, `VERBATIM_SQUARE` | 24 ln 2 = 16.6 nats, 9 × that | `inkvec-trace/src/gradient/bands/recut.rs` | most that one pixel's misfit can cost an area's paint, on a JPEG and on a clean image | derived (the pixel, or the square it stands for, written out in 3 channels of 8 bits) |
| `FALSE_LINE`, `FALSE_STEP` | 2 × 24 ln 2 = 33 nats/px, 2/255 | `inkvec-trace/src/gradient/bands/recut.rs` | what a pixel of line costs that the old bands draw through smooth shading, and the least step seen as one | motivated (the two pixels beside it, written out); measured (from 20 on the rings of `emoji_u1f468_1f3ff_200d_1f393` go; between 0 and 40 three of 246 icons change at 128 px) |
| `ROUNDS`, `SETTLED` | 3, 0.1 | `inkvec-trace/src/gradient/bands/recut/again.rs` | most times an area of a JPEG is painted again, and the share of a shape a round must save for another | measured (false steps −21 % with one round, −25 % with three); `SETTLED` none |
| `EDGE`, `CLEAR` | 6/255, 2 px | `inkvec-trace/src/gradient/bands/recut/again.rs` | how far the colours step across a line for the picture to have an edge there, and how far from it they are read | measured (3 levels: 2 % more visible flaws); motivated (what a codec smears) |
| `NOISE_MISS` | 0.1 nats/px | `inkvec-trace/src/gradient/bands/recut.rs` | what a codec leaves on every pixel of a flat colour: a miss below it is no shading | measured (flat logos 0.02 to 0.07, shaded hair and skin about 1; 0.2 and 0.4 were worse) |
| `GROWN` | 32 | `inkvec-trace/src/gradient/bands/recut/again.rs` | a part given less than one in this many of its pixels keeps its fill | none |
| `RIMLESS` | 8 px | `inkvec-trace/src/gradient/bands/recut.rs` | least length of a seam between two thick sides for it to speak for the whole seam, on a JPEG | none |
| `ONE`, `MOVES` | 3, 5 levels | `inkvec-trace/src/gradient/bands/seams.rs` | most that the colour may step on average across a whole border for one fill to take both sides, and across its calm stretch for it to move, on a JPEG | measured (cuts through shading 1 to 3, faint shapes from 8; `ONE` 2 and 4 about the same; `MOVES` 3: half the gain, none: the snowboarder's goggles lost their frame) |
| `REACH` | 12 px | `inkvec-trace/src/gradient/bands/seams.rs` | how far a side is taken past the border to find where it ends | none |
| `TURNS` | 2 | `inkvec-trace/src/gradient/bands/seams.rs` | turns that two fills and the border between them get to settle | measured (5, twice over: no better, slower) |
| `DEEP`, `TELLING` | 4 px, 4 pairs | `inkvec-trace/src/gradient/bands/seams.rs` | how deep the colour's run is read beside a border, and fewest pairs of pixels that tell a step | none |
| `STEADY`, `ROUNDED` | 0.2, 1.5/255 | `inkvec-trace/src/gradient/regions.rs` | how unequal the steps of a steady ramp may be, as a share of a step or by rounding | motivated |
| `FOREIGN_INK`, `MIN_FOREIGN` | 30/255, 6 px | `inkvec-trace/src/gradient/bands/ink.rs` | how far a small shape's pixels must be from every blend of its ink for the ink to be another shape's, and the fewest pixels asked | measured (12/255 changed 25 icons at 128 px and made several worse, 30/255 ten) |
| `AGAIN`, `SHOWN` | 0.012, 0.06 (OKLab) | `inkvec-trace/src/native/palette.rs` | how near a pixel's colour is to a refused one to speak for it, and how far from its ink a pixel still shows it, in the second look | measured (`AGAIN` 0.02 and no limit left more jagged outline at 128 px) |
| `UNSEEN` | 2e-6 | `inkvec-trace/src/native/fade/cut.rs` | most squared error per pixel of the picture that a see-through fade may save and still be painted flat | measured on `noto-emoji/emoji_u1f6c0_1f3ff` (41 gradients to 33; at 8e-6 steps show) |
| `KNIT` | 4,096 px | `inkvec-trace/src/native/fade/cut.rs` | largest see-through area whose bands are joined two by two | cost bound |
| `ROUNDS`, `MOST` | 3, 65,536 | `inkvec-trace/src/gradient/bands/colours.rs` | rounds of the colour solve, and most pixels of one fill it looks at | none |
| `STRAY` | 1.5/255 | `inkvec-trace/src/gradient/bands/colours.rs` | how far a pixel may be from its fill before the colour solve counts it for less | motivated (as `FORGIVEN`) |
| `LEAST`, `SAME` | 24 px, 2.5/255 | `inkvec-trace/src/gradient/bands/colours.rs` | fewest pixels a level end's colour is read from, and how far it may be from the fitted one | none |
| `KNOWN`, `NEAR` | 0.5 nats/px, 6/255 | `inkvec-trace/src/gradient/bands/share.rs` | a piece whose fill misses more takes no part in sharing; how far off a pair's gradient may start | none |
| `POINTS`, `MAX_PIECES` | 256, 160 | `inkvec-trace/src/gradient/bands/share.rs` | pixels a piece is judged on; most pieces tried with one another | none |
| `WALL_STEP`, `WALL_FALL` | 4/255, 0.4 | `inkvec-trace/src/gradient/bands/recut.rs` | least step of a real edge inside a smooth area, and the share of it the pairs two pixels further may still take | motivated |
| `MIN_CORE`, `MAX_CORES` | 1/66, 4 | `inkvec-trace/src/gradient/bands/recut.rs` | smallest share of a part, and most, of the flat patches tried as a layer's solid core | none |
| `LAYER_ROUNDING` | 0.3/255 | `inkvec-trace/src/gradient/bands/recut.rs` | error a see-through layer adds to a pixel, for the renderer's rounding after each | motivated (a uniform half level is off by a quarter on average) |
| `RIM_WEIGHT` | 0.1 | `inkvec-trace/src/gradient/bands/recut.rs` | what a pixel just past a part counts | measured (0 and 0.1: 0.969 and 0.925 of the colour error; 1 made the peach worse) |
| `MIN_LOST` | 6 px | `inkvec-trace/src/gradient/bands/recut.rs` | fewest pixels of a lost shape, and fewest that one of the layers over a flat colour covers | none; without the second 10 instead of 7 of 1,021 flat icons the gate does not hold come back with a gradient |
| `FAINT` | 16/255 | `inkvec-trace/src/gradient/borders.rs` | most that two fills may differ at a pixel to trade it | measured (8, 16, 28: 0.342, 0.331, 0.327 direction error on JPEGs; 28 also moves edges of flat logos) |
| `FAINT_CODED` | 28/255 | `inkvec-trace/src/gradient/borders.rs` | the same on a JPEG | measured (see `FAINT`) |
| `BORDER`, `OUTLINE` | 2, 8 | `inkvec-trace/src/codec_noise.rs` | how many times more a JPEG's noise in the two colours counts than in the brightness, for a border between two fills and for an outline read from areas | motivated (a colour sample covers two pixels each way); measured (border 1, 2, 3, 4, 8: `jagged` 0.0094, 0.0086, 0.0087, 0.0093, 0.0084, visible flaws 0.561, 0.585, 0.585, 0.594, 0.626; outline 1, 2, 4, 8 with border 1: direction 0.308, 0.306, 0.305, 0.304) |
| `STRAY` | 3 px | `inkvec-trace/src/gradient/borders.rs` | how far from the border it found the second run on a JPEG, with each block's own noise, may move it | motivated |
| `OFF`, `CORE` | 6/255, 16 px | `inkvec-trace/src/gradient/carve/faint.rs` | how far off its fill a faint feature is, and how much of it lies inside | motivated |
| `STEEP` | 0.75 | `inkvec-trace/src/gradient/carve/faint.rs` | share of the step that the picture climbs along such a feature's border | measured (artists' borders 0.8 to 1, a candle's glow 0.5) |
| `PRICE` | 12 nats/px | `inkvec-trace/src/gradient/borders.rs` | what a border between two such fills costs for its length | motivated (the logarithm of the pixels there are); measured (20: the same) |
| `REACH`, `RADIUS` | 3 px, 6 px | `inkvec-trace/src/gradient/borders.rs` | width of the Gaussian that measures the length, and how far it is followed | measured (2, 3, 4: 0.333, 0.331, 0.334) |
| `MAX_GLAZES` | 8 | `inkvec-trace/src/gradient/glaze/solve.rs` | most see-through layers over one base | motivated; measured (12: the same) |
| `POINTS`, `LATTICE` | 1024, 8192 | `inkvec-trace/src/gradient/glaze/solve.rs` | points the layers are solved on, and looked for on | measured (700, 1024, 2048: 1.008, 1, 0.992 of the cost) |
| `ROBUST` | 1.5/255 | `inkvec-trace/src/gradient/glaze/solve.rs` | residual from which a point counts less than its square | motivated; measured (other values: the same cost) |
| `MAX_STEPS`, `MIN_GAIN` | 20, 0.002 | `inkvec-trace/src/gradient/glaze/solve.rs` | steps of one descent, and the gain that ends it | measured (12 to 100 steps: the same cost) |
| `THOROUGH` | 2 | `inkvec-trace/src/gradient/glaze/solve.rs` | layers for which every start is solved along with the rest | measured |
| `SEAM_STEP` | 8/255 | `inkvec-trace/src/gradient.rs` | fills this far apart at a border pixel meet in an edge | measured (8, 16, 30) |
| `MERGE_WORK_FLOOR` | 2^28 (268,435,456) units | `inkvec-trace/src/gradient/bands.rs:74-76` | least work cap any image's band merge gets | measured (11x the gate's largest spend, 23.2 M; above all 772 non-pathological stress images, largest 191 M; `inkvec-trace/src/gradient/bands.rs:44-57`) |
| `MERGE_WORK_PER_PIXEL` | 32 units/px | `inkvec-trace/src/gradient/bands.rs:30-72` | band-merge work cap past about 2900 x 2900 px: `max(MERGE_WORK_FLOOR, 32 * w * h)` | measured (twice the masthead's 16 units/px) |
| `MODEL_WORK_PER_SAMPLE` | 13 | `inkvec-trace/src/gradient/bands.rs:78-104` | gathered pixels one scored sample of a union fit is charged as (`union_work`) | measured (0.25 us/pixel gather vs 13.4 ms full-sample model selection, 2,243 union fits on `brands/sangchaimeter`) |
| `MAX_FIT_SAMPLES` | 4096 | `inkvec-trace/src/gradient/budget.rs:29-31` | most samples one fit scores | none |
| `FIT_PIXELS_CAP` | 65536 | `inkvec-trace/src/gradient/budget.rs:32-42` | pixels one fit gathers before it is sampled down | measured (identical output to fitting every pixel on two profiling logos at 1024 and 2048 px, `inkvec-trace/src/gradient/bands.rs:644-650`) |
| `CENTRE_SEARCH_SAMPLES` | 1024 | `inkvec-trace/src/gradient/budget.rs:43-45` | samples a radial or elliptical centre search evaluates per candidate centre | none |
| `LINEAR_LIGHT` | 50 nats | `inkvec-trace/src/gradient/bands/linear.rs` | what it takes to call a gradient blended in linear light | measured (9: up to one in eight gradients of the 29 icons, where the artists have none; 300: pictures made that way are missed) |
| `MAX_ASPECT` | 8.0 | `inkvec-trace/src/gradient/fit.rs:723-725` | largest aspect of an elliptical gradient | motivated |
| `RIM_REACH` | 1 px | `inkvec-trace/src/gradient/fit.rs:609` | how near a sample must be to a radial's centre for the centre's colour to be read off the ramp even past black or white | motivated (one step of the ramp) |
| `STRAIGHT_BOW` | 1 px | `inkvec-trace/src/gradient/fit.rs:632` | a radial started at its rim whose colour lines bow by less across the region is a linear gradient, and not a candidate | measured (0.5 px: 1 % more colour error at 512 px) |
| `SPLINE_KNOTS` | 8 | `inkvec-trace/src/gradient/fit.rs:62-67` | knots of the piecewise-linear profile the profile-aware radial search scores geometries under | measured by the round-2 research (`INKVEC_R2_SPLINE`), not tuned |
| `LM_MAX_EVALS` | 60 | `inkvec-trace/src/gradient/fit/profile.rs:122-125` | most score evaluations of one profile-aware refinement (Levenberg–Marquardt) | measured (mean 14.5 per search on `noto-emoji/emoji_u1f36a`; the compass search it replaced allowed 600 and 824) |
| `LM_REL_TOL` | 1e-9 | `inkvec-trace/src/gradient/fit/profile.rs:127-129` | relative score decrease below which an accepted refinement step ends the search | none |
| `LM_MU_MAX` | 1e10 | `inkvec-trace/src/gradient/fit/profile.rs:131-132` | damping at which the refinement gives up | none |
| `LM_STEP_TOL` | 0.01 px, 0.01 px, 0.001, 0.001 | `inkvec-trace/src/gradient/fit/profile.rs:135` | accepted step below which (in every coordinate) the refinement ends | motivated (the compass search it replaced stopped at 0.03 px) |
| `EDGE_STEP` | 6.0 (OKLab × 100) | `inkvec-trace/src/gradient/regions.rs:49-56` | pixel-pair step above which a seam pair is a discontinuity; a seam with more than half such pairs is an edge no union crosses (`is_edge`) | motivated (Chakraborty et al. 2025's `τ_d` at acda7ac's value for 128 px icons; 4 measured no better) |
| `IMPERCEPTIBLE_STOP_OKLAB` | 0.02 (OKLab) | `inkvec-trace/src/gradient/score.rs:143-146` | a gradient fitted to one region whose stops all lie closer than this is refused in model selection | derived (not below the emitter's `LEAST_SEEN`, so what is priced is drawn) |
| `IMPERCEPTIBLE_STEP` | 6/255 (sRGB, every channel) | `inkvec-trace/src/gradient/score.rs:147-151` | the same for stops this close in every channel; decides next to black, which OKLab stretches | motivated (greys 0.02 apart in OKLab differ by 5 to 7 levels) |
| `REPARTITION_PASSES` | 1 | `inkvec-trace/src/gradient/stops.rs:81-84` | passes re-placing two interior stops, each with the other held (`repartition`) | measured (the cookie at 512 px 0.126 -> 0.083 dE00; gate quality-512ss −1.99 % -> −3.87 % against v0.2.5); one pass, not swept |
| `RAMP_STEP_DE00` | 15.0 (CIEDE2000) | `inkvec-trace/src/gradient/regions.rs:24-26` | largest ink difference for two flat bands to be tried as one ramp (region recovery) | none |
| `SMOOTH_STEP` | 3.0 (CIE76, Lab) | `inkvec-trace/src/gradient/regions.rs:28-34` | largest pixel-pair step inside one smooth region | motivated |
| `SMOOTH_FRACTION` | 0.5 | `inkvec-trace/src/gradient/regions.rs:36-38` | fraction of a seam's pixel pairs that must be smooth steps | none |
| `CARVE_RESIDUAL` | 0.06 | `inkvec-trace/src/gradient/carve.rs:16-20` | floor on the carve candidate threshold `max(8*sigma_noise, 0.06)` | motivated |
| `CARVE_MAX` | 64 | `inkvec-trace/src/gradient/carve.rs:21-22` | most features carved from one image | motivated |
| `CODEC_VARIANT_LEVELS` | 8 levels | `inkvec-trace/src/fast/codec.rs` | on a lossy intake, how close (luma-weighted YCbCr) an ink may lie to a heavier one and be the codec's variant of it | measured as part of the codec clean-up (`quality-web`); the value itself not swept |
| `LEAST_CONTRAST` | 0.1 | `inkvec-trace/src/fast/codec.rs` | least difference in brightness between two inks for a JPEG's border between them to be read from it | motivated (three times the noise beside an edge); measured (0.2: colour error +1 %) |
| `BLEED` | 26/255 | `inkvec-trace/src/fast/codec.rs` | how far such a pixel's chroma may be from its two inks' blend | as `LOSSY_CHROMA_TOL` |
| `BORDER_REACH` | 4 px | `inkvec-trace/src/fast/codec.rs` | how far such a border may move | motivated (the bleed's width); measured (1 px: +1 % colour error on the icons with gradients) |
| `CODEC_BAND` | 2 px | `inkvec-trace/src/gradient/carve.rs` | on a lossy intake, how far inside its region a pixel must lie to be carved | measured (`quality-web`, 1/2/3 px: 2 px is the one reach no gated axis reads worse at) |
| `CARVED_GAP` | 4 px | `inkvec-trace/src/native.rs:832` | fewest see-through pixels for which a carved feature is cut into paint and gap | derived (the fewest a feature is minted from) |
| `CARVED_PAINT_ALPHA` | 0.5 | `inkvec-trace/src/native.rs:691-700` | mean opacity at or above which a carved feature named by the clear ink is renamed to the nearest visible ink (native-alpha path, `name_carved_paint`) | measured (residue 0.14-0.36, painting it cost dE00 on 5 of 8 icons; paint 0.80-1.00) |
| `SOLID_SHARE` | 0.9 | `inkvec-trace/src/native.rs` | share of the pixels well inside a face of a see-through ink that must be solid for it to get a solid ink | measured (38 of the 40 faces with any such pixel are solid throughout, the other two at 35 % and 0.1 %) |
| `bic_lambda(n)` | 0.5 * ln(n) | `inkvec-trace/src/gradient.rs:405-412` | fill-selection lambda | derived (Bayesian information criterion) |
| `IRLS_ROUNDS` | 2 | `inkvec-trace/src/gradient/stops.rs:71-72` | Huber reweighting rounds when a stop profile is fitted | none |
| `MAX_SLIVER_MISFIT` | 4.0 | `inkvec-trace/src/gradient/stops.rs:74-76` (test at `inkvec-trace/src/gradient/stops.rs:499-549`) | rejects a new interior stop when the smaller side of its segment holds under 1/10 of the subsamples *and* its median residual exceeds 4x the other side's (floored at 1/255) | motivated; reachable from both the band merger and `fit_fill` via `fit_pixels` -> `fit_samples` -> `fit_mid_stops`; no stated derivation for 4.0 itself |

## 06 — Planar map ([06-planar-map.md](06-planar-map.md))

`build` itself has no free numeric constants — the topology decision is exact integer
equality, not a threshold. The one constant this stage's tests exercise indirectly belongs
to the upstream saddle merge; the two sizes after it choose only speed, never the map:

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `SADDLE_SIGMAS` (research build) | 3.0 | `inkvec-trace/src/regions.rs:44` | see 04-regions.md; reused unmodified here | motivated |
| `DIGIT` (`radix_sort_by_node`) | 11 bits (2,048 buckets) | `inkvec-trace/src/planar/cracks.rs:185` | digit width of the incidence radix sort; three passes at 2048 px | motivated (16 KiB of counters stay in L1 cache) |
| `LANES` (`RowRuns::new`) | 16 labels | `inkvec-trace/src/planar/runs.rs:84` | how many labels a run is extended by at once | motivated (two 128-bit compares on x86-64) |

### Shapes finer than a pixel (`fine.rs`, `fine/`)

The rows below say what the comment beside each constant says.

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `LARGEST` | `1 << 20` | `inkvec-trace/src/fine.rs:49` | the largest picture read, in pixels. Its map of sub-squares has sixteen times as many | motivated |
| `SMALL` | `128` | `inkvec-trace/src/fine.rs:53` | the shorter side, px, up to which the least shape stays the same; from there it grows with the side | motivated |
| `SIGMA` | `0.03` | `inkvec-trace/src/fine.rs:73` | how well the outline of the sub-squares is placed, in pixels | motivated |
| `ONE` | `2.0` | `inkvec-trace/src/fine.rs:148` | colours this close, in levels, are one | motivated |
| `FEW` | `5` | `inkvec-trace/src/fine.rs:196` | the most pixels of a face that is small enough to be an accident | motivated |
| `MOST` | `3` | `inkvec-trace/src/fine/shares.rs:37` | the most inks one pixel mixes | motivated |
| `TRIED` | `7` | `inkvec-trace/src/fine/shares.rs:39` | the most inks tried in one pixel | motivated |
| `FEW` | `4.0` | `inkvec-trace/src/fine/shares.rs:41` | the price of one more ink in a pixel, in nats | motivated |
| `LEAST` | `0.03` | `inkvec-trace/src/fine/shares.rs:43` | shares below this are noise in the pixel's last digit | motivated |
| `EXPLAINED` | `6.0` | `inkvec-trace/src/fine/shares.rs:45` | a pixel is explained when its misfit costs no more than this, in nats | motivated |
| `VISIBLE` | `5.0` | `inkvec-trace/src/fine/shares.rs:47` | root mean square misfit, in levels, from which an unexplained pixel may ask for a new ink | motivated |
| `NEW_INK` | `20.0` | `inkvec-trace/src/fine/shares.rs:49` | the price of a new ink, in nats | motivated |
| `OWN_INK` | `6.0` | `inkvec-trace/src/fine/shares.rs:51` | the price of one of the picture's own inks where it was not seen, in nats | motivated |
| `FROM_AFAR` | `3.0` | `inkvec-trace/src/fine/shares.rs:53` | the price of an ink that no pixel next to this one shows by itself, in nats | motivated |
| `PRESENT` | `0.08` | `inkvec-trace/src/fine/shares.rs:55` | a share that counts as the ink being there | motivated |
| `MOST_NEW` | `16` | `inkvec-trace/src/fine/shares.rs:57` | the most new inks a picture may get | motivated |
| `SAME` | `1.0` | `inkvec-trace/src/fine/shares.rs:59` | pixels this close, in levels, show the same colour | motivated |
| `APART` | `8.0` | `inkvec-trace/src/fine/shares.rs:61` | a colour this close to an ink, in levels, is that ink | motivated |
| `SHADE` | `20.0` | `inkvec-trace/src/fine/shares.rs:63` | how far a shading may stray from the fill it was given, in levels | swept: none, 20, 40, no limit |
| `BEND` | `3.0` | `inkvec-trace/src/fine/shares.rs:67` | how far a pixel of a fade may lie from the middle of its opposite neighbours, in levels | motivated |
| `REACH` | `5` | `inkvec-trace/src/fine/shares.rs:65` | pixels a gradient's correction looks around itself | motivated |
| `LOST` | `0.15` | `inkvec-trace/src/fine/shares.rs:68` | the share of a pixel that must have been lost to the labels for the picture to be read again | motivated |
| `ALIKE` | `0.25` | `inkvec-trace/src/fine/shares.rs:70` | shares that differ by no more than this are the same on both sides of a mirror | motivated |
| `JOB` | `256` | `inkvec-trace/src/fine/shares.rs:72` | pixels a thread takes at a time | motivated |
| `BELL` | table | `inkvec-trace/src/fine/shares.rs:908` | `exp(−d² / 4.5)`: a bell of one and a half pixels | derived |
| `U` | `4` | `inkvec-trace/src/fine/place.rs:22` | sub-squares per pixel side | derived |
| `TAPS` | `taps()` | `inkvec-trace/src/fine/place.rs:117` | cubic interpolation (Catmull–Rom) at the centres of the sub-squares: the weights of the five pixels around, from two before to two after | derived |
| `STEP` | `0.4` | `inkvec-trace/src/fine/place.rs:151` | the mean step, large steps counting more, as a part of the whole change | motivated |
| `STEP` | `0.05` | `inkvec-trace/src/fine/place.rs:438` | the price of a sub-square that costs nothing, so that a way is no longer than it must | motivated |
| `LEAD` | `0.25` | `inkvec-trace/src/fine/place.rs:485` | how far an ink leads at least in a sub-square it must have | motivated |

## 07 — Sub-pixel ([07-subpixel.md](07-subpixel.md))

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `MIN_UNMIX_CONTRAST` | 0.02 | `inkvec-trace/src/planar.rs:418` | floor on unmixing contrast below which a point does not move | none |
| `CORNER_COS` | 0.5 (60 deg) | `inkvec-trace/src/planar/chord.rs:15` | turning angle above which the tangent window narrows to 1 point | motivated (geometric bound) |
| `PAR_VERTICES` | 64 | `inkvec-trace/src/planar.rs:509` | fewest points before an edge's vertices are refined in parallel; smallest chunk one thread takes | motivated (a task of ~30 µs at 0.44 µs per vertex against rayon's few-µs split cost); schedule only, output identical |
| `PAR_MAP_VERTICES` | 512 | `inkvec-trace/src/planar.rs:523` | fewest boundary vertices in the map for the refinement, and symmetry detection beside it, to use threads | measured (per-icon serial/parallel timings by vertex count, `planar.rs:505-512`); schedule only, output identical |
| `SUBPX_WIN` (was `INKVEC_SUBPX_WIN`, *removed*) | 1 (the variable allowed 1..=8) | `inkvec-trace/src/planar/chord.rs:7-10` (measurement at `:47-58`) | width of the tangent-estimation window | measured (two points each side improved dE00 on a 620-icon subset but cost DISTS and caused a face-order regression on one icon; left at 1, LOG-43) |
| `REACH` (strip reading) | 3 px | `inkvec-trace/src/planar/strip.rs:41` | how far along a column the window's flanks are searched, from the inner neighbour's mean | motivated (geometric: a boundary within 45 deg of the column's normal crosses at most two of its pixels) |
| `SATURATED` (strip reading) | 0.06 | `inkvec-trace/src/planar/strip.rs:44` | unmixed coverage within this of 0 or 1 makes a pixel a window's flank | none (the flanks' own values are summed, so the sum stays unbiased: `strip_unbiased`) |
| `SIDE_TOL` (strip reading) | 0.05 px | `inkvec-trace/src/planar/strip.rs:52` | the corner test: largest disagreement at the vertex's border between the central and the one-sided cubics | derived (every cubic passes exactly, `side_stencil_cubic`; noise gain 0.7 per difference) |
| `MAX_STEP` (strip reading) | 1.5 px | `inkvec-trace/src/planar/strip.rs:56` | largest difference between adjacent column means, about 56 deg | none |
| `DEFAULT_SIGMA_MODEL` | 0.05 px | `inkvec-trace/src/coverage.rs:82` | see 02-coverage.md | measured |
| `CONTRAST_REF` | 0.25 | `inkvec-trace/src/planar.rs:1297` | reference contrast for `simplify_faint`'s inflation | none |
| `MAX_INFLATION` | 4.0 | `inkvec-trace/src/planar.rs:1298` | cap on `simplify_faint`'s sigma multiplier | none |
| `JUNCTION_MAX_MOVE` | 1.5 px | `inkvec-trace/src/planar/junctions.rs:74` | rejects an intersection solution beyond this move | none (the doc comment says only what it bounds; the 0.5 px trial 07-subpixel.md cites is not in the code) |
| `JUNCTION_MIN_CONDITION` | 0.02 | `inkvec-trace/src/planar/junctions.rs:79` | minimum eigenvalue ratio admitted for a junction intersection | derived (equivalent to rejecting crossings below ~16 degrees) |
| `junction_fit_points()` | 6 | `inkvec-trace/src/planar/junctions.rs:36` | interior points for near-junction extrapolation | none |
| `junction_skip()` | 1 | `inkvec-trace/src/planar/junctions.rs:43` | points nearest the junction excluded from the tangent fit | motivated |
| `junction_curvature_points()` | 16 | `inkvec-trace/src/planar/junctions.rs:50` | points used to test for significant curvature | none |
| `MIN_QUADRATIC_POINTS` | 5 | `inkvec-trace/src/planar/junctions.rs:216` | minimum points before a quadratic tangent model is tried | none |
| `CURVATURE_SIGNIFICANCE` | 3.0 | `inkvec-trace/src/planar/junctions.rs:217` | sigma threshold for preferring a quadratic tangent | motivated ("3-sigma" convention) |
| `TAPER_DEGREES` | 55.0 | `inkvec-trace/src/planar/junctions.rs:469` | branch angle admitted for taper testing | motivated (deliberately loose; see 07-subpixel.md) |
| `TAPER_MAX_MOVE` | 8.0 px | `inkvec-trace/src/planar/junctions.rs:471` | largest move a taper estimate may make | motivated |
| `TAPER_MAX_CONSUMED` | 0.35 | `inkvec-trace/src/planar/junctions.rs:473` | fraction of the shortest incident boundary a taper move may consume | none (the doc comment says what it bounds, not why 0.35) |
| `TAPER_MAX_SIGMA` | 1.0 px | `inkvec-trace/src/planar/junctions.rs:475` | largest standard error a taper estimate may carry | motivated |
| `TRIM_MIN_POINTS` | 4 | `inkvec-trace/src/planar/junctions.rs:403` | fewest points an edge keeps after trimming | motivated |
| `TRIM_LOOK` | 3 | `inkvec-trace/src/planar/junctions.rs:406` | how far ahead to look when deciding an edge's direction | motivated |
| `MIN_WIDTH` / `MAX_WIDTH` | 0.05 / 6.0 px | `inkvec-trace/src/taper.rs:104,108` | taper sample admission band | motivated |
| `MIN_SAMPLES` | 4 | `inkvec-trace/src/taper.rs:111` | fewest taper samples trusted | none |
| `MAX_DEFECT` | 0.15 px | `inkvec-trace/src/taper.rs:121` | largest tangent-circle residual admitted | measured (calibrated against three worked cases) |

## 08 — Boundary solve ([08-boundary-solve.md](08-boundary-solve.md))

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `MAX_STEP` | 0.35 px | `inkvec-trace/src/boundary_opt.rs:120` | largest displacement of any point in one L-BFGS step | none |
| `MAX_TOTAL` | 1.0 px | `inkvec-trace/src/boundary_opt.rs:124` | total leash from the point's starting position; also why the band never moves | motivated |
| `K_KINK` | 0.05 | `inkvec-trace/src/boundary_opt.rs:131` | kink weight, fraction of the data term's initial value | motivated (scaling rule derived, value not swept) |
| `K_ANCHOR` | 0.10 | `inkvec-trace/src/boundary_opt.rs:134` | anchor weight: a point 1 px from its start costs this fraction of the average point's share of the data term's initial value | motivated (scaling rule derived, value not swept) |
| `JUNCTION_ANCHOR` | 4.0 | `inkvec-trace/src/boundary_opt.rs:136` | multiplier on `w_anchor` at a junction point | none (its doc comment gives the reason, `planar::refine_junctions` has already placed the point, but not why fourfold) |
| `MIN_CONTRAST` | 2.0/255 | `inkvec-trace/src/boundary_opt.rs:138` | colour or opacity difference that counts as a boundary when choosing where alpha is a fourth channel | none |
| `GRID_LIMIT` | 1e9 px | `inkvec-trace/src/boundary_opt.rs:232` | largest coordinate whose gridlines `crossings` walks; a segment beyond it contributes no crossings | motivated (far inside the range where `m += 1.0` is exact, far outside any image) |
| `GRID_MAX_SPAN` | 2^20 gridlines | `inkvec-trace/src/boundary_opt.rs:236` | most gridlines `crossings` walks along one axis of one segment | motivated (a segment inside the image crosses at most its width or height) |
| `EPS` (in `priors`) | 1e-4 | `inkvec-trace/src/boundary_opt.rs:445` | floor inside the kink term's square root | motivated |
| fold-guard halving | ½ per round to 1/16, then 0 | `inkvec-trace/src/boundary_opt.rs:757-761` | how a boundary in a new self-crossing is backed off (only the boundaries in one) | none |
| `TURN` | 60° | `inkvec-trace/src/boundary_opt/teeth.rs` | least turn, left and right in turn, that makes a point part of a run of teeth | motivated (teeth turn by 95 to 135°); measured (45: level; 90: less smooth) |
| `RUN` | 4 points | `inkvec-trace/src/boundary_opt/teeth.rs` | fewest such points in a row that are teeth and not a notch | motivated; measured (3: smoother, colour and outlines a little worse; 5: less smooth) |
| `TINY_OUTLINE` | 32 points | `inkvec-trace/src/boundary_opt/teeth.rs` | closed outlines of fewer points keep their teeth | motivated (about 8 px across, where a star turns at every point); one unseen opening of 20 points had vanished without it |
| `REACH` | 1 px | `inkvec-trace/src/boundary_opt/band.rs:71` | band width (Chebyshev) round the pixels the starting boundary crosses | derived (follows from `MAX_TOTAL`) |
| `PARALLEL_CELLS` | 16384 band pixels | `inkvec-trace/src/boundary_opt/band.rs:149` | below it the band runs are evaluated on one thread (the result is the same either way) | none |
| `TABLE_BUDGET_FLOOR` | 256 MiB | `inkvec-trace/src/boundary_opt/band/tables.rs:9` | floor of the band-table budget `max(TABLE_BUDGET_FLOOR, TABLE_BUDGET_PER_PIXEL · w · h)`; past the budget the boundary solve is skipped and the measured boundary kept | measured (11x the gate's largest band table, 22.2 MB on the 2048 px masthead; 2.4x the largest of 772 stress images, 106 MB; `INKVEC_DIAG`, 2026-10-02) |
| `TABLE_BUDGET_PER_PIXEL` | 32 bytes a pixel | `inkvec-trace/src/boundary_opt/band/tables.rs:13` | growth of the band-table budget above its floor (binds above about 2900 x 2900 px) | motivated (lets an uncapped 8192 px trace keep twice the masthead's 14 bytes a pixel) |
| frame snap | 1e-3 px | `inkvec-trace/src/boundary_opt/band.rs:901` | how close to a frame line a point of a frame edge is snapped onto it and pinned | none |
| `MEMORY` | 3 | `inkvec-trace/src/boundary_opt/lbfgs.rs:103` | L-BFGS pairs kept | measured (3 did as well as 7, 15 or 30 with the Armijo search; 7 read -4.26 % against -4.37 % for 3 at 512 px with the Wolfe search) |
| `MAX_ITERS` | 64 | `inkvec-trace/src/boundary_opt/lbfgs.rs:111` | iterations per independent part (the former `INKVEC_BOPT_ITERS`, *removed*) | measured (-4.15 % dE00 at 512 px against -4.37 % at 128 iterations, 1.13x against 1.28-1.30x v0.2.5's trace time, 2026-10-03) |
| `FUNC_TOL` | 1e-7 | `inkvec-trace/src/boundary_opt/lbfgs.rs:117` | stop a part once a step lowers the energy by less than this fraction of the whole problem's changeable energy at the start | measured (a quarter as many parts at the cap as a part-relative 1e-6, -4.35 % against -4.13 % at 512 px) |
| `PG_TOL` | 1e-6 | `inkvec-trace/src/boundary_opt/lbfgs.rs:123` | stop a part once its projected gradient is below this fraction of the whole problem's largest gradient at the start | none (rarely fires: 0 of 13,285 steps) |
| `FTOL` | 1e-4 | `inkvec-trace/src/boundary_opt/linesearch.rs:82` | Moré–Thuente sufficient-decrease constant | motivated (the textbook value, Nocedal & Wright 2006) |
| `GTOL` | 0.9 | `inkvec-trace/src/boundary_opt/linesearch.rs:86` | Moré–Thuente curvature constant | motivated (the textbook value for quasi-Newton directions) |
| `XTOL` | 0.1 | `inkvec-trace/src/boundary_opt/linesearch.rs:89` | relative width of the interval of uncertainty below which a search stops | motivated (MINPACK-2's) |
| `MAX_EVALS` | 10 | `inkvec-trace/src/boundary_opt/linesearch.rs:94` | trials per line search | measured (96.3 % of 13,285 steps take one trial, none more than four) |
| `XTRAPL`, `XTRAPU` | 1.1, 4.0 | `inkvec-trace/src/boundary_opt/linesearch.rs:98-99` | extrapolation window before a bracket exists | motivated (MINPACK-2's) |
| `SHRINK` | 0.66 | `inkvec-trace/src/boundary_opt/linesearch.rs:102` | required shrink of a bracket over two trials, else bisect | motivated (Moré & Thuente 1994, §4) |
| `COARSE` | 4 px | `inkvec-trace/src/boundary_opt/folds.rs:36` | side of the fold guard's coarse join grid | motivated (about the length of a swept segment's range) |
| `MAX_COARSE_CELLS` | 64 | `inkvec-trace/src/boundary_opt/folds.rs:41` | a swept range over more coarse cells is paired with every segment directly instead of entering the grid | motivated (the planar map never has one; keeps a degenerate segment from filling the grid) |
| `MAX_RANGE_AREA` (segment bucket limit) | cell range `(x1-x0)*(y1-y0) <= 64` | `inkvec-trace/src/boundary_opt/folds.rs:45` | segments the fold guard counts (larger ones are never counted) | motivated (kept exactly from the hash grid it replaced) |

## 09 — Decode ([09-decode.md](09-decode.md))

The `decode` module is compiled only in a research build (`inkvec-trace/src/lib.rs:80-81`).

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `LEAK_GATE` | 0.05 | `inkvec-trace/src/decode.rs:63` | diagnostic threshold on `leak` (not gated on) | none |
| `MIN_VERTS` / `MAX_VERTS` | 3 / 16 | `inkvec-trace/src/decode.rs:64-65` | vertex-count range a candidate order may propose | none |
| `MAX_DEV` | 2.0 px | `inkvec-trace/src/decode.rs:68` | worst-case chord deviation before a face is "something else" | none |
| `CURVE_BIAS_PX` | 0.35 px | `inkvec-trace/src/decode.rs:70` | mean-offset threshold in `is_polygonal`'s curve test | none |
| `MIN_GAIN` | 0.5 | `inkvec-trace/src/decode.rs:77` | residual-cut fraction of `sse0` required for a decode | measured (screen set: 10 worse/7 better at 1.0, better on every axis at 0.5) |
| `EVIDENCE_OVERRIDE` | 0.0 (off) | `inkvec-trace/src/decode.rs:88` | residual-ratio threshold to skip the post-solve shape recheck | measured trade-off (0.5 fixes one case, costs 0.6% objective; default declines the trade) |
| `CURVE_MIN_SAMPLES` | 8 | `inkvec-trace/src/decode.rs:90` | fewest ring samples before the curve test applies | none |
| `THIN_PX` | 2.5 px | `inkvec-trace/src/decode.rs:96` | width above which a face is not attempted | measured (conditioning cliff location) |
| `PARAMS_PER_RIBBON` | 10.0 | `inkvec-trace/src/decode.rs:98` | parameter charge for one pooled ribbon | derived |
| `SHARE_MAX_PX` | 1.75 px | `inkvec-trace/src/decode.rs:101` | widest ribbon `share_widths` will pool | motivated |
| `MAX_RING_POINTS` | 512 | `inkvec-trace/src/decode.rs:103` | largest ring `ring_of` will accept | motivated |
| `PIXELS_PER_UNKNOWN` | 4 | `inkvec-trace/src/decode.rs:113` | boundary-cut band pixels required per free coordinate | motivated |
| `MAX_BBOX_PIXELS` | 20,000 | `inkvec-trace/src/decode.rs:114` | largest face bounding box attempted | none |
| `GN_ITERS` | 14 | `inkvec-trace/src/decode.rs:119` | Gauss-Newton iteration cap | none |
| `FD_STEP` | 0.01 px | `inkvec-trace/src/decode.rs:120` | finite-difference step for the coverage derivative | none |
| `MAX_STEP` | 0.35 px | `inkvec-trace/src/decode.rs:121` | per-iteration vertex step clamp; shared value with `boundary_opt::MAX_STEP` | motivated |
| `MAX_TOTAL` | 1.0 px | `inkvec-trace/src/decode.rs:130` | cumulative leash from a vertex's starting position | measured (uncapped: one emoji frame drifted to a 13-sided polygon) |
| `DECODED_SIGMA` | 0.05 px | `inkvec-trace/src/decode.rs:1277` | sigma given to written-back samples | motivated (matches `coverage::DEFAULT_SIGMA_MODEL`) |
| `SAMPLE_PX` | 1.0 px | `inkvec-trace/src/decode.rs:1278` | spacing of written-back samples along a decoded edge | motivated |
| GN damping schedule | mu0 1e-3, x4/reject, /3/accept, floor 1e-7, cap 1e9 | `inkvec-trace/src/decode.rs:1066,1181,1185-1186` | Levenberg step damping | motivated (standard schedule shape) |
| ridge in `varpro` | `1e-6 * trace / k` | `inkvec-trace/src/decode.rs:402` | regularises a fill column with no pixel support | motivated |
| turning-corner angle floor | 0.4 rad | `inkvec-trace/src/decode.rs:251` | minimum turning angle counted as a corner | none |

## 10 — Symmetry ([10-symmetry.md](10-symmetry.md))

No numeric thresholds. Every test is exact equality on integer pixel coordinates or exact
half-integer lattice points (`inkvec-trace/src/symmetry.rs:19-21,176-186,220,243,249,272`)
— a deliberate design choice, not an omission.

## 11 — Curve fitting ([11-fitting.md](11-fitting.md))

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `PARAMS_LINE` | 2.0 | `inkvec-fit/src/lib.rs:135` | line parameter cost | derived |
| `PRUNE_SLACK` | 4.0 | `inkvec-fit/src/lib.rs:127` (shared by `inkvec-fit/src/multimodel.rs:139`) | safety factor on the scan cut-off | motivated |
| `CORNER_CHAMFER` | 1.0 px | `inkvec-fit/src/lib.rs:601` | corner-adjustment chamfer allowance | derived (one level-set sampling step) |
| `CORNER_TURN_MIN` | pi/6 (30 deg) | `inkvec-fit/src/lib.rs:604` | when a vertex meeting is treated as a corner | none |
| `CORNER_DEGREES` | 45.0 | `inkvec-fit/src/lib.rs:937` | corner-vs-smooth-join threshold of `fit_path` | none |
| max-shift factor | 3.0x max(sigma), floor 0.25 | `inkvec-fit/src/multimodel.rs:991` | corner intersection displacement cap | motivated |
| `PARAMS_CUBIC` | 3.0 | `inkvec-fit/src/multimodel.rs:139` | default cubic parameter cost (`--bezier-cost` reprices it per trace, `cost.rs`) | measured on artists' files |
| `PRUNE_PATIENCE` | 8 | `inkvec-fit/src/multimodel.rs:160` | consecutive over-budget spans before the scan stops | measured, value not stated |
| `DP_MAX_POINTS` | 768 | `inkvec-fit/src/multimodel.rs:165` | decimation threshold | none |
| `DP_PAR_MIN_POINTS` | 128 | `inkvec-fit/src/multimodel/scan.rs:86` | shortest polyline whose scan is shared between threads | motivated (speed only) |
| `G1_BREAK_DEGREES` | 3.0 | `inkvec-fit/src/tangents.rs:25` | tangent break below which a join is nearly free (`--corner-angle` overrides) | measured on artists' files |
| `TANGENT_WINDOW_MAX` | 16 | `inkvec-fit/src/tangents.rs:28` | widest one-sided tangent window | none |
| `MAX_RESIDUAL_SAMPLES` | 32 | `inkvec-fit/src/candidates.rs:43` | cubic residual evaluation points (O(1) cap) | none |
| `NEWTON_STEPS` | 3 | `inkvec-fit/src/candidates.rs:46` | Newton steps for point-to-cubic projection | none |
| `MAX_ARM` | 1.0 | `inkvec-fit/src/candidates.rs:48` (used by `inkvec-fit/src/merge.rs:138`) | largest admissible control arm, as a fraction of chord | derived |
| `FREE_MAX_SWING` | 75.0 deg | `inkvec-fit/src/candidates.rs:53` | how far a free cubic's tangent may depart from the estimate | none |
| `DIRECTION_SAMPLES` | 8 | `inkvec-fit/src/candidates.rs:1182` | monotone-sweep samples for arc validity | none (asserted) |
| `MAX_ASPECT` | 12.0 | `inkvec-fit/src/candidates.rs:1354` | most elongated ellipse worth fitting | none |
| `MIN_POINTS` (ellipse) | 24 | `inkvec-fit/src/candidates.rs:1299` | minimum points to try an ellipse | none |
| `LENGTH_STRIDE` | 16 | `inkvec-fit/src/candidates.rs:1321` | ellipse candidate-length sampling | motivated (keeps the O(n) fit to a sparse grid) |
| bow-penalty factor | 4.0 | `inkvec-fit/src/candidates.rs:921` | arc-vs-line residual ratio that triggers the bow penalty | none |
| `PARAMS_ARC` | 3.0 | `inkvec-fit/src/curves.rs:188` | circular arc cost (default prices) | the cubic's |
| `PARAMS_ARC_WRITTEN` | 7.0 | `inkvec-fit/src/curves.rs:214` | circular arc cost under the written-arcs prices (`CostModel::with_written_arcs`, experimental, not exposed) | the numbers SVG writes |
| `CAP_TURN_DEGREES` | 90.0 | `inkvec-fit/src/candidates/turn.rs:43` | turn past which one cubic is charged as two, under the written-arcs prices | derived (Goldapp 1991: a cubic's circle error grows as the sweep to the sixth); 90 not swept |
| `PARAMS_ELLIPTICAL_ARC` | 7.0 | `inkvec-fit/src/curves.rs:221` | elliptical arc cost | derived |
| `MAX_ARC_DEGREES` | 120.0 | `inkvec-fit/src/primitives.rs:61` | longest single-arc sweep | derived (conditioning argument) |
| `MAX_REDUCED_CHI2` | 4.0 | `inkvec-fit/src/primitives.rs:436` | primitive acceptance gate | derived (tau^2 at default tau=2) |
| `PARAMS_CIRCLE` / `PARAMS_ELLIPSE` / `PARAMS_ROUND_RECT` / `PARAMS_RECT` | 3.0 / 5.0 / 6.0 / 4.0 | `inkvec-fit/src/primitives.rs:42-49` | primitive parameter costs | derived |
| cost-floor slack | `1e-9·(tr S + Σw·C²)` | `inkvec-fit/src/choice.rs:214` | absolute shrink of the single-line chi² floor that lets the image frame skip its dynamic program | derived (dwarfs the rounding of the scatter and of the sampled chi² below 2^20 points) |
| `BREAK_PARAMS` | 2.0 | `inkvec-fit/src/merge.rs:95` | joins a free cubic no longer meets smoothly (`INKVEC_MERGE_BREAK` *removed*) | derived |
| `MAX_SPAN` | 96 | `inkvec-fit/src/merge.rs:99` | longest merge run attempted, in measured points | motivated (bounds the pass at O(n · span)) |
| `MAX_RUN` | 4 | `inkvec-fit/src/merge.rs:106` | segments a merge run may absorb | none (was overridable, never swept) |
| `MAX_ROUNDS` | 6 | `inkvec-fit/src/merge.rs:116` | merge sweeps | motivated |
| `SMOOTH_SLACK` | 0.0 | `inkvec-fit/src/merge.rs:122` | parameters a merged curve may lose by and still be taken | measured (the `INKVEC_SMOOTH` experiment never moved the default) |
| `SAMPLES` | 96 | `inkvec-fit/src/merge.rs:125` | curve samples of the residual that decides a merge | none |
| `SEARCH_DEGREES` | 100.0 | `inkvec-fit/src/merge.rs:133` | free-cubic rotation search width | motivated (a 60-degree clamp put the optimum outside the search) |
| `COARSE_SAMPLES` | 24 | `inkvec-fit/src/merge.rs:136` | curve samples while ranking the coarse grid | none |
| `ANGLES` | ±90, ±65, ±45, ±22, 0 deg | `inkvec-fit/src/merge/grid.rs:83` | the free-cubic grid's rotations of each end direction | none |
| `ARMS` | 0.15, 0.3, 0.45, 0.6, 0.8 | `inkvec-fit/src/merge/grid.rs:86` | the grid's arm lengths, in chords | none |
| `MARGIN` | 2.0 | `inkvec-fit/src/merge/hopeless.rs:63` | times too large a run's least residual must be to skip its free-cubic search | measured (highest on 9,108 merged runs: 1.29) |
| `ARMS` | 0.35, 0.8 | `inkvec-fit/src/merge/hopeless.rs:68` | arms, in chords, of the descents that start along the contour | measured (without 0.8, a hairpin was wrongly turned down) |
| `MAX_STEPS` / `REL_TOL` / `MAX_DAMPING` | 40 / 1e-3 / 1e8 | `inkvec-fit/src/merge/hopeless.rs:71,74,77` | when such a descent ends | none |
| `LOOK` / `FOOT_STEPS` | 16 / 3 | `inkvec-fit/src/merge/hopeless.rs:80,83` | how a point's nearest place on the curve is found | none |
| `SCREEN_FLOOR` / `SCREEN_CEIL` | 1e-290 / 1e300 | `inkvec-fit/src/merge/residual.rs:204,208` | range where the residual's lower-bound screen is used (0 outside) | derived (normal-number range of the error bound) |
| `SCREEN_SHRINK` | 1 − 1e-12 | `inkvec-fit/src/merge/residual.rs:213` | lower bound's margin below the exact residual term | derived (~4,500 ulp; covers a `hypot` error up to ~2,000 ulp) |
| `REORDER_MARGIN` | 1 + 1e-12 | `inkvec-fit/src/merge/residual.rs:246` | middle-first partial sum against the bound | derived (Higham 1993, eq. 2.6) |
| `SHARPEN_MAX_CHORD` | 2.5 | `inkvec-fit/src/merge.rs:581` | chamfer-cubic chord ceiling | motivated (chamfer ~1px/side) |
| `SHARPEN_MAX_EDGE` | 8.0 | `inkvec-fit/src/merge.rs:586` | short-edge-with-chamfers ceiling | none |
| `SHARPEN_MIN_TURN` | `CORNER_TURN_MIN` | `inkvec-fit/src/merge.rs:592` | corner-vs-smooth threshold | shared with `CORNER_TURN_MIN` by design since 2026-09-08 |
| `FIT.credit` | 1.0 | `inkvec-fit/src/extrema.rs:78` | parameters credited per node whose direction the extremum convention fixes | derived (the one coordinate it does not write, R0.2); measured: 2.0 also passed the 30 % sample, with the written count free |
| `FIT.same_count` | true | `inkvec-fit/src/extrema.rs:79` | a re-segmentation must write as many numbers as the run it replaces | measured (free: ratio_gap +0.11 % at quality-128ss, 4 icons closer and 9 further, where the trace already writes fewer numbers than noto's and twemoji's artists) |
| `RUN_BREAK_DEGREES` | 30.0 | `inkvec-fit/src/extrema.rs:100` | a join turning this much ends a smooth run | motivated (the artists' joins between curves are smooth or turn by more, R3.1); not swept |
| `WIGGLE_PX` | 0.5 px | `inkvec-fit/src/extrema.rs:103` | two extrema of one axis this close in value are a wiggle and get no node | none |
| `END_GAP_PX` | 1.0 px | `inkvec-fit/src/extrema.rs:105` | no node for an extremum this close (arc length) to a run's end | none |
| `DEDUP_PX` | 0.25 px | `inkvec-fit/src/extrema.rs:108` | two extrema of one axis this close (arc length) are one | none |
| `MIN_INTERIOR` | 2 | `inkvec-fit/src/extrema.rs:110` | fewest measured points inside a span | motivated (the arms need points to fit) |
| `MAX_REACH` | 8 | `inkvec-fit/src/extrema.rs:112` | candidates one span may reach in the search | motivated (bounds the search); not swept |
| `FAR_PX` | 3.0 px | `inkvec-fit/src/extrema.rs:115` | a path node with no measured point this close leaves the path alone, and the refinement takes no node further off | none |
| `REFINE_ROUNDS`, `REFINE_STEPS` | 3; 0.5 … 0.03 px | `inkvec-fit/src/extrema.rs:116`, `:118` | the node refinement's compass search | none |
| `PARAMS_AXIS_LINE` (research) | 1.0 | `inkvec-fit/src/merge/snap.rs:17` | axis-snapped line cost | derived |
| `MAX_AXIS_DEV_SIGMA` (research) | 3.0 | `inkvec-fit/src/merge/snap.rs:22` | per-sample axis-snap deviation cap | none |
| `PARAMS_SMOOTH_CUBIC` (research) | 4.0 | `inkvec-fit/src/merge/snap.rs:204` | `S`-shorthand cost | derived |
| G1 pre-filter angle (research) | 20 deg | `inkvec-fit/src/merge/snap.rs:344` | when a smooth-join candidate is worth the refit | none |
| `FLATTEN` | 16 | `inkvec-fit/src/simple.rs:63` | flattening resolution for the self-crossing test | motivated (below render-visibility floor) |
| `EPS` (endpoint coincidence) | 1e-6 px | `inkvec-fit/src/simple.rs:67` | adjacency exemption tolerance | derived |

## 12 — Repair ([12-repair.md](12-repair.md))

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `ROUNDS` | 10 | `inkvec-cli/src/rings.rs:283` | max rounds of the outer repair loop (each refit pinned or halved) | none |
| `MERGE_BUDGET` | 96 segments | `inkvec-cli/src/rings.rs:526` | per-boundary merge affordability (4x this is the global ceiling) | measured (~8ms/segment) |
| `RING_SAMPLES` | 4 | `inkvec-cli/src/rings.rs:995` | interior samples per curved segment for area/containment | none |
| crossing-pair limit | 32 | `inkvec-cli/src/rings.rs:366,664` | max crossing pairs reported per ring per call | none |
| explosion thresholds | `c > 32 && c > 4*f` | `inkvec-cli/src/rings.rs:630` | when a capped refit is discarded for the unconstrained fit | measured (`bulma` case); the pair (32, 4) not separately justified |
| cap initial value | `polys[k].len().max(2)` | `inkvec-cli/src/rings.rs:409` | starting span cap per edge | derived |
| halving rule | `(cap[k]/2).max(1)` | `inkvec-cli/src/rings.rs:479,325` | tightening schedule, keeps repair logarithmic | derived |
| `LOCAL_ROUNDS` | 4 | `inkvec-cli/src/rings.rs:688` | pinned refits per edge before the repair only halves its cap | none (bounds the pins, so the cap still terminates) |
| pin or cap | lower `MultimodelFit::cost`, ties to the pin | `inkvec-cli/src/rings.rs:483` | which refit a crossing edge keeps | the fit's own objective |
| `BLK` | 16 | `inkvec-fit/src/simple.rs:306` | bounding-box block size for the all-pairs prune | motivated (speed only) |

`FLATTEN` and `EPS` are shared with `inkvec-fit/src/simple.rs` — see 11-fitting.md.

## 13 — Emit ([13-emit.md](13-emit.md))

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `EMIT_DECIMALS` | 2 | `inkvec-cli/src/pathdata.rs:44` | coordinate decimal places | derived — see 13-emit.md, "Coordinate precision" |
| `MIN_RING_AREA` | 0.25 px² | `inkvec-cli/src/rings.rs:35` | smallest ring area worth emitting | motivated |
| `S`-shorthand tolerance (`fmt_ring_with`) | 10^-decimals (0.01 px default) | `inkvec-cli/src/pathdata.rs:216` | rounded-space reflection test | derived |
| `S`-shorthand tolerance (`fmt_fitted`) | 5e-4 px, raw-space | `inkvec-cli/src/pathdata.rs:76` | stroke-path reflection test | none |
| ring segment minimum | 2 | `inkvec-cli/src/pathdata.rs:275` | a ring is discarded below this | derived (it encloses nothing) |
| path point minimum | 3 | `inkvec-cli/src/pathdata.rs:137` | `fmt_path` early return | derived (degenerate-polygon guard) |
| arc rotation precision | 3 decimals | `inkvec-cli/src/pathdata.rs:114,258,338` | arc `phi` formatting | none |
| rounded-rect radius floor | 1e-4 | `inkvec-cli/src/primitive.rs:76,281` | below this, written as a plain rect | none |
| ellipse rotation floor | 1e-3 | `inkvec-cli/src/primitive.rs:258` | below this, no `transform` written | none |
| alpha-ramp endpoint precision | 2 decimals | `inkvec-cli/src/emit.rs:812` | independent of `EMIT_DECIMALS` | none |
| `RAMP_MIN_INTERIOR` | 64 px | `inkvec-cli/src/alpha.rs:94` | fewest interior pixels before a plane is fitted to a face's alpha; `face_alpha` skips smaller faces without calling the fit | none (the fit's own first test, now named) |
| `RAMP_MIN_FADE` | 0.15 (opacity) | `inkvec-cli/src/alpha.rs:88` | least opacity change across a face for it to count as a fade | none |
| `RAMP_MAX_RESIDUAL` | 0.06 (opacity) | `inkvec-cli/src/alpha.rs:91` | largest RMS residual of the alpha plane | none |
| opacity precision | 3 decimals | `inkvec-cli/src/emit.rs:812,787,793` | `fill-opacity`/`stop-opacity` | none |
| `INKVEC_EMIT_DECIMALS` (env) | overrides `EMIT_DECIMALS` | `inkvec-cli/src/pathdata.rs:50` | the mechanism used to isolate rounding from segment price in the 7.2% measurement | measured |
| `EVENODD` | ` fill-rule="evenodd"` | `inkvec-cli/src/emit/winding.rs:102` | written only on a path the winding pass cannot read; every other path is wound by nesting depth and carries no `fill-rule` | derived (the old output as a safe fallback) |
| `LEAST_SEEN` | 0.01 (OKLab) | `inkvec-cli/src/pipeline/demote.rs:10` | a gradient whose every pair of stops is closer than this is painted flat | measured (0.02, a just-noticeable difference, took two of the artists' gradients at 512 px and no false one) |
| `CUT_CORNER` | 1.5 px | `inkvec-cli/src/pipeline.rs:550` | a JPEG's rounded rectangle of a smaller radius gets right angles | derived (half a pixel off a corner is a radius of 1.2 px); measured (26 rectangles on 15 icons had 0.9 to 1.5 px, the next larger radius was 3.0) |
| `UNDERLAP` | 4 px | `inkvec-cli/src/seams.rs:60` | the most a face reaches under its neighbour | derived, measured |
| `TAPER` | 12 reaches of at most half a pixel | `inkvec-cli/src/seams.rs:82` | where a straight edge is out at full reach, from the junction | measured (4 reaches: 3.3 % more coordinates, 12: 1.8 %) |
| `FAINT_SEAM` | 0.12 (RGB) | `inkvec-cli/src/seams.rs:87` | a seam over a ground this near its two colours is left alone | derived |
| `LAYER_SIGMA_SRGB` | 3/255 | `inkvec-cli/src/alpha/layers.rs:22` | colour uncertainty a `--layers` hypothesis is judged against | measured (smallest value that finds a known layer) |
| `LAYER_MAX_DE00` | 1.0 dE00 | `inkvec-cli/src/alpha/layers.rs:32` | `--layers` reproduction guard: every covered face within this of its own colour | motivated (about one just-noticeable difference, the tolerance the merge after it already spends) |
| `LOOKS` | 8,000,000 | `inkvec-cli/src/layers/order.rs` | most faces near a passed face that are looked at before the search for a paint order ends | measured (48 of the heaviest icons as JPEGs: at most 400,000; the specks of a noisy logo: 200 million) |
| `CANVAS_TOL` | 0.25 px | `inkvec-cli/src/post.rs:186` | `--no-background` match of a fitted canvas `<rect>` | measured (a fitted canvas rect lands 0.01-0.02 px off; the path match uses `EMIT_DECIMALS`) |
| margin viewBox precision | 2 decimals | `inkvec-cli/src/post.rs:393` | `--margin` growth | none |
| gate margin on coordinates | 3% relative at the one-sided 95% upper bound (dE00 1%, turning 2%; the rest in the table there) | `bench/gate_axes.py` `AXES` | regression gate on parameter count vs. artist | measured (project's compactness regression budget) |

### Editability mode (`--editability`, `cli/editable.rs`, `cli/editable/`)

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `AXIS_SNAP` | 2.5° | `inkvec-cli/src/editable.rs:81` | a handle this close to an axis snaps onto it | motivated (the artists' axis spike: 29 % of 313k handles within 0.05°); the window not swept |
| `DIAG_SNAP` | 1.5° | `inkvec-cli/src/editable.rs:84` | a handle this close to 45° snaps onto it | motivated (a 5× lift at 45° in the artists' handles); the window not swept |
| `G1_SNAP_DEG` | 3° | `inkvec-cli/src/editable.rs:86` | a join within a ring this close to smooth counts as smooth: its handles are snapped together | motivated (the artists' G1 lift); not swept |
| `KINK_DEG` | 30° | `inkvec-cli/src/editable.rs:91` | a join within a ring turning at most this much is made smooth (`pass_g1`), if the ring still guards | motivated (the artists' joins between curves are smooth or turn by more than 30°: 8.6 % of them in 3-30°, against 25.0 % of the trace's; R3.1) |
| `COLLINEAR_DEG` | 0.5° | `inkvec-cli/src/editable.rs:94` | two lines meeting at most this far from straight are written as one (`pass_collinear`) | derived (the battery's `collinear` threshold, `AXIS_DEG` in `bench/inkvec_bench/design.py`) |
| `LEN_MATCH` | 0.10 | `inkvec-cli/src/editable.rs:96` | handle lengths within this ratio are equalised | motivated (the artists' handle-length lift); not swept |
| `NODE_ALIGN` | 0.30 px | `inkvec-cli/src/editable.rs:98` | node coordinates this close share one value | motivated (98 % of the artists' nodes share a coordinate with another); not swept |
| `MIRROR_KEEP` | 0.95 | `inkvec-cli/src/editable.rs:100` | share of points whose reflection must find a partner for a mirror lock | none |
| `EDIT_SLACK` | 0.5 px | `inkvec-cli/src/editable.rs:104` | absolute slack on top of `3σ` in every pass's guard | measured (the deviation the artists' own handles carry from the pixel-optimal fit) |
| `MIRROR_SLACK` | 1.5 px | `inkvec-cli/src/editable.rs:108` | a mirror lock's guard | motivated (traced halves differ by 1-3 px) |
| `EMIT_GRID` | 0.01 px | `inkvec-cli/src/editable.rs:115` | the mirror axis snaps to the emitter's step | derived (`EMIT_DECIMALS`) |
| `AXIS_NODE` | 1.0 px | `inkvec-cli/src/editable.rs:119` | a node this close to the mirror axis is the crossing | none |
| `EDIT_PREFERENCE` | credit 3.0, written count free | `inkvec-cli/src/editable/curves.rs:26` | the extremum re-segmentation's preference in this mode | none (more than the fit's 1.0; held to `EDIT_SLACK`) |
| arc handle length | `4/3·tan(Δ/4)·r` | `inkvec-cli/src/editable/curves.rs` (`arc_as_cubics`) | the cubic standing for a piece of circle of `Δ ≤ 112.5°` | derived (Riškus 2006: 0.5523·r for a quarter, radial error ≤ 2.73e-4·r; 1.04e-3·r at 112.5°, computed) |
| `ARC_CUT_GAP_PX` | 1.0 px (and at most 22.5°) | `inkvec-cli/src/editable/curves.rs:93` | no cut at an extremum this close to an arc's end, along the arc | motivated (a 0.4 px sliver's handles are too short for two decimals to point; the fit's `END_GAP_PX`); not swept |
| `JUNCTION_G1_DEG` | 30° | `inkvec-cli/src/editable/junctions.rs:31` | a join between two edges turning at most this much is made smooth, if both still guard | motivated (the artists' kinked band, 3-30°: 8.6 % of their curve joins, 25.0 % of the trace's) |

## 14 — Fast mode ([14-fast-mode.md](14-fast-mode.md))

Fast mode's own stages, under `inkvec-trace/src/fast/`. Several rows only choose a
schedule (serial or parallel, how the work is cut) or where an exact shortcut applies:
those say so, and none of them can change the output. The fitter round of 2026-09-30 added
`RUN_MAX_STEP`, `RUN_MIN_TOL`, `PARALLEL_MIN` and `PARALLEL_CHUNK` (all in `polygon.rs`).

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `BINS` | 2^16 | `inkvec-trace/src/fast/palette.rs:106` | size of the bin key space: 5+5+5 bits opaque, 4+4+4+4 bits with opacity | derived |
| `MIN_FLAT` | 3 | `inkvec-trace/src/fast/palette.rs:108` | flat pixels a bin needs before it can found an ink | none |
| `SAME_INK` (fast) | 0.012 (OKLab) | `inkvec-trace/src/fast/palette.rs:110` | inks this close are one ink whether or not their bins touch | none (same value as Quality's `JND_FLOOR`) |
| `MAX_THIN_CANDIDATES` | 48 | `inkvec-trace/src/fast/palette.rs:112` | most candidates the thin-ink blend test weighs | motivated (the test is cubic in them) |
| `MIN_PAIRED` | 8 | `inkvec-trace/src/fast/palette.rs:114` | paired pixels a bin needs to be a thin ink: a stroke 8 px long | motivated |
| `THIN_SHARE` | 0.0005 | `inkvec-trace/src/fast/palette.rs:116` | share of the image a thin ink's paired pixels must be (8 px at 128 px, about 2,100 at 2048 px) | motivated |
| `BELOW_HALF` | 0.5 - 2^-25 | `inkvec-trace/src/fast/palette.rs:172` | addend that makes truncation round half away from zero in `level` | derived (proof in the doc comment; identical on every float in [0, 1] for both grids, checked exhaustively) |
| `START_BITS` / `GOLDEN` (`Slots`) | 64 entries / `0x9E37_79B9` | `inkvec-trace/src/fast/palette.rs:342-344` | starting size of the key-to-bin hash table (doubling, at most half full) and its multiplier | derived (`GOLDEN` is floor(2^32 / phi), multiplicative hashing, Knuth TAOCP vol. 3 §6.4); start size motivated (512 bytes per row band) |
| `EXACT_SUM_MAX_PIXELS` | 2^22 (2048 x 2048) | `inkvec-trace/src/fast/palette.rs:445` | most pixels for which the per-bin f64 sums are provably exact, so row bands may be merged in any order | derived (the exact-sum lemma, `palette.rs:447-476`) |
| `LOW` (`in_exact_set`) | 2^-8 | `inkvec-trace/src/fast/palette.rs:480` | smallest non-zero value in the exact set | derived (every 8-bit value is 0 or at least 1/255) |
| `MIN_BAND_ROWS` | 16 | `inkvec-trace/src/fast/palette.rs:637` | fewest rows in a band of the parallel histogram | motivated (each band keys two rows beyond its own); schedule only |
| `TARGET_BANDS` | 64 | `inkvec-trace/src/fast/palette.rs:639` | about how many bands an image is cut into | motivated (rayon balance); schedule only |
| `REACH` (fast) | 4 px | `inkvec-trace/src/fast/palette.rs:1113` | farthest a blend pixel looks for ink-coloured neighbours | none |
| `KEEP_OWN` | 3.0 x `merge_distance` | `inkvec-trace/src/fast/palette.rs:1117` | how near its own nearest ink an unexplained pixel must be to keep it | motivated |
| `PARALLEL_MIN_PIXELS` (palette) | 65,536 px (256 x 256) | `inkvec-trace/src/fast/palette.rs:1135` | below this, and with one rayon worker, every palette pass runs on the calling thread | measured (at 128 px each parallel pass cost more than it saved); schedule only |
| `F32_COUNT_LIMIT` | 2^24 | `inkvec-trace/src/fast/palette.rs:1379` | where the old f32 running count of ones stopped growing, reproduced in `ink_shares` | derived |
| `BLEND_TOL` | 0.04 (sRGB and opacity) | `inkvec-trace/src/fast/faces.rs:164` | largest distance from a pixel to the line between two inks for it to count as their blend | none |
| `SAME_ALPHA` | 0.02 | `inkvec-trace/src/fast/faces.rs:205` | largest opacity difference between two inks that can be one ink | none |
| `HALO_REACH` | 2 px | `inkvec-trace/src/fast/faces/halos.rs` | lossy intake only: a component with no pixel whose 5 x 5 window is all its own label is thin (a codec halo can be one; the thin-variant merge of `merge_same_inks` uses the same radius) | measured (`docs/theory/noise.md`: the codec's luma error 4.5 / 3.1 / 2.3 levels under 1 / 1-2 / 2-3 px from an edge, 0.2 in the interiors) |
| `HALO_OVERSHOOT` | 0.2 | `inkvec-trace/src/fast/faces/halos.rs` | how far beyond either ink, as a share of their difference, a halo's channel may lie | motivated (ringing overshoots its step; the dark halo of `twemoji/1f1fa` sits 5 % beyond the blue in luma) |
| `HALO_SLACK` | 0.02 (YCbCr, about 5 levels) | `inkvec-trace/src/fast/faces/halos.rs` | absolute slack on each channel of the halo hull, for channels in which the two inks barely differ | motivated |
| `STRIP_REACH` | 1 px | `inkvec-trace/src/fast/faces/halos.rs` | a thin component of an ink that has a thick component elsewhere must be a strip at this radius to be a halo | measured (`twemoji/1faa3`: its real 4 px rim taken at radius 2, dE00 0.212 -> 0.344; kept at 1) |
| `HALO_LINE_TOL` | 0.04 (weighted YCbCr) | `inkvec-trace/src/fast/faces/halos.rs` | how far from the segment between its two inks a strip of an ink with an area elsewhere may lie and be their halo | measured (codec halos 0.009-0.035 from theirs on `twemoji/1f1fa` and `openmoji/1F1FF-1F1F2`; `twemoji/1faa3`'s real rim 0.054) |
| `CHROMA_WEIGHT` | 0.25 | `inkvec-trace/src/fast/faces/halos.rs` | weight of each chroma channel against luma's, on squared differences, in a halo pixel's coverage and a halo's distance from its segment | motivated (4:2:0 stores chroma at half resolution, so where luma and chroma disagree on an edge the luma is the better reading of coverage) |
| `SCAN_LANES` | 8 labels | `inkvec-trace/src/fast/faces/runs.rs:126` | labels compared per step while a run is scanned (one 128-bit vector of u16) | motivated; speed only |
| face-id limit (`write_faces`) | 65,534 faces (`u16::MAX - 1`) | `inkvec-trace/src/fast/faces/runs.rs:513`; the same count as `CAPPED` in `inkvec-trace/src/fast/bands.rs:213` | most faces Fast numbers; past it the smallest components are merged into their neighbours (`regions::cap_components`, as Quality's `split_components` does past `MAX_FACES`) until this many remain, and at this count or more the ramp pass's palette precheck steps aside | motivated (face ids are u16 and `u16::MAX` is the outside of the planar map; the source does not say why Fast stops one below Quality's `MAX_FACES` = 65,535) |
| `SPECKLE_PER_512` / `SPECKLE_MAX` | 4.0 px per 512 x 512 / 16.0 px | `inkvec-trace/src/fast/front.rs:32-34` | the speckle floor grows with image area, from `min_region` up to VTracer's 4 x 4 patch | measured (20 brand logos at 2048 px: 14% fewer coordinates, dE00 0.0729 -> 0.0725; masthead 19% at +0.01) |
| `RAMP_STEP` | 0.09 (OKLab) | `inkvec-trace/src/fast/bands.rs:48` | largest ink distance between two adjacent faces for them to be bands of one ramp; also the palette precheck | motivated (one or two merge distances) |
| `EDGE_SHARE` | 0.4 | `inkvec-trace/src/fast/bands.rs:57` | share of the difference between two inks that a pixel pair across their border may step and still be a ramp's: an edge steps by half or more, a ramp of 3 px bands by a third at most | reasoned; 0.3 and 0.5 did no better on the gate's opaque icons, 2026-12-28; exact pictures only |
| `MIN_CONTACT` | 3 px edges | `inkvec-trace/src/fast/bands.rs:50` | shared border that counts as adjacency, not a corner touch | motivated |
| `MIN_PIXELS` (bands) | 64 | `inkvec-trace/src/fast/bands.rs:59` | smallest cluster worth a gradient | none |
| `SAMPLE_PIXELS` / `CHECK_SAMPLES` | 65,536 / 4,096 | `inkvec-trace/src/fast/bands.rs:61-63` | pixels gathered per cluster for its fit / sampled by the acceptance test | motivated / none |
| `RATIO` / `SLACK` | 1.25 / 1/255 | `inkvec-trace/src/fast/bands.rs:67, 74` | a gradient is kept when its RMS residual is at most `RATIO` x the bands' plus `SLACK` | motivated |
| `FLAT_ENOUGH` / `INVISIBLE` | 1.5/255 / 2/255 | `inkvec-trace/src/fast/bands.rs:69, 72` | two bands this well explained stay flat / a gradient this close is kept regardless | motivated |
| `FastFit` defaults | `poly_tol` 0.5, `vertex_box` 0.5, `corner_tol` `CORNER_TOL`, `opt_tol` 0.2, `flat` 0.05 px | `inkvec-trace/src/fast/mod.rs:117-127` | the fitter's tolerances: polygon, vertex box, corner test (Potrace's `alphamax` as a distance), curve merge (Potrace's `opttolerance`), cubic-to-line | none |
| `CORNER_TOL` | 0.1 px (0.25 until 2026-10-04) | `inkvec-trace/src/fast/mod.rs:117` | a vertex is a corner when its smoothing cubic misses the points by more than this and by more than twice what the polyline through it misses them by | measured (r2-fastq sweep, saturates by 0.05; gate 2026-10-04: fast-128ss dE00 −1.5 %, ratio −4.3 %, 512 px ratio −1.6 %) |
| `BALANCED_TOL_SCALE` | 0.75 | `inkvec-trace/src/fast/mod.rs:143` | balanced mode's polygon, vertex-box and merge tolerances, as a fraction of Fast's (`FastFit::balanced`) | measured (r2-fastq Pareto front with the 4-iteration solve) |
| `BALANCED_SOLVE_ITERS` | 8 | `inkvec-cli/src/fast.rs:88` | balanced mode's boundary-solve iteration cap, per independent part (steps accepted by the Moré–Thuente line search) | measured (gate sweep on the rewritten solve, caps 2 / 4 / 8 / 16: 128ss dE00 −29 / −36 / −38 / −40 %, ratio +6.6 / +3.0 / −0.2 / −2.0 %, engine 1.9 / 2.1 / 2.4 / 3.0x Fast; 4 on the solve of v0.2.5) |
| `BALANCED_MAX_SIDE` | 1024 px | `inkvec-cli/src/fast.rs:66` | longest traced side up to which balanced adds its stages; above it, balanced is Fast byte for byte | measured (21 cases, cap 8: 1024 px median dE00 −25 %, 2048 px −14 % with +35 % parameters at 3.3x the engine time) |
| `FAINT` / `GRADIENT_LOOSEN` / `MAX_LOOSEN` | 0.12 / 1.6 / 3.0 | `inkvec-trace/src/fast/mod.rs:262, 263, 265` | tolerances grow as `FAINT / contrast` up to `MAX_LOOSEN` on a faint boundary; a gradient face's boundary is fitted as if its contrast were at most `FAINT / GRADIENT_LOOSEN` | motivated |
| first-point drop (`fit_edge`) | rings of 8 points or more | `inkvec-trace/src/fast/mod.rs:296` | a ring that long drops its first point, the lattice node the refinement left up to 0.6 px off the edge | none |
| image frame (`frame_rectangle`) | the rectangle `[-0.5, w - 0.5] x [-0.5, h - 0.5]` | `inkvec-trace/src/fast/mod.rs:412-413` | a ring every point of which lies exactly on this border, passing each corner once, is written as its four lines instead of fitted | derived (pixel centres at integers; the border nodes are exact and never refined) |
| `MAX_SPAN` (polygon) | 160 points | `inkvec-trace/src/fast/polygon.rs:204` | most points one polygon side may span | motivated (without it the scan is quadratic on long straight boundaries) |
| `RUN_MAX_STEP` | 4.0 px | `inkvec-trace/src/fast/polygon.rs:209` | longest lattice step the polygon scan takes in closed form | derived (bounds the step in the closed form's exactness proof; points are about 1 px apart, so it never binds); speed only |
| `RUN_MIN_TOL` | 1/16 px | `inkvec-trace/src/fast/polygon.rs:213` | smallest tolerance at which lattice runs are scanned in closed form (the fitter's own is at least 0.5 px) | derived (bounds the proof's margins); speed only |
| admission slack (`Cone::admits`) | 1e-9 | `inkvec-trace/src/fast/polygon.rs:156` | how far outside the cone a side's direction may fall (cross products) and still be admitted | none (the closed-form proof shows its margins are far beyond it) |
| `PARALLEL_MIN` (polygon) | 2048 points | `inkvec-trace/src/fast/polygon.rs:502` | boundaries this long scan their anchors in parallel before the sequential relaxation | measured (phase-1 replay: none of 6,645 screen edges, 16 of 564 at 2048 px, which include the image frame and set the fit's wall time); schedule only |
| `PARALLEL_CHUNK` | 128 anchors | `inkvec-trace/src/fast/polygon.rs:505` | anchors per parallel task (rayon `with_min_len`) | motivated (enough that a task outweighs its scheduling); schedule only |
| `CORNER_COS` (`denoise`) | 0.64 (50 deg) | `inkvec-trace/src/fast/smooth.rs:277` | two-step turn above which the smoothing filter keeps a point as a corner | none |
| `JOIN_MAX` | 0.5 px | `inkvec-trace/src/fast/smooth.rs:281` | largest distance a join is moved off its side's line towards the data | none |
| `RIDGE` | 1e-3 | `inkvec-trace/src/fast/smooth.rs:170` | pull towards the polygon's own vertex in the constrained vertex placement | motivated (keeps parallel sides well posed) |
| `MAX_TURN` / `MAX_RUN` | 3.10 rad / 24 pieces | `inkvec-trace/src/fast/curve.rs:21, 24` | most a merge of two or more pieces may turn in total / longest run one merge may cover; a single piece is always its own cubic whatever it turns (since `3513beb`) | motivated |
| turn-sign threshold (`optimise_run`) | 1e-6 rad | `inkvec-trace/src/fast/curve.rs:299` | a piece turning less than this counts as turning either way in the one-way test of a merge | none |
| `TOL` (prims) | 0.3 px | `inkvec-trace/src/fast/prims.rs:20` | largest distance from any point to an accepted circle or ellipse; `2 * TOL` is the screen for the Kasa circle and Taubin's conic | none |
| `ROUGHLY_ROUND` / `MIN_POINTS` / `MIN_RADIUS` / `MIN_AREA_SHARE` | 0.6 / 12 / 1.5 px / 0.8 | `inkvec-trace/src/fast/prims.rs:23, 25, 27, 30` | gates of the primitive cascade | motivated (`MIN_AREA_SHARE` rejects a sliver along an arc) / none |
| point weight (prims) | sigma 0.5 px | `inkvec-trace/src/fast/prims.rs:164` | the per-point sigma every circle and ellipse fit in the primitive test uses | none |

## 16 — Refit ([16-refit.md](16-refit.md))

All in `inkvec-trace/src/boundary_opt/refit/`, but `LEAST` in `refit.rs`.

| name | value | file | controls | basis |
|---|---|---|---|---|
| `MAX_STEPS` | 12 | `solve.rs` | most Levenberg–Marquardt steps per part | motivated (most parts settle in 2 to 8) |
| `MAX_WORK` | 200,000,000 | `solve.rs` | most multiplications a step's equations may take before a part is left as it is | measured (246 icons at 128 and 512 px and as JPEGs: at most 19 million; the specks of a noisy logo: 700 million) |
| `TOL` (solve) | 2e-3 | `solve.rs` | relative decrease below which a part is done | motivated |
| `SETTLED` | 0.75/255 | `solve.rs` | residual below which a part is left alone | derived (rounding to 0.01 px moves a black and white edge's pixels by 0.74 levels) |
| `PRICE` | 8.5 nats | `solve.rs` | what a full corner, and a change of a leg by its own length, costs | derived (the fit's `λ` at the default precision); the leg's unit length measured (123 icons at 128 px: 0.5, 1 and 2 give 0.764, 0.759 and 0.768 of the error) |
| anchor | 1 nat per px | `solve.rs` | decides what the pixels leave open | motivated |
| `LEAST` | 1/8 | `refit.rs` | smallest share of a boundary's move tried before it is given up | motivated |
| `TOL` (sample) | 0.02 px | `sample.rs` | chord to curve, before the offset | motivated (the offset takes 15 to 22 times off the squared pixel error) |
| `MAX_CHORD` | 5 px | `sample.rs` | longest chord | derived (the fold guard skips segments over 64 cells) |
| `SMOOTH` / `STUCK` / `AXIS` / `LEVEL` | 1e-4 rad / 1e-6 px / 1e-6 px / 0.005 px | `params.rs` | when a join, a handle, a direction or a line counts as exactly smooth, zero, axial or level | derived (`LEVEL` is half a written digit) |
| `THINNEST` | 0.05 px | `params.rs` | the smallest half width a circle, an ellipse or a rectangle may be moved to, so that no side passes the one opposite | motivated (the smallest width that still writes as a shape at two decimals) |
| `EQUAL` | 5e-4 px | `params.rs` | two handle lengths that are one number | derived (`fmt_fitted`'s `S` test) |
| `ROUNDS` | 1–3 pieces at 0.4, 0.12 and 4 times the price | `pieces.rs` | which windows are fitted again, and how much finer or coarser | measured (24 icons at 512 px and 83 at 128 px, none the gate's; also the next four) |
| `NOISE` | 4.5 grey levels | `pieces.rs` | the residual a pixel is expected to keep: what a number is worth in squared error | measured (the drawings stay about as long as before: +0.1 % and +0.7 %) |
| `BEND` | 5 numbers per degree | `pieces.rs` | the price of more turning | measured (free: 5 % further from the artist's turning at 128 px; here 6 % and 2 % closer) |
| `CORNER` | 30 deg | `pieces.rs` | a join that no merge crosses | motivated (saves time; no effect on the error) |
| `SHARPER` | 20 deg | `pieces.rs` | how much sharper corners may get before the numbers saved stop counting | derived (a right angle cut off makes 30; 5 to 25 catch it alike) |
| `POINTS` / `REFITS` | 48 / 3 | `pieces.rs` | most points a window is fitted on / most refits at the end | measured (200 points: up to 1 % less error; one refit: 3 to 4 % more) |
| `REACH` / `STEPS` / `SAME` | 2 px / 4 / 1.5 px | `pieces/round.rs` | the pixels a stretch is solved on / its solver steps / two crossings that are one | motivated |

### Small ends and corners (`pieces/small.rs`)

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `SETBACK` | `[0.7, 0.7, 1.8, 1.8]` | `inkvec-trace/src/boundary_opt/refit/pieces/small.rs:21` | how much is taken off either side of a corner first, px, by round. Twice each, as two corners that share a side take turns | motivated |
| `END` | `6.0` | `inkvec-trace/src/boundary_opt/refit/pieces/small.rs:23` | a piece no longer than this between two corners is an end, px | motivated |
| `FULL` | `std::f64::consts::PI / 8.0` | `inkvec-trace/src/boundary_opt/refit/pieces/small.rs:25` | what a round end of width one takes off its sides for the area to stay: `π/8` | derived |
| `SHARE` | `0.45` | `inkvec-trace/src/boundary_opt/refit/pieces/small.rs:27` | the most of a side that is taken | motivated |
| `NEAR` | `1.5` | `inkvec-trace/src/boundary_opt/refit/pieces/small.rs:29` | how far around a corner its pixels are looked at, px | motivated |

### Corners and what an outline can do without (`refit/weld.rs`, `pieces/tidy.rs`)

| name | value | file | controls | basis |
|---|---|---|---|---|
| `SHORT` | 1.5 px | `refit/weld.rs` | a boundary shorter than this may be two junctions that are one | none |
| `BESIDE`, `AHEAD` | 0.85, 6 points | `refit/weld.rs` | cosine from which two boundaries leave side by side, as a thin line's do, and how far along they are read | motivated |
| `AROUND` | 3 px | `refit/weld.rs` | how far around the corner both drawings are compared | motivated |
| `STUB` | 2.5 px | `pieces/tidy.rs` | a piece shorter than this is offered for removal | none |
| `STRAIGHT` | 0.3 px | `pieces/tidy.rs` | a curve this close to its chord is offered as the chord | none |
| `TIDY` | 3 | `pieces.rs` | rounds of it | motivated (one removal can make the next possible) |

## 17 — From areas to curves ([17-areas-to-curves.md](17-areas-to-curves.md))

The prices of pieces, corners and directions are not constants but tables counted over artists' files
(`inkvec-invert/src/price.rs`). The rows below say what the comment beside each constant says.

| name | value | file:line | controls | basis |
|---|---|---|---|---|
| `GENTLE` | `40.0` | `inkvec-invert/src/price.rs:93` | what a corner costs more that turns by next to nothing, where gentle ones were asked to be round, nats: three times what it takes to put a small arc in its place | measured |
| `QUARTERS` | `0.72` | `inkvec-invert/src/price.rs:171` | which share of the arcs whose ends are at least `FULL` units apart are exact quarters | measured |
| `FULL` | `4.0` | `inkvec-invert/src/price.rs:175` | from what distance between its ends on an arc is a quarter that often, units. Below that it is rarer, to the power of 0.8 of the distance | measured |
| `TURNS` | table | `inkvec-invert/src/price.rs:179` | how rare a turn is among the arcs that are not quarters: minus the logarithm of the share of them within a degree of it | measured |
| `EXACT` | `2e-3` | `inkvec-invert/src/price.rs:201` | the least doubt of a turn, radians: what is closer to a right angle than that is one | motivated |
| `BOTH_WAYS` | table | `inkvec-invert/src/price.rs:205` | how much rarer an S is than a curve that bends one way, by the smaller of the angles it makes with its chord at the ends, degrees | measured |
| `FAR_ROUND` | table | `inkvec-invert/src/price.rs:215` | how much rarer other curves are than a plain one by how much they turn, degrees | measured |
| `TIGHT` | `(10.0, 0.047)` | `inkvec-invert/src/price.rs:227` | the same by how much it turns within one unit, degrees: nothing below the first, then this much for every degree | measured |
| `OUTSIDE` | `0.1` | `inkvec-invert/src/cells.rs:168` | how far outside its cell a corner may seem to lie however well the areas are known, px | motivated |
| `LOOK` | `1.0` | `inkvec-invert/src/cells.rs:171` | how far to either side the direction of the outline is read, px | motivated |
| `STEEP` | `0.42` | `inkvec-invert/src/cells.rs:175` | the least sine of the angle at which the outline may cross a border for the border to serve as a cut: 25 degrees. One that is grazed is crossed nowhere in particular | derived |
| `TIP` | `6` | `inkvec-invert/src/cells.rs:179` | how many passages apart, at most, two passages through one pixel are taken for the two sides of a tip | motivated |
| `NARROW` | `(1.2, 4.0)` | `inkvec-invert/src/cells.rs:183` | how far apart the two sides of a tip are at most where they lie in neighbouring pixels, px, and how far round the tip it is from the one to the other | motivated |
| `SHARED` | `0.1` | `inkvec-invert/src/cells.rs:186` | the doubt of a passage whose pixel holds another one too, where that was not read, px² | motivated |
| `CALM` | `(3.0, 0.003)` | `inkvec-invert/src/cells.rs:190` | how far a cut may lie from the smooth curve through its neighbours and still be given up: in doubts of the cells beside it, and at least this many px | motivated |
| `EVEN` | `(0.35, 2.0)` | `inkvec-invert/src/cells.rs:195` | how much the outline may turn over the cells around a cut that is given up: so many radians, or so many times what the doubts of those cells turn it by, if that is more. Without the second a very noisy outline stays in cells of a pixel, and the search takes fifty times as long | measured |
| `LEVELS` | `8` | `inkvec-invert/src/cells.rs:198` | how many times over cells are joined two by two | motivated |
| `SLIVER` | `0.3` | `inkvec-invert/src/cells.rs:204` | the shortest passage that is a cell of its own, px | motivated |
| `TURNS` | `0.16` | `inkvec-invert/src/cells.rs:208` | how far a passage may bulge from its chord, as a share of the chord squared, before it is taken to hold a corner. A quarter circle bulges by 0.14 | derived |
| `ANY_ANGLE` | `1.5` | `inkvec-invert/src/piece.rs:46` | the doubt of a direction nothing has been measured of, radians | motivated |
| `ANY_PLACE` | `0.15` | `inkvec-invert/src/piece.rs:49` | the doubt of where the outline crosses a border when no cell says, px | motivated |
| `ASTRAY` | `0.75` | `inkvec-invert/src/piece.rs:52` | how far from the measured crossing of a border a piece may cross it, px | motivated |
| `HANDLE` | `0.3` | `inkvec-invert/src/piece.rs:56` | how far a handle strays from the length a round arc would give it, as a share of it, where the cells do not say | motivated |
| `TRUST` | `0.03` | `inkvec-invert/src/piece.rs:206` | how far a control point may move at one step for the linear reckoning to be taken at its word, px | motivated |
| `SETTLED` | `0.3` | `inkvec-invert/src/piece.rs:209` | how much a step may still gain for it to be the last, nats: next to a price that is nothing | motivated |
| `KEEP` | `4` | `inkvec-invert/src/search.rs:104` | how many ways of getting to one cut are kept | motivated |
| `HOPE` | `8.0` | `inkvec-invert/src/search.rs:108` | how much dearer than the cheapest a way may be and still be kept, nats: more than joints make up for | motivated |
| `WAIT` | `3.0` | `inkvec-invert/src/search.rs:112` | what an arc has to pay before a cubic from the same cut is looked for, nats: a cubic pays less, but costs that much more at least | motivated |
| `SLIP` | `0.3` | `inkvec-invert/src/search.rs:360` | how far from where it seems to be two pieces may meet, px | motivated |
| `HANDLE` | `0.3` | `inkvec-invert/src/solve.rs:22` | how far a handle strays from the length a round arc would give it, as a share of it | motivated |
| `ANY_ANGLE` | `1.0` | `inkvec-invert/src/solve.rs:25` | the doubt of a direction nothing has been measured of, radians | motivated |
| `REACH` | `(0.8, 0.25)` | `inkvec-invert/src/solve.rs:31` | the longest handle that is nothing special, by the distance between the ends of its cubic, and how much longer is rare: of the artists' handles one in fifty is longer, one in two hundred longer by that much. Without a limit a cubic could run out and back on itself any distance, for it sweeps no area by that | measured |
| `HALF` | `(0.5 * MOST, 0.1)` | `inkvec-invert/src/solve.rs:35` | the largest half of a turn that an arc has where nothing asks for more, and the doubt of that, radians | derived |
| `TANGENT` | `1e-3` | `inkvec-invert/src/solve.rs:39` | by how much an arc's direction may differ from its neighbour's at a smooth joint, radians: a twentieth of a degree. What little pulls at it leaves far less than that | motivated |
| `GRIPS` | table | `inkvec-invert/src/solve.rs:51` | from a rough start a drawing is first held loosely, so that all of it can move at once | motivated |
| `GONE` | `0.1` | `inkvec-invert/src/solve.rs:67` | the length below which an arc or a cubic has shrunk to nothing, px | motivated |
| `BENT` | `0.05` | `inkvec-invert/src/solve.rs:71` | the turn between two pieces that shows their joint cannot be kept smooth, radians: five times what it is doubted by when that is asked | motivated |
| `HELD` | `1e-4` | `inkvec-invert/src/solve.rs:104` | how exactly an end keeps to the direction it is held to, radians | motivated |
| `STEPS` | `25` | `inkvec-invert/src/solve.rs:157` | the most steps of one descent | motivated |
| `ENOUGH` | `0.005` | `inkvec-invert/src/solve.rs:160` | the gain below which a step is the last, nats | motivated |
| `NEAR` | `0.3` | `inkvec-invert/src/solve.rs:511` | how near to a cut a crossing has to be for no other to be looked for, px | motivated |
| `ASTRAY` | `6.0` | `inkvec-invert/src/solve.rs:514` | how far from the outline a drawing may be for the two still to be held against each other, px | motivated |
| `MOST` | `3.4` | `inkvec-invert/src/arc.rs:246` | the most an arc turns, radians: half a circle, and what the picture leaves in doubt of that | derived |
| `BULGE` | `2e-5` | `inkvec-invert/src/arc.rs:251` | how far from a circle the arcs in a picture may lie, by their length and how much they turn (up to a quarter): renderers and artists alike draw quarters of circles as cubics, which bulge by up to 3/10,000 of the radius. That is no noise but all to one side, so twice as much is allowed | measured |
| `ANY_TURN` | `1.0` | `inkvec-invert/src/arc.rs:260` | the doubt of how much an arc turns where no cell says, radians, about what the outline itself seems to turn there | motivated |
| `STILL` | `0.02` | `inkvec-invert/src/arc.rs:263` | how far the points of an arc may still move for it to be taken as found, px | motivated |
| `SLIDE` | `2.0` | `inkvec-invert/src/whole.rs:69` | how far a joint may slide where nothing holds it, px | motivated |
| `ASIDE` | `0.2` | `inkvec-invert/src/whole.rs:73` | the most a piece that has shrunk to nothing may turn for its neighbours to run on into each other without it, radians | motivated |
| `ASLANT` | `0.5` | `inkvec-invert/src/meet.rs:336` | how far from an axis a joint is still tried along it, radians | motivated |
| `WINDOW` | `8` | `inkvec-invert/src/noise.rs:17` | how many cells in a row are looked at | motivated |
| `FREE` | `4` | `inkvec-invert/src/noise.rs:20` | the numbers that a smooth piece through them has of its own | derived |
| `QUIET` | `0.35` | `inkvec-invert/src/noise.rs:23` | the share of the places that are quieter than what is taken for the noise | motivated |
| `TYPICAL` | `0.6175` | `inkvec-invert/src/noise.rs:27` | and what these leave, as a share of what they do on average: the quantile of chi squared at `QUIET` with four degrees of freedom, over four | derived |
| `REACH` | `16` | `inkvec-invert/src/noise.rs:30` | how many cells to either side the noise of a place is taken from | motivated |
| `MOST` | `3.0` | `inkvec-invert/src/noise.rs:33` | how many times the picture's noise a place may have. What leaves more has a shape | motivated |
| `FEWEST` | `6` | `inkvec-invert/src/lib.rs:66` | the fewest cells an outline must have to be drawn from its areas | motivated |
| `STILL` | `0.03` | `inkvec-invert/src/lib.rs:184` | the doubt of an end that stays where it is, px: the pieces are fitted without knowing of it | motivated |
| `NATURAL` | `1.0` | `inkvec-invert/src/lib.rs:237` | how far the ends may be from meeting at the first opening for that to be taken for a joint, nats | motivated |
| `CLEAR` | `0.7` | `inkvec-invert/src/lib.rs:287` | the least turn, over what the outline turns on either side of it, of a corner clear enough to open a closed outline at, radians | motivated |
