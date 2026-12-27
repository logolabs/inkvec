//! Stages 2 and 3 of the colour pipeline: a curve for every boundary, and the crossings mended.

use super::*;
use rayon::prelude::*;

/// Stages 2 and 3 with their progress and timing marks: fit every boundary, then repair
/// crossing rings. Returns the rings of each face, the fits, and how many boundaries the
/// repair refitted.
pub(super) fn fit_and_repair(
    (img, args, cfg): (&inkvec_trace::Rgba, &Args, &FitConfig),
    traced: &inkvec_trace::ColorTrace,
    sw: &mut inkvec_trace::Stopwatch,
) -> (Vec<FaceRings>, Fits, usize) {
    let fast = fast::on(args);
    let mut fits = fit_boundaries((img, args, cfg), traced, fast);
    sw.mark("fit_dp");
    inkvec_core::progress::begin("repair");
    report_ring_times(fits.ring_times.as_deref());

    // The rings depend only on the map, so they are walked once, before the repair that
    // needs them to find crossings. (They used to be taken before the since-removed polish
    // stage too, so that a boundary the repair refitted was polished afterwards.)
    let order = planar::face_edge_order(&traced.map);
    let repaired = repair_fits(&order, &mut fits, args, cfg, fast);
    if args.lossy == inkvec_sr::Mode::On && !args.restored && !args.undone {
        square_corners(&mut fits);
    }
    sw.mark("repair");
    (order, fits, repaired)
}

/// The deepest corner radius, px, that a right angle comes back with where the boundary solve
/// has not run: an outline read off the pixels cuts half a pixel from every corner, as a radius
/// of `0.5 / (√2 − 1)` = 1.2 px does. On the gate's 246 icons as JPEGs, 26 rectangles of 15
/// icons had one of 0.9 to 1.5 px, their artists' none, and the next larger radius was 3.0 px.
const CUT_CORNER: f64 = 1.5;

/// Give rectangles whose corners are only cut by the pixels ([`CUT_CORNER`]) right angles.
pub(super) fn square_corners(fits: &mut Fits) {
    for (path, prim) in fits.fitted.iter_mut().zip(&mut fits.prims) {
        let Some(PrimitiveKind::RoundRect { rx, .. }) = prim.as_mut().map(|p| &mut p.kind) else {
            continue;
        };
        if *rx > 0.0 && *rx <= CUT_CORNER {
            *rx = 0.0;
            let outline: Vec<Point> = std::iter::once(path.start)
                .chain(path.segments.iter().map(|s| s.end()))
                .collect();
            let forward = crate::seams::signed_area(&outline) > 0.0;
            if let Some(p) = prim {
                p.params = PARAMS_RECT;
                *path = primitive_outline(&p.kind, path.start, forward);
            }
        }
    }
}

/// Every boundary of the planar map fitted: what [`fit_boundaries`] produces and
/// [`repair_fits`] refines. All vectors are indexed by edge.
pub(super) struct Fits {
    /// Each edge's measured points, sigmas in content units: the fit's input. Empty in fast
    /// mode unless `--editability` or the research structural baseline reads it (see
    /// [`fit_boundaries`]).
    pub(super) polys: Vec<inkvec_core::Polyline>,
    /// Each edge's lambda multiplier: its own scale times `--lambda-scale`. Empty whenever
    /// `polys` is.
    pub(super) lambda_scales: Vec<f64>,
    /// Each edge's fitted curve.
    pub(super) fitted: Vec<FittedPath>,
    /// Each edge's whole-boundary primitive, where one won.
    pub(super) prims: Vec<Option<PrimitiveFit>>,
    /// Research builds under `INKVEC_STRUCTURAL` only: the same fit without the structural
    /// simplifier, for the transactional comparison in [`repair_fits`].
    pub(super) structural_baseline: Option<(Vec<FittedPath>, Vec<Option<PrimitiveFit>>)>,
    /// Under `INKVEC_TIMING`, (milliseconds, points) of each boundary's dynamic program.
    pub(super) ring_times: Option<Vec<(f64, usize)>>,
}

/// `cfg` with its lambda multiplied by `scale`: one boundary's own exchange rate.
pub(super) fn scaled(cfg: &FitConfig, scale: f64) -> FitConfig {
    FitConfig {
        lambda: cfg.lambda * scale,
        ..*cfg
    }
}

/// The path of `edge`, measured as `poly`, when it is an open stretch of the image frame: known
/// exactly ([`choice::frame_lines`]). Such an edge has the outside of the image on one side.
fn along_frame(
    map: &planar::PlanarMap,
    edge: &planar::Edge,
    poly: &inkvec_core::Polyline,
) -> Option<FittedPath> {
    let outside = edge.left == u16::MAX || edge.right == u16::MAX;
    choice::frame_lines(poly, map.width, map.height).filter(|_| outside)
}

/// Stage 2: fit every boundary once, on every core.
///
/// Each boundary is fitted exactly once, with a mixed line/cubic alphabet chosen by
/// MDL. Both faces that touch it then reference the same fitted curve — that is what
/// makes seams unrepresentable rather than merely rare. One global dynamic program per
/// boundary, with lines and cubics in the same alphabet, replaced an earlier two-pass
/// fitter (line DP for corners, then a swept kurbo fit per run), which was both slower — a
/// 96-point smoothing/tolerance sweep per run, enough to time out on complex inputs — and,
/// on smooth lobed shapes, catastrophically wrong: it reached 20px of deviation on a star
/// where this reaches 0.09px. Each fit then competes with a whole-boundary primitive
/// ([`prefer_primitive`]).
///
/// A boundary that is its own mirror image (`symmetry.self_mirrors`) is fitted by
/// [`mirror_fit::choose`]: its ordinary fit when that is already symmetric, else the fit of
/// one side of the axis and its reflection, when that is no dearer. Mirror-paired
/// boundaries are made to agree afterwards, by [`apply_mirrors`].
///
/// Fast mode fits nothing here: `fast::fit` turns the map's edges into paths directly.
/// It reads neither the content-unit polylines nor the per-edge λ multipliers, so it does
/// not build them unless `--editability` (which reads the polylines) or the research
/// structural baseline asks for them; `Fits::polys` and `Fits::lambda_scales` are then
/// empty. Building them was 0.47 ms of the fit stage at 2048 px, plus the content scale's
/// two raster passes under `--content-units`, which Fast ignores. The fitted paths do not
/// depend on either, so the output is unchanged. Not from the literature: this only skips
/// work nothing in Fast reads.
fn fit_boundaries(
    (img, args, cfg): (&inkvec_trace::Rgba, &Args, &FitConfig),
    traced: &inkvec_trace::ColorTrace,
    fast: bool,
) -> Fits {
    let (map, symmetry, solved) = (&traced.map, &traced.symmetry, &traced.solved);
    let structural = cfg!(feature = "research") && inkvec_core::env::flag("INKVEC_STRUCTURAL");
    let need_polys = !fast || args.editability || structural;
    let s_content = if need_polys {
        content_scale(img, args)
    } else {
        1.0
    };
    let mut polys: Vec<inkvec_core::Polyline> = if need_polys {
        map.edges
            .iter()
            .map(|e| in_content_units(&e.as_polyline(), s_content))
            .collect()
    } else {
        Vec::new()
    };
    // What a parameter costs on *this* boundary. `lambda` is one exchange rate for the
    // whole drawing, which prices a boundary the artist lavished detail on exactly like a
    // plain straight run; the per-edge scale is where a predictor of local parameter
    // density is allowed to disagree with that average, and the global one is the leeway
    // over the drawing as a whole. Both are 1.0 unless something set them, and at 1.0
    // `cfg_k` is `cfg`, so the fit is unchanged.
    let lambda_scales: Vec<f64> = if need_polys {
        map.edges
            .iter()
            .map(|e| e.lambda_scale * args.lambda_scale)
            .collect()
    } else {
        Vec::new()
    };
    let ring_timing = inkvec_core::env::flag("INKVEC_TIMING");
    inkvec_core::progress::step("boundaries fitted", 0, map.edges.len() as u64);
    // Drawn from the areas the polygons enclose, when that core is chosen; boundaries that are
    // their own mirror image are drawn below, one side at a time.
    let areas = (areas::wanted() && !fast && !solved.is_empty()).then(|| {
        let known = |k: usize| along_frame(map, &map.edges[k], &polys[k]).is_some();
        let asked = areas::Asked::new(args, s_content);
        areas::Areas::new(map, solved, symmetry, &asked, known)
    });
    if let Some(a) = &areas {
        a.move_ends(&mut polys);
        diag::stage(args.quiet, || a.report());
    }
    let one = Fitter {
        map,
        cfg,
        symmetry,
        areas: areas.as_ref(),
        live: inkvec_core::progress::handle(),
        ring_times: ring_timing.then(Default::default),
    };
    let results: Vec<(FittedPath, Option<PrimitiveFit>)> = if fast {
        fast::fit(args, map, &traced.face_fill)
    } else {
        // Every boundary is fitted independently, so fit them on every core. The work per
        // edge varies by orders of magnitude (a two-point sliver against a thousand-point
        // outline), which is exactly the shape of problem rayon's work stealing handles.
        polys
            .par_iter()
            .zip(lambda_scales.par_iter())
            .enumerate()
            .map(|(k, (poly, &scale))| one.fit(k, poly, scale))
            .collect()
    };
    let mut prims: Vec<Option<PrimitiveFit>> = Vec::with_capacity(results.len());
    let mut fitted: Vec<FittedPath> = Vec::with_capacity(results.len());
    for (f, pr) in results {
        fitted.push(f);
        prims.push(pr);
    }
    // A local merge can trigger a more expensive global crossing repair. Keep
    // an independent baseline through primitive selection and repair so the
    // trial is judged on the geometry that those stages actually return.
    // The structural simplifier's transactional baseline: research builds only.
    let structural_baseline = if structural {
        let results: Vec<_> = polys
            .par_iter()
            .zip(lambda_scales.par_iter())
            .map(|(poly, &scale)| {
                let cfg_k = scaled(cfg, scale);
                let curve = multimodel::optimal_multimodel_without_structural(poly, &cfg_k);
                prefer_primitive(poly, curve, &cfg_k)
            })
            .collect();
        let (paths, primitives): (Vec<_>, Vec<_>) = results.into_iter().unzip();
        Some((paths, primitives))
    } else {
        None
    };
    Fits {
        polys,
        lambda_scales,
        fitted,
        prims,
        structural_baseline,
        ring_times: one.ring_times.map(|t| {
            t.into_inner()
                .expect("nothing panics while holding the ring timer")
        }),
    }
}

/// What fits one boundary: [`Fitter::fit`].
struct Fitter<'a> {
    map: &'a planar::PlanarMap,
    cfg: &'a FitConfig,
    symmetry: &'a inkvec_trace::symmetry::Symmetry,
    /// The boundaries drawn from their areas, when that core is chosen.
    areas: Option<&'a areas::Areas<'a>>,
    live: inkvec_core::progress::Handle,
    /// Under `INKVEC_TIMING`, (milliseconds, points) of each boundary's dynamic program.
    ring_times: Option<std::sync::Mutex<Vec<(f64, usize)>>>,
}

impl Fitter<'_> {
    /// Boundary `k`, measured as `poly`, whose parameters cost `scale` times the drawing's: its
    /// path, and the primitive it is when it is one.
    fn fit(
        &self,
        k: usize,
        poly: &inkvec_core::Polyline,
        scale: f64,
    ) -> (FittedPath, Option<PrimitiveFit>) {
        // A cancelled trace stops at the next boundary; the count moves as each one is
        // finished.
        self.live.check();
        let map = self.map;
        let fitted = if let Some(path) = along_frame(map, &map.edges[k], poly) {
            let path = match self.areas {
                Some(a) => a.attach(k, path),
                None => path,
            };
            (path, None)
        } else {
            // This boundary's own exchange rate. It is `cfg` when the scale is 1.0, which is
            // every path but the guided one.
            let cfg = scaled(self.cfg, scale);
            // The image frame's rectangle can be proved cheapest without its curve, which is
            // then not fitted (`inkvec_fit::choice`).
            let frame = poly.closed && choice::lies_on_frame(&poly.points, map.width, map.height);
            choice::describe(poly, &cfg, frame, || self.curve(k, poly, &cfg))
        };
        self.live.tick();
        fitted
    }

    /// Boundary `k` as a chain of lines and curves.
    ///
    /// One that is its own mirror image keeps its ordinary fit when that is symmetric, else is
    /// fitted on one side of the axis and reflected when that is no dearer
    /// ([`mirror_fit::choose`]).
    fn curve(&self, k: usize, poly: &inkvec_core::Polyline, cfg: &FitConfig) -> FittedPath {
        let mirrors = self.symmetry.self_mirrors(k);
        // By the dynamic program over the measured points. Scoped, so that it can stop a trace
        // nobody wants in the middle of a boundary of thousands of points.
        let by_points = |p: &inkvec_core::Polyline| {
            let start = inkvec_core::clock::Instant::now();
            let path = self.live.scoped(|| multimodel::optimal_multimodel(p, cfg));
            if let Some(times) = &self.ring_times {
                times
                    .lock()
                    .expect("nothing panics while holding the ring timer")
                    .push((start.elapsed().as_secs_f64() * 1e3, p.points.len()));
            }
            path
        };
        let Some(a) = self.areas else {
            return if mirrors.is_empty() {
                by_points(poly)
            } else {
                mirror_fit::choose(poly, &mirrors, cfg, &by_points)
            };
        };
        let path = if mirrors.is_empty() {
            a.take(k).unwrap_or_else(|| by_points(poly))
        } else {
            let part =
                |p: &inkvec_core::Polyline| a.part(k, p, &mirrors).unwrap_or_else(|| by_points(p));
            mirror_fit::choose(&a.polyline(k), &mirrors, cfg, &part)
        };
        a.attach(k, path)
    }
}

/// A boundary's fitted `curve`, or the whole-boundary primitive (circle, ellipse, rounded
/// rectangle, or a run of arcs) when that describes `poly` more cheaply.
///
/// A boundary that *is* a circle should be described as one. Both candidates are scored by
/// the same MDL cost ([`path_cost`]), so the three numbers of a circle beat the
/// twenty-four of four cubics whenever the evidence actually supports a circle, and lose
/// when it does not. It is worth a great deal: measured by taking this whole-boundary
/// primitive path out (the `INKVEC_NO_PRIMITIVE` ablation, since removed) over the 246-icon
/// gate set, removing it costs 30.52% of the parameter ratio (1.4818 -> 1.9341) and 9.01%
/// of dE00, far more than any other lever measured on this tree.
///
/// [`fit_boundaries`] reaches the same choice through `inkvec_fit::choice::describe`,
/// which also avoids work the choice discards; this plain form serves the research
/// structural baseline.
pub(super) fn prefer_primitive(
    poly: &inkvec_core::Polyline,
    curve: FittedPath,
    cfg: &FitConfig,
) -> (FittedPath, Option<PrimitiveFit>) {
    choice::choose(poly, curve, choice::primitive_offer(poly, cfg), cfg)
}

/// `INKVEC_TIMING`: the total time of the boundary fits and the five slowest boundaries.
pub(super) fn report_ring_times(ring_times: Option<&[(f64, usize)]>) {
    let Some(rt) = ring_times else {
        return;
    };
    let mut rt = rt.to_vec();
    rt.sort_by(|a, b| b.0.total_cmp(&a.0));
    let total: f64 = rt.iter().map(|r| r.0).sum();
    let top: Vec<String> = rt
        .iter()
        .take(5)
        .map(|(ms, n)| format!("{ms:.0} ms/{n} pts"))
        .collect();
    diag::debug(true, || {
        format!(
            "  [t] fit_dp rings: {} rings, {:.0} ms of ring work, top {}",
            rt.len(),
            total,
            top.join(", ")
        )
    });
}

/// Stage 3: refit whichever boundaries make a ring cross itself, and return how many were
/// refitted. Skipped under `--no-repair` and in fast mode.
///
/// A self-crossing boundary is invisible to the objective — both curves pass through
/// their measured points and the render barely changes — but the ring it produces is
/// invalid and unpleasant to edit. Measured over 180 real emoji, 53 (29%) emitted at
/// least one, against VTracer's 10 (5.6%), and classifying 2126 rings showed *none*
/// were a single cubic looping: every one is two different edges of a face crossing
/// after each was fitted within its own tolerance. See [`crate::rings::repair_ring_crossings`].
///
/// This runs *after* polish, not before. Polish moves control points by up to a pixel,
/// and a thin neck is exactly where that reopens a crossing the repair had closed —
/// measured over 40 emoji, repairing first left 12 invalid rings where repairing last
/// leaves 9. The repair has to see the geometry that is actually emitted. (Polish itself
/// has since been removed; see the note below.)
///
/// In research builds with a structural baseline, the baseline is repaired too and kept
/// instead unless [`structural_trial_improves`] says the simplified fit is strictly better.
fn repair_fits(
    order: &[FaceRings],
    fits: &mut Fits,
    args: &Args,
    cfg: &FitConfig,
    fast: bool,
) -> usize {
    // Removed: two stages that refined curves against the image after the fit, and a
    // third switch that turned one of them off.
    //
    // `polish` nudged each cubic's control points against the coverage field; the
    // adjudication stage re-scored chord runs against the raster and upgraded the ones
    // the image said were bending. Both were measured wins when they were written, and
    // both are now harmful, because `boundary_opt::optimise` solves the whole boundary
    // against that same image before the fit ever runs. Refining locally afterwards
    // partly undoes a better global answer.
    //
    // Ablated on 246 icons, then confirmed on all 980 (paired, 2026-09-03): removing them
    // takes the objective from 0.5477 to 0.4960 and dE00 from 0.2503 to 0.2146, with 799
    // icons better and 86 worse, and every family improving. Polish alone made 197 of 246
    // better by not running. They cost 580 lines and eleven per cent of the objective.
    //
    // What went with them: `inkvec_fit::polish`, `inkvec_fit::smooth`, `--no-polish`, and
    // the INKVEC_IMGADJ / ADJ_SIGMA / ADJ_MARGIN / ADJ_DEVCAP knobs. The lesson worth
    // keeping is the one that justified the adjudication in the first place: the dynamic
    // program cannot tell a gently curving boundary from a chain of chords using the
    // extracted points alone, because the extraction error is *correlated along* the
    // boundary. The answer to that is to put the question to the image - which is now
    // what the boundary solve does, for every point at once rather than per run, and what
    // `refit_to_pixels` does for the finished curves: all of them together, against the
    // exact rendering, kept only where the picture got closer.

    // Removed: a joint image-evidence solve for shared junctions, off by default and
    // deleted with its two modules (`inkvec_fit::junctions`, `inkvec_trace::render`).
    // A junction is one topological point shared by all its incident boundaries, and
    // solving it from all of them at once instead of letting one edge's local fit decide
    // is the right idea — but `boundary_opt::optimise` above now does that job for the
    // whole boundary, not just its nodes, and does it by default. The node-only solve
    // measured 0.0002 on the objective over 980 icons (0.7255 against 0.7253), which is
    // not a difference. Two lessons from it are worth keeping. Arcs had to be frozen
    // during the solve because their radius is a coupled variable that a two-coordinate
    // node solve cannot see. And a move proposed from local normal evidence had to be
    // judged by a full-scene render before it was accepted: at dense junctions a move
    // can lower every incident one-dimensional residual and still make a neighbouring
    // face's raster coverage worse.
    let cfg_repair = scaled(cfg, args.lambda_scale);
    let mut repaired = if args.no_repair || fast {
        0
    } else {
        repair_ring_crossings(order, &mut fits.fitted, &fits.polys, &cfg_repair)
    };
    if let Some((mut baseline, baseline_prims)) = fits.structural_baseline.take() {
        let baseline_repaired = if args.no_repair {
            0
        } else {
            repair_ring_crossings(order, &mut baseline, &fits.polys, &cfg_repair)
        };
        if !structural_trial_improves(
            &fits.polys,
            &fits.fitted,
            &baseline,
            &fits.lambda_scales,
            cfg,
        ) {
            fits.fitted = baseline;
            fits.prims = baseline_prims;
            repaired = baseline_repaired;
        }
    }
    repaired
}

/// Research builds: whether the structurally simplified fit `trial` should replace the
/// `baseline` fit, boundary by boundary priced at each one's own lambda (`scales`).
///
/// A transaction: the trial is accepted only if, on *every* boundary, it spends no more
/// parameters (by the fitter's count and by the numbers SVG would write) and costs no more
/// by [`path_cost`], and on at least one boundary it spends strictly fewer. Mismatched
/// lengths or a non-finite cost reject it.
pub(super) fn structural_trial_improves(
    polys: &[inkvec_core::Polyline],
    trial: &[FittedPath],
    baseline: &[FittedPath],
    scales: &[f64],
    cfg: &FitConfig,
) -> bool {
    if polys.len() != trial.len() || polys.len() != baseline.len() || polys.len() != scales.len() {
        return false;
    }
    let mut strict = false;
    for (((poly, candidate), original), &scale) in polys.iter().zip(trial).zip(baseline).zip(scales)
    {
        let rate = |p: &FittedPath| p.segments.iter().map(|s| s.params()).sum::<f64>();
        // An SVG arc writes seven numbers even when its geometric model has
        // only five degrees of freedom. Protect both notions of complexity.
        let written = |p: &FittedPath| {
            p.segments
                .iter()
                .map(|s| match s {
                    Segment::Line(..) => 2usize,
                    Segment::Cubic(..) => 6,
                    Segment::Arc { .. } => 7,
                })
                .sum::<usize>()
        };
        let (new_rate, old_rate) = (rate(candidate), rate(original));
        if new_rate > old_rate || written(candidate) > written(original) {
            return false;
        }
        let local = FitConfig {
            lambda: cfg.lambda * scale,
            ..*cfg
        };
        let (new_cost, old_cost) = (
            path_cost(poly, candidate, &local),
            path_cost(poly, original, &local),
        );
        if !new_cost.is_finite() || !old_cost.is_finite() || new_cost > old_cost + 1e-9 {
            return false;
        }
        strict |= new_rate < old_rate;
    }
    strict
}

/// MDL cost of a fitted path against the measurements it came from, in the same units
/// the fitters minimise, so a primitive and a curve description are directly comparable:
///
/// `cost = χ²/2 + λ·k`, where `χ² = Σ_i (d_i / σ_i)²` sums each measured point's squared
/// distance `d_i` (px) to the path (sampled every quarter pixel) over its sigma `σ_i` (px),
/// `λ` is `cfg.lambda` (nats per parameter) and `k` the path's parameter count. Half of χ²
/// is the negative log-likelihood of the points under independent Gaussian errors, so both
/// terms are in nats. A path with no segments costs infinity.
///
/// Defined once, as `inkvec_fit::choice::boundary_cost`, beside the lower bound that lets
/// the image frame skip its dynamic program.
pub(super) fn path_cost(poly: &inkvec_core::Polyline, path: &FittedPath, cfg: &FitConfig) -> f64 {
    choice::boundary_cost(poly, path, cfg)
}
