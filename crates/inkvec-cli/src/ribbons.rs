//! Stroke detection (`Options::detect_strokes`, on by default in Quality mode;
//! `--no-detect-strokes` turns it off): faces that were drawn as strokes, written as
//! strokes -- centrelines with one `stroke-width`, round or butt caps, round or miter
//! joins -- instead of as filled outlines. Off, nothing here runs and the output is
//! byte-identical to the pipeline without the stage.
//!
//! **Where it runs.** In the colour pipeline after every boundary is fitted, repaired and
//! mirrored and every face's fill and transparency are settled, before the document is
//! written ([`crate::pipeline`]). It hands the emitter a map from face to finished stroke
//! element(s); the emitter stops painting those faces and paints the strokes on top of
//! everything, where the existing underlap ([`crate::seams`]) lets every neighbour reach
//! under them so no seam shows ([`crate::emit`]).
//!
//! **Which faces.** Opaque, flat-filled faces that are not the canvas: their geometry goes
//! to [`inkvec_trace::ribbon::fit_face`], which pairs the two sides of the outline,
//! rebuilds the centrelines and fits them (see that module for the passes and their
//! literature).
//!
//! **The decision** ([`decide`]) is by description length, in the fitter's own units
//! (nats), on the same evidence for both descriptions -- the face's measured boundary
//! points, each with its sigma or [`SEEN`], whichever is larger:
//!
//! `ΔL = (χ²_stroke - χ²_outline)/2 + λ·(k_stroke - k_vanish)`
//!
//! * `χ²_outline` is the fitted edges' chi-squared against their own measured points, the
//!   quantity each edge's dynamic program minimised; `χ²_stroke` is the strokes' painted
//!   outline against the same points ([`inkvec_trace::ribbon::Score`]).
//! * `k_stroke` is the strokes' parameter count (centrelines plus one width).
//! * `k_vanish` is what *leaves the document* when the face becomes strokes: the edges
//!   only this face writes. In the stacked emitter a face writes its outline rings and,
//!   under native alpha, the transparent holes punched out of it; an outline edge that a
//!   painted neighbour also writes (two siblings side by side) stays, and a hole whose
//!   inside is another painted face is that face's to write and stays too. A ring wholly
//!   written by this face also loses its move-to (2).
//!
//! **A colour with a line round it** is one shape to the artist who drew it, filled and
//! stroked. Counted as above the line has nothing to save, because the colour's own edge stays,
//! and it came out as a black shape with the colour on top. But a yellow disc on a blue one has
//! the same pixels as a yellow disc with a blue line round it, and there the blue disc is the
//! truth. What tells them apart is the rest of the picture: a pen is used more than once. So
//! where another line has the same colour and width ([`own_pen`]), the edges of the faces the
//! line surrounds alone ([`enclosed_by`]) go too: they are where the pen went.
//!
//! The face becomes strokes when `ΔL < 0` and `k_stroke < k_vanish`: cheaper overall and
//! strictly fewer parameters, because a representation change that spends more
//! parameters to buy fidelity is not what this stage is for; and when the strokes fit
//! the boundary as well as the outline does, or as well as the picture tells or anyone could
//! see, to within the noise of the chi-squared statistic ([`allowed`]), because parameters
//! saved do not buy back a visibly worse edge. And a stroke is as wide as its face
//! ([`drop_scribbles`]).
//!
//! Method from: Rissanen (1978), Modeling by shortest data description, Automatica 14(5),
//! doi:10.1016/0005-1098(78)90005-5 -- the two-part code the whole fitter uses, here
//! choosing between two models of one face. Inspired by: Favreau, Lafarge, Bousseau
//! (2016), Fidelity vs. simplicity: a global approach to line drawing vectorization, ACM
//! TOG 35(4), doi:10.1145/2897824.2925946, whose energy trades a line drawing's fitting
//! error against its number of curves; ours uses that trade to choose between strokes and
//! fills per face, with the error measured on the painted outline.

use std::collections::{BTreeMap, BTreeSet};

use inkvec_core::Polyline;
use inkvec_fit::primitives::PrimitiveFit;
use inkvec_fit::{FitConfig, FittedPath};
use inkvec_trace::ribbon::{self, FaceMask, Ribbon};
use inkvec_trace::{gradient, planar};
use rayon::prelude::*;

use crate::faces::FaceRings;
use crate::pathdata::fmt_fitted;
use crate::primitive::stroke_element;
use crate::rings;

/// Whether the stage runs: `Options::detect_strokes` (on unless `--no-detect-strokes`),
/// overridden by the variable `INKVEC_RIBBONS` (`0` off, anything else on), which the
/// benchmark scripts use to switch the stage for a build they cannot pass flags to (the
/// gate's fixed conditions).
pub(crate) fn on(args: &crate::args::Args) -> bool {
    inkvec_core::env::switch("INKVEC_RIBBONS", args.detect_strokes)
}

/// What the colour pipeline hands the stage: the map, the drawing on it before any strokes,
/// and the label map. The fields are [`Inputs`]'s of the same names.
#[derive(Clone, Copy)]
pub(crate) struct Drawn<'a> {
    pub(crate) map: &'a planar::PlanarMap,
    pub(crate) order: &'a [FaceRings],
    pub(crate) fitted: &'a [FittedPath],
    pub(crate) prims: &'a [Option<PrimitiveFit>],
    pub(crate) fills: &'a [gradient::FillFit],
    pub(crate) clear: &'a [bool],
    pub(crate) opacity: &'a [f32],
    pub(crate) labels: &'a [u16],
}

/// The stage as the colour pipeline calls it. Nothing (an empty map) unless the switch is on,
/// the trace is Quality and the output is in colour (fast mode and `--monochrome` never run
/// it). `cfg`'s lambda is scaled by `--lambda-scale` here, as the pipeline scales it for the
/// repair. It prints nothing: it may run beside another stage, so its report line is the
/// caller's to write ([`Ribbons::line`]).
pub(crate) fn stage(args: &crate::args::Args, cfg: &FitConfig, fast: bool, doc: Drawn) -> Ribbons {
    if !on(args) || fast || args.monochrome {
        return Ribbons::default();
    }
    let cfg_r = FitConfig {
        lambda: cfg.lambda * args.lambda_scale,
        ..*cfg
    };
    choose(&Inputs {
        map: doc.map,
        order: doc.order,
        fitted: doc.fitted,
        prims: doc.prims,
        fills: doc.fills,
        clear: doc.clear,
        opacity: doc.opacity,
        labels: doc.labels,
        w: doc.map.width,
        h: doc.map.height,
        cfg: &cfg_r,
        decimals: crate::pathdata::emit_decimals(args.precision),
        editable: args.editability,
    })
}

/// Whether to print one line per candidate face to stderr (`INKVEC_RIBBONS_DEBUG=1`).
fn debug() -> bool {
    inkvec_core::env::flag("INKVEC_RIBBONS_DEBUG")
}

/// Everything the stage reads: the settled map, fits, fills and transparency.
pub(crate) struct Inputs<'a> {
    /// The planar map; its edges hold the solved boundary points and sigmas.
    pub(crate) map: &'a planar::PlanarMap,
    /// Each face's rings over the map's edges.
    pub(crate) order: &'a [FaceRings],
    /// Each edge's fitted curve.
    pub(crate) fitted: &'a [FittedPath],
    /// Each edge's whole-edge primitive, where one won.
    pub(crate) prims: &'a [Option<PrimitiveFit>],
    /// Each face's fill model.
    pub(crate) fills: &'a [gradient::FillFit],
    /// Each face is transparent in the source.
    pub(crate) clear: &'a [bool],
    /// Each face's opacity.
    pub(crate) opacity: &'a [f32],
    /// The traced label map (face id per pixel), row-major.
    pub(crate) labels: &'a [u16],
    /// Raster width, px.
    pub(crate) w: usize,
    /// Raster height, px.
    pub(crate) h: usize,
    /// The fit configuration, lambda already scaled by `--lambda-scale`.
    pub(crate) cfg: &'a FitConfig,
    /// Decimals per written coordinate.
    pub(crate) decimals: usize,
    /// `--editability`: a centreline's circular arcs are written as cubics cut at their
    /// extrema (`crate::editable::arcs_as_cubics`), as the fill outlines' are.
    pub(crate) editable: bool,
}

/// What the stage decided: per face written as strokes, its element text, and a report
/// line.
#[derive(Default)]
pub(crate) struct Ribbons {
    /// Face -> the stroke element(s) that replace it, in face order.
    pub(crate) elements: BTreeMap<usize, String>,
    /// Faces that leave with a face written as strokes: each enclosed by that face alone
    /// and the colour of what is painted beneath it ([`absorbed_by`]).
    pub(crate) absorbed: BTreeSet<usize>,
    /// One report line (`None` when the stage did not run).
    pub(crate) line: Option<String>,
    /// Face -> the geometry its strokes paint, for the faces beneath them to be completed
    /// under ([`crate::layers`]).
    pub(crate) shapes: BTreeMap<usize, crate::layers::StrokeShape>,
}

impl Ribbons {
    /// The report line, on stderr unless `quiet`.
    pub(crate) fn report(&self, quiet: bool) {
        if let Some(line) = &self.line {
            crate::diag::stage(quiet, || line.clone());
        }
    }
}

/// The geometry a ribbon's strokes paint: centrelines (a primitive centreline as its
/// primitive), width, cap and join.
fn stroke_shape(r: &Ribbon) -> crate::layers::StrokeShape {
    use crate::layers::{EndCap, JoinKind};
    let (mut lines, mut prims) = (Vec::new(), Vec::new());
    for c in &r.lines {
        match c.prim {
            Some(p) => prims.push(p.kind),
            None => lines.push(c.path.clone()),
        }
    }
    crate::layers::StrokeShape {
        lines,
        prims,
        width: r.width,
        cap: match r.cap {
            ribbon::Cap::Round => EndCap::Round,
            ribbon::Cap::Butt => EndCap::Butt,
        },
        join: match r.join {
            ribbon::Join::Round => JoinKind::Round,
            ribbon::Join::Miter => JoinKind::Other,
        },
    }
}

/// One candidate's outcome, for the decision and the debug line.
struct Outcome {
    /// The face.
    face: usize,
    /// The stroke description, or why there is none.
    fit: Result<Ribbon, ribbon::Decline>,
    /// The outline's chi-squared on the same points.
    chi2_outline: f64,
    /// What the picture's noise alone costs a point of it ([`noise`]).
    noise: f64,
    /// Parameters that leave the document with the face.
    k_vanish: f64,
    /// Those that go as well when the face is a line of the picture's pen ([`own_pen`]).
    k_inside: f64,
}

/// Run the stage over every candidate face and decide each by [`decide`].
pub(crate) fn choose(inp: &Inputs) -> Ribbons {
    let t0 = inkvec_core::clock::Instant::now();
    let nest = rings::nesting(inp.order, inp.fitted);
    let n_faces = inp.order.len();
    let bboxes = FaceMask::bounding_boxes(inp.labels, inp.w, inp.h, n_faces);
    let image_area = (inp.w * inp.h) as f64;
    let candidates: Vec<usize> = (0..n_faces)
        .filter(|&f| !inp.order[f].is_empty() && flat_ink(inp, f).is_some() && bboxes[f].is_some())
        .collect();
    let drawers = edge_drawers(inp, &nest);
    let mut outcomes: Vec<Outcome> = candidates
        .par_iter()
        .filter_map(|&f| {
            let mask = FaceMask::from_labels(inp.labels, inp.w, f as u16, bboxes[f]?);
            let area = mask.area() as f64;
            (16.0..=0.5 * image_area)
                .contains(&area)
                .then(|| as_strokes(inp, &nest, &drawers, f, &mask))?
        })
        .collect();
    own_pen(&mut outcomes, inp.cfg.lambda, |f| flat_ink(inp, f));
    let mut out = Ribbons::default();
    let (mut saved, mut n_tried) = (0.0, 0usize);
    let mut verdicts: Vec<Option<f64>> = (outcomes.iter())
        .map(|o| decide(o, inp.cfg.lambda))
        .collect();
    drop_scribbles(&outcomes, &mut verdicts);
    for (o, verdict) in outcomes.iter().zip(verdicts) {
        n_tried += 1;
        if debug() {
            debug_line(o, verdict);
        }
        if let (Some(_), Ok(r)) = (verdict, &o.fit) {
            let Some(hex) = flat_ink(inp, o.face) else {
                continue;
            };
            out.elements.insert(
                o.face,
                element(
                    r,
                    &hex,
                    inp.decimals,
                    &format!("stroke-{}", o.face),
                    inp.editable,
                ),
            );
            out.shapes.insert(o.face, stroke_shape(r));
            out.absorbed.extend(absorbed_by(inp, &nest, o.face));
            saved += o.k_vanish - r.params();
        }
    }
    out.line = Some(format!(
        "ribbons       {} of {n_tried} face(s) written as strokes, {saved:.0} parameter(s) saved",
        out.elements.len()
    ));
    if inkvec_core::env::flag("INKVEC_TIMING") {
        eprintln!(
            "  [t] ribbons            {:.1} ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
    out
}

/// Face `f`, whose pixels are `mask`, fitted with strokes, and what [`decide`] weighs them
/// against. `None` where there is nothing to save or nothing to compare with.
fn as_strokes(
    inp: &Inputs,
    nest: &rings::Nesting,
    drawers: &[Vec<usize>],
    f: usize,
    mask: &FaceMask,
) -> Option<Outcome> {
    let params = |faces: Vec<usize>| -> f64 {
        let each = faces.into_iter().map(|g| outline_params(inp, nest, g));
        each.sum()
    };
    let absorbed = params(absorbed_by(inp, nest, f));
    let k_vanish = vanishing_params(inp, nest, drawers, f) + absorbed;
    let k_inside = params(enclosed_by(inp, nest, f).collect()) - absorbed;
    // Nothing to save: no stroke description can beat writing nothing more.
    if k_vanish + k_inside < 4.0 {
        return None;
    }
    let chi2_outline = outline_chi2(inp, f);
    // No finite fit can win a comparison with an undefined outline score.
    if !chi2_outline.is_finite() {
        return None;
    }
    // The fidelity half of [`decide`], for the solve's merges to stay within.
    let noise = noise(inp, f);
    let cap = |n: usize| allowed(chi2_outline, noise, n);
    let most = k_vanish + k_inside;
    Some(Outcome {
        face: f,
        fit: ribbon::fit_face(&face_rings(inp, f), mask, inp.cfg, most, &cap),
        chi2_outline,
        noise,
        k_vanish,
        k_inside,
    })
}

/// The one opaque colour face `f` is painted, `#rrggbb`.
fn flat_ink(inp: &Inputs, f: usize) -> Option<String> {
    let painted = !inp.clear.get(f).copied().unwrap_or(false)
        && inp.opacity.get(f).copied().unwrap_or(1.0) >= 1.0;
    match inp.fills.get(f).map(|x| &x.model) {
        Some(gradient::FillModel::Flat(c)) if painted => Some(inkvec_trace::color::to_hex(*c)),
        _ => None,
    }
}

/// The verdict for one outcome: `Some(ΔL)` when the face should become strokes (see the
/// module documentation for `ΔL`), `None` otherwise.
fn decide(o: &Outcome, lambda: f64) -> Option<f64> {
    worth(o, o.k_vanish, lambda)
}

/// [`decide`] if `k_vanish` parameters left with the face.
fn worth(o: &Outcome, k_vanish: f64, lambda: f64) -> Option<f64> {
    let r = o.fit.as_ref().ok()?;
    let k = r.params();
    let dl = 0.5 * (r.score.chi2 - o.chi2_outline) + lambda * (k - k_vanish);
    let as_good = r.score.chi2 <= allowed(o.chi2_outline, o.noise, r.points);
    (dl < 0.0 && as_good && k < k_vanish && dl.is_finite()).then_some(dl)
}

/// Count the edges inside a line as gone with it ([`Outcome::k_inside`]) where the picture has
/// another line of its colour and width ([`ONE_PEN`]). Lines are the faces that would be strokes
/// if all of those edges went.
fn own_pen(outcomes: &mut [Outcome], lambda: f64, colour: impl Fn(usize) -> Option<String>) {
    let line = |o: &Outcome| {
        worth(o, o.k_vanish + o.k_inside, lambda)?;
        let r = o.fit.as_ref().ok().filter(|r| is_measured(r))?;
        Some((r.width, colour(o.face)))
    };
    let lines: Vec<_> = outcomes.iter().map(line).collect();
    for (i, o) in outcomes.iter_mut().enumerate() {
        let Some((width, ink)) = &lines[i] else {
            continue;
        };
        let others = (lines.iter().enumerate()).filter_map(|(j, l)| l.as_ref().filter(|_| j != i));
        let mut same = others.filter(|(w, c)| c == ink && off(*w, *width) <= ONE_PEN);
        if same.next().is_some() {
            o.k_vanish += o.k_inside;
        }
    }
}

/// How far a stroke's width may be from the distance between the two sides of its face, as a
/// share.
///
/// Any shape can be covered by a pen that is thin enough: a nose with a straight top became a
/// scribbled W of 2.8 px where its sides are 4.3 px apart, close to every boundary point and
/// still nothing like the shape. In a stroke the two are one number. Of the 1,456 strokes that
/// the other rules let through in the test icons at 128 and 512 px, 1,434 have it to 9 %, and
/// the scribbles miss it by 20 to 64 %.
const WIDTH_OFF: f64 = 0.15;

/// How far apart, as a share, the widths of two strokes of one pen may be.
const ONE_PEN: f64 = 0.02;

/// How far apart two widths are, as a share.
fn off(a: f64, b: f64) -> f64 {
    (a / b - 1.0).abs()
}

/// Whether a stroke is as wide as its face measures across ([`WIDTH_OFF`]).
fn is_measured(r: &Ribbon) -> bool {
    off(r.width, r.paired_width) <= WIDTH_OFF
}

/// Turn back the strokes whose width is not the one measured across their face ([`WIDTH_OFF`]),
/// unless the picture has another stroke of that width where it is: then it is the pen's, and
/// only the measurement failed.
fn drop_scribbles(outcomes: &[Outcome], verdicts: &mut [Option<f64>]) {
    let taken = |o: &Outcome, v: Option<f64>| v.and(o.fit.as_ref().ok().map(|r| r.width));
    let pens: Vec<f64> = (outcomes.iter().zip(verdicts.iter()))
        .filter(|(o, _)| o.fit.as_ref().is_ok_and(is_measured))
        .filter_map(|(o, v)| taken(o, *v))
        .collect();
    for (o, v) in outcomes.iter().zip(verdicts) {
        let Ok(r) = &o.fit else { continue };
        if !is_measured(r) && !pens.iter().any(|&p| off(r.width, p) <= ONE_PEN) {
            *v = None;
        }
    }
}

/// How much worse than the outline the strokes may fit the face's `N` boundary points,
/// in standard deviations `sqrt(2N)` of a chi-squared statistic on them ([`decide`]).
///
/// The description length trades fit for parameters at the fitter's own price (`λ`
/// nats per parameter), and a stroke saves tens of parameters, so it accepted strokes
/// whose fit was plainly worse: material-icons `settings` (a filled gear with rounded
/// corners, read as a miter stroke: chi-squared 2010 against the outline's 1013, 75
/// parameters saved, dE00 0.106 -> 0.199) and simple-icons `wxt` (a puzzle piece whose
/// arcs are 1.3% wider than its straights: 414 against 315, 88 saved, 0.037 -> 0.058).
/// Neither shape is a constant-width stroke, and the gate's perceptual axis notices what
/// the price forgives. So a stroke must also fit about as well as the outline: within
/// the chi-squared statistic's own noise, two standard deviations of a `χ²_N`. Measured
/// with the stage on at 128 px against the decision alone: held_a macro dE00 0.1192 ->
/// 0.1186 (`settings` back to 0.106), the screen set 0.1162 -> 0.1163 (`wxt` back to
/// 0.037 and four emoji back to their fills; simple-icons `changedetection` +0.061, its
/// one remaining stroke face interacting with a neighbour turned back to a fill).
///
/// Not from the literature as a rule: a non-inferiority margin on the fit, because the
/// gate judges a representation change by fidelity first. See also: Wilks (1938), The
/// large-sample distribution of the likelihood ratio for testing composite hypotheses,
/// Annals of Mathematical Statistics 9(1), 60-62, doi:10.1214/aoms/1177732360 -- the
/// likelihood-ratio test of a simpler nested model, which lets the saved parameters buy
/// fit (`Δχ² <= χ²_Δk` at the 1% level, its quantile by Wilson, Hilferty (1931), The
/// distribution of chi-square, PNAS 17(12), 684-688, doi:10.1073/pnas.17.12.684); tried
/// with the same data, it turned the gear back but let `wxt` through (99 against 122 for
/// 88 parameters).
const FIT_MARGIN_SD: f64 = 2.0;

/// The doubt a boundary point has at least when strokes are weighed against an outline, px:
/// what can be seen, not what can be measured. The curve fitter's own doubts go down to
/// 0.012 px, and a true stroke misses the points by more: a renderer rounds its curves and
/// caps, and the boundary solve its joins. At the fitter's doubts 45 of the 244 strokes in
/// the gate's icons at 512 px were turned back to fills, for misses of 0.02 px.
const SEEN: f64 = 0.05;

/// The chi-squared a point may cost in strokes however well the outline fits: a miss of
/// 0.035 px, root mean square. Of the test icons' strokes the true ones cost up to 0.44 a
/// point, the false ones 2 and more.
const PER_POINT: f64 = 0.5;

/// The most the strokes' chi-squared on a face's `n` boundary points may be when the
/// outline's is `outline` ([`decide`]), and the picture's own noise costs a point `noise`: an
/// outline has the numbers to follow that noise and a stroke has not, which is to its credit.
fn allowed(outline: f64, noise: f64, n: usize) -> f64 {
    let n = n as f64;
    outline.max(noise.max(PER_POINT) * n) + FIT_MARGIN_SD * (2.0 * n).sqrt()
}

/// `INKVEC_RIBBONS_DEBUG`: one line per candidate on stderr.
fn debug_line(o: &Outcome, verdict: Option<f64>) {
    let msg = match &o.fit {
        Err(e) => format!("  ribbon face {:>4}: declined {e:?}", o.face),
        Ok(r) => format!(
            "  ribbon face {:>4}: {:?}/{:?} w {:.3} (paired {:.3}, share {:.2}) lines {} junctions {} caps {} points {} | k {:.0} vs vanish {:.0} | chi2 {:.0} vs outline {:.0} | rms {:.3} (pre {:.3}) worst {:.2} out {} uncov {} | {}",
            o.face,
            r.join,
            r.cap,
            r.width,
            r.paired_width,
            r.paired_share,
            r.lines.len(),
            r.junctions,
            r.caps,
            r.points,
            r.params(),
            o.k_vanish,
            r.score.chi2,
            o.chi2_outline,
            r.score.rms,
            r.pre_rms,
            r.score.worst,
            r.score.outliers,
            r.uncovered,
            verdict.map_or_else(|| "kept as fill".to_string(), |dl| format!("STROKES (dL {dl:.0})"))
        ),
    };
    eprintln!("{msg}");
}

/// Face `f`'s rings as closed polylines of the map's solved boundary points and sigmas,
/// each edge walked in the ring's direction, no point doubted by less than [`SEEN`].
fn face_rings(inp: &Inputs, f: usize) -> Vec<Polyline> {
    inp.order[f]
        .iter()
        .map(|ring| {
            let (mut pts, mut sig) = (Vec::new(), Vec::new());
            for &(k, rev) in ring {
                let e = &inp.map.edges[k];
                let n = e.points.len();
                for i in 0..n {
                    let j = if rev { n - 1 - i } else { i };
                    pts.push(e.points[j]);
                    sig.push(e.sigma.get(j).copied().unwrap_or(0.1).max(SEEN));
                }
            }
            Polyline::new(pts, sig, true)
        })
        .collect()
}

/// The fitted outline's chi-squared on face `f`'s boundary points: each distinct edge of
/// its rings once, against its own fitted curve, by exact nearest distance
/// ([`ribbon::path_chi2`], the same measure as the strokes' score).
fn outline_chi2(inp: &Inputs, f: usize) -> f64 {
    let mut seen = BTreeSet::new();
    let mut chi2 = 0.0;
    for ring in &inp.order[f] {
        for &(k, _) in ring {
            if !seen.insert(k) {
                continue;
            }
            let e = &inp.map.edges[k];
            let p = &inp.fitted[k];
            let sigma: Vec<f64> = e.sigma.iter().map(|s| s.max(SEEN)).collect();
            chi2 += ribbon::path_chi2(&e.points, &sigma, p);
        }
    }
    chi2
}

/// What the noise of the picture alone costs a boundary point of face `f` on average, in
/// chi-squared: nothing to speak of where the points are known far better than [`SEEN`], one
/// where they are not.
fn noise(inp: &Inputs, f: usize) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    for &(k, _) in inp.order[f].iter().flatten() {
        for s in &inp.map.edges[k].sigma {
            sum += (s / s.max(SEEN)).powi(2);
            n += 1;
        }
    }
    sum / n.max(1) as f64
}

/// Per edge, the painted faces that write it as part of their outline in the stacked
/// document: every face that is not transparent, for the edges of its outline rings.
fn edge_drawers(inp: &Inputs, nest: &rings::Nesting) -> Vec<Vec<usize>> {
    let mut drawers: Vec<Vec<usize>> = vec![Vec::new(); inp.map.edges.len()];
    for (g, rings) in inp.order.iter().enumerate() {
        if inp.clear.get(g).copied().unwrap_or(false) {
            continue;
        }
        for &r in &nest.outer[g] {
            for &(k, _) in &rings[r] {
                drawers[k].push(g);
            }
        }
    }
    drawers
}

/// The parameters face `f`'s element writes that no other face writes: its outline
/// edges no painted neighbour also outlines, and the edges of its holes whose other side
/// is transparent (punched out of it). Edges are priced as the fitter prices them --
/// segments only, plus the ring's move-to (2) when the whole ring goes, and a ring that is
/// one primitive at the primitive's own count.
fn vanishing_params(inp: &Inputs, nest: &rings::Nesting, drawers: &[Vec<usize>], f: usize) -> f64 {
    let seg_params = |k: usize| -> f64 { inp.fitted[k].segments.iter().map(|s| s.params()).sum() };
    let mut total = 0.0;
    for (r, ring) in inp.order[f].iter().enumerate() {
        let outline = nest.outer[f].contains(&r);
        let goes = |&(k, _): &(usize, bool)| -> bool {
            if outline {
                drawers[k].iter().all(|&g| g == f)
            } else {
                let e = &inp.map.edges[k];
                let other = if e.left as usize == f {
                    e.right
                } else {
                    e.left
                } as usize;
                inp.clear.get(other).copied().unwrap_or(false)
            }
        };
        if let [(k, _)] = ring.as_slice() {
            if let Some(p) = inp.prims.get(*k).and_then(|p| p.as_ref()) {
                if goes(&ring[0]) {
                    total += p.params;
                }
                continue;
            }
        }
        let gone: Vec<&(usize, bool)> = ring.iter().filter(|e| goes(e)).collect();
        total += gone.iter().map(|&&(k, _)| seg_params(k)).sum::<f64>();
        if gone.len() == ring.len() {
            total += 2.0;
        }
    }
    total
}

/// The painted faces face `f` alone encloses: its children in the nesting, every edge of
/// whose outline has `f` on its other side.
fn enclosed_by<'a>(
    inp: &'a Inputs,
    nest: &'a rings::Nesting,
    f: usize,
) -> impl Iterator<Item = usize> + 'a {
    let beside = move |g: usize, k: usize| {
        let e = &inp.map.edges[k];
        let other = if e.left as usize == g {
            e.right
        } else {
            e.left
        };
        other as usize == f
    };
    let round = move |g: usize, r: usize| inp.order[g][r].iter().all(|&(k, _)| beside(g, k));
    (0..inp.order.len()).filter(move |&g| {
        g != f
            && nest.parent[g] == Some(f)
            && !inp.clear.get(g).copied().unwrap_or(false)
            && !nest.outer[g].is_empty()
            && nest.outer[g].iter().all(|&r| round(g, r))
    })
}

/// The faces that leave the document with face `f` when it is written as strokes: those it
/// encloses ([`enclosed_by`]) that are painted exactly the colour of the face `f` sits in --
/// flat, opaque, the same `#rrggbb`. In a stacked document `f`'s parent
/// is painted across all of `f`'s area, so once `f` is not, such a child paints what
/// already shows: the white inside a black ring on a white page. The emitter drops them
/// only where that still holds after its own stacking ([`crate::emit`]).
///
/// This is the stacking the artist would have written: a ring drawn as one stroke over the
/// page, not a black disc with a white disc on top. Not from the literature.
pub(crate) fn absorbed_by(inp: &Inputs, nest: &rings::Nesting, f: usize) -> Vec<usize> {
    let Some(under) = nest
        .parent
        .get(f)
        .copied()
        .flatten()
        .and_then(|p| flat_ink(inp, p))
    else {
        return Vec::new();
    };
    enclosed_by(inp, nest, f)
        .filter(|&g| flat_ink(inp, g).as_deref() == Some(under.as_str()))
        .collect()
}

/// The parameters face `g`'s outline rings write: each ring's segments and move-to, or
/// its primitive's count when the ring is one.
fn outline_params(inp: &Inputs, nest: &rings::Nesting, g: usize) -> f64 {
    nest.outer[g]
        .iter()
        .map(|&r| match inp.order[g][r].as_slice() {
            [(k, _)] if inp.prims.get(*k).is_some_and(Option::is_some) => {
                inp.prims[*k].as_ref().map_or(0.0, |p| p.params)
            }
            ring => {
                2.0 + ring
                    .iter()
                    .map(|&(k, _)| {
                        inp.fitted[k]
                            .segments
                            .iter()
                            .map(|s| s.params())
                            .sum::<f64>()
                    })
                    .sum::<f64>()
            }
        })
        .sum()
}

/// The SVG for a face written as strokes: each centreline its own element, as stroke icon
/// sets draw them (lucide writes one `<path>` per stroke), stroked `hex` at the ribbon's
/// width with its caps and joins (SVG's default miter limit) -- a path per centreline that
/// is a path, a stroked `<circle>`/`<ellipse>`/`<rect>` per centreline that is a whole
/// primitive. One element is written alone with the style on it; several go in one `<g>`
/// that carries the style (the primitives keep their own). Ids are `id` and `id-k`.
///
/// One path per centreline rather than one compound path: the numbers are the same (a
/// subpath's move-to is a path's), and a reader that walks a path's points as one line --
/// the gate's `turning` signal does -- does not read the pen lifts between strokes as
/// turns (lucide at 128 px: 0.0303 -> 0.0389 with one compound path per face, 0.0303 ->
/// 0.0306 with the move-tos taken as breaks).
fn element(r: &Ribbon, hex: &str, decimals: usize, id: &str, editable: bool) -> String {
    let style = format!(
        "fill=\"none\" stroke=\"{hex}\" stroke-width=\"{w:.decimals$}\" stroke-linecap=\"{c}\" stroke-linejoin=\"{j}\"",
        w = r.width,
        c = r.cap.svg(),
        j = r.join.svg()
    );
    let mut parts: Vec<String> = Vec::new();
    for (k, line) in r.lines.iter().enumerate() {
        match line
            .prim
            .as_ref()
            .and_then(|p| stroke_element(&p.kind, r.width, hex, decimals))
        {
            Some(mut el) => {
                if let Some(sp) = el.find(' ') {
                    el.insert_str(sp, &format!(" id=\"{id}-{k}\""));
                }
                // A rectangle's square corners are joins, mitred unless it says otherwise.
                if el.starts_with("<rect ") && !el.contains(" rx=") && r.join == ribbon::Join::Round
                {
                    el.truncate(el.len() - 2);
                    el.push_str(" stroke-linejoin=\"round\"/>");
                }
                parts.push(el);
            }
            None => {
                let mut d = String::new();
                // Under MDL-priced editing (`editable::price`, the default) a stroke's arcs
                // are kept: this unpriced rewrite was all of that mode's parameter-count
                // regression (ratio_gap +7.6 %, lucide alone, whose artists draw arcs) and
                // moved the design battery away from the artists. The fixed budget
                // (`INKVEC_EDIT_PRICE=off`) rewrites them as before.
                if editable && crate::editable::price::bonus(crate::editable::price::ARCS).is_none()
                {
                    let path = crate::editable::arcs_as_cubics(&line.path);
                    fmt_fitted(&path, path.closed, decimals, &mut d);
                } else {
                    fmt_fitted(&line.path, line.path.closed, decimals, &mut d);
                }
                parts.push(format!("<path id=\"{id}-{k}\" d=\"{d}\"/>"));
            }
        }
    }
    match parts.as_slice() {
        [one] if one.starts_with("<path ") => {
            // A lone path: the style on it, and the face's own id.
            let d_at = one.find(" d=").unwrap_or(0);
            format!("<path id=\"{id}\"{} {style}/>", &one[d_at..one.len() - 2])
        }
        [one] => one.clone(),
        _ => format!("<g id=\"{id}\" {style}>{}</g>", parts.concat()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkvec_core::Point;
    use inkvec_fit::curves::Segment;
    use inkvec_fit::primitives::PrimitiveKind;
    use inkvec_trace::ribbon::{Cap, Centreline, Join, Score};

    /// A one-line ribbon of width 4 with the given chi-squared.
    fn ribbon(chi2: f64, join: Join) -> Ribbon {
        Ribbon {
            lines: vec![Centreline {
                path: FittedPath {
                    start: Point::new(1.0, 2.0),
                    segments: vec![Segment::Line(Point::new(11.0, 2.0))],
                    closed: false,
                },
                prim: None,
            }],
            width: 4.0,
            join,
            cap: Cap::Round,
            paired_width: 4.0,
            paired_share: 0.9,
            score: Score {
                chi2,
                half: 2.0,
                rms: 0.01,
                worst: 0.02,
                outliers: 0,
            },
            pre_rms: 0.01,
            uncovered: 0,
            points: 100,
            junctions: 0,
            caps: 2,
            dropped: 0,
        }
    }

    fn outcome(fit: Result<Ribbon, ribbon::Decline>, chi2_outline: f64, k_vanish: f64) -> Outcome {
        Outcome {
            face: 1,
            fit,
            chi2_outline,
            noise: 0.1,
            k_vanish,
            k_inside: 0.0,
        }
    }

    /// A yellow disc on a blue one is not a yellow disc with a blue line round it, though the
    /// pixels are the same and the line is a number cheaper. Two such lines of one width and
    /// colour are a pen's.
    #[test]
    fn a_line_round_a_colour_is_a_line_where_the_pen_is_used_twice() {
        let round = |face: usize, width: f64| Outcome {
            face,
            k_inside: 10.0,
            ..outcome(
                Ok(Ribbon {
                    width,
                    paired_width: width,
                    ..ribbon(1.0, Join::Round)
                }),
                1.0,
                4.0,
            )
        };
        let lines = |mut all: Vec<Outcome>| -> Vec<bool> {
            own_pen(&mut all, 7.0, |f| Some(["blue", "red"][f % 2].into()));
            all.iter().map(|o| decide(o, 7.0).is_some()).collect()
        };
        assert_eq!(lines(vec![round(0, 6.0)]), [false]);
        assert_eq!(lines(vec![round(0, 6.0), round(2, 6.05)]), [true, true]);
        // Another width, or another colour.
        assert_eq!(lines(vec![round(0, 6.0), round(2, 8.0)]), [false, false]);
        assert_eq!(lines(vec![round(0, 6.0), round(1, 6.0)]), [false, false]);
    }

    #[test]
    fn decide_weighs_fit_against_parameters() {
        // k = 2 + 2 + 1 = 5 against 20 that vanish: 15 parameters at lambda 7 is 105 nats.
        let r = ribbon(150.0, Join::Round);
        assert_eq!(r.params(), 5.0);
        // chi2 worse by 20 on 100 points (within 2 sqrt(200) = 28.3), 10 nats: a win.
        assert!(decide(&outcome(Ok(r.clone()), 130.0, 20.0), 7.0).is_some());
        // chi2 worse by 100, 50 nats: still cheaper, but the fit is worse than the
        // outline's beyond the noise, so the outline stays.
        assert!(decide(&outcome(Ok(r.clone()), 50.0, 20.0), 7.0).is_none());
        // chi2 worse by 300, i.e. 150 nats: a loss either way.
        assert!(decide(&outcome(Ok(r.clone()), -150.0, 20.0), 7.0).is_none());
        // Not fewer parameters: never, however good the fit.
        assert!(decide(&outcome(Ok(r.clone()), 1e6, 5.0), 7.0).is_none());
        // A precise outline fits its points far better than any stroke does. Then a stroke
        // still wins at half a point's doubt, and not at two.
        let fits = |chi2| decide(&outcome(Ok(ribbon(chi2, Join::Round)), 3.0, 40.0), 7.0);
        assert!(fits(44.0).is_some() && fits(200.0).is_none());
        // Where the points themselves are off by all of their doubt, it may be off by that too.
        let noisy = |chi2| {
            let o = Outcome {
                noise: 1.0,
                ..outcome(Ok(ribbon(chi2, Join::Round)), 3.0, 40.0)
            };
            decide(&o, 7.0)
        };
        assert!(fits(110.0).is_none() && noisy(110.0).is_some() && noisy(200.0).is_none());
        // An outline that could not be measured (infinite) keeps the outline.
        assert!(decide(&outcome(Ok(r), f64::INFINITY, 20.0), 7.0).is_none());
        // A declined face is never written as strokes.
        assert!(decide(&outcome(Err(ribbon::Decline::NoCentreline), 0.0, 20.0), 7.0).is_none());
    }

    #[test]
    fn a_pen_that_is_not_as_wide_as_the_shape_scribbles() {
        let of = |width: f64, paired_width: f64| {
            let r = Ribbon {
                width,
                paired_width,
                ..ribbon(1.0, Join::Round)
            };
            outcome(Ok(r), 1.0, 40.0)
        };
        let left = |all: &[Outcome]| {
            let mut v: Vec<Option<f64>> = all.iter().map(|o| decide(o, 7.0)).collect();
            assert!(v.iter().all(Option::is_some));
            drop_scribbles(all, &mut v);
            v.iter().map(Option::is_some).collect::<Vec<_>>()
        };
        // The nose of a student at 128 px, a stroke of the same picture, and the face of a cat
        // whose eyes are drawn with the same pen.
        let (nose, line, cat) = (of(2.83, 4.32), of(2.0, 2.02), of(42.7, 64.0));
        assert_eq!(left(&[nose, line]), [false, true]);
        assert_eq!(left(&[cat, of(42.67, 42.5)]), [true, true]);
        // Two scribbles do not vouch for each other.
        assert_eq!(left(&[of(2.83, 4.32), of(2.83, 4.32)]), [false, false]);
    }

    #[test]
    fn element_writes_one_stroked_path_with_its_join() {
        let el = element(&ribbon(1.0, Join::Miter), "#000000", 2, "stroke-3", false);
        assert_eq!(
            el,
            "<path id=\"stroke-3\" d=\"M1.00,2.00L11.00,2.00\" fill=\"none\" stroke=\"#000000\" stroke-width=\"4.00\" stroke-linecap=\"round\" stroke-linejoin=\"miter\"/>"
        );
        assert!(element(&ribbon(1.0, Join::Round), "#123456", 2, "s", false)
            .contains("stroke-linejoin=\"round\""));
        // A square-cornered rectangle, which openmoji's flags are framed with.
        let mut frame = ribbon(1.0, Join::Round);
        frame.lines[0].prim = Some(PrimitiveFit {
            kind: PrimitiveKind::RoundRect {
                x: 1.0,
                y: 2.0,
                w: 30.0,
                h: 20.0,
                rx: 0.0,
            },
            chi2: 0.0,
            params: 4.0,
        });
        let rounded = |r: &Ribbon| element(r, "#000", 2, "s", false).contains("join=\"round\"");
        assert!(rounded(&frame));
        frame.join = Join::Miter;
        assert!(!rounded(&frame));
        // Two centrelines: one path each, under a group that carries the style.
        let mut two = ribbon(1.0, Join::Round);
        two.lines.push(two.lines[0].clone());
        let el = element(&two, "#000000", 2, "s", false);
        assert_eq!(
            el,
            "<g id=\"s\" fill=\"none\" stroke=\"#000000\" stroke-width=\"4.00\" stroke-linecap=\"round\" stroke-linejoin=\"round\"><path id=\"s-0\" d=\"M1.00,2.00L11.00,2.00\"/><path id=\"s-1\" d=\"M1.00,2.00L11.00,2.00\"/></g>"
        );
    }

    #[test]
    fn test_ribbon_debug_line() {
        let r = ribbon(150.0, Join::Round);
        let o_ok = outcome(Ok(r), 130.0, 20.0);
        let o_err = outcome(Err(ribbon::Decline::NoCentreline), 0.0, 20.0);
        debug_line(&o_ok, Some(-10.0));
        debug_line(&o_err, None);
    }
}
