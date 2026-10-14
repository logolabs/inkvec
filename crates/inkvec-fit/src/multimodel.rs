//! One global dynamic program over a `{line, cubic}` alphabet (DESIGN.md S4).
//!
//! [`crate::fit_path`] is two passes: a line-only dynamic program decides the corners,
//! then cubics are fitted to the runs between them. The seam between the two passes is
//! where its bugs have lived, and it is not the single optimization the design
//! specifies. The obstacle to unifying them was cost: fitting a cubic to every candidate
//! span `(i, j)` is O(n) work, which makes the dynamic program O(n^3).
//!
//! This module removes that obstacle with Levien's 2021 derivation. Under G1
//! constraints — endpoints and end tangents fixed — a cubic has only two free numbers,
//! the control-arm lengths `d0, d1` (as fractions of the chord). Matching the source's
//! **signed area** fixes one relation between them; matching its **first moment** fixes
//! a second; together they reduce to a single quartic in `d0`, solved in closed form.
//! Area and moment of a polyline are Green's-theorem sums of closed-form per-edge terms,
//! so they are **prefix-summable**: the area and moment of any sub-polyline `(i..j)`
//! closed by its chord is a difference of two prefix entries. The G1 cubic for any
//! candidate span is therefore O(1), and the dynamic program with cubics in its alphabet
//! is O(n^2) — the same order as the line-only version.
//!
//! # The mathematics
//!
//! Per edge `a -> b` with `dx = b.x - a.x`, `dy = b.y - a.y`, parametrized linearly:
//!
//! ```text
//!   ∫ y dx     = dx · (a.y + dy/2)
//!   ∫ x y dx   = dx · (a.x·a.y + (a.x·dy + a.y·dx)/2 + dx·dy/3)
//!   ∫ y² dx    = dx · (a.y² + a.y·dy + dy²/3)
//! ```
//!
//! Summing over edges `i..j` and subtracting the same three quantities for the chord
//! `p_j -> p_i` gives the loop integrals of the region between the sub-polyline and its
//! chord. By Green's theorem, `∮ y dx = -A`, `∮ x y dx = -∫∫ x dA` and `½ ∮ y² dx =
//! -∫∫ y dA`, so these are the signed area and first moments. Translating the start point
//! to the origin, rotating so the chord lies on the x-axis and scaling to unit chord gives
//! `(area, mx)`, the two numbers Levien's quartic consumes. The coefficient formulas are
//! those of `kurbo::fit::cubic_fit` (referenced, not re-derived) and produce up to four
//! real candidates for `d0`, each with its paired `d1`:
//!
//! ```text
//!   d1 = (d0·sin θ0 − 10/3·area) / (½·d0·sin(θ0+θ1) − sin θ1)
//! ```
//!
//! where `θ0` is the start tangent's angle from the chord and `θ1` the chord's angle from
//! the end tangent. The residual of each candidate is then measured against the measured
//! points. Only that last step is O(j − i), and it is entered only after an O(1)
//! pre-check: a cubic costs `λ·6` before any residual, so a span whose line description
//! already costs less can never be won by a cubic, and the residual is never evaluated on
//! straight runs at all. On curved spans the residual is evaluated on at most
//! [`MAX_RESIDUAL_SAMPLES`] evenly spaced interior points, so a candidate costs O(1) in
//! `n` and the whole program is O(n² · MAX_RESIDUAL_SAMPLES).
//!
//! # Tangents and the DP state
//!
//! The state is the **vertex index alone**. The tangent at each vertex comes from the
//! polyline itself, estimated once, before the program runs (`crate::tangents`). Where a
//! local quadratic centred on `k` fits the points within the noise, `t⁻_k = t⁺_k` is its
//! derivative. Where none does — across a true corner — `t⁻_k` comes from a quadratic
//! fitted to the points *before* `k` and evaluated at `k`, and `t⁺_k` likewise from the
//! points *after*. One-sided is essential there: a symmetric window straddling a true
//! corner returns the bisector, which is the wrong tangent for both neighbouring
//! segments. Each window is the widest whose quadratic fit is still consistent with the
//! measurement model (`χ²/dof ≤ τ²`), so it is wide on smooth runs, where noise averaging
//! matters, and narrow beside corners, where bias would matter.
//!
//! This was chosen over the alternative of a `(vertex, tangent-bin)` state because it is
//! **exact**: there is no quantization, the objective is a sum of per-segment and
//! per-vertex terms, and the dynamic program is verified against exhaustive enumeration
//! of every segmentation and type assignment. The price is that the tangent at a join is
//! *estimated* rather than *optimized* jointly with its two segments; that is the job of
//! S5, and a first step in that direction is taken here after the program has run
//! (see `refine`).
//!
//! # Corners and the cost of a tangent break
//!
//! At a G1 join the outgoing segment's initial direction is implied by the incoming one,
//! so one of its parameters is free. A corner therefore costs one extra parameter, `λ`
//! nats — that is the whole justification for the break cost, and it is why it scales
//! with `λ` rather than being a separate knob. Because tangent estimates carry noise, the
//! cost ramps quadratically from zero at a perfect join to `λ` at
//! [`G1_BREAK_DEGREES`], and saturates there. It is charged as: a per-vertex term for the
//! polyline's own turn `∠(t⁻_k, t⁺_k)` at every chosen vertex, plus, for a line, the
//! disagreement between its chord and the polyline tangents at each end. Cubics match
//! the polyline tangents by construction and carry no such term. This is a
//! triangle-inequality decomposition of the break between the *emitted* tangents, and
//! it is what makes the state a bare vertex index.
//!
//! Corners then **emerge** from the program: a true corner is where `t⁻ ≠ t⁺`, no single
//! segment can span it without a large residual, and the vertex pays its turn cost
//! whichever types meet there.
//!
//! # The order of work in this file
//!
//! [`optimal_multimodel`] (called by `inkvec-trace` for every ring) decimates a long ring
//! (`solve_decimated`), centres the points (`centred`), and then either solves an open
//! polyline directly or cuts a closed one twice (`solve_closed`). Each solve is the
//! dynamic program (`solve_open`, filled by `scan`) followed by the continuous
//! refinement (`refine`). The post-fit passes of `crate::merge` run last
//! (`post_fit_passes`) and the result is moved back (`translate_path`). The evaluators at
//! the end of the file ([`path_chi2`], [`path_cost`]) score any fitted path exactly and
//! are what the tests compare fitters with.

// The dynamic program indexes several parallel arrays by the same counter (points,
// sigmas, prefix sums, tangents), so `needless_range_loop` would have us zip four
// iterators where one index is clearer. The cost function likewise takes the whole
// problem state; bundling it into a struct would only move the arguments.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub(crate) use crate::candidates::{
    best_cubic, bow_penalty, chi2_cubic, edge_terms, line_cost_terms, raw_moments_direct,
    scatter_min_eigen, try_arc, try_ellipse, try_free_cubic, unit, CirclePrefix, Cubic,
};
pub use crate::candidates::{
    fit_cubic_moments, free_cubic_fit, params_cubic, MAX_ARM, MAX_RESIDUAL_SAMPLES,
};
use crate::curves::Segment;
use crate::nearest::PathPieces;
pub(crate) use crate::tangents::{arc_lengths, g1_break_radians, symmetric_tangent, turn_angle};
pub use crate::tangents::{
    break_cost, estimate_tangents, vertex_cost, Tangents, G1_BREAK_DEGREES, TANGENT_WINDOW_MAX,
};
use crate::{adjust_vertices_at, FitConfig, FittedPath, Segmentation, PARAMS_LINE};
use inkvec_core::{Point, Polyline, Vec2};

mod limits;
mod scan;
pub use limits::optimal_multimodel_forced;
pub(crate) use limits::Limits;
use scan::{SpanScorer, Table};

/// Parameters a cubic adds to the document: two control points and an endpoint.
pub const PARAMS_CUBIC: f64 = 6.0;

/// `INKVEC_DPDBG`: print the dynamic program's decisions to stderr.
pub fn dp_debug() -> bool {
    inkvec_core::env::flag("INKVEC_DPDBG")
}

/// Safety factor on the search cut-off (see [`crate::optimal_polygon`]).
use crate::PRUNE_SLACK;

/// Consecutive candidates that must exceed the cut-off before the scan from a start
/// vertex stops. The line residual is monotone in the span, so one exceedance would
/// do for lines alone; the cubic residual is not — the end tangent changes with `j`,
/// and a span that fits badly can be followed by a longer one that fits well. That
/// was measured, not supposed: with a single-exceedance cut-off the program returned
/// a non-optimal S-curve segmentation that exhaustive enumeration caught.
const PRUNE_PATIENCE: usize = 8;

/// Most measured points the dynamic program is run on; longer boundaries are decimated
/// to at most this many (see [`optimal_multimodel_capped_full`]). A 128px image never
/// reaches it, so the benchmark at that size is untouched.
const DP_MAX_POINTS: usize = 768;

/// [`DP_MAX_POINTS`], or the cap a caller set with [`with_dp_max_points`]. The program is
/// O(n²) in its points and its early cut-off never fires on smooth, exact input, so a
/// caller fitting vector curves rather than raster rings pays the full square; the
/// decimation here is bend-preserving and rescales sigma, which is what lets such a caller
/// cap the grid low and still recover exactness by refitting the chosen spans on the dense
/// points.
fn dp_max_points() -> usize {
    DP_CAP_OVERRIDE.with(|c| c.get()).unwrap_or(DP_MAX_POINTS)
}

thread_local! {
    static DP_CAP_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with the dynamic program's point cap set to `max_points` on this thread: the
/// coarse pass of a coarse-to-fine caller, which fits cheaply first and repeats at full
/// resolution only for the runs whose coarse fit fails its tolerance.
pub fn with_dp_max_points<T>(max_points: usize, f: impl FnOnce() -> T) -> T {
    let prev = DP_CAP_OVERRIDE.with(|c| c.replace(Some(max_points.max(16))));
    let out = f();
    DP_CAP_OVERRIDE.with(|c| c.set(prev));
    out
}

/// The alphabet a segment of the multimodel dynamic program's fit was chosen from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegKind {
    /// A straight line segment.
    Line,
    /// A cubic Bézier segment.
    Cubic,
    /// A circular arc segment.
    Arc,
}

/// Result of the multimodel dynamic program, with the discrete decisions exposed.
#[derive(Debug, Clone)]
pub struct MultimodelFit {
    /// The fitted path itself.
    pub path: FittedPath,
    /// Indices into the source polyline chosen as vertices. For a closed input the
    /// first and last are the same index.
    pub vertices: Vec<usize>,
    /// Type of each segment `vertices[k] -> vertices[k+1]`.
    pub kinds: Vec<SegKind>,
    /// Value of the dynamic program's objective at the optimum, *before* the continuous
    /// refinement of `refine`. This is what the exhaustive test verifies.
    pub cost: f64,
}

/// Fit a measured boundary with lines and cubics in one global optimization.
pub fn optimal_multimodel(poly: &Polyline, cfg: &FitConfig) -> FittedPath {
    optimal_multimodel_full(poly, cfg).path
}

/// Baseline for transactional structural trials, without changing process-wide
/// environment variables (boundary fitting is parallel).
pub fn optimal_multimodel_without_structural(poly: &Polyline, cfg: &FitConfig) -> FittedPath {
    optimal_multimodel_impl(poly, cfg, &Limits::capped(usize::MAX), false).path
}

/// As [`optimal_multimodel`], but forbidding any single segment from spanning more than
/// `max_span` measured points.
///
/// This exists for the self-intersection repair in [`crate::simple`]. It is a blunt
/// instrument on purpose: the objective has no term for "the assembled ring crosses
/// itself", so rather than trying to teach it one, the repair re-runs the same objective
/// under a constraint that provably ends the problem. At `max_span = 1` every segment is
/// a single polyline edge, which reproduces the measured contour — and the measured
/// contour is a simple closed curve by construction, so the loop always terminates.
pub fn optimal_multimodel_capped(poly: &Polyline, cfg: &FitConfig, max_span: usize) -> FittedPath {
    optimal_multimodel_capped_full(poly, cfg, max_span).path
}

/// As [`optimal_multimodel`], also returning the chosen vertices, types and objective.
pub fn optimal_multimodel_full(poly: &Polyline, cfg: &FitConfig) -> MultimodelFit {
    optimal_multimodel_capped_full(poly, cfg, usize::MAX)
}

/// [`optimal_multimodel_full`] with a cap on how many measured points one segment may
/// span.
pub fn optimal_multimodel_capped_full(
    poly: &Polyline,
    cfg: &FitConfig,
    max_span: usize,
) -> MultimodelFit {
    optimal_multimodel_impl(poly, cfg, &Limits::capped(max_span), research::structural())
}

/// The experimental post-fit passes, each off unless its variable is set in a `research`
/// build (see `docs/internal/env-vars.md`). Without the feature the passes are not
/// compiled and [`research::structural`] is a constant `false`.
mod research {
    /// `INKVEC_STRUCTURAL`: the structural simplifier (`crate::structural::simplify_with_poly`).
    pub(super) fn structural() -> bool {
        cfg!(feature = "research") && inkvec_core::env::flag("INKVEC_STRUCTURAL")
    }
    /// `INKVEC_AXIS`: `crate::merge::snap_axis_aligned`.
    #[cfg(feature = "research")]
    pub(super) fn axis() -> bool {
        inkvec_core::env::flag("INKVEC_AXIS")
    }
    /// `INKVEC_G1`: `crate::merge::snap_smooth_joins`.
    #[cfg(feature = "research")]
    pub(super) fn g1() -> bool {
        inkvec_core::env::flag("INKVEC_G1")
    }
}

/// The body of every `optimal_multimodel*` entry point.
///
/// `lim` says which spans may be used: a cap on how many measured points one segment may
/// cover (`usize::MAX` for no cap; see [`optimal_multimodel_capped`]) and the vertices every
/// solution must have (see [`optimal_multimodel_forced`]); `structural` switches on the
/// research simplifier. Coordinates in and out are in the caller's px; the work is done on
/// a centred copy. Fewer than two points give an empty path.
fn optimal_multimodel_impl(
    poly: &Polyline,
    cfg: &FitConfig,
    lim: &Limits,
    structural: bool,
) -> MultimodelFit {
    let n = poly.len();
    if n < 2 {
        return MultimodelFit {
            path: FittedPath {
                start: poly.points.first().copied().unwrap_or(Point::new(0.0, 0.0)),
                segments: Vec::new(),
                closed: poly.closed,
            },
            vertices: (0..n).collect(),
            kinds: Vec::new(),
            cost: 0.0,
        };
    }

    // The capped and forced variants are exempt from decimation: the self-intersection
    // repair relies on the measured contour being reproducible at `max_span = 1`, a
    // decimated contour is not simple by construction, and a forced vertex is an index of
    // the full contour.
    let stride = if lim.is_free() {
        n.div_ceil(dp_max_points())
    } else {
        1
    };
    if stride > 1 {
        return solve_decimated(poly, cfg, lim, structural, stride);
    }

    let (centre, shifted) = centred(poly);
    let mut fit = if poly.closed && n >= 3 {
        solve_closed(&shifted, cfg, lim)
    } else {
        let tan = estimate_tangents(&shifted, cfg);
        let (sol, path) = solve_and_refine(&shifted, &tan, cfg, false, lim);
        MultimodelFit {
            path,
            vertices: sol.vertices,
            kinds: sol.kinds,
            cost: sol.cost,
        }
    };
    post_fit_passes(&mut fit, &shifted, cfg, lim, structural);
    translate_path(&mut fit.path, centre);
    fit
}

/// Fit a long boundary on a decimated copy, then map the chosen vertices back to indices
/// of the full polyline.
///
/// The program is O(n²) in the measured points with a constant set by two cubic
/// evaluations per span, and its cut-off never fires on a smooth arc, where a cubic
/// spanning most of the loop is still a passable fit. A ring of a 512px image is
/// 1,500 points; eleven of them took eleven seconds. Long boundaries are therefore
/// decimated for the program only: one point per sampling cell of `stride` points, with
/// sigma divided by `√stride` so each kept point carries the weight of the run it stands
/// for and χ² keeps its meaning against λ. Nothing downstream depends on the vertex grid
/// being 1px — the path is polished against the image afterwards. Significant bends
/// within each cell are preserved (`crate::decimate`): blindly keeping every stride-th
/// sample clips exact corners and makes even a noiseless square require 6-8 segments
/// instead of four.
fn solve_decimated(
    poly: &Polyline,
    cfg: &FitConfig,
    lim: &Limits,
    structural: bool,
    stride: usize,
) -> MultimodelFit {
    let keep = crate::decimate::indices(poly, stride, cfg);
    let w = (stride as f64).sqrt();
    let dec = Polyline {
        points: keep.iter().map(|&i| poly.points[i]).collect(),
        sigma: keep.iter().map(|&i| poly.sigma[i] / w).collect(),
        closed: poly.closed,
    };
    let mut fit = optimal_multimodel_impl(&dec, cfg, lim, structural);
    for v in &mut fit.vertices {
        *v = keep[*v];
    }
    fit
}

/// The polyline moved so its bounding-box centre is the origin, and that centre (px).
///
/// The Green's-theorem sums involve x·y·dx, which for a 256px canvas reaches 1e7 per
/// edge; the region moments we want are differences of such sums and are only ~chord³.
/// Centring keeps the cancellation well inside f64's precision. The objective is
/// translation invariant, so nothing else changes.
fn centred(poly: &Polyline) -> (Vec2, Polyline) {
    let (mut lo, mut hi) = (
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
    );
    for p in &poly.points {
        lo = (lo.0.min(p.x), lo.1.min(p.y));
        hi = (hi.0.max(p.x), hi.1.max(p.y));
    }
    let centre = Vec2 {
        x: 0.5 * (lo.0 + hi.0),
        y: 0.5 * (lo.1 + hi.1),
    };
    let shifted = Polyline {
        points: poly
            .points
            .iter()
            .map(|p| Point::new(p.x - centre.x, p.y - centre.y))
            .collect(),
        sigma: poly.sigma.clone(),
        closed: poly.closed,
    };
    (centre, shifted)
}

/// The passes that run after the dynamic program, on the centred polyline `shifted` the
/// fit was computed against and before anything is translated back.
///
/// Corners come out of the program as chord + cubic + chord, because a cubic here is
/// G1 and the tangent it inherits at a corner is wrong. `crate::merge::merge_free_cubics`
/// merges such runs into one cubic with free tangents wherever the same objective
/// prefers it, and `crate::merge::sharpen_corners` repairs the opposite failure, a cubic
/// through the anti-aliasing chamfer where two lines meet. Research builds may add axis
/// snapping, G1 snapping and the structural simplifier, each behind its own variable.
///
/// Not under a span cap ([`Limits`]). The cap exists for the self-intersection repair,
/// which needs the constrained program's own answer: the merge re-joins short runs into
/// free cubics that can cross again, so the repair never converged, and its cost grows with
/// the segment count the cap produces - 1-2 s per round on a 250-point ring at span 7,
/// against 0.2 ms for the program itself (family emoji: 11.8 s in repair). A fit with
/// forced vertices and no cap (the repair's pinned refit) gets the merge and the sharpening,
/// with the forced vertices kept: it has about as many segments as the original fit, not
/// the hundreds a small cap produces, and keeping the pins keeps the crossing closed.
fn post_fit_passes(
    fit: &mut MultimodelFit,
    shifted: &Polyline,
    cfg: &FitConfig,
    lim: &Limits,
    structural: bool,
) {
    if !lim.is_free() && lim.max_span == usize::MAX {
        // Pinned but not capped (the local crossing repair): the same passes, with the pins
        // kept, so the refit is as compact as the fit it replaces everywhere else.
        crate::merge::merge_free_cubics_keeping(
            &mut fit.path,
            shifted,
            &fit.vertices,
            cfg,
            &lim.forced,
        );
        crate::merge::sharpen_corners(&mut fit.path);
    }
    if lim.is_free() {
        crate::merge::merge_free_cubics(&mut fit.path, shifted, &fit.vertices, cfg);
        crate::merge::sharpen_corners(&mut fit.path);
        // Nodes at the extrema, joins smooth, where the same objective prefers it. See
        // `crate::extrema`.
        crate::extrema::anchor_extrema(&mut fit.path, shifted, cfg, crate::extrema::FIT);
        #[cfg(feature = "research")]
        {
            // A line the measurement cannot tell from axis-aligned has one degree of
            // freedom, not two. See `crate::merge::snap_axis_aligned`.
            if research::axis() {
                crate::merge::snap_axis_aligned(&mut fit.path, shifted, &fit.vertices, cfg);
            }
            // A cubic that continues the one before it smoothly needs four numbers, not
            // six. See `crate::merge::snap_smooth_joins`.
            if research::g1() {
                crate::merge::snap_smooth_joins(&mut fit.path, shifted, &fit.vertices, cfg);
            }
            // Structural MDL rate-distortion simplification across 4 primitives.
            // Experimental: keep opt-in until acceptance uses calibrated image evidence.
            if structural {
                crate::structural::simplify_with_poly(&mut fit.path, shifted, &fit.vertices, cfg);
            }
        }
    }
    #[cfg(not(feature = "research"))]
    let _ = structural;
}

/// Add `centre` (px) back to every point of `path`, undoing [`centred`].
fn translate_path(path: &mut FittedPath, centre: Vec2) {
    let back = |p: Point| Point::new(p.x + centre.x, p.y + centre.y);
    path.start = back(path.start);
    for s in &mut path.segments {
        *s = match *s {
            Segment::Line(p) => Segment::Line(back(p)),
            Segment::Cubic(a, b, c) => Segment::Cubic(back(a), back(b), back(c)),
            // Arcs are translation-invariant apart from their endpoint.
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end,
            } => Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end: back(end),
            },
        };
    }
}

// --- prefix sums ---------------------------------------------------------------------

/// Everything a candidate span needs, in O(1).
///
/// The six weighted sums make the line residual O(1) (the same construction as
/// `PrefixSums` in the crate root); the three Green's-theorem partials make the area
/// and first moments of any sub-polyline O(1); the arc length gives each point's initial
/// parameter on a candidate cubic in O(1).
struct Prefix {
    /// `w[k]` = Σ over points `< k` of `1/σ²`; `x`, `y`, `xx`, `yy`, `xy` likewise of
    /// `x/σ²`, `y/σ²`, `x²/σ²`, `y²/σ²` and `x·y/σ²`. `n + 1` entries each.
    w: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    xx: Vec<f64>,
    yy: Vec<f64>,
    xy: Vec<f64>,
    /// `ga[k]` = Σ over edges `< k` of ∫ y dx; likewise `gx` for ∫ x y dx, `gy` for ∫ y² dx.
    /// `n` entries each (edge `k` runs from point `k` to `k + 1`).
    ga: Vec<f64>,
    gx: Vec<f64>,
    gy: Vec<f64>,
    /// Cumulative arc length at each point, px.
    s: Vec<f64>,
}

impl Prefix {
    /// Accumulate every prefix sum of `pts` (px) with weights from `sigma` (px), O(n).
    /// Sigma must be positive.
    fn new(pts: &[Point], sigma: &[f64]) -> Self {
        let n = pts.len();
        let mut p = Prefix {
            w: vec![0.0; n + 1],
            x: vec![0.0; n + 1],
            y: vec![0.0; n + 1],
            xx: vec![0.0; n + 1],
            yy: vec![0.0; n + 1],
            xy: vec![0.0; n + 1],
            ga: vec![0.0; n],
            gx: vec![0.0; n],
            gy: vec![0.0; n],
            s: arc_lengths(pts),
        };
        for k in 0..n {
            let q = pts[k];
            let iv = 1.0 / (sigma[k] * sigma[k]);
            p.w[k + 1] = p.w[k] + iv;
            p.x[k + 1] = p.x[k] + q.x * iv;
            p.y[k + 1] = p.y[k] + q.y * iv;
            p.xx[k + 1] = p.xx[k] + q.x * q.x * iv;
            p.yy[k + 1] = p.yy[k] + q.y * q.y * iv;
            p.xy[k + 1] = p.xy[k] + q.x * q.y * iv;
            if k + 1 < n {
                let (a, x, y) = edge_terms(q, pts[k + 1]);
                p.ga[k + 1] = p.ga[k] + a;
                p.gx[k + 1] = p.gx[k] + x;
                p.gy[k + 1] = p.gy[k] + y;
            }
        }
        p
    }

    /// Weighted total-least-squares residual of points `[i, j]` about their best line.
    fn chi2_line(&self, i: usize, j: usize) -> f64 {
        if j <= i {
            return 0.0;
        }
        let (a, b) = (i, j + 1);
        let w = self.w[b] - self.w[a];
        if w <= 0.0 {
            return 0.0;
        }
        let sx = self.x[b] - self.x[a];
        let sy = self.y[b] - self.y[a];
        let sxx = self.xx[b] - self.xx[a];
        let syy = self.yy[b] - self.yy[a];
        let sxy = self.xy[b] - self.xy[a];
        scatter_min_eigen(w, sx, sy, sxx, syy, sxy)
    }

    /// Raw `(∫ y dx, ∫ x y dx, ∫ y² dx)` along the polyline from `i` to `j`.
    #[inline]
    fn raw_moments(&self, i: usize, j: usize) -> (f64, f64, f64) {
        (
            self.ga[j] - self.ga[i],
            self.gx[j] - self.gx[i],
            self.gy[j] - self.gy[i],
        )
    }
}

// --- the dynamic program -------------------------------------------------------------

/// What the dynamic program chose, before the continuous refinement: one entry per
/// segment in every vector except `vertices`, which has one more.
struct Solution {
    /// Indices into the (opened) polyline where segments meet, first to last.
    vertices: Vec<usize>,
    /// The model of each segment.
    kinds: Vec<SegKind>,
    /// Arms `(d0, d1)` for cubic segments, `None` for lines.
    arms: Vec<Option<(f64, f64)>>,
    /// End tangents for cubics the program fitted without inheriting them, `None` where
    /// the estimator's directions were used. An arc always carries its own.
    tans: Vec<Option<(Vec2, Vec2)>>,
    /// `(rx, ry, phi, large_arc, sweep)` for arc segments, `None` for everything else.
    #[allow(clippy::type_complexity)]
    arcs: Vec<Option<(f64, f64, f64, bool, bool)>>,
    /// The program's objective at its optimum, nats.
    cost: f64,
}

/// The dynamic program on an open polyline. `joins_at_ends` marks the endpoints as a
/// join (the cut of a closed loop) so the line tangent terms apply there too.
///
/// With `cost(i, j)` the cheapest model for the span `(i, j)` (line, G1 or free cubic,
/// arc or elliptical arc, as priced in `crate::candidates`) and `turn(i)` the
/// [`vertex_cost`] of making `i` a vertex,
///
/// ```text
///     best[0] = 0
///     best[j] = min_{i < j, j − i ≤ max_span} ( best[i] + turn(i) + cost(i, j) )
/// ```
///
/// (`turn` applies at interior vertices; see `scan` for the exact bookkeeping and the
/// cut-off). The table is filled by `scan::SpanScorer` endpoint by endpoint, skipping the
/// candidates a bound proves cannot win, sharing an endpoint's candidates between threads
/// on long polylines, with a result identical to the unbounded sequential fill; the
/// chosen vertices, models and fitted parameters are read back from `from[n − 1]` to 0.
///
/// # Why the program searches every endpoint, and what was measured when it was not
///
/// The scan is the tracer's largest single cost — 978,236 spans evaluated on a 768-px
/// wordmark to keep 448 segments, a ratio of two thousand to one — so it looks like the
/// obvious place to be cleverer. Four ways of being cleverer were tried on the 246-icon
/// gate. Three are refuted, and the fourth says where the real constraint is.
///
/// - **Cap the reach.** The scan's own cut-off already stops the median start after 51
///   points, so a hard cap at 128 saves only about a tenth of the time; at 64 it saves
///   more but forces extra segments, and the parameter ratio goes to 1.390 against a
///   limit of 1.353. The reach is not the waste.
/// - **Assume the optimal predecessor is monotone** — the Knuth/quadrangle condition that
///   would let a windowed search replace the scan, and turn the program into O(n log n).
///   It does not hold: 11.7% of transitions move the predecessor backwards, by as much as
///   253 points. A window would be wrong, not merely approximate.
/// - **Propose breakpoints from a cheap line-only polygon.** Poor recall, and structurally
///   so: at a quarter of lambda the polygon proposes 18% of the points and contains only
///   65% of the breaks this program chooses. A break between two cubics sits where the
///   description length trades, not where the geometry has a corner, so a corner detector
///   is looking for the wrong thing.
/// - **Coarsen where a break may fall.** Allowing breaks only on even indices — corners
///   and every local curvature maximum exempted — costs dE00 0.1497 -> 0.2207 at almost
///   unchanged parameter count. Half the resolution, half again the error.
///
/// That last one is the finding. Placement matters to the point because these cubics are
/// G1: the end tangent *directions* come from a per-vertex estimator and only the arm
/// lengths are fitted (see [`try_free_cubic`]). Moving a break one point changes the model
/// the span is offered, not just the partition, and a wrong tangent is not something arm
/// lengths can recover from. The program is searching every endpoint to compensate for a
/// local model that is too rigid.
///
/// So the way to make this cheap is not a better order estimator. It is a local model whose
/// tangents do not have to be guessed — which is exactly the model `try_free_cubic`
/// already implements and which is switched off because it fits correlated contour noise
/// too faithfully. A noise model that knows the error along a boundary is correlated would
/// buy both: a cubic that no longer needs the perfect endpoint, and then a coarse candidate
/// grid that costs g-squared less to search.
///
/// That last paragraph was built and measured, and it is wrong. An AR(1)-whitened cubic
/// residual — discounting the deviation a point shares with its neighbour — *raises*
/// turning monotonically (+1.42% at rho=0.25, +3.98% at rho=0.50, +10.02% with the free
/// cubic) where it was predicted to lower it. Discounting a smooth residual does not
/// make the fitter pick a smoother curve; it stops holding the curve to the measurement,
/// and an unanchored curve drifts.
///
/// The damage is specifically at corners, which is worth keeping because it says what a
/// correlation model would have to know. Points either side of a sharp corner all miss
/// any one smooth curve in the same direction — indistinguishable from a correlated
/// error — so the discount is spent disbelieving the only evidence that the corner is
/// real. Measured: at rho=0.50 the corner-heaviest third of the gate set loses 6.92% of
/// turning while the other two thirds lose nothing (median 0.00%), and corner density
/// predicts the loss (Spearman +0.25, p = 0.006, n = 119). Gating the discount off near
/// corners does reduce the damage, confirming the mechanism, but gives back the
/// parameter saving at about the same rate (+3.90%/-2.06% ungated, +2.07%/-1.28% gated
/// at 10 degrees), so it moves along the frontier rather than past it.
///
/// And the frontier already has a better lever on it. `INKVEC_WOBBLE_PENALTY=0.8` beats
/// the whole correlated-noise model on every axis at once — turning +2.54% against
/// +3.90%, ratio -1.94% against -2.06%, dE00 +0.40% against +2.94% — by changing one
/// constant. See [`crate::candidates::wobble_penalty_factor`]. The implementation is in
/// this branch's history (commit 3f1abc0, reverted in e3746b0) if anyone wants to rerun
/// it; nothing here suggests it is worth the two hundred lines.
#[allow(clippy::too_many_arguments)]
fn solve_open(
    pts: &[Point],
    sigma: &[f64],
    tan: &Tangents,
    pre: &Prefix,
    cfg: &FitConfig,
    joins_at_ends: bool,
    lim: &Limits,
) -> Solution {
    let n = pts.len();
    // On long polylines an endpoint's candidates are shared out onto whatever threads the
    // pool has free; the result is the sequential program's, bit for bit (see `scan`).
    let threads = rayon::current_num_threads();
    let parallel = n >= scan::DP_PAR_MIN_POINTS && threads > 1;
    let _running = scan::BusyThreads::claim(1);
    let tab = SpanScorer::new(pts, sigma, tan, pre, cfg, joins_at_ends).fill(lim, |live| {
        if parallel {
            scan::fork_width(live, threads)
        } else {
            1
        }
    });
    let Table {
        best,
        from,
        kind,
        arms,
        tans,
        arcs,
    } = tab;

    let mut vertices = Vec::new();
    let mut kinds = Vec::new();
    let mut seg_arms = Vec::new();
    let mut seg_tans = Vec::new();
    let mut seg_arcs = Vec::new();
    let mut cur = n - 1;
    while cur != usize::MAX {
        vertices.push(cur);
        if cur == 0 {
            break;
        }
        kinds.push(kind[cur]);
        seg_arms.push(arms[cur]);
        seg_tans.push(tans[cur]);
        seg_arcs.push(arcs[cur]);
        cur = from[cur];
    }
    vertices.reverse();
    kinds.reverse();
    seg_arms.reverse();
    seg_tans.reverse();
    seg_arcs.reverse();
    Solution {
        vertices,
        kinds,
        arms: seg_arms,
        tans: seg_tans,
        arcs: seg_arcs,
        cost: best[n - 1],
    }
}

/// Cost of one candidate segment, computed without prefix sums.
///
/// O(j − i). This is the independent implementation the exhaustive test checks the
/// dynamic program against: the residual and the quartic are shared, the bookkeeping —
/// prefix sums, moment differencing, pruning — is not.
pub fn segment_cost_direct(
    poly: &Polyline,
    tan: &Tangents,
    i: usize,
    j: usize,
    kind: SegKind,
    cfg: &FitConfig,
    joins_at_ends: bool,
) -> f64 {
    let pts = &poly.points;
    if j <= i || j >= pts.len() {
        return f64::INFINITY;
    }
    match kind {
        // The arc's own fitter is already independent of the prefix sums: it reads the
        // points of the span and nothing else, so there is nothing to re-derive here.
        SegKind::Arc => {
            let pre = CirclePrefix::new(pts, &poly.sigma);
            try_arc(pts, tan, &pre, i, j, cfg, joins_at_ends).map_or(f64::INFINITY, |a| a.cost)
        }
        SegKind::Line => {
            let (mut w, mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for k in i..=j {
                let iv = 1.0 / (poly.sigma[k] * poly.sigma[k]);
                let p = pts[k];
                w += iv;
                sx += p.x * iv;
                sy += p.y * iv;
                sxx += p.x * p.x * iv;
                syy += p.y * p.y * iv;
                sxy += p.x * p.y * iv;
            }
            let chi2 = scatter_min_eigen(w, sx, sy, sxx, syy, sxy);
            let plain = line_cost_terms(pts, tan, i, j, chi2, cfg, joins_at_ends);
            // The same evidence the program charges: a line whose residuals all bow one
            // way is not a line. Computed here from scratch, like everything else in this
            // function.
            let arc_floor = cfg.lambda * crate::cost::arc_params();
            let bow = if j >= i + 2 && (plain > arc_floor || chi2 > (j - i) as f64) {
                let pre = CirclePrefix::new(pts, &poly.sigma);
                try_arc(pts, tan, &pre, i, j, cfg, joins_at_ends)
                    .map_or(0.0, |f| bow_penalty(chi2, f.chi2, j - i))
            } else {
                0.0
            };
            plain + bow
        }
        SegKind::Cubic => {
            if j < i + 2 {
                return f64::INFINITY;
            }
            let s = arc_lengths(pts);
            let free = try_free_cubic(
                pts,
                &poly.sigma,
                &s,
                i,
                j,
                tan.outgoing[i],
                tan.incoming[j],
                cfg.lambda,
                true,
            )
            .map(|f| {
                0.5 * f.chi2
                    + cfg.lambda * params_cubic()
                    + f.brk
                    + cfg.lambda * crate::candidates::turn::over_turn_params(f.tans.0, f.tans.1)
            })
            .unwrap_or(f64::INFINITY);
            match best_cubic(
                pts,
                &poly.sigma,
                &s,
                i,
                j,
                tan.outgoing[i],
                tan.incoming[j],
                raw_moments_direct(pts, i, j),
                false,
            ) {
                Some((chi2, d0, d1)) => {
                    let chord = (pts[j] - pts[i]).norm();
                    let cb = Cubic::from_arms(
                        pts[i],
                        pts[j],
                        tan.outgoing[i],
                        tan.incoming[j],
                        chord,
                        d0,
                        d1,
                    );
                    let wobble = cb.wobble_penalty(cfg.lambda);
                    let turn = cfg.lambda
                        * crate::candidates::turn::over_turn_params(
                            tan.outgoing[i],
                            tan.incoming[j],
                        );
                    (0.5 * chi2 + cfg.lambda * params_cubic() + wobble + turn).min(free)
                }
                // No admissible G1 arms does not mean no admissible cubic.
                None => free,
            }
        }
    }
}

// --- continuous refinement ----------------------------------------------------------

/// Minimize the full residual over the two arm lengths, tangents fixed.
///
/// The moment-matched arms are the initializer the design calls for (§S4: algebraic
/// initialization, orthogonal-distance refinement); this is the refinement. Newton on
/// two parameters with finite differences, with a gradient fallback when the Hessian
/// is not positive definite, and a backtracking line search.
///
/// The objective is `f(d0, d1)` = [`chi2_cubic`] over *every* interior point of `(i, j)`
/// (not the subsample the program scored with), for the cubic with end directions `t0`,
/// `t1` and arms `d0`, `d1` as fractions of the chord. With `h = 1e-3`:
///
/// ```text
///     g   = ((f(d0+h,d1) − f(d0−h,d1)) / 2h,  (f(d0,d1+h) − f(d0,d1−h)) / 2h)
///     H00 = (f(d0+h,d1) − 2f + f(d0−h,d1)) / h²,   H11 likewise,
///     H01 = (f(d0+h,d1+h) − f(d0+h,d1) − f(d0,d1+h) + f) / h²
/// ```
///
/// The step is `−H⁻¹g` when `H` is positive definite and a fixed 0.05 along `−g`
/// otherwise; it is halved from 1 down to 1e-4 until `f` decreases. The loop stops after
/// 12 iterations or when the relative gain falls under 1e-9. Arms are kept in
/// `[1e-3, 1.5]` throughout. Returns the arms and their `χ²`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn polish_arms(
    pts: &[Point],
    sigma: &[f64],
    s: &[f64],
    i: usize,
    j: usize,
    t0: Vec2,
    t1: Vec2,
    arms: (f64, f64),
) -> ((f64, f64), f64) {
    let chord = pts[i].dist(pts[j]);
    let f = |d: (f64, f64)| -> f64 {
        let cb = Cubic::from_arms(pts[i], pts[j], t0, t1, chord, d.0, d.1);
        chi2_cubic(pts, sigma, s, i, j, &cb, false)
    };
    let clamp = |d: (f64, f64)| (d.0.clamp(1e-3, 1.5), d.1.clamp(1e-3, 1.5));
    let mut d = clamp(arms);
    let mut cur = f(d);
    let h = 1e-3;
    for _ in 0..12 {
        let fp0 = f((d.0 + h, d.1));
        let fm0 = f((d.0 - h, d.1));
        let fp1 = f((d.0, d.1 + h));
        let fm1 = f((d.0, d.1 - h));
        let fpp = f((d.0 + h, d.1 + h));
        let g = ((fp0 - fm0) / (2.0 * h), (fp1 - fm1) / (2.0 * h));
        let h00 = (fp0 - 2.0 * cur + fm0) / (h * h);
        let h11 = (fp1 - 2.0 * cur + fm1) / (h * h);
        let h01 = (fpp - fp0 - fp1 + cur) / (h * h);
        let det = h00 * h11 - h01 * h01;
        let step = if h00 > 0.0 && det > 0.0 {
            (
                -(h11 * g.0 - h01 * g.1) / det,
                -(h00 * g.1 - h01 * g.0) / det,
            )
        } else {
            let gn = g.0.hypot(g.1).max(1e-12);
            (-0.05 * g.0 / gn, -0.05 * g.1 / gn)
        };
        let mut alpha = 1.0;
        let mut improved = false;
        while alpha > 1e-4 {
            let cand = clamp((d.0 + alpha * step.0, d.1 + alpha * step.1));
            let v = f(cand);
            if v < cur {
                let gain = cur - v;
                d = cand;
                cur = v;
                improved = gain > 1e-9 * cur.max(1.0);
                break;
            }
            alpha *= 0.5;
        }
        if !improved {
            break;
        }
    }
    (d, cur)
}

/// Minimize residual over a single arm length while the other arm is fixed.
/// `fixed_is_d1`: if true, d1 is fixed to `d_fixed` and d0 is polished;
/// if false, d0 is fixed to `d_fixed` and d1 is polished.
pub(crate) fn polish_single_arm(
    pts: &[Point],
    sigma: &[f64],
    s: &[f64],
    i: usize,
    j: usize,
    t0: Vec2,
    t1: Vec2,
    d_fixed: f64,
    fixed_is_d1: bool,
    d_init: f64,
) -> (f64, f64) {
    let chord = pts[i].dist(pts[j]);
    let f = |arm: f64| -> f64 {
        let (d0, d1) = if fixed_is_d1 {
            (arm, d_fixed)
        } else {
            (d_fixed, arm)
        };
        let cb = Cubic::from_arms(pts[i], pts[j], t0, t1, chord, d0, d1);
        chi2_cubic(pts, sigma, s, i, j, &cb, false)
    };
    let clamp = |arm: f64| arm.clamp(1e-3, 1.5);
    let mut arm = clamp(d_init);
    let mut cur = f(arm);
    let h = 1e-3;
    for _ in 0..10 {
        let fp = f(arm + h);
        let fm = f(arm - h);
        let g = (fp - fm) / (2.0 * h);
        let h_diag = (fp - 2.0 * cur + fm) / (h * h);
        let step = if h_diag > 0.0 {
            -g / h_diag
        } else {
            -0.05 * g.signum()
        };
        let mut alpha = 1.0;
        let mut improved = false;
        while alpha > 1e-4 {
            let cand = clamp(arm + alpha * step);
            let v = f(cand);
            if v < cur {
                let gain = cur - v;
                arm = cand;
                cur = v;
                improved = gain > 1e-9 * cur.max(1.0);
                break;
            }
            alpha *= 0.5;
        }
        if !improved {
            break;
        }
    }
    (arm, cur)
}

/// Fit a symmetric join between segment `a` and segment `b` meeting at vertex `k`:
/// The end tangent of `a` is `target`, and the start tangent of `b` is `target`.
/// The handle length at vertex `k` is constrained to be equal:
/// `d_{1, a} * chord_a = d_{0, b} * chord_b = L`.
fn fit_symmetric_pair(
    pts: &[Point],
    sigma: &[f64],
    s: &[f64],
    v: &[usize],
    a: usize,
    b: usize,
    t_start_a: Vec2,
    t_end_b: Vec2,
    target: Vec2,
    init_a: (f64, f64),
    init_b: (f64, f64),
) -> Option<(((f64, f64), f64), ((f64, f64), f64))> {
    let (ia, ja) = (v[a], v[a + 1]);
    let (ib, jb) = (v[b], v[b + 1]);
    let chord_a = pts[ia].dist(pts[ja]);
    let chord_b = pts[ib].dist(pts[jb]);
    if chord_a < 1e-6 || chord_b < 1e-6 {
        return None;
    }
    let la = init_a.1 * chord_a;
    let lb = init_b.0 * chord_b;
    let max_l = 1.5 * chord_a.min(chord_b);
    let min_l = 1e-3 * chord_a.max(chord_b);
    let l0 = (0.5 * (la + lb)).clamp(min_l, max_l);

    let eval_l = |l: f64| -> ((((f64, f64), f64), ((f64, f64), f64)), f64) {
        let d1_a = l / chord_a;
        let d0_b = l / chord_b;
        let (d0_a, chi2_a) =
            polish_single_arm(pts, sigma, s, ia, ja, t_start_a, target, d1_a, true, init_a.0);
        let (d1_b, chi2_b) =
            polish_single_arm(pts, sigma, s, ib, jb, target, t_end_b, d0_b, false, init_b.1);
        let total = chi2_a + chi2_b;
        ((((d0_a, d1_a), chi2_a), ((d0_b, d1_b), chi2_b)), total)
    };

    let candidates = [
        l0,
        (0.85 * l0).clamp(min_l, max_l),
        (1.15 * l0).clamp(min_l, max_l),
        la.clamp(min_l, max_l),
        lb.clamp(min_l, max_l),
    ];
    let mut best_fit = None;
    let mut best_total = f64::INFINITY;
    for &cand_l in &candidates {
        let (fit, total) = eval_l(cand_l);
        if total < best_total {
            best_total = total;
            best_fit = Some(fit);
        }
    }
    best_fit
}

/// Turn the program's discrete decisions into geometry, then improve the continuous
/// parameters the program could not optimize:
///
/// 1. line–line corners move to the intersection of their fitted lines
///    ([`adjust_vertices_at`], as in [`crate::fit_path`]);
/// 2. each cubic's arms are polished against the full residual ([`polish_arms`]);
/// 3. at joins the program left smooth (break below [`G1_BREAK_DEGREES`]) the shared
///    tangent is re-estimated symmetrically, or set to the adjacent line's direction, so
///    the emitted path is exactly G1 there; accepted only when it does not cost more
///    residual than the break it removes.
///
/// `poly` must be the (opened) polyline the solution indexes into. The emitted path is
/// closed exactly when `poly` is and the solution's first and last vertex are the same
/// index.
fn refine(
    poly: &Polyline,
    tan: &Tangents,
    pre: &Prefix,
    sol: &Solution,
    cfg: &FitConfig,
) -> FittedPath {
    let v = &sol.vertices;
    let m = v.len();
    // Corner adjustment and smooth joins treat the cut of an opened loop as a vertex
    // like any other (see `spans_loop`); the emitted path keeps the caller's notion.
    let closed = crate::spans_loop(poly, v);
    let emitted_closed = poly.closed && m >= 2 && v.first() == v.last();

    // 1. Corners.
    let pos = adjust_line_corners(poly, sol, closed);
    // 2. Arms.
    let mut st = SegState::polished(poly, tan, pre, sol);
    // 3. Smooth joins.
    make_joins_smooth(poly, pre, sol, &pos, closed, cfg, &mut st);
    assemble(poly, sol, &pos, &st, emitted_closed)
}

/// Step 1 of [`refine`]: every vertex position (px), with each vertex between two lines
/// moved to the intersection of their fitted lines ([`adjust_vertices_at`], shift cap
/// `3·max(σ_max, 0.25)` px). A vertex touching a cubic or an arc stays where it was
/// measured, because the curve was fitted to pass through it.
fn adjust_line_corners(poly: &Polyline, sol: &Solution, closed: bool) -> Vec<Point> {
    let v = &sol.vertices;
    let m = v.len();
    let nseg = m - 1;
    let seg = Segmentation {
        vertices: v.clone(),
        cost: sol.cost,
    };
    let kinds = &sol.kinds;
    let is_corner = |k: usize| -> bool {
        let (a, b) = if closed {
            ((k + nseg - 1) % nseg, k % nseg)
        } else {
            if k == 0 || k >= m - 1 {
                return false;
            }
            (k - 1, k)
        };
        kinds[a] == SegKind::Line && kinds[b] == SegKind::Line
    };
    let max_shift = 3.0 * poly.sigma.iter().copied().fold(0.0, f64::max).max(0.25);
    adjust_vertices_at(poly, &seg, max_shift, is_corner)
}

/// The continuous parameters of a solution while [`refine`] improves them, one entry per
/// segment. Only cubics use `arms` and `chi2`; lines and arcs carry `None` and 0.
struct SegState {
    /// Unit direction leaving each segment's start.
    t_start: Vec<Vec2>,
    /// Unit direction arriving at each segment's end.
    t_end: Vec<Vec2>,
    /// Arm lengths `(d0, d1)` as fractions of the chord.
    arms: Vec<Option<(f64, f64)>>,
    /// Each cubic's residual over all its interior points.
    chi2: Vec<f64>,
}

impl SegState {
    /// Step 2 of [`refine`]: the solution's end directions, and every cubic's arms
    /// polished against its full residual ([`polish_arms`]).
    ///
    /// A cubic the program fitted with free tangents carries its own directions; the rest
    /// inherit the estimator's, `tan.outgoing` at the start and `tan.incoming` at the end.
    fn polished(poly: &Polyline, tan: &Tangents, pre: &Prefix, sol: &Solution) -> Self {
        let pts = &poly.points;
        let sigma = &poly.sigma;
        let s = &pre.s;
        let v = &sol.vertices;
        let nseg = v.len() - 1;
        let t_start: Vec<Vec2> = (0..nseg)
            .map(|q| {
                sol.tans
                    .get(q)
                    .and_then(|t| *t)
                    .map_or(tan.outgoing[v[q]], |t| t.0)
            })
            .collect();
        let t_end: Vec<Vec2> = (0..nseg)
            .map(|q| {
                sol.tans
                    .get(q)
                    .and_then(|t| *t)
                    .map_or(tan.incoming[v[q + 1]], |t| t.1)
            })
            .collect();
        let mut arms: Vec<Option<(f64, f64)>> = sol.arms.clone();
        let mut chi2: Vec<f64> = vec![0.0; nseg];
        for q in 0..nseg {
            if let Some(a) = arms[q] {
                let (d, c) = polish_arms(pts, sigma, s, v[q], v[q + 1], t_start[q], t_end[q], a);
                arms[q] = Some(d);
                chi2[q] = c;
            }
        }
        SegState {
            t_start,
            t_end,
            arms,
            chi2,
        }
    }
}

/// Step 3 of [`refine`]: make the joins the program left smooth exactly G1.
///
/// At every join whose turn is below the break angle ([`g1_break_radians`]) and that
/// touches no arc, a shared direction is chosen ([`join_target`]) and the cubic(s) on
/// either side are refitted to it (G1 arms by moments, then [`polish_arms`]). The change
/// is kept when it does not cost more residual than the break it removes:
/// `½·χ²_new ≤ ½·χ²_old + break_cost(old directions)`. Joins are visited in order, each
/// seeing the previous ones' changes. `pos` are the vertex positions from step 1, which
/// give a line its direction.
fn make_joins_smooth(
    poly: &Polyline,
    pre: &Prefix,
    sol: &Solution,
    pos: &[Point],
    closed: bool,
    cfg: &FitConfig,
    st: &mut SegState,
) {
    let pts = &poly.points;
    let sigma = &poly.sigma;
    let s = &pre.s;
    let v = &sol.vertices;
    let kinds = &sol.kinds;
    let nseg = v.len() - 1;
    let line_dir = |q: usize| -> Option<Vec2> { unit(pos[q + 1] - pos[q]) };
    let solve_seg = |q: usize, t0: Vec2, t1: Vec2| -> Option<((f64, f64), f64)> {
        let (i, j) = (v[q], v[q + 1]);
        let (_, d0, d1) = best_cubic(pts, sigma, s, i, j, t0, t1, pre.raw_moments(i, j), false)?;
        Some(polish_arms(pts, sigma, s, i, j, t0, t1, (d0, d1)))
    };
    let joins: Vec<usize> = if closed {
        (0..nseg).collect()
    } else {
        (1..nseg).collect()
    };
    for &k in &joins {
        let (a, b) = if closed {
            ((k + nseg - 1) % nseg, k % nseg)
        } else {
            (k - 1, k)
        };
        if a == b {
            continue;
        }
        let out_a = match kinds[a] {
            SegKind::Line => line_dir(a),
            SegKind::Cubic | SegKind::Arc => Some(st.t_end[a]),
        };
        let in_b = match kinds[b] {
            SegKind::Line => line_dir(b),
            SegKind::Cubic | SegKind::Arc => Some(st.t_start[b]),
        };
        let (Some(out_a), Some(in_b)) = (out_a, in_b) else {
            continue;
        };
        let Some(target) = join_target(poly, sol, (a, b), k, out_a, in_b, cfg) else {
            continue;
        };
        let old_break = break_cost(out_a, in_b, cfg.lambda);
        let mut new_a = None;
        let mut new_b = None;
        let mut old_chi2 = 0.0;
        let mut new_chi2 = 0.0;
        if kinds[a] == SegKind::Cubic {
            let Some(r) = solve_seg(a, st.t_start[a], target) else {
                continue;
            };
            old_chi2 += st.chi2[a];
            new_chi2 += r.1;
            new_a = Some(r);
        }
        if kinds[b] == SegKind::Cubic {
            let Some(r) = solve_seg(b, target, st.t_end[b]) else {
                continue;
            };
            old_chi2 += st.chi2[b];
            new_chi2 += r.1;
            new_b = Some(r);
        }
        if 0.5 * new_chi2 <= 0.5 * old_chi2 + old_break {
            let mut accepted_sym = false;
            if kinds[a] == SegKind::Cubic && kinds[b] == SegKind::Cubic {
                if let (Some(r_a), Some(r_b)) = (&new_a, &new_b) {
                    let (ia, ja) = (v[a], v[a + 1]);
                    let (ib, jb) = (v[b], v[b + 1]);
                    let chord_a = pts[ia].dist(pts[ja]);
                    let chord_b = pts[ib].dist(pts[jb]);
                    let la = r_a.0 .1 * chord_a;
                    let lb = r_b.0 .0 * chord_b;
                    let max_l = la.max(lb);
                    let min_l = la.min(lb);
                    if max_l > 1e-4 && (min_l / max_l > 0.35 || (max_l - min_l) < 5.0) {
                        if let Some((sym_a, sym_b)) = fit_symmetric_pair(
                            pts,
                            sigma,
                            s,
                            v,
                            a,
                            b,
                            st.t_start[a],
                            st.t_end[b],
                            target,
                            r_a.0,
                            r_b.0,
                        ) {
                            let sym_chi2 = sym_a.1 + sym_b.1;
                            // A symmetric join writes an 'S' command (saves 2 numbers in SVG).
                            // Accept if the extra residual is well within 2 * lambda:
                            if 0.5 * sym_chi2 <= 0.5 * new_chi2 + 1.2 * cfg.lambda {
                                st.t_end[a] = target;
                                st.arms[a] = Some(sym_a.0);
                                st.chi2[a] = sym_a.1;
                                st.t_start[b] = target;
                                st.arms[b] = Some(sym_b.0);
                                st.chi2[b] = sym_b.1;
                                accepted_sym = true;
                            }
                        }
                    }
                }
            }
            if !accepted_sym {
                if let Some((d, c)) = new_a {
                    st.t_end[a] = target;
                    st.arms[a] = Some(d);
                    st.chi2[a] = c;
                }
                if let Some((d, c)) = new_b {
                    st.t_start[b] = target;
                    st.arms[b] = Some(d);
                    st.chi2[b] = c;
                }
            }
        }
    }
}

/// The shared direction to give the join `k` between segments `a` and `b`, or `None` to
/// leave it alone.
///
/// Left alone: a turn at or above the break angle (a real corner), two lines (nothing to
/// refit), and any join with an arc on either side — an arc's direction is its own: it is
/// the circle the points fit, and turning its end to meet a neighbour would move geometry
/// the residual already settled. A line next to a cubic gives the cubic the line's
/// direction. Two cubics take a symmetric tangent estimated at the vertex over at most
/// half of the shorter neighbour ([`symmetric_tangent`]), falling back to the bisector
/// of their two directions, then to `out_a`.
fn join_target(
    poly: &Polyline,
    sol: &Solution,
    (a, b): (usize, usize),
    k: usize,
    out_a: Vec2,
    in_b: Vec2,
    cfg: &FitConfig,
) -> Option<Vec2> {
    let v = &sol.vertices;
    let kinds = &sol.kinds;
    let m = v.len();
    let angle = turn_angle(out_a, in_b);
    if angle >= g1_break_radians() {
        return None;
    }
    if matches!(kinds[a], SegKind::Arc) || matches!(kinds[b], SegKind::Arc) {
        return None;
    }
    match (kinds[a], kinds[b]) {
        (SegKind::Line, SegKind::Line) => None,
        (SegKind::Line, SegKind::Cubic) => Some(out_a),
        (SegKind::Cubic, SegKind::Line) => Some(in_b),
        (SegKind::Arc, _) | (_, SegKind::Arc) => None,
        (SegKind::Cubic, SegKind::Cubic) => {
            let half = ((v[a + 1] - v[a]) / 2).min((v[b + 1] - v[b]) / 2).max(1);
            let t = symmetric_tangent(poly, v[k % m], half, cfg)
                .or_else(|| {
                    unit(Vec2 {
                        x: out_a.x + in_b.x,
                        y: out_a.y + in_b.y,
                    })
                })
                .unwrap_or(out_a);
            let ang = t.y.atan2(t.x);
            let nearest =
                (ang / std::f64::consts::FRAC_PI_2).round() * std::f64::consts::FRAC_PI_2;
            if (ang - nearest).abs() < 2.0_f64.to_radians() {
                Some(Vec2 {
                    x: nearest.cos().round(),
                    y: nearest.sin().round(),
                })
            } else {
                Some(t)
            }
        }
    }
}

/// Build the emitted path from the refined state. Every segment ends at its vertex's
/// position from step 1; a cubic keeps its measured start and end for its arms, so its
/// shape is the one that was scored. An arc or cubic whose parameters are missing
/// degrades to a line.
fn assemble(
    poly: &Polyline,
    sol: &Solution,
    pos: &[Point],
    st: &SegState,
    emitted_closed: bool,
) -> FittedPath {
    let pts = &poly.points;
    let v = &sol.vertices;
    let kinds = &sol.kinds;
    let arcs = &sol.arcs;
    let nseg = v.len() - 1;
    let mut segments = Vec::with_capacity(nseg);
    for q in 0..nseg {
        match (kinds[q], st.arms[q]) {
            (SegKind::Arc, _) => match arcs.get(q).and_then(|a| *a) {
                Some((rx, ry, phi, large_arc, sweep)) => segments.push(Segment::Arc {
                    rx,
                    ry,
                    phi,
                    large_arc,
                    sweep,
                    end: pos[q + 1],
                }),
                None => segments.push(Segment::Line(pos[q + 1])),
            },
            (SegKind::Cubic, Some((d0, d1))) => {
                let (i, j) = (v[q], v[q + 1]);
                let cb = Cubic::from_arms(
                    pts[i],
                    pts[j],
                    st.t_start[q],
                    st.t_end[q],
                    pts[i].dist(pts[j]),
                    d0,
                    d1,
                );
                segments.push(Segment::Cubic(cb.p1, cb.p2, pos[q + 1]));
            }
            _ => segments.push(Segment::Line(pos[q + 1])),
        }
    }
    FittedPath {
        start: pos[0],
        segments,
        closed: emitted_closed,
    }
}

/// Run the dynamic program on an opened polyline and refine its answer: the solution and
/// the emitted path. With `INKVEC_TIMING` set, a constrained fit (the self-intersection
/// repair) reports its two timings on stderr.
fn solve_and_refine(
    poly: &Polyline,
    tan: &Tangents,
    cfg: &FitConfig,
    joins_at_ends: bool,
    lim: &Limits,
) -> (Solution, FittedPath) {
    let t0 = inkvec_core::clock::Instant::now();
    let pre = Prefix::new(&poly.points, &poly.sigma);
    let sol = solve_open(
        &poly.points,
        &poly.sigma,
        tan,
        &pre,
        cfg,
        joins_at_ends,
        lim,
    );
    let t1 = t0.elapsed();
    let path = refine(poly, tan, &pre, &sol, cfg);
    if !lim.is_free() && inkvec_core::env::flag("INKVEC_TIMING") {
        eprintln!(
            "  [t]   capped fit n={} span={} forced={} segs={}: solve {:.1} ms, refine {:.1} ms",
            poly.len(),
            lim.max_span,
            lim.forced.len(),
            sol.vertices.len().saturating_sub(1),
            t1.as_secs_f64() * 1e3,
            (t0.elapsed() - t1).as_secs_f64() * 1e3
        );
    }
    (sol, path)
}

// --- closed loops -----------------------------------------------------------------

/// Open a closed polyline at `cut`, duplicating the cut vertex at the end, with the
/// wrapped tangent estimates re-indexed to match.
///
/// The result has `n + 1` points: index `k` is original index `(cut + k) mod n`.
fn open_at(poly: &Polyline, tan: &Tangents, cut: usize) -> (Polyline, Tangents) {
    let n = poly.len();
    let mut points = Vec::with_capacity(n + 1);
    let mut sigma = Vec::with_capacity(n + 1);
    let mut incoming = Vec::with_capacity(n + 1);
    let mut outgoing = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let i = (cut + k) % n;
        points.push(poly.points[i]);
        sigma.push(poly.sigma[i]);
        incoming.push(tan.incoming[i]);
        outgoing.push(tan.outgoing[i]);
    }
    (
        // Marked closed so vertex adjustment treats the cut as a join.
        Polyline::new(points, sigma, true),
        Tangents { incoming, outgoing },
    )
}

/// Closed loops: cut, solve the open problem, and try once more from a better cut.
///
/// The true optimum is a minimum-cost *cycle*; fixing a cut vertex is an approximation
/// that can cost one segment when the cut lands mid-curve (a rounded rectangle cut in
/// the middle of a fillet needs an extra cubic for that fillet). Two mitigations, both
/// heuristic: the first cut is placed at the sharpest corner when there is one, and
/// otherwise at the point farthest from the centroid; then the program is run again
/// from the chosen vertex farthest from that cut — a vertex of a near-optimal solution
/// is a far better cut than an arbitrary point — and the cheaper result is kept.
/// Potrace solves the cyclic problem exactly; that remains future work.
///
/// The cut vertex itself is charged its [`vertex_cost`], which the opened program cannot
/// see. Returned vertex indices refer to `poly` (the cut appears at both ends).
///
/// With forced vertices in `lim` there is no heuristic: the loop is cut at the first forced
/// vertex, which every admissible solution has, so the opened program's optimum is the
/// cycle's, and it is solved once ([`optimal_multimodel_forced`]). The other forced
/// vertices become indices of the opened polyline, `(f − cut) mod n`.
fn solve_closed(poly: &Polyline, cfg: &FitConfig, lim: &Limits) -> MultimodelFit {
    let n = poly.len();
    let tan = estimate_tangents(poly, cfg);

    let run_limited = |cut: usize, lim: &Limits| -> MultimodelFit {
        let (opened, otan) = open_at(poly, &tan, cut);
        let (sol, path) = solve_and_refine(&opened, &otan, cfg, true, lim);
        MultimodelFit {
            path,
            vertices: sol.vertices.iter().map(|&i| (cut + i) % n).collect(),
            kinds: sol.kinds,
            cost: sol.cost + vertex_cost(&tan, cut, cfg),
        }
    };
    if let Some(&cut) = lim.forced.first() {
        // Opened index of original `f` is `(f + n − cut) mod n`; the cut itself is 0 (and n).
        let mut forced: Vec<usize> = lim
            .forced
            .iter()
            .map(|&f| (f + n - cut) % n)
            .filter(|&f| f > 0)
            .collect();
        forced.sort_unstable();
        let opened = Limits {
            max_span: lim.max_span,
            forced,
        };
        return run_limited(cut, &opened);
    }

    // `total_cmp` orders these angles (in [0, π], never negative zero) and distances
    // exactly as `partial_cmp` does, and gives NaN an order instead of a panic.
    let sharpest = (0..n)
        .max_by(|&a, &b| {
            turn_angle(tan.incoming[a], tan.outgoing[a])
                .total_cmp(&turn_angle(tan.incoming[b], tan.outgoing[b]))
        })
        .unwrap_or(0);
    let cut1 = if turn_angle(tan.incoming[sharpest], tan.outgoing[sharpest]) >= g1_break_radians() {
        sharpest
    } else {
        let cx = poly.points.iter().map(|p| p.x).sum::<f64>() / n as f64;
        let cy = poly.points.iter().map(|p| p.y).sum::<f64>() / n as f64;
        let c = Point::new(cx, cy);
        (0..n)
            .max_by(|&a, &b| poly.points[a].dist(c).total_cmp(&poly.points[b].dist(c)))
            .unwrap_or(0)
    };

    let run = |cut: usize| -> MultimodelFit { run_limited(cut, lim) };

    let first = run(cut1);
    let circ = |a: usize, b: usize| -> usize {
        let d = (a + n - b) % n;
        d.min(n - d)
    };
    let cut2 = first
        .vertices
        .iter()
        .copied()
        .max_by_key(|&v| circ(v, cut1))
        .unwrap_or(cut1);
    if cut2 == cut1 {
        return first;
    }
    let second = run(cut2);
    if second.cost < first.cost {
        second
    } else {
        first
    }
}

// --- evaluation -------------------------------------------------------------------

/// Weighted chi-squared of a fitted path against the measured points, by exact nearest
/// distance to each segment (kurbo's `nearest`), taking the closest segment per point.
///
/// This is the evaluator used to compare fitters. It is deliberately not the sampled
/// distance of `curves::chi2`, whose 0.25px sample spacing puts a floor of roughly two
/// units of chi-squared per point at `sigma = 0.05` — larger than the residual of a good
/// fit, and enough to drown the comparison. The closest segment is found through the
/// segments' bounding boxes ([`crate::nearest`]), with the same value a scan of every
/// segment gives.
pub fn path_chi2(poly: &Polyline, path: &FittedPath) -> f64 {
    let Some(segs) = PathPieces::new(path) else {
        return f64::INFINITY;
    };
    poly.points
        .iter()
        .zip(&poly.sigma)
        .map(|(p, sg)| segs.dist2(*p) / (sg * sg))
        .sum()
}

/// Largest distance (px) from any measured point to the path, by the same exact nearest
/// distance as [`path_chi2`]. Infinite for a path with no segments.
pub fn path_max_deviation(poly: &Polyline, path: &FittedPath) -> f64 {
    let Some(segs) = PathPieces::new(path) else {
        return f64::INFINITY;
    };
    poly.points
        .iter()
        .map(|p| segs.dist2(*p).sqrt())
        .fold(0.0, f64::max)
}

/// The MDL objective of a fitted path: `0.5·chi² + λ·params`, parameters counted per
/// segment as the dynamic program counts them (the start point is not charged).
pub fn path_cost(poly: &Polyline, path: &FittedPath, cfg: &FitConfig) -> f64 {
    let params: f64 = path.segments.iter().map(|s| s.params()).sum();
    0.5 * path_chi2(poly, path) + cfg.lambda * params
}

#[cfg(test)]
mod tests;
