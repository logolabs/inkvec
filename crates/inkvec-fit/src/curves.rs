//! Cubic Bézier fitting, via `kurbo` (DESIGN.md S4, §2.6).
//!
//! The line-only alphabet has a hard floor that no amount of segmentation quality can
//! lift. A circle approximated by chords within tolerance `e` needs about
//! `pi / sqrt(e / 2r)` segments — 36 of them for a 46px radius at 0.1px — while four
//! cubics track the same circle to about 0.02% error. The segmentation was already
//! optimal; it was optimal over the wrong alphabet.
//!
//! The fitter adapts Kurbo's optimal subdivision. It compares curves by an approximate
//! Fréchet distance and solves for the G1 control arms with a quartic. Inkvec uses fixed
//! elementary math for the adjustment so that Cargo's Kurbo features cannot switch it
//! to a different system library.
//!
//! What we supply is the *source curve*: the measured boundary, parametrized by arc
//! length, with corners already removed by splitting. Corners are handled here rather
//! than through kurbo's cusp callback because we have better information than curve
//! geometry alone — the line dynamic program has already decided, under the MDL
//! objective, where the corners are.
//!
//! # What else lives here
//!
//! This file is also the crate's shared geometry vocabulary, used by every later stage
//! and by `inkvec-trace`, `inkvec-cli` and `inkvec-svgmin`:
//!
//! - [`Segment`], the emitted alphabet (line, cubic, SVG arc), and its parameter price;
//! - evaluation: [`bernstein`], [`eval_cubic`], [`cubic_tangent`], the SVG
//!   endpoint-to-centre arc conversion ([`arc_ellipse_center`], [`arc_center`]) and
//!   [`cubic_self_intersects`];
//! - scoring a fitted run against measured points by dense sampling ([`chi2`],
//!   [`max_deviation`]), which is what [`crate::fit_path`] ranks candidates with.
//!
//! All coordinates are in pixels; angles are in radians.

use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};
use kurbo::{BezPath, CurveFitSample, ParamCurveFit, PathEl, Point as KPoint, Vec2 as KVec2};

use crate::kurbo_math::{fit_to_bezpath, fit_to_bezpath_opt};

/// A measured polyline presented to kurbo as a smooth source curve.
///
/// Parametrized by normalized arc length so that sampling is uniform in space rather than
/// in vertex index — vertex spacing along a traced boundary is irregular, and an
/// index-based parametrization would make the fit chase the sampling instead of the shape.
struct PolylineCurve<'a> {
    pts: &'a [Point],
    /// Cumulative arc length at each vertex; `cum[n-1]` is the total.
    cum: Vec<f64>,
}

impl<'a> PolylineCurve<'a> {
    /// Wrap `pts` (px), precomputing cumulative arc length. `None` for fewer than two
    /// points or a total length of (numerically) zero, which have no parametrization.
    fn new(pts: &'a [Point]) -> Option<Self> {
        if pts.len() < 2 {
            return None;
        }
        let mut cum = Vec::with_capacity(pts.len());
        let mut acc = 0.0;
        cum.push(0.0);
        for k in 1..pts.len() {
            acc += pts[k].dist(pts[k - 1]);
            cum.push(acc);
        }
        if acc <= 1e-12 {
            return None;
        }
        Some(Self { pts, cum })
    }

    /// Total arc length of the polyline, in px.
    fn total(&self) -> f64 {
        *self.cum.last().unwrap_or(&0.0)
    }

    /// Position at normalized arc length `t`, by linear interpolation.
    ///
    /// `t` is clamped to `[0, 1]` and scaled to a length `s = t·L`. A binary search finds
    /// the edge `lo..hi` with `cum[lo] ≤ s < cum[hi]`, and the point is
    /// `p_lo + u·(p_hi − p_lo)` with `u = (s − cum[lo]) / (cum[hi] − cum[lo])`. A
    /// zero-length edge is guarded by a 1e-12 floor on its length.
    fn pos(&self, t: f64) -> KPoint {
        let s = t.clamp(0.0, 1.0) * self.total();
        let mut lo = 0usize;
        let mut hi = self.cum.len() - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.cum[mid] <= s {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let seg_len = (self.cum[hi] - self.cum[lo]).max(1e-12);
        let u = ((s - self.cum[lo]) / seg_len).clamp(0.0, 1.0);
        let (a, b) = (self.pts[lo], self.pts[hi]);
        KPoint::new(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u)
    }

    /// Position and unit tangent at normalized arc length `t`.
    ///
    /// The tangent is a **central difference over a window**, not the direction of the
    /// containing segment. That distinction turned out to matter enormously. A polyline's
    /// tangent is discontinuous at every single vertex, so a fitter that samples tangents
    /// sees a curve composed entirely of corners and subdivides at each — measured effect,
    /// 92 cubics for a circle that four describe, and no tolerance setting changed it
    /// because the subdivision was driven by apparent corners rather than by error.
    ///
    /// Smoothing only the tangent leaves position exact, so the fit still passes through
    /// the measurements; it just stops treating sampling artefacts as shape.
    ///
    /// The difference is taken between `pos(t − 1e-4)` and `pos(t + 1e-4)` (clamped to the
    /// ends), and normalised; where both land on the same point the x axis is returned.
    fn at(&self, t: f64) -> (KPoint, KVec2) {
        let p = self.pos(t);
        let e = 1e-4;
        let (a, b) = (self.pos((t - e).max(0.0)), self.pos((t + e).min(1.0)));
        let d = KVec2::new(b.x - a.x, b.y - a.y);
        let n = d.hypot2().sqrt();
        if n < 1e-12 {
            return (p, KVec2::new(1.0, 0.0));
        }
        (p, d / n)
    }
}

impl ParamCurveFit for PolylineCurve<'_> {
    fn sample_pt_tangent(&self, t: f64, _sign: f64) -> CurveFitSample {
        let (p, tan) = self.at(t);
        CurveFitSample { p, tangent: tan }
    }

    fn sample_pt_deriv(&self, t: f64) -> (KPoint, KVec2) {
        let (p, tan) = self.at(t);
        // Arc-length parametrization: speed is constant and equal to the total length.
        (p, tan * self.total())
    }

    fn break_cusp(&self, _range: std::ops::Range<f64>) -> Option<f64> {
        // Corners are split before we get here, using the MDL segmentation rather than
        // local curve geometry — a better-informed decision than this callback can make.
        None
    }
}

/// A fitted span of the boundary: straight, one or more cubics, or a circular arc.
#[derive(Debug, Clone)]
pub enum Segment {
    /// A straight line to this endpoint.
    Line(Point),
    /// Control points and endpoint of a cubic.
    Cubic(Point, Point, Point),
    /// An arc in SVG `A` endpoint parametrization: `A rx ry phi large_arc sweep x y`.
    ///
    /// The centre is not stored; it is recovered from the two endpoints, the radii, the
    /// rotation and the flags exactly as an SVG renderer does it (see [`arc_center`]).
    /// `sweep` is true when the arc runs in the direction of increasing angle in the raw
    /// coordinate system, i.e. clockwise on a y-down screen — SVG's `sweep-flag = 1`.
    ///
    /// `rx == ry` with `phi == 0` is a circular arc, which is what
    /// [`Segment::circular_arc`] builds and what most of the tracer emits.
    Arc {
        /// Radius along the ellipse's own x-axis.
        rx: f64,
        /// Radius along the ellipse's own y-axis.
        ry: f64,
        /// Rotation of the ellipse's x-axis, in radians.
        phi: f64,
        /// SVG's `large-arc-flag`: true when the arc sweeps the larger of the two
        /// possible angles between the endpoints.
        large_arc: bool,
        /// SVG's `sweep-flag`: true when the arc runs in the direction of increasing
        /// angle in the raw coordinate system.
        sweep: bool,
        /// Endpoint of the arc.
        end: Point,
    },
}

/// Parameters charged for a circular arc by default.
///
/// SVG writes seven numbers (`rx ry rotation large-arc sweep x y`), but for a *circular*
/// arc `rx == ry` and the rotation is meaningless, so the document carries one radius,
/// two one-bit flags and an endpoint. We charge the flags a full parameter each — they
/// are a choice the designer has to make when editing — which gives 1 + 2 + 2 = 5. It is
/// deliberately not 3 (radius + endpoint): a description length that ignored the flags
/// would let an arc undercut a cubic on every short run where the two are
/// indistinguishable, which is not the compactness the objective is meant to reward.
///
/// The price in force is [`crate::cost::arc_params`]: this one, or [`PARAMS_ARC_WRITTEN`]
/// under the experimental written-arcs prices.
pub const PARAMS_ARC: f64 = 5.0;

/// Parameters charged for a circular arc under the experimental written-arcs prices
/// ([`crate::cost::CostModel::with_written_arcs`], which no product setting selects): the seven numbers the emitter writes
/// for it (`A rx,ry rot large,sweep x,y`) and the benchmark counts
/// (`bench/inkvec_bench/svgmodel.py`), so the fit and the document agree on what an arc
/// costs. At [`PARAMS_ARC`]'s five an arc undercuts a six-number cubic on every span both
/// fit, where the document charges it one more.
///
/// Not from the literature: a price-consistency fix. See also Maier, Janda & Schindler
/// (2012), "Minimum description length arc spline approximation of digital curves",
/// *ICIP 2012* 1869-1872, doi:10.1109/icip.2012.6467248, whose arc-spline description
/// length counts what an arc's encoding needs rather than its geometric degrees of freedom.
///
/// Measured on the 246-icon gate set (2026-10-04, with `crate::candidates::turn::CAP_TURN_DEGREES`
/// and the parameter price `λ` scaled 0.8, against the default prices): parameter ratio
/// -4.1 % at 128 px, -1.4 % at 512 px and 512 px opaque; dE00 -1.5 %, -0.5 %, +0.8 %, none
/// of them resolvable; arcs written per icon 15 -> 7.4. At `λ` unscaled the ratio gain is
/// -5.9 / -3.0 / -2.9 % but dE00 rises 4.1 / 1.7 / 1.7 %. Not adopted, for three reasons: single
/// drawings lose where art touches the frame (the points along the image edge carry little
/// weight, so one long cubic over a corner and its side wins: twemoji/1f7eb at 512 px
/// opaque, dE00 0.003 -> 0.197), and the gate's turning axis reads an arc's radii and flags
/// as anchors and scores every arc swapped for a cubic as +20-37 % turning, where the drawn
/// curves' own turning moves -0.04 % (see `docs/algorithm/11-fitting.md`). On the held-out
/// set (held_a, 128 px) it cost dE00 +2.2 % for -4.6 % ratio, so it was withdrawn as an
/// option and is kept only as this cost model.
pub const PARAMS_ARC_WRITTEN: f64 = 7.0;

/// Parameters charged for an elliptical arc.
///
/// The document carries all seven numbers SVG writes: two radii, a rotation, two flags
/// and an endpoint. One more than a cubic, so an ellipse has to be a materially better
/// description of its span, not merely an equal one.
pub const PARAMS_ELLIPTICAL_ARC: f64 = 7.0;

impl Segment {
    /// A circular arc: equal radii, no rotation.
    pub fn circular_arc(radius: f64, large_arc: bool, sweep: bool, end: Point) -> Segment {
        Segment::Arc {
            rx: radius,
            ry: radius,
            phi: 0.0,
            large_arc,
            sweep,
            end,
        }
    }

    /// Whether this arc is a circle's (equal radii, no rotation). True for everything
    /// else, which has no radii to compare.
    pub fn is_circular(&self) -> bool {
        match *self {
            Segment::Arc { rx, ry, phi, .. } => {
                (rx - ry).abs() <= 1e-9 * rx.abs().max(1.0) && phi == 0.0
            }
            _ => true,
        }
    }

    /// The endpoint this segment ends at.
    pub fn end(&self) -> Point {
        match self {
            Segment::Line(p) => *p,
            Segment::Cubic(_, _, p) => *p,
            Segment::Arc { end, .. } => *end,
        }
    }

    /// Numeric parameters this segment adds to the document.
    ///
    /// Every arm reads the constant that names the count rather than restating it. A line
    /// really is two numbers and a cubic really is six, so literals here would be correct
    /// today and silently stale the moment either constant moved -- and this function and
    /// `merge::params_of`, which does reference them, would then disagree about the
    /// price of the same segment.
    pub fn params(&self) -> f64 {
        match self {
            Segment::Line(_) => crate::PARAMS_LINE,
            Segment::Cubic(..) => crate::multimodel::params_cubic(),
            Segment::Arc { .. } => {
                if self.is_circular() {
                    crate::cost::arc_params()
                } else {
                    PARAMS_ELLIPTICAL_ARC
                }
            }
        }
    }
}

/// Cubic Bernstein basis at `t`: `[(1−t)³, 3(1−t)²t, 3(1−t)t², t³]`.
///
/// The four weights sum to 1 for every `t`; on `[0, 1]` they are all non-negative, which
/// is why a cubic stays inside the convex hull of its control points. `t` outside
/// `[0, 1]` is not clamped.
#[inline]
pub fn bernstein(t: f64) -> [f64; 4] {
    let u = 1.0 - t;
    [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t]
}

/// A cubic Bezier at `t`: `B(t) = Σ_k b_k(t)·p_k` with `b_k` the [`bernstein`] weights,
/// `p[0]` the start, `p[1]`, `p[2]` the control points and `p[3]` the end.
///
/// One copy, because three modules had grown their own and a curve evaluated two
/// different ways is two different curves once the results are compared bit for bit.
#[inline]
pub fn eval_cubic(p: [Point; 4], t: f64) -> Point {
    let b = bernstein(t);
    Point::new(
        b[0] * p[0].x + b[1] * p[1].x + b[2] * p[2].x + b[3] * p[3].x,
        b[0] * p[0].y + b[1] * p[1].y + b[2] * p[2].y + b[3] * p[3].y,
    )
}

/// The derivative of a cubic Bezier at `t`: a tangent, unnormalised.
///
/// `B'(t) = 3(1−t)²·(p1 − p0) + 6(1−t)t·(p2 − p1) + 3t²·(p3 − p2)`, in px per unit of
/// `t`. It is zero at an end whose control point coincides with that end, so a caller
/// that needs a direction there must handle the zero vector.
///
/// `merge::cubic_tangent_at` computes the same quantity but factors the 3 out, which is
/// a different rounding, so it is deliberately not folded in here.
#[inline]
pub fn cubic_tangent(p: [Point; 4], t: f64) -> Vec2 {
    let u = 1.0 - t;
    let (w0, w1, w2) = (3.0 * u * u, 6.0 * u * t, 3.0 * t * t);
    Vec2 {
        x: w0 * (p[1].x - p[0].x) + w1 * (p[2].x - p[1].x) + w2 * (p[3].x - p[2].x),
        y: w0 * (p[1].y - p[0].y) + w1 * (p[2].y - p[1].y) + w2 * (p[3].y - p[2].y),
    }
}

/// Does this cubic cross itself somewhere strictly inside its own span?
///
/// A loop is nearly invisible to a fidelity objective — the curve still passes through
/// every measured point, the rendered pixels barely change — and it is a genuine defect
/// in the thing we are actually producing: dragging a control point on a looped cubic in
/// an editor does not do what anyone expects. Measured over 180 real emoji, 53 of them
/// (29%) contained at least one self-intersecting ring, against VTracer's 10 (5.6%), so
/// this is not a rare pathology to be caught by a fallback but a systematic one to be
/// excluded by construction.
///
/// The test is exact and closed form. Writing the curve in the power basis
/// `B(t) = a t³ + b t² + c t + d`, a crossing needs `B(t) = B(s)` with `t != s`, and the
/// difference factors:
///
/// ```text
///     B(t) - B(s) = (t - s) · [ a(t² + ts + s²) + b(t + s) + c ]
/// ```
///
/// With `u = t + s` and `v = ts`, the bracket is `a(u² - v) + b·u + c`. Substituting
/// `w = u² - v` makes the two coordinate equations **linear** in `(w, u)`, so one 2x2
/// solve gives both; `t` and `s` are then the roots of `z² - u·z + v`. No iteration, no
/// tolerance on a subdivision depth.
///
/// A degenerate system (the linear part is singular) means the cubic has degenerated
/// towards a conic or a line, neither of which crosses itself, so it is reported as
/// clean.
pub fn cubic_self_intersects(p0: Point, p1: Point, p2: Point, p3: Point) -> bool {
    // Power basis.
    let ax = -p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x;
    let ay = -p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y;
    let bx = 3.0 * (p0.x - 2.0 * p1.x + p2.x);
    let by = 3.0 * (p0.y - 2.0 * p1.y + p2.y);
    let cx = 3.0 * (p1.x - p0.x);
    let cy = 3.0 * (p1.y - p0.y);

    // [ax bx][w]   [-cx]
    // [ay by][u] = [-cy]
    let det = ax * by - ay * bx;
    if det.abs() < 1e-12 {
        return false;
    }
    let w = (-cx * by + cy * bx) / det;
    let u = (ax * -cy - ay * -cx) / det;
    let v = u * u - w;

    // t and s are roots of z² - u z + v.
    let disc = u * u - 4.0 * v;
    if disc <= 0.0 {
        return false;
    }
    let r = disc.sqrt();
    let (t, sroot) = (0.5 * (u - r), 0.5 * (u + r));
    // Strictly inside, and distinct. An endpoint touching is a closed loop, not a defect.
    const EPS: f64 = 1e-9;
    t > EPS && t < 1.0 - EPS && sroot > EPS && sroot < 1.0 - EPS && (sroot - t).abs() > EPS
}

/// Centre parametrization of an SVG arc.
///
/// This is the endpoint-to-centre conversion of the SVG specification (appendix F.6.5).
/// When the chord does not fit inside the ellipse the radii are scaled up together, as
/// the specification requires — so a slightly perturbed endpoint yields a slightly
/// different ellipse rather than an invalid one. The radii returned are the ones actually
/// drawn.
///
/// A point of the arc at parameter `t` is
/// `centre + R(phi) · (rx cos t, ry sin t)`, and `delta` is signed: positive for
/// `sweep_flag = true`.
#[derive(Debug, Clone, Copy)]
pub struct ArcFrame {
    /// Centre of the ellipse.
    pub c: Point,
    /// Radius along the ellipse's own x-axis, after scaling to fit the chord.
    pub rx: f64,
    /// Radius along the ellipse's own y-axis, after scaling to fit the chord.
    pub ry: f64,
    /// Rotation of the ellipse's x-axis, in radians.
    pub phi: f64,
    /// Parameter `t` at the arc's start.
    pub theta1: f64,
    /// Signed sweep, in radians; positive for `sweep_flag = true`.
    pub delta: f64,
}

impl ArcFrame {
    /// The point at parameter `t`.
    pub fn at(&self, t: f64) -> Point {
        let (sp, cp) = self.phi.det_sin_cos();
        let (x, y) = (self.rx * t.det_cos(), self.ry * t.det_sin());
        Point::new(self.c.x + cp * x - sp * y, self.c.y + sp * x + cp * y)
    }

    /// A length that bounds the arc from above, for choosing a sample count.
    pub fn span(&self) -> f64 {
        (self.rx.abs().max(self.ry.abs()) * self.delta).abs()
    }
}

/// Endpoint-to-centre conversion of an SVG arc (elliptical case). See [`ArcFrame`].
///
/// The steps of SVG appendix F.6.5, with `R(φ)` the rotation by `phi`:
///
/// 1. Express the half-chord in the ellipse's own frame:
///    `(x1', y1') = R(−φ)·(start − end)/2`.
/// 2. If `Λ = x1'²/rx² + y1'²/ry² > 1` the ellipse is too small to span the chord, and
///    both radii are scaled by `√Λ` (F.6.6).
/// 3. The centre in that frame is
///    `c' = ±√((rx²ry² − rx²y1'² − ry²x1'²) / (rx²y1'² + ry²x1'²)) · (rx·y1'/ry, −ry·x1'/rx)`,
///    with the sign negative when `large_arc == sweep`; the radicand is clamped at 0.
/// 4. `c = R(φ)·c' + (start + end)/2`.
/// 5. `theta1` is the angle of `((x1' − cx')/rx, (y1' − cy')/ry)`, and `delta` the angle
///    to `((−x1' − cx')/rx, (−y1' − cy')/ry)`, wrapped into `(−2π, 0]` for `sweep = false`
///    and `[0, 2π)` for `sweep = true`.
///
/// Inputs in px and radians; negative radii are taken by absolute value. Coincident
/// endpoints or a zero radius give a frame with `delta = 0`, which samples to nothing:
/// SVG draws no arc in that case either.
pub fn arc_ellipse_center(
    start: Point,
    rx: f64,
    ry: f64,
    phi: f64,
    large_arc: bool,
    sweep: bool,
    end: Point,
) -> ArcFrame {
    let (rx, ry) = (rx.abs(), ry.abs());
    let mid = Point::new((start.x + end.x) * 0.5, (start.y + end.y) * 0.5);
    let hx = (start.x - end.x) * 0.5;
    let hy = (start.y - end.y) * 0.5;
    if hx * hx + hy * hy <= 1e-24 || rx <= 1e-12 || ry <= 1e-12 {
        // Degenerate: coincident endpoints, or no ellipse at all. SVG omits the arc; we
        // return a zero-sweep frame at the start so sampling produces nothing surprising.
        return ArcFrame {
            c: Point::new(start.x - rx, start.y),
            rx,
            ry,
            phi,
            theta1: 0.0,
            delta: 0.0,
        };
    }
    let ArcCentre {
        c,
        rx,
        ry,
        x1,
        y1,
        cxp,
        cyp,
    } = arc_centre(mid, hx, hy, rx, ry, phi, large_arc, sweep);
    let v1 = Vec2 {
        x: (x1 - cxp) / rx,
        y: (y1 - cyp) / ry,
    };
    let v2 = Vec2 {
        x: (-x1 - cxp) / rx,
        y: (-y1 - cyp) / ry,
    };
    let theta1 = v1.y.det_atan2(v1.x);
    let mut delta = v2.y.det_atan2(v2.x) - theta1;
    if !sweep && delta > 0.0 {
        delta -= std::f64::consts::TAU;
    } else if sweep && delta < 0.0 {
        delta += std::f64::consts::TAU;
    }
    ArcFrame {
        c,
        rx,
        ry,
        phi,
        theta1,
        delta,
    }
}

/// What [`arc_ellipse_center`] finds before its angles: the centre, the radii as drawn,
/// the half-chord `(x1, y1)` and the centre `(cxp, cyp)` in the ellipse's own frame.
struct ArcCentre {
    c: Point,
    rx: f64,
    ry: f64,
    x1: f64,
    y1: f64,
    cxp: f64,
    cyp: f64,
}

/// The centre of the SVG arc of radii `rx`, `ry` (non-negative, not degenerate), rotation
/// `phi` and flags whose chord has midpoint `mid` and half-vector `(hx, hy)` from end to
/// start: [`arc_ellipse_center`]'s own arithmetic, in its order.
#[allow(clippy::too_many_arguments)]
#[inline]
fn arc_centre(
    mid: Point,
    hx: f64,
    hy: f64,
    mut rx: f64,
    mut ry: f64,
    phi: f64,
    large_arc: bool,
    sweep: bool,
) -> ArcCentre {
    let (sp, cp) = phi.det_sin_cos();
    // The half-chord in the ellipse's own frame.
    let x1 = cp * hx + sp * hy;
    let y1 = -sp * hx + cp * hy;
    let lambda = (x1 * x1) / (rx * rx) + (y1 * y1) / (ry * ry);
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }
    let num = (rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1).max(0.0);
    let den = rx * rx * y1 * y1 + ry * ry * x1 * x1;
    let mut coef = if den > 0.0 { (num / den).sqrt() } else { 0.0 };
    if large_arc == sweep {
        coef = -coef;
    }
    let cxp = coef * rx * y1 / ry;
    let cyp = -coef * ry * x1 / rx;
    let c = Point::new(cp * cxp - sp * cyp + mid.x, sp * cxp + cp * cyp + mid.y);
    ArcCentre {
        c,
        rx,
        ry,
        x1,
        y1,
        cxp,
        cyp,
    }
}

/// [`arc_center`]'s centre and drawn radius alone, the same bits, without the two
/// `atan2` its angles cost: for the circular-arc candidate, which reads only these.
pub(crate) fn arc_center_and_radius(
    start: Point,
    radius: f64,
    large_arc: bool,
    sweep: bool,
    end: Point,
) -> (Point, f64) {
    let r = radius.abs();
    let mid = Point::new((start.x + end.x) * 0.5, (start.y + end.y) * 0.5);
    let hx = (start.x - end.x) * 0.5;
    let hy = (start.y - end.y) * 0.5;
    if hx * hx + hy * hy <= 1e-24 || r <= 1e-12 {
        return (Point::new(start.x - r, start.y), r);
    }
    let f = arc_centre(mid, hx, hy, r, r, 0.0, large_arc, sweep);
    (f.c, f.rx)
}

/// The circular case: `(centre, radius, start_angle, sweep)`.
///
/// The radius returned is the one drawn, which exceeds `radius` when the chord is longer
/// than a diameter (see [`arc_ellipse_center`]). Angles in radians, `sweep` signed as
/// [`ArcFrame::delta`].
pub fn arc_center(
    start: Point,
    radius: f64,
    large_arc: bool,
    sweep: bool,
    end: Point,
) -> (Point, f64, f64, f64) {
    let f = arc_ellipse_center(start, radius, radius, 0.0, large_arc, sweep, end);
    (f.c, f.rx, f.theta1, f.delta)
}

/// Fit cubics to a run of measured points, at a tolerance derived from their uncertainty.
///
/// Returns `None` when the run is too short or degenerate to fit, in which case the
/// caller should keep the straight segmentation.
///
/// `accuracy` is kurbo's error tolerance, in px (floored at 1e-4). Uses the optimal
/// subdivision; see [`fit_cubics_with`].
pub fn fit_cubics(pts: &[Point], accuracy: f64) -> Option<Vec<Segment>> {
    fit_cubics_with(pts, accuracy, true)
}

/// Low-pass the measured boundary before fitting.
///
/// kurbo fits its source faithfully, and our source is a measurement carrying about
/// 0.05px of extraction wobble. Faithfulness to noise is the whole problem: asked for
/// tight accuracy the fitter tracks every wiggle and returns dozens of cubics, and the
/// only way to make it return four is to loosen the tolerance so far that the four are
/// placed badly. Measured on a 45px circle, a four-cubic fit obtained that way deviated
/// 0.65px where the theoretical four-cubic approximation of a circle deviates 0.012px.
///
/// Neither end of that trade is the answer, because the trade itself is an artefact. The
/// noise is not signal, so it should be removed from the *source* rather than tolerated
/// in the *fit*. Levien notes this case explicitly as unexplored, observing that the
/// method was never validated on noisy input.
///
/// The window is bounded by what it costs: smoothing over an arc `s` on a curve of radius
/// `r` pulls the curve inward by about `s^2 / 8r`, so a window is only safe while that
/// bias stays below the measurement uncertainty it is removing. Chi-squared is always
/// evaluated against the *original* points, so a window that oversmooths is rejected by
/// the objective rather than quietly accepted.
///
/// The filter is Savitzky–Golay of order 2: for each point `k`, fit
/// `p(t) = a + b·t + c·t²` by least squares to the `2h + 1` points at index offsets
/// `t = −h..h` and keep `a = p(0)`. On a symmetric window the odd moments vanish, and
///
/// ```text
///     a = (Σp · S4 − Σp·t² · S2) / (S0·S4 − S2²),     S_m = Σ_t t^m
/// ```
///
/// per coordinate. The offsets are vertex indices, not arc length, so the filter assumes
/// roughly even spacing, which traced boundaries have. A closed run wraps; an open one
/// repeats its end points. `half_window` 0, or a run shorter than `2h + 3`, is returned
/// unchanged.
fn smooth(pts: &[Point], half_window: usize, closed: bool) -> Vec<Point> {
    let n = pts.len();
    let h = half_window as i64;
    if half_window == 0 || n < 2 * half_window + 3 {
        return pts.to_vec();
    }

    // Savitzky-Golay: fit a local quadratic and evaluate it at the centre, rather than
    // averaging the window.
    //
    // A moving average is the obvious choice and the wrong one. Averaging a curve pulls
    // it toward its chord, shrinking a circle of radius `r` by about `s^2 / 8r` over a
    // window of arc `s` — 0.13px for a nine-point window on a 46px circle, which is
    // larger than the 0.05px noise being removed. The fit then inherits a bias it cannot
    // undo, and the objective correctly rejects it: a four-cubic circle came out 17 times
    // worse than the theoretical four-cubic approximation, so lines kept winning.
    //
    // A quadratic reproduces constant curvature exactly, so it removes the noise and
    // leaves the shape where it was.
    (0..n)
        .map(|k| {
            let idx = |d: i64| -> Point {
                let i = k as i64 + d;
                let i = if closed {
                    i.rem_euclid(n as i64)
                } else {
                    i.clamp(0, n as i64 - 1)
                };
                pts[i as usize]
            };
            // Least squares for a + b*t + c*t^2 with t = offset, evaluated at t = 0,
            // which reduces to a weighted combination of the window's moments.
            let mut s0 = 0.0;
            let mut s2 = 0.0;
            let mut s4 = 0.0;
            let (mut sx, mut sx2, mut sy, mut sy2) = (0.0, 0.0, 0.0, 0.0);
            for d in -h..=h {
                let t = d as f64;
                let (t2, t4) = (t * t, t * t * t * t);
                let p = idx(d);
                s0 += 1.0;
                s2 += t2;
                s4 += t4;
                sx += p.x;
                sx2 += p.x * t2;
                sy += p.y;
                sy2 += p.y * t2;
            }
            // Solve [[s0, s2], [s2, s4]] [a, c]^T = [sum, sum*t^2]^T for `a` (the value
            // at the centre). The odd-power terms decouple and do not affect it.
            let det = s0 * s4 - s2 * s2;
            if det.abs() < 1e-12 {
                return pts[k];
            }
            let ax = (sx * s4 - sx2 * s2) / det;
            let ay = (sy * s4 - sy2 * s2) / det;
            Point::new(ax, ay)
        })
        .collect()
}

/// Fit cubics to a denoised copy of the run.
///
/// `half_window` is the Savitzky–Golay half-width in points (0 = no smoothing),
/// `closed` lets the window wrap, `accuracy` is in px, and `optimal` picks kurbo's
/// fitter as in [`fit_cubics_with`]. The fitted curve interpolates the *smoothed* points,
/// so callers score it against the original ones.
pub fn fit_cubics_smoothed(
    pts: &[Point],
    accuracy: f64,
    half_window: usize,
    closed: bool,
    optimal: bool,
) -> Option<Vec<Segment>> {
    let src = smooth(pts, half_window, closed);
    fit_cubics_with(&src, accuracy, optimal)
}

/// As [`fit_cubics`], choosing between kurbo's two fitters.
///
/// `optimal` uses `fit_to_bezpath_opt`, which searches for subdivision points that
/// equalize error and is near-minimal in segment count — and roughly fifty times slower.
/// The tolerance sweep uses the fast fitter to rank candidates and pays for the optimal
/// one only on the winner.
///
/// kurbo's output is translated element by element: lines stay lines, a quadratic
/// `(p0, a, b)` is degree-elevated to the identical cubic with controls
/// `p0 + ⅔(a − p0)` and `b + ⅔(a − b)`, and move/close elements are dropped (the caller
/// owns the start point). `None` when the source is degenerate or kurbo returns nothing.
pub fn fit_cubics_with(pts: &[Point], accuracy: f64, optimal: bool) -> Option<Vec<Segment>> {
    let curve = PolylineCurve::new(pts)?;
    let acc = accuracy.max(1e-4);
    let path: BezPath = if optimal {
        fit_to_bezpath_opt(&curve, acc)
    } else {
        fit_to_bezpath(&curve, acc)
    };

    let mut out = Vec::new();
    for el in path.elements() {
        match *el {
            PathEl::MoveTo(_) => {}
            PathEl::LineTo(p) => out.push(Segment::Line(Point::new(p.x, p.y))),
            PathEl::CurveTo(a, b, c) => out.push(Segment::Cubic(
                Point::new(a.x, a.y),
                Point::new(b.x, b.y),
                Point::new(c.x, c.y),
            )),
            PathEl::QuadTo(a, b) => {
                // Elevate to cubic so the output alphabet stays uniform.
                let p0 = out.last().map(|s: &Segment| s.end()).unwrap_or(pts[0]);
                out.push(elevate_quad(p0, Point::new(a.x, a.y), Point::new(b.x, b.y)));
            }
            PathEl::ClosePath => {}
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Elevate a quadratic Bezier `(p0, a, b)` to a cubic Bezier segment.
#[inline]
pub(crate) fn elevate_quad(p0: Point, a: Point, b: Point) -> Segment {
    let c1 = Point::new(
        p0.x + 2.0 / 3.0 * (a.x - p0.x),
        p0.y + 2.0 / 3.0 * (a.y - p0.y),
    );
    let c2 = Point::new(b.x + 2.0 / 3.0 * (a.x - b.x), b.y + 2.0 / 3.0 * (a.y - b.y));
    Segment::Cubic(c1, c2, b)
}

/// Densely sample a fitted run, at roughly uniform spacing in *space*.
///
/// Spacing has to follow arc length rather than a fixed count per segment. A fixed count
/// gives a long cubic coarse samples — a quarter-circle of a 46px radius sampled 24 times
/// lands them 3px apart — so nearest-sample distance acquires an error floor of about
/// half that. The floor then scales with segment length, which silently penalises exactly
/// the long segments the fit is trying to find: measured effect, the objective preferring
/// 68 cubics for a circle over 4, because the 4 looked inaccurate when they were not.
///
/// `spacing` is in px. The sample count per segment is `ceil(length / spacing)`, with
/// the length of a cubic bounded from above by its control polygon and that of an arc
/// by `max(rx, ry)·|delta|`; counts are clamped to `[1, 4096]` for lines, `[4, 4096]`
/// for cubics and `[2, 4096]` for arcs. Cubic samples are uniform in the parameter `t`,
/// so only roughly uniform in space. The output starts with `start` and ends exactly on
/// the last segment's endpoint.
pub(crate) fn sample_run(start: Point, segs: &[Segment], spacing: f64) -> Vec<Point> {
    let mut out = Vec::new();
    let mut cur = start;
    out.push(cur);
    for s in segs {
        match *s {
            Segment::Line(p) => {
                let n = ((cur.dist(p) / spacing).ceil() as usize).clamp(1, 4096);
                for i in 1..=n {
                    let t = i as f64 / n as f64;
                    out.push(Point::new(
                        cur.x + (p.x - cur.x) * t,
                        cur.y + (p.y - cur.y) * t,
                    ));
                }
                cur = p;
            }
            Segment::Cubic(a, b, p) => {
                // Control polygon length bounds the arc length from above.
                let approx = cur.dist(a) + a.dist(b) + b.dist(p);
                let n = ((approx / spacing).ceil() as usize).clamp(4, 4096);
                for i in 1..=n {
                    let t = i as f64 / n as f64;
                    let mt = 1.0 - t;
                    let (w0, w1, w2, w3) =
                        (mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t);
                    out.push(Point::new(
                        w0 * cur.x + w1 * a.x + w2 * b.x + w3 * p.x,
                        w0 * cur.y + w1 * a.y + w2 * b.y + w3 * p.y,
                    ));
                }
                cur = p;
            }
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end,
            } => {
                let f = arc_ellipse_center(cur, rx, ry, phi, large_arc, sweep, end);
                let n = ((f.span() / spacing).ceil() as usize).clamp(2, 4096);
                for i in 1..n {
                    out.push(f.at(f.theta1 + f.delta * i as f64 / n as f64));
                }
                // Land exactly on the stored endpoint so joins stay watertight even when
                // the radius had to be scaled to span the chord.
                out.push(end);
                cur = end;
            }
        }
    }
    out
}

/// Distance from `p` to the segment `a -> b`, in px: the distance to the closest point
/// `a + t·(b − a)`, `t = clamp((p − a)·(b − a) / |b − a|², 0, 1)`. A zero-length segment
/// is the point `a`.
fn segment_distance(p: Point, a: Point, b: Point) -> f64 {
    let d = b - a;
    let l2 = d.dot(d);
    if l2 <= 1e-24 {
        return p.dist(a);
    }
    let t = ((p - a).dot(d) / l2).clamp(0.0, 1.0);
    p.dist(Point::new(a.x + d.x * t, a.y + d.y * t))
}

/// Distance from each measured point to the fitted run.
///
/// Both sequences run along the same boundary in the same direction, so the match is
/// monotone: a cursor advances through the samples and only a local window is searched.
/// That makes this linear rather than quadratic, which matters because it is evaluated
/// once per candidate tolerance per run.
///
/// The distance is to the *polyline through the samples*, not to the nearest sample. The
/// nearest-sample distance has a floor of up to half the sample spacing — 0.125px at the
/// 0.25px spacing used here — for a point lying exactly on the curve, which at
/// `sigma = 0.05` is a spurious chi² contribution of about two per point, charged to
/// every line and cubic description alike and to nothing that is scored analytically.
/// Measuring to the chord between adjacent samples removes it: the chord's own error is
/// `s² / 8r`, under 0.001px for any radius above 8px.
fn distances(pts: &[Point], samples: &[Point]) -> Vec<f64> {
    let mut out = Vec::with_capacity(pts.len());
    if samples.is_empty() {
        return vec![f64::INFINITY; pts.len()];
    }
    let m = samples.len();
    let mut cursor = 0usize;
    // Window wide enough to absorb non-uniform vertex spacing without going quadratic.
    let window = (m / 8).clamp(16, 512);

    for (k, p) in pts.iter().enumerate() {
        // Expected position of this point along the run.
        let guess = if pts.len() > 1 {
            (k * (m - 1)) / (pts.len() - 1)
        } else {
            0
        };
        let centre = guess.max(cursor.saturating_sub(window / 2));
        let lo = centre.saturating_sub(window);
        let hi = (centre + window).min(m - 1);
        let mut best = f64::INFINITY;
        let mut best_i = cursor;
        for (i, q) in samples[lo..=hi].iter().enumerate() {
            let d = p.dist(*q);
            if d < best {
                best = d;
                best_i = lo + i;
            }
        }
        cursor = best_i;
        let mut d = best;
        if best_i > 0 {
            d = d.min(segment_distance(*p, samples[best_i - 1], samples[best_i]));
        }
        if best_i + 1 < m {
            d = d.min(segment_distance(*p, samples[best_i], samples[best_i + 1]));
        }
        out.push(d);
    }
    out
}

/// Maximum distance from `pts` to a fitted run, in px.
///
/// The run starts at `start` and is sampled every 0.25 px (see `sample_run` and
/// `distances`). Infinite when there are no segments or fewer than two points, so an
/// empty fit never passes a tolerance test.
pub fn max_deviation(pts: &[Point], start: Point, segs: &[Segment]) -> f64 {
    if segs.is_empty() || pts.len() < 2 {
        return f64::INFINITY;
    }
    let samples = sample_run(start, segs, 0.25);
    distances(pts, &samples)
        .into_iter()
        .fold(0.0f64, |a, b| if b > a { b } else { a })
}

/// Weighted chi-squared of a fitted run against the measured points.
///
/// `χ² = Σ_k (d_k / σ_k)²`, with `d_k` the distance (px) from point `k` to the run
/// sampled every 0.25 px from `start` (see `distances`) and `σ_k` its uncertainty (px),
/// floored at 1e-3 so a zero sigma cannot divide by zero. Points beyond the end of
/// `sigma` are given σ = 0.5. Dimensionless; infinite for an empty run.
///
/// The sampled distance has a small floor of its own; [`crate::multimodel::path_chi2`]
/// is the exact alternative used to compare fitters.
pub fn chi2(pts: &[Point], sigma: &[f64], start: Point, segs: &[Segment]) -> f64 {
    if segs.is_empty() {
        return f64::INFINITY;
    }
    let samples = sample_run(start, segs, 0.25);
    let res: f64 = distances(pts, &samples)
        .into_iter()
        .enumerate()
        .map(|(k, d)| {
            let s = sigma.get(k).copied().unwrap_or(0.5).max(1e-3);
            (d / s) * (d / s)
        })
        .sum();
    #[cfg(debug_assertions)]
    debug_assert!(res >= 0.0, "chi2 must be non-negative: {res}");
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `arc_ellipse_center` as it was before its centre was split out.
    fn arc_ellipse_center_reference(
        start: Point,
        rx: f64,
        ry: f64,
        phi: f64,
        large_arc: bool,
        sweep: bool,
        end: Point,
    ) -> ArcFrame {
        let (mut rx, mut ry) = (rx.abs(), ry.abs());
        let mid = Point::new((start.x + end.x) * 0.5, (start.y + end.y) * 0.5);
        let hx = (start.x - end.x) * 0.5;
        let hy = (start.y - end.y) * 0.5;
        if hx * hx + hy * hy <= 1e-24 || rx <= 1e-12 || ry <= 1e-12 {
            return ArcFrame {
                c: Point::new(start.x - rx, start.y),
                rx,
                ry,
                phi,
                theta1: 0.0,
                delta: 0.0,
            };
        }
        let (sp, cp) = phi.det_sin_cos();
        let x1 = cp * hx + sp * hy;
        let y1 = -sp * hx + cp * hy;
        let lambda = (x1 * x1) / (rx * rx) + (y1 * y1) / (ry * ry);
        if lambda > 1.0 {
            let s = lambda.sqrt();
            rx *= s;
            ry *= s;
        }
        let num = (rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1).max(0.0);
        let den = rx * rx * y1 * y1 + ry * ry * x1 * x1;
        let mut coef = if den > 0.0 { (num / den).sqrt() } else { 0.0 };
        if large_arc == sweep {
            coef = -coef;
        }
        let cxp = coef * rx * y1 / ry;
        let cyp = -coef * ry * x1 / rx;
        let c = Point::new(cp * cxp - sp * cyp + mid.x, sp * cxp + cp * cyp + mid.y);
        let v1 = Vec2 {
            x: (x1 - cxp) / rx,
            y: (y1 - cyp) / ry,
        };
        let v2 = Vec2 {
            x: (-x1 - cxp) / rx,
            y: (-y1 - cyp) / ry,
        };
        let theta1 = v1.y.det_atan2(v1.x);
        let mut delta = v2.y.det_atan2(v2.x) - theta1;
        if !sweep && delta > 0.0 {
            delta -= std::f64::consts::TAU;
        } else if sweep && delta < 0.0 {
            delta += std::f64::consts::TAU;
        }
        ArcFrame {
            c,
            rx,
            ry,
            phi,
            theta1,
            delta,
        }
    }

    /// The split-out centre leaves `arc_ellipse_center` bit for bit as it was, and
    /// `arc_center_and_radius` is `arc_center`'s centre and radius bit for bit: on random
    /// arcs, chords longer than a diameter (the radii grown), negative and zero radii,
    /// coincident ends, every flag.
    #[test]
    fn split_arc_centre_is_bit_for_bit() {
        let mut st = 41u64;
        let mut rnd = || {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (st >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let frame_bits =
            |f: ArcFrame| [f.c.x, f.c.y, f.rx, f.ry, f.phi, f.theta1, f.delta].map(f64::to_bits);
        for case in 0..20_000 {
            let start = Point::new(100.0 * rnd(), 100.0 * rnd());
            let end = match case % 11 {
                0 => start,
                1 => Point::new(start.x + 1e-13, start.y),
                _ => Point::new(100.0 * rnd(), 100.0 * rnd()),
            };
            let r = match case % 7 {
                0 => 0.0,
                1 => -30.0 * rnd().abs(),
                2 => 1e-3 * rnd().abs(),
                _ => 80.0 * rnd().abs(),
            };
            let ry = if case % 3 == 0 { r } else { 60.0 * rnd() };
            let phi = [0.0, -0.0, 3.0 * rnd()][case % 3];
            let (large, sweep) = (case % 2 == 0, case % 4 < 2);
            assert_eq!(
                frame_bits(arc_ellipse_center(start, r, ry, phi, large, sweep, end)),
                frame_bits(arc_ellipse_center_reference(
                    start, r, ry, phi, large, sweep, end
                )),
                "case {case}"
            );
            let (c, rr, _, _) = arc_center(start, r, large, sweep, end);
            let (c2, rr2) = arc_center_and_radius(start, r, large, sweep, end);
            let f = arc_ellipse_center_reference(start, r, r, 0.0, large, sweep, end);
            assert_eq!(
                [c.x, c.y, rr].map(f64::to_bits),
                [f.c.x, f.c.y, f.rx].map(f64::to_bits)
            );
            assert_eq!(
                [c2.x, c2.y, rr2].map(f64::to_bits),
                [f.c.x, f.c.y, f.rx].map(f64::to_bits)
            );
        }
    }

    // Suite C1: PolylineCurve arc-length parametrization and derivative bounds
    #[test]
    fn test_polyline_curve_arclength_and_derivative_bounds() {
        let pts = vec![
            Point::new(0.0, 0.0),
            Point::new(30.0, 40.0),
            Point::new(30.0, 90.0),
        ];
        let curve = PolylineCurve::new(&pts).expect("valid polyline curve");
        assert!((curve.total() - 100.0).abs() < 1e-12);

        let (p_start, tan_start) = curve.at(0.0);
        assert!(p_start.distance(KPoint::new(0.0, 0.0)) < 1e-9);
        assert!((tan_start.hypot() - 1.0).abs() < 1e-9);

        let (p_mid, tan_mid) = curve.at(0.25);
        assert!(p_mid.distance(KPoint::new(15.0, 20.0)) < 1e-9);
        assert!((tan_mid.hypot() - 1.0).abs() < 1e-9);

        let (_, deriv) = curve.sample_pt_deriv(0.25);
        assert!((deriv.hypot() - 100.0).abs() < 1e-9);

        let (p_end, tan_end) = curve.at(1.0);
        assert!(p_end.distance(KPoint::new(30.0, 90.0)) < 1e-9);
        assert!((tan_end.hypot() - 1.0).abs() < 1e-9);

        // Degenerate polylines
        assert!(PolylineCurve::new(&[]).is_none());
        assert!(PolylineCurve::new(&[Point::new(1.0, 1.0)]).is_none());
        assert!(PolylineCurve::new(&[Point::new(1.0, 1.0), Point::new(1.0, 1.0)]).is_none());
    }

    // Suite C2: Segment::is_circular and parameter valuation
    #[test]
    fn test_segment_circular_and_params() {
        let c_arc = Segment::circular_arc(10.0, false, true, Point::new(10.0, 10.0));
        assert!(c_arc.is_circular());
        assert_eq!(c_arc.params(), 5.0);

        let e_arc = Segment::Arc {
            rx: 10.0,
            ry: 10.5,
            phi: 0.0,
            large_arc: false,
            sweep: true,
            end: Point::new(10.0, 10.0),
        };
        assert!(!e_arc.is_circular());
        assert_eq!(e_arc.params(), 7.0);

        let rot_arc = Segment::Arc {
            rx: 10.0,
            ry: 10.0,
            phi: 0.1,
            large_arc: false,
            sweep: true,
            end: Point::new(10.0, 10.0),
        };
        assert!(!rot_arc.is_circular());
        assert_eq!(rot_arc.params(), 7.0);

        let line = Segment::Line(Point::new(5.0, 5.0));
        assert!(line.is_circular());
        assert_eq!(line.params(), crate::PARAMS_LINE);

        let cubic = Segment::Cubic(
            Point::new(1.0, 1.0),
            Point::new(2.0, 2.0),
            Point::new(3.0, 3.0),
        );
        assert!(cubic.is_circular());
        assert_eq!(cubic.params(), crate::multimodel::params_cubic());
    }

    // Suite C3: cubic_tangent exact analytical derivative
    #[test]
    fn test_cubic_tangent_analytical_derivative() {
        let p = [
            Point::new(0.0, 0.0),
            Point::new(10.0, 20.0),
            Point::new(30.0, 40.0),
            Point::new(60.0, 50.0),
        ];
        let t0 = cubic_tangent(p, 0.0);
        assert!((t0.x - 30.0).abs() < 1e-12 && (t0.y - 60.0).abs() < 1e-12);

        let t1 = cubic_tangent(p, 1.0);
        assert!((t1.x - 90.0).abs() < 1e-12 && (t1.y - 30.0).abs() < 1e-12);

        let t_mid = cubic_tangent(p, 0.5);
        assert!((t_mid.x - 60.0).abs() < 1e-12 && (t_mid.y - 52.5).abs() < 1e-12);
    }

    // Suite C4: cubic_self_intersects exact power-basis root bounds
    #[test]
    fn test_cubic_self_intersects_power_basis_roots() {
        // Asymmetric loop with self-intersection
        let p_loop = (
            Point::new(0.0, 0.0),
            Point::new(100.0, 50.0),
            Point::new(-50.0, 50.0),
            Point::new(50.0, 0.0),
        );
        assert!(cubic_self_intersects(
            p_loop.0, p_loop.1, p_loop.2, p_loop.3
        ));

        // Another loop with smaller parameter product v
        let p_loop2 = (
            Point::new(0.0, 0.0),
            Point::new(80.0, 40.0),
            Point::new(-60.0, 40.0),
            Point::new(20.0, 0.0),
        );
        assert!(cubic_self_intersects(
            p_loop2.0, p_loop2.1, p_loop2.2, p_loop2.3
        ));

        // Plain inflection curve (S-curve) does not self-intersect
        let p_s = (
            Point::new(0.0, 0.0),
            Point::new(30.0, 0.0),
            Point::new(70.0, 100.0),
            Point::new(100.0, 100.0),
        );
        assert!(!cubic_self_intersects(p_s.0, p_s.1, p_s.2, p_s.3));

        // Straight cubic line does not self-intersect
        let p_line = (
            Point::new(0.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(20.0, 20.0),
            Point::new(30.0, 30.0),
        );
        assert!(!cubic_self_intersects(
            p_line.0, p_line.1, p_line.2, p_line.3
        ));

        // Cusp curve does not self-intersect
        let p_cusp = (
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            Point::new(0.0, 100.0),
            Point::new(100.0, 100.0),
        );
        assert!(!cubic_self_intersects(
            p_cusp.0, p_cusp.1, p_cusp.2, p_cusp.3
        ));
    }

    // Suite C5: Savitzky–Golay quadratic polynomial reproduction and denoising invariance
    #[test]
    fn test_savitzky_golay_quadratic_reproduction() {
        // Quadratic polynomial: y = 2*x^2 - 3*x + 5
        let pts: Vec<Point> = (-10..=10)
            .map(|x| {
                let xf = x as f64;
                Point::new(xf, 2.0 * xf * xf - 3.0 * xf + 5.0)
            })
            .collect();
        let smoothed = smooth(&pts, 3, false);
        for k in 3..(pts.len() - 3) {
            assert!(
                pts[k].dist(smoothed[k]) < 1e-10,
                "quadratic reproduction error at point {k}"
            );
        }

        // Linear polynomial: y = 4*x - 7
        let pts_lin: Vec<Point> = (0..20)
            .map(|x| {
                let xf = x as f64;
                Point::new(xf, 4.0 * xf - 7.0)
            })
            .collect();
        let sm_lin = smooth(&pts_lin, 2, false);
        for k in 2..(pts_lin.len() - 2) {
            assert!(
                pts_lin[k].dist(sm_lin[k]) < 1e-10,
                "linear reproduction error at point {k}"
            );
        }

        // Short runs (< 2h + 3) and h = 0 are returned untouched
        let short = vec![Point::new(1.0, 2.0), Point::new(3.0, 4.0)];
        assert_eq!(smooth(&short, 2, false).len(), 2);
        assert_eq!(smooth(&pts, 0, false).len(), pts.len());
    }

    // Suite C6: Quadratic to cubic degree elevation identity
    #[test]
    fn test_quadratic_to_cubic_degree_elevation() {
        let (p0, a, b) = (
            Point::new(0.0, 0.0),
            Point::new(60.0, 90.0),
            Point::new(120.0, 0.0),
        );
        let seg = elevate_quad(p0, a, b);
        let Segment::Cubic(c1, c2, end) = seg else {
            panic!("elevate_quad must return Segment::Cubic");
        };
        assert_eq!(end, b);

        for i in 0..=20 {
            let t = i as f64 / 20.0;
            let mt = 1.0 - t;
            let q_pt = Point::new(
                mt * mt * p0.x + 2.0 * mt * t * a.x + t * t * b.x,
                mt * mt * p0.y + 2.0 * mt * t * a.y + t * t * b.y,
            );
            let c_pt = eval_cubic([p0, c1, c2, b], t);
            assert!(
                q_pt.dist(c_pt) < 1e-12,
                "degree elevation mismatch at t={t}: {q_pt:?} vs {c_pt:?}"
            );
        }
    }

    // Suite C7: segment_distance projection and monotonic distances
    #[test]
    fn test_segment_distance_and_distances() {
        let seg_a = Point::new(0.0, 0.0);
        let seg_b = Point::new(10.0, 0.0);

        // Orthogonal projection inside
        assert!((segment_distance(Point::new(5.0, 12.0), seg_a, seg_b) - 12.0).abs() < 1e-12);
        // Clamped to endpoints
        assert!((segment_distance(Point::new(15.0, 0.0), seg_a, seg_b) - 5.0).abs() < 1e-12);
        assert!((segment_distance(Point::new(-5.0, 0.0), seg_a, seg_b) - 5.0).abs() < 1e-12);
        // Zero length segment
        assert!((segment_distance(Point::new(3.0, 4.0), seg_a, seg_a) - 5.0).abs() < 1e-12);

        // distances evaluation
        let pts = vec![
            Point::new(0.0, 0.0),
            Point::new(5.0, 1.0),
            Point::new(10.0, 0.0),
        ];
        let samples = vec![
            Point::new(0.0, 0.0),
            Point::new(5.0, 0.0),
            Point::new(10.0, 0.0),
        ];
        let d = distances(&pts, &samples);
        assert_eq!(d.len(), 3);
        assert!(d[0].abs() < 1e-12);
        assert!((d[1] - 1.0).abs() < 1e-12);
        assert!(d[2].abs() < 1e-12);

        // Empty samples
        let d_empty = distances(&pts, &[]);
        assert!(d_empty.iter().all(|&v| v == f64::INFINITY));
    }

    // Suite C8: max_deviation and chi2 singular/degenerate boundaries
    #[test]
    fn test_max_deviation_and_chi2_degenerate_boundaries() {
        let pts = vec![
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(20.0, 0.0),
        ];
        let start = Point::new(0.0, 0.0);
        let line = Segment::Line(Point::new(20.0, 0.0));

        // Empty segs returns INFINITY
        assert_eq!(max_deviation(&pts, start, &[]), f64::INFINITY);
        assert_eq!(chi2(&pts, &[0.5, 0.5, 0.5], start, &[]), f64::INFINITY);

        // pts len < 2 returns INFINITY
        assert_eq!(
            max_deviation(&pts[..1], start, std::slice::from_ref(&line)),
            f64::INFINITY
        );
        assert_eq!(
            max_deviation(&[], start, std::slice::from_ref(&line)),
            f64::INFINITY
        );

        // Normal straight line fit has near-zero deviation and chi2
        let dev = max_deviation(&pts, start, std::slice::from_ref(&line));
        assert!(dev < 1e-6, "deviation {dev} expected near zero");
        let c2 = chi2(&pts, &[0.5, 0.5, 0.5], start, &[line]);
        assert!(c2 < 1e-6, "chi2 {c2} expected near zero");
    }
}
