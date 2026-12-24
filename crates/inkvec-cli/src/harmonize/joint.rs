//! Repeated shapes fitted once, jointly, against every copy's evidence.
//!
//! The consensus [`super::harmonize`] stamps is one member's fit, moved to the members'
//! median, and each member keeps it only where it lands within 0.1 px of that member's
//! *own fit*. Two copies of one glyph at different sub-pixel phases are traced to
//! boundaries that agree to a few hundredths of a pixel, but the fitter is free to resolve
//! a corner as sharp on one and as rounded on the other, and its two fits then sit
//! 0.5-0.7 px apart: the consensus is refused although the evidence agrees, and the copies
//! are drawn differently.
//!
//! So a cluster the consensus could not take is fitted again here, as one shape:
//!
//! 1. Each member's evidence is its outline's measured boundary (the points and sigmas the
//!    fitter read, edge by edge along the ring). Members are registered to the first one
//!    by translation alone, by iterated closest points on that evidence (Besl & McKay,
//!    "A Method for Registration of 3-D Shapes", IEEE TPAMI 14(2), 1992, restricted to a
//!    translation): copies of one shape repeat by translation, and a scale estimated from
//!    each copy's area would be noise that keeps the copies from being equal.
//! 2. Each member's own fit, moved by the registration, is a candidate drawing for all of
//!    them: its structure -- how many segments, of which kinds -- is what the fitter
//!    chose for that copy's evidence. Its points are then moved to fit every copy's
//!    measured points at once ([`super::refine`]), which is where the drawing becomes
//!    joint. (Fitting the copies' mean boundary afresh with the dynamic program was tried
//!    too: on the case that motivated this it never won, and on 1000-point outlines it
//!    cost a quarter of a second per cluster.)
//! 3. Each candidate is then held to every member's own drawing, on that member's own
//!    evidence: drawn with it, the member may cost no more by the objective it was fitted
//!    by (`0.5 chi^2 + lambda params`), its chi-squared may not rise (the objective alone
//!    would trade fidelity for parameters, and on the case that motivated this it did, by
//!    0.09 dE00 on one copy), and neither the farthest measured point nor the farthest
//!    point of the drawing from the measured boundary (which catches an excursion between
//!    measured points) may move further out than the harmonizing tolerance beyond its own
//!    drawing's. A member whose outline shares an edge with another written face -- a
//!    stripe on a band, rather than a glyph on its ground -- is held as the consensus
//!    holds it too: within that tolerance of its own drawing everywhere, since the other
//!    face keeps drawing the edge where it was (on the screen set, without this, a run of
//!    nine stripes each fitted its evidence twice as well and the picture got 26% worse).
//!    Of the candidates every member admits, the one cheapest summed over the members is
//!    drawn.
//!
//! Each copy is then the same coordinates moved by an offset on the written grid, so the
//! written path data are identical up to that offset. Shapes with holes are left to the
//! consensus (pairing holes across copies is not done here), and so is `--use-symbols`.

use inkvec_core::math::DetMath;
use inkvec_core::{Point, Polyline};
use inkvec_fit::{
    curves::Segment,
    harmonize::{closest_point_on_closed_polyline, compute_polygon_moments},
    multimodel, FitConfig, FittedPath,
};
use inkvec_trace::share;

use super::refine::refine;
use super::{run_samples, shape_deviation, Faces, SEGMENT_NS};
use crate::pathdata::{fmt_segments, ring_to_segments};

/// What the joint fit reads beside the faces: the measured boundary of every edge, the
/// fit configuration, and each edge's lambda multiplier (as the boundary fit used them).
#[derive(Clone, Copy)]
pub(crate) struct Evidence<'a> {
    /// Each edge's measured points and sigmas: the fitter's input.
    pub polys: &'a [Polyline],
    /// Each edge's lambda multiplier.
    pub lambda_scales: &'a [f64],
    /// The fit configuration every boundary was fitted with.
    pub cfg: FitConfig,
}

impl<'a> Evidence<'a> {
    /// The boundaries' measurements for fitting repeated shapes jointly, when the fit
    /// kept them (it does not in every mode).
    pub(crate) fn kept(
        polys: &'a [Polyline],
        lambda_scales: &'a [f64],
        cfg: &FitConfig,
    ) -> Option<Self> {
        (!polys.is_empty()).then_some(Self {
            polys,
            lambda_scales,
            cfg: *cfg,
        })
    }
}

/// Most iterations of the translation registration. Each one moves by the mean
/// closest-point residual, and it stops once that is below 1e-6 px; copies that differ by
/// a sub-pixel phase settle in a few.
const ICP_ITERS: usize = 12;
/// Most points of a member's outline the registration reads (evenly spaced along it).
const ICP_QUERIES: usize = 256;

/// One member of the cluster: its face, its measured outline, and its own drawing.
struct Member {
    face: usize,
    evidence: Polyline,
    own: FittedPath,
    /// Whether another written face draws one of this outline's edges too ([`shared`]).
    shared: bool,
}

/// The joint drawing of the faces `faces` (all of one cluster, none with holes), as each
/// face's path data, or `None` when it is no better than what the members already draw.
pub(crate) fn fit(
    f: &Faces<'_>,
    ev: &Evidence<'_>,
    faces: &[usize],
    decimals: usize,
    tol: f64,
) -> Option<Vec<(usize, String)>> {
    if faces.len() < 2 {
        return None;
    }
    let members: Vec<Member> = faces
        .iter()
        .map(|&i| member(f, ev, i))
        .collect::<Option<_>>()?;
    let reference = &members[0].evidence;
    let grid = 10f64.powi(-(decimals as i32));
    // Each member's offset from the first, snapped to the written grid so that every copy
    // writes the same digits moved by the offset.
    let offsets: Vec<Point> = members
        .iter()
        .map(|m| {
            let t = register(reference, &m.evidence)?;
            Some(Point::new(snap(t.x, grid), snap(t.y, grid)))
        })
        .collect::<Option<_>>()?;

    let cfg = FitConfig {
        lambda: ev.cfg.lambda * lambda_scale(f, ev, faces),
        ..ev.cfg
    };
    // Every member's measured points in the first member's place, weighted by 1/sigma^2:
    // what each candidate is moved to fit ([`refine`]).
    let data: Vec<(Point, f64)> = members
        .iter()
        .zip(&offsets)
        .flat_map(|(m, t)| {
            m.evidence
                .points
                .iter()
                .zip(&m.evidence.sigma)
                .map(move |(p, s)| (Point::new(p.x - t.x, p.y - t.y), 1.0 / (s * s).max(1e-12)))
        })
        .collect();
    let own: Vec<Own> = members.iter().map(|m| Own::new(m, grid, &cfg)).collect();
    // A candidate is admissible when every member, drawn with it, passes [`admissible`];
    // its score is then the objective summed over the members.
    let judge = |c: &FittedPath| -> Option<f64> {
        members
            .iter()
            .zip(&offsets)
            .zip(&own)
            .map(|((m, &t), o)| admissible(m, o, &shifted(c, t), &cfg, tol))
            .sum()
    };
    let scored: Vec<(FittedPath, Option<f64>)> = members
        .iter()
        .zip(&offsets)
        .filter(|(m, _)| !m.own.segments.is_empty())
        .map(|(m, t)| {
            let c = rounded(
                &refine(&shifted(&m.own, Point::new(-t.x, -t.y)), &data),
                grid,
            );
            let cost = judge(&c);
            (c, cost)
        })
        .collect();
    let best = scored
        .into_iter()
        .filter_map(|(c, cost)| cost.filter(|v| v.is_finite()).map(|v| (c, v)))
        .min_by(|a, b| a.1.total_cmp(&b.1));
    debug(&members, &offsets, &own, best.as_ref());
    let (best, _) = best?;
    Some(
        members
            .iter()
            .zip(&offsets)
            .map(|(m, &t)| {
                let p = shifted(&best, t);
                let mut d = String::new();
                fmt_segments(p.start, &p.segments, decimals, &mut d);
                (m.face, d)
            })
            .collect(),
    )
}

/// Face `i`'s outline as a member: the measured points of its ring's edges in ring order
/// (reversed where the ring walks an edge backwards, each join written once), and its own
/// drawing of that ring. `None` when the edges were not measured.
fn member(f: &Faces<'_>, ev: &Evidence<'_>, i: usize) -> Option<Member> {
    let ring = &f.order[i][f.drawn[i][0]];
    let mut points: Vec<Point> = Vec::new();
    let mut sigma: Vec<f64> = Vec::new();
    for &(k, rev) in ring {
        let poly = ev.polys.get(k)?;
        let n = poly.points.len().min(poly.sigma.len());
        let mut push = |j: usize| {
            let p = poly.points[j];
            if points.last().is_some_and(|q: &Point| same(*q, p)) {
                return;
            }
            points.push(p);
            sigma.push(poly.sigma[j]);
        };
        if rev {
            (0..n).rev().for_each(&mut push);
        } else {
            (0..n).for_each(&mut push);
        }
    }
    while points.len() > 1 && same(points[0], points[points.len() - 1]) {
        points.pop();
        sigma.pop();
    }
    if points.len() < 3 {
        return None;
    }
    let (start, segments) = ring_to_segments(ring, f.fitted);
    Some(Member {
        face: i,
        evidence: Polyline {
            points,
            sigma,
            closed: true,
        },
        own: FittedPath {
            start,
            segments,
            closed: true,
        },
        shared: shared(f, i),
    })
}

/// Whether two measured points are the same point (a join written by both edges).
fn same(a: Point, b: Point) -> bool {
    (a.x - b.x).abs() < 1e-9 && (a.y - b.y).abs() < 1e-9
}

/// The lambda multiplier of the cluster's edges: their median, 1.0 when none is known.
fn lambda_scale(f: &Faces<'_>, ev: &Evidence<'_>, faces: &[usize]) -> f64 {
    let mut s: Vec<f64> = faces
        .iter()
        .flat_map(|&i| f.order[i][f.drawn[i][0]].iter())
        .filter_map(|&(k, _)| ev.lambda_scales.get(k).copied())
        .collect();
    if s.is_empty() {
        return 1.0;
    }
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// The translation that carries `reference` onto `other`, by iterated closest points from
/// the centroid difference (see the module notes).
fn register(reference: &Polyline, other: &Polyline) -> Option<Point> {
    let (a, b) = (
        compute_polygon_moments(&reference.points)?,
        compute_polygon_moments(&other.points)?,
    );
    let mut t = Point::new(b.cx - a.cx, b.cy - a.cy);
    // A translation is two numbers: a few hundred points around the outline settle it as
    // well as all of them, at a fraction of the quadratic cost.
    let step = other.points.len().div_ceil(ICP_QUERIES).max(1);
    for _ in 0..ICP_ITERS {
        let (mut sx, mut sy, mut n) = (0.0, 0.0, 0.0);
        for &q in other.points.iter().step_by(step) {
            let back = Point::new(q.x - t.x, q.y - t.y);
            let c = closest_point_on_closed_polyline(back, &reference.points);
            sx += back.x - c.x;
            sy += back.y - c.y;
            n += 1.0;
        }
        t = Point::new(t.x + sx / n, t.y + sy / n);
        if (sx / n).abs() < 1e-6 && (sy / n).abs() < 1e-6 {
            break;
        }
    }
    Some(t)
}

/// `v` on the grid of step `grid`.
fn snap(v: f64, grid: f64) -> f64 {
    (v / grid).round() * grid
}

/// `p` moved by `t`.
fn shifted(p: &FittedPath, t: Point) -> FittedPath {
    let mv = |q: Point| Point::new(q.x + t.x, q.y + t.y);
    FittedPath {
        start: mv(p.start),
        segments: p.segments.iter().map(|s| map_points(s, mv)).collect(),
        closed: p.closed,
    }
}

/// `p` with every point on the grid of step `grid`, as it will be written.
fn rounded(p: &FittedPath, grid: f64) -> FittedPath {
    let r = |q: Point| Point::new(snap(q.x, grid), snap(q.y, grid));
    FittedPath {
        start: r(p.start),
        segments: p.segments.iter().map(|s| map_points(s, r)).collect(),
        closed: p.closed,
    }
}

/// `s` with `g` applied to each of its points (an arc keeps its radii and angle).
fn map_points(s: &Segment, g: impl Fn(Point) -> Point) -> Segment {
    match *s {
        Segment::Line(p) => Segment::Line(g(p)),
        Segment::Cubic(c1, c2, p) => Segment::Cubic(g(c1), g(c2), g(p)),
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
            end: g(end),
        },
    }
}

/// A member's own drawing as it is written, and how it measures on its own evidence: its
/// objective, its chi-squared, its farthest measured point, and (computed only when a
/// candidate gets that far) the farthest point of the drawing from the evidence.
struct Own {
    drawing: FittedPath,
    cost: f64,
    chi2: f64,
    max: f64,
    back: std::cell::OnceCell<f64>,
}

impl Own {
    fn new(m: &Member, grid: f64, cfg: &FitConfig) -> Own {
        let drawing = rounded(&m.own, grid);
        let chi2 = multimodel::path_chi2(&m.evidence, &drawing);
        let params: f64 = drawing.segments.iter().map(|s| s.params()).sum();
        Own {
            cost: 0.5 * chi2 + cfg.lambda * params,
            chi2,
            max: multimodel::path_max_deviation(&m.evidence, &drawing),
            back: std::cell::OnceCell::new(),
            drawing,
        }
    }

    fn back(&self, evidence: &Polyline) -> f64 {
        *self
            .back
            .get_or_init(|| back_deviation(evidence, &self.drawing))
    }
}

/// The farthest point of the drawing `p` (sampled by [`run_samples`]) from the measured
/// boundary `evidence`, px.
fn back_deviation(evidence: &Polyline, p: &FittedPath) -> f64 {
    let samples = run_samples(p.start, &p.segments);
    let to = &evidence.points;
    let far = share::map(samples.len(), to.len() as u64 * SEGMENT_NS, |i| {
        let (q, c) = (samples[i], closest_point_on_closed_polyline(samples[i], to));
        (q.x - c.x).det_hypot(q.y - c.y)
    });
    far.into_iter().fold(0.0, f64::max)
}

/// What `candidate` costs member `m` by the fitting objective, when it is admissible
/// against the member's own drawing `own`: it costs no more, its chi-squared is no higher,
/// and it strays no further than `tol` (px) beyond the own drawing from the evidence, in
/// either direction. The cheap tests first: most refusals are settled by the objective.
fn admissible(
    m: &Member,
    own: &Own,
    candidate: &FittedPath,
    cfg: &FitConfig,
    tol: f64,
) -> Option<f64> {
    let chi2 = multimodel::path_chi2(&m.evidence, candidate);
    let params: f64 = candidate.segments.iter().map(|s| s.params()).sum();
    let k = 0.5 * chi2 + cfg.lambda * params;
    // "No more" up to rounding: a member's own drawing, moved to the first member's place
    // and back, must not be refused for a last-bit difference.
    let no_more = |a: f64, b: f64| a <= b + 1e-9 * b.abs().max(1.0);
    if !(no_more(k, own.cost) && no_more(chi2, own.chi2)) {
        return None;
    }
    if multimodel::path_max_deviation(&m.evidence, candidate) > own.max + tol {
        return None;
    }
    if back_deviation(&m.evidence, candidate) > own.back(&m.evidence) + tol {
        return None;
    }
    // An edge another face also draws keeps that face's drawing of it: here the copy may
    // move no further from its own drawing than harmonizing ever moves a shape, or the two
    // would open a gap or overlap along it.
    if m.shared {
        let a = [run_samples(own.drawing.start, &own.drawing.segments)];
        let b = [run_samples(candidate.start, &candidate.segments)];
        if shape_deviation(&a, &b, tol) > tol {
            return None;
        }
    }
    Some(k)
}

/// Whether an edge of face `i`'s outline is also on a ring another written face draws.
fn shared(f: &Faces<'_>, i: usize) -> bool {
    let mine: std::collections::HashSet<usize> =
        f.order[i][f.drawn[i][0]].iter().map(|&(k, _)| k).collect();
    (0..f.order.len())
        .filter(|&j| j != i && !f.dropped.get(j).copied().unwrap_or(true))
        .flat_map(|j| f.drawn[j].iter().map(move |&r| (j, r)))
        .any(|(j, r)| f.order[j][r].iter().any(|(k, _)| mine.contains(k)))
}

/// Under `INKVEC_HARMDBG`, each member's own drawing and the chosen one on its evidence,
/// and the verdict.
fn debug(members: &[Member], offsets: &[Point], own: &[Own], best: Option<&(FittedPath, f64)>) {
    if !inkvec_core::env::flag("INKVEC_HARMDBG") {
        return;
    }
    let Some((best, best_cost)) = best else {
        eprintln!(
            "HARM joint {} members: no admissible drawing",
            members.len()
        );
        return;
    };
    let own_cost: f64 = own.iter().map(|o| o.cost).sum();
    eprintln!(
        "HARM joint {} members cost {best_cost:.2} vs own {own_cost:.2}: taken",
        members.len()
    );
    for ((m, &t), o) in members.iter().zip(offsets).zip(own) {
        let c = shifted(best, t);
        eprintln!(
            "HARM   face {} offset ({:.2},{:.2}) own chi2 {:.2} max {:.3} back {:.3} | joint chi2 {:.2} max {:.3} back {:.3}",
            m.face,
            t.x,
            t.y,
            o.chi2,
            o.max,
            o.back(&m.evidence),
            multimodel::path_chi2(&m.evidence, &c),
            multimodel::path_max_deviation(&m.evidence, &c),
            back_deviation(&m.evidence, &c),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faces::FaceRings;

    fn square(x: f64, y: f64, s: f64, n: usize) -> Polyline {
        let mut points = Vec::new();
        let corners = [(x, y), (x + s, y), (x + s, y + s), (x, y + s)];
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            for j in 0..n {
                let u = j as f64 / n as f64;
                points.push(Point::new(a.0 + u * (b.0 - a.0), a.1 + u * (b.1 - a.1)));
            }
        }
        let sigma = vec![0.1; points.len()];
        Polyline {
            points,
            sigma,
            closed: true,
        }
    }

    #[test]
    fn the_way_back_measured_in_parallel_is_the_loops() {
        let [ring, line] = super::super::tests::waves(700, 0.4);
        let evidence = Polyline::with_uniform_sigma(ring, 0.1, true);
        let path = FittedPath {
            start: line[0],
            segments: line[1..].iter().map(|&p| Segment::Line(p)).collect(),
            closed: true,
        };
        let want = run_samples(path.start, &path.segments)
            .into_iter()
            .map(|q| {
                let c = closest_point_on_closed_polyline(q, &evidence.points);
                (q.x - c.x).det_hypot(q.y - c.y)
            })
            .fold(0.0f64, f64::max);
        for threads in [1, 2, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("a pool");
            let got = pool.install(|| share::always(|| back_deviation(&evidence, &path)));
            assert_eq!(got.to_bits(), want.to_bits(), "{threads} threads");
        }
    }

    #[test]
    fn registration_recovers_a_sub_pixel_translation() {
        let a = square(10.0, 10.0, 20.0, 20);
        let b = square(41.3, 9.75, 20.0, 20);
        let t = register(&a, &b).expect("both squares enclose area");
        assert!(
            (t.x - 31.3).abs() < 1e-6 && (t.y + 0.25).abs() < 1e-6,
            "{t:?}"
        );
    }

    #[test]
    fn a_drawing_is_admissible_against_itself_and_not_moved_off_its_evidence() {
        let path = FittedPath {
            start: Point::new(10.0, 10.0),
            segments: vec![
                Segment::Line(Point::new(30.0, 10.0)),
                Segment::Line(Point::new(30.0, 30.0)),
                Segment::Line(Point::new(10.0, 30.0)),
                Segment::Line(Point::new(10.0, 10.0)),
            ],
            closed: true,
        };
        let m = Member {
            face: 0,
            evidence: square(10.0, 10.0, 20.0, 20),
            own: path.clone(),
            shared: false,
        };
        let cfg = FitConfig {
            tau: 2.0,
            lambda: 8.0,
        };
        let own = Own::new(&m, 0.01, &cfg);
        assert!(admissible(&m, &own, &path, &cfg, 0.1).is_some());
        // Half a pixel over: no dearer in parameters, but every point is off its evidence.
        let moved = shifted(&path, Point::new(0.5, 0.0));
        assert!(admissible(&m, &own, &moved, &cfg, 0.1).is_none());
    }

    #[test]
    fn two_copies_drawn_differently_come_out_the_same_up_to_their_offset() {
        let line_square = |x: f64, y: f64, s: f64, bump: f64| FittedPath {
            start: Point::new(x, y),
            segments: vec![
                Segment::Line(Point::new(x + s, y + bump)),
                Segment::Line(Point::new(x + s, y + s)),
                Segment::Line(Point::new(x, y + s)),
                Segment::Line(Point::new(x, y)),
            ],
            closed: true,
        };
        let mut a = square(10.0, 10.0, 20.0, 20);
        a.points.push(a.points[0]);
        a.sigma.push(0.1);
        let mut b = square(50.3, 10.2, 20.0, 20);
        b.points.push(b.points[0]);
        b.sigma.push(0.1);
        let polys = vec![a, b];
        // The first copy's own drawing has a corner 0.3 px off its evidence; the second's
        // is exact.
        let fitted = vec![
            line_square(10.0, 10.0, 20.0, 0.3),
            line_square(50.3, 10.2, 20.0, 0.0),
        ];
        let order: Vec<FaceRings> = vec![vec![vec![(0, false)]], vec![vec![(1, false)]]];
        let drawn = vec![vec![0], vec![0]];
        let f = Faces {
            order: &order,
            fitted: &fitted,
            prims: &[None, None],
            pts: &[],
            drawn: &drawn,
            holes: &[vec![], vec![]],
            dropped: &[false, false],
            evidence: None,
        };
        let ev = Evidence {
            polys: &polys,
            lambda_scales: &[1.0, 1.0],
            cfg: FitConfig {
                tau: 2.0,
                lambda: 8.0,
            },
        };
        let out = fit(&f, &ev, &[0, 1], 2, 0.1).expect("the exact drawing serves both");
        let numbers = |d: &str| -> Vec<f64> {
            d.split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
                .filter(|t| !t.is_empty())
                .map(|t| t.parse().expect("a number"))
                .collect()
        };
        let (da, db) = (numbers(&out[0].1), numbers(&out[1].1));
        assert_eq!(da.len(), db.len());
        for (k, (p, q)) in da.iter().zip(&db).enumerate() {
            let off = if k % 2 == 0 { 40.3 } else { 0.2 };
            assert!((q - p - off).abs() < 1e-9, "{} vs {}", out[0].1, out[1].1);
        }
    }
}
