//! Polygon to lines and cubics within a tolerance: Schneider's algorithm.
//!
//! P. J. Schneider, "An Algorithm for Automatically Fitting Digitized Curves", Graphics
//! Gems (1990) — the method most vector editors use to simplify a path. The contour is cut
//! at corners; a run that stays within the tolerance of its chord is one line; any other
//! run gets one cubic by least squares with its end tangents fixed, reparameterised by
//! Newton steps, and is split at its worst point and fitted again as two when it still
//! misses. Splitting stops 25 levels deep (the run is then written as its points), and each
//! level touches every point a bounded number of times, so it has no input on which it fails
//! to finish.
//!
//! Called by [`crate::write`] for every contour of an SVG sheet and by [`crate::dxf`] before
//! the cubics become arcs. Points are millimetres; `tol` is the largest distance, in
//! millimetres, a fitted segment may leave any input point.
//!
//! The tracer's own fitter (MDL over lines, cubics and arcs) was tried first and is the
//! better fitter on what it was built for, dense pixel boundaries. On boolean-operation
//! output (long straight edges, sparse vertices) its cubic stage subdivides without end.

use crate::geom::Pt;
use inkvec_core::math::DetMath;

/// One output segment, from the previous segment's end.
#[derive(Clone, Copy, Debug)]
pub enum Seg {
    /// A line to this point.
    Line(Pt),
    /// A cubic: two controls, then the end.
    Cubic(Pt, Pt, Pt),
}

/// Turn at a vertex, in degrees, above which it is a corner.
pub const CORNER_DEGREES: f64 = 40.0;

/// `a − b`.
fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}
/// `a + b`.
fn add(a: Pt, b: Pt) -> Pt {
    [a[0] + b[0], a[1] + b[1]]
}
/// `s·a`.
fn mul(a: Pt, s: f64) -> Pt {
    [a[0] * s, a[1] * s]
}
/// Dot product.
fn dot(a: Pt, b: Pt) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
/// Euclidean length.
fn len(a: Pt) -> f64 {
    a[0].det_hypot(a[1])
}
/// `a` scaled to length 1; the zero vector stays zero.
fn unit(a: Pt) -> Pt {
    let l = len(a);
    if l > 0.0 {
        mul(a, 1.0 / l)
    } else {
        [0.0, 0.0]
    }
}

/// The cubic Bézier `p` at `t`: `B(t) = Σ_k b_k(t)·p_k` with the Bernstein weights
/// `(1−t)³, 3(1−t)²t, 3(1−t)t², t³`.
fn bez(p: &[Pt; 4], t: f64) -> Pt {
    let u = 1.0 - t;
    let (b0, b1, b2, b3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    [
        b0 * p[0][0] + b1 * p[1][0] + b2 * p[2][0] + b3 * p[3][0],
        b0 * p[0][1] + b1 * p[1][1] + b2 * p[2][1] + b3 * p[3][1],
    ]
}

/// First derivative: `B'(t) = 3(1−t)²(p1−p0) + 6(1−t)t(p2−p1) + 3t²(p3−p2)`.
fn bez_d1(p: &[Pt; 4], t: f64) -> Pt {
    let u = 1.0 - t;
    add(
        add(
            mul(sub(p[1], p[0]), 3.0 * u * u),
            mul(sub(p[2], p[1]), 6.0 * u * t),
        ),
        mul(sub(p[3], p[2]), 3.0 * t * t),
    )
}

/// Second derivative: `B''(t) = 6(1−t)(p2 − 2p1 + p0) + 6t(p3 − 2p2 + p1)`.
fn bez_d2(p: &[Pt; 4], t: f64) -> Pt {
    let u = 1.0 - t;
    add(
        mul(add(sub(p[2], mul(p[1], 2.0)), p[0]), 6.0 * u),
        mul(add(sub(p[3], mul(p[2], 2.0)), p[1]), 6.0 * t),
    )
}

/// How far an arc that turns by `theta` over a chord of length `l` stands off it: the sagitta
/// `l/2 · tan(theta/4)`.
fn sagitta(l: f64, theta: f64) -> f64 {
    0.5 * l * (theta / 4.0).det_tan()
}

/// Fit a closed contour. Returns the start point and the segments back to it.
///
/// The contour is a polygon, so which of its edges are straight and which are chords of a
/// curve has to be read from it. An edge is *straight* when the arc that turns as much as the
/// polygon does at either of its ends would stand off it by more than `tol` ([`sagitta`]):
/// no curve flattened within the tolerance has such a chord. The contour is cut
///
/// * at corners, where it turns by more than [`CORNER_DEGREES`];
/// * where a straight edge meets a curve;
/// * where two straight edges meet at an angle the tolerance can tell from none.
///
/// Each run between cuts is fitted on its own with its ends pinned. A curve that leaves a
/// straight edge smoothly starts along it. A contour with no cut is opened at its sharpest
/// vertex. Fewer than three points give no segments.
pub fn fit_closed(c: &[Pt], tol: f64) -> (Pt, Vec<Seg>) {
    let n = c.len();
    if n < 3 {
        return (c.first().copied().unwrap_or([0.0, 0.0]), Vec::new());
    }
    // Edge `i` runs from vertex `i` to the next.
    let edges: Vec<Pt> = (0..n).map(|i| sub(c[(i + 1) % n], c[i])).collect();
    let before = |i: usize| (i + n - 1) % n;
    let turns: Vec<f64> = (0..n)
        .map(|i| {
            let (u, v) = (unit(edges[before(i)]), unit(edges[i]));
            dot(u, v).clamp(-1.0, 1.0).det_acos()
        })
        .collect();
    let straight_edge: Vec<bool> = (0..n)
        .map(|i| sagitta(len(edges[i]), turns[i].max(turns[(i + 1) % n])) > tol)
        .collect();
    let corner = |i: usize| turns[i].to_degrees() > CORNER_DEGREES;
    let cut = |i: usize| {
        let (a, b) = (before(i), i);
        corner(i)
            || straight_edge[a] != straight_edge[b]
            || (straight_edge[a] && sagitta(len(edges[a]).min(len(edges[b])), turns[i]) > tol)
    };
    let mut cuts: Vec<usize> = (0..n).filter(|&i| cut(i)).collect();
    if cuts.is_empty() {
        // A smooth loop: break it at its sharpest vertex and let the fit find the rest.
        let sharpest = (0..n)
            .max_by(|&a, &b| turns[a].total_cmp(&turns[b]))
            .unwrap_or(0);
        cuts.push(sharpest);
    }
    let start = c[cuts[0]];
    let mut out = Vec::new();
    for w in 0..cuts.len() {
        let (i, j) = (cuts[w], cuts[(w + 1) % cuts.len()]);
        let steps = if i == j { n } else { (j + n - i) % n };
        let run: Vec<Pt> = (0..=steps).map(|k| c[(i + k) % n]).collect();
        // The direction of the edge beyond each end, where the run leaves it smoothly.
        let smooth = |v: usize, beyond: usize| {
            (!corner(v) && straight_edge[beyond] && run.len() > 2).then(|| unit(edges[beyond]))
        };
        let t1 = smooth(i, before(i));
        let t2 = smooth(j, j).map(|t| mul(t, -1.0));
        fit_run(&run, t1, t2, tol, &mut out);
    }
    (start, out)
}

/// Fewest samples a run is fitted to. A cubic is fixed by far fewer, so one that passes all
/// of them has nowhere between two of them to leave the run.
const RUN_SAMPLES: f64 = 16.0;

/// `run` with its longer edges divided, so that no two neighbouring points are further apart
/// than a [`RUN_SAMPLES`]th of its length. Errors are measured at these points: measured at
/// the run's own vertices alone, a curve could bulge across a long edge unseen.
fn sampled(run: &[Pt]) -> Vec<Pt> {
    let total: f64 = run.windows(2).map(|e| len(sub(e[1], e[0]))).sum();
    let step = (total / RUN_SAMPLES).max(1e-9);
    let mut out = vec![run[0]];
    for e in run.windows(2) {
        let d = sub(e[1], e[0]);
        let parts = (len(d) / step).ceil().max(1.0) as usize;
        out.extend((1..parts).map(|k| add(e[0], mul(d, k as f64 / parts as f64))));
        out.push(e[1]);
    }
    out
}

/// Fit an open run of points from `run[0]` to its last point: one line when every point is
/// within `tol` of the chord, otherwise cubics. They start along `t1` and arrive against `t2`
/// where given, and follow the run's first and last edges where not.
fn fit_run(run: &[Pt], t1: Option<Pt>, t2: Option<Pt>, tol: f64, out: &mut Vec<Seg>) {
    let last = run[run.len() - 1];
    if run.len() <= 2 || straight(run, tol) {
        out.push(Seg::Line(last));
        return;
    }
    let t1 = t1.unwrap_or_else(|| unit(sub(run[1], run[0])));
    let t2 = t2.unwrap_or_else(|| unit(sub(run[run.len() - 2], last)));
    fit_cubic(run, t1, t2, tol, out, 0);
}

/// Whether every point lies within `tol` of the infinite line through the run's ends
/// (perpendicular distance `|(p − a) × (b − a)| / |b − a|`), or, when the ends coincide,
/// within `tol` of that point.
fn straight(run: &[Pt], tol: f64) -> bool {
    let (a, b) = (run[0], run[run.len() - 1]);
    let d = sub(b, a);
    let l = len(d);
    if l <= 0.0 {
        return run.iter().all(|p| len(sub(*p, a)) <= tol);
    }
    run.iter()
        .all(|p| ((p[0] - a[0]) * d[1] - (p[1] - a[1]) * d[0]).abs() / l <= tol)
}

/// Chord-length parameterisation: `u_i` is the polyline length up to point `i` over the
/// total, so `u_0 = 0` and `u_last = 1`.
fn chord_params(run: &[Pt]) -> Vec<f64> {
    let mut u = vec![0.0; run.len()];
    for i in 1..run.len() {
        u[i] = u[i - 1] + len(sub(run[i], run[i - 1]));
    }
    let total = u[run.len() - 1].max(1e-12);
    u.iter_mut().for_each(|x| *x /= total);
    u
}

/// Schneider's tangent-constrained least-squares cubic.
///
/// The ends are pinned at the run's ends and the inner controls are constrained to the given
/// unit tangents, `c1 = p0 + α_l·t1` and `c2 = p3 + α_r·t2`, leaving two unknowns. Minimising
/// `Σ_i |B(u_i) − P_i|²` over `(α_l, α_r)` gives the 2 x 2 normal equations
///
/// ```text
/// | Σ A1·A1  Σ A1·A2 | |α_l|   | Σ A1·X_i |      A1 = b1(u_i)·t1,  A2 = b2(u_i)·t2,
/// | Σ A1·A2  Σ A2·A2 | |α_r| = | Σ A2·X_i |      X_i = P_i − (b0+b1)(u_i)·p0 − (b2+b3)(u_i)·p3
/// ```
///
/// solved by Cramer's rule. When the system is singular, or either `α` comes out
/// non-positive or negligible (under 1e-6 of the chord), both fall back to a third of the
/// chord length, Schneider's own heuristic.
fn least_squares(run: &[Pt], u: &[f64], t1: Pt, t2: Pt) -> [Pt; 4] {
    let (p0, p3) = (run[0], run[run.len() - 1]);
    let (mut c00, mut c01, mut c11, mut x0, mut x1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (i, &t) in u.iter().enumerate() {
        let s = 1.0 - t;
        let (b0, b1, b2, b3) = (s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
        let (a1, a2) = (mul(t1, b1), mul(t2, b2));
        c00 += dot(a1, a1);
        c01 += dot(a1, a2);
        c11 += dot(a2, a2);
        let tmp = sub(run[i], add(mul(p0, b0 + b1), mul(p3, b2 + b3)));
        x0 += dot(a1, tmp);
        x1 += dot(a2, tmp);
    }
    let det = c00 * c11 - c01 * c01;
    let seg = len(sub(p3, p0));
    let (mut al, mut ar) = if det.abs() > 1e-12 {
        ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (seg / 3.0, seg / 3.0)
    };
    if al < 1e-6 * seg || ar < 1e-6 * seg {
        al = seg / 3.0;
        ar = seg / 3.0;
    }
    [p0, add(p0, mul(t1, al)), add(p3, mul(t2, ar)), p3]
}

/// The largest distance `|B(u_i) − P_i|` over the interior points, and the index where it
/// occurs (the middle point when every error is zero). This is the error at the assigned
/// parameters, an upper bound on the distance to the curve.
fn max_error(run: &[Pt], u: &[f64], b: &[Pt; 4]) -> (f64, usize) {
    let mut worst = (0.0, run.len() / 2);
    for i in 1..run.len() - 1 {
        let e = len(sub(bez(b, u[i]), run[i]));
        if e > worst.0 {
            worst = (e, i);
        }
    }
    worst
}

/// One Newton–Raphson step per point towards its nearest place on the curve: the root of
/// `f(u) = (B(u) − P)·B'(u)`, updated as `u ← u − f / f'` with
/// `f' = B'·B' + (B − P)·B''`, clamped to `[0, 1]`. A near-zero `f'` leaves `u` alone.
fn reparameterise(run: &[Pt], u: &mut [f64], b: &[Pt; 4]) {
    for (i, t) in u.iter_mut().enumerate() {
        let d = sub(bez(b, *t), run[i]);
        let (d1, d2) = (bez_d1(b, *t), bez_d2(b, *t));
        let den = dot(d1, d1) + dot(d, d2);
        if den.abs() > 1e-12 {
            *t = (*t - dot(d, d1) / den).clamp(0.0, 1.0);
        }
    }
}

/// Schneider's recursion for one run with end tangents `t1` (leaving the start) and `t2`
/// (pointing back from the end). A straight run is a line. Otherwise fit a cubic to the run's
/// samples ([`sampled`]) at chord parameters; if it misses by no more than `4·tol`, try up to four rounds of
/// reparameterisation and refit; if it still misses, split at the worst point with the
/// tangent there taken from its neighbours (`P_{k−1} − P_{k+1}`, so both halves meet G1) and
/// recurse. Past depth 24, or with fewer than 4 points, the points are written as lines.
fn fit_cubic(run: &[Pt], t1: Pt, t2: Pt, tol: f64, out: &mut Vec<Seg>, depth: usize) {
    let last = run[run.len() - 1];
    if run.len() <= 2 {
        out.push(Seg::Line(last));
        return;
    }
    if straight(run, tol) {
        out.push(Seg::Line(last));
        return;
    }
    let run = &sampled(run)[..];
    let mut u = chord_params(run);
    let mut b = least_squares(run, &u, t1, t2);
    let (mut err, mut split) = max_error(run, &u, &b);
    if err <= tol {
        out.push(Seg::Cubic(b[1], b[2], b[3]));
        return;
    }
    if err <= 4.0 * tol {
        for _ in 0..4 {
            reparameterise(run, &mut u, &b);
            b = least_squares(run, &u, t1, t2);
            (err, split) = max_error(run, &u, &b);
            if err <= tol {
                out.push(Seg::Cubic(b[1], b[2], b[3]));
                return;
            }
        }
    }
    if depth > 24 || run.len() < 4 {
        // Nothing left to split sensibly: the points themselves, as lines.
        for p in &run[1..] {
            out.push(Seg::Line(*p));
        }
        return;
    }
    let split = split.clamp(1, run.len() - 2);
    let tc = unit(sub(run[split - 1], run[split + 1]));
    fit_cubic(&run[..=split], t1, tc, tol, out, depth + 1);
    fit_cubic(&run[split..], mul(tc, -1.0), t2, tol, out, depth + 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_circle_is_a_few_cubics_and_a_square_is_four_lines() {
        let circle: Vec<Pt> = (0..720)
            .map(|i| {
                let t = i as f64 / 720.0 * std::f64::consts::TAU;
                [50.0 + 20.0 * t.cos(), 50.0 + 20.0 * t.sin()]
            })
            .collect();
        let (_, segs) = fit_closed(&circle, 0.05);
        assert!(
            !segs.is_empty() && segs.len() <= 8,
            "{} segments",
            segs.len()
        );
        let square = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let (_, segs) = fit_closed(&square, 0.05);
        assert_eq!(segs.len(), 4);
        assert!(segs.iter().all(|s| matches!(s, Seg::Line(_))));
    }

    /// The largest distance between a contour and what was fitted to it, looked for from
    /// both sides.
    fn stray(c: &[Pt], tol: f64) -> f64 {
        let (start, segs) = fit_closed(c, tol);
        let mut drawn = vec![start];
        for s in &segs {
            let at = drawn[drawn.len() - 1];
            let (a, b, e) = match *s {
                Seg::Line(e) => (
                    add(at, mul(sub(e, at), 1.0 / 3.0)),
                    add(at, mul(sub(e, at), 2.0 / 3.0)),
                    e,
                ),
                Seg::Cubic(a, b, e) => (a, b, e),
            };
            drawn.extend((1..=40).map(|k| bez(&[at, a, b, e], k as f64 / 40.0)));
        }
        let to = |p: Pt, a: Pt, b: Pt| {
            let d = sub(b, a);
            let t = (dot(sub(p, a), d) / dot(d, d).max(1e-18)).clamp(0.0, 1.0);
            len(sub(p, add(a, mul(d, t))))
        };
        let far = |from: &[Pt], ring: &[Pt]| {
            let n = ring.len();
            from.iter()
                .map(|&p| {
                    (0..n)
                        .map(|i| to(p, ring[i], ring[(i + 1) % n]))
                        .fold(f64::INFINITY, f64::min)
                })
                .fold(0.0, f64::max)
        };
        far(&drawn, c).max(far(c, &drawn))
    }

    /// An arc of a circle as a flattened curve has it, every `step` degrees.
    fn arc(centre: Pt, r: f64, from: f64, to: f64, step: f64) -> Vec<Pt> {
        let n = ((to - from) / step).abs().round() as usize;
        (0..=n)
            .map(|i| {
                let t = (from + (to - from) * i as f64 / n as f64).to_radians();
                [centre[0] + r * t.cos(), centre[1] + r * t.sin()]
            })
            .collect()
    }

    #[test]
    fn a_long_straight_edge_stays_straight() {
        // A mountain: long edges meeting at less than a corner's turn, with nothing between
        // their ends to say a curve has left them.
        let ridge = [
            [0.0, 0.0],
            [30.0, 0.0],
            [52.0, 12.0],
            [40.0, 30.0],
            [12.0, 22.0],
        ];
        assert!(stray(&ridge, 0.05) < 0.051, "{}", stray(&ridge, 0.05));
        let (_, segs) = fit_closed(&ridge, 0.05);
        assert_eq!(segs.len(), 5);
        assert!(segs.iter().all(|s| matches!(s, Seg::Line(_))));
    }

    #[test]
    fn a_rounded_rectangle_is_its_four_sides_and_four_curves() {
        let mut c = arc([90.0, 50.0], 8.0, 0.0, 90.0, 6.0);
        c.extend(arc([10.0, 50.0], 8.0, 90.0, 180.0, 6.0));
        c.extend(arc([10.0, 10.0], 8.0, 180.0, 270.0, 6.0));
        c.extend(arc([90.0, 10.0], 8.0, 270.0, 360.0, 6.0));
        assert!(stray(&c, 0.05) < 0.06, "{}", stray(&c, 0.05));
        let (_, segs) = fit_closed(&c, 0.05);
        let lines = segs.iter().filter(|s| matches!(s, Seg::Line(_))).count();
        assert_eq!((lines, segs.len() - lines), (4, 4), "{segs:?}");
    }

    #[test]
    fn no_shape_is_left_by_more_than_the_tolerance() {
        // Polygons with edges of every length and turns of every size, half of them with a
        // curved side, from a fixed sequence.
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        for k in 0..300 {
            let n = 3 + (next() * 9.0) as usize;
            let mut c: Vec<Pt> = (0..n)
                .map(|i| {
                    let t = (i as f64 + 0.9 * next()) / n as f64 * std::f64::consts::TAU;
                    let r = 4.0 + 40.0 * next();
                    [r * t.cos(), r * t.sin()]
                })
                .collect();
            if k % 2 == 0 {
                let r = 2.0 + 20.0 * next();
                c.extend(arc([60.0, 0.0], r, -80.0, 80.0, 2.0));
            }
            for tol in [0.02, 0.05, 0.2] {
                let d = stray(&c, tol);
                assert!(d <= 1.5 * tol, "shape {k} at {tol}: {d}");
            }
        }
    }
}
