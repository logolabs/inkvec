//! Underlap: where two faces sit side by side, the one painted first reaches a little way
//! under the one painted over it.
//!
//! A renderer anti-aliases every shape on its own. Where two fills share an edge and
//! neither is painted beneath the other -- two slices of a pie, two patches of shading on
//! an emoji's cheek -- the pixel the edge crosses is covered half by each, and half-covered
//! twice is not covered: `0.5*B + 0.5*(0.5*A + 0.5*G)` leaves a quarter of the ground `G`
//! showing, a hairline of background along every such edge. Sharing the curve exactly
//! does not help, because the fault is in the compositing and not in the geometry. The
//! stacked emitter already avoids it wherever one face contains the other (the outer one
//! is painted whole underneath); this handles the rest.
//!
//! The lower face's outline is moved off each such edge by a fraction of a pixel into the
//! upper face, which is painted over it later and hides the extra exactly. The junctions at
//! the ends of the run stay where they are -- a third face meets the two there -- and the
//! reach tapers in from them. Measured with `bench/seam_eval.py` against the same document
//! rendered 8x supersampled.
//!
//! What it may not do is show. So it reaches only under a face that is opaque and painted
//! later, only as far as that face is thick enough to hide it with room to spare for its
//! own anti-aliasing, and never into the lower face's own side of the edge.
//!
//! Nor may it cost much. The CI gate prices every coordinate and every turn of the
//! outline, so no span is split: a line or cubic moves its own points, a span pinned at
//! both ends bows out instead (see [`bulge`]), and a straight span only gains a vertex
//! where it is long enough to taper gently.
//!
//! Called from the colour emitter ([`crate::emit`]) after a first writing pass has settled
//! the paint order; it returns replacement geometry for some `(face, edge)` pairs
//! ([`Overrides`]) and the emitter writes the document again with them
//! ([`crate::pathdata::fmt_ring_with`]). All geometry is in the traced image's pixels. The
//! moves are offsets of curves: a line or a cubic's control polygon moved along its
//! normals, with mitred corners ([`displace_run`]); an arc replaced by the arc of the grown
//! or shrunk ellipse ([`move_arc`]); a span whose ends must stay bowed by its sagitta
//! ([`bulge`]). Every candidate is checked at a few probe parameters ([`PROBES`]) to have
//! moved outward, and against the two faces' own interiors, before it is accepted.

use inkvec_core::math::DetMath;
use std::collections::HashMap;

use inkvec_core::Point;
use inkvec_fit::curves::{arc_ellipse_center, Segment};
use inkvec_fit::structural::eval_segment;
use inkvec_fit::FittedPath;

use crate::faces::FaceRings;
use crate::rings::point_in_ring;

/// How far a lower face reaches under an upper one, in pixels of the traced image.
///
/// The seam weight left at an edge pixel is at most `(1 - r)^2 / 4` for a reach of `r`
/// output pixels, so half a pixel takes the worst seam at the traced size from 25% of the
/// ground to 6%, and anything drawn at 2x or more to nothing.
pub(crate) const UNDERLAP: f64 = 0.5;

/// Room left between the reach and the upper face's far boundary, whose own anti-aliased
/// pixels would otherwise show the lower colour through them.
const CLEARANCE: f64 = 0.5;

/// Length of a tapered end, in reaches: the lower face comes off the junction point at
/// under 5 degrees. Shorter tapers mend more of the seam next to a junction but add a
/// vertex to more lines: at 4 reaches the parameter count on the gate's screen set rose
/// 3.3%, at 12 it rises 1.8% for 0.9x the seam pixels removed.
const TAPER: f64 = 12.0;

/// RGB distance (0..1 per channel) between the ground under two side-by-side faces and
/// their mean colour below which the seam between them is not worth mending: a quarter of
/// it, the most a seam can show, is then under 3% of full scale.
const FAINT_SEAM: f32 = 0.12;

/// The lower face's outline, for the test that a move does not cut into it, is flattened
/// with chords within this distance of its curves (px), and a point counts as inside only
/// when it is more than twice this far inside.
const FLAT_TOL: f64 = 0.01;

/// The reach, overridable (`INKVEC_UNDERLAP`, 0 to switch it off) for A/B measurement.
pub(crate) fn underlap_width() -> f64 {
    inkvec_core::env::number("INKVEC_UNDERLAP")
        .filter(|v| *v >= 0.0)
        .unwrap_or(UNDERLAP)
}

/// Replacement geometry for `(face, edge)`: the edge as that face traverses it, moved.
pub(crate) type Overrides = HashMap<(usize, usize), FittedPath>;

/// How far all of an edge has moved from `was` to `is`, px: as far as its span that moved least. For
/// a whole shape, which has only its size to give.
pub(crate) fn least_move(was: &FittedPath, is: &FittedPath) -> f64 {
    if was.segments.len() != is.segments.len() {
        return 0.0;
    }
    let (mut a, mut b, mut least) = (was.start, is.start, f64::INFINITY);
    for (s, t) in was.segments.iter().zip(&is.segments) {
        let (Some((p, along)), Some((q, _))) = (midpoint(a, s), midpoint(b, t)) else {
            return 0.0;
        };
        // Across the edge only: a longer side has its middle elsewhere along it, too.
        let by = sub(q, p);
        least = least.min((by.x * along.y - by.y * along.x).abs());
        (a, b) = (s.end(), t.end());
    }
    if least.is_finite() {
        least
    } else {
        0.0
    }
}

/// What the underlap needs to know about the document.
pub(crate) struct Faces<'a> {
    /// The rings of each face.
    pub order: &'a [FaceRings],
    /// The fitted curve of each edge.
    pub fitted: &'a [FittedPath],
    /// Each ring flattened, indexed like `order`.
    pub pts: &'a [Vec<Vec<Point>>],
    /// The rings each face paints.
    pub drawn: &'a [Vec<usize>],
    /// The rings that bound each face's painted area.
    pub outer: &'a [Vec<usize>],
    /// Paint order of each face; `None` for a face that is not painted.
    pub z: &'a [Option<usize>],
    /// The face is written from its rings, so its outline can move.
    pub lower_ok: &'a [bool],
    /// The face paints opaque everywhere, so it hides what is under it.
    pub upper_ok: &'a [bool],
    /// How far the ground under these two faces is from their mean colour (RGB, 0..1 per
    /// channel): four times the most a seam between them can show.
    pub contrast: &'a (dyn Fn(usize, usize) -> f32 + Sync),
    /// `under(v, u)`: `v` is already painted whole beneath `u` (an ancestor in the stack),
    /// where no seam can form and nothing moves.
    pub under: &'a (dyn Fn(usize, usize) -> bool + Sync),
}

// Plane-vector helpers on `Point`: sum, difference, scalar multiple, dot product, and the
// unit vector (`None` for a vector shorter than 1e-9 px, which has no direction).

/// `a + b`.
fn add(a: Point, b: Point) -> Point {
    Point::new(a.x + b.x, a.y + b.y)
}
/// `a - b`.
fn sub(a: Point, b: Point) -> Point {
    Point::new(a.x - b.x, a.y - b.y)
}
/// `s·a`.
fn scale(a: Point, s: f64) -> Point {
    Point::new(a.x * s, a.y * s)
}
/// `a · b`.
fn dot(a: Point, b: Point) -> f64 {
    a.x * b.x + a.y * b.y
}
/// `a / |a|`, or `None` when `|a| <= 1e-9`.
fn unit(a: Point) -> Option<Point> {
    let l = a.x.det_hypot(a.y);
    (l > 1e-9).then(|| scale(a, 1.0 / l))
}

/// Edge `k`'s fitted path as a ring walks it: reversed when `rev`.
fn oriented(fitted: &[FittedPath], (k, rev): (usize, bool)) -> FittedPath {
    if rev {
        fitted[k].reversed()
    } else {
        fitted[k].clone()
    }
}

/// A ring as a polygon within [`FLAT_TOL`] of its curves: each segment cut into as many
/// equal steps of its parameter as that takes.
///
/// The nesting's own polygon for the ring ([`crate::rings::ring_points`]) has four points
/// per curve, and its chords stray from a long curve that turns far by more than the reach
/// itself: 0.55 px on a cubic turning 74 degrees over 78 px (`noto-emoji/emoji_u1f3c4_1f3fe`,
/// a cubic between two extrema). Where the curve bulges into the lower face, its middle lies
/// that far inside the polygon, so a span moved the full half pixel outward still read as
/// cutting into the lower face, and the whole run went unmended. The cover's strayed as far
/// the other way, 3.7 px on a curve of 290 px that bulges out of it, and a span the cover
/// hides read as showing.
fn fine_ring(ring: &[(usize, bool)], fitted: &[FittedPath]) -> Vec<Point> {
    let mut out = Vec::new();
    for &e in ring {
        let path = oriented(fitted, e);
        let mut at = path.start;
        if out.is_empty() {
            out.push(at);
        }
        for s in &path.segments {
            let n = flat_steps(at, s);
            out.extend((1..=n).map(|i| eval_segment(s, at, i as f64 / n as f64)));
            at = s.end();
        }
    }
    out
}

/// Steps of its parameter that keep a segment's chords within [`FLAT_TOL`] of it. A chord
/// over a parameter step `h` strays at most `max|B''|·h²/8`; a cubic's `|B''|` is at most
/// six times its larger second difference of control points, and a circular arc's is
/// `r·Δ²` over its whole sweep `Δ`. At most 1024.
fn flat_steps(a: Point, s: &Segment) -> usize {
    let curvature = match *s {
        Segment::Line(_) => return 1,
        Segment::Cubic(c1, c2, p) => {
            let d1 = sub(add(a, c2), scale(c1, 2.0));
            let d2 = sub(add(c1, p), scale(c2, 2.0));
            6.0 * d1.x.det_hypot(d1.y).max(d2.x.det_hypot(d2.y))
        }
        Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } => {
            let f = arc_ellipse_center(a, rx, ry, phi, large_arc, sweep, end);
            f.rx.max(f.ry) * f.delta * f.delta
        }
    };
    let n = (curvature / (8.0 * FLAT_TOL)).sqrt().ceil();
    if n.is_finite() {
        (n as usize).clamp(1, 1024)
    } else {
        1
    }
}

/// The distance from `q` to the closed polygon `r`, px.
fn ring_distance(q: Point, r: &[Point]) -> f64 {
    let n = r.len();
    (0..n)
        .map(|k| {
            let (a, b) = (r[k], r[(k + 1) % n]);
            let ab = sub(b, a);
            let l2 = dot(ab, ab);
            let t = if l2 > 0.0 {
                (dot(sub(q, a), ab) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            q.dist(add(a, scale(ab, t)))
        })
        .fold(f64::INFINITY, f64::min)
}

/// The signed shoelace area of a closed polygon, px²: `Σ_k (x_k·y_(k+1) - x_(k+1)·y_k) / 2`.
/// Its sign gives the ring's winding, which fixes which side of each edge is the face's.
pub(crate) fn signed_area(r: &[Point]) -> f64 {
    let n = r.len();
    (0..n)
        .map(|k| {
            let q = r[(k + 1) % n];
            r[k].x * q.y - q.x * r[k].y
        })
        .sum::<f64>()
        * 0.5
}

/// Derivative of an arc's ellipse with respect to its angle parameter: for the ellipse
/// `E(θ) = c + R(φ)·(rx cos θ, ry sin θ)`, `E'(θ) = R(φ)·(-rx sin θ, ry cos θ)`, with
/// `R(φ)` the rotation by the ellipse's tilt. Not normalised.
fn arc_deriv(f: &inkvec_fit::curves::ArcFrame, t: f64) -> Point {
    let (sp, cp) = f.phi.det_sin_cos();
    let (x, y) = (-f.rx * t.det_sin(), f.ry * t.det_cos());
    Point::new(cp * x - sp * y, sp * x + cp * y)
}

/// Unit tangents at the start and the end of a segment that starts at `a`, in the
/// direction of travel. A cubic whose control point coincides with its end falls back to
/// the next control point, then to the chord. `None` for a segment of zero length.
fn tangents(a: Point, s: &Segment) -> Option<(Point, Point)> {
    match *s {
        Segment::Line(p) => {
            let t = unit(sub(p, a))?;
            Some((t, t))
        }
        Segment::Cubic(c1, c2, p) => {
            let t0 = unit(sub(c1, a))
                .or_else(|| unit(sub(c2, a)))
                .or_else(|| unit(sub(p, a)))?;
            let t1 = unit(sub(p, c2))
                .or_else(|| unit(sub(p, c1)))
                .or_else(|| unit(sub(p, a)))?;
            Some((t0, t1))
        }
        Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } => {
            let f = arc_ellipse_center(a, rx, ry, phi, large_arc, sweep, end);
            if f.delta == 0.0 {
                let t = unit(sub(end, a))?;
                return Some((t, t));
            }
            let s = f.delta.signum();
            Some((
                unit(scale(arc_deriv(&f, f.theta1), s))?,
                unit(scale(arc_deriv(&f, f.theta1 + f.delta), s))?,
            ))
        }
    }
}

/// The point halfway along a segment that starts at `a`, and the unit tangent there.
fn midpoint(a: Point, s: &Segment) -> Option<(Point, Point)> {
    match *s {
        Segment::Line(p) => Some((scale(add(a, p), 0.5), unit(sub(p, a))?)),
        Segment::Cubic(c1, c2, p) => {
            let m = Point::new(
                (a.x + 3.0 * c1.x + 3.0 * c2.x + p.x) / 8.0,
                (a.y + 3.0 * c1.y + 3.0 * c2.y + p.y) / 8.0,
            );
            // B'(1/2) = 3/4 (c2 + p - a - c1)
            let t = unit(sub(add(c2, p), add(a, c1))).or_else(|| unit(sub(p, a)))?;
            Some((m, t))
        }
        Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } => {
            let f = arc_ellipse_center(a, rx, ry, phi, large_arc, sweep, end);
            if f.delta == 0.0 {
                return Some((scale(add(a, end), 0.5), unit(sub(end, a))?));
            }
            let th = f.theta1 + 0.5 * f.delta;
            Some((f.at(th), unit(scale(arc_deriv(&f, th), f.delta.signum()))?))
        }
    }
}

/// A point and the unit tangent of a cubic at `t`.
fn cubic_at(q: [Point; 4], t: f64) -> (Point, Option<Point>) {
    let u = 1.0 - t;
    let b = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
    let pt = Point::new(
        b[0] * q[0].x + b[1] * q[1].x + b[2] * q[2].x + b[3] * q[3].x,
        b[0] * q[0].y + b[1] * q[1].y + b[2] * q[2].y + b[3] * q[3].y,
    );
    let d = [u * u, 2.0 * u * t, t * t];
    let dv = Point::new(
        d[0] * (q[1].x - q[0].x) + d[1] * (q[2].x - q[1].x) + d[2] * (q[3].x - q[2].x),
        d[0] * (q[1].y - q[0].y) + d[1] * (q[2].y - q[1].y) + d[2] * (q[3].y - q[2].y),
    );
    (pt, unit(dv))
}

/// Parameters at which a moved cubic is checked to have moved outward.
const PROBES: [f64; 7] = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875];

/// A cubic moved by translating each end's leg with that end. Exact for a straight
/// cubic and close for a gently turning one; a turning one offsets its control polygon
/// instead (Tiller and Hanson), each leg moved out along its own normal and the inner
/// control points to where neighbouring legs meet. `None` when neither moves it outward
/// everywhere: two opposite end displacements can cancel in the middle of a cubic that
/// turns far and pull it *into* the lower face -- the brim of `twemoji/1faa3`, one cubic
/// turning 150 degrees, came out with a hairline of ground along it.
///
/// `q` is the cubic's control polygon, `ds`/`de` the moves of its start and end, `delta`
/// the reach (px) and `normal` maps a unit tangent to the outward unit normal. "Gently
/// turning" means the end tangents are within 60 degrees (`t0 · t1 >= 0.5`). Moving the
/// control points by `m0..m3` moves the curve by `Σ b_i(t)·m_i` with the Bernstein weights
/// `b_i`, and the move is accepted when that has a non-negative outward component at every
/// probe. The mitred inner points are `delta·(n_a + n_b)/(1 + n_a·n_b)`, the point `delta`
/// from both adjacent legs (see [`displace_run`]).
///
/// An end that stays is a junction. The other end's move alone would fade along the whole
/// curve, to a sixth of itself three quarters of the way: over 130 px of hair on
/// `noto-emoji/emoji_u1f468_1f3ff_200d_1f393` the page showed through the last forty. So the
/// inner control point beside a junction moves too, by the `4/3·delta` of [`bulge`] or as far
/// as leaves the junction no steeper than a taper does.
fn move_cubic(
    q: [Point; 4],
    ds: Point,
    de: Point,
    delta: f64,
    normal: &dyn Fn(Point) -> Point,
) -> Option<Segment> {
    // The move at `t`, given the moves of the four control points, points outward.
    let outward = |m0: Point, m1: Point, m2: Point, m3: Point, t: f64| -> bool {
        let u = 1.0 - t;
        let b = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
        let m = add(
            add(scale(m0, b[0]), scale(m1, b[1])),
            add(scale(m2, b[2]), scale(m3, b[3])),
        );
        let (_, tan) = cubic_at(q, t);
        tan.is_none_or(|tn| dot(m, normal(tn)) >= 0.0)
    };
    // The curve with its inner control points moved by `m1` and `m2`, those beside a junction
    // by its bow first.
    let bow = |end: Point, a: Point, b: Point| {
        let far = (4.0 / 3.0 * delta).min(a.dist(b) / TAPER);
        let stays = end.x == 0.0 && end.y == 0.0;
        unit(sub(b, a))
            .filter(|_| stays)
            .map(|t| scale(normal(t), far))
    };
    let bows = (bow(ds, q[0], q[1]), bow(de, q[2], q[3]));
    let moved = |m1: Point, m2: Point| {
        let bowed = (bows.0.unwrap_or(m1), bows.1.unwrap_or(m2));
        let fits = |m: &(Point, Point)| PROBES.iter().all(|&t| outward(ds, m.0, m.1, de, t));
        let (m1, m2) = [bowed, (m1, m2)].into_iter().find(fits)?;
        Some(Segment::Cubic(add(q[1], m1), add(q[2], m2), add(q[3], de)))
    };
    let (t0, t1) = (cubic_at(q, 0.0).1, cubic_at(q, 1.0).1);
    let gentle = matches!((t0, t1), (Some(a), Some(b)) if dot(a, b) >= 0.5);
    if let Some(moved) = gentle.then(|| moved(ds, de)).flatten() {
        return Some(moved);
    }
    let legs = [
        unit(sub(q[1], q[0])),
        unit(sub(q[2], q[1])),
        unit(sub(q[3], q[2])),
    ];
    let [Some(l1), Some(l2), Some(l3)] = legs else {
        return None;
    };
    let mitre = |a: Point, b: Point| {
        let (na, nb) = (normal(a), normal(b));
        scale(add(na, nb), delta / (1.0 + dot(na, nb)).max(0.5))
    };
    moved(mitre(l1, l2), mitre(l2, l3))
}

/// An arc starting at `a` with its ends moved by `ds` and `de`: the concentric arc, both
/// radii grown or shrunk by the mean `g` of the two moves, through the moved ends. For a
/// circle that is exact when both ends move the full reach along the arc's own normal,
/// which is what a smooth join hands it. For an ellipse it is never the offset curve, which
/// is no ellipse, but it lies between the two: where the normal makes the angle `t` with the
/// first axis the tangent is `|(rx cos t, ry sin t)|` from the centre, and growing both radii
/// by `g` adds between `g·min(rx, ry)/max(rx, ry)` and, by the triangle inequality, `g`.
///
/// Ends that moved otherwise give a close neighbour of that, so it is checked the way a
/// moved cubic is. `None` unless every probe along it moved outward, by no more than twice
/// the reach, and the arc still sweeps the same way -- an arc whose ends went off the
/// grown ellipse can swing its centre and cut into the lower face.
fn move_arc(
    a: Point,
    seg: &Segment,
    ds: Point,
    de: Point,
    delta: f64,
    normal: &dyn Fn(Point) -> Point,
) -> Option<Segment> {
    let Segment::Arc {
        rx,
        ry,
        phi,
        large_arc,
        sweep,
        end,
    } = *seg
    else {
        return None;
    };
    let f = arc_ellipse_center(a, rx, ry, phi, large_arc, sweep, end);
    if f.delta == 0.0 {
        return None;
    }
    let (mid, t) = midpoint(a, seg)?;
    let away = dot(sub(mid, f.c), normal(t)) > 0.0;
    let grow = 0.5 * (ds.x.det_hypot(ds.y) + de.x.det_hypot(de.y));
    let [rx, ry] = [f.rx, f.ry].map(|r| if away { r + grow } else { r - grow });
    if rx.min(ry) <= 2.0 * grow {
        return None;
    }
    let (a2, e2) = (add(a, ds), add(end, de));
    let moved = Segment::Arc {
        rx,
        ry,
        phi,
        large_arc,
        sweep,
        end: e2,
    };
    let g = arc_ellipse_center(a2, rx, ry, phi, large_arc, sweep, e2);
    if g.delta == 0.0 || g.delta.signum() != f.delta.signum() {
        return None;
    }
    let ok = PROBES.iter().all(|&s| {
        let th = f.theta1 + s * f.delta;
        let (p, q) = (f.at(th), g.at(g.theta1 + s * g.delta));
        let Some(tn) = unit(scale(arc_deriv(&f, th), f.delta.signum())) else {
            return false;
        };
        let m = sub(q, p);
        dot(m, normal(tn)) >= 0.0 && m.x.det_hypot(m.y) <= 2.0 * delta + 1e-9
    });
    ok.then_some(moved)
}

/// One segment starting at `a`, its start moved by `ds` and its end by `de`, each roughly
/// `delta` along `normal`. Lines and cubics move their points; an arc moves to the arc
/// concentric with it (see [`move_arc`]).
fn move_segment(
    a: Point,
    seg: &Segment,
    ds: Point,
    de: Point,
    delta: f64,
    normal: &dyn Fn(Point) -> Point,
) -> Option<Segment> {
    match *seg {
        Segment::Line(p) => Some(Segment::Line(add(p, de))),
        Segment::Cubic(c1, c2, p) => move_cubic([a, c1, c2, p], ds, de, delta, normal),
        Segment::Arc { .. } => move_arc(a, seg, ds, de, delta, normal),
    }
}

/// A segment whose two ends stay put, bowed out by `r` at its middle: a cubic's inner
/// control points moved together, an arc through the same ends with a sagitta `r` larger or
/// smaller. Neither adds a number to the path. `None` for a line, which cannot bow
/// without one, or where the bow would not point outward all along.
///
/// For the cubic: moving both inner control points by a vector `k` moves the curve by
/// `(3(1-t)²t + 3(1-t)t²)·k = 3t(1-t)·k`, which is `3/4·k` at the middle, so
/// `k = 4/3·r·n` (with `n` the outward normal at the middle) moves the middle exactly `r`.
/// Refused when the curve's own normal turns more than 60 degrees from `n` anywhere.
///
/// For a circular arc (not the large-arc branch): the chord `c` stays and the sagitta `s`
/// (the middle's distance from the chord) becomes `s ± r`; the radius through both ends
/// with that sagitta is `R = (c²/4 + s²) / (2s)`. Refused when the new sagitta is under
/// 0.05 px or reaches half the chord, where the short arc would stop being the short arc.
/// An ellipse's arc is the same thing after stretching its second axis until it is a circle.
/// There the middle still moves straight away from the chord, which is no longer along the
/// normal once stretched back, so it moves further by what that loses.
fn bulge(a: Point, seg: &Segment, r: f64, normal: &dyn Fn(Point) -> Point) -> Option<Segment> {
    match *seg {
        Segment::Line(_) => None,
        Segment::Cubic(c1, c2, p) => {
            let (_, t) = midpoint(a, seg)?;
            let n = normal(t);
            // The curve moves by 4t(1-t) of the shift along `n`: all of it at the middle.
            let k = scale(n, 4.0 / 3.0 * r);
            let q = [a, c1, c2, p];
            if PROBES
                .iter()
                .any(|&t| cubic_at(q, t).1.is_some_and(|tn| dot(n, normal(tn)) < 0.5))
            {
                return None;
            }
            Some(Segment::Cubic(add(c1, k), add(c2, k), p))
        }
        Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } => {
            if large_arc {
                return None;
            }
            let f = arc_ellipse_center(a, rx, ry, phi, large_arc, sweep, end);
            if f.delta == 0.0 {
                return None;
            }
            let (mid, t) = midpoint(a, seg)?;
            let circular = seg.is_circular();
            // The frame in which the ellipse is a circle, and back.
            let ((sp, cp), flat) = (f.phi.det_sin_cos(), f.ry / f.rx);
            let round = |p: Point| match circular {
                true => p,
                false => Point::new(cp * p.x + sp * p.y, (cp * p.y - sp * p.x) / flat),
            };
            let back = |p: Point| {
                let y = p.y * flat;
                Point::new(cp * p.x - sp * y, sp * p.x + cp * y)
            };
            let (ra, re, rm) = (round(a), round(end), round(mid));
            let chord = ra.dist(re);
            let foot = scale(add(ra, re), 0.5);
            let sag = rm.dist(foot);
            let r = match circular {
                true => r,
                false => r / dot(back(unit(sub(rm, foot))?), normal(t)).abs().max(0.1),
            };
            // Outward away from the centre deepens the bow; towards it flattens it. The
            // short arc with the same sweep flag stays on the same side of the chord.
            let s2 = if dot(sub(mid, f.c), normal(t)) > 0.0 {
                sag + r
            } else {
                sag - r
            };
            if s2 < 0.05 || s2 >= 0.5 * chord {
                return None;
            }
            let rad = (0.25 * chord * chord + s2 * s2) / (2.0 * s2);
            Some(Segment::Arc {
                rx: rad,
                ry: if circular { rad } else { rad * flat },
                phi,
                large_arc: false,
                sweep,
                end,
            })
        }
    }
}

/// The run's spans in order, each with the index of the edge it belongs to. A long
/// straight span at either end of the run gains a vertex a few reaches in from the
/// junction, so it reaches full depth there rather than only at its far end: a spoke of a
/// pie tapers over six pixels, not fifty. Only where the upper face is thick enough there
/// to hide it; one that comes to a point at the junction is so further in, and the taper is
/// twice as long or four times. (Along the flat side of a lens, 212 px on
/// `noto-emoji/emoji_u1f468_1f3ff_200d_1f393`, the page showed from end to end.) A run that is a
/// whole ring (`looped`) has no junction to come off.
fn spans(
    paths: &[FittedPath],
    looped: bool,
    delta: f64,
    normal: &dyn Fn(Point) -> Point,
    inside_u: &dyn Fn(Point) -> bool,
) -> Vec<(Segment, usize)> {
    let j0 = paths[0].start;
    let mut segs: Vec<(Segment, usize)> = Vec::new();
    for (i, p) in paths.iter().enumerate() {
        segs.extend(p.segments.iter().map(|s| (s.clone(), i)));
    }
    if looped {
        return segs;
    }
    // Where the taper off the junction `j` ends on the straight way to `far`, `side` being
    // the way out from it. Halfway there it is half as far out.
    let knee = |j: Point, far: Point, side: Point| {
        let (l, along) = (j.dist(far), unit(sub(far, j))?);
        let hides = |t: f64, out: f64| {
            let at = add(j, scale(along, t));
            inside_u(add(at, scale(side, out + CLEARANCE)))
        };
        std::iter::successors(Some(TAPER * delta), |t| Some(2.0 * t))
            .take_while(|t| l > 3.0 * t)
            .find(|t| hides(*t, delta) && hides(0.5 * t, 0.5 * delta))
            .map(|t| add(j, scale(along, t)))
    };
    if let Some(&(Segment::Line(p), e)) = segs.last() {
        let a = if segs.len() >= 2 {
            segs[segs.len() - 2].0.end()
        } else {
            j0
        };
        if let Some(at) = unit(sub(p, a)).and_then(|t| knee(p, a, normal(t))) {
            let n = segs.len();
            segs.insert(n - 1, (Segment::Line(at), e));
        }
    }
    if let Some(&(Segment::Line(p), e)) = segs.first() {
        if let Some(at) = unit(sub(p, j0)).and_then(|t| knee(j0, p, normal(t))) {
            segs.insert(0, (Segment::Line(at), e));
        }
    }
    segs
}

/// Move one run -- consecutive edges of the lower face with one upper neighbour, oriented
/// as the lower face walks them -- `delta` into the upper face, its two ends pinned. One
/// path per edge, or `None` when nothing could be moved safely.
///
/// `sgn` is the sign of the lower ring's signed area and fixes the outward normal
/// `n(t) = sgn·(t.y, -t.x)` of a unit tangent `t`; `inside_u` and `inside_v` test a point
/// against the upper and the lower face.
///
/// Each span first gets its own reach: the full `delta`, half of it, or nothing, the
/// largest for which its middle, moved, is still [`CLEARANCE`] inside the upper face. Each
/// interior vertex then moves along the mitre of the two spans'
/// normals `n1`, `n2`: the point at distance `a` from both offset lines is
/// `a·(n1 + n2)/(1 + n1·n2)`, with the denominator floored at 0.5 so a sharp corner moves
/// at most `2a`; `a` is the smaller of the two spans' reaches, halved or dropped if the
/// corner would not be hidden. Spans whose ends both stay [`bulge`]; the others move
/// ([`move_segment`]).
///
/// A span that cannot move so, or that would cut into the lower face, is asked for half its
/// reach, and then keeps its ends where they are and bows if it can ([`Hold`]). Its
/// neighbours taper to it. Until then one such span left the whole run as it was, and the
/// ground showed all along it (round the thumb of `twemoji/1f91c-1f3fe`).
///
/// A run that is a whole ring (`looped`) has no pinned ends, and the vertex where it begins moves
/// like every other: a shape inside its own outline.
fn displace_run(
    paths: &[FittedPath],
    looped: bool,
    sgn: f64,
    delta: f64,
    inside_u: &dyn Fn(Point) -> bool,
    inside_v: &dyn Fn(Point) -> bool,
) -> Option<Vec<FittedPath>> {
    // Outward normal: the lower face lies to the left of travel when its ring's signed
    // area is positive.
    let normal = |t: Point| scale(Point::new(t.y, -t.x), sgn);
    let j0 = paths[0].start;

    let segs = spans(paths, looped, delta, &normal, inside_u);

    let m = segs.len();
    let mut verts = Vec::with_capacity(m + 1);
    verts.push(j0);
    for (s, _) in &segs {
        verts.push(s.end());
    }
    let tans: Vec<(Point, Point)> = (0..m)
        .map(|i| tangents(verts[i], &segs[i].0))
        .collect::<Option<_>>()?;

    // It has to be hidden, so each span reaches only as far as the upper face beside it is
    // thick enough to cover with room to spare: the whole reach, half, or not at all. A
    // span that cannot move pins its ends and its neighbours taper to it, rather than one
    // thin stretch -- the tail of an outline where it meets another -- costing the run.
    let reach: Vec<f64> = (0..m)
        .map(|i| {
            let Some((mid, t)) = midpoint(verts[i], &segs[i].0) else {
                return 0.0;
            };
            // A line off a junction is only half as far out at its middle.
            let tapers = !looped && (i == 0 || i + 1 == m) && matches!(segs[i].0, Segment::Line(_));
            let share = if tapers { 0.5 } else { 1.0 };
            [delta, 0.5 * delta]
                .into_iter()
                .find(|&a| inside_u(add(mid, scale(normal(t), share * a + CLEARANCE))))
                .unwrap_or(0.0)
        })
        .collect();
    let run = Run {
        looped,
        segs: &segs,
        verts: &verts,
        tans: &tans,
        reach: &reach,
        normal: &normal,
        inside_u,
        inside_v,
    };
    // Every pass that fails holds one span more, so there is a last one.
    let mut hold = vec![Hold::Free; m];
    let moved = loop {
        match run.moved(&hold) {
            Ok(moved) => break moved,
            Err(i) => hold[i] = hold[i].tighter(),
        }
    };
    if moved.iter().all(Option::is_none) {
        return None;
    }

    let mut out: Vec<FittedPath> = paths
        .iter()
        .map(|p| FittedPath {
            start: p.start,
            segments: Vec::new(),
            closed: p.closed,
        })
        .collect();
    for (moved, (seg, e)) in moved.into_iter().zip(&segs) {
        out[*e].segments.push(moved.unwrap_or_else(|| seg.clone()));
    }
    // Every edge after the first starts where the previous one now ends.
    for i in 1..out.len() {
        let prev_end = out[i - 1].end();
        out[i].start = prev_end;
    }
    if looped {
        out[0].start = out[out.len() - 1].end();
    }
    Some(out)
}

/// [`displace_run`] by `delta`, or by half of it where nothing in the run can move so far: a
/// straight edge between two junctions may be too short for two full tapers, or its cover too
/// thin.
fn displace_or_half(
    paths: &[FittedPath],
    looped: bool,
    sgn: f64,
    delta: f64,
    inside_u: &dyn Fn(Point) -> bool,
    inside_v: &dyn Fn(Point) -> bool,
) -> Option<Vec<FittedPath>> {
    [delta, 0.5 * delta]
        .into_iter()
        .find_map(|d| displace_run(paths, looped, sgn, d, inside_u, inside_v))
}

/// How a span of a run is held back from the move the others make.
#[derive(Clone, Copy, PartialEq)]
enum Hold {
    /// Not at all.
    Free,
    /// It moves by half its reach.
    Half,
    /// Its ends stay.
    Ends,
}

impl Hold {
    fn tighter(self) -> Self {
        match self {
            Hold::Free => Hold::Half,
            Hold::Half | Hold::Ends => Hold::Ends,
        }
    }
}

/// A run and what there is to know of its spans: see [`displace_run`].
struct Run<'a> {
    /// The run is a whole ring: its first vertex is its last one.
    looped: bool,
    segs: &'a [(Segment, usize)],
    /// Where span `i` starts, and the run's end.
    verts: &'a [Point],
    /// The unit tangents at a span's two ends.
    tans: &'a [(Point, Point)],
    reach: &'a [f64],
    normal: &'a dyn Fn(Point) -> Point,
    inside_u: &'a dyn Fn(Point) -> bool,
    inside_v: &'a dyn Fn(Point) -> bool,
}

impl Run<'_> {
    /// How far each vertex moves. The run's ends are junctions and stay, unless it is a ring.
    fn shifts(&self, hold: &[Hold]) -> Vec<Point> {
        let (m, zero) = (self.segs.len(), Point::new(0.0, 0.0));
        let normal = self.normal;
        let reach = |i: usize| match hold[i] {
            Hold::Free => self.reach[i],
            Hold::Half => 0.5 * self.reach[i],
            Hold::Ends => 0.0,
        };
        let mut disp = vec![zero; m + 1];
        for i in usize::from(!self.looped)..m {
            let before = (i + m - 1) % m;
            // A mitred offset at a corner between two spans, never more than twice the reach.
            let (n1, n2) = (normal(self.tans[before].1), normal(self.tans[i].0));
            let s = 1.0 + dot(n1, n2);
            let mitre = scale(add(n1, n2), 1.0 / s.max(0.5));
            let a = reach(before).min(reach(i));
            let hidden = |d: &Point| {
                let l = d.x.det_hypot(d.y);
                unit(*d).is_some_and(|dir| {
                    (self.inside_u)(add(self.verts[i], scale(dir, l + CLEARANCE)))
                })
            };
            disp[i] = [a, 0.5 * a]
                .into_iter()
                .filter(|&a| a > 0.0)
                .map(|a| scale(mitre, a))
                .find(hidden)
                .unwrap_or(zero);
        }
        if self.looped {
            disp[m] = disp[0];
        }
        disp
    }

    /// Every span moved, `None` for one that stays; or the first that has to be held back
    /// further. A bow that would cut into the lower face's own side is only left out.
    fn moved(&self, hold: &[Hold]) -> Result<Vec<Option<Segment>>, usize> {
        let disp = self.shifts(hold);
        let still = |d: Point| d.x == 0.0 && d.y == 0.0;
        let one = |i: usize| {
            let (ds, de, seg) = (disp[i], disp[i + 1], &self.segs[i].0);
            let (a, reach) = (self.verts[i], self.reach[i]);
            let cuts =
                |s: &Segment| midpoint(add(a, ds), s).is_none_or(|(m, _)| (self.inside_v)(m));
            if still(ds) && still(de) {
                let bow = (reach > 0.0).then(|| bulge(a, seg, reach, self.normal));
                return Ok(bow.flatten().filter(|b| !cuts(b)));
            }
            move_segment(a, seg, ds, de, reach, self.normal)
                .filter(|s| !cuts(s))
                .map(Some)
                .ok_or(i)
        };
        (0..self.segs.len()).map(one).collect()
    }
}

/// The edges each lower face has to move, and where to: [`Underlap::face`] of every painted
/// face, in the order they are painted in. `delta <= 0` moves nothing.
pub(crate) fn underlap(f: &Faces, delta: f64) -> Overrides {
    let mut out = Overrides::new();
    if delta <= 0.0 {
        return out;
    }
    let lap = Underlap::new(f, delta);
    for v in 0..f.order.len() {
        let zv = f.z.get(v).copied().flatten();
        let above = |u: usize| f.z.get(u).copied().flatten() > zv;
        if zv.is_some() {
            out.extend(lap.face(v, &above));
        }
    }
    out
}

/// The faces, with what every face's underlap needs of all of them.
pub(crate) struct Underlap<'a> {
    faces: &'a Faces<'a>,
    /// The faces whose rings hold each edge.
    owners: HashMap<usize, Vec<usize>>,
    /// Per face that can hide another, the rings that bound it ([`fine_ring`]).
    covers: Vec<Vec<Vec<Point>>>,
    /// How far to reach, px.
    delta: f64,
}

impl<'a> Underlap<'a> {
    /// `faces`, reaching `delta` px.
    pub(crate) fn new(faces: &'a Faces<'a>, delta: f64) -> Self {
        let mut owners: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, face) in faces.order.iter().enumerate() {
            for ring in face {
                for &(e, _) in ring {
                    owners.entry(e).or_default().push(i);
                }
            }
        }
        let covers = (faces.order.iter().enumerate())
            .map(|(u, face)| match faces.upper_ok.get(u) {
                Some(true) => (faces.outer[u].iter())
                    .map(|&k| fine_ring(&face[k], faces.fitted))
                    .collect(),
                _ => Vec::new(),
            })
            .collect();
        Self {
            faces,
            owners,
            covers,
            delta,
        }
    }

    /// The edges face `v` has to move, and where to, under the faces painted `above` it.
    ///
    /// For each ring it draws (of at least 1 px² area), each edge is paired with the face
    /// across it when that face `u` is the edge's only other owner, may be reached under, is
    /// painted later, is not already above `v`'s paint, and the pair's seam would show
    /// ([`FAINT_SEAM`]). Maximal runs of consecutive edges with the same `u` are moved
    /// together by [`displace_or_half`].
    pub(crate) fn face(&self, v: usize, above: &dyn Fn(usize) -> bool) -> Overrides {
        let (f, owners, delta) = (self.faces, &self.owners, self.delta);
        let mut out = Overrides::new();
        if !f.lower_ok.get(v).copied().unwrap_or(false) {
            return out;
        }
        for &k in &f.drawn[v] {
            let ring = &f.order[v][k];
            let n = ring.len();
            let area = signed_area(&f.pts[v][k]);
            if area.abs() < 1.0 {
                continue;
            }
            // Both faces themselves, not the nesting's coarse polygons of them ([`fine_ring`]);
            // a point on its outline is not inside.
            let fine_v = fine_ring(ring, f.fitted);
            // The upper face across each edge, where that edge needs mending.
            let need: Vec<Option<usize>> = ring
                .iter()
                .map(|&(e, _)| {
                    let own = owners.get(&e)?;
                    if own.len() != 2 {
                        return None;
                    }
                    let u = *own.iter().find(|&&o| o != v)?;
                    (f.upper_ok.get(u).copied().unwrap_or(false)
                        && above(u)
                        && !(f.under)(v, u)
                        && (f.contrast)(v, u) >= FAINT_SEAM)
                        .then_some(u)
                })
                .collect();
            // One face all round, such as the outline of a shape around its inside.
            let looped = need[0].is_some() && need.iter().all(|u| *u == need[0]);
            let starts: Vec<usize> = match looped {
                true => vec![0],
                false => (0..n)
                    .filter(|&p| need[p].is_some() && need[(p + n - 1) % n] != need[p])
                    .collect(),
            };
            for &s in &starts {
                let Some(u) = need[s] else { continue };
                let mut len = 1;
                while len < n && need[(s + len) % n] == need[s] {
                    len += 1;
                }
                let positions: Vec<usize> = (0..len).map(|i| (s + i) % n).collect();
                let paths: Vec<FittedPath> = positions
                    .iter()
                    .map(|&p| oriented(f.fitted, ring[p]))
                    .collect();
                if paths.iter().any(|p| p.segments.is_empty())
                    || looped && paths[0].start.dist(paths[n - 1].end()) > 1e-9
                {
                    continue;
                }
                let inside_u = |q: Point| self.covers[u].iter().any(|r| point_in_ring(q, r));
                let inside_v = |q: Point| {
                    point_in_ring(q, &fine_v) && ring_distance(q, &fine_v) > 2.0 * FLAT_TOL
                };
                let sgn = area.signum();
                let moved = displace_or_half(&paths, looped, sgn, delta, &inside_u, &inside_v);
                for (&p, path) in positions.iter().zip(moved.into_iter().flatten()) {
                    out.insert((v, ring[p].0), path);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line_path(a: Point, b: Point) -> FittedPath {
        FittedPath {
            start: a,
            segments: vec![Segment::Line(b)],
            closed: false,
        }
    }

    /// Two 40-pixel-tall rectangles side by side, the lower one on the left: its shared
    /// edge moves right, into the upper one, tapering in from the two junctions.
    #[test]
    fn a_long_shared_edge_moves_into_the_upper_face_and_tapers_to_its_ends() {
        // The left face walks its ring counter-clockwise in y-up terms, so the shared edge
        // x = 4 runs upward from (4,0) to (4,40) with the face on its left.
        let shared = line_path(Point::new(4.0, 0.0), Point::new(4.0, 40.0));
        let inside_u = |q: Point| q.x > 4.0 && q.x < 8.0 && q.y > 0.0 && q.y < 40.0;
        let inside_v = |q: Point| q.x > 0.0 && q.x < 4.0 && q.y > 0.0 && q.y < 40.0;
        let moved = displace_run(&[shared], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
        let ends: Vec<Point> = moved[0].segments.iter().map(|s| s.end()).collect();
        assert_eq!(moved[0].start, Point::new(4.0, 0.0));
        assert_eq!(ends.len(), 3, "{ends:?}");
        assert!(ends[0].dist(Point::new(4.5, 6.0)) < 1e-9, "{ends:?}");
        assert!(ends[1].dist(Point::new(4.5, 34.0)) < 1e-9, "{ends:?}");
        assert!(ends[2].dist(Point::new(4.0, 40.0)) < 1e-9, "{ends:?}");
    }

    /// A shape inside its own outline shares its whole ring with one face, so there is no junction
    /// where a run could begin, and it was left out: the page showed all round it
    /// (`openmoji/1F49B`). It moves all round, the vertex where it begins too, and a rectangle
    /// written as one grows by the same.
    #[test]
    fn a_shape_reaches_under_the_outline_all_round_it() {
        let at = |x: f64, y: f64| Point::new(x, y);
        let square = |lo: f64, hi: f64| FittedPath {
            start: at(lo, lo),
            segments: [at(hi, lo), at(hi, hi), at(lo, hi), at(lo, lo)]
                .map(Segment::Line)
                .to_vec(),
            closed: true,
        };
        let fitted = [square(10.0, 30.0), square(6.0, 34.0)];
        let order: Vec<FaceRings> = vec![
            vec![vec![(0, false)]],
            vec![vec![(1, false)], vec![(0, true)]],
        ];
        let pts: Vec<Vec<Vec<Point>>> = (order.iter())
            .map(|f| f.iter().map(|r| fine_ring(r, &fitted)).collect())
            .collect();
        let faces = Faces {
            order: &order,
            fitted: &fitted,
            pts: &pts,
            drawn: &[vec![0], vec![0]],
            outer: &[vec![0], vec![0]],
            z: &[Some(0), Some(1)],
            lower_ok: &[true, true],
            upper_ok: &[true, true],
            contrast: &|_, _| 1.0,
            under: &|_, _| false,
        };
        let moved = underlap(&faces, 0.5);
        assert_eq!(moved.len(), 1);
        let is = &moved[&(0, 0)];
        assert_eq!(is.start, at(9.5, 9.5));
        let ends: Vec<Point> = is.segments.iter().map(Segment::end).collect();
        assert_eq!(
            ends,
            [at(30.5, 9.5), at(30.5, 30.5), at(9.5, 30.5), at(9.5, 9.5)]
        );
        assert!((least_move(&fitted[0], is) - 0.5).abs() < 1e-9);
    }

    /// A straight edge between two junctions too short for two full tapers reaches half as
    /// far with tapers half as long. For a while it did not move at all, and the page showed
    /// along every straight border of 9 to 18 px (`synthetic/mosaic_grid6`, 128 px).
    #[test]
    fn a_short_straight_edge_moves_half_as_far() {
        let shared = line_path(Point::new(4.0, 0.0), Point::new(4.0, 15.0));
        let inside_u = |q: Point| q.x > 4.0 && q.x < 8.0 && q.y > 0.0 && q.y < 15.0;
        let inside_v = |q: Point| q.x > 0.0 && q.x < 4.0 && q.y > 0.0 && q.y < 15.0;
        let moved = displace_or_half(&[shared], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
        let ends: Vec<Point> = moved[0].segments.iter().map(|s| s.end()).collect();
        let want = [(4.25, 3.0), (4.25, 12.0), (4.0, 15.0)].map(|(x, y)| Point::new(x, y));
        assert_eq!(ends.len(), 3, "{ends:?}");
        assert!(
            ends.iter().zip(want).all(|(a, b)| a.dist(b) < 1e-9),
            "{ends:?}"
        );
    }

    /// Under a cover that comes to a point at both junctions the tapers are longer: the first
    /// 6 px of this one are too thin to hide anything, and the edge used to stay where it was.
    #[test]
    fn a_straight_edge_moves_under_a_lens() {
        let shared = line_path(Point::new(0.0, 0.0), Point::new(0.0, 200.0));
        let thick = |y: f64| 0.15 * y.min(200.0 - y);
        let inside_u = |q: Point| q.x > 0.0 && q.x < thick(q.y);
        let inside_v = |q: Point| q.x < 0.0 && q.y > 0.0 && q.y < 200.0;
        let moved = displace_run(&[shared], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
        let ends: Vec<Point> = moved[0].segments.iter().map(|s| s.end()).collect();
        let want = [(0.5, 12.0), (0.5, 188.0), (0.0, 200.0)].map(|(x, y)| Point::new(x, y));
        assert_eq!(ends.len(), 3, "{ends:?}");
        assert!(
            ends.iter().zip(want).all(|(a, b)| a.dist(b) < 1e-9),
            "{ends:?}"
        );
    }

    /// A curve that ends in a junction is out at full reach until near it, not only where it
    /// begins. The page showed through along the last third of such curves.
    #[test]
    fn a_curve_into_a_junction_keeps_its_reach() {
        let at = |x: f64, y: f64| Point::new(x, y);
        let q = [at(0.0, 0.0), at(0.0, 40.0), at(8.0, 80.0), at(20.0, 120.0)];
        let normal = |t: Point| Point::new(t.y, -t.x);
        let reach = |ds: Point, de: Point, t: f64| {
            let Some(Segment::Cubic(c1, c2, p)) = move_cubic(q, ds, de, 0.5, &normal) else {
                panic!("it can move");
            };
            let (was, tan) = cubic_at(q, t);
            let (is, _) = cubic_at([add(q[0], ds), c1, c2, p], t);
            dot(sub(is, was), normal(tan.unwrap()))
        };
        let zero = at(0.0, 0.0);
        let (out0, out1) = (
            at(0.5, 0.0),
            scale(normal(unit(at(12.0, 40.0)).unwrap()), 0.5),
        );
        for t in [0.25, 0.5, 0.75] {
            for r in [reach(out0, zero, t), reach(zero, out1, t)] {
                assert!((0.35..0.55).contains(&r), "{r} at {t}");
            }
        }
        // As steep as a taper at the most, off a short leg too.
        let short = [q[0], q[1], at(18.8, 116.0), q[3]];
        let moved = move_cubic(short, out0, zero, 0.5, &normal);
        let Some(Segment::Cubic(_, c2, p)) = moved else {
            panic!("it can move")
        };
        assert_eq!(p, q[3]);
        assert!(c2.dist(short[2]) <= short[2].dist(p) / TAPER + 1e-9);
    }

    /// A face too thin to hide the reach is left alone.
    #[test]
    fn nothing_moves_under_a_face_too_thin_to_hide_it() {
        let shared = line_path(Point::new(4.0, 0.0), Point::new(4.0, 40.0));
        let inside_u = |q: Point| q.x > 4.0 && q.x < 4.6 && q.y > 0.0 && q.y < 40.0;
        let inside_v = |q: Point| q.x > 0.0 && q.x < 4.0 && q.y > 0.0 && q.y < 40.0;
        assert!(displace_run(&[shared], false, 1.0, 0.5, &inside_u, &inside_v).is_none());
    }

    /// An arc keeps its ends and bows out by the reach at its middle: still one arc, with
    /// the same ends and a larger sagitta.
    #[test]
    fn an_arc_between_two_junctions_bows_into_the_upper_face() {
        // Quarter circle of radius 10 about the origin from (10,0) to (0,10), sweep=true
        // (increasing angle). The lower face is the disc, whose ring runs this way with
        // positive signed area, so the upper face lies outside the circle.
        let arc = FittedPath {
            start: Point::new(10.0, 0.0),
            segments: vec![Segment::Arc {
                rx: 10.0,
                ry: 10.0,
                phi: 0.0,
                large_arc: false,
                sweep: true,
                end: Point::new(0.0, 10.0),
            }],
            closed: false,
        };
        let inside_u = |q: Point| {
            let r = q.x.hypot(q.y);
            r > 10.0 && r < 20.0
        };
        let inside_v = |q: Point| q.x.hypot(q.y) < 10.0;
        let moved = displace_run(&[arc], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
        let segs = &moved[0].segments;
        assert_eq!(segs.len(), 1, "{segs:?}");
        assert!(matches!(segs[0], Segment::Arc { end, .. } if end == Point::new(0.0, 10.0)));
        let (mid, _) = midpoint(Point::new(10.0, 0.0), &segs[0]).unwrap();
        assert!((mid.x.hypot(mid.y) - 10.5).abs() < 1e-9, "{mid:?}");
    }

    /// Where an arc meets a line smoothly, their shared point moves with the run and the
    /// arc becomes the concentric one through it. Pinning it -- which is what arcs used to
    /// do -- left the reach tapering to nothing there, and on the Noto princess's hair that
    /// stub of unmended edge was the one hairline the gradient faces still showed.
    #[test]
    fn a_smooth_join_with_an_arc_moves_with_the_run() {
        // Quarter circle of radius 10 from (10,0) to (0,10), then the line tangent to it
        // there, which runs in -x to (-30,10).
        let run = FittedPath {
            start: Point::new(10.0, 0.0),
            segments: vec![
                Segment::Arc {
                    rx: 10.0,
                    ry: 10.0,
                    phi: 0.0,
                    large_arc: false,
                    sweep: true,
                    end: Point::new(0.0, 10.0),
                },
                Segment::Line(Point::new(-30.0, 10.0)),
            ],
            closed: false,
        };
        // Lower face inside (the disc and the band under the line); upper face outside.
        let inside_v = |q: Point| {
            if q.x >= 0.0 {
                q.x.hypot(q.y) < 10.0 && q.y > 0.0
            } else {
                q.x > -30.0 && q.y > 0.0 && q.y < 10.0
            }
        };
        let inside_u = |q: Point| {
            let outer = if q.x >= 0.0 {
                q.x.hypot(q.y) < 20.0
            } else {
                q.x > -30.0 && q.y < 20.0
            };
            outer && !inside_v(q) && q.y > 0.0
        };
        let moved = displace_run(&[run], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
        let segs = &moved[0].segments;
        let Segment::Arc { rx, end, .. } = segs[0] else {
            panic!("{segs:?}");
        };
        assert!((rx - 10.25).abs() < 1e-9, "{segs:?}");
        assert!(end.dist(Point::new(0.0, 10.5)) < 1e-9, "{segs:?}");
    }

    /// The light wedge beside the thumb of `twemoji/1f91c-1f3fe`, where a curve runs into a tip: moved
    /// the whole reach, the curve would cut into the wedge. It used to leave the whole outline as
    /// it was, 17 pieces, with the page showing all along it.
    #[test]
    fn a_piece_that_cannot_move_does_not_keep_the_others() {
        let run = FittedPath {
            start: Point::new(374.4, 266.68),
            segments: vec![
                Segment::Line(Point::new(376.39, 263.72)),
                Segment::Cubic(
                    Point::new(387.57, 234.89),
                    Point::new(381.07, 213.0),
                    Point::new(380.57, 213.33),
                ),
                Segment::Line(Point::new(342.65, 306.31)),
            ],
            closed: false,
        };
        let wedge = fine_ring(&[(0, false)], std::slice::from_ref(&run));
        let area = signed_area(&wedge);
        let inside_v =
            |q: Point| point_in_ring(q, &wedge) && ring_distance(q, &wedge) > 2.0 * FLAT_TOL;
        let inside_u = |q: Point| !point_in_ring(q, &wedge);
        let moved = displace_run(
            std::slice::from_ref(&run),
            false,
            area.signum(),
            0.5,
            &inside_u,
            &inside_v,
        )
        .expect("two of the three can move");
        // The curve keeps to half the reach, and the long side beside it goes with it.
        let tip = (moved[0].segments.iter())
            .find(|s| matches!(s, Segment::Cubic(..)))
            .map(Segment::end)
            .expect("the curve is still there");
        let off = tip.dist(Point::new(380.57, 213.33));
        assert!((0.2..0.3).contains(&off), "{moved:?}");
    }

    /// The part of the ellipse with radii 30 and 12, its first axis turned by `phi`, from the
    /// angle `from` to `to`: where it starts, and the arc.
    fn elliptic(phi: f64, from: f64, to: f64) -> (Point, Segment) {
        let f = inkvec_fit::curves::ArcFrame {
            c: Point::new(0.0, 0.0),
            rx: 30.0,
            ry: 12.0,
            phi,
            theta1: from,
            delta: to - from,
        };
        let arc = Segment::Arc {
            rx: 30.0,
            ry: 12.0,
            phi,
            large_arc: false,
            sweep: true,
            end: f.at(to),
        };
        (f.at(from), arc)
    }

    /// How far outside the ellipse of [`elliptic`] a point is, along the ellipse's normal
    /// near it; negative inside.
    fn outside(phi: f64, p: Point) -> f64 {
        let on = |i: i32| {
            let (s, c) = (f64::from(i) * 1e-4).sin_cos();
            let (sp, cp) = phi.sin_cos();
            let (x, y) = (30.0 * c, 12.0 * s);
            Point::new(cp * x - sp * y, sp * x + cp * y)
        };
        let d = (0..62_832).map(|i| p.dist(on(i))).fold(f64::MAX, f64::min);
        let (sp, cp) = phi.sin_cos();
        let (x, y) = ((cp * p.x + sp * p.y) / 30.0, (cp * p.y - sp * p.x) / 12.0);
        d.copysign(x * x + y * y - 1.0)
    }

    /// An ellipse's arc between two junctions bows by the reach at its middle, outward and,
    /// where the upper face is the inner one, inward.
    #[test]
    fn an_elliptic_arc_bows_by_the_reach() {
        for (phi, from, to) in [(0.0, 0.3, 1.4), (0.6, 0.2, 1.9), (-1.1, 2.0, 4.1)] {
            let (a, arc) = elliptic(phi, from, to);
            for side in [1.0, -1.0] {
                let normal = |t: Point| scale(Point::new(t.y, -t.x), side);
                let b = bulge(a, &arc, 0.5, &normal).expect("bows");
                assert_eq!(b.end(), arc.end());
                let ((m0, t), (m1, _)) = (midpoint(a, &arc).unwrap(), midpoint(a, &b).unwrap());
                assert!((dot(sub(m1, m0), normal(t)) - 0.5).abs() < 1e-9);
                for i in 1..16 {
                    let d = side * outside(phi, eval_segment(&b, a, f64::from(i) / 16.0));
                    assert!(d > 0.0 && d < 0.75, "{phi} {side} {i}: {d}");
                }
            }
        }
    }

    /// A run holding an ellipse's arc moves whole. It used to stay where it was from end to
    /// end, and the ground showed along all of it: `simple-icons/osano` at 512 px on white.
    #[test]
    fn an_elliptic_arc_moves_with_its_run() {
        for phi in [0.0, 0.6, -1.1] {
            let (a, first) = elliptic(phi, 0.3, 1.2);
            let (_, second) = elliptic(phi, 1.2, 2.3);
            let run = FittedPath {
                start: a,
                segments: vec![first, second],
                closed: false,
            };
            let inside_v = |q: Point| outside(phi, q) < 0.0;
            let inside_u = |q: Point| (0.0..8.0).contains(&outside(phi, q));
            let moved = displace_run(&[run], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
            let mut at = moved[0].start;
            assert_eq!(moved[0].segments.len(), 2);
            for (n, s) in moved[0].segments.iter().enumerate() {
                for i in 1..8 {
                    let d = outside(phi, eval_segment(s, at, f64::from(i) / 8.0));
                    assert!(d > 0.0 && d < 0.6, "{phi}, arc {n} at {i}/8: {d}");
                }
                at = s.end();
            }
            assert!((outside(phi, moved[0].segments[0].end()) - 0.5).abs() < 1e-6);
        }
    }

    /// A cubic pinned at both ends bows by moving its two inner control points: its middle
    /// moves exactly the reach, its ends not at all, and it gains no numbers.
    #[test]
    fn a_cubic_between_two_junctions_bows_without_new_points() {
        let a = Point::new(0.0, 0.0);
        let seg = Segment::Cubic(
            Point::new(10.0, 1.0),
            Point::new(20.0, 1.0),
            Point::new(30.0, 0.0),
        );
        // Lower face below (y < curve), walked left to right with it on the right: sgn -1.
        let normal = |t: Point| scale(Point::new(t.y, -t.x), -1.0);
        let b = bulge(a, &seg, 0.5, &normal).unwrap();
        let (m0, _) = midpoint(a, &seg).unwrap();
        let (m1, _) = midpoint(a, &b).unwrap();
        assert!((m1.y - m0.y - 0.5).abs() < 1e-9 && (m1.x - m0.x).abs() < 1e-9);
        assert_eq!(b.end(), Point::new(30.0, 0.0));
    }

    /// The lower face reaches under its cover along one long curve that bulges out of the
    /// cover: the parting of the hair of `noto-emoji/emoji_u1f64b_1f3fe_200d_2640`, where
    /// the nesting's polygon of the cover runs 3.7 px inside it and the page showed through.
    #[test]
    fn a_long_curve_moves_under_the_cover_it_bulges_out_of() {
        let (a, b) = (Point::new(144.26, 107.55), Point::new(415.85, 201.91));
        let path = |start: Point, segments: Vec<Segment>| FittedPath {
            start,
            segments,
            closed: false,
        };
        let shared = Segment::Cubic(Point::new(255.57, 2.81), Point::new(382.57, 74.72), b);
        let by = |y: f64| {
            let corners = [Point::new(b.x, y), Point::new(a.x, y), a];
            path(b, corners.map(Segment::Line).to_vec())
        };
        // Face 0 above the curve, face 1 below it and painted over face 0.
        let fitted = [path(a, vec![shared]), by(0.0), by(400.0)];
        let order: Vec<FaceRings> = vec![
            vec![vec![(0, false), (1, false)]],
            vec![vec![(0, false), (2, false)]],
        ];
        let pts: Vec<Vec<Vec<Point>>> = (order.iter())
            .map(|f| (f.iter().map(|r| crate::rings::ring_points(r, &fitted))).collect())
            .collect();
        let moved = underlap(
            &Faces {
                order: &order,
                fitted: &fitted,
                pts: &pts,
                drawn: &[vec![0], vec![0]],
                outer: &[vec![0], vec![0]],
                z: &[Some(0), Some(1)],
                lower_ok: &[true, true],
                upper_ok: &[true, true],
                contrast: &|_, _| 1.0,
                under: &|_, _| false,
            },
            0.5,
        );
        let edge = moved.get(&(0, 0)).expect("the shared edge moves");
        let mid = |e: &FittedPath| midpoint(e.start, &e.segments[0]).unwrap().0;
        assert!((mid(edge).dist(mid(&fitted[0])) - 0.5).abs() < 1e-6);
        assert!(mid(edge).y > mid(&fitted[0]).y);
    }

    /// The lower face's polygon follows a long, far-turning cubic to within `FLAT_TOL`, where
    /// the nesting's four points per curve leave its middle half a pixel off.
    #[test]
    fn the_lower_face_is_flattened_close_to_its_curves() {
        // The cubic of `noto-emoji/emoji_u1f3c4_1f3fe` between two extrema, closed by a line.
        let a = Point::new(183.43, 207.42);
        let cubic = Segment::Cubic(
            Point::new(187.34, 194.13),
            Point::new(198.76, 163.49),
            Point::new(239.90, 163.49),
        );
        let path = FittedPath {
            start: a,
            segments: vec![cubic.clone(), Segment::Line(a)],
            closed: true,
        };
        let fine = fine_ring(&[(0, false)], std::slice::from_ref(&path));
        let mid = eval_segment(&cubic, a, 0.5);
        assert!(
            ring_distance(mid, &fine) <= FLAT_TOL,
            "{}",
            ring_distance(mid, &fine)
        );
        let coarse = crate::rings::ring_points(&vec![(0, false)], std::slice::from_ref(&path));
        assert!(
            ring_distance(mid, &coarse) > 0.3,
            "{}",
            ring_distance(mid, &coarse)
        );
        // A point on the outline is not inside it; one well inside is.
        assert!(!(point_in_ring(mid, &fine) && ring_distance(mid, &fine) > 2.0 * FLAT_TOL));
        assert!(point_in_ring(Point::new(200.0, 190.0), &fine));
    }
}
