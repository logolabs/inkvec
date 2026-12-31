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
//! The lower face's outline is moved off each such edge by up to [`UNDERLAP`] into the
//! upper face, which is painted over it later and hides the extra exactly. The junctions at
//! the ends of the run stay where they are -- a third face meets the two there -- and the
//! reach tapers in from them. Measured with `bench/seam_eval.py` against the same document
//! rendered 8x supersampled.
//!
//! What it may not do is show. So it reaches only under a face that is opaque and painted
//! later, only as far as that face is thick enough to hide it with room to spare for its
//! own anti-aliasing, and never into the lower face's own side of the edge.
//!
//! Under a face written as strokes ([`crate::ribbons`]) it reaches to the middle of the line,
//! however wide the line is. An artist fills and strokes one path, so that is where the colour
//! beside a line ends in their file ([`Faces::middle`]).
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
use std::sync::OnceLock;

use inkvec_core::Point;
use inkvec_fit::curves::{arc_ellipse_center, Segment};
use inkvec_fit::structural::eval_segment;
use inkvec_fit::FittedPath;

use crate::faces::FaceRings;

mod rows;
use rows::Rows;

/// The most a lower face reaches under an upper one, in pixels of the traced image.
///
/// The seam weight left at an edge pixel is at most `(1 - r)^2 / 4` for a reach of `r`
/// output pixels. A drawing is mostly seen smaller than it was traced, and `r` shrinks with
/// it: 4 px of a 512 px picture are one pixel at 128. Until 2026-12-28 the reach was half a
/// pixel, which leaves 6% of the ground at the traced size and 19% at a quarter of it, and
/// thin light lines crossed the jacket of `noto-emoji/emoji_u1f3c2_1f3fd` wherever two of its
/// shadings meet. How much of it an edge gets is [`displace`]'s to say.
pub(crate) const UNDERLAP: f64 = 4.0;

/// The least reach worth asking for, px.
const LEAST: f64 = 0.25;

/// Reaches up to this, px, are hidden where their middle is; a longer one has to be all along
/// ([`Run::hidden`]), and does not go under a face that something is punched out of.
const SHORT: f64 = 0.5;

/// The traced pixels in one of the screen's, over which the seam left is added up: drawn at
/// twice the traced size down to a quarter of it ([`seam_left`]).
const SIZES: [f64; 4] = [0.5, 1.0, 2.0, 4.0];

/// Room left between the reach and the upper face's far boundary, whose own anti-aliased
/// pixels would otherwise show the lower colour through them.
const CLEARANCE: f64 = 0.5;

/// Length of a tapered end, in reaches of at most [`SHORT`], so six pixels: the lower face comes
/// off the junction point at under 5 degrees for that reach, and more steeply for a longer one,
/// whose seam would else be open along 48 px. It is under the upper face all the way. Shorter tapers mend more of the seam next to a junction but add a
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

/// The reach: [`UNDERLAP`], or [`SHORT`] in a drawing that is only read back at the size of the
/// picture it was made from (`draft`, see [`crate::undo`]). Overridable (`INKVEC_UNDERLAP`, 0
/// to switch it off) for A/B measurement.
pub(crate) fn underlap_width(draft: bool) -> f64 {
    inkvec_core::env::number("INKVEC_UNDERLAP")
        .filter(|v| *v >= 0.0)
        .unwrap_or(if draft { SHORT } else { UNDERLAP })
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
    /// The faces punched out of each face.
    pub holes: &'a [Vec<usize>],
    /// How far inside its outline the middle of a face runs, px, where it is written as
    /// strokes: half their width.
    pub middle: &'a (dyn Fn(usize) -> Option<f64> + Sync),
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

/// The distance from `q` to the chord from `a` to `b`, px.
fn to_chord(q: Point, a: Point, b: Point) -> f64 {
    let ab = sub(b, a);
    let l2 = dot(ab, ab);
    let t = if l2 > 0.0 {
        (dot(sub(q, a), ab) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    q.dist(add(a, scale(ab, t)))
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
        std::iter::successors(Some(TAPER * delta.min(SHORT)), |t| Some(2.0 * t))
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
/// Each span first gets its own reach: the full `delta`, a half of it as often as need be
/// down to [`LEAST`], or nothing, the
/// largest for which its middle, moved, is still [`CLEARANCE`] inside the upper face. Each
/// interior vertex then moves along the mitre of the two spans'
/// normals `n1`, `n2`: the point at distance `a` from both offset lines is
/// `a·(n1 + n2)/(1 + n1·n2)`, with the denominator floored at 0.5 so a sharp corner moves
/// at most `2a`; `a` is the smaller of the two spans' reaches, halved or dropped if the
/// corner would not be hidden. Spans whose ends both stay [`bulge`]; the others move
/// ([`move_segment`]).
///
/// A span that cannot move so, or that would cut into the lower face, is asked for half its
/// reach, half of that, and then keeps its ends where they are and bows if it can. Its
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
    // thick enough to cover with room to spare: the whole reach, some half of it, or none. A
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
            halves(delta, once(delta))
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
    let mut hold = vec![0; m];
    let moved = loop {
        match run.moved(&hold) {
            Ok(moved) => break moved,
            Err(i) => hold[i] += 1,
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

/// `a`, half of it, and so on while it is at least `least`. None of nothing.
fn halves(a: f64, least: f64) -> impl Iterator<Item = f64> {
    std::iter::successors(Some(a), |a| Some(0.5 * a)).take_while(move |a| *a > 0.0 && *a >= least)
}

/// The least of the halves of a reach `a` to try: [`LEAST`], but a small one is halved once.
fn once(a: f64) -> f64 {
    LEAST.min(0.5 * a)
}

/// [`displace_run`] by `most`, or by whichever of its halves leaves less of the seam
/// ([`seam_left`]): a straight edge between two junctions may be too short for its two
/// tapers, and a cover may be too thin for it. [`LEAST`] is for where
/// nothing else moves.
fn displace(
    paths: &[FittedPath],
    looped: bool,
    sgn: f64,
    most: f64,
    inside_u: &dyn Fn(Point) -> bool,
    inside_v: &dyn Fn(Point) -> bool,
) -> Option<Vec<FittedPath>> {
    let mut best: Option<(f64, Vec<FittedPath>)> = None;
    for d in halves(most, LEAST) {
        if d < SHORT && best.is_some() {
            break;
        }
        let Some(moved) = displace_run(paths, looped, sgn, d, inside_u, inside_v) else {
            continue;
        };
        let least = best.as_ref().map_or(f64::INFINITY, |b| b.0);
        let left = seam_left(paths, &moved, least);
        if left < least {
            best = Some((left, moved));
        }
    }
    best.map(|b| b.1)
}

/// What is left of the seam along the edges `was` when they reach to `is`: `(1 - r/s)^2` of
/// its length where the reach is `r`, for each of [`SIZES`] `s`. Counted no further than `most`.
fn seam_left(was: &[FittedPath], is: &[FittedPath], most: f64) -> f64 {
    let line = |p: &FittedPath| {
        let mut out = vec![p.start];
        for s in &p.segments {
            let a = out[out.len() - 1];
            let n = flat_steps(a, s);
            out.extend((1..=n).map(|i| eval_segment(s, a, i as f64 / n as f64)));
        }
        out
    };
    let to = |q: Point, line: &[Point]| {
        (line.windows(2))
            .map(|w| to_chord(q, w[0], w[1]))
            .fold(f64::INFINITY, f64::min)
    };
    let mut left = 0.0;
    for (was, is) in was.iter().zip(is) {
        let (was, is) = (line(was), line(is));
        for w in was.windows(2) {
            // A straight side is one chord, and its taper is not the same all along.
            let l = w[0].dist(w[1]);
            let n = (l / 4.0).ceil().clamp(1.0, 32.0);
            if left >= most {
                return left;
            }
            for i in 0..n as usize {
                let at = add(w[0], scale(sub(w[1], w[0]), (i as f64 + 0.5) / n));
                let r = to(at, &is);
                left += l / n
                    * SIZES
                        .map(|s| (1.0 - r / s).max(0.0).powi(2))
                        .iter()
                        .sum::<f64>();
            }
        }
    }
    left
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
    fn shifts(&self, hold: &[u8]) -> Vec<Point> {
        let (m, zero) = (self.segs.len(), Point::new(0.0, 0.0));
        let normal = self.normal;
        // Half its reach each time it is held back, and in the end its ends stay.
        let reach = |i: usize| {
            halves(self.reach[i], once(self.reach[i]))
                .nth(usize::from(hold[i]))
                .unwrap_or(0.0)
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
            disp[i] = halves(a, once(a))
                .map(|a| scale(mitre, a))
                .find(hidden)
                .unwrap_or(zero);
        }
        if self.looped {
            disp[m] = disp[0];
        }
        disp
    }

    /// Whether the upper face covers span `i` moved to `is`, which starts at `a`, all along,
    /// with [`CLEARANCE`] to spare. Asked where it moved more than [`SHORT`] only: near a
    /// junction the cover is as thin as it likes, and so is the reach.
    ///
    /// That is enough. Nothing is punched out of the cover, so what lies between its edge and a curve inside
    /// it lies inside it too.
    fn hidden(&self, i: usize, a: Point, is: &Segment) -> bool {
        const AROUND: [(f64, f64); 4] = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
        let (from, was) = (self.verts[i], &self.segs[i].0);
        self.reach[i] <= SHORT
            || PROBES.iter().all(|&t| {
                let (p, q) = (eval_segment(was, from, t), eval_segment(is, a, t));
                p.dist(q) <= SHORT + 1e-9
                    || AROUND.iter().all(|&(x, y)| {
                        (self.inside_u)(Point::new(q.x + CLEARANCE * x, q.y + CLEARANCE * y))
                    })
            })
    }

    /// Every span moved, `None` for one that stays; or the first that has to be held back
    /// further. A bow that would cut into the lower face's own side is only left out.
    fn moved(&self, hold: &[u8]) -> Result<Vec<Option<Segment>>, usize> {
        let disp = self.shifts(hold);
        let still = |d: Point| d.x == 0.0 && d.y == 0.0;
        let one = |i: usize| {
            let (ds, de, seg) = (disp[i], disp[i + 1], &self.segs[i].0);
            let (a, reach) = (self.verts[i], self.reach[i]);
            let cuts =
                |s: &Segment| midpoint(add(a, ds), s).is_none_or(|(m, _)| (self.inside_v)(m));
            if still(ds) && still(de) {
                let bow = |r| bulge(a, seg, r, self.normal);
                let fits = |b: &Segment| !cuts(b) && self.hidden(i, a, b);
                return Ok(halves(reach, reach.min(SHORT)).filter_map(bow).find(fits));
            }
            move_segment(a, seg, ds, de, reach, self.normal)
                .filter(|s| !cuts(s) && self.hidden(i, add(a, ds), s))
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
    /// Per face, the rings that bound it ([`fine_ring`]), once it has to hide another.
    covers: Vec<OnceLock<Vec<Rows>>>,
    /// How far to reach under a face that is not strokes, px.
    delta: f64,
}

impl<'a> Underlap<'a> {
    /// `faces`, reaching `delta` px, or to the middle of a line.
    pub(crate) fn new(faces: &'a Faces<'a>, delta: f64) -> Self {
        let mut owners: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, face) in faces.order.iter().enumerate() {
            for ring in face {
                for &(e, _) in ring {
                    owners.entry(e).or_default().push(i);
                }
            }
        }
        Self {
            faces,
            owners,
            covers: faces.order.iter().map(|_| OnceLock::new()).collect(),
            delta,
        }
    }

    /// The rings that bound face `u`, to hide others under.
    fn cover(&self, u: usize) -> &[Rows] {
        self.covers[u].get_or_init(|| {
            (self.faces.outer[u].iter())
                .map(|&k| Rows::new(fine_ring(&self.faces.order[u][k], self.faces.fitted)))
                .collect()
        })
    }

    /// The edges face `v` has to move, and where to, under the faces painted `above` it.
    ///
    /// For each ring it draws (of at least 1 px² area), each edge is paired with the face
    /// across it when that face `u` is the edge's only other owner, may be reached under, is
    /// painted later, is not already above `v`'s paint, and the pair's seam would show
    /// ([`FAINT_SEAM`]). Maximal runs of consecutive edges with the same `u` are moved
    /// together by [`displace`].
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
            let (looped, runs) = runs(&need);
            if runs.is_empty() {
                continue;
            }
            // Both faces themselves, not the nesting's coarse polygons of them ([`fine_ring`]);
            // a point on its outline is not inside.
            let fine_v = Rows::new(fine_ring(ring, f.fitted));
            for (s, len, u) in runs {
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
                let cover = self.cover(u);
                let inside_u = |q: Point| cover.iter().any(|r| r.inside(q));
                let inside_v = |q: Point| fine_v.inside(q) && !fine_v.near(q, 2.0 * FLAT_TOL);
                let reach = (f.middle)(u).unwrap_or(delta);
                let most = match f.holes.get(u).is_none_or(Vec::is_empty) {
                    true => reach,
                    false => reach.min(SHORT),
                };
                let sgn = area.signum();
                let moved = displace(&paths, looped, sgn, most, &inside_u, &inside_v);
                for (&p, path) in positions.iter().zip(moved.into_iter().flatten()) {
                    out.insert((v, ring[p].0), path);
                }
            }
        }
        out
    }
}

/// The runs of edges round a ring that have one upper face, each as where it starts, how many
/// edges it has and that face; and whether the ring is one face all round, such as the outline
/// of a shape around its inside, which is one run from its first edge.
fn runs(need: &[Option<usize>]) -> (bool, Vec<(usize, usize, usize)>) {
    let n = need.len();
    let looped = need[0].is_some() && need.iter().all(|u| *u == need[0]);
    let begins = |&s: &usize| match looped {
        true => s == 0,
        false => need[s] != need[(s + n - 1) % n],
    };
    let long = |s: usize| (1..n).take_while(|l| need[(s + l) % n] == need[s]).count() + 1;
    let runs = (0..n)
        .filter(begins)
        .filter_map(|s| Some((s, long(s), need[s]?)))
        .collect();
    (looped, runs)
}

#[cfg(test)]
mod tests;
