//! Curves as chains of chords, for the exact renderer.
//!
//! The band term integrates the image exactly under *polygons*, so a curve is handed to it
//! as a chain of chords. A chord cuts inside the curve it spans, by `h²/8·|B''|` in the
//! middle and by `h²/12·|B''|` on average for a parameter step `h`, and that average is a
//! bias in every pixel's area. So the vertices inside a segment are moved off the curve by
//! the same average,
//!
//! `v(t) = B(t) − (h²/12)·B''(t)`,
//!
//! which leaves a chord straddling the curve instead of undercutting it, and [`TOL`] can be
//! coarse: over quarter arcs of 3 to 11 px the squared error of the pixels falls 15 to 22
//! times. The segments' ends stay where they are, because neighbours share them, so the
//! first and the last chord keep half their bias: with `n` chords the area is off by a
//! share of `1/n³` where plain chords leave `1/n²`. (The offset `n/(12·(n − 1))` makes the
//! total area of a quadratic curve exact; it was tried and is not used, since the pixels see
//! each chord and not the total: 37 of 123 icons came out worse against 13 better.) `v` is linear in a cubic's control points, and on an ellipse it is a scaling of
//! the radius by `1 + h²/12`, so the parameters keep exact derivatives (see
//! [`super::params`]).

use inkvec_core::math::DetMath;
use inkvec_core::Point;
use inkvec_fit::curves::{arc_ellipse_center, Segment};
use inkvec_fit::primitives::PrimitiveKind;
use inkvec_fit::FittedPath;

/// Largest distance between a chord and its curve, px, before the correction above.
const TOL: f64 = 0.02;
/// Longest chord, px. The fold guard (`super::super::folds`) skips a segment whose cell
/// range is over 64 cells, so a chord has to stay well under that in either direction.
const MAX_CHORD: f64 = 5.0;
/// Most chords one segment is cut into.
const MAX_CHORDS: f64 = 4096.0;

/// The chords a length of `len` px with a second derivative of at most `bend` (px per unit
/// parameter squared) needs.
fn chords(len: f64, bend: f64) -> u32 {
    let n = (bend / (8.0 * TOL)).sqrt().max(len / MAX_CHORD).ceil();
    if n.is_finite() {
        n.clamp(1.0, MAX_CHORDS) as u32
    } else {
        1
    }
}

/// How many chords each segment of `path` is cut into.
pub(super) fn counts(path: &FittedPath) -> Vec<u32> {
    let mut p = path.start;
    path.segments
        .iter()
        .map(|s| {
            let n = match *s {
                Segment::Line(q) => chords(p.dist(q), 0.0),
                Segment::Cubic(a, b, q) => {
                    let second = |u: Point, v: Point, w: Point| {
                        (u.x - 2.0 * v.x + w.x).det_hypot(u.y - 2.0 * v.y + w.y)
                    };
                    let bend = 6.0 * second(p, a, b).max(second(a, b, q));
                    chords(p.dist(a) + a.dist(b) + b.dist(q), bend)
                }
                Segment::Arc {
                    rx,
                    ry,
                    phi,
                    large_arc,
                    sweep,
                    end,
                } => {
                    let f = arc_ellipse_center(p, rx, ry, phi, large_arc, sweep, end);
                    chords(f.span(), f.rx.max(f.ry) * f.delta * f.delta)
                }
            };
            p = s.end();
            n
        })
        .collect()
}

/// The weights of a cubic's four control points in the vertex at `t` for `n` chords.
pub(super) fn cubic_weights(t: f64, n: f64) -> [f64; 4] {
    let u = 1.0 - t;
    let k = 1.0 / (12.0 * n * n);
    [
        u * u * u - k * 6.0 * u,
        3.0 * u * u * t - k * (18.0 * t - 12.0),
        3.0 * u * t * t - k * (6.0 - 18.0 * t),
        t * t * t - k * 6.0 * t,
    ]
}

/// The chain of `path` with `counts` chords per segment, appended to `out`: the start, then
/// each segment's inner vertices and its end. A closed path's last vertex is its first and
/// is left out.
pub(super) fn chain(path: &FittedPath, counts: &[u32], out: &mut Vec<Point>) {
    let mut p = path.start;
    out.push(p);
    let last = path.segments.len();
    for (i, (s, &n)) in path.segments.iter().zip(counts).enumerate() {
        let nf = f64::from(n);
        match *s {
            Segment::Line(q) => {
                out.extend((1..n).map(|j| {
                    let t = f64::from(j) / nf;
                    Point::new(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t)
                }));
            }
            Segment::Cubic(a, b, q) => {
                out.extend((1..n).map(|j| {
                    let w = cubic_weights(f64::from(j) / nf, nf);
                    Point::new(
                        w[0] * p.x + w[1] * a.x + w[2] * b.x + w[3] * q.x,
                        w[0] * p.y + w[1] * a.y + w[2] * b.y + w[3] * q.y,
                    )
                }));
            }
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end,
            } => {
                let f = arc_ellipse_center(p, rx, ry, phi, large_arc, sweep, end);
                let g = 1.0 + (f.delta / nf) * (f.delta / nf) / 12.0;
                out.extend((1..n).map(|j| {
                    let q = f.at(f.theta1 + f.delta * f64::from(j) / nf);
                    Point::new(f.c.x + g * (q.x - f.c.x), f.c.y + g * (q.y - f.c.y))
                }));
            }
        }
        p = s.end();
        if i + 1 < last || !path.closed {
            out.push(p);
        }
    }
}

/// How a primitive is cut: the chords round it (a circle or an ellipse), or round each
/// corner and along the horizontal and vertical sides of a rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PrimCuts {
    turn: u32,
    side: [u32; 2],
}

/// The cuts for `kind` as it stands.
pub(super) fn prim_cuts(kind: &PrimitiveKind) -> PrimCuts {
    use std::f64::consts::{FRAC_PI_2, TAU};
    let round = |r: f64, angle: f64| chords(r * angle, r * angle * angle);
    match *kind {
        PrimitiveKind::Circle { r, .. } => PrimCuts {
            turn: round(r, TAU).max(8),
            side: [0, 0],
        },
        PrimitiveKind::Ellipse { rx, ry, .. } => PrimCuts {
            turn: round(rx.max(ry), TAU).max(8),
            side: [0, 0],
        },
        PrimitiveKind::RoundRect { w, h, rx, .. } => PrimCuts {
            turn: if rx > 0.0 { round(rx, FRAC_PI_2) } else { 0 },
            side: [chords(w - 2.0 * rx, 0.0), chords(h - 2.0 * rx, 0.0)],
        },
    }
}

/// One vertex of a primitive's chain and its derivative by each of the primitive's numbers
/// in turn (`c.x, c.y, r`; `c.x, c.y, rx, ry, angle`; left, right, top, bottom, `rx`).
pub(super) type PrimVertex = (Point, [[f64; 2]; 5]);

/// The chain of a primitive in increasing angle, with its derivatives.
pub(super) fn prim_chain(kind: &PrimitiveKind, cuts: PrimCuts, out: &mut Vec<PrimVertex>) {
    use std::f64::consts::TAU;
    let zero = [0.0, 0.0];
    match *kind {
        PrimitiveKind::Circle { c, r } => {
            let n = f64::from(cuts.turn);
            let g = 1.0 + (TAU / n) * (TAU / n) / 12.0;
            out.extend((0..cuts.turn).map(|j| {
                let (s, co) = (TAU * f64::from(j) / n).det_sin_cos();
                let (dx, dy) = (g * co, g * s);
                (
                    Point::new(c.x + r * dx, c.y + r * dy),
                    [[1.0, 0.0], [0.0, 1.0], [dx, dy], zero, zero],
                )
            }));
        }
        PrimitiveKind::Ellipse { c, rx, ry, angle } => {
            let n = f64::from(cuts.turn);
            let g = 1.0 + (TAU / n) * (TAU / n) / 12.0;
            let (sa, ca) = angle.det_sin_cos();
            out.extend((0..cuts.turn).map(|j| {
                let (s, co) = (TAU * f64::from(j) / n).det_sin_cos();
                let (u, v) = (g * co, g * s);
                let (dx, dy) = (ca * rx * u - sa * ry * v, sa * rx * u + ca * ry * v);
                (
                    Point::new(c.x + dx, c.y + dy),
                    [
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [ca * u, sa * u],
                        [-sa * v, ca * v],
                        [-dy, dx],
                    ],
                )
            }));
        }
        PrimitiveKind::RoundRect { x, y, w, h, rx } => rect_chain([x, y, w, h, rx], cuts, out),
    }
}

/// [`prim_chain`] of a rounded rectangle.
fn rect_chain([x, y, w, h, rx]: [f64; 5], cuts: PrimCuts, out: &mut Vec<PrimVertex>) {
    use std::f64::consts::FRAC_PI_2;
    let zero = [0.0, 0.0];
    // The corners in increasing angle from +x, y down: bottom right, bottom left,
    // top left, top right. `right`/`bottom` say which sides a corner hangs from.
    let corners = [(true, true), (false, true), (false, false), (true, false)];
    let n = f64::from(cuts.turn.max(1));
    let g = 1.0 + (FRAC_PI_2 / n) * (FRAC_PI_2 / n) / 12.0;
    for (k, &(right, bottom)) in corners.iter().enumerate() {
        let (sx, sy) = (
            if right { 1.0 } else { -1.0 },
            if bottom { 1.0 } else { -1.0 },
        );
        let (px, py) = (
            if right { x + w } else { x },
            if bottom { y + h } else { y },
        );
        let ddx = if right {
            [zero, [1.0, 0.0]]
        } else {
            [[1.0, 0.0], zero]
        };
        let ddy = if bottom {
            [zero, [0.0, 1.0]]
        } else {
            [[0.0, 1.0], zero]
        };
        for j in 0..=cuts.turn {
            let a = FRAC_PI_2 * (k as f64 + f64::from(j) / n);
            let (s, co) = a.det_sin_cos();
            let (gs, gc) = if j == 0 || j == cuts.turn {
                // The ends lie on the sides themselves, exactly.
                (s.round(), co.round())
            } else {
                (g * s, g * co)
            };
            let (dx, dy) = if rx > 0.0 {
                (gc - sx, gs - sy)
            } else {
                (0.0, 0.0)
            };
            out.push((
                Point::new(px + rx * dx, py + rx * dy),
                [ddx[0], ddx[1], ddy[0], ddy[1], [dx, dy]],
            ));
        }
        // The side after this corner: along x after the bottom right and top left
        // ones, along y after the others.
        let side = cuts.side[k % 2];
        let from = out[out.len() - 1];
        let (r2, b2) = corners[(k + 1) % 4];
        let (s, co) = (FRAC_PI_2 * (k as f64 + 1.0)).det_sin_cos();
        let (tx, ty) = (if r2 { x + w } else { x }, if b2 { y + h } else { y });
        let (ex, ey) = if rx > 0.0 {
            (
                co.round() - if r2 { 1.0 } else { -1.0 },
                s.round() - if b2 { 1.0 } else { -1.0 },
            )
        } else {
            (0.0, 0.0)
        };
        let e2x = if r2 {
            [zero, [1.0, 0.0]]
        } else {
            [[1.0, 0.0], zero]
        };
        let e2y = if b2 {
            [zero, [0.0, 1.0]]
        } else {
            [[0.0, 1.0], zero]
        };
        let to = (
            Point::new(tx + rx * ex, ty + rx * ey),
            [e2x[0], e2x[1], e2y[0], e2y[1], [ex, ey]],
        );
        for j in 1..side {
            let t = f64::from(j) / f64::from(side);
            let mix = |a: f64, b: f64| a + (b - a) * t;
            let mut d = [[0.0; 2]; 5];
            for (q, dq) in d.iter_mut().enumerate() {
                *dq = [mix(from.1[q][0], to.1[q][0]), mix(from.1[q][1], to.1[q][1])];
            }
            out.push((Point::new(mix(from.0.x, to.0.x), mix(from.0.y, to.0.y)), d));
        }
    }
}
