//! The curve through the proposed nodes: every span between two of them fitted again to
//! the measured points, with the network's directions at its ends.
//!
//! A span is one line, one cubic, or (once, where the cubic is too far off) two cubics
//! joined smoothly at the worst point. Given both end directions a cubic has two unknowns,
//! its handle lengths; they solve a 2 x 2 least-squares problem in the points' distances
//! along the curve's normals, and the points' parameters are then moved to their nearest
//! points on the curve and the problem solved again. This is squared distance minimisation:
//! Wang, Pottmann & Liu, "Fitting B-spline curves to point clouds by curvature-based squared
//! distance minimization", ACM Transactions on Graphics 25(2), 2006.

use super::decode::Node;
use super::{along, unit, Contour, PointLabel};
use crate::curves::{cubic_self_intersects, eval_cubic, max_deviation, Segment};
use crate::FittedPath;
use inkvec_core::{Point, Vec2};

/// A span whose points are all this near (px) its chord is a line whatever the labels say.
const STRAIGHT: f64 = 0.12;
/// Rounds of the solve.
const ROUNDS: usize = 5;
/// Shortest and longest handle, as a share of the chord.
const HANDLE: (f64, f64) = (0.04, 0.70);

/// The path through `nodes`. `max_dev` is the deviation (px) the result will be held to.
pub(super) fn path(
    contour: &Contour,
    labels: &[PointLabel],
    nodes: &[Node],
    max_dev: f64,
) -> FittedPath {
    let n = labels.len();
    let spans = nodes.len() - usize::from(!contour.closed);
    let mut segments = Vec::with_capacity(2 * spans);
    for s in 0..spans {
        let (a, b) = (nodes[s], nodes[(s + 1) % nodes.len()]);
        let len = (b.at + n - a.at - 1) % n + 1;
        let mut points = Vec::with_capacity(len + 1);
        points.push(a.p);
        points.extend((1..len).map(|k| contour.points[(a.at + k) % n]));
        points.push(b.p);
        let lines = (0..=len).filter(|k| labels[(a.at + k) % n].line).count();
        let span = Span {
            points: &points,
            max_dev,
        };
        segments.extend(span.fit(&a, &b, 2 * lines > len + 1));
    }
    FittedPath {
        start: nodes[0].p,
        segments,
        closed: contour.closed,
    }
}

/// The points between two nodes, both included.
struct Span<'a> {
    points: &'a [Point],
    max_dev: f64,
}

/// A cubic over a span, how far the points are from it, and whether it crosses itself.
struct Cubic {
    ctrl: [Point; 4],
    dev: f64,
    loops: bool,
}

impl Cubic {
    fn segment(&self) -> Segment {
        Segment::Cubic(self.ctrl[1], self.ctrl[2], self.ctrl[3])
    }

    /// Whether to take `other` instead: it must not loop, and be nearer the points unless
    /// this one loops.
    fn beaten_by(&self, other: &Cubic) -> bool {
        !other.loops && (other.dev < self.dev || self.loops)
    }
}

impl Span<'_> {
    fn ends(&self) -> (Point, Point) {
        (self.points[0], self.points[self.points.len() - 1])
    }

    /// Greatest distance (px) of the points from the line through the two ends.
    fn bow(&self) -> f64 {
        let (p0, p1) = self.ends();
        let chord = p1 - p0;
        let len = chord.norm().max(1e-9);
        self.points
            .iter()
            .map(|&q| (q - p0).cross(chord).abs() / len)
            .fold(0.0, f64::max)
    }

    /// The span from `a` to `b` as one or two segments.
    fn fit(&self, a: &Node, b: &Node, line: bool) -> Vec<Segment> {
        let (p0, p1) = self.ends();
        let bow = self.bow();
        let short = self.points.len() <= 2 || (p1 - p0).norm() < 1e-4;
        if short || bow <= STRAIGHT || (line && bow <= 0.75 * self.max_dev) {
            return vec![Segment::Line(p1)];
        }
        let cubic = self.best_cubic(a.tout, b.tin, a.symmetric && b.symmetric);
        if cubic.loops || cubic.dev > self.max_dev {
            if let Some(two) = self.split(&cubic, a, b) {
                return two;
            }
        }
        self.settle(cubic, bow)
    }

    /// `cubic`, or the straight line where the cubic loops or is further off.
    fn settle(&self, cubic: Cubic, bow: f64) -> Vec<Segment> {
        vec![if cubic.loops || bow < cubic.dev {
            Segment::Line(self.ends().1)
        } else {
            cubic.segment()
        }]
    }

    /// The nearest of: the cubic with the given end directions (and equal handles, if
    /// asked), the same with free handles, and one with directions measured from the points
    /// themselves. The later two are tried only where the ones before are not good enough.
    fn best_cubic(&self, tout: Vec2, tin: Vec2, equal: bool) -> Cubic {
        let mut best = self.cubic(tout, tin, equal);
        if equal && (best.loops || best.dev > 0.8 * self.max_dev) {
            let free = self.cubic(tout, tin, false);
            if best.beaten_by(&free) {
                best = free;
            }
        }
        if (best.loops || best.dev > 0.6 * self.max_dev) && self.points.len() >= 5 {
            let last = self.points.len() - 1;
            let w = (self.points.len() / 4).clamp(2, 5);
            let out = unit(self.points[w] - self.points[0]);
            let into = unit(self.points[last] - self.points[last - w]);
            if let (Some(out), Some(into)) = (out, into) {
                let measured = self.cubic(out, into, false);
                if best.beaten_by(&measured) {
                    best = measured;
                }
            }
        }
        best
    }

    fn cubic(&self, tout: Vec2, tin: Vec2, equal: bool) -> Cubic {
        let (p0, p1) = self.ends();
        let (c1, c2) = handles(self.points, tout, tin, equal, ROUNDS);
        let segment = Segment::Cubic(c1, c2, p1);
        Cubic {
            ctrl: [p0, c1, c2, p1],
            dev: max_deviation(self.points, p0, &[segment]),
            loops: cubic_self_intersects(p0, c1, c2, p1),
        }
    }

    /// The span cut in two, smoothly, at the point furthest from `cubic` at its own even
    /// parameter. `None` when that point is too near an end.
    fn split(&self, cubic: &Cubic, a: &Node, b: &Node) -> Option<Vec<Segment>> {
        let last = self.points.len() - 1;
        if last < 5 {
            return None;
        }
        let off =
            |i: usize| (eval_cubic(cubic.ctrl, i as f64 / last as f64) - self.points[i]).norm();
        let worst = (1..last).max_by(|&i, &j| off(i).total_cmp(&off(j)))?;
        if worst < 2 || worst + 2 > last {
            return None;
        }
        let through = unit(self.points[worst + 1] - self.points[worst - 1])?;
        let half = |points: &[Point], tout: Vec2, tin: Vec2| {
            let half = Span {
                points,
                max_dev: self.max_dev,
            };
            let bow = half.bow();
            if points.len() <= 2 || bow <= STRAIGHT {
                return vec![Segment::Line(points[points.len() - 1])];
            }
            half.settle(half.best_cubic(tout, tin, false), bow)
        };
        let mut two = half(&self.points[..=worst], a.tout, through);
        two.extend(half(&self.points[worst..], through, b.tin));
        Some(two)
    }
}

/// The normal equations of the two handle lengths: `m · h = r`, `m` symmetric.
#[derive(Default)]
struct Normal {
    m: [f64; 3],
    r: [f64; 2],
}

impl Normal {
    /// Add one residual `y` that the two handles change at rates `j`.
    fn add(&mut self, j: [f64; 2], y: f64) {
        self.m[0] += j[0] * j[0];
        self.m[1] += j[0] * j[1];
        self.m[2] += j[1] * j[1];
        self.r[0] += j[0] * y;
        self.r[1] += j[1] * y;
    }

    /// The two lengths, or one length for both.
    fn solve(&self, equal: bool) -> (f64, f64) {
        let [a, b, c] = self.m;
        if equal {
            let h = (self.r[0] + self.r[1]) / (a + c + 2.0 * b).max(1e-12);
            return (h, h);
        }
        let ridge = 1e-7 * (a + c + 1e-8);
        let (a, c) = (a + ridge, c + ridge);
        let det = (a * c - b * b).max(1e-14);
        (
            (c * self.r[0] - b * self.r[1]) / det,
            (a * self.r[1] - b * self.r[0]) / det,
        )
    }
}

/// The middle control points of the cubic from the first of `points` to the last that
/// leaves along `tout`, arrives along `tin` and lies nearest the points between, after
/// `rounds` of solving and re-projecting. `equal` gives both handles one length.
pub(super) fn handles(
    points: &[Point],
    tout: Vec2,
    tin: Vec2,
    equal: bool,
    rounds: usize,
) -> (Point, Point) {
    let last = points.len() - 1;
    let (p0, p1) = (points[0], points[last]);
    let chord = (p1 - p0).norm().max(1e-6);
    let mut ctrl = [
        p0,
        along(p0, tout, chord / 3.0),
        along(p1, tin, -chord / 3.0),
        p1,
    ];
    if last < 2 {
        return (ctrl[1], ctrl[2]);
    }
    let mut at = chord_lengths(points);
    let mut normal: Vec<Vec2> = (0..=last)
        .map(|i| {
            let d = points[(i + 1).min(last)] - points[i.saturating_sub(1)];
            let len = d.norm().max(1e-9);
            Vec2 {
                x: -d.y / len,
                y: d.x / len,
            }
        })
        .collect();
    for _ in 0..rounds {
        let (h0, h1) = solve_handles(points, &at, &normal, (tout, tin), equal);
        let clamp = |h: f64| (h / chord).clamp(HANDLE.0, HANDLE.1) * chord;
        ctrl[1] = along(p0, tout, clamp(h0));
        ctrl[2] = along(p1, tin, -clamp(h1));
        for i in 1..last {
            (at[i], normal[i]) = project(ctrl, points[i], at[i], normal[i]);
        }
    }
    (ctrl[1], ctrl[2])
}

/// How far along `points` each one is, from 0 to 1.
fn chord_lengths(points: &[Point]) -> Vec<f64> {
    let mut at = Vec::with_capacity(points.len());
    let mut sum = 0.0;
    at.push(0.0);
    for pair in points.windows(2) {
        sum += (pair[1] - pair[0]).norm().max(1e-9);
        at.push(sum);
    }
    at.iter_mut().for_each(|t| *t /= sum);
    at
}

/// The two handle lengths (px) that bring the curve nearest the inner `points`, measured
/// along `normal` at parameters `at`. Where the normals say nothing about either handle
/// (both run along the curve) the full distance is used as well.
fn solve_handles(
    points: &[Point],
    at: &[f64],
    normal: &[Vec2],
    (tout, tin): (Vec2, Vec2),
    equal: bool,
) -> (f64, f64) {
    let last = points.len() - 1;
    let (p0, p1) = (points[0], points[last]);
    let (mut across, mut full) = (Normal::default(), Normal::default());
    for i in 1..last {
        let (t, s) = (at[i], 1.0 - at[i]);
        let (b1, b2) = (3.0 * s * s * t, 3.0 * s * t * t);
        let (w0, w1) = (s * s * s + b1, b2 + t * t * t);
        let r = Vec2 {
            x: points[i].x - w0 * p0.x - w1 * p1.x,
            y: points[i].y - w0 * p0.y - w1 * p1.y,
        };
        across.add(
            [b1 * tout.dot(normal[i]), -b2 * tin.dot(normal[i])],
            r.dot(normal[i]),
        );
        full.add([b1 * tout.x, -b2 * tin.x], r.x);
        full.add([b1 * tout.y, -b2 * tin.y], r.y);
    }
    if across.m[0] + across.m[2] < 1e-4 * (full.m[0] + full.m[2] + 1e-8) {
        for (a, f) in across.m.iter_mut().zip(full.m) {
            *a += f;
        }
        for (a, f) in across.r.iter_mut().zip(full.r) {
            *a += f;
        }
    }
    across.solve(equal)
}

/// One Newton step of parameter `t` towards the point of the cubic nearest `q`, and the
/// curve's normal there (`old` where the curve stands still).
fn project(ctrl: [Point; 4], q: Point, t: f64, old: Vec2) -> (f64, Vec2) {
    let s = 1.0 - t;
    let (a, b, c) = (ctrl[1] - ctrl[0], ctrl[2] - ctrl[1], ctrl[3] - ctrl[2]);
    let (wa, wb, wc) = (3.0 * s * s, 6.0 * s * t, 3.0 * t * t);
    let d = Vec2 {
        x: wa * a.x + wb * b.x + wc * c.x,
        y: wa * a.y + wb * b.y + wc * c.y,
    };
    let off = eval_cubic(ctrl, t) - q;
    let step = (off.dot(d) / d.dot(d).max(1e-6)).clamp(-0.25, 0.25);
    let speed = d.norm();
    let normal = if speed > 1e-4 {
        Vec2 {
            x: -d.y / speed,
            y: d.x / speed,
        }
    } else {
        old
    };
    ((t - step).clamp(0.0, 1.0), normal)
}
