//! One drawing moved to fit several copies' evidence at once.
//!
//! The joint fit ([`super::joint`]) chooses a drawing's structure -- how many segments, of
//! which kinds -- from one fit; this moves its points (every vertex and cubic control
//! point) to minimise the squared distance, in sigmas, from every copy's measured boundary
//! to the drawing. This is tangent-distance minimisation (TDM), one of the schemes Wang,
//! Pottmann & Liu analyse and compare ("Fitting B-spline curves to point clouds by
//! curvature-based squared distance minimization", ACM TOG 25(2), 2006; their own
//! curvature-based SDM is not used here): each measured point's residual is its distance
//! along the curve's normal at its foot point, linear in the control points for a fixed
//! foot parameter, so each step is a weighted linear least squares, here damped as
//! Levenberg-Marquardt and kept only when the true squared distance falls. At a foot point
//! on a segment's end (a corner) the residual is the point distance
//! itself (their PDM). Arcs keep their radii and their two ends: an arc's geometry is not
//! linear in its end points, and nothing here moves one.
//!
//! A join the drawing makes smoothly (its two tangents opposite) stays smooth: after each
//! step the handles on either side are turned back onto one line through the join, each
//! keeping its length -- onto the line's or the arc's own direction where one side is a
//! line or an arc. Moving the points freely would buy a little distance with a kink, which
//! the drawing did not have.

use inkvec_core::math::DetMath;
use inkvec_core::Point;
use inkvec_fit::{curves::Segment, structural::eval_segment, FittedPath};

/// Most damped steps tried, accepted or not; it stops sooner once a step gains less than a
/// millionth.
const ITERS: usize = 12;
/// Samples per segment for the coarse foot-point search, refined by Newton on cubics.
const COARSE: usize = 16;

/// `path` with its points moved to fit `data` -- (point, weight = 1/sigma^2) -- by the
/// damped tangent-distance iteration of the module notes; never worse than `path` by
/// [`sq_distance`].
pub(super) fn refine(path: &FittedPath, data: &[(Point, f64)]) -> FittedPath {
    let Some(mut layout) = Layout::new(path) else {
        return path.clone();
    };
    let m = 2 * layout.vars.len();
    if m == 0 || data.is_empty() {
        return path.clone();
    }
    let mut cur = path.clone();
    let mut cost = sq_distance(&cur, data);
    let mut mu = 1e-3;
    for _ in 0..ITERS {
        let (a, g) = normal_equations(&layout, &cur, data, m);
        let mut lhs = a.clone();
        for i in 0..m {
            lhs[i * m + i] += mu * a[i * m + i] + 1e-9;
        }
        let rhs: Vec<f64> = g.iter().map(|v| -v).collect();
        let Some(step) = solve(lhs, rhs, m) else {
            break;
        };
        let saved = layout.vars.clone();
        for (k, v) in layout.vars.iter_mut().enumerate() {
            v.x += step[2 * k];
            v.y += step[2 * k + 1];
        }
        layout.keep_smooth();
        let trial = layout.build(&cur);
        let c = sq_distance(&trial, data);
        if c < cost {
            let settled = cost - c <= 1e-6 * cost;
            cur = trial;
            cost = c;
            mu = (mu / 3.0).max(1e-9);
            if settled {
                break;
            }
        } else {
            layout.vars = saved;
            mu *= 4.0;
        }
    }
    cur
}

/// Which points of a path move, and where each moving point is stored.
struct Layout {
    /// Per vertex (the start, then each segment's end), its variable, `None` when fixed.
    vertex: Vec<Option<usize>>,
    /// Per segment, the variables of a cubic's two control points.
    controls: Vec<Option<(usize, usize)>>,
    /// The current value of each variable.
    vars: Vec<Point>,
    /// Each vertex where it started (where a fixed one stays).
    pts: Vec<Point>,
    /// The joins drawn smoothly, kept so.
    joins: Vec<Join>,
}

/// A smooth join: its vertex and what sets the tangent on either side of it.
struct Join {
    vertex: usize,
    into: Side,
    out: Side,
}

/// What sets a tangent at a join, seen from the join.
#[derive(Clone, Copy)]
enum Side {
    /// A cubic's control point (a variable): free to turn.
    Handle(usize),
    /// A line, toward its other end (a vertex).
    Line(usize),
    /// An arc, whose direction at the join does not move (unit vector, away from it).
    Arc(Point),
}

/// `v` scaled to unit length, `None` when it has none.
fn unit(v: Point) -> Option<Point> {
    let l = v.x.det_hypot(v.y);
    (l > 1e-9).then(|| Point::new(v.x / l, v.y / l))
}

impl Layout {
    /// The variables of `path`: every vertex not at an arc's end, and every cubic's control
    /// points. A closed path's last vertex is its first. `None` for an empty path.
    fn new(path: &FittedPath) -> Option<Layout> {
        let n = path.segments.len();
        if n == 0 {
            return None;
        }
        let mut pts = vec![path.start];
        pts.extend(path.segments.iter().map(|s| s.end()));
        let closed = (pts[n].x - pts[0].x).abs() < 1e-9 && (pts[n].y - pts[0].y).abs() < 1e-9;
        let mut fixed = vec![false; n + 1];
        for (i, s) in path.segments.iter().enumerate() {
            if matches!(s, Segment::Arc { .. }) {
                fixed[i] = true;
                fixed[i + 1] = true;
            }
        }
        if closed && (fixed[0] || fixed[n]) {
            fixed[0] = true;
            fixed[n] = true;
        }
        let mut vars = Vec::new();
        let mut vertex = vec![None; n + 1];
        for i in 0..=n {
            if fixed[i] {
                continue;
            }
            if closed && i == n {
                vertex[n] = vertex[0];
                continue;
            }
            vertex[i] = Some(vars.len());
            vars.push(pts[i]);
        }
        let controls = path
            .segments
            .iter()
            .map(|s| match *s {
                Segment::Cubic(c1, c2, _) => {
                    vars.push(c1);
                    vars.push(c2);
                    Some((vars.len() - 2, vars.len() - 1))
                }
                _ => None,
            })
            .collect();
        let mut layout = Layout {
            vertex,
            controls,
            vars,
            pts,
            joins: Vec::new(),
        };
        layout.joins = layout.smooth_joins(path, closed);
        Some(layout)
    }

    /// The joins of `path` whose two tangents are opposite (to 1e-6 in the sine).
    fn smooth_joins(&self, path: &FittedPath, closed: bool) -> Vec<Join> {
        let n = path.segments.len();
        let first = if closed { 0 } else { 1 };
        let mut out = Vec::new();
        for i in first..n {
            let before = if i == 0 { n - 1 } else { i - 1 };
            let start_of = |k: usize| {
                if k == 0 {
                    path.start
                } else {
                    path.segments[k - 1].end()
                }
            };
            let into = match path.segments[before] {
                Segment::Line(_) => Side::Line(before),
                Segment::Cubic(..) => match self.controls[before] {
                    Some((_, b)) => Side::Handle(b),
                    None => continue,
                },
                ref arc => {
                    let p = eval_segment(arc, start_of(before), 1.0 - 1e-4);
                    let v = self.pts[i];
                    match unit(Point::new(p.x - v.x, p.y - v.y)) {
                        Some(d) => Side::Arc(d),
                        None => continue,
                    }
                }
            };
            let out_side = match path.segments[i] {
                Segment::Line(_) => Side::Line(i + 1),
                Segment::Cubic(..) => match self.controls[i] {
                    Some((a, _)) => Side::Handle(a),
                    None => continue,
                },
                ref arc => {
                    let p = eval_segment(arc, self.pts[i], 1e-4);
                    let v = self.pts[i];
                    match unit(Point::new(p.x - v.x, p.y - v.y)) {
                        Some(d) => Side::Arc(d),
                        None => continue,
                    }
                }
            };
            let join = Join {
                vertex: i,
                into,
                out: out_side,
            };
            let (Some(a), Some(b)) = (self.away(&join, join.into), self.away(&join, join.out))
            else {
                continue;
            };
            if (a.x * b.y - a.y * b.x).abs() < 1e-6 && a.x * b.x + a.y * b.y < 0.0 {
                out.push(join);
            }
        }
        out
    }

    /// Where vertex `i` is now.
    fn at(&self, i: usize) -> Point {
        self.vertex[i].map_or(self.pts[i], |v| self.vars[v])
    }

    /// The unit tangent of `side` at `join`, pointing away from the join.
    fn away(&self, join: &Join, side: Side) -> Option<Point> {
        let v = self.at(join.vertex);
        let to = |p: Point| unit(Point::new(p.x - v.x, p.y - v.y));
        match side {
            Side::Handle(k) => to(self.vars[k]),
            Side::Line(j) => to(self.at(j)),
            Side::Arc(d) => Some(d),
        }
    }

    /// Every smooth join's handles turned back onto one line through it, each keeping its
    /// length: the line or arc's direction where one side is one, else the mean of the two.
    fn keep_smooth(&mut self) {
        for j in 0..self.joins.len() {
            let join = &self.joins[j];
            let (into, out) = (join.into, join.out);
            let (Some(a), Some(b)) = (self.away(join, into), self.away(join, out)) else {
                continue;
            };
            let dir = match (into, out) {
                (Side::Handle(_), Side::Handle(_)) => {
                    match unit(Point::new(b.x - a.x, b.y - a.y)) {
                        Some(d) => d,
                        None => continue,
                    }
                }
                (Side::Handle(_), _) => b,
                (_, Side::Handle(_)) => Point::new(-a.x, -a.y),
                _ => continue,
            };
            let v = self.at(join.vertex);
            let mut put = |k: usize, sign: f64| {
                let h = self.vars[k];
                let l = (h.x - v.x).det_hypot(h.y - v.y);
                self.vars[k] = Point::new(v.x + sign * l * dir.x, v.y + sign * l * dir.y);
            };
            if let Side::Handle(k) = into {
                put(k, -1.0);
            }
            if let Side::Handle(k) = out {
                put(k, 1.0);
            }
        }
    }

    /// `like` with its moving points at the current variables.
    fn build(&self, like: &FittedPath) -> FittedPath {
        let at = |i: usize, p: Point| self.vertex[i].map_or(p, |v| self.vars[v]);
        let segments = like
            .segments
            .iter()
            .enumerate()
            .map(|(i, s)| match *s {
                Segment::Line(p) => Segment::Line(at(i + 1, p)),
                Segment::Cubic(c1, c2, p) => {
                    let (a, b) =
                        self.controls[i].map_or((c1, c2), |(a, b)| (self.vars[a], self.vars[b]));
                    Segment::Cubic(a, b, at(i + 1, p))
                }
                ref arc => arc.clone(),
            })
            .collect();
        FittedPath {
            start: at(0, like.start),
            segments,
            closed: like.closed,
        }
    }

    /// The variables segment `i` depends on, each with its basis weight at `t`.
    fn basis(&self, i: usize, seg: &Segment, t: f64) -> [(Option<usize>, f64); 4] {
        let u = 1.0 - t;
        match seg {
            Segment::Line(_) => [
                (self.vertex[i], u),
                (self.vertex[i + 1], t),
                (None, 0.0),
                (None, 0.0),
            ],
            Segment::Cubic(..) => {
                let (a, b) = self.controls[i].map_or((None, None), |(a, b)| (Some(a), Some(b)));
                [
                    (self.vertex[i], u * u * u),
                    (a, 3.0 * u * u * t),
                    (b, 3.0 * u * t * t),
                    (self.vertex[i + 1], t * t * t),
                ]
            }
            Segment::Arc { .. } => [(None, 0.0); 4],
        }
    }
}

/// Where on `path` each point lands: (segment, its start, parameter, foot point).
struct Foot {
    seg: usize,
    start: Point,
    t: f64,
    at: Point,
}

/// Each segment of `path` with its start and a box it lies in (`[x0, y0, x1, y1]`): its
/// control points' box for a line or a cubic (a cubic lies in their hull), its samples'
/// box widened by the largest chord's sagitta bound for an arc.
fn pieces(path: &FittedPath) -> Vec<(Point, [f64; 4])> {
    let mut start = path.start;
    let mut out = Vec::with_capacity(path.segments.len());
    for s in &path.segments {
        let mut bx = [start.x, start.y, start.x, start.y];
        let mut grow = |q: Point| {
            bx[0] = bx[0].min(q.x);
            bx[1] = bx[1].min(q.y);
            bx[2] = bx[2].max(q.x);
            bx[3] = bx[3].max(q.y);
        };
        match *s {
            Segment::Line(e) => grow(e),
            Segment::Cubic(c1, c2, e) => {
                grow(c1);
                grow(c2);
                grow(e);
            }
            Segment::Arc { .. } => {
                let mut prev = start;
                let mut pad: f64 = 0.0;
                for k in 1..=4 * COARSE {
                    let q = eval_segment(s, start, k as f64 / (4 * COARSE) as f64);
                    pad = pad.max((q.x - prev.x).det_hypot(q.y - prev.y));
                    grow(q);
                    prev = q;
                }
                // A chord of length c on any arc of at most a half turn departs from it by
                // at most c/2.
                bx = [bx[0] - pad, bx[1] - pad, bx[2] + pad, bx[3] + pad];
            }
        }
        out.push((start, bx));
        start = s.end();
    }
    out
}

/// The nearest point of `path` (with its [`pieces`]) to `p`: per segment the closest of
/// `COARSE` samples refined by a few Newton steps on a cubic's parameter, the exact
/// projection on a line. Segment `hint` is tried first, and a segment whose box is
/// farther than the best point so far is skipped.
fn foot(path: &FittedPath, boxes: &[(Point, [f64; 4])], p: Point, hint: usize) -> Option<Foot> {
    let n = path.segments.len();
    let mut best: Option<(f64, Foot)> = None;
    for j in 0..n {
        let i = (hint + j) % n;
        let (start, bx) = boxes[i];
        let dx = (bx[0] - p.x).max(p.x - bx[2]).max(0.0);
        let dy = (bx[1] - p.y).max(p.y - bx[3]).max(0.0);
        if best.as_ref().is_some_and(|b| dx * dx + dy * dy >= b.0) {
            continue;
        }
        let (d, f) = segment_foot(i, &path.segments[i], start, p);
        if best.as_ref().is_none_or(|b| d < b.0) {
            best = Some((d, f));
        }
    }
    best.map(|b| b.1)
}

/// The nearest point of segment `i` (`s`, from `start`) to `p`, and its squared distance.
fn segment_foot(i: usize, s: &Segment, start: Point, p: Point) -> (f64, Foot) {
    let mut best = (
        f64::INFINITY,
        Foot {
            seg: i,
            start,
            t: 0.0,
            at: start,
        },
    );
    let mut keep = |t: f64| {
        let q = eval_segment(s, start, t);
        let d = (q.x - p.x) * (q.x - p.x) + (q.y - p.y) * (q.y - p.y);
        if d < best.0 {
            best = (
                d,
                Foot {
                    seg: i,
                    start,
                    t,
                    at: q,
                },
            );
        }
    };
    match *s {
        Segment::Line(e) => {
            let (dx, dy) = (e.x - start.x, e.y - start.y);
            let l2 = dx * dx + dy * dy;
            let t = if l2 < 1e-18 {
                0.0
            } else {
                (((p.x - start.x) * dx + (p.y - start.y) * dy) / l2).clamp(0.0, 1.0)
            };
            keep(t);
        }
        Segment::Cubic(c1, c2, e) => {
            let mut t0 = 0.0;
            let mut d0 = f64::INFINITY;
            for k in 0..=COARSE {
                let t = k as f64 / COARSE as f64;
                let q = eval_segment(s, start, t);
                let d = (q.x - p.x) * (q.x - p.x) + (q.y - p.y) * (q.y - p.y);
                if d < d0 {
                    d0 = d;
                    t0 = t;
                }
            }
            let cp = [start, c1, c2, e];
            let mut t = t0;
            for _ in 0..4 {
                let (b, d1, d2) = cubic_derivs(&cp, t);
                let (ex, ey) = (b.x - p.x, b.y - p.y);
                let f = ex * d1.x + ey * d1.y;
                let df = d1.x * d1.x + d1.y * d1.y + ex * d2.x + ey * d2.y;
                if df.abs() < 1e-12 {
                    break;
                }
                t = (t - f / df).clamp(0.0, 1.0);
            }
            keep(t0);
            keep(t);
        }
        Segment::Arc { .. } => {
            for k in 0..=COARSE {
                keep(k as f64 / COARSE as f64);
            }
        }
    }
    best
}

/// A cubic's point, first and second derivative at `t`.
fn cubic_derivs(c: &[Point; 4], t: f64) -> (Point, Point, Point) {
    let u = 1.0 - t;
    let b = Point::new(
        u * u * u * c[0].x
            + 3.0 * u * u * t * c[1].x
            + 3.0 * u * t * t * c[2].x
            + t * t * t * c[3].x,
        u * u * u * c[0].y
            + 3.0 * u * u * t * c[1].y
            + 3.0 * u * t * t * c[2].y
            + t * t * t * c[3].y,
    );
    let d1 = Point::new(
        3.0 * (u * u * (c[1].x - c[0].x)
            + 2.0 * u * t * (c[2].x - c[1].x)
            + t * t * (c[3].x - c[2].x)),
        3.0 * (u * u * (c[1].y - c[0].y)
            + 2.0 * u * t * (c[2].y - c[1].y)
            + t * t * (c[3].y - c[2].y)),
    );
    let d2 = Point::new(
        6.0 * (u * (c[2].x - 2.0 * c[1].x + c[0].x) + t * (c[3].x - 2.0 * c[2].x + c[1].x)),
        6.0 * (u * (c[2].y - 2.0 * c[1].y + c[0].y) + t * (c[3].y - 2.0 * c[2].y + c[1].y)),
    );
    (b, d1, d2)
}

/// The weighted squared distance from `data` to `path`, by [`foot`].
pub(super) fn sq_distance(path: &FittedPath, data: &[(Point, f64)]) -> f64 {
    let boxes = pieces(path);
    let mut hint = 0;
    let mut sum = 0.0;
    for &(p, w) in data {
        let Some(f) = foot(path, &boxes, p, hint) else {
            return f64::INFINITY;
        };
        hint = f.seg;
        sum += w * ((f.at.x - p.x) * (f.at.x - p.x) + (f.at.y - p.y) * (f.at.y - p.y));
    }
    sum
}

/// The damped step's normal equations `(J^T W J, J^T W r)` at `path`, over `m` unknowns.
fn normal_equations(
    layout: &Layout,
    path: &FittedPath,
    data: &[(Point, f64)],
    m: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0; m * m];
    let mut g = vec![0.0; m];
    let mut jac: Vec<(usize, f64)> = Vec::with_capacity(8);
    let boxes = pieces(path);
    let mut hint = 0;
    for &(p, w) in data {
        let Some(f) = foot(path, &boxes, p, hint) else {
            continue;
        };
        hint = f.seg;
        let seg = &path.segments[f.seg];
        let (ex, ey) = (p.x - f.at.x, p.y - f.at.y);
        // The residual's direction: the curve's normal inside a segment, the point
        // distance's at an end.
        let tangent = match *seg {
            Segment::Line(e) => Some(Point::new(e.x - f.start.x, e.y - f.start.y)),
            Segment::Cubic(c1, c2, e) => Some(cubic_derivs(&[f.start, c1, c2, e], f.t).1),
            Segment::Arc { .. } => None,
        };
        let interior = f.t > 1e-6 && f.t < 1.0 - 1e-6;
        let dir = match tangent {
            Some(tg) if interior && tg.x.det_hypot(tg.y) > 1e-12 => {
                let l = tg.x.det_hypot(tg.y);
                Point::new(-tg.y / l, tg.x / l)
            }
            _ => {
                let l = ex.det_hypot(ey);
                if l < 1e-12 {
                    continue;
                }
                Point::new(ex / l, ey / l)
            }
        };
        let r = dir.x * ex + dir.y * ey;
        jac.clear();
        for (v, b) in layout.basis(f.seg, seg, f.t) {
            if let Some(v) = v {
                jac.push((2 * v, -dir.x * b));
                jac.push((2 * v + 1, -dir.y * b));
            }
        }
        for &(i, ji) in &jac {
            g[i] += w * ji * r;
            for &(k, jk) in &jac {
                a[i * m + k] += w * ji * jk;
            }
        }
    }
    (a, g)
}

/// `x` with `a x = b` (`a` is `m x m`, row-major), by Gaussian elimination with partial
/// pivoting; `None` when `a` is singular.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>, m: usize) -> Option<Vec<f64>> {
    for col in 0..m {
        let piv =
            (col..m).max_by(|&i, &j| a[i * m + col].abs().total_cmp(&a[j * m + col].abs()))?;
        if a[piv * m + col].abs() < 1e-15 {
            return None;
        }
        if piv != col {
            for k in 0..m {
                a.swap(piv * m + k, col * m + k);
            }
            b.swap(piv, col);
        }
        for row in col + 1..m {
            let f = a[row * m + col] / a[col * m + col];
            if f == 0.0 {
                continue;
            }
            for k in col..m {
                a[row * m + k] -= f * a[col * m + k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; m];
    for row in (0..m).rev() {
        let s: f64 = (row + 1..m).map(|k| a[row * m + k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row * m + row];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_square_drawn_off_its_evidence_is_moved_onto_it() {
        // Evidence: a 20 px square at (10, 10); drawing: the same square 0.3 px over.
        let mut data = Vec::new();
        for k in 0..80 {
            let u = (k % 20) as f64;
            let p = match k / 20 {
                0 => Point::new(10.0 + u, 10.0),
                1 => Point::new(30.0, 10.0 + u),
                2 => Point::new(30.0 - u, 30.0),
                _ => Point::new(10.0, 30.0 - u),
            };
            data.push((p, 100.0));
        }
        let o = 0.3;
        let path = FittedPath {
            start: Point::new(10.0 + o, 10.0),
            segments: vec![
                Segment::Line(Point::new(30.0 + o, 10.0)),
                Segment::Line(Point::new(30.0 + o, 30.0)),
                Segment::Line(Point::new(10.0 + o, 30.0)),
                Segment::Line(Point::new(10.0 + o, 10.0)),
            ],
            closed: true,
        };
        let before = sq_distance(&path, &data);
        let after = refine(&path, &data);
        assert!(
            sq_distance(&after, &data) < 1e-6 * before.max(1.0),
            "{before}"
        );
        assert!((after.start.x - 10.0).abs() < 1e-3, "{:?}", after.start);
    }

    #[test]
    fn a_smooth_join_stays_smooth() {
        // Two cubics meeting smoothly at (10, 0), fitted to points pulled off the curve.
        let path = FittedPath {
            start: Point::new(0.0, 0.0),
            segments: vec![
                Segment::Cubic(
                    Point::new(3.0, 4.0),
                    Point::new(7.0, 4.0),
                    Point::new(10.0, 0.0),
                ),
                Segment::Cubic(
                    Point::new(13.0, -4.0),
                    Point::new(17.0, -4.0),
                    Point::new(20.0, 0.0),
                ),
            ],
            closed: false,
        };
        let data: Vec<(Point, f64)> = (0..=40)
            .map(|k| {
                let x = k as f64 * 0.5;
                let y = 3.5 * (x * std::f64::consts::PI / 10.0).sin() + 0.3;
                (Point::new(x, y), 100.0)
            })
            .collect();
        let after = refine(&path, &data);
        assert!(sq_distance(&after, &data) < sq_distance(&path, &data));
        let (Segment::Cubic(_, c2, v), Segment::Cubic(c1, _, _)) =
            (&after.segments[0], &after.segments[1])
        else {
            panic!("the structure is kept");
        };
        let (a, b) = (
            Point::new(c2.x - v.x, c2.y - v.y),
            Point::new(c1.x - v.x, c1.y - v.y),
        );
        let sin = (a.x * b.y - a.y * b.x) / (a.x.det_hypot(a.y) * b.x.det_hypot(b.y));
        assert!(sin.abs() < 1e-9, "{sin}");
    }

    #[test]
    fn the_solver_inverts_a_small_system() {
        let x = solve(vec![2.0, 1.0, 1.0, 3.0], vec![3.0, 5.0], 2).expect("regular");
        assert!((x[0] - 0.8).abs() < 1e-12 && (x[1] - 1.4).abs() < 1e-12);
        assert!(solve(vec![1.0, 2.0, 2.0, 4.0], vec![1.0, 2.0], 2).is_none());
    }
}
