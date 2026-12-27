//! From pieces fitted one by one to a drawing that hangs together.
//!
//! The search leaves pieces that each fit their own cells best and that nearly meet. Here they
//! are made to meet, each moved as little as its cells allow: a smooth joint goes where the two
//! pieces, each as sure as it is, would have it; what else a piece has follows its ends as its
//! cells would have it; and pieces that meet in a corner are run on to where they cross. What
//! comes out is a drawing already, a step or two from the best of its kind, and that is where
//! [`crate::solve`] starts from.

use crate::arc::{round, ArcRun, MOST};
use crate::cells::Cells;
use crate::curve::Poly;
use crate::meet::{
    between, cap, inside, inside_level, outside, straight, turn, Meeting, State, APART,
};
use crate::piece::{CubicRun, End, Fit, LineRun};
use crate::price::Kind;
use crate::search::Piece;
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};

/// Where a drawing passes a cut: the piece and its parameter.
pub type Crossing = (usize, f64);

/// How a chain lies on the outline.
#[derive(Clone, Copy, Debug)]
pub struct Lay {
    /// The cut it starts at.
    pub first: usize,
    /// The cut it ends at; one lap later, if the outline is closed.
    pub last: usize,
    /// Whether the outline is closed.
    pub closed: bool,
    /// Whether a closed outline closes in a corner.
    pub corner: bool,
    /// The two ends of an open outline.
    pub ends: Option<[Held; 2]>,
}

/// An end of an open outline: where it was measured, and how far off that may be, px; a
/// coordinate that is off by nothing stays.
#[derive(Clone, Copy, Debug)]
pub struct Held {
    /// The place.
    pub at: Point,
    /// The doubt of its `x` and its `y`.
    pub doubt: [f64; 2],
}

/// A piece on all the cells it covers.
struct Run {
    kind: Kind,
    a: usize,
    b: usize,
    /// How it lies there, and how sure that is; nothing for one that lies inside a cell.
    fit: Option<Fit>,
    cubic: Option<CubicRun>,
    shape: [Point; 4],
}

impl Run {
    fn new(cells: &Cells, p: &Piece) -> Self {
        let mut run = Self {
            kind: p.kind,
            a: p.a,
            b: p.b,
            fit: None,
            cubic: None,
            shape: p.shape,
        };
        if p.a >= p.b {
            return run;
        }
        match p.kind {
            Kind::Line => {
                let mut l = LineRun::new(p.a);
                for _ in p.a..p.b {
                    l.grow(cells);
                }
                run.fit = Some(l.fit(cells));
            }
            Kind::Round => {
                run.fit = ArcRun::along(cells, p.a, p.b).fit(cells);
            }
            Kind::Cubic => {
                let mut c = CubicRun::along(cells, p.a, p.b, &p.shape);
                run.fit = c.fit(cells, f64::INFINITY);
                if run.fit.is_some() {
                    run.cubic = Some(c);
                }
            }
        }
        if let Some(f) = &run.fit {
            run.shape = f.shape;
        }
        run
    }

    /// The direction it ends in, or starts in.
    fn direction(&self, end: bool) -> Vec2 {
        let p = &self.shape;
        let (near, far) = if end {
            (p[3] - p[2], p[3] - p[0])
        } else {
            (p[1] - p[0], p[3] - p[0])
        };
        let v = if near.norm() > 1e-6 { near } else { far };
        let l = v.norm().max(1e-9);
        Vec2 {
            x: v.x / l,
            y: v.y / l,
        }
    }
}

/// A smooth joint.
#[derive(Clone, Copy, Debug)]
struct Smooth {
    /// How the piece before is at the cut it ends at, and the one after at the cut it starts at.
    at: [End; 2],
    /// How far past its cut each of them comes to the joint, px.
    past: [f64; 2],
}

impl Smooth {
    /// Where two pieces join between two cuts, or at one: where they run in the same direction.
    /// What does not fit is made up by both, each by as much as it is in doubt. `axis` is what
    /// they run along there, if they are held to one, and `off` how far from the cut the joint may
    /// be, if it is at one.
    fn new(
        cells: &Cells,
        cuts: (usize, usize),
        p: &Fit,
        q: &Fit,
        axis: Option<f64>,
        off: f64,
    ) -> Self {
        let (x, from) = (State::to(p), State::from(q));
        let one = cuts.0 == cuts.1;
        let held = axis.and_then(|to| {
            if one {
                Meeting::level(&x, &from, &APART, off, to)
            } else {
                inside_level(cells, cuts, &x, &from, &APART, to)
            }
        });
        let met = held.unwrap_or_else(|| {
            if one {
                Meeting::smooth(&x, &from, &APART, off)
            } else {
                inside(cells, cuts, &x, &from, &APART)
            }
        });
        let at = met.met(&x, &from);
        let long = if one { 0.0 } else { between(cells, cuts, at) };
        let range = if one {
            (-3.0 * off, 3.0 * off)
        } else {
            (0.0, long)
        };
        let less = at[0].bend - at[1].bend;
        let far = if less.abs() * (range.1 - range.0) > 1e-4 {
            let by = turn(at[0].angle, at[1].angle);
            ((by - at[1].bend * long) / less).clamp(range.0, range.1)
        } else {
            0.5 * long
        };
        Self {
            at,
            past: [far, far - long],
        }
    }

    /// One of the two turned out to run in this direction: the other is to meet it.
    fn meet(&mut self, side: usize, angle: f64) {
        self.at[side].angle = angle;
        let there = angle + self.at[side].bend * self.past[side];
        let other = 1 - side;
        self.at[other].angle = there - self.at[other].bend * self.past[other];
    }
}

fn on(cells: &Cells, cut: usize, place: f64) -> Point {
    let (at, u) = (cells.cuts[cut].at, cells.cuts[cut].across());
    Point::new(at.x + u.x * place, at.y + u.y * place)
}

/// A chain and its joints: joint `j` is before piece `j`, and one more is after the last. Those two
/// are the same one if the outline is closed.
struct Chained<'a> {
    cells: &'a Cells,
    found: &'a [Piece],
    lay: &'a Lay,
}

impl Chained<'_> {
    /// The pieces that meet in a joint, unless an open outline ends there.
    fn meeting(&self, j: usize) -> Option<(usize, usize)> {
        let n = self.found.len();
        if j > 0 && j < n {
            Some((j - 1, j))
        } else if self.lay.closed {
            Some((n - 1, 0))
        } else {
            None
        }
    }

    fn is_smooth(&self, j: usize) -> bool {
        if j == 0 || j == self.found.len() {
            self.lay.closed && !self.lay.corner
        } else {
            self.found[j].joint.is_smooth()
        }
    }

    /// Where the two pieces of a smooth joint join.
    fn smooth(&self, runs: &[Run], j: usize, off: &impl Fn(usize, f64) -> f64) -> Option<Smooth> {
        let (p, q) = self.meeting(j).filter(|_| self.is_smooth(j))?;
        let next = &self.found[q];
        let axis = (next.level && !next.kind.is_line()).then_some(next.axis);
        let lap = if q == 0 { self.cells.n } else { 0 };
        let cuts = (runs[p].b, runs[q].a + lap);
        let (p, q) = (runs[p].fit.as_ref()?, runs[q].fit.as_ref()?);
        let off = off(j, (p.to.bend - q.from.bend).abs());
        Some(Smooth::new(self.cells, cuts, p, q, axis, off))
    }

    /// The place of a joint, between the two pieces as they now are.
    fn place(&self, runs: &[Run], j: usize, joint: Option<&Smooth>) -> Point {
        let Some((p, q)) = self.meeting(j) else {
            return match self.lay.ends {
                Some(e) => e[usize::from(j > 0)].at,
                None if j == 0 => runs[0].shape[0],
                None => runs[runs.len() - 1].shape[3],
            };
        };
        let (e, s) = (runs[p].shape[3], runs[q].shape[0]);
        let mid = |e: Point, s: Point| Point::new(0.5 * (e.x + s.x), 0.5 * (e.y + s.y));
        let (d1, d2) = (runs[p].direction(true), runs[q].direction(false));
        if let Some(x) = joint {
            let on = |e: Point, d: Vec2, side: usize| {
                let past = x.past[side];
                let up = 0.5 * x.at[side].bend * past;
                Point::new(e.x + past * (d.x - up * d.y), e.y + past * (d.y + up * d.x))
            };
            return mid(on(e, d1, 0), on(s, d2, 1));
        }
        let (gap, sin) = (s - e, d1.cross(d2));
        if self.is_smooth(j) || sin.abs() < 0.05 {
            return mid(e, s);
        }
        let far = (gap.cross(d2) / sin).clamp(-1.0, 1.0 + 2.0 * gap.norm());
        let at = Point::new(e.x + d1.x * far, e.y + d1.y * far);
        // A corner is in the pixels between the two.
        let lap = if runs[q].a < runs[p].b {
            self.cells.n
        } else {
            0
        };
        match self.cells.pixels(runs[p].b, runs[q].a + lap) {
            Some(b) => {
                let out = outside(&b, at);
                Point::new(at.x - out.x, at.y - out.y)
            }
            None => at,
        }
    }
}

/// Make the pieces of a chain meet. `off` says of a joint at a cut how far from it that may be, if
/// the pieces bend by so much more or less than each other. Returns the pieces, and where they
/// pass each cut from `first` to `last`.
pub fn hang(
    cells: &Cells,
    found: &[Piece],
    off: impl Fn(usize, f64) -> f64,
    lay: &Lay,
) -> (Vec<Piece>, Vec<Crossing>) {
    let n = found.len();
    let chain = Chained { cells, found, lay };
    let mut runs: Vec<Run> = found.iter().map(|p| Run::new(cells, p)).collect();
    let mut joints: Vec<Option<Smooth>> = (0..=n).map(|j| chain.smooth(&runs, j, &off)).collect();
    // Lines first: they have only their places to follow, and curves then follow them.
    for (k, run) in runs.iter_mut().enumerate() {
        if !run.kind.is_line() || run.fit.is_none() {
            continue;
        }
        let place = |j: usize, side: usize| joints[j].map(|s| s.at[side].place);
        run.shape = follow(cells, run, place(k, 1), place(k + 1, 0));
        let d = run.direction(true);
        for (j, side) in [(k, 1), (k + 1, 0)] {
            if let Some(s) = joints[j].as_mut() {
                s.meet(side, d.y.det_atan2(d.x));
            }
        }
        // A closed outline's first joint is its last.
        if lay.closed && k == 0 {
            joints[n] = joints[0];
        } else if lay.closed && k + 1 == n {
            joints[0] = joints[n];
        }
    }
    for (k, run) in runs.iter_mut().enumerate() {
        let at = |s: Smooth, side: usize| [s.at[side].place, s.at[side].angle];
        let want = [joints[k].map(|s| at(s, 1)), joints[k + 1].map(|s| at(s, 0))];
        if let Some(c) = run.cubic.as_mut() {
            c.hold(cells, want);
            run.shape = c.shape();
        }
    }
    for k in 0..n {
        // A short line inside a cell, between its neighbours as they are now.
        if runs[k].kind.is_line() && runs[k].a >= runs[k].b {
            let (p, q) = ((k + n - 1) % n, (k + 1) % n);
            if let Some(c) = cap(cells, runs[k].b, &runs[p].shape, &runs[q].shape) {
                runs[k].shape = c.shape;
            }
        }
    }
    let places: Vec<Point> = (0..=n)
        .map(|j| chain.place(&runs, j, joints[j].as_ref()))
        .collect();
    let mut out = found.to_vec();
    let mut spans = Vec::with_capacity(n);
    for (k, r) in runs.iter().enumerate() {
        let span;
        (out[k].shape, span) = reach(r, places[k], places[k + 1]);
        spans.push(span);
    }
    (out, passes(cells, &runs, &spans, lay))
}

/// A line whose ends are wanted at these places of its first and last cut: through both, or
/// through the one and otherwise as its cells have it.
fn follow(cells: &Cells, r: &Run, from: Option<f64>, to: Option<f64>) -> [Point; 4] {
    let Some(fit) = &r.fit else { return r.shape };
    let c = &fit.cov;
    let (p, q) = (fit.from.place, fit.to.place);
    let (p, q) = match (from, to) {
        (None, None) => return r.shape,
        (Some(f), None) => (f, q + c[3][0] / c[0][0].max(1e-12) * (f - p)),
        (None, Some(t)) => (p + c[0][3] / c[3][3].max(1e-12) * (t - q), t),
        (Some(f), Some(t)) => (f, t),
    };
    straight(on(cells, r.a, p), on(cells, r.b, q))
}

/// A piece run on, or cut short, to end in these two points, and the stretch of its old parameter
/// that it now covers.
fn reach(r: &Run, from: Point, to: Point) -> ([Point; 4], (f64, f64)) {
    if r.kind.is_line() {
        return (straight(from, to), (0.0, 1.0));
    }
    let p = &r.shape;
    if let (Kind::Round, Some(f)) = (r.kind, &r.fit) {
        // An arc goes on turning as it did.
        let before = (p[0] - from).dot(r.direction(false));
        let after = (to - p[3]).dot(r.direction(true));
        let turn = f.turn + f.to.bend * (before + after);
        let long = (f.turn / f.to.bend).abs().max(1e-6);
        let long = if long.is_finite() {
            long
        } else {
            p[0].dist(p[3]).max(1e-6)
        };
        let turn = turn.clamp(-MOST, MOST);
        return (
            round(from, to, 0.5 * turn),
            (-before / long, 1.0 + after / long),
        );
    }
    let ahead = |at: Point, end: Point, side: bool| {
        let v = r.direction(side);
        let speed = if side {
            3.0 * p[3].dist(p[2])
        } else {
            3.0 * p[1].dist(p[0])
        };
        ((at - end).dot(v) / speed.max(0.5)).clamp(-0.3, 0.3)
    };
    let (t0, t1) = (ahead(from, p[0], false), 1.0 + ahead(to, p[3], true));
    // The blossom of the cubic: its control points over another stretch.
    let blossom = |a: f64, b: f64, c: f64| {
        let mix =
            |p: Point, q: Point, t: f64| Point::new(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t);
        let q = [mix(p[0], p[1], a), mix(p[1], p[2], a), mix(p[2], p[3], a)];
        let s = [mix(q[0], q[1], b), mix(q[1], q[2], b)];
        mix(s[0], s[1], c)
    };
    let q = [
        blossom(t0, t0, t0),
        blossom(t0, t0, t1),
        blossom(t0, t1, t1),
        blossom(t1, t1, t1),
    ];
    let by = |p: Point, v: Vec2| Point::new(p.x + v.x, p.y + v.y);
    (
        [from, by(q[1], from - q[0]), by(q[2], to - q[3]), to],
        (t0, t1),
    )
}

/// Where the pieces pass each cut.
fn passes(cells: &Cells, runs: &[Run], spans: &[(f64, f64)], lay: &Lay) -> Vec<Crossing> {
    let mut out = Vec::with_capacity(lay.last - lay.first + 1);
    for (k, r) in runs.iter().enumerate() {
        if r.a > r.b || r.fit.is_none() && r.a == r.b {
            continue;
        }
        // The cuts inside the cell of a corner: whichever piece is found nearer to them.
        while lay.first + out.len() < r.a {
            out.push((k, 0.0));
        }
        let (t0, t1) = spans[k];
        let poly = Poly::cubic(&r.shape);
        for i in r.a.max(lay.first + out.len())..=r.b.min(lay.last) {
            let t = match &r.cubic {
                Some(c) => c.passes(i),
                None => {
                    let u = (i - r.a) as f64 / (r.b - r.a) as f64;
                    poly.meet(&cells.cuts[i], u).unwrap_or(u)
                }
            };
            out.push((k, ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)));
        }
    }
    let k = runs.len() - 1;
    while lay.first + out.len() <= lay.last {
        let whole = lay.closed && lay.first + out.len() == lay.last;
        out.push(if whole { out[0] } else { (k, 1.0) });
    }
    out
}
