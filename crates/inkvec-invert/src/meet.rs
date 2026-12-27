//! How two pieces meet.
//!
//! Each was fitted alone, and says where it is at the cut it ends at, in which direction it runs
//! there and how sure that is. Two that belong together nearly meet; what is left between them
//! has to be made up for by both, each by as much as it is in doubt, and that has its price: half
//! the square of the gap over its variance.
//!
//! Between their cuts lies a cell that belongs to neither. Wherever in it they meet, together
//! they have to leave the area it holds.

use crate::arc::inverse;
use crate::cells::{cross, Calm, Cells};
use crate::piece::{End, Fit};
use crate::price::Kind;
use crate::search::{Joint, Piece};
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};
use std::f64::consts::FRAC_PI_2;

/// Where a chain of pieces is at a cut, and how sure that is.
#[derive(Clone, Copy, Debug)]
pub(crate) struct State {
    pub end: End,
    /// How its place, its direction and its bend vary together.
    pub var: Three,
}

impl State {
    pub(crate) fn from(fit: &Fit) -> Self {
        Self {
            end: fit.from,
            var: part(fit, 0, 0),
        }
    }

    pub(crate) fn to(fit: &Fit) -> Self {
        Self {
            end: fit.to,
            var: part(fit, 3, 3),
        }
    }
}

/// How the place, the direction and the bend of one state vary with those of another.
pub(crate) type Share = Three;

/// States that have nothing to do with each other.
pub(crate) const APART: Share = [[0.0; 3]; 3];

type Three = [[f64; 3]; 3];

/// Three rows and columns of what a fit says of its two ends.
pub(crate) fn part(fit: &Fit, i: usize, j: usize) -> Three {
    [0, 1, 2].map(|a| [0, 1, 2].map(|b| fit.cov[i + a][j + b]))
}

/// The short line that joins two pieces inside cell `j`.
pub(crate) fn cap(cells: &Cells, j: usize, p: &[Point; 4], q: &[Point; 4]) -> Option<Piece> {
    let unit = |v: Vec2| {
        let l = v.norm().max(1e-9);
        Vec2 {
            x: v.x / l,
            y: v.y / l,
        }
    };
    let g = Gap {
        e: p[3],
        s: q[0],
        d1: unit(p[3] - p[2]),
        d2: unit(q[1] - q[0]),
    };
    let ([a, b], _) = capped(cells, (j, j + 1), &g)?;
    Some(Piece {
        kind: Kind::Line,
        joint: Joint::Corner,
        level: false,
        axis: 0.0,
        paid: [0.0; 2],
        a: j + 1,
        b: j,
        shape: straight(a, b),
    })
}

/// The straight line through two points, as a cubic.
pub(crate) fn straight(a: Point, b: Point) -> [Point; 4] {
    let m = |u: f64| Point::new(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u);
    [a, m(1.0 / 3.0), m(2.0 / 3.0), b]
}

/// The axis nearest to a direction, radians.
pub(crate) fn axis(angle: f64) -> f64 {
    (angle / FRAC_PI_2).round() * FRAC_PI_2
}

/// The axis nearest to the direction in which two pieces join.
pub(crate) fn axis_between(x: &End, from: &End) -> f64 {
    axis(x.angle + 0.5 * turn(x.angle, from.angle))
}

/// A line over the cells from cut `a` to cut `b` turned to the nearest axis, and what its cells
/// charge for that, if it is no more than `enough`.
pub(crate) fn upright(
    cells: &Cells,
    a: usize,
    b: usize,
    fit: &Fit,
    enough: f64,
) -> Option<(Fit, f64)> {
    let to = axis(fit.from.angle);
    let by = turn(fit.from.angle, to);
    let c = &fit.cov;
    let var = c[1][1].max(1e-12);
    let cost = 0.5 * by * by / var;
    if cost > enough {
        return None;
    }
    let mut out = *fit;
    (out.from.angle, out.to.angle) = (to, to);
    out.from.place += c[0][1] / var * by;
    out.to.place += c[3][1] / var * by;
    for i in 0..6 {
        for j in 0..6 {
            out.cov[i][j] = if i % 3 != 0 || j % 3 != 0 {
                0.0
            } else {
                c[i][j] - c[i][1] * c[j][1] / var
            };
        }
    }
    let on = |cut: usize, place: f64| {
        let (at, u) = (cells.cuts[cut].at, cells.cuts[cut].across());
        Point::new(at.x + u.x * place, at.y + u.y * place)
    };
    out.shape = straight(on(a, out.from.place), on(b, out.to.place));
    Some((out, cost))
}

/// Two pieces made to meet: up to three numbers that would be nought if they did, and how these
/// answer to the state each piece is in.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Meeting {
    /// What it costs.
    pub cost: f64,
    /// How far past its cut the first runs until they meet, and the second before its own, px.
    pub past: [f64; 2],
    /// The axis they run along where they meet, radians, if they are held to one.
    pub axis: Option<f64>,
    /// How each number answers to the place, the direction and the bend of the first piece, and to
    /// those of the second.
    by: [Three; 2],
    /// The inverse of their variance, and that times the numbers.
    inv: [[f64; 3]; 3],
    push: [f64; 3],
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A matrix times a vector.
fn apply(m: &Three, v: &[f64; 3]) -> [f64; 3] {
    [dot(&m[0], v), dot(&m[1], v), dot(&m[2], v)]
}

impl Meeting {
    /// `off` are the numbers, `by` how they answer to the two states, `share` how the second state
    /// varies with the first, and `loose` the variance they would have if both were certain.
    fn new(
        x: &State,
        from: &State,
        share: &Share,
        off: [f64; 3],
        by: [Three; 2],
        loose: Three,
        past: [f64; 2],
    ) -> Self {
        let mut s = loose;
        let one = by[0].map(|b| apply(&x.var, &b));
        let two = by[1].map(|b| apply(&from.var, &b));
        let both = by[0].map(|b| apply(share, &b));
        for i in 0..3 {
            for j in 0..=i {
                let v = dot(&by[0][i], &one[j])
                    + dot(&by[1][i], &two[j])
                    + dot(&by[1][i], &both[j])
                    + dot(&by[1][j], &both[i]);
                s[i][j] += v;
                if i != j {
                    s[j][i] += v;
                }
            }
        }
        let inv = inverse(&s).unwrap_or_else(|| {
            let d = |i: usize| 1.0 / s[i][i];
            [[d(0), 0.0, 0.0], [0.0, d(1), 0.0], [0.0, 0.0, d(2)]]
        });
        let push = apply(&inv, &off);
        Self {
            cost: 0.5 * dot(&push, &off),
            past,
            axis: None,
            by,
            inv,
            push,
        }
    }

    /// Two pieces that run on into each other about at a cut: within `off` of it.
    ///
    /// If one runs on for `s` past the cut before the other takes over, and bends by `less` more,
    /// then at the cut they differ by `less · s` in direction and by half of `less · s²` in place.
    /// So a joint may slide, but whoever wants to slide it turns and shifts both by the same `s`.
    pub(crate) fn smooth(x: &State, from: &State, share: &Share, off: f64) -> Self {
        let less = x.end.bend - from.end.bend;
        let (e, d) = (
            from.end.place - x.end.place,
            turn(x.end.angle, from.end.angle),
        );
        let free = (less * off).powi(2);
        let s = less * off * off * d / (free + x.var[1][1] + from.var[1][1] + 1e-9);
        Self::new(
            x,
            from,
            share,
            [e - 0.5 * less * s * s, d, 0.0],
            [
                [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0; 3]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0; 3]],
            ],
            [
                [free * s * s + 1e-6, -free * s, 0.0],
                [-free * s, free + 1e-6, 0.0],
                [0.0, 0.0, 1.0],
            ],
            [s, -s],
        )
    }

    /// The same, and where they join they run along the axis `to`.
    pub(crate) fn level(x: &State, from: &State, share: &Share, off: f64, to: f64) -> Option<Self> {
        let (p, q) = (turn(to, x.end.angle), turn(to, from.end.angle));
        if p.abs().max(q.abs()) > ASLANT {
            return None;
        }
        let (k1, k2) = (x.end.bend, from.end.bend);
        let less = k1 - k2;
        let far = off * off;
        let s = -far * (k1 * p + k2 * q)
            / (far * (k1 * k1 + k2 * k2) + x.var[1][1] + from.var[1][1] + 1e-9);
        let by = [less * s, k1, k2];
        let mut loose = by.map(|a| by.map(|b| far * a * b));
        for (i, row) in loose.iter_mut().enumerate() {
            row[i] += 1e-6;
        }
        let mut m = Self::new(
            x,
            from,
            share,
            [from.end.place - x.end.place - 0.5 * less * s * s, p, q],
            [
                [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0; 3]],
                [[1.0, 0.0, 0.0], [0.0; 3], [0.0, 1.0, 0.0]],
            ],
            loose,
            [s, -s],
        );
        m.axis = Some(to);
        Some(m)
    }

    /// How the two pieces are at their cuts once they meet.
    pub(crate) fn met(&self, x: &State, from: &State) -> [End; 2] {
        [(x, 0), (from, 1)].map(|(s, side)| {
            let pull = [0, 1, 2].map(|c| {
                (0..3)
                    .map(|i| self.by[side][i][c] * self.push[i])
                    .sum::<f64>()
            });
            moved(&s.end, &apply(&s.var, &pull))
        })
    }

    /// What the pixels of a merged cell charge two pieces that meet in it, beyond its area.
    ///
    /// Together they are one smooth way through it. The meeting has told where that enters and
    /// leaves and in which directions; it is still free to give in to what the pixels say, as
    /// far as either piece is in doubt.
    pub(crate) fn hides(&self, calm: &Calm, x: &State, from: &State) -> f64 {
        let [e, s] = self.met(x, from);
        let half = 0.5 * calm.long;
        let more = half * (turn(calm.along[0], e.angle) + turn(calm.along[1], s.angle));
        let d = [e.place, s.place, 0.0, more - s.place + e.place];
        let (cost, _) = calm.pays(&d);
        cost.max(calm.least)
    }

    /// The far end of the second piece follows its near end, and the start of the chain follows
    /// the end of the first: by what each pair shares. Returns the two, and what they share now.
    pub(crate) fn carry(&self, start: &State, share: &Share, fit: &Fit) -> (State, State, Share) {
        let seen = |m: Three, side: usize| m.map(|row| self.by[side].map(|b| dot(&row, &b)));
        let less = |a: &[f64; 3], b: &[f64; 3]| dot(a, &apply(&self.inv, b));
        let follow = |s: &State, by: &Three| {
            let mut out = State {
                end: moved(&s.end, &by.map(|b| dot(&b, &self.push))),
                var: s.var,
            };
            for i in 0..3 {
                for j in 0..=i {
                    out.var[i][j] -= less(&by[i], &by[j]);
                    out.var[j][i] = out.var[i][j];
                }
                out.var[i][i] = out.var[i][i].max(1e-12);
            }
            out
        };
        let (far, near) = (seen(part(fit, 3, 0), 1), seen(*share, 0));
        (
            follow(&State::to(fit), &far),
            follow(start, &near),
            near.map(|s| far.map(|f| -less(&s, &f))),
        )
    }
}

/// An end with its three numbers less by so much.
fn moved(e: &End, by: &[f64; 3]) -> End {
    End {
        place: e.place - by[0],
        angle: e.angle - by[1],
        bend: e.bend - by[2],
    }
}

/// How far from an axis a joint is still tried along it, radians.
const ASLANT: f64 = 0.5;

/// Two pieces on either side of a cell, run on straight into it.
struct Gap {
    /// The end of the first and the start of the second.
    e: Point,
    s: Point,
    /// Their directions.
    d1: Vec2,
    d2: Vec2,
}

impl Gap {
    fn new(cells: &Cells, (i, j): (usize, usize), end: &End, start: &End) -> Self {
        let on = |c: usize, place: f64| {
            let (at, u) = (cells.cuts[c].at, cells.cuts[c].across());
            Point::new(at.x + u.x * place, at.y + u.y * place)
        };
        let dir = |a: f64| {
            let (s, c) = a.det_sin_cos();
            Vec2 { x: c, y: s }
        };
        Self {
            e: on(i, end.place),
            s: on(j, start.place),
            d1: dir(end.angle),
            d2: dir(start.angle),
        }
    }

    /// The area drawn from cut `i` to cut `j` by a path through these points, less what the cells
    /// there hold.
    fn excess(&self, cells: &Cells, (i, j): (usize, usize), through: &[Point]) -> f64 {
        let mut sum = cross(cells.cuts[i].at, self.e);
        let mut last = self.e;
        for &p in through {
            sum += cross(last, p);
            last = p;
        }
        sum += cross(last, self.s) + cross(self.s, cells.cuts[j].at);
        0.5 * sum - cells.area(i, j)
    }
}

/// `v` turned by a right angle to the left.
fn left(v: Vec2) -> Vec2 {
    Vec2 { x: -v.y, y: v.x }
}

/// Run on from a point for `l` in direction `d`, bending by `k`.
fn on(p: Point, d: Vec2, k: f64, l: f64) -> Point {
    let (n, up) = (left(d), 0.5 * k * l * l);
    Point::new(p.x + d.x * l + n.x * up, p.y + d.y * l + n.y * up)
}

/// Two pieces of which one runs on into the other somewhere between two cuts: where they run in
/// the same direction. There they have to be in the same place, and together leave the area the
/// cells hold.
pub(crate) fn inside(
    cells: &Cells,
    cell: (usize, usize),
    x: &State,
    from: &State,
    share: &Share,
) -> Meeting {
    let long = reach(cells, cell, x, from);
    let (k1, k2) = (x.end.bend, from.end.bend);
    let (by, less) = (turn(x.end.angle, from.end.angle), k1 - k2);
    let far = if less.abs() * long > 1e-4 {
        ((by - k2 * long) / less).clamp(0.0, long)
    } else {
        0.5 * long
    };
    let back = long - far;
    let angle = Angle {
        off: by - k1 * far - k2 * back,
        by: [-1.0, 1.0],
        bend: [-far, -back],
        loose: (0.3 * long * less).powi(2) + 1e-6,
    };
    joined(cells, cell, x, from, share, (far, back), &angle)
}

/// The same, and where the one runs on into the other both run along the axis `to`.
pub(crate) fn inside_level(
    cells: &Cells,
    cell: (usize, usize),
    x: &State,
    from: &State,
    share: &Share,
    to: f64,
) -> Option<Meeting> {
    let long = reach(cells, cell, x, from);
    let (k1, k2) = (x.end.bend, from.end.bend);
    // Either's direction at `far` is a + k · far, against the axis.
    let (a1, a2) = (turn(to, x.end.angle), turn(to, from.end.angle) - k2 * long);
    if a1.abs().max((a2 + k2 * long).abs()) > ASLANT {
        return None;
    }
    let straight = k1.abs().max(k2.abs()) * long < 1e-4;
    let far = if straight {
        0.5 * long
    } else {
        (-(k1 * a1 + k2 * a2) / (k1 * k1 + k2 * k2)).clamp(0.0, long)
    };
    let back = long - far;
    let (r1, r2) = (a1 + k1 * far, a2 + k2 * far);
    // One of the two that are off is made up for by where the joint is, as far as the cell goes.
    let (u1, u2) = if straight { (1.0, 1.0) } else { (k1, k2) };
    let size = u1.det_hypot(u2);
    let (u1, u2) = (u1 / size, u2 / size);
    let angle = Angle {
        off: u2 * r1 - u1 * r2,
        by: [u2, -u1],
        bend: [u2 * far, u1 * back],
        loose: 1e-6,
    };
    let mut m = joined(cells, cell, x, from, share, (far, back), &angle);
    let var = u1 * u1 * x.var[1][1] + u2 * u2 * from.var[1][1] + 1e-6;
    m.cost += 0.5 * (u1 * r1 + u2 * r2).powi(2) / var;
    m.axis = Some(to);
    Some(m)
}

/// How long the way is from the end of one piece to the start of the next.
fn reach(cells: &Cells, cell: (usize, usize), x: &State, from: &State) -> f64 {
    between(cells, cell, [x.end, from.end])
}

/// The same, given where the two are.
pub(crate) fn between(cells: &Cells, cell: (usize, usize), [end, start]: [End; 2]) -> f64 {
    let g = Gap::new(cells, cell, &end, &start);
    g.e.dist(g.s)
}

/// What two directions leave to be desired: how much, how that answers to each of them and to how
/// much each piece bends, and the variance it has if all of these are certain.
struct Angle {
    off: f64,
    by: [f64; 2],
    bend: [f64; 2],
    loose: f64,
}

/// Two pieces that run on into each other `far` past the end of the first and `back` before the
/// start of the second.
fn joined(
    cells: &Cells,
    cell: (usize, usize),
    x: &State,
    from: &State,
    share: &Share,
    (far, back): (f64, f64),
    angle: &Angle,
) -> Meeting {
    let g = Gap::new(cells, cell, &x.end, &from.end);
    let (k1, k2) = (x.end.bend, from.end.bend);
    let (p, q) = (on(g.e, g.d1, k1, far), on(g.s, g.d2, k2, -back));
    let (f3, b3) = (far.powi(3), back.powi(3));
    let excess = g.excess(cells, cell, &[p, q]) + (f3 * k1 + b3 * k2) / 12.0;
    let n = {
        let (n1, n2) = (left(g.d1), left(g.d2));
        let l = (n1.x + n2.x).det_hypot(n1.y + n2.y).max(1e-9);
        Vec2 {
            x: (n1.x + n2.x) / l,
            y: (n1.y + n2.y) / l,
        }
    };
    let c1 = cells.cuts[cell.0].across().dot(left(g.d1));
    let c2 = cells.cuts[cell.1].across().dot(left(g.d2));
    let doubt = cells.doubt2[cell.1] - cells.doubt2[cell.0];
    let (f2, b2) = (0.5 * far * far, 0.5 * back * back);
    Meeting::new(
        x,
        from,
        share,
        [excess, (q - p).dot(n), angle.off],
        [
            [
                [-far * c1, -f2, -f3 / 6.0],
                [-c1, -far, -f2],
                [0.0, angle.by[0], angle.bend[0]],
            ],
            [
                [-back * c2, b2, -b3 / 6.0],
                [c2, -back, b2],
                [0.0, angle.by[1], angle.bend[1]],
            ],
        ],
        [[doubt, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, angle.loose]],
        [far, back],
    )
}

/// How far a point is outside a box of pixels, and in which direction, px.
pub(crate) fn outside(b: &[f64; 4], p: Point) -> Vec2 {
    Vec2 {
        x: (p.x - b[1]).max(0.0) - (b[0] - p.x).max(0.0),
        y: (p.y - b[3]).max(0.0) - (b[2] - p.y).max(0.0),
    }
}

/// How far a corner is from where its cell allows it, px, and in which direction: `out` of the
/// pixels, or behind the end of the first piece (`far` before it) or the start of the second.
fn astray(g: &Gap, out: Vec2, far: f64, back: f64) -> (f64, Vec2) {
    let l = out.norm();
    if l >= (-far).max(-back) {
        let s = 1.0 / l.max(1e-12);
        let way = Vec2 {
            x: out.x * s,
            y: out.y * s,
        };
        (l, way)
    } else if -far > -back {
        let way = Vec2 {
            x: -g.d1.x,
            y: -g.d1.y,
        };
        (-far, way)
    } else {
        (-back, g.d2)
    }
}

/// What it costs to let two pieces meet inside cell `j`, in one corner or joined by a short line
/// between two: whether they reach each other there, and whether that leaves the area the cell
/// holds.
pub(crate) fn corner(cells: &Cells, j: usize, x: &State, from: &State) -> (Meeting, f64) {
    let g = Gap::new(cells, (j, j + 1), &x.end, &from.end);
    let (n1, n2) = (left(g.d1), left(g.d2));
    let (k1, k2) = (x.end.bend, from.end.bend);
    let sin = g.d1.cross(g.d2);
    // How far along the first and back along the second they meet, and where that is.
    let (far, back, m) = if sin.abs() < 0.05 {
        // Hardly a corner: where in the cell it lies cannot be told, only that they meet.
        let l = 0.5 * g.s.dist(g.e);
        let (p, q) = (on(g.e, g.d1, k1, l), on(g.s, g.d2, k2, -l));
        (l, l, Point::new(0.5 * (p.x + q.x), 0.5 * (p.y + q.y)))
    } else {
        let (mut far, mut back) = (0.0f64, 0.0f64);
        for _ in 0..3 {
            let (l, r) = (far.clamp(-4.0, 4.0), back.clamp(-4.0, 4.0));
            let (up, down) = (0.5 * k1 * l * l, 0.5 * k2 * r * r);
            let gap = Vec2 {
                x: g.s.x + n2.x * down - g.e.x - n1.x * up,
                y: g.s.y + n2.y * down - g.e.y - n1.y * up,
            };
            (far, back) = (gap.cross(g.d2) / sin, g.d1.cross(gap) / sin);
        }
        (far, back, on(g.e, g.d1, k1, far.clamp(-4.0, 4.0)))
    };
    // By how much that is past what the cell allows, and the way back in: into its pixels, or
    // not behind either end.
    let (away, answer, slack) = if sin.abs() < 0.05 {
        let gap = g.s - g.e;
        let bow = 0.5 * far * far * (k1 - k2);
        (
            0.5 * (g.d1.cross(gap) + g.d2.cross(gap)) - bow,
            [-1.0, 1.0],
            0.0,
        )
    } else {
        let (by, w) = astray(&g, outside(&cells.boxes[j], m), far, back);
        // Shifted by `a` and `b` to their left, two lines meet by (a d₂ − b d₁) / sin further. All
        // of it times the sine, so that it stays finite as they become parallel.
        if by > 0.0 {
            (
                by * sin,
                [w.dot(g.d2), -w.dot(g.d1)],
                (cells.past(j, j + 1) * sin).powi(2),
            )
        } else {
            (0.0, [0.0, 0.0], 1.0)
        }
    };
    // Bends are followed no further than that.
    let (l, r) = (far.clamp(-4.0, 4.0), back.clamp(-4.0, 4.0));
    let (f2, b2) = (0.5 * l * l, 0.5 * r * r);
    let (f3, b3) = (l.powi(3), r.powi(3));
    let excess = g.excess(cells, (j, j + 1), &[m]) + (f3 * k1 + b3 * k2) / 12.0;
    let (c1, c2) = (
        cells.cuts[j].across().dot(n1),
        cells.cuts[j + 1].across().dot(n2),
    );
    let doubt = cells.doubt2[j + 1] - cells.doubt2[j];
    let once = Meeting::new(
        x,
        from,
        &APART,
        [excess, away, 0.0],
        [
            [
                [-far * c1, -0.5 * far * far, -f3 / 6.0],
                [answer[0] * c1, answer[0] * far, answer[0] * f2],
                [0.0; 3],
            ],
            [
                [-back * c2, 0.5 * back * back, -b3 / 6.0],
                [answer[1] * c2, -answer[1] * back, answer[1] * b2],
                [0.0; 3],
            ],
        ],
        [[doubt, 0.0, 0.0], [0.0, slack + 1e-6, 0.0], [0.0, 0.0, 1.0]],
        [far, back],
    );
    // Cells that were merged are smooth inside, and what turns there turns little.
    let hides = cells.hides[j];
    if hides.is_finite() {
        let more = (sin.det_atan2(g.d1.dot(g.d2)).abs() / hides - 1.0).max(0.0);
        let once = Meeting {
            cost: once.cost + 2.0 * more * more,
            ..once
        };
        return (once, f64::INFINITY);
    }
    (
        once,
        capped(cells, (j, j + 1), &g).map_or(f64::INFINITY, |c| c.1),
    )
}

/// The short line between two pieces that do not meet in cell `j`: its ends, as far along the one
/// as back along the other, where the cell's area is right. And what that costs.
fn capped(cells: &Cells, (j, to): (usize, usize), g: &Gap) -> Option<([Point; 2], f64)> {
    let ends = |t: f64| {
        [
            Point::new(g.e.x + g.d1.x * t, g.e.y + g.d1.y * t),
            Point::new(g.s.x - g.d2.x * t, g.s.y - g.d2.y * t),
        ]
    };
    // The area is a quadratic of how far: three looks fix it.
    let f = |t: f64| g.excess(cells, (j, to), &ends(t));
    let (f0, f1, f2) = (f(0.0), f(1.0), f(2.0));
    let c2 = 0.5 * (f0 - 2.0 * f1 + f2);
    let c1 = f1 - f0 - c2;
    let far = if c2.abs() < 1e-9 {
        if c1.abs() < 1e-9 {
            return None;
        }
        -f0 / c1
    } else {
        let d = c1 * c1 - 4.0 * c2 * f0;
        if d < 0.0 {
            return None;
        }
        let r = d.sqrt();
        let (p, q) = ((-c1 - r) / (2.0 * c2), (-c1 + r) / (2.0 * c2));
        // The nearer one that does not go back.
        let (p, q) = (p.min(q), p.max(q));
        if p > -0.1 {
            p
        } else {
            q
        }
    };
    if !(-0.1..8.0).contains(&far) {
        return None;
    }
    let ends = ends(far);
    let away = outside(&cells.boxes[j], ends[0])
        .norm()
        .max(outside(&cells.boxes[j], ends[1]).norm());
    Some((ends, 0.5 * (away / cells.past(j, to)).powi(2)))
}

/// The turn from one direction to another, from −π to π.
pub(crate) fn turn(from: f64, to: f64) -> f64 {
    let mut d = to - from;
    while d > std::f64::consts::PI {
        d -= std::f64::consts::TAU;
    }
    while d < -std::f64::consts::PI {
        d += std::f64::consts::TAU;
    }
    d
}
