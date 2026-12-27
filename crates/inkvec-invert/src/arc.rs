//! The best single round arc over a run of cells, with both ends free.
//!
//! More than a third of the curves artists draw are arcs of a circle, and two thirds of those are
//! exact quarters of one. An arc has three numbers where a cubic has eight, so a few pixels are
//! enough to know it well: the small round corners of a drawing, which no cubic can be told from
//! the areas of, come out round.
//!
//! The circle is kept as a point in the middle of the arc, the direction there and the bend. That
//! stays good as the arc becomes straight, where a centre would run off to infinity.

use crate::cells::{cross, Calm, Cells, Cut};
use crate::piece::{End, Fit, ANY_PLACE, ASTRAY};
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};
use std::f64::consts::FRAC_PI_2;

/// A circle, seen from a point on it.
#[derive(Clone, Copy, Debug)]
struct Circle {
    /// The point.
    mid: Point,
    /// The direction it is travelled in there, of length 1.
    along: Vec2,
    /// How sharply it bends, 1/px, to the left if positive.
    bend: f64,
}

fn left(v: Vec2) -> Vec2 {
    Vec2 { x: -v.y, y: v.x }
}

impl Circle {
    /// The circle on which `p` and `q` lie, turning by `by` from the one to the other.
    fn between(p: Point, q: Point, by: f64) -> Self {
        let chord = q - p;
        let l = chord.norm().max(1e-9);
        let along = Vec2 {
            x: chord.x / l,
            y: chord.y / l,
        };
        let (s, c) = (0.5 * by).det_sin_cos();
        // Half the turn bulges by this much of the chord, to the right if it turns left.
        let up = -0.5 * l * s / (1.0 + c);
        let n = left(along);
        Self {
            mid: Point::new(0.5 * (p.x + q.x) + n.x * up, 0.5 * (p.y + q.y) + n.y * up),
            along,
            bend: 2.0 * s / l,
        }
    }

    /// The left side of the direction of travel at a point of the circle.
    fn left_at(&self, p: Point) -> Vec2 {
        let (n, d) = (left(self.along), p - self.mid);
        Vec2 {
            x: n.x - self.bend * d.x,
            y: n.y - self.bend * d.y,
        }
    }

    /// The same circle, seen from a point of it `far` past another.
    fn from(&self, p: Point, far: f64) -> Self {
        let n = self.left_at(p);
        let w = n.norm().max(1e-9);
        let t = Vec2 {
            x: n.y / w,
            y: -n.x / w,
        };
        let half = 0.5 * self.bend * far;
        let (s, c) = half.det_sin_cos();
        // The chord of what lies between, half way turned.
        let l = if half.abs() < 1e-6 {
            far
        } else {
            far * s / half
        };
        let to = |s: f64, c: f64| Vec2 {
            x: t.x * c - t.y * s,
            y: t.x * s + t.y * c,
        };
        let e = to(s, c);
        Self {
            mid: Point::new(p.x + l * e.x, p.y + l * e.y),
            along: to(2.0 * s * c, 1.0 - 2.0 * s * s),
            bend: self.bend,
        }
    }

    /// Where along a cut, counted across the outline, it passes.
    fn meet(&self, cut: &Cut) -> Option<f64> {
        let (u, d) = (cut.across(), cut.at - self.mid);
        let n = left(self.along);
        let at = 0.5 * self.bend * d.dot(d) - d.dot(n);
        let by = self.bend * d.dot(u) - u.dot(n);
        let rest = by * by - 2.0 * self.bend * at;
        // Travelled the other way there, or not reached.
        if rest <= 0.0 || by >= 0.0 {
            return None;
        }
        Some(-2.0 * at / (by - rest.sqrt()))
    }

    /// The circle after its points have moved to their left by `d[0] + d[1] x + d[2] r²`, `x` and
    /// `r` being how far ahead of the middle and how far from it they are.
    fn moved(&self, d: [f64; 3]) -> Self {
        let bend = self.bend + 2.0 * d[2];
        let up = 2.0 * d[0] / (1.0 + (1.0 - 2.0 * bend * d[0]).max(0.0).sqrt());
        let (x, y) = (-d[1], 1.0 - bend * up);
        let w = x.det_hypot(y).max(1e-9);
        let (t, n) = (self.along, left(self.along));
        let across = Vec2 {
            x: (t.x * x + n.x * y) / w,
            y: (t.y * x + n.y * y) / w,
        };
        Self {
            mid: Point::new(self.mid.x + n.x * up, self.mid.y + n.y * up),
            along: Vec2 {
                x: across.y,
                y: -across.x,
            },
            bend: bend / w,
        }
    }
}

/// The area between a chord and its arc over the square of the chord, and the length of the arc
/// over the chord's; `z` is half the chord times the bend.
fn segment(z: f64) -> (f64, f64) {
    let q = z * z;
    if q < 0.04 {
        let area = z
            * (1.0 / 6.0
                + q * (1.0 / 20.0 + q * (3.0 / 112.0 + q * (5.0 / 288.0 + q * 35.0 / 2816.0))));
        let long = 1.0 + q * (1.0 / 6.0 + q * (3.0 / 40.0 + q * (5.0 / 112.0 + q * 35.0 / 1152.0)));
        return (area, long);
    }
    let z = z.clamp(-1.0, 1.0);
    let half = z.det_atan2((1.0 - z * z).max(0.0).sqrt());
    let (s, c) = half.det_sin_cos();
    ((half - s * c) / (4.0 * z * z), half / z)
}

/// What the cells from cut `a` to cut `b` say of any smooth piece through all of them, seen from
/// the arc that has their two ends and the area of them all. `None` if that turns too far.
pub(crate) fn calm(cells: &Cells, a: usize, b: usize) -> Option<Calm> {
    let (p, q) = (cells.cuts[a].at, cells.cuts[b].at);
    let chord = q - p;
    let l2 = chord.dot(chord).max(1e-12);
    let bulge = (cells.area(a, b) - 0.5 * cross(p, q)) / l2;
    let mut z = 6.0 * bulge;
    for _ in 0..4 {
        z += 6.0 * (bulge - segment(z.clamp(-0.9, 0.9)).0);
    }
    if z.abs() > 0.6 {
        return None;
    }
    let half = z.det_atan2((1.0 - z * z).sqrt());
    let circle = Circle::between(p, q, 2.0 * half);
    let mut at = Vec::with_capacity(b - a + 1);
    at.push((p, 0.0));
    for i in a + 1..=b {
        let here = if i == b {
            q
        } else {
            let cut = &cells.cuts[i];
            let s = circle.meet(cut).filter(|s| s.abs() < ASTRAY)?;
            let u = cut.across();
            Point::new(cut.at.x + u.x * s, cut.at.y + u.y * s)
        };
        let (last, far) = at[i - a - 1];
        let v = here - last;
        if v.dot(chord) <= 0.0 {
            return None;
        }
        let l = v.norm();
        at.push((here, far + l * segment(0.5 * circle.bend * l).1));
    }
    let long = at[b - a].1;
    let (mut own, mut slope, mut curve) = (0.0, [0.0; 4], [[0.0; 4]; 4]);
    // The four ways of being off, summed up to a share of the length: off by one at the start, at
    // the end, on average, and by a cubic that is nothing at the ends and on average.
    let up_to = |t: f64| {
        let (t2, t3) = (t * t, t * t * t);
        [
            t - 2.0 * t2 + t3,
            t3 - t2,
            3.0 * t2 - 2.0 * t3,
            0.5 * t2 - t3 + 0.5 * t2 * t2,
        ]
    };
    let mut before = up_to(0.0);
    let mut even = 0.0;
    for i in a..b {
        let ((p, last), (q, far)) = (at[i - a], at[i + 1 - a]);
        even += ((far - last) / long).powi(2);
        let l = p.dist(q);
        let r = 0.5 * (cross(cells.cuts[i].at, p) + cross(p, q) + cross(q, cells.cuts[i + 1].at))
            + segment(0.5 * circle.bend * l).0 * l * l
            - cells.area(i, i + 1);
        let w = 1.0 / (cells.doubt2[i + 1] - cells.doubt2[i]);
        let after = up_to(far / long);
        // What is moved to its left holds less.
        let row = [0, 1, 2, 3].map(|k| -long * (after[k] - before[k]));
        own += 0.5 * w * r * r;
        for j in 0..4 {
            slope[j] += w * r * row[j];
            for k in 0..4 {
                curve[j][k] += w * row[j] * row[k];
            }
        }
        before = after;
    }
    let mut out = Calm {
        long,
        along: [0.0; 2],
        own,
        slope,
        curve,
        least: 0.0,
        even,
    };
    let to = chord.y.det_atan2(chord.x);
    out.along = [to - half, to + half];
    if b > a + 4 {
        out.least = least(&out);
    }
    Some(out)
}

/// The least a merged cell can cost.
fn least(c: &Calm) -> f64 {
    // Gauss's method; a trace more on the diagonal keeps it from dividing by nothing.
    let mut m = [[0.0; 5]; 4];
    for i in 0..4 {
        m[i][..4].copy_from_slice(&c.curve[i]);
        m[i][i] += 1e-9 * c.curve[i][i] + 1e-30;
        m[i][4] = -c.slope[i];
    }
    for i in 0..4 {
        for k in i + 1..4 {
            let f = m[k][i] / m[i][i];
            for j in i..5 {
                m[k][j] -= f * m[i][j];
            }
        }
    }
    let mut d = [0.0; 4];
    for i in (0..4).rev() {
        let sum: f64 = (i + 1..4).map(|j| m[i][j] * d[j]).sum();
        d[i] = (m[i][4] - sum) / m[i][i];
    }
    let gain: f64 = (0..4).map(|i| c.slope[i] * d[i]).sum();
    (c.own + 0.5 * gain).max(0.0)
}

/// The most an arc turns, radians: half a circle, and what the picture leaves in doubt of that.
pub const MOST: f64 = 3.4;

/// How far from a circle the arcs in a picture may lie, by their length and how much they turn (up
/// to a quarter): renderers and artists alike draw quarters of circles as cubics, which bulge by up to
/// 3/10,000 of the radius. That is no noise but all to one side, so twice as much is allowed.
const BULGE: f64 = 2e-5;

/// How far out of round an arc may be that is `long` px long and turns by `turn`.
pub(crate) fn bulge(long: f64, turn: f64) -> f64 {
    BULGE * long * turn.abs().min(FRAC_PI_2)
}

/// The doubt of how much an arc turns where no cell says, radians, about what the outline itself
/// seems to turn there.
const ANY_TURN: f64 = 1.0;

/// How far the points of an arc may still move for it to be taken as found, px.
const STILL: f64 = 0.02;

/// The best arc over the cells from a start, one more at a time.
#[derive(Clone, Debug)]
pub struct ArcRun {
    a: usize,
    b: usize,
    circle: Circle,
    /// Where it passes the cuts of its run, for the time being.
    at: Vec<(f64, Point)>,
}

/// What an arc says of itself where it stands.
struct Look {
    cost: f64,
    n: [[f64; 3]; 3],
    g: [f64; 3],
    /// Where it passes the first and the last cut, and the points there.
    ends: [(f64, Point); 2],
    turn: f64,
}

impl ArcRun {
    /// A run of one cell, from cut `a`.
    pub fn new(cells: &Cells, a: usize) -> Self {
        Self::along(cells, a, a + 1)
    }

    /// A run over all the cells from cut `a` to cut `b`.
    pub fn along(cells: &Cells, a: usize, b: usize) -> Self {
        Self {
            a,
            b,
            circle: Self::seen(cells, a, b),
            at: Vec::new(),
        }
    }

    /// Run on over one more cell.
    pub fn grow(&mut self) {
        self.b += 1;
    }

    /// The circle through the first and the last cut that bulges as far as the outline does half
    /// way between them.
    fn seen(cells: &Cells, a: usize, b: usize) -> Circle {
        let (p, q) = (cells.cuts[a].at, cells.cuts[b].at);
        if b == a + 1 {
            return Circle::between(p, q, (cells.turned[b] - cells.turned[a]).clamp(-MOST, MOST));
        }
        // The turn is four times the angle at either end between the chord and the way to the
        // middle of the arc; from any other point of it the two angles add up to half of it.
        let m = cells.cuts[usize::midpoint(a, b)].at;
        let (u, v) = (m - p, q - m);
        let half = u.cross(v).det_atan2(u.dot(v));
        Circle::between(p, q, (2.0 * half).clamp(-MOST, MOST))
    }

    /// The best arc over the cells taken in, or `None` when there is none that stays near them.
    pub fn fit(&mut self, cells: &Cells) -> Option<Fit> {
        if let Some(f) = self.improve(cells) {
            return Some(f);
        }
        self.circle = Self::seen(cells, self.a, self.b);
        self.improve(cells)
    }

    fn improve(&mut self, cells: &Cells) -> Option<Fit> {
        for round in 0..6 {
            let look = self.look(cells)?;
            let inv = inverse(&look.n)?;
            let step = [0, 1, 2].map(|i| (0..3).map(|j| inv[i][j] * look.g[j]).sum::<f64>());
            let gain: f64 = 0.5 * (0..3).map(|i| step[i] * look.g[i]).sum::<f64>();
            let reach = 0.5 * look.ends[0].1.dist(look.ends[1].1);
            let far = step[0].abs() + step[1].abs() * reach + step[2].abs() * reach * reach;
            let now = self.circle;
            let scale = (0.3 * reach.max(0.5) / far.max(1e-12)).min(1.0);
            self.circle = now.moved(step.map(|s| -s * scale));
            if far < STILL || gain < 0.01 || round == 5 && far < 5.0 * STILL {
                return self.describe(cells, &now, &look, &inv, &step, (look.cost - gain).max(0.0));
            }
        }
        None
    }

    /// What it pays where it stands, and the equations for the way it should move.
    fn look(&mut self, cells: &Cells) -> Option<Look> {
        let (a, b, circle) = (self.a, self.b, self.circle);
        // Where it passes the cuts, one after the other, and how long it is.
        self.at.clear();
        let mut long = 0.0;
        for i in a..=b {
            let cut = &cells.cuts[i];
            let s = circle.meet(cut).filter(|s| s.abs() < ASTRAY)?;
            let u = cut.across();
            let p = Point::new(cut.at.x + u.x * s, cut.at.y + u.y * s);
            if let Some(&(_, last)) = self.at.last() {
                let v = p - last;
                if v.dot(cut.at - cells.cuts[i - 1].at) <= 0.0 {
                    return None;
                }
                let l = v.norm();
                long += l * segment(0.5 * circle.bend * l).1;
            }
            self.at.push((s, p));
        }
        let total = circle.bend * long;
        if total.abs() > MOST {
            return None;
        }
        // Seen from the middle of the stretch it covers now.
        let (from, to) = (self.at[0], self.at[b - a]);
        self.circle = circle.from(from.1, 0.5 * long);
        let c = self.circle;
        let of = |p: Point| {
            let d = p - c.mid;
            [1.0, d.dot(c.along), d.dot(d)]
        };
        let (mut n, mut g, mut sum) = ([[0.0; 3]; 3], [0.0; 3], 0.0);
        let cost = &mut sum;
        let bulge = bulge(long, total);
        let mut before = of(from.1);
        // How the place where a cut is passed answers to the three numbers.
        let across = |row: &[f64; 3], i: usize| {
            let by = c.left_at(self.at[i - a].1).dot(cells.cuts[i].across());
            row.map(|v| v / by.max(0.3))
        };
        for i in a..b {
            let (p, q) = (self.at[i - a].1, self.at[i + 1 - a].1);
            let v = q - p;
            let l = v.norm();
            let (area, long) = segment(0.5 * c.bend * l);
            let r = 0.5
                * (cross(cells.cuts[i].at, p) + cross(p, q) + cross(q, cells.cuts[i + 1].at))
                + area * l * l
                - cells.area(i, i + 1);
            let up = 0.125 * c.bend * l;
            let m = of(Point::new(
                0.5 * (p.x + q.x) + v.y * up,
                0.5 * (p.y + q.y) - v.x * up,
            ));
            let after = of(q);
            // What lies to the left of the outline is inside: moved that way it holds less.
            let s = -long * l / 6.0;
            let row = [0, 1, 2].map(|k| s * (before[k] + 4.0 * m[k] + after[k]));
            let own = cells.doubt2[i + 1] - cells.doubt2[i];
            if let Some(calm) = cells.calm(i) {
                // Each of its passages may be off by itself, as it might if it were not merged.
                let less = own / (own + (bulge * l).powi(2) * calm.even);
                let far = -1.0 / calm.long;
                let d = [self.at[i - a].0, self.at[i + 1 - a].0, far * r, 0.0];
                let by = [
                    across(&before, i),
                    across(&after, i + 1),
                    row.map(|v| far * v),
                ];
                let (pays, slope) = calm.pays(&d);
                *cost += less * pays;
                for x in 0..3 {
                    for (p, u) in by.iter().enumerate() {
                        g[x] += less * u[x] * slope[p];
                        for y in 0..3 {
                            let to: f64 = (0..3).map(|q| calm.curve[p][q] * by[q][y]).sum();
                            n[x][y] += less * u[x] * to;
                        }
                    }
                }
            } else {
                take(
                    &mut n,
                    &mut g,
                    cost,
                    row,
                    r,
                    1.0 / (own + (bulge * l).powi(2)),
                );
            }
            before = after;
        }
        // It is expected to pass its first and last cut about where the outline does, and to turn
        // about as much.
        let soft = 1.0 / (ANY_PLACE * ANY_PLACE);
        for (place, p) in [from, to] {
            take(&mut n, &mut g, cost, of(p), place, soft);
        }
        take(
            &mut n,
            &mut g,
            cost,
            [0.0, 0.0, 2.0 * long],
            total - (cells.turned[b] - cells.turned[a]),
            1.0 / (ANY_TURN * ANY_TURN),
        );
        Some(Look {
            cost: sum,
            n,
            g,
            ends: [from, to],
            turn: total,
        })
    }

    fn describe(
        &self,
        cells: &Cells,
        circle: &Circle,
        look: &Look,
        inv: &[[f64; 3]; 3],
        step: &[f64; 3],
        misfit: f64,
    ) -> Option<Fit> {
        // Places and directions at the two ends, and how they answer to the three numbers.
        let mut rows = [[0.0, 0.0, 2.0]; 6];
        let mut turn = look.turn;
        let mut ends = [End {
            place: 0.0,
            angle: 0.0,
            bend: self.circle.bend,
        }; 2];
        for (k, cut) in [self.a, self.b].into_iter().enumerate() {
            let (place, p) = look.ends[k];
            let n = circle.left_at(p);
            let t = Vec2 { x: n.y, y: -n.x };
            let d = p - circle.mid;
            let slant = n.dot(cells.cuts[cut].across()).max(0.3);
            rows[3 * k] = [1.0, d.dot(circle.along), d.dot(d)].map(|v| v / slant);
            rows[3 * k + 1] = [0.0, t.dot(circle.along), 2.0 * d.dot(t)];
            let by = |r: &[f64; 3]| -(0..3).map(|i| r[i] * step[i]).sum::<f64>();
            ends[k].place = place + by(&rows[3 * k]);
            let more = by(&rows[3 * k + 1]);
            ends[k].angle = t.y.det_atan2(t.x) + more;
            turn += if k == 0 { -more } else { more };
        }
        let mut cov = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                cov[i][j] = (0..3)
                    .map(|p| {
                        (0..3)
                            .map(|q| rows[i][p] * inv[p][q] * rows[j][q])
                            .sum::<f64>()
                    })
                    .sum();
            }
        }
        let on = |cut: usize, place: f64| {
            let (at, u) = (cells.cuts[cut].at, cells.cuts[cut].across());
            Point::new(at.x + u.x * place, at.y + u.y * place)
        };
        let (p, q) = (on(self.a, ends[0].place), on(self.b, ends[1].place));
        Some(Fit {
            misfit,
            from: ends[0],
            to: ends[1],
            cov,
            turn,
            shape: round(p, q, 0.5 * turn),
        })
    }
}

/// Take in one more equation: how it answers to the three numbers, how far off it is, its weight.
#[inline]
fn take(n: &mut [[f64; 3]; 3], g: &mut [f64; 3], cost: &mut f64, row: [f64; 3], r: f64, w: f64) {
    for i in 0..3 {
        g[i] += w * row[i] * r;
        for j in 0..3 {
            n[i][j] += w * row[i] * row[j];
        }
    }
    *cost += 0.5 * w * r * r;
}

/// The cubic nearest to the arc from `p` to `q` that turns by twice `half`. It is 3/10,000 of the
/// radius off for a quarter of a circle.
pub fn round(p: Point, q: Point, half: f64) -> [Point; 4] {
    let c = q - p;
    let (sin, cos) = half.det_sin_cos();
    let k = 2.0 / (3.0 * (1.0 + cos));
    let (x, y) = (k * cos, k * sin);
    [
        p,
        Point::new(p.x + x * c.x + y * c.y, p.y + x * c.y - y * c.x),
        Point::new(q.x - x * c.x + y * c.y, q.y - x * c.y - y * c.x),
        q,
    ]
}

/// The inverse of a symmetric matrix that has one.
pub(crate) fn inverse(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    // Scaled first: the three numbers have different units.
    let s = [0, 1, 2].map(|i| 1.0 / m[i][i].max(1e-300).sqrt());
    let a = |i: usize, j: usize| m[i][j] * s[i] * s[j];
    let minor = |i: usize, j: usize| {
        let (p, q) = ((i + 1) % 3, (i + 2) % 3);
        let (r, t) = ((j + 1) % 3, (j + 2) % 3);
        a(p, r) * a(q, t) - a(p, t) * a(q, r)
    };
    let det: f64 = (0..3).map(|j| a(0, j) * minor(0, j)).sum();
    if det < 1e-14 {
        return None;
    }
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = minor(i, j) / det * s[i] * s[j];
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A round outline, measured in the pixels it crosses.
    fn ring(r: f64, doubt: f64) -> Cells {
        let n = 40_000;
        let points: Vec<Point> = (0..n)
            .map(|i| {
                let (s, c) = (std::f64::consts::TAU * i as f64 / n as f64).det_sin_cos();
                Point::new(20.3 + r * c, 19.8 + r * s)
            })
            .collect();
        Cells::new(&points, &vec![doubt; n], &[], true)
    }

    /// Over any stretch of a circle the best arc is that circle.
    #[test]
    fn a_circle_comes_back() {
        for r in [1.5, 4.0, 15.0] {
            let cells = ring(r, 0.003);
            for a in 0..cells.n {
                let mut run = ArcRun::new(&cells, a);
                for b in a + 1.. {
                    let Some(f) = run.fit(&cells) else { break };
                    assert!(f.misfit < 0.02, "radius {r}, {a}..{b}: {}", f.misfit);
                    if b > a + 4 {
                        assert!(
                            (f.to.bend * r - 1.0).abs() < 0.03,
                            "radius {r}, {a}..{b}: {}",
                            1.0 / f.to.bend
                        );
                        assert!(f.to.place.abs() < 0.003 && f.from.place.abs() < 0.003);
                    }
                    run.grow();
                }
            }
        }
    }

    /// The area under an arc, and how it answers to a move of the circle.
    #[test]
    fn the_equations_are_the_derivatives() {
        // Doubts so large that how round it has to be does not matter.
        let cells = ring(4.0, 0.1);
        let mut run = ArcRun::along(&cells, 3, 11);
        run.circle = run.circle.moved([0.05, 0.01, 0.002]);
        let was = run.look(&cells).expect("near");
        let at = run.circle;
        for k in 0..3 {
            let by = |s: f64| {
                let mut d = [0.0; 3];
                d[k] = s;
                let mut r = run.clone();
                r.circle = at.moved(d);
                r.look(&cells).expect("near").cost
            };
            let slope = (by(1e-6) - by(-1e-6)) / 2e-6;
            assert!(
                (slope - was.g[k]).abs() < 0.01 * was.g[k].abs().max(1.0),
                "{k}: {slope} {}",
                was.g[k]
            );
        }
    }

    #[test]
    fn the_area_of_a_segment_is_exact() {
        for z in [0.01, 0.1, 0.1999, 0.2001, 0.7, -0.5] {
            let half = f64::atan2(z, (1.0f64 - z * z).sqrt());
            let area = (half - half.sin() * half.cos()) / (4.0 * z * z);
            let (a, l) = segment(z);
            assert!(
                (a - area).abs() < 1e-7 && (l - half / z).abs() < 1e-7,
                "{z}: {a} {area}"
            );
        }
    }

    #[test]
    fn a_round_cubic_is_round() {
        let (p, q) = (Point::new(3.0, 1.0), Point::new(7.0, 4.0));
        for half in [0.2, -0.7, 0.78] {
            let c = Circle::between(p, q, 2.0 * half);
            let shape = round(p, q, half);
            let poly = crate::curve::Poly::cubic(&shape);
            for i in 0..=20 {
                let d = poly.at(f64::from(i) / 20.0) - c.mid;
                let off = 0.5 * c.bend * d.dot(d) - d.dot(left(c.along));
                assert!(off.abs() < 2e-3, "{half} {i}: {off}");
            }
        }
    }
}
