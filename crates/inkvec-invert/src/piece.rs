//! The best single line, and the best single cubic, over a run of cells, with both ends free.
//!
//! A piece is held to the areas of the cells it runs over and to nothing else: not to the places
//! where the measured polygon happens to cross a border, and not to its neighbours. That is what
//! makes a longer run cost at least what its parts cost, which the search relies on
//! (`formal/InkvecTheory`, `Invert/Search.lean`). What the neighbours need to know is where the
//! piece starts and ends, in which direction, and how sure that is: [`Fit`].

use crate::cells::{cross, Calm, Cells, Cut, Straight};
use crate::curve::{up_to, Poly};
use crate::linear::{backward, cholesky, dot, forward, gauss, solve, Six};
use crate::meet::turn;
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};

/// What a piece does at one of its ends.
#[derive(Clone, Copy, Debug)]
pub struct End {
    /// Where it crosses the border of the cut, counted along the border from the cut, px.
    pub place: f64,
    /// The direction it travels in there, radians.
    pub angle: f64,
    /// How sharply it bends there, 1/px, to the left if positive.
    pub bend: f64,
}

/// A piece fitted over a run of cells.
#[derive(Clone, Copy, Debug)]
pub struct Fit {
    /// What it pays for the areas it gets wrong, in nats.
    pub misfit: f64,
    /// Its start.
    pub from: End,
    /// Its end.
    pub to: End,
    /// How the place, the direction and the bend at its start, and then those at its end, vary
    /// together.
    pub cov: [[f64; 6]; 6],
    /// How much it turns from the one to the other, radians.
    pub turn: f64,
    /// Its control points; a line has its handles at the thirds.
    pub shape: [Point; 4],
}

/// The doubt of a direction nothing has been measured of, radians.
const ANY_ANGLE: f64 = 1.5;

/// The doubt of where the outline crosses a border when no cell says, px.
pub(crate) const ANY_PLACE: f64 = 0.15;

/// How far from the measured crossing of a border a piece may cross it, px.
pub(crate) const ASTRAY: f64 = 0.75;

/// How far a handle strays from the length a round arc would give it, as a share of it, where the
/// cells do not say.
const HANDLE: f64 = 0.3;

/// The best line over the cells from a start, one more at a time: exactly the best over all the
/// pixels there are, however many have been merged into one cell ([`Straight`]).
#[derive(Clone, Debug)]
pub struct LineRun {
    a: usize,
    b: usize,
    of: Straight,
}

impl LineRun {
    /// A run of no cells, at cut `a`.
    pub fn new(a: usize) -> Self {
        Self {
            a,
            b: a,
            of: Straight::default(),
        }
    }

    /// Take in one more cell. False if no line runs through it.
    pub fn grow(&mut self, cells: &Cells) -> bool {
        if cells.sharp[self.b] {
            return false;
        }
        let by = cells.cuts[self.b].at - cells.cuts[self.a].at;
        self.of.add(&cells.straight[self.b], by);
        self.b += 1;
        true
    }

    /// The best line over the cells taken in.
    pub fn fit(&self, cells: &Cells) -> Fit {
        // It is expected to pass its first and last cut about where the outline does.
        let mut s = self.of;
        let end = Straight {
            w: 1.0 / (ANY_PLACE * ANY_PLACE),
            ..Straight::default()
        };
        s.add(&end, Vec2 { x: 0.0, y: 0.0 });
        s.add(&end, cells.cuts[self.b].at - cells.cuts[self.a].at);
        let s = &s;
        let (cx, cy) = (s.x / s.w, s.y / s.w);
        let xx = s.xx - cx * s.x;
        let xy = s.xy - cx * s.y;
        let yy = s.yy - cy * s.y;
        let half = 0.5 * (xx - yy);
        let root = half.det_hypot(xy);
        let (most, least) = (0.5 * (xx + yy) + root, (0.5 * (xx + yy) - root).max(0.0));
        // The direction along which the points spread.
        let (ca, cb) = (cells.cuts[self.a], cells.cuts[self.b]);
        let chord = cb.at - ca.at;
        let mut d = if half > 0.0 {
            Vec2 {
                x: half + root,
                y: xy,
            }
        } else {
            Vec2 {
                x: xy,
                y: root - half,
            }
        };
        if d.norm() < 1e-12 {
            d = chord;
        }
        let l = d.norm().max(1e-12);
        let sign = if d.dot(chord) < 0.0 {
            -1.0 / l
        } else {
            1.0 / l
        };
        d = Vec2 {
            x: d.x * sign,
            y: d.y * sign,
        };
        let mid = Point::new(ca.at.x + cx, ca.at.y + cy);
        let angle = d.y.det_atan2(d.x);
        // Where it crosses the borders of its two ends, and how that answers to a shift across
        // the line and to a turn about its middle.
        let meet = |c: &Cut| {
            let u = c.across();
            let den = d.x * u.y - d.y * u.x;
            let den = if den.abs() < 0.2 {
                0.2 * den.signum()
            } else {
                den
            };
            let r = c.at - mid;
            let place = -(d.x * r.y - d.y * r.x) / den;
            let at = Point::new(c.at.x + place * u.x, c.at.y + place * u.y);
            let far = (at - mid).dot(d);
            (place, at, 1.0 / den, far / den)
        };
        let (p0, at0, s0, t0) = meet(&ca);
        let (p1, at1, s1, t1) = meet(&cb);
        let shift = 1.0 / s.w;
        let turn = 1.0 / most.max(1e-9);
        // Rows of place, direction and bend at either end against (shift, turn).
        let rows = [
            [s0, t0],
            [0.0, 1.0],
            [0.0; 2],
            [s1, t1],
            [0.0, 1.0],
            [0.0; 2],
        ];
        let mut cov = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                cov[i][j] = rows[i][0] * rows[j][0] * shift + rows[i][1] * rows[j][1] * turn;
            }
        }
        let third = |u: f64| Point::new(at0.x + (at1.x - at0.x) * u, at0.y + (at1.y - at0.y) * u);
        let end = |place| End {
            place,
            angle,
            bend: 0.0,
        };
        Fit {
            misfit: 0.5 * least,
            from: end(p0),
            to: end(p1),
            cov,
            turn: 0.0,
            shape: [at0, third(1.0 / 3.0), third(2.0 / 3.0), at1],
        }
    }
}

/// The best cubic over the cells from a start, one more at a time: each is found from the last by
/// running it on to the next cut and correcting it.
#[derive(Clone, Debug)]
pub struct CubicRun {
    a: usize,
    b: usize,
    p: [Point; 4],
    t: Vec<f64>,
    /// How long the outline is from its first cut to its last, by the cuts, px.
    long: f64,
    /// The first and the last cut: the direction of its border and its place.
    ends: (Vec2, Vec2),
    at: (Point, Point),
    /// The factor of the normal equations of the last fit.
    l: [Six; 6],
    /// What the cells say about where it is now, and how far its control points have moved since
    /// that was last added up over all of them, px.
    known: Option<(Sums, f64)>,
}

/// How far a control point may move at one step for the linear reckoning to be taken at its word,
/// px.
const TRUST: f64 = 0.03;

/// How much a step may still gain for it to be the last, nats: next to a price that is nothing.
const SETTLED: f64 = 0.3;

/// How far its control points may move, by small steps, before the cells are gone through again,
/// px.
const DRIFT: f64 = 0.06;

impl CubicRun {
    /// A run of one cell, from cut `a`.
    pub fn new(cells: &Cells, a: usize) -> Self {
        let (p, q) = (cells.cuts[a].at, cells.cuts[a + 1].at);
        let third = |u: f64| Point::new(p.x + (q.x - p.x) * u, p.y + (q.y - p.y) * u);
        Self {
            a,
            b: a + 1,
            p: [p, third(1.0 / 3.0), third(2.0 / 3.0), q],
            t: vec![0.0, 1.0],
            long: p.dist(q).max(1e-9),
            ends: (cells.cuts[a].across(), cells.cuts[a + 1].across()),
            at: (p, q),
            l: [[0.0; 6]; 6],
            known: None,
        }
    }

    /// A run over all the cells from cut `a` to cut `b`, from a cubic known to lie near them.
    pub fn along(cells: &Cells, a: usize, b: usize, shape: &[Point; 4]) -> Self {
        // It passes each cut about as far along as the outline does.
        let poly = Poly::cubic(shape);
        let steps = 2 * (b - a) + 6;
        let at = |s: usize| poly.at(s as f64 / steps as f64);
        let mut to = Vec::with_capacity(b - a + 1);
        to.push(0.0);
        for i in a..b {
            to.push(to[i - a] + cells.cuts[i].at.dist(cells.cuts[i + 1].at));
        }
        let long: f64 = (0..steps).map(|s| at(s).dist(at(s + 1))).sum();
        let share = long / to[b - a].max(1e-9);
        let (mut s, mut before, mut step) = (0, 0.0, at(0).dist(at(1)));
        let mut t: Vec<f64> = to
            .iter()
            .map(|&l| {
                let l = l * share;
                while s + 1 < steps && before + step < l {
                    before += step;
                    s += 1;
                    step = at(s).dist(at(s + 1));
                }
                (s as f64 + ((l - before) / step.max(1e-9)).clamp(0.0, 1.0)) / steps as f64
            })
            .collect();
        t[0] = 0.0;
        t[b - a] = 1.0;
        Self {
            a,
            b,
            p: *shape,
            t,
            long: to[b - a].max(1e-9),
            ends: (cells.cuts[a].across(), cells.cuts[b].across()),
            at: (cells.cuts[a].at, cells.cuts[b].at),
            l: [[0.0; 6]; 6],
            known: None,
        }
    }

    /// Where it passes a cut of its run.
    pub fn passes(&self, cut: usize) -> f64 {
        self.t[cut - self.a]
    }

    /// Its control points.
    pub fn shape(&self) -> [Point; 4] {
        self.p
    }

    /// Move its ends to these places and directions, where one is given; the rest follows as the
    /// cells it was fitted to would have it.
    pub fn hold(&mut self, cells: &Cells, want: [Option<[f64; 2]>; 2]) {
        let kept = self.p;
        self.pull(cells, want);
        // Far from where it was the reckoning no longer holds.
        let size = kept[0].dist(kept[3]);
        if (0..4).any(|i| self.p[i].dist(kept[i]) > 0.3 * size) {
            self.p = kept;
        }
    }

    fn pull(&mut self, cells: &Cells, want: [Option<[f64; 2]>; 2]) {
        for _ in 0..3 {
            let (from, to, rows) = self.state();
            let mut have: Vec<(Six, f64)> = Vec::with_capacity(4);
            for (w, e, r) in [(want[0], from, 0), (want[1], to, 3)] {
                if let Some(w) = w {
                    have.push((rows[r], w[0] - e.place));
                    have.push((rows[r + 1], turn(e.angle, w[1])));
                }
            }
            if have.is_empty() {
                return;
            }
            // The cheapest step that does it: along the covariance of what is asked for.
            let half: Vec<Six> = have.iter().map(|h| forward(&self.l, &h.0)).collect();
            let m = half.len();
            let mut s = [[0.0; 5]; 4];
            for i in 0..m {
                for j in 0..m {
                    s[i][j] = dot(&half[i], &half[j]);
                }
                s[i][i] += 1e-12;
                s[i][m] = have[i].1;
            }
            let Some(push) = gauss(&mut s, m) else { return };
            let mut sum = [0.0; 6];
            for (h, p) in half.iter().zip(push) {
                for (o, x) in sum.iter_mut().zip(h) {
                    *o += p * x;
                }
            }
            let step = backward(&self.l, &sum).map(|x| -x);
            self.move_by(cells, &step, 1.0);
        }
    }

    /// Run on over one more cell.
    pub fn grow(&mut self, cells: &Cells) {
        let cut = &cells.cuts[self.b + 1];
        // How far the next cut is, against how far it has come.
        let more = cells.cuts[self.b].at.dist(cut.at);
        let ahead = more / self.long;
        let poly = Poly::cubic(&self.p);
        self.b += 1;
        self.long += more;
        self.ends.1 = cut.across();
        self.at.1 = cut.at;
        let t = poly.meet(cut, 1.0 + ahead).filter(|&t| {
            t > 1.0 + 1e-6
                && t < 1.0 + 3.0 * ahead
                && poly.at(t).dist(cut.at) < (0.3 * more).max(1.5)
        });
        self.t.push(1.0);
        let known = self.known.take();
        let Some(t) = t else {
            self.through(cells);
            return;
        };
        let mix = |a: Point, b: Point| Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
        let [p0, p1, p2, _] = self.p;
        let (q0, q1) = (mix(p0, p1), mix(p1, p2));
        self.p = [p0, q0, mix(q0, q1), poly.at(t)];
        let last = self.t.len() - 1;
        for s in &mut self.t[..last] {
            *s /= t;
        }
        self.known = known.map(|(sums, moved)| (self.carried(cells, &sums, 1.0 / t), moved));
    }

    /// What the cells said about the cubic before it was run on over the last one, said about the
    /// one it is now, which passes the cut before the last at `t`; and what the last cell says.
    ///
    /// The two are one curve, so their six numbers answer to each other exactly and nothing has to
    /// be added up again. That makes the work for a cell the same however long the piece is.
    fn carried(&self, cells: &Cells, sums: &Sums, t: f64) -> Sums {
        let cut = &cells.cuts[self.b - 1];
        let poly = Poly::cubic(&self.p);
        let (across, goes, x) = (cut.across(), poly.velocity(t), 1.0 - t);
        let [h0, h1] = [self.p[1] - self.p[0], self.p[2] - self.p[1]];
        // Its second handle's end moves on like this with `t`.
        let slide = Vec2 {
            x: 2.0 * (x * h0.x + t * h1.x),
            y: 2.0 * (x * h0.y + t * h1.y),
        };
        let past = goes.dot(cut.along);
        let past = if past.abs() < 1e-9 { 1e-9 } else { past };
        let none = Vec2 { x: 0.0, y: 0.0 };
        let mix = |of: [f64; 4], d: &[Vec2; 4], by: Vec2, on: f64| Vec2 {
            x: (0..4).map(|i| of[i] * d[i].x).sum::<f64>() + by.x * on,
            y: (0..4).map(|i| of[i] * d[i].y).sum::<f64>() + by.y * on,
        };
        // How the old six numbers answer to each of the new.
        let old: [Six; 6] = std::array::from_fn(|k| {
            let mut d = [none; 4];
            match k {
                0 => d[0] = self.ends.0,
                1 => d[1].x = 1.0,
                2 => d[1].y = 1.0,
                3 => d[2].x = 1.0,
                4 => d[2].y = 1.0,
                _ => d[3] = self.ends.1,
            }
            let end = [x * x * x, 3.0 * x * x * t, 3.0 * x * t * t, t * t * t];
            // The old end stays on its cut.
            let on = -mix(end, &d, none, 0.0).dot(cut.along) / past;
            let h = mix([x, t, 0.0, 0.0], &d, h0, on);
            let g = mix([x * x, 2.0 * x * t, t * t, 0.0], &d, slide, on);
            let e = mix(end, &d, goes, on);
            [d[0].dot(self.ends.0), h.x, h.y, g.x, g.y, e.dot(across)]
        });
        let mut out = sums.seen(&old);
        let w = poly.swept();
        let from = up_to(&poly, &w, cut, t) - cells.swept[self.b - 1];
        let to = up_to(&poly, &w, &cells.cuts[self.b], 1.0) - cells.swept[self.b];
        let (before, after) = (self.answers(&poly, t), self.answers(&poly, 1.0));
        let row: Six = std::array::from_fn(|k| after[k] - before[k]);
        if let Some(calm) = cells.calm(self.b - 1) {
            let (p, q) = (
                self.passing(cut, &poly, t),
                self.passing(&cells.cuts[self.b], &poly, 1.0),
            );
            out.merged(calm, &p, &q, to - from, &row);
        } else {
            let weight = 1.0 / (cells.doubt2[self.b] - cells.doubt2[self.b - 1]);
            out.add(&row, to - from, weight);
        }
        out
    }

    /// The best cubic from what is known of the cells, if it is near enough to where they were
    /// last gone through.
    fn at_once(&mut self, cells: &Cells) -> Option<Fit> {
        let (known, moved) = self.known.as_ref()?;
        let mut all = known.clone();
        self.expected(cells, &mut all);
        let l = cholesky(&all.n)?;
        let step = solve(&l, &all.g);
        let far = self.aside(&step);
        if far >= TRUST || moved + far >= DRIFT {
            return None;
        }
        let left = (all.cost - 0.5 * dot(&step, &all.g)).max(0.0);
        self.l = l;
        self.shift(cells, &step, 1.0);
        Some(self.describe(&l, left))
    }

    /// How far a step takes it to its side, px. Its handles are free to slide along it by far more
    /// and it is the same curve, but for the square of how far they do.
    fn aside(&self, step: &Six) -> f64 {
        let (p, (u, v)) = (&self.p, self.ends);
        let way = |a: Point, b: Point| {
            let d = b - a;
            let l = d.norm().max(1e-9);
            Vec2 {
                x: d.x / l,
                y: d.y / l,
            }
        };
        let end = |across: Vec2, by: f64, along: Vec2| (across.cross(along) * by).abs();
        let mid = |x: f64, y: f64| Vec2 { x, y };
        let poly = Poly::cubic(p);
        let inner = [0.25, 0.5, 0.75].map(|t: f64| {
            let x = 1.0 - t;
            let w = [x * x * x, 3.0 * x * x * t, 3.0 * x * t * t, t * t * t];
            let d = mid(
                w[0] * u.x * step[0] + w[1] * step[1] + w[2] * step[3] + w[3] * v.x * step[5],
                w[0] * u.y * step[0] + w[1] * step[2] + w[2] * step[4] + w[3] * v.y * step[5],
            );
            let g = poly.velocity(t);
            (d.cross(g) / g.norm().max(1e-9)).abs()
        });
        let slide = step.iter().fold(0.0f64, |m, s| m.max(s.abs()));
        inner
            .into_iter()
            .chain([
                end(u, step[0], way(p[0], p[1])),
                end(v, step[5], way(p[2], p[3])),
            ])
            .fold(0.0, f64::max)
            + slide * slide / p[0].dist(p[3]).max(1.0)
    }

    /// Move it by less than changes what the cells say in more than the first order.
    fn shift(&mut self, cells: &Cells, step: &Six, scale: f64) {
        let far = scale * self.aside(step);
        self.known = self.known.take().map(|(mut sums, moved)| {
            sums.shift(&step.map(|s| -s * scale));
            (sums, moved + far)
        });
        self.move_by(cells, step, scale);
    }

    /// Start afresh from the cuts themselves: the cubic that passes them best, each as far along
    /// as it is on the outline, leaving and arriving about as the outline does.
    fn through(&mut self, cells: &Cells) {
        let cuts = &cells.cuts[self.a..=self.b];
        let (first, last) = (cuts[0], cuts[cuts.len() - 1]);
        let mut done = 0.0;
        for (k, t) in self.t.iter_mut().enumerate() {
            if k > 0 {
                done += cuts[k - 1].at.dist(cuts[k].at);
            }
            *t = done / self.long;
        }
        let third = self.long / 3.0;
        let guess = [
            Point::new(
                first.at.x + first.along.x * third,
                first.at.y + first.along.y * third,
            ),
            Point::new(
                last.at.x - last.along.x * third,
                last.at.y - last.along.y * third,
            ),
        ];
        // Two handles, the same equations for both coordinates.
        const PULL: f64 = 0.02;
        let (mut aa, mut ab, mut bb) = (PULL, 0.0, PULL);
        let mut r = guess.map(|g| Vec2 {
            x: PULL * g.x,
            y: PULL * g.y,
        });
        for (c, &t) in cuts.iter().zip(&self.t) {
            let u = 1.0 - t;
            let w = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
            aa += w[1] * w[1];
            ab += w[1] * w[2];
            bb += w[2] * w[2];
            let q = Vec2 {
                x: c.at.x - w[0] * first.at.x - w[3] * last.at.x,
                y: c.at.y - w[0] * first.at.y - w[3] * last.at.y,
            };
            for (r, w) in r.iter_mut().zip([w[1], w[2]]) {
                r.x += w * q.x;
                r.y += w * q.y;
            }
        }
        let det = aa * bb - ab * ab;
        let by = |p: Vec2, q: Vec2, a: f64, b: f64| {
            Point::new((b * p.x - a * q.x) / det, (b * p.y - a * q.y) / det)
        };
        self.p = [
            first.at,
            by(r[0], r[1], ab, bb),
            by(r[1], r[0], ab, aa),
            last.at,
        ];
    }

    /// The best cubic over the cells taken in, or `None` when there is none that stays near them.
    /// One that would cost more than `enough` need not be exact.
    pub fn fit(&mut self, cells: &Cells, enough: f64) -> Option<Fit> {
        if let Some(f) = self.at_once(cells) {
            return Some(f);
        }
        if let Some(f) = self.improve(cells, enough) {
            return Some(f);
        }
        self.through(cells);
        self.improve(cells, enough)
    }

    fn improve(&mut self, cells: &Cells, enough: f64) -> Option<Fit> {
        let mut last = f64::INFINITY;
        for round in 0..8 {
            self.known = None;
            let cells_say = self.look(cells)?;
            let mut all = cells_say.clone();
            self.expected(cells, &mut all);
            let Sums { cost, n, g } = all;
            let l = cholesky(&n)?;
            let step = solve(&l, &g);
            let gain = 0.5 * dot(&step, &g);
            let far = step.iter().fold(0.0f64, |m, s| m.max(s.abs()));
            let aside = self.aside(&step);
            let done = aside < TRUST || gain < SETTLED || round == 7;
            self.l = l;
            if done && cost <= last + 1.0 {
                let left = (cost - gain).max(0.0);
                let kept = self.p;
                if aside >= TRUST {
                    self.move_by(cells, &step, 1.0);
                    let out = self.describe(&l, left);
                    self.p = kept;
                    return Some(out);
                }
                self.known = Some((cells_say, 0.0));
                self.shift(cells, &step, 1.0);
                return Some(self.describe(&l, left));
            }
            if cost - gain > 4.0 * enough && far < 10.0 * TRUST {
                return Some(self.describe(&l, cost - gain));
            }
            last = cost;
            // No point may jump further than a third of the piece.
            let size = self.p[0].dist(self.p[3]).max(1.0);
            let scale = (size / 3.0 / far.max(1e-12)).min(1.0);
            self.move_by(cells, &step, scale);
        }
        None
    }

    fn move_by(&mut self, cells: &Cells, step: &Six, scale: f64) {
        let (u, v) = (cells.cuts[self.a].across(), cells.cuts[self.b].across());
        let s = step.map(|s| -s * scale);
        self.p[0] = Point::new(self.p[0].x + u.x * s[0], self.p[0].y + u.y * s[0]);
        self.p[1] = Point::new(self.p[1].x + s[1], self.p[1].y + s[2]);
        self.p[2] = Point::new(self.p[2].x + s[3], self.p[2].y + s[4]);
        self.p[3] = Point::new(self.p[3].x + v.x * s[5], self.p[3].y + v.y * s[5]);
    }

    /// What the cells it is over say about where it stands, all gone through.
    fn look(&mut self, cells: &Cells) -> Option<Sums> {
        let poly = Poly::cubic(&self.p);
        let w = poly.swept();
        let mut sums = Sums::default();
        let mut before = (
            0.5 * cross(self.p[0], cells.cuts[self.a].at) - cells.swept[self.a],
            [0.0; 6],
        );
        let mut there = None;
        let count = self.b - self.a;
        for k in 1..=count {
            let i = self.a + k;
            let cut = &cells.cuts[i];
            let t = if k == count {
                1.0
            } else {
                let t = poly.meet(cut, self.t[k])?;
                let slack = 0.3 / count as f64;
                if t < self.t[k - 1] - slack || t > 1.0 + slack || poly.at(t).dist(cut.at) > ASTRAY
                {
                    return None;
                }
                self.t[k] = t;
                t
            };
            let area = up_to(&poly, &w, cut, t) - cells.swept[i];
            let j = self.answers(&poly, t);
            let r = area - before.0;
            let mut row = [0.0; 6];
            for (o, (a, b)) in row.iter_mut().zip(j.iter().zip(&before.1)) {
                *o = a - b;
            }
            if let Some(calm) = cells.calm(i - 1) {
                let from = (there.take())
                    .unwrap_or_else(|| self.passing(&cells.cuts[i - 1], &poly, self.t[k - 1]));
                let to = self.passing(cut, &poly, t);
                sums.merged(calm, &from, &to, r, &row);
                there = Some(to);
            } else {
                let weight = 1.0 / (cells.doubt2[i] - cells.doubt2[i - 1]);
                sums.add(&row, r, weight);
                there = None;
            }
            before = (area, j);
        }
        Some(sums)
    }

    /// How the area it sweeps from its start to `t` answers to its six numbers.
    fn answers(&self, poly: &Poly, t: f64) -> Six {
        let [p0, p1, p2, p3] = poly.answers(t);
        [
            p0.dot(self.ends.0),
            p1.x,
            p1.y,
            p2.x,
            p2.y,
            p3.dot(self.ends.1),
        ]
    }

    /// How it passes a cut, at `t`.
    fn passing(&self, cut: &Cut, poly: &Poly, t: f64) -> Passing {
        let (u, v) = self.ends;
        // How the six numbers move the point at `t`, or with the weights of the velocity the
        // direction there, across a direction.
        let moves = |w: [f64; 4], n: Vec2| {
            [
                w[0] * u.dot(n),
                w[1] * n.x,
                w[1] * n.y,
                w[2] * n.x,
                w[2] * n.y,
                w[3] * v.dot(n),
            ]
        };
        let d = poly.velocity(t);
        let (long, x) = (d.dot(d).max(1e-12), 1.0 - t);
        let n = Vec2 { x: -d.y, y: d.x };
        let by = cut.across().dot(n).max(0.3 * long.sqrt());
        let by_place = moves(
            [x * x * x, 3.0 * x * x * t, 3.0 * x * t * t, t * t * t],
            Vec2 {
                x: n.x / by,
                y: n.y / by,
            },
        );
        let mut by_angle = moves(
            [
                -3.0 * x * x,
                3.0 * x * (x - 2.0 * t),
                3.0 * t * (2.0 * x - t),
                3.0 * t * t,
            ],
            Vec2 {
                x: n.x / long,
                y: n.y / long,
            },
        );
        // It passes the cut at another place of its own then, where it goes another way.
        let bends = n.dot(poly.acceleration(t)) / long;
        let slide = -bends / d.dot(cut.along).max(0.3 * long.sqrt());
        let slides = moves(
            [x * x * x, 3.0 * x * x * t, 3.0 * x * t * t, t * t * t],
            Vec2 {
                x: cut.along.x * slide,
                y: cut.along.y * slide,
            },
        );
        for (a, s) in by_angle.iter_mut().zip(slides) {
            *a += s;
        }
        Passing {
            place: (poly.at(t) - cut.at).dot(cut.across()),
            angle: d.y.det_atan2(d.x),
            by_place,
            by_angle,
        }
    }

    /// What is expected of a piece where the cells do not say: to cross its first and last border
    /// where the polygon does, not to turn more than most, and to have the handles of a round arc,
    /// whose ends lie on the parabola |h| + h·c = 2/3 of the chord.
    fn expected(&self, cells: &Cells, sums: &mut Sums) {
        let (u, v) = self.ends;
        let (ca, cb) = (cells.cuts[self.a].at, cells.cuts[self.b].at);
        let soft = 1.0 / (ANY_PLACE * ANY_PLACE);
        let (r0, r5) = ((self.p[0] - ca).dot(u), (self.p[3] - cb).dot(v));
        sums.add(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], r0, soft);
        sums.add(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0], r5, soft);
        let chord = self.p[3] - self.p[0];
        let c = chord.norm().max(1e-6);
        let e = Vec2 {
            x: chord.x / c,
            y: chord.y / c,
        };
        for (h, side) in [(self.p[1] - self.p[0], 0), (self.p[3] - self.p[2], 1)] {
            let l = h.norm().max(1e-6);
            let along = Vec2 {
                x: 1.5 * (h.x / l + e.x) / (c * HANDLE),
                y: 1.5 * (h.y / l + e.y) / (c * HANDLE),
            };
            let r = (1.5 * (l + h.dot(e)) / c - 1.0) / HANDLE;
            let across = 1.0 / (l.max(0.1 * c) * ANY_ANGLE);
            let off = Vec2 {
                x: -e.y * across,
                y: e.x * across,
            };
            let q = h.x * off.x + h.y * off.y;
            for (d, r) in [(along, r), (off, q)] {
                let row = if side == 0 {
                    [-d.dot(u), d.x, d.y, 0.0, 0.0, 0.0]
                } else {
                    [0.0, 0.0, 0.0, -d.x, -d.y, d.dot(v)]
                };
                sums.add(&row, r, 1.0);
            }
        }
    }

    /// What it does at its two ends, and how the three numbers of each answer to its six.
    fn state(&self) -> (End, End, [Six; 6]) {
        let p = &self.p;
        let (h1, h2) = (p[1] - p[0], p[3] - p[2]);
        let (l1, l2) = (h1.norm().max(1e-6), h2.norm().max(1e-6));
        let (n1, n2) = (
            Vec2 {
                x: -h1.y / (l1 * l1),
                y: h1.x / (l1 * l1),
            },
            Vec2 {
                x: -h2.y / (l2 * l2),
                y: h2.x / (l2 * l2),
            },
        );
        let u = self.ends;
        let [first, last] = self.bends();
        let rows: [Six; 6] = [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-n1.dot(u.0), n1.x, n1.y, 0.0, 0.0, 0.0],
            first,
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, -n2.x, -n2.y, n2.dot(u.1)],
            last,
        ];
        let bend = |h: Vec2, l: f64, k: Vec2| (h.x * k.y - h.y * k.x) * 2.0 / (3.0 * l * l * l);
        (
            End {
                place: (p[0] - self.at.0).dot(u.0),
                angle: h1.y.det_atan2(h1.x),
                bend: bend(h1, l1, p[2] - p[1]),
            },
            End {
                place: (p[3] - self.at.1).dot(u.1),
                angle: h2.y.det_atan2(h2.x),
                bend: bend(h2, l2, p[1] - p[2]),
            },
            rows,
        )
    }

    /// How the bend at the start and at the end answers to the six numbers.
    fn bends(&self) -> [Six; 2] {
        let p = &self.p;
        // 2/3 of h × k over |h|³, `h` being the handle and `k` the way from it to the other.
        let row = |h: Vec2, k: Vec2| {
            let l2 = h.dot(h).max(1e-12);
            let f = 2.0 / (3.0 * l2 * l2.sqrt());
            let c = 3.0 * h.cross(k) / l2;
            let by_h = Vec2 {
                x: f * (k.y - c * h.x),
                y: f * (-k.x - c * h.y),
            };
            let by_k = Vec2 {
                x: -f * h.y,
                y: f * h.x,
            };
            (by_h, by_k)
        };
        let less = |a: Vec2, b: Vec2| Vec2 {
            x: a.x - b.x,
            y: a.y - b.y,
        };
        let (h, k) = row(p[1] - p[0], p[2] - p[1]);
        let mid = less(h, k);
        let first = [-h.dot(self.ends.0), mid.x, mid.y, k.x, k.y, 0.0];
        // Seen from the end the handle is p₃ − p₂ and the way on is p₁ − p₂.
        let (h, k) = row(p[3] - p[2], p[1] - p[2]);
        let both = Vec2 {
            x: -h.x - k.x,
            y: -h.y - k.y,
        };
        let last = [0.0, k.x, k.y, both.x, both.y, h.dot(self.ends.1)];
        [first, last]
    }

    fn describe(&self, l: &[Six; 6], misfit: f64) -> Fit {
        let (from, to, rows) = self.state();
        let half = rows.map(|r| forward(l, &r));
        let mut cov = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..=i {
                cov[i][j] = dot(&half[i], &half[j]);
                cov[j][i] = cov[i][j];
            }
        }
        Fit {
            misfit,
            from,
            to,
            cov,
            turn: turns(&self.p),
            shape: self.p,
        }
    }
}

/// How much a cubic turns from its start to its end, radians, seen from its chord: right for
/// anything up to a whole circle.
pub(crate) fn turns(p: &[Point; 4]) -> f64 {
    let c = p[3] - p[0];
    let by = |u: Vec2, v: Vec2| u.cross(v).det_atan2(u.dot(v));
    by(p[1] - p[0], c) + by(c, p[3] - p[2])
}

/// How a cubic passes a cut: how far along its border, px, in which direction, radians, and how
/// the two answer to the cubic's six numbers.
struct Passing {
    place: f64,
    angle: f64,
    by_place: Six,
    by_angle: Six,
}

/// What a cubic pays, and its normal equations, as they add up. Of the equations, which are
/// symmetric, only the lower half is kept.
#[derive(Clone, Debug, Default)]
struct Sums {
    cost: f64,
    n: [Six; 6],
    g: Six,
}

impl Sums {
    /// Once the six numbers have moved by `d`.
    fn shift(&mut self, d: &Six) {
        let by = self.times(d);
        self.cost += dot(&self.g, d) + 0.5 * dot(&by, d);
        for (g, b) in self.g.iter_mut().zip(by) {
            *g += b;
        }
    }

    /// The equations times six numbers.
    fn times(&self, d: &Six) -> Six {
        std::array::from_fn(|i| {
            (0..6)
                .map(|j| self.n[i.max(j)][i.min(j)] * d[j])
                .sum::<f64>()
        })
    }

    /// The same, said of six other numbers: `old[k]` is how these answer to the `k`-th of them.
    fn seen(&self, old: &[Six; 6]) -> Self {
        let by = old.map(|o| self.times(&o));
        let mut n = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..=i {
                n[i][j] = dot(&old[i], &by[j]);
            }
        }
        Self {
            cost: self.cost,
            n,
            g: old.map(|o| dot(&o, &self.g)),
        }
    }

    /// One number that is off by `r`, and answers to the six like this.
    fn add(&mut self, row: &Six, r: f64, weight: f64) {
        self.cost += 0.5 * weight * r * r;
        for (i, x) in row.iter().enumerate() {
            let wi = weight * x;
            self.g[i] += wi * r;
            for (o, y) in self.n[i].iter_mut().zip(&row[..=i]) {
                *o += wi * y;
            }
        }
    }

    /// A merged cell between two cuts, whose area is off by `r` and answers like `row`.
    fn merged(&mut self, calm: &Calm, from: &Passing, to: &Passing, r: f64, row: &Six) {
        // Off at either end, on average, and by how much more it bends on one side.
        let (far, half) = (-1.0 / calm.long, 0.5 * calm.long);
        let more = half * (turn(calm.along[0], from.angle) + turn(calm.along[1], to.angle));
        let d = [from.place, to.place, far * r, more - to.place + from.place];
        let mut by = [from.by_place, to.by_place, *row, *row];
        by[2].iter_mut().for_each(|b| *b *= far);
        for (x, b) in by[3].iter_mut().enumerate() {
            *b = half * (from.by_angle[x] + to.by_angle[x]) - to.by_place[x] + from.by_place[x];
        }
        let (pays, slope) = calm.pays(&d);
        self.cost += pays;
        for ((row, curve), slope) in by.iter().zip(&calm.curve).zip(slope) {
            let mut to = [0.0; 6];
            for (c, by) in curve.iter().zip(&by) {
                for (o, b) in to.iter_mut().zip(by) {
                    *o += c * b;
                }
            }
            for (x, b) in row.iter().enumerate() {
                self.g[x] += b * slope;
                for (o, t) in self.n[x].iter_mut().zip(&to[..=x]) {
                    *o += b * t;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cells of a curve, as a picture with no error would measure them.
    fn measured(p: &[Point; 4], doubt: f64) -> Cells {
        let poly = Poly::cubic(p);
        let n = 20_000;
        let points: Vec<Point> = (0..=n).map(|i| poly.at(i as f64 / n as f64)).collect();
        Cells::new(&points, &vec![doubt; points.len()], &[], false)
    }

    /// Over any run of cells the areas alone give back the very curve they were measured of.
    #[test]
    fn the_areas_of_a_cubic_give_the_cubic_back() {
        let truth = [
            Point::new(2.3, 11.9),
            Point::new(2.1, 5.2),
            Point::new(7.4, 1.3),
            Point::new(14.6, 2.7),
        ];
        let cells = measured(&truth, 0.002);
        let poly = Poly::cubic(&truth);
        let mut run = CubicRun::new(&cells, 1);
        let mut fits = 0;
        while run.b + 1 < cells.last() {
            run.grow(&cells);
            let fit = run.fit(&cells, 1e3).expect("a cubic fits its own cells");
            assert!(fit.misfit < 0.5, "cells {}: {}", run.b, fit.misfit);
            if run.b - run.a >= 8 {
                fits += 1;
                let found = Poly::cubic(&fit.shape);
                for k in 0..=20 {
                    let q = found.at(k as f64 / 20.0);
                    let near = (0..=4000)
                        .map(|i| poly.at(i as f64 / 4000.0).dist(q))
                        .fold(f64::INFINITY, f64::min);
                    assert!(near < 0.01, "{near} px off at {k}/20 of cells to {}", run.b);
                }
            }
        }
        assert!(fits > 5);
    }

    /// What is carried along as a piece grows is what adding everything up again gives.
    #[test]
    fn nothing_is_lost_by_carrying_the_sums_along() {
        let truth = [
            Point::new(2.3, 41.9),
            Point::new(2.1, 15.2),
            Point::new(27.4, 1.3),
            Point::new(44.6, 2.7),
        ];
        let plain = measured(&truth, 0.02);
        for cells in [plain.clone(), plain.only(&plain.merged())] {
            let mut run = CubicRun::new(&cells, 0);
            let mut carried = 0;
            while run.b < cells.last() {
                run.fit(&cells, 1e3).expect("a cubic fits its own cells");
                run.known = run.look(&cells).map(|all| (all, 0.0));
                run.grow(&cells);
                let Some((known, _)) = run.known.clone() else {
                    continue;
                };
                let all = run.look(&cells).expect("near its cells");
                let near = |a: f64, b: f64, size: f64| (a - b).abs() < 1e-6 * size;
                assert!(near(known.cost, all.cost, 1.0 + all.cost));
                for i in 0..6 {
                    let size = |j: usize| (all.n[i][i] * all.n[j][j]).sqrt();
                    assert!((0..=i).all(|j| near(known.n[i][j], all.n[i][j], size(j))));
                    let steep = (all.n[i][i] * (1.0 + all.cost)).sqrt();
                    assert!(near(known.g[i], all.g[i], steep));
                }
                carried += 1;
            }
            assert!(2 * carried > cells.last(), "{carried} of {}", cells.last());
        }
    }

    /// The claimed doubt of an end is the doubt it has: noise on the areas moves it by as much.
    #[test]
    fn the_claimed_doubt_is_the_real_one() {
        let truth = [
            Point::new(2.3, 11.9),
            Point::new(2.1, 5.2),
            Point::new(7.4, 1.3),
            Point::new(14.6, 2.7),
        ];
        // Small beside what is expected of a piece, which would steady it too.
        let clean = measured(&truth, 0.005);
        let mut seed = 1u64;
        let mut noise = move || {
            // The sum of twelve draws, close enough to a normal one.
            let mut s = -6.0;
            for _ in 0..12 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                s += (seed >> 33) as f64 / (1u64 << 31) as f64;
            }
            s
        };
        let (a, b) = (1, clean.last() - 1);
        let mut sums = [0.0; 4];
        let mut said = [0.0; 4];
        let trials = 400;
        let mut free = CubicRun::new(&clean, a);
        while free.b < b {
            free.grow(&clean);
            free.fit(&clean, 1e3).unwrap();
        }
        let base = free.fit(&clean, 1e3).unwrap();
        free.known = None; // What follows is other cells.
        for _ in 0..trials {
            let mut cells = clean.clone();
            let mut sum = 0.0;
            for i in 1..cells.swept.len() {
                sum += (clean.doubt2[i] - clean.doubt2[i - 1]).sqrt() * noise();
                cells.swept[i] += sum;
            }
            let fit = free.clone().fit(&cells, 1e3).unwrap();
            let e = [
                fit.from.place - base.from.place,
                fit.from.angle - base.from.angle,
                fit.to.place - base.to.place,
                fit.to.angle - base.to.angle,
            ];
            for k in 0..4 {
                sums[k] += e[k] * e[k];
                let i = [0, 1, 3, 4][k];
                said[k] += fit.cov[i][i];
            }
        }
        for k in 0..4 {
            let ratio = (sums[k] / said[k]).sqrt();
            assert!((0.8..1.25).contains(&ratio), "end number {k}: {ratio}");
        }
    }

    /// A cubic whose ends are moved goes where it is told and otherwise stays with its cells.
    #[test]
    fn a_cubic_follows_its_ends() {
        let p = [
            Point::new(2.0, 3.0),
            Point::new(9.0, 13.0),
            Point::new(20.0, 14.0),
            Point::new(27.0, 5.0),
        ];
        let cells = measured(&p, 0.01);
        let (a, b) = (3, cells.last() - 4);
        let mut run = CubicRun::along(&cells, a, b, &p);
        let fit = run.fit(&cells, f64::INFINITY).expect("a cubic");
        let want = [
            Some([fit.from.place + 0.02, fit.from.angle - 0.04]),
            Some([fit.to.place - 0.01, fit.to.angle + 0.03]),
        ];
        run.hold(&cells, want);
        let (from, to, _) = run.state();
        for (e, w) in [(from, want[0]), (to, want[1])] {
            let w = w.unwrap();
            assert!((e.place - w[0]).abs() < 1e-6, "{e:?} {w:?}");
            assert!((e.angle - w[1]).abs() < 1e-4, "{e:?} {w:?}");
        }
    }

    /// A line over a run of cells is where they put it.
    #[test]
    fn the_areas_of_a_line_give_the_line_back() {
        let (a, b) = (Point::new(1.2, 3.4), Point::new(23.7, 9.1));
        let mid = Point::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
        let cells = Cells::new(&[a, mid, b], &[0.01; 3], &[], false);
        let mut run = LineRun::new(2);
        while run.b + 2 < cells.last() {
            assert!(run.grow(&cells));
            let fit = run.fit(&cells);
            assert!(fit.misfit < 1e-6);
            for p in fit.shape {
                let off = ((p - a).cross(b - a) / (b - a).norm()).abs();
                assert!(off < 1e-6, "{off}");
            }
        }
    }
}
