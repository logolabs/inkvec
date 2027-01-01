//! Shapes too small to be fitted to points.
//!
//! A window is fitted again on the boundary points measured along it, one a pixel, so nothing
//! shorter than three pixels was ever given another shape: a fingertip two pixels wide stayed
//! the flat end it was first drawn with, and a corner rounded by less than a pixel stayed sharp,
//! though the grey of the pixels there says otherwise. Two shapes are tried at such places, and
//! judged by the pixels like every other change:
//!
//! * **an end**: a short piece between two corners that turn the same way, as the tip of a
//!   finger does, becomes one round curve;
//! * **a corner**: a small curve goes in where two pieces meet.
//!
//! Each takes a little off the pieces either side, so that the area stays about what it was; the
//! solve does the rest. Of 97 icons kept apart, at 128 px, the error against the artist's files,
//! enlarged, fell by another 2 % in all.

use super::*;

/// How much is taken off either side of a corner first, px, by round. Twice each, as two corners
/// that share a side take turns.
pub(super) const SETBACK: [f64; 4] = [0.7, 0.7, 1.8, 1.8];
/// A piece no longer than this between two corners is an end, px.
const END: f64 = 6.0;
/// What a round end of width one takes off its sides for the area to stay: `π/8`.
const FULL: f64 = std::f64::consts::PI / 8.0;
/// The most of a side that is taken.
const SHARE: f64 = 0.45;
/// How far around a corner its pixels are looked at, px.
const NEAR: f64 = 1.5;

/// Where along a piece from `at` its last (or first) `by` px begin, as its parameter.
fn from_end(at: Point, s: &Segment, by: f64, last: bool) -> Option<f64> {
    const STEPS: usize = 32;
    let q = |t: f64| match *s {
        Segment::Line(e) => Some(Point::new(at.x + t * (e.x - at.x), at.y + t * (e.y - at.y))),
        Segment::Cubic(a, b, e) => Some(on(&[at, a, b, e], t)),
        Segment::Arc { .. } => None,
    };
    let t = |i: usize| {
        let u = i as f64 / STEPS as f64;
        if last {
            1.0 - u
        } else {
            u
        }
    };
    let mut was = q(t(0))?;
    let mut length = Vec::with_capacity(STEPS + 1);
    length.push(0.0);
    for i in 1..=STEPS {
        let p = q(t(i))?;
        length.push(length[i - 1] + p.dist(was));
        was = p;
    }
    let by = by.min(SHARE * length[STEPS]);
    let i = length.iter().position(|&l| l >= by)?.max(1);
    let f = (by - length[i - 1]) / (length[i] - length[i - 1]).max(1e-12);
    (by > 0.05).then(|| t(i - 1) + f * (t(i) - t(i - 1)))
}

/// A point on a cubic.
fn on(p: &[Point; 4], t: f64) -> Point {
    halves(p, t).0[3]
}

/// A cubic in two at `t`.
fn halves(p: &[Point; 4], t: f64) -> ([Point; 4], [Point; 4]) {
    let mid = |a: Point, b: Point| Point::new(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y));
    let (a, b, c) = (mid(p[0], p[1]), mid(p[1], p[2]), mid(p[2], p[3]));
    let (d, e) = (mid(a, b), mid(b, c));
    let m = mid(d, e);
    ([p[0], a, d, m], [m, e, c, p[3]])
}

/// A piece without its last `by` px, and the direction it then ends in.
fn shorter_after(at: Point, s: &Segment, by: f64) -> Option<(Segment, Point, Vec2)> {
    let t = from_end(at, s, by, true)?;
    Some(match *s {
        Segment::Line(e) => {
            let q = Point::new(at.x + t * (e.x - at.x), at.y + t * (e.y - at.y));
            (Segment::Line(q), q, e - at)
        }
        Segment::Cubic(a, b, e) => {
            let (h, _) = halves(&[at, a, b, e], t);
            (Segment::Cubic(h[1], h[2], h[3]), h[3], h[3] - h[2])
        }
        Segment::Arc { .. } => return None,
    })
}

/// A piece without its first `by` px, where it then starts and in what direction.
fn shorter_before(at: Point, s: &Segment, by: f64) -> Option<(Segment, Point, Vec2)> {
    let t = from_end(at, s, by, false)?;
    Some(match *s {
        Segment::Line(e) => {
            let q = Point::new(at.x + t * (e.x - at.x), at.y + t * (e.y - at.y));
            (Segment::Line(e), q, e - at)
        }
        Segment::Cubic(a, b, e) => {
            let (_, h) = halves(&[at, a, b, e], t);
            (Segment::Cubic(h[1], h[2], h[3]), h[0], h[1] - h[0])
        }
        Segment::Arc { .. } => return None,
    })
}

/// The curve that leaves `p` along `u` and comes into `q` along `v`, as round as it can be.
fn bow(p: Point, u: Vec2, q: Point, v: Vec2) -> Option<Segment> {
    let (lu, lv, chord) = (u.norm(), v.norm(), p.dist(q));
    if lu < 1e-9 || lv < 1e-9 || chord < 1e-3 {
        return None;
    }
    let half = 0.5 * u.cross(v).det_atan2(u.dot(v)).abs();
    // The handles of an arc that turns as much, on this chord.
    let reach = 2.0 / 3.0 * chord / (1.0 + half.det_cos()).max(0.4);
    let (a, b) = (reach / lu, reach / lv);
    Some(Segment::Cubic(
        Point::new(p.x + a * u.x, p.y + a * u.y),
        Point::new(q.x - b * v.x, q.y - b * v.y),
        q,
    ))
}

/// The pieces `was` of a path with what is between the first and the last one round, each of
/// those `by` shorter.
fn rounded_off(p: &FittedPath, was: &Range<usize>, by: f64) -> Option<Vec<Segment>> {
    let (i, j) = (was.start, was.end - 1);
    let (first, a, u) = shorter_after(vertex(p, i), &p.segments[i], by)?;
    let (last, b, v) = shorter_before(vertex(p, j), &p.segments[j], by)?;
    Some(vec![first, bow(a, u, b, v)?, last])
}

/// How far the path turns between two pieces, degrees, to the right or to the left.
fn turn(p: &FittedPath, i: usize) -> f64 {
    let (mut before, mut after) = (Vec::new(), Vec::new());
    directions(vertex(p, i - 1), &p.segments[i - 1], &mut before);
    directions(vertex(p, i), &p.segments[i], &mut after);
    let long = |v: &&Vec2| v.dot(**v) > 1e-12;
    match (before.iter().rfind(long), after.iter().find(long)) {
        (Some(u), Some(v)) => u.cross(*v).det_atan2(u.dot(*v)).to_degrees(),
        _ => 0.0,
    }
}

impl Desk<'_> {
    /// Half the squared error of the pixels cut around a point, in grey levels.
    fn near(&self, at: Point, reach: f64, now: &View) -> f64 {
        let (w, h) = (self.map.width as f64, self.map.height as f64);
        let span = |v: f64, most: f64| {
            let clamp = |x: f64| (x + 0.5).floor().clamp(0.0, most - 1.0) as usize;
            clamp(v - reach)..=clamp(v + reach)
        };
        let mut sum = 0.0;
        for y in span(at.y, h) {
            for x in span(at.x, w) {
                let c = y * self.map.width + x;
                if now.cut[c] {
                    sum += 0.5 * f64::from(now.error[c].max(0.0));
                }
            }
        }
        sum
    }

    /// The small shapes a round tries on boundary `k`, `setback` taken off a corner's sides.
    pub(super) fn small(
        &self,
        k: usize,
        drawing: &Drawing,
        now: &View,
        setback: f64,
        tried: &mut HashSet<Vec<u64>>,
    ) -> Vec<Edit> {
        let p = &drawing.0[k];
        let n = p.segments.len();
        if self.fixed(k, drawing) || n < 2 {
            return Vec::new();
        }
        let price = self.price(k);
        let turns: Vec<f64> = (0..n)
            .map(|i| if i == 0 { 0.0 } else { turn(p, i) })
            .collect();
        let corner = |i: usize| turns[i].abs() > CORNER;
        // What is wrong there, the pieces, and how much to take off their sides.
        let mut found: Vec<(f64, Range<usize>, f64)> = Vec::new();
        for i in 1..n {
            if !corner(i) {
                continue;
            }
            let at = vertex(p, i);
            let width = at.dist(p.segments[i].end());
            let end = i + 1 < n && corner(i + 1) && width < END;
            if end && turns[i] * turns[i + 1] > 0.0 && (turns[i] + turns[i + 1]).abs() > 120.0 {
                let to = p.segments[i].end();
                let mid = Point::new(0.5 * (at.x + to.x), 0.5 * (at.y + to.y));
                let wrong = self.near(mid, 0.5 * width + 1.0, now);
                found.push((wrong, i - 1..i + 2, FULL * width));
            }
            found.push((self.near(at, NEAR, now), i - 1..i + 1, setback));
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut used = vec![false; n];
        let mut out = Vec::new();
        for (wrong, was, by) in found {
            if wrong < price || used[widened(p, &was)].contains(&true) {
                continue;
            }
            let Some(new) = rounded_off(p, &was, by) else {
                continue;
            };
            let more = numbers(&new) - numbers(&p.segments[was.clone()]);
            let bends = (bending(p, &was), bent(p, &was, &new));
            if !self.pays(k, wrong, more, bends) || !tried.insert(key(p, &was, -by)) {
                continue;
            }
            used[was.clone()].fill(true);
            out.push(Edit {
                edge: k,
                was,
                new,
                numbers: more,
            });
        }
        out
    }
}
