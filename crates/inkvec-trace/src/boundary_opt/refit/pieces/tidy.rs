//! Pieces that are hardly there, taken out.
//!
//! A window is given other pieces between its own ends, and is left alone where it holds a
//! corner. So two kinds of piece stayed whatever they cost: a stub, shorter than anyone can tell,
//! that the noise put beside a junction or a corner, and a curve that is a line but for a tenth
//! of a pixel. The JPEG of `synthetic/mosaic_grid6`, four-sided tiles of 50 px and more, was drawn
//! with 24 stubs and 36 curves among 172 pieces. Two changes are tried, and judged by the
//! pixels like every other:
//!
//! * a piece shorter than [`STUB`] goes, and its neighbours meet where they were heading;
//! * a curve that stays within [`STRAIGHT`] of its chord becomes that chord.
//!
//! On the gate's 246 icons as JPEGs, the gap to the artists' numbers falls from 0.352 to 0.348, and
//! that to their turning from 2.66 to 2.51.

use super::*;

/// A piece shorter than this may be dropped, px.
const STUB: f64 = 2.5;
/// A curve no further than this from its chord may become the chord, px.
const STRAIGHT: f64 = 0.3;

/// A piece with its start moved by `from` and its end by `to`, the handles with them.
fn moved(s: &Segment, from: Vec2, to: Vec2) -> Segment {
    let by = |p: Point, v: Vec2| Point::new(p.x + v.x, p.y + v.y);
    match *s {
        Segment::Line(q) => Segment::Line(by(q, to)),
        Segment::Cubic(a, b, q) => Segment::Cubic(by(a, from), by(b, to), by(q, to)),
        Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } => Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end: by(end, to),
        },
    }
}

/// Where the pieces either side of the stub from `a` to `b` would meet if they went on straight,
/// or half way along it if that is not beside it.
fn meeting(a: Point, u: Vec2, b: Point, v: Vec2) -> Point {
    let half = Point::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
    let across = u.cross(v);
    if across.abs() < 0.2 * u.norm() * v.norm() {
        return half;
    }
    let t = (b - a).cross(v) / across;
    let at = Point::new(a.x + t * u.x, a.y + t * u.y);
    if at.dist(half) < a.dist(b) {
        at
    } else {
        half
    }
}

/// The window around stub `i` without it.
fn dropped(p: &FittedPath, i: usize) -> Option<(Range<usize>, Vec<Segment>)> {
    const STILL: Vec2 = Vec2 { x: 0.0, y: 0.0 };
    let n = p.segments.len();
    let (a, b) = (vertex(p, i), p.segments[i].end());
    let (before, after) = (i.checked_sub(1), (i + 1 < n).then_some(i + 1));
    match (before, after) {
        (Some(j), Some(k)) => {
            let (mut out, mut into) = (Vec::new(), Vec::new());
            directions(vertex(p, j), &p.segments[j], &mut out);
            directions(b, &p.segments[k], &mut into);
            let long = |v: &&Vec2| v.dot(**v) > 1e-12;
            let at = meeting(a, *out.iter().rfind(long)?, b, *into.iter().find(long)?);
            let first = moved(&p.segments[j], STILL, at - a);
            Some((j..k + 1, vec![first, moved(&p.segments[k], at - b, STILL)]))
        }
        // The ends stay: other boundaries meet there.
        (None, Some(k)) => Some((0..2, vec![moved(&p.segments[k], a - b, STILL)])),
        (Some(j), None) => Some((j..n, vec![moved(&p.segments[j], STILL, b - a)])),
        (None, None) => None,
    }
}

/// The chord of a curve from `at`, if it is nearly that.
fn chord(at: Point, s: &Segment) -> Option<Segment> {
    let Segment::Cubic(a, b, end) = *s else {
        return None;
    };
    let along = end - at;
    let long = along.norm();
    // The curve strays from its chord by no more than three quarters of what its handles do.
    let off = |p: Point| 0.75 * along.cross(p - at).abs() / long;
    let within = |p: Point| (-0.1..1.1).contains(&(along.dot(p - at) / (long * long)));
    let straight = long > 1e-6 && off(a).max(off(b)) < STRAIGHT && within(a) && within(b);
    straight.then_some(Segment::Line(end))
}

impl Desk<'_> {
    /// The pieces that a round tries to do without on boundary `k`.
    pub(super) fn tidy(
        &self,
        k: usize,
        drawing: &Drawing,
        tried: &mut HashSet<Vec<u64>>,
    ) -> Vec<Edit> {
        let p = &drawing.0[k];
        let n = p.segments.len();
        if self.fixed(k, drawing) || n == 0 {
            return Vec::new();
        }
        // The last number tells the two apart in `tried`.
        let mut found: Vec<(Range<usize>, Vec<Segment>, f64)> = Vec::new();
        for (i, s) in p.segments.iter().enumerate() {
            let at = vertex(p, i);
            // A closed path has to keep two pieces.
            if at.dist(s.end()) < STUB && n > if p.closed { 3 } else { 1 } {
                found.extend(dropped(p, i).map(|(was, new)| (was, new, 0.0)));
            }
            found.extend(chord(at, s).map(|line| (i..i + 1, vec![line], 1.0)));
        }
        let mut used = vec![false; n];
        let mut out = Vec::new();
        for (was, new, how) in found {
            if used[widened(p, &was)].contains(&true) || !tried.insert(key(p, &was, how)) {
                continue;
            }
            used[was.clone()].fill(true);
            out.push(Edit {
                edge: k,
                numbers: numbers(&new) - numbers(&p.segments[was.clone()]),
                was,
                new,
            });
        }
        out
    }
}
