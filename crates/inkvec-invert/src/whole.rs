//! A drawing as the numbers that are free in it.
//!
//! Neighbours share their joint, a smooth joint has one direction, a line along an axis one height,
//! an arc its turn, a cubic its two handles. Whatever those numbers are, the drawing hangs together:
//! nothing in it is intersected, snapped or averaged into place. What each point of it does as they
//! change is a [`Lever`].

use crate::arc::{bulge, round};
use crate::cells::Cells;
use crate::hang::{Crossing, Lay};
use crate::meet::{straight, turn};
use crate::piece::turns;
use crate::price::Kind;
use crate::search::Piece;
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};

/// A joint of the drawing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Node {
    pub(crate) at: Point,
    pub(crate) smooth: bool,
    /// The direction there, if it is smooth and both sides are curves.
    pub(crate) angle: f64,
    /// Whether that is an axis, and stays one.
    pub(crate) level: bool,
    /// Which of its coordinates are given.
    pub(crate) fixed: [bool; 2],
    /// Where the search put it, for a joint that nothing holds, or where it was measured.
    pub(crate) home: Point,
    /// How far from there it may be, px, by coordinate.
    pub(crate) range: [f64; 2],
    /// The pixels a corner lies in: the least and the most of its `x`, and of its `y`. And how
    /// far out of them it may seem to be, px.
    pub(crate) pixels: Option<([f64; 4], f64)>,
    /// The direction an open outline is to have here, at one of its ends, radians.
    pub(crate) along: Option<f64>,
}

/// A handle: its length along a direction something else sets, or a vector of its own.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Handle {
    /// Along the direction of a smooth joint.
    Along(f64),
    /// Free, at a corner.
    Free(Vec2),
}

/// What a piece has besides its two ends.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Body {
    /// A line: which coordinate its two ends share, if it runs along an axis.
    Line(Option<usize>),
    /// An arc: half its turn, what the search made of that, and how far from round it may be, px.
    Round(f64, f64, f64),
    /// A cubic: its handles at the start and at the end.
    Cubic([Handle; 2]),
}

/// A drawing while it is being solved.
#[derive(Clone, Debug)]
pub struct Whole {
    pub(crate) nodes: Vec<Node>,
    pub(crate) pieces: Vec<Body>,
    pub(crate) closed: bool,
}

/// How far a joint may slide where nothing holds it, px.
const SLIDE: f64 = 2.0;

/// The most a piece that has shrunk to nothing may turn for its neighbours to run on into each
/// other without it, radians.
const ASIDE: f64 = 0.2;

/// How a point or a direction answers to the unknowns: which, and by how much.
pub(crate) type Lever = Vec<(usize, Vec2)>;

/// Where each unknown is kept.
pub(crate) struct Places {
    /// The two coordinates of every joint; the ends of a level line share one.
    pub(crate) at: Vec<[Option<usize>; 2]>,
    pub(crate) angle: Vec<Option<usize>>,
    /// What each piece has of its own: an arc its turn, a cubic its handles.
    pub(crate) own: Vec<[Option<usize>; 2]>,
    pub(crate) count: usize,
}

pub(crate) const X: Vec2 = Vec2 { x: 1.0, y: 0.0 };
const Y: Vec2 = Vec2 { x: 0.0, y: 1.0 };

pub(crate) fn scale(v: Vec2, s: f64) -> Vec2 {
    Vec2 {
        x: v.x * s,
        y: v.y * s,
    }
}

pub(crate) fn unit(v: Vec2) -> (Vec2, f64) {
    let l = v.norm().max(1e-9);
    (scale(v, 1.0 / l), l)
}

/// `v` turned by a right angle to the left.
pub(crate) fn left(v: Vec2) -> Vec2 {
    Vec2 { x: -v.y, y: v.x }
}

fn coordinate(p: &mut Point, c: usize) -> &mut f64 {
    if c == 0 {
        &mut p.x
    } else {
        &mut p.y
    }
}

impl Whole {
    /// A drawing of pieces that meet ([`hang`](crate::hang::hang)).
    pub fn new(found: &[Piece], cells: &Cells, lay: &Lay) -> Self {
        let n = found.len();
        let closed = lay.closed;
        let count = if closed { n } else { n + 1 };
        let is_smooth = |j: usize| -> bool {
            if j == 0 || j == n {
                closed && !lay.corner
            } else {
                found[j].joint.is_smooth()
            }
        };
        let held = |j: usize| match lay.ends {
            Some(e) if !closed && j == 0 => Some(e[0]),
            Some(e) if !closed && j == n => Some(e[1]),
            _ => None,
        };
        let nodes = (0..count)
            .map(|j| {
                let before = found[(j + n - 1) % n].shape;
                let at = found.get(j).map_or(before[3], |q| q.shape[0]);
                let after = found[j % n].shape;
                // Where it runs there, the longer of the two knows better.
                let (d1, _) = unit(before[3] - before[2]);
                let (d2, _) = unit(after[1] - after[0]);
                let (l1, l2) = (before[0].dist(before[3]), after[0].dist(after[3]));
                let angle = (l1 * d1.y + l2 * d2.y).det_atan2(l1 * d1.x + l2 * d2.x);
                let level = is_smooth(j) && j < n && found[j].level && !found[j].kind.is_line();
                let between = |p: &Piece, q: &Piece| {
                    let lap = if q.a < p.b { cells.n } else { 0 };
                    let (a, b) = (p.b, q.a + lap);
                    Some((cells.pixels(a, b)?, cells.past(a, b)))
                };
                let joined = closed || j > 0 && j < n;
                Node {
                    at,
                    smooth: is_smooth(j),
                    angle: if level { found[j].axis } else { angle },
                    level,
                    fixed: held(j).map_or([false; 2], |e| e.doubt.map(|d| d == 0.0)),
                    home: at,
                    range: held(j).map_or([SLIDE; 2], |e| e.doubt),
                    pixels: (joined && !is_smooth(j))
                        .then(|| between(&found[(j + n - 1) % n], &found[j % n]))
                        .flatten(),
                    along: None,
                }
            })
            .collect();
        let pieces = (0..n)
            .map(|k| {
                let p = &found[k].shape;
                let (h1, h2) = (p[1] - p[0], p[3] - p[2]);
                match found[k].kind {
                    Kind::Line => Body::Line(None),
                    Kind::Round => {
                        let half = 0.5 * turns(p);
                        let h = half.abs().max(1e-6);
                        let long = p[0].dist(p[3]) * h / h.det_sin().max(1e-3);
                        Body::Round(half, half, bulge(long, 2.0 * half))
                    }
                    Kind::Cubic => {
                        let make = |h: Vec2, smooth: bool| {
                            if smooth {
                                Handle::Along(h.norm())
                            } else {
                                Handle::Free(h)
                            }
                        };
                        Body::Cubic([make(h1, is_smooth(k)), make(h2, is_smooth(k + 1))])
                    }
                }
            })
            .collect();
        let mut out = Self {
            nodes,
            pieces,
            closed,
        };
        for (k, p) in found.iter().enumerate() {
            if p.kind.is_line() && p.level {
                out.straighten(k);
            }
        }
        out
    }

    /// Give the two ends of a line that runs along an axis one height, or let it be if its
    /// neighbours do not allow that.
    fn straighten(&mut self, k: usize) {
        let (i, j) = (k, self.next(k));
        let along = self.nodes[j].at - self.nodes[i].at;
        let c = usize::from(along.x.abs() > along.y.abs());
        // Two in a row along one axis would share theirs as well.
        let n = self.pieces.len();
        let beside = [
            (k > 0 || self.closed).then(|| (k + n - 1) % n),
            (k + 1 < n || self.closed).then(|| (k + 1) % n),
        ];
        let taken = |k: &usize| matches!(self.pieces[*k], Body::Line(Some(d)) if d == c);
        if beside.iter().flatten().any(taken) {
            return;
        }
        let (p, q) = (self.nodes[i], self.nodes[j]);
        let (mut a, mut b) = (p.at, q.at);
        let (a, b) = (*coordinate(&mut a, c), *coordinate(&mut b, c));
        let to = match (p.fixed[c], q.fixed[c]) {
            (true, true) => return,
            (true, false) => a,
            (false, true) => b,
            (false, false) => 0.5 * (a + b),
        };
        let fixed = p.fixed[c] || q.fixed[c];
        for j in [i, j] {
            *coordinate(&mut self.nodes[j].at, c) = to;
            self.nodes[j].fixed[c] = fixed;
        }
        self.pieces[k] = Body::Line(Some(c));
    }

    /// Let go of lines along an axis whose two ends are now held at different heights, and give
    /// the free end of the others the height of the one that is held.
    pub(crate) fn keep_level(&mut self) {
        for k in 0..self.pieces.len() {
            let Body::Line(Some(c)) = self.pieces[k] else {
                continue;
            };
            let (i, j) = (k, self.next(k));
            let (mut p, mut q) = (self.nodes[i], self.nodes[j]);
            let (a, b) = (*coordinate(&mut p.at, c), *coordinate(&mut q.at, c));
            match (p.fixed[c], q.fixed[c]) {
                (true, true) if (a - b).abs() > 1e-9 => self.pieces[k] = Body::Line(None),
                (true, false) => {
                    *coordinate(&mut self.nodes[j].at, c) = a;
                    self.nodes[j].fixed[c] = true;
                }
                (false, true) => {
                    *coordinate(&mut self.nodes[i].at, c) = b;
                    self.nodes[i].fixed[c] = true;
                }
                _ => {}
            }
        }
    }

    /// The drawing without piece `k`, whose neighbours then meet where it was, and the crossings
    /// on that. `None` if one of the neighbours is missing.
    pub(crate) fn without(
        &self,
        k: usize,
        crossings: &[Crossing],
    ) -> Option<(Self, Vec<Crossing>)> {
        let n = self.pieces.len();
        if n < 3 || !self.closed && (k == 0 || k + 1 == n) {
            return None;
        }
        let (before, after) = ((k + n - 1) % n, (k + 1) % n);
        let (p, q) = (self.nodes[k], self.nodes[self.next(k)]);
        // Where it turned, its neighbours meet in a corner.
        let turned = turns(&self.shapes()[k].3).abs() > ASIDE;
        let lines = self.is_line(before) && self.is_line(after);
        let smooth = p.smooth && q.smooth && !turned && !lines;
        let mut at = Point::new(0.5 * (p.at.x + q.at.x), 0.5 * (p.at.y + q.at.y));
        // A line along an axis keeps its height.
        for (mut node, beside) in [(p, before), (q, after)] {
            if let Body::Line(Some(c)) = self.pieces[beside] {
                *coordinate(&mut at, c) = *coordinate(&mut node.at, c);
            }
        }
        let ((s1, c1), (s2, c2)) = (p.angle.det_sin_cos(), q.angle.det_sin_cos());
        let mut out = self.clone();
        if !smooth {
            out.pieces[before] = self.freed(before, 1);
            out.pieces[after] = self.freed(after, 0);
        }
        out.nodes[self.next(k)] = Node {
            at,
            home: at,
            smooth,
            level: smooth && p.level && q.level,
            angle: (s1 + s2).det_atan2(c1 + c2),
            pixels: match (p.pixels, q.pixels) {
                _ if smooth => None,
                (Some((a, d)), Some((b, e))) => Some((
                    [
                        a[0].min(b[0]),
                        a[1].max(b[1]),
                        a[2].min(b[2]),
                        a[3].max(b[3]),
                    ],
                    d.max(e),
                )),
                (a, b) => a.or(b),
            },
            ..q
        };
        out.nodes.remove(k);
        out.pieces.remove(k);
        // What crossed it, crosses an end of a neighbour.
        let firsts = self.firsts();
        let many = if matches!(self.pieces[k], Body::Round(..)) {
            2
        } else {
            1
        };
        let moved = |&(part, t): &Crossing| match part {
            _ if part < firsts[k] => (part, t),
            _ if part >= firsts[k] + many => (part - many, t),
            _ if k == 0 => (0, 0.0),
            _ => (firsts[k] - 1, 1.0),
        };
        Some((out, crossings.iter().map(moved).collect()))
    }

    /// A piece whose handle at that end is no longer held to the direction of a joint.
    fn freed(&self, piece: usize, side: usize) -> Body {
        let mut body = self.pieces[piece];
        if let Body::Cubic(h) = &mut body {
            if let Handle::Along(_) = h[side] {
                let p = self.parts(piece, &self.places())[0].0;
                h[side] = Handle::Free([p[1] - p[0], p[3] - p[2]][side]);
            }
        }
        body
    }

    /// Let the smooth joints be corners at which an arc runs off by more than `by` from its
    /// neighbour, radians. Returns whether there were any.
    pub(crate) fn let_go(&mut self, by: f64) -> bool {
        let places = self.places();
        let ends = |k: usize| [(k, false), (self.next(k), true)].map(|(j, end)| (k, j, end));
        let mut bent: Vec<usize> = (0..self.pieces.len())
            .filter(|&k| matches!(self.pieces[k], Body::Round(..)))
            .flat_map(ends)
            .filter(|&(k, j, end)| {
                self.nodes[j].smooth && self.leader(j) != Some((k, end)) && {
                    let (d, v) = (self.direction(j, &places).0, self.runs(k, end, &places).0);
                    turn(d.y.det_atan2(d.x), v.y.det_atan2(v.x)).abs() > by
                }
            })
            .map(|x| x.1)
            .collect();
        bent.dedup();
        for &j in &bent {
            for (k, side) in [(self.piece_before(j), 1), (self.piece_after(j), 0)] {
                if let Some(k) = k {
                    self.pieces[k] = self.freed(k, side);
                }
            }
            (self.nodes[j].smooth, self.nodes[j].level) = (false, false);
        }
        !bent.is_empty()
    }

    /// The shortest arc or cubic, if it is no longer than `long`.
    pub(crate) fn vanished(&self, long: f64) -> Option<usize> {
        (0..self.pieces.len())
            .filter(|&k| !self.is_line(k))
            .map(|k| (self.nodes[k].at.dist(self.nodes[self.next(k)].at), k))
            .filter(|x| x.0 < long)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|x| x.1)
    }

    pub(crate) fn next(&self, j: usize) -> usize {
        if j + 1 == self.nodes.len() && self.closed {
            0
        } else {
            j + 1
        }
    }

    fn piece_before(&self, j: usize) -> Option<usize> {
        if j > 0 {
            Some(j - 1)
        } else if self.closed {
            Some(self.pieces.len() - 1)
        } else {
            None
        }
    }

    fn piece_after(&self, j: usize) -> Option<usize> {
        (j < self.pieces.len()).then_some(j)
    }

    fn is_line(&self, k: usize) -> bool {
        matches!(self.pieces[k], Body::Line(_))
    }

    /// How joint `j` answers to the unknowns, times `by`: a matrix, given by its columns.
    fn lever(&self, j: usize, p: &Places, by: [Vec2; 2]) -> Lever {
        (0..2)
            .filter_map(|c| p.at[j][c].map(|i| (i, by[c])))
            .collect()
    }

    /// The direction from one end of a piece to the other turned by `by`, its length, and how
    /// that direction answers to the two ends.
    fn chord(&self, k: usize, p: &Places, by: f64) -> (Vec2, f64, Lever) {
        let (i, j) = (k, self.next(k));
        let (d, l) = unit(self.nodes[j].at - self.nodes[i].at);
        let (s, c) = by.det_sin_cos();
        let v = Vec2 {
            x: d.x * c - d.y * s,
            y: d.x * s + d.y * c,
        };
        // It turns by the part of a move that goes across it.
        let to = [scale(left(v), -d.y / l), scale(left(v), d.x / l)];
        let mut lever = self.lever(j, p, to);
        lever.extend(self.lever(i, p, to.map(|v| scale(v, -1.0))));
        (v, l, lever)
    }

    /// The direction of a line or an arc at one of its ends.
    pub(crate) fn runs(&self, k: usize, end: bool, p: &Places) -> (Vec2, Lever) {
        let Body::Round(half, ..) = self.pieces[k] else {
            let (d, _, lever) = self.chord(k, p, 0.0);
            return (d, lever);
        };
        let way = if end { 1.0 } else { -1.0 };
        let (d, _, mut lever) = self.chord(k, p, way * half);
        if let Some(i) = p.own[k][0] {
            lever.push((i, scale(left(d), way)));
        }
        (d, lever)
    }

    /// The direction at one end of a piece, radians, and how it answers to the unknowns.
    pub(crate) fn heads(&self, k: usize, end: bool, p: &Places) -> (f64, Vec<(usize, f64)>) {
        let (d, lever) = match self.pieces[k] {
            Body::Cubic(h) => match (h[usize::from(end)], p.own[k][usize::from(end)]) {
                (Handle::Free(h), Some(i)) => {
                    let (d, l) = unit(h);
                    (d, vec![(i, scale(X, 1.0 / l)), (i + 1, scale(Y, 1.0 / l))])
                }
                _ => self.direction(if end { self.next(k) } else { k }, p),
            },
            _ => self.runs(k, end, p),
        };
        let n = left(d);
        let mut out: Vec<(usize, f64)> = Vec::with_capacity(lever.len());
        for (i, v) in lever {
            match out.iter_mut().find(|x| x.0 == i) {
                Some(x) => x.1 += n.dot(v),
                None => out.push((i, n.dot(v))),
            }
        }
        (d.y.det_atan2(d.x), out)
    }

    /// The line that sets the direction at a smooth joint, and at which of its ends. Where two
    /// curves meet the joint has a direction of its own.
    pub(crate) fn leader(&self, j: usize) -> Option<(usize, bool)> {
        let sides = [
            self.piece_before(j).map(|k| (k, true)),
            self.piece_after(j).map(|k| (k, false)),
        ];
        sides.into_iter().flatten().find(|(k, _)| self.is_line(*k))
    }

    /// The direction at a smooth joint, and how it answers to the unknowns.
    pub(crate) fn direction(&self, j: usize, p: &Places) -> (Vec2, Lever) {
        if let Some((k, end)) = self.leader(j) {
            return self.runs(k, end, p);
        }
        let (s, c) = self.nodes[j].angle.det_sin_cos();
        let d = Vec2 { x: c, y: s };
        (d, p.angle[j].map(|i| (i, left(d))).into_iter().collect())
    }

    pub(crate) fn places(&self) -> Places {
        let n = self.nodes.len();
        let mut p = Places {
            at: vec![[None; 2]; n],
            angle: vec![None; n],
            own: vec![[None; 2]; self.pieces.len()],
            count: 0,
        };
        let mut take = |k: usize| {
            let i = p.count;
            p.count += k;
            Some(i)
        };
        // The coordinate that a line along an axis shares between its ends.
        let shares = |k: Option<usize>, c: usize| {
            k.is_some_and(|k| matches!(self.pieces[k], Body::Line(Some(d)) if d == c))
        };
        for j in 0..n {
            for c in 0..2 {
                p.at[j][c] = if self.nodes[j].fixed[c] {
                    None
                } else if j > 0 && shares(self.piece_before(j), c) {
                    p.at[j - 1][c]
                } else if self.closed && j > 0 && j + 1 == n && shares(Some(j), c) {
                    p.at[0][c]
                } else {
                    take(1)
                };
            }
            if self.nodes[j].smooth && !self.nodes[j].level && self.leader(j).is_none() {
                p.angle[j] = take(1);
            }
            for (k, side) in [(self.piece_before(j), 1), (self.piece_after(j), 0)] {
                let Some(k) = k else { continue };
                match self.pieces[k] {
                    Body::Cubic(h) => {
                        p.own[k][side] = take(match h[side] {
                            Handle::Along(_) => 1,
                            Handle::Free(_) => 2,
                        });
                    }
                    Body::Round(..) if side == 0 => p.own[k][0] = take(1),
                    _ => {}
                }
            }
        }
        p
    }

    /// The cubics that draw piece `k`, and how each of their points answers to the unknowns: one,
    /// or two for the halves of an arc.
    pub(crate) fn parts(&self, k: usize, p: &Places) -> Vec<([Point; 4], [Lever; 4])> {
        let (i, j) = (k, self.next(k));
        let (a, b) = (self.nodes[i].at, self.nodes[j].at);
        let (la, lb) = (self.lever(i, p, [X, Y]), self.lever(j, p, [X, Y]));
        let hand = |h: Handle, side: usize| -> (Point, Lever) {
            let (node, base, own, s) = if side == 0 {
                (i, a, &la, 1.0)
            } else {
                (j, b, &lb, -1.0)
            };
            let mut lever = own.clone();
            let place = p.own[k][side];
            let h = match h {
                Handle::Along(l) => {
                    let (d, turn) = self.direction(node, p);
                    lever.extend(place.map(|i| (i, scale(d, s))));
                    lever.extend(turn.iter().map(|&(i, v)| (i, scale(v, s * l))));
                    scale(d, l)
                }
                Handle::Free(h) => {
                    if let Some(i) = place {
                        lever.push((i, scale(X, s)));
                        lever.push((i + 1, scale(Y, s)));
                    }
                    h
                }
            };
            (Point::new(base.x + s * h.x, base.y + s * h.y), lever)
        };
        match self.pieces[k] {
            Body::Line(_) => {
                let mix = |u: f64| -> Lever {
                    let mut l: Lever = la.iter().map(|&(i, v)| (i, scale(v, 1.0 - u))).collect();
                    l.extend(lb.iter().map(|&(i, v)| (i, scale(v, u))));
                    l
                };
                vec![(
                    straight(a, b),
                    [la.clone(), mix(1.0 / 3.0), mix(2.0 / 3.0), lb.clone()],
                )]
            }
            Body::Round(half, ..) => {
                let (c, own) = (b - a, p.own[k][0]);
                let n = left(c);
                let [p0, p1, p2, p3, p4, p5, p6] = halves(half).map(|(at, by)| {
                    // So far along the chord and so far to its left; the ends move the chord.
                    let [x, y] = at;
                    let mut l = self.lever(
                        i,
                        p,
                        [Vec2 { x: 1.0 - x, y: -y }, Vec2 { x: y, y: 1.0 - x }],
                    );
                    l.extend(self.lever(j, p, [Vec2 { x, y }, Vec2 { x: -y, y: x }]));
                    if let Some(own) = own {
                        l.push((
                            own,
                            Vec2 {
                                x: by[0] * c.x + by[1] * n.x,
                                y: by[0] * c.y + by[1] * n.y,
                            },
                        ));
                    }
                    let at = Point::new(a.x + x * c.x + y * n.x, a.y + x * c.y + y * n.y);
                    (at, l)
                });
                vec![
                    ([p0.0, p1.0, p2.0, p3.0], [p0.1, p1.1, p2.1, p3.1.clone()]),
                    ([p3.0, p4.0, p5.0, p6.0], [p3.1, p4.1, p5.1, p6.1]),
                ]
            }
            Body::Cubic(h) => {
                let (p1, l1) = hand(h[0], 0);
                let (p2, l2) = hand(h[1], 1);
                vec![([a, p1, p2, b], [la, l1, l2, lb])]
            }
        }
    }

    pub(crate) fn moved(&self, p: &Places, step: &[f64], s: f64) -> Self {
        let mut out = self.clone();
        for (j, n) in out.nodes.iter_mut().enumerate() {
            for c in 0..2 {
                if let Some(i) = p.at[j][c] {
                    *coordinate(&mut n.at, c) -= s * step[i];
                }
            }
            if let Some(i) = p.angle[j] {
                n.angle -= s * step[i];
            }
        }
        for (k, b) in out.pieces.iter_mut().enumerate() {
            match b {
                Body::Line(_) => {}
                Body::Round(half, ..) => {
                    if let Some(i) = p.own[k][0] {
                        *half = (*half - s * step[i]).clamp(-2.6, 2.6);
                    }
                }
                Body::Cubic(h) => {
                    for (h, i) in h.iter_mut().zip(p.own[k]) {
                        let Some(i) = i else { continue };
                        match h {
                            Handle::Along(l) => *l = (*l - s * step[i]).max(0.3 * *l),
                            Handle::Free(v) => {
                                *v = Vec2 {
                                    x: v.x - s * step[i],
                                    y: v.y - s * step[i + 1],
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// The largest part of a step, against what a part may move at once.
    pub(crate) fn largest(&self, p: &Places, step: &[f64]) -> f64 {
        let mut big = 1e-9f64;
        for j in 0..self.nodes.len() {
            for i in p.at[j].iter().flatten() {
                big = big.max(step[*i].abs());
            }
            if let Some(i) = p.angle[j] {
                big = big.max(step[i].abs() / 0.5);
            }
        }
        for (k, b) in self.pieces.iter().enumerate() {
            match b {
                Body::Line(_) => {}
                Body::Round(..) => {
                    for i in p.own[k].iter().flatten() {
                        big = big.max(step[*i].abs() / 0.5);
                    }
                }
                Body::Cubic(h) => {
                    for (h, i) in h.iter().zip(p.own[k]) {
                        let Some(i) = i else { continue };
                        big = big.max(match h {
                            Handle::Along(l) => step[i].abs() / (0.5 * l + 0.5),
                            Handle::Free(v) => {
                                step[i].abs().max(step[i + 1].abs()) / (0.5 * v.norm() + 0.5)
                            }
                        });
                    }
                }
            }
        }
        big
    }

    /// The first of the cubics that draw each piece.
    pub(crate) fn firsts(&self) -> Vec<usize> {
        let mut sum = 0;
        self.pieces
            .iter()
            .map(|b| {
                sum += if matches!(b, Body::Round(..)) { 2 } else { 1 };
                sum - if matches!(b, Body::Round(..)) { 2 } else { 1 }
            })
            .collect()
    }

    /// Crossings given by the piece and how far along it, by the cubic instead.
    pub(crate) fn on_parts(&self, crossings: &[Crossing]) -> Vec<Crossing> {
        let firsts = self.firsts();
        crossings
            .iter()
            .map(|&(k, t)| match self.pieces[k] {
                Body::Round(..) if t < 0.5 => (firsts[k], 2.0 * t),
                Body::Round(..) => (firsts[k] + 1, 2.0 * t - 1.0),
                _ => (firsts[k], t),
            })
            .collect()
    }

    /// The pieces: what each is, whether it carries on smoothly, whether it is held to an axis,
    /// and its control points; a line has its handles at the thirds.
    pub fn shapes(&self) -> Vec<(Kind, bool, bool, [Point; 4])> {
        let p = self.places();
        (0..self.pieces.len())
            .map(|k| {
                let node = &self.nodes[k];
                let (kind, level) = match self.pieces[k] {
                    Body::Line(c) => (Kind::Line, c.is_some()),
                    Body::Round(..) => (Kind::Round, node.level),
                    Body::Cubic(_) => (Kind::Cubic, node.level),
                };
                let shape = match self.pieces[k] {
                    Body::Round(half, ..) => round(node.at, self.nodes[self.next(k)].at, half),
                    _ => self.parts(k, &p)[0].0,
                };
                (kind, node.smooth, level, shape)
            })
            .collect()
    }
}

/// The seven control points of the two cubics that draw an arc turning by twice `half`, each as
/// far along the chord and as far to its left, by the chord; and how that answers to `half`.
fn halves(half: f64) -> [([f64; 2], [f64; 2]); 7] {
    let (s, c) = half.det_sin_cos();
    // The tangents of a half and of a quarter of it, and the handles.
    let u = s / (1.0 + c);
    let du = 1.0 / (1.0 + c);
    let v = u / (1.0 + (1.0 + u * u).sqrt());
    let (h, dh) = if half.abs() < 1e-3 {
        ((1.0 + 3.0 / 16.0 * half * half) / 6.0, half / 16.0)
    } else {
        let dv = 0.25 * (1.0 + v * v);
        (2.0 / 3.0 * v / s, 2.0 / 3.0 * (dv * s - v * c) / (s * s))
    };
    let (x, y) = (h * c, -h * s);
    let (dx, dy) = (dh * c - h * s, -dh * s - h * c);
    let (up, dup) = (-0.5 * u, -0.5 * du);
    [
        ([0.0, 0.0], [0.0, 0.0]),
        ([x, y], [dx, dy]),
        ([0.5 - h, up], [-dh, dup]),
        ([0.5, up], [0.0, dup]),
        ([0.5 + h, up], [dh, dup]),
        ([1.0 - x, y], [-dx, dy]),
        ([1.0, 0.0], [0.0, 0.0]),
    ]
}
