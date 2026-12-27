//! All the joints of a drawing at once.
//!
//! The search knows which pieces there are, which joints are smooth and what lies along an axis.
//! Here the drawing is made whole: neighbours share their joint, a smooth joint has one
//! direction, a level line one height, and every number is found together with all the others, so
//! that the areas of **all** cells are met as well as they can be, the ones with a joint inside
//! included. That is the least-squares optimum of the structure found; no joint is ever
//! intersected, snapped or averaged into place.

use crate::arc::{bulge, round, MOST};
use crate::cells::{cross, Cells};
use crate::curve::{swept_to, Poly};
use crate::hang::{Crossing, Lay};
use crate::meet::{outside, straight, turn, OUTSIDE};
use crate::piece::turns;
use crate::price::Kind;
use crate::search::Piece;
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};

/// How far a handle strays from the length a round arc would give it, as a share of it.
const HANDLE: f64 = 0.3;

/// The doubt of a direction nothing has been measured of, radians.
const ANY_ANGLE: f64 = 1.0;

/// The longest handle that is nothing special, by the distance between the ends of its cubic, and
/// how much longer is rare: of the artists' handles one in fifty is longer, one in two hundred
/// longer by that much. Without a limit a cubic could run out and back on itself any distance,
/// for it sweeps no area by that.
const REACH: (f64, f64) = (0.8, 0.25);

/// The largest half of a turn that an arc has where nothing asks for more, and the doubt of that,
/// radians.
const HALF: (f64, f64) = (0.5 * MOST, 0.1);

/// How far a joint may slide where nothing holds it, px.
const SLIDE: f64 = 2.0;

/// By how much an arc's direction may differ from its neighbour's at a smooth joint, radians: a
/// twentieth of a degree. What little pulls at it leaves far less than that.
const TANGENT: f64 = 1e-3;

/// How exactly a drawing is held to its cells and to its smooth joints.
#[derive(Clone, Copy, Debug)]
struct Grip {
    /// The doubt of every cell besides its own, px².
    area: f64,
    /// By how much an arc's direction may differ from its neighbour's at a smooth joint, radians.
    tangent: f64,
}

/// From a rough start a drawing is first held loosely, so that all of it can move at once.
const GRIPS: [Grip; 3] = [
    Grip {
        area: 0.3,
        tangent: 0.1,
    },
    Grip {
        area: 0.05,
        tangent: 0.01,
    },
    Grip {
        area: 0.0,
        tangent: TANGENT,
    },
];

/// A joint of the drawing.
#[derive(Clone, Copy, Debug)]
struct Node {
    at: Point,
    smooth: bool,
    /// The direction there, if it is smooth and both sides are curves.
    angle: f64,
    /// Whether that is an axis, and stays one.
    level: bool,
    /// Which of its coordinates are given.
    fixed: [bool; 2],
    /// Where the search put it, for a joint that nothing holds, or where it was measured.
    home: Point,
    /// How far from there it may be, px, by coordinate.
    range: [f64; 2],
    /// The pixels a corner lies in: the least and the most of its `x`, and of its `y`.
    pixels: Option<[f64; 4]>,
    /// The direction an open outline is to have here, at one of its ends, radians.
    along: Option<f64>,
}

/// A handle: its length along a direction something else sets, or a vector of its own.
#[derive(Clone, Copy, Debug)]
enum Handle {
    /// Along the direction of a smooth joint.
    Along(f64),
    /// Free, at a corner.
    Free(Vec2),
}

/// What a piece has besides its two ends.
#[derive(Clone, Copy, Debug)]
enum Body {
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
    nodes: Vec<Node>,
    pieces: Vec<Body>,
    closed: bool,
}

/// How a point or a direction answers to the unknowns: which, and by how much.
type Lever = Vec<(usize, Vec2)>;

/// Where each unknown is kept.
struct Places {
    /// The two coordinates of every joint; the ends of a level line share one.
    at: Vec<[Option<usize>; 2]>,
    angle: Vec<Option<usize>>,
    /// What each piece has of its own: an arc its turn, a cubic its handles.
    own: Vec<[Option<usize>; 2]>,
    count: usize,
}

const X: Vec2 = Vec2 { x: 1.0, y: 0.0 };
const Y: Vec2 = Vec2 { x: 0.0, y: 1.0 };

fn scale(v: Vec2, s: f64) -> Vec2 {
    Vec2 {
        x: v.x * s,
        y: v.y * s,
    }
}

fn unit(v: Vec2) -> (Vec2, f64) {
    let l = v.norm().max(1e-9);
    (scale(v, 1.0 / l), l)
}

/// `v` turned by a right angle to the left.
fn left(v: Vec2) -> Vec2 {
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
    /// A drawing of pieces that meet ([`crate::hang`]).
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
                let (d1, _) = unit(before[3] - before[2]);
                let (d2, _) = unit(after[1] - after[0]);
                let angle = (d1.y + d2.y).det_atan2(d1.x + d2.x);
                let level = is_smooth(j) && j < n && found[j].level && !found[j].kind.is_line();
                let between = |p: &Piece, q: &Piece| {
                    let lap = if q.a < p.b { cells.n } else { 0 };
                    cells.pixels(p.b, q.a + lap)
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
                        Body::Round(half, half, bulge(p[0].dist(p[3]), 2.0 * half))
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

    pub fn shaken(&self, far: f64, seed: &mut u64) -> Self {
        let mut r = || {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 33) as f64 / (1u64 << 31) as f64 * 2.0 - 1.0) * far
        };
        let mut out = self.clone();
        for n in &mut out.nodes {
            if n.fixed == [false; 2] {
                n.at.x += r();
                n.at.y += r();
            }
            if !n.level {
                n.angle += r();
            }
        }
        for b in &mut out.pieces {
            match b {
                Body::Line(_) => {}
                Body::Round(h, ..) => *h += r(),
                Body::Cubic(h) => {
                    for h in h {
                        match h {
                            Handle::Along(l) => *l *= 1.0 + r(),
                            Handle::Free(v) => {
                                let l = v.norm();
                                v.x += l * r();
                                v.y += l * r();
                            }
                        }
                    }
                }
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
    fn keep_level(&mut self) {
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

    fn next(&self, j: usize) -> usize {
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
    fn runs(&self, k: usize, end: bool, p: &Places) -> (Vec2, Lever) {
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
    fn heads(&self, k: usize, end: bool, p: &Places) -> (f64, Vec<(usize, f64)>) {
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

    /// Which piece sets the direction at a smooth joint, and at which of its ends: a line, or
    /// failing that an arc, unless it is an axis.
    fn leader(&self, j: usize) -> Option<(usize, bool)> {
        let sides = [
            self.piece_before(j).map(|k| (k, true)),
            self.piece_after(j).map(|k| (k, false)),
        ];
        let line = sides.iter().flatten().find(|(k, _)| self.is_line(*k));
        let round = sides
            .iter()
            .flatten()
            .find(|(k, _)| matches!(self.pieces[*k], Body::Round(..)));
        line.or(if self.nodes[j].level { None } else { round })
            .copied()
    }

    /// The direction at a smooth joint, and how it answers to the unknowns.
    fn direction(&self, j: usize, p: &Places) -> (Vec2, Lever) {
        if let Some((k, end)) = self.leader(j) {
            return self.runs(k, end, p);
        }
        let (s, c) = self.nodes[j].angle.det_sin_cos();
        let d = Vec2 { x: c, y: s };
        (d, p.angle[j].map(|i| (i, left(d))).into_iter().collect())
    }

    fn places(&self) -> Places {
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
    fn parts(&self, k: usize, p: &Places) -> Vec<([Point; 4], [Lever; 4])> {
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

    fn moved(&self, p: &Places, step: &[f64], s: f64) -> Self {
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

    /// The first of the cubics that draw each piece.
    fn firsts(&self) -> Vec<usize> {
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
    fn on_parts(&self, crossings: &[Crossing]) -> Vec<Crossing> {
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

/// One equation: the unknowns it speaks of, how it answers to each, how far off it is, and its
/// weight.
struct Row {
    of: Vec<(usize, f64)>,
    off: f64,
    weight: f64,
}

/// What a drawing pays.
#[derive(Clone, Debug)]
pub struct Paid {
    /// In all, in nats: for the areas it gets wrong and for being unlike what is expected.
    pub cost: f64,
    /// By how much it gets the area of each cell wrong, px².
    pub off: Vec<f64>,
    /// Where it passes each cut.
    pub crossings: Vec<Crossing>,
    /// The two ends of an open outline.
    pub ends: Option<[Loose; 2]>,
    /// What each cell costs, nats.
    pub each: Vec<f64>,
}

/// An end of an open outline: the direction it has there, radians, and the covariance of its `x`,
/// its `y` (px) and that direction.
#[derive(Clone, Copy, Debug)]
pub struct Loose {
    /// The direction.
    pub angle: f64,
    /// The covariance.
    pub spread: [[f64; 3]; 3],
}

/// What an end of an open outline is held to: a place, and a direction, radians.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hold {
    /// The place.
    pub at: Option<Point>,
    /// The direction.
    pub along: Option<f64>,
}

/// How exactly an end keeps to the direction it is held to, radians.
const HELD: f64 = 1e-4;

/// Solve a drawing against the cells it lies on. `crossings` is a guess of where it passes each
/// cut from `lay.first` to `lay.last`.
pub fn settle(whole: &mut Whole, cells: &Cells, lay: &Lay, crossings: &[Crossing]) -> Option<Paid> {
    let mut crossings = whole.on_parts(crossings);
    let all = (lay.first, lay.last);
    let from = std::env::var("GRIP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    if let Ok(v) = std::env::var("PASSES") {
        for a in v.split(',').map(|x| x.parse::<f64>().unwrap()) {
            let p = descend(
                whole,
                cells,
                all,
                crossings,
                &Grip {
                    area: a,
                    tangent: (0.2 * a).max(TANGENT),
                },
            )?;
            if std::env::var("INV").is_ok() {
                eprintln!("pass {a}: {:.2}", p.cost);
            }
            crossings = p.crossings;
        }
        let p = descend(whole, cells, all, crossings, &GRIPS[2]);
        if std::env::var("INV").is_ok() {
            eprintln!("pass exact: {:.2?}", p.as_ref().map(|p| p.cost));
        }
        return p;
    }
    for grip in &GRIPS[from..2] {
        crossings = descend(whole, cells, all, crossings, grip)?.crossings;
    }
    descend(whole, cells, all, crossings, &GRIPS[2])
}

/// Solve a drawing again with its two ends held.
pub fn hold(
    whole: &mut Whole,
    cells: &Cells,
    lay: &Lay,
    ends: [Hold; 2],
    crossings: Vec<Crossing>,
) -> Option<Paid> {
    let last = whole.nodes.len() - 1;
    for (j, hold) in [(0, ends[0]), (last, ends[1])] {
        let n = &mut whole.nodes[j];
        n.along = hold.along;
        if let Some(at) = hold.at {
            (n.at, n.home, n.fixed) = (at, at, [true; 2]);
        }
    }
    whole.keep_level();
    descend(whole, cells, (lay.first, lay.last), crossings, &GRIPS[2])
}

fn descend(
    whole: &mut Whole,
    cells: &Cells,
    (first, last): (usize, usize),
    mut crossings: Vec<Crossing>,
    grip: &Grip,
) -> Option<Paid> {
    let mut damp = 1e-4;
    let (mut cost, mut rows, mut places) =
        equations(whole, cells, first, last, &mut crossings, grip)?;
    let tell = |whole: &Whole, rows: &[Row], places: &Places, crossings: &[Crossing]| {
        if std::env::var("INV").is_err() {
            return;
        }
        let mut by: Vec<(f64, usize)> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| (0.5 * r.weight * r.off * r.off, i))
            .collect();
        by.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (k, first) in whole.firsts().into_iter().enumerate() {
            let parts = whole.parts(k, places);
            eprintln!(
                "      piece {k} part {first} {:?} smooth {} level {} {:?}",
                match whole.pieces[k] {
                    Body::Line(c) => format!("line {c:?}"),
                    Body::Round(h, home, b) =>
                        format!("round half {h:.3} home {home:.3} bulge {b:.4}"),
                    Body::Cubic(_) => "cubic".to_string(),
                },
                whole.nodes[k].smooth,
                whole.nodes[k].level,
                parts
                    .iter()
                    .map(|p| p.0.map(|q| format!("{:.2},{:.2}", q.x, q.y)).join(" "))
                    .collect::<Vec<_>>()
            );
        }
        for &(c, i) in by.iter().take(9) {
            if c < 1.0 {
                break;
            }
            if i < last - first {
                eprintln!("      cell {} at {:.2},{:.2}: {c:.1} off {:.3} doubt {:.4} area {:.3} crossings {:.2?} {:.2?}", first + i, cells.cuts[first + i].at.x, cells.cuts[first + i].at.y, rows[i].off, rows[i].weight.powf(-0.5), cells.area(first + i, first + i + 1), crossings[i], crossings[i + 1]);
            } else {
                eprintln!(
                    "      expectation {}: {c:.1} off {:.4} weight {:.3}",
                    i - (last - first),
                    rows[i].off,
                    rows[i].weight
                );
            }
        }
    };
    tell(whole, &rows, &places, &crossings);
    let most = std::env::var("ITER")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(25);
    for _ in 0..most {
        let mut better = None;
        for _ in 0..6 {
            let Some(factor) = Factor::new(&rows, places.count, damp) else {
                damp *= 10.0;
                continue;
            };
            let step = factor.step(&rows);
            let big = largest(whole, &places, &step);
            let mut trial = whole.moved(&places, &step, (1.0 / big).min(1.0));
            // Joints are smooth along a curved way. The step went straight on, so it is brought
            // back to that way by what costs least elsewhere.
            for _ in 0..backs() {
                let back = factor.step(&joins(&trial, &places, grip));
                let far = largest(&trial, &places, &back);
                if far > 1.0 {
                    break;
                }
                trial = trial.moved(&places, &back, 1.0);
                if far < 1e-4 {
                    break;
                }
            }
            let mut there = crossings.clone();
            let got = equations(&trial, cells, first, last, &mut there, grip);
            if std::env::var("INV").is_ok() {
                eprintln!(
                    "    cost {cost:.3} damp {damp:.1e} big {big:.2} -> {:?}",
                    got.as_ref().map(|e| e.0)
                );
            }
            if let Some(e) = got {
                if e.0 <= cost {
                    better = Some((trial, there, e));
                    damp = (damp * 0.2).max(1e-9);
                    break;
                }
            }
            damp = (damp * 8.0).max(1e-6);
        }
        let Some((trial, there, e)) = better else {
            break;
        };
        let gain = cost - e.0;
        *whole = trial;
        crossings = there;
        (cost, rows, places) = e;
        if gain < 0.005 {
            break;
        }
    }
    tell(whole, &rows, &places, &crossings);
    Some(paid(whole, cost, &rows, &places, crossings))
}

fn paid(whole: &Whole, cost: f64, rows: &[Row], places: &Places, crossings: Vec<Crossing>) -> Paid {
    let ends = (!whole.closed).then(|| {
        let last = whole.nodes.len() - 1;
        let factor = Factor::new(rows, places.count, 0.0);
        [(0, 0), (last, last - 1)].map(|(j, k)| {
            let (angle, turns) = whole.heads(k, j > 0, places);
            let [x, y] = places.at[j].map(|i| i.map_or(vec![], |i| vec![(i, 1.0)]));
            let spread = factor.as_ref().map(|f| f.spread([x, y, turns]));
            Loose {
                angle,
                spread: spread.unwrap_or([[0.0; 3]; 3]),
            }
        })
    });
    Paid {
        cost,
        off: rows
            .iter()
            .take(crossings.len() - 1)
            .map(|r| r.off)
            .collect(),
        each: rows
            .iter()
            .take(crossings.len() - 1)
            .map(|r| 0.5 * r.weight * r.off * r.off)
            .collect(),
        crossings,
        ends,
    }
}

/// What a drawing pays as it stands.
pub fn cost(whole: &Whole, cells: &Cells, lay: &Lay, crossings: &[Crossing]) -> Option<Paid> {
    let mut crossings = whole.on_parts(crossings);
    let (cost, rows, places) =
        equations(whole, cells, lay.first, lay.last, &mut crossings, &GRIPS[2])?;
    Some(paid(whole, cost, &rows, &places, crossings))
}

pub fn cost_again(whole: &Whole, cells: &Cells, lay: &Lay, crossings: &[Crossing]) -> Option<f64> {
    let mut crossings = crossings.to_vec();
    Some(equations(whole, cells, lay.first, lay.last, &mut crossings, &GRIPS[2])?.0)
}

/// The largest part of a step, against what a part may move at once.
fn largest(whole: &Whole, p: &Places, step: &[f64]) -> f64 {
    let mut big = 1e-9f64;
    for j in 0..whole.nodes.len() {
        for i in p.at[j].iter().flatten() {
            big = big.max(step[*i].abs());
        }
        if let Some(i) = p.angle[j] {
            big = big.max(step[i].abs() / 0.5);
        }
    }
    for (k, b) in whole.pieces.iter().enumerate() {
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

/// How a piece's area up to `t` answers to its four control points.
fn answers(poly: &Poly, t: f64) -> [Vec2; 4] {
    let f = poly.flux(t);
    let c = [
        [1.0, -3.0, 3.0, -1.0],
        [0.0, 3.0, -6.0, 3.0],
        [0.0, 0.0, 3.0, -3.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    c.map(|c| Vec2 {
        x: c[0] * f[0].x + c[1] * f[1].x + c[2] * f[2].x + c[3] * f[3].x,
        y: c[0] * f[0].y + c[1] * f[1].y + c[2] * f[2].y + c[3] * f[3].y,
    })
}

type Equations = (f64, Vec<Row>, Places);

fn equations(
    whole: &Whole,
    cells: &Cells,
    first: usize,
    last: usize,
    crossings: &mut [Crossing],
    grip: &Grip,
) -> Option<Equations> {
    let places = whole.places();
    let mut shapes = Vec::with_capacity(2 * whole.pieces.len());
    // How far from round the arc each belongs to may be.
    let mut out_of_round = Vec::with_capacity(2 * whole.pieces.len());
    for (k, piece) in whole.pieces.iter().enumerate() {
        shapes.extend(whole.parts(k, &places));
        out_of_round.resize(
            shapes.len(),
            match piece {
                Body::Round(_, _, bulge) => *bulge,
                _ => 0.0,
            },
        );
    }
    let n = shapes.len();
    let polys: Vec<Poly> = shapes.iter().map(|s| Poly::cubic(&s.0)).collect();
    let swept: Vec<[f64; 5]> = polys.iter().map(Poly::swept).collect();
    for (i, x) in crossings.iter_mut().enumerate() {
        let was = *x;
        *x = match locate(&polys, cells, first + i, *x, whole.closed) {
            Some(x) => x,
            None => {
                if std::env::var("INV").is_ok() {
                    let c = cells.cuts[first + i].at;
                    eprintln!(
                        "    cut {} at {:.2},{:.2} not passed, guess {:?} of {} parts",
                        first + i,
                        c.x,
                        c.y,
                        was,
                        shapes.len()
                    );
                    for s in &shapes {
                        eprintln!("      {:.2?}", s.0.map(|p| (p.x, p.y)));
                    }
                }
                return None;
            }
        };
    }
    let mut rows = Vec::with_capacity(last - first + 4 * n);
    let mut cost = 0.0;
    for i in first..last {
        let ((k0, t0), (k1, t1)) = (crossings[i - first], crossings[i + 1 - first]);
        let (p, q) = (polys[k0].at(t0), polys[k1].at(t1));
        let mut area = 0.5 * (cross(cells.cuts[i].at, p) + cross(q, cells.cuts[i + 1].at))
            - cells.area(i, i + 1);
        let mut of: Vec<(usize, f64)> = Vec::with_capacity(16);
        let mut part = |k: usize, from: f64, to: f64, way: f64| {
            area += way * (swept_to(&swept[k], to) - swept_to(&swept[k], from));
            let (a, b) = (answers(&polys[k], from), answers(&polys[k], to));
            for j in 0..4 {
                let f = Vec2 {
                    x: way * (b[j].x - a[j].x),
                    y: way * (b[j].y - a[j].y),
                };
                for &(u, v) in &shapes[k].1[j] {
                    let w = f.dot(v);
                    match of.iter_mut().find(|x| x.0 == u) {
                        Some(x) => x.1 += w,
                        None => of.push((u, w)),
                    }
                }
            }
        };
        // From one crossing to the next, the short way round: at a sharp tip that can be
        // backwards.
        let ahead = if whole.closed {
            ((k1 + n - k0) % n) as f64 + t1 - t0
        } else {
            k1 as f64 - k0 as f64 + t1 - t0
        };
        let back = whole.closed && ahead > 0.5 * n as f64 || ahead < 0.0;
        let (from, to, way) = if back {
            ((k1, t1), (k0, t0), -1.0)
        } else {
            ((k0, t0), (k1, t1), 1.0)
        };
        if from.0 == to.0 && from.1 <= to.1 {
            part(from.0, from.1, to.1, way);
        } else {
            part(from.0, from.1, 1.0, way);
            let mut k = (from.0 + 1) % n;
            let mut turns = 0;
            while k != to.0 {
                part(k, 0.0, 1.0, way);
                k = (k + 1) % n;
                turns += 1;
                if turns > 6 {
                    return None;
                }
            }
            part(to.0, 0.0, to.1, way);
        }
        let out = out_of_round[k0].max(out_of_round[k1]);
        let long = cells.cuts[i].at.dist(cells.cuts[i + 1].at);
        let doubt2 =
            cells.doubt2[i + 1] - cells.doubt2[i] + (out * long).powi(2) + grip.area * grip.area;
        let weight = 1.0 / doubt2;
        cost += 0.5 * weight * area * area;
        rows.push(Row {
            of,
            off: area,
            weight,
        });
    }
    for row in joins(whole, &places, grip) {
        cost += 0.5 * row.weight * row.off * row.off;
        rows.push(row);
    }
    expected(whole, &places, &shapes, grip, &mut rows, &mut cost);
    Some((cost, rows, places))
}

thread_local!(pub static TOLD: std::cell::RefCell<Vec<(String, f64)>> = const { std::cell::RefCell::new(Vec::new()) });

/// The arcs that have to run on into their neighbours, and an open outline's ends into what lies
/// beyond them: one equation for each.
fn joins(whole: &Whole, places: &Places, grip: &Grip) -> Vec<Row> {
    let mut rows = Vec::new();
    for (k, piece) in whole.pieces.iter().enumerate() {
        if !matches!(piece, Body::Round(..)) {
            continue;
        }
        for (j, end) in [(k, false), (whole.next(k), true)] {
            if !whole.nodes[j].smooth || whole.leader(j) == Some((k, end)) {
                continue;
            }
            // Turned from where its neighbour runs, and how that answers to each.
            let (d, by) = whole.direction(j, places);
            let (v, mut of) = whole.runs(k, end, places);
            let n = left(v);
            of.extend(by.into_iter().map(|(i, u)| (i, scale(u, -1.0))));
            rows.push(Row {
                of: of.into_iter().map(|(i, v)| (i, n.dot(v))).collect(),
                off: turn(d.y.det_atan2(d.x), v.y.det_atan2(v.x)),
                weight: 1.0 / (grip.tangent * grip.tangent),
            });
        }
    }
    for (j, n) in whole.nodes.iter().enumerate() {
        if let Some(to) = n.along {
            let end = j > 0;
            let (angle, of) = whole.heads(if end { j - 1 } else { j }, end, places);
            rows.push(Row {
                of,
                off: turn(to, angle),
                weight: 1.0 / (HELD * HELD),
            });
        }
    }
    rows
}

/// What a drawing has to keep to besides the areas and its [joins]: where no cell says, handles as of round arcs, moderate turns and joints that stay.
fn expected(
    whole: &Whole,
    places: &Places,
    shapes: &[([Point; 4], [Lever; 4])],
    grip: &Grip,
    rows: &mut Vec<Row>,
    cost: &mut f64,
) {
    TOLD.with(|t| t.borrow_mut().clear());
    let tell = std::env::var("INVX").is_ok() && grip.area == 0.0;
    let mut take = |name: &str, of: Lever, along: Vec2, off: f64, weight: f64| {
        if tell {
            TOLD.with(|t| {
                t.borrow_mut()
                    .push((name.to_string(), 0.5 * weight * off * off))
            });
        }
        let mut row: Vec<(usize, f64)> = Vec::with_capacity(of.len());
        for (u, v) in of {
            let w = along.dot(v);
            match row.iter_mut().find(|x| x.0 == u) {
                Some(x) => x.1 += w,
                None => row.push((u, w)),
            }
        }
        *cost += 0.5 * weight * off * off;
        rows.push(Row {
            of: row,
            off,
            weight,
        });
    };
    for (k, first) in whole.firsts().into_iter().enumerate() {
        let (p, lever) = &shapes[first];
        match whole.pieces[k] {
            Body::Line(_) => continue,
            Body::Round(half, home, _) => {
                if let Some(i) = places.own[k][0] {
                    take(
                        "home",
                        vec![(i, X)],
                        X,
                        half - home,
                        1.0 / (ANY_ANGLE * ANY_ANGLE),
                    );
                    let over = half.abs() - HALF.0;
                    if over > 0.0 {
                        take(
                            "half",
                            vec![(i, X)],
                            X,
                            over * half.signum(),
                            1.0 / (HALF.1 * HALF.1),
                        );
                    }
                }
                continue;
            }
            Body::Cubic(_) => {}
        }
        let (e, c) = unit(p[3] - p[0]);
        for (h, near, end) in [(p[1] - p[0], 0, 1), (p[3] - p[2], 2, 3)] {
            let l = h.norm().max(1e-6);
            let along = Vec2 {
                x: 1.5 * (h.x / l + e.x) / (c * HANDLE),
                y: 1.5 * (h.y / l + e.y) / (c * HANDLE),
            };
            // Of a handle that is next to nothing the direction does not matter.
            let across = (10.0 * l / c).min(1.0) / ANY_ANGLE;
            let off = scale(left(h), across / (l * l));
            let angle = turn(e.y.det_atan2(e.x), h.y.det_atan2(h.x));
            let far = scale(h, 1.0 / (l * c * REACH.1));
            for (name, d, r) in [
                ("along", along, (1.5 * (l + h.dot(e)) / c - 1.0) / HANDLE),
                ("across", off, angle * across),
                ("reach", far, (l / c - REACH.0).max(0.0) / REACH.1),
            ] {
                if r == 0.0 {
                    continue;
                }
                let mut of = Lever::new();
                for (point, s) in [(end, 1.0), (near, -1.0)] {
                    of.extend(lever[point].iter().map(|&(u, v)| (u, scale(v, s))));
                }
                take(name, of, d, r, 1.0);
            }
        }
    }
    for (j, n) in whole.nodes.iter().enumerate() {
        let d = n.at - n.home;
        for ((i, d), range) in places.at[j].into_iter().zip([d.x, d.y]).zip(n.range) {
            if let Some(i) = i {
                take(
                    if n.range == [SLIDE; 2] {
                        "slide"
                    } else {
                        "end"
                    },
                    vec![(i, X)],
                    X,
                    d,
                    1.0 / (range * range).max(1e-12),
                );
            }
        }
        let Some(b) = &n.pixels else { continue };
        let d = outside(b, n.at);
        for (i, d) in places.at[j].into_iter().zip([d.x, d.y]) {
            if let Some(i) = i.filter(|_| d != 0.0) {
                take("pixels", vec![(i, X)], X, d, 1.0 / (OUTSIDE * OUTSIDE));
            }
        }
    }
}

/// Where the drawing passes a cut, looked for from a guess: on that piece or, near a joint, on the
/// neighbour, whichever passes closer. A drawing that turns back or ends before the cut, and passes
/// the line it lies on only elsewhere, is taken to pass it where it comes closest.
fn locate(
    polys: &[Poly],
    cells: &Cells,
    i: usize,
    guess: Crossing,
    closed: bool,
) -> Option<Crossing> {
    let cut = &cells.cuts[i];
    let n = polys.len();
    let off = |x: Crossing| polys[x.0].at(x.1).dist(cut.at);
    let on = |k: usize, t: f64| {
        polys[k]
            .meet(cut, t)
            .filter(|u| (0.0..=1.0).contains(u))
            .map(|u| (k, u))
    };
    let (k, t) = guess;
    let here = on(k, t);
    if let Some(x) = here {
        let end = if x.1 < 0.5 { 0.0 } else { 1.0 };
        if off(x) < NEAR && polys[k].at(end).dist(cut.at) > 3.0 {
            return Some(x);
        }
    }
    let before = (closed || k > 0).then(|| (k + n - 1) % n);
    let after = (closed || k + 1 < n).then(|| (k + 1) % n);
    let nearest = |x: Crossing, y: Crossing| if off(y) < off(x) { y } else { x };
    let passed = [
        here,
        before.and_then(|k| on(k, 1.0)),
        after.and_then(|k| on(k, 0.0)),
    ];
    let passed = passed.into_iter().flatten().reduce(nearest);
    if passed.is_some_and(|x| off(x) < NEAR) {
        return passed;
    }
    let steps = 16;
    let closest = [Some(k), before, after]
        .into_iter()
        .flatten()
        .flat_map(|k| (0..=steps).map(move |s| (k, f64::from(s) / f64::from(steps))))
        .reduce(nearest)?;
    let closest = (closest.0, polys[closest.0].closest(cut.at, closest.1));
    let far = off(closest);
    passed
        .filter(|&x| off(x) <= 2.0 * far + NEAR)
        .or(Some(closest))
        .filter(|&x| off(x) < ASTRAY)
}

/// How near to a cut a crossing has to be for no other to be looked for, px.
const NEAR: f64 = 0.3;

/// How far from the outline a drawing may be for the two still to be held against each other, px.
const ASTRAY: f64 = 6.0;

fn backs() -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("BACKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3)
    })
}

/// The normal equations by Cholesky's method, keeping to the envelope of their matrix.
struct Factor {
    /// The first column of each row that is not nothing.
    from: Vec<usize>,
    rows: Vec<Vec<f64>>,
}

impl Factor {
    /// Nothing, if they do not say what each unknown is.
    fn new(rows: &[Row], n: usize, damp: f64) -> Option<Self> {
        let mut from: Vec<usize> = (0..n).collect();
        for r in rows {
            let Some(least) = r.of.iter().map(|x| x.0).min() else {
                continue;
            };
            for &(i, _) in &r.of {
                from[i] = from[i].min(least);
            }
        }
        let mut a: Vec<Vec<f64>> = (0..n).map(|i| vec![0.0; i - from[i] + 1]).collect();
        for r in rows {
            for &(i, v) in &r.of {
                let w = v * r.weight;
                for &(j, u) in &r.of {
                    if j <= i {
                        a[i][j - from[i]] += w * u;
                    }
                }
            }
        }
        for i in 0..n {
            let d = a[i].last_mut()?;
            *d += damp * *d + 1e-9;
        }
        for i in 0..n {
            let (head, tail) = a.split_at_mut(i);
            let row = &mut tail[0];
            for j in from[i]..i {
                let lo = from[i].max(from[j]);
                let mut s = row[j - from[i]];
                for k in lo..j {
                    s -= row[k - from[i]] * head[j][k - from[j]];
                }
                row[j - from[i]] = s / head[j][j - from[j]];
            }
            let d = i - from[i];
            let s = row[d] - row[..d].iter().map(|x| x * x).sum::<f64>();
            if s <= 0.0 {
                return None;
            }
            row[d] = s.sqrt();
        }
        Some(Self { from, rows: a })
    }

    /// The step that meets these equations, by what the ones factored say of its price.
    fn step(&self, rows: &[Row]) -> Vec<f64> {
        let mut g = vec![0.0; self.rows.len()];
        for r in rows {
            for &(i, v) in &r.of {
                g[i] += v * r.weight * r.off;
            }
        }
        self.solve(&mut g);
        g
    }

    /// The covariance of three sums of the unknowns.
    fn spread(&self, of: [Vec<(usize, f64)>; 3]) -> [[f64; 3]; 3] {
        let half = of.clone().map(|of| {
            let mut e = vec![0.0; self.rows.len()];
            of.iter().for_each(|&(i, w)| e[i] += w);
            self.solve(&mut e);
            e
        });
        let mut out = [[0.0; 3]; 3];
        for (a, half) in half.iter().enumerate() {
            for (b, of) in of.iter().enumerate() {
                out[a][b] = of.iter().map(|&(i, w)| w * half[i]).sum();
            }
        }
        out
    }

    /// What the unknowns are for this right-hand side, in its place.
    fn solve(&self, g: &mut [f64]) {
        let (from, a) = (&self.from, &self.rows);
        for i in 0..g.len() {
            let mut s = g[i];
            for k in from[i]..i {
                s -= a[i][k - from[i]] * g[k];
            }
            g[i] = s / a[i][i - from[i]];
        }
        for i in (0..g.len()).rev() {
            g[i] /= a[i][i - from[i]];
            let x = g[i];
            for k in from[i]..i {
                g[k] -= a[i][k - from[i]] * x;
            }
        }
    }
}
