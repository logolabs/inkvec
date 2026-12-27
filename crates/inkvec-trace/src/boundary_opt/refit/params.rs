//! The numbers a fitted drawing is made of, as the unknowns of the refit.
//!
//! The refit must not change *what* the fit decided, only where it sits: every line stays a
//! line, a join that was smooth stays smooth, a horizontal stays horizontal. So those
//! properties are not asked for by a penalty; the unknowns are chosen so that they cannot
//! be broken:
//!
//! * **Vertices** are shared: a junction is one pair of unknowns however many boundaries
//!   meet there, so no seam can open. The two ends of an exactly horizontal line share one
//!   `y`, those of a vertical one one `x`, and a coordinate on the image frame is a constant.
//! * **Handles** of a cubic are stored relative to their vertex. At a smooth join of two
//!   cubics both handles share one angle and keep two lengths (one, where the fit had made
//!   them equal, which is what `S` writes); at a smooth join with a line the handle runs
//!   along the line, wherever that goes; a handle that is exactly horizontal or vertical
//!   keeps its direction. Every other handle is free.
//! * **Arcs** are stored as the bulge `b = tan(δ/4)` of the sweep `δ`, plus the axis ratio
//!   and tilt of an elliptical one. A radius would be singular at a half turn (`dr/dδ = 0`);
//!   the bulge is smooth through it, and the flags of the SVG arc follow from it. A run of
//!   arcs on one ellipse, as the fitter splits a long arc, is one arc here.
//! * **Primitives** are their own numbers: `cx cy r`, and so on.
//!
//! With `h` half the chord of an arc from `P` to `Q`, `M` its middle, `S = sin(δ/2)`,
//! `C = cos(δ/2)` and `K` the quarter turn of the ellipse
//! (`K = R(φ)·[[0, −1/ρ], [ρ, 0]]·R(φ)ᵀ`, `ρ = ry/rx`), the point at `τ` from the middle of
//! the sweep is
//!
//! `X = M + (sin τ / S)·h − ((cos τ − C)/S)·K·h`,
//!
//! linear in `P` and `Q`, which is where the exact derivatives below come from.

use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};
use inkvec_fit::curves::{arc_ellipse_center, Segment};
use inkvec_fit::primitives::{primitive_outline, PrimitiveFit, PrimitiveKind};
use inkvec_fit::FittedPath;

use super::sample::{self, PrimCuts};
use crate::planar::PlanarMap;

/// Turn (radians) up to which a join counts as exactly smooth.
const SMOOTH: f64 = 1e-4;
/// Length (px) below which a handle is taken to sit on its vertex.
const STUCK: f64 = 1e-6;
/// Component (px) below which a handle's direction counts as exactly along an axis.
const AXIS: f64 = 1e-6;
/// Difference (px) up to which two handle lengths are one number (`fmt_fitted`'s `S` test).
const EQUAL: f64 = 5e-4;
/// Difference (px) up to which a line's ends share a coordinate: the two are written as the
/// same number at two decimals, or nearly.
const LEVEL: f64 = 0.005;

/// The smallest half width a circle, an ellipse or a rectangle may be moved to, px. Where the
/// pixels ask for less than nothing (paper lighter than its fill beside a thin shape), a side
/// would otherwise pass the one opposite.
const THINNEST: f64 = 0.05;

/// A number that is either held or an unknown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Num {
    Fixed(f64),
    Var(u32),
}

impl Num {
    #[inline]
    fn at(self, x: &[f64]) -> f64 {
        match self {
            Num::Fixed(v) => v,
            Num::Var(i) => x[i as usize],
        }
    }
}

type Vertex = [Num; 2];

#[inline]
fn at(v: Vertex, x: &[f64]) -> Point {
    Point::new(v[0].at(x), v[1].at(x))
}

/// The direction of a handle.
#[derive(Clone, Copy, Debug)]
enum Dir {
    /// Held.
    Fixed(f64, f64),
    /// `(cos θ, sin θ)` of an unknown.
    Angle(u32),
    /// From the first vertex towards the second.
    Along(Vertex, Vertex),
}

/// A cubic's inner control point, relative to the vertex it belongs to.
#[derive(Clone, Copy, Debug)]
enum Handle {
    /// On the vertex.
    Stuck,
    /// Anywhere: its offset.
    Free(u32, u32),
    /// `sign · length` along a direction.
    Polar { dir: Dir, sign: f64, len: u32 },
}

/// An unknown's derivative entry: `(unknown, dx, dy)`.
pub(super) type Entry = (u32, f64, f64);

/// Add an entry to a row, merging it with one of the same unknown after `from`.
fn push(row: &mut Vec<Entry>, from: usize, i: u32, dx: f64, dy: f64) {
    if let Some(e) = row[from..].iter_mut().find(|e| e.0 == i) {
        e.1 += dx;
        e.2 += dy;
    } else {
        row.push((i, dx, dy));
    }
}

fn push_vertex(row: &mut Vec<Entry>, from: usize, v: Vertex, w: f64) {
    if let Num::Var(i) = v[0] {
        push(row, from, i, w, 0.0);
    }
    if let Num::Var(i) = v[1] {
        push(row, from, i, 0.0, w);
    }
}

impl Dir {
    fn at(self, x: &[f64]) -> Vec2 {
        match self {
            Dir::Fixed(ux, uy) => Vec2 { x: ux, y: uy },
            Dir::Angle(i) => {
                let (s, c) = x[i as usize].det_sin_cos();
                Vec2 { x: c, y: s }
            }
            Dir::Along(a, b) => {
                let d = at(b, x) - at(a, x);
                let n = d.norm();
                if n > 1e-12 {
                    Vec2 {
                        x: d.x / n,
                        y: d.y / n,
                    }
                } else {
                    Vec2 { x: 0.0, y: 0.0 }
                }
            }
        }
    }
}

impl Handle {
    fn offset(self, x: &[f64]) -> Vec2 {
        match self {
            Handle::Stuck => Vec2 { x: 0.0, y: 0.0 },
            Handle::Free(i, j) => Vec2 {
                x: x[i as usize],
                y: x[j as usize],
            },
            Handle::Polar { dir, sign, len } => {
                let (u, a) = (dir.at(x), sign * x[len as usize]);
                Vec2 {
                    x: a * u.x,
                    y: a * u.y,
                }
            }
        }
    }

    /// Add `w` times the derivative of the offset to `row`.
    fn push(self, x: &[f64], w: f64, row: &mut Vec<Entry>, from: usize) {
        match self {
            Handle::Stuck => {}
            Handle::Free(i, j) => {
                push(row, from, i, w, 0.0);
                push(row, from, j, 0.0, w);
            }
            Handle::Polar { dir, sign, len } => {
                let (u, a) = (dir.at(x), sign * x[len as usize]);
                push(row, from, len, w * sign * u.x, w * sign * u.y);
                match dir {
                    Dir::Fixed(..) => {}
                    Dir::Angle(i) => push(row, from, i, -w * a * u.y, w * a * u.x),
                    Dir::Along(p, q) => {
                        // d(d/|d|) = (I − u·uᵀ)/|d| · dd.
                        let n = (at(q, x) - at(p, x)).norm();
                        if n <= 1e-12 {
                            return;
                        }
                        let k = w * a / n;
                        let (xx, xy, yy) = (1.0 - u.x * u.x, -u.x * u.y, 1.0 - u.y * u.y);
                        for (v, s) in [(q, k), (p, -k)] {
                            if let Num::Var(i) = v[0] {
                                push(row, from, i, s * xx, s * xy);
                            }
                            if let Num::Var(i) = v[1] {
                                push(row, from, i, s * xy, s * yy);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// One piece of an edge's curve between two of its vertices.
#[derive(Clone, Debug)]
enum Geo {
    Line,
    Cubic(Handle, Handle),
    /// A run of arcs on one ellipse: the bulge of the whole sweep, the axis ratio and tilt,
    /// and for each arc of the run the share of the sweep it ends at.
    Arc {
        bulge: u32,
        ratio: Num,
        tilt: Num,
        ends: Vec<f64>,
    },
}

/// One edge in terms of the unknowns.
#[derive(Clone, Debug)]
enum Shape {
    /// Not moved: written back as it was.
    Held,
    /// `verts[i]` to `verts[i + 1]` by `geos[i]`; the last vertex of a closed one is its
    /// first.
    Path { verts: Vec<Vertex>, geos: Vec<Geo> },
    /// A primitive, its numbers, and whether the boundary runs round it in increasing angle.
    Prim {
        nums: [Num; 5],
        forward: bool,
        cuts: PrimCuts,
    },
}

/// A join that is nearly smooth but not held so (one with an arc, whose direction is its
/// own): its turn is priced as the fit prices it, so the pixels cannot buy a visible kink.
#[derive(Clone, Copy, Debug)]
pub(super) struct Join {
    pub edge: u32,
    /// The pieces before and after it.
    pieces: (u32, u32),
}

/// A leg of a boundary's control polygon: a line or an arc's chord from end to end, or one
/// of a cubic's three. Its change is priced by its own length: `λ` nats, what a number
/// costs, for a change as long as the leg.
///
/// Where a piece is a pixel long or less the pixels hardly say which way it points, and
/// without a price they turn it round for the last bit of their noise: its two ends slide
/// past each other and the outline doubles back on itself. A long leg is as free as before.
#[derive(Clone, Copy, Debug)]
pub(super) struct Leg {
    pub edge: u32,
    piece: u32,
    from: Tip,
    to: Tip,
    was: Vec2,
}

/// A vertex of a piece's control polygon.
#[derive(Clone, Copy, Debug)]
enum Tip {
    Start,
    /// A cubic's first and second inner control points.
    First,
    Second,
    End,
}

/// The drawing as a vector of unknowns.
pub(super) struct Params<'a> {
    fitted: &'a [FittedPath],
    prims: &'a [Option<PrimitiveFit>],
    shapes: Vec<Shape>,
    pub counts: Vec<Vec<u32>>,
    /// The unknowns' starting values.
    pub start: Vec<f64>,
    /// How far (px) a unit of each unknown moves the drawing, roughly.
    pub scale: Vec<f64>,
    /// Each edge's unknowns.
    pub of_edge: Vec<Vec<u32>>,
    pub joins: Vec<Join>,
    pub legs: Vec<Leg>,
}

/// The quarter turn `K` of an ellipse with axis ratio `rho` and tilt `phi`, row by row, and
/// its derivatives by the two.
fn quarter(rho: f64, phi: f64) -> [[f64; 4]; 3] {
    let (s, c) = phi.det_sin_cos();
    // R·[[0, a], [b, 0]]·Rᵀ.
    let turn = |a: f64, b: f64| {
        [
            -s * c * (a + b),
            c * c * a - s * s * b,
            c * c * b - s * s * a,
            s * c * (a + b),
        ]
    };
    let k = turn(-1.0 / rho, rho);
    let dr = turn(1.0 / (rho * rho), 1.0);
    // dK/dφ = J·K − K·J.
    let dp = [-k[2] - k[1], -k[3] + k[0], k[0] - k[3], k[1] + k[2]];
    [k, dr, dp]
}

#[inline]
fn mul(m: &[f64; 4], v: Vec2) -> Vec2 {
    Vec2 {
        x: m[0] * v.x + m[1] * v.y,
        y: m[2] * v.x + m[3] * v.y,
    }
}

/// An arc run's ellipse as SVG numbers: `(rx, ry, δ)`.
fn arc_radii(p: Point, q: Point, bulge: f64, rho: f64, phi: f64) -> (f64, f64, f64) {
    let delta = 4.0 * bulge.det_atan();
    let (s, c) = phi.det_sin_cos();
    let (hx, hy) = (0.5 * (q.x - p.x), 0.5 * (q.y - p.y));
    let (u, v) = (c * hx + s * hy, (c * hy - s * hx) / rho);
    let r = u.det_hypot(v) / (0.5 * delta).det_sin().abs();
    (r, r * rho, delta)
}

/// The vertex at share `s` of an arc run whose radius is grown by `1 + grow·δ²`, and the
/// coefficients that make it: `X = M + α·h + β·K·h`, with `(α, β, dα/dδ, dβ/dδ)`.
fn arc_coeffs(delta: f64, s: f64, grow: f64) -> [f64; 4] {
    let (sh, ch) = (0.5 * delta).det_sin_cos();
    let tau = delta * (s - 0.5);
    let (st, ct) = tau.det_sin_cos();
    let (g, dg) = (1.0 + grow * delta * delta, 2.0 * grow * delta);
    let e = s - 0.5;
    let (na, dna) = (g * st, dg * st + g * e * ct);
    let (nb, dnb) = (ch - g * ct, -0.5 * sh - dg * ct + g * e * st);
    [
        na / sh,
        nb / sh,
        (dna - 0.5 * na * ch / sh) / sh,
        (dnb - 0.5 * nb * ch / sh) / sh,
    ]
}

/// Union-find over the coordinates of the path vertices, with the frame's held.
struct Coords {
    parent: Vec<u32>,
    value: Vec<f64>,
    held: Vec<bool>,
}

impl Coords {
    fn find(&mut self, mut i: u32) -> u32 {
        while self.parent[i as usize] != i {
            let up = self.parent[self.parent[i as usize] as usize];
            self.parent[i as usize] = up;
            i = up;
        }
        i
    }

    /// Make two coordinates one, unless both are held.
    fn union(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        if a == b || (self.held[a as usize] && self.held[b as usize]) {
            return;
        }
        let (keep, drop) = if self.held[b as usize] || (!self.held[a as usize] && b < a) {
            (b, a)
        } else {
            (a, b)
        };
        self.parent[drop as usize] = keep;
    }
}

/// Collects the unknowns.
#[derive(Default)]
struct Builder {
    start: Vec<f64>,
    scale: Vec<f64>,
}

impl Builder {
    fn add(&mut self, value: f64, scale: f64) -> u32 {
        self.start.push(value);
        self.scale.push(scale);
        (self.start.len() - 1) as u32
    }
}

/// A path's pieces with runs of arcs on one ellipse joined: the first and one-past-last
/// segment of each.
fn arc_runs(path: &FittedPath) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut p = path.start;
    let mut open: Option<(f64, f64, f64, bool, Point, f64)> = None;
    for (i, s) in path.segments.iter().enumerate() {
        let mut next = None;
        if let Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } = *s
        {
            let f = arc_ellipse_center(p, rx, ry, phi, large_arc, sweep, end);
            let mut turn = f.delta;
            if let Some((orx, ory, ophi, osweep, oc, sum)) = open {
                let same = rx == orx && ry == ory && phi == ophi && sweep == osweep;
                if same
                    && sum != 0.0
                    && turn != 0.0
                    && oc.dist(f.c) < 1e-3 * rx.max(ry).max(1.0)
                    && (sum + turn).abs() < 5.5
                {
                    turn += sum;
                    out.last_mut().expect("a run is open").1 = i + 1;
                    open = Some((rx, ry, phi, sweep, oc, turn));
                    p = end;
                    continue;
                }
            }
            next = Some((rx, ry, phi, sweep, f.c, turn));
        }
        out.push((i, i + 1));
        open = next;
        p = s.end();
    }
    out
}

/// Whether an edge borders the outside of the image.
fn on_frame(map: &PlanarMap, k: usize) -> bool {
    map.edges[k].left == super::super::band::OUT || map.edges[k].right == super::super::band::OUT
}

impl<'a> Params<'a> {
    /// The unknowns of `fitted` and `prims`, edge by edge over `map`.
    pub(super) fn new(
        map: &PlanarMap,
        fitted: &'a [FittedPath],
        prims: &'a [Option<PrimitiveFit>],
    ) -> Params<'a> {
        let ne = map.edges.len();
        let counts: Vec<Vec<u32>> = fitted.iter().map(sample::counts).collect();
        let runs: Vec<Vec<(usize, usize)>> = fitted.iter().map(arc_runs).collect();
        // The vertices: one per junction node, one per inner end of a piece.
        let mut pos: Vec<Point> = Vec::new();
        let mut held: Vec<bool> = Vec::new();
        let mut node: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        let mut ids: Vec<Vec<u32>> = Vec::with_capacity(ne);
        for k in 0..ne {
            let (e, path) = (&map.edges[k], &fitted[k]);
            if prims[k].is_some() && e.closed {
                ids.push(Vec::new());
                continue;
            }
            let ends: Vec<Point> = std::iter::once(path.start)
                .chain(runs[k].iter().map(|r| path.segments[r.1 - 1].end()))
                .collect();
            let stuck = path.segments.is_empty() || (e.closed && ends.len() < 2);
            let last = ends.len() - 1;
            let mut row = Vec::with_capacity(ends.len());
            for (i, &p) in ends.iter().enumerate() {
                let key = if e.closed {
                    None
                } else if i == 0 {
                    Some(e.start_node)
                } else if i == last {
                    Some(e.end_node)
                } else {
                    None
                };
                let fresh = |pos: &mut Vec<Point>, held: &mut Vec<bool>| {
                    pos.push(p);
                    held.push(stuck);
                    (pos.len() - 1) as u32
                };
                let id = match key {
                    Some(n) => match node.get(&n) {
                        Some(&id) => {
                            // Two fits that end apart at one node cannot share an unknown.
                            let apart = pos[id as usize].dist(p) > 1e-6;
                            held[id as usize] |= stuck || apart;
                            id
                        }
                        None => {
                            let id = fresh(&mut pos, &mut held);
                            node.insert(n, id);
                            id
                        }
                    },
                    None if e.closed && i == last && last > 0 => row[0],
                    None => fresh(&mut pos, &mut held),
                };
                row.push(id);
            }
            ids.push(row);
        }
        let coords = Self::coordinates(map, fitted, &runs, &ids, &pos, &held);
        let (nums, mut b) = coords;
        let through = through(map, fitted, prims, &nums, &ids, &mut b);
        let mut out = Params {
            fitted,
            prims,
            shapes: Vec::with_capacity(ne),
            counts,
            start: Vec::new(),
            scale: Vec::new(),
            of_edge: Vec::with_capacity(ne),
            joins: Vec::new(),
            legs: Vec::new(),
        };
        for k in 0..ne {
            let shape = if let (Some(pf), true) = (&prims[k], map.edges[k].closed) {
                if on_frame(map, k) {
                    Shape::Held
                } else {
                    prim_shape(&fitted[k], &pf.kind, &mut b)
                }
            } else if fitted[k].segments.is_empty() {
                Shape::Held
            } else {
                let verts: Vec<Vertex> = ids[k].iter().map(|&i| nums[i as usize]).collect();
                path_shape(&fitted[k], &runs[k], verts, through[k], &mut b)
            };
            out.shapes.push(shape);
        }
        out.start = b.start;
        out.scale = b.scale;
        for k in 0..ne {
            let mut row: Vec<Entry> = Vec::new();
            let (mut p, mut sink) = (Vec::new(), Vec::new());
            out.linear(k, &out.start, &mut p, &mut row, &mut sink);
            let mut used: Vec<u32> = row.iter().map(|e| e.0).collect();
            used.sort_unstable();
            used.dedup();
            out.of_edge.push(used);
            out.find_priced(k);
        }
        out
    }

    /// Turn the vertices' coordinates into numbers: the two ends of a level line share one,
    /// and the frame's are held.
    fn coordinates(
        map: &PlanarMap,
        fitted: &[FittedPath],
        runs: &[Vec<(usize, usize)>],
        ids: &[Vec<u32>],
        pos: &[Point],
        held: &[bool],
    ) -> (Vec<Vertex>, Builder) {
        let n = pos.len();
        let mut c = Coords {
            parent: (0..2 * n as u32).collect(),
            value: pos.iter().flat_map(|p| [p.x, p.y]).collect(),
            held: held.iter().flat_map(|&h| [h, h]).collect(),
        };
        let lines = [
            [-0.5, map.width as f64 - 0.5],
            [-0.5, map.height as f64 - 0.5],
        ];
        for (k, row) in ids.iter().enumerate() {
            if !on_frame(map, k) {
                continue;
            }
            for &v in row {
                for (a, line) in lines.iter().enumerate() {
                    let i = 2 * v as usize + a;
                    if line.iter().any(|l| (c.value[i] - l).abs() < 1e-3) {
                        c.held[i] = true;
                    }
                }
            }
        }
        for (k, row) in ids.iter().enumerate() {
            if row.is_empty() {
                continue;
            }
            for (q, &(i, _)) in runs[k].iter().enumerate() {
                if !matches!(fitted[k].segments[i], Segment::Line(_)) {
                    continue;
                }
                let (a, b) = (row[q], row[q + 1]);
                for axis in 0..2u32 {
                    let (i, j) = (2 * a + axis, 2 * b + axis);
                    if (c.value[i as usize] - c.value[j as usize]).abs() < LEVEL {
                        c.union(i, j);
                    }
                }
            }
        }
        let mut b = Builder::default();
        let mut of_root: Vec<Option<Num>> = vec![None; 2 * n];
        let mut out = Vec::with_capacity(n);
        for v in 0..n as u32 {
            let mut one = |axis: u32| {
                let r = c.find(2 * v + axis) as usize;
                *of_root[r].get_or_insert_with(|| {
                    if c.held[r] {
                        Num::Fixed(c.value[r])
                    } else {
                        Num::Var(b.add(c.value[r], 1.0))
                    }
                })
            };
            out.push([one(0), one(1)]);
        }
        (out, b)
    }

    /// Record what of edge `k` has a price: its nearly smooth joins ([`Join`]) and its
    /// legs ([`Leg`]).
    fn find_priced(&mut self, k: usize) {
        let Shape::Path { verts, geos } = &self.shapes[k] else {
            return;
        };
        let n = geos.len();
        let closed = self.fitted[k].closed && verts[0] == verts[n];
        let (mut joins, mut legs) = (Vec::new(), Vec::new());
        for (q, g) in geos.iter().enumerate() {
            let p = (q + n - 1) % n;
            let lines = matches!((&geos[p], g), (Geo::Line, Geo::Line));
            if p != q && (q > 0 || closed) && !lines {
                let join = Join {
                    edge: k as u32,
                    pieces: (p as u32, q as u32),
                };
                let turn = self.join_turn(join, &self.start).abs();
                if turn > SMOOTH && turn < inkvec_fit::cost::g1_break_radians() {
                    joins.push(join);
                }
            }
            let tips: &[Tip] = match g {
                Geo::Cubic(..) => &[Tip::Start, Tip::First, Tip::Second, Tip::End],
                _ => &[Tip::Start, Tip::End],
            };
            for t in tips.windows(2) {
                let mut leg = Leg {
                    edge: k as u32,
                    piece: q as u32,
                    from: t[0],
                    to: t[1],
                    was: Vec2 { x: 0.0, y: 0.0 },
                };
                leg.was = self.span(leg, &self.start);
                if leg.was.norm() > STUCK {
                    legs.push(leg);
                }
            }
        }
        self.joins.extend(joins);
        self.legs.extend(legs);
    }

    /// The unknowns of pieces `from..to` of edge `k` and, of the piece either side, what is not
    /// one of its vertices: what a change of those pieces may move while the rest stays.
    pub(super) fn stretch(&self, k: usize, from: usize, to: usize) -> Vec<u32> {
        let Shape::Path { verts, geos } = &self.shapes[k] else {
            return Vec::new();
        };
        // An arc cut in several segments is one of the shape's pieces.
        let mut end = 0;
        let inside: Vec<bool> = geos
            .iter()
            .map(|g| {
                let start = end;
                end += if let Geo::Arc { ends, .. } = g {
                    ends.len()
                } else {
                    1
                };
                start < to && end > from
            })
            .collect();
        let n = geos.len();
        let closed = self.fitted[k].closed;
        let mut out = Vec::new();
        for q in 0..n {
            let before = if q > 0 {
                Some(q - 1)
            } else {
                closed.then(|| n - 1)
            };
            let after = if q + 1 < n {
                Some(q + 1)
            } else {
                closed.then_some(0)
            };
            let first = out.len();
            if inside[q] {
                unknowns(&geos[q], verts[q], verts[q + 1], &mut out);
            } else if before.is_some_and(|i| inside[i]) || after.is_some_and(|i| inside[i]) {
                unknowns(&geos[q], verts[q], verts[q + 1], &mut out);
                let own = |i: u32| {
                    let ends = [verts[q], verts[q + 1]];
                    !ends
                        .iter()
                        .flatten()
                        .any(|v| matches!(v, Num::Var(j) if *j == i))
                };
                let kept: Vec<u32> = out.drain(first..).filter(|&i| own(i)).collect();
                out.extend(kept);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The vector along a leg.
    fn span(&self, l: Leg, x: &[f64]) -> Vec2 {
        let tip = |t: Tip| {
            let (v, h) = self.tip(l, t);
            let (p, o) = (at(v, x), h.map_or(Vec2 { x: 0.0, y: 0.0 }, |h| h.offset(x)));
            Point::new(p.x + o.x, p.y + o.y)
        };
        tip(l.to) - tip(l.from)
    }

    /// The vertex a leg's tip hangs on and, for an inner control point, its handle.
    fn tip(&self, l: Leg, t: Tip) -> (Vertex, Option<Handle>) {
        let Shape::Path { verts, geos } = &self.shapes[l.edge as usize] else {
            unreachable!("only paths have legs");
        };
        let q = l.piece as usize;
        match (t, &geos[q]) {
            (Tip::First, Geo::Cubic(h, _)) => (verts[q], Some(*h)),
            (Tip::Second, Geo::Cubic(_, h)) => (verts[q + 1], Some(*h)),
            (Tip::Start | Tip::First, _) => (verts[q], None),
            (Tip::End | Tip::Second, _) => (verts[q + 1], None),
        }
    }

    /// A leg's change as a share of its length, and its derivatives.
    pub(super) fn leg_row(&self, l: Leg, x: &[f64], row: &mut Vec<Entry>) -> Vec2 {
        row.clear();
        let w = 1.0 / l.was.norm();
        for (t, w) in [(l.from, -w), (l.to, w)] {
            let (v, h) = self.tip(l, t);
            push_vertex(row, 0, v, w);
            if let Some(h) = h {
                h.push(x, w, row, 0);
            }
        }
        self.leg_change(l, x)
    }

    /// A leg's change as a share of its length.
    pub(super) fn leg_change(&self, l: Leg, x: &[f64]) -> Vec2 {
        let (w, is) = (1.0 / l.was.norm(), self.span(l, x));
        Vec2 {
            x: w * (is.x - l.was.x),
            y: w * (is.y - l.was.y),
        }
    }

    /// The signed turn (radians) at a join.
    pub(super) fn join_turn(&self, j: Join, x: &[f64]) -> f64 {
        let Shape::Path { verts, geos } = &self.shapes[j.edge as usize] else {
            return 0.0;
        };
        let (p, q) = (j.pieces.0 as usize, j.pieces.1 as usize);
        let a = tangents(&geos[p], verts[p], verts[p + 1], x).1;
        let b = tangents(&geos[q], verts[q], verts[q + 1], x).0;
        a.cross(b).det_atan2(a.dot(b))
    }

    /// The unknowns of the two pieces that meet at a join.
    pub(super) fn join_unknowns(&self, j: Join) -> Vec<u32> {
        let mut vars: Vec<u32> = Vec::new();
        let Shape::Path { verts, geos } = &self.shapes[j.edge as usize] else {
            return vars;
        };
        for g in [j.pieces.0 as usize, j.pieces.1 as usize] {
            unknowns(&geos[g], verts[g], verts[g + 1], &mut vars);
        }
        vars.sort_unstable();
        vars.dedup();
        vars
    }

    /// The turn at a join and its derivatives, by central differences over the unknowns of
    /// its two pieces.
    pub(super) fn turn_row(&self, j: Join, x: &mut [f64], row: &mut Vec<(u32, f64)>) -> f64 {
        row.clear();
        for i in self.join_unknowns(j) {
            let (iu, h) = (i as usize, 1e-5 / self.scale[i as usize]);
            let keep = x[iu];
            x[iu] = keep + h;
            let up = self.join_turn(j, x);
            x[iu] = keep - h;
            let down = self.join_turn(j, x);
            x[iu] = keep;
            row.push((i, (up - down) / (2.0 * h)));
        }
        self.join_turn(j, x)
    }

    /// Edge `k` as it stands at `x`: its path, and its primitive when it is one.
    pub(super) fn edge(&self, k: usize, x: &[f64]) -> (FittedPath, Option<PrimitiveFit>) {
        match &self.shapes[k] {
            Shape::Held => (self.fitted[k].clone(), self.prims[k]),
            Shape::Prim { nums, forward, .. } => {
                let old = self.prims[k].expect("a primitive's edge has one");
                let kind = prim_kind(&old.kind, nums, x);
                let path = primitive_outline(&kind, self.fitted[k].start, *forward);
                (path, Some(PrimitiveFit { kind, ..old }))
            }
            Shape::Path { verts, geos } => {
                let mut segments = Vec::with_capacity(self.fitted[k].segments.len());
                for (q, g) in geos.iter().enumerate() {
                    let (a, b) = (at(verts[q], x), at(verts[q + 1], x));
                    match g {
                        Geo::Line => segments.push(Segment::Line(b)),
                        Geo::Cubic(h0, h1) => {
                            let (u, v) = (h0.offset(x), h1.offset(x));
                            segments.push(Segment::Cubic(
                                Point::new(a.x + u.x, a.y + u.y),
                                Point::new(b.x + v.x, b.y + v.y),
                                b,
                            ));
                        }
                        Geo::Arc {
                            bulge,
                            ratio,
                            tilt,
                            ends,
                        } => {
                            let (rho, phi) = (ratio.at(x), tilt.at(x));
                            let (rx, ry, delta) = arc_radii(a, b, x[*bulge as usize], rho, phi);
                            let mut from = 0.0;
                            for (i, &s) in ends.iter().enumerate() {
                                let end = if i + 1 == ends.len() {
                                    b
                                } else {
                                    arc_point(a, b, delta, rho, phi, s)
                                };
                                segments.push(Segment::Arc {
                                    rx,
                                    ry,
                                    phi,
                                    large_arc: (delta * (s - from)).abs() > std::f64::consts::PI,
                                    sweep: delta > 0.0,
                                    end,
                                });
                                from = s;
                            }
                        }
                    }
                }
                let path = FittedPath {
                    start: at(verts[0], x),
                    segments,
                    closed: self.fitted[k].closed,
                };
                (path, self.prims[k])
            }
        }
    }

    /// The chain of an edge given as a path and primitive (as [`Params::edge`] returns, or
    /// that rounded as it will be written), vertex for vertex the one [`Params::linear`]
    /// differentiates.
    pub(super) fn chain(
        &self,
        k: usize,
        path: &FittedPath,
        prim: Option<&PrimitiveFit>,
        out: &mut Vec<Point>,
    ) {
        if let (Shape::Prim { forward, cuts, .. }, Some(pf)) = (&self.shapes[k], prim) {
            let mut v = Vec::new();
            sample::prim_chain(&pf.kind, *cuts, &mut v);
            if *forward {
                out.extend(v.iter().map(|p| p.0));
            } else {
                out.extend(v.iter().rev().map(|p| p.0));
            }
            return;
        }
        sample::chain(path, &self.counts[k], out);
    }

    /// Edge `k`'s chain at `x` with the derivatives of its vertices: `ends[i]` is where
    /// vertex `i`'s entries end in `rows`.
    pub(super) fn linear(
        &self,
        k: usize,
        x: &[f64],
        pos: &mut Vec<Point>,
        rows: &mut Vec<Entry>,
        ends: &mut Vec<u32>,
    ) {
        match &self.shapes[k] {
            Shape::Held => {
                let n0 = pos.len();
                sample::chain(&self.fitted[k], &self.counts[k], pos);
                ends.extend(std::iter::repeat_n(rows.len() as u32, pos.len() - n0));
            }
            Shape::Prim {
                nums,
                forward,
                cuts,
            } => {
                let old = self.prims[k].expect("a primitive's edge has one");
                let mut v = Vec::new();
                sample::prim_chain(&prim_kind(&old.kind, nums, x), *cuts, &mut v);
                if !forward {
                    v.reverse();
                }
                for (p, d) in v {
                    pos.push(p);
                    let from = rows.len();
                    for (num, d) in nums.iter().zip(d) {
                        if let Num::Var(i) = *num {
                            if d != [0.0, 0.0] {
                                push(rows, from, i, d[0], d[1]);
                            }
                        }
                    }
                    ends.push(rows.len() as u32);
                }
            }
            Shape::Path { verts, geos } => self.linear_path(k, (verts, geos), x, pos, rows, ends),
        }
    }

    /// [`Params::linear`] of a path.
    fn linear_path(
        &self,
        k: usize,
        (verts, geos): (&[Vertex], &[Geo]),
        x: &[f64],
        pos: &mut Vec<Point>,
        rows: &mut Vec<Entry>,
        ends: &mut Vec<u32>,
    ) {
        let n = geos.len();
        let vertex = |v: Vertex, pos: &mut Vec<Point>, rows: &mut Vec<Entry>| {
            pos.push(at(v, x));
            let from = rows.len();
            push_vertex(rows, from, v, 1.0);
        };
        vertex(verts[0], pos, rows);
        ends.push(rows.len() as u32);
        let mut seg = 0usize;
        for (q, g) in geos.iter().enumerate() {
            let (va, vb) = (verts[q], verts[q + 1]);
            let (a, b) = (at(va, x), at(vb, x));
            match g {
                Geo::Line => {
                    let c = self.counts[k][seg];
                    for j in 1..c {
                        let t = f64::from(j) / f64::from(c);
                        pos.push(Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t));
                        let from = rows.len();
                        push_vertex(rows, from, va, 1.0 - t);
                        push_vertex(rows, from, vb, t);
                        ends.push(rows.len() as u32);
                    }
                    seg += 1;
                }
                Geo::Cubic(h0, h1) => {
                    let nf = f64::from(self.counts[k][seg]);
                    let (u, v) = (h0.offset(x), h1.offset(x));
                    for j in 1..self.counts[k][seg] {
                        let w = sample::cubic_weights(f64::from(j) / nf, nf);
                        let (wa, wb) = (w[0] + w[1], w[2] + w[3]);
                        pos.push(Point::new(
                            wa * a.x + w[1] * u.x + w[2] * v.x + wb * b.x,
                            wa * a.y + w[1] * u.y + w[2] * v.y + wb * b.y,
                        ));
                        let from = rows.len();
                        push_vertex(rows, from, va, wa);
                        push_vertex(rows, from, vb, wb);
                        h0.push(x, w[1], rows, from);
                        h1.push(x, w[2], rows, from);
                        ends.push(rows.len() as u32);
                    }
                    seg += 1;
                }
                Geo::Arc {
                    bulge,
                    ratio,
                    tilt,
                    ends: shares,
                } => {
                    let mut from_share = 0.0;
                    for (i, &s1) in shares.iter().enumerate() {
                        let c = self.counts[k][seg];
                        let step = (s1 - from_share) / f64::from(c);
                        let grow = step * step / 12.0;
                        let stop = if i + 1 == shares.len() { c } else { c + 1 };
                        for j in 1..stop {
                            let s = from_share + step * f64::from(j);
                            let g = if j == c { 0.0 } else { grow };
                            arc_vertex((va, vb), (*bulge, *ratio, *tilt), (s, g), x, pos, rows);
                            ends.push(rows.len() as u32);
                        }
                        from_share = s1;
                        seg += 1;
                    }
                }
            }
            if q + 1 < n || !self.fitted[k].closed {
                vertex(vb, pos, rows);
                ends.push(rows.len() as u32);
            }
        }
    }

    /// Keep every unknown where its shape makes sense: positive handle lengths, radii and
    /// ratios, opposite sides of a rectangle in their order, a corner radius no larger than
    /// half its rectangle.
    pub(super) fn clamp(&self, k: usize, x: &mut [f64]) {
        match &self.shapes[k] {
            Shape::Held => {}
            Shape::Prim { nums, .. } => {
                let floor = |n: Num, lo: f64, x: &mut [f64]| {
                    if let Num::Var(i) = n {
                        x[i as usize] = x[i as usize].max(lo);
                    }
                };
                match self.prims[k].expect("a primitive's edge has one").kind {
                    PrimitiveKind::Circle { .. } => floor(nums[2], THINNEST, x),
                    PrimitiveKind::Ellipse { .. } => {
                        floor(nums[2], THINNEST, x);
                        floor(nums[3], THINNEST, x);
                    }
                    PrimitiveKind::RoundRect { .. } => {
                        for side in [[nums[0], nums[1]], [nums[2], nums[3]]] {
                            let [Num::Var(a), Num::Var(b)] = side else {
                                continue;
                            };
                            let (a, b) = (a as usize, b as usize);
                            if x[b] - x[a] < 2.0 * THINNEST {
                                let mid = 0.5 * (x[a] + x[b]);
                                (x[a], x[b]) = (mid - THINNEST, mid + THINNEST);
                            }
                        }
                        floor(nums[4], 0.0, x);
                        if let Num::Var(i) = nums[4] {
                            let w = nums[1].at(x) - nums[0].at(x);
                            let h = nums[3].at(x) - nums[2].at(x);
                            x[i as usize] = x[i as usize].min(0.5 * w.min(h)).max(0.0);
                        }
                    }
                }
            }
            Shape::Path { geos, .. } => {
                for g in geos {
                    match g {
                        Geo::Line => {}
                        Geo::Cubic(a, b) => {
                            for h in [a, b] {
                                if let Handle::Polar { len, .. } = h {
                                    x[*len as usize] = x[*len as usize].max(0.0);
                                }
                            }
                        }
                        Geo::Arc { bulge, ratio, .. } => {
                            let i = *bulge as usize;
                            let s = self.start[i].signum();
                            x[i] = s * (s * x[i]).clamp(1e-4, 20.0);
                            if let Num::Var(i) = ratio {
                                x[*i as usize] = x[*i as usize].clamp(1e-2, 1e2);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The point at share `s` of an arc run.
fn arc_point(p: Point, q: Point, delta: f64, rho: f64, phi: f64, s: f64) -> Point {
    let [al, be, ..] = arc_coeffs(delta, s, 0.0);
    let h = Vec2 {
        x: 0.5 * (q.x - p.x),
        y: 0.5 * (q.y - p.y),
    };
    let kh = mul(&quarter(rho, phi)[0], h);
    Point::new(
        0.5 * (p.x + q.x) + al * h.x + be * kh.x,
        0.5 * (p.y + q.y) + al * h.y + be * kh.y,
    )
}

/// One vertex of an arc run's chain and its derivatives.
fn arc_vertex(
    (va, vb): (Vertex, Vertex),
    (bulge, ratio, tilt): (u32, Num, Num),
    (s, grow): (f64, f64),
    x: &[f64],
    pos: &mut Vec<Point>,
    rows: &mut Vec<Entry>,
) {
    let (p, q, b) = (at(va, x), at(vb, x), x[bulge as usize]);
    let delta = 4.0 * b.det_atan();
    let [al, be, dal, dbe] = arc_coeffs(delta, s, grow);
    let [k, kr, kp] = quarter(ratio.at(x), tilt.at(x));
    let h = Vec2 {
        x: 0.5 * (q.x - p.x),
        y: 0.5 * (q.y - p.y),
    };
    let kh = mul(&k, h);
    pos.push(Point::new(
        0.5 * (p.x + q.x) + al * h.x + be * kh.x,
        0.5 * (p.y + q.y) + al * h.y + be * kh.y,
    ));
    let from = rows.len();
    // dX/dQ = ½·((1 + α)·I + β·K), dX/dP = ½·((1 − α)·I − β·K).
    for (v, sign) in [(vb, 1.0), (va, -1.0)] {
        let (d, o) = (0.5 * (1.0 + sign * al), 0.5 * sign * be);
        if let Num::Var(i) = v[0] {
            push(rows, from, i, d + o * k[0], o * k[2]);
        }
        if let Num::Var(i) = v[1] {
            push(rows, from, i, o * k[1], d + o * k[3]);
        }
    }
    let dd = 4.0 / (1.0 + b * b);
    push(
        rows,
        from,
        bulge,
        dd * (dal * h.x + dbe * kh.x),
        dd * (dal * h.y + dbe * kh.y),
    );
    for (num, m) in [(ratio, kr), (tilt, kp)] {
        if let Num::Var(i) = num {
            let v = mul(&m, h);
            push(rows, from, i, be * v.x, be * v.y);
        }
    }
}

/// The unit-free directions a piece leaves its first vertex and reaches its second in.
fn tangents(g: &Geo, va: Vertex, vb: Vertex, x: &[f64]) -> (Vec2, Vec2) {
    let (a, b) = (at(va, x), at(vb, x));
    let chord = b - a;
    match g {
        Geo::Line => (chord, chord),
        Geo::Cubic(h0, h1) => {
            let (u, v) = (h0.offset(x), h1.offset(x));
            let c1 = Point::new(a.x + u.x, a.y + u.y);
            let c2 = Point::new(b.x + v.x, b.y + v.y);
            let first = |s: [Vec2; 3]| s.into_iter().find(|d| d.norm() > STUCK).unwrap_or(chord);
            (
                first([c1 - a, c2 - a, chord]),
                first([b - c2, b - c1, chord]),
            )
        }
        Geo::Arc {
            bulge, ratio, tilt, ..
        } => {
            let half = 2.0 * x[*bulge as usize].det_atan();
            let kh = mul(&quarter(ratio.at(x), tilt.at(x))[0], chord);
            let (s, c) = half.det_sin_cos();
            (
                Vec2 {
                    x: c * chord.x - s * kh.x,
                    y: c * chord.y - s * kh.y,
                },
                Vec2 {
                    x: c * chord.x + s * kh.x,
                    y: c * chord.y + s * kh.y,
                },
            )
        }
    }
}

/// The unknowns a piece depends on, appended to `out`.
fn unknowns(g: &Geo, va: Vertex, vb: Vertex, out: &mut Vec<u32>) {
    let mut num = |n: Num| {
        if let Num::Var(i) = n {
            out.push(i);
        }
    };
    for n in [va[0], va[1], vb[0], vb[1]] {
        num(n);
    }
    match g {
        Geo::Line => {}
        Geo::Cubic(a, b) => {
            for h in [*a, *b] {
                match h {
                    Handle::Stuck => {}
                    Handle::Free(i, j) => {
                        num(Num::Var(i));
                        num(Num::Var(j));
                    }
                    Handle::Polar { dir, len, .. } => {
                        num(Num::Var(len));
                        match dir {
                            Dir::Fixed(..) => {}
                            Dir::Angle(i) => num(Num::Var(i)),
                            Dir::Along(p, q) => {
                                for n in [p[0], p[1], q[0], q[1]] {
                                    num(n);
                                }
                            }
                        }
                    }
                }
            }
        }
        Geo::Arc {
            bulge, ratio, tilt, ..
        } => {
            num(Num::Var(*bulge));
            num(*ratio);
            num(*tilt);
        }
    }
}

/// The numbers of a primitive as [`sample::prim_chain`] orders them.
fn prim_nums(kind: &PrimitiveKind) -> [f64; 5] {
    match *kind {
        PrimitiveKind::Circle { c, r } => [c.x, c.y, r, 0.0, 0.0],
        PrimitiveKind::Ellipse { c, rx, ry, angle } => [c.x, c.y, rx, ry, angle],
        PrimitiveKind::RoundRect { x, y, w, h, rx } => [x, x + w, y, y + h, rx],
    }
}

/// The primitive of the kind of `old` with the numbers `nums` at `x`.
fn prim_kind(old: &PrimitiveKind, nums: &[Num; 5], x: &[f64]) -> PrimitiveKind {
    let v = nums.map(|n| n.at(x));
    match old {
        PrimitiveKind::Circle { .. } => PrimitiveKind::Circle {
            c: Point::new(v[0], v[1]),
            r: v[2],
        },
        PrimitiveKind::Ellipse { .. } => PrimitiveKind::Ellipse {
            c: Point::new(v[0], v[1]),
            rx: v[2],
            ry: v[3],
            angle: v[4],
        },
        PrimitiveKind::RoundRect { .. } => PrimitiveKind::RoundRect {
            x: v[0],
            y: v[2],
            w: v[1] - v[0],
            h: v[3] - v[2],
            rx: v[4],
        },
    }
}

/// The signed area of a path's vertices and handles: which way round it runs.
fn runs_forward(path: &FittedPath) -> bool {
    let mut pts = vec![path.start];
    let counts = sample::counts(path);
    pts.clear();
    sample::chain(path, &counts, &mut pts);
    let n = pts.len();
    let twice: f64 = (0..n)
        .map(|i| {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            a.x * b.y - b.x * a.y
        })
        .sum();
    twice >= 0.0
}

/// A primitive's numbers as unknowns; a plain rectangle's corner radius stays zero.
fn prim_shape(path: &FittedPath, kind: &PrimitiveKind, b: &mut Builder) -> Shape {
    let v = prim_nums(kind);
    let used = match kind {
        PrimitiveKind::Circle { .. } => 3,
        PrimitiveKind::Ellipse { .. } => 5,
        PrimitiveKind::RoundRect { rx, .. } => 4 + usize::from(*rx > 0.0),
    };
    let mut nums = v.map(Num::Fixed);
    for (i, num) in nums.iter_mut().enumerate().take(used) {
        let scale = match kind {
            PrimitiveKind::Ellipse { rx, ry, .. } if i == 4 => rx.max(*ry),
            _ => 1.0,
        };
        *num = Num::Var(b.add(v[i], scale));
    }
    Shape::Prim {
        nums,
        forward: runs_forward(path),
        cuts: sample::prim_cuts(kind),
    }
}

/// The way an edge leaves one of its junctions: how its first or last piece runs there, seen from
/// the junction, as fitted; and the two vertices of that piece, if it is a line.
fn leaves(path: &FittedPath, verts: [Vertex; 4], end: bool) -> (Vec2, Option<[Vertex; 2]>) {
    let n = path.segments.len();
    let (at, i) = if end {
        (path.segments[n - 1].end(), n - 1)
    } else {
        (path.start, 0)
    };
    let other = match (end, i) {
        (false, _) => path.segments[0].end(),
        (true, 0) => path.start,
        (true, _) => path.segments[i - 1].end(),
    };
    match path.segments[i] {
        Segment::Line(_) => {
            let [a, b, c, d] = verts;
            (other - at, Some(if end { [d, c] } else { [a, b] }))
        }
        Segment::Cubic(p, q, _) => ((if end { q } else { p }) - at, None),
        Segment::Arc { .. } => (Vec2 { x: 0.0, y: 0.0 }, None),
    }
}

/// The handles of edges that run on into one another through a junction: where two of the edges
/// that meet there leave it in opposite directions, exactly, theirs is one direction. For each
/// edge its first handle and its last, if it has such.
fn through(
    map: &PlanarMap,
    fitted: &[FittedPath],
    prims: &[Option<PrimitiveFit>],
    nums: &[Vertex],
    ids: &[Vec<u32>],
    b: &mut Builder,
) -> Vec<[Option<Handle>; 2]> {
    let mut out = vec![[None; 2]; fitted.len()];
    type Way = (usize, bool, Vec2, Option<[Vertex; 2]>);
    let mut meet: std::collections::BTreeMap<u32, Vec<Way>> = std::collections::BTreeMap::new();
    for (k, (e, path)) in map.edges.iter().zip(fitted).enumerate() {
        if e.closed || path.segments.is_empty() || prims[k].is_some() {
            continue;
        }
        let v = &ids[k];
        let n = v.len();
        let ends = [v[0], v[1], v[n - 2], v[n - 1]].map(|i| nums[i as usize]);
        for (node, end) in [(e.start_node, false), (e.end_node, true)] {
            let (d, line) = leaves(path, ends, end);
            if d.norm() > STUCK {
                meet.entry(node).or_default().push((k, end, d, line));
            }
        }
    }
    for ways in meet.values() {
        let mut taken = vec![false; ways.len()];
        for i in 0..ways.len() {
            for j in 0..i {
                let ((k, at_end, d, line), (l, at_end2, e, line2)) = (ways[i], ways[j]);
                let on = |d: Vec2, e: Vec2| d.cross(e).det_atan2(-d.dot(e)).abs() < SMOOTH;
                if taken[i] || taken[j] || !on(d, e) || line.is_some() && line2.is_some() {
                    continue;
                }
                (taken[i], taken[j]) = (true, true);
                let polar = |dir: Dir, sign: f64, len: u32| Some(Handle::Polar { dir, sign, len });
                let level = |[p, q]: [Vertex; 2], d: Vec2| {
                    if p[1] == q[1] {
                        Dir::Fixed(d.x.signum(), 0.0)
                    } else if p[0] == q[0] {
                        Dir::Fixed(0.0, d.y.signum())
                    } else {
                        Dir::Along(p, q)
                    }
                };
                match (line, line2) {
                    (Some(v), _) => {
                        let len = b.add(e.norm(), 0.5);
                        out[l][usize::from(at_end2)] = polar(level(v, d), -1.0, len);
                    }
                    (_, Some(v)) => {
                        let len = b.add(d.norm(), 0.5);
                        out[k][usize::from(at_end)] = polar(level(v, e), -1.0, len);
                    }
                    _ => {
                        let back = Vec2 { x: -e.x, y: -e.y };
                        let dir = axis(d).or_else(|| axis(back)).unwrap_or_else(|| {
                            let mean = Vec2 {
                                x: d.x + back.x,
                                y: d.y + back.y,
                            };
                            let long = 0.5 * (d.norm() + e.norm());
                            Dir::Angle(b.add(mean.y.det_atan2(mean.x), long))
                        });
                        let lens = [d, e].map(|v| b.add(v.norm(), 0.5));
                        out[k][usize::from(at_end)] = polar(dir, 1.0, lens[0]);
                        out[l][usize::from(at_end2)] = polar(dir, -1.0, lens[1]);
                    }
                }
            }
        }
    }
    out
}

/// The axis a direction lies on exactly, if it does.
fn axis(d: Vec2) -> Option<Dir> {
    if d.y.abs() < AXIS {
        Some(Dir::Fixed(d.x.signum(), 0.0))
    } else if d.x.abs() < AXIS {
        Some(Dir::Fixed(0.0, d.y.signum()))
    } else {
        None
    }
}

/// The handles at joins the fit made smooth, which share a direction: each cubic's two,
/// first at the piece's start (0) and then at its end (1). `ends` are the pieces' end points
/// as they were fitted, `offsets` the cubics' handles from them.
fn smooth_handles(
    path: &FittedPath,
    runs: &[(usize, usize)],
    verts: &[Vertex],
    (ends, offsets): (&[Point], &[Option<[Vec2; 2]>]),
    closed: bool,
    b: &mut Builder,
) -> Vec<[Option<Handle>; 2]> {
    let n = runs.len();
    let polar = |dir: Dir, sign: f64, len: u32| Handle::Polar { dir, sign, len };
    let mut handles: Vec<[Option<Handle>; 2]> = vec![[None; 2]; n];
    let level = |q: usize| -> Option<Dir> {
        let (va, vb) = (verts[q], verts[q + 1]);
        let d = ends[q + 1] - ends[q];
        if va[1] == vb[1] {
            Some(Dir::Fixed(d.x.signum(), 0.0))
        } else if va[0] == vb[0] {
            Some(Dir::Fixed(0.0, d.y.signum()))
        } else {
            None
        }
    };
    for q in usize::from(!closed)..n {
        let p = (q + n - 1) % n;
        if p == q {
            continue;
        }
        let into = offsets[p].map(|o| Vec2 {
            x: -o[1].x,
            y: -o[1].y,
        });
        let out = offsets[q].map(|o| o[0]);
        let line = |i: usize| matches!(path.segments[runs[i].0], Segment::Line(_));
        let smooth = |a: Vec2, c: Vec2| {
            a.norm() > STUCK && c.norm() > STUCK && a.cross(c).det_atan2(a.dot(c)).abs() < SMOOTH
        };
        match (into, out) {
            (Some(a), Some(c)) if smooth(a, c) => {
                let (la, lc) = (a.norm(), c.norm());
                let dir = axis(a).or_else(|| axis(c)).unwrap_or_else(|| {
                    let mean = Vec2 {
                        x: a.x + c.x,
                        y: a.y + c.y,
                    };
                    Dir::Angle(b.add(mean.y.det_atan2(mean.x), 0.5 * (la + lc)))
                });
                let ia = b.add(la, 0.5);
                let ic = if (la - lc).abs() < EQUAL {
                    ia
                } else {
                    b.add(lc, 0.5)
                };
                handles[p][1] = Some(polar(dir, -1.0, ia));
                handles[q][0] = Some(polar(dir, 1.0, ic));
            }
            (Some(a), None) if line(q) && smooth(a, ends[q + 1] - ends[q]) => {
                let dir = level(q).unwrap_or(Dir::Along(verts[q], verts[q + 1]));
                handles[p][1] = Some(polar(dir, -1.0, b.add(a.norm(), 0.5)));
            }
            (None, Some(c)) if line(p) && smooth(ends[p + 1] - ends[p], c) => {
                let dir = level(p).unwrap_or(Dir::Along(verts[p], verts[p + 1]));
                handles[q][0] = Some(polar(dir, 1.0, b.add(c.norm(), 0.5)));
            }
            _ => {}
        }
    }
    handles
}

/// A path's pieces as unknowns. `through` are its first and its last handle where it runs on into
/// another path.
fn path_shape(
    path: &FittedPath,
    runs: &[(usize, usize)],
    verts: Vec<Vertex>,
    through: [Option<Handle>; 2],
    b: &mut Builder,
) -> Shape {
    let n = runs.len();
    // Each piece's end points as they were fitted.
    let mut ends = vec![path.start];
    ends.extend(runs.iter().map(|r| path.segments[r.1 - 1].end()));
    let closed = path.closed && verts[0] == verts[n];
    let offsets: Vec<Option<[Vec2; 2]>> = runs
        .iter()
        .enumerate()
        .map(|(q, r)| match path.segments[r.0] {
            Segment::Cubic(c1, c2, p) => Some([c1 - ends[q], c2 - p]),
            _ => None,
        })
        .collect();
    let mut handles = smooth_handles(path, runs, &verts, (&ends, &offsets), closed, b);
    if !closed {
        handles[0][0] = through[0];
        handles[n - 1][1] = through[1];
    }
    let mut p = path.start;
    let mut geos = Vec::with_capacity(n);
    for (q, r) in runs.iter().enumerate() {
        let geo = match &path.segments[r.0] {
            Segment::Line(_) => Geo::Line,
            Segment::Cubic(..) => {
                let o = offsets[q].expect("a cubic has offsets");
                let mut one = |i: usize| {
                    handles[q][i].unwrap_or_else(|| {
                        if o[i].norm() < STUCK {
                            Handle::Stuck
                        } else if let Some(dir) = axis(o[i]) {
                            Handle::Polar {
                                dir,
                                sign: 1.0,
                                len: b.add(o[i].norm(), 0.5),
                            }
                        } else {
                            Handle::Free(b.add(o[i].x, 0.5), b.add(o[i].y, 0.5))
                        }
                    })
                };
                let h0 = one(0);
                let h1 = one(1);
                Geo::Cubic(h0, h1)
            }
            Segment::Arc { .. } => arc_geo(path, *r, p, b),
        };
        geos.push(geo);
        p = ends[q + 1];
    }
    Shape::Path { verts, geos }
}

/// A run of arcs, starting at `p`, as unknowns.
fn arc_geo(path: &FittedPath, run: (usize, usize), p: Point, b: &mut Builder) -> Geo {
    let mut deltas = Vec::with_capacity(run.1 - run.0);
    let mut from = p;
    let (mut rho, mut tilt, mut round, mut size) = (1.0, 0.0, true, 1.0);
    for s in &path.segments[run.0..run.1] {
        if let Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } = *s
        {
            let f = arc_ellipse_center(from, rx, ry, phi, large_arc, sweep, end);
            deltas.push(f.delta);
            rho = f.ry / f.rx;
            tilt = phi;
            round = s.is_circular();
            size = f.rx;
            from = end;
        }
    }
    let total: f64 = deltas.iter().sum();
    if total.abs() < 1e-6 {
        // No arc at all: SVG draws the chord.
        return Geo::Line;
    }
    let half = 0.5 * p.dist(from);
    let bulge = b.add((0.25 * total).det_tan(), half.max(0.05));
    let (ratio, tilt) = if round {
        (Num::Fixed(1.0), Num::Fixed(0.0))
    } else {
        (
            Num::Var(b.add(rho, size)),
            Num::Var(b.add(tilt, (size * (1.0 - rho)).abs().max(0.05))),
        )
    };
    let mut sum = 0.0;
    let mut ends: Vec<f64> = deltas
        .iter()
        .map(|d| {
            sum += d;
            sum / total
        })
        .collect();
    if let Some(e) = ends.last_mut() {
        *e = 1.0;
    }
    Geo::Arc {
        bulge,
        ratio,
        tilt,
        ends,
    }
}

#[cfg(test)]
#[path = "params_tests.rs"]
pub(in super::super) mod tests;
