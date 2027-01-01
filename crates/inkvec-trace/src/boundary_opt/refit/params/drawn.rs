//! From what the fit drew to its unknowns: which joins are smooth, which lines level, which handles
//! run along an axis, within a path and from one path on into the next ([`super`]).

use super::super::sample;
use super::{Builder, Dir, Geo, Handle, Num, Shape, Vertex, AXIS, EQUAL, SMOOTH, STUCK};
use crate::planar::PlanarMap;
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};
use inkvec_fit::curves::{arc_ellipse_center, Segment};
use inkvec_fit::primitives::{PrimitiveFit, PrimitiveKind};
use inkvec_fit::FittedPath;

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
pub(super) fn prim_shape(path: &FittedPath, kind: &PrimitiveKind, b: &mut Builder) -> Shape {
    let v = super::prim_nums(kind);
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
pub(super) fn through(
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
pub(super) fn path_shape(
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
