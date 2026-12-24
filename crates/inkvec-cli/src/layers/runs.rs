//! The covered runs of a ring, and what can replace them.
//!
//! A face's outline goes under a cover and comes out again. The stretch between, a *run*, is
//! seen by no one, so any piece that stays under the cover will do: the corner its neighbours
//! meet at, a chord, a bridge that goes on as the outline does either side, the run itself
//! moved under. This proposes them; [`super::simplified_rings`] asks the check and takes the
//! cheapest that passes.

use inkvec_core::math::DetMath;
use inkvec_core::Point;
use inkvec_fit::curves::Segment;
use inkvec_fit::FittedPath;

use super::region::{self, Region};
use super::shape::{self, EndCap, JoinKind};
use super::{kept, score, turning, REACH, ROUNDING, TAPER, UNDER};
use crate::pathdata::fmt_segments;

/// One replacement of a run: the ring with it, and what kind of replacement it is.
type Replaced = (CycRing, &'static str);

/// How many numbers pieces are written with.
pub(super) fn params(pieces: &[Segment]) -> f64 {
    pieces.iter().map(Segment::params).sum()
}

/// A ring as cyclic vertices and the segment leaving each one.
#[derive(Clone)]
pub(super) struct CycRing {
    pub(super) verts: Vec<Point>,
    pub(super) segs: Vec<Segment>,
    /// Covered by something painted over the face, and not yet tried.
    pub(super) covered: Vec<bool>,
}

impl CycRing {
    pub(super) fn len(&self) -> usize {
        self.verts.len()
    }

    /// The segment leaving vertex `i`, re-targeted to end at vertex `i + 1`.
    pub(super) fn seg(&self, i: usize) -> Segment {
        let to = self.verts[(i + 1) % self.len()];
        match self.segs[i] {
            Segment::Line(_) => Segment::Line(to),
            Segment::Cubic(a, b, _) => Segment::Cubic(a, b, to),
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                ..
            } => Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end: to,
            },
        }
    }

    pub(super) fn polygon(&self) -> Vec<Point> {
        let mut pts = Vec::new();
        for i in 0..self.len() {
            if i == 0 {
                pts.push(self.verts[0]);
            }
            shape::flatten_segment(self.verts[i], &self.seg(i), &mut pts);
        }
        if pts.len() > 1 && pts.first() == pts.last() {
            pts.pop();
        }
        pts
    }

    /// Path data, closed by `Z`: a final line back to the start is left to the `Z`.
    pub(super) fn d(&self, decimals: usize, out: &mut String) {
        let mut segs: Vec<Segment> = (0..self.len()).map(|i| self.seg(i)).collect();
        if matches!(segs.last(), Some(Segment::Line(_))) {
            segs.pop();
        }
        fmt_segments(self.verts[0], &segs, decimals, out);
    }
}

/// The numbers the underlap adds to the edges of ring `r` that lie in its run `a ..= b`.
pub(super) fn underlapped(c: &CycRing, r: usize, a: usize, b: usize, edges: &[kept::Edge]) -> f64 {
    let n = c.len();
    let inside = |i: usize| (i + n - a) % n <= (b + n - a) % n;
    let here = edges.iter().filter(|e| e.ring == r && e.added() != 0.0);
    here.filter(|e| e.find(c).is_some_and(inside))
        .map(kept::Edge::added)
        .sum()
}

/// The replacements of a run of ring `c` that cost no more than the run with the `added`
/// numbers of its underlap, the cheapest first.
pub(super) fn cheapest_first(options: Vec<Replaced>, c: &CycRing, added: f64) -> Vec<Replaced> {
    let cost = |c: &CycRing| score(params(&c.segs), turning(&c.polygon()));
    let most = cost(c) + added + ROUNDING;
    let mut costs: Vec<(f64, Replaced)> = options.into_iter().map(|o| (cost(&o.0), o)).collect();
    costs.retain(|o| o.0 <= most);
    costs.sort_by(|a, b| a.0.total_cmp(&b.0));
    costs.into_iter().map(|o| o.1).collect()
}

/// The band round run `a ..= b` of a ring: its own geometry widened by the reach and a scan
/// line, square at its ends.
pub(super) fn run_band(c: &CycRing, a: usize, b: usize) -> Region {
    let n = c.len();
    let mut pts = vec![c.verts[a]];
    let mut i = a;
    loop {
        shape::flatten_segment(c.verts[i], &c.seg(i), &mut pts);
        if i == b {
            break;
        }
        i = (i + 1) % n;
    }
    let path = FittedPath {
        start: pts[0],
        segments: pts[1..].iter().map(|&p| Segment::Line(p)).collect(),
        closed: false,
    };
    shape::stroke_band(
        &[path],
        2.0 * (UNDER + region::DY),
        EndCap::Butt,
        JoinKind::Round,
    )
}

/// Run `a ..= b` moved [`UNDER`] under its cover, its ends kept: every interior vertex along
/// its outward normal, every cubic control point along its segment's. The underlap of
/// [`crate::seams`], done inside the completion, for a run nothing cheaper can replace. The
/// same segments, so the same numbers. `None` when the run holds an arc or nothing moves.
pub(super) fn offset_run(c: &CycRing, a: usize, b: usize, e_now: &Region) -> Option<CycRing> {
    let n = c.len();
    let outward = |p: Point, q: Point| -> Option<Point> {
        let d = unit(Point::new(q.x - p.x, q.y - p.y))?;
        let nrm = Point::new(-d.y, d.x);
        let mid = Point::new(0.5 * (p.x + q.x), 0.5 * (p.y + q.y));
        let probe = Point::new(mid.x + 0.35 * nrm.x, mid.y + 0.35 * nrm.y);
        Some(if e_now.contains(probe) {
            Point::new(-nrm.x, -nrm.y)
        } else {
            nrm
        })
    };
    let mut out = c.clone();
    let mut moved = false;
    let mut i = a;
    loop {
        let (p, q) = (c.verts[i], c.verts[(i + 1) % n]);
        match c.segs[i] {
            Segment::Arc { .. } => return None,
            Segment::Cubic(c1, c2, e) => {
                let nrm = outward(p, q)?;
                let mv = |x: Point| Point::new(x.x + UNDER * nrm.x, x.y + UNDER * nrm.y);
                out.segs[i] = Segment::Cubic(mv(c1), mv(c2), e);
                moved = true;
            }
            Segment::Line(_) => {}
        }
        if i == b {
            break;
        }
        // The vertex between segment i and segment i + 1 is interior to the run.
        let j = (i + 1) % n;
        let (n0, n1) = (outward(p, q), outward(q, c.verts[(j + 1) % n]));
        if let (Some(n0), Some(n1)) = (n0, n1) {
            if let Some(m) = unit(Point::new(n0.x + n1.x, n0.y + n1.y)) {
                out.verts[j] = Point::new(q.x + UNDER * m.x, q.y + UNDER * m.y);
                moved = true;
            }
        }
        i = j;
    }
    moved.then_some(out)
}

/// Whether segment `seg` from `a` lies along a cover: at its quarter points, the point a
/// third of a pixel off it on the side away from the face is under the cover.
pub(super) fn segment_covered(a: Point, seg: &Segment, e_now: &Region, u: &Region) -> bool {
    let at = |t: f64| -> (Point, Point) {
        let p = point_on(a, seg, t);
        let q = point_on(a, seg, (t + 0.01).min(1.0));
        let o = point_on(a, seg, (t - 0.01).max(0.0));
        (p, Point::new(q.x - o.x, q.y - o.y))
    };
    [0.25, 0.5, 0.75].iter().all(|&t| {
        let (p, d) = at(t);
        let l = d.x.det_hypot(d.y);
        if l < 1e-12 {
            return false;
        }
        let n = Point::new(-d.y / l * 0.35, d.x / l * 0.35);
        let (p1, p2) = (
            Point::new(p.x + n.x, p.y + n.y),
            Point::new(p.x - n.x, p.y - n.y),
        );
        let (in1, in2) = (e_now.contains(p1), e_now.contains(p2));
        match (in1, in2) {
            (true, false) => u.contains(p2),
            (false, true) => u.contains(p1),
            _ => false,
        }
    })
}

/// The point at parameter `t` of segment `seg` starting at `a`.
fn point_on(a: Point, seg: &Segment, t: f64) -> Point {
    match *seg {
        Segment::Line(p) => Point::new(a.x + t * (p.x - a.x), a.y + t * (p.y - a.y)),
        Segment::Cubic(c1, c2, p) => inkvec_fit::curves::eval_cubic([a, c1, c2, p], t),
        Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } => {
            let f = inkvec_fit::curves::arc_ellipse_center(a, rx, ry, phi, large_arc, sweep, end);
            f.at(f.theta1 + f.delta * t)
        }
    }
}

/// The first run of covered, untried segments `a ..= b` (cyclic indices), with an
/// uncovered segment before it. `None` when there is none, or when every segment is
/// covered (a primitive completion's case).
pub(super) fn next_run(c: &CycRing) -> Option<(usize, usize)> {
    let n = c.len();
    if c.covered.iter().all(|&x| x) {
        return None;
    }
    // Start the scan just after an uncovered segment, so no run wraps unseen.
    let s0 = c.covered.iter().position(|&x| !x)?;
    for o in 1..=n {
        let i = (s0 + o) % n;
        if c.covered[i] {
            let mut b = i;
            while c.covered[(b + 1) % n] && (b + 1) % n != i {
                b = (b + 1) % n;
            }
            return Some((i, b));
        }
    }
    None
}

/// Marks segments `a ..= b` tried.
pub(super) fn mark_tried(c: &mut CycRing, a: usize, b: usize) {
    let n = c.len();
    let mut i = a;
    loop {
        c.covered[i] = false;
        if i == b {
            break;
        }
        i = (i + 1) % n;
    }
}

/// `c` without the run between segment `prev` and segment `next` (its interior vertices and
/// segments), with `mid` (vertices, each followed by a line) spliced in after the run's
/// first vertex, which becomes `new_a`; `new_b` takes the place of the vertex after it.
fn splice_run(
    c: &CycRing,
    prev: usize,
    next: usize,
    new_a: Point,
    mid: &[Point],
    new_b: Point,
) -> CycRing {
    let n = c.len();
    let mut verts = Vec::new();
    let mut segs = Vec::new();
    let mut covered = Vec::new();
    // Walk from `next` round to `prev`, then the replacement.
    let mut i = next;
    loop {
        verts.push(if i == next { new_b } else { c.verts[i] });
        segs.push(c.segs[i].clone());
        covered.push(c.covered[i]);
        if i == prev {
            break;
        }
        i = (i + 1) % n;
    }
    // Vertex a (moved) and the replacement's own vertices, joined by lines.
    verts.push(new_a);
    segs.push(Segment::Line(Point::new(0.0, 0.0)));
    covered.push(false);
    for &m in mid {
        verts.push(m);
        segs.push(Segment::Line(Point::new(0.0, 0.0)));
        covered.push(false);
    }
    // The last pushed line runs to `new_b`, the first vertex.
    CycRing {
        verts,
        segs,
        covered,
    }
}

/// The rings with run `a ..= b` replaced, best first: the corner of the owned lines on
/// either side, then a chord reaching [`REACH`] and half that under the cover, then a
/// plain chord. Only replacements that write fewer numbers than the run.
pub(super) fn replacements(c: &CycRing, a: usize, b: usize, e_now: &Region) -> Vec<Replaced> {
    let n = c.len();
    let run_len = if b >= a { b - a + 1 } else { b + n - a + 1 };
    if run_len >= n {
        return Vec::new();
    }
    let run_cost: f64 = (0..run_len).map(|o| c.seg((a + o) % n).params()).sum();
    let prev = (a + n - 1) % n; // owned segment ending at vertex a
    let next = (b + 1) % n; // owned segment starting at vertex b + 1
    let va = c.verts[a];
    let vb = c.verts[next];
    let mut out = Vec::new();

    let splice =
        |new_a: Point, mid: &[Point], new_b: Point| splice_run(c, prev, next, new_a, mid, new_b);

    let is_line = |i: usize| matches!(c.segs[i], Segment::Line(_));
    // 1. The corner where the owned lines on either side meet.
    if is_line(prev) && is_line(next) && prev != next {
        let p0 = c.verts[prev];
        let q1 = c.verts[(next + 1) % n];
        if let Some((x, s, t)) = intersect(p0, va, vb, q1) {
            // Beyond `va` along the incoming line and before `vb` along the outgoing one.
            if s > 1.0 && t < 0.0 {
                // The corner replaces both va and vb: the incoming line now ends at x and
                // the outgoing one starts there. Encoded as a zero-length line from x to x,
                // dropped below.
                let mut r = splice(x, &[], x);
                // `splice` put x first (as new_b) and last (as new_a), joined by a line of
                // zero length: drop that last vertex.
                r.verts.pop();
                r.segs.pop();
                r.covered.pop();
                if run_cost > 0.0 {
                    out.push((r, "corner"));
                }
            }
        }
    }
    // 2. A chord a margin under the cover, the owned lines extended to reach it; 3. a plain
    //    chord between the run's ends.
    for d in [REACH, 0.5 * REACH, 0.0] {
        // A plain chord over one line is that line.
        if d == 0.0 && run_len == 1 && matches!(c.segs[a], Segment::Line(_)) {
            continue;
        }
        let ta = tangent_at_end(c, prev);
        let tb = tangent_at_start(c, next);
        let (Some(ta), Some(tb)) = (ta, tb) else {
            continue;
        };
        let new_a = Point::new(va.x + d * ta.x, va.y + d * ta.y);
        let new_b = Point::new(vb.x - d * tb.x, vb.y - d * tb.y);
        // A line's end moves with its vertex; a curve keeps its end and gains a line.
        let mut mid = Vec::new();
        let a_vertex = if d > 0.0 && !is_line(prev) {
            mid.push(new_a);
            va
        } else {
            new_a
        };
        let b_vertex = if d > 0.0 && !is_line(next) {
            mid.push(new_b);
            vb
        } else {
            new_b
        };
        let r = splice(a_vertex, &mid, b_vertex);
        let new_cost: f64 = 2.0 * (mid.len() + 1) as f64;
        // No more than the run: a chord that costs what the run did still pays, because the
        // face then reaches under its cover and needs no underlap ([`crate::seams`]), which
        // adds vertices.
        if new_cost <= run_cost {
            out.push((r, "chord"));
        }
    }
    // 4. A straight run that continues its owned neighbours cannot be reached under by a
    //    chord: bulge it under the cover by [`UNDER`], with one vertex at its middle or two
    //    a taper in from its ends -- what the underlap would add.
    if run_len == 1 && is_line(a) {
        let len = va.dist(vb);
        if let (Some(dir), Some(nrm)) = (
            unit(Point::new(vb.x - va.x, vb.y - va.y)),
            outward_normal(va, vb, e_now),
        ) {
            let at = |t: f64| {
                Point::new(
                    va.x + t * dir.x + UNDER * nrm.x,
                    va.y + t * dir.y + UNDER * nrm.y,
                )
            };
            out.push((splice(va, &[at(0.5 * len)], vb), "bulge"));
            let t = TAPER.min(len / 3.0);
            if len > 2.0 * t {
                out.push((splice(va, &[at(t), at(len - t)], vb), "bulge"));
            }
        }
    }
    out
}

/// Corners a blur cut off, restored under the cover: each segment `k` of run `a ..= b`
/// between two lines is dropped, and the lines extended to meet, when they meet beyond the
/// end of the incoming one and before the start of the outgoing one. At an acute corner a
/// blur (anti-aliasing, a resampling filter, a lossy codec's) removes the tip, and the fit
/// writes the chamfer it leaves as one more segment; under a cover nobody can see the tip,
/// so the face takes the artist's corner back for free. First every such cut at once, then
/// each alone; each writes the numbers of the segments it drops fewer.
pub(super) fn corner_cuts(c: &CycRing, a: usize, b: usize) -> Vec<Replaced> {
    let n = c.len();
    let run_len = if b >= a { b - a + 1 } else { b + n - a + 1 };
    // The run's segments, by the vertex each starts at (indices shift as cuts are made).
    let starts: Vec<Point> = (0..run_len).map(|o| c.verts[(a + o) % n]).collect();
    let mut out = Vec::new();
    let mut all = c.clone();
    let mut cuts = 0;
    for &p in &starts {
        let Some(k) = all.verts.iter().position(|&q| q == p) else {
            continue;
        };
        if let Some(cut) = cut_corner(&all, k) {
            all = cut;
            cuts += 1;
        }
    }
    if cuts > 1 {
        out.push((all, "corner-cut"));
    }
    for o in 0..run_len {
        if let Some(cut) = cut_corner(c, (a + o) % n) {
            out.push((cut, "corner-cut"));
        }
    }
    out
}

/// One G1 cubic across run `a ..= b`, leaving its start along the incoming segment and
/// arriving at its end along the outgoing one: the boundary continued smoothly under the
/// cover between the two points where it goes under. The arms are tried as the circular
/// arc between the two tangents would set them, longer and shorter, and as the cubics whose
/// area and first moment match the run as it is now (`fit_cubic_moments`, the cubic that
/// hugs the cover's edge). Only when it writes no more numbers than the run.
pub(super) fn bridges(c: &CycRing, a: usize, b: usize) -> Vec<Replaced> {
    let n = c.len();
    let run_len = if b >= a { b - a + 1 } else { b + n - a + 1 };
    if run_len >= n {
        return Vec::new();
    }
    let run_cost: f64 = (0..run_len).map(|o| c.seg((a + o) % n).params()).sum();
    if run_cost < 6.0 {
        return Vec::new();
    }
    let prev = (a + n - 1) % n;
    let next = (b + 1) % n;
    let (Some(ta), Some(tb)) = (tangent_at_end(c, prev), tangent_at_start(c, next)) else {
        return Vec::new();
    };
    let va = c.verts[a];
    let vb = c.verts[next];
    let chord = va.dist(vb);
    if chord < 1e-6 {
        return Vec::new();
    }
    // The turn between the two tangents, and the circular arc's arm for it.
    let turn = (ta.x * tb.y - ta.y * tb.x)
        .det_atan2(ta.x * tb.x + ta.y * tb.y)
        .abs();
    let arm = if turn < 1e-6 {
        chord / 3.0
    } else {
        chord * (2.0 / 3.0) * (turn / 4.0).det_tan() / (turn / 2.0).det_sin()
    };
    let mut arms: Vec<(f64, f64)> = [1.0, 1.25, 0.8, 1.5]
        .iter()
        .map(|k| (k * arm, k * arm))
        .collect();
    // The cubics with the run's own area and first moment.
    let mut pts = vec![va];
    let mut i = a;
    loop {
        shape::flatten_segment(c.verts[i], &c.seg(i), &mut pts);
        if i == b {
            break;
        }
        i = (i + 1) % n;
    }
    let to_vec = |p: Point| inkvec_core::Vec2 { x: p.x, y: p.y };
    for (c1, c2) in inkvec_fit::multimodel::fit_cubic_moments(&pts, to_vec(ta), to_vec(tb)) {
        arms.push((c1.dist(va), c2.dist(vb)));
    }
    let mut out = Vec::new();
    for (d0, d1) in arms {
        if !(d0.is_finite() && d1.is_finite())
            || d0 <= 0.0
            || d1 <= 0.0
            || d0 > 2.0 * chord
            || d1 > 2.0 * chord
        {
            continue;
        }
        let c1 = Point::new(va.x + d0 * ta.x, va.y + d0 * ta.y);
        let c2 = Point::new(vb.x - d1 * tb.x, vb.y - d1 * tb.y);
        // The run's segments go; vertex a is joined to vertex b + 1 by the cubic.
        let mut verts = Vec::new();
        let mut segs = Vec::new();
        let mut covered = Vec::new();
        let mut j = next;
        loop {
            verts.push(c.verts[j]);
            segs.push(c.segs[j].clone());
            covered.push(c.covered[j]);
            if j == prev {
                break;
            }
            j = (j + 1) % n;
        }
        verts.push(va);
        segs.push(Segment::Cubic(c1, c2, vb));
        covered.push(false);
        out.push((
            CycRing {
                verts,
                segs,
                covered,
            },
            "bridge",
        ));
    }
    out
}

/// Ring `c` with segment `k` dropped and the lines either side extended to their meeting
/// point, or `None` when either neighbour is not a line, the ring would fall below three
/// segments, or the lines do not meet ahead of the incoming one and behind the outgoing one.
fn cut_corner(c: &CycRing, k: usize) -> Option<CycRing> {
    let n = c.len();
    if n < 4 {
        return None;
    }
    let prev = (k + n - 1) % n;
    let next = (k + 1) % n;
    if !matches!(c.segs[prev], Segment::Line(_)) || !matches!(c.segs[next], Segment::Line(_)) {
        return None;
    }
    let (p0, p1) = (c.verts[prev], c.verts[k]);
    let (q0, q1) = (c.verts[next], c.verts[(next + 1) % n]);
    let (x, s, t) = intersect(p0, p1, q0, q1)?;
    if !(s > 1.0 && t < 0.0) {
        return None;
    }
    let mut out = c.clone();
    // Vertex k becomes the corner; vertex k + 1 and segment k go. The segment now leaving
    // vertex k is the old segment k + 1, a line re-targeted to its own end by `seg`.
    out.verts[k] = x;
    out.segs[k] = c.segs[next].clone();
    out.covered[k] = c.covered[next];
    out.verts.remove(next);
    out.segs.remove(next);
    out.covered.remove(next);
    Some(out)
}

/// The unit normal of the chord `p → q` pointing away from the face (`e_now`).
fn outward_normal(p: Point, q: Point, e_now: &Region) -> Option<Point> {
    let d = unit(Point::new(q.x - p.x, q.y - p.y))?;
    let nrm = Point::new(-d.y, d.x);
    let mid = Point::new(0.5 * (p.x + q.x), 0.5 * (p.y + q.y));
    let probe = Point::new(mid.x + 0.35 * nrm.x, mid.y + 0.35 * nrm.y);
    Some(if e_now.contains(probe) {
        Point::new(-nrm.x, -nrm.y)
    } else {
        nrm
    })
}

/// The unit direction a segment leaves vertex `i` in.
fn tangent_at_start(c: &CycRing, i: usize) -> Option<Point> {
    let a = c.verts[i];
    let s = c.seg(i);
    let q = match s {
        Segment::Line(p) => p,
        Segment::Cubic(c1, c2, p) => [c1, c2, p].into_iter().find(|q| q.dist(a) > 1e-9)?,
        Segment::Arc { .. } => point_on(a, &s, 0.01),
    };
    unit(Point::new(q.x - a.x, q.y - a.y))
}

/// The unit direction a segment arrives at its end in.
fn tangent_at_end(c: &CycRing, i: usize) -> Option<Point> {
    let a = c.verts[i];
    let s = c.seg(i);
    let e = s.end();
    let q = match s {
        Segment::Line(_) => a,
        Segment::Cubic(c1, c2, _) => [c2, c1, a].into_iter().find(|q| q.dist(e) > 1e-9)?,
        Segment::Arc { .. } => point_on(a, &s, 0.99),
    };
    unit(Point::new(e.x - q.x, e.y - q.y))
}

fn unit(v: Point) -> Option<Point> {
    let l = v.x.det_hypot(v.y);
    (l > 1e-12).then(|| Point::new(v.x / l, v.y / l))
}

/// The intersection of line `p0 → p1` with line `q0 → q1`: the point, and its parameters
/// `s` on the first (0 at `p0`, 1 at `p1`) and `t` on the second (0 at `q0`, 1 at `q1`).
fn intersect(p0: Point, p1: Point, q0: Point, q1: Point) -> Option<(Point, f64, f64)> {
    let (dx, dy) = (p1.x - p0.x, p1.y - p0.y);
    let (ex, ey) = (q1.x - q0.x, q1.y - q0.y);
    let den = dx * ey - dy * ex;
    let scale = (dx.det_hypot(dy) * ex.det_hypot(ey)).max(1e-12);
    if den.abs() < 1e-6 * scale {
        return None;
    }
    let (fx, fy) = (q0.x - p0.x, q0.y - p0.y);
    let s = (fx * ey - fy * ex) / den;
    let t = (fx * dy - fy * dx) / den;
    Some((Point::new(p0.x + s * dx, p0.y + s * dy), s, t))
}
