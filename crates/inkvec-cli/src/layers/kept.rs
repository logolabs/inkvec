//! The edges a completion leaves as they are.
//!
//! A face's outline goes under its covers in several places, and a cheaper piece is not found
//! for each. Where none is, the edge is written as it would be without a completion: moved
//! half a pixel under its cover by the underlap ([`crate::seams`]) where a seam would show,
//! and as it was fitted elsewhere. Nothing more is asked of it than of the drawing without
//! completions, so one run that cannot be replaced does not cost the face the others.

use inkvec_core::Point;
use inkvec_fit::curves::Segment;
use inkvec_fit::FittedPath;

use super::region::{Region, DY};
use super::runs::{params, CycRing};
use super::shape::{self, EndCap, JoinKind};
use super::{Input, UNDER};
use crate::seams::Overrides;

/// One edge of a ring as the ring walks it, and as the underlap would write it.
pub(super) struct Edge<'a> {
    /// The ring it is on, among those the face draws.
    pub(super) ring: usize,
    path: FittedPath,
    moved: Option<&'a FittedPath>,
}

impl Edge<'_> {
    /// How many numbers the underlap adds to it.
    pub(super) fn added(&self) -> f64 {
        self.moved
            .map_or(0.0, |m| params(&m.segments) - params(&self.path.segments))
    }

    /// Where the edge starts in a ring that still has every piece of it.
    pub(super) fn find(&self, c: &CycRing) -> Option<usize> {
        let (n, m) = (c.len(), self.path.segments.len());
        let same = |a: &Segment, b: &Segment| match (a, b) {
            (Segment::Cubic(a, b, _), Segment::Cubic(x, y, _)) => a == x && b == y,
            (Segment::Line(_), Segment::Line(_)) => true,
            (Segment::Arc { rx: a, ry: b, .. }, Segment::Arc { rx: x, ry: y, .. }) => {
                a == x && b == y
            }
            _ => false,
        };
        (0..n).filter(|_| m <= n).find(|&i| {
            c.verts[i].dist(self.path.start) < SAME
                && self.path.segments.iter().enumerate().all(|(k, s)| {
                    let j = (i + k) % n;
                    same(&c.segs[j], s) && c.verts[(j + 1) % n].dist(s.end()) < SAME
                })
        })
    }

    /// Half the reach and a scan line round the edge.
    fn band(&self) -> Region {
        let points = shape::flatten_path(&self.path);
        let path = FittedPath {
            start: self.path.start,
            segments: points[1..].iter().map(|&p| Segment::Line(p)).collect(),
            closed: false,
        };
        let width = 2.0 * (UNDER + DY);
        shape::stroke_band(&[path], width, EndCap::Round, JoinKind::Round)
    }
}

/// Points closer than this are the same vertex, px.
const SAME: f64 = 1e-6;

/// The edges of the rings face `f` draws, with where `lap` moves them.
pub(super) fn edges<'a>(inp: &Input, f: usize, lap: &'a Overrides) -> Vec<Edge<'a>> {
    let mut out = Vec::new();
    for (ring, &k) in inp.outer[f].iter().enumerate() {
        for &(e, back) in &inp.order[f][k] {
            let path = &inp.fitted[e];
            if !path.segments.is_empty() {
                out.push(Edge {
                    ring,
                    path: if back { path.reversed() } else { path.clone() },
                    moved: lap.get(&(f, e)),
                });
            }
        }
    }
    out
}

/// Writes the edges that are still whole as the underlap does. Returns the lower bound with
/// nothing asked along them but what the face shows: `need` outside their bands.
pub(super) fn keep(edges: &[Edge], cyc: &mut [CycRing], need: &Region) -> Region {
    let mut need = need.clone();
    for edge in edges {
        let ring = &mut cyc[edge.ring];
        let Some(i) = edge.find(ring) else {
            continue;
        };
        need = need.minus(&edge.band());
        if let Some(moved) = edge.moved {
            replace(ring, i, edge.path.segments.len(), moved);
        }
    }
    need
}

/// Pieces `i .. i + n` of a ring replaced by an edge's.
fn replace(c: &mut CycRing, i: usize, n: usize, edge: &FittedPath) {
    let len = c.len();
    let mut starts: Vec<Point> = vec![edge.start];
    starts.extend(edge.segments.iter().map(Segment::end));
    let rest: Vec<usize> = (n..len).map(|k| (i + k) % len).collect();
    // The edge's end is where the next piece starts, or, all the way round, its own start.
    let ends_at = starts.pop().filter(|_| !rest.is_empty());
    let mut segs = edge.segments.clone();
    starts.extend(ends_at);
    starts.extend(rest.iter().skip(1).map(|&j| c.verts[j]));
    segs.extend(rest.iter().map(|&j| c.segs[j].clone()));
    *c = CycRing {
        covered: vec![false; segs.len()],
        verts: starts,
        segs,
    };
}
