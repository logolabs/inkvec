//! Four shapes that meet in one point, drawn so.
//!
//! The planar map is cut along pixel sides, and there four faces seldom meet in one corner: two of
//! them touch along a side or two, and the corner comes out as two junctions with a boundary between
//! them that is shorter than a pixel. Every one of the four outlines then has a point too many. The
//! refit moves both junctions to where the pixels want them, never on top of each other.
//!
//! So before the refit the two become one: one node of the map, half way, which every boundary there
//! ends in, and the refit places it. The boundary between them is left without length.
//!
//! The end of a thin line that touches a shape looks the same to the map, two junctions close
//! together, and closing it would sharpen the line to a point. There the line's two sides leave
//! side by side, where at a crossing no two do ([`BESIDE`]).
//!
//! And two outlines may really end on a third within a pixel of each other. Only the pixels know, so
//! they are asked ([`worth`]): the drawing is refitted both ways, and two junctions become one where
//! that leaves no more error around them than the numbers it saves are worth. Without that question,
//! `noto-emoji/emoji_u1f469_1f3fe_200d_1faef_200d_1f469_1f3fd` got five flaws more at 128 px.

use inkvec_core::Vec2;
use std::collections::BTreeMap;

use super::*;
use inkvec_fit::FitConfig;

/// A boundary between two junctions that is shorter than this is none, px.
const SHORT: f64 = 1.5;
/// Two boundaries whose directions are closer than this, as a cosine, leave side by side.
const BESIDE: f64 = 0.85;
/// How many measured points along a boundary its direction is read, a pixel each or so.
const AHEAD: usize = 6;
/// How far around a junction its error is looked at, px.
const AROUND: usize = 3;

/// An end of a boundary: which, and whether it is where it stops.
type End = (usize, bool);

/// The direction a boundary leaves its end in.
fn leaving(map: &PlanarMap, (k, stops): End) -> Option<Vec2> {
    let points = &map.edges[k].points;
    let ahead = AHEAD.min(points.len().checked_sub(1)?);
    let (from, to) = if stops {
        (points[points.len() - 1], points[points.len() - 1 - ahead])
    } else {
        (points[0], points[ahead])
    };
    let v = to - from;
    let long = v.norm();
    (long > 1.0).then(|| Vec2 {
        x: v.x / long,
        y: v.y / long,
    })
}

/// The boundaries that [`weld()`] may do away with because the pixels allow it. `drawing` is as the
/// curves were fitted; it and the map are left as they are.
pub fn worth(
    map: &PlanarMap,
    target: &Target,
    cfg: &FitConfig,
    drawing: &Drawing,
    mirror: &Mirror,
) -> Vec<usize> {
    let (mut one, mut joined) = (map.clone(), drawing.clone());
    let tried = weld(&mut one, &mut joined.0, &joined.1, |_| true).0;
    if tried.is_empty() {
        return tried;
    }
    let at: Vec<Point> = tried.iter().map(|&k| joined.0[k].start).collect();
    let mut apart = drawing.clone();
    let ((), ()) = rayon::join(
        || drop(refit(map, target, &mut apart.0, &mut apart.1, mirror)),
        || drop(refit(&one, target, &mut joined.0, &mut joined.1, mirror)),
    );
    let left =
        |map: &PlanarMap, drawing: &Drawing| pieces::error_left(map, target, cfg, drawing, mirror);
    let (Some(two), Some(one)) = (left(map, &apart), left(&one, &joined)) else {
        return Vec::new();
    };
    let near = |error: &[f32], p: Point| -> f64 {
        let (x, y) = (p.x.round().max(0.0) as usize, p.y.round().max(0.0) as usize);
        let rows = y.saturating_sub(AROUND)..(y + AROUND + 1).min(map.height);
        let cells = move |x: usize| x.saturating_sub(AROUND)..(x + AROUND + 1).min(map.width);
        rows.flat_map(|r| cells(x).map(move |c| r * map.width + c))
            .map(|c| f64::from(error[c].max(0.0)))
            .sum()
    };
    let pays = |&(k, p): &(usize, Point)| {
        let worse = 0.5 * (near(&one, p) - near(&two, p));
        worse <= 2.0 * pieces::price(map, target, cfg, k)
    };
    (tried.into_iter().zip(at).filter(pays).map(|(k, _)| k)).collect()
}

/// Make one junction of every two that a boundary shorter than [`SHORT`] parts, if it is one that
/// `of` picks, in the map and in the drawing. Their boundaries stay in the map, without length; what is
/// drawn along them is no piece at all once the refit is done ([`Welded::settle`]).
pub fn weld(
    map: &mut PlanarMap,
    fitted: &mut [FittedPath],
    prims: &[Option<PrimitiveFit>],
    of: impl Fn(usize) -> bool,
) -> Welded {
    let mut ends: BTreeMap<u32, Vec<End>> = BTreeMap::new();
    for (k, e) in map.edges.iter().enumerate().filter(|(_, e)| !e.closed) {
        ends.entry(e.start_node).or_default().push((k, false));
        ends.entry(e.end_node).or_default().push((k, true));
    }
    let mut welded = Welded(Vec::new());
    for k in 0..map.edges.len() {
        let e = &map.edges[k];
        let (a, b) = (e.start_node, e.end_node);
        let p = &fitted[k];
        let (from, to) = (p.start, vertex(p));
        if !of(k) || e.closed || a == b || prims[k].is_some() || from.dist(to) >= SHORT || long(p) {
            continue;
        }
        let others = |node: u32| -> Option<Vec<End>> {
            let at: Vec<End> = (ends.get(&node)?.iter().copied())
                .filter(|&(j, _)| j != k)
                .collect();
            let plain = |&(j, _): &End| {
                let e = &map.edges[j];
                e.left != band::OUT && e.right != band::OUT && prims[j].is_none()
            };
            (at.len() == 2 && at.iter().all(plain)).then_some(at)
        };
        let (Some(here), Some(there)) = (others(a), others(b)) else {
            continue;
        };
        let mut apart = true;
        for (x, y) in here.iter().flat_map(|x| there.iter().map(move |y| (x, y))) {
            let ways = (leaving(map, *x), leaving(map, *y));
            apart &= x.0 != y.0 && matches!(ways, (Some(u), Some(v)) if u.dot(v) < BESIDE);
        }
        if !apart {
            continue;
        }
        let mid = Point::new(0.5 * (from.x + to.x), 0.5 * (from.y + to.y));
        for &(j, stops) in here.iter().chain(&there) {
            pull(&mut fitted[j], stops, mid);
        }
        for &(j, stops) in &there {
            let e = &mut map.edges[j];
            *(if stops {
                &mut e.end_node
            } else {
                &mut e.start_node
            }) = a;
        }
        map.edges[k].end_node = a;
        fitted[k] = FittedPath {
            start: mid,
            segments: vec![Segment::Line(mid)],
            closed: false,
        };
        // Four meet there now, so no other is welded to it.
        ends.remove(&a);
        ends.remove(&b);
        welded.0.push(k);
    }
    welded
}

/// The boundaries that [`weld()`] left without length.
pub struct Welded(Vec<usize>);

impl Welded {
    /// How many.
    pub fn count(&self) -> usize {
        self.0.len()
    }

    /// Draw nothing along them.
    pub fn settle(&self, fitted: &mut [FittedPath]) {
        for &k in &self.0 {
            fitted[k].segments.clear();
        }
    }
}

/// Where a path ends.
fn vertex(p: &FittedPath) -> Point {
    p.segments.last().map_or(p.start, Segment::end)
}

/// Whether a path goes further than its ends are apart.
fn long(p: &FittedPath) -> bool {
    let mut at = p.start;
    let mut sum = 0.0;
    for s in &p.segments {
        sum += at.dist(s.end());
        at = s.end();
    }
    sum >= 1.5 * SHORT
}

/// Move one end of a path to `to`, the handle there with it.
fn pull(p: &mut FittedPath, stops: bool, to: Point) {
    let by = to - if stops { vertex(p) } else { p.start };
    let moved = |c: Point| Point::new(c.x + by.x, c.y + by.y);
    if stops {
        match p.segments.last_mut() {
            Some(Segment::Cubic(_, c, end)) => (*c, *end) = (moved(*c), to),
            Some(Segment::Line(end) | Segment::Arc { end, .. }) => *end = to,
            None => {}
        }
    } else {
        p.start = to;
        if let Some(Segment::Cubic(c, ..)) = p.segments.first_mut() {
            *c = moved(*c);
        }
    }
}

#[cfg(test)]
mod tests;
