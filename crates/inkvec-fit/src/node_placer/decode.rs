//! From one label per point to the nodes of a path.

use super::{unit, Contour, NodeKind, Options, PointLabel};
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Polyline, Vec2};

/// Nodes closer than this along the contour are one node: the first is kept.
const APART: usize = 3;
/// A corner must turn at least this much (radians) at a measured point to be moved to it.
const SHARP: f64 = 0.25;

/// A node of the proposed path.
#[derive(Debug, Clone, Copy)]
pub(super) struct Node {
    /// Which contour point it was read at.
    pub at: usize,
    /// Where it is, in the boundary's coordinates.
    pub p: Point,
    /// Whether its two handles should have equal length.
    pub symmetric: bool,
    /// Unit direction arriving.
    pub tin: Vec2,
    /// Unit direction leaving.
    pub tout: Vec2,
}

/// The nodes `labels` ask for, in contour order: local peaks of the node probability above
/// the threshold, moved to the nearest measured point (the sharpest near one, for a
/// corner). An open contour always gets its two ends as corners.
pub(super) fn nodes(
    poly: &Polyline,
    contour: &Contour,
    labels: &[PointLabel],
    opts: &Options,
) -> Vec<Node> {
    let n = labels.len();
    let snap = opts.axis_snap_deg.to_radians();
    let reach = 1.5 / contour.scale.max(0.25);
    let mut out: Vec<Node> = Vec::new();
    for at in 0..n {
        let near_end = !contour.closed && (at < APART || at + APART >= n);
        let too_close = out.last().is_some_and(|last| at - last.at < APART);
        if near_end || too_close || !is_peak(labels, at, contour.closed, opts.threshold) {
            continue;
        }
        let corner = labels[at].kind == NodeKind::Corner;
        let p = nearest_measured(poly, contour.points[at], corner, reach);
        out.push(node(&labels[at], at, p, snap));
    }
    if !contour.closed {
        let end = |at: usize, p: Point| {
            let mut label = labels[at];
            label.kind = NodeKind::Corner;
            node(&label, at, p, snap)
        };
        out.insert(0, end(0, poly.points[0]));
        out.push(end(n - 1, poly.points[poly.points.len() - 1]));
    }
    out
}

/// Whether the node probability at `at` is above `threshold` and no neighbour's is higher.
fn is_peak(labels: &[PointLabel], at: usize, closed: bool, threshold: f32) -> bool {
    let n = labels.len();
    let value = |i: usize| labels[i % n].node;
    let p = value(at);
    let before = if at > 0 || closed {
        value(at + n - 1)
    } else {
        0.0
    };
    let after = if at + 1 < n || closed {
        value(at + 1)
    } else {
        0.0
    };
    p > threshold && p >= before && p >= after
}

/// The node `label` describes, put at `p`. A smooth node gets one direction, the mean of
/// the two predicted; directions within `snap` radians of an axis are put on it.
fn node(label: &PointLabel, at: usize, p: Point, snap: f64) -> Node {
    let (mut tin, mut tout) = (label.tin, label.tout);
    if label.kind != NodeKind::Corner {
        if let Some(mean) = unit(Vec2 {
            x: tin.x + tout.x,
            y: tin.y + tout.y,
        }) {
            (tin, tout) = (mean, mean);
        }
    }
    Node {
        at,
        p,
        symmetric: label.kind == NodeKind::Symmetric,
        tin: on_axis(tin, snap),
        tout: on_axis(tout, snap),
    }
}

/// `u`, or the horizontal or vertical direction within `snap` radians of it.
fn on_axis(u: Vec2, snap: f64) -> Vec2 {
    let axis = if u.x.abs() >= u.y.abs() {
        Vec2 {
            x: 1f64.copysign(u.x),
            y: 0.0,
        }
    } else {
        Vec2 {
            x: 0.0,
            y: 1f64.copysign(u.y),
        }
    };
    if u.cross(axis).abs().det_atan2(u.dot(axis)) <= snap {
        axis
    } else {
        u
    }
}

/// The measured point nearest `p` within `reach` px, or `p` when there is none. A corner
/// goes to the sharpest measured corner in reach instead, nearer ones preferred, because
/// even resampling cuts corners.
fn nearest_measured(poly: &Polyline, p: Point, corner: bool, reach: f64) -> Point {
    let n = poly.points.len();
    let mut nearest = (reach * reach, p);
    let mut sharpest = (f64::NEG_INFINITY, None);
    for (i, &q) in poly.points.iter().enumerate() {
        let (dx, dy) = (q.x - p.x, q.y - p.y);
        let d2 = dx * dx + dy * dy;
        if d2 > reach * reach {
            continue;
        }
        if d2 < nearest.0 {
            nearest = (d2, q);
        }
        if corner && (poly.closed || (i > 0 && i + 1 < n)) {
            let before = q - poly.points[(i + n - 1) % n];
            let after = poly.points[(i + 1) % n] - q;
            let turn = before.cross(after).det_atan2(before.dot(after)).abs();
            let score = turn - 0.15 * d2.sqrt();
            if turn > SHARP && score > sharpest.0 {
                sharpest = (score, Some(q));
            }
        }
    }
    sharpest.1.unwrap_or(nearest.1)
}
