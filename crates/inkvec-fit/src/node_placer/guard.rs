//! The checks a proposal must pass to replace the dynamic program's fit.

use super::{Options, Reject};
use crate::curves::{arc_ellipse_center, cubic_self_intersects, sample_run, Segment};
use crate::multimodel::{path_chi2, path_max_deviation};
use crate::nearest::{BoxTree, Piece};
use crate::{FitConfig, FittedPath};
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Polyline, Vec2};

/// The least deviation (px) a proposal is held to, however good the fit it replaces.
const MIN_DEV: f64 = 0.16;

/// The fit to beat, measured once.
pub(super) struct Guard<'a> {
    poly: &'a Polyline,
    opts: &'a Options,
    params: f64,
    chi2: f64,
    turning: f64,
    /// Most any measured point may be from the proposal, or the proposal from the points.
    pub(super) max_dev: f64,
}

impl<'a> Guard<'a> {
    pub(super) fn new(poly: &'a Polyline, fit: &FittedPath, opts: &'a Options) -> Self {
        Self {
            poly,
            opts,
            params: fit.params(),
            chi2: path_chi2(poly, fit),
            turning: turning(fit),
            max_dev: (path_max_deviation(poly, fit) + opts.max_dev_slack_px).max(MIN_DEV),
        }
    }

    /// Whether `path` may replace the fit; the first check that fails, if not. Cheap
    /// checks run first. A distance that is not a number fails.
    pub(super) fn check(&self, path: &FittedPath, cfg: &FitConfig) -> Result<(), Reject> {
        let need = |ok: bool, why: Reject| if ok { Ok(()) } else { Err(why) };
        let within = |d: f64| d <= self.max_dev;
        need(!has_loop(path), Reject::Loop)?;
        let params = path.params();
        need(
            params <= self.params + self.opts.max_param_delta,
            Reject::Params,
        )?;
        need(
            turning(path) <= self.opts.max_turning_ratio * self.turning + 0.05,
            Reject::Turning,
        )?;
        need(
            within(path_max_deviation(self.poly, path)),
            Reject::Deviation,
        )?;
        need(within(stray(self.poly, path)), Reject::Stray)?;
        let chi2 = path_chi2(self.poly, path);
        need(
            chi2 <= self.opts.max_chi2_ratio * self.chi2 + 4.0,
            Reject::Chi2,
        )?;
        let saved = self.params - params + self.opts.human_bonus;
        need(
            0.5 * (chi2 - self.chi2) <= cfg.lambda * saved,
            Reject::Price,
        )
    }
}

/// Whether any cubic of `path` crosses itself.
fn has_loop(path: &FittedPath) -> bool {
    let mut from = path.start;
    path.segments.iter().any(|s| {
        let p0 = std::mem::replace(&mut from, s.end());
        matches!(*s, Segment::Cubic(a, b, p) if cubic_self_intersects(p0, a, b, p))
    })
}

/// Greatest distance (px) from `path`, sampled every half pixel, to the polyline: catches a
/// bulge between two measured points.
fn stray(poly: &Polyline, path: &FittedPath) -> f64 {
    let n = poly.points.len();
    let side = |i: usize| (poly.points[i], poly.points[(i + 1) % n]);
    let sides = if poly.closed { n } else { n - 1 };
    let tree = BoxTree::new(
        (0..sides)
            .map(|i| Piece::around(&[side(i).0, side(i).1], 1.0))
            .collect(),
    );
    sample_run(path.start, &path.segments, 0.5)
        .into_iter()
        .map(|q| tree.min_by(q, |i| side_dist2(q, side(i))))
        .fold(0.0, f64::max)
        .sqrt()
}

/// Squared distance from `q` to a line segment.
fn side_dist2(q: Point, (a, b): (Point, Point)) -> f64 {
    let (d, v) = (b - a, q - a);
    let len2 = d.dot(d);
    let t = if len2 > 1e-24 {
        (v.dot(d) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let off = Vec2 {
        x: v.x - t * d.x,
        y: v.y - t * d.y,
    };
    off.dot(off)
}

/// Total turning (radians) of the path's control polygon, arcs as short chords: the
/// quantity the benchmark's `turning` measures.
pub(super) fn turning(path: &FittedPath) -> f64 {
    let mut polygon = vec![path.start];
    let mut from = path.start;
    for s in &path.segments {
        match *s {
            Segment::Line(p) => polygon.push(p),
            Segment::Cubic(a, b, p) => polygon.extend([a, b, p]),
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end,
            } => {
                let arc = arc_ellipse_center(from, rx, ry, phi, large_arc, sweep, end);
                let steps = ((arc.delta.abs() / 0.25).ceil() as usize).clamp(2, 32);
                polygon.extend(
                    (1..steps).map(|i| arc.at(arc.theta1 + arc.delta * i as f64 / steps as f64)),
                );
                polygon.push(end);
            }
        }
        from = s.end();
    }
    let sides: Vec<Vec2> = polygon
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|v| v.norm() > 1e-6)
        .collect();
    let joins = sides.len().saturating_sub(usize::from(!path.closed));
    (0..joins)
        .map(|i| {
            let (a, b) = (sides[i], sides[(i + 1) % sides.len()]);
            a.cross(b).det_atan2(a.dot(b)).abs()
        })
        .sum()
}
