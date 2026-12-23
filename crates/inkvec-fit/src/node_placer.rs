//! Node placement proposed by a trained network, refitted and checked by the fitter.
//!
//! The network (`node_placer_v2.onnx`) was trained on real Inkvec boundaries to say, for
//! every measured point about a pixel apart, whether an artist would put a node there, of
//! which kind, with which tangents, and whether a line or a curve leaves it. This module is
//! everything around the network and links no ML runtime:
//!
//! 1. [`Contour`]: the boundary resampled at even spacing, as the
//!    [`Window`] the network reads, and its input features.
//! 2. [`Window::read`]: the network's raw output as one [`PointLabel`] per point.
//! 3. [`propose`]: nodes picked from the labels, every span between two nodes refitted to
//!    the measured points (`refit.rs`), and the result compared with the dynamic program's
//!    own fit (`guard.rs`).
//!
//! The proposal replaces the fit only when it passes every check, and a refused one says
//! which check refused it ([`Reject`]). The checks allow some loss: the proposal may sit
//! [`Options::max_dev_slack_px`] further from the points and cost up to
//! [`Options::human_bonus`] parameters more than the fit it replaces.
//!
//! Boundaries that are straight, short, on the image frame or mirror-symmetric are never
//! offered; the caller (`inkvec-cli`'s `node_placer`) leaves those out.

use crate::curves::Segment;
use crate::{FitConfig, FittedPath};
use inkvec_core::{Point, Polyline, Vec2};

mod decode;
mod features;
mod guard;
mod refit;
#[cfg(test)]
mod tests;

pub use features::{Contour, Window, GEOM_DIM, MAX_LEN};

/// Settings of the decoder and the checks.
///
/// The checks' defaults were chosen on half of the 246 screen icons at 512 px and confirmed
/// on the other half: node F1 0.4773 against 0.4730 with the model card's own settings
/// (2, 0.14, 1.3, 2, 1.03) and 0.4648 without the placer. They were not tuned at 128 px,
/// where they fail the gate's turning limit on the second half (2.2 % worse, 3.5 % at the
/// upper bound). Looser ones (turning 1.6, chi-square 8) gain little more and cost turning;
/// with no checks at all F1 is best (0.5334 against 0.5132 on the first half) but the
/// colour error is 45 % higher.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// A point is a node when `1 - p(no node)` is above this (and is a local peak).
    pub threshold: f32,
    /// Parameters a proposal may cost, all told, beyond the fit it replaces.
    pub human_bonus: f64,
    /// How much further (px) from the points the proposal's worst point may be.
    pub max_dev_slack_px: f64,
    /// Most the proposal's chi-square may be, as a multiple of the fit's (plus 4).
    pub max_chi2_ratio: f64,
    /// Most parameters the proposal may write beyond the fit's.
    pub max_param_delta: f64,
    /// Most the proposal's control polygon may turn, as a multiple of the fit's (plus 0.05
    /// radians).
    pub max_turning_ratio: f64,
    /// A tangent within this many degrees of horizontal or vertical is made exactly so.
    pub axis_snap_deg: f64,
    /// Boundaries with fewer measured points are not offered to the network.
    pub min_points: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            threshold: 0.22,
            human_bonus: 12.0,
            max_dev_slack_px: 0.30,
            max_chi2_ratio: 3.0,
            max_param_delta: 12.0,
            max_turning_ratio: 1.3,
            axis_snap_deg: 2.0,
            min_points: 16,
        }
    }
}

impl Options {
    /// The defaults with `key=value` pairs from a comma-separated list applied: `thr`,
    /// `bonus`, `slack`, `chi2r`, `pdelta`, `turn`, `snap`, `min_pts`. An unknown key or a value
    /// that does not parse is an error.
    pub fn parse(list: &str) -> Result<Self, String> {
        fn num<T: std::str::FromStr>(key: &str, v: &str) -> Result<T, String> {
            v.parse().map_err(|_| format!("bad value {v:?} for {key}"))
        }
        let mut o = Self::default();
        for item in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (k, v) = item
                .split_once('=')
                .ok_or_else(|| format!("{item:?} is not key=value"))?;
            let (k, v) = (k.trim(), v.trim());
            match k {
                "thr" => o.threshold = num(k, v)?,
                "bonus" => o.human_bonus = num(k, v)?,
                "slack" => o.max_dev_slack_px = num(k, v)?,
                "chi2r" => o.max_chi2_ratio = num(k, v)?,
                "pdelta" => o.max_param_delta = num(k, v)?,
                "turn" => o.max_turning_ratio = num(k, v)?,
                "snap" => o.axis_snap_deg = num(k, v)?,
                "min_pts" => o.min_points = num(k, v)?,
                _ => return Err(format!("unknown key {k:?}")),
            }
        }
        Ok(o)
    }
}

/// What a node is, in the order the network numbers them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    /// The direction breaks.
    Corner,
    /// The direction carries through; the handles may differ in length.
    Smooth,
    /// Smooth, with handles of equal length.
    Symmetric,
}

/// The network's answer for one point of a [`Contour`].
#[derive(Debug, Clone, Copy)]
pub struct PointLabel {
    /// Probability that an artist puts a node here.
    pub node: f32,
    /// The likeliest kind, if it is one.
    pub kind: NodeKind,
    /// Whether the segment through here is a straight line.
    pub line: bool,
    /// Unit direction of travel arriving here, in the image frame.
    pub tin: Vec2,
    /// Unit direction of travel leaving here.
    pub tout: Vec2,
}

/// Why a proposal was refused. The checks run in this order and the first failure counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reject {
    /// Fewer than two nodes on a closed boundary, or labels that do not fit the contour.
    TooFewNodes,
    /// A refitted cubic crosses itself.
    Loop,
    /// More parameters than [`Options::max_param_delta`] allows.
    Params,
    /// Turning above [`Options::max_turning_ratio`].
    Turning,
    /// A measured point is too far from the proposal.
    Deviation,
    /// The proposal strays too far from the measured points.
    Stray,
    /// Chi-square above [`Options::max_chi2_ratio`].
    Chi2,
    /// Costs more than the fit by the fitter's own objective, after the bonus.
    Price,
}

impl Reject {
    /// Every reason, in the order the checks run.
    pub const ALL: [Reject; 8] = [
        Reject::TooFewNodes,
        Reject::Loop,
        Reject::Params,
        Reject::Turning,
        Reject::Deviation,
        Reject::Stray,
        Reject::Chi2,
        Reject::Price,
    ];

    /// A short name for the stage line.
    pub fn name(self) -> &'static str {
        match self {
            Reject::TooFewNodes => "nodes",
            Reject::Loop => "loop",
            Reject::Params => "params",
            Reject::Turning => "turning",
            Reject::Deviation => "deviation",
            Reject::Stray => "stray",
            Reject::Chi2 => "chi2",
            Reject::Price => "price",
        }
    }
}

/// Whether the network has anything to add to `fit`: a boundary drawn with straight lines
/// only is left to the dynamic program.
pub fn has_curves(fit: &FittedPath) -> bool {
    fit.segments.iter().any(|s| !matches!(s, Segment::Line(_)))
}

/// `labels` (one per point of `contour`, the resampled `poly`) turned into a path, if it
/// passes every check against `fit`, the dynamic program's path for the same `poly`.
pub fn propose(
    poly: &Polyline,
    contour: &Contour,
    labels: &[PointLabel],
    fit: &FittedPath,
    cfg: &FitConfig,
    opts: &Options,
) -> Result<FittedPath, Reject> {
    if labels.len() != contour.points.len() {
        return Err(Reject::TooFewNodes);
    }
    let nodes = decode::nodes(poly, contour, labels, opts);
    if nodes.len() < 2 {
        return Err(Reject::TooFewNodes);
    }
    let guard = guard::Guard::new(poly, fit, opts);
    let path = refit::path(contour, labels, &nodes, guard.max_dev);
    guard.check(&path, cfg)?;
    Ok(path)
}

/// `p` moved `scale` times `v`.
fn along(p: Point, v: Vec2, scale: f64) -> Point {
    Point::new(p.x + v.x * scale, p.y + v.y * scale)
}

/// `v` at unit length, or `None` when it is too short to have a direction.
fn unit(v: Vec2) -> Option<Vec2> {
    let n = v.norm();
    (n > 1e-9).then(|| Vec2 {
        x: v.x / n,
        y: v.y / n,
    })
}
