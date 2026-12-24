//! Faces the curve fit collapsed: finding them, and refitting their edges.
//!
//! # The defect
//!
//! The fit's dynamic program prices a line over a span by the misfit of the best *free*
//! line through the span's points (`inkvec_fit::multimodel`), but the line it writes joins
//! the span's end points. In the middle of a boundary the two agree, because a vertex
//! between two lines is moved to where the fitted lines meet. At a junction they do not: the
//! end of an open edge is fixed, and carries the junction's sigma of 0.5 px against about
//! 0.05 px along the edge, so the free line may pass it at little cost. On an edge of a few
//! points the written line can then miss the interior points by whole pixels. When every
//! edge of a small face is written as the line between the same two junctions, the face
//! encloses nothing and [`super::nesting`] drops it: the dark eye of noto-emoji's runner
//! (`emoji_u1f3c3_200d_2642`, about 2x4 px at 128 px) came back halved in one version of the
//! tracer and missing in another. The crossing repair can do the same, since its refits are
//! made and chosen at the same price.
//!
//! Pricing every such line as it is written was tried in the program itself, and rejected:
//! on 50 gate icons it wrote 4.2 % more numbers and took the turning gap from 1.52 to 2.13
//! (1.4 % and 1.86 when only lines between two junctions were repriced). The defect is rare
//! where it matters, so it is repaired where it happens.
//!
//! # The repair ([`reopen_collapsed`])
//!
//! A ring is refitted when it was measured as a compact shape at least a pixel wide
//! ([`worth_reopening`]) and its fit keeps less than [`KEPT_AREA`] of its measured area. Each
//! of its edges is offered the program's own fits under a halving cap on the points one
//! segment may span, and takes the one whose *written* path costs least
//! ([`multimodel::path_cost`]). At a cap of one that is the measured polyline, so an edge
//! always has a candidate that follows it.
//!
//! # Which collapsed rings are worth reopening, as measured
//!
//! Collapsing is common, and mostly harmless. Of the 246 gate icons at 128 px, 43 have a
//! ring of two or more edges whose fit encloses less than `MIN_RING_AREA`. Nearly all are
//! the slivers and bands of blended colour that anti-aliasing and JPEG halos leave between
//! two real colours, and an artist's file has no such shape: reopening them all lowered dE00
//! by 1.3 % but raised the turning gap by 13 % at 128 px. Asking for a pixel of width leaves 11 rings and +0.6 %
//! there, but +6.0 % on the JPEG tier, whose halos are wider than a pixel and long. Asking
//! for a compact shape as well leaves 4 rings on 4 icons at 128 px and 8 on 7 icons on the
//! JPEG tier. What it finds at 128 px includes a bat's fang and a belt drawn as a hairline.
//!
//! Rings of a single closed edge are left alone: they have no fixed ends, only three on the
//! gate's four Quality tiers pass the same test, and the one looked at (a shaded groove on
//! noto-emoji/`emoji_u1f926_1f3ff`) reads better without its sliver.

use super::{ring_area, ring_as_path, ring_points, simple, Ring};
use inkvec_core::{Point, Polyline};
use inkvec_fit::{multimodel, FitConfig, FittedPath};

/// The share of its measured area a ring's fit has to enclose to count as drawn.
///
/// Curves simplify a shape by a few per cent of its area, not by half of it. A ring that
/// collapsed encloses close to nothing (at 128 px, 172 of the gate's 208 rings under a half
/// are under a tenth); the rest have lost one side, like the runner's eye.
const KEPT_AREA: f64 = 0.5;

/// Least mean width, px, of a measured ring worth reopening ([`mean_width`]): one pixel.
///
/// A shape narrower than a pixel never fills one, so its colour was never seen unmixed: it
/// is what anti-aliasing leaves along an edge, not something that was drawn.
const MIN_WIDTH: f64 = 1.0;

/// Least roundness `4πA/P²` of a measured ring worth reopening: 1 for a disc, 0.79 for a
/// square, 0.59 for a rectangle three times as long as it is wide.
///
/// Long bands along an edge are blends and halos; see the module's measurements.
const MIN_ROUNDNESS: f64 = 0.6;

/// Refit the edges of every ring the fit collapsed though it was measured as a shape worth
/// drawing (see the module's description), and return how many edges were refitted.
///
/// Rings are taken largest first, each only if it is still collapsed, since two rings that
/// share an edge are often reopened by one refit. An edge is refitted once for the two faces
/// it separates, so both keep the same curve. A refit is never taken when it adds a crossing
/// to a ring the edge belongs to, and a ring that no refit reopens gets its edges back
/// unchanged, so it costs the document nothing.
///
/// `polys` are the measured boundaries (indexed like `fitted`), `cfg` the fit configuration.
/// One pass over the rings, then a handful of short dynamic programs per collapsed ring.
pub(super) fn reopen_collapsed(
    rings: &[&Ring],
    fitted: &mut [FittedPath],
    polys: &[Polyline],
    cfg: &FitConfig,
) -> usize {
    let mut collapsed: Vec<(f64, &Ring)> = rings
        .iter()
        .filter(|ring| ring.len() >= 2)
        .filter_map(|&ring| {
            let measured = measured_points(ring, polys);
            let area = ring_area(&measured);
            (worth_reopening(&measured) && is_collapsed(ring, fitted, area)).then_some((area, ring))
        })
        .collect();
    // Stable, so rings of equal area keep the map's order.
    collapsed.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut refitted = 0;
    for (area, ring) in collapsed {
        if !is_collapsed(ring, fitted, area) {
            continue;
        }
        let before: Vec<(usize, FittedPath)> =
            ring.iter().map(|&(k, _)| (k, fitted[k].clone())).collect();
        let taken = ring
            .iter()
            .filter(|&&(k, _)| refit_as_written(k, rings, fitted, polys, cfg))
            .count();
        if is_collapsed(ring, fitted, area) {
            for (k, path) in before {
                fitted[k] = path;
            }
        } else {
            refitted += taken;
        }
    }
    refitted
}

/// Give edge `k` the capped fit whose written path costs least, if that is cheaper than the
/// fit it has and adds no crossing to the rings it belongs to. Returns whether it changed.
///
/// The caps are the edge's point count halved down to one, as in the crossing repair.
fn refit_as_written(
    k: usize,
    rings: &[&Ring],
    fitted: &mut [FittedPath],
    polys: &[Polyline],
    cfg: &FitConfig,
) -> bool {
    let poly = &polys[k];
    let now = multimodel::path_cost(poly, &fitted[k], cfg);
    let mut offers: Vec<(f64, FittedPath)> =
        std::iter::successors(Some(poly.len() / 2), |&cap| (cap > 1).then_some(cap / 2))
            .map(|cap| {
                inkvec_core::progress::checkpoint();
                let path = multimodel::optimal_multimodel_capped(poly, cfg, cap.max(1));
                (multimodel::path_cost(poly, &path, cfg), path)
            })
            .filter(|(cost, _)| *cost < now)
            .collect();
    offers.sort_by(|a, b| a.0.total_cmp(&b.0));

    let crossings = crossings_on(k, rings, fitted);
    for (_, path) in offers {
        let previous = std::mem::replace(&mut fitted[k], path);
        if crossings_on(k, rings, fitted) <= crossings {
            return true;
        }
        fitted[k] = previous;
    }
    false
}

/// How many crossings the segments of edge `k` take part in, over the rings it belongs to.
fn crossings_on(k: usize, rings: &[&Ring], fitted: &[FittedPath]) -> usize {
    rings
        .iter()
        .filter(|ring| ring.iter().any(|&(edge, _)| edge == k))
        .map(|ring| {
            let (path, owner) = ring_as_path(ring, fitted);
            let mask: Vec<bool> = owner.iter().map(|&o| o == k).collect();
            simple::self_crossings_touching(&path, 32, &mask).len()
        })
        .sum()
}

/// Whether the fit of `ring` encloses less than [`KEPT_AREA`] of its measured `area` (px²).
fn is_collapsed(ring: &Ring, fitted: &[FittedPath], area: f64) -> bool {
    ring_area(&ring_points(ring, fitted)) < KEPT_AREA * area
}

/// Whether a measured ring is a compact shape at least a pixel wide: [`MIN_WIDTH`] and
/// [`MIN_ROUNDNESS`].
fn worth_reopening(measured: &[Point]) -> bool {
    let (area, around) = (ring_area(measured), perimeter(measured));
    around > 0.0
        && mean_width(area, around) >= MIN_WIDTH
        && 4.0 * std::f64::consts::PI * area >= MIN_ROUNDNESS * around * around
}

/// The mean width `2A/P` of a shape, px: a long strip's width, a disc's radius.
fn mean_width(area: f64, perimeter: f64) -> f64 {
    2.0 * area / perimeter
}

/// The length of a closed polygon's outline, px.
fn perimeter(ring: &[Point]) -> f64 {
    let next = ring.iter().cycle().skip(1);
    ring.iter().zip(next).map(|(a, b)| a.dist(*b)).sum()
}

/// `ring` as it was measured: its edges' points, walked in the ring's direction.
fn measured_points(ring: &Ring, polys: &[Polyline]) -> Vec<Point> {
    let mut out = Vec::new();
    for &(k, rev) in ring {
        let points = polys[k].points.iter().copied();
        if rev {
            out.extend(points.rev());
        } else {
            out.extend(points);
        }
    }
    out
}

#[cfg(test)]
mod tests;
