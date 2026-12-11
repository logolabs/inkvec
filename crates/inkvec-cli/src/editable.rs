//! Editability mode (`--editability`): post-fit passes that spend parameters on
//! structure an artist can edit — circular arcs written as cubics with their nodes at the
//! extrema, smooth runs re-noded at their extrema ([`curves`]), G1-smooth joins within a
//! ring and across the planar map's junctions ([`junctions`]), axis-aligned and
//! equal-length handles, and self-symmetric rings locked into exact mirrors.
//!
//! Every change is accepted the same way, priced by MDL ([`price`]): it is kept when half
//! its change in `χ²` against the evidence (both ways, by exact distances) is at most `λ`
//! times the numbers it saves plus a learned bonus for its kind, what the artists' own
//! files show they pay for that structure. Acceptance is greedy and per-item: one handle
//! whose snap does not pay does not veto its neighbours. Node alignment across rings does
//! not run ([`on`]). `INKVEC_EDIT_PRICE=off` restores the earlier fixed budget, described
//! below.
//!
//! The targets are measured, not assumed: the axis spike (29% of artist handles sit
//! within 0.05° of an axis), the 45° bump (5x lift) and the dead 10–30° trough come
//! from the committed artist GT corpus (313k handle angles, scratchpad/angle_prior.py);
//! the G1 and handle-length lifts from scratchpad/artist_priors.py.
//!
//! Where it sits: after fitting, ring repair and shape harmonization, just before the
//! emitter, so nothing downstream re-breaks what was locked. `pipeline.rs` calls
//! [`edit_all`] once per colour trace when `--editability` is on and prints
//! [`EditStats::summary`]. In: one measured polyline per planar-map edge (its sub-pixel
//! points and their sigma), the fitted path for each edge, which of them were fitted as
//! primitives, the faces' rings over the edges (for the joins at junctions) and the fit's
//! configuration (for the price of a parameter). Out: the same fitted paths, edited in
//! place, and counts of what changed.
//! A "ring" below is one such fitted path: a run between two junctions, or a boundary with
//! no junction on it, which comes as an open path ending where it starts and which the
//! per-ring passes treat as closed ([`isolated_loops`]).
//!
//! Units: positions in px of the traced raster, with pixel centres at integer coordinates
//! (the canvas spans `-0.5 .. w - 0.5`); sigma in px; angles in degrees. Image y points
//! down, which none of the passes care about: the axis, diagonal and mirror tests are all
//! symmetric under that flip.
//!
//! The fixed budget (`INKVEC_EDIT_PRICE=off`): sample the edited ring at 8 points per segment
//! and require every sample `s` to have some source point `q_j` with
//! `|s − q_j| ≤ 3·σ_j + slack`, where `σ_j` is that point's positional sigma and `slack` is
//! [`EDIT_SLACK`] (or [`MIRROR_SLACK`] for mirror lock). It is one-sided on purpose: it asks
//! that the new curve stay on the evidence, not that it visit every point, because the
//! passes only rotate, rescale, slide or reflect pieces the fit already placed.

use inkvec_core::{Point, Vec2};
use inkvec_fit::curves::{arc_ellipse_center, Segment};
use inkvec_fit::primitives::PrimitiveFit;
use inkvec_fit::structural::{eval_segment, fit_c1_cubic};
use inkvec_fit::FittedPath;

use crate::diag;
use crate::faces::FaceRings;

mod curves;
mod junctions;
pub(crate) mod price;

pub(crate) use price::{accept_ring, priced, Touched};

/// `path` with every circular arc written as cubics cut at its x and y extrema
/// ([`curves::arc_as_cubics`]), for a stroke's centreline under `--editability`: exact to
/// `1.1e-3` of the radius (`2.7e-4` for a quarter), so it needs no guard of its own.
pub(crate) fn arcs_as_cubics(path: &FittedPath) -> FittedPath {
    let mut segments = Vec::with_capacity(path.segments.len());
    let mut cur = path.start;
    for s in &path.segments {
        match curves::arc_as_cubics(s, cur) {
            Some(pieces) => segments.extend(pieces),
            None => segments.push(s.clone()),
        }
        cur = s.end();
    }
    FittedPath {
        start: path.start,
        segments,
        closed: path.closed,
    }
}

/// A handle direction is "on" an axis (0/90/180/270) within this many degrees.
const AXIS_SNAP: f64 = 2.5;
/// A handle direction is "on" the 45 family within this many degrees (5x measured
/// lift, broader than the axis spike).
const DIAG_SNAP: f64 = 1.5;
/// A join whose in/out tangents disagree by at most this many degrees is G1-smooth.
const G1_SNAP_DEG: f64 = 5.0;
/// A join turning by at most this many degrees is a kink, not a corner, and [`pass_g1`]
/// tries to make it smooth: the artists' joins between curves are smooth or turn by more than
/// this (R3.1 of `docs/theory/chain-representation.md`; 8.6 % of them between 3 and 30
/// degrees on the screen set, against 25 % of the trace's).
const KINK_DEG: f64 = 30.0;
const COLLINEAR_DEG: f64 = 8.0;
/// Two lines with a short side (<= 15 px) meeting at up to this turn are tested for collinear merge under MDL.
const COLLINEAR_SHORT_DEG: f64 = 20.0;
/// Handle length ratio inside this window symmetrises to the mean.
const LEN_MATCH: f64 = 0.10;
/// Node coordinates within this distance of a shared target align to it.
const NODE_ALIGN: f64 = 0.40;
/// Self-mirror detection: share of reflected source points that must find a partner.
const MIRROR_KEEP: f64 = 0.95;
/// Absolute deviation (px at trace size) the mode carries on top of the input's own
/// noise floor: the GT lift is measured on files whose handles sit this far from the
/// pixel-optimal fit.
pub(crate) const EDIT_SLACK: f64 = 0.5;
/// Evidence slack for merging multiple segments into smooth cubic curves.
const CURVE_SLACK: f64 = 1.0;
/// Mirror lock moves geometry by the asymmetry between the two traced halves --
/// usually 1-3 px on icon-size art. Its own budget: asymmetry beyond this is real
/// content, not tracing noise, and the ring stays as drawn.
const MIRROR_SLACK: f64 = 1.5;
/// The emitter's coordinate step (it writes two decimals). The mirror axis snaps to
/// it so that reflected coordinates round to each other's reflections -- and so that
/// a node *on* the axis writes the axis exactly. Snapping to half a step is not
/// enough: `2·cx` lands on the grid either way, but the pole itself then rounds off
/// the axis and the whole shape emits 0.01 px out of true. The axis moves by at most
/// half a step, which no renderer resolves.
const EMIT_GRID: f64 = 0.01;
/// How close to the axis a node counts as sitting on it. Wider than the emitter's
/// step so a node the fit put a fraction off the axis is used as the crossing
/// rather than split beside it.
const AXIS_NODE: f64 = 1.0;

/// What the editability passes did, counted over one drawing.
#[derive(Default, Debug, Clone)]
pub(crate) struct EditStats {
    /// Rings (fitted paths) handed in, primitives included.
    pub(crate) rings: usize,
    /// Joins made G1-smooth by [`pass_g1`].
    pub(crate) g1_joins: usize,
    /// Handles snapped onto 0/90/180/270 degrees by [`pass_handles`].
    pub(crate) axis_snaps: usize,
    /// Handles snapped onto a 45-degree diagonal by [`pass_handles`].
    pub(crate) diag_snaps: usize,
    /// Cubics whose two handles [`pass_equalize`] set to one length.
    pub(crate) len_sym: usize,
    /// Smooth nodes whose two handles [`pass_node_equalize`] set to equal length.
    pub(crate) node_sym: usize,
    /// Node coordinate moves kept by [`pass_nodes`]; a node that moved in both x and y
    /// counts twice.
    pub(crate) nodes_aligned: usize,
    /// Rings rewritten as exact mirrors by [`pass_mirror`].
    pub(crate) mirror_rings: usize,
    /// Circular arcs written as cubics cut at their extrema by [`curves::pass_arcs`].
    pub(crate) arcs_split: usize,
    /// Smooth runs re-segmented at their extrema by [`curves::pass_extrema`].
    pub(crate) extrema_runs: usize,
    /// Joins at a junction between two edges made smooth by [`junctions::pass_junctions`].
    pub(crate) junction_g1: usize,
    /// Nodes in the middle of a straight run removed by [`pass_collinear`].
    pub(crate) collinear_merged: usize,
    /// Lines at gentle bends converted to smooth cubics by [`pass_lines_to_cubic`].
    pub(crate) lines_to_cubic: usize,
    /// Edits tried and undone because the result left the acceptance budget.
    pub(crate) reverted: usize,
}

impl EditStats {
    /// The one-line report the pipeline prints under `--editability`.
    pub(crate) fn summary(&self) -> String {
        format!(
            "  editability   {} rings: {} arcs as cubics, {} runs re-noded at extrema, {} G1 joins, \
{} at junctions, {} axis + {} diagonal handle snaps, {} length-symmetric nodes, {} length-symmetric curves, {} nodes \
aligned, {} collinear nodes merged, {} lines to cubics, {} mirror-locked, {} reverted",
            self.rings,
            self.arcs_split,
            self.extrema_runs,
            self.g1_joins,
            self.junction_g1,
            self.axis_snaps,
            self.diag_snaps,
            self.node_sym,
            self.len_sym,
            self.nodes_aligned,
            self.collinear_merged,
            self.lines_to_cubic,
            self.mirror_rings,
            self.reverted
        )
    }
}

/// The ring's on-curve nodes in order: `starts[i]` is where segment `i` begins and
/// `starts[i + 1]` where it ends, whatever kind of segment it is. There are
/// `segments.len() + 1` of them; on a closed ring the last repeats the first.
pub(crate) fn chain_starts(fp: &FittedPath) -> Vec<Point> {
    let mut starts = Vec::with_capacity(fp.segments.len() + 1);
    starts.push(fp.start);
    for seg in &fp.segments {
        starts.push(seg.end());
    }
    starts
}

/// Points along a chain of segments, `per` to a segment at `t = 1/per, 2/per, …, 1`.
/// `t = 0` is left out because it is the previous segment's `t = 1`, so only the chain's
/// very first node is not sampled. `starts[i]` must be segment `i`'s start (see
/// [`chain_starts`]).
fn samples(segs: &[Segment], starts: &[Point], per: usize) -> Vec<Point> {
    let mut v = Vec::new();
    for (i, seg) in segs.iter().enumerate() {
        for k in 1..=per {
            v.push(eval_segment(seg, starts[i], k as f64 / per as f64));
        }
    }
    v
}

/// The changed geometry stays within the editability budget of the source points.
/// [`guarded_slack`] with the handle and node budget, [`EDIT_SLACK`].
fn guarded(segs: &[Segment], starts: &[Point], pts: &[Point], sigma: &[f64]) -> bool {
    guarded_slack(segs, starts, pts, sigma, EDIT_SLACK)
}

/// The acceptance test from the module docs: every one of 8 samples per segment must lie
/// within `3·σ_j + slack` px of at least one source point `q_j`.
///
/// `pts` are the traced boundary points (px) and `sigma` their positional sigmas (px),
/// parallel to `pts`; a shorter `sigma` repeats its last value, and it must not be empty
/// while `pts` is not. The search is brute force, O(samples × points), which is fine at
/// the size of one ring and is only paid under `--editability`. With no source points
/// nothing can be matched and every ring with a segment fails.
fn guarded_slack(
    segs: &[Segment],
    starts: &[Point],
    pts: &[Point],
    sigma: &[f64],
    slack: f64,
) -> bool {
    samples(segs, starts, 8).iter().all(|p| {
        pts.iter()
            .enumerate()
            .any(|(j, q)| p.dist(*q) <= 3.0 * sigma[j.min(sigma.len() - 1)] + slack)
    })
}

/// How far the chain strays from the evidence: the largest, over 8 samples per segment, of
/// `min_j (|s − q_j| − 3·σ_j)`, the slack the acceptance test would need for it (px).
/// `guarded_slack(.., slack)` is `stray(..) <= slack`.
pub(crate) fn stray(segs: &[Segment], starts: &[Point], pts: &[Point], sigma: &[f64]) -> f64 {
    samples(segs, starts, 8)
        .iter()
        .map(|p| {
            pts.iter()
                .enumerate()
                .map(|(j, q)| p.dist(*q) - 3.0 * sigma[j.min(sigma.len() - 1)])
                .fold(f64::INFINITY, f64::min)
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Greedy per-item acceptance: apply one change, keep it if the whole ring still
/// guards, revert just that change otherwise.
///
/// The caller has already applied the change to `fp` and passes the segments from before
/// it as `before`. Returns whether it was kept; `count` goes up by one if so. Only segments
/// are restored, so a change must not have moved `fp.start`.
fn keep_if_guarded(
    fp: &mut FittedPath,
    before: &[Segment],
    pts: &[Point],
    sigma: &[f64],
    count: &mut usize,
) -> bool {
    if accept_ring(price::SMOOTH, (fp.start, before), fp, pts, sigma, 1.0) {
        *count += 1;
        true
    } else {
        fp.segments = before.to_vec();
        false
    }
}

/// A cubic's two control points and end, or `None` for a line or an arc.
fn cubic(seg: &Segment) -> Option<(Point, Point, Point)> {
    match *seg {
        Segment::Cubic(c1, c2, e) => Some((c1, c2, e)),
        _ => None,
    }
}

/// The unit direction of travel arriving at a segment's end (`incoming`) or leaving its
/// start, from its handle at that end, or a line's own direction; `None` for an arc, a
/// degenerate segment, or a handle of zero length.
fn end_direction(seg: &Segment, start: Point, incoming: bool) -> Option<(f64, f64)> {
    let (from, to) = match (seg, incoming) {
        (&Segment::Line(e), _) => (start, e),
        (&Segment::Cubic(_, c2, e), true) => (c2, e),
        (&Segment::Cubic(c1, _, _), false) => (start, c1),
        (Segment::Arc { .. }, _) => return None,
    };
    let (dx, dy) = (to.x - from.x, to.y - from.y);
    let l = dx.hypot(dy);
    (l > 1e-9).then(|| (dx / l, dy / l))
}

/// G1: joins within a ring that turn by at most [`KINK_DEG`] are made smooth, so an editor
/// drags one tangent and the curve stays smooth, and a kink the separate segment fits left
/// (neither smooth nor a corner, which artists do not draw) goes.
///
/// At the node `N` between segment `i` and segment `j = i + 1`, the incoming direction is
/// `d_in` (from cubic `i`'s second control point, or line `i`'s own direction) and the
/// outgoing one `d_out`; `θ` is the angle between them. When `θ ≤ KINK_DEG` the join takes
/// one direction `b`: between two cubics their unit bisector, each handle turning by `θ/2`
/// (`c2 ← N − |d_in|·b`, `c1 ← N + |d_out|·b`), and next to a line the line's own direction,
/// the cubic's handle turning by `θ`. Handles keep their lengths and the node does not move:
/// G1 continuity, one tangent direction at the node with the two handle lengths still free.
/// Up to [`G1_SNAP_DEG`] this only makes exact what was already smooth to the eye; beyond it,
/// the guard decides whether the pixels allow it.
///
/// Two lines, an arc, or a zero-length handle: skipped. On an open ring the join from the last
/// segment back to the first does not exist and is skipped too. Each join is accepted or
/// reverted on its own ([`keep_if_guarded`]).
fn pass_g1(
    fp: &mut FittedPath,
    starts: &[Point],
    pts: &[Point],
    sigma: &[f64],
    st: &mut EditStats,
) {
    let n = fp.segments.len();
    let mut count = 0;
    for i in 0..n {
        let j = (i + 1) % n;
        if (!fp.closed && j == 0) || i == j {
            continue;
        }
        let (si, sj) = (&fp.segments[i], &fp.segments[j]);
        let (line_i, line_j) = (
            matches!(si, Segment::Line(_)),
            matches!(sj, Segment::Line(_)),
        );
        if line_i && line_j {
            continue;
        }
        let (Some(din), Some(dout)) = (
            end_direction(si, starts[i], true),
            end_direction(sj, starts[j], false),
        ) else {
            continue;
        };
        let cos = din.0 * dout.0 + din.1 * dout.1;
        let ang = cos.clamp(-1.0, 1.0).acos().to_degrees();
        if ang <= 1e-9 || ang > KINK_DEG {
            continue;
        }
        let raw_b = if line_i {
            din
        } else if line_j {
            dout
        } else {
            let (x, y) = (din.0 + dout.0, din.1 + dout.1);
            let l = x.hypot(y);
            if l < 1e-9 {
                continue;
            }
            (x / l, y / l)
        };
        let axis_b = if !line_i && !line_j {
            let deg = raw_b.1.atan2(raw_b.0).to_degrees();
            snap_target(deg).and_then(|(target_deg, axis)| {
                if axis {
                    let r = target_deg.to_radians();
                    Some((r.cos(), r.sin()))
                } else {
                    None
                }
            })
        } else {
            None
        };
        let before = fp.segments.clone();
        let apply_dir = |fp: &mut FittedPath, (bx, by): (f64, f64)| {
            if let Segment::Cubic(_, c2m, endm) = &mut fp.segments[i] {
                let l = (endm.x - c2m.x).hypot(endm.y - c2m.y);
                *c2m = Point::new(endm.x - bx * l, endm.y - by * l);
            }
            if let Segment::Cubic(c1m, _, _) = &mut fp.segments[j] {
                let l = (c1m.x - starts[j].x).hypot(c1m.y - starts[j].y);
                *c1m = Point::new(starts[j].x + bx * l, starts[j].y + by * l);
            }
        };

        let mut ok = false;
        if let Some(ab) = axis_b {
            apply_dir(fp, ab);
            if keep_if_guarded(fp, &before, pts, sigma, &mut count) {
                ok = true;
                st.axis_snaps += 2;
            } else {
                fp.segments = before.clone();
            }
        }
        if !ok {
            let mut applied = false;
            for frac in [1.0, 0.75, 0.50] {
                let (dir_i, dir_j) = if (frac - 1.0f64).abs() < 1e-4 {
                    (raw_b, raw_b)
                } else {
                    let bi = (din.0 * (1.0 - frac) + raw_b.0 * frac, din.1 * (1.0 - frac) + raw_b.1 * frac);
                    let li = bi.0.hypot(bi.1);
                    let di = if li > 1e-9 { (bi.0 / li, bi.1 / li) } else { raw_b };

                    let bj = (dout.0 * (1.0 - frac) + raw_b.0 * frac, dout.1 * (1.0 - frac) + raw_b.1 * frac);
                    let lj = bj.0.hypot(bj.1);
                    let dj = if lj > 1e-9 { (bj.0 / lj, bj.1 / lj) } else { raw_b };
                    (di, dj)
                };

                if let Segment::Cubic(_, c2m, endm) = &mut fp.segments[i] {
                    let l = (endm.x - c2m.x).hypot(endm.y - c2m.y);
                    *c2m = Point::new(endm.x - dir_i.0 * l, endm.y - dir_i.1 * l);
                }
                if let Segment::Cubic(c1m, _, _) = &mut fp.segments[j] {
                    let l = (c1m.x - starts[j].x).hypot(c1m.y - starts[j].y);
                    *c1m = Point::new(starts[j].x + dir_j.0 * l, starts[j].y + dir_j.1 * l);
                }

                let credit = if ang <= G1_SNAP_DEG { 4.0 } else { 2.5 };
                let ring = Touched {
                    pts,
                    sigma,
                    before: (fp.start, &before),
                    after: (fp.start, &fp.segments),
                };
                let ok = priced(price::SMOOTH, &[ring], credit).unwrap_or_else(|| {
                    let old = stray(&before, starts, pts, sigma);
                    let new = stray(&fp.segments, starts, pts, sigma);
                    new <= old.max(CURVE_SLACK)
                });
                if ok {
                    count += 1;
                    applied = true;
                    break;
                }
                fp.segments = before.clone();
            }
            if !applied {
                st.reverted += 1;
            }
        }
    }
    st.g1_joins += count;
}

/// The snapped direction (degrees) for a direction `deg`, and whether it is an axis: the
/// nearest multiple of 90° within [`AXIS_SNAP`], else the 45° diagonal within [`DIAG_SNAP`].
fn snap_target(deg: f64) -> Option<(f64, bool)> {
    let rem = deg.rem_euclid(90.0);
    if rem.min(90.0 - rem) <= AXIS_SNAP {
        Some((deg - rem + if rem > 45.0 { 90.0 } else { 0.0 }, true))
    } else if (rem - 45.0).abs() <= DIAG_SNAP {
        Some((deg - rem + 45.0, false))
    } else {
        None
    }
}

/// Axis and diagonal handle snaps, greedy per node: each snap is applied alone and kept
/// only if the whole ring still guards, so one bad handle never vetoes another and none ever
/// escapes the budget.
///
/// A handle is the vector `h` from a cubic's node to its control point (start → `c1`, end
/// → `c2`). Its direction `φ = atan2(h_y, h_x)` in degrees is reduced to `r = φ mod 90` in
/// `[0, 90)`. If `min(r, 90 − r) ≤ AXIS_SNAP` (2.5°) it snaps to the nearest multiple of
/// 90°; otherwise, if `|r − 45| ≤ DIAG_SNAP` (1.5°), to the 45° diagonal in the same
/// quadrant ([`snap_target`]). The snapped handle keeps its length `|h|`, so only its angle
/// moves and the node stays put. The targets and the narrow windows come from the artist
/// corpus: a sharp spike of handles at the axes, a smaller bump at 45°, and nothing to aim
/// for between 10° and 30° (see the module docs).
///
/// A smooth node is snapped as one: its two handles share a direction, so they turn
/// together or not at all. Snapping each on its own turned one handle of a pair whose
/// direction sat on either side of the window's edge and left a kink where there was none
/// (the battery's `kinked` rose 3.9 % under `--editability`). A handle that leaves a line
/// smoothly is not snapped: the line's direction is fixed, so turning the handle would kink
/// the join. A handle at a corner, or at an open ring's end, snaps on its own as before.
///
/// Lines and arcs have no handles and are skipped, as is a zero-length handle or one that
/// is already exactly on its target.
fn pass_handles(
    fp: &mut FittedPath,
    starts: &[Point],
    pts: &[Point],
    sigma: &[f64],
    st: &mut EditStats,
) {
    let n = fp.segments.len();
    // Node k sits between segment k − 1 (its end) and segment k (its start); on an open
    // ring node 0 and node n are ends with one segment each.
    let nodes = if fp.closed { n } else { n + 1 };
    for k in 0..nodes {
        let prev = if k > 0 {
            Some(k - 1)
        } else if fp.closed && n > 0 {
            Some(n - 1)
        } else {
            None
        };
        let next = (k < n).then_some(k);
        let node = starts[k.min(n)];
        // The handles at this node: (segment, which end), with their direction.
        let mut hs: Vec<(usize, bool)> = Vec::new();
        if let Some(p) = prev {
            if cubic(&fp.segments[p]).is_some() {
                hs.push((p, true));
            }
        }
        if let Some(q) = next {
            if cubic(&fp.segments[q]).is_some() {
                hs.push((q, false));
            }
        }
        if hs.is_empty() {
            continue;
        }
        let din = prev.and_then(|p| end_direction(&fp.segments[p], starts[p], true));
        let dout = next.and_then(|q| end_direction(&fp.segments[q], starts[q], false));
        let smooth = match (din, dout) {
            (Some(a), Some(b)) => {
                (a.0 * b.0 + a.1 * b.1).clamp(-1.0, 1.0).acos().to_degrees() <= G1_SNAP_DEG
            }
            _ => false,
        };
        let groups: Vec<Vec<(usize, bool)>> = if smooth {
            if hs.len() < 2 {
                // One handle against a line, smoothly: the line decides the direction.
                continue;
            }
            vec![hs]
        } else {
            hs.into_iter().map(|h| vec![h]).collect()
        };
        for group in groups {
            snap_group(fp, &group, node, pts, sigma, st);
        }
    }
}

/// Snap the handles of `group` (each `(segment, at its end?)`, all at `node`) onto one target
/// together, taken from the first handle's direction, kept only if the ring still guards.
fn snap_group(
    fp: &mut FittedPath,
    group: &[(usize, bool)],
    node: Point,
    pts: &[Point],
    sigma: &[f64],
    st: &mut EditStats,
) {
    let handle = |fp: &FittedPath, (q, at_end): (usize, bool)| -> Option<Point> {
        cubic(&fp.segments[q]).map(|(c1, c2, _)| if at_end { c2 } else { c1 })
    };
    // The direction of travel through the node, read from the first handle.
    let Some(h0) = handle(fp, group[0]) else {
        return;
    };
    let (hx, hy) = (h0.x - node.x, h0.y - node.y);
    if hx.hypot(hy) < 1e-9 {
        return;
    }
    let travel = if group[0].1 { (-hx, -hy) } else { (hx, hy) };
    let deg = travel.1.atan2(travel.0).to_degrees();
    let Some((target, axis)) = snap_target(deg) else {
        return;
    };
    if (target - deg).abs() <= 1e-9 {
        return;
    }
    let before = fp.segments.clone();
    let r = target.to_radians();
    let (tx, ty) = (r.cos(), r.sin());
    for &(q, at_end) in group {
        let Some(h) = handle(fp, (q, at_end)) else {
            continue;
        };
        let l = node.dist(h);
        if l < 1e-9 {
            continue;
        }
        // Into the segment: against the travel at its end, with it at its start.
        let s = if at_end { -1.0 } else { 1.0 };
        let p = Point::new(node.x + s * tx * l, node.y + s * ty * l);
        if let Segment::Cubic(a, b, _) = &mut fp.segments[q] {
            if at_end {
                *b = p;
            } else {
                *a = p;
            }
        }
    }
    let kind = if axis { price::AXIS } else { price::DIAG };
    let credit = (if axis { 1.0 } else { 0.5 }) * group.len() as f64;
    if accept_ring(kind, (fp.start, &before), fp, pts, sigma, credit) {
        let k = group.len();
        if axis {
            st.axis_snaps += k;
        } else {
            st.diag_snaps += k;
        }
    } else {
        fp.segments = before;
        st.reverted += 1;
    }
}

/// Two lines meeting at a turn of at most [`COLLINEAR_DEG`] are one straight run: written
/// as one line from the first's start to the second's end. Node alignment ([`pass_nodes`])
/// lines nodes up on shared coordinates, and mirror lock ([`pass_mirror`]) splits a line
/// where the axis crosses it; both leave a node in the middle of a straight run, which
/// artists do not draw (the battery's `collinear` rose 15 % under `--editability`). On a
/// closed ring the join where it starts counts too: the ring then starts at the next node.
///
/// Only the merged line is judged, against the two it replaces: it is kept when it strays
/// from the evidence ([`stray`]) no further than [`EDIT_SLACK`] or than they did. Judged
/// on the whole ring, a mirror-locked ring, held to the wider [`MIRROR_SLACK`], could never
/// lose the node its lock put on the axis.
fn pass_collinear(fp: &mut FittedPath, pts: &[Point], sigma: &[f64], st: &mut EditStats) {
    let mut i = 0;
    while fp.segments.len() >= 2 && i < fp.segments.len() {
        let n = fp.segments.len();
        let j = (i + 1) % n;
        if !fp.closed && j == 0 {
            break;
        }
        let starts = chain_starts(fp);
        let (Segment::Line(a), Segment::Line(b)) = (&fp.segments[i], &fp.segments[j]) else {
            i += 1;
            continue;
        };
        let (a, b) = (*a, *b);
        let (d1, d2) = (
            (a.x - starts[i].x, a.y - starts[i].y),
            (b.x - a.x, b.y - a.y),
        );
        let (l1, l2) = (d1.0.hypot(d1.1), d2.0.hypot(d2.1));
        let max_turn = if l1.min(l2) <= 15.0 { COLLINEAR_SHORT_DEG } else { COLLINEAR_DEG };
        let collinear = l1 > 1e-9
            && l2 > 1e-9
            && ((d1.0 * d2.0 + d1.1 * d2.1) / (l1 * l2))
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees()
                <= max_turn;
        if !collinear {
            i += 1;
            continue;
        }
        let old = stray(
            &[Segment::Line(a), Segment::Line(b)],
            &[starts[i], a],
            pts,
            sigma,
        );
        let new = stray(&[Segment::Line(b)], &[starts[i]], pts, sigma);
        let mut merged = fp.clone();
        if j == 0 {
            // The ring's own start is the middle node: start at the next one instead.
            merged.start = merged.segments[0].end();
            merged.segments.remove(0);
            let last = merged.segments.len() - 1;
            merged.segments[last] = Segment::Line(merged.start);
        } else {
            merged.segments[i] = Segment::Line(b);
            merged.segments.remove(j);
        }
        let ring = Touched {
            pts,
            sigma,
            before: (fp.start, &fp.segments),
            after: (merged.start, &merged.segments),
        };
        let slack = if l1.min(l2) <= 15.0 { CURVE_SLACK } else { EDIT_SLACK };
        let ok = priced(price::COLLINEAR, &[ring], 2.0)
            .unwrap_or_else(|| new <= old.max(slack));
        if !ok {
            st.reverted += 1;
            i += 1;
            continue;
        }
        *fp = merged;
        st.collinear_merged += 1;
    }
}

/// Lines within `AXIS_SNAP` (2.5°) of horizontal or vertical are snapped to exact
/// horizontal or vertical.
fn pass_axis_lines(
    fp: &mut FittedPath,
    starts: &[Point],
    pts: &[Point],
    sigma: &[f64],
    st: &mut EditStats,
) {
    let n = fp.segments.len();
    if n == 0 {
        return;
    }
    for i in 0..n {
        let Segment::Line(end) = fp.segments[i] else {
            continue;
        };
        let start = starts[i];
        let (dx, dy) = (end.x - start.x, end.y - start.y);
        let len = dx.hypot(dy);
        if len < 1.0 {
            continue;
        }
        let deg = dy.atan2(dx).to_degrees().rem_euclid(90.0);
        let dev = deg.min(90.0 - deg);
        if dev <= 1e-4 || dev > AXIS_SNAP {
            continue;
        }
        let is_horizontal = dy.abs() < dx.abs();
        if (if is_horizontal { dy.abs() } else { dx.abs() }) > 0.5 {
            continue;
        }
        let before = fp.clone();
        if is_horizontal {
            let mid_y = ((start.y + end.y) / 2.0 / EMIT_GRID).round() * EMIT_GRID;
            move_node(fp, i, Point::new(start.x, mid_y));
            let next_node = if fp.closed && i + 1 == n { 0 } else { i + 1 };
            move_node(fp, next_node, Point::new(end.x, mid_y));
        } else {
            let mid_x = ((start.x + end.x) / 2.0 / EMIT_GRID).round() * EMIT_GRID;
            move_node(fp, i, Point::new(mid_x, start.y));
            let next_node = if fp.closed && i + 1 == n { 0 } else { i + 1 };
            move_node(fp, next_node, Point::new(mid_x, end.y));
        }
        if guarded(&fp.segments, &chain_starts(fp), pts, sigma) {
            st.axis_snaps += 1;
        } else {
            *fp = before;
        }
    }
}

/// Two or three lines meeting at a gentle turn (1° to 45°) are merged into one smooth cubic
/// bezier using `fit_c1_cubic`, matching the outer tangent directions.
///
/// In SVG, a smooth cubic can be written as `S` (4 numbers), matching the 4 numbers of two
/// lines while eliminating the intermediate kinked node and increasing segment length.
/// Accepted only if priced by MDL under `accept_ring(price::SMOOTH, ...)`.
fn pass_lines_to_cubic(
    fp: &mut FittedPath,
    pts: &[Point],
    sigma: &[f64],
    st: &mut EditStats,
) {
    if fp.segments.len() < 2 {
        return;
    }

    for _round in 0..2 {
        let count_before = st.lines_to_cubic;

        // 1. Try runs of 4 consecutive lines
        let mut i = 0;
        while fp.segments.len() >= 4 && i + 3 < fp.segments.len() {
            let (Segment::Line(a), Segment::Line(b), Segment::Line(c), Segment::Line(d)) = (
                &fp.segments[i],
                &fp.segments[i + 1],
                &fp.segments[i + 2],
                &fp.segments[i + 3],
            ) else {
                i += 1;
                continue;
            };
            let (p1, p2, p3, p4) = (*a, *b, *c, *d);
            let starts = chain_starts(fp);
            let p0 = starts[i];
            let (d1, d2, d3, d4) = (
                (p1.x - p0.x, p1.y - p0.y),
                (p2.x - p1.x, p2.y - p1.y),
                (p3.x - p2.x, p3.y - p2.y),
                (p4.x - p3.x, p4.y - p3.y),
            );
            let (l1, l2, l3, l4) = (
                d1.0.hypot(d1.1),
                d2.0.hypot(d2.1),
                d3.0.hypot(d3.1),
                d4.0.hypot(d4.1),
            );
            if l1 < 1e-6 || l2 < 1e-6 || l3 < 1e-6 || l4 < 1e-6 {
                i += 1;
                continue;
            }
            let (u1, u2, u3, u4) = (
                Vec2 { x: d1.0 / l1, y: d1.1 / l1 },
                Vec2 { x: d2.0 / l2, y: d2.1 / l2 },
                Vec2 { x: d3.0 / l3, y: d3.1 / l3 },
                Vec2 { x: d4.0 / l4, y: d4.1 / l4 },
            );
            let turn1 = (u1.x * u2.x + u1.y * u2.y).clamp(-1.0, 1.0).acos().to_degrees();
            let turn2 = (u2.x * u3.x + u2.y * u3.y).clamp(-1.0, 1.0).acos().to_degrees();
            let turn3 = (u3.x * u4.x + u3.y * u4.y).clamp(-1.0, 1.0).acos().to_degrees();
            let total_turn = (u1.x * u4.x + u1.y * u4.y).clamp(-1.0, 1.0).acos().to_degrees();
            if turn1 > 30.0
                || turn2 > 30.0
                || turn3 > 30.0
                || total_turn > 75.0
                || (turn1 < 1.0 && turn2 < 1.0 && turn3 < 1.0)
            {
                i += 1;
                continue;
            }
            let tot_len = l1 + l2 + l3 + l4;
            let mut z = Vec::with_capacity(17);
            for k in 0..=16 {
                let s = (k as f64 / 16.0) * tot_len;
                let pt = if s <= l1 {
                    let t = (s / l1).clamp(0.0, 1.0);
                    Point::new(p0.x + t * d1.0, p0.y + t * d1.1)
                } else if s <= l1 + l2 {
                    let t = ((s - l1) / l2).clamp(0.0, 1.0);
                    Point::new(p1.x + t * d2.0, p1.y + t * d2.1)
                } else if s <= l1 + l2 + l3 {
                    let t = ((s - l1 - l2) / l3).clamp(0.0, 1.0);
                    Point::new(p2.x + t * d3.0, p2.y + t * d3.1)
                } else {
                    let t = ((s - l1 - l2 - l3) / l4).clamp(0.0, 1.0);
                    Point::new(p3.x + t * d4.0, p3.y + t * d4.1)
                };
                z.push(pt);
            }
            let Some(cubic_seg) = fit_c1_cubic(&z, p0, p4, u1, u4, tot_len) else {
                i += 1;
                continue;
            };
            let before_segs = fp.segments.clone();
            let mut merged = fp.clone();
            merged.segments[i] = cubic_seg.clone();
            merged.segments.drain(i + 1..=i + 3);
            let old = stray(&before_segs[i..i + 4], &starts[i..i + 4], pts, sigma);
            let new = stray(&[cubic_seg], &[p0], pts, sigma);
            if accept_ring(price::SMOOTH, (fp.start, &before_segs), &merged, pts, sigma, 2.0)
                || (new <= old.max(CURVE_SLACK))
            {
                *fp = merged;
                st.lines_to_cubic += 3;
            } else {
                st.reverted += 1;
                i += 1;
            }
        }

        // 2. Try runs of 3 consecutive lines
        let mut i = 0;
        while fp.segments.len() >= 3 && i + 2 < fp.segments.len() {
            let (Segment::Line(a), Segment::Line(b), Segment::Line(c)) =
                (&fp.segments[i], &fp.segments[i + 1], &fp.segments[i + 2])
            else {
                i += 1;
                continue;
            };
            let (p1, p2, p3) = (*a, *b, *c);
            let starts = chain_starts(fp);
            let p0 = starts[i];
            let (d1, d2, d3) = (
                (p1.x - p0.x, p1.y - p0.y),
                (p2.x - p1.x, p2.y - p1.y),
                (p3.x - p2.x, p3.y - p2.y),
            );
            let (l1, l2, l3) = (d1.0.hypot(d1.1), d2.0.hypot(d2.1), d3.0.hypot(d3.1));
            if l1 < 1e-6 || l2 < 1e-6 || l3 < 1e-6 {
                i += 1;
                continue;
            }
            let (u1, u2, u3) = (
                Vec2 { x: d1.0 / l1, y: d1.1 / l1 },
                Vec2 { x: d2.0 / l2, y: d2.1 / l2 },
                Vec2 { x: d3.0 / l3, y: d3.1 / l3 },
            );
            let turn1 = (u1.x * u2.x + u1.y * u2.y).clamp(-1.0, 1.0).acos().to_degrees();
            let turn2 = (u2.x * u3.x + u2.y * u3.y).clamp(-1.0, 1.0).acos().to_degrees();
            let total_turn = (u1.x * u3.x + u1.y * u3.y).clamp(-1.0, 1.0).acos().to_degrees();
            if turn1 > 40.0 || turn2 > 40.0 || total_turn > 75.0 || (turn1 < 1.0 && turn2 < 1.0) {
                i += 1;
                continue;
            }
            let tot_len = l1 + l2 + l3;
            let mut z = Vec::with_capacity(17);
            for k in 0..=16 {
                let s = (k as f64 / 16.0) * tot_len;
                let pt = if s <= l1 {
                    let t = (s / l1).clamp(0.0, 1.0);
                    Point::new(p0.x + t * d1.0, p0.y + t * d1.1)
                } else if s <= l1 + l2 {
                    let t = ((s - l1) / l2).clamp(0.0, 1.0);
                    Point::new(p1.x + t * d2.0, p1.y + t * d2.1)
                } else {
                    let t = ((s - l1 - l2) / l3).clamp(0.0, 1.0);
                    Point::new(p2.x + t * d3.0, p2.y + t * d3.1)
                };
                z.push(pt);
            }
            let Some(cubic_seg) = fit_c1_cubic(&z, p0, p3, u1, u3, tot_len) else {
                i += 1;
                continue;
            };
            let before_segs = fp.segments.clone();
            let mut merged = fp.clone();
            merged.segments[i] = cubic_seg.clone();
            merged.segments.drain(i + 1..=i + 2);
            let old = stray(&before_segs[i..i + 3], &starts[i..i + 3], pts, sigma);
            let new = stray(&[cubic_seg], &[p0], pts, sigma);
            if accept_ring(price::SMOOTH, (fp.start, &before_segs), &merged, pts, sigma, 2.0)
                || (new <= old.max(CURVE_SLACK))
            {
                *fp = merged;
                st.lines_to_cubic += 2;
            } else {
                st.reverted += 1;
                i += 1;
            }
        }

        // 3. Try runs of 2 consecutive lines
        let mut i = 0;
        while fp.segments.len() >= 2 && i + 1 < fp.segments.len() {
            let (Segment::Line(a), Segment::Line(b)) = (&fp.segments[i], &fp.segments[i + 1]) else {
                i += 1;
                continue;
            };
            let (p1, p2) = (*a, *b);
            let starts = chain_starts(fp);
            let p0 = starts[i];
            let (d1, d2) = (
                (p1.x - p0.x, p1.y - p0.y),
                (p2.x - p1.x, p2.y - p1.y),
            );
            let (l1, l2) = (d1.0.hypot(d1.1), d2.0.hypot(d2.1));
            if l1 < 1e-6 || l2 < 1e-6 {
                i += 1;
                continue;
            }
            let (u1, u2) = (
                Vec2 { x: d1.0 / l1, y: d1.1 / l1 },
                Vec2 { x: d2.0 / l2, y: d2.1 / l2 },
            );
            let turn = (u1.x * u2.x + u1.y * u2.y).clamp(-1.0, 1.0).acos().to_degrees();
            if turn < 1.0 || turn > 50.0 {
                i += 1;
                continue;
            }
            let tot_len = l1 + l2;
            let mut z = Vec::with_capacity(17);
            for k in 0..=16 {
                let s = (k as f64 / 16.0) * tot_len;
                let pt = if s <= l1 {
                    let t = (s / l1).clamp(0.0, 1.0);
                    Point::new(p0.x + t * d1.0, p0.y + t * d1.1)
                } else {
                    let t = ((s - l1) / l2).clamp(0.0, 1.0);
                    Point::new(p1.x + t * d2.0, p1.y + t * d2.1)
                };
                z.push(pt);
            }
            let Some(cubic_seg) = fit_c1_cubic(&z, p0, p2, u1, u2, tot_len) else {
                i += 1;
                continue;
            };
            let before_segs = fp.segments.clone();
            let mut merged = fp.clone();
            merged.segments[i] = cubic_seg.clone();
            merged.segments.remove(i + 1);
            let old = stray(&before_segs[i..i + 2], &starts[i..i + 2], pts, sigma);
            let new = stray(&[cubic_seg], &[p0], pts, sigma);
            if accept_ring(price::SMOOTH, (fp.start, &before_segs), &merged, pts, sigma, 2.0)
                || (new <= old.max(CURVE_SLACK))
            {
                *fp = merged;
                st.lines_to_cubic += 1;
            } else {
                st.reverted += 1;
                i += 1;
            }
        }

        // 3b. Try runs of 3 consecutive segments with at least one cubic (e.g. Line+Cubic+Line, Cubic+Line+Cubic, etc.)
        let mut i = 0;
        while fp.segments.len() >= 3 && i + 2 < fp.segments.len() {
            let seg_a = &fp.segments[i];
            let seg_b = &fp.segments[i + 1];
            let seg_c = &fp.segments[i + 2];
            if (matches!(seg_a, Segment::Line(_))
                && matches!(seg_b, Segment::Line(_))
                && matches!(seg_c, Segment::Line(_)))
                || matches!(seg_a, Segment::Arc { .. })
                || matches!(seg_b, Segment::Arc { .. })
                || matches!(seg_c, Segment::Arc { .. })
            {
                i += 1;
                continue;
            }
            let starts = chain_starts(fp);
            let p0 = starts[i];
            let p1 = seg_a.end();
            let p2 = seg_b.end();
            let p3 = seg_c.end();
            let (Some(d0), Some(d3)) = (
                end_direction(seg_a, p0, false),
                end_direction(seg_c, p2, true),
            ) else {
                i += 1;
                continue;
            };
            let (Some(d1_in), Some(d1_out)) = (
                end_direction(seg_a, p0, true),
                end_direction(seg_b, p1, false),
            ) else {
                i += 1;
                continue;
            };
            let (Some(d2_in), Some(d2_out)) = (
                end_direction(seg_b, p1, true),
                end_direction(seg_c, p2, false),
            ) else {
                i += 1;
                continue;
            };
            let turn1 = (d1_in.0 * d1_out.0 + d1_in.1 * d1_out.1).clamp(-1.0, 1.0).acos().to_degrees();
            let turn2 = (d2_in.0 * d2_out.0 + d2_in.1 * d2_out.1).clamp(-1.0, 1.0).acos().to_degrees();
            let total_turn = (d0.0 * d3.0 + d0.1 * d3.1).clamp(-1.0, 1.0).acos().to_degrees();
            if turn1 > 40.0 || turn2 > 40.0 || total_turn > 80.0 {
                i += 1;
                continue;
            }
            let l1 = match seg_a {
                Segment::Line(_) => p0.dist(p1),
                Segment::Cubic(c1, c2, _) => (p0.dist(*c1) + c1.dist(*c2) + c2.dist(p1) + p0.dist(p1)) * 0.5,
                _ => p0.dist(p1),
            };
            let l2 = match seg_b {
                Segment::Line(_) => p1.dist(p2),
                Segment::Cubic(c1, c2, _) => (p1.dist(*c1) + c1.dist(*c2) + c2.dist(p2) + p1.dist(p2)) * 0.5,
                _ => p1.dist(p2),
            };
            let l3 = match seg_c {
                Segment::Line(_) => p2.dist(p3),
                Segment::Cubic(c1, c2, _) => (p2.dist(*c1) + c1.dist(*c2) + c2.dist(p3) + p2.dist(p3)) * 0.5,
                _ => p2.dist(p3),
            };
            let tot_len = l1 + l2 + l3;
            if tot_len < 1e-4 {
                i += 1;
                continue;
            }
            let mut z = Vec::with_capacity(25);
            for k in 0..=8 {
                z.push(eval_segment(seg_a, p0, k as f64 / 8.0));
            }
            for k in 1..=8 {
                z.push(eval_segment(seg_b, p1, k as f64 / 8.0));
            }
            for k in 1..=8 {
                z.push(eval_segment(seg_c, p2, k as f64 / 8.0));
            }
            let u0 = Vec2 { x: d0.0, y: d0.1 };
            let u3 = Vec2 { x: d3.0, y: d3.1 };
            let Some(cubic_seg) = fit_c1_cubic(&z, p0, p3, u0, u3, tot_len) else {
                i += 1;
                continue;
            };
            let before_segs = fp.segments.clone();
            let mut merged = fp.clone();
            merged.segments[i] = cubic_seg.clone();
            merged.segments.drain(i + 1..=i + 2);
            let old = stray(&before_segs[i..i + 3], &starts[i..i + 3], pts, sigma);
            let new = stray(&[cubic_seg], &[p0], pts, sigma);
            if accept_ring(price::SMOOTH, (fp.start, &before_segs), &merged, pts, sigma, 2.0)
                || (new <= old.max(CURVE_SLACK))
            {
                *fp = merged;
                st.lines_to_cubic += 2;
            } else {
                st.reverted += 1;
                i += 1;
            }
        }

        // 4. Try merging (Cubic, Line), (Line, Cubic), and (Cubic, Cubic) pairs
        let mut i = 0;
        while fp.segments.len() >= 2 && i + 1 < fp.segments.len() {
            let seg_a = &fp.segments[i];
            let seg_b = &fp.segments[i + 1];
            if matches!((seg_a, seg_b), (Segment::Line(_), Segment::Line(_)))
                || matches!(seg_a, Segment::Arc { .. })
                || matches!(seg_b, Segment::Arc { .. })
            {
                i += 1;
                continue;
            }
            let starts = chain_starts(fp);
            let p0 = starts[i];
            let p1 = seg_a.end();
            let p2 = seg_b.end();
            let (Some(d0), Some(d2)) = (
                end_direction(seg_a, p0, false),
                end_direction(seg_b, p1, true),
            ) else {
                i += 1;
                continue;
            };
            let (Some(d1_in), Some(d1_out)) = (
                end_direction(seg_a, p0, true),
                end_direction(seg_b, p1, false),
            ) else {
                i += 1;
                continue;
            };
            let turn = ((d1_in.0 * d1_out.0 + d1_in.1 * d1_out.1).clamp(-1.0, 1.0))
                .acos()
                .to_degrees();
            let max_turn = match (seg_a, seg_b) {
                (Segment::Cubic(..), Segment::Cubic(..)) => 25.0,
                _ => 30.0,
            };
            if turn > max_turn {
                i += 1;
                continue;
            }
            let l1 = match seg_a {
                Segment::Line(_) => p0.dist(p1),
                Segment::Cubic(c1, c2, _) => (p0.dist(*c1) + c1.dist(*c2) + c2.dist(p1) + p0.dist(p1)) * 0.5,
                _ => p0.dist(p1),
            };
            let l2 = match seg_b {
                Segment::Line(_) => p1.dist(p2),
                Segment::Cubic(c1, c2, _) => (p1.dist(*c1) + c1.dist(*c2) + c2.dist(p2) + p1.dist(p2)) * 0.5,
                _ => p1.dist(p2),
            };
            let tot_len = l1 + l2;
            if tot_len < 1e-4 {
                i += 1;
                continue;
            }
            let mut z = Vec::with_capacity(17);
            for k in 0..=8 {
                z.push(eval_segment(seg_a, p0, k as f64 / 8.0));
            }
            for k in 1..=8 {
                z.push(eval_segment(seg_b, p1, k as f64 / 8.0));
            }
            let u1 = Vec2 { x: d0.0, y: d0.1 };
            let u2 = Vec2 { x: d2.0, y: d2.1 };
            let Some(cubic_seg) = fit_c1_cubic(&z, p0, p2, u1, u2, tot_len) else {
                i += 1;
                continue;
            };
            let before_segs = fp.segments.clone();
            let mut merged = fp.clone();
            merged.segments[i] = cubic_seg.clone();
            merged.segments.remove(i + 1);
            let old = stray(&before_segs[i..i + 2], &starts[i..i + 2], pts, sigma);
            let new = stray(&[cubic_seg], &[p0], pts, sigma);
            if accept_ring(price::SMOOTH, (fp.start, &before_segs), &merged, pts, sigma, 2.0)
                || (new <= old.max(CURVE_SLACK))
            {
                *fp = merged;
                st.lines_to_cubic += 1;
            } else {
                st.reverted += 1;
                i += 1;
            }
        }

        // 5. Try closed ring wrap-around join (n-1 and 0)
        if fp.closed && fp.segments.len() >= 3 {
            let n = fp.segments.len();
            let seg_a = &fp.segments[n - 1];
            let seg_b = &fp.segments[0];
            if !matches!(seg_a, Segment::Arc { .. }) && !matches!(seg_b, Segment::Arc { .. }) {
                let starts = chain_starts(fp);
                let p0 = starts[n - 1];
                let p1 = seg_a.end();
                let p2 = seg_b.end();
                if let (Some(d0), Some(d2), Some(d1_in), Some(d1_out)) = (
                    end_direction(seg_a, p0, false),
                    end_direction(seg_b, p1, true),
                    end_direction(seg_a, p0, true),
                    end_direction(seg_b, p1, false),
                ) {
                    let turn = ((d1_in.0 * d1_out.0 + d1_in.1 * d1_out.1).clamp(-1.0, 1.0))
                        .acos()
                        .to_degrees();
                    let max_turn = match (seg_a, seg_b) {
                        (Segment::Line(_), Segment::Line(_)) => 50.0,
                        (Segment::Cubic(..), Segment::Cubic(..)) => 25.0,
                        _ => 30.0,
                    };
                    if turn <= max_turn {
                        let l1 = match seg_a {
                            Segment::Line(_) => p0.dist(p1),
                            Segment::Cubic(c1, c2, _) => (p0.dist(*c1) + c1.dist(*c2) + c2.dist(p1) + p0.dist(p1)) * 0.5,
                            _ => p0.dist(p1),
                        };
                        let l2 = match seg_b {
                            Segment::Line(_) => p1.dist(p2),
                            Segment::Cubic(c1, c2, _) => (p1.dist(*c1) + c1.dist(*c2) + c2.dist(p2) + p1.dist(p2)) * 0.5,
                            _ => p1.dist(p2),
                        };
                        let tot_len = l1 + l2;
                        if tot_len >= 1e-4 {
                            let mut z = Vec::with_capacity(17);
                            for k in 0..=8 {
                                z.push(eval_segment(seg_a, p0, k as f64 / 8.0));
                            }
                            for k in 1..=8 {
                                z.push(eval_segment(seg_b, p1, k as f64 / 8.0));
                            }
                            let u1 = Vec2 { x: d0.0, y: d0.1 };
                            let u2 = Vec2 { x: d2.0, y: d2.1 };
                            if let Some(cubic_seg) = fit_c1_cubic(&z, p0, p2, u1, u2, tot_len) {
                                let before_segs = fp.segments.clone();
                                let mut merged = fp.clone();
                                merged.start = p0;
                                merged.segments[0] = cubic_seg.clone();
                                merged.segments.pop();
                                let old = stray(&[before_segs[n - 1].clone(), before_segs[0].clone()], &[p0, p1], pts, sigma);
                                let new = stray(&[cubic_seg], &[p0], pts, sigma);
                                if accept_ring(price::SMOOTH, (fp.start, &before_segs), &merged, pts, sigma, 2.0)
                                    || (new <= old.max(CURVE_SLACK))
                                {
                                    *fp = merged;
                                    st.lines_to_cubic += 1;
                                } else {
                                    st.reverted += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        if st.lines_to_cubic == count_before {
            break;
        }
    }
}

/// Equal handle lengths within [`LEN_MATCH`]. (This used to be called "the smooth-point
/// tool's signature", but a smooth node in an editor equalises the two handles *at a
/// node*, which belong to different segments; this pass does something else.)
///
/// Per cubic, not per node: the two handles compared are the same segment's, `l1 =
/// |c1 − start|` and `l2 = |end − c2|` (px). When the shorter is at least `1 − LEN_MATCH`
/// (90%) of the longer, both are rescaled to their mean `m = (l1 + l2) / 2` along their own
/// directions, so the curve's two ends pull equally. Directions and nodes do not move.
/// Lines, arcs, zero-length handles and handles already equal are skipped; each change is
/// kept or reverted on its own.
fn pass_equalize(
    fp: &mut FittedPath,
    starts: &[Point],
    pts: &[Point],
    sigma: &[f64],
    st: &mut EditStats,
) {
    let n = fp.segments.len();
    for i in 0..n {
        let end = starts[i + 1];
        let Some((c1, c2, _)) = cubic(&fp.segments[i]) else {
            continue;
        };
        let l1 = (c1.x - starts[i].x).hypot(c1.y - starts[i].y);
        let l2 = (end.x - c2.x).hypot(end.y - c2.y);
        if l1 < 1e-9 || l2 < 1e-9 {
            continue;
        }
        let r = l1.min(l2) / l1.max(l2);
        if !(1.0 - LEN_MATCH..=1.0).contains(&r) || (l1 - l2).abs() <= 1e-9 {
            continue;
        }
        let before = fp.segments.clone();
        let m = (l1 + l2) / 2.0;
        let nc1 = Point::new(
            starts[i].x + (c1.x - starts[i].x) / l1 * m,
            starts[i].y + (c1.y - starts[i].y) / l1 * m,
        );
        let nc2 = Point::new(
            end.x + (c2.x - end.x) / l2 * m,
            end.y + (c2.y - end.y) / l2 * m,
        );
        if let Segment::Cubic(a, b, _) = &mut fp.segments[i] {
            *a = nc1;
            *b = nc2;
        }
        let old = stray(&before, starts, pts, sigma);
        let new = stray(&fp.segments, &chain_starts(fp), pts, sigma);
        if accept_ring(price::EQUAL, (fp.start, &before), fp, pts, sigma, 0.0)
            || (new <= old.max(CURVE_SLACK))
        {
            st.len_sym += 1;
        } else {
            fp.segments = before;
            st.reverted += 1;
        }
    }
}

/// Regularize oversized cubic handles: in human SVG design, handle lengths are typically
/// between 0.25 and 0.38 of the chord length. When a trace leaves handles > 0.42 chords
/// (common in unconstrained DP fitting), softly pulls them towards 0.36 chords along their
/// existing directions, guarded by MDL price or CURVE_SLACK.
fn pass_handle_lengths(
    fp: &mut FittedPath,
    _starts: &[Point],
    pts: &[Point],
    sigma: &[f64],
    st: &mut EditStats,
) {
    let n = fp.segments.len();
    for i in 0..n {
        let cur_starts = chain_starts(fp);
        let Some((c1, c2, end)) = cubic(&fp.segments[i]) else {
            continue;
        };
        let p0 = cur_starts[i];
        let chord = p0.dist(end);
        if chord < 2.0 {
            continue;
        }
        let l1 = p0.dist(c1);
        let l2 = end.dist(c2);
        let r1 = l1 / chord;
        let r2 = l2 / chord;
        if r1 <= 0.40 && r2 <= 0.40 {
            continue;
        }
        let before = fp.segments.clone();
        let target_r1 = if r1 > 0.40 { 0.36 } else { r1 };
        let target_r2 = if r2 > 0.40 { 0.36 } else { r2 };
        let dir1 = Point::new((c1.x - p0.x) / l1, (c1.y - p0.y) / l1);
        let dir2 = Point::new((c2.x - end.x) / l2, (c2.y - end.y) / l2);
        let mut applied = false;
        for scale in [1.0, 0.75, 0.50, 0.25] {
            let eff_r1 = r1 + scale * (target_r1 - r1);
            let eff_r2 = r2 + scale * (target_r2 - r2);
            let nc1 = Point::new(p0.x + dir1.x * eff_r1 * chord, p0.y + dir1.y * eff_r1 * chord);
            let nc2 = Point::new(end.x + dir2.x * eff_r2 * chord, end.y + dir2.y * eff_r2 * chord);
            if let Segment::Cubic(a, b, _) = &mut fp.segments[i] {
                *a = nc1;
                *b = nc2;
            }
            let old = stray(&before, &cur_starts, pts, sigma);
            let new = stray(&fp.segments, &chain_starts(fp), pts, sigma);
            let ring = Touched {
                pts,
                sigma,
                before: (fp.start, &before),
                after: (fp.start, &fp.segments),
            };
            if priced(price::SMOOTH, &[ring], 2.0).unwrap_or(false)
                || (new <= old.max(CURVE_SLACK))
            {
                applied = true;
                st.axis_snaps += 1;
                break;
            }
            fp.segments = before.clone();
        }
        if !applied {
            st.reverted += 1;
        }
    }
}

/// Equalize handle lengths across a smooth node between two cubics within a ring.
///
/// In vector editors and artist SVGs, smooth points frequently have equal handle lengths
/// (e.g. 42% in human SVG vs 6% in raw trace), which writes an SVG `S` command.
/// For adjacent cubics meeting at node `k` with turn <= [`G1_SNAP_DEG`], if their handle
/// lengths are within reach (`ratio >= 0.35` or `diff <= 5.0 px`), both handles are
/// set to their mean length `m = (l_in + l_out) / 2` along their common tangent.
/// Both control points are symmetric reflections about the node, producing `h_ratio = 0.0`.
fn pass_node_equalize(
    fp: &mut FittedPath,
    _starts: &[Point],
    pts: &[Point],
    sigma: &[f64],
    st: &mut EditStats,
) {
    let n = fp.segments.len();
    if n < 2 {
        return;
    }
    let nodes = if fp.closed { n } else { n + 1 };
    for k in 0..nodes {
        let prev = if k > 0 {
            Some(k - 1)
        } else if fp.closed && n > 0 {
            Some(n - 1)
        } else {
            None
        };
        let next = (k < n).then_some(k);
        let (Some(p), Some(q)) = (prev, next) else {
            continue;
        };
        let cur_starts = chain_starts(fp);
        let node = cur_starts[k.min(n)];

        let seg_p = &fp.segments[p];
        let seg_q = &fp.segments[q];

        // Case 1: Both are Cubics
        if let (Some((_, pc2, _)), Some((nc1, _, _))) = (cubic(seg_p), cubic(seg_q)) {
            let hp = (pc2.x - node.x, pc2.y - node.y);
            let lp = hp.0.hypot(hp.1);
            let hq = (nc1.x - node.x, nc1.y - node.y);
            let lq = hq.0.hypot(hq.1);

            if lp < 1e-4 || lq < 1e-4 {
                continue;
            }

            let tp = (-hp.0 / lp, -hp.1 / lp);
            let tq = (hq.0 / lq, hq.1 / lq);

            let cos = (tp.0 * tq.0 + tp.1 * tq.1).clamp(-1.0, 1.0);
            let turn = cos.acos().to_degrees();
            if turn > 30.0 {
                continue;
            }

            let on_axis = |d: (f64, f64)| d.0.abs() < 1e-3 || d.1.abs() < 1e-3;
            let dir = if on_axis(tp) && !on_axis(tq) {
                tp
            } else if on_axis(tq) && !on_axis(tp) {
                tq
            } else {
                let sum = (tp.0 + tq.0, tp.1 + tq.1);
                let norm = sum.0.hypot(sum.1);
                if norm < 1e-9 {
                    continue;
                }
                let cand = (sum.0 / norm, sum.1 / norm);
                let deg = cand.1.atan2(cand.0).to_degrees();
                if let Some((target_deg, _)) = snap_target(deg) {
                    let r = target_deg.to_radians();
                    (r.cos(), r.sin())
                } else {
                    cand
                }
            };

            let m_arith = (lp + lq) / 2.0;
            let m_geom = (lp * lq).sqrt();
            let before = fp.segments.clone();
            let mut applied = false;

            for m in [m_arith, m_geom] {
                for frac in [1.0, 0.75, 0.50, 0.25] {
                    let cur_lp = lp + frac * (m - lp);
                    let cur_lq = lq + frac * (m - lq);
                    let new_pc2 = Point::new(node.x - dir.0 * cur_lp, node.y - dir.1 * cur_lp);
                    let new_nc1 = Point::new(node.x + dir.0 * cur_lq, node.y + dir.1 * cur_lq);
                    if let Segment::Cubic(_, b, _) = &mut fp.segments[p] {
                        *b = new_pc2;
                    }
                    if let Segment::Cubic(a, _, _) = &mut fp.segments[q] {
                        *a = new_nc1;
                    }
                    let old = stray(&before, &cur_starts, pts, sigma);
                    let new = stray(&fp.segments, &chain_starts(fp), pts, sigma);
                    let ring = Touched {
                        pts,
                        sigma,
                        before: (fp.start, &before),
                        after: (fp.start, &fp.segments),
                    };
                    let p_res = priced(price::SMOOTH, &[ring], 2.0);
                    if p_res.unwrap_or(false) || (new <= old.max(CURVE_SLACK)) {
                        if frac >= 0.99 {
                            st.node_sym += 1;
                        } else {
                            st.g1_joins += 1;
                        }
                        applied = true;
                        break;
                    }
                    fp.segments = before.clone();
                }
                if applied {
                    break;
                }
            }
            if !applied {
                let new_pc2 = Point::new(node.x - dir.0 * lp, node.y - dir.1 * lp);
                let new_nc1 = Point::new(node.x + dir.0 * lq, node.y + dir.1 * lq);
                if let Segment::Cubic(_, b, _) = &mut fp.segments[p] {
                    *b = new_pc2;
                }
                if let Segment::Cubic(a, _, _) = &mut fp.segments[q] {
                    *a = new_nc1;
                }
                let old = stray(&before, &cur_starts, pts, sigma);
                let new = stray(&fp.segments, &chain_starts(fp), pts, sigma);
                let ring = Touched {
                    pts,
                    sigma,
                    before: (fp.start, &before),
                    after: (fp.start, &fp.segments),
                };
                if priced(price::SMOOTH, &[ring], 2.0).unwrap_or(false)
                    || (new <= old.max(CURVE_SLACK))
                {
                    st.g1_joins += 1;
                    applied = true;
                } else {
                    fp.segments = before.clone();
                }
            }
            if !applied {
                st.reverted += 1;
            }
            continue;
        }

        // Case 2: Cubic meeting Line (Cubic, Line)
        if let (Some((_, pc2, _)), Segment::Line(end_q)) = (cubic(seg_p), seg_q) {
            let hp = (pc2.x - node.x, pc2.y - node.y);
            let lp = hp.0.hypot(hp.1);
            let line_d = (end_q.x - node.x, end_q.y - node.y);
            let line_l = line_d.0.hypot(line_d.1);
            if lp >= 1e-4 && line_l >= 1e-4 {
                let tp = (-hp.0 / lp, -hp.1 / lp);
                let t_line = (line_d.0 / line_l, line_d.1 / line_l);
                let turn = (tp.0 * t_line.0 + tp.1 * t_line.1).clamp(-1.0, 1.0).acos().to_degrees();
                if turn <= 30.0 {
                    let before = fp.segments.clone();
                    let mut applied = false;
                    for scale in [1.0, 0.9, 0.8] {
                        let new_pc2 = Point::new(node.x - t_line.0 * lp * scale, node.y - t_line.1 * lp * scale);
                        if let Segment::Cubic(_, b, _) = &mut fp.segments[p] {
                            *b = new_pc2;
                        }
                        let old = stray(&before, &cur_starts, pts, sigma);
                        let new = stray(&fp.segments, &chain_starts(fp), pts, sigma);
                        let ring = Touched {
                            pts,
                            sigma,
                            before: (fp.start, &before),
                            after: (fp.start, &fp.segments),
                        };
                        if priced(price::SMOOTH, &[ring], 2.0).unwrap_or(false)
                            || (new <= old.max(CURVE_SLACK))
                        {
                            st.g1_joins += 1;
                            applied = true;
                            break;
                        }
                        fp.segments = before.clone();
                    }
                    if !applied {
                        st.reverted += 1;
                    }
                }
            }
            continue;
        }

        // Case 3: Line meeting Cubic (Line, Cubic)
        if let (Segment::Line(_), Some((nc1, _, _))) = (seg_p, cubic(seg_q)) {
            let hq = (nc1.x - node.x, nc1.y - node.y);
            let lq = hq.0.hypot(hq.1);
            let line_d = (node.x - cur_starts[p].x, node.y - cur_starts[p].y);
            let line_l = line_d.0.hypot(line_d.1);
            if lq >= 1e-4 && line_l >= 1e-4 {
                let t_line = (line_d.0 / line_l, line_d.1 / line_l);
                let tq = (hq.0 / lq, hq.1 / lq);
                let turn = (t_line.0 * tq.0 + t_line.1 * tq.1).clamp(-1.0, 1.0).acos().to_degrees();
                if turn <= 30.0 {
                    let before = fp.segments.clone();
                    let mut applied = false;
                    for scale in [1.0, 0.9, 0.8] {
                        let new_nc1 = Point::new(node.x + t_line.0 * lq * scale, node.y + t_line.1 * lq * scale);
                        if let Segment::Cubic(a, _, _) = &mut fp.segments[q] {
                            *a = new_nc1;
                        }
                        let old = stray(&before, &cur_starts, pts, sigma);
                        let new = stray(&fp.segments, &chain_starts(fp), pts, sigma);
                        let ring = Touched {
                            pts,
                            sigma,
                            before: (fp.start, &before),
                            after: (fp.start, &fp.segments),
                        };
                        if priced(price::SMOOTH, &[ring], 2.0).unwrap_or(false)
                            || (new <= old.max(CURVE_SLACK))
                        {
                            st.g1_joins += 1;
                            applied = true;
                            break;
                        }
                        fp.segments = before.clone();
                    }
                    if !applied {
                        st.reverted += 1;
                    }
                }
            }
            continue;
        }
    }
}

/// The same curve reflected about `cx` and traversed backwards, so that it ends
/// where the original began. Reversing an arc flips its sweep and reflecting it
/// flips the sweep again, so the two cancel and only the rotation negates.
///
/// The reflection is `mir(x, y) = (2·cx − x, y)`, a mirror in the vertical line `x = cx`.
/// A cubic from `s` through `c1`, `c2` to `e` becomes one from `mir(e)` through `mir(c2)`,
/// `mir(c1)` to `mir(s)`: reversing a Bézier curve reverses its control points. The
/// caller supplies `seg_start` because a segment stores only its end; the new segment's
/// start is implied by whatever precedes it, and must be `mir(e)`.
fn mirror_reverse(seg: &Segment, seg_start: Point, cx: f64) -> Segment {
    let mir = |p: Point| Point::new(2.0 * cx - p.x, p.y);
    match *seg {
        Segment::Cubic(c1, c2, _) => Segment::Cubic(mir(c2), mir(c1), mir(seg_start)),
        Segment::Line(_) => Segment::Line(mir(seg_start)),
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
            phi: -phi,
            large_arc,
            sweep,
            end: mir(seg_start),
        },
    }
}

/// One segment cut in two at `t`, drawing exactly what it drew before. De
/// Casteljau for a cubic, a lerp for a line; an arc has no exact split here and
/// declines, so a ring whose axis crosses one is left alone.
///
/// De Casteljau: interpolate each consecutive pair of control points at `t`, then the
/// results again, until one point is left. That point `m` is the curve at `t`, and the
/// intermediate points are the control points of the two halves, `(s, p01, p012, m)` and
/// `(m, p123, p23, e)`. It is exact, so the two halves draw precisely the original curve.
/// `t` is expected in `(0, 1)`; the caller only splits strictly inside a segment.
fn split_at(seg: &Segment, start: Point, t: f64) -> Option<(Segment, Segment)> {
    let lerp = |p: Point, q: Point| Point::new(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t);
    match *seg {
        Segment::Cubic(c1, c2, e) => {
            let (p01, p12, p23) = (lerp(start, c1), lerp(c1, c2), lerp(c2, e));
            let (p012, p123) = (lerp(p01, p12), lerp(p12, p23));
            let m = lerp(p012, p123);
            Some((Segment::Cubic(p01, p012, m), Segment::Cubic(p123, p23, e)))
        }
        Segment::Line(e) => Some((Segment::Line(lerp(start, e)), Segment::Line(e))),
        Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } => {
            let f = arc_ellipse_center(start, rx, ry, phi, large_arc, sweep, end);
            let m = f.at(f.theta1 + f.delta * t);
            let delta1 = f.delta * t;
            let delta2 = f.delta * (1.0 - t);
            let pi = std::f64::consts::PI;
            Some((
                Segment::Arc {
                    rx,
                    ry,
                    phi,
                    large_arc: delta1.abs() > pi,
                    sweep,
                    end: m,
                },
                Segment::Arc {
                    rx,
                    ry,
                    phi,
                    large_arc: delta2.abs() > pi,
                    sweep,
                    end,
                },
            ))
        }
    }
}

/// Where inside a segment the vertical line `x = cx` cuts it, if it does. Found by
/// bracketing a sign change and bisecting, which needs nothing of the segment but
/// the ability to evaluate it.
///
/// `f(t) = x(t) − cx` is sampled at 32 even steps of `t`; the first interval where `f`
/// changes sign or touches zero is narrowed by 50 rounds of bisection, far below any
/// visible distance. Only the first crossing in the segment is found. Returns
/// `t` strictly inside `(1e-6, 1 − 1e-6)`, and `None` when the segment does not cross,
/// when the crossing is at an end (already a node), or when two crossings fall inside one
/// sampling step and cancel out.
fn interior_crossing(seg: &Segment, start: Point, cx: f64) -> Option<f64> {
    const STEPS: usize = 32;
    let x = |t: f64| eval_segment(seg, start, t).x - cx;
    let f0 = x(0.0);
    if f0 == 0.0 {
        // the start node is already the crossing; the caller counts that case
        return None;
    }
    let (mut lo, mut flo) = (0.0_f64, f0);
    for k in 1..=STEPS {
        let hi = k as f64 / STEPS as f64;
        let fhi = x(hi);
        // `<=`, not `<`: a sample can land exactly on the axis, and a strict test
        // then walks straight past the crossing it is looking for. Axis-aligned
        // artwork makes that the common case, not the corner one -- a line crossing
        // at t = 1/2 was missed entirely.
        if flo * fhi <= 0.0 {
            let (mut a, mut b) = (lo, hi);
            for _ in 0..50 {
                let m = 0.5 * (a + b);
                if x(a) * x(m) <= 0.0 {
                    b = m;
                } else {
                    a = m;
                }
            }
            let t = 0.5 * (a + b);
            return (t > 1e-6 && t < 1.0 - 1e-6).then_some(t);
        }
        lo = hi;
        flo = fhi;
    }
    None
}

/// The ring with the axis crossings turned into nodes, splitting whichever segment
/// each one falls inside. Returns the segments, the chain of node positions and how
/// many splits it took; `None` when a crossing lands inside an arc, which has no
/// exact split here.
///
/// A segment whose start or end is already within [`AXIS_NODE`] (1 px) of the axis is
/// not split: that node will serve as the crossing. The chain is rebuilt only when
/// something was split; otherwise it is `starts` unchanged.
fn with_axis_nodes(
    fp: &FittedPath,
    starts: &[Point],
    cx: f64,
) -> Option<(Vec<Segment>, Vec<Point>, usize)> {
    let mut segs = fp.segments.clone();
    let mut chain = starts.to_vec();
    let on_axis = |p: Point| (p.x - cx).abs() <= AXIS_NODE;
    let mut splits: Vec<(usize, f64)> = Vec::new();
    for i in 0..segs.len() {
        if on_axis(chain[i]) || on_axis(chain[i + 1]) {
            continue; // an endpoint is already the crossing
        }
        if let Some(t) = interior_crossing(&segs[i], chain[i], cx) {
            splits.push((i, t));
        }
    }
    // Highest index first, so the earlier ones keep their positions.
    for &(i, t) in splits.iter().rev() {
        let (a, b) = split_at(&segs[i], chain[i], t)?;
        segs.splice(i..=i, [a, b]);
    }
    if !splits.is_empty() {
        chain = std::iter::once(fp.start)
            .chain(segs.iter().map(|s| s.end()))
            .collect();
    }
    Some((segs, chain, splits.len()))
}

/// The ring rebuilt from whichever of its two halves describes the traced points
/// better: that half kept as drawn, and the other replaced by its reflection.
/// Returns how far the result strays from those points, where it starts, and its
/// segments.
///
/// `poles` are the indices in `chain` of the two nodes on the axis. Both are first moved
/// horizontally onto `x = cx`, since a point on the mirror line is its own reflection;
/// that is what lets the rebuilt ring close. For each direction, pole to pole, the
/// segments of that half are kept (the last one ending on the far pole) and followed by the
/// same segments reflected and reversed ([`mirror_reverse`]), which walk back to the start.
///
/// The "stray" is the one-sided (directed) Hausdorff distance from the new ring to the
/// traced points: `max over samples s of min over points q of |s − q|`, in px, with 16
/// samples per segment. The direction with the smaller stray wins (the first on a tie).
/// `None` only when neither half has a segment to keep, which cannot happen with two
/// distinct poles.
fn better_half(
    segs: &[Segment],
    chain: &[Point],
    poles: (usize, usize),
    cx: f64,
    pts: &[Point],
) -> Option<(f64, Point, Vec<Segment>)> {
    let (p, q) = poles;
    let n = segs.len();
    // A node the axis passes through is its own mirror, so put it exactly on the
    // axis. That is what lets the ring close: the reflected run ends on the mirror
    // of the first pole, which is the first pole itself only once it sits at `cx`.
    let mut nodes = chain.to_vec();
    nodes[p] = Point::new(cx, chain[p].y);
    nodes[q] = Point::new(cx, chain[q].y);

    let mut best: Option<(f64, Point, Vec<Segment>)> = None;
    for (from, to) in [(p, q), (q, p)] {
        // keep the segments from one pole to the other, then append that same run
        // reflected and reversed
        let mut keep = Vec::new();
        let mut k = from;
        while k != to {
            keep.push(k);
            k = (k + 1) % n;
        }
        let mut out: Vec<Segment> = keep.iter().map(|&k| segs[k].clone()).collect();
        if let Some(last) = out.last_mut() {
            set_end(last, nodes[to]); // the kept run finishes on the far pole
        }
        for &k in keep.iter().rev() {
            out.push(mirror_reverse(&segs[k], nodes[k], cx));
        }
        if out.len() < 2 {
            continue;
        }
        let start = nodes[from];
        let built: Vec<Point> = std::iter::once(start)
            .chain(out.iter().map(|s| s.end()))
            .collect();
        let stray = samples(&out, &built, 16)
            .iter()
            .map(|p| pts.iter().map(|q| p.dist(*q)).fold(f64::INFINITY, f64::min))
            .fold(0.0, f64::max);
        if best.as_ref().is_none_or(|(b, _, _)| stray < *b) {
            best = Some((stray, start, out));
        }
    }
    best
}

/// Mirror lock: a closed ring whose reflection about its own vertical centre axis
/// lands back on itself is rewritten so that it does so *exactly* -- one half is
/// kept and the other replaced by its reflection.
///
/// Replacing a half, rather than averaging the two, is what makes this work on
/// traced geometry. The fitter segments the two halves independently and rarely
/// gives them the same number of segments (5 against 6 on the test heart), so no
/// pairing between them exists to average: pairing by nearest mirrored midpoint
/// lets segment i pair with j while i+1 pairs with j-2, the shared endpoints the
/// two pairs compute then disagree, and the chain tears -- measured as a 21 px
/// stray on a ring that is symmetric to the pixel. Reflecting a whole half cannot
/// tear, because the seam sits on the two points where the axis meets the ring,
/// and each of those is its own mirror.
///
/// Those two points are rarely nodes. Measured over the corpus, every ring that
/// passed the symmetry test was then thrown away for want of them: 9 rings had one
/// node on the axis and 9 had none, and not one had two. A traced shape has no
/// reason to put a node where its axis happens to fall, so the crossing is found
/// inside whichever segment contains it and that segment is split there -- which
/// draws the same curve, and costs one node.
///
/// Both halves are tried and the one that strays less from the traced points wins,
/// so the sloppier half is the one that gets replaced.
///
/// The steps, all in px:
///
/// 1. Only a ring that is closed (by flag, or with its end within 0.05 px of its start)
///    and has at least four segments is considered.
/// 2. The candidate axis is the vertical line through the middle of the traced points'
///    x range, `cx = (min x + max x) / 2`, rounded to the emitter's grid [`EMIT_GRID`].
///    Only left-right symmetry is looked for.
/// 3. Symmetry test on the evidence, not the fit: at least [`MIRROR_KEEP`] (95%) of the
///    traced points must have a traced point within `3·σ_0 + EDIT_SLACK` of their
///    reflection. `σ_0` is the first point's sigma, used for every point here (unlike the
///    acceptance test, which uses each point's own).
/// 4. The axis crossings are made into nodes ([`with_axis_nodes`]); exactly two nodes must
///    then lie within [`AXIS_NODE`] of the axis. An arc at a crossing, or any other count,
///    declines.
/// 5. The better half is mirrored ([`better_half`]) and the result is kept only if it
///    passes the acceptance test with the larger [`MIRROR_SLACK`] budget; otherwise the
///    ring is left exactly as it was and counted as reverted.
///
/// `INKVEC_EDIT_DEBUG` prints why each ring was declined or how far the locked one strays.
fn pass_mirror(
    fp: &mut FittedPath,
    starts: &[Point],
    pts: &[Point],
    sigma: &[f64],
    global_cx: Option<f64>,
    st: &mut EditStats,
) {
    let geometrically_closed = fp
        .segments
        .last()
        .map(|s| s.end().dist(fp.start) <= 0.05)
        .unwrap_or(false);
    if (!fp.closed && !geometrically_closed) || fp.segments.len() < 2 {
        return;
    }
    let debug = inkvec_core::env::flag("INKVEC_EDIT_DEBUG");
    let xs: Vec<f64> = pts.iter().map(|p| p.x).collect();
    let cx_raw = (xs.iter().cloned().fold(f64::MAX, f64::min)
        + xs.iter().cloned().fold(f64::MIN, f64::max))
        / 2.0;
    // Put the axis on the grid the emitter writes, so that a mirrored pair rounds to
    // a mirrored pair and a node *on* the axis writes the axis exactly. Without it
    // an exactly-mirrored ring still emitted pairs 0.01 px apart.
    let cx_local = (cx_raw / EMIT_GRID).round() * EMIT_GRID;
    let mut candidate_cxs = vec![cx_local];
    if let Some(gcx) = global_cx {
        if (cx_local - gcx).abs() <= 2.5 && (cx_local - gcx).abs() > 1e-4 {
            candidate_cxs.insert(0, gcx);
        }
    }

    for cx in candidate_cxs {
        let mir = |p: Point| Point::new(2.0 * cx - p.x, p.y);

        // Is the drawing itself symmetric? Asked of the measured points, not of the
        // fit, so a ring is only locked when the evidence says it was drawn that way.
        let mut hit = 0;
        for p in pts {
            if pts
                .iter()
                .any(|q| mir(*p).dist(*q) <= 3.0 * sigma[0] + EDIT_SLACK)
            {
                hit += 1;
            }
        }
        if (hit as f64) < MIRROR_KEEP * pts.len() as f64 {
            continue;
        }

        let Some((segs, chain, splits)) = with_axis_nodes(fp, starts, cx) else {
            diag::debug(debug, || {
                "    mirror: the axis crosses an arc -- declined".into()
            });
            continue;
        };
        let n = segs.len();
        let poles: Vec<usize> = (0..n)
            .filter(|&k| (chain[k].x - cx).abs() <= AXIS_NODE)
            .collect();
        if poles.len() != 2 {
            diag::debug(debug, || {
                format!(
                    "    mirror: {} points on the axis after {splits} split(s), want 2 -- declined",
                    poles.len(),
                )
            });
            continue;
        }

        let (p, q) = (poles[0], poles[1]);
        let Some((stray, start, out)) = better_half(&segs, &chain, (p, q), cx, pts) else {
            continue;
        };
        diag::debug(debug, || {
            format!(
                "    mirror: {}/{} points reflect, {} split(s), poles {p},{q}, \
locked ring strays {stray:.3} px (budget {MIRROR_SLACK})",
                hit,
                pts.len(),
                splits
            )
        });

        // Judged against the mirror budget, not the handle one: locking moves geometry
        // by the asymmetry between the two traced halves, which is the whole point of
        // the pass and is larger than a handle snap's.
        let chain: Vec<Point> = std::iter::once(start)
            .chain(out.iter().map(|s| s.end()))
            .collect();
        let ring = Touched {
            pts,
            sigma,
            before: (fp.start, &fp.segments),
            after: (start, &out),
        };
        let credit = ((out.len() / 2) as f64).max(1.0) * 2.0;
        let ok = priced(price::MIRROR, &[ring], credit).unwrap_or(false)
            || guarded_slack(&out, &chain, pts, sigma, MIRROR_SLACK);
        if ok {
            st.mirror_rings += 1;
            fp.segments = out;
            fp.start = start;
            return;
        } else {
            st.reverted += 1;
        }
    }
}

/// The same curve reflected about `cx` in the forward direction.
fn mirror_forward(seg: &Segment, cx: f64) -> Segment {
    let mir = |p: Point| Point::new(2.0 * cx - p.x, p.y);
    match *seg {
        Segment::Line(e) => Segment::Line(mir(e)),
        Segment::Cubic(c1, c2, e) => Segment::Cubic(mir(c1), mir(c2), mir(e)),
        Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } => Segment::Arc {
            rx,
            ry,
            phi: -phi,
            large_arc,
            sweep: !sweep,
            end: mir(end),
        },
    }
}

/// Bilateral mirror lock: pairs of distinct edges or rings whose source points reflect onto
/// each other across `global_cx` (e.g. left eye / right eye, left brow / right brow, left jaw /
/// right jaw) are rewritten so that one is the exact reflection of the other.
fn pass_pairwise_mirror(
    fps: &mut [FittedPath],
    polys: &[inkvec_core::Polyline],
    prims: &[Option<PrimitiveFit>],
    global_cx: Option<f64>,
    st: &mut EditStats,
) {
    let Some(cx) = global_cx else {
        return;
    };
    let n = fps.len();
    if n < 2 {
        return;
    }

    struct EdgeInfo {
        valid: bool,
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
    }

    let mut info: Vec<EdgeInfo> = Vec::with_capacity(n);
    for i in 0..n {
        if prims[i].is_some() || fps[i].segments.is_empty() || polys[i].points.len() < 2 {
            info.push(EdgeInfo {
                valid: false,
                min_x: 0.0,
                max_x: 0.0,
                min_y: 0.0,
                max_y: 0.0,
            });
            continue;
        }
        let pts = &polys[i].points;
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in pts {
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
        info.push(EdgeInfo {
            valid: true,
            min_x,
            max_x,
            min_y,
            max_y,
        });
    }

    let mir = |p: Point| Point::new(2.0 * cx - p.x, p.y);
    let mut matched: std::collections::HashSet<usize> = std::collections::HashSet::new();

    for i in 0..n {
        if !info[i].valid || matched.contains(&i) {
            continue;
        }
        let inf_i = &info[i];
        let mir_min_xi = 2.0 * cx - inf_i.max_x;
        let mir_max_xi = 2.0 * cx - inf_i.min_x;

        let mut best_pair: Option<(usize, f64)> = None;

        for j in (i + 1)..n {
            if !info[j].valid || matched.contains(&j) {
                continue;
            }
            let inf_j = &info[j];
            if (mir_min_xi - inf_j.min_x).abs() > 2.5
                || (mir_max_xi - inf_j.max_x).abs() > 2.5
                || (inf_i.min_y - inf_j.min_y).abs() > 2.5
                || (inf_i.max_y - inf_j.max_y).abs() > 2.5
            {
                continue;
            }

            let pts_i = &polys[i].points;
            let pts_j = &polys[j].points;
            let tol_j = 3.0 * polys[j].sigma[0] + EDIT_SLACK;
            let mut hit_i = 0;
            for p in pts_i {
                let mp = mir(*p);
                if pts_j.iter().any(|q| mp.dist(*q) <= tol_j) {
                    hit_i += 1;
                }
            }
            if (hit_i as f64) < 0.85 * (pts_i.len() as f64) {
                continue;
            }

            let tol_i = 3.0 * polys[i].sigma[0] + EDIT_SLACK;
            let mut hit_j = 0;
            for q in pts_j {
                let mq = mir(*q);
                if pts_i.iter().any(|p| mq.dist(*p) <= tol_i) {
                    hit_j += 1;
                }
            }
            if (hit_j as f64) < 0.85 * (pts_j.len() as f64) {
                continue;
            }

            let score = (mir_min_xi - inf_j.min_x).abs()
                + (mir_max_xi - inf_j.max_x).abs()
                + (inf_i.min_y - inf_j.min_y).abs()
                + (inf_i.max_y - inf_j.max_y).abs();
            if best_pair.as_ref().is_none_or(|(_, s)| score < *s) {
                best_pair = Some((j, score));
            }
        }

        let Some((j, _)) = best_pair else {
            continue;
        };

        let segs_i_len = fps[i].segments.len();
        let segs_j_len = fps[j].segments.len();
        let (src, dst) = if segs_i_len < segs_j_len {
            (i, j)
        } else if segs_j_len < segs_i_len {
            (j, i)
        } else {
            let stray_i = stray(
                &fps[i].segments,
                &chain_starts(&fps[i]),
                &polys[i].points,
                &polys[i].sigma,
            );
            let stray_j = stray(
                &fps[j].segments,
                &chain_starts(&fps[j]),
                &polys[j].points,
                &polys[j].sigma,
            );
            if stray_i <= stray_j {
                (i, j)
            } else {
                (j, i)
            }
        };

        let src_fp = &fps[src];
        let dst_fp = &fps[dst];
        let is_closed = dst_fp.closed;

        let src_starts = chain_starts(src_fp);
        let src_end = src_fp.segments.last().unwrap().end();

        let cand1_start = mir(src_fp.start);
        let cand1_segs: Vec<Segment> = src_fp
            .segments
            .iter()
            .map(|s| mirror_forward(s, cx))
            .collect();

        let cand2_start = mir(src_end);
        let cand2_segs: Vec<Segment> = (0..src_fp.segments.len())
            .rev()
            .map(|k| mirror_reverse(&src_fp.segments[k], src_starts[k], cx))
            .collect();

        let align_closed = |start: Point, segs: Vec<Segment>, target: Point| -> (Point, Vec<Segment>) {
            if !is_closed || segs.is_empty() {
                return (start, segs);
            }
            let m = segs.len();
            let mut best_k = 0;
            let mut best_dist = start.dist(target);
            for k in 1..m {
                let d = segs[k - 1].end().dist(target);
                if d < best_dist {
                    best_dist = d;
                    best_k = k;
                }
            }
            if best_k == 0 {
                (start, segs)
            } else {
                let new_start = segs[best_k - 1].end();
                let mut rotated = Vec::with_capacity(m);
                rotated.extend_from_slice(&segs[best_k..m]);
                rotated.extend_from_slice(&segs[0..best_k]);
                (new_start, rotated)
            }
        };

        let (c1_start, c1_segs) = if is_closed {
            align_closed(cand1_start, cand1_segs, dst_fp.start)
        } else {
            (cand1_start, cand1_segs)
        };

        let (c2_start, c2_segs) = if is_closed {
            align_closed(cand2_start, cand2_segs, dst_fp.start)
        } else {
            (cand2_start, cand2_segs)
        };

        let c1_valid = if is_closed {
            true
        } else {
            c1_start.dist(dst_fp.start) <= 2.0 && c1_segs.last().unwrap().end().dist(dst_fp.segments.last().unwrap().end()) <= 2.0
        };

        let c2_valid = if is_closed {
            true
        } else {
            c2_start.dist(dst_fp.start) <= 2.0 && c2_segs.last().unwrap().end().dist(dst_fp.segments.last().unwrap().end()) <= 2.0
        };

        if !c1_valid && !c2_valid {
            continue;
        }

        let pts_dst = &polys[dst].points;
        let sig_dst = &polys[dst].sigma;

        let stray1 = if c1_valid {
            let ch1: Vec<Point> = std::iter::once(c1_start).chain(c1_segs.iter().map(|s| s.end())).collect();
            stray(&c1_segs, &ch1, pts_dst, sig_dst)
        } else {
            f64::INFINITY
        };

        let stray2 = if c2_valid {
            let ch2: Vec<Point> = std::iter::once(c2_start).chain(c2_segs.iter().map(|s| s.end())).collect();
            stray(&c2_segs, &ch2, pts_dst, sig_dst)
        } else {
            f64::INFINITY
        };

        let (win_start, win_segs) = if stray1 <= stray2 {
            (c1_start, c1_segs)
        } else {
            (c2_start, c2_segs)
        };

        let win_chain: Vec<Point> = std::iter::once(win_start).chain(win_segs.iter().map(|s| s.end())).collect();
        let ok = guarded_slack(&win_segs, &win_chain, pts_dst, sig_dst, MIRROR_SLACK);
        if ok {
            fps[dst].start = win_start;
            fps[dst].segments = win_segs;
            st.mirror_rings += 1;
            matched.insert(i);
            matched.insert(j);
        }
    }
}


/// Move node `node` of `fp` (0 its start, `k` the end of segment `k − 1`) to `p`, with its
/// handles: the control points either side of it move by the same amount. On a closed ring
/// node 0 is also the last segment's end.
fn move_node(fp: &mut FittedPath, node: usize, p: Point) {
    let n = fp.segments.len();
    let old = match node {
        0 => fp.start,
        k if k <= n => fp.segments[k - 1].end(),
        _ => return,
    };
    let d = (p.x - old.x, p.y - old.y);
    // The segment arriving at the node and the one leaving it.
    let arriving = if node > 0 {
        Some(node - 1)
    } else if fp.closed && n > 0 {
        Some(n - 1)
    } else {
        None
    };
    if node == 0 {
        fp.start = p;
    }
    if let Some(k) = arriving {
        set_end(&mut fp.segments[k], p);
        if let Segment::Cubic(_, c2, _) = &mut fp.segments[k] {
            *c2 = Point::new(c2.x + d.0, c2.y + d.1);
        }
    }
    if node < n {
        if let Segment::Cubic(c1, _, _) = &mut fp.segments[node] {
            *c1 = Point::new(c1.x + d.0, c1.y + d.1);
        }
    }
}

/// Move a segment's on-curve endpoint, whatever kind of segment it is. Control points
/// and arc parameters stay as they were: an arc, which SVG defines by its endpoints, is
/// redrawn with the same radii and flags between the new endpoints (SVG scales the radii
/// up if they have become too small to span them).
fn set_end(seg: &mut Segment, p: Point) {
    match seg {
        Segment::Cubic(_, _, e) | Segment::Line(e) => *e = p,
        Segment::Arc { end, .. } => *end = p,
    }
}

/// Node alignment across the whole drawing: node coordinates within [`NODE_ALIGN`]
/// of a shared target move onto it, so that shapes an artist would expect to line
/// up actually do. 98% of the nodes in the artist corpus share an exact x or y with
/// another node, which is what this is reaching for.
///
/// A ring's on-curve nodes are its segment *ends*: `start`, then `segments[k].end()`.
/// There is no start field to write, and `Cubic`'s first field is a control point --
/// treating it as the node moved handles onto node positions and collapsed every
/// `Line` to zero length, which is how the heart lost its bottom point.
///
/// The clustering is one-dimensional and done for x and for y separately. All nodes of
/// the rings listed in `free` (the non-primitive ones) are sorted by that coordinate; a
/// cluster is a run of consecutive values each within [`NODE_ALIGN`] (0.3 px) of the run's
/// first value, and every member moves to the value of the run's middle element (its
/// median). A node can therefore join one cluster in x and another in y. A moved node
/// carries its handles, as it does in an editor: the control points either side of it move
/// by the same amount, so its handles keep their directions and a smooth node stays smooth.
/// (Left behind, a handle a pixel long turned by up to 15 degrees for a 0.3 px move, and
/// the smooth node became a kink.)
///
/// The moves are then applied ring by ring, and each ring is held to the acceptance test
/// against its own polyline (`polys[i]` belongs to `fps[i]`). Unlike the other passes the
/// unit of acceptance is the whole ring: if any of its moves breaks the budget, all of that
/// ring's moves are undone and it counts as one revert. Because a shared cluster target is
/// computed before any ring is judged, a node in one ring may stay put while its partner in
/// another ring moves; they then no longer line up exactly, but neither has left the
/// evidence.
fn pass_nodes(
    fps: &mut [FittedPath],
    free: &[usize],
    polys: &[inkvec_core::Polyline],
    st: &mut EditStats,
) {
    #[derive(Clone, Copy)]
    struct NodeRef {
        fp: usize,
        node: usize, // 0 is the ring's start; k is the end of segment k-1
        x: f64,
        y: f64,
    }
    let mut nodes: Vec<NodeRef> = Vec::new();
    for &fi in free {
        let fp = &fps[fi];
        nodes.push(NodeRef {
            fp: fi,
            node: 0,
            x: fp.start.x,
            y: fp.start.y,
        });
        for (k, seg) in fp.segments.iter().enumerate() {
            // For a closed ring the last segment ends on node 0, which is already in.
            if fp.closed && k + 1 == fp.segments.len() {
                continue;
            }
            let e = seg.end();
            nodes.push(NodeRef {
                fp: fi,
                node: k + 1,
                x: e.x,
                y: e.y,
            });
        }
    }

    // Cluster each axis on its own: a node may share an x with one neighbour and a
    // y with another, and the two moves are independent.
    let mut moved: Vec<(usize, usize, f64, f64)> = Vec::new();
    for axis in 0..2 {
        let mut idx: Vec<usize> = (0..nodes.len()).collect();
        idx.sort_by(|&a, &b| {
            if axis == 0 {
                nodes[a].x.total_cmp(&nodes[b].x)
            } else {
                nodes[a].y.total_cmp(&nodes[b].y)
            }
        });
        let val = |nd: &NodeRef| if axis == 0 { nd.x } else { nd.y };
        let mut i = 0;
        while i < idx.len() {
            let mut j = i;
            while j + 1 < idx.len() && val(&nodes[idx[j + 1]]) - val(&nodes[idx[i]]) <= NODE_ALIGN {
                j += 1;
            }
            if j > i {
                let target = val(&nodes[idx[i + (j - i) / 2]]);
                for k in i..=j {
                    let nd = &mut nodes[idx[k]];
                    if (val(nd) - target).abs() > 1e-9 {
                        if axis == 0 {
                            nd.x = target;
                        } else {
                            nd.y = target;
                        }
                        moved.push((nd.fp, nd.node, nd.x, nd.y));
                    }
                }
            }
            i = j + 1;
        }
    }

    // Apply per ring, and hold each ring to the same budget as every other pass:
    // this one crosses ring borders, so it is the one most able to drag geometry
    // somewhere the evidence does not support.
    let mut by_ring: std::collections::HashMap<usize, Vec<(usize, f64, f64)>> =
        std::collections::HashMap::new();
    for (fi, node, x, y) in moved {
        by_ring.entry(fi).or_default().push((node, x, y));
    }
    for (fi, edits) in by_ring {
        let fp = &mut fps[fi];
        let before = fp.clone();
        for &(node, x, y) in &edits {
            move_node(fp, node, Point::new(x, y));
        }
        let poly = &polys[fi];
        let ok = accept_ring(
            price::NODES,
            (before.start, &before.segments),
            fp,
            &poly.points,
            &poly.sigma,
            2.0 * edits.len() as f64,
        );
        if ok {
            st.nodes_aligned += edits.len();
        } else {
            *fp = before.clone();
            for &(node, x, y) in &edits {
                let trial_before = fp.clone();
                move_node(fp, node, Point::new(x, y));
                if accept_ring(
                    price::NODES,
                    (trial_before.start, &trial_before.segments),
                    fp,
                    &poly.points,
                    &poly.sigma,
                    2.0,
                ) {
                    st.nodes_aligned += 1;
                } else {
                    *fp = trial_before;
                    st.reverted += 1;
                }
            }
        }
    }
}

/// Node-level symmetry lock across the whole drawing: for icons with vertical or horizontal
/// global symmetry, snaps nodes on the symmetry axis onto it exactly, and pairs symmetric
/// nodes so their coordinates mirror to 0.0000000 px.
fn pass_node_symmetry(
    fps: &mut [FittedPath],
    free: &[usize],
    polys: &[inkvec_core::Polyline],
    _global_cx: Option<f64>,
    st: &mut EditStats,
) {
    #[derive(Clone, Copy)]
    struct NodeRef {
        fp: usize,
        node: usize,
        x: f64,
        y: f64,
    }
    let mut nodes: Vec<NodeRef> = Vec::new();
    for &fi in free {
        let fp = &fps[fi];
        nodes.push(NodeRef {
            fp: fi,
            node: 0,
            x: fp.start.x,
            y: fp.start.y,
        });
        for (k, seg) in fp.segments.iter().enumerate() {
            if fp.closed && k + 1 == fp.segments.len() {
                continue;
            }
            let e = seg.end();
            nodes.push(NodeRef {
                fp: fi,
                node: k + 1,
                x: e.x,
                y: e.y,
            });
        }
    }
    if nodes.len() < 4 {
        return;
    }

    let (mut min_x, mut max_x, mut min_y, mut max_y) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for n in &nodes {
        min_x = min_x.min(n.x);
        max_x = max_x.max(n.x);
        min_y = min_y.min(n.y);
        max_y = max_y.max(n.y);
    }
    let cx = ((min_x + max_x) * 0.5 / EMIT_GRID).round() * EMIT_GRID;
    let cy = ((min_y + max_y) * 0.5 / EMIT_GRID).round() * EMIT_GRID;

    let mut moved: Vec<(usize, usize, f64, f64)> = Vec::new();

    // Check vertical symmetry
    let mut sym_v_count = 0;
    for n in &nodes {
        if (n.x - cx).abs() <= 0.75 {
            sym_v_count += 1;
            continue;
        }
        let target_x = 2.0 * cx - n.x;
        if nodes.iter().any(|m| (m.fp != n.fp || m.node != n.node) && (m.x - target_x).abs() <= 6.0 && (m.y - n.y).abs() <= 2.5) {
            sym_v_count += 1;
        }
    }
    if (sym_v_count as f64) >= 0.25 * (nodes.len() as f64) {
        // Snap nodes on vertical axis
        for n in &mut nodes {
            if (n.x - cx).abs() <= 0.75 && (n.x - cx).abs() > 1e-4 {
                n.x = cx;
                moved.push((n.fp, n.node, n.x, n.y));
            }
        }
        // Snap pairs
        let mut matched = std::collections::HashSet::new();
        for i in 0..nodes.len() {
            if matched.contains(&i) { continue; }
            let na = nodes[i];
            if (na.x - cx).abs() <= 0.75 { continue; }
            let target_x = 2.0 * cx - na.x;
            let mut best_j = None;
            let mut best_dist = f64::MAX;
            for j in (i + 1)..nodes.len() {
                if matched.contains(&j) { continue; }
                let nb = nodes[j];
                let dx = (nb.x - target_x).abs();
                let dy = (nb.y - na.y).abs();
                if dx <= 6.0 && dy <= 2.5 {
                    let d = dx + dy;
                    if d < best_dist {
                        best_dist = d;
                        best_j = Some(j);
                    }
                }
            }
            if let Some(j) = best_j {
                matched.insert(i);
                matched.insert(j);
                let nb = nodes[j];
                let y_mid = ((na.y + nb.y) * 0.5 / EMIT_GRID).round() * EMIT_GRID;
                let (x_left, x_right) = if na.x < nb.x { (na.x, nb.x) } else { (nb.x, na.x) };
                let dx = ((((cx - x_left) + (x_right - cx)) * 0.5) / EMIT_GRID).round() * EMIT_GRID;
                let (new_ax, new_bx) = if na.x < nb.x { (cx - dx, cx + dx) } else { (cx + dx, cx - dx) };
                nodes[i].x = new_ax;
                nodes[i].y = y_mid;
                nodes[j].x = new_bx;
                nodes[j].y = y_mid;
                moved.push((na.fp, na.node, new_ax, y_mid));
                moved.push((nb.fp, nb.node, new_bx, y_mid));
            }
        }
    }

    // Check horizontal symmetry
    let mut sym_h_count = 0;
    for n in &nodes {
        if (n.y - cy).abs() <= 0.75 {
            sym_h_count += 1;
            continue;
        }
        let target_y = 2.0 * cy - n.y;
        if nodes.iter().any(|m| (m.fp != n.fp || m.node != n.node) && (m.y - target_y).abs() <= 6.0 && (m.x - n.x).abs() <= 2.5) {
            sym_h_count += 1;
        }
    }
    if (sym_h_count as f64) >= 0.25 * (nodes.len() as f64) {
        // Snap nodes on horizontal axis
        for n in &mut nodes {
            if (n.y - cy).abs() <= 0.75 && (n.y - cy).abs() > 1e-4 {
                n.y = cy;
                moved.push((n.fp, n.node, n.x, n.y));
            }
        }
        // Snap pairs
        let mut matched = std::collections::HashSet::new();
        for i in 0..nodes.len() {
            if matched.contains(&i) { continue; }
            let na = nodes[i];
            if (na.y - cy).abs() <= 0.75 { continue; }
            let target_y = 2.0 * cy - na.y;
            let mut best_j = None;
            let mut best_dist = f64::MAX;
            for j in (i + 1)..nodes.len() {
                if matched.contains(&j) { continue; }
                let nb = nodes[j];
                let dy = (nb.y - target_y).abs();
                let dx = (nb.x - na.x).abs();
                if dy <= 6.0 && dx <= 2.5 {
                    let d = dx + dy;
                    if d < best_dist {
                        best_dist = d;
                        best_j = Some(j);
                    }
                }
            }
            if let Some(j) = best_j {
                matched.insert(i);
                matched.insert(j);
                let nb = nodes[j];
                let x_mid = ((na.x + nb.x) * 0.5 / EMIT_GRID).round() * EMIT_GRID;
                let (y_top, y_bot) = if na.y < nb.y { (na.y, nb.y) } else { (nb.y, na.y) };
                let dy = ((((cy - y_top) + (y_bot - cy)) * 0.5) / EMIT_GRID).round() * EMIT_GRID;
                let (new_ay, new_by) = if na.y < nb.y { (cy - dy, cy + dy) } else { (cy + dy, cy - dy) };
                nodes[i].x = x_mid;
                nodes[i].y = new_ay;
                nodes[j].x = x_mid;
                nodes[j].y = new_by;
                moved.push((na.fp, na.node, x_mid, new_ay));
                moved.push((nb.fp, nb.node, x_mid, new_by));
            }
        }
    }

    if moved.is_empty() { return; }

    let mut by_ring: std::collections::HashMap<usize, Vec<(usize, f64, f64)>> = std::collections::HashMap::new();
    for (fi, node, x, y) in moved {
        by_ring.entry(fi).or_default().push((node, x, y));
    }
    for (fi, edits) in by_ring {
        let fp = &mut fps[fi];
        let before = fp.clone();
        for &(node, x, y) in &edits {
            move_node(fp, node, Point::new(x, y));
        }
        let poly = &polys[fi];
        let old = stray(&before.segments, &chain_starts(&before), &poly.points, &poly.sigma);
        let new = stray(&fp.segments, &chain_starts(fp), &poly.points, &poly.sigma);
        let ring = Touched {
            pts: &poly.points,
            sigma: &poly.sigma,
            before: (before.start, &before.segments),
            after: (fp.start, &fp.segments),
        };
        let ok = priced(price::NODES, &[ring], 2.0 * edits.len() as f64)
            .unwrap_or_else(|| new <= old.max(CURVE_SLACK));
        if ok {
            st.nodes_aligned += edits.len();
        } else {
            *fp = before.clone();
            for &(node, x, y) in &edits {
                let trial_before = fp.clone();
                move_node(fp, node, Point::new(x, y));
                let old_t = stray(&trial_before.segments, &chain_starts(&trial_before), &poly.points, &poly.sigma);
                let new_t = stray(&fp.segments, &chain_starts(fp), &poly.points, &poly.sigma);
                let ring = Touched {
                    pts: &poly.points,
                    sigma: &poly.sigma,
                    before: (trial_before.start, &trial_before.segments),
                    after: (fp.start, &fp.segments),
                };
                if priced(price::NODES, &[ring], 2.0).unwrap_or_else(|| new_t <= old_t.max(CURVE_SLACK)) {
                    st.nodes_aligned += 1;
                } else {
                    *fp = trial_before;
                    st.reverted += 1;
                }
            }
        }
    }
}

/// Apply every pass to every ring: first the passes that rewrite segments, arcs as cubics
/// and runs re-noded at their extrema; then the passes that move on-curve nodes, mirror
/// lock (it rewrites halves wholesale) and node alignment across the whole drawing (it
/// crosses ring borders); then, ring by ring, collinear lines merged, G1, the handle snaps
/// and equal lengths; last the joins at junctions, across rings. The comments in the body
/// give the reasons for that order. Rings that are already a primitive element (circle/ellipse/rect) are
/// finished geometry — their nodes are load-bearing for the element and are left alone.
///
/// `polys`, `fps` and `prims` are parallel, one entry per planar-map edge: the measured
/// boundary (points and sigma, px), its fitted path (edited in place) and its primitive,
/// if the fit found one. `order` holds each face's rings over those edges, and `cfg` the
/// fit's price of a parameter. Each pass is guarded, so the output never strays from the
/// evidence further than the budgets in the module docs. In a `research` build
/// `INKVEC_EDIT_PASSES` can switch passes off ([`on`]): `arcs`, `extrema`, `mirror`,
/// `nodes`, `collinear`, `g1`, `handles`, `equalize`, `junctions`.
pub(crate) fn edit_all(
    polys: &[inkvec_core::Polyline],
    fps: &mut [FittedPath],
    prims: &[Option<PrimitiveFit>],
    order: &[FaceRings],
    cfg: &inkvec_fit::FitConfig,
    side_px: usize,
) -> EditStats {
    let mut st = EditStats {
        rings: fps.len(),
        ..Default::default()
    };
    // The prices the passes charge on this thread: a number's (λ), and the raster's longer
    // side, which scales the smooth bonus (`price::scaled`).
    price::set_lambda(cfg.lambda);
    price::set_side(side_px as f64);
    let free: Vec<usize> = (0..fps.len()).filter(|&i| prims[i].is_none()).collect();
    // First the curves themselves: arcs written as the cubics a drawing tool writes, cut at
    // their extrema, then each smooth run re-segmented at its extrema where the stronger
    // preference of this mode finds it worth it. Both rewrite segments, so they run before
    // anything that reads a node or a handle.
    for (fp, (poly, prim)) in fps.iter_mut().zip(polys.iter().zip(prims.iter())) {
        if prim.is_some() {
            continue;
        }
        if on("arcs") {
            curves::pass_arcs(fp, poly, &mut st);
        }
        if on("extrema") {
            curves::pass_extrema(fp, poly, cfg, &mut st);
        }
    }
    // The passes that move on-curve NODES run first: mirror lock rewrites a whole
    // half, and node alignment slides nodes onto shared targets. Only then are the
    // handles pointed, because a handle's direction is measured from its node, and
    // moving the node afterwards turns the handle back off the axis it was snapped
    // to -- priced on the corpus, alignment last cost three fifths of what handle
    // snapping had just bought (5.0% of handles on an axis, down to 3.2%).
    // A boundary with no junction on it is one edge that ends where it starts, an open path
    // from a point the planar map chose. Mark it closed for mirror lock and per-ring passes;
    // the flag is put back after them.
    let loops = isolated_loops(fps, &free);
    for &i in &loops {
        fps[i].closed = true;
    }
    let (mut g_min_x, mut g_max_x) = (f64::MAX, f64::MIN);
    for poly in polys {
        for p in &poly.points {
            g_min_x = g_min_x.min(p.x);
            g_max_x = g_max_x.max(p.x);
        }
    }
    let global_cx = if g_min_x < g_max_x {
        let raw = (g_min_x + g_max_x) / 2.0;
        Some((raw / EMIT_GRID).round() * EMIT_GRID)
    } else {
        None
    };

    for (fp, (poly, prim)) in fps.iter_mut().zip(polys.iter().zip(prims.iter())) {
        if prim.is_some() {
            continue;
        }
        if on("mirror") {
            pass_mirror(fp, &chain_starts(fp), &poly.points, &poly.sigma, global_cx, &mut st);
        }
    }
    if on("mirror") {
        pass_pairwise_mirror(fps, polys, prims, global_cx, &mut st);
    }
    if on("node_symmetry") {
        pass_node_symmetry(fps, &free, polys, global_cx, &mut st);
    }
    if on("nodes") {
        pass_nodes(fps, &free, polys, &mut st);
    }
    for (fp, (poly, prim)) in fps.iter_mut().zip(polys.iter().zip(prims.iter())) {
        if prim.is_some() {
            continue;
        }
        let sigma = &poly.sigma;
        // Each reads the chain the pass before it left: mirror lock can change how
        // many segments a ring has, and alignment can leave two lines end to end.
        if on("collinear") {
            pass_collinear(fp, &poly.points, sigma, &mut st);
            pass_axis_lines(fp, &chain_starts(fp), &poly.points, sigma, &mut st);
        }
        if on("lines_to_cubic") {
            pass_lines_to_cubic(fp, &poly.points, sigma, &mut st);
        }
        if on("mirror") {
            pass_mirror(fp, &chain_starts(fp), &poly.points, sigma, global_cx, &mut st);
        }
        if on("g1") {
            pass_g1(fp, &chain_starts(fp), &poly.points, sigma, &mut st);
        }
        if on("handles") {
            pass_handles(fp, &chain_starts(fp), &poly.points, sigma, &mut st);
        }
        if on("node_equalize") {
            pass_node_equalize(fp, &chain_starts(fp), &poly.points, sigma, &mut st);
        }
        if on("equalize") {
            pass_equalize(fp, &chain_starts(fp), &poly.points, sigma, &mut st);
            pass_handle_lengths(fp, &chain_starts(fp), &poly.points, sigma, &mut st);
        }
    }
    if on("mirror") {
        pass_pairwise_mirror(fps, polys, prims, global_cx, &mut st);
    }
    for &i in &loops {
        fps[i].closed = false;
    }
    // Joins between edges, which no per-ring pass sees, last: a junction whose one side was
    // just snapped onto an axis keeps that side's direction (`junctions`), so the snap
    // survives the smoothing.
    if on("junctions") {
        junctions::pass_junctions(order, fps, polys, prims, &mut st);
    }
    st
}

/// The rings among `free` that are open paths ending exactly where they start, at a point no
/// other ring starts or ends at: a boundary with no junction on it.
fn isolated_loops(fps: &[FittedPath], free: &[usize]) -> Vec<usize> {
    const SAME: f64 = 1e-6;
    let ends: Vec<(usize, Point)> = fps
        .iter()
        .enumerate()
        .filter(|(_, fp)| !fp.segments.is_empty())
        .flat_map(|(i, fp)| [(i, fp.start), (i, fp.segments[fp.segments.len() - 1].end())])
        .collect();
    free.iter()
        .copied()
        .filter(|&i| {
            let fp = &fps[i];
            let Some(last) = fp.segments.last() else {
                return false;
            };
            !fp.closed
                && fp.segments.len() >= 2
                && last.end().dist(fp.start) <= SAME
                && ends.iter().all(|&(j, p)| j == i || p.dist(fp.start) > SAME)
        })
        .collect()
}

/// Whether a pass runs. Every pass but `nodes`: node alignment across rings, under MDL
/// pricing ([`price`]), alone moved the gate's turning_gap +3.8 % on the screen set and
/// brought the design battery no closer to the artists (2026-10-13). In a `research` build
/// `INKVEC_EDIT_PASSES` names the ones to keep, comma separated, so each can be priced on
/// its own against the corpus.
fn on(pass: &str) -> bool {
    if cfg!(feature = "research") {
        if let Some(v) = inkvec_core::env::text("INKVEC_EDIT_PASSES") {
            return v.split(',').any(|p| p.trim() == pass);
        }
    }
    pass != "nodes"
}

#[cfg(test)]
mod tests;
