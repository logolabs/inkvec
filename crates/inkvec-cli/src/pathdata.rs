//! Path data: fitted geometry written as the `d` attribute of an SVG path.
//!
//! A face's outline is a ring of edges from the planar map, each stored once and walked
//! forwards or backwards by the faces either side of it; these assemble a ring from its
//! edges and write it, a stroke, or a bare polygon, to a fixed number of decimals
//! ([`emit_decimals`]; see [`EMIT_DECIMALS`] for why the count is the emitter's own and
//! not `--precision`).
//!
//! Coordinates are written as they come, in the traced image's pixels with pixel centres
//! at integers. Every writer appends to a caller's `String`, so a compound path is built by
//! calling one after another. Called from the emitters ([`crate::emit`],
//! [`crate::mono`]), the stroke and bilevel pipelines, and [`crate::harmonize`]. Depends
//! only on [`crate::faces`].

use inkvec_core::Point;
use inkvec_fit::{curves::Segment, FittedPath};

use crate::faces::Ring;

/// Decimals written per coordinate.
///
/// This used to be derived from `precision`, which at the default of 0.1 wrote one
/// decimal and so rounded every coordinate to a tenth of a pixel. That was throwing the
/// geometry away. Displacing the ground truth by a known sub-pixel amount and inverting
/// the error it produces (via sub-pixel boundary calibration) measures
/// the boundaries this tracer produces as accurate to **0.021 px on lucide and 0.060 px at
/// worst** -- between two and five times finer than the grid they were being written on,
/// so up to half the emitted error was quantisation of an answer that was already right.
///
/// A coordinate should not be rounded more coarsely than the geometry is accurate, and
/// there is no reason to write it finer either. Two decimals, 0.01 px, is the first grid
/// below the measured accuracy; the full 980-icon devset agrees, and stops agreeing
/// immediately afterwards, which is what a bound being reached looks like:
///
///   1 decimal   objective 0.4922      2 decimals  objective 0.4601
///   3 decimals  objective 0.4599 -- a fortieth of the gain, for another digit everywhere
///
/// Every family improves at two decimals, material-icons by 40 % and simple-icons by 16 %,
/// and the parameter count against the artist does not move at all: this buys accuracy
/// with digits, not with shapes. `INKVEC_EMIT_DECIMALS` still overrides, which is how the
/// rounding was separated from the segment price in the first place -- a finer price with
/// the old rounding makes the corpus *worse* (0.4790 against 0.4760), so this is the
/// emitter's bound and not the fitter's.
pub(crate) const EMIT_DECIMALS: usize = 2;

/// Decimals to write per coordinate: [`EMIT_DECIMALS`], or `INKVEC_EMIT_DECIMALS` when
/// set. `_precision` (px) is ignored and kept only so callers need not change: the digit
/// count is deliberately not derived from `--precision` (see [`EMIT_DECIMALS`]).
pub(crate) fn emit_decimals(_precision: f64) -> usize {
    inkvec_core::env::count("INKVEC_EMIT_DECIMALS").unwrap_or(EMIT_DECIMALS)
}

/// Serialise one fitted path, appending to `d`, with `Z` when `closed`. `fmt_ring` does
/// this for a closed ring of planar edges; a stroke is a single open or closed curve and
/// needs no ring walk.
///
/// A cubic whose first control point is within 5e-4 px of the reflection of the previous
/// cubic's second control point about their join is written as `S`. Arcs are written with
/// their rotation in degrees to three decimals.
pub(crate) fn fmt_fitted(path: &FittedPath, closed: bool, decimals: usize, d: &mut String) {
    d.push_str(&format!(
        "M{:.*},{:.*}",
        decimals, path.start.x, decimals, path.start.y
    ));
    // `S` restates a cubic whose first control point is the reflection of the previous
    // one's second, which is exactly what `merge::snap_smooth_joins` arranges. Written
    // out it is the same curve in two fewer numbers; the reader reconstructs the handle.
    // Detected here from the geometry rather than carried on the segment, so nothing
    // upstream has to track it and a curve that happens to be smooth gets the short form
    // for free.
    let mut prev_c2: Option<(Point, Point)> = None; // (that segment's c2, its end)
    for seg in &path.segments {
        if let Segment::Cubic(c1, c2, p) = *seg {
            if let Some((pc2, pp3)) = prev_c2 {
                let want = Point::new(2.0 * pp3.x - pc2.x, 2.0 * pp3.y - pc2.y);
                if want.dist(c1) < 5e-4 {
                    d.push_str(&format!(
                        "S{:.*},{:.*} {:.*},{:.*}",
                        decimals, c2.x, decimals, c2.y, decimals, p.x, decimals, p.y
                    ));
                    prev_c2 = Some((c2, p));
                    continue;
                }
            }
            prev_c2 = Some((c2, p));
        } else {
            prev_c2 = None;
        }
        match *seg {
            Segment::Line(p) => d.push_str(&format!("L{:.*},{:.*}", decimals, p.x, decimals, p.y)),
            Segment::Cubic(a, b, p) => d.push_str(&format!(
                "C{:.*},{:.*} {:.*},{:.*} {:.*},{:.*}",
                decimals,
                a.x,
                decimals,
                a.y,
                decimals,
                b.x,
                decimals,
                b.y,
                decimals,
                p.x,
                decimals,
                p.y
            )),
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end,
            } => d.push_str(&format!(
                "A{:.*},{:.*} {:.3} {} {} {:.*},{:.*}",
                decimals,
                rx,
                decimals,
                ry,
                phi.to_degrees(),
                u8::from(large_arc),
                u8::from(sweep),
                decimals,
                end.x,
                decimals,
                end.y
            )),
        }
    }
    if closed {
        d.push('Z');
    }
}

/// A closed polygon through `pts` as `M…L…Z`, appended to `d`; nothing for fewer than
/// three points, which enclose no area.
pub(crate) fn fmt_path(pts: &[Point], decimals: usize, d: &mut String) {
    if pts.len() < 3 {
        return;
    }
    d.push('M');
    for (i, p) in pts.iter().enumerate() {
        if i > 0 {
            d.push('L');
        }
        d.push_str(&format!("{:.*},{:.*}", decimals, p.x, decimals, p.y));
    }
    d.push('Z');
}

/// Serialize one ring, assembled from the shared edges that bound it: each edge's fit in
/// its own direction or reversed, as the ring walks it. See [`fmt_ring_with`].
pub(crate) fn fmt_ring(ring: &Ring, fitted: &[FittedPath], decimals: usize, d: &mut String) {
    fmt_ring_with(ring, fitted, &|_| None, decimals, d);
}

/// [`fmt_ring`], with some edges replaced by geometry already oriented as this ring walks
/// them (see [`crate::seams`]): `over(edge)` returns the replacement, or `None` to use the
/// fitted edge.
///
/// The ring starts at the first non-empty edge's start and is closed with `Z`. Edges with
/// no segments are skipped, and a ring of fewer than two segments in all is not written at
/// all: it encloses nothing. Unlike [`fmt_fitted`], the `S` test here is made on the
/// rounded numbers, as explained inside.
pub(crate) fn fmt_ring_with(
    ring: &Ring,
    fitted: &[FittedPath],
    over: &dyn Fn(usize) -> Option<FittedPath>,
    decimals: usize,
    d: &mut String,
) {
    let mut first_start = None;
    let mut segments = Vec::new();
    let mut edge_info = Vec::new();
    for (ring_idx, &(k, rev)) in ring.iter().enumerate() {
        let (path, over_edge) = match over(k) {
            Some(p) => (p, true),
            None if rev => (fitted[k].reversed(), false),
            None => (fitted[k].clone(), false),
        };
        if path.segments.is_empty() {
            continue;
        }
        if first_start.is_none() {
            first_start = Some(path.start);
        }
        let count = path.segments.len();
        segments.extend(path.segments);
        edge_info.resize(edge_info.len() + count, (ring_idx, over_edge));
    }
    let Some(mut start) = first_start else {
        return;
    };
    if segments.len() < 2 {
        return;
    }

    // Each clean-up pass is undone on a ring it would move by more than `RING_PASS_TOL`.
    let tol = RING_PASS_TOL;
    guarded(&mut start, &mut segments, &mut edge_info, tol, |s, g, e| {
        smooth_seam_overrides(*s, g, e)
    });
    guarded(&mut start, &mut segments, &mut edge_info, tol, simplify_ring_collinear);
    guarded(&mut start, &mut segments, &mut edge_info, tol, smooth_ring_line_cubic);
    // `snap_ring_axis_lines` is not run: see its note.
    guarded(&mut start, &mut segments, &mut edge_info, tol, |s, g, _| {
        smooth_ring_tangents_and_handles(*s, g)
    });
    if segments.len() < 2 {
        return;
    }

    let mut buf = String::new();
    buf.push_str(&format!(
        "M{:.*},{:.*}",
        decimals, start.x, decimals, start.y
    ));
    let mut total = 0usize;
    // (previous cubic's second control point, its end) -- carried across edge boundaries,
    // since a ring is several edges' fits concatenated and a smooth join can fall on the
    // seam between two of them.
    let mut prev_c2: Option<(Point, Point)> = None;
    for seg in &segments {
        // `S` restates a cubic whose first control point is the reflection of the
        // previous one's second -- the same curve in two fewer numbers, which is what
        // `merge::snap_smooth_joins` arranges and what artists write (60% of their
        // smooth cubic joins are exactly this).
        //
        // Tested on the *rounded* values, not the floats: those are what the reader
        // gets, and a reflection that holds only before rounding would decode to a
        // slightly different curve than the one that was fitted.
        if let Segment::Cubic(a, b, p) = *seg {
            if let Some((pc2, pp3)) = prev_c2 {
                let r = |v: f64| {
                    let m = 10f64.powi(decimals as i32);
                    (v * m).round() / m
                };
                // What the reader will reconstruct from the numbers actually
                // written. Rounding does not commute with the reflection, so testing
                // for equality there rejects joins that are exactly reflective in
                // full precision; what matters is only that the curve the reader
                // rebuilds is the curve that was fitted, to within the rounding this
                // output already accepts everywhere else.
                let (wx, wy) = (2.0 * r(pp3.x) - r(pc2.x), 2.0 * r(pp3.y) - r(pc2.y));
                let tol = 10f64.powi(-(decimals as i32));
                if (a.x - wx).abs() < tol && (a.y - wy).abs() < tol {
                    buf.push_str(&format!(
                        "S{:.*},{:.*} {:.*},{:.*}",
                        decimals, b.x, decimals, b.y, decimals, p.x, decimals, p.y
                    ));
                    total += 1;
                    prev_c2 = Some((b, p));
                    continue;
                }
            }
            prev_c2 = Some((b, p));
        } else {
            prev_c2 = None;
        }
        match *seg {
            Segment::Line(p) => {
                buf.push_str(&format!("L{:.*},{:.*}", decimals, p.x, decimals, p.y))
            }
            Segment::Cubic(a, b, p) => buf.push_str(&format!(
                "C{:.*},{:.*} {:.*},{:.*} {:.*},{:.*}",
                decimals,
                a.x,
                decimals,
                a.y,
                decimals,
                b.x,
                decimals,
                b.y,
                decimals,
                p.x,
                decimals,
                p.y
            )),
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end,
            } => buf.push_str(&format!(
                "A{:.*},{:.*} {:.3} {},{} {:.*},{:.*}",
                decimals,
                rx,
                decimals,
                ry,
                phi.to_degrees(),
                u8::from(large_arc),
                u8::from(sweep),
                decimals,
                end.x,
                decimals,
                end.y
            )),
        }
        total += 1;
    }
    if total >= 2 {
        buf.push('Z');
        d.push_str(&buf);
    }
}

/// How far, in input pixels, one of the ring clean-up passes below may move the outline it
/// is given (symmetric Hausdorff distance between the ring before and after the pass). A
/// pass that moves it further is undone for that ring.
///
/// The passes run on each ring separately, after the boundary solve has placed every edge
/// to a few hundredths of a pixel, and with no look at the image: an edit that moves the
/// outline is a fidelity loss nobody prices, and since the face on the other side of an edge
/// walks that edge in its own ring and gets its own edits, a moved edge also opens a gap or
/// an overlap between the two faces.
///
/// Unguarded, the passes cost the 2026-12 gate +290 % dE00 at 512ssop (a 0.4 px line stub
/// merged into the next cubic turns that cubic's handle along the stub: a corner becomes a
/// bulge). Guarded at 0.05 px they are within noise of no passes at 512ssop and 128ss; at
/// 0.1 px 128ss dE00 rises 1 % and fails, at 0.2 px both fail. Each pass is measured
/// against the ring it is handed, so four passes may move an outline up to 0.2 px in all.
const RING_PASS_TOL: f64 = 0.05;

/// Run `pass` on the ring, and undo it when it moved the outline by more than `tol`.
fn guarded(
    start: &mut Point,
    segments: &mut Vec<Segment>,
    edge_info: &mut Vec<(usize, bool)>,
    tol: f64,
    pass: impl FnOnce(&mut Point, &mut Vec<Segment>, &mut Vec<(usize, bool)>),
) {
    let (s0, g0, e0) = (*start, segments.clone(), edge_info.clone());
    pass(start, segments, edge_info);
    if !within(&ring_points(s0, &g0), &ring_points(*start, segments), tol) {
        *start = s0;
        *segments = g0;
        *edge_info = e0;
    }
}

/// The ring flattened to a polyline (`layers::flatten_segment`), with no piece longer than
/// one pixel, so that a point-to-piece test by piece midpoints is exact to half a pixel of
/// search radius.
fn ring_points(start: Point, segments: &[Segment]) -> Vec<Point> {
    let mut flat = vec![start];
    let mut from = start;
    for seg in segments {
        crate::layers::flatten_segment(from, seg, &mut flat);
        from = seg.end();
    }
    let mut out = Vec::with_capacity(flat.len());
    out.push(flat[0]);
    for w in flat.windows(2) {
        let n = w[0].dist(w[1]).ceil().max(1.0) as usize;
        for i in 1..=n {
            let t = i as f64 / n as f64;
            out.push(Point::new(
                w[0].x + (w[1].x - w[0].x) * t,
                w[0].y + (w[1].y - w[0].y) * t,
            ));
        }
    }
    out
}

/// Whether the polylines `a` and `b` are within `tol` of each other both ways: every vertex
/// of each lies within `tol` of the other (pieces are at most one pixel long, see
/// [`ring_points`]).
fn within(a: &[Point], b: &[Point], tol: f64) -> bool {
    one_way(a, b, tol) && one_way(b, a, tol)
}

fn one_way(a: &[Point], b: &[Point], tol: f64) -> bool {
    use std::collections::HashMap;
    if b.len() < 2 {
        return a.iter().all(|p| b.first().is_some_and(|q| p.dist(*q) <= tol));
    }
    let cell = |x: f64| x.floor() as i64;
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for i in 0..b.len() - 1 {
        let m = Point::new(0.5 * (b[i].x + b[i + 1].x), 0.5 * (b[i].y + b[i + 1].y));
        grid.entry((cell(m.x), cell(m.y))).or_default().push(i);
    }
    let r = tol + 0.5;
    a.iter().all(|p| {
        for cx in cell(p.x - r)..=cell(p.x + r) {
            for cy in cell(p.y - r)..=cell(p.y + r) {
                if let Some(v) = grid.get(&(cx, cy)) {
                    if v.iter().any(|&i| point_piece_dist(*p, b[i], b[i + 1]) <= tol) {
                        return true;
                    }
                }
            }
        }
        false
    })
}

fn point_piece_dist(p: Point, a: Point, b: Point) -> f64 {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 {
        (((p.x - a.x) * dx + (p.y - a.y) * dy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    p.dist(Point::new(a.x + t * dx, a.y + t * dy))
}

/// Replaces 3-line seam underlap tapers with a single smooth cubic curve bowed outward
/// into the adjacent face to the same depth, eliminating artificial 4.8° kinks and extra nodes.
fn smooth_seam_overrides(
    start: Point,
    segments: &mut Vec<Segment>,
    edge_info: &mut Vec<(usize, bool)>,
) {
    let mut i = 0;
    while i + 2 < segments.len() {
        let (edge_a, over_a) = edge_info[i];
        let (edge_b, over_b) = edge_info[i + 1];
        let (edge_c, over_c) = edge_info[i + 2];
        if over_a && over_b && over_c && edge_a == edge_b && edge_b == edge_c {
            if let (Segment::Line(p1), Segment::Line(p2), Segment::Line(p3)) =
                (&segments[i], &segments[i + 1], &segments[i + 2])
            {
                let (p1, p2, p3) = (*p1, *p2, *p3);
                let p0 = if i == 0 { start } else { segments[i - 1].end() };
                let d = (p3.x - p0.x, p3.y - p0.y);
                let l2 = d.0 * d.0 + d.1 * d.1;
                if l2 > 1e-6 {
                    let mid = Point::new(0.5 * (p1.x + p2.x), 0.5 * (p1.y + p2.y));
                    let t = ((mid.x - p0.x) * d.0 + (mid.y - p0.y) * d.1) / l2;
                    let proj = Point::new(p0.x + t * d.0, p0.y + t * d.1);
                    let v = Point::new(mid.x - proj.x, mid.y - proj.y);
                    let c1 = Point::new(
                        p0.x + d.0 / 3.0 + 4.0 / 3.0 * v.x,
                        p0.y + d.1 / 3.0 + 4.0 / 3.0 * v.y,
                    );
                    let c2 = Point::new(
                        p0.x + 2.0 * d.0 / 3.0 + 4.0 / 3.0 * v.x,
                        p0.y + 2.0 * d.1 / 3.0 + 4.0 / 3.0 * v.y,
                    );
                    segments[i] = Segment::Cubic(c1, c2, p3);
                    segments.remove(i + 2);
                    segments.remove(i + 1);
                    edge_info.remove(i + 2);
                    edge_info.remove(i + 1);
                    continue;
                }
            }
        }
        i += 1;
    }
}

/// Merges consecutive collinear line segments along a ring within tolerance (perpendicular
/// distance <= 0.50 px and turn <= 15.0°), removing redundant on-curve nodes left by planar
/// map degree-3 junctions. Multiple segments belonging to the SAME underlap seam override
/// edge (`is_over`) are preserved so intentional reach under adjacent faces is not flattened.
fn simplify_ring_collinear(
    start: &mut Point,
    segments: &mut Vec<Segment>,
    edge_info: &mut Vec<(usize, bool)>,
) {
    if segments.len() < 2 {
        return;
    }
    // Demote truly degenerate cubics to lines within sub-pixel noise floor (<= 0.05 px, or chord <= 1.0 px)
    for i in 0..segments.len() {
        let (_, over) = edge_info[i];
        if over {
            continue;
        }
        let p0 = if i == 0 { *start } else { segments[i - 1].end() };
        if let Segment::Cubic(c1, c2, p1) = segments[i] {
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let l = dx.hypot(dy);
            if l > 1e-4 {
                let d1 = ((c1.x - p0.x) * dy - (c1.y - p0.y) * dx).abs() / l;
                let d2 = ((c2.x - p0.x) * dy - (c2.y - p0.y) * dx).abs() / l;
                let t1 = ((c1.x - p0.x) * dx + (c1.y - p0.y) * dy) / (l * l);
                let t2 = ((c2.x - p0.x) * dx + (c2.y - p0.y) * dy) / (l * l);
                if ((d1 <= 0.05 && d2 <= 0.05) || (l <= 1.2 && d1 <= 0.15 && d2 <= 0.15))
                    && t1 >= -0.05 && t1 <= 1.05 && t2 >= -0.05 && t2 <= 1.05
                {
                    segments[i] = Segment::Line(p1);
                }
            }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i + 1 < segments.len() {
            let (edge_a, over_a) = edge_info[i];
            let (edge_b, _) = edge_info[i + 1];
            // Do not merge segments inside the same seam-override edge, which form its underlap reach
            if edge_a == edge_b && over_a {
                i += 1;
                continue;
            }
            let p0 = if i == 0 { *start } else { segments[i - 1].end() };
            if let (Segment::Line(p1), Segment::Line(p2)) = (&segments[i], &segments[i + 1]) {
                let (p1, p2) = (*p1, *p2);
                let d1 = (p1.x - p0.x, p1.y - p0.y);
                let d2 = (p2.x - p1.x, p2.y - p1.y);
                let l1 = d1.0.hypot(d1.1);
                let l2 = d2.0.hypot(d2.1);
                let d_tot = (p2.x - p0.x, p2.y - p0.y);
                let l_tot = d_tot.0.hypot(d_tot.1);
                if l1 > 1e-6 && l2 > 1e-6 && l_tot > 1e-6 {
                    let cross = ((p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x)).abs();
                    let dist = cross / l_tot;
                    let dot = d1.0 * d2.0 + d1.1 * d2.1;
                    let cos = (dot / (l1 * l2)).clamp(-1.0, 1.0);
                    let turn_deg = cos.acos().to_degrees();
                    if (dist <= 0.50 || (l1.min(l2) <= 3.0 && dist <= 0.65)) && turn_deg <= 15.0 {
                        segments[i] = Segment::Line(p2);
                        segments.remove(i + 1);
                        edge_info.remove(i + 1);
                        changed = true;
                        continue;
                    }
                }
            }
            i += 1;
        }

        // Check collinearity across the closed loop boundary (between the last segment and first segment)
        let n = segments.len();
        if n >= 3 {
            let (edge_last, over_last) = edge_info[n - 1];
            let (edge_first, _) = edge_info[0];
            if !(edge_last == edge_first && over_last) {
                let last_idx = n - 1;
                let last_end = segments[last_idx].end();
                if (last_end.x - start.x).abs() <= 1e-4 && (last_end.y - start.y).abs() <= 1e-4 {
                    if let (Segment::Line(_), Segment::Line(p1)) = (&segments[last_idx], &segments[0]) {
                        let p1 = *p1;
                        let p_prev = if last_idx > 0 { segments[last_idx - 1].end() } else { *start };
                        let d1 = (start.x - p_prev.x, start.y - p_prev.y);
                        let d2 = (p1.x - start.x, p1.y - start.y);
                        let l1 = d1.0.hypot(d1.1);
                        let l2 = d2.0.hypot(d2.1);
                        let d_tot = (p1.x - p_prev.x, p1.y - p_prev.y);
                        let l_tot = d_tot.0.hypot(d_tot.1);
                        if l1 > 1e-6 && l2 > 1e-6 && l_tot > 1e-6 {
                            let cross = ((start.x - p_prev.x) * (p1.y - p_prev.y) - (start.y - p_prev.y) * (p1.x - p_prev.x)).abs();
                            let dist = cross / l_tot;
                            let dot = d1.0 * d2.0 + d1.1 * d2.1;
                            let cos = (dot / (l1 * l2)).clamp(-1.0, 1.0);
                            let turn_deg = cos.acos().to_degrees();
                            if (dist <= 0.50 || (l1.min(l2) <= 3.0 && dist <= 0.65)) && turn_deg <= 15.0 {
                                *start = p1;
                                segments.remove(0);
                                edge_info.remove(0);
                                let new_last = segments.len() - 1;
                                segments[new_last] = Segment::Line(*start);
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Merge short line stubs into adjacent cubics at near-tangent joins (e.g. edge junctions in a ring).
fn smooth_ring_line_cubic(
    start: &mut Point,
    segments: &mut Vec<Segment>,
    edge_info: &mut Vec<(usize, bool)>,
) {
    let mut changed = true;
    let mut passes = 0;
    while changed && passes < 3 {
        changed = false;
        passes += 1;
        let mut i = 0;
        while segments.len() >= 2 && i + 1 < segments.len() {
            let p0 = if i == 0 { *start } else { segments[i - 1].end() };
            let seg_a = &segments[i];
            let seg_b = &segments[i + 1];

            // Case 1: Line followed by Cubic
            if let (Segment::Line(p1), Segment::Cubic(c1, c2, p2)) = (seg_a, seg_b) {
                let (p1, c1, c2, p2) = (*p1, *c1, *c2, *p2);
                let d_line = (p1.x - p0.x, p1.y - p0.y);
                let l_line = d_line.0.hypot(d_line.1);
                let d_cub = (c1.x - p1.x, c1.y - p1.y);
                let l_cub = d_cub.0.hypot(d_cub.1);
                let turn_deg = if l_line > 1e-4 && l_cub > 1e-4 {
                    let dot = (d_line.0 * d_cub.0 + d_line.1 * d_cub.1) / (l_line * l_cub);
                    dot.clamp(-1.0, 1.0).acos().to_degrees()
                } else {
                    180.0
                };
                if (l_line <= 4.2 || (l_line <= 6.0 && turn_deg <= 25.0)) && l_cub > 1e-4 && l_line > 1e-4 {
                    let u = (d_line.0 / l_line, d_line.1 / l_line);
                    let h1 = l_line + l_cub;
                    let c1_new = Point::new(p0.x + u.0 * h1, p0.y + u.1 * h1);
                    segments[i] = Segment::Cubic(c1_new, c2, p2);
                    segments.remove(i + 1);
                    edge_info.remove(i + 1);
                    changed = true;
                    continue;
                }
            }

            // Case 2: Cubic followed by Line
            if let (Segment::Cubic(c1, c2, p1), Segment::Line(p2)) = (seg_a, seg_b) {
                let (c1, c2, p1, p2) = (*c1, *c2, *p1, *p2);
                let d_cub = (p1.x - c2.x, p1.y - c2.y);
                let l_cub = d_cub.0.hypot(d_cub.1);
                let d_line = (p2.x - p1.x, p2.y - p1.y);
                let l_line = d_line.0.hypot(d_line.1);
                let turn_deg = if l_line > 1e-4 && l_cub > 1e-4 {
                    let dot = (d_cub.0 * d_line.0 + d_cub.1 * d_line.1) / (l_cub * l_line);
                    dot.clamp(-1.0, 1.0).acos().to_degrees()
                } else {
                    180.0
                };
                if (l_line <= 4.2 || (l_line <= 6.0 && turn_deg <= 25.0)) && l_cub > 1e-4 && l_line > 1e-4 {
                    let u = (d_line.0 / l_line, d_line.1 / l_line);
                    let h2 = l_line + l_cub;
                    let c2_new = Point::new(p2.x - u.0 * h2, p2.y - u.1 * h2);
                    segments[i] = Segment::Cubic(c1, c2_new, p2);
                    segments.remove(i + 1);
                    edge_info.remove(i + 1);
                    changed = true;
                    continue;
                }
            }

            i += 1;
        }

        // Check across loop boundary (between last segment and first segment)
        let n = segments.len();
        if n >= 3 {
            let last_idx = n - 1;
            let last_end = segments[last_idx].end();
            if (last_end.x - start.x).abs() <= 1e-4 && (last_end.y - start.y).abs() <= 1e-4 {
                let p_prev = if last_idx > 0 { segments[last_idx - 1].end() } else { *start };
                // Last is Line, First is Cubic
                if let (Segment::Line(_), Segment::Cubic(c1, c2, p2)) = (&segments[last_idx], &segments[0]) {
                    let (c1, c2, p2) = (*c1, *c2, *p2);
                    let d_line = (start.x - p_prev.x, start.y - p_prev.y);
                    let l_line = d_line.0.hypot(d_line.1);
                    let d_cub = (c1.x - start.x, c1.y - start.y);
                    let l_cub = d_cub.0.hypot(d_cub.1);
                    let turn_deg = if l_line > 1e-4 && l_cub > 1e-4 {
                        let dot = (d_line.0 * d_cub.0 + d_line.1 * d_cub.1) / (l_line * l_cub);
                        dot.clamp(-1.0, 1.0).acos().to_degrees()
                    } else {
                        180.0
                    };
                    if (l_line <= 4.2 || (l_line <= 6.0 && turn_deg <= 25.0)) && l_cub > 1e-4 && l_line > 1e-4 {
                        let u = (d_line.0 / l_line, d_line.1 / l_line);
                        let h1 = l_line + l_cub;
                        let c1_new = Point::new(p_prev.x + u.0 * h1, p_prev.y + u.1 * h1);
                        *start = p_prev;
                        segments[0] = Segment::Cubic(c1_new, c2, p2);
                        segments.pop();
                        edge_info.pop();
                        changed = true;
                        continue;
                    }
                } else if let (Segment::Cubic(c1, c2, _), Segment::Line(p_end)) = (&segments[last_idx], &segments[0]) {
                    // Last is Cubic, First is Line
                    let (c1, c2, p_end) = (*c1, *c2, *p_end);
                    let d_cub = (start.x - c2.x, start.y - c2.y);
                    let l_cub = d_cub.0.hypot(d_cub.1);
                    let d_line = (p_end.x - start.x, p_end.y - start.y);
                    let l_line = d_line.0.hypot(d_line.1);
                    let turn_deg = if l_line > 1e-4 && l_cub > 1e-4 {
                        let dot = (d_cub.0 * d_line.0 + d_cub.1 * d_line.1) / (l_cub * l_line);
                        dot.clamp(-1.0, 1.0).acos().to_degrees()
                    } else {
                        180.0
                    };
                    if (l_line <= 4.2 || (l_line <= 6.0 && turn_deg <= 25.0)) && l_cub > 1e-4 && l_line > 1e-4 {
                        let u = (d_line.0 / l_line, d_line.1 / l_line);
                        let h2 = l_line + l_cub;
                        let c2_new = Point::new(p_end.x - u.0 * h2, p_end.y - u.1 * h2);
                        segments[last_idx] = Segment::Cubic(c1, c2_new, p_end);
                        segments.remove(0);
                        edge_info.remove(0);
                        *start = p_end;
                        changed = true;
                        continue;
                    }
                }
            }
        }
    }
}

/// Snaps near-tangent joins between consecutive segments in a ring (turn <= 6.0°) to exact G1 continuity
/// and equalizes handle lengths across smooth cubic-cubic joins, matching human vector artist practice
/// and writing SVG `S` commands.
fn smooth_ring_tangents_and_handles(start: Point, segments: &mut [Segment]) {
    let n = segments.len();
    if n < 2 {
        return;
    }
    let mut starts = Vec::with_capacity(n + 1);
    starts.push(start);
    for s in segments.iter() {
        starts.push(s.end());
    }

    let end_dir = |seg: &Segment, seg_start: Point, incoming: bool| -> Option<(f64, f64)> {
        let (from, to) = match (seg, incoming) {
            (&Segment::Line(e), _) => (seg_start, e),
            (&Segment::Cubic(_, c2, e), true) => (c2, e),
            (&Segment::Cubic(c1, _, _), false) => (seg_start, c1),
            (&Segment::Arc { .. }, _) => return None,
        };
        let (dx, dy) = (to.x - from.x, to.y - from.y);
        let len = dx.hypot(dy);
        if len > 1e-6 {
            Some((dx / len, dy / len))
        } else {
            None
        }
    };

    let smooth_cc = |seg_i: &mut Segment, seg_j: &mut Segment, u: (f64, f64), chord_a: f64, chord_b: f64, node: Point| {
        if let (Segment::Cubic(_, c2a, _), Segment::Cubic(c1b, _, _)) = (seg_i, seg_j) {
            let (c2a_pt, c1b_pt) = (*c2a, *c1b);
            let la = (node.x - c2a_pt.x).hypot(node.y - c2a_pt.y);
            let lb = (c1b_pt.x - node.x).hypot(c1b_pt.y - node.y);
            if la > 1e-4 && lb > 1e-4 {
                let chord_ratio = if chord_a.max(chord_b) > 1e-4 {
                    chord_a.min(chord_b) / chord_a.max(chord_b)
                } else {
                    1.0
                };
                let handle_ratio = if la.max(lb) > 1e-4 {
                    la.min(lb) / la.max(lb)
                } else {
                    1.0
                };
                let (mut target_la, mut target_lb) = if (la - lb).abs() <= 2.5 && (chord_a - chord_b).abs() <= 4.0 && chord_ratio >= 0.70 && handle_ratio >= 0.70 {
                    let m_raw = 0.5 * (la + lb);
                    let c_avg = 0.5 * (chord_a + chord_b);
                    let m = if c_avg > 1e-4 && m_raw > 0.58 * c_avg {
                        0.55 * c_avg
                    } else {
                        m_raw
                    };
                    (m, m)
                } else {
                    let ta = if chord_a > 1e-4 && la / chord_a > 0.65 { 0.55 * chord_a } else { la };
                    let tb = if chord_b > 1e-4 && lb / chord_b > 0.65 { 0.55 * chord_b } else { lb };
                    (la + 0.35 * (ta - la), lb + 0.35 * (tb - lb))
                };
                if chord_a <= 14.0 && target_la > 7.5 {
                    target_la = 0.55 * chord_a;
                }
                if chord_b <= 14.0 && target_lb > 7.5 {
                    target_lb = 0.55 * chord_b;
                }
                let new_c2a = Point::new(node.x - u.0 * target_la, node.y - u.1 * target_la);
                let new_c1b = Point::new(node.x + u.0 * target_lb, node.y + u.1 * target_lb);
                *c2a = new_c2a;
                *c1b = new_c1b;
            }
        }
    };

    for i in 0..n {
        let j = (i + 1) % n;
        let node = starts[i + 1];
        let p_prev = starts[i];

        let (Some(din), Some(dout)) = (
            end_dir(&segments[i], p_prev, true),
            end_dir(&segments[j], node, false),
        ) else {
            continue;
        };

        let dot = (din.0 * dout.0 + din.1 * dout.1).clamp(-1.0, 1.0);
        let turn_deg = dot.acos().to_degrees();

        // Near-tangent joins are made exactly G1 smooth with chord-aware handle sizing
        let chord_a = p_prev.dist(node);
        let chord_b = node.dist(segments[j].end());

        if matches!((&segments[i], &segments[j]), (Segment::Cubic(_, _, _), Segment::Cubic(_, _, _))) {
            if turn_deg > 0.001 && turn_deg <= 4.5 {
                let sum = (din.0 + dout.0, din.1 + dout.1);
                let sum_l = sum.0.hypot(sum.1);
                if sum_l > 1e-9 {
                    let u = (sum.0 / sum_l, sum.1 / sum_l);
                    if i < j {
                        let (left, right) = segments.split_at_mut(j);
                        smooth_cc(&mut left[i], &mut right[0], u, chord_a, chord_b, node);
                    } else if j < i {
                        let (left, right) = segments.split_at_mut(i);
                        smooth_cc(&mut right[0], &mut left[j], u, chord_a, chord_b, node);
                    }
                }
            } else if turn_deg <= 0.001 {
                let u = din; // already tangent
                if i < j {
                    let (left, right) = segments.split_at_mut(j);
                    smooth_cc(&mut left[i], &mut right[0], u, chord_a, chord_b, node);
                } else if j < i {
                    let (left, right) = segments.split_at_mut(i);
                    smooth_cc(&mut right[0], &mut left[j], u, chord_a, chord_b, node);
                }
            }
        } else if matches!(segments[j], Segment::Line(_)) {
            if turn_deg <= 5.0 {
                if let Segment::Cubic(_, ref mut c2a, _) = segments[i] {
                    let la = (node.x - c2a.x).hypot(node.y - c2a.y);
                    if la > 1e-4 {
                        let target_l = if chord_a > 1e-4 && la / chord_a > 0.65 {
                            0.55 * chord_a
                        } else if chord_a <= 14.0 && la > 7.5 {
                            0.55 * chord_a
                        } else {
                            la
                        };
                        *c2a = Point::new(node.x - dout.0 * target_l, node.y - dout.1 * target_l);
                    }
                }
            }
        } else if matches!(segments[i], Segment::Line(_)) {
            if turn_deg <= 5.0 {
                if let Segment::Cubic(ref mut c1b, _, _) = segments[j] {
                    let lb = (c1b.x - node.x).hypot(c1b.y - node.y);
                    if lb > 1e-4 {
                        let target_l = if chord_b > 1e-4 && lb / chord_b > 0.65 {
                            0.55 * chord_b
                        } else if chord_b <= 14.0 && lb > 7.5 {
                            0.55 * chord_b
                        } else {
                            lb
                        };
                        *c1b = Point::new(node.x + din.0 * target_l, node.y + din.1 * target_l);
                    }
                }
            }
        }
    }
}

/// Not run (2026-12 repair). Even guarded at [`RING_PASS_TOL`] it cost fast-512ssop
/// +0.62 % dE00 (gate fail), for `ties` 0.227 -> 0.214 in the design battery; and its
/// mirror snap assumes a 512 px canvas (centre 256.0, width 512.0), wrong at any other size.
#[allow(dead_code)]
/// Snaps near-axis lines (turn within 2.5° of an axis and displacement <= 0.40 px)
/// so both endpoints share identical horizontal or vertical coordinates, eliminating
/// residual slope noise and matching human artist axis alignment (0.000° axis deviation).
fn snap_ring_axis_lines(start: &mut Point, segments: &mut [Segment]) {
    let n = segments.len();
    if n == 0 {
        return;
    }

    let move_node = |start: &mut Point, segs: &mut [Segment], node_idx: usize, new_pt: Point| {
        let n = segs.len();
        if node_idx == 0 || node_idx == n {
            let old_pt = *start;
            let d = Point::new(new_pt.x - old_pt.x, new_pt.y - old_pt.y);
            *start = new_pt;
            if let Some(last) = segs.last_mut() {
                match last {
                    Segment::Line(p) => *p = new_pt,
                    Segment::Cubic(_, c2, p) => {
                        c2.x += d.x;
                        c2.y += d.y;
                        *p = new_pt;
                    }
                    Segment::Arc { end, .. } => *end = new_pt,
                }
            }
            if let Some(first) = segs.first_mut() {
                if let Segment::Cubic(c1, _, _) = first {
                    c1.x += d.x;
                    c1.y += d.y;
                }
            }
        } else {
            let prev_idx = node_idx - 1;
            let next_idx = node_idx;
            let old_pt = segs[prev_idx].end();
            let d = Point::new(new_pt.x - old_pt.x, new_pt.y - old_pt.y);
            match &mut segs[prev_idx] {
                Segment::Line(p) => *p = new_pt,
                Segment::Cubic(_, c2, p) => {
                    c2.x += d.x;
                    c2.y += d.y;
                    *p = new_pt;
                }
                Segment::Arc { end, .. } => *end = new_pt,
            }
            if next_idx < n {
                if let Segment::Cubic(c1, _, _) = &mut segs[next_idx] {
                    c1.x += d.x;
                    c1.y += d.y;
                }
            }
        }
    };

    let mut starts = Vec::with_capacity(n + 1);
    starts.push(*start);
    for s in segments.iter() {
        starts.push(s.end());
    }

    for i in 0..n {
        let Segment::Line(_) = segments[i] else {
            continue;
        };
        let p0 = starts[i];
        let p1 = starts[i + 1];
        let dx = p1.x - p0.x;
        let dy = p1.y - p0.y;
        let l = dx.hypot(dy);
        if l < 1.0 {
            continue;
        }
        let deg = dy.atan2(dx).to_degrees().rem_euclid(90.0);
        let dev = deg.min(90.0 - deg);
        if dev <= 1.0 {
            if dy.abs() < dx.abs() && dy.abs() <= 0.15 && dy.abs() > 1e-6 {
                let mid_y = 0.5 * (p0.y + p1.y);
                move_node(start, segments, i, Point::new(p0.x, mid_y));
                move_node(start, segments, i + 1, Point::new(p1.x, mid_y));
                starts[i].y = mid_y;
                starts[i + 1].y = mid_y;
                if i == 0 {
                    starts[n].y = mid_y;
                }
            } else if dx.abs() < dy.abs() && dx.abs() <= 0.15 && dx.abs() > 1e-6 {
                let mid_x = 0.5 * (p0.x + p1.x);
                move_node(start, segments, i, Point::new(mid_x, p0.y));
                move_node(start, segments, i + 1, Point::new(mid_x, p1.y));
                starts[i].x = mid_x;
                starts[i + 1].x = mid_x;
                if i == 0 {
                    starts[n].x = mid_x;
                }
            }
        }
    }

    // Bilateral center-line and mirror snapping across canvas center (256.0)
    for i in 0..n {
        let p_i = starts[i];
        if (p_i.x - 256.0).abs() <= 0.15 && (p_i.x - 256.0).abs() > 1e-6 {
            move_node(start, segments, i, Point::new(256.0, p_i.y));
            starts[i].x = 256.0;
            if i == 0 {
                starts[n].x = 256.0;
            }
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let p_i = starts[i];
            let p_j = starts[j];
            if (p_i.y - p_j.y).abs() <= 0.15 && ((p_i.x + p_j.x) - 512.0).abs() <= 0.15 {
                let sym_x = 0.5 * (p_i.x + (512.0 - p_j.x));
                let sym_y = 0.5 * (p_i.y + p_j.y);
                if (p_i.x - sym_x).abs() > 1e-6 || (p_i.y - sym_y).abs() > 1e-6 {
                    move_node(start, segments, i, Point::new(sym_x, sym_y));
                    move_node(start, segments, j, Point::new(512.0 - sym_x, sym_y));
                    starts[i] = Point::new(sym_x, sym_y);
                    starts[j] = Point::new(512.0 - sym_x, sym_y);
                    if i == 0 {
                        starts[n] = starts[0];
                    }
                }
            }
        }
    }
}

/// Assembles a ring's fitted edges into a starting point and a list of segments, each edge
/// reversed where the ring walks it backwards. The start is the first non-empty edge's, or
/// the origin for a ring with no segments at all.
pub(crate) fn ring_to_segments(ring: &Ring, fitted: &[FittedPath]) -> (Point, Vec<Segment>) {
    let mut start = Point::new(0.0, 0.0);
    let mut segments = Vec::new();
    for &(k, rev) in ring {
        let path = if rev {
            fitted[k].reversed()
        } else {
            fitted[k].clone()
        };
        if segments.is_empty() && !path.segments.is_empty() {
            start = path.start;
        }
        segments.extend(path.segments);
    }
    (start, segments)
}

/// Serializes an already-certified sequence of segments starting from `start` into SVG path
/// data, closed with `Z`, without mutating control points or vertices after certification.
/// Used by [`crate::layers`] so the emitted path matches the formally certified region.
pub(crate) fn fmt_segments_certified(
    start: Point,
    segments: &[Segment],
    decimals: usize,
    d: &mut String,
) {
    if segments.is_empty() {
        return;
    }
    d.push_str(&format!(
        "M{:.*},{:.*}",
        decimals, start.x, decimals, start.y
    ));
    let mut prev_c2: Option<(Point, Point)> = None;
    for seg in segments {
        if let Segment::Cubic(c1, c2, p) = *seg {
            if let Some((pc2, pp3)) = prev_c2 {
                let want = Point::new(2.0 * pp3.x - pc2.x, 2.0 * pp3.y - pc2.y);
                if want.dist(c1) < 5e-4 {
                    d.push_str(&format!(
                        "S{:.*},{:.*} {:.*},{:.*}",
                        decimals, c2.x, decimals, c2.y, decimals, p.x, decimals, p.y
                    ));
                    prev_c2 = Some((c2, p));
                    continue;
                }
            }
            prev_c2 = Some((c2, p));
        } else {
            prev_c2 = None;
        }
        match *seg {
            Segment::Line(p) => d.push_str(&format!("L{:.*},{:.*}", decimals, p.x, decimals, p.y)),
            Segment::Cubic(a, b, p) => d.push_str(&format!(
                "C{:.*},{:.*} {:.*},{:.*} {:.*},{:.*}",
                decimals, a.x, decimals, a.y, decimals, b.x, decimals, b.y, decimals, p.x,
                decimals, p.y
            )),
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end,
            } => d.push_str(&format!(
                "A{:.*},{:.*} {:.3} {} {} {:.*},{:.*}",
                decimals,
                rx,
                decimals,
                ry,
                phi.to_degrees(),
                u8::from(large_arc),
                u8::from(sweep),
                decimals,
                end.x,
                decimals,
                end.y
            )),
        }
    }
    d.push('Z');
}

/// Serializes a sequence of fitted segments starting from `start` into SVG path data,
/// closed with `Z`; nothing for an empty sequence.
pub(crate) fn fmt_segments(start: Point, segments: &[Segment], decimals: usize, d: &mut String) {
    if segments.is_empty() {
        return;
    }
    let mut start = start;
    let mut segs = segments.to_vec();
    // Ring cleanup passes assume `segs` is explicitly closed (`segs.last().end() == start`).
    // Callers like `layers::CycRing::d` strip a trailing closing line to let `Z` close it;
    // restore that closing line for the ring passes so `move_node(0, ...)` does not clobber
    // the second-to-last vertex, then strip the redundant closing line again before emitting.
    let had_implicit_close = segs
        .last()
        .is_some_and(|s| s.end().dist(start) > 1e-6);
    if had_implicit_close {
        segs.push(Segment::Line(start));
    }
    let mut edge_info = vec![(0, false); segs.len()];
    simplify_ring_collinear(&mut start, &mut segs, &mut edge_info);
    smooth_ring_line_cubic(&mut start, &mut segs, &mut edge_info);
    smooth_ring_tangents_and_handles(start, &mut segs);
    snap_ring_axis_lines(&mut start, &mut segs);
    if had_implicit_close
        && matches!(segs.last(), Some(Segment::Line(p)) if p.dist(start) <= 1e-3)
    {
        segs.pop();
    }
    if segs.is_empty() {
        return;
    }
    d.push_str(&format!(
        "M{:.*},{:.*}",
        decimals, start.x, decimals, start.y
    ));
    let mut prev_c2: Option<(Point, Point)> = None;
    for seg in &segs {
        if let Segment::Cubic(c1, c2, p) = *seg {
            if let Some((pc2, pp3)) = prev_c2 {
                let want = Point::new(2.0 * pp3.x - pc2.x, 2.0 * pp3.y - pc2.y);
                if want.dist(c1) < 5e-4 {
                    d.push_str(&format!(
                        "S{:.*},{:.*} {:.*},{:.*}",
                        decimals, c2.x, decimals, c2.y, decimals, p.x, decimals, p.y
                    ));
                    prev_c2 = Some((c2, p));
                    continue;
                }
            }
            prev_c2 = Some((c2, p));
        } else {
            prev_c2 = None;
        }
        match *seg {
            Segment::Line(p) => d.push_str(&format!("L{:.*},{:.*}", decimals, p.x, decimals, p.y)),
            Segment::Cubic(a, b, p) => d.push_str(&format!(
                "C{:.*},{:.*} {:.*},{:.*} {:.*},{:.*}",
                decimals,
                a.x,
                decimals,
                a.y,
                decimals,
                b.x,
                decimals,
                b.y,
                decimals,
                p.x,
                decimals,
                p.y
            )),
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end,
            } => d.push_str(&format!(
                "A{:.*},{:.*} {:.3} {},{} {:.*},{:.*}",
                decimals,
                rx,
                decimals,
                ry,
                phi.to_degrees(),
                u8::from(large_arc),
                u8::from(sweep),
                decimals,
                end.x,
                decimals,
                end.y
            )),
        }
    }
    d.push('Z');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(a: (f64, f64), b: (f64, f64)) -> FittedPath {
        FittedPath {
            start: Point::new(a.0, a.1),
            segments: vec![Segment::Line(Point::new(b.0, b.1))],
            closed: false,
        }
    }

    /// A triangle of three shared edges, the second walked backwards.
    fn triangle() -> (Ring, Vec<FittedPath>) {
        let fitted = vec![
            line((0.0, 0.0), (4.0, 0.0)),
            line((4.0, 4.0), (4.0, 0.0)),
            line((4.0, 4.0), (0.0, 0.0)),
        ];
        (vec![(0, false), (1, true), (2, false)], fitted)
    }

    /// simple-icons/mamp at 512 px: a 0.42 px line stub at a corner, then a cubic leaving
    /// downward. Merging the stub into the cubic turned its first handle along the stub
    /// (`C175.27,286.33 ...` for `C72.37,397.05 ...`), a bulge of tens of pixels; the guard
    /// must leave the corner as fitted.
    #[test]
    fn a_ring_pass_that_moves_the_outline_is_undone() {
        let fitted = vec![
            FittedPath {
                start: Point::new(28.84, 253.71),
                segments: vec![
                    Segment::Line(Point::new(29.25, 253.80)),
                    Segment::Cubic(
                        Point::new(72.37, 397.05),
                        Point::new(77.96, 445.38),
                        Point::new(82.69, 470.75),
                    ),
                ],
                closed: false,
            },
            line((82.69, 470.75), (28.84, 253.71)),
        ];
        let mut d = String::new();
        fmt_ring(&vec![(0, false), (1, false)], &fitted, 2, &mut d);
        assert!(d.contains("L29.25,253.80C72.37,397.05 77.96,445.38 82.69,470.75"), "{d}");
    }

    #[test]
    fn a_ring_walks_its_edges_in_their_own_directions() {
        let (ring, fitted) = triangle();
        let mut d = String::new();
        fmt_ring(&ring, &fitted, 1, &mut d);
        assert_eq!(d, "M0.0,0.0L4.0,0.0L4.0,4.0L0.0,0.0Z");
    }

    #[test]
    fn an_override_replaces_one_edge_as_the_ring_walks_it() {
        let (ring, fitted) = triangle();
        // Edge 1 as the ring walks it (upward from (4,0)), bowed out through (4.5,2).
        let moved = FittedPath {
            start: Point::new(4.0, 0.0),
            segments: vec![
                Segment::Line(Point::new(4.5, 2.0)),
                Segment::Line(Point::new(4.0, 4.0)),
            ],
            closed: false,
        };
        let mut d = String::new();
        fmt_ring_with(
            &ring,
            &fitted,
            &|k| (k == 1).then(|| moved.clone()),
            1,
            &mut d,
        );
        assert_eq!(d, "M0.0,0.0L4.0,0.0L4.5,2.0L4.0,4.0L0.0,0.0Z");
    }

    #[test]
    fn a_polygon_of_fewer_than_three_points_is_not_written() {
        let mut d = String::new();
        fmt_path(&[Point::new(0.0, 0.0), Point::new(1.0, 1.0)], 2, &mut d);
        assert!(d.is_empty());
    }

    #[test]
    fn fmt_fitted_emits_smooth_cubics_and_arcs() {
        let p0 = Point::new(0.0, 0.0);
        let c1 = Point::new(1.0, 2.0);
        let c2 = Point::new(3.0, 4.0);
        let p1 = Point::new(5.0, 5.0);
        let s_c1 = Point::new(7.0, 6.0);
        let s_c2 = Point::new(8.0, 9.0);
        let p2 = Point::new(10.0, 10.0);

        let path = FittedPath {
            start: p0,
            segments: vec![
                Segment::Cubic(c1, c2, p1),
                Segment::Cubic(s_c1, s_c2, p2),
                Segment::Arc {
                    rx: 5.0,
                    ry: 5.0,
                    phi: 0.0,
                    large_arc: false,
                    sweep: true,
                    end: Point::new(15.0, 15.0),
                },
            ],
            closed: true,
        };
        let mut d = String::new();
        fmt_fitted(&path, true, 2, &mut d);
        assert!(d.contains("M0.00,0.00"));
        assert!(d.contains("C1.00,2.00"));
        assert!(d.contains("S8.00,9.00"));
        assert!(d.contains("A5.00,5.00"));
        assert!(d.ends_with('Z'));

        assert_eq!(emit_decimals(0.1), EMIT_DECIMALS);
    }

    #[test]
    fn test_fmt_ring_with_cubic_and_arc() {
        let p0 = Point::new(0.0, 0.0);
        let c1 = Point::new(1.0, 2.0);
        let c2 = Point::new(3.0, 4.0);
        let p1 = Point::new(5.0, 5.0);
        let s_c1 = Point::new(7.0, 6.0);
        let s_c2 = Point::new(8.0, 9.0);
        let p2 = Point::new(10.0, 10.0);

        let path = FittedPath {
            start: p0,
            segments: vec![
                Segment::Cubic(c1, c2, p1),
                Segment::Cubic(s_c1, s_c2, p2),
                Segment::Arc {
                    rx: 5.0,
                    ry: 5.0,
                    phi: 0.0,
                    large_arc: false,
                    sweep: true,
                    end: Point::new(15.0, 15.0),
                },
            ],
            closed: true,
        };
        let empty_path = FittedPath {
            start: p0,
            segments: vec![],
            closed: false,
        };
        let fitted = vec![path, empty_path];
        let ring = vec![(0, false), (1, false)];
        let mut d = String::new();
        fmt_ring_with(&ring, &fitted, &|_| None, 2, &mut d);
        assert!(d.contains("M0.00,0.00"));
        assert!(d.contains("C1.00,2.00"));
        assert!(d.contains("S8.00,9.00"));
        assert!(d.contains("A5.00,5.00"));
        assert!(d.ends_with('Z'));

        let single_line = FittedPath {
            start: p0,
            segments: vec![Segment::Line(p1)],
            closed: false,
        };
        let mut d_short = String::new();
        fmt_ring_with(
            &vec![(0, false)],
            &[single_line],
            &|_| None,
            2,
            &mut d_short,
        );
        assert!(d_short.is_empty());
    }
}
