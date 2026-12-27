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

/// Writes an arc that starts at `from`, `between` its two flags.
///
/// The radius of a circle's arc is the one with which the arc rises as far above its chord as it
/// should, the chord being the one that is written, and it gets as many decimals as that takes, to
/// within the grid everything else is written on. Near half a turn that is more than the others
/// need: an arc of 16 px whose radius is 0.005 px more than half its chord rises 0.4 px less than
/// a semicircle does.
fn fmt_arc(from: Point, arc: &Segment, decimals: usize, between: char, d: &mut String) {
    let Segment::Arc {
        rx,
        ry,
        phi,
        large_arc,
        sweep,
        end,
    } = *arc
    else {
        return;
    };
    // A reader drops the sign of a radius.
    let (rx, ry) = (rx.abs(), ry.abs());
    let write = |v: f64| format!("{v:.decimals$}");
    let (x, y) = (write(end.x), write(end.y));
    let radii = if arc.is_circular() {
        let read = |p: Point| Point::new(value(&write(p.x)), value(&write(p.y)));
        // A radius shorter than half the chord is read as half the chord.
        let rise = |r: f64, chord: f64| {
            let half = 0.5 * chord;
            let up = (r * r - half * half).max(0.0).sqrt();
            r.max(half) + if large_arc { up } else { -up }
        };
        let (want, chord) = (rise(rx, from.dist(end)), read(from).dist(read(end)));
        let grid = 10f64.powi(-(decimals as i32));
        let exact = (want * want + 0.25 * chord * chord) / (2.0 * want);
        let r = std::iter::once(write(rx))
            .chain((decimals..decimals + 4).flat_map(|n| {
                let less = (exact * 10f64.powi(n as i32)).floor() / 10f64.powi(n as i32);
                [format!("{exact:.n$}"), format!("{less:.n$}")]
            }))
            .find(|r| (rise(value(r), chord) - want).abs() < grid)
            .unwrap_or_else(|| write(rx));
        format!("{r},{r}")
    } else {
        format!("{},{}", write(rx), write(ry))
    };
    d.push_str(&format!(
        "A{radii} {:.3} {}{between}{} {x},{y}",
        phi.to_degrees(),
        u8::from(large_arc),
        u8::from(sweep),
    ));
}

/// The number a reader takes from what was written.
fn value(written: &str) -> f64 {
    written.parse().unwrap_or(0.0)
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
    let mut at = path.start;
    for seg in &path.segments {
        let from = std::mem::replace(&mut at, seg.end());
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
            Segment::Arc { .. } => fmt_arc(from, seg, decimals, ' ', d),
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
    let mut first = true;
    let mut total = 0usize;
    let mut buf = String::new();
    // (previous cubic's second control point, its end) -- carried across edge boundaries,
    // since a ring is several edges' fits concatenated and a smooth join can fall on the
    // seam between two of them.
    let mut prev_c2: Option<(Point, Point)> = None;
    for &(k, rev) in ring {
        let path = match over(k) {
            Some(p) => p,
            None if rev => fitted[k].reversed(),
            None => fitted[k].clone(),
        };
        if path.segments.is_empty() {
            continue;
        }
        if first {
            buf.push_str(&format!(
                "M{:.*},{:.*}",
                decimals, path.start.x, decimals, path.start.y
            ));
            first = false;
        }
        let mut at = path.start;
        for seg in &path.segments {
            let from = std::mem::replace(&mut at, seg.end());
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
                Segment::Arc { .. } => fmt_arc(from, seg, decimals, ',', &mut buf),
            }
            total += 1;
        }
    }
    if total >= 2 {
        buf.push('Z');
        d.push_str(&buf);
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

/// Serializes a sequence of fitted segments starting from `start` into SVG path data,
/// closed with `Z`; nothing for an empty sequence. Every cubic is written as `C` (no `S`
/// shortening), for the consensus shapes [`crate::harmonize`] writes.
pub(crate) fn fmt_segments(start: Point, segments: &[Segment], decimals: usize, d: &mut String) {
    if segments.is_empty() {
        return;
    }
    d.push_str(&format!(
        "M{:.*},{:.*}",
        decimals, start.x, decimals, start.y
    ));
    let mut at = start;
    for seg in segments {
        let from = std::mem::replace(&mut at, seg.end());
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
            Segment::Arc { .. } => fmt_arc(from, seg, decimals, ',', d),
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

    /// Half a turn, all but a few thousandths of a pixel: how high an arc rises over its chord hangs
    /// on digits of its radius that nothing else needs.
    #[test]
    fn an_arc_rises_as_high_as_drawn_when_read_back() {
        for (radius, large_arc) in [(16.0, true), (16.0, false), (7.004, false), (90.0, true)] {
            for (short, sign) in [
                (0.0, 1.0),
                (4e-4, 1.0),
                (3e-3, 1.0),
                (0.02, -1.0),
                (3.0, -1.0),
            ] {
                let chord: f64 = 2.0 * (radius - short);
                let (from, end) = (Point::new(3.25, 4.0), Point::new(3.25 + chord, 4.0));
                let arc = Segment::Arc {
                    // A reader drops the sign.
                    rx: sign * radius,
                    ry: sign * radius,
                    phi: 0.0,
                    large_arc,
                    sweep: true,
                    end,
                };
                let mut d = String::new();
                fmt_arc(from, &arc, 2, ' ', &mut d);
                let read = |s: &str| s.parse::<f64>().unwrap();
                let r = read(d[1..].split(',').next().unwrap());
                let x = read(d.rsplit(' ').next().unwrap().split(',').next().unwrap());
                let rise = |r: f64, chord: f64| {
                    let up = (r * r - 0.25 * chord * chord).max(0.0).sqrt();
                    r.max(0.5 * chord) + if large_arc { up } else { -up }
                };
                let off = rise(r, x - 3.25) - rise(radius, chord);
                assert!(off.abs() <= 0.0101, "{d} for {radius} over {chord}: {off}");
                // And no more digits than that takes.
                assert!(short < 3.0 || d.contains(&format!("A{radius:.2},")), "{d}");
            }
        }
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
