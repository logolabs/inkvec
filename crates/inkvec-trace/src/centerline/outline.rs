//! Stroke outline generation, circular joins/caps, pixel clipping, and coverage cost.
//!
//! The geometry `centerline` needs besides the skeleton: the marching-squares level set's
//! building blocks, point-to-segment distance, and the outline a round-capped,
//! round-joined stroke actually paints, with its exact per-pixel coverage (via
//! [`crate::clip`]). The coverage is what `refine_to_coverage` and `stroke_residual_one`
//! compare against the image. Coordinates are px with pixel centres at integer
//! coordinates.

use inkvec_core::Point;

use super::Stroke;
use crate::coverage::CoverageField;

/// A window of whole pixels, `[x0, x1) x [y0, y1)`, as image pixel indices.
#[derive(Clone, Copy)]
pub(crate) struct Window {
    pub(crate) x0: usize,
    pub(crate) y0: usize,
    pub(crate) x1: usize,
    pub(crate) y1: usize,
}

/// Where the 0.5 level crosses a cell edge from value `a` to value `b`, as a fraction of
/// the edge in `[0, 1]` measured from `a`'s end (linear interpolation). An edge with no
/// change in value reports its midpoint.
#[inline]
pub(crate) fn cross(a: f32, b: f32) -> f64 {
    let d = (b - a) as f64;
    if d.abs() < 1e-12 {
        0.5
    } else {
        ((0.5 - a as f64) / d).clamp(0.0, 1.0)
    }
}

/// Marching-squares edge pairs. Edge order is top, right, bottom, left.
pub(crate) fn ms_pairs(case: u8, centre_in: bool) -> &'static [(usize, usize)] {
    match case {
        1 | 14 => &[(3, 0)],
        2 | 13 => &[(0, 1)],
        3 | 12 => &[(3, 1)],
        4 | 11 => &[(1, 2)],
        6 | 9 => &[(0, 2)],
        7 => &[(3, 2)],
        8 => &[(2, 3)],
        // Saddles. The cell centre decides whether the two like corners are joined; the
        // same resolution contour.rs uses, and for the same reason.
        5 => {
            if centre_in {
                &[(0, 1), (2, 3)]
            } else {
                &[(3, 0), (1, 2)]
            }
        }
        10 => {
            if centre_in {
                &[(3, 0), (1, 2)]
            } else {
                &[(0, 1), (2, 3)]
            }
        }
        _ => &[],
    }
}

/// Distance from `p` to segment `ab`, and the closest point on it (the projection clamped
/// to the segment). A degenerate segment is its first point.
pub(crate) fn point_seg(p: Point, a: Point, b: Point) -> (f64, Point) {
    let ab = b - a;
    let l2 = ab.dot(ab);
    if l2 <= 1e-24 {
        return (p.dist(a), a);
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    let q = Point::new(a.x + ab.x * t, a.y + ab.y * t);
    (p.dist(q), q)
}

/// Points per quarter turn when a round cap or join is turned into polygon edges.
const ARC_STEPS: usize = 8;

/// Append points on the circle of radius `r` about `c`, from angle `from` to `to` by the
/// shorter way round (radians), excluding the start and including the end, at
/// `ARC_STEPS` points per quarter turn (at least one point).
pub(crate) fn arc_into(out: &mut Vec<Point>, c: Point, from: f64, to: f64, r: f64) {
    let mut d = to - from;
    while d <= -std::f64::consts::PI {
        d += std::f64::consts::TAU;
    }
    while d > std::f64::consts::PI {
        d -= std::f64::consts::TAU;
    }
    let n = ((d.abs() / std::f64::consts::FRAC_PI_2) * ARC_STEPS as f64).ceil() as usize;
    for k in 1..=n.max(1) {
        let a = from + d * (k as f64) / (n.max(1) as f64);
        out.push(Point::new(c.x + r * a.cos(), c.y + r * a.sin()));
    }
}

/// The outline a round-capped, round-joined stroke actually paints.
///
/// `hw` is the half-width in px. Each side is the path offset by `hw` along each
/// segment's unit normal `(−t.y, t.x)` for tangent `t` (walking the path once each way
/// gives the two sides), with a circular arc about each interior vertex joining
/// consecutive offset segments. An open stroke is one polygon: up one side, a half-disc
/// cap, back down the other, and a cap at the start. A closed stroke returns its two
/// offset loops, the larger by area as the outer polygon and the smaller as the hole.
/// Returns no polygon for fewer than two points or a non-positive width.
pub(crate) fn offset_outline(
    path: &[Point],
    closed: bool,
    hw: f64,
) -> (Vec<Point>, Option<Vec<Point>>) {
    let n = path.len();
    if n < 2 || hw <= 0.0 {
        return (Vec::new(), None);
    }
    let dir = |i: usize, j: usize| -> Option<Point> {
        let d = path[j] - path[i];
        let l = (d.x * d.x + d.y * d.y).sqrt();
        (l > 1e-12).then(|| Point::new(d.x / l, d.y / l))
    };

    let side = |fwd: bool| -> Vec<Point> {
        let mut out: Vec<Point> = Vec::with_capacity(n * 2);
        let idx: Vec<usize> = if fwd {
            (0..n).collect()
        } else {
            (0..n).rev().collect()
        };
        let m = idx.len();
        let seg = if closed { m } else { m - 1 };
        let mut prev_nrm: Option<Point> = None;
        for k in 0..seg {
            let (a, b) = (idx[k], idx[(k + 1) % m]);
            let Some(t) = dir(a, b) else { continue };
            let nrm = Point::new(-t.y, t.x);
            let pa = path[a];
            if let Some(pn) = prev_nrm {
                let a0 = pn.y.atan2(pn.x);
                let a1 = nrm.y.atan2(nrm.x);
                arc_into(&mut out, pa, a0, a1, hw);
            } else {
                out.push(Point::new(pa.x + nrm.x * hw, pa.y + nrm.y * hw));
            }
            let pb = path[b];
            out.push(Point::new(pb.x + nrm.x * hw, pb.y + nrm.y * hw));
            prev_nrm = Some(nrm);
        }
        out
    };

    if closed {
        let a = side(true);
        let b = side(false);
        if a.len() < 3 || b.len() < 3 {
            return (if a.len() >= 3 { a } else { b }, None);
        }
        let (aa, ab) = (
            crate::clip::shoelace(&a).abs(),
            crate::clip::shoelace(&b).abs(),
        );
        let (outer, inner) = if aa >= ab { (a, b) } else { (b, a) };
        return (outer, Some(inner));
    }

    // Open: up one side, round cap, back the other, round cap.
    let mut out = side(true);
    if out.len() < 2 {
        return (Vec::new(), None);
    }
    let back = side(false);
    if let (Some(&e), Some(&s2)) = (out.last(), back.first()) {
        let c = path[n - 1];
        arc_into(
            &mut out,
            c,
            (e.y - c.y).atan2(e.x - c.x),
            (s2.y - c.y).atan2(s2.x - c.x),
            hw,
        );
    }
    out.extend_from_slice(&back);
    if let (Some(&e), Some(&s2)) = (out.last(), out.first()) {
        let c = path[0];
        arc_into(
            &mut out,
            c,
            (e.y - c.y).atan2(e.x - c.x),
            (s2.y - c.y).atan2(s2.x - c.x),
            hw,
        );
    }
    (out, None)
}

/// Exact coverage the stroke's own outline puts on the pixel with lower corner
/// `(x, y)`, using the same clip the rest of the tracer fits against.
///
/// Callers pass `(px − 0.5, py − 0.5)` for the pixel centred on `(px, py)`. The hole of a
/// closed stroke is subtracted; the result is clamped to `[0, 1]`. `a` and `b` are scratch
/// buffers for the clipper.
pub(crate) fn outline_cover(
    outer: &[Point],
    inner: Option<&Vec<Point>>,
    x: f64,
    y: f64,
    a: &mut Vec<Point>,
    b: &mut Vec<Point>,
) -> f64 {
    if outer.len() < 3 {
        return 0.0;
    }
    let mut c = crate::clip::clip_area(outer, x, y, a, b);
    if let Some(i) = inner {
        if i.len() >= 3 {
            c -= crate::clip::clip_area(i, x, y, a, b);
        }
    }
    c.clamp(0.0, 1.0)
}

/// Shift `poly` by `(+0.5, +0.5)` in place so pixel-centre coordinates align with
/// [`crate::clip::coverage`]'s lower-corner convention.
fn shift_half(poly: &mut [Point]) {
    for p in poly {
        p.x += 0.5;
        p.y += 0.5;
    }
}

/// Evaluate exact `[0, 1]` coverage of `(outer, inner)` over `win` into `out` (row-major,
/// `win` area entries), using batch scanline coverage in [`crate::clip::coverage`].
fn cover_window(
    outer: &mut [Point],
    inner: Option<&mut Vec<Point>>,
    win: Window,
    out: &mut [f64],
    scratch: &mut Vec<f64>,
) {
    let bb = crate::clip::Bbox {
        x0: win.x0,
        y0: win.y0,
        x1: win.x1,
        y1: win.y1,
    };
    let n = bb.len();
    shift_half(outer);
    crate::clip::coverage(outer, bb, out, &mut []);
    if let Some(inn) = inner {
        if inn.len() >= 3 {
            shift_half(inn);
            if scratch.len() < n {
                scratch.resize(n, 0.0);
            }
            crate::clip::coverage(inn, bb, &mut scratch[..n], &mut []);
            for k in 0..n {
                out[k] = (out[k] - scratch[k]).clamp(0.0, 1.0);
            }
            return;
        }
    }
    for v in &mut out[..n] {
        *v = v.clamp(0.0, 1.0);
    }
}

/// Squared coverage residual over a window, for one stroke against the drawing.
///
/// `Σ_pixels (max(mine, other) − coverage)²`, where `mine` is this stroke's exact
/// coverage at half-width `hw` and `other` what every other stroke paints there
/// (`others`, laid out over the window as [`others_cover`] returns it). Taking the
/// maximum models overlapping strokes of one ink. Infinite when the stroke has no outline.
pub(crate) fn stroke_cost(
    coverage: &CoverageField,
    others: &[f32],
    path: &[Point],
    closed: bool,
    hw: f64,
    win: Window,
) -> f64 {
    let Window { x0, y0, x1, y1 } = win;
    let (mut outer, mut inner) = offset_outline(path, closed, hw);
    if outer.len() < 3 {
        return f64::INFINITY;
    }
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let ww = x1 - x0;
    let n = ww * (y1 - y0);
    let mut scratch = Vec::new();
    let mut eval = |mine_cov: &mut [f64], scratch: &mut Vec<f64>| -> f64 {
        cover_window(&mut outer, inner.as_mut(), win, mine_cov, scratch);
        let w = coverage.width;
        let mut s = 0.0;
        for y in y0..y1 {
            let row_cov = &coverage.data[y * w + x0..y * w + x1];
            let row_off = (y - y0) * ww;
            for dx in 0..ww {
                let mine = mine_cov[row_off + dx];
                let other = others[row_off + dx] as f64;
                let d = mine.max(other) - row_cov[dx] as f64;
                s += d * d;
            }
        }
        s
    };
    if n <= 256 {
        let mut buf = [0.0f64; 256];
        eval(&mut buf[..n], &mut scratch)
    } else if n <= 4096 {
        let mut buf = [0.0f64; 4096];
        eval(&mut buf[..n], &mut scratch)
    } else {
        let mut buf = vec![0.0f64; n];
        eval(&mut buf, &mut scratch)
    }
}

/// Whether `path` expanded by `hw + 1.0` px can overlap pixel window `win`.
fn path_overlaps_window(path: &[Point], hw: f64, win: Window) -> bool {
    let (mut lox, mut loy, mut hix, mut hiy) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in path {
        lox = lox.min(p.x);
        loy = loy.min(p.y);
        hix = hix.max(p.x);
        hiy = hiy.max(p.y);
    }
    let pad = hw + 1.0;
    !(hix + pad < win.x0 as f64
        || lox - pad > win.x1 as f64
        || hiy + pad < win.y0 as f64
        || loy - pad > win.y1 as f64)
}

/// Coverage every stroke except `skip` puts on a window: row-major over the window, the
/// maximum of their exact coverages at each pixel.
pub(crate) fn others_cover(strokes: &[Stroke], skip: usize, win: Window) -> Vec<f32> {
    let Window { x0, y0, x1, y1 } = win;
    let ww = x1.saturating_sub(x0);
    let wh = y1.saturating_sub(y0);
    let mut out = vec![0.0f32; ww * wh];
    if ww == 0 || wh == 0 {
        return out;
    }
    let mut cov = vec![0.0f64; ww * wh];
    let mut scratch = Vec::new();
    for (k, st) in strokes.iter().enumerate() {
        if k == skip || st.path.is_empty() {
            continue;
        }
        let hw = st.width * 0.5;
        if !path_overlaps_window(&st.path, hw, win) {
            continue;
        }
        let (mut outer, mut inner) = offset_outline(&st.path, st.closed, hw);
        if outer.len() < 3 {
            continue;
        }
        cover_window(&mut outer, inner.as_mut(), win, &mut cov, &mut scratch);
        for (dst, &c) in out.iter_mut().zip(cov.iter()) {
            *dst = dst.max(c as f32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_point_seg_distance() {
        let a = Point::new(0.0, 0.0);
        let b = Point::new(10.0, 0.0);
        let p = Point::new(5.0, 3.0);
        let (d, q) = point_seg(p, a, b);
        assert!((d - 3.0).abs() < 1e-12);
        assert!((q.x - 5.0).abs() < 1e-12 && (q.y - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_offset_outline_open_stroke() {
        let path = vec![Point::new(0.0, 0.0), Point::new(10.0, 0.0)];
        let (outer, inner) = offset_outline(&path, false, 1.0);
        assert!(inner.is_none());
        assert!(outer.len() >= 4);
    }

    fn ref_others(strokes: &[Stroke], skip: usize, win: Window) -> Vec<f32> {
        let ww = win.x1 - win.x0;
        let mut out = Vec::with_capacity(ww * (win.y1 - win.y0));
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let polys: Vec<_> = strokes
            .iter()
            .enumerate()
            .filter(|&(k, s)| k != skip && !s.path.is_empty())
            .map(|(_, s)| offset_outline(&s.path, s.closed, s.width * 0.5))
            .filter(|(o, _)| o.len() >= 3)
            .collect();
        for y in win.y0..win.y1 {
            for x in win.x0..win.x1 {
                let mut m = 0.0f32;
                for (outer, inner) in &polys {
                    let c = outline_cover(
                        outer,
                        inner.as_ref(),
                        x as f64 - 0.5,
                        y as f64 - 0.5,
                        &mut a,
                        &mut b,
                    );
                    m = m.max(c as f32);
                }
                out.push(m);
            }
        }
        out
    }

    fn ref_cost(
        cov: &CoverageField,
        others: &[f32],
        path: &[Point],
        closed: bool,
        hw: f64,
        win: Window,
    ) -> f64 {
        let (outer, inner) = offset_outline(path, closed, hw);
        if outer.len() < 3 {
            return f64::INFINITY;
        }
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let ww = win.x1 - win.x0;
        let mut s = 0.0;
        for y in win.y0..win.y1 {
            for x in win.x0..win.x1 {
                let mine = outline_cover(
                    &outer,
                    inner.as_ref(),
                    x as f64 - 0.5,
                    y as f64 - 0.5,
                    &mut a,
                    &mut b,
                );
                let other = others[(y - win.y0) * ww + (x - win.x0)] as f64;
                let d = mine.max(other) - cov.data[y * cov.width + x] as f64;
                s += d * d;
            }
        }
        s
    }

    fn sample_strokes() -> Vec<Stroke> {
        let make = |path: Vec<Point>, closed: bool, width: f64| Stroke {
            sigma: vec![0.05; path.len()],
            path,
            width,
            width_sigma: 0.05,
            closed,
            label: 1,
        };
        vec![
            make(
                vec![
                    Point::new(2.3, 3.7),
                    Point::new(14.8, 6.2),
                    Point::new(21.1, 17.4),
                ],
                false,
                3.1,
            ),
            make(
                vec![
                    Point::new(6.0, 5.5),
                    Point::new(16.5, 5.5),
                    Point::new(16.5, 16.5),
                    Point::new(6.0, 16.5),
                ],
                true,
                2.6,
            ),
            make(
                vec![Point::new(50.0, 50.0), Point::new(60.0, 60.0)],
                false,
                2.0,
            ),
            make(
                vec![Point::new(-0.2, 0.4), Point::new(4.5, 2.2)],
                false,
                1.8,
            ),
        ]
    }

    #[test]
    fn batched_coverage_matches_per_pixel_reference() {
        let strokes = sample_strokes();

        let (w, h) = (32usize, 28usize);
        let win = Window {
            x0: 0,
            y0: 0,
            x1: 24,
            y1: 22,
        };
        let full_others = ref_others(
            &strokes,
            usize::MAX,
            Window {
                x0: 0,
                y0: 0,
                x1: w,
                y1: h,
            },
        );
        let cov = CoverageField {
            width: w,
            height: h,
            data: full_others,
            sigma_alpha: 0.01,
            sigma_model: 0.05,
            fg: [0.0; 3],
            bg: [1.0; 3],
            saturation: 1.0,
        };

        let mut max_cov_diff = 0.0f64;
        for skip in 0..strokes.len() {
            let got = others_cover(&strokes, skip, win);
            let want = ref_others(&strokes, skip, win);
            assert_eq!(got.len(), want.len());
            for (g, wt) in got.iter().zip(want.iter()) {
                assert!((g - wt).abs() <= 1e-6, "got={g} want={wt}");
            }

            let st = &strokes[skip];
            let (mut o1, mut i1) = offset_outline(&st.path, st.closed, st.width * 0.5);
            let mut got_f64 = vec![0.0; (win.x1 - win.x0) * (win.y1 - win.y0)];
            let mut scratch = Vec::new();
            cover_window(&mut o1, i1.as_mut(), win, &mut got_f64, &mut scratch);
            let (o2, i2) = offset_outline(&st.path, st.closed, st.width * 0.5);
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let ww = win.x1 - win.x0;
            for y in win.y0..win.y1 {
                for x in win.x0..win.x1 {
                    let wt = outline_cover(
                        &o2,
                        i2.as_ref(),
                        x as f64 - 0.5,
                        y as f64 - 0.5,
                        &mut a,
                        &mut b,
                    );
                    let d = (got_f64[(y - win.y0) * ww + (x - win.x0)] - wt).abs();
                    max_cov_diff = max_cov_diff.max(d);
                }
            }

            let c_got = stroke_cost(&cov, &got, &st.path, st.closed, st.width * 0.5, win);
            let c_want = ref_cost(&cov, &want, &st.path, st.closed, st.width * 0.5, win);
            assert!(
                (c_got - c_want).abs() < 1e-10,
                "c_got={c_got} c_want={c_want}"
            );
        }
        assert!(max_cov_diff < 1e-11, "max_cov_diff={max_cov_diff}");
    }
}
