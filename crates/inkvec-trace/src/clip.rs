//! Exact Sutherland-Hodgman polygon clipping, shoelace area, and pixel coverage.
//!
//! The exact area of a polygon inside a pixel is what a rasteriser computes, so it is the
//! coverage a traced shape will actually render with. `centerline`'s stroke solve needs
//! the same exact coverage the fitter is judged by -- a stroke scored by any other rule is
//! optimised towards a picture the emitter will not draw, which is measurably what went
//! wrong the first time. The research decoders (`decode`, `decode::ribbon`) use the
//! same routines to score candidate outlines.
//!
//! **Coordinates.** These functions take a pixel by its *lower corner*: [`clip_area`] at
//! `(x, y)` measures the unit square `[x, x+1] x [y, y+1]`, and [`coverage`] treats pixel
//! `(i, j)` of its box as `[i, i+1] x [j, j+1]` (centre `(i + 0.5, j + 0.5)`). A caller in
//! the pixel-centre convention the rest of the tracer uses passes `(x − 0.5, y − 0.5)`, as
//! `centerline::outline::outline_cover` does.

use inkvec_core::predicates::orient2d;
use inkvec_core::Point;

/// Signed area of a closed loop by the shoelace formula,
/// `A = ½ Σ_i (x_i·y_{i+1} − x_{i+1}·y_i)` with indices modulo the length. Positive for
/// a loop that is anticlockwise in y-up axes (clockwise on screen, y down); its absolute
/// value is the area of a simple polygon.
pub(crate) fn shoelace(pts: &[Point]) -> f64 {
    let n = pts.len();
    let mut s = 0.0;
    for i in 0..n {
        let (p, q) = (pts[i], pts[(i + 1) % n]);
        s += p.x * q.y - q.x * p.y;
    }
    0.5 * s
}

/// Sutherland-Hodgman against one half-plane, in place through two scratch buffers.
///
/// Writes to `dst` (cleared first) the part of the closed polygon `src` on one side of an
/// axis-aligned line: `axis` 0 is the line `x = lim`, 1 is `y = lim`; `keep_ge` keeps
/// the side where that coordinate is `>= lim`, otherwise `<= lim`. Each edge that
/// crosses the line contributes its intersection point. Clipping a simple polygon by the
/// four sides of a square in turn gives its intersection with the square (possibly with
/// zero-width slivers along the square's border, which add no area).
pub(crate) fn clip_axis(src: &[Point], dst: &mut Vec<Point>, axis: usize, lim: f64, keep_ge: bool) {
    dst.clear();
    let n = src.len();
    if n == 0 {
        return;
    }
    let val = |p: &Point| if axis == 0 { p.x } else { p.y };
    let inside = |p: &Point| {
        if keep_ge {
            val(p) >= lim
        } else {
            val(p) <= lim
        }
    };
    for i in 0..n {
        let p = src[i];
        let q = src[(i + 1) % n];
        let (ip, iq) = (inside(&p), inside(&q));
        if ip {
            dst.push(p);
        }
        if ip != iq {
            let d = val(&q) - val(&p);
            if d.abs() > 1e-12 {
                let t = (lim - val(&p)) / d;
                dst.push(Point::new(p.x + t * (q.x - p.x), p.y + t * (q.y - p.y)));
            }
        }
    }
}

/// Area of `poly` inside the unit pixel whose lower corner is (x, y).
///
/// `poly` should be a simple polygon (either orientation). Clipped against the square's
/// four sides with [`clip_axis`], using `a` and `b` as scratch, then measured with
/// [`shoelace`]. In `[0, 1]` up to rounding.
pub(crate) fn clip_area(
    poly: &[Point],
    x: f64,
    y: f64,
    a: &mut Vec<Point>,
    b: &mut Vec<Point>,
) -> f64 {
    clip_axis(poly, a, 0, x, true);
    if a.is_empty() {
        return 0.0;
    }
    clip_axis(a, b, 0, x + 1.0, false);
    if b.is_empty() {
        return 0.0;
    }
    clip_axis(b, a, 1, y, true);
    if a.is_empty() {
        return 0.0;
    }
    clip_axis(a, b, 1, y + 1.0, false);
    if b.len() < 3 {
        return 0.0;
    }
    shoelace(b).abs()
}

/// Whether `(x, y)` is inside `poly`, by the even-odd rule: count the edges a ray from the
/// point towards `+x` crosses. Points exactly on the boundary may go either way.
#[allow(dead_code)]
pub(crate) fn point_in_poly(poly: &[Point], x: f64, y: f64) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let (p, q) = (poly[i], poly[(i + 1) % n]);
        if (p.y > y) != (q.y > y) {
            let t = (y - p.y) / (q.y - p.y);
            if x < p.x + t * (q.x - p.x) {
                inside = !inside;
            }
        }
    }
    inside
}

/// A rectangle of pixel indices, clamped to the image.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bbox {
    pub(crate) x0: usize,
    pub(crate) y0: usize,
    pub(crate) x1: usize,
    pub(crate) y1: usize,
}

impl Bbox {
    /// The pixels a polygon can touch: its bounding box grown by `pad` px, rounded
    /// outwards (with one extra column and row on the high side), clamped to the `w x h`
    /// image. `None` for an empty polygon or an empty result.
    pub(crate) fn of(poly: &[Point], w: usize, h: usize, pad: f64) -> Option<Bbox> {
        if poly.is_empty() {
            return None;
        }
        let (mut lx, mut ly, mut hx, mut hy) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for p in poly {
            lx = lx.min(p.x);
            ly = ly.min(p.y);
            hx = hx.max(p.x);
            hy = hy.max(p.y);
        }
        let x0 = ((lx - pad).floor().max(0.0)) as usize;
        let y0 = ((ly - pad).floor().max(0.0)) as usize;
        let x1 = (((hx + pad).ceil() + 1.0).min(w as f64)) as usize;
        let y1 = (((hy + pad).ceil() + 1.0).min(h as f64)) as usize;
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some(Bbox { x0, y0, x1, y1 })
    }

    /// Number of pixels in the box.
    pub(crate) fn len(&self) -> usize {
        (self.x1 - self.x0) * (self.y1 - self.y0)
    }
}

/// Exact fractional coverage of `poly` over every pixel of `bb`, row-major.
///
/// Uses single-pass Vello-style scanline signed-area accumulation (`O(W*H + E)`): each
/// polygon edge is clipped to the integer row strips `[y, y+1]` and pixel columns
/// `[x, x+1]` of `bb`, accumulating signed trapezoidal area inside each touched pixel and
/// signed vertical winding deltas (`backdrop` carry across each row). A final row-wise
/// prefix sum produces the exact absolute coverage per pixel without per-pixel polygon
/// clipping or `point_in_poly` sweeps.
///
/// `out` needs at least `bb.len()` entries (`_mark` is kept for caller signature
/// compatibility and is unused). A polygon with fewer than three points covers nothing.
pub(crate) fn coverage(poly: &[Point], bb: Bbox, out: &mut [f64], _mark: &mut [bool]) {
    if bb.x1 <= bb.x0 || bb.y1 <= bb.y0 {
        return;
    }
    let bw = bb.x1 - bb.x0;
    let bh = bb.y1 - bb.y0;
    let npix = bw * bh;
    out[..npix].fill(0.0);
    if poly.len() < 3 {
        return;
    }

    let need = npix + bh;
    if need <= 256 {
        let mut buf = [0.0f64; 256];
        let (delta, backdrop) = buf[..need].split_at_mut(npix);
        accumulate_coverage(poly, bb, out, delta, backdrop);
    } else if need <= 4096 {
        let mut buf = [0.0f64; 4096];
        let (delta, backdrop) = buf[..need].split_at_mut(npix);
        accumulate_coverage(poly, bb, out, delta, backdrop);
    } else {
        let mut buf = vec![0.0f64; need];
        let (delta, backdrop) = buf.split_at_mut(npix);
        accumulate_coverage(poly, bb, out, delta, backdrop);
    }
}

/// Linear interpolation parameter `(val - a) / (b - a)` safe against `b - a` overflow.
#[inline]
fn safe_t(val: f64, a: f64, b: f64) -> f64 {
    let d = b - a;
    if d.is_finite() {
        (val - a) / d
    } else {
        (0.5 * val - 0.5 * a) / (0.5 * b - 0.5 * a)
    }
}

/// Accumulate scanline signed-area and winding deltas for `poly` over `bb` and sweep
/// each row's `backdrop` carry into final unsigned per-pixel area in `area`.
fn accumulate_coverage(
    poly: &[Point],
    bb: Bbox,
    area: &mut [f64],
    delta: &mut [f64],
    backdrop: &mut [f64],
) {
    let bw = bb.x1 - bb.x0;
    let bh = bb.y1 - bb.y0;
    let bx0 = bb.x0 as f64;
    let bx1 = bb.x1 as f64;
    let by0 = bb.y0 as f64;
    let by1 = bb.y1 as f64;

    let mut prev = poly[poly.len() - 1];
    for &curr in poly {
        let (p, q) = (prev, curr);
        prev = curr;

        if p.y == q.y
            || !p.x.is_finite()
            || !p.y.is_finite()
            || !q.x.is_finite()
            || !q.y.is_finite()
        {
            continue;
        }
        // Orient bottom-to-top (ya < yb); sign = +1 when original edge goes down (p.y > q.y).
        let (xa, ya, xb, yb, sign) = if p.y < q.y {
            (p.x, p.y, q.x, q.y, -1.0)
        } else {
            (q.x, q.y, p.x, p.y, 1.0)
        };
        if !(yb > by0 && ya < by1) {
            continue;
        }

        let dx = xb - xa;
        let iy0 = ya.floor().max(by0) as usize;
        let iy1 = yb.ceil().min(by1) as usize;
        if iy0 >= iy1 {
            continue;
        }

        let mut y_lo = ya.max(iy0 as f64);
        let mut x_lo = if ya >= iy0 as f64 {
            xa
        } else {
            xa + safe_t(y_lo, ya, yb) * dx
        };

        for iy in iy0..iy1 {
            let ry1 = (iy + 1) as f64;
            let (y_hi, x_hi) = if yb <= ry1 {
                (yb, xb)
            } else {
                (ry1, xa + safe_t(ry1, ya, yb) * dx)
            };
            if y_hi > y_lo {
                let dh = sign * (y_hi - y_lo);
                rasterize_strip_segment(
                    x_lo,
                    x_hi,
                    dh,
                    bx0,
                    bx1,
                    bb.x0,
                    bw,
                    iy - bb.y0,
                    area,
                    delta,
                    backdrop,
                );
            }
            y_lo = y_hi;
            x_lo = x_hi;
        }
    }

    for j in 0..bh {
        let row_off = j * bw;
        let mut acc = backdrop[j];
        for i in 0..bw {
            let k = row_off + i;
            area[k] = (acc + area[k]).abs();
            acc += delta[k];
        }
    }
}

/// Rasterize one straight sub-segment clipped vertically to a single unit row strip into
/// `area`, `delta`, and the row's left-entry `backdrop`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn rasterize_strip_segment(
    x0: f64,
    x1: f64,
    dh: f64,
    bx0: f64,
    bx1: f64,
    bb_x0: usize,
    bw: usize,
    row: usize,
    area: &mut [f64],
    delta: &mut [f64],
    backdrop: &mut [f64],
) {
    let (xmin, xmax) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
    if xmax <= bx0 {
        backdrop[row] += dh;
        return;
    }
    if xmin >= bx1 {
        return;
    }
    let row_off = row * bw;
    if xmin >= bx0 {
        let ix = xmin.floor() as usize;
        if xmax <= (ix + 1) as f64 {
            let k = row_off + (ix - bb_x0);
            let xm = 0.5 * (xmin + xmax);
            area[k] += dh * ((ix + 1) as f64 - xm);
            delta[k] += dh;
            return;
        }
    }

    let span_x = xmax - xmin;
    let inv_dx = if span_x.is_finite() {
        dh / span_x
    } else {
        dh / (0.5 * xmax - 0.5 * xmin)
    };
    let scale = if span_x.is_finite() { 1.0 } else { 0.5 };
    if xmin < bx0 {
        backdrop[row] += (bx0 * scale - xmin * scale) * inv_dx;
    }
    let cx0 = xmin.max(bx0);
    let cx1 = xmax.min(bx1);
    let ix0 = (cx0.floor() as usize).max(bb_x0);
    let ix1 = (cx1.ceil() as usize).min(bb_x0 + bw);
    for ix in ix0..ix1 {
        let xl = cx0.max(ix as f64);
        let xr = cx1.min((ix + 1) as f64);
        if xr <= xl {
            continue;
        }
        let sub_dh = (xr * scale - xl * scale) * inv_dx;
        let xm = 0.5 * (xl + xr);
        let k = row_off + (ix - bb_x0);
        area[k] += sub_dh * ((ix + 1) as f64 - xm);
        delta[k] += sub_dh;
    }
}

/// Whether a closed polygon is simple: no two non-adjacent edges properly cross
/// ([`seg_cross`]). Quadratic in the number of edges. Touching or overlapping edges are
/// not detected, since `seg_cross` counts only proper crossings.
pub(crate) fn simple(poly: &[Point]) -> bool {
    let n = poly.len();
    for i in 0..n {
        for j in i + 2..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            if seg_cross(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]) {
                return false;
            }
        }
    }
    true
}

/// Whether segments `ab` and `cd` properly cross: each strictly separates the other's
/// endpoints, by the signs of the robust `orient2d` predicate. Touching at an endpoint or
/// along a collinear overlap is not a crossing.
pub(crate) fn seg_cross(a: Point, b: Point, c: Point, d: Point) -> bool {
    let (d1, d2) = (orient2d(a, b, c), orient2d(a, b, d));
    let (d3, d4) = (orient2d(c, d, a), orient2d(c, d, b));
    ((d1 > 0.0) != (d2 > 0.0))
        && ((d3 > 0.0) != (d4 > 0.0))
        && d1 != 0.0
        && d2 != 0.0
        && d3 != 0.0
        && d4 != 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bb(w: usize, h: usize) -> Bbox {
        Bbox {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        }
    }

    #[test]
    fn half_pixel_is_exactly_half() {
        let quad = vec![
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(1.0, 0.5),
            Point::new(0.0, 0.5),
        ];
        let mut cov = vec![0.0; 1];
        let mut mark = vec![false; 1];
        coverage(&quad, bb(1, 1), &mut cov, &mut mark);
        assert!((cov[0] - 0.5).abs() < 1e-12, "cov: {}", cov[0]);
    }

    #[test]
    fn triangle_area_is_exact() {
        let tri = vec![
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(0.0, 1.0),
        ];
        let mut cov = vec![0.0; 1];
        let mut mark = vec![false; 1];
        coverage(&tri, bb(1, 1), &mut cov, &mut mark);
        assert!((cov[0] - 0.5).abs() < 1e-12, "cov: {}", cov[0]);
    }

    #[test]
    fn point_in_polygon_and_simple_tests() {
        let square = vec![
            Point::new(0.0, 0.0),
            Point::new(2.0, 0.0),
            Point::new(2.0, 2.0),
            Point::new(0.0, 2.0),
        ];
        assert!(point_in_poly(&square, 1.0, 1.0));
        assert!(!point_in_poly(&square, 3.0, 1.0));
        assert!(simple(&square));

        let self_intersecting = vec![
            Point::new(0.0, 0.0),
            Point::new(2.0, 2.0),
            Point::new(0.0, 2.0),
            Point::new(2.0, 0.0),
        ];
        assert!(!simple(&self_intersecting));
    }

    fn reference_coverage(poly: &[Point], bb: Bbox, out: &mut [f64]) {
        let (bw, bh) = (bb.x1 - bb.x0, bb.y1 - bb.y0);
        out[..bw * bh].fill(0.0);
        if poly.len() < 3 {
            return;
        }
        let mut a = Vec::with_capacity(poly.len() + 8);
        let mut b = Vec::with_capacity(poly.len() + 8);
        for j in 0..bh {
            for i in 0..bw {
                let (x, y) = ((bb.x0 + i) as f64, (bb.y0 + j) as f64);
                out[j * bw + i] = clip_area(poly, x, y, &mut a, &mut b);
            }
        }
    }

    fn assert_matches_ref(poly: &[Point], box_bb: Bbox, label: &str) {
        let n = box_bb.len();
        let mut got = vec![0.0; n];
        let mut want = vec![0.0; n];
        let mut mark = Vec::new();
        coverage(poly, box_bb, &mut got, &mut mark);
        reference_coverage(poly, box_bb, &mut want);
        let mut max_diff = 0.0f64;
        for k in 0..n {
            let d = (got[k] - want[k]).abs();
            max_diff = max_diff.max(d);
        }
        assert!(
            max_diff < 1e-11,
            "{label}: max_diff {max_diff:.3e} >= 1e-11"
        );
    }

    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }

        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
    }

    #[test]
    fn coverage_matches_reference_on_tricky_edge_cases() {
        let box_bb = Bbox {
            x0: 1,
            y0: 1,
            x1: 15,
            y1: 15,
        };

        // 1. Concave non-convex L-shape and U-shape, both CCW and CW.
        let concave_ccw = vec![
            Point::new(2.0, 2.0),
            Point::new(12.0, 2.0),
            Point::new(12.0, 12.0),
            Point::new(9.0, 12.0),
            Point::new(9.0, 5.0),
            Point::new(5.0, 5.0),
            Point::new(5.0, 12.0),
            Point::new(2.0, 12.0),
        ];
        assert_matches_ref(&concave_ccw, box_bb, "concave_ccw integer borders");
        let mut concave_cw = concave_ccw.clone();
        concave_cw.reverse();
        assert_matches_ref(&concave_cw, box_bb, "concave_cw integer borders");

        // 2. Polygon with hole connected via a zero-width bridge.
        let with_hole = vec![
            Point::new(2.3, 2.7),
            Point::new(13.4, 2.7),
            Point::new(13.4, 13.6),
            Point::new(2.3, 13.6),
            Point::new(2.3, 8.0),
            Point::new(5.1, 8.0),
            Point::new(5.1, 10.9),
            Point::new(10.2, 10.9),
            Point::new(10.2, 5.2),
            Point::new(5.1, 5.2),
            Point::new(5.1, 8.0),
            Point::new(2.3, 8.0),
        ];
        assert_matches_ref(&with_hole, box_bb, "hole_with_bridge");

        // 3. Edges extending outside bbox on all four sides and enclosing bbox.
        let huge = vec![
            Point::new(-50.5, -20.25),
            Point::new(40.75, -10.0),
            Point::new(35.3, 50.8),
            Point::new(-12.4, 42.1),
        ];
        assert_matches_ref(&huge, box_bb, "enclosing_outside_bbox");

        // 4. Partially overlapping outside-bbox edges (left/right/top/bottom clips).
        let partial = vec![
            Point::new(-5.2, 3.3),
            Point::new(8.7, 0.2),
            Point::new(18.9, 9.4),
            Point::new(6.1, 17.8),
        ];
        assert_matches_ref(&partial, box_bb, "partial_outside_bbox");

        // 5. Self-touching sliver and zero-area degenerate polygons.
        let collinear = vec![
            Point::new(2.2, 2.2),
            Point::new(10.4, 10.4),
            Point::new(6.3, 6.3),
        ];
        assert_matches_ref(&collinear, box_bb, "collinear_degenerate");

        let spike = vec![
            Point::new(3.0, 3.0),
            Point::new(10.0, 3.0),
            Point::new(10.0, 7.0),
            Point::new(10.0, 3.0),
            Point::new(6.5, 3.0),
        ];
        assert_matches_ref(&spike, box_bb, "zero_area_spike");

        let pinch = vec![
            Point::new(3.0, 3.0),
            Point::new(12.0, 3.0),
            Point::new(7.5, 7.0),
            Point::new(12.0, 12.0),
            Point::new(3.0, 12.0),
            Point::new(7.5, 7.0),
        ];
        assert_matches_ref(&pinch, box_bb, "self_touching_pinch");
    }

    #[test]
    fn coverage_matches_reference_on_random_polygons() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        for trial in 0..200 {
            let n = 3 + (rng.next_u64() as usize % 28);
            let cx = rng.range(4.0, 18.0);
            let cy = rng.range(4.0, 18.0);
            let mut angles: Vec<f64> = (0..n)
                .map(|_| rng.range(0.0, std::f64::consts::TAU))
                .collect();
            angles.sort_by(f64::total_cmp);
            let mut poly: Vec<Point> = angles
                .into_iter()
                .map(|a| {
                    let r = rng.range(0.2, 16.0);
                    let mut x = cx + r * a.cos();
                    let mut y = cy + r * a.sin();
                    // Periodically snap vertices to exact integers to stress border ties.
                    if rng.next_u64().is_multiple_of(5) {
                        x = x.round();
                    }
                    if rng.next_u64().is_multiple_of(5) {
                        y = y.round();
                    }
                    Point::new(x, y)
                })
                .collect();
            if trial % 2 == 1 {
                poly.reverse();
            }
            let x0 = (rng.next_u64() as usize) % 6;
            let y0 = (rng.next_u64() as usize) % 6;
            let box_bb = Bbox {
                x0,
                y0,
                x1: x0 + 18,
                y1: y0 + 18,
            };
            assert_matches_ref(&poly, box_bb, &format!("random_trial_{trial}"));
        }
    }
}
