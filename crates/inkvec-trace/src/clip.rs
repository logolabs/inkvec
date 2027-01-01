//! Exact Sutherland-Hodgman polygon clipping and shoelace area.
//!
//! The exact area of a polygon inside a pixel is what a rasteriser computes, so it is the
//! coverage a traced shape will actually render with. `centerline`'s stroke solve needs
//! the same exact coverage the fitter is judged by -- a stroke scored by any other rule is
//! optimised towards a picture the emitter will not draw, which is measurably what went
//! wrong the first time.
//!
//! **Coordinates.** [`clip_area`] takes a pixel by its *lower corner*: at `(x, y)` it
//! measures the unit square `[x, x+1] x [y, y+1]`. A caller in the pixel-centre convention the rest of the tracer uses passes `(x − 0.5, y − 0.5)`, as
//! `centerline::outline::outline_cover` does.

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

#[cfg(test)]
mod tests {
    use super::*;

    /// The area of `poly` inside the pixel at the origin.
    fn inside(poly: &[(f64, f64)]) -> f64 {
        let poly: Vec<Point> = poly.iter().map(|&(x, y)| Point::new(x, y)).collect();
        clip_area(&poly, 0.0, 0.0, &mut Vec::new(), &mut Vec::new())
    }

    #[test]
    fn areas_are_exact() {
        let half = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (0.0, 0.5)];
        assert!((inside(&half) - 0.5).abs() < 1e-12);
        let triangle = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)];
        assert!((inside(&triangle) - 0.5).abs() < 1e-12);
        let around = [(-3.0, -3.0), (4.0, -3.0), (4.0, 4.0), (-3.0, 4.0)];
        assert!((inside(&around) - 1.0).abs() < 1e-12);
        let beside = [(2.0, 0.0), (3.0, 0.0), (3.0, 1.0), (2.0, 1.0)];
        assert_eq!(inside(&beside), 0.0);
    }
}
