//! Whether a renderer draws a stroke as the solve models it.

use super::*;

/// Shortest segment chord a miter-joined path may have, px.
const MITER_MIN_SEG: f64 = 0.5;

/// Cosine of the sharpest turn allowed at a miter-joined vertex (150°).
const MITER_MAX_TURN_COS: f64 = -0.866;

/// Whether a renderer strokes the model as the residual model assumes.
///
/// * **No cusps** (any join). SVG paints a stroke as the sweep of a line across the path
///   along its normal; where a segment's derivative vanishes the normal is undefined, and
///   a renderer that flattens the curve leaves the half-disc around that point unpainted
///   -- a notch the boundary residual cannot see, because the centreline still passes
///   there (simple-icons `kleinanzeigen`: a solve step turned a cubic's first handle
///   backwards, dE00 +0.13). At 33 samples of `t` on every cubic, the derivative must stay
///   at least 5% of the control polygon's length and turn by under 90° between
///   neighbouring samples.
/// * **No micro-segments or hairpins under miter joins.** A miter is drawn from the two
///   segments' end tangents; on a segment of a fraction of a pixel that reverses
///   direction the renderer draws spikes and notches the miter gauge does not model
///   (material-icons `settings`: two cubics under 0.2 px at one vertex, dE00 +0.31). So
///   every segment's chord must be at least [`MITER_MIN_SEG`] px and no vertex may turn
///   by more than 150° ([`MITER_MAX_TURN_COS`]). Round joins draw a disc at every vertex
///   whatever the tangents, and need neither.
/// * **No circular arc within [`merge::HALF_TURN_BAND_DEGREES`] of a half turn** unless it
///   is the half circle on its chord (radius at most the half-chord): there SVG's
///   rebuilt centre moves by `R/k` times any rounding of the radius (see the constant),
///   so the arc written is not the arc solved. The fitter's arcs stop at 120° and a
///   split halves them; only a merge makes one this wide.
///
/// Not from the literature: a sampled hodograph test and two drawing rules, because the
/// solve needs a cheap yes/no on every candidate step rather than an exact cusp locus.
pub(super) fn regular(model: &Model) -> bool {
    for shape in &model.shapes {
        let Shape::Path {
            start,
            segs,
            closed,
        } = shape
        else {
            continue;
        };
        if model.style.join == Join::Miter && !miter_drawable(model, *start, segs, *closed) {
            return false;
        }
        for k in 0..segs.len() {
            let (a, seg) = model.segment(*start, segs, k);
            if !conditioned(a, &seg) {
                return false;
            }
            let Segment::Cubic(c1, c2, b) = seg else {
                continue;
            };
            let q = [a, c1, c2, b];
            let l = a.dist(c1) + c1.dist(c2) + c2.dist(b);
            if l < 1e-9 {
                continue;
            }
            let mut prev: Option<Point> = None;
            for i in 0..=32 {
                let (_, d, _) = cubic_eval(&q, i as f64 / 32.0);
                if d.x.det_hypot(d.y) < 0.05 * l {
                    return false;
                }
                if prev.is_some_and(|p| p.x * d.x + p.y * d.y <= 0.0) {
                    return false;
                }
                prev = Some(d);
            }
        }
    }
    true
}

/// The arc rule of [`regular`]: false for a circular arc from `a` whose radius exceeds its
/// half-chord `L` and whose centre sits closer to the chord than `R·sin(band/2)`, i.e.
/// within [`merge::HALF_TURN_BAND_DEGREES`] of a half turn; true for anything else.
pub(super) fn conditioned(a: Point, seg: &Segment) -> bool {
    let Segment::Arc { rx, end, .. } = *seg else {
        return true;
    };
    if !seg.is_circular() {
        return true;
    }
    let l = 0.5 * a.dist(end);
    if rx <= l * (1.0 + 1e-9) {
        return true;
    }
    let k = (rx * rx - l * l).sqrt();
    k >= rx * (0.5 * merge::HALF_TURN_BAND_DEGREES.to_radians()).det_sin()
}

/// The miter rules of [`regular`] for one path: every chord at least [`MITER_MIN_SEG`]
/// px, and every vertex (including a closed path's start) turning by at most 150°.
fn miter_drawable(model: &Model, start: usize, segs: &[SegVar], closed: bool) -> bool {
    let n = segs.len();
    let mut tans = Vec::with_capacity(n);
    for k in 0..n {
        let (a, seg) = model.segment(start, segs, k);
        if a.dist(seg.end()) < MITER_MIN_SEG {
            return false;
        }
        match tangents(a, &seg) {
            Some(t) => tans.push(t),
            None => return false,
        }
    }
    let joins = if closed { n } else { n.saturating_sub(1) };
    (0..joins).all(|k| {
        let next = if k + 1 == n { 0 } else { k + 1 };
        tans[k].1.dot(tans[next].0) >= MITER_MAX_TURN_COS
    })
}

/// Whether the centrelines `lines`, joined by `join`, are drawn by a renderer as the
/// residual model assumes ([`regular`]). A hypothesis whose solved strokes are not is
/// refused ([`crate::ribbon::fit_face`]).
pub(crate) fn drawable(lines: &[Centreline], style: Style) -> bool {
    regular(&Model::new(lines, 0.0, style))
}
