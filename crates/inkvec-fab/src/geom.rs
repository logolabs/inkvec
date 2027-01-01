//! Polygon geometry: the few boolean and offset operations fabrication needs, over
//! `i_overlay`, in millimetres.
//!
//! A [`Region`] is a set of shapes, each an outer contour followed by its holes, the outer
//! counterclockwise and the holes clockwise (the orientation `i_overlay` returns). Every
//! operation here takes regions in that form and returns them in that form, so results can
//! be fed straight back in.
//!
//! Coordinates are millimetres with y pointing down, as in the SVG the artwork came from, so
//! "counterclockwise" means counterclockwise in the mathematical y-up sense. Contours are
//! implicitly closed: the last point joins back to the first and is not repeated.

use i_overlay::core::fill_rule::FillRule;
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::float::clip::FloatClip;
use i_overlay::float::simplify::SimplifyShape;
use i_overlay::float::single::SingleFloatOverlay;
use i_overlay::mesh::float::outline::offset::OutlineOffset;
use i_overlay::mesh::float::stroke::offset::StrokeOffset;
use i_overlay::mesh::float::style::{LineCap, LineJoin, OutlineStyle, StrokeStyle};
use i_overlay::string::clip::ClipRule;
use inkvec_core::math::DetMath;

/// A point in millimetres.
pub type Pt = [f64; 2];
/// A closed contour.
pub type Contour = Vec<Pt>;
/// A shape: its outer contour, then its holes.
pub type Shape = Vec<Contour>;
/// A set of shapes.
pub type Region = Vec<Shape>;

/// How far the chords of a round join may stand off its arc, millimetres.
const ROUND_OFF_MM: f64 = 0.005;

/// The angle between the vertices of a round join of radius `r`: chords that stay within
/// [`ROUND_OFF_MM`] of the arc, `r·(1 − cos(step/2)) ≈ r·step²/8`, and no coarser than a
/// quarter of a radian.
fn round_step(r: f64) -> f64 {
    (8.0 * ROUND_OFF_MM / r.abs().max(1e-9)).sqrt().min(0.25)
}

/// The grid every result is rounded to: a power of two, so that it is exact, and about a
/// micrometre, the last digit a file is written with.
const GRID_PER_MM: f64 = 1024.0;

/// `r` with its points on the grid, and the edges and contours that leaves no length dropped.
///
/// `i_overlay` works on integers, on a grid of its own for every call, thousands of times finer
/// than anything here means. Its results handed straight back to it therefore nearly touch
/// where they should touch: shapes come apart along shared edges, and among edges a few of its
/// units long its search for crossings may never end. On one grid, what touches stays touching.
fn on_grid(r: Region) -> Region {
    let snap = |v: f64| (v * GRID_PER_MM).round() / GRID_PER_MM;
    r.into_iter()
        .filter_map(|shape| {
            let mut contours = shape.into_iter().map(|c| {
                let mut c: Contour = c.into_iter().map(|p| [snap(p[0]), snap(p[1])]).collect();
                c.dedup();
                while c.len() > 1 && c.first() == c.last() {
                    c.pop();
                }
                c
            });
            // A shape whose outline is gone is gone, whatever it had in it.
            let outline = contours.next().filter(|c| c.len() > 2)?;
            let mut kept = vec![outline];
            kept.extend(contours.filter(|c| c.len() > 2));
            Some(kept)
        })
        .collect()
}

/// Every contour of every shape, flattened into one list: the form `i_overlay` takes as a
/// subject or clip, with nonzero winding telling outers from holes.
fn all_contours(r: &Region) -> Vec<Contour> {
    r.iter().flat_map(|s| s.iter().cloned()).collect()
}

/// Normalise raw contours (any orientation, self-intersecting) under `even_odd` or nonzero.
pub fn normalise(contours: &[Contour], even_odd: bool) -> Region {
    if contours.is_empty() {
        return Vec::new();
    }
    let rule = if even_odd {
        FillRule::EvenOdd
    } else {
        FillRule::NonZero
    };
    on_grid(contours.to_vec().simplify_shape(rule))
}

/// `a` and `b` combined by `rule`.
fn overlay(a: &Region, b: &Region, rule: OverlayRule) -> Region {
    on_grid(all_contours(a).overlay(&all_contours(b), rule, FillRule::NonZero))
}

/// Everything in either region.
pub fn union(a: &Region, b: &Region) -> Region {
    match (a.is_empty(), b.is_empty()) {
        (true, true) => Vec::new(),
        (true, false) => b.clone(),
        (false, true) => a.clone(),
        _ => overlay(a, b, OverlayRule::Union),
    }
}

/// The union of many regions.
pub fn union_all<'a>(regions: impl IntoIterator<Item = &'a Region>) -> Region {
    let contours: Vec<Contour> = regions.into_iter().flat_map(all_contours).collect();
    if contours.is_empty() {
        return Vec::new();
    }
    on_grid(contours.simplify_shape(FillRule::NonZero))
}

/// What is in `a` and not in `b`.
pub fn difference(a: &Region, b: &Region) -> Region {
    if a.is_empty() || b.is_empty() {
        return a.clone();
    }
    overlay(a, b, OverlayRule::Difference)
}

/// What is in both.
pub fn intersection(a: &Region, b: &Region) -> Region {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    overlay(a, b, OverlayRule::Intersect)
}

/// Grow (`d > 0`) or shrink (`d < 0`) a region by `d` millimetres, with round joins so a
/// grown corner stays a corner's distance away and does not spike. Growing is the
/// Minkowski sum with a disc of radius `d` (morphological dilation); shrinking is erosion,
/// and parts narrower than `2|d|` vanish.
pub fn offset(r: &Region, d: f64) -> Region {
    if r.is_empty() || d == 0.0 {
        return r.clone();
    }
    let style = OutlineStyle::new(d).line_join(LineJoin::Round(round_step(d)));
    on_grid(r.outline(&style))
}

/// Morphological opening: what survives shrinking by `w / 2` and growing back. Parts and
/// necks narrower than `w` are what it removes.
pub fn opening(r: &Region, w: f64) -> Region {
    offset(&offset(r, -w / 2.0), w / 2.0)
}

/// Morphological closing: grow by `w / 2` and shrink back, which fills gaps and notches
/// narrower than `w`.
pub fn closing(r: &Region, w: f64) -> Region {
    offset(&offset(r, w / 2.0), -w / 2.0)
}

/// The outline of an open or closed polyline drawn with a round-capped pen of `width`: the
/// Minkowski sum of the path with a disc of diameter `width`, round joins and caps
/// approximated by chords. Empty for fewer than two points or a non-positive width.
pub fn stroke(path: &[Pt], width: f64, closed: bool) -> Region {
    if path.len() < 2 || width <= 0.0 {
        return Vec::new();
    }
    let step = round_step(width / 2.0);
    let style = StrokeStyle::new(width)
        .line_join(LineJoin::Round(step))
        .start_cap(LineCap::Round(step))
        .end_cap(LineCap::Round(step));
    on_grid(path.to_vec().stroke(style, closed))
}

/// The parts of a polyline inside `r`, each with whether it is still a closed loop. A line
/// wholly inside comes back as it was, not cut at its own crossings; pieces the clip
/// splits are rejoined end to end where they meet.
///
/// "Wholly inside" means the clipped pieces keep all but a millionth of the length. Otherwise
/// pieces are chained greedily: any piece with an end within 1e-6 mm of either end of the
/// current chain is appended (reversed if need be) until none is left, and every chain comes
/// back as open, since a clip that cut the line has broken any loop.
pub fn clip_line(path: &[Pt], closed: bool, r: &Region) -> Vec<(Vec<Pt>, bool)> {
    if path.len() < 2 || r.is_empty() {
        return Vec::new();
    }
    let mut string = path.to_vec();
    if closed {
        string.push(path[0]);
    }
    let length = |p: &[Pt]| -> f64 {
        p.windows(2)
            .map(|s| (s[1][0] - s[0][0]).det_hypot(s[1][1] - s[0][1]))
            .sum()
    };
    let rule = ClipRule {
        invert: false,
        boundary_included: true,
    };
    let pieces: Vec<Vec<Pt>> = string.clip_by(r, FillRule::NonZero, rule);
    let total = length(&string);
    let kept: f64 = pieces.iter().map(|p| length(p)).sum();
    if kept >= total * (1.0 - 1e-6) {
        return vec![(path.to_vec(), closed)];
    }
    // Rejoin: the clip returns pieces in no particular order or direction.
    let near = |a: Pt, b: Pt| (a[0] - b[0]).det_hypot(a[1] - b[1]) < 1e-6;
    let mut pieces: Vec<Vec<Pt>> = pieces.into_iter().filter(|p| p.len() >= 2).collect();
    let mut out = Vec::new();
    while let Some(mut cur) = pieces.pop() {
        loop {
            let end = cur[cur.len() - 1];
            let start = cur[0];
            let Some(k) = pieces.iter().position(|p| {
                near(p[0], end)
                    || near(p[p.len() - 1], end)
                    || near(p[0], start)
                    || near(p[p.len() - 1], start)
            }) else {
                break;
            };
            let mut p = pieces.swap_remove(k);
            if near(p[0], end) {
                cur.extend_from_slice(&p[1..]);
            } else if near(p[p.len() - 1], end) {
                p.reverse();
                cur.extend_from_slice(&p[1..]);
            } else if near(p[p.len() - 1], start) {
                p.extend_from_slice(&cur[1..]);
                cur = p;
            } else {
                p.reverse();
                p.extend_from_slice(&cur[1..]);
                cur = p;
            }
        }
        out.push((cur, false));
    }
    out
}

/// Signed area of a contour (positive counterclockwise in a y-up frame), by the shoelace
/// formula `A = ½ Σ_i (x_i·y_{i+1} − x_{i+1}·y_i)` with indices wrapping. `0` for fewer than
/// three points.
pub fn contour_area(c: &[Pt]) -> f64 {
    let n = c.len();
    if n < 3 {
        return 0.0;
    }
    let mut a = 0.0;
    for i in 0..n {
        let (p, q) = (c[i], c[(i + 1) % n]);
        a += p[0] * q[1] - q[0] * p[1];
    }
    0.5 * a
}

/// Area of a shape: its outer contour less its holes. Relies on the holes being wound
/// opposite to the outer, so their signed areas subtract.
pub fn shape_area(s: &Shape) -> f64 {
    s.iter().map(|c| contour_area(c)).sum::<f64>().abs()
}

/// Area of a region.
pub fn area(r: &Region) -> f64 {
    r.iter().map(shape_area).sum()
}

/// Axis-aligned bounds `[x0, y0, x1, y1]`, or `None` when empty.
pub fn bounds(r: &Region) -> Option<[f64; 4]> {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for p in r.iter().flatten().flatten() {
        b[0] = b[0].min(p[0]);
        b[1] = b[1].min(p[1]);
        b[2] = b[2].max(p[0]);
        b[3] = b[3].max(p[1]);
    }
    (b[0] <= b[2]).then_some(b)
}

/// True when `p` is inside `r` (even-odd over all its contours): a ray cast to the right of
/// `p` crosses an odd number of edges. Each edge counts when it straddles the horizontal
/// through `p` half-open (one endpoint strictly above, the other not), so a ray through a
/// vertex is counted once. A point exactly on an edge may read either way.
pub fn contains(r: &Region, p: Pt) -> bool {
    let mut inside = false;
    for c in r.iter().flatten() {
        let n = c.len();
        for i in 0..n {
            let (a, b) = (c[i], c[(i + 1) % n]);
            if (a[1] > p[1]) != (b[1] > p[1]) {
                let x = a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
                if p[0] < x {
                    inside = !inside;
                }
            }
        }
    }
    inside
}

/// An axis-aligned rectangle as a region.
pub fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Region {
    vec![vec![vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]]
}

/// The region with its holes dropped: every shape becomes its outer contour alone.
pub fn fill_holes(r: &Region) -> Region {
    let outers: Vec<Contour> = r.iter().filter_map(|s| s.first().cloned()).collect();
    normalise(&outers, false)
}

/// Every point of `r` moved by `f`. Say `flips` when `f` is a reflection: each contour is then
/// reversed as well, since a reflection turns outlines into holes.
pub fn map(r: &Region, f: impl Fn(Pt) -> Pt, flips: bool) -> Region {
    let contour = |c: &Contour| -> Contour {
        let moved = c.iter().map(|&p| f(p));
        if flips {
            moved.rev().collect()
        } else {
            moved.collect()
        }
    };
    r.iter().map(|s| s.iter().map(contour).collect()).collect()
}

/// The smallest bounds holding both.
pub fn join_bounds(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

/// The length of every contour, outlines and holes: how far a knife or a beam travels.
pub fn perimeter(r: &Region) -> f64 {
    r.iter()
        .flatten()
        .map(|c| {
            (0..c.len())
                .map(|i| {
                    let (a, b) = (c[i], c[(i + 1) % c.len()]);
                    (b[0] - a[0]).det_hypot(b[1] - a[1])
                })
                .sum::<f64>()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn booleans_and_offsets_measure_as_expected() {
        let a = rect(0.0, 0.0, 10.0, 10.0);
        let b = rect(5.0, 0.0, 15.0, 10.0);
        assert!((area(&union(&a, &b)) - 150.0).abs() < 1e-6);
        assert!((area(&intersection(&a, &b)) - 50.0).abs() < 1e-6);
        assert!((area(&difference(&a, &b)) - 50.0).abs() < 1e-6);
        // Growing a 10 mm square by 1 mm with round corners: 12x12 less the four corner
        // squares plus the four quarter-discs.
        let g = area(&offset(&a, 1.0));
        let want = 144.0 - 4.0 + std::f64::consts::PI;
        assert!((g - want).abs() < 0.2, "{g} vs {want}");
        assert!((area(&offset(&a, -1.0)) - 64.0).abs() < 1e-3);
    }

    #[test]
    fn what_touches_stays_touching() {
        // A disc cut in two along a slanted line: whatever is done to the halves, no crack
        // opens between them.
        let disc: Contour = (0..200)
            .map(|i| {
                let t = f64::from(i) / 200.0 * std::f64::consts::TAU;
                [40.0 + 31.7 * t.cos(), 40.0 + 31.7 * t.sin()]
            })
            .collect();
        let disc = normalise(&[disc], false);
        let knife = normalise(
            &[vec![[0.3, 0.7], [90.1, 71.3], [90.0, 90.0], [0.0, 90.0]]],
            false,
        );
        let (a, b) = (intersection(&disc, &knife), difference(&disc, &knife));
        let both = union(&a, &b);
        assert_eq!((both.len(), both[0].len()), (1, 1));
        assert!((area(&both) - area(&disc)).abs() < 0.01);
        assert!(intersection(&a, &b).is_empty());
    }

    #[test]
    fn opening_removes_a_thin_neck_but_keeps_the_body() {
        // A 10 mm square with a 0.4 mm wide, 10 mm long tail.
        let body = rect(0.0, 0.0, 10.0, 10.0);
        let tail = rect(10.0, 4.8, 20.0, 5.2);
        let r = union(&body, &tail);
        let o = opening(&r, 0.8);
        let b = bounds(&o).unwrap();
        assert!(b[2] < 10.5, "the tail is gone: {b:?}");
        assert!(area(&o) > 95.0, "the body stays");
    }

    #[test]
    fn a_line_is_clipped_to_the_region_and_kept_whole_when_inside() {
        let r = rect(0.0, 0.0, 10.0, 10.0);
        let inside = vec![[1.0, 1.0], [9.0, 1.0], [9.0, 9.0]];
        let out = clip_line(&inside, false, &r);
        assert_eq!(out, vec![(inside.clone(), false)], "untouched");
        let across = vec![[-5.0, 5.0], [15.0, 5.0]];
        let out = clip_line(&across, false, &r);
        assert_eq!(out.len(), 1);
        let xs: Vec<f64> = out[0].0.iter().map(|p| p[0]).collect();
        let (lo, hi) = xs
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        assert!(lo.abs() < 1e-6 && (hi - 10.0).abs() < 1e-6, "{xs:?}");
    }
}
