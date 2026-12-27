//! Where the outline runs once the solve is done, and how far off each point of it may be.
//!
//! The solve leaves a polygon whose pixel areas are the picture's. The fit reads the polygon's
//! vertices as measured points of the outline, each with a doubt in pixels, and buys a piece
//! when the misfit it removes, counted in doubts, is worth its price. So two things have to be
//! right before anything is fitted: where the points are, and how far off they may be. Both
//! used to be wrong. The points stood outside every bend, and one doubt served every picture
//! (0.05 px, when the points of a clean render are good to 0.012 and those of a rough one to
//! 0.07): too coarse for the first, which came back as chains of straight pieces, and too fine
//! for the second, whose noise was drawn as detail.
//!
//! # The overhang
//!
//! A chord cuts a bend short, so a polygon with the right areas has to stand *outside* the
//! bend at its vertices. By how much is a theorem (`overhang`, in
//! `formal/InkvecTheory/InkvecTheory/Fit/Overhang.lean`): by a twelfth of the bend, for every
//! cubic outline, plus at most the zigzag no pixel can see. The polygon's own turn at a vertex
//! measures the bend, so moving the vertex inwards by a twelfth of it puts it back on the
//! outline (`overhang_undone`: exactly, for every cubic). With sides `h₁`, `h₂` and the turn
//! `θ` between them that is `θ·(h₁² + h₂²) / (12·(h₁ + h₂))`, which is `θ/12` for sides of one
//! pixel. On 110 artists' silhouettes it takes 15 to 25 % off the points' error wherever the
//! outline turns by more than 12° a point.
//!
//! A corner turns too, and there the vertex is where it belongs. What tells the two apart is
//! the neighbours: a bend turns there as well, the same way, and a corner on a vertex does not.
//! So a vertex moves by no more than the larger of its neighbours' turns explains.
//!
//! # The doubt
//!
//! A pixel is an average, so it bounds the outline from both sides. How tightly is the other
//! theorem (`envelope`, in `Fit/Envelope.lean`): the outlines that bend by at most `κ` a pixel
//! and meet every pixel to within `ε` of the colour step across them lie within `κ/8 + 2ε` of
//! their middle, and no method does better than `κ/π²` even at `ε = 0` (`no_method_below`). The
//! doubt has the same two parts, added as squares:
//!
//! * What an exact picture leaves open ([`least`]).
//! * What the picture at hand leaves unexplained, over the colour step across the outline
//!   there. It is read twice, because each reading misses what the other sees: the colour the
//!   solved boundary cannot explain in the pixels around the point ([`Seen`]), and the jitter
//!   of the points about a smooth curve ([`jitter`]), one figure for the whole picture. The
//!   solve can bend its polygon to explain a pixel that was rendered wrong; it cannot do so and
//!   stay smooth.
//!
//! Why the doubt has to be true and not merely cautious: if it is, noise buys a surplus piece
//! almost never, whatever the search tries (`noise_rarely_buys`, in `Fit/Price.lean`). Once the
//! points are off by more than 3.7 times what they claim, any surplus number pays for itself
//! (`surplus_pays_iff`), and a curve in place of a line, four numbers for the price of one,
//! from 1.9 times on.
//!
//! The theorem asks for errors that have nothing to do with each other, and neighbours' errors
//! do: the same edge crosses their pixels at nearly the same place, and a renderer bends a
//! whole arc the same wrong way. Hundreds of points then repeat one error, and it looks
//! certain. Both parts allow for that: the first grows with the picture, the second counts the
//! jitter [`DRIFT`] times.

use super::{Piece, Problem, Prov, Vars};
use crate::planar::{Edge, PlanarMap};
use inkvec_core::math::DetMath;
use inkvec_core::Point;

/// The least a point is doubted in a picture of up to [`SMALL`] px, px. The pixels of an exact
/// picture leave an outline of 10 px radius open by 0.0101 to 0.0125 px (`κ/π²` and `κ/8` at
/// `κ = 1/10`; see the module's overview). Of 0.012, 0.016 and 0.022 px the first drew closest
/// to the artists' files on 97 icons kept apart for it.
const FLOOR: f64 = 0.012;

/// The shorter side, px, of the pictures [`FLOOR`] is for.
const SMALL: f64 = 128.0;

/// The most the least doubt grows to, px: what renderers get wrong at any size. resvg draws
/// the radius of a circle 0.01 to 0.04 px off, on a picture of 128 px as on one of 512.
const RENDERED: f64 = 0.05;

/// The most a point is doubted, px: a bump half a pixel high, five doubts, is worth drawing
/// however little of the colour there is explained.
const CEILING: f64 = 0.1;

/// How many points to each side share a point's reading.
const REACH: usize = 2;

/// How much further off the points are than their jitter says. Only the part of the error that
/// neighbours do not share shows as jitter; on pictures rendered at their own size a point's
/// error has four fifths in common with its neighbour's, and half with the one 16 points on.
/// At 2 instead of 1 the drawings are as close to the artists' with 3 % fewer coordinates on
/// exact pictures, 10 % fewer on those, and 5 to 14 % fewer on resized ones.
const DRIFT: f64 = 2.0;

/// How far, px, five neighbours have to run across the pixel grid as well as along it to say
/// how finely the picture was rendered ([`tells`]).
const SLANT: f64 = 0.25;

/// The cosine of the most they may turn: 45 degrees.
const BENT: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// What the pixels a boundary point's segments cross say, each weighed by the length of
/// boundary in it. Colours run from 0 to 1.
#[derive(Clone, Copy, Default)]
struct Around {
    /// The colour the solved boundary leaves unexplained, squared, times the length.
    left: f64,
    /// The change of colour across the boundary, squared, times the length.
    step: f64,
    /// The length, px.
    len: f64,
}

/// [`Around`] for every point of every edge of the map.
pub(super) struct Seen {
    around: Vec<Vec<Around>>,
    /// The pixels the solve looked at.
    pub band: Option<super::band::Band>,
}

/// The two boundary points a piece lies between.
pub(super) fn ends(pc: &Piece) -> (u32, u32) {
    match (pc.from_prov, pc.to_prov) {
        (Prov::CrossV { a, b, .. } | Prov::CrossH { a, b, .. }, _)
        | (_, Prov::CrossV { a, b, .. } | Prov::CrossH { a, b, .. })
        | (Prov::Vertex(a), Prov::Vertex(b)) => (a, b),
    }
}

/// Look at every pixel the solved boundary cuts.
pub(super) fn look(prob: &mut Problem, vars: &Vars, pos: &[Point]) -> Seen {
    prob.active = None;
    prob.bucket_band(pos);
    let band = prob.band.take().expect("the solve set the band up");
    let mut at = vec![Around::default(); pos.len()];
    prob.visit_cut(&band, |res, pieces| {
        let left: f64 = res.iter().map(|r| r * r).sum();
        for (pc, step) in pieces {
            let len = pc.from.dist(pc.to);
            let step: f64 = step.iter().map(|d| d * d).sum();
            let (a, b) = ends(pc);
            for v in [a, b] {
                let at = &mut at[v as usize];
                at.left += len * left;
                at.step += len * step;
                at.len += len;
            }
        }
    });
    let of = |ids: &Vec<u32>| ids.iter().map(|&v| at[v as usize]).collect();
    Seen {
        around: vars.var.iter().map(of).collect(),
        band: Some(band),
    }
}

/// Whether an edge runs between two faces of the drawing, not along the picture's frame.
fn inside(e: &Edge) -> bool {
    e.left != u16::MAX && e.right != u16::MAX
}

/// The index `by` places after `m` of an edge's `n` points: round the ring on a closed edge,
/// `None` past an open one's ends.
fn along(e: &Edge, m: usize, by: isize) -> Option<usize> {
    let n = e.points.len() as isize;
    let at = m as isize + by;
    if e.closed {
        Some(at.rem_euclid(n) as usize)
    } else {
        (0..n).contains(&at).then_some(at as usize)
    }
}

/// The least a point of a picture `side` px along its shorter side is doubted, px.
///
/// It grows with the picture, because the error a renderer makes runs along an outline and more
/// points do not average it out. At 512 px a circle is drawn 0.04 px too large and out of round
/// by 0.027 px, over 1,900 points that each claimed to know better; believed to 0.012 px, 58
/// icons kept apart took 1.27 times the artists' coordinates, at 0.048 px 1.14 times, for the
/// same direction of the outline to 0.01 degrees.
fn least(side: usize) -> f64 {
    (FLOOR * (side as f64 / SMALL).max(1.0)).min(RENDERED)
}

/// Take back the overhang and give every point its doubt, `scatter` being the points' [`jitter`].
pub(super) fn settle(map: &mut PlanarMap, seen: &Seen, scatter: f64) {
    let noise = scatter * DRIFT * DRIFT;
    let least = least(map.width.min(map.height));
    let reach = REACH as isize;
    for (e, seen) in map.edges.iter_mut().zip(&seen.around) {
        if !inside(e) || seen.len() != e.points.len() {
            continue;
        }
        for m in 0..e.points.len() {
            let mut sum = Around::default();
            for q in (-reach..=reach).filter_map(|by| along(e, m, by)) {
                sum.left += seen[q].left;
                sum.step += seen[q].step;
                sum.len += seen[q].len;
            }
            if sum.step > 0.0 {
                let open = (sum.left + noise * sum.len) / sum.step;
                e.sigma[m] = (least * least + open).sqrt().min(CEILING);
            }
        }
        e.points = without_overhang(e);
    }
}

/// An edge's points moved inwards by a twelfth of the bend they stand on (see the module's
/// overview). The ends of an open edge stay.
fn without_overhang(e: &Edge) -> Vec<Point> {
    let n = e.points.len();
    if n < 5 {
        return e.points.clone();
    }
    // Per point: the turn, the sides' part in the overhang, and the way inwards.
    let bend: Vec<Option<(f64, f64, Point)>> = (0..n)
        .map(|m| {
            let (a, p, b) = (along(e, m, -1)?, m, along(e, m, 1)?);
            let (u, v) = (e.points[p] - e.points[a], e.points[b] - e.points[p]);
            let (h1, h2) = (u.x.det_hypot(u.y), v.x.det_hypot(v.y));
            if h1 < 1e-6 || h2 < 1e-6 {
                return None;
            }
            let turn = (u.x * v.y - u.y * v.x).det_atan2(u.x * v.x + u.y * v.y);
            let (x, y) = (v.x / h2 - u.x / h1, v.y / h2 - u.y / h1);
            let l = x.det_hypot(y).max(1e-9);
            let inwards = Point::new(x / l, y / l);
            Some((turn, (h1 * h1 + h2 * h2) / (h1 + h2), inwards))
        })
        .collect();
    let turn_at = |q: Option<usize>| q.and_then(|q| bend[q]).map_or(0.0, |b| b.0);
    let move_in = |m: usize| {
        let p = e.points[m];
        let Some((turn, h, inwards)) = bend[m] else {
            return p;
        };
        let next_door = |by| turn_at(along(e, m, by)) * turn.signum();
        let shared = turn.abs().min(next_door(-1).max(next_door(1)).max(0.0));
        let by = shared * h / 12.0;
        Point::new(p.x + inwards.x * by, p.y + inwards.y * by)
    };
    (0..n).map(move_in).collect()
}

/// The colour the points' scatter about a smooth curve stands for, squared, in the picture as a
/// whole: what a quadratic leaves of every five neighbours across the boundary, times the
/// change of colour there; the median over the runs that can tell ([`tells`]).
pub(super) fn jitter(map: &PlanarMap, seen: &Seen) -> f64 {
    let mut all: Vec<f64> = Vec::new();
    for (e, seen) in map.edges.iter().zip(&seen.around) {
        let n = e.points.len();
        if !inside(e) || seen.len() != n || n < 7 {
            continue;
        }
        // An open edge's ends are junctions, where several edges' points are one.
        let runs = if e.closed { 0..n } else { 1..n - 5 };
        for m in runs {
            let p: [Point; 5] = std::array::from_fn(|q| e.points[(m + q) % n]);
            let at = seen[(m + 2) % n];
            if at.len > 0.0 && tells(&p) {
                all.extend(scatter(&p).map(|left| left * at.step / at.len));
            }
        }
    }
    if all.is_empty() {
        return 0.0;
    }
    let half = all.len() / 2;
    let (_, median, _) = all.select_nth_unstable_by(half, f64::total_cmp);
    // Two degrees of freedom are left, and half of what such a mean square comes to lies below
    // ln 2 times the variance.
    *median / std::f64::consts::LN_2
}

/// Whether five neighbours say how finely the picture was rendered. An edge along the pixel grid
/// does not: every pixel on it is cut alike, and comes out alike however roughly it was sampled,
/// so a drawing of boxes looked exact and its rounded corners were believed to the last
/// hundredth of a pixel. Nor does a corner, which no quadratic follows.
fn tells(p: &[Point; 5]) -> bool {
    let (first, last) = (p[1] - p[0], p[4] - p[3]);
    let across = (p[4].x - p[0].x).abs().min((p[4].y - p[0].y).abs());
    across > SLANT && first.dot(last) > BENT * first.norm() * last.norm()
}

/// The variance of five points about their quadratic in chord length, across the chord from the
/// first to the last. `None` when they are too close together to say.
fn scatter(p: &[Point; 5]) -> Option<f64> {
    let mut s = [0.0; 5];
    for i in 1..5 {
        s[i] = s[i - 1] + p[i].dist(p[i - 1]);
    }
    let half = s[4] * 0.5;
    let (dx, dy) = (p[4].x - p[0].x, p[4].y - p[0].y);
    let chord = dx.det_hypot(dy);
    if half < 0.5 || chord < 1e-6 {
        return None;
    }
    let mut left: [f64; 5] =
        std::array::from_fn(|i| ((p[i].y - p[0].y) * dx - (p[i].x - p[0].x) * dy) / chord);
    // Take out 1, u and u², made orthonormal over the five places (Gram-Schmidt).
    let u = s.map(|v| v / half - 1.0);
    let dot = |a: &[f64; 5], b: &[f64; 5]| (0..5).map(|i| a[i] * b[i]).sum::<f64>();
    let without = |v: [f64; 5], a: &[f64; 5]| {
        let d = dot(&v, a);
        std::array::from_fn::<f64, 5, _>(|i| v[i] - d * a[i])
    };
    let mut basis: [[f64; 5]; 3] = [[1.0; 5], u, u.map(|u| u * u)];
    for q in 0..3 {
        let mut b = basis[q];
        for a in &basis[..q] {
            b = without(b, a);
        }
        let l = dot(&b, &b).sqrt();
        if l < 1e-6 {
            return None;
        }
        basis[q] = b.map(|v| v / l);
        left = without(left, &basis[q]);
    }
    Some(dot(&left, &left) / 2.0)
}

#[cfg(test)]
mod tests;
