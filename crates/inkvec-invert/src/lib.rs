//! Turns what a raster measured of an outline back into the simplest drawing that has it.
//!
//! A pixel holds the area that a shape covers in it, blurred by nothing and sampled nowhere: a
//! raster is the drawing's areas, one to a pixel, and noise. Infinitely many drawings have those
//! areas. The one wanted is the one that an artist is likeliest to have drawn, so every piece has
//! a price, the negative logarithm of how often artists draw such a piece ([`Prices`]), and every
//! area that is off costs what noise of that size is unlikely by. The cheapest of all drawings
//! costs no more than the artist's own (`Invert/Zone.lean`).
//!
//! * [`cells`] cuts an outline where it passes from pixel to pixel: one area to a cell.
//! * [`noise`] asks the outlines how noisy those are.
//! * [`search`] finds the cheapest chain of lines, arcs and cubics by dynamic programming. The
//!   joints are anywhere in the pixels, not at measured points, and calm stretches count as one
//!   cell. That it gives up no chain that could be the cheapest is `Invert/Search.lean`.
//! * [`solve`] moves all the joints of the chain together until its areas fit best.
//!
//! `inkvec-fit` does the same task from points along the outline, and stays beside it.

pub mod arc;
pub mod cells;
pub mod curve;
pub mod hang;
mod meet;
pub mod noise;
pub mod piece;
pub mod price;
pub mod search;
pub mod solve;

pub use cells::{Cells, Reading};
use hang::{hang, Crossing, Held, Lay};
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};
use meet::{axis, turn as turn_by};
use price::Kind;
pub use price::Prices;
use search::{cheapest, Chain, Close};
use solve::Whole;
pub use solve::{Hold, Loose};

/// One piece of a drawing, from where the last one ends.
#[derive(Clone, Copy, Debug)]
pub enum Segment {
    /// A straight line to this point.
    Line(Point),
    /// An arc of a circle: half its turn, radians, to the left if positive, and its end.
    Arc(f64, Point),
    /// The two handles and the end of a cubic.
    Cubic(Point, Point, Point),
}

/// An outline drawn again.
#[derive(Clone, Debug)]
pub struct Drawing {
    /// Where it starts.
    pub start: Point,
    /// Its pieces.
    pub segments: Vec<Segment>,
    /// What it costs: its pieces, and the areas it gets wrong, in nats.
    pub cost: f64,
}

/// The fewest cells an outline must have to be drawn from its areas.
const FEWEST: usize = 6;

/// An outline drawn again, that can still have its ends moved.
#[derive(Clone, Debug)]
pub struct Drawn {
    /// The drawing.
    pub drawing: Drawing,
    /// What the simplest drawing costs at least: the best one on cells merged so that no drawing
    /// pays more on them.
    pub bound: f64,
    /// The two ends of an open outline.
    pub ends: Option<[Loose; 2]>,
    cells: Cells,
    lay: Lay,
    whole: Whole,
    crossings: Vec<Crossing>,
}

impl Drawn {
    /// The same pieces with their two ends held.
    pub fn hold(mut self, ends: [Hold; 2]) -> Drawing {
        let mut whole = self.whole.clone();
        match solve::hold(&mut whole, &self.cells, &self.lay, ends, self.crossings) {
            Some(_) => Drawing {
                cost: self.drawing.cost,
                ..written(&whole)
            },
            None => {
                self.drawing.start = ends[0].at.unwrap_or(self.drawing.start);
                if let (Some(s), Some(at)) = (self.drawing.segments.last_mut(), ends[1].at) {
                    match s {
                        Segment::Line(p) | Segment::Arc(_, p) | Segment::Cubic(_, _, p) => *p = at,
                    }
                }
                self.drawing
            }
        }
    }
}

/// The pieces of a drawing that has been solved.
fn written(whole: &Whole) -> Drawing {
    let shapes = whole.shapes();
    let segments = shapes
        .iter()
        .map(|&(kind, _, _, p)| match kind {
            Kind::Line => Segment::Line(p[3]),
            Kind::Round => Segment::Arc(0.5 * piece::turns(&p), p[3]),
            Kind::Cubic => Segment::Cubic(p[1], p[2], p[3]),
        })
        .collect();
    Drawing {
        start: shapes[0].3[0],
        segments,
        cost: 0.0,
    }
}

/// The simplest drawing that has the areas of an outline, or nothing if it has too few of them.
/// `ends` is how far off the two ends of an open one may be, px, by coordinate; a coordinate that
/// is off by nothing stays.
///
/// The search runs on [merged](Cells::merged) cells, on which no drawing pays more than on all of
/// them: what it finds is a lower bound. The drawing is then solved on all the cells, and what it
/// pays there is an upper bound.
pub fn draw(cells: Cells, ends: [[f64; 2]; 2], prices: &Prices) -> Option<Drawn> {
    let closed = cells.closed;
    if cells.n < if closed { FEWEST } else { 1 } {
        return None;
    }
    let kept = cells.merged();
    let few = cells.only(&kept);
    let old = |i: usize| kept[i % kept.len()] + cells.n * (i / kept.len());
    let (mut chain, mut lay) = if closed {
        ring(&few, prices)?
    } else {
        let doubt = ends.iter().flatten().fold(STILL, |a, &b| a.max(b));
        let chain = cheapest(&few, 0, few.n, prices, Close::Held(doubt))?;
        let held = [(0, ends[0]), (cells.n, ends[1])].map(|(cut, doubt)| Held {
            at: cells.cuts[cut].at,
            doubt,
        });
        let lay = Lay {
            first: 0,
            last: few.n,
            closed,
            corner: false,
            ends: Some(held),
        };
        (chain, lay)
    };
    // The cut each joint is at, among the merged cells it was found on; all else is on all cells.
    let mut at: Vec<usize> = chain.pieces.iter().map(|p| p.a).collect();
    at.push(at[0]);
    for p in &mut chain.pieces {
        (p.a, p.b) = (old(p.a), old(p.b));
    }
    lay.first = old(lay.first);
    lay.last = lay.first + cells.n;
    let (found, crossings) = hang(&cells, &chain.pieces, |j, bend| few.off(at[j], bend), &lay);
    let mut whole = Whole::new(&found, &cells, &lay);
    let paid = solve::settle(&mut whole, &cells, &lay, &crossings)?;
    let cost = prices.of(&whole.shapes(), closed) + paid.cost;
    Some(Drawn {
        drawing: Drawing {
            cost,
            ..written(&whole)
        },
        bound: chain.cost.min(cost),
        ends: paid.ends,
        cells,
        lay,
        whole,
        crossings: paid.crossings,
    })
}

/// The doubt of an end that stays where it is, px: the pieces are fitted without knowing of it.
const STILL: f64 = 0.03;

/// A closed outline: opened where it is safe to, searched, and opened again at a joint of what was
/// found if the first opening was not one.
fn ring(cells: &Cells, prices: &Prices) -> Option<(Chain, Lay)> {
    let n = cells.n;
    let around = |first: usize, corner: bool| {
        let last = first + n - 1;
        let chain = cheapest(cells, first, last, prices, Close::Round(corner))?;
        let lay = Lay {
            first,
            last: first + n,
            closed: true,
            corner: !chain.end.joint.is_smooth(),
            ends: None,
        };
        Some((chain, lay))
    };
    let (first, clear) = opening(cells);
    let Some((chain, lay)) = around(first, clear) else {
        return around((first + n / 2) % n, false);
    };
    if clear && lay.corner && chain.end.apart < NATURAL {
        return Some((chain, lay));
    }
    // The sharpest corner found, or failing that a joint along an axis, or any, as far from the
    // opening as may be.
    let p = &chain.pieces;
    let turned = |k: usize| {
        let (h, g) = (p[k - 1].shape, p[k].shape);
        let (h, g) = (h[3] - h[2], g[1] - g[0]);
        -h.dot(g) / (h.norm() * g.norm()).max(1e-12)
    };
    let joint = (1..p.len())
        .filter(|&k| !p[k].joint.is_smooth() && p[k].b >= p[k].a && p[k - 1].b < p[k].a)
        .max_by(|&a, &b| turned(a).total_cmp(&turned(b)))
        .or_else(|| {
            (1..p.len())
                .filter(|&k| p[k].joint.is_smooth())
                .min_by_key(|&k| {
                    let level = p[k].level || p[k - 1].kind.is_line() && p[k - 1].level;
                    (!level, (2 * (p[k].a - first)).abs_diff(n))
                })
        });
    let again = joint.and_then(|k| around(p[k].a % n, !p[k].joint.is_smooth()));
    match again {
        Some(a) if a.0.cost <= chain.cost => Some(a),
        _ => Some((chain, lay)),
    }
}

/// How far the ends may be from meeting at the first opening for that to be taken for a joint,
/// nats.
const NATURAL: f64 = 1.0;

/// Where to open a closed outline: in the cell of its clearest corner, if it has one, or where a
/// curve passes the direction of an axis, which is where artists join their curves. Returns the
/// cut after that cell, and whether it is a corner.
fn opening(cells: &Cells) -> (usize, bool) {
    let n = cells.n;
    let at = |i: usize| cells.cuts[i].at;
    let turn = |a: Vec2, b: Vec2| a.cross(b).det_atan2(a.dot(b)).abs();
    let mut best = (CLEAR, 0);
    for j in 2..n + 2 {
        let before = [at(j - 1) - at(j - 2), at(j) - at(j - 1)];
        let after = [at(j + 2) - at(j + 1), at(j + 3) - at(j + 2)];
        let whole = turn(at(j) - at(j - 2), at(j + 3) - at(j + 1));
        // What it would turn there if it only went on bending as it does on either side.
        let bend = |v: [Vec2; 2]| 2.0 * turn(v[0], v[1]) / (v[0].norm() + v[1].norm());
        let long =
            at(j).dist(at(j + 1)) + 0.5 * (at(j).dist(at(j - 2)) + at(j + 3).dist(at(j + 1)));
        let clear = whole - bend(before).max(bend(after)) * long;
        if clear > best.0 {
            best = (clear, j);
        }
    }
    if best.0 > CLEAR {
        return ((best.1 + 1) % n, true);
    }
    // The cell that turns most, for how long it is, among those that turn past an axis.
    let along = |i: usize| {
        let d = cells.cuts[i].along;
        d.y.det_atan2(d.x)
    };
    let passes = |i: usize| {
        let (p, q) = (along(i), along(i + 1));
        let whole = turn_by(p, q);
        let far = turn_by(p, axis(p + 0.5 * whole)) / whole;
        let bend = whole.abs() / at(i).dist(at(i + 1));
        if whole.abs() > 1e-3 && (-0.05..1.05).contains(&far) {
            1.0 + bend
        } else {
            bend.min(1.0)
        }
    };
    let best = (0..n)
        .max_by(|&i, &j| passes(i).total_cmp(&passes(j)))
        .unwrap_or(0);
    ((best + 1) % n, false)
}

/// The least turn, over what the outline turns on either side of it, of a corner clear enough to
/// open a closed outline at, radians.
const CLEAR: f64 = 0.7;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve::Poly;

    /// The outline of a drawing, as a picture with no error would measure it.
    fn outline(pieces: &[[Point; 4]]) -> Vec<Point> {
        let mut out = Vec::new();
        for p in pieces {
            let poly = Poly::cubic(p);
            let n = 2_000;
            out.extend((0..n).map(|i| poly.at(i as f64 / n as f64)));
        }
        out
    }

    fn line(a: (f64, f64), b: (f64, f64)) -> [Point; 4] {
        let m = |u: f64| Point::new(a.0 + (b.0 - a.0) * u, a.1 + (b.1 - a.1) * u);
        [m(0.0), m(1.0 / 3.0), m(2.0 / 3.0), m(1.0)]
    }

    fn polygon(corners: &[(f64, f64)]) -> Vec<[Point; 4]> {
        (0..corners.len())
            .map(|i| line(corners[i], corners[(i + 1) % corners.len()]))
            .collect()
    }

    fn drawn(pieces: &[[Point; 4]], doubt: f64) -> Drawing {
        let p = outline(pieces);
        let cells = Cells::new(&p, &vec![doubt; p.len()], &[], true);
        draw(cells, [[0.0; 2]; 2], &Prices::default())
            .expect("a drawing")
            .drawing
    }

    #[test]
    fn a_polygon_comes_back_as_its_corners() {
        let corners = [(3.3, 4.1), (31.7, 9.6), (24.2, 30.9), (8.8, 27.4)];
        let d = drawn(&polygon(&corners), 0.006);
        assert_eq!(d.segments.len(), 4);
        for s in &d.segments {
            let Segment::Line(p) = s else { panic!("{s:?}") };
            let near = corners
                .iter()
                .map(|c| p.dist(Point::new(c.0, c.1)))
                .fold(f64::INFINITY, f64::min);
            assert!(near < 0.01, "{near}");
        }
    }

    #[test]
    fn a_rounded_square_comes_back_as_eight_pieces() {
        let (a, b, r) = (5.2, 30.4, 5.0);
        let k = r * 0.5523;
        let arc = |c: (f64, f64), u: (f64, f64), v: (f64, f64)| {
            // From c + r u to c + r v.
            let at = |s: f64, t: f64| Point::new(c.0 + s * u.0 + t * v.0, c.1 + s * u.1 + t * v.1);
            [at(r, 0.0), at(r, k), at(k, r), at(0.0, r)]
        };
        let pieces = [
            line((a + r, a), (b - r, a)),
            arc((b - r, a + r), (0.0, -1.0), (1.0, 0.0)),
            line((b, a + r), (b, b - r)),
            arc((b - r, b - r), (1.0, 0.0), (0.0, 1.0)),
            line((b - r, b), (a + r, b)),
            arc((a + r, b - r), (0.0, 1.0), (-1.0, 0.0)),
            line((a, b - r), (a, a + r)),
            arc((a + r, a + r), (-1.0, 0.0), (0.0, -1.0)),
        ];
        let d = drawn(&pieces, 0.006);
        assert_eq!(d.segments.len(), 8);
    }
}
