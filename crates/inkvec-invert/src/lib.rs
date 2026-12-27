//! Turns what a raster measured of an outline back into the simplest drawing that has it.
//!
//! (Work in progress: built beside `inkvec-fit`, which stays.)

pub mod arc;
pub mod cells;
pub mod curve;
pub mod hang;
mod meet;
pub mod piece;
pub mod price;
pub mod search;
pub mod solve;

use cells::Cells;
pub use cells::Reading;
use hang::{hang, Crossing, Held, Lay};
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};
use meet::{axis, turn as turn_by};
use price::Kind;
use search::{cheapest, Chain, Close, Joint};
use solve::Whole;
pub use solve::{Hold, Loose};

pub use price::Prices;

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

/// How often an outline may be searched again on finer cells.
const ROUNDS: usize = 1;

/// An outline as the picture measured it.
#[derive(Clone, Copy, Debug)]
pub struct Outline<'a> {
    /// A polygon whose area in every pixel it passes through is the picture's.
    pub points: &'a [Point],
    /// The doubt of the area around each of its points where nothing was read, px².
    pub sigma: &'a [f64],
    /// What the picture says of it beyond the polygon.
    pub readings: &'a [Reading],
    /// Whether it closes on itself.
    pub closed: bool,
    /// How far off the two ends of an open one may be, px, by coordinate; a coordinate that is
    /// off by nothing stays.
    pub ends: [[f64; 2]; 2],
}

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

/// The simplest drawing that has the areas of an outline.
///
/// The search runs on [merged](Cells::merged) cells, on which no drawing pays more than on all of
/// them: what it finds is a lower bound. The drawing is then solved on all the cells, and what it
/// pays there is an upper bound. Where the two differ, `merging_loses` (`Invert/Merge.lean`) says
/// which merged cells hide the difference; they are cut again and the search is repeated.
pub fn draw(outline: &Outline, prices: &Prices) -> Option<Drawn> {
    let &Outline {
        points,
        sigma,
        readings,
        closed,
        ends,
    } = outline;
    let cells = Cells::new(points, sigma, readings, closed);
    if cells.n < if closed { FEWEST } else { 1 } {
        return None;
    }
    let mut kept = cells.merged();
    if std::env::var("NOMERGE").is_ok() {
        kept = (0..if closed { cells.n } else { cells.n + 1 }).collect();
    }
    let rounds = std::env::var("ROUNDS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(ROUNDS);
    let mut best: Option<Drawn> = None;
    let mut least = 0.0f64;
    let held = [(points[0], ends[0]), (points[points.len() - 1], ends[1])]
        .map(|(at, doubt)| Held { at, doubt });
    let doubt = ends.iter().flatten().fold(0.0, |a: f64, &b| a.max(b));
    for _ in 0..rounds {
        let few = cells.only(&kept);
        let old = |i: usize| kept[i % kept.len()] + cells.n * (i / kept.len());
        let (chain, mut lay) = if closed {
            ring(&few, prices)?
        } else {
            let chain = cheapest(&few, 0, few.n, prices, Close::Held(doubt.max(STILL)))?;
            let lay = Lay {
                first: 0,
                last: few.n,
                closed,
                corner: false,
                ends: Some(held),
            };
            (chain, lay)
        };
        lay.first = old(lay.first);
        lay.last = lay.first + cells.n;
        let bound = chain.cost;
        least = least.max(bound);
        // The merged cells two pieces meet in: they are run on into them as they are at the end,
        // which goes for a pixel or so.
        let mut more: Vec<usize> = chain
            .pieces
            .iter()
            .filter(|p| matches!(p.joint, Joint::Inside | Joint::Corner) && p.a > 0)
            .map(|p| p.a - 1)
            .chain(closed.then_some(chain.pieces[chain.pieces.len() - 1].b))
            .flat_map(|j| old(j) + 1..old(j + 1))
            .map(|c| c % cells.n)
            .collect();
        let Some((whole, cost, paid)) = finish(&cells, &few, chain, old, &lay, prices) else {
            break;
        };
        let gap = cost - bound;
        let off = paid.off;
        if best.as_ref().is_none_or(|b| cost < b.drawing.cost) {
            best = Some(Drawn {
                drawing: Drawing {
                    cost,
                    ..written(&whole)
                },
                bound,
                ends: paid.ends,
                cells: Cells::none(closed),
                lay,
                whole,
                crossings: paid.crossings,
            });
        }
        let near = std::env::var("NEARLY")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(NATURAL);
        if gap < near {
            break;
        }
        more.extend(hidden(&cells, &kept, &off, lay.first, NATURAL));
        if more.is_empty() {
            break;
        }
        kept.extend(more);
        kept.sort_unstable();
        kept.dedup();
    }
    if let Some(b) = &mut best {
        b.cells = cells;
        b.bound = least.min(b.drawing.cost);
    }
    best
}

/// The doubt of an end that stays where it is, px: the pieces are fitted without knowing of it.
const STILL: f64 = 0.03;

/// The cuts to take back because the merged cells around them hide what a drawing pays there:
/// where its error is spread over the cells of a group more unevenly than chance would. The worst
/// come first, until what is still hidden is no more than `enough`.
fn hidden(cells: &Cells, kept: &[usize], off: &[f64], first: usize, enough: f64) -> Vec<usize> {
    let lap = cells.n;
    let at = |i: usize| off[(i + lap - first % lap) % lap];
    let doubt = |i: usize| cells.doubt2[i + 1] - cells.doubt2[i];
    let to = |g: usize| kept.get(g + 1).copied().unwrap_or(lap);
    // How noisy the areas really are, as a share of their claimed variance. Noise differs from
    // one cell to the next, and a drawing that is wrong does so little by little.
    let (mut sum, mut count) = (0.0, 0.0);
    for (g, &from) in kept.iter().enumerate() {
        for i in from..to(g).saturating_sub(1) {
            let z = at(i + 1) / doubt(i + 1).sqrt() - at(i) / doubt(i).sqrt();
            sum += (0.5 * z * z).min(4.0);
            count += 1.0;
        }
    }
    let noise = (sum / f64::max(count, 1.0)).min(1.0);
    // What each group hides, and the cut that tells its two sides apart best.
    let mut groups: Vec<(f64, usize)> = Vec::new();
    for (g, &from) in kept.iter().enumerate() {
        let to = to(g);
        if to < from + 2 {
            continue;
        }
        let (mut all, mut sum, mut square) = (0.0, 0.0, 0.0);
        for i in from..to {
            all += doubt(i);
            sum += at(i);
            square += at(i).powi(2) / doubt(i);
        }
        let lost = 0.5 * (square - sum * sum / all);
        let more = lost - 0.5 * noise * (to - from - 1) as f64;
        let (mut a, mut d) = (0.0, 0.0);
        let best = (from..to - 1)
            .map(|i| {
                a += at(i);
                d += doubt(i);
                let apart = a / d - (sum - a) / (all - d);
                (apart * apart * d * (all - d), i + 1)
            })
            .max_by(|p, q| p.0.total_cmp(&q.0));
        if let Some((_, c)) = best.filter(|_| more > 0.0) {
            groups.push((more, c));
        }
    }
    groups.sort_by(|p, q| q.0.total_cmp(&p.0));
    let mut left: f64 = groups.iter().map(|g| g.0).sum();
    let mut out = Vec::new();
    for (more, c) in groups {
        if left <= enough {
            break;
        }
        left -= more;
        out.extend([c - 1, c, c + 1]);
    }
    out.retain(|&c| c < if cells.closed { lap } else { lap + 1 });
    out
}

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

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Solve all the joints of a chain together, on all the cells. `old` tells which cut of `cells`
/// each cut of the chain's is. Returns the drawing, what it costs, and what it pays for the areas.
fn finish(
    cells: &Cells,
    few: &Cells,
    mut chain: Chain,
    old: impl Fn(usize) -> usize,
    lay: &Lay,
    prices: &Prices,
) -> Option<(Whole, f64, solve::Paid)> {
    // The cut each joint is at, among the cells it was found on.
    let mut at: Vec<usize> = chain.pieces.iter().map(|p| p.a).collect();
    at.push(at[0]);
    for p in &mut chain.pieces {
        (p.a, p.b) = (old(p.a), old(p.b));
    }
    if std::env::var("INV").is_ok() {
        eprintln!(
            "search says {:.1}, closing {:.2}, from cut {} corner {}",
            chain.cost, chain.end.apart, lay.first, lay.corner
        );
        for p in &chain.pieces {
            eprintln!(
                "  {:?} {:?}{} {}..{} {:.2},{:.2} -> {:.2},{:.2}",
                p.kind,
                p.joint,
                if p.level { " level" } else { "" },
                p.a,
                p.b,
                p.shape[0].x,
                p.shape[0].y,
                p.shape[3].x,
                p.shape[3].y
            );
        }
    }
    let (found, crossings) = hang(cells, &chain.pieces, |j, bend| few.off(at[j], bend), lay);
    let mut whole = Whole::new(&found, cells, lay);
    let begun = whole.clone();
    let mut paid = solve::settle(&mut whole, cells, lay, &crossings)?;
    if let Some(n) = std::env::var("TRIES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        let first = paid.cost;
        if first + prices.of(&whole.shapes(), lay.closed) > chain.cost + 10.0 {
            let mut seed = 7u64;
            for i in 0..n {
                let far = [0.05, 0.15, 0.4, 1.0][i as usize % 4];
                let mut w = begun.shaken(far, &mut seed);
                if let Some(p) = solve::settle(&mut w, cells, lay, &crossings) {
                    if p.cost < paid.cost {
                        (whole, paid) = (w, p);
                    }
                }
            }
            let _g = LOCK.lock();
            println!(
                "T {:.1} {:.1} {:.1} at {:.2},{:.2}",
                chain.cost,
                first + prices.of(&whole.shapes(), lay.closed),
                paid.cost + prices.of(&whole.shapes(), lay.closed),
                cells.cuts[0].at.x,
                cells.cuts[0].at.y
            );
        }
    }
    let shapes = whole.shapes();
    if std::env::var("INV").is_ok() {
        eprintln!(
            " solved: prices {:.1} areas {:.1}",
            prices.of(&shapes, lay.closed),
            paid.cost
        );
        for p in &shapes {
            eprintln!(
                "  {:?} smooth {} level {} {:.2?} -> {:.2?}",
                p.0,
                p.1,
                p.2,
                (p.3[0].x, p.3[0].y),
                (p.3[3].x, p.3[3].y)
            );
        }
    }
    if std::env::var("INVX").is_ok() {
        let _g = LOCK.lock();
        let n = found.len();
        let d = |i: usize| cells.doubt2[i + 1] - cells.doubt2[i];
        let _ = &d;
        let sum = |a: usize, b: usize| -> f64 {
            (a..b)
                .map(|i| {
                    let k = (i + cells.n - lay.first) % cells.n;
                    let k = if cells.closed { k } else { i - lay.first };
                    paid.each[k]
                })
                .sum()
        };
        for k in 0..n {
            let (p, q) = (&found[(k + n - 1) % n], &found[k]);
            let l = q.shape[0].dist(q.shape[3]);
            println!("X piece {:?} cells {} long {:.1} turn {:.2} level {} claimed {:.2} real {:.2} at {:.1},{:.1}", q.kind, q.b.saturating_sub(q.a), l, piece::turns(&q.shape), q.level, q.paid[0], if q.b > q.a { sum(q.a, q.b) } else { 0.0 }, q.shape[0].x, q.shape[0].y);
            if k > 0 || lay.closed {
                let lap = if q.a < p.b { cells.n } else { 0 };
                let joint = if k == 0 {
                    if lay.corner {
                        Joint::Corner
                    } else {
                        Joint::Inside
                    }
                } else {
                    q.joint
                };
                let claimed = if k == 0 { chain.end.apart } else { q.paid[1] };
                println!("X joint {:?} {:?}-{:?} level {} cells {} claimed {:.2} real {:.2} at {:.1},{:.1}", joint, p.kind, q.kind, q.level, q.a + lap - p.b, claimed, sum(p.b, q.a + lap), q.shape[0].x, q.shape[0].y);
            }
        }
        let _ = solve::cost_again(&whole, cells, lay, &paid.crossings);
        solve::TOLD.with(|t| {
            for (n, c) in t.borrow().iter() {
                println!("Y {n} {c:.3}");
            }
        });
        println!(
            "X other claimed 0 real {:.2}",
            paid.cost - sum(lay.first, lay.last)
        );
        println!(
            "X end claimed {:.2} real {:.2} at {:.2},{:.2}",
            chain.cost,
            prices.of(&shapes, lay.closed) + paid.cost,
            cells.cuts[0].at.x,
            cells.cuts[0].at.y
        );
    }
    let cost = prices.of(&shapes, lay.closed) + paid.cost;
    Some((whole, cost, paid))
}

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
        let outline = Outline {
            points: &p,
            sigma: &vec![doubt; p.len()],
            readings: &[],
            closed: true,
            ends: [[0.0; 2]; 2],
        };
        draw(&outline, &Prices::default())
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
