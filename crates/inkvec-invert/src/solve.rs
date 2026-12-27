//! All the joints of a drawing at once.
//!
//! The search knows which pieces there are, which joints are smooth and what lies along an axis.
//! Here the drawing is made whole: neighbours share their joint, a smooth joint has one
//! direction, a level line one height, and every number is found together with all the others, so
//! that the areas of **all** cells are met as well as they can be, the ones with a joint inside
//! included. That is the least-squares optimum of the structure found; no joint is ever
//! intersected, snapped or averaged into place.

use crate::arc::MOST;
use crate::cells::{cross, Cells};
use crate::curve::{swept_to, Poly};
use crate::hang::{Crossing, Lay};
use crate::linear::{Factor, Row};
use crate::meet::{outside, turn};
use crate::whole::Whole;
use crate::whole::{left, scale, unit, Body, Lever, Places, X};
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};

/// How far a handle strays from the length a round arc would give it, as a share of it.
const HANDLE: f64 = 0.3;

/// The doubt of a direction nothing has been measured of, radians.
const ANY_ANGLE: f64 = 1.0;

/// The longest handle that is nothing special, by the distance between the ends of its cubic, and
/// how much longer is rare: of the artists' handles one in fifty is longer, one in two hundred
/// longer by that much. Without a limit a cubic could run out and back on itself any distance,
/// for it sweeps no area by that.
const REACH: (f64, f64) = (0.8, 0.25);

/// The largest half of a turn that an arc has where nothing asks for more, and the doubt of that,
/// radians.
const HALF: (f64, f64) = (0.5 * MOST, 0.1);

/// By how much an arc's direction may differ from its neighbour's at a smooth joint, radians: a
/// twentieth of a degree. What little pulls at it leaves far less than that.
const TANGENT: f64 = 1e-3;

/// How exactly a drawing is held to its cells and to its smooth joints.
#[derive(Clone, Copy, Debug)]
struct Grip {
    /// The doubt of every cell besides its own, px².
    area: f64,
    /// By how much an arc's direction may differ from its neighbour's at a smooth joint, radians.
    tangent: f64,
}

/// From a rough start a drawing is first held loosely, so that all of it can move at once.
const GRIPS: [Grip; 3] = [
    Grip {
        area: 0.3,
        tangent: 0.1,
    },
    Grip {
        area: 0.05,
        tangent: 0.01,
    },
    Grip {
        area: 0.0,
        tangent: TANGENT,
    },
];

/// The length below which an arc or a cubic has shrunk to nothing, px.
const GONE: f64 = 0.1;

/// The turn between two pieces that shows their joint cannot be kept smooth, radians: five times
/// what it is doubted by when that is asked.
const BENT: f64 = 0.05;

/// What a drawing pays.
#[derive(Clone, Debug)]
pub struct Paid {
    /// In all, in nats: for the areas it gets wrong and for being unlike what is expected.
    pub cost: f64,
    /// Where it passes each cut.
    pub crossings: Vec<Crossing>,
    /// The two ends of an open outline.
    pub ends: Option<[Loose; 2]>,
}

/// An end of an open outline: the direction it has there, radians, and the covariance of its `x`,
/// its `y` (px) and that direction.
#[derive(Clone, Copy, Debug)]
pub struct Loose {
    /// The direction.
    pub angle: f64,
    /// The covariance.
    pub spread: [[f64; 3]; 3],
}

/// What an end of an open outline is held to: a place, and a direction, radians.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hold {
    /// The place.
    pub at: Option<Point>,
    /// The direction.
    pub along: Option<f64>,
}

/// How exactly an end keeps to the direction it is held to, radians.
const HELD: f64 = 1e-4;

/// Solve a drawing against the cells it lies on. `crossings` is a guess of where it passes each
/// cut from `lay.first` to `lay.last`.
pub fn settle(whole: &mut Whole, cells: &Cells, lay: &Lay, crossings: &[Crossing]) -> Option<Paid> {
    let mut crossings = whole.on_parts(crossings);
    let all = (lay.first, lay.last);
    for grip in &GRIPS[..2] {
        crossings = descend(whole, cells, all, crossings, grip)?.crossings;
    }
    loop {
        // A piece that has shrunk to nothing has no direction, and only keeps its neighbours
        // apart. Some do so only once the drawing is held to its areas exactly.
        while let Some((less, there)) = whole
            .vanished(GONE)
            .and_then(|k| whole.without(k, &crossings))
        {
            *whole = less;
            crossings = descend(whole, cells, all, there, &GRIPS[1])?.crossings;
        }
        if whole.let_go(BENT) {
            crossings = descend(whole, cells, all, crossings, &GRIPS[1])?.crossings;
        }
        let paid = descend(whole, cells, all, crossings, &GRIPS[2])?;
        let more = whole.vanished(GONE);
        if more.is_none_or(|k| whole.without(k, &paid.crossings).is_none()) {
            return Some(paid);
        }
        crossings = paid.crossings;
    }
}

/// Solve a drawing again with its two ends held.
pub fn hold(
    whole: &mut Whole,
    cells: &Cells,
    lay: &Lay,
    ends: [Hold; 2],
    crossings: Vec<Crossing>,
) -> Option<Paid> {
    let last = whole.nodes.len() - 1;
    for (j, hold) in [(0, ends[0]), (last, ends[1])] {
        let n = &mut whole.nodes[j];
        n.along = hold.along;
        if let Some(at) = hold.at {
            (n.at, n.home, n.fixed) = (at, at, [true; 2]);
        }
    }
    whole.keep_level();
    descend(whole, cells, (lay.first, lay.last), crossings, &GRIPS[2])
}

/// The most steps of one descent.
const STEPS: usize = 25;

/// The gain below which a step is the last, nats.
const ENOUGH: f64 = 0.005;

/// Levenberg's and Marquardt's method: steps of least squares, shorter where those fail.
fn descend(
    whole: &mut Whole,
    cells: &Cells,
    (first, last): (usize, usize),
    mut crossings: Vec<Crossing>,
    grip: &Grip,
) -> Option<Paid> {
    let mut damp = 1e-4;
    let (mut cost, mut rows, mut places) =
        equations(whole, cells, first, last, &mut crossings, grip)?;
    for _ in 0..STEPS {
        let mut better = None;
        for _ in 0..6 {
            let Some(factor) = Factor::new(&rows, places.count, damp) else {
                damp *= 10.0;
                continue;
            };
            let step = factor.step(&rows);
            let big = whole.largest(&places, &step);
            let trial = whole.moved(&places, &step, (1.0 / big).min(1.0));
            let mut there = crossings.clone();
            if let Some(e) = equations(&trial, cells, first, last, &mut there, grip) {
                if e.0 <= cost {
                    better = Some((trial, there, e));
                    damp = (damp * 0.2).max(1e-9);
                    break;
                }
            }
            damp = (damp * 8.0).max(1e-6);
        }
        let Some((trial, there, e)) = better else {
            break;
        };
        let gain = cost - e.0;
        *whole = trial;
        crossings = there;
        (cost, rows, places) = e;
        if gain < ENOUGH {
            break;
        }
    }
    Some(paid(whole, cost, &rows, &places, crossings))
}

fn paid(whole: &Whole, cost: f64, rows: &[Row], places: &Places, crossings: Vec<Crossing>) -> Paid {
    let ends = (!whole.closed).then(|| {
        let last = whole.nodes.len() - 1;
        let factor = Factor::new(rows, places.count, 0.0);
        [(0, 0), (last, last - 1)].map(|(j, k)| {
            let (angle, turns) = whole.heads(k, j > 0, places);
            let [x, y] = places.at[j].map(|i| i.map_or(vec![], |i| vec![(i, 1.0)]));
            let spread = factor.as_ref().map(|f| f.spread([x, y, turns]));
            Loose {
                angle,
                spread: spread.unwrap_or([[0.0; 3]; 3]),
            }
        })
    });
    Paid {
        cost,
        crossings,
        ends,
    }
}

type Equations = (f64, Vec<Row>, Places);

fn equations(
    whole: &Whole,
    cells: &Cells,
    first: usize,
    last: usize,
    crossings: &mut [Crossing],
    grip: &Grip,
) -> Option<Equations> {
    let places = whole.places();
    let mut shapes = Vec::with_capacity(2 * whole.pieces.len());
    // How far from round the arc each belongs to may be.
    let mut out_of_round = Vec::with_capacity(2 * whole.pieces.len());
    for (k, piece) in whole.pieces.iter().enumerate() {
        shapes.extend(whole.parts(k, &places));
        out_of_round.resize(
            shapes.len(),
            match piece {
                Body::Round(_, _, bulge) => *bulge,
                _ => 0.0,
            },
        );
    }
    let n = shapes.len();
    let polys: Vec<Poly> = shapes.iter().map(|s| Poly::cubic(&s.0)).collect();
    let swept: Vec<[f64; 5]> = polys.iter().map(Poly::swept).collect();
    for (i, x) in crossings.iter_mut().enumerate() {
        *x = locate(&polys, cells, first + i, *x, whole.closed)?;
    }
    let mut rows = Vec::with_capacity(last - first + 4 * n);
    let mut cost = 0.0;
    for i in first..last {
        let ((k0, t0), (k1, t1)) = (crossings[i - first], crossings[i + 1 - first]);
        let (p, q) = (polys[k0].at(t0), polys[k1].at(t1));
        let mut area = 0.5 * (cross(cells.cuts[i].at, p) + cross(q, cells.cuts[i + 1].at))
            - cells.area(i, i + 1);
        let mut of: Vec<(usize, f64)> = Vec::with_capacity(16);
        let mut part = |k: usize, from: f64, to: f64, way: f64| {
            area += way * (swept_to(&swept[k], to) - swept_to(&swept[k], from));
            let (a, b) = (polys[k].answers(from), polys[k].answers(to));
            for j in 0..4 {
                let f = Vec2 {
                    x: way * (b[j].x - a[j].x),
                    y: way * (b[j].y - a[j].y),
                };
                for &(u, v) in &shapes[k].1[j] {
                    let w = f.dot(v);
                    match of.iter_mut().find(|x| x.0 == u) {
                        Some(x) => x.1 += w,
                        None => of.push((u, w)),
                    }
                }
            }
        };
        // From one crossing to the next, the short way round: at a sharp tip that can be
        // backwards.
        let ahead = if whole.closed {
            ((k1 + n - k0) % n) as f64 + t1 - t0
        } else {
            k1 as f64 - k0 as f64 + t1 - t0
        };
        let back = whole.closed && ahead > 0.5 * n as f64 || ahead < 0.0;
        let (from, to, way) = if back {
            ((k1, t1), (k0, t0), -1.0)
        } else {
            ((k0, t0), (k1, t1), 1.0)
        };
        if from.0 == to.0 && from.1 <= to.1 {
            part(from.0, from.1, to.1, way);
        } else {
            part(from.0, from.1, 1.0, way);
            let mut k = (from.0 + 1) % n;
            let mut turns = 0;
            while k != to.0 {
                part(k, 0.0, 1.0, way);
                k = (k + 1) % n;
                turns += 1;
                if turns > 6 {
                    return None;
                }
            }
            part(to.0, 0.0, to.1, way);
        }
        let out = out_of_round[k0].max(out_of_round[k1]);
        let long = cells.cuts[i].at.dist(cells.cuts[i + 1].at);
        let doubt2 =
            cells.doubt2[i + 1] - cells.doubt2[i] + (out * long).powi(2) + grip.area * grip.area;
        let weight = 1.0 / doubt2;
        cost += 0.5 * weight * area * area;
        rows.push(Row {
            of,
            off: area,
            weight,
        });
    }
    for row in joins(whole, &places, grip) {
        cost += 0.5 * row.weight * row.off * row.off;
        rows.push(row);
    }
    expected(whole, &places, &shapes, &mut rows, &mut cost);
    Some((cost, rows, places))
}

/// The arcs that have to run on into their neighbours, and an open outline's ends into what lies
/// beyond them: one equation for each.
fn joins(whole: &Whole, places: &Places, grip: &Grip) -> Vec<Row> {
    let mut rows = Vec::new();
    for (k, piece) in whole.pieces.iter().enumerate() {
        if !matches!(piece, Body::Round(..)) {
            continue;
        }
        for (j, end) in [(k, false), (whole.next(k), true)] {
            if !whole.nodes[j].smooth || whole.leader(j) == Some((k, end)) {
                continue;
            }
            // Turned from where its neighbour runs, and how that answers to each.
            let (d, by) = whole.direction(j, places);
            let (v, mut of) = whole.runs(k, end, places);
            let n = left(v);
            of.extend(by.into_iter().map(|(i, u)| (i, scale(u, -1.0))));
            rows.push(Row {
                of: of.into_iter().map(|(i, v)| (i, n.dot(v))).collect(),
                off: turn(d.y.det_atan2(d.x), v.y.det_atan2(v.x)),
                weight: 1.0 / (grip.tangent * grip.tangent),
            });
        }
    }
    for (j, n) in whole.nodes.iter().enumerate() {
        if let Some(to) = n.along {
            let end = j > 0;
            let (angle, of) = whole.heads(if end { j - 1 } else { j }, end, places);
            rows.push(Row {
                of,
                off: turn(to, angle),
                weight: 1.0 / (HELD * HELD),
            });
        }
    }
    rows
}

/// What a drawing has to keep to besides the areas and its [joins]: where no cell says, handles as
/// of round arcs, moderate turns and joints that stay.
fn expected(
    whole: &Whole,
    places: &Places,
    shapes: &[([Point; 4], [Lever; 4])],
    rows: &mut Vec<Row>,
    cost: &mut f64,
) {
    let mut take = |of: Lever, along: Vec2, off: f64, weight: f64| {
        let mut row: Vec<(usize, f64)> = Vec::with_capacity(of.len());
        for (u, v) in of {
            let w = along.dot(v);
            match row.iter_mut().find(|x| x.0 == u) {
                Some(x) => x.1 += w,
                None => row.push((u, w)),
            }
        }
        *cost += 0.5 * weight * off * off;
        rows.push(Row {
            of: row,
            off,
            weight,
        });
    };
    for (k, first) in whole.firsts().into_iter().enumerate() {
        let (p, lever) = &shapes[first];
        match whole.pieces[k] {
            Body::Line(_) => continue,
            Body::Round(half, home, _) => {
                if let Some(i) = places.own[k][0] {
                    take(vec![(i, X)], X, half - home, 1.0 / (ANY_ANGLE * ANY_ANGLE));
                    let over = half.abs() - HALF.0;
                    if over > 0.0 {
                        let over = over * half.signum();
                        take(vec![(i, X)], X, over, 1.0 / (HALF.1 * HALF.1));
                    }
                }
                continue;
            }
            Body::Cubic(_) => {}
        }
        let (e, c) = unit(p[3] - p[0]);
        for (h, near, end) in [(p[1] - p[0], 0, 1), (p[3] - p[2], 2, 3)] {
            let l = h.norm().max(1e-6);
            let along = Vec2 {
                x: 1.5 * (h.x / l + e.x) / (c * HANDLE),
                y: 1.5 * (h.y / l + e.y) / (c * HANDLE),
            };
            // Of a handle that is next to nothing the direction does not matter.
            let across = (10.0 * l / c).min(1.0) / ANY_ANGLE;
            let off = scale(left(h), across / (l * l));
            let angle = turn(e.y.det_atan2(e.x), h.y.det_atan2(h.x));
            let far = scale(h, 1.0 / (l * c * REACH.1));
            for (d, r) in [
                (along, (1.5 * (l + h.dot(e)) / c - 1.0) / HANDLE),
                (off, angle * across),
                (far, (l / c - REACH.0).max(0.0) / REACH.1),
            ] {
                if r == 0.0 {
                    continue;
                }
                let mut of = Lever::new();
                for (point, s) in [(end, 1.0), (near, -1.0)] {
                    of.extend(lever[point].iter().map(|&(u, v)| (u, scale(v, s))));
                }
                take(of, d, r, 1.0);
            }
        }
    }
    for (j, n) in whole.nodes.iter().enumerate() {
        let d = n.at - n.home;
        for ((i, d), range) in places.at[j].into_iter().zip([d.x, d.y]).zip(n.range) {
            if let Some(i) = i {
                take(vec![(i, X)], X, d, 1.0 / (range * range).max(1e-12));
            }
        }
        let Some((b, past)) = &n.pixels else { continue };
        let d = outside(b, n.at);
        for (i, d) in places.at[j].into_iter().zip([d.x, d.y]) {
            if let Some(i) = i.filter(|_| d != 0.0) {
                take(vec![(i, X)], X, d, 1.0 / (past * past));
            }
        }
    }
}

/// Where the drawing passes a cut, looked for from a guess: on that piece or, near a joint, on the
/// neighbour, whichever passes closer. A drawing that turns back or ends before the cut, and passes
/// the line it lies on only elsewhere, is taken to pass it where it comes closest.
fn locate(
    polys: &[Poly],
    cells: &Cells,
    i: usize,
    guess: Crossing,
    closed: bool,
) -> Option<Crossing> {
    let cut = &cells.cuts[i];
    let n = polys.len();
    let off = |x: Crossing| polys[x.0].at(x.1).dist(cut.at);
    let on = |k: usize, t: f64| {
        polys[k]
            .meet(cut, t)
            .filter(|u| (0.0..=1.0).contains(u))
            .map(|u| (k, u))
    };
    let (k, t) = guess;
    let here = on(k, t);
    if let Some(x) = here {
        let end = if x.1 < 0.5 { 0.0 } else { 1.0 };
        if off(x) < NEAR && polys[k].at(end).dist(cut.at) > 3.0 {
            return Some(x);
        }
    }
    let before = (closed || k > 0).then(|| (k + n - 1) % n);
    let after = (closed || k + 1 < n).then(|| (k + 1) % n);
    let nearest = |x: Crossing, y: Crossing| if off(y) < off(x) { y } else { x };
    let passed = [
        here,
        before.and_then(|k| on(k, 1.0)),
        after.and_then(|k| on(k, 0.0)),
    ];
    let passed = passed.into_iter().flatten().reduce(nearest);
    if passed.is_some_and(|x| off(x) < NEAR) {
        return passed;
    }
    let steps = 16;
    let closest = [Some(k), before, after]
        .into_iter()
        .flatten()
        .flat_map(|k| (0..=steps).map(move |s| (k, f64::from(s) / f64::from(steps))))
        .reduce(nearest)?;
    let closest = (closest.0, polys[closest.0].closest(cut.at, closest.1));
    let far = off(closest);
    passed
        .filter(|&x| off(x) <= 2.0 * far + NEAR)
        .or(Some(closest))
        .filter(|&x| off(x) < ASTRAY)
}

/// How near to a cut a crossing has to be for no other to be looked for, px.
const NEAR: f64 = 0.3;

/// How far from the outline a drawing may be for the two still to be held against each other, px.
const ASTRAY: f64 = 6.0;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arc::round;
    use crate::meet::straight;
    use crate::price::Kind;
    use crate::tests::{exact, given, line};

    /// Every equation answers to every unknown as it says it does.
    #[test]
    fn the_equations_are_the_derivatives() {
        // A level line, an arc and a cubic that carry on smoothly, a corner, a cubic between two
        // corners, a line, and an arc that comes back to the start smoothly.
        let p = |x: f64, y: f64| Point::new(x, y);
        let drawing = [
            (Kind::Line, true, true, straight(p(8.2, 5.4), p(19.7, 5.4))),
            (
                Kind::Round,
                true,
                false,
                round(p(19.7, 5.4), p(27.1, 10.2), 0.55),
            ),
            (
                Kind::Cubic,
                true,
                false,
                [p(27.1, 10.2), p(29.0, 14.0), p(31.0, 20.0), p(26.4, 24.3)],
            ),
            (
                Kind::Cubic,
                false,
                false,
                [p(26.4, 24.3), p(21.0, 22.0), p(18.0, 27.0), p(12.6, 26.1)],
            ),
            line(p(12.6, 26.1), p(4.1, 11.3)),
            (
                Kind::Round,
                false,
                false,
                round(p(4.1, 11.3), p(8.2, 5.4), 0.62),
            ),
        ];
        let cells = exact(&drawing);
        let (whole, lay, crossings) = given(&drawing, &cells);
        let at = |w: &Whole| {
            let mut there = w.on_parts(&crossings);
            equations(w, &cells, lay.first, lay.last, &mut there, &GRIPS[1]).expect("a drawing")
        };
        let (_, rows, places) = at(&whole);
        assert!(places.count > 15);
        // The areas and the joins; what is merely expected of a piece takes its chord as given.
        let held = cells.n + joins(&whole, &places, &GRIPS[1]).len();
        assert_eq!(held, cells.n + 3);
        let h = 1e-5;
        for i in 0..places.count {
            let step: Vec<f64> = (0..places.count)
                .map(|j| f64::from(u8::from(i == j)))
                .collect();
            let (ahead, behind) = (
                at(&whole.moved(&places, &step, -h)).1,
                at(&whole.moved(&places, &step, h)).1,
            );
            for (k, row) in rows.iter().enumerate().take(held) {
                let said: f64 = row.of.iter().filter(|x| x.0 == i).map(|x| x.1).sum();
                let real = (ahead[k].off - behind[k].off) / (2.0 * h);
                assert!(
                    (said - real).abs() < 1e-3 * (1.0 + real.abs()),
                    "unknown {i}, equation {k} of {}: {said} is {real}",
                    cells.n
                );
            }
        }
    }

    /// Of a joint that is said to be smooth where the outline has a corner. Held smooth it would
    /// hold the whole drawing off its areas.
    #[test]
    fn a_joint_that_cannot_be_smooth_becomes_a_corner() {
        let (a, b) = (Point::new(6.3, 8.1), Point::new(27.9, 8.1));
        let bow = |smooth| {
            [
                (Kind::Line, smooth, false, straight(a, b)),
                (Kind::Round, smooth, false, round(b, a, 0.6)),
            ]
        };
        let cells = exact(&bow(false));
        let (mut whole, lay, crossings) = given(&bow(true), &cells);
        let paid = settle(&mut whole, &cells, &lay, &crossings).expect("a drawing");
        assert!(paid.cost < 1.0, "{}", paid.cost);
        assert!(whole.nodes.iter().all(|n| !n.smooth));
    }

    /// Of an arc that the search put where a curve and a line meet in a plain corner.
    #[test]
    fn a_piece_that_shrinks_to_nothing_leaves_a_corner() {
        let (a, c, b) = (
            Point::new(5.2, 6.1),
            Point::new(30.4, 9.3),
            Point::new(17.6, 28.8),
        );
        let bow = [a, Point::new(13.0, 1.0), Point::new(22.0, 3.0), c];
        let truth = [(Kind::Cubic, false, false, bow), line(c, b), line(b, a)];
        let cells = exact(&truth);
        // The arc turns by as much as the corner, half a pixel before and after it.
        let (u, v) = (unit(c - bow[2]).0, unit(b - c).0);
        let from = Point::new(c.x - 0.5 * u.x, c.y - 0.5 * u.y);
        let to = Point::new(c.x + 0.5 * v.x, c.y + 0.5 * v.y);
        let half = 0.5 * u.cross(v).det_atan2(u.dot(v));
        let drawing = [
            (Kind::Cubic, false, false, [a, bow[1], bow[2], from]),
            (Kind::Round, true, false, round(from, to, half)),
            (Kind::Line, true, false, straight(to, b)),
            truth[2],
        ];
        let (mut whole, lay, crossings) = given(&drawing, &cells);
        let paid = settle(&mut whole, &cells, &lay, &crossings).expect("a drawing");
        assert_eq!(whole.pieces.len(), 3);
        assert!(paid.cost < 1.0, "{}", paid.cost);
        assert!(whole.nodes.iter().any(|n| n.at.dist(c) < 0.02));
    }
}
