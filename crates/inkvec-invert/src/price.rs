//! What the parts of a drawing cost: how rare each is in what artists draw.
//!
//! Many drawings leave the areas a picture holds, and the one to find is the one an artist would
//! have made. The price of a thing is the logarithm of how rare it is, in nats, so the cheapest
//! drawing is the likeliest one. Nothing here was tuned on what comes out: the numbers are counts
//! over 1,202 files by artists (180,056 pieces), at a picture 128 px across whose places are
//! known to a twentieth of a pixel. In a picture twice as large there are twice as many places
//! for a point to be, so a number costs ln 2 more there.
//!
//! What they say of how people draw:
//!
//! * more than a third of all curves are arcs of a circle, and of those of any size seven in ten
//!   are exact quarters; an arc that is all but straight is rare, a line is meant instead;
//! * two in three lines that carry on from a curve lie along an axis of the picture, and so do
//!   half of those after a corner and nearly half of the joints between curves;
//! * a curve that bends both ways, turns by more than a right angle or turns back within a pixel
//!   is rare, the more so the further it goes.

use crate::curve::Poly;
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};

/// What a piece of a drawing is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A straight line.
    Line,
    /// An arc of a circle.
    Round,
    /// Any other curve.
    Cubic,
}

impl Kind {
    /// All of them.
    pub const ALL: [Self; 3] = [Self::Line, Self::Round, Self::Cubic];

    /// Whether it is a line.
    #[inline]
    pub fn is_line(self) -> bool {
        self == Self::Line
    }
}

/// How a piece turns, as far as its price goes.
#[derive(Clone, Copy, Debug)]
pub struct Sweep {
    /// What it is.
    pub kind: Kind,
    /// How much it turns, radians.
    pub turn: f64,
    /// The doubt of that, radians.
    pub doubt: f64,
    /// How far its two ends are apart, px.
    pub chord: f64,
}

impl Sweep {
    /// The same piece turning on by `by`, which is known to within `doubt`, radians.
    pub fn on(&self, by: f64, doubt: f64) -> Self {
        if self.kind.is_line() {
            return *self;
        }
        Self {
            turn: self.turn + by,
            doubt: (self.doubt * self.doubt + doubt * doubt).sqrt(),
            ..*self
        }
    }
}

/// What the parts of a drawing cost, in nats.
#[derive(Clone, Copy, Debug)]
pub struct Prices {
    /// A line, an arc and a cubic that carry on smoothly: from a line, and from a curve.
    pub smooth: [[f64; 3]; 2],
    /// The same after a corner.
    pub corner: [[f64; 3]; 2],
    /// What a direction adds that lies along an axis, and one that does not: of a line after a
    /// corner, of a line that carries on from a curve, and where two curves run into each other.
    pub lean: [[f64; 2]; 3],
    /// How much longer than proven necessary a piece is followed: the proof takes every corner to
    /// be possible, and some are not.
    pub slack: f64,
    /// The 128th part of the picture's shorter side, px.
    pub unit: f64,
    /// The turn below which corners were asked to be drawn round ([`Prices::rounder`]), radians.
    round_below: f64,
}

/// What a corner costs more that turns by next to nothing, where gentle ones were asked to be
/// round, nats: three times what it takes to put a small arc in its place.
const GENTLE: f64 = 40.0;

impl Default for Prices {
    fn default() -> Self {
        Self::at(128.0)
    }
}

impl Prices {
    /// The prices in a picture whose shorter side is `side` px.
    pub fn at(side: f64) -> Self {
        let unit = side / 128.0;
        // What a number costs more than at 128 px.
        let more = unit.det_ln();
        // The logarithms of the shares: of what follows what, then of how long it is, how it
        // bends and in which direction it sets out. What an arc costs for its turn is counted
        // with that.
        let follows = |line: f64, round: f64, cubic: f64, out: f64| {
            [
                line + more,
                round + 5.98 + more + out,
                cubic + 6.08 + 12.81 + 5.0 * more + out,
            ]
        };
        let out = 3.26 + more;
        Self {
            smooth: [
                // Two lines in one direction are one line.
                follows(f64::INFINITY, 1.69, 2.93, 0.0),
                follows(1.91 + 6.63, 1.58, 1.06, 0.0),
            ],
            corner: [
                follows(0.52 + 6.63 + 4.25, 3.21, 2.30, out),
                follows(2.53 + 6.63 + 4.25, 3.31, 1.91, out),
            ],
            lean: [
                [-2.52, 2.92 + more],
                [-1.70 - more, 3.46],
                [-1.22 - more, 0.96],
            ],
            slack: 2.0,
            unit,
            round_below: 0.0,
        }
    }

    /// The same where a curve costs `by` times as much, and lines are drawn instead the sooner.
    pub fn with_curves(mut self, by: f64) -> Self {
        for row in self.smooth.iter_mut().chain(&mut self.corner) {
            row[Kind::Round as usize] *= by;
            row[Kind::Cubic as usize] *= by;
        }
        self
    }

    /// The same where a corner that turns by less than `angle` radians costs more, the gentler it
    /// is, so that it is drawn round wherever the areas allow it.
    pub fn rounder(self, angle: f64) -> Self {
        Self {
            round_below: angle,
            ..self
        }
    }

    /// What a corner between two directions costs more for being a gentle one.
    #[inline]
    pub fn gentle(&self, from: f64, to: f64) -> f64 {
        if self.round_below <= 0.0 {
            return 0.0;
        }
        let whole = 2.0 * std::f64::consts::PI;
        let turn = to - from;
        let turn = (turn - whole * (turn / whole).round()).abs();
        GENTLE * (1.0 - turn / self.round_below).max(0.0)
    }
}

/// Which share of the arcs whose ends are at least [`FULL`] units apart are exact quarters.
const QUARTERS: f64 = 0.72;

/// From what distance between its ends on an arc is a quarter that often, units. Below that it is
/// rarer, to the power of 0.8 of the distance.
const FULL: f64 = 4.0;

/// How rare a turn is among the arcs that are not quarters: minus the logarithm of the share of
/// them within a degree of it.
const TURNS: [(f64, f64); 18] = [
    (0.5, 4.06),
    (2.5, 4.5),
    (5.0, 4.68),
    (9.0, 4.4),
    (13.0, 4.43),
    (20.0, 4.85),
    (45.0, 4.72),
    (60.0, 4.9),
    (74.0, 5.1),
    (82.0, 4.55),
    (87.0, 4.1),
    (93.0, 5.0),
    (100.0, 5.85),
    (110.0, 5.9),
    (125.0, 6.3),
    (145.0, 7.3),
    (165.0, 10.0),
    (195.0, 12.0),
];

/// The least doubt of a turn, radians: what is closer to a right angle than that is one.
const EXACT: f64 = 2e-3;

/// How much rarer an S is than a curve that bends one way, by the smaller of the angles it makes
/// with its chord at the ends, degrees.
const BOTH_WAYS: [(f64, f64); 6] = [
    (0.0, 0.0),
    (2.5, 1.4),
    (7.5, 2.3),
    (15.0, 2.8),
    (30.0, 4.0),
    (50.0, 5.3),
];

/// How much rarer other curves are than a plain one by how much they turn, degrees.
const FAR_ROUND: [(f64, f64); 7] = [
    (91.0, 0.0),
    (96.0, 0.7),
    (105.0, 1.3),
    (122.0, 1.8),
    (142.0, 2.2),
    (157.0, 2.7),
    (190.0, 4.4),
];

/// The same by how much it turns within one unit, degrees: nothing below the first, then this
/// much for every degree.
const TIGHT: (f64, f64) = (10.0, 0.047);

/// A value read off a table, straight between its rows and beyond the last.
fn read(table: &[(f64, f64)], x: f64) -> f64 {
    if x <= table[0].0 {
        return table[0].1;
    }
    let k = table
        .iter()
        .position(|r| x < r.0)
        .unwrap_or(table.len() - 1);
    let (p, q) = (table[k - 1], table[k]);
    p.1 + (q.1 - p.1) * (x - p.0) / (q.0 - p.0)
}

/// The signed angle from one direction to another, radians.
fn angle(u: Vec2, v: Vec2) -> f64 {
    u.cross(v).det_atan2(u.dot(v))
}

impl Prices {
    /// The price of a piece after another, whatever direction it runs in.
    #[inline]
    pub fn joint(&self, before: Kind, kind: Kind, smooth: bool) -> f64 {
        let table = if smooth { &self.smooth } else { &self.corner };
        table[usize::from(!before.is_line())][kind as usize]
    }

    /// The lowest and the highest price there is of a piece joined like this.
    pub fn range(&self, kind: Kind, smooth: bool) -> (f64, f64) {
        let table = if smooth { &self.smooth } else { &self.corner };
        let (p, q) = (table[0][kind as usize], table[1][kind as usize]);
        // Of two curves the direction where they meet is priced too.
        let on = if smooth && !kind.is_line() {
            self.lean[2][0]
        } else {
            0.0
        };
        let turn = if kind == Kind::Round {
            [1.0, 4.5]
        } else {
            [0.0; 2]
        };
        (p.min(q + on) + turn[0], p.max(q) + turn[1])
    }

    /// What a piece costs for how much it turns: an arc for whether it is a quarter, or which
    /// other share of a circle, any other curve for going far round.
    pub fn swept(&self, s: &Sweep) -> f64 {
        let turn = s.turn.abs().to_degrees();
        match s.kind {
            Kind::Line => 0.0,
            Kind::Cubic => read(&FAR_ROUND, turn),
            Kind::Round => {
                let ln2 = std::f64::consts::LN_2;
                let share = QUARTERS
                    * (s.chord / (FULL * self.unit))
                        .clamp(1e-3, 1.0)
                        .det_powf(0.8);
                // To the left or to the right, and the turn as finely as a twentieth of a pixel
                // in the middle of the arc tells it.
                let fine = 45.8 / s.chord.max(1.0);
                let any = ln2 - (1.0 - share).det_ln() + read(&TURNS, turn) - fine.det_ln();
                let off = (s.turn.abs() - std::f64::consts::FRAC_PI_2) / s.doubt.max(EXACT);
                any.min(ln2 - share.det_ln() + 0.5 * off * off)
            }
        }
    }

    /// What a direction along an axis adds to that, and what any other: nothing where the piece
    /// before has set it.
    #[inline]
    pub fn lean(&self, before: Kind, kind: Kind, smooth: bool) -> Option<[f64; 2]> {
        match (before.is_line(), kind.is_line(), smooth) {
            (_, true, false) => Some(self.lean[0]),
            (false, true, true) => Some(self.lean[1]),
            (false, false, true) => Some(self.lean[2]),
            _ => None,
        }
    }

    /// What the shape of a piece adds.
    pub fn bent(&self, kind: Kind, p: &[Point; 4]) -> f64 {
        if kind.is_line() {
            return 0.0;
        }
        let chord = p[3] - p[0];
        let (a, b) = (angle(p[1] - p[0], chord), angle(chord, p[3] - p[2]));
        let whole = self.swept(&Sweep {
            kind,
            turn: a + b,
            doubt: 0.0,
            chord: chord.norm(),
        });
        if kind == Kind::Round {
            return whole;
        }
        let both = if a * b < 0.0 {
            read(&BOTH_WAYS, a.abs().min(b.abs()).to_degrees())
        } else {
            0.0
        };
        let tight = (tightest(p, self.unit).to_degrees() - TIGHT.0).max(0.0) * TIGHT.1;
        both + whole.max(tight)
    }

    /// What the pieces of a drawing cost, whatever areas they leave: for each its kind, whether
    /// it carries on smoothly, whether its direction there is held to an axis, and its shape.
    pub fn of(&self, pieces: &[(Kind, bool, bool, [Point; 4])], closed: bool) -> f64 {
        let n = pieces.len();
        (0..n)
            .map(|k| {
                let (kind, smooth, level, shape) = &pieces[k];
                // An open outline starts as if after a corner.
                let (before, smooth) = if k == 0 && !closed {
                    (Kind::Line, false)
                } else {
                    (pieces[(k + n - 1) % n].0, *smooth)
                };
                let lean = self
                    .lean(before, *kind, smooth)
                    .map_or(0.0, |l| l[usize::from(!level)]);
                let gentle = if smooth || k == 0 && !closed {
                    0.0
                } else {
                    let p = &pieces[(k + n - 1) % n].3;
                    let way = |v: Vec2| v.y.det_atan2(v.x);
                    self.gentle(way(p[3] - p[2]), way(shape[1] - shape[0]))
                };
                self.joint(before, *kind, smooth) + lean + gentle + self.bent(*kind, shape)
            })
            .sum()
    }
}

/// The most a cubic turns within a length of `reach`, radians.
fn tightest(p: &[Point; 4], reach: f64) -> f64 {
    const STEPS: usize = 16;
    let poly = Poly::cubic(p);
    let bend = |t: f64| {
        let v = poly.velocity(t);
        let a = Vec2 {
            x: 6.0 * poly.x[3] * t + 2.0 * poly.x[2],
            y: 6.0 * poly.y[3] * t + 2.0 * poly.y[2],
        };
        let s = v.dot(v);
        v.cross(a).abs() / (s * s.sqrt()).max(1e-12)
    };
    let step = 1.0 / STEPS as f64;
    let (mut most, mut at) = (0.0, 0.5);
    for i in 0..=STEPS {
        let t = i as f64 * step;
        let k = bend(t);
        if k > most {
            (most, at) = (k, t);
        }
    }
    if most * reach < TIGHT.0.to_radians() {
        return 0.0;
    }
    // Nearer to where it bends most.
    let mut width = 0.5 * step;
    for _ in 0..5 {
        for t in [at - width, at + width] {
            let k = bend(t.clamp(0.0, 1.0));
            if k > most {
                (most, at) = (k, t.clamp(0.0, 1.0));
            }
        }
        width *= 0.5;
    }
    // Half the length to either side of there, or what there is.
    let walk = |way: f64, mut left: f64| {
        let mut t = at;
        let mut sum = 0.0;
        let mut v = poly.velocity(t);
        while left > 1e-9 && (0.0..1.0).contains(&(0.5 + (t - 0.5) * way)) {
            // Short steps where it turns fast, however slow it is there.
            let next =
                (t + way * (0.25 * reach / v.norm().max(1e-9)).min(0.5 * step)).clamp(0.0, 1.0);
            let l = poly.at(t).dist(poly.at(next));
            let u = poly.velocity(next);
            let share = (left / l.max(1e-12)).min(1.0);
            sum += angle(v, u).abs() * share;
            left -= l;
            if next == t {
                break;
            }
            (t, v) = (next, u);
        }
        (sum, left.max(0.0))
    };
    let (ahead, left) = walk(1.0, 0.5 * reach);
    let (behind, left) = walk(-1.0, 0.5 * reach + left);
    // What is missing behind is made up for ahead.
    if left > 0.0 {
        walk(1.0, 0.5 * reach + left).0 + behind
    } else {
        ahead + behind
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(x: f64, y: f64) -> Point {
        Point::new(x, y)
    }

    #[test]
    fn a_plain_quarter_costs_nothing_more() {
        let k = 0.5523 * 10.0;
        let q = [p(0.0, 0.0), p(k, 0.0), p(10.0, 10.0 - k), p(10.0, 10.0)];
        assert!(Prices::default().bent(Kind::Cubic, &q) < 1e-9);
    }

    #[test]
    fn a_hairpin_and_an_s_cost_more() {
        let prices = Prices::default();
        // Out and back within half a pixel.
        let pin = [p(0.0, 0.0), p(8.0, 0.1), p(8.0, 0.4), p(0.0, 0.5)];
        assert!(
            prices.bent(Kind::Cubic, &pin) > 5.0,
            "{}",
            prices.bent(Kind::Cubic, &pin)
        );
        let s = [p(0.0, 0.0), p(10.0, 10.0), p(20.0, -10.0), p(30.0, 0.0)];
        let cost = prices.bent(Kind::Cubic, &s);
        assert!(cost > 4.0 && cost < 6.0, "{cost}");
    }

    /// The most turned within a length, of an arc, where it is that length over the radius.
    #[test]
    fn an_arc_turns_alike_everywhere() {
        for r in [2.0, 1.0, 0.8] {
            let q = crate::arc::round(p(r, 0.0), p(0.0, r), std::f64::consts::FRAC_PI_4);
            let most = tightest(&q, 1.0);
            assert!((most - 1.0 / r).abs() < 0.08 / r, "{r}: {most}");
        }
        // All there is of it, if it is shorter.
        let q = crate::arc::round(p(0.3, 0.0), p(0.0, 0.3), std::f64::consts::FRAC_PI_4);
        assert!((tightest(&q, 1.0) - std::f64::consts::FRAC_PI_2).abs() < 0.02);
    }
}
