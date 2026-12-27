//! The cheapest chain of pieces along an outline.
//!
//! The outline is followed from cut to cut. Every way of getting to a cut that may still turn out
//! cheapest is kept: what it has cost, and in which state it gets there (where
//! it passes the cut, in which direction, how sure of both). Two pieces join in one of two ways:
//!
//! * **smoothly**, one running on into the other;
//! * **in a corner**.
//!
//! Either way it may happen anywhere inside a cell. That cell then belongs to neither piece; the
//! joint is where the two meet, and it has to leave the area the cell holds. Where two smooth
//! joints are too close for that, a smooth joint may also be at a cut: the second piece starts in
//! the state the first ends in.
//!
//! No place for a joint is ever proposed beforehand. From every cut a line, a round arc and a
//! cubic are run on cell by cell ([`crate::piece`], [`crate::arc`]) and forgotten for good as soon
//! as a corner and a fresh piece would have been as cheap; `Invert/Search.lean` proves that
//! nothing is lost by that, and `Invert/Zone.lean` that what is found costs no more than any
//! drawing with corners anywhere.
//!
//! Of the ways to a cut only the best few are kept, and what a piece has paid grows with every cell.
//! So the cubics, the dearest to fit, are tried most promising first, until what the next one had
//! paid before is more than the last way kept costs.
//!
//! People draw along the axes of the page ([`crate::price`]), so wherever a direction is free it
//! is tried as it is and turned to the nearest axis, if that is within what the cells allow.

use crate::arc::{ArcRun, MOST};
use crate::cells::Cells;
use crate::meet::{
    axis_between, cap, corner, inside, inside_level, part, upright, Meeting, Share, State, APART,
};
use crate::piece::{CubicRun, Fit, LineRun};
use crate::price::{Kind, Prices, Sweep};
use inkvec_core::Point;

/// How a piece is joined to the one before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Joint {
    /// It is the first.
    Start,
    /// It carries on in the direction the other ends in, from the cut that one ends at.
    Smooth,
    /// The same, from somewhere inside the cell between them.
    Inside,
    /// It meets the other in a corner, inside the cell between them.
    Corner,
    /// A short line joins the two inside the cell between them, a corner at either end.
    Capped,
}

impl Joint {
    /// Whether there is no corner.
    #[inline]
    pub fn is_smooth(self) -> bool {
        matches!(self, Self::Smooth | Self::Inside)
    }
}

/// One piece of the chain found.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    /// What it is.
    pub kind: Kind,
    /// How it joins the piece before.
    pub joint: Joint,
    /// Whether it is held to an axis: a line as a whole, a curve where it carries on from another.
    pub level: bool,
    /// The axis a curve is held to there, radians.
    pub axis: f64,
    /// What it pays for the areas of its own cells, and for meeting the piece before, nats.
    pub paid: [f64; 2],
    /// Its first cut.
    pub a: usize,
    /// Its last cut.
    pub b: usize,
    /// Its control points as fitted alone.
    pub shape: [Point; 4],
}

/// One way of getting to a cut.
#[derive(Clone, Copy, Debug)]
struct Arrival {
    cost: f64,
    /// Where it is now.
    at: State,
    /// Where it started, as far as the pieces since then tell: a closed outline has to come back
    /// to that.
    start: State,
    /// How that varies with where it is.
    share: Share,
    /// How the last piece has turned so far, from the joint it starts at.
    sweep: Sweep,
    /// How the piece it started with turns, and whether that was a line along an axis.
    opened: (Sweep, bool),
    kind: Kind,
    joint: Joint,
    level: bool,
    axis: f64,
    paid: [f64; 2],
    a: usize,
    /// Which arrival it came from, at `a` or, round a corner, at `a − 1`.
    from: usize,
    shape: [Point; 4],
}

/// How many ways of getting to one cut are kept.
const KEEP: usize = 4;

/// How much dearer than the cheapest a way may be and still be kept, nats: more than joints make
/// up for.
const HOPE: f64 = 8.0;

/// What an arc has to pay before a cubic from the same cut is looked for, nats: a cubic pays less,
/// but costs that much more at least.
const WAIT: f64 = 3.0;

/// The pieces still being run on from a cut.
struct Live {
    a: usize,
    line: Option<LineRun>,
    round: Option<ArcRun>,
    cubic: Cubic,
    /// What a line, an arc and a cubic from there paid when last looked at. More cells only add to
    /// that.
    paid: [f64; 3],
}

/// The cubic that starts at a cut.
enum Cubic {
    /// Not yet looked for: the arc from the same cut still pays next to nothing, and costs less.
    Waits,
    Runs(Box<CubicRun>),
    Over,
}

impl Live {
    fn new(cells: &Cells, a: usize) -> Self {
        Self {
            a,
            line: Some(LineRun::new(a)),
            round: Some(ArcRun::new(cells, a)),
            cubic: Cubic::Waits,
            paid: [0.0; 3],
        }
    }

    /// Run a piece on to cut `b`. It need not be exact if it would pay more than `enough`, and is
    /// given up if it does; one that pays more than `most` is of no use at this cut. `round` is the
    /// arc from the same cut.
    fn on(
        &mut self,
        cells: &Cells,
        kind: Kind,
        b: usize,
        (enough, most): (f64, f64),
        round: Option<&Fit>,
    ) -> Option<Fit> {
        let fit = match kind {
            Kind::Line => {
                let l = self.line.as_mut()?;
                l.grow(cells).then(|| l.fit(cells))
            }
            Kind::Round => {
                let c = self.round.as_mut()?;
                if b > self.a + 1 {
                    c.grow();
                }
                c.fit(cells)
            }
            Kind::Cubic => {
                match (&mut self.cubic, round) {
                    (Cubic::Over, _) => return None,
                    (Cubic::Runs(c), _) => c.grow(cells),
                    (Cubic::Waits, Some(f)) if f.misfit < WAIT => return None,
                    (Cubic::Waits, Some(f)) => {
                        let run = CubicRun::along(cells, self.a, b, &f.shape);
                        self.cubic = Cubic::Runs(Box::new(run));
                    }
                    (Cubic::Waits, None) => {
                        let mut c = CubicRun::new(cells, self.a);
                        (self.a + 1..b).for_each(|_| c.grow(cells));
                        self.cubic = Cubic::Runs(Box::new(c));
                    }
                }
                if self.paid[kind as usize] > enough {
                    self.cubic = Cubic::Over;
                    return None;
                }
                if self.paid[kind as usize] > most {
                    return None;
                }
                let Cubic::Runs(c) = &mut self.cubic else {
                    return None;
                };
                c.fit(cells, enough)
            }
        };
        if let Some(f) = &fit {
            self.paid[kind as usize] = f.misfit;
        }
        let dead = match &fit {
            Some(f) => f.misfit > enough,
            // A curve that cannot be held to its cells is no better on more of them.
            None => kind.is_line() || b > self.a + 3,
        };
        if dead {
            match kind {
                Kind::Line => self.line = None,
                Kind::Round => self.round = None,
                Kind::Cubic => self.cubic = Cubic::Over,
            }
            return None;
        }
        fit
    }

    fn over(&self) -> bool {
        self.line.is_none() && self.round.is_none() && matches!(self.cubic, Cubic::Over)
    }
}

/// What a chain has to do at its two ends.
#[derive(Clone, Copy, Debug)]
pub enum Close {
    /// Start and end at the first and the last point of an open outline, known to within this, px.
    Held(f64),
    /// Come back to its start, in the cell after the last: in a corner, as far as one can tell
    /// beforehand, or not.
    Round(bool),
}

/// A chain of pieces.
#[derive(Clone, Debug)]
pub struct Chain {
    /// The pieces, in order.
    pub pieces: Vec<Piece>,
    /// What it costs, in nats.
    pub cost: f64,
    /// How it comes back to its start.
    pub end: Ending,
}

/// The cheapest chain over the cells from cut `first` to cut `last`.
pub fn cheapest(
    cells: &Cells,
    first: usize,
    last: usize,
    prices: &Prices,
    close: Close,
) -> Option<Chain> {
    let mut search = Search::new(cells, first, last, prices, close);
    let mut live: Vec<Live> = Vec::new();
    for b in first + 1..=last {
        // A new piece may start at the last cut if there is a way to it.
        let a = b - 1;
        if a == first || !search.ways(a).is_empty() || !search.ways(a - 1).is_empty() {
            live.push(Live::new(cells, a));
        }
        // The cheapest way to be past this cut whatever happens: a corner in the cell before it,
        // which pays for the pixels merged there like everything else.
        let afresh = search.least(a) + cells.least(a) + prices.slack;
        let mut found = Found::default();
        // The cubics, and the least each can have paid by now.
        let mut cubics: Vec<(f64, usize, Option<Fit>)> = Vec::new();
        for (i, run) in live.iter_mut().enumerate() {
            let mut round = None;
            for kind in [Kind::Line, Kind::Round] {
                let before = search.before(run.a, kind);
                // As soon as this much is paid, a corner and a fresh piece would have done.
                let enough = afresh + prices.range(kind, false).1 - before;
                let pays = (enough, found.reach() - before);
                let Some(fit) = run.on(cells, kind, b, pays, None) else {
                    continue;
                };
                if kind == Kind::Round {
                    round = Some(fit);
                }
                if before + fit.misfit <= found.reach() {
                    found.take(search.join(run.a, b, kind, &fit));
                }
            }
            let least = search.before(run.a, Kind::Cubic) + run.paid[Kind::Cubic as usize];
            cubics.push((least, i, round));
        }
        // The most promising first. More cells only add to what one paid, so once that is more than
        // the last way that is kept, it need not be fitted again, and nor need the rest.
        cubics.sort_by(|p, q| p.0.total_cmp(&q.0));
        for (least, i, round) in cubics {
            let (run, kind) = (&mut live[i], Kind::Cubic);
            let before = least - run.paid[kind as usize];
            let enough = afresh + prices.range(kind, false).1 - before;
            let pays = (enough, found.reach() - before);
            let Some(fit) = run.on(cells, kind, b, pays, round.as_ref()) else {
                continue;
            };
            if before + fit.misfit <= found.reach() {
                found.take(search.join(run.a, b, kind, &fit));
            }
        }
        live.retain(|r| !r.over());
        search.at[b - first] = found.0;
    }
    let (cost, end, k) = search
        .ways(last)
        .iter()
        .enumerate()
        .map(|(k, x)| {
            let end = search.closing(last, x);
            (x.cost + end.cost, end, k)
        })
        .min_by(|p, q| p.0.total_cmp(&q.0))?;
    let mut pieces = search.trace(last, k)?;
    if let Some(to) = end.axis {
        (pieces[0].level, pieces[0].axis) = (true, to);
    }
    if end.joint == Joint::Capped {
        let (p, q) = (pieces[pieces.len() - 1].shape, pieces[0].shape);
        pieces.push(cap(cells, last, &p, &q)?);
    }
    Some(Chain { pieces, cost, end })
}

/// The cheapest ways found of getting to a cut, the cheapest first: at most [`KEEP`], within
/// [`HOPE`] of each other.
#[derive(Default)]
struct Found(Vec<Arrival>);

impl Found {
    /// The most another may cost to be kept.
    fn reach(&self) -> f64 {
        let near = self.0.first().map_or(f64::INFINITY, |x| x.cost + HOPE);
        self.0.get(KEEP - 1).map_or(near, |x| near.min(x.cost))
    }

    fn take(&mut self, x: Option<Arrival>) {
        let Some(x) = x.filter(|x| x.cost < self.reach()) else {
            return;
        };
        let at = self.0.partition_point(|y| y.cost <= x.cost);
        self.0.insert(at, x);
        self.0.truncate(KEEP);
        let most = self.0[0].cost + HOPE;
        self.0.retain(|y| y.cost < most);
    }
}

/// A search under way.
struct Search<'a> {
    cells: &'a Cells,
    prices: &'a Prices,
    first: usize,
    close: Close,
    /// The ways kept of getting to each cut from the first on, the cheapest first.
    at: Vec<Vec<Arrival>>,
}

/// One way of joining a piece to the chain before it.
struct Way {
    cost: f64,
    joint: Joint,
    level: bool,
    from: usize,
    meeting: Option<Meeting>,
}

impl Way {
    /// Take another way if it is cheaper.
    fn or(&mut self, cost: f64, joint: Joint, level: bool, from: usize, meeting: Option<Meeting>) {
        if cost < self.cost {
            *self = Self {
                cost,
                joint,
                level,
                from,
                meeting,
            };
        }
    }
}

/// How a fitted piece turns from its first cut to its last.
fn sweep(kind: Kind, fit: &Fit) -> Sweep {
    let c = &fit.cov;
    Sweep {
        kind,
        turn: fit.turn,
        doubt: (c[1][1] + c[4][4] - 2.0 * c[1][4]).max(0.0).sqrt(),
        chord: fit.shape[0].dist(fit.shape[3]),
    }
}

/// How a piece turns once it is run on to where it meets another, `past` its end, where it bends
/// by `bend`.
fn run_on(s: &Sweep, bend: f64, past: f64) -> Sweep {
    s.on(bend * past.clamp(-4.0, 4.0), bend * SLIP)
}

/// How far from where it seems to be two pieces may meet, px.
const SLIP: f64 = 0.3;

/// How a chain ends.
#[derive(Clone, Copy, Debug)]
pub struct Ending {
    /// What it costs, in nats.
    pub cost: f64,
    /// The part of that which comes of the last piece not quite meeting the first.
    pub apart: f64,
    /// How the last piece is joined to the first.
    pub joint: Joint,
    /// The axis along which the last runs on into the first, radians, if it is held to one.
    pub axis: Option<f64>,
}

impl<'a> Search<'a> {
    fn new(cells: &'a Cells, first: usize, last: usize, prices: &'a Prices, close: Close) -> Self {
        Self {
            cells,
            prices,
            first,
            close,
            at: vec![Vec::new(); last - first + 1],
        }
    }

    fn ways(&self, cut: usize) -> &[Arrival] {
        &self.at[cut - self.first]
    }

    /// The cheapest way to a cut.
    fn least(&self, cut: usize) -> f64 {
        self.ways(cut).first().map_or(f64::INFINITY, |x| x.cost)
    }

    /// What the first piece is charged for how it is joined, until the outline comes back to it
    /// and it is known what comes before: what is likely, for the ways that start with one kind
    /// not to be given up for those that start with another.
    fn opening(&self, kind: Kind) -> f64 {
        match self.close {
            Close::Held(_) => self.prices.joint(Kind::Line, kind, false),
            Close::Round(corner) => {
                let before = if corner { Kind::Line } else { Kind::Round };
                self.prices.joint(before, kind, !corner)
            }
        }
    }

    /// The least a piece of a kind that starts at cut `a` has paid before its cells are looked at.
    fn before(&self, a: usize, kind: Kind) -> f64 {
        if a == self.first {
            return self.opening(kind);
        }
        let smooth = self.least(a) + self.prices.range(kind, true).0;
        let corner = self.least(a - 1) + self.cells.least(a - 1) + self.prices.range(kind, false).0;
        smooth.min(corner)
    }

    /// Two corners with a short line between them, where one would do.
    fn twice(&self, before: Kind, kind: Kind) -> f64 {
        self.prices.joint(before, Kind::Line, false) + self.prices.joint(Kind::Line, kind, false)
    }

    /// The cheapest way to join a fitted piece to what comes before it.
    fn join(&self, a: usize, b: usize, kind: Kind, fit: &Fit) -> Option<Arrival> {
        let (cells, prices) = (self.cells, self.prices);
        let own = fit.misfit
            + match kind {
                Kind::Round => prices.swept(&sweep(kind, fit)),
                _ => prices.bent(kind, &fit.shape),
            };
        // A line can be turned to an axis as a whole.
        let turned = if kind.is_line() {
            let gain = prices.lean[..2]
                .iter()
                .map(|l| l[1] - l[0])
                .fold(0.0, f64::max);
            upright(cells, a, b, fit, gain)
        } else {
            None
        };
        let mut best = Way {
            cost: f64::INFINITY,
            joint: Joint::Start,
            level: false,
            from: 0,
            meeting: None,
        };
        if a == self.first {
            let held = |f: &Fit| match self.close {
                Close::Held(d) => 0.5 * f.from.place.powi(2) / (f.cov[0][0] + d * d),
                _ => 0.0,
            };
            let base = own + self.opening(kind);
            if let Some([on, off]) = prices.lean(Kind::Round, kind, false) {
                best.or(base + held(fit) + off, Joint::Start, false, 0, None);
                if let Some((f, more)) = &turned {
                    best.or(base + held(f) + more + on, Joint::Start, true, 0, None);
                }
            } else {
                best.or(base + held(fit), Joint::Start, false, 0, None);
            }
        } else {
            self.smoothly(a, kind, fit, turned.as_ref(), own, &mut best);
            if a > self.first + 1 {
                self.within(a - 1, kind, fit, turned.as_ref(), own, &mut best);
            }
        }
        if best.cost == f64::INFINITY {
            return None;
        }
        let fit = match &turned {
            Some((f, _)) if best.level && kind.is_line() => f,
            _ => fit,
        };
        let mut out = Arrival {
            cost: best.cost,
            at: State::to(fit),
            start: State::from(fit),
            share: APART,
            sweep: sweep(kind, fit),
            opened: (sweep(kind, fit), best.level),
            kind,
            joint: best.joint,
            level: best.level,
            axis: best.meeting.and_then(|m| m.axis).unwrap_or(0.0),
            paid: [fit.misfit, best.meeting.map_or(0.0, |m| m.cost)],
            a,
            from: best.from,
            shape: fit.shape,
        };
        let before = match best.joint {
            Joint::Start => {
                out.share = part(fit, 0, 3);
                return Some(out);
            }
            Joint::Smooth => &self.ways(a)[best.from],
            Joint::Inside | Joint::Corner | Joint::Capped => &self.ways(a - 1)[best.from],
        };
        out.opened = before.opened;
        match best.meeting {
            Some(m) => {
                (out.at, out.start, out.share) = m.carry(&before.start, &before.share, fit);
                out.sweep = run_on(&out.sweep, fit.from.bend, m.past[1]);
            }
            None => out.start = before.start,
        }
        Some(out)
    }

    /// Joined at cut `a`, in the direction the piece before ends in.
    fn smoothly(
        &self,
        a: usize,
        kind: Kind,
        fit: &Fit,
        turned: Option<&(Fit, f64)>,
        own: f64,
        best: &mut Way,
    ) {
        let from = State::from(fit);
        for (k, x) in self.ways(a).iter().enumerate() {
            let base = x.cost + self.prices.joint(x.kind, kind, true) + own;
            let lean = self.prices.lean(x.kind, kind, true);
            let [on, other] = lean.unwrap_or([0.0; 2]);
            if base + on >= best.cost {
                continue;
            }
            let off = self.cells.off(a, (x.at.end.bend - from.end.bend).abs());
            let free = Meeting::smooth(&x.at, &from, &APART, off);
            let least = base + free.cost + on;
            best.or(
                base + free.cost + other,
                Joint::Smooth,
                false,
                k,
                Some(free),
            );
            // Held to an axis it cannot cost less than free, but for the price.
            if lean.is_none() || least >= best.cost {
                continue;
            }
            if !kind.is_line() {
                let to = axis_between(&x.at.end, &from.end);
                if let Some(m) = Meeting::level(&x.at, &from, &APART, off, to) {
                    best.or(base + m.cost + on, Joint::Smooth, true, k, Some(m));
                }
            } else if let Some((f, more)) = turned {
                let m = Meeting::smooth(&x.at, &State::from(f), &APART, off);
                best.or(base + more + m.cost + on, Joint::Smooth, true, k, Some(m));
            }
        }
    }

    /// What two pieces cost more for how far they turn on until they meet: nothing goes round
    /// further than the most an arc may.
    fn further(&self, x: &Arrival, (own, bend): (&Sweep, f64), m: &Meeting) -> f64 {
        [(&x.sweep, x.at.end.bend, m.past[0]), (own, bend, m.past[1])]
            .into_iter()
            .map(|(s, bend, past)| {
                let on = run_on(s, bend, past);
                if s.kind == Kind::Round && on.turn.abs() > MOST {
                    return f64::INFINITY;
                }
                self.prices.swept(&on) - self.prices.swept(s)
            })
            .sum()
    }

    /// What the pixels merged into cell `j` charge two pieces that meet in it.
    fn hidden(&self, j: usize, m: &Meeting, x: &State, from: &State) -> f64 {
        self.cells
            .calm(j)
            .map_or(0.0, |calm| m.hides(calm, x, from))
    }

    /// Joined inside cell `j`, smoothly or in a corner.
    fn within(
        &self,
        j: usize,
        kind: Kind,
        fit: &Fit,
        turned: Option<&(Fit, f64)>,
        own: f64,
        best: &mut Way,
    ) {
        let turns = sweep(kind, fit);
        let own_turn = (&turns, fit.from.bend);
        for (k, x) in self.ways(j).iter().enumerate() {
            let mut take = |cost: f64, joint: Joint, level: bool, meeting: Option<Meeting>| {
                best.or(x.cost + own + cost, joint, level, k, meeting);
                best.cost - x.cost - own
            };
            let mut most = take(f64::INFINITY, Joint::Start, false, None);
            for (f, more, level) in [
                turned.map(|(f, more)| (f, *more, true)),
                Some((fit, 0.0, false)),
            ]
            .into_iter()
            .flatten()
            {
                let from = State::from(f);
                let lean = |smooth: bool| {
                    let l = self.prices.lean(x.kind, kind, smooth).unwrap_or([0.0; 2]);
                    l[usize::from(!level)] + more
                };
                let price = lean(true) + self.prices.joint(x.kind, kind, true);
                if price < most {
                    let m = inside(self.cells, (j, j + 1), &x.at, &from, &APART);
                    let more = self.further(x, own_turn, &m) + self.hidden(j, &m, &x.at, &from);
                    most = take(price + m.cost + more, Joint::Inside, level, Some(m));
                    let on = self.prices.joint(x.kind, kind, true) + self.prices.lean[2][0];
                    if !kind.is_line() && !x.kind.is_line() && on + m.cost < most {
                        let to = axis_between(&x.at.end, &from.end);
                        let cell = (j, j + 1);
                        if let Some(m) = inside_level(self.cells, cell, &x.at, &from, &APART, to) {
                            let more =
                                self.further(x, own_turn, &m) + self.hidden(j, &m, &x.at, &from);
                            most = take(on + m.cost + more, Joint::Inside, true, Some(m));
                        }
                    }
                }
                let gentle = self.prices.gentle(x.at.end.angle, from.end.angle);
                let price = lean(false) + self.prices.joint(x.kind, kind, false) + gentle;
                if price < most {
                    let (once, twice) = corner(self.cells, j, &x.at, &from);
                    let more =
                        self.further(x, own_turn, &once) + self.hidden(j, &once, &x.at, &from);
                    take(price + once.cost + more, Joint::Corner, level, Some(once));
                    let price = lean(false) + self.twice(x.kind, kind) + gentle;
                    most = take(price + twice, Joint::Capped, level, None);
                }
            }
        }
    }

    /// What it costs an arrival at the last cut to end there.
    fn closing(&self, last: usize, x: &Arrival) -> Ending {
        if let Close::Held(d) = self.close {
            let cost = 0.5 * x.at.end.place.powi(2) / (x.at.var[0][0] + d * d);
            return Ending {
                cost,
                apart: cost,
                joint: Joint::Start,
                axis: None,
            };
        }
        let (opened, level) = &x.opened;
        let (kind, level) = (opened.kind, *level);
        let more = |m: &Meeting| {
            self.further(x, (opened, x.start.end.bend), m) + self.hidden(last, m, &x.at, &x.start)
        };
        let paid = self.opening(kind);
        let mut best = Ending {
            cost: f64::INFINITY,
            apart: 0.0,
            joint: Joint::Corner,
            axis: None,
        };
        let mut take = |price: f64, apart: f64, joint: Joint, axis: Option<f64>| {
            if price - paid + apart < best.cost {
                best = Ending {
                    cost: price - paid + apart,
                    apart,
                    joint,
                    axis,
                };
            }
        };
        let (once, twice) = corner(self.cells, last, &x.at, &x.start);
        let price = |smooth: bool| self.prices.joint(x.kind, kind, smooth);
        let gentle = self.prices.gentle(x.at.end.angle, x.start.end.angle);
        take(
            price(false) + gentle + more(&once),
            once.cost,
            Joint::Corner,
            None,
        );
        take(
            self.twice(x.kind, kind) + gentle,
            twice,
            Joint::Capped,
            None,
        );
        let cell = (last, last + 1);
        let free = inside(self.cells, cell, &x.at, &x.start, &x.share);
        // The direction of a first line was priced as after a corner.
        let lean = match self.prices.lean(x.kind, kind, true) {
            Some(l) if kind.is_line() => {
                l[usize::from(!level)] - self.prices.lean[0][usize::from(!level)]
            }
            Some(l) => {
                let to = axis_between(&x.at.end, &x.start.end);
                if let Some(m) = inside_level(self.cells, cell, &x.at, &x.start, &x.share, to) {
                    take(
                        price(true) + l[0] + more(&m),
                        m.cost,
                        Joint::Inside,
                        Some(to),
                    );
                }
                l[1]
            }
            None => 0.0,
        };
        take(
            price(true) + lean + more(&free),
            free.cost,
            Joint::Inside,
            None,
        );
        best
    }

    /// The pieces of the chain that ends in arrival `k` at the last cut.
    fn trace(&self, last: usize, mut k: usize) -> Option<Vec<Piece>> {
        let mut out: Vec<Piece> = Vec::new();
        let mut b = last;
        loop {
            let x = &self.ways(b)[k];
            out.push(Piece {
                kind: x.kind,
                joint: if x.joint == Joint::Capped {
                    Joint::Corner
                } else {
                    x.joint
                },
                level: x.level,
                axis: x.axis,
                paid: x.paid,
                a: x.a,
                b,
                shape: x.shape,
            });
            let before = match x.joint {
                Joint::Start => break,
                Joint::Smooth => x.a,
                Joint::Inside | Joint::Corner | Joint::Capped => x.a - 1,
            };
            if x.joint == Joint::Capped {
                let p = &self.ways(before)[x.from];
                out.push(cap(self.cells, before, &p.shape, &x.shape)?);
            }
            (b, k) = (before, x.from);
        }
        out.reverse();
        Some(out)
    }
}

#[cfg(test)]
#[path = "search_tests.rs"]
mod tests;
