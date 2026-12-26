//! The multimodel program's table, filled endpoint by endpoint with provably useless work
//! skipped, in parallel, without changing a bit of it.
//!
//! [`solve_open`] is a shortest path over the spans `i..j` of one boundary. Every span
//! costs `base(i) + terms(i, j)`, where only `base(i)`, the cost of reaching `i`, depends
//! on the program's progress, and the search cut-off for a start reads only the terms.
//!
//! # The recurrence
//!
//! For points `0..n` of the opened polyline, with `best[0] = 0`,
//!
//! ```text
//!     base(i) = best[i] + (i > 0 ? vertex_cost(i) : 0)
//!     best[j] = min over admissible i < j of  base(i) + min_model cost_model(i, j)
//! ```
//!
//! where `cost_model` is the line, G1 cubic, free cubic, circular arc or elliptical arc
//! price of `crate::candidates` (nats), ties going to the smallest `i`, and a span is
//! admissible when [`Limits::allows`] it: at most `max_span` points and no forced vertex
//! strictly inside (both unconstrained in normal fitting; the crossing repair sets them).
//! A forced vertex `f` therefore splits the table: every entry after `f` is reached through
//! `f`, and nothing before `f` can see past it (for the first forced vertex, `best[f]` is the
//! unconstrained optimum of `0..=f`). `from[j]`,
//! `kind[j]` and the fitted parameters record the winner. The scan from a start `i` stops
//! after [`PRUNE_PATIENCE`] consecutive spans whose line and cubic fidelity terms both
//! exceed `PRUNE_SLACK·λ·PARAMS_LINE·(j − i)`. A curved model is fitted only when the line
//! (for the ellipse, the best candidate so far) already costs more than the curved model's
//! parameter floor `λ·P`, which is a proof, not a heuristic, that it could not otherwise
//! win. The one exception is the circle, also fitted wherever the line's residual exceeds
//! one per point, because it is the evidence for the line's bow penalty.
//!
//! # Bounds: work the table can never use
//!
//! Almost every candidate loses. Measured on the 246-icon gate set, 65% of the G1 cubics
//! the start-by-start scan fitted could not beat the table's value at their end *at the
//! moment they were fitted* (84-95% on the flat-art inputs), and 99.8% could not beat its
//! final value. The program only ever reads a candidate through the minimum at `j`, the
//! ellipse's price gate and the cut-off's "over" test, so a candidate whose price floor
//! already reaches the best at `j` needs no residual at all, and one whose residual is
//! being summed can stop the moment the partial sum settles all three. This is branch and
//! bound inside a dynamic program, one candidate at a time:
//!
//! - Morin, T. L. & Marsten, R. E. (1976), "Branch-and-bound strategies for dynamic
//!   programming", *Operations Research* 24(4):611–627, doi:10.1287/opre.24.4.611;
//! - Killick, R., Fearnhead, P. & Eckley, I. A. (2012), "Optimal detection of changepoints
//!   with a linear computational cost", *JASA* 107:1590–1598,
//!   doi:10.1080/01621459.2012.737745 — the per-candidate half of PELT: `F(τ) + C(τ..t)
//!   ≥ F(t)` means `τ` is not the minimiser at `t`. PELT's *permanent* pruning is not
//!   used: it needs their condition (4), which these costs break (a sub-span of a span
//!   with fixed G1 tangents often has no admissible cubic);
//! - Rakthanmanon, T. et al. (2012), "Searching and mining trillions of time series
//!   subsequences under dynamic time warping", *KDD '12* 262–270,
//!   doi:10.1145/2339530.2339576, §4.1.3: early abandoning of a sum of non-negative terms
//!   against the best so far (here: [`crate::candidates::best_cubic_bounded`]).
//!
//! Every bound is a floor on an IEEE expression the program itself evaluates:
//! `fl(fl(base + x) + floor)` is monotone in `base` and `x`, and every residual and
//! penalty is non-negative, so `fl(base + λ·P) ≥ best` proves the model's cost is at least
//! `best` and it cannot win. [`SpanScorer::fill`] scores each endpoint's candidates
//! ("pull"), the likeliest winner first, so the rest meet a bound near the final `F(j)`
//! rather than whatever the table held when their start came round ("push").
//!
//! The cut-off is the one reader these papers do not have. *Not from the literature:*
//! a span whose line is over and whose cubic is dead, by its price alone or by the partial
//! sum of its residual, leaves its "over" answer unknown ([`Over::Unknown`]), and
//! [`CutOff`] asks for it only when the last [`PRUNE_PATIENCE`] spans hold no known "not
//! over", latest first — the same stop, at the same span, as counting every answer, because
//! the stop is the first span ending such a window of "over"s. Proved in
//! `formal/InkvecTheory/InkvecTheory/Search/CutOff.lean`, with the price: each deferred span
//! is asked about at most once, and no order of asking could promise many fewer questions,
//! so what this saves depends on the input. Measured on 30 corpus icons at 512 px, waiting
//! for the answers was most of the program's residual work: 52% of the points projected were
//! projected onto cubics already dead, and deferring took the total down 40%.

use super::*;
use crate::candidates::{
    best_cubic_bounded, ellipse_span_tried, free_cubic_enabled, Abandon, ArcSpan, EllipseSpan,
    FreeFit, G1Fit,
};
use inkvec_core::math::DetMath;

mod fill;

/// Polylines shorter than this are solved sequentially: their scans are too short to pay
/// for a fork.
pub(super) const DP_PAR_MIN_POINTS: usize = 128;
/// Endpoints scored at once when the candidates are shared between threads (see
/// [`SpanScorer::fill`]): enough work per start to pay for a task, few enough that the
/// first start's spans still bound the block's endpoints well.
const DP_BLOCK_ENDPOINTS: usize = 32;
/// Fewest candidates at one endpoint worth sharing between threads.
pub(super) const DP_PAR_MIN_LIVE: usize = 64;

/// Threads the dynamic programs occupy right now: one per running program plus the
/// helpers its current block has claimed. A program forks only onto threads this says
/// are free. When every core already has a ring of its own a fork buys nothing and costs
/// its overhead, and it is the last, largest rings — the ones the stage waits on — that
/// find the pool idle. This decides only where spans are evaluated, never what is
/// chosen, so the output depends neither on it nor on the races in reading it.
static DP_THREADS_BUSY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Holds `.0` counts in [`DP_THREADS_BUSY`] for as long as it lives.
pub(super) struct BusyThreads(usize);

impl BusyThreads {
    /// Count `k` more threads as busy until the returned guard is dropped.
    pub(super) fn claim(k: usize) -> Self {
        DP_THREADS_BUSY.fetch_add(k, std::sync::atomic::Ordering::Relaxed);
        BusyThreads(k)
    }
}

impl Drop for BusyThreads {
    fn drop(&mut self) {
        DP_THREADS_BUSY.fetch_sub(self.0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// How many threads (this one included) should share `units` pieces of work: this one
/// plus every idle thread of a `threads`-thread pool. One means work in turn.
pub(super) fn fork_width(units: usize, threads: usize) -> usize {
    let busy = DP_THREADS_BUSY.load(std::sync::atomic::Ordering::Relaxed);
    let idle = threads.saturating_sub(busy);
    (idle + 1).min(units).max(1)
}

/// The dynamic program's table: for each point, the cheapest cost of reaching it and the
/// last segment of the path that does.
pub(super) struct Table {
    /// Cheapest cost (nats) of describing points `0..=j`; infinite where unreached.
    pub(super) best: Vec<f64>,
    /// Start of the last segment on that cheapest path; `usize::MAX` for point 0.
    pub(super) from: Vec<usize>,
    /// That segment's model.
    pub(super) kind: Vec<SegKind>,
    /// Its arm lengths, fractions of the chord, when it is a cubic.
    pub(super) arms: Vec<Option<(f64, f64)>>,
    /// Its own end directions, when it is a free cubic or an arc.
    pub(super) tans: Vec<Option<(Vec2, Vec2)>>,
    /// `(rx, ry, phi, large_arc, sweep)` when it is an arc.
    #[allow(clippy::type_complexity)]
    pub(super) arcs: Vec<Option<(f64, f64, f64, bool, bool)>>,
}

impl Table {
    /// An empty table for `n` points: only point 0 is reached, at cost 0.
    fn new(n: usize) -> Self {
        let mut best = vec![f64::INFINITY; n];
        best[0] = 0.0;
        Table {
            best,
            from: vec![usize::MAX; n],
            kind: vec![SegKind::Line; n],
            arms: vec![None; n],
            tans: vec![None; n],
            arcs: vec![None; n],
        }
    }

    /// The ends of the pieces of the cheapest path to the last point, ascending: 0, …, `n − 1`.
    pub(super) fn vertices(&self) -> Vec<usize> {
        let last = self.from.len() - 1;
        let mut out: Vec<usize> = std::iter::successors(Some(last), |&j| {
            let i = self.from[j];
            (i != usize::MAX).then_some(i)
        })
        .collect();
        out.reverse();
        out
    }

    /// Take the span `i..j` as the way to reach `j` if it is cheaper than the best so far.
    fn offer(&mut self, i: usize, j: usize, s: &SpanCandidate) {
        if s.cost < self.best[j] {
            self.best[j] = s.cost;
            self.from[j] = i;
            self.kind[j] = s.kind;
            self.arms[j] = s.arms;
            self.tans[j] = s.tans;
            self.arcs[j] = s.arc;
        }
    }
}

/// The bound one span is scored against: nothing whose cost provably reaches `best` is
/// worth computing (see the module overview).
#[derive(Debug, Clone, Copy)]
struct Bound {
    /// At most the cost of reaching the span's start and leaving it, `base(i)`.
    base: f64,
    /// At least the table's value at the span's end when the span is offered.
    best: f64,
}

impl Bound {
    /// No bound: every model is live and every residual is summed in full.
    const NONE: Bound = Bound {
        base: 0.0,
        best: f64::INFINITY,
    };

    /// A model priced at least `floor` above `base` cannot be offered: `fl(base + floor)`
    /// is a floor on its cost, by the monotonicity of IEEE addition.
    #[inline]
    fn dead(&self, floor: f64) -> bool {
        self.base + floor >= self.best
    }
}

/// What the search cut-off knows about one span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Over {
    /// Not over: the line fits within the floor, or no cubic was tried, or the cubic does.
    No,
    /// Both fidelity terms exceed the floor.
    Yes,
    /// The line is over and the cubic, which cannot be offered, was not scored or was
    /// dropped before its residual reached the floor: answered on demand by
    /// [`SpanScorer::cubic_over`].
    Unknown,
}

/// The scan's cut-off, fed one span at a time: the scan from a start stops at the first
/// span that ends [`PRUNE_PATIENCE`] consecutive "over"s, exactly as a counter of every
/// answer would stop it, but [`Over::Unknown`] answers are only looked up when the stop
/// depends on them. *Not from the literature* (see the module overview).
struct CutOff {
    /// How many spans it was fed.
    fed: usize,
    /// The latest of them known not to be over, counted from 1; 0 before any.
    last_no: usize,
    /// The spans after `last_no` whose answer is not known yet, oldest first, each with its
    /// end. At most [`PRUNE_PATIENCE`] of them: a full window is always resolved.
    pending: [(usize, usize); PRUNE_PATIENCE],
    /// How many entries of `pending` are real.
    len: usize,
}

impl CutOff {
    /// A cut-off for the scan from one start.
    fn new() -> Self {
        CutOff {
            fed: 0,
            last_no: 0,
            pending: [(0, 0); PRUNE_PATIENCE],
            len: 0,
        }
    }

    /// Record the answer of the next span, which ends at `j`; true when the scan must stop
    /// after it. `resolve(k)` answers an unknown span that ends at `k`: whether it is over.
    ///
    /// Invariant: the spans after `last_no` are all "over" or unknown. When there are
    /// [`PRUNE_PATIENCE`] of them, the unknowns among them are answered latest first; the
    /// first "not over" moves `last_no` (and the scan goes on), and if there is none they are
    /// a run of "over"s and this is the counter's stop.
    fn push(&mut self, j: usize, over: Over, mut resolve: impl FnMut(usize) -> bool) -> bool {
        self.fed += 1;
        match over {
            Over::No => {
                self.last_no = self.fed;
                self.len = 0;
            }
            Over::Yes => {}
            Over::Unknown => {
                self.pending[self.len] = (self.fed, j);
                self.len += 1;
            }
        }
        if self.fed - self.last_no < PRUNE_PATIENCE {
            return false;
        }
        while self.len > 0 {
            self.len -= 1;
            let (nth, k) = self.pending[self.len];
            if !resolve(k) {
                self.last_no = nth;
                self.len = 0;
                return false;
            }
        }
        true
    }
}

/// The G1 cubic's share of a span's terms.
struct G1Terms {
    /// Residual over the subsampled interior points.
    chi2: f64,
    /// [`Cubic::wobble_penalty`], nats.
    wobble: f64,
    /// [`crate::candidates::turn::over_turn_params`] of its end tangents times `λ`, nats: 0 at the
    /// default prices. Added like the wobble, after the bounds, which use the bare
    /// `cubic_floor` and so stay floors.
    turn: f64,
    /// Arm lengths as fractions of the chord.
    arms: (f64, f64),
}

/// Everything one candidate span `i..j` offers that does not depend on the cost of
/// reaching `i`: the fitted models and their prices above it.
struct SpanTerms {
    /// The line's total-least-squares residual.
    chi2_l: f64,
    /// The line's cost, bow penalty included (without it when the line and the circle
    /// were both dead, which only lowers a price that cannot be offered anyway).
    line: f64,
    /// The G1 cubic, when one was fitted and the program can use it.
    g1: Option<G1Terms>,
    /// The free cubic (research builds only).
    free: Option<FreeFit>,
    /// The circular arc, when it was tried and accepted.
    circle: Option<ArcSpan>,
    /// The better of the two cubics' residuals, for the debug dump (exact when the dump is
    /// on, since the bounds are then off).
    chi2_c: f64,
    /// The cut-off's answer for this span.
    over: Over,
}

/// The cubics' share of a span's terms (see [`SpanScorer::cubic_terms`]).
struct CubicTerms {
    /// The G1 cubic, when one was fitted and the program can use it.
    g1: Option<G1Terms>,
    /// The free cubic (research builds only).
    free: Option<FreeFit>,
    /// The better residual, for the debug dump and the cut-off.
    chi2_c: f64,
    /// The cut-off's answer for the span.
    over: Over,
}

impl CubicTerms {
    /// No cubic tried: not over.
    const NONE: CubicTerms = CubicTerms {
        g1: None,
        free: None,
        chi2_c: f64::INFINITY,
        over: Over::No,
    };
}

/// Run `f` with no [`with_dp_max_points`] override in force on this thread, then put the
/// caller's back (also on unwind).
///
/// For a thread that blocks on rayon work: while it waits it may steal an unrelated job
/// (another trace's ring fit, say), and that job must see the default cap, not the one
/// the waiting caller set for its own fit.
fn without_dp_cap_override<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DP_CAP_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(DP_CAP_OVERRIDE.with(|c| c.take()));
    f()
}

/// What one candidate span `i..j` offers the dynamic program: its cheapest model, and
/// what the debug dump reads.
struct SpanCandidate {
    /// `base + ` the winning model's cost, nats.
    cost: f64,
    /// The winning model.
    kind: SegKind,
    /// Its arms, when it is a cubic.
    arms: Option<(f64, f64)>,
    /// Its own end directions, when it is a free cubic or an arc.
    tans: Option<(Vec2, Vec2)>,
    /// Its `(rx, ry, phi, large_arc, sweep)`, when it is an arc.
    #[allow(clippy::type_complexity)]
    arc: Option<(f64, f64, f64, bool, bool)>,
    /// The line's residual, for the debug dump.
    chi2_l: f64,
    /// The better cubic's residual, for the debug dump.
    chi2_c: f64,
    /// The line's cost above `base`, for the debug dump.
    line: f64,
}

/// Prices the candidate spans of one [`solve_open`] run.
///
/// In two steps: [`SpanScorer::terms`] fits the models a span offers, skipping what its
/// [`Bound`] proves useless, and [`SpanScorer::resolve`] adds the cost of reaching the
/// start with the program's own expressions, evaluated in the same order.
pub(super) struct SpanScorer<'a> {
    /// The opened polyline's points (px, centred) and sigmas (px).
    pts: &'a [Point],
    sigma: &'a [f64],
    /// Tangents estimated at every point.
    tan: &'a Tangents,
    incoming: Vec<Direction>,
    outgoing: Vec<Direction>,
    break_radians: f64,
    full_corner_cosine: f64,
    /// Line, moment and arc-length prefix sums of the same points.
    pre: &'a Prefix,
    cfg: &'a FitConfig,
    /// Whether both ends of the polyline are joins (an opened loop).
    joins_at_ends: bool,
    /// Moment sums for the circle fit.
    circles: Option<CirclePrefix>,
    /// The parameter price of each curved model, `λ·P`, nats: the least it can cost.
    cubic_floor: f64,
    arc_floor: f64,
    ellipse_floor: f64,
    /// `INKVEC_DPDBG`: dump every span's numbers to stderr.
    debug: bool,
    /// Skip what the table can never use (the module overview). Off for the debug dump,
    /// which prints every residual, and for the research free cubic, whose residual the
    /// cut-off also reads; the table is the same either way.
    bounds: bool,
    /// The loop's elliptical-arc candidates shared with its other cut, and where this
    /// opened polyline starts on the loop ([`EllipseMemo`]).
    ellipses: Option<(&'a EllipseMemo, usize)>,
}

/// The elliptical-arc candidates of one closed loop, kept across the cuts
/// [`super::closed::solve_closed`] opens it at.
///
/// An opened loop is the loop's points from the cut, once round ([`super::closed::open_at`]),
/// and [`try_ellipse`] reads nothing of a span but its own points, sigmas and end tangents,
/// the price and, at the ends, whether they are joins, which on an opened loop they always
/// are. So the candidate for a span is a function of where the span starts on the loop and
/// how many points it covers, the same for every cut: the second cut's program asks for
/// many of the first's spans again, and gets the first's answer, the same bits, from here.
/// Not from the literature: a repeated computation shared.
pub(super) struct EllipseMemo {
    /// Points on the loop.
    n: usize,
    /// `(start on the loop, length)` to the candidate.
    found: std::sync::Mutex<std::collections::HashMap<(usize, usize), Option<EllipseSpan>>>,
}

#[cfg(test)]
thread_local! {
    /// Elliptical-arc candidates this thread took from an [`EllipseMemo`].
    static ELLIPSES_SHARED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl EllipseMemo {
    /// An empty memo for a loop of `n` points.
    pub(super) fn new(n: usize) -> Self {
        Self {
            n,
            found: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// The candidate for `len` points from `start`, computed by `fit` the first time.
    fn get(
        &self,
        start: usize,
        len: usize,
        fit: impl FnOnce() -> Option<EllipseSpan>,
    ) -> Option<EllipseSpan> {
        let key = (start % self.n, len);
        let lock = || {
            self.found
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        if let Some(e) = lock().get(&key) {
            #[cfg(test)]
            ELLIPSES_SHARED.with(|c| c.set(c.get() + 1));
            return *e;
        }
        let e = fit();
        lock().insert(key, e);
        e
    }
}

/// Measurements of one vertex tangent, reused by every span that ends or starts there.
struct Direction {
    length: f64,
    angle: f64,
}

impl Direction {
    fn new(v: Vec2) -> Self {
        Self {
            length: v.norm(),
            angle: v.angle(),
        }
    }
}

impl<'a> SpanScorer<'a> {
    /// A scorer for one opened polyline; builds the circle moment sums, O(n).
    pub(super) fn new(
        pts: &'a [Point],
        sigma: &'a [f64],
        tan: &'a Tangents,
        pre: &'a Prefix,
        cfg: &'a FitConfig,
        joins_at_ends: bool,
    ) -> Self {
        let debug = dp_debug();
        let break_radians = g1_break_radians();
        SpanScorer {
            pts,
            sigma,
            tan,
            incoming: tan.incoming.iter().copied().map(Direction::new).collect(),
            outgoing: tan.outgoing.iter().copied().map(Direction::new).collect(),
            break_radians,
            // Leave the threshold's rounding neighbourhood to the original angle formula.
            full_corner_cosine: break_radians.det_cos() - 1e-12,
            pre,
            cfg,
            joins_at_ends,
            circles: Some(CirclePrefix::new(pts, sigma)),
            cubic_floor: cfg.lambda * params_cubic(),
            arc_floor: cfg.lambda * crate::cost::arc_params(),
            ellipse_floor: cfg.lambda * crate::curves::PARAMS_ELLIPTICAL_ARC,
            debug,
            bounds: !debug && !free_cubic_enabled(),
            ellipses: None,
        }
    }

    /// The same scorer for a loop opened at `cut`, sharing its elliptical-arc candidates
    /// with the loop's other cuts through `memo`. The polyline must be
    /// [`super::closed::open_at`]`(loop, tangents, cut)` of the loop `memo` was made for,
    /// scored with joins at its ends.
    pub(super) fn sharing_ellipses(mut self, memo: &'a EllipseMemo, cut: usize) -> Self {
        debug_assert!(self.joins_at_ends && self.pts.len() == memo.n + 1);
        self.ellipses = Some((memo, cut));
        self
    }

    /// The same scorer with every bound off: every candidate fitted and summed in full,
    /// as the program did before the bounds. The table must not change; the tests hold
    /// the two to that.
    #[cfg(test)]
    fn unbounded(mut self) -> Self {
        self.bounds = false;
        self
    }

    /// The bound for a span from a start whose `base` is (at least) as given, ending where
    /// the table holds `best`; [`Bound::NONE`] when bounds are off.
    #[inline]
    fn bound(&self, base: f64, best: f64) -> Bound {
        if self.bounds {
            Bound { base, best }
        } else {
            Bound::NONE
        }
    }

    /// The line's price with one chord length and the precomputed tangent lengths.
    #[inline]
    fn line_cost(&self, i: usize, j: usize, chi2: f64) -> f64 {
        let lambda = self.cfg.lambda;
        let chord = self.pts[j] - self.pts[i];
        let length = chord.norm();
        let corner = |a, b, na, nb| {
            let cosine = crate::tangents::turn_cosine(a, b, na, nb);
            if cosine.is_some_and(|c| c < self.full_corner_cosine)
                && self.break_radians > 0.0
                && self.break_radians <= std::f64::consts::PI
            {
                return lambda;
            }
            let fraction = cosine.map_or(0.0, DetMath::det_acos) / self.break_radians;
            lambda * (fraction * fraction).min(1.0)
        };
        let mut breaks = 0.0;
        if i > 0 || self.joins_at_ends {
            breaks += corner(self.tan.outgoing[i], chord, self.outgoing[i].length, length);
        }
        if j + 1 < self.pts.len() || self.joins_at_ends {
            breaks += corner(chord, self.tan.incoming[j], length, self.incoming[j].length);
        }
        0.5 * chi2 + lambda * PARAMS_LINE + breaks
    }

    /// An ellipse is asked about only where a circle has not already described the span
    /// — it is two parameters dearer, and a boundary a circle fits is not an ellipse's to
    /// claim. "Has not" includes the circle declining outright: a strongly elliptical run
    /// is exactly the shape whose angles about a *circle's* centre do not advance
    /// monotonically, so the circular candidate returns nothing and the ellipse has to be
    /// reached anyway. (The price gate that follows this is in [`Self::resolve`].)
    fn ellipse_asked(i: usize, j: usize, circle: Option<&ArcSpan>) -> bool {
        !circle.is_some_and(|f| f.chi2 <= 4.0 * (j - i) as f64) && j >= i + 2
    }

    /// The elliptical-arc candidate for `i..j` (see [`try_ellipse`]).
    fn ellipse(&self, i: usize, j: usize) -> Option<EllipseSpan> {
        let fit = || {
            try_ellipse(
                self.pts,
                self.sigma,
                self.tan,
                i,
                j,
                self.cfg,
                self.joins_at_ends,
            )
        };
        match self.ellipses {
            // Spans it refuses outright are not worth a lookup.
            Some((memo, cut)) if ellipse_span_tried(i, j) => memo.get(cut + i, j - i, fit),
            _ => fit(),
        }
    }

    /// The cut-off's per-span floor, `PRUNE_SLACK·λ·PARAMS_LINE·(j − i)` nats: covering
    /// `i..j` with the finest segmentation costs at least `2λ(j−i)`.
    #[inline]
    fn cutoff_floor(&self, i: usize, j: usize) -> f64 {
        PRUNE_SLACK * self.cfg.lambda * PARAMS_LINE * (j - i) as f64
    }

    /// Everything the span `i..j` offers that does not depend on the cost of reaching
    /// `i`, scored against `bd` (see the module overview).
    ///
    /// Inlined, with [`Self::resolve`], so the two fuse and the terms are never
    /// materialised: left to the compiler it measured several per cent slower than the
    /// loop this replaced.
    #[inline(always)]
    fn terms(&self, i: usize, j: usize, bd: Bound) -> SpanTerms {
        let (pts, tan, pre, cfg) = (self.pts, self.tan, self.pre, self.cfg);
        let cubic_floor = self.cubic_floor;
        let chi2_l = pre.chi2_line(i, j);
        let line_plain = self.line_cost(i, j, chi2_l);
        // The circle is asked for first, because what it finds is evidence about the
        // line: see `bow_penalty`. It is O(1) from the moment sums, so asking costs
        // nothing but the guards.
        // The price floor is a proof, not a heuristic: an arc costs at least its own
        // price (`arc_floor`: 5 lambda, 7 under the written-arcs prices), so a span the line
        // already covers for less can never take one.
        // Its two uses are the arc itself and the line's bow penalty; when the arc's floor
        // and the line without its penalty both reach `best[j]` neither can be offered,
        // and the ellipse, dearer still, cannot either.
        let circle_used = !(bd.dead(self.arc_floor) && bd.dead(line_plain));
        let circle = if circle_used
            && j >= i + 2
            && (line_plain > self.arc_floor || chi2_l > (j - i) as f64)
        {
            self.circles
                .as_ref()
                .and_then(|c| try_arc(pts, tan, c, i, j, cfg, self.joins_at_ends))
        } else {
            None
        };
        let line = line_plain
            + circle
                .as_ref()
                .map_or(0.0, |f| bow_penalty(chi2_l, f.chi2, j - i));

        // Search cut-off derived from the objective (see `optimal_polygon`): covering
        // `i..j` with the finest segmentation costs at least `2λ(j−i)`, so once both
        // models' fidelity terms alone exceed that by the slack, no longer span from
        // `i` can win. Both models must be over the bound — a line blows up at the
        // first bend while the cubic is still fine.
        let floor = self.cutoff_floor(i, j);
        let line_over = 0.5 * chi2_l > floor;

        // A cubic needs an interior point to be worth anything, and costs its price before
        // any residual: if the line already costs less, the residual is never
        // evaluated. This is the O(1) pre-check that keeps straight runs cheap.
        let CubicTerms {
            g1,
            free,
            chi2_c,
            over,
        } = if j >= i + 2 && line > cubic_floor {
            self.cubic_terms(i, j, bd, line_over, floor)
        } else {
            CubicTerms::NONE
        };

        SpanTerms {
            chi2_l,
            line,
            g1,
            free,
            circle,
            chi2_c,
            over,
        }
    }

    /// The two cubics of a span `i..j` the pre-check lets through, scored against `bd`;
    /// `line_over` and `floor` are the cut-off's line test and floor for the span.
    #[inline(always)]
    fn cubic_terms(
        &self,
        i: usize,
        j: usize,
        bd: Bound,
        line_over: bool,
        floor: f64,
    ) -> CubicTerms {
        let (pts, sigma, tan, pre, cfg) = (self.pts, self.sigma, self.tan, self.pre, self.cfg);
        let cubic_floor = self.cubic_floor;
        let mut out = CubicTerms::NONE;
        if bd.dead(cubic_floor) {
            // Its price alone reaches `best[j]`: never offered. Its residual is read
            // only by the cut-off, and only if the line is over too.
            if line_over {
                out.over = Over::Unknown;
            }
            return out;
        }
        // Where an ellipse may still be offered, a dropped cubic must be clear of
        // its gate: `½χ²` at least the difference of the two prices and δ more puts
        // `cost − base` above the ellipse's floor with room for every rounding (δ is 1e-9
        // relative, rounding 1e-16).
        let gate = if bd.dead(self.ellipse_floor) {
            0.0
        } else {
            2.0 * ((self.ellipse_floor - cubic_floor) + 1e-9 * (bd.best.abs() + cfg.lambda))
        };
        let ab = if bd.best == f64::INFINITY {
            Abandon::NONE
        } else {
            let over_floor = if line_over { floor } else { f64::NEG_INFINITY };
            Abandon::new(bd.base, bd.best, cubic_floor, gate, over_floor)
        };
        let (t0, tj) = (tan.outgoing[i], tan.incoming[j]);
        let raw = pre.raw_moments(i, j);
        match best_cubic_bounded(
            pts,
            sigma,
            &pre.s,
            i,
            j,
            t0,
            tj,
            [self.outgoing[i].angle, self.incoming[j].angle],
            raw,
            &ab,
        ) {
            G1Fit::Untried => {}
            G1Fit::Exact(chi2, d0, d1) => {
                out.chi2_c = chi2;
                let chord = (pts[j] - pts[i]).norm();
                let cb = Cubic::from_arms(pts[i], pts[j], t0, tj, chord, d0, d1);
                out.g1 = Some(G1Terms {
                    chi2,
                    wobble: cb.wobble_penalty(cfg.lambda),
                    turn: cfg.lambda * crate::candidates::turn::over_turn_params(t0, tj),
                    arms: (d0, d1),
                });
            }
            // Admissible arms, none of which the table can take: only the cut-off's
            // answer is kept.
            G1Fit::Dead { over } => {
                if line_over {
                    out.over = match over {
                        Some(true) => Over::Yes,
                        Some(false) => Over::No,
                        None => Over::Unknown,
                    };
                }
            }
        }

        // The same span with the tangent directions fitted rather than inherited. It
        // gives up G1 with its neighbours, so it pays for the two breaks it makes, and
        // only wins if the residual it saves is worth more than the smoothness it costs.
        out.free = try_free_cubic(pts, sigma, &pre.s, i, j, t0, tj, cfg.lambda, true);
        if let Some(f) = &out.free {
            if f.chi2 < out.chi2_c {
                out.chi2_c = f.chi2;
            }
        }
        // "No admissible arms" is not evidence of hopelessness, so an untried G1 cubic
        // never makes a span over, whatever the free cubic found.
        if out.g1.is_some() && line_over && 0.5 * out.chi2_c > floor {
            out.over = Over::Yes;
        }
        out
    }

    /// The cut-off's answer for a span `i..j` left [`Over::Unknown`]: its line is over and
    /// its cubic cannot be offered, so only "is the best root's residual over the floor"
    /// is asked, and each root is summed only until that is settled
    /// ([`Abandon::over_only`]).
    fn cubic_over(&self, i: usize, j: usize) -> bool {
        let floor = self.cutoff_floor(i, j);
        match best_cubic_bounded(
            self.pts,
            self.sigma,
            &self.pre.s,
            i,
            j,
            self.tan.outgoing[i],
            self.tan.incoming[j],
            [self.outgoing[i].angle, self.incoming[j].angle],
            self.pre.raw_moments(i, j),
            &Abandon::over_only(floor),
        ) {
            G1Fit::Untried => false,
            G1Fit::Exact(chi2, _, _) => 0.5 * chi2 > floor,
            G1Fit::Dead { over } => {
                debug_assert!(over.is_some(), "a sum asked only this ran until it knew");
                over.unwrap_or(true)
            }
        }
    }

    /// The span's cheapest model once `base`, the cost of reaching `i` and leaving it, is
    /// known; `best_j` is the table's value at `j` now.
    #[inline(always)]
    fn resolve(&self, i: usize, j: usize, base: f64, best_j: f64, t: SpanTerms) -> SpanCandidate {
        let cubic_floor = self.cubic_floor;
        let mut c = base + t.line;
        let mut k = SegKind::Line;
        let mut a = None;
        let mut tv: Option<(Vec2, Vec2)> = None;
        let mut arc: Option<(f64, f64, f64, bool, bool)> = None;

        if let Some(g) = &t.g1 {
            let cc = base + 0.5 * g.chi2 + cubic_floor + g.wobble + g.turn;
            if cc < c {
                c = cc;
                k = SegKind::Cubic;
                a = Some(g.arms);
            }
        }
        if let Some(f) = &t.free {
            let cc = base
                + 0.5 * f.chi2
                + cubic_floor
                + f.brk
                + self.cfg.lambda * crate::candidates::turn::over_turn_params(f.tans.0, f.tans.1);
            if cc < c {
                c = cc;
                k = SegKind::Cubic;
                a = Some(f.arms);
                tv = Some(f.tans);
            }
        }

        // The arc, tried on the same terms as the cubic: only once the line is
        // already paying more than the arc's price, so straight runs never fit a circle.
        if let Some(f) = &t.circle {
            let cc = base + f.cost;
            if cc < c {
                c = cc;
                k = SegKind::Arc;
                a = None;
                tv = Some(f.tans);
                arc = Some((f.radius, f.radius, 0.0, f.large_arc, f.sweep));
            }
        }

        // And the same proof, sharpened: what an ellipse has to beat is the best
        // candidate so far, not the line. A cubic that already covers the span for
        // less than an ellipse's seven lambda settles it without a conic being fitted
        // at all, which is most spans of a letterform — measured on a 768-px wordmark,
        // the ellipse was 635 ms of the fitter's 1439. Nor is one fitted whose price
        // alone reaches the table's value at `j`: `offer` would refuse it.
        if Self::ellipse_asked(i, j, t.circle.as_ref())
            && c - base > self.ellipse_floor
            && !self.bound(base, best_j).dead(self.ellipse_floor)
        {
            if let Some(e) = self.ellipse(i, j) {
                let cc = base + e.cost;
                if cc < c {
                    c = cc;
                    k = SegKind::Arc;
                    a = None;
                    tv = Some(e.tans);
                    arc = Some((e.rx, e.ry, e.phi, e.large_arc, e.sweep));
                }
            }
        }

        SpanCandidate {
            cost: c,
            kind: k,
            arms: a,
            tans: tv,
            arc,
            chi2_l: t.chi2_l,
            chi2_c: t.chi2_c,
            line: t.line,
        }
    }

    /// Offers one span's candidate to the table, and prints it under `INKVEC_DPDBG`.
    fn step(&self, tab: &mut Table, i: usize, j: usize, s: SpanCandidate) {
        tab.offer(i, j, &s);

        // Why does a line win where the boundary curves? Dumps the two models' own
        // numbers for every span considered, so the answer comes from the program
        // rather than from a story about it.
        if self.debug && j >= i + 2 {
            eprintln!(
                "DP {i} {j} span {} line_chi2 {:.3} cubic_chi2 {:.3} line_cost {:.3} cubic_cost {:.3} chose {}",
                j - i,
                s.chi2_l,
                s.chi2_c,
                s.line,
                if s.chi2_c.is_finite() {
                    0.5 * s.chi2_c + self.cubic_floor
                } else {
                    f64::INFINITY
                },
                if matches!(s.kind, SegKind::Cubic) { "cubic" } else { "line" }
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A long open boundary with a bit of everything the alphabet has a model for: a
    /// straight run, a circular bend, an elliptical sweep, a wobble and a corner.
    fn boundary() -> Polyline {
        let mut pts = Vec::new();
        for k in 0..60 {
            pts.push(Point::new(k as f64, 0.0));
        }
        for k in 0..80 {
            let t = k as f64 / 80.0 * std::f64::consts::PI;
            pts.push(Point::new(60.0 + 25.0 * t.sin(), 25.0 - 25.0 * t.cos()));
        }
        for k in 0..120 {
            let t = k as f64 / 120.0 * std::f64::consts::PI;
            pts.push(Point::new(
                60.0 - 70.0 * t.sin(),
                50.0 + 18.0 * (1.0 - t.cos()),
            ));
        }
        for k in 0..90 {
            let x = 60.0 - k as f64 * 0.9;
            pts.push(Point::new(x, 86.0 + 3.0 * (k as f64 * 0.35).sin()));
        }
        for k in 0..40 {
            pts.push(Point::new(-21.0, 86.0 - k as f64 * 1.3));
        }
        let n = pts.len();
        Polyline::new(pts, vec![0.35; n], false)
    }

    #[test]
    fn cached_line_prices_match_direct_prices_bit_for_bit() {
        let pts = [
            Point::new(0.0, 0.0),
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(1.0, 1.0),
        ];
        let sigma = [0.5; 4];
        let cfg = FitConfig::default();
        let pre = Prefix::new(&pts, &sigma);
        let degrees = G1_BREAK_DEGREES;
        let directions = [degrees - 1e-10, degrees, degrees + 1e-10, 180.0].map(|deg| Vec2 {
            x: deg.to_radians().cos(),
            y: deg.to_radians().sin(),
        });
        let tan = Tangents {
            incoming: directions.to_vec(),
            outgoing: directions.to_vec(),
        };
        for closed in [false, true] {
            let scoring = SpanScorer::new(&pts, &sigma, &tan, &pre, &cfg, closed);
            for j in 1..pts.len() {
                for i in 0..j {
                    let chi2 = pre.chi2_line(i, j);
                    let direct = line_cost_terms(&pts, &tan, i, j, chi2, &cfg, closed);
                    assert_eq!(scoring.line_cost(i, j, chi2).to_bits(), direct.to_bits());
                }
            }
        }
    }

    /// A deterministic pseudo-random stream in `[0, 1)`.
    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        move || {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Boundaries like the tracer's: rasterised shapes (a rounded square, a lobed blob, a
    /// letter-like hook with a sharp corner), noisy to about a twentieth of a pixel,
    /// sampled about a pixel apart, with sigma near the tracer's floor and a few faint
    /// points; plus the degenerate ones (a straight noisy run, a zigzag, coincident
    /// points).
    fn tracer_like() -> Vec<Polyline> {
        let mut out = Vec::new();
        for seed in 1..=4u64 {
            let mut r = rng(seed);
            let mut pts = Vec::new();
            let lobes = 2.0 + seed as f64;
            let n = 150 + 40 * seed as usize;
            for k in 0..n {
                let t = k as f64 / n as f64 * std::f64::consts::TAU;
                let rad = 30.0 + 6.0 * (lobes * t).sin() + 2.0 * (3.0 * lobes * t).cos();
                pts.push(Point::new(
                    rad * t.cos() + 0.05 * (r() - 0.5),
                    rad * t.sin() + 0.05 * (r() - 0.5),
                ));
            }
            let sigma = (0..n)
                .map(|k| if k % 17 == 0 { 0.5 } else { 0.05 + 0.01 * r() })
                .collect();
            out.push(Polyline::new(pts, sigma, true));
        }
        // A rounded square, corners of radius 4, and a hook ending in a sharp corner.
        let mut pts = Vec::new();
        for side in 0..4 {
            let (dx, dy) = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][side];
            let (ox, oy) = [(4.0, 0.0), (40.0, 4.0), (36.0, 40.0), (0.0, 36.0)][side];
            for k in 0..32 {
                pts.push(Point::new(ox + dx * k as f64, oy + dy * k as f64));
            }
            let (cx, cy) = [(36.0, 4.0), (36.0, 36.0), (4.0, 36.0), (4.0, 4.0)][side];
            for k in 0..6 {
                let a = (side as f64 - 1.0 + k as f64 / 6.0) * std::f64::consts::FRAC_PI_2;
                pts.push(Point::new(cx + 4.0 * a.cos(), cy + 4.0 * a.sin()));
            }
        }
        let n = pts.len();
        out.push(Polyline::new(pts, vec![0.056; n], true));
        let mut r = rng(99);
        let mut pts = Vec::new();
        for k in 0..70 {
            let t = k as f64 / 70.0 * 2.5;
            pts.push(Point::new(20.0 * t.cos(), 20.0 * t.sin() + 0.04 * r()));
        }
        for k in 0..40 {
            pts.push(Point::new(-16.0 + k as f64, 12.0 + 0.04 * r()));
        }
        let n = pts.len();
        out.push(Polyline::new(pts, vec![0.06; n], false));
        // Degenerate: a straight noisy run, a sawtooth, repeated points.
        let mut r = rng(7);
        let pts: Vec<Point> = (0..200)
            .map(|k| Point::new(k as f64, 0.03 * (r() - 0.5)))
            .collect();
        out.push(Polyline::new(pts, vec![0.05; 200], false));
        let pts: Vec<Point> = (0..120)
            .map(|k| Point::new(k as f64, if k % 2 == 0 { 0.0 } else { 0.8 }))
            .collect();
        out.push(Polyline::new(pts, vec![0.05; 120], false));
        let pts: Vec<Point> = (0..90)
            .map(|k| Point::new((k / 3) as f64, ((k / 3) as f64 * 0.3).sin() * 4.0))
            .collect();
        out.push(Polyline::new(pts, vec![0.1; 90], false));
        out
    }

    fn bits(t: &Table) -> Vec<(u64, usize, SegKind, String)> {
        (0..t.best.len())
            .map(|j| {
                let payload = format!(
                    "{:?} {:?} {:?}",
                    t.arms[j].map(|(a, b)| (a.to_bits(), b.to_bits())),
                    t.tans[j].map(|(a, b)| [a.x, a.y, b.x, b.y].map(f64::to_bits)),
                    t.arcs[j].map(|(a, b, c, l, s)| (a.to_bits(), b.to_bits(), c.to_bits(), l, s)),
                );
                (t.best[j].to_bits(), t.from[j], t.kind[j], payload)
            })
            .collect()
    }

    /// The parallel endpoints fill the sequential table bit for bit, and both the push
    /// reference's: the widths decide only where candidates are scored.
    #[test]
    fn parallel_endpoints_fill_the_sequential_table_bit_for_bit() {
        let poly = boundary();
        let cfg = FitConfig::default();
        let tan = estimate_tangents(&poly, &cfg);
        let pre = Prefix::new(&poly.points, &poly.sigma);
        let mut forked = false;
        for joins_at_ends in [false, true] {
            let sc = SpanScorer::new(&poly.points, &poly.sigma, &tan, &pre, &cfg, joins_at_ends);
            for (lim, ends) in cases(poly.len()) {
                let push = bits(&sc.fill_push(&lim, &ends));
                let seq = bits(&sc.fill(&lim, &ends, |_| 1));
                assert!(ends.iter().all(|&j| f64::from_bits(seq[j].0).is_finite()));
                assert!(seq == push, "sequential pull, {lim:?}");
                for w in [2, 16] {
                    let par = bits(&sc.fill(&lim, &ends, |live| {
                        forked |= live >= DP_PAR_MIN_LIVE;
                        w
                    }));
                    assert!(par == seq, "width {w}, {lim:?}, joins {joins_at_ends}");
                }
                // Widths that change from endpoint to endpoint, as a busy pool's do.
                let mut k = 0usize;
                let mixed = bits(&sc.fill(&lim, &ends, |_| {
                    k += 1;
                    [1, 5, 2, 1, 9][k % 5]
                }));
                assert!(mixed == seq, "mixed widths, {lim:?}");
            }
        }
        assert!(forked, "no endpoint had enough candidates to share");
    }

    /// A loop's programs opened at several cuts, sharing their elliptical-arc candidates
    /// through one memo, fill the tables they fill alone, bit for bit, and the later cuts
    /// do take candidates from the memo; at three prices, with the bounds and without.
    #[test]
    fn shared_ellipses_leave_every_cut_bit_for_bit() {
        let mut polys = vec![boundary()];
        polys.extend(tracer_like());
        let mut shared = 0u64;
        let mut tables = 0usize;
        for poly in polys.iter().filter(|p| p.closed && p.len() >= 40) {
            let n = poly.len();
            for lambda in [0.7, 2.5, 8.54] {
                let cfg = FitConfig { tau: 2.0, lambda };
                let tan = estimate_tangents(poly, &cfg);
                let memo = EllipseMemo::new(n);
                for cut in [0, n / 3, n / 3 + 5, (2 * n) / 3, 0] {
                    let (opened, otan) = open_at(poly, &tan, cut);
                    let pre = Prefix::new(&opened.points, &opened.sigma);
                    let alone =
                        || SpanScorer::new(&opened.points, &opened.sigma, &otan, &pre, &cfg, true);
                    let with = || alone().sharing_ellipses(&memo, cut);
                    let [all, thirds, _] = ends(n + 1);
                    let free = Limits::capped(usize::MAX);
                    for (lim, e) in [(&free, &all), (&Limits::capped(45), &all), (&free, &thirds)] {
                        let want = bits(&alone().fill(lim, e, |_| 1));
                        let before = ELLIPSES_SHARED.with(|c| c.get());
                        assert!(bits(&with().fill(lim, e, |_| 1)) == want, "cut {cut}");
                        shared += ELLIPSES_SHARED.with(|c| c.get()) - before;
                        let unbounded = bits(&alone().unbounded().fill(lim, e, |_| 1));
                        assert!(bits(&with().unbounded().fill(lim, e, |_| 1)) == unbounded);
                        tables += 2;
                    }
                }
            }
        }
        assert!(
            tables > 20 && shared > 1000,
            "{tables} tables, {shared} shared"
        );
    }

    /// The constraints the tables are compared under, for a polyline of `n` points: none,
    /// two span caps, and forced vertices with and without a cap — one early, two adjacent
    /// (an empty run between them), one in the middle, one just before the end.
    fn limits(n: usize) -> Vec<Limits> {
        let forced = vec![n / 7, n / 3, n / 3 + 1, n / 2, n - 2];
        vec![
            Limits::capped(usize::MAX),
            Limits::capped(45),
            Limits::capped(7),
            Limits {
                max_span: usize::MAX,
                forced: forced.clone(),
            },
            Limits {
                max_span: 7,
                forced,
            },
        ]
    }

    /// Where pieces may end on a polyline of `n` points: anywhere, at every third point as in
    /// the coarse pass, and at an uneven choice as in the fine one.
    fn ends(n: usize) -> [Vec<usize>; 3] {
        let some = |keep: &dyn Fn(usize) -> bool| -> Vec<usize> {
            (0..n).filter(|&k| k + 1 == n || keep(k)).collect()
        };
        [
            some(&|_| true),
            some(&|k| k % 3 == 0),
            some(&|k| k == 0 || (k / 7) % 4 == 1),
        ]
    }

    /// The programs the tables are compared on: every constraint of [`limits`] with pieces
    /// that end anywhere, and unconstrained ones with fewer [`ends`].
    fn cases(n: usize) -> Vec<(Limits, Vec<usize>)> {
        let [all, thirds, uneven] = ends(n);
        let mut out: Vec<_> = limits(n).into_iter().map(|l| (l, all.clone())).collect();
        out.push((Limits::capped(usize::MAX), thirds));
        out.push((Limits::capped(usize::MAX), uneven));
        out
    }

    /// Every solution of a program with forced vertices has them all as vertices, and is
    /// the optimum over such segmentations: its cost equals the sum of the unconstrained
    /// programs' optima on the pieces between consecutive forced vertices, where each piece
    /// is solved as a run of the same table (same tangents, same vertex costs).
    #[test]
    fn forced_vertices_are_vertices_and_split_the_program() {
        let mut polys = vec![boundary()];
        polys.extend(tracer_like());
        for poly in &polys {
            let cfg = FitConfig {
                tau: 2.0,
                lambda: 2.5,
            };
            let tan = estimate_tangents(poly, &cfg);
            let pre = Prefix::new(&poly.points, &poly.sigma);
            let n = poly.len();
            let lim = Limits {
                max_span: usize::MAX,
                forced: vec![n / 4, n / 2, (3 * n) / 4],
            };
            for joins_at_ends in [false, true] {
                let sc =
                    SpanScorer::new(&poly.points, &poly.sigma, &tan, &pre, &cfg, joins_at_ends);
                let [all, ..] = ends(n);
                let tab = sc.fill(&lim, &all, |_| 1);
                // Walk the chosen segmentation back from the end: it passes every forced
                // vertex, and no segment straddles one.
                let mut verts = vec![n - 1];
                let mut cur = n - 1;
                while cur != 0 {
                    cur = tab.from[cur];
                    verts.push(cur);
                }
                for &f in &lim.forced {
                    assert!(verts.contains(&f), "forced {f} missing from {verts:?}");
                }
                // Up to the first forced vertex the table is the unconstrained one: nothing
                // ahead of a forced vertex can see past it.
                let free = sc.fill(&Limits::capped(usize::MAX), &all, |_| 1);
                for j in 0..=lim.forced[0] {
                    assert_eq!(tab.best[j].to_bits(), free.best[j].to_bits(), "at {j}");
                }
            }
        }
    }

    /// The bounds skip work, never a decision: with them on, at any width, the table is
    /// the unbounded push program's bit for bit — on the test boundary and on
    /// tracer-like and degenerate ones, at three prices, open and opened-loop, capped and
    /// not.
    #[test]
    fn bounds_leave_the_table_bit_for_bit() {
        let mut polys = vec![boundary()];
        polys.extend(tracer_like());
        let mut compared = 0usize;
        for poly in &polys {
            for lambda in [0.7, 2.5, 8.54] {
                let cfg = FitConfig { tau: 2.0, lambda };
                let tan = estimate_tangents(poly, &cfg);
                let pre = Prefix::new(&poly.points, &poly.sigma);
                for joins_at_ends in [false, true] {
                    let reference =
                        SpanScorer::new(&poly.points, &poly.sigma, &tan, &pre, &cfg, joins_at_ends)
                            .unbounded();
                    let sc =
                        SpanScorer::new(&poly.points, &poly.sigma, &tan, &pre, &cfg, joins_at_ends);
                    assert!(sc.bounds, "the bounds are on by default");
                    for (lim, ends) in cases(poly.len()) {
                        let seq = bits(&reference.fill(&lim, &ends, |_| 1));
                        for w in [1, 2, 16] {
                            let got = bits(&sc.fill(&lim, &ends, |_| w));
                            assert!(
                                got == seq,
                                "n {}, lambda {lambda}, joins {joins_at_ends}, {lim:?}, width {w}",
                                poly.len()
                            );
                            compared += 1;
                        }
                        let mut k = 0usize;
                        let mixed = bits(&sc.fill(&lim, &ends, |_| {
                            k += 1;
                            [1, 5, 2, 1, 9][k % 5]
                        }));
                        assert!(mixed == seq, "mixed widths, lambda {lambda}");
                    }
                }
            }
        }
        assert!(compared > 100);
    }

    /// The two passes of [`solve_open`] against the program with every end: the fine pass is
    /// never costlier than the coarse one, and comes within 6 % of the full program (most of the
    /// time it is the full program's) where the coarse one alone may cost twice as much.
    #[test]
    fn coarse_then_fine_comes_near_the_full_program() {
        let mut polys = vec![boundary()];
        polys.extend(tracer_like());
        let free = Limits::capped(usize::MAX);
        let mut compared = 0;
        for poly in polys.iter().filter(|p| p.len() > COARSE_FROM) {
            let n = poly.len();
            for lambda in [0.7, 2.5, 8.54] {
                let cfg = FitConfig { tau: 2.0, lambda };
                let tan = estimate_tangents(poly, &cfg);
                let pre = Prefix::new(&poly.points, &poly.sigma);
                let sc = SpanScorer::new(&poly.points, &poly.sigma, &tan, &pre, &cfg, true);
                let cost = |ends: &[usize]| {
                    let tab = sc.fill(&free, ends, |_| 1);
                    (tab.best[n - 1], tab.vertices())
                };
                let (full, _) = cost(&ends(n)[0]);
                let (first, at) = cost(&coarse(&tan, n));
                let (fine, _) = cost(&around(&at, n));
                assert!(full <= fine && fine <= first, "{full} {fine} {first}");
                assert!(fine <= 1.06 * full, "{fine} against {full}");
                compared += 1;
            }
        }
        assert!(compared >= 20, "{compared} programs");
    }

    /// And they do skip work: on the test boundary the bounded fill projects far fewer
    /// points than the unbounded one.
    #[test]
    fn bounds_skip_most_projections() {
        let poly = boundary();
        let cfg = FitConfig::default();
        let tan = estimate_tangents(&poly, &cfg);
        let pre = Prefix::new(&poly.points, &poly.sigma);
        let count = |sc: &SpanScorer<'_>| {
            let before = crate::candidates::PROJECTIONS.with(|c| c.get());
            sc.fill(&Limits::capped(usize::MAX), &ends(poly.len())[0], |_| 1);
            crate::candidates::PROJECTIONS.with(|c| c.get()) - before
        };
        let plain = SpanScorer::new(&poly.points, &poly.sigma, &tan, &pre, &cfg, true).unbounded();
        let bounded = SpanScorer::new(&poly.points, &poly.sigma, &tan, &pre, &cfg, true);
        let (a, b) = (count(&plain), count(&bounded));
        assert!(b * 2 < a, "bounded {b} vs unbounded {a} projections");
    }

    /// Where a start's scan stops: the first endpoint whose span is the cut-off's, or the
    /// end. Each span is scored against `bound(j)`.
    fn stop(sc: &SpanScorer<'_>, i: usize, n: usize, bound: impl Fn(usize) -> Bound) -> usize {
        let mut cut = CutOff::new();
        for j in i + 1..n {
            let t = sc.terms(i, j, bound(j));
            if cut.push(j, t.over, |k| sc.cubic_over(i, k)) {
                return j;
            }
        }
        n
    }

    /// The lazily answered cut-off stops each scan where the plain counter does, whatever
    /// the bounds leave unknown.
    #[test]
    fn lazy_cutoff_stops_where_the_counter_does() {
        let mut polys = vec![boundary()];
        polys.extend(tracer_like());
        let mut stopped_early = 0usize;
        for poly in &polys {
            let cfg = FitConfig {
                tau: 2.0,
                lambda: 2.5,
            };
            let tan = estimate_tangents(poly, &cfg);
            let pre = Prefix::new(&poly.points, &poly.sigma);
            let reference =
                SpanScorer::new(&poly.points, &poly.sigma, &tan, &pre, &cfg, true).unbounded();
            let sc = SpanScorer::new(&poly.points, &poly.sigma, &tan, &pre, &cfg, true);
            let n = poly.len();
            let table = reference.fill(&Limits::capped(usize::MAX), &ends(n)[0], |_| 1);
            for i in 0..n - 1 {
                if !table.best[i].is_finite() {
                    continue;
                }
                let want = stop(&reference, i, n, |_| Bound::NONE);
                // A high base makes most cubics dead, so most "over"s are left unknown.
                let high = table.best[i] + 50.0;
                let got = stop(&sc, i, n, |j| sc.bound(high, table.best[j]));
                assert_eq!(got, want, "start {i} of {n}");
                if want < n {
                    stopped_early += 1;
                }
            }
        }
        assert!(stopped_early > 0, "the cut-off never fired");
    }

    /// Ties at an endpoint go to the earlier start, as `offer`'s strict `<` over starts in
    /// increasing order gives them, and the bound lets an earlier start through on a tie.
    #[test]
    fn winner_ties_go_to_the_earlier_start() {
        let cand = |cost: f64| SpanCandidate {
            cost,
            kind: SegKind::Line,
            arms: None,
            tans: None,
            arc: None,
            chi2_l: 0.0,
            chi2_c: 0.0,
            line: 0.0,
        };
        let win = fill::Winner {
            i: 10,
            s: cand(5.0),
        };
        assert!(win.beaten_by(3, &cand(5.0)));
        assert!(!win.beaten_by(12, &cand(5.0)));
        assert!(win.beaten_by(12, &cand(4.999)));
        assert!(!win.beaten_by(3, &cand(5.0_f64.next_up())));
        // An earlier start is dead only above the winner's cost, a later one at it: a floor
        // that rounds away (5 + 1e-300 is 5) cannot kill an earlier start's tie.
        let dead = |i: usize, floor: f64| {
            Bound {
                base: 5.0,
                best: win.bound_for(i),
            }
            .dead(floor)
        };
        assert!(dead(3, 1e-9));
        assert!(!dead(3, 1e-300));
        assert!(!dead(3, 0.0));
        assert!(dead(12, 0.0));
    }

    /// The cut-off helper against the plain counter, on random answer streams in which
    /// some answers are hidden until asked.
    #[test]
    fn cutoff_matches_the_counter_on_random_streams() {
        let mut r = rng(5);
        for case in 0..2000 {
            let len = 1 + (r() * 40.0) as usize;
            let p_over = [0.5, 0.8, 0.95][case % 3];
            let truth: Vec<bool> = (0..len).map(|_| r() < p_over).collect();
            let hidden: Vec<bool> = (0..len).map(|_| r() < 0.6).collect();
            // Spans that end at every point, and spans that skip some.
            for skip in [1.0, 5.0] {
                let mut j = 3;
                let ends: Vec<usize> = (0..len)
                    .map(|_| {
                        j += 1 + (r() * skip) as usize;
                        j
                    })
                    .collect();
                check_cutoff(&truth, &hidden, &ends);
            }
        }
    }

    /// The same on every stream of `PRUNE_PATIENCE + 2` answers, known or hidden: the code
    /// against the statements `run_exact` and `run_asks` of `Search/CutOff.lean`, which are
    /// proved of a model of it.
    #[test]
    fn cutoff_matches_the_counter_on_every_short_stream() {
        const LEN: usize = PRUNE_PATIENCE + 2;
        let contiguous: [usize; LEN] = std::array::from_fn(|k| 4 + k);
        for bits in 0..1usize << (2 * LEN) {
            let at = |k: usize| bits >> k & 1 == 1;
            let truth: [bool; LEN] = std::array::from_fn(at);
            let hidden: [bool; LEN] = std::array::from_fn(|k| at(LEN + k));
            check_cutoff(&truth, &hidden, &contiguous);
        }
    }

    /// Feed one answer stream to the cut-off, for spans that end at `ends`: it stops where the
    /// plain counter does, and asks only about hidden answers, each at most once.
    fn check_cutoff(truth: &[bool], hidden: &[bool], ends: &[usize]) {
        let len = truth.len();
        // The counter.
        let mut run = 0usize;
        let mut want = len;
        for (k, &over) in truth.iter().enumerate() {
            run = if over { run + 1 } else { 0 };
            if run >= PRUNE_PATIENCE {
                want = k + 1;
                break;
            }
        }
        // The lazy cut-off.
        let mut cut = CutOff::new();
        let mut got = len;
        let mut asked = 0u64;
        for k in 0..len {
            let answer = if hidden[k] && truth[k] {
                Over::Unknown
            } else if truth[k] {
                Over::Yes
            } else if hidden[k] {
                Over::Unknown
            } else {
                Over::No
            };
            let resolve = |q: usize| {
                let q = ends.binary_search(&q).expect("a span's end");
                assert!(
                    hidden[q] && asked >> q & 1 == 0,
                    "asked twice, or needlessly"
                );
                asked |= 1 << q;
                truth[q]
            };
            if cut.push(ends[k], answer, resolve) {
                got = k + 1;
                break;
            }
        }
        assert_eq!(got, want, "{truth:?} {hidden:?}");
    }
}
