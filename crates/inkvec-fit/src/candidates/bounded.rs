//! The G1 cubic scored for the dynamic program, which rarely needs its exact residual.
//!
//! [`best_cubic`] scores every admissible root of Levien's quartic in full. The program
//! (`crate::multimodel::scan`) reads the result in three places only — whether the cubic
//! can beat the best candidate at its end, whether it decides the ellipse's price gate,
//! and whether its residual is over the search cut-off's floor — so [`best_cubic_bounded`]
//! stops each root's sum as soon as those are settled ([`Abandon`]), and says which
//! answers it is sure of ([`G1Fit`]).

use super::*;

impl CubicSamples {
    /// No samples yet: the buffer [`Self::refill`] writes into.
    const EMPTY: Self = Self {
        pt: [Point { x: 0.0, y: 0.0 }; MAX_RESIDUAL_SAMPLES],
        t: [0.0; MAX_RESIDUAL_SAMPLES],
        s2: [0.0; MAX_RESIDUAL_SAMPLES],
        len: 0,
        weight: 0.0,
    };

    /// [`Self::new`] into this buffer, for a span with an interior point: the same
    /// samples, parameters, variances, count and weight, bit for bit, without building and
    /// moving a fresh 1 KiB value per span. The padding up to the next whole group of
    /// [`LANES`] is zeroed as `new` leaves it; entries past that are never read.
    fn refill(&mut self, pts: &[Point], sigma: &[f64], s: &[f64], i: usize, j: usize) {
        let interior = j.saturating_sub(i + 1);
        debug_assert!(interior > 0);
        let count = interior.min(MAX_RESIDUAL_SAMPLES);
        let span = (s[j] - s[i]).max(1e-12);
        self.len = count;
        self.weight = interior as f64 / count as f64;
        for m in 0..count {
            let k = i + 1 + sample_offset(m, interior, count);
            let k = k.min(j - 1);
            let sg = sigma[k].max(1e-6);
            (self.pt[m], self.t[m], self.s2[m]) = (pts[k], (s[k] - s[i]) / span, sg * sg);
        }
        for m in count..count.next_multiple_of(LANES) {
            (self.pt[m], self.t[m], self.s2[m]) = (Point::new(0.0, 0.0), 0.0, 0.0);
        }
    }

    /// [`Self::chi2`] with a second way to stop: as soon as the partial sum shows the
    /// dynamic program has no use for this root's exact residual ([`Abandon::drops`]).
    ///
    /// The terms are the same expressions summed in the same order as [`Self::chi2`], so a
    /// root that runs to the end has its residual bit for bit. What comes back with
    /// [`RootEnd::Best`] or [`RootEnd::Bound`] is a partial sum, a lower bound on the
    /// residual because every term is non-negative.
    fn chi2_until(&self, cb: &Cubic, best: f64, ab: &Abandon) -> (f64, RootEnd) {
        let mut acc = 0.0;
        for m in (0..self.len).step_by(LANES) {
            #[cfg(test)]
            count_projections();
            let d2 = cb.dist2_lanes(lanes(&self.pt, m), lanes(&self.t, m));
            for (q, d2) in d2.iter().enumerate().take(self.len - m) {
                acc += self.weight * d2 / self.s2[m + q];
                if acc >= best {
                    return (acc, RootEnd::Best);
                }
                if acc >= ab.trigger && ab.drops(acc) {
                    return (acc, RootEnd::Bound);
                }
            }
        }
        (acc, RootEnd::Done)
    }
}

/// How the scoring of one root of [`best_cubic_bounded`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RootEnd {
    /// Every sample was summed: the residual is exact.
    Done,
    /// The partial sum reached the best root's residual, the rule [`best_cubic`] has.
    Best,
    /// The partial sum proved the programme cannot use this root ([`Abandon::drops`]).
    Bound,
}

/// When the dynamic program no longer needs a G1 cubic's exact residual: the bound half of
/// branch and bound inside a dynamic program, applied one candidate at a time, with the
/// residual abandoned early as its partial sum grows.
///
/// - Morin, T. L. & Marsten, R. E. (1976), "Branch-and-bound strategies for dynamic
///   programming", *Operations Research* 24(4):611–627, doi:10.1287/opre.24.4.611:
///   discard a state whose relaxation (a lower bound) already exceeds the best known
///   solution.
/// - Killick, R., Fearnhead, P. & Eckley, I. A. (2012), "Optimal detection of changepoints
///   with a linear computational cost", *JASA* 107:1590–1598,
///   doi:10.1080/01621459.2012.737745: in optimal partitioning, a candidate last change
///   `τ` with `F(τ) + C(τ..t) ≥ F(t)` cannot be the minimiser at `t`. Only this
///   per-candidate test is used; PELT's permanent pruning needs its condition (4), which
///   the fixed-tangent G1 costs here violate (a sub-span often has no admissible cubic).
/// - Rakthanmanon, T. et al. (2012), "Searching and mining trillions of time series
///   subsequences under dynamic time warping", *KDD '12* 262–270,
///   doi:10.1145/2339530.2339576, §4.1.3: stop summing a distance of non-negative terms
///   once the partial sum exceeds the best so far.
///
/// Adapted: the "best so far" is the table's cost of reaching the span's end, and the
/// residual is dropped once the partial sum settles both uses the programme always makes of
/// it: the cubic cannot be accepted, and it cannot decide the ellipse's price gate. The third,
/// the search cut-off's "over" test, is rarely needed and never waited for: a sum dropped
/// before it is settled says so ([`G1Fit::Dead`]), and the cut-off asks again if it must.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Abandon {
    /// A lower bound (px-free nats) on the cost of reaching the span's start and leaving it.
    base: f64,
    /// An upper bound on the table's cost at the span's end when the span is offered.
    best: f64,
    /// `λ·params_cubic()`, the cubic's parameter price.
    cubic_floor: f64,
    /// The partial sum must reach this before a root may be dropped; non-zero where the
    /// ellipse is still in play and the cubic's cost could otherwise decide its gate.
    gate: f64,
    /// The search cut-off's per-span floor, when its answer is of use (the line is over);
    /// `−∞` when it is not. It never holds a sum open: see [`G1Fit::Dead`].
    over_floor: f64,
    /// Only the cut-off's answer is wanted ([`Abandon::over_only`]), so a root may be
    /// dropped only once `½·acc` exceeds the floor.
    only_over: bool,
    /// Cheap pre-test on the partial sum below which [`Self::drops`] is not asked. It only
    /// saves arithmetic: any value is exact, a poor one merely drops later.
    trigger: f64,
}

impl Abandon {
    /// Never drop a root: [`best_cubic_bounded`] is then [`best_cubic`].
    pub(crate) const NONE: Abandon = Abandon {
        base: 0.0,
        best: f64::INFINITY,
        cubic_floor: 0.0,
        gate: 0.0,
        over_floor: f64::NEG_INFINITY,
        only_over: false,
        trigger: f64::INFINITY,
    };

    /// The bound for one candidate span: `base` at most the cost of reaching its start,
    /// `best` at least the table's value at its end, `gate` and `over_floor` as the fields.
    pub(crate) fn new(base: f64, best: f64, cubic_floor: f64, gate: f64, over_floor: f64) -> Self {
        let dead_at = 2.0 * (best - base - cubic_floor);
        let trigger = if best == f64::INFINITY {
            f64::INFINITY
        } else {
            // A little under each threshold, so rounding in this estimate never delays a
            // drop by more than a sample or two; the exact test is `drops`.
            let t = dead_at.max(gate);
            t - 1e-9 * t.abs()
        };
        Abandon {
            base,
            best,
            cubic_floor,
            gate,
            over_floor,
            only_over: false,
            trigger,
        }
    }

    /// Only the cut-off's "over" answer is wanted: the cubic is already known dead.
    pub(crate) fn over_only(over_floor: f64) -> Self {
        Abandon {
            base: 0.0,
            best: f64::NEG_INFINITY,
            cubic_floor: 0.0,
            gate: 0.0,
            over_floor,
            only_over: true,
            trigger: 2.0 * over_floor,
        }
    }

    /// Whether a root whose residual is at least `acc` costs at least `best`, whatever its
    /// wobble: `cost = ((base + ½χ²) + floor) + wobble ≥ (base + ½·acc) + floor` term by
    /// term, because IEEE addition is monotone and `χ² ≥ acc`, `wobble ≥ 0`.
    #[inline]
    fn dead(&self, acc: f64) -> bool {
        self.base + 0.5 * acc + self.cubic_floor >= self.best
    }

    /// A root with partial residual `acc` can be dropped: dead, clear of the ellipse gate,
    /// and over the cut-off floor where nothing else is asked.
    #[inline]
    fn drops(&self, acc: f64) -> bool {
        self.dead(acc) && acc >= self.gate && (!self.only_over || 0.5 * acc > self.over_floor)
    }
}

/// What [`best_cubic_bounded`] found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum G1Fit {
    /// No admissible arms (or a degenerate chord): [`best_cubic`]'s `None`.
    Untried,
    /// [`best_cubic`]'s answer, bit for bit: `(χ², d0, d1)`.
    Exact(f64, f64, f64),
    /// Admissible arms exist, but the best of them costs at least [`Abandon`]'s `best` and
    /// cannot decide the ellipse gate. `over` is whether its residual exceeds the cut-off
    /// floor (meaningful only where the floor was given): `None` when a root was dropped
    /// before its sum settled that, for the caller to ask again only if it needs to know.
    Dead { over: Option<bool> },
}

/// [`best_cubic`] with subsampling, for the dynamic program, stopping each root's residual
/// as soon as [`Abandon`] says the programme cannot use it.
///
/// The roots are scored in the quartic's order with the same summation as [`best_cubic`].
/// The answer is [`G1Fit::Exact`] exactly when it is provably [`best_cubic`]'s own:
///
/// - no root was dropped by the bound: then this *is* [`best_cubic`]'s loop;
/// - or the best completed root `v` is not dead. A dropped root `r` has
///   `(base + ½·acc_r) + floor ≥ best`, so `χ²_r ≥ acc_r > v` by monotonicity; `v` is
///   smaller than every dropped root, and among the rest the loop is [`best_cubic`]'s
///   (first minimum wins).
///
/// Otherwise every root is dead, so the cubic cannot be accepted, and each dropped root
/// passed the ellipse-gate test. A completed dead root that did not (a narrow band of
/// rounding, never seen in practice) sends the call back to [`best_cubic`], so no case is
/// guessed. `over` of [`G1Fit::Dead`] is exact where it is given. The minimum is over the
/// floor exactly when every root is, so one completed root at or below the floor answers no;
/// if there is none, a root dropped at or below the floor leaves it unsettled (`None`), and
/// otherwise every root, dropped or completed, exceeded it.
///
/// A pair repeating an earlier one bit for bit ([`Arms::repeats`]) is the same cubic with
/// the same partial sums, and is skipped, which changes nothing. The best can only have
/// fallen since the original was scored and the [`Abandon`] is the same, so: an original
/// that completed passed every `drops` test and reached its sum, so the repeat ends on
/// the best test or completes with the same sum, neither of which changes the best (a
/// strict `<`) or the cut-off answer (already recorded); an original that ended on the
/// best test meets that test at or before the same sample, and `drops` was false at every
/// sample before it; an original that was dropped is met by the repeat at the same sample
/// unless the best test ends it first, and `dropped` is already set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn best_cubic_bounded(
    pts: &[Point],
    sigma: &[f64],
    s: &[f64],
    i: usize,
    j: usize,
    t0: Vec2,
    t1: Vec2,
    angles: [f64; 2],
    raw: (f64, f64, f64),
    ab: &Abandon,
) -> G1Fit {
    let exact = || match best_cubic(pts, sigma, s, i, j, t0, t1, raw, true) {
        Some((c, d0, d1)) => G1Fit::Exact(c, d0, d1),
        None => G1Fit::Untried,
    };
    let Some(fr) = g1_frame(pts[i], pts[j], angles[0], angles[1], raw) else {
        return G1Fit::Untried;
    };
    // `CubicSamples::new` declines exactly a span with no interior point; the samples
    // themselves are gathered only once a root is admissible, since a span none of whose
    // roots is reads none of them.
    if j.saturating_sub(i + 1) == 0 {
        return exact();
    }
    PLAN.with_borrow_mut(|plan| score_roots(pts, sigma, s, i, j, t0, t1, &fr, ab, plan, exact))
}

thread_local! {
    /// The sample buffer [`best_cubic_bounded`] refills per span, instead of building a
    /// fresh [`CubicSamples`] each time.
    static PLAN: std::cell::RefCell<CubicSamples> =
        const { std::cell::RefCell::new(CubicSamples::EMPTY) };
}

/// The loop of [`best_cubic_bounded`] over the quartic's roots, the span's samples going
/// into `buf` on the first admissible root (as `CubicSamples::new` would build them) and
/// `exact` the fallback to [`best_cubic`].
#[allow(clippy::too_many_arguments)]
#[inline]
fn score_roots(
    pts: &[Point],
    sigma: &[f64],
    s: &[f64],
    i: usize,
    j: usize,
    t0: Vec2,
    t1: Vec2,
    fr: &G1Frame,
    ab: &Abandon,
    buf: &mut CubicSamples,
    exact: impl Fn() -> G1Fit,
) -> G1Fit {
    let mut filled = false;
    let mut best: Option<(f64, f64, f64)> = None;
    let mut admissible = false;
    let mut dropped = false;
    let mut over = Some(true);
    let arms = arms_from_moments(fr.th0, fr.th1, fr.area, fr.mx);
    for (k, (d0, d1)) in arms.iter().enumerate() {
        if d0 > MAX_ARM || d1 > MAX_ARM {
            continue;
        }
        admissible = true;
        if arms.repeats(k) {
            continue;
        }
        let cb = Cubic::from_arms(pts[i], pts[j], t0, t1, fr.chord, d0, d1);
        if !filled {
            buf.refill(pts, sigma, s, i, j);
            filled = true;
        }
        let (chi2, end) = buf.chi2_until(&cb, best.map_or(f64::INFINITY, |b| b.0), ab);
        match end {
            RootEnd::Done => {
                if !chi2.is_finite() {
                    return exact();
                }
                if best.map(|b| chi2 < b.0).unwrap_or(true) {
                    best = Some((chi2, d0, d1));
                }
                if 0.5 * chi2 <= ab.over_floor {
                    over = Some(false);
                    // Only the cut-off's answer was wanted, and it is in.
                    if ab.only_over {
                        return G1Fit::Dead { over };
                    }
                }
            }
            RootEnd::Best => {}
            RootEnd::Bound => {
                dropped = true;
                if 0.5 * chi2 <= ab.over_floor && over == Some(true) {
                    over = None;
                }
            }
        }
    }
    if !admissible {
        return G1Fit::Untried;
    }
    match best {
        Some((c, d0, d1)) if !dropped || !ab.dead(c) => G1Fit::Exact(c, d0, d1),
        Some((c, _, _)) if c < ab.gate => exact(),
        _ => G1Fit::Dead { over },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random spans of noisy arcs, S-bends, corners and straight runs, as
    /// `(points, sigma, arc lengths, i, j, t0, t1)`.
    #[allow(clippy::type_complexity)]
    fn random_spans() -> Vec<(Vec<Point>, Vec<f64>, Vec<f64>, usize, usize, Vec2, Vec2)> {
        let mut st = 11u64;
        let mut rnd = || {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut out = Vec::new();
        for case in 0..600 {
            let n = 3 + (rnd() * 90.0) as usize;
            let bend = 4.0 * rnd() - 2.0;
            let wave = if case % 3 == 0 { 3.0 * rnd() } else { 0.0 };
            let noise = [0.0, 0.05, 0.4][case % 3];
            let pts: Vec<Point> = (0..n)
                .map(|k| {
                    let u = k as f64 / (n - 1) as f64;
                    let y = bend * 20.0 * u * (1.0 - u)
                        + wave * (u * 9.0).sin()
                        + noise * (rnd() - 0.5);
                    Point::new(40.0 * u, y)
                })
                .collect();
            let sigma: Vec<f64> = (0..n).map(|_| 0.05 + 0.3 * rnd()).collect();
            let s = crate::tangents::arc_lengths(&pts);
            let t0 = unit(pts[1] - pts[0]).unwrap_or(Vec2 { x: 1.0, y: 0.0 });
            let t1 = unit(pts[n - 1] - pts[n - 2]).unwrap_or(Vec2 { x: 1.0, y: 0.0 });
            // Tangents off by up to fifteen degrees, as an estimator's can be.
            let turn = |v: Vec2, a: f64| Vec2 {
                x: v.x * a.cos() - v.y * a.sin(),
                y: v.x * a.sin() + v.y * a.cos(),
            };
            let (a0, a1) = (0.5 * (rnd() - 0.5), 0.5 * (rnd() - 0.5));
            out.push((pts, sigma, s, 0, n - 1, turn(t0, a0), turn(t1, a1)));
        }
        out
    }

    /// With no bound, the bounded scoring is `best_cubic` itself; with bounds, whatever it
    /// calls exact is `best_cubic`'s answer bit for bit, whatever it calls dead costs at
    /// least the bound and clears the ellipse gate, and its "over" answer is exact.
    #[test]
    fn best_cubic_bounded_is_best_cubic_where_it_matters() {
        let mut dead = 0usize;
        let mut deferred = 0usize;
        let mut exact_under_bound = 0usize;
        for (pts, sigma, s, i, j, t0, t1) in random_spans() {
            let raw = raw_moments_direct(&pts, i, j);
            let want = best_cubic(&pts, &sigma, &s, i, j, t0, t1, raw, true);
            let got = best_cubic_bounded(
                &pts,
                &sigma,
                &s,
                i,
                j,
                t0,
                t1,
                [t0.angle(), t1.angle()],
                raw,
                &Abandon::NONE,
            );
            match (want, got) {
                (None, G1Fit::Untried) => {}
                (Some((c, d0, d1)), G1Fit::Exact(c2, e0, e1)) => {
                    assert_eq!(
                        (c.to_bits(), d0.to_bits(), d1.to_bits()),
                        (c2.to_bits(), e0.to_bits(), e1.to_bits())
                    );
                }
                other => panic!("unbounded disagrees: {other:?}"),
            }
            let Some((c, d0, d1)) = want else {
                continue;
            };
            let lambda = 3.0;
            let cubic_floor = 6.0 * lambda;
            let chord = (pts[j] - pts[i]).norm();
            let wobble =
                Cubic::from_arms(pts[i], pts[j], t0, t1, chord, d0, d1).wobble_penalty(lambda);
            for base in [0.0, 17.25, 4.0e5] {
                let cost = base + 0.5 * c + cubic_floor + wobble;
                // Bounds either side of the cubic's own cost, and on it exactly.
                for best in [cost * 0.5, cost - 1e-9, cost, cost + 1e-9, cost * 1.5 + 1.0] {
                    for gate in [0.0, 2.0 * (lambda + 1e-9 * (best.abs() + lambda))] {
                        for over_floor in [f64::NEG_INFINITY, 0.25 * c, 0.5 * c, 2.0 * c] {
                            let ab = Abandon::new(base, best, cubic_floor, gate, over_floor);
                            match best_cubic_bounded(
                                &pts,
                                &sigma,
                                &s,
                                i,
                                j,
                                t0,
                                t1,
                                [t0.angle(), t1.angle()],
                                raw,
                                &ab,
                            ) {
                                G1Fit::Exact(c2, e0, e1) => {
                                    assert_eq!(
                                        (c.to_bits(), d0.to_bits(), d1.to_bits()),
                                        (c2.to_bits(), e0.to_bits(), e1.to_bits())
                                    );
                                    exact_under_bound += 1;
                                }
                                G1Fit::Dead { over } => {
                                    assert!(cost >= best, "dead but cheaper: {cost} < {best}");
                                    assert!(c >= gate, "dead inside the ellipse gate");
                                    // A settled answer is the true one; an unsettled one
                                    // says so.
                                    if over_floor > f64::NEG_INFINITY {
                                        match over {
                                            Some(o) => assert_eq!(o, 0.5 * c > over_floor),
                                            None => deferred += 1,
                                        }
                                    }
                                    dead += 1;
                                }
                                G1Fit::Untried => panic!("admissible arms went missing"),
                            }
                        }
                    }
                }
            }
            // Only the cut-off's answer.
            for over_floor in [0.1 * c, 0.5 * c, 0.49999 * c, 3.0 * c] {
                let ab = Abandon::over_only(over_floor);
                let over = match best_cubic_bounded(
                    &pts,
                    &sigma,
                    &s,
                    i,
                    j,
                    t0,
                    t1,
                    [t0.angle(), t1.angle()],
                    raw,
                    &ab,
                ) {
                    G1Fit::Exact(c2, ..) => 0.5 * c2 > over_floor,
                    G1Fit::Dead { over } => over.expect("asked for nothing else"),
                    G1Fit::Untried => panic!("admissible arms went missing"),
                };
                assert_eq!(
                    over,
                    0.5 * c > over_floor,
                    "over floor {over_floor}, chi2 {c}"
                );
            }
        }
        assert!(
            dead > 1000 && exact_under_bound > 1000,
            "{dead} dead, {exact_under_bound} exact"
        );
        assert!(deferred > 100, "{deferred} deferred");
    }

    /// [`best_cubic_bounded`] as it was before repeated arm pairs were skipped.
    #[allow(clippy::too_many_arguments)]
    fn best_cubic_bounded_reference(
        pts: &[Point],
        sigma: &[f64],
        s: &[f64],
        i: usize,
        j: usize,
        t0: Vec2,
        t1: Vec2,
        angles: [f64; 2],
        raw: (f64, f64, f64),
        ab: &Abandon,
    ) -> G1Fit {
        let exact = || match best_cubic_reference(pts, sigma, s, i, j, t0, t1, raw, true) {
            Some((c, d0, d1)) => G1Fit::Exact(c, d0, d1),
            None => G1Fit::Untried,
        };
        let Some(fr) = g1_frame(pts[i], pts[j], angles[0], angles[1], raw) else {
            return G1Fit::Untried;
        };
        if j.saturating_sub(i + 1) == 0 {
            return exact();
        }
        let mut plan: Option<CubicSamples> = None;
        let mut best: Option<(f64, f64, f64)> = None;
        let mut admissible = false;
        let mut dropped = false;
        let mut over = Some(true);
        for (d0, d1) in arms_from_moments(fr.th0, fr.th1, fr.area, fr.mx).iter() {
            if d0 > MAX_ARM || d1 > MAX_ARM {
                continue;
            }
            admissible = true;
            let cb = Cubic::from_arms(pts[i], pts[j], t0, t1, fr.chord, d0, d1);
            let plan = plan.get_or_insert_with(|| {
                CubicSamples::new(pts, sigma, s, i, j).expect("the span has an interior point")
            });
            let (chi2, end) = plan.chi2_until(&cb, best.map_or(f64::INFINITY, |b| b.0), ab);
            match end {
                RootEnd::Done => {
                    if !chi2.is_finite() {
                        return exact();
                    }
                    if best.map(|b| chi2 < b.0).unwrap_or(true) {
                        best = Some((chi2, d0, d1));
                    }
                    if 0.5 * chi2 <= ab.over_floor {
                        over = Some(false);
                        if ab.only_over {
                            return G1Fit::Dead { over };
                        }
                    }
                }
                RootEnd::Best => {}
                RootEnd::Bound => {
                    dropped = true;
                    if 0.5 * chi2 <= ab.over_floor && over == Some(true) {
                        over = None;
                    }
                }
            }
        }
        if !admissible {
            return G1Fit::Untried;
        }
        match best {
            Some((c, d0, d1)) if !dropped || !ab.dead(c) => G1Fit::Exact(c, d0, d1),
            Some((c, _, _)) if c < ab.gate => exact(),
            _ => G1Fit::Dead { over },
        }
    }

    /// [`best_cubic`] as it was before repeated arm pairs were skipped.
    #[allow(clippy::too_many_arguments)]
    fn best_cubic_reference(
        pts: &[Point],
        sigma: &[f64],
        s: &[f64],
        i: usize,
        j: usize,
        t0: Vec2,
        t1: Vec2,
        raw: (f64, f64, f64),
        subsample: bool,
    ) -> Option<(f64, f64, f64)> {
        let fr = g1_frame(pts[i], pts[j], t0.angle(), t1.angle(), raw)?;
        let plan = subsample
            .then(|| CubicSamples::new(pts, sigma, s, i, j))
            .flatten();
        let mut best: Option<(f64, f64, f64)> = None;
        for (d0, d1) in arms_from_moments(fr.th0, fr.th1, fr.area, fr.mx).iter() {
            if d0 > MAX_ARM || d1 > MAX_ARM {
                continue;
            }
            let cb = Cubic::from_arms(pts[i], pts[j], t0, t1, fr.chord, d0, d1);
            let chi2 = match &plan {
                Some(p) => p.chi2(&cb, best.map_or(f64::INFINITY, |b| b.0)),
                None => chi2_cubic(pts, sigma, s, i, j, &cb, subsample),
            };
            if best.map(|b| chi2 < b.0).unwrap_or(true) {
                best = Some((chi2, d0, d1));
            }
        }
        best
    }

    fn fit_bits(f: G1Fit) -> (u8, [u64; 3], Option<bool>) {
        match f {
            G1Fit::Untried => (0, [0; 3], None),
            G1Fit::Exact(c, d0, d1) => (1, [c, d0, d1].map(f64::to_bits), None),
            G1Fit::Dead { over } => (2, [0; 3], over),
        }
    }

    /// Skipping repeated arm pairs leaves both scorers bit for bit as they were, under
    /// every kind of bound, on spans whose quartics repeat pairs, including spans with
    /// tangents turned so far that the collapsed pairs (one arm zero) are common.
    /// One buffer refilled span after span, long spans before short ones so stale samples
    /// sit past each new count, holds what a fresh `CubicSamples::new` holds, bit for bit,
    /// everywhere a residual reads, and scores every cubic to the same residual and end.
    #[test]
    fn refilled_samples_are_fresh_samples_bit_for_bit() {
        let spans = random_spans();
        let mut buf = CubicSamples::EMPTY;
        let (mut compared, mut stale) = (0usize, 0usize);
        for round in 0..2 {
            for (pts, sigma, s, i, j, t0, t1) in &spans {
                let (i, j) = if round == 0 {
                    (*i, *j)
                } else {
                    (*i, (*i + 2).max(*j / 2).min(*j))
                };
                let Some(fresh) = CubicSamples::new(pts, sigma, s, i, j) else {
                    continue;
                };
                stale += usize::from(buf.len > fresh.len.next_multiple_of(LANES));
                buf.refill(pts, sigma, s, i, j);
                assert_eq!(
                    (buf.len, buf.weight.to_bits()),
                    (fresh.len, fresh.weight.to_bits())
                );
                for m in 0..fresh.len.next_multiple_of(LANES) {
                    assert_eq!(
                        [buf.pt[m].x, buf.pt[m].y, buf.t[m], buf.s2[m]].map(f64::to_bits),
                        [fresh.pt[m].x, fresh.pt[m].y, fresh.t[m], fresh.s2[m]].map(f64::to_bits)
                    );
                }
                let chord = pts[j] - pts[i];
                for (d0, d1) in [(0.2, 0.3), (0.5, 0.1), (1.1, 0.9)] {
                    let cb =
                        Cubic::from_arms(pts[i], pts[j], *t0, *t1, chord.x.hypot(chord.y), d0, d1);
                    for best in [f64::INFINITY, 1.0] {
                        let ab = Abandon::NONE;
                        let (a, ea) = buf.chi2_until(&cb, best, &ab);
                        let (b, eb) = fresh.chi2_until(&cb, best, &ab);
                        assert_eq!((a.to_bits(), ea), (b.to_bits(), eb));
                        compared += 1;
                    }
                }
            }
        }
        assert!(compared > 2000 && stale > 50, "{compared} {stale}");
    }

    #[test]
    fn skipping_repeated_arms_is_bit_for_bit() {
        let mut spans = random_spans();
        // The same spans with the end tangents swung by up to ±100°: roots go negative.
        let turn = |v: Vec2, a: f64| Vec2 {
            x: v.x * a.cos() - v.y * a.sin(),
            y: v.x * a.sin() + v.y * a.cos(),
        };
        let swung: Vec<_> = spans
            .iter()
            .enumerate()
            .map(|(k, (p, sg, s, i, j, t0, t1))| {
                let a = 1.75 * (((k * 37) % 23) as f64 / 11.0 - 1.0);
                (
                    p.clone(),
                    sg.clone(),
                    s.clone(),
                    *i,
                    *j,
                    turn(*t0, a),
                    turn(*t1, -0.6 * a),
                )
            })
            .collect();
        spans.extend(swung);
        let before = REPEATS_SKIPPED.with(|c| c.get());
        let mut compared = 0usize;
        for (pts, sigma, s, i, j, t0, t1) in &spans {
            let (pts, sigma, s, i, j, t0, t1) = (&pts[..], &sigma[..], &s[..], *i, *j, *t0, *t1);
            let raw = raw_moments_direct(pts, i, j);
            for subsample in [true, false] {
                let want = best_cubic_reference(pts, sigma, s, i, j, t0, t1, raw, subsample);
                let got = best_cubic(pts, sigma, s, i, j, t0, t1, raw, subsample);
                assert_eq!(
                    want.map(|(a, b, c)| [a, b, c].map(f64::to_bits)),
                    got.map(|(a, b, c)| [a, b, c].map(f64::to_bits))
                );
            }
            let c = best_cubic(pts, sigma, s, i, j, t0, t1, raw, true).map_or(10.0, |b| b.0);
            let mut abandons = vec![Abandon::NONE];
            for base in [0.0, 17.25] {
                let cubic_floor = 18.0;
                let cost = base + 0.5 * c + cubic_floor;
                for best in [cost * 0.5, cost - 1e-9, cost, cost + 1e-9, cost * 1.5 + 1.0] {
                    for gate in [0.0, 2.0 * (3.0 + 1e-9 * (best.abs() + 3.0))] {
                        for over_floor in [f64::NEG_INFINITY, 0.25 * c, 0.5 * c, 2.0 * c] {
                            abandons.push(Abandon::new(base, best, cubic_floor, gate, over_floor));
                        }
                    }
                }
            }
            for over_floor in [0.1 * c, 0.5 * c, 3.0 * c] {
                abandons.push(Abandon::over_only(over_floor));
            }
            let angles = [t0.angle(), t1.angle()];
            for ab in &abandons {
                let want =
                    best_cubic_bounded_reference(pts, sigma, s, i, j, t0, t1, angles, raw, ab);
                let got = best_cubic_bounded(pts, sigma, s, i, j, t0, t1, angles, raw, ab);
                assert_eq!(fit_bits(want), fit_bits(got), "span {i}..{j}, {ab:?}");
                compared += 1;
            }
        }
        let skipped = REPEATS_SKIPPED.with(|c| c.get()) - before;
        assert!(
            compared > 10_000 && skipped > 1000,
            "{compared} compared, {skipped} skipped"
        );
    }
}
