//! The pull-order fill of the program's table: endpoint by endpoint, each candidate
//! scored against the best found so far, in parallel blocks when the scan is long, and
//! the plain start-by-start fill it must equal bit for bit.

use super::*;

/// One start the pull-order fill is still extending: its cost is final, its scan has not
/// hit the cut-off, and its span cap has not run out.
struct Start {
    /// The start's index.
    i: usize,
    /// The cost of reaching it and leaving it, `base(i)`, nats.
    base: f64,
    /// Its scan's cut-off.
    cut: CutOff,
    /// The cut-off fired at the endpoint just scored: this start offers no further span.
    stopped: bool,
}

/// The winning candidate at one endpoint so far: its start and what it offers.
pub(super) struct Winner {
    pub(super) i: usize,
    pub(super) s: SpanCandidate,
}

impl Winner {
    /// Whether `s` from start `i` replaces the winner: cheaper, or as cheap from an earlier
    /// start. That is `offer`'s strict `<` over starts taken in increasing order, the
    /// order the push fill offers them in.
    pub(super) fn beaten_by(&self, i: usize, s: &SpanCandidate) -> bool {
        s.cost < self.s.cost || (s.cost == self.s.cost && i < self.i)
    }

    /// The bound a span from start `i` is scored against: only a cost below the winner's
    /// (or equal to it, from an earlier start) can replace it. `next_up` turns "at least
    /// the winner's cost" into "above it" for the earlier starts, which win ties.
    pub(super) fn bound_for(&self, i: usize) -> f64 {
        if i < self.i {
            self.s.cost.next_up()
        } else {
            self.s.cost
        }
    }
}

impl SpanScorer<'_> {
    /// The program's table for the spans between two of `ends` that `lim` allows: at most
    /// `lim.max_span` points, and none passing over a forced vertex ([`Limits::allows`]).
    /// `ends` are indices of the polyline in ascending order, the first and the last among
    /// them; points that are no end keep an infinite cost.
    ///
    /// Filled endpoint by endpoint ("pull"): every `F(i)` a span from `i` to `j` needs is
    /// final before `j` is scored, and the candidates for `j` are scored against the best
    /// one found so far rather than against whatever the table held when the start came
    /// round ("push"). The span most likely to win — the one from the start that won
    /// `j − 1` — is scored first, so the others meet a bound near `F(j)` itself: measured on
    /// the gate set, 99.8% of the G1 cubics the push order fitted could not beat the final
    /// `F(j)`. The bound is the per-candidate test of Killick, Fearnhead & Eckley (2012,
    /// doi:10.1080/01621459.2012.737745) with the best candidate evaluated first, the
    /// ordering Morin & Marsten (1976, doi:10.1287/opre.24.4.611) recommend for fathoming
    /// (see the module overview).
    ///
    /// The table is the push fill's ([`Self::fill_push`]) bit for bit: each span's price is
    /// the same expression of the same final `base(i)`, a winner is replaced only by a
    /// cheaper span or an equal one from an earlier start, and a span is skipped only when
    /// its bound proves it cannot replace the winner. Each start's cut-off sees its spans
    /// in order, one per endpoint, so the scans stop where they did.
    ///
    /// `width(live)`, asked with the number of candidates, says how many threads to share
    /// them with. Shared, a block of [`DP_BLOCK_ENDPOINTS`] endpoints is scored at once
    /// ([`Self::block`]): one task per start runs through the block against the first
    /// start's spans, and the winners are reduced endpoint by endpoint, so the table does
    /// not depend on the widths either.
    ///
    /// A start refused by `lim` at `j` is refused at every later endpoint too (both of its
    /// conditions are monotone in `j`), so it is dropped from `live` for good, exactly as the
    /// push fill's scan from it ends there.
    pub(in crate::multimodel) fn fill(
        &self,
        lim: &Limits,
        ends: &[usize],
        mut width: impl FnMut(usize) -> usize,
    ) -> Table {
        if !self.bounds {
            return self.fill_push(lim, ends);
        }
        let mut tab = Table::new(self.pts.len());
        let mut live: Vec<Start> = Vec::new();
        // `ends[k]` is the endpoint to score next.
        let mut k = 1;
        let mut checked = 0;
        while k < ends.len() {
            // A boundary of a few thousand points is seconds of this loop, and a trace
            // somebody has moved past stops here rather than at the end of it.
            if k >= checked + 64 {
                checked = k;
                inkvec_core::progress::checkpoint();
            }
            let (before, j) = (ends[k - 1], ends[k]);
            self.admit(&tab, &mut live, before);
            live.retain(|st| lim.allows(st.i, j));
            if live.is_empty() {
                k += 1;
                continue;
            }
            let w = if live.len() >= DP_PAR_MIN_LIVE {
                width(live.len()).clamp(1, live.len())
            } else {
                1
            };
            if w < 2 {
                self.endpoint(&mut tab, &mut live, before, j);
                live.retain(|st| !st.stopped);
                k += 1;
            } else {
                let b = DP_BLOCK_ENDPOINTS.min(ends.len() - k);
                self.block(&mut tab, &mut live, before, &ends[k..k + b], w, lim);
                k += b;
            }
        }
        tab
    }

    /// Add start `s` to the candidates once its cost is final (and finite): leaving it makes
    /// it a vertex, which pays its turn.
    fn admit(&self, tab: &Table, live: &mut Vec<Start>, s: usize) {
        if tab.best[s].is_finite() {
            let base = tab.best[s]
                + if s > 0 {
                    vertex_cost(self.tan, s, self.cfg)
                } else {
                    0.0
                };
            live.push(Start {
                i: s,
                base,
                cut: CutOff::new(),
                stopped: false,
            });
        }
    }

    /// The start among `live` that won the endpoint `before`, which most often wins the next
    /// one too; the latest start when it is gone.
    fn guess(tab: &Table, live: &[Start], before: usize) -> usize {
        live.iter()
            .position(|st| st.i == tab.from[before])
            .unwrap_or(live.len() - 1)
    }

    /// Endpoint `j`, the next after `before`, on this thread: the guess first, unbounded, then
    /// every other start against the winner so far; the winner goes into the table.
    fn endpoint(&self, tab: &mut Table, live: &mut [Start], before: usize, j: usize) {
        let guess = Self::guess(tab, live, before);
        let mut win = {
            let st = &mut live[guess];
            let s = self.score(st, j, f64::INFINITY);
            Winner { i: st.i, s }
        };
        for (k, st) in live.iter_mut().enumerate() {
            if k == guess {
                continue;
            }
            let s = self.score(st, j, win.bound_for(st.i));
            if win.beaten_by(st.i, &s) {
                win = Winner { i: st.i, s };
            }
        }
        self.step(tab, win.i, j, win.s);
    }

    /// The endpoints `ends`, the first of them the next after `before`, on `w` threads.
    ///
    /// 1. The guess (the start that won `before`) runs through the block unbounded: its
    ///    span at each endpoint is a real candidate, so its cost bounds `F` there.
    /// 2. Every other start of `live` (all before the block, so all final) runs through the
    ///    block as one task, each span scored against the guess's at that endpoint, and
    ///    keeps only the spans that beat it.
    /// 3. Endpoint by endpoint, on this thread: the winner among those, and among the
    ///    starts inside the block, which become final one by one and are scored here
    ///    against the running winner.
    ///
    /// Every start's cut-off sees its spans in order, as in [`Self::endpoint`].
    fn block(
        &self,
        tab: &mut Table,
        live: &mut Vec<Start>,
        before: usize,
        ends: &[usize],
        w: usize,
        lim: &Limits,
    ) {
        let reaches = |st: &Start, j: usize| !st.stopped && lim.allows(st.i, j);
        let guess = Self::guess(tab, live, before);
        let mut first: Vec<Option<Winner>> = ends.iter().map(|_| None).collect();
        {
            let st = &mut live[guess];
            for (&j, slot) in ends.iter().zip(&mut first) {
                if !reaches(st, j) {
                    break;
                }
                let s = self.score(st, j, f64::INFINITY);
                *slot = Some(Winner { i: st.i, s });
            }
        }
        let found: Vec<Vec<(usize, usize, SpanCandidate)>> =
            inkvec_core::progress::detached(|| {
                without_dp_cap_override(|| {
                    use rayon::prelude::*;
                    let _helpers = BusyThreads::claim(w - 1);
                    live.par_iter_mut()
                        .enumerate()
                        .filter(|(k, _)| *k != guess)
                        .map(|(_, st)| {
                            let mut out = Vec::new();
                            for (k, (&j, first)) in ends.iter().zip(&first).enumerate() {
                                if !reaches(st, j) {
                                    break;
                                }
                                let bound =
                                    first.as_ref().map_or(f64::INFINITY, |f| f.bound_for(st.i));
                                let s = self.score(st, j, bound);
                                if first.as_ref().is_none_or(|f| f.beaten_by(st.i, &s)) {
                                    out.push((k, st.i, s));
                                }
                            }
                            out
                        })
                        .collect()
                })
            });
        let mut by_end: Vec<Vec<(usize, SpanCandidate)>> =
            ends.iter().map(|_| Vec::new()).collect();
        for (k, i, s) in found.into_iter().flatten() {
            by_end[k].push((i, s));
        }

        let mut inner: Vec<Start> = Vec::new();
        for (k, (first, found)) in first.into_iter().zip(by_end).enumerate() {
            let j = ends[k];
            if k > 0 {
                self.admit(tab, &mut inner, ends[k - 1]);
            }
            let mut win = first;
            for (i, s) in found {
                if win.as_ref().is_none_or(|w| w.beaten_by(i, &s)) {
                    win = Some(Winner { i, s });
                }
            }
            for st in inner.iter_mut() {
                if !reaches(st, j) {
                    continue;
                }
                let bound = win.as_ref().map_or(f64::INFINITY, |w| w.bound_for(st.i));
                let s = self.score(st, j, bound);
                if win.as_ref().is_none_or(|w| w.beaten_by(st.i, &s)) {
                    win = Some(Winner { i: st.i, s });
                }
            }
            if let Some(win) = win {
                self.step(tab, win.i, j, win.s);
            }
        }
        live.retain(|st| !st.stopped);
        inner.retain(|st| !st.stopped);
        live.extend(inner);
    }

    /// Score the span `st.i..j` against `best`, feed the start's cut-off, and return what
    /// it offers.
    #[inline(always)]
    fn score(&self, st: &mut Start, j: usize, best: f64) -> SpanCandidate {
        let t = self.terms(st.i, j, self.bound(st.base, best));
        let over = t.over;
        let s = self.resolve(st.i, j, st.base, best, t);
        let i = st.i;
        st.stopped = st.cut.push(j, over, |k| self.cubic_over(i, k));
        s
    }

    /// The program's table filled start by start, every span scored in full: the program
    /// as it was before the bounds, kept for the debug dump (which prints every span in
    /// this order), for the research free cubic, and as the tests' reference. The scan from
    /// `i` ends at the span cap or at the first forced vertex after `i`, whichever is first.
    pub(super) fn fill_push(&self, lim: &Limits, ends: &[usize]) -> Table {
        let mut tab = Table::new(self.pts.len());
        for (at, &i) in ends.iter().enumerate() {
            inkvec_core::progress::checkpoint();
            if !tab.best[i].is_finite() {
                continue;
            }
            let base = tab.best[i]
                + if i > 0 {
                    vertex_cost(self.tan, i, self.cfg)
                } else {
                    0.0
                };
            let mut cut = CutOff::new();
            let last = i.saturating_add(lim.max_span).min(lim.wall_after(i));
            for &j in ends[at + 1..].iter().take_while(|&&j| j <= last) {
                let t = self.terms(i, j, Bound::NONE);
                let over = t.over;
                let s = self.resolve(i, j, base, f64::INFINITY, t);
                self.step(&mut tab, i, j, s);
                if cut.push(j, over, |k| self.cubic_over(i, k)) {
                    break;
                }
            }
        }
        tab
    }
}
