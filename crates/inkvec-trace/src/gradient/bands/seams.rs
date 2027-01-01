//! Seams through smooth shading on a picture that was a JPEG: moved to where they belong, or gone.
//!
//! Runs once after [`super::recut`].
//!
//! # The problem
//!
//! The palette cuts a shaded band into strips, and gives the end where it fades into its neighbour
//! to the neighbour. The merger puts whole strips together, and the re-cut paints an area again only
//! where its fills miss enough. A band a few pixels wide misses too little for that: the cut stayed
//! where the noise had put it, and was drawn as teeth across the cuff of `noto-emoji/emoji_u1f9be`.
//!
//! # The method
//!
//! A pixel cannot tell a faint edge from the codec's noise. The whole border can: the noise averages
//! out along it, a step does not. [`jump`] is how far the colour steps across a border on average,
//! beyond how fast it runs on either side. White drops on pale snow
//! (`noto-emoji/emoji_u1f3c2_1f3fd`) step by 10 levels, which each of their pixels takes for
//! noise; cuts through shading step by 1 to 3.
//!
//! For each pair of components with a stretch of border beside no edge, the longest first:
//!
//! 1. **It moves** if nothing steps along that stretch ([`MOVES`]). Both fills and the pixels
//!    between them settle in turns ([`Pair::settle`]): from where the border is, and from each side
//!    taken [`REACH`] px further, which is how a band finds its faded end.
//! 2. **It goes** if nothing steps along the whole border ([`ONE`]): one fill takes both.
//!
//! Each only if cheaper by the re-cut's cost, with a border's length charged as in
//! [`crate::gradient::borders`].
//!
//! # Measured
//!
//! 237 emoji as JPEGs, none seen before the rule was final: 41 change, and places that look wrong
//! fall by 0.15 a picture (95 % sure of 0.06 to 0.26), on 18 and up on 6. Teeth hold: down on 16,
//! up on 14. Without the test for a step the snowboarder's drops went, and with it only for step 2
//! the frame of the goggles turned white.
//!
//! The trace from which a JPEG is repaired a second time is left as it is (`MergeBudget::draft`).
//! A border moved there changes the picture that the last trace sees, for better or worse as it
//! falls: the scales of a mermaid's tail went.

use super::recut::{thick, RIMLESS};
use super::*;
use crate::gradient::borders::{self, sides};
use std::collections::BTreeMap;

/// Most that the colour may step across a border for one shape to lie on both sides, levels.
const ONE: f64 = 3.0;
/// The same across the stretch beside no edge, for the border to move.
const MOVES: f64 = 5.0;
/// How far a side is taken past the border to find where it ends, px.
const REACH: usize = 12;
/// Turns that the fills and the border get to settle.
const TURNS: usize = 2;
/// How deep the colour's run is read on either side of a border, px.
const DEEP: usize = 4;
/// Fewest pairs of pixels that tell a step.
const TELLING: f64 = 4.0;
/// Fits a pair is charged for.
const FITS_PER_PAIR: u64 = 8;

/// The border of two components, as pairs of neighbours, the first in the lower one.
#[derive(Default)]
struct Seam {
    all: Vec<(usize, usize)>,
    /// Those beside no edge, both sides being thicker there than a rim.
    calm: Vec<(usize, usize)>,
}

/// Move the borders that lie in smooth shading, or drop them (module docs).
pub(super) fn settle(m: &mut Agglomeration) {
    if !m.fitter.damaged() || !m.inner_blends || m.budget.draft || m.budget.stop.is_some() {
        return;
    }
    for ((a, b), mut seam) in seams(m) {
        // An earlier pair may have moved it.
        let still = |&(p, q): &(usize, usize)| m.group[p] == a && m.group[q] == b;
        seam.all.retain(still);
        seam.calm.retain(still);
        let sizes = [a, b].map(|c| m.members[c as usize].len());
        if seam.calm.len() < RIMLESS as usize
            || *sizes.iter().min().unwrap() < 2 * MIN_GRADIENT_PIXELS
        {
            continue;
        }
        let one = jump(m, &seam.all) <= ONE;
        let moves = jump(m, &seam.calm) <= MOVES;
        let work = FITS_PER_PAIR.saturating_mul(union_work(sizes[0] + sizes[1]));
        if !(one || moves) || m.budget.out_of_time() || !m.budget.charge(work) {
            continue;
        }
        let pair = Pair::of(m, [a, b]);
        let was = pair.split(m.group.clone(), [a, b].map(|c| m.fits[c as usize].clone()));
        let old = was.cost;
        let mut best = if moves {
            pair.moved(&was, &seam)
        } else {
            pair.whole()
        };
        if one && moves {
            let whole = pair.whole();
            if whole.cost < best.cost {
                best = whole;
            }
        }
        if best.cost < old - m.fitter.lambda {
            let all = pair.all;
            adopt(m, [a, b], &all, best);
        }
    }
}

/// The borders with a calm stretch, the longest stretch first.
fn seams(m: &Agglomeration) -> Vec<((u32, u32), Seam)> {
    let f = &m.fitter;
    let mut of: BTreeMap<(u32, u32), Seam> = BTreeMap::new();
    for p in 0..m.group.len() {
        let right = (p % f.w + 1 < f.w).then_some(p + 1);
        let below = (p + f.w < m.group.len()).then_some(p + f.w);
        for q in [right, below].into_iter().flatten() {
            let (a, b) = (m.group[p], m.group[q]);
            if a == b {
                continue;
            }
            let pair = if a < b { (p, q) } else { (q, p) };
            let seam = of.entry((a.min(b), a.max(b))).or_default();
            seam.all.push(pair);
            let calm =
                regions::smooth_step(f.rgb[p], f.rgb[q]) || !(f.beside_edge(p) || f.beside_edge(q));
            if calm && thick(m, p, q) && thick(m, q, p) {
                seam.calm.push(pair);
            }
        }
    }
    let mut out: Vec<_> = of.into_iter().collect();
    out.retain(|(_, s)| s.calm.len() >= RIMLESS as usize);
    out.sort_by_key(|(pair, s)| (std::cmp::Reverse(s.calm.len()), *pair));
    out
}

/// How far the colour steps on average across the `border`, levels, in the channel that steps most,
/// beyond what it runs by on either side. Infinite where too few pairs tell.
fn jump(m: &Agglomeration, border: &[(usize, usize)]) -> f64 {
    let (w, h) = (m.fitter.w, m.fitter.h);
    let (mut sum, mut n) = ([0.0f64; 3], 0.0f64);
    for &(p, q) in border {
        let by = q as isize - p as isize;
        let (at, end) = if by.abs() == 1 {
            (p % w, w)
        } else {
            (p / w, h)
        };
        if at <= DEEP || at + DEEP + 1 >= end {
            continue;
        }
        let step = |from: usize, k: usize| from.wrapping_add_signed(k as isize * by);
        let back = |k: usize| p.wrapping_add_signed(-(k as isize) * by);
        let deep = |to: &dyn Fn(usize) -> usize, own: u32| {
            (1..=DEEP).take_while(|&k| m.group[to(k)] == own).count()
        };
        let (left, right) = (deep(&back, m.group[p]), deep(&|k| step(q, k), m.group[q]));
        if left < 2 || right < 2 {
            continue;
        }
        for (c, sum) in sum.iter_mut().enumerate() {
            let v = |k: usize| f64::from(m.fitter.rgb[k][c]);
            // One pixel off the border on either side, so that a blurred step counts whole.
            let (near, far) = (v(back(1)), v(step(q, 1)));
            let run = |a: f64, b: f64, deep: usize| (deep > 2).then(|| (b - a) / (deep - 1) as f64);
            let runs = [
                run(v(back(left)), near, left),
                run(far, v(step(q, right)), right),
            ];
            let known = runs.iter().flatten().count().max(1) as f64;
            *sum += far - near - 3.0 * runs.iter().flatten().sum::<f64>() / known;
        }
        n += 1.0;
    }
    if n < TELLING {
        return f64::INFINITY;
    }
    255.0 * sum.iter().map(|s| (s / n).abs()).fold(0.0, f64::max)
}

/// Two components that share a border.
struct Pair<'a> {
    m: &'a Agglomeration<'a>,
    ids: [u32; 2],
    /// The pixels of both, ascending, and those that are evidence.
    all: Vec<usize>,
    seen: Vec<usize>,
}

/// Who has which pixel, and what that costs.
struct Split {
    group: Vec<u32>,
    /// The fill of each side; of the first alone where it has everything.
    fits: Vec<FillFit>,
    cost: f64,
}

impl<'a> Pair<'a> {
    fn of(m: &'a Agglomeration<'a>, ids: [u32; 2]) -> Self {
        let mut all: Vec<usize> = (ids.iter())
            .flat_map(|&c| m.members[c as usize].iter().copied())
            .collect();
        all.sort_unstable();
        let inside = |p: usize| ids.contains(&m.group[p]);
        let seen = (all.iter().copied())
            .filter(|&p| m.fitter.is_evidence(p, inside))
            .collect();
        Self { m, ids, all, seen }
    }

    fn fill_price(&self, fit: &FillFit) -> f64 {
        let f = &self.m.fitter;
        f.lambda * fit.model.params() + self.m.shape_price() * f.shapes(&fit.model)
    }

    /// What `fit` costs for side `k` of `group`.
    fn side_cost(&self, group: &[u32], fit: &FillFit, k: usize) -> f64 {
        let eval = fit.model.eval();
        let own = self.seen.iter().filter(|&&p| group[p] == self.ids[k]);
        self.fill_price(fit) + own.map(|&p| self.m.fitter.misfit(&eval, p)).sum::<f64>()
    }

    /// `group` with one fill to a side, priced.
    fn split(&self, group: Vec<u32>, fits: [FillFit; 2]) -> Split {
        let w = self.m.fitter.w;
        let pairs = (self.all.iter())
            .flat_map(|&p| {
                let right = (p % w + 1 < w).then_some(p + 1);
                let below = (p + w < group.len()).then_some(p + w);
                [right, below].into_iter().flatten().map(move |q| (p, q))
            })
            .filter(|&(p, q)| group[p] != group[q] && self.ids.contains(&group[q]))
            .count();
        let cost = borders::price(pairs)
            + self.side_cost(&group, &fits[0], 0)
            + self.side_cost(&group, &fits[1], 1);
        let fits = fits.into();
        Split { group, fits, cost }
    }

    fn pixels(&self, group: &[u32], k: usize) -> Vec<usize> {
        let own = |p: &&usize| group[**p] == self.ids[k];
        self.all.iter().filter(own).copied().collect()
    }

    /// A fill for the pixels `px` that `group` gives side `k`.
    fn fit(&self, group: &[u32], px: &[usize], k: usize) -> FillFit {
        let spaces = self.m.spaces(&self.ids.map(|c| c as usize));
        let id = self.ids[k];
        self.m.fitter.fit(group, [px, &[]], id, id, true, spaces)
    }

    /// One fill for both.
    fn whole(&self) -> Split {
        let mut group = self.m.group.clone();
        self.all.iter().for_each(|&p| group[p] = self.ids[0]);
        let fit = self.fit(&group, &self.all, 0);
        let cost = self.side_cost(&group, &fit, 0);
        let fits = vec![fit];
        Split { group, fits, cost }
    }

    /// The cheapest place for the border: from where it `was`, and from either side taken
    /// [`REACH`] px past the `seam`.
    fn moved(&self, was: &Split, seam: &Seam) -> Split {
        let mut best = self.settle(&was.group, [&was.fits[0], &was.fits[1]].map(Clone::clone));
        for k in 0..2 {
            let past = seam.calm.iter().map(|&(p, q)| if k == 0 { q } else { p });
            let group = self.taken_further(&was.group, past.collect(), k);
            let mut fits = [&was.fits[0], &was.fits[1]].map(Clone::clone);
            fits[k] = self.fit(&group, &self.pixels(&group, k), k);
            if !fits[k].model.is_gradient() {
                continue;
            }
            let new = self.settle(&group, fits);
            if new.cost < best.cost {
                best = new;
            }
        }
        best
    }

    /// `group` with side `k` grown [`REACH`] px into the other from the pixels `ring`.
    fn taken_further(&self, group: &[u32], mut ring: Vec<usize>, k: usize) -> Vec<u32> {
        let (w, h) = (self.m.fitter.w, self.m.fitter.h);
        let (own, other) = (self.ids[k], self.ids[1 - k]);
        let mut group = group.to_vec();
        for _ in 0..REACH {
            let mut next = Vec::new();
            for p in ring {
                if group[p] == other {
                    group[p] = own;
                    next.extend(sides(p, w, h).filter(|&q| group[q] == other));
                }
            }
            ring = next;
        }
        group
    }

    /// The pixels take the better of the two fills, then the fills their pixels, for as long as that
    /// is cheaper and [`TURNS`] at most.
    fn settle(&self, group: &[u32], fits: [FillFit; 2]) -> Split {
        let f = &self.m.fitter;
        let mut now = self.split(group.to_vec(), fits);
        for _ in 0..TURNS {
            let mut group = now.group.clone();
            let models = [&now.fits[0].model, &now.fits[1].model];
            let size = (f.w, f.h);
            if !borders::trade(
                &mut group,
                self.ids,
                &self.all,
                f.rgb,
                size,
                models,
                f.sigma_noise,
            ) {
                break;
            }
            let mut fits = [&now.fits[0], &now.fits[1]].map(Clone::clone);
            for (k, fit) in fits.iter_mut().enumerate() {
                let px = self.pixels(&group, k);
                if px.len() < MIN_GRADIENT_PIXELS {
                    return now;
                }
                // Layers are the re-cut's to find.
                if fit.model.glazes().is_empty() {
                    let new = self.fit(&group, &px, k);
                    if self.side_cost(&group, &new, k) < self.side_cost(&group, fit, k) {
                        *fit = new;
                    }
                }
            }
            let new = self.split(group, fits);
            if new.cost >= now.cost {
                break;
            }
            now = new;
        }
        now
    }
}

/// Give the pixels `all` of the components `ids` to them as `new` says.
fn adopt(m: &mut Agglomeration, ids: [u32; 2], all: &[usize], new: Split) {
    let mut parts = [Vec::new(), Vec::new()];
    for &p in all {
        parts[usize::from(new.group[p] == ids[1])].push(p);
    }
    let mut fits = new.fits.into_iter();
    for (c, px) in ids.map(|c| c as usize).into_iter().zip(parts) {
        m.members[c] = px;
        match fits.next() {
            Some(fit) => m.fits[c] = fit,
            None => m.alive[c] = false,
        }
    }
    m.group = new.group;
}
