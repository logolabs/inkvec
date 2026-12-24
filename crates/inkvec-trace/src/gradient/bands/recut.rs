//! Smooth areas cut again, from the whole down.
//!
//! Runs once after the greedy merge ([`Agglomeration::run`]) and rewrites its components in
//! place, before they are written back to labels.
//!
//! # The problem
//!
//! The merger builds gradients from the bands the palette cut them into, so it can only put
//! whole bands together. Where an artist laid several fading highlights over one flat shape
//! (most of Noto's hair), one band runs through all of them: it is the set of pixels of one
//! colour, and each highlight passes through that colour. No union of such bands is one
//! gradient, so the hair came back in flat strips with a visible step at every seam: on 23 of
//! the 29 gate icons whose files have gradients, 41,191 px of false edge at 512 px.
//!
//! # The method
//!
//! An *area* is a set of components joined by smooth seams ([`regions::is_smooth`]): inside
//! it the colour never jumps, so its cuts are ours and not the artist's. Each area whose
//! fills miss enough is cut again without looking at the bands:
//!
//! 1. **Flats**: the colours that really are flat ([`Area::flats`]) keep their pixels.
//! 2. **Ramps**: what is left falls into connected blobs. Each takes one gradient, or two
//!    where one does not explain it ([`Area::solve`]): two fits compete for the pixels, each
//!    refitted to those it explains better, and the halves are tried again in turn.
//! 3. **Seams**: every pixel then goes to a fill that explains it ([`Area::settle`]), so the
//!    seams lie where the fills meet and not where a band ended. Highlights lie over the
//!    flat, so where several fills explain a pixel the lightest takes it, or the darkest for
//!    shadows; both are tried. Then the seams are straightened within what explains the
//!    pixels ([`Area::straighten`]).
//! 4. **Leftovers**: pixels only their old fill explained keep it.
//!
//! The cut replaces the components only if it is cheaper by the merger's own cost, with every
//! region also charged [`REGION_PARAMS`] numbers for the outline it needs.
//!
//! Inspired by: S. Chakraborty et al. (2025), Image Vectorization via Gradient
//! Reconstruction, Computer Graphics Forum 44(2), doi:10.1111/cgf.70055, whose regions are
//! also bounded by colour jumps first and given gradients second. The competing refits are
//! Lloyd's iteration with gradients for centres: P. S. Bradley, O. L. Mangasarian (2000),
//! k-Plane Clustering, J. Global Optim. 16(1):23–32, doi:10.1023/A:1008324625522.
//!
//! # Measured
//!
//! With the ellipse search and the rim ramp that went in with it (2026-12-24), the 29 gate
//! icons with gradients at 512 px have 23,061 false-edge pixels instead of 41,191, and 5.2 %
//! less colour error; 139 others at 128 px 1.3 % less (standard error 1.2 %). Tried and
//! dropped: extending each ramp until it meets the flat beside it (the same false edges, 2 %
//! more error), and dropping fills whose pixels the others explain (hardly any).

use super::*;
use crate::gradient::eval::FillEval;
use rayon::prelude::*;

/// Numbers a region is charged besides its fill's: roughly the outline it needs.
const REGION_PARAMS: f64 = 8.0;
/// A pixel is explained by a fill within this of it in every channel, before the noise.
const MISFIT: f64 = 1.6 / 255.0;
/// The same for a flat colour: one level of rounding.
const FLAT_MISFIT: f64 = 1.01 / 255.0;
/// How far from a pixel the two flats may be whose soft edge it is part of, px: the reach of
/// the evidence test everywhere else ([`blend_partners`]). 3 gave the same colour error.
const EDGE_REACH: usize = 2;
/// Areas whose fills miss by less than this many nats in all are left alone.
const MIN_MISFIT_COST: f64 = 100.0;
/// One gradient is enough for a blob when it leaves less than this share unexplained.
const UNEXPLAINED: f64 = 0.03;
/// Most times a blob is halved, one half inside the other.
const MAX_SPLITS: usize = 3;
/// Times two fits that compete for a blob are fitted, at most, and how many of those both of
/// the starts get. Racing the starts for 1, 2, 3 rounds or all 7 gave 0.970, 0.971, 0.944 and
/// 0.948 of the merger's colour error on the 29 icons at 512 px, and 0.970, 0.969, 0.970 and
/// 0.979 at 128 px.
const MAX_ROUNDS: usize = 7;
const TRIAL_ROUNDS: usize = 3;
/// Fewest leftover pixels that keep an old fill.
const MIN_KEPT: usize = 6;
/// How far around a pixel on a seam its neighbours' paints are counted, px, and how often.
/// Reach and passes of 0, 2 and 4, 3 and 8, 5 and 16, colour error over the merger's alone:
/// 0.947, 0.948, 0.961, 0.988 on the 29 icons at 512 px and 0.995, 0.986, 0.980, 0.967 on 34
/// others at 128 px, numbers 1.012, 1.002, 1.006, 1.013 and 1.006, 1.001, 1.003, 1.007. From 3
/// on, single icons get a third to twice worse.
const SEAM_REACH: usize = 2;
const SEAM_PASSES: usize = 4;
/// Fits a pixel can take part in: one of its blob, and at each split the rounds of both starts
/// and one of its part.
const FITS_PER_PIXEL: u64 = ((MAX_ROUNDS + TRIAL_ROUNDS + 1) * MAX_SPLITS + 1) as u64;

/// One smooth area.
struct Area<'a> {
    fitter: &'a UnionFitter<'a>,
    /// Its pixels, ascending.
    all: Vec<usize>,
    /// Per image pixel: whether it is in the area.
    inside: Vec<bool>,
    /// Per image pixel: evidence for a fill (interior to the area, and no blend with a colour
    /// outside it).
    evidence: Vec<bool>,
    /// The noise beyond rounding, sRGB units, three deviations.
    noise: f64,
    /// Past this no further split is tried.
    deadline: Option<inkvec_core::clock::Instant>,
}

/// A fill and the pixels it was found on.
struct Paint {
    model: FillModel,
    /// Ascending.
    at: Vec<usize>,
    /// It is a component's old fill, kept for the pixels nothing new explains.
    kept: bool,
}

/// A region of the new cut.
struct Piece {
    px: Vec<usize>,
    fit: FillFit,
    label: u16,
}

/// Cut every smooth area of the merged components again (module docs). Charged to the
/// merger's budget by area, and skipped once that has run out.
pub(super) fn recut(m: &mut Agglomeration) {
    if m.budget.stop.is_some() || m.budget.out_of_time() {
        return;
    }
    let mut areas = smooth_areas(m);
    areas.retain(|a| {
        let n: usize = a.iter().map(|&c| m.members[c].len()).sum();
        m.budget
            .charge(FITS_PER_PIXEL.saturating_mul(union_work(n)))
    });
    if areas.is_empty() {
        return;
    }
    m.fitter.lin.get_or_init(|| linear_image(m.fitter.rgb));
    let merged = &*m;
    let cuts: Vec<Option<Vec<Piece>>> = areas.par_iter().map(|a| cut(merged, a)).collect();
    for (area, pieces) in areas.iter().zip(cuts) {
        let Some(pieces) = pieces else { continue };
        for &c in area {
            m.alive[c] = false;
            m.members[c].clear();
        }
        for piece in pieces {
            let id = m.members.len() as u32;
            for &p in &piece.px {
                m.group[p] = id;
            }
            m.members.push(piece.px);
            m.fits.push(piece.fit);
            m.alive.push(true);
            m.comp_label.push(piece.label);
        }
    }
}

/// The components joined by smooth seams, as lists of two or more, each ascending.
fn smooth_areas(m: &Agglomeration) -> Vec<Vec<usize>> {
    let n = m.members.len();
    let mut seen: Vec<bool> = m.alive.iter().map(|a| !a).collect();
    let mut out = Vec::new();
    for first in 0..n {
        if std::mem::replace(&mut seen[first], true) {
            continue;
        }
        let (mut area, mut at) = (vec![first], 0);
        while at < area.len() {
            let a = area[at];
            at += 1;
            for (&b, &shared) in &m.adj[a] {
                let smooth = shared >= MIN_SHARED_BOUNDARY
                    && regions::is_smooth(&m.adj, &m.smooth, a, b as usize);
                if smooth && !std::mem::replace(&mut seen[b as usize], true) {
                    area.push(b as usize);
                }
            }
        }
        if area.len() > 1 {
            area.sort_unstable();
            out.push(area);
        }
    }
    out
}

/// The new cut of the components `comps`, or `None` where the old one is as cheap.
fn cut(m: &Agglomeration, comps: &[usize]) -> Option<Vec<Piece>> {
    let mut area = Area::of(m, comps);
    let mut paints = area.flats(m, comps);
    let lambda = m.fitter.lambda;
    let price = |fill: &FillModel| lambda * (fill.params() + REGION_PARAMS);
    let old: HashMap<u32, FillEval> = comps
        .iter()
        .map(|&c| (c as u32, m.fits[c].model.eval()))
        .collect();
    let missed: f64 = area
        .seen()
        .map(|p| 0.5 * area.miss(&old[&m.group[p]], p).chi2)
        .sum();
    if missed < MIN_MISFIT_COST {
        return None;
    }
    let old_cost = missed + comps.iter().map(|&c| price(&m.fits[c].model)).sum::<f64>();

    let ramps: Vec<_> = area
        .blobs(&paints)
        .into_par_iter()
        .flat_map(|px| {
            let one = area.fit(&px);
            area.solve(px, one, MAX_SPLITS)
        })
        .collect();
    paints.extend(ramps.into_iter().map(|(at, fit)| Paint {
        model: fit.model,
        at,
        kept: false,
    }));
    let mut settled = area.settle(&paints)?;
    let kept = area.leftovers(m, &old, &paints, &settled.0);
    if !kept.is_empty() {
        paints.extend(kept);
        settled = area.settle(&paints)?;
    }
    let (to, chi2) = settled;
    let mut used = vec![false; paints.len()];
    for &p in &area.all {
        used[to[p] as usize] = true;
    }
    let fills = paints.iter().zip(&used).filter(|q| *q.1);
    let cost = 0.5 * chi2 + fills.map(|q| price(&q.0.model)).sum::<f64>();
    if m.mergedbg {
        eprintln!(
            "  recut {} components, {} px: cost {old_cost:.0} -> {cost:.0} with {} fills",
            comps.len(),
            area.all.len(),
            used.iter().filter(|u| **u).count()
        );
    }
    (cost < old_cost).then(|| area.pieces(m, paints, &to))
}

/// How far a fill is from a pixel.
struct Miss {
    /// Its term in the χ², half a level of rounding forgiven per channel.
    chi2: f64,
    /// The largest channel difference, sRGB units.
    most: f64,
}

/// One gradient per side of a halved blob, with the pixels each took.
type Halves = [(Vec<usize>, FillFit); 2];

/// Where two competing gradients got to.
struct Rounds {
    halves: Halves,
    /// The sides the next round starts from; `None` once no pixel changes sides.
    next: Option<Vec<bool>>,
}

impl<'a> Area<'a> {
    fn of(m: &'a Agglomeration<'a>, comps: &[usize]) -> Self {
        let f = &m.fitter;
        let (w, h) = (f.w, f.h);
        let mut all: Vec<usize> = comps
            .iter()
            .flat_map(|&c| m.members[c].iter().copied())
            .collect();
        all.sort_unstable();
        let mut inside = vec![false; w * h];
        for &p in &all {
            inside[p] = true;
        }
        let mut evidence = vec![false; w * h];
        for &p in &all {
            let (x, y) = (p % w, p / w);
            evidence[p] = x > 0
                && x + 1 < w
                && y > 0
                && y + 1 < h
                && around(p, w, h).all(|q| inside[q])
                && (f.pure[p] || regions::all_inside(&f.partner[p], |q| inside[q]));
        }
        Area {
            fitter: f,
            all,
            inside,
            evidence,
            noise: 3.0 * (f.sigma_noise - QUANT_HALF_STEP).max(0.0),
            deadline: m.budget.deadline,
        }
    }

    /// The pixels that are evidence, ascending.
    fn seen(&self) -> impl Iterator<Item = usize> + '_ {
        self.all.iter().copied().filter(|&p| self.evidence[p])
    }

    /// Whether `m` is close enough to a pixel to explain it.
    fn explains(&self, m: &Miss) -> bool {
        m.most <= MISFIT + self.noise
    }

    fn miss(&self, fill: &FillEval, p: usize) -> Miss {
        let w = self.fitter.w;
        let c = fill.color_at((p % w) as f64, (p / w) as f64);
        let sigma = self.fitter.sigma_noise.max(QUANT_HALF_STEP);
        let mut miss = Miss {
            chi2: 0.0,
            most: 0.0,
        };
        for k in 0..3 {
            let d = (self.fitter.rgb[p][k] - c[k]).abs() as f64;
            miss.most = miss.most.max(d);
            miss.chi2 += ((d - QUANT_HALF_STEP).max(0.0) / sigma).powi(2);
        }
        miss
    }

    /// The χ² of `px` under `fill`, from at most about [`FIT_PIXELS_CAP`] of them.
    fn chi2(&self, fill: &FillModel, px: &[usize]) -> f64 {
        let eval = fill.eval();
        let some = strided_union([px, &[]]);
        let sum: f64 = some.iter().map(|&p| self.miss(&eval, p).chi2).sum();
        sum * px.len() as f64 / some.len().max(1) as f64
    }

    /// `fill` priced on `px`.
    fn priced(&self, fill: FillModel, px: &[usize]) -> FillFit {
        let (chi2, params) = (self.chi2(&fill, px), fill.params());
        FillFit {
            model: fill,
            chi2,
            params,
            cost: 0.5 * chi2 + self.fitter.lambda * params,
        }
    }

    /// The best fill for `px`. A step is not looked for: a smooth area has none.
    fn fit(&self, px: &[usize]) -> FillFit {
        let f = self.fitter;
        let best = select(fit_pixels_with_lin(
            f.rgb,
            f.lin.get().map(Vec::as_slice),
            f.w,
            f.h,
            &strided_union([px, &[]]),
            |p| self.inside[p],
            |p| self.evidence[p],
            true,
            f.sigma_noise,
            f.lambda,
        ));
        self.priced(best.model, px)
    }

    /// The 4-connected parts of a pixel set, each ascending, by first pixel.
    fn parts(&self, px: &[usize]) -> Vec<Vec<usize>> {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let mut left = vec![false; w * h];
        for &p in px {
            left[p] = true;
        }
        let mut out = Vec::new();
        for &first in px {
            if !std::mem::replace(&mut left[first], false) {
                continue;
            }
            let (mut part, mut at) = (vec![first], 0);
            while at < part.len() {
                for q in around(part[at], w, h) {
                    if std::mem::replace(&mut left[q], false) {
                        part.push(q);
                    }
                }
                at += 1;
            }
            part.sort_unstable();
            out.push(part);
        }
        out
    }

    /// Step 1: the area's flat colours with the pixels they explain. The soft edges between
    /// them stop being evidence: they belong to neither, and are not a gradient either.
    ///
    /// A component's flat fill is a colour the artist used, and not one level of a ramp, when
    /// it is within a level of 70 % of the component's evidence and within rounding of half.
    fn flats(&mut self, m: &Agglomeration, comps: &[usize]) -> Vec<Paint> {
        let mut flats: Vec<Paint> = Vec::new();
        for &c in comps {
            let FillModel::Flat(colour) = m.fits[c].model else {
                continue;
            };
            let eval = m.fits[c].model.eval();
            let off: Vec<f64> = m.members[c]
                .iter()
                .filter(|&&p| self.evidence[p])
                .map(|&p| self.miss(&eval, p).most)
                .collect();
            let within = |d: f64| off.iter().filter(|&&o| o <= d + self.noise).count();
            let known = flats.iter().any(|f| {
                matches!(f.model, FillModel::Flat(g)
                    if (0..3).all(|k| (g[k] - colour[k]).abs() < 1.5 / 255.0))
            });
            if !known
                && off.len() >= 2 * MIN_GRADIENT_PIXELS
                && 10 * within(FLAT_MISFIT) >= 7 * off.len()
                && 2 * within(1.02 * QUANT_HALF_STEP) >= off.len()
            {
                flats.push(Paint {
                    model: m.fits[c].model.clone(),
                    at: Vec::new(),
                    kept: false,
                });
            }
        }
        let evals: Vec<FillEval> = flats.iter().map(|f| f.model.eval()).collect();
        let mut of = vec![usize::MAX; self.inside.len()];
        let mut rest = Vec::new();
        for p in self.seen() {
            let nearest = (0..evals.len())
                .map(|k| (self.miss(&evals[k], p).most, k))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            match nearest {
                Some((off, k)) if off <= FLAT_MISFIT + self.noise => of[p] = k,
                _ => rest.push(p),
            }
        }
        rest.retain(|&p| self.blends(&flats, &of, p));
        drop(evals);
        for p in rest {
            self.evidence[p] = false;
        }
        for p in self.seen() {
            if let Some(flat) = flats.get_mut(of[p]) {
                flat.at.push(p);
            }
        }
        flats
    }

    /// Whether pixel `p` is the soft edge between two flats, `of` being the flat of every pixel
    /// that has one: they lie within [`EDGE_REACH`] of it, and its colour between theirs.
    fn blends(&self, flats: &[Paint], of: &[usize], p: usize) -> bool {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let (x, y) = (p % w, p / w);
        let mut near: Vec<[f32; 3]> = Vec::new();
        for v in y.saturating_sub(EDGE_REACH)..(y + EDGE_REACH + 1).min(h) {
            for u in x.saturating_sub(EDGE_REACH)..(x + EDGE_REACH + 1).min(w) {
                if let Some(FillModel::Flat(c)) = flats.get(of[v * w + u]).map(|f| &f.model) {
                    if !near.contains(c) {
                        near.push(*c);
                    }
                }
            }
        }
        let c = self.fitter.rgb[p];
        let between = |a: &[f32; 3], b: &[f32; 3]| {
            let level = FLAT_MISFIT as f32;
            (0..3).all(|k| (a[k].min(b[k]) - level..=a[k].max(b[k]) + level).contains(&c[k]))
        };
        (1..near.len()).any(|j| (0..j).any(|i| between(&near[i], &near[j])))
    }

    /// The connected parts of the evidence no flat explains that can carry a gradient.
    fn blobs(&self, flats: &[Paint]) -> Vec<Vec<usize>> {
        let mut flat = vec![false; self.inside.len()];
        for &p in flats.iter().flat_map(|f| &f.at) {
            flat[p] = true;
        }
        let rest: Vec<usize> = self.seen().filter(|&p| !flat[p]).collect();
        let mut blobs = self.parts(&rest);
        blobs.retain(|b| b.len() >= MIN_GRADIENT_PIXELS);
        blobs
    }

    /// Step 2: `px` under `one`, the best fill for all of it, or cut into parts that each have
    /// their own.
    fn solve(&self, px: Vec<usize>, one: FillFit, splits: usize) -> Vec<(Vec<usize>, FillFit)> {
        let eval = one.model.eval();
        let off: Vec<usize> = px
            .iter()
            .copied()
            .filter(|&p| !self.explains(&self.miss(&eval, p)))
            .collect();
        let late = self
            .deadline
            .is_some_and(|d| inkvec_core::clock::Instant::now() >= d);
        if splits == 0
            || late
            || px.len() < 4 * MIN_GRADIENT_PIXELS
            || (off.len() as f64) < UNEXPLAINED * px.len() as f64
        {
            drop(eval);
            return vec![(px, one)];
        }
        drop(eval);
        let Some(halves) = self.halves(&px, &off) else {
            return vec![(px, one)];
        };
        // Each connected part of a half: its own fit, or its half's where that is cheaper.
        let mut cost = -REGION_PARAMS * self.fitter.lambda;
        let mut parts = Vec::new();
        for (half, fit) in halves {
            let whole = self.parts(&half);
            cost += REGION_PARAMS * self.fitter.lambda * (whole.len() as f64);
            if whole.len() == 1 {
                cost += fit.cost;
                parts.push((half, fit));
                continue;
            }
            for part in whole {
                let shared = self.priced(fit.model.clone(), &part);
                let own = self.fit(&part);
                cost += own.cost.min(shared.cost);
                parts.push((part, own));
            }
        }
        if cost >= one.cost {
            return vec![(px, one)];
        }
        parts
            .into_par_iter()
            .flat_map(|(part, own)| self.solve(part, own, splits - 1))
            .collect()
    }

    /// Two gradients for `px`, from the better of two starts: the largest blob of `off`, the
    /// pixels one gradient missed, against the rest; and the two sides of the long axis. Both
    /// get [`TRIAL_ROUNDS`], and the one ahead then goes on alone.
    fn halves(&self, px: &[usize], off: &[usize]) -> Option<Halves> {
        let worst = self
            .parts(off)
            .into_iter()
            .rev()
            .max_by_key(Vec::len)
            .filter(|b| b.len() >= MIN_GRADIENT_PIXELS);
        let (missed, across) = rayon::join(
            || {
                let worst = worst?;
                let side = px.iter().map(|p| worst.binary_search(p).is_ok()).collect();
                self.compete(px, side, TRIAL_ROUNDS)
            },
            || self.compete(px, self.beyond_middle(px), TRIAL_ROUNDS),
        );
        let cost = |r: &Rounds| r.halves[0].1.cost + r.halves[1].1.cost;
        let ahead = match (missed, across) {
            (Some(a), Some(b)) => {
                if cost(&a) <= cost(&b) {
                    a
                } else {
                    b
                }
            }
            (a, b) => a.or(b)?,
        };
        let rest = ahead
            .next
            .and_then(|side| self.compete(px, side, MAX_ROUNDS - TRIAL_ROUNDS));
        Some(rest.map_or(ahead.halves, |r| r.halves))
    }

    /// Per pixel of `px`: whether it lies past the centroid along the long axis.
    fn beyond_middle(&self, px: &[usize]) -> Vec<bool> {
        let w = self.fitter.w;
        let xy = |p: usize| ((p % w) as f64, (p / w) as f64);
        let n = px.len() as f64;
        let mx = px.iter().map(|&p| xy(p).0).sum::<f64>() / n;
        let my = px.iter().map(|&p| xy(p).1).sum::<f64>() / n;
        let (mut xx, mut xy_, mut yy) = (0.0, 0.0, 0.0);
        for &p in px {
            let (x, y) = (xy(p).0 - mx, xy(p).1 - my);
            xx += x * x;
            xy_ += x * y;
            yy += y * y;
        }
        let (s, c) = (0.5 * (2.0 * xy_).det_atan2(xx - yy)).det_sin_cos();
        px.iter()
            .map(|&p| (xy(p).0 - mx) * c + (xy(p).1 - my) * s > 0.0)
            .collect()
    }

    /// Two gradients that compete for `px` from the start `side` (true for the second), until
    /// no pixel changes sides or both were fitted `rounds` times. `None` once a side is too
    /// small for one.
    fn compete(&self, px: &[usize], mut side: Vec<bool>, rounds: usize) -> Option<Rounds> {
        let mut last = None;
        for _ in 0..rounds {
            let of = |v: bool| -> Vec<usize> {
                let on = px.iter().zip(&side).filter(|q| *q.1 == v);
                on.map(|q| *q.0).collect()
            };
            let (a, b) = (of(false), of(true));
            if a.len().min(b.len()) < MIN_GRADIENT_PIXELS {
                return None;
            }
            let (fa, fb) = rayon::join(|| self.fit(&a), || self.fit(&b));
            let evals = (fa.model.eval(), fb.model.eval());
            let mut next: Vec<bool> = px
                .iter()
                .zip(&side)
                .map(|(&p, &was)| {
                    let (a, b) = (self.miss(&evals.0, p).chi2, self.miss(&evals.1, p).chi2);
                    b < a || (b == a && was)
                })
                .collect();
            drop(evals);
            self.absorb_specks(px, &mut next);
            let halves = [(a, fa), (b, fb)];
            if next == side {
                return Some(Rounds { halves, next: None });
            }
            side = next;
            last = Some(halves);
        }
        last.map(|halves| Rounds {
            halves,
            next: Some(side),
        })
    }

    /// Give every part of a side too small for a gradient to the other side.
    fn absorb_specks(&self, px: &[usize], side: &mut [bool]) {
        for v in [false, true] {
            let on: Vec<usize> = (0..px.len())
                .filter(|&i| side[i] == v)
                .map(|i| px[i])
                .collect();
            for part in self.parts(&on) {
                if part.len() < MIN_GRADIENT_PIXELS {
                    for p in part {
                        if let Ok(i) = px.binary_search(&p) {
                            side[i] = !v;
                        }
                    }
                }
            }
        }
    }

    /// Step 3: the paint of every pixel (an index into `paints`, by image pixel) and the χ²
    /// of the evidence under it, from the cheaper of lightest first and darkest first.
    fn settle(&self, paints: &[Paint]) -> Option<(Vec<u32>, f64)> {
        let (light, dark) = rayon::join(
            || self.settle_by(paints, 1.0),
            || self.settle_by(paints, -1.0),
        );
        match (light, dark) {
            (Some(a), Some(b)) => Some(if a.1 <= b.1 { a } else { b }),
            (a, b) => a.or(b),
        }
    }

    fn settle_by(&self, paints: &[Paint], sign: f64) -> Option<(Vec<u32>, f64)> {
        let evals: Vec<FillEval> = paints.iter().map(|p| p.model.eval()).collect();
        let reach: Vec<[usize; 4]> = paints.iter().map(|p| self.reach(p)).collect();
        let mut to = vec![u32::MAX; self.inside.len()];
        let picks: Vec<u32> = self
            .all
            .par_iter()
            .map(|&p| self.pick(paints, &evals, &reach, sign, p))
            .collect();
        for (&p, &k) in self.all.iter().zip(&picks) {
            to[p] = k;
        }
        self.straighten(&evals, &mut to);
        let mut found: Vec<Vec<usize>> = vec![Vec::new(); paints.len()];
        for &p in &self.all {
            let k = to[p];
            if let Some(px) = found.get_mut(k as usize) {
                px.push(p);
            }
        }
        // A paint stays in pieces that can carry a fill and lie where it was found.
        for (paint, px) in paints.iter().zip(&found) {
            let least = if paint.kept {
                MIN_KEPT
            } else {
                2 * MIN_GRADIENT_PIXELS
            };
            for part in self.parts(px) {
                let own = part.iter().filter(|p| paint.at.binary_search(p).is_ok());
                if part.len() < least || 4 * own.count() < part.len() {
                    for p in part {
                        to[p] = u32::MAX;
                    }
                }
            }
        }
        self.spread(&mut to)?;
        let chi2 = self
            .seen()
            .map(|p| self.miss(&evals[to[p] as usize], p).chi2)
            .sum();
        Some((to, chi2))
    }

    /// Straighten the seams where that costs nothing: a pixel beside another paint takes the
    /// one most of its neighbourhood has, if that explains it too. Paints meet at a grazing
    /// angle, so along a seam both explain a band of pixels, and rounding decides which of
    /// them each is nearer to.
    fn straighten(&self, evals: &[FillEval], to: &mut [u32]) {
        for _ in 0..SEAM_PASSES {
            let now = &*to;
            let turned: Vec<(usize, u32)> = self
                .all
                .par_iter()
                .filter_map(|&p| self.outvoted(evals, now, p).map(|k| (p, k)))
                .collect();
            if turned.is_empty() {
                break;
            }
            for (p, k) in turned {
                to[p] = k;
            }
        }
    }

    /// The paint that explains pixel `p` and has more of its neighbourhood than its own.
    fn outvoted(&self, evals: &[FillEval], to: &[u32], p: usize) -> Option<u32> {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let painted = |q: usize| self.inside[q] && to[q] != u32::MAX;
        let own = to[p];
        if own == u32::MAX || !around(p, w, h).any(|q| painted(q) && to[q] != own) {
            return None;
        }
        let (x, y) = (p % w, p / w);
        let mut votes: Vec<(u32, u32)> = Vec::new();
        for v in y.saturating_sub(SEAM_REACH)..(y + SEAM_REACH + 1).min(h) {
            for u in x.saturating_sub(SEAM_REACH)..(x + SEAM_REACH + 1).min(w) {
                let q = v * w + u;
                if !painted(q) {
                    continue;
                }
                match votes.iter_mut().find(|t| t.0 == to[q]) {
                    Some(t) => t.1 += 1,
                    None => votes.push((to[q], 1)),
                }
            }
        }
        let mine = votes.iter().find(|t| t.0 == own)?.1;
        votes.retain(|t| t.1 > mine);
        votes.sort_unstable_by_key(|t| (std::cmp::Reverse(t.1), t.0));
        let explains = |k: u32| self.explains(&self.miss(&evals[k as usize], p));
        votes.iter().map(|t| t.0).find(|&k| explains(k))
    }

    /// The box `[x0, y0, x1, y1]` a paint may be used in: anywhere for a flat, near where it
    /// was found for a ramp, whose colours far from there were never seen.
    fn reach(&self, paint: &Paint) -> [usize; 4] {
        let (w, h) = (self.fitter.w, self.fitter.h);
        if !paint.model.is_gradient() {
            return [0, 0, w, h];
        }
        let mut b = [w, h, 0, 0];
        for &p in &paint.at {
            let (x, y) = (p % w, p / w);
            b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        }
        let m = 6 + ((b[2] + b[3]).saturating_sub(b[0] + b[1])) / 4;
        [
            b[0].saturating_sub(m),
            b[1].saturating_sub(m),
            b[2] + m,
            b[3] + m,
        ]
    }

    /// The paint for pixel `p`: of the new ones that explain it the lightest (`sign` 1) or
    /// darkest (−1), then the same of the old, then the nearest. `u32::MAX` out of every
    /// paint's reach.
    fn pick(
        &self,
        paints: &[Paint],
        evals: &[FillEval],
        reach: &[[usize; 4]],
        sign: f64,
        p: usize,
    ) -> u32 {
        let w = self.fitter.w;
        let (x, y) = (p % w, p / w);
        // Two paints within half a level are the same colour: the first keeps the pixel.
        const SAME: f64 = 0.5 / 255.0;
        let mut best: Option<(u8, f64, u32)> = None;
        for (k, (eval, r)) in evals.iter().zip(reach).enumerate() {
            if x < r[0] || y < r[1] || x > r[2] || y > r[3] {
                continue;
            }
            let miss = self.miss(eval, p);
            let rank = match (self.explains(&miss), paints[k].kept) {
                (false, _) => 0,
                (true, true) => 1,
                (true, false) => 2,
            };
            let score = if rank == 0 {
                -miss.most
            } else {
                let c = eval.color_at(x as f64, y as f64);
                sign * (0.3 * c[0] as f64 + 0.59 * c[1] as f64 + 0.11 * c[2] as f64)
            };
            let margin = if rank == 0 { 0.0 } else { SAME };
            let wins =
                best.is_none_or(|(br, bs, _)| rank > br || (rank == br && score > bs + margin));
            if wins {
                best = Some((rank, score, k as u32));
            }
        }
        best.map_or(u32::MAX, |b| b.2)
    }

    /// Give every pixel without a paint the one next to it, ring by ring. `None` when no
    /// pixel has one, or a part of the area has none.
    fn spread(&self, to: &mut [u32]) -> Option<()> {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let mut front: Vec<usize> = self.all.clone();
        front.retain(|&p| to[p] != u32::MAX);
        let mut left = self.all.len() - front.len();
        while left > 0 && !front.is_empty() {
            let mut next = Vec::new();
            for &p in &front {
                for q in around(p, w, h) {
                    if self.inside[q] && to[q] == u32::MAX {
                        to[q] = to[p];
                        next.push(q);
                    }
                }
            }
            left -= next.len();
            front = next;
        }
        (left == 0).then_some(())
    }

    /// Step 4: the old fills that explain evidence its new paint does not, with it.
    fn leftovers(
        &self,
        m: &Agglomeration,
        old: &HashMap<u32, FillEval>,
        paints: &[Paint],
        to: &[u32],
    ) -> Vec<Paint> {
        let new: Vec<FillEval> = paints.iter().map(|p| p.model.eval()).collect();
        let mut kept: std::collections::BTreeMap<u32, Vec<usize>> = Default::default();
        for p in self.seen() {
            let c = m.group[p];
            if !self.explains(&self.miss(&new[to[p] as usize], p))
                && self.explains(&self.miss(&old[&c], p))
            {
                kept.entry(c).or_default().push(p);
            }
        }
        kept.into_iter()
            .filter(|(_, at)| at.len() >= MIN_KEPT)
            .map(|(c, at)| Paint {
                model: m.fits[c as usize].model.clone(),
                at,
                kept: true,
            })
            .collect()
    }

    /// The settled paints as regions, one per connected part, each under the label most of
    /// the paint's pixels had.
    fn pieces(&self, m: &Agglomeration, paints: Vec<Paint>, to: &[u32]) -> Vec<Piece> {
        let mut px: Vec<Vec<usize>> = vec![Vec::new(); paints.len()];
        for &p in &self.all {
            px[to[p] as usize].push(p);
        }
        let mut out = Vec::new();
        for (paint, px) in paints.into_iter().zip(px) {
            let mut votes: std::collections::BTreeMap<u16, usize> = Default::default();
            for &p in &px {
                *votes.entry(m.comp_label[m.group[p] as usize]).or_default() += 1;
            }
            let most = votes.into_iter().rev().max_by_key(|v| v.1);
            let label = most.map_or(0, |v| v.0);
            for part in self.parts(&px) {
                let seen: Vec<usize> = part.iter().copied().filter(|&p| self.evidence[p]).collect();
                out.push(Piece {
                    fit: self.priced(paint.model.clone(), &seen),
                    px: part,
                    label,
                });
            }
        }
        out
    }
}

/// The 4-neighbours of pixel `p` in a `w × h` image.
fn around(p: usize, w: usize, h: usize) -> impl Iterator<Item = usize> {
    let (x, y) = (p % w, p / w);
    [
        (x > 0).then(|| p - 1),
        (x + 1 < w).then(|| p + 1),
        (y > 0).then(|| p - w),
        (y + 1 < h).then(|| p + w),
    ]
    .into_iter()
    .flatten()
}
