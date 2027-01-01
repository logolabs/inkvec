//! One gradient for the pieces of one shape.
//!
//! Runs once after [`super::recut`], on every gradient the image has by then.
//!
//! # The problem
//!
//! The merger joins two pieces only where they touch, and only where no pixel can tell their
//! union from the two of them. An artist's shape that an arm or a buckle cuts in two came back
//! as two gradients, and so did one whose colour the best single gradient missed by a level:
//! on the gate's 29 icons with gradients, one of the artist's was two of ours on average.
//! That is twice the numbers to edit, and where the pieces touch a faint edge nobody drew.
//!
//! # The method
//!
//! Greedy, on all pairs, near and far: one gradient is fitted to the pixels of both, from
//! either's axis or ellipses ([`glaze::Over`]), and the pair that loses least by it is joined,
//! for as long as the loss is worth less than a gradient ([`Agglomeration::shape_price`]).
//! Differences below a level are no loss. Pieces of one gradient that touch become one
//! region; the others keep their outlines and share the definition. A gradient that says
//! nothing a flat colour does not becomes that colour: on a JPEG, noise in a small shape passes
//! for shading, and five of the twelve gradients left on the 217 flat icons went with it.
//!
//! # Measured
//!
//! On those icons, with this step and without it: 134 gradients against 166 at 128 px, 239
//! against 354 at 512 px and 123 against 173 on JPEGs, where the artists wrote 242; colours
//! that are not the artist's fall from 37 to 36 %, 39 to 33 % and 45 to 41 %. The colour error
//! moves by 1 % either way.

use super::*;
use crate::gradient::eval::FillEval;
use crate::gradient::glaze;
use rayon::prelude::*;

/// Pixels a piece is judged on, at most about twice this.
const POINTS: usize = 256;
/// How far off one gradient for a pair may start and still be solved for, sRGB units, root
/// mean square. The descent then finds it or does not.
const NEAR: f64 = 6.0 / 255.0;
/// A piece joins no other while its own fill misses more than this, nats per pixel: what it is
/// has not been understood, and another's gradient would not explain it.
const KNOWN: f64 = 0.5;
/// Most pieces tried with one another, the largest first.
const MAX_PIECES: usize = 160;

/// A gradient, and the pixels that speak for it.
struct Part {
    comps: Vec<usize>,
    /// Some of them, each with the number of pixels it stands for.
    px: Vec<(usize, f64)>,
    model: FillModel,
    cost: f64,
    /// Whether it may be joined ([`KNOWN`]).
    known: bool,
}

impl Agglomeration<'_> {
    /// What `fill` costs on `px`: misfit, and the numbers it is written in.
    fn cost_on(&self, fill: &FillModel, px: &[(usize, f64)]) -> f64 {
        let f = &self.fitter;
        if fill.has_edge(least_ramp(f.sigma_noise)) {
            return f64::INFINITY;
        }
        let eval: FillEval = fill.eval();
        let chi2: f64 = (px.iter())
            .map(|&(p, weight)| weight * f.miss(&eval, p, f.rgb[p]).chi2)
            .sum();
        0.5 * chi2 + f.lambda * fill.params()
    }

    /// The gradients, the largest first.
    fn gradients(&self) -> Vec<Part> {
        let f = &self.fitter;
        let mut found: Vec<Part> = (0..self.members.len())
            .into_par_iter()
            .filter(|&c| {
                let model = &self.fits[c].model;
                self.alive[c] && model.is_gradient() && model.glazes().is_empty()
            })
            .filter_map(|c| {
                let inside = |q: usize| self.group[q] == c as u32;
                let own = self.members[c].iter().copied();
                let mut px: Vec<usize> = own.filter(|&p| f.is_evidence(p, inside)).collect();
                if px.len() < MIN_GRADIENT_PIXELS / 2 {
                    return None;
                }
                px.sort_unstable();
                let every = (px.len() / POINTS).max(1);
                let weight = px.len() as f64 / px.len().div_ceil(every) as f64;
                let px: Vec<_> = px.into_iter().step_by(every).map(|p| (p, weight)).collect();
                let model = self.fits[c].model.clone();
                let cost = self.cost_on(&model, &px);
                let missed = cost - f.lambda * model.params();
                Some(Part {
                    comps: vec![c],
                    known: missed <= KNOWN * weight * px.len() as f64,
                    px,
                    model,
                    cost,
                })
            })
            .collect();
        found.sort_by_key(|p| std::cmp::Reverse(self.members[p.comps[0]].len()));
        found
    }

    /// One gradient for both, and what it saves, if that is more than `least`: either's own,
    /// one of its shape, or one solved for.
    fn one_for(&self, a: &Part, b: &Part, least: f64) -> Option<(f64, FillModel)> {
        let f = &self.fitter;
        let px = [&a.px[..], &b.px[..]].concat();
        let saves = |fill: FillModel| (a.cost + b.cost - self.cost_on(&fill, &px), fill);
        let better = |x: &(f64, FillModel), y: &(f64, FillModel)| x.0.total_cmp(&y.0);
        let both = [&a.model, &b.model];
        let own = both.map(|g| saves(g.clone())).into_iter().max_by(better)?;
        if own.0 > least {
            return Some(own);
        }
        let overs = both.into_iter().filter_map(|like| {
            let over = glaze::Over::like(like, px.iter().copied(), f.rgb, (f.w, f.h))?;
            Some((over.miss(), over))
        });
        let (miss, mut over) = overs.min_by(|x, y| x.0.total_cmp(&y.0))?;
        let next = saves(over.model());
        if next.0 > least || miss > NEAR {
            return Some(next).filter(|q| q.0 > least);
        }
        over.descend();
        Some(saves(over.model())).filter(|q| q.0 > least)
    }
}

/// Give the pieces of one shape one gradient (module docs). `same_class` as in
/// [`merge_gradient_bands_guarded`]: pieces it rejects may share a gradient, never a region.
pub(super) fn share(m: &mut Agglomeration, same_class: Option<&(dyn Fn(u16, u16) -> bool + Sync)>) {
    if m.budget.stop.is_some() || m.budget.out_of_time() {
        return;
    }
    let price = m.shape_price();
    let mut parts: Vec<Option<Part>> = m.gradients().into_iter().map(Some).collect();
    let mut tried: HashMap<(usize, usize), (f64, FillModel)> = HashMap::new();
    let known = |parts: &[Option<Part>]| -> Vec<usize> {
        let is = |i: &usize| parts[*i].as_ref().is_some_and(|p| p.known);
        (0..parts.len()).filter(is).take(MAX_PIECES).collect()
    };
    let pieces = known(&parts);
    let mut todo: Vec<(usize, usize)> = (pieces.iter().enumerate())
        .flat_map(|(k, &i)| pieces[k + 1..].iter().map(move |&j| (i, j)))
        .collect();
    while !m.budget.out_of_time() {
        let merged = &*m;
        let new: Vec<_> = todo
            .par_iter()
            .filter_map(|&(i, j)| {
                let (a, b) = (parts[i].as_ref()?, parts[j].as_ref()?);
                Some(((i, j), merged.one_for(a, b, -price)?))
            })
            .collect();
        tried.extend(new);
        let best = (tried.iter())
            .map(|(k, v)| (v.0, *k))
            .max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
        let Some((gain, (i, j))) = best else { break };
        let Some((_, model)) = tried.remove(&(i, j)) else {
            break;
        };
        tried.retain(|k, _| ![k.0, k.1].iter().any(|q| *q == i || *q == j));
        let (Some(a), Some(b)) = (parts[i].take(), parts[j].take()) else {
            break;
        };
        if m.mergedbg {
            eprintln!("  share: {:?} + {:?}, gain {gain:.0}", a.comps, b.comps);
        }
        let px = [a.px, b.px].concat();
        parts[i] = Some(Part {
            comps: [a.comps, b.comps].concat(),
            cost: m.cost_on(&model, &px),
            px,
            model,
            known: true,
        });
        let others = known(&parts).into_iter().filter(|&k| k != i);
        todo = others.map(|k| (i.min(k), i.max(k))).collect();
    }
    parts.par_iter_mut().flatten().for_each(|part| {
        let (f, merged) = (&m.fitter, &*m);
        if part.comps.len() > 1 {
            let over = glaze::Over::like(&part.model, part.px.iter().copied(), f.rgb, (f.w, f.h));
            let settled = over.map(|o| o.settle(|g| merged.cost_on(g, &part.px)));
            if let Some((cost, model)) = settled.filter(|q| q.0 < part.cost) {
                (part.model, part.cost) = (model, cost);
            }
        }
        let n: f64 = part.px.iter().map(|q| q.1).sum();
        let sum = |k: usize| -> f64 {
            let own = part.px.iter();
            own.map(|q| q.1 * f64::from(m.fitter.rgb[q.0][k])).sum()
        };
        let flat = FillModel::Flat(std::array::from_fn(|k| (sum(k) / n) as f32));
        let cost = m.cost_on(&flat, &part.px);
        // What an ill-understood piece has over a flat colour may be a shading yet.
        let worth = if part.known { price } else { 0.0 };
        if cost < part.cost + worth {
            (part.model, part.cost) = (flat, cost);
        }
    });
    m.adopt(parts.into_iter().flatten().collect(), same_class);
}

impl Agglomeration<'_> {
    /// Paint the components with the gradients found for them, those that touch as one.
    fn adopt(&mut self, parts: Vec<Part>, same_class: Option<&(dyn Fn(u16, u16) -> bool + Sync)>) {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let mut of = vec![usize::MAX; self.members.len()];
        for (k, part) in parts.iter().enumerate() {
            part.comps.iter().for_each(|&c| of[c] = k);
        }
        let mut touching: Vec<(usize, usize)> = Vec::new();
        for p in 0..w * h {
            let a = self.group[p] as usize;
            let next = [
                (p % w + 1 < w).then(|| p + 1),
                (p + w < w * h).then(|| p + w),
            ];
            for q in next.into_iter().flatten() {
                let b = self.group[q] as usize;
                if a != b
                    && of[a] != usize::MAX
                    && of[a] == of[b]
                    && touching.last() != Some(&(a, b))
                    && same_class.is_none_or(|f| f(self.comp_label[a], self.comp_label[b]))
                {
                    touching.push((a, b));
                }
            }
        }
        for part in &parts {
            for &c in &part.comps {
                self.fits[c] = FillFit {
                    model: part.model.clone(),
                    chi2: 0.0,
                    params: part.model.params(),
                    cost: part.cost,
                };
            }
        }
        let mut to: Vec<usize> = (0..self.members.len()).collect();
        let root = |to: &[usize], mut c: usize| {
            while to[c] != c {
                c = to[c];
            }
            c
        };
        for (a, b) in touching {
            let (a, b) = (root(&to, a), root(&to, b));
            to[a.max(b)] = a.min(b);
        }
        for c in 0..to.len() {
            let into = root(&to, c);
            if into != c {
                let taken = std::mem::take(&mut self.members[c]);
                self.alive[c] = false;
                taken.iter().for_each(|&p| self.group[p] = into as u32);
                self.members[into].extend(taken);
            }
        }
    }
}
