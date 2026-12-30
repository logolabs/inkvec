//! The paint of an area of a picture that was a JPEG, fitted again until it settles.
//!
//! # The problem
//!
//! A codec smears every edge over several pixels, and [`UnionFitter::beside_edge`] takes all of
//! them for the edge: of the 6,046 pixels of one head of hair with its ponytail
//! (`noto-emoji/emoji_u1f469_1f3fe_200d_1faef_200d_1f469_1f3fd`, JPEG, 400 px) 2,231 were left in
//! six parts, four of them specks. A fill found on so few missed the rest by so much that the
//! bands were kept, with a jagged line through the ponytail where the picture has none.
//!
//! # The method
//!
//! Three steps in turn, for as long as they pay ([`ROUNDS`]):
//!
//! 1. every fill is found again on all the evidence its part was given ([`Area::refitted`]);
//! 2. the parts are given their pixels again ([`Area::place`]);
//! 3. a part that costs more than it explains goes to those around it ([`Area::thinned`]),
//!    unless the picture has an edge there ([`Area::lost_edges`]).
//!
//! Every step is kept only if the whole is cheaper by it.
//!
//! # Measured
//!
//! JPEGs of quality 80 at 400 px, against the bands as they were. The gate's 246 icons: false steps
//! inside the artist's shading -27 %, shapes the artist did not draw -34 %, jagged outline -16 %,
//! gradients nearer to the artist's number by 16 %. 180 emoji that were not used to tune it: -24 %,
//! -28 %, -11 % and 2 %.
//!
//! Not fitting again what already missed by no more than noise, with the sums taken in another
//! order, saved 5 % of the time and tore the frame of the goggles in
//! `noto-emoji/emoji_u1f3c2_1f3fd`. The averages did not show it.
//!
//! On clean pictures it gained next to nothing and gave more gradients than the artist drew, so it
//! is not used there.

use super::*;

/// Most rounds. With one alone the false steps on the icons above fell by 21 %, not 25.
const ROUNDS: usize = 3;
/// A round that saves less than this share of a shape is the last.
const SETTLED: f64 = 0.1;
/// A part that was given less than one in this many of its pixels keeps its fill.
const GROWN: usize = 32;
/// How far the colours step across a line, on average along it, for the picture to have an edge
/// there. With 3 levels the icons above had 2 % more visible flaws than with 6.
const EDGE: f32 = 6.0 / 255.0;
/// How far from a line on either side the step is read, px: clear of what a codec smears.
const CLEAR: isize = 2;

/// Paints, and which of them every pixel of the image has.
type Painted = (Vec<Paint>, Vec<u32>);

impl Area<'_> {
    /// `paints`, `to` being the one of every pixel, once they have settled (module docs).
    pub(super) fn settled(&self, paints: Vec<Paint>, to: Vec<u32>, flats: &[Paint]) -> Painted {
        let mut was = self.cost(&paints, &to);
        let mut now = (paints, to);
        for _ in 0..ROUNDS {
            let before = was;
            if let Some(again) = self.refitted(&now.0, &now.1, flats) {
                let cost = self.cost(&again.0, &again.1);
                if cost < was {
                    (now, was) = (again, cost);
                }
            }
            (now, was) = self.thinned(now, was);
            if was >= before - SETTLED * self.price {
                break;
            }
        }
        now
    }

    /// What `paints` cost, nats: what they miss, the numbers they are written in, and a shape for
    /// every region, layer and gradient.
    fn cost(&self, paints: &[Paint], to: &[u32]) -> f64 {
        let f = self.fitter;
        let evals: Vec<FillEval> = paints.iter().map(|p| p.model.eval()).collect();
        let missed = self.seen().map(|p| f.misfit(&evals[to[p] as usize], p));
        let mut px: Vec<Vec<usize>> = vec![Vec::new(); paints.len()];
        self.all.iter().for_each(|&p| px[to[p] as usize].push(p));
        let regions: usize = px.iter().map(|px| self.parts(px).len().max(1)).sum();
        let fills = paints.iter().map(|p| {
            let more = f.shapes(&p.model) - 1.0;
            f.lambda * p.model.params() + self.price * more
        });
        missed.sum::<f64>() + fills.sum::<f64>() + self.price * regions as f64
    }

    /// `paints`, each found again on all the evidence `to` gives it, and the paint of every pixel
    /// then.
    fn refitted(&self, paints: &[Paint], to: &[u32], flats: &[Paint]) -> Option<Painted> {
        let mut to = to.to_vec();
        let evals: Vec<FillEval> = paints.iter().map(|p| p.model.eval()).collect();
        // A piece that came loose speaks for the paint around it: the next fill may reach there.
        self.gather(&evals, &mut to, f64::INFINITY);
        drop(evals);
        let px = self.evidence_of(paints.len(), &to, |_| true);
        let again = paints.par_iter().zip(px).map(|(old, px)| {
            if px.len() < MIN_GRADIENT_PIXELS || px == old.on {
                return old.clone();
            }
            // Trying every new layer along with the others found nothing better here, and took a
            // twentieth of the time of a whole shaded picture.
            Paint {
                model: self.glaze(&px, flats, 0).model,
                at: old.at.clone(),
                on: px,
            }
        });
        let again: Vec<Paint> = again.collect();
        let to = self.place(&again)?;
        Some((again, to))
    }

    /// What speaks for each of `n` paints, `to` being the one of every pixel; of those `wanted`.
    fn evidence_of(&self, n: usize, to: &[u32], wanted: impl Fn(usize) -> bool) -> Vec<Vec<usize>> {
        let mut px: Vec<Vec<usize>> = vec![Vec::new(); n];
        for p in self.seen() {
            if wanted(to[p] as usize) && !self.beside_another(to, p) {
                px[to[p] as usize].push(p);
            }
        }
        px
    }

    /// Whether a pixel of the area within [`EDGE_REACH`] of `p` has another paint: the pixels of a
    /// border are blends of both sides, and taken for one side's they pass for a shading.
    fn beside_another(&self, to: &[u32], p: usize) -> bool {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let (x, y) = (p % w, p / w);
        (y.saturating_sub(EDGE_REACH)..(y + EDGE_REACH + 1).min(h)).any(|v| {
            let across = x.saturating_sub(EDGE_REACH)..(x + EDGE_REACH + 1).min(w);
            across
                .map(|u| v * w + u)
                .any(|q| self.inside[q] && to[q] != to[p])
        })
    }

    /// `painted`, which costs `was`, without the parts that are not worth what they cost, the
    /// smallest first, and what is left costs. One that the picture has an edge around stays.
    fn thinned(&self, painted: Painted, was: f64) -> (Painted, f64) {
        let (mut now, mut was) = (painted, was);
        let mut size = vec![0usize; now.0.len()];
        self.all.iter().for_each(|&p| size[now.1[p] as usize] += 1);
        let mut order: Vec<usize> = (0..size.len()).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(size[k]));
        while let Some(k) = order.pop() {
            if now.0.len() < 2 {
                break;
            }
            let Some(fewer) = self.without(&now, k) else {
                continue;
            };
            let cost = self.cost(&fewer.0, &fewer.1);
            if cost < was && self.lost_edges(&now.1, &fewer.0, &fewer.1) == 0.0 {
                (now, was) = (fewer, cost);
                order.iter_mut().for_each(|o| *o -= usize::from(*o > k));
            }
        }
        (now, was)
    }

    /// `painted` with the pixels of part `k` given to the parts around it, and these found again
    /// if that was much ([`GROWN`]), with no new layers.
    fn without(&self, (paints, to): &Painted, k: usize) -> Option<Painted> {
        let mut fewer = paints.clone();
        fewer.remove(k);
        let k = k as u32;
        let mut given: Vec<u32> = to.clone();
        let mut own: Vec<usize> = Vec::new();
        for &p in &self.all {
            match to[p] {
                was if was == k => {
                    given[p] = u32::MAX;
                    own.push(p);
                }
                was => given[p] = was - u32::from(was > k),
            }
        }
        let evals: Vec<FillEval> = fewer.iter().map(|p| p.model.eval()).collect();
        if !self.grow(&evals, &mut given, own.iter().copied()) {
            return None;
        }
        drop(evals);
        let mut gained = vec![0usize; fewer.len()];
        own.iter().for_each(|&p| gained[given[p] as usize] += 1);
        let mut size = vec![0usize; fewer.len()];
        self.all.iter().for_each(|&p| size[given[p] as usize] += 1);
        let px = self.evidence_of(fewer.len(), &given, |k| gained[k] * GROWN > size[k]);
        for (paint, px) in fewer.iter_mut().zip(px) {
            if px.len() >= MIN_GRADIENT_PIXELS {
                let (own, one) = (self.priced(paint.model.clone(), &px), self.fit(&px));
                paint.model = if one.cost < own.cost { one } else { own }.model;
                paint.on.clear();
            }
        }
        Some((fewer, given))
    }

    /// How much of the lines between the regions `was` (one number to a pixel) the picture has an
    /// edge on and `paints` do not, px, `now` being the one of every pixel. A line counts whole or
    /// not at all, by how far what is left of the picture steps across it on average: noise steps
    /// up here and down there.
    pub(super) fn lost_edges(&self, was: &[u32], paints: &[Paint], now: &[u32]) -> f64 {
        let f = self.fitter;
        let evals: Vec<FillEval> = paints.iter().map(|p| p.model.eval()).collect();
        let off = |p: usize| -> [f32; 3] {
            let c = evals[now[p] as usize].color_at((p % f.w) as f64, (p / f.w) as f64);
            std::array::from_fn(|k| f.rgb[p][k] - c[k])
        };
        // Per pair of regions, the lower first: the steps added up, and how many.
        let mut lines: std::collections::BTreeMap<(u32, u32), ([f32; 3], u32)> = Default::default();
        for &p in &self.all {
            for q in around(p, f.w, f.h) {
                if !self.inside[q] || was[q] <= was[p] || now[p] != now[q] {
                    continue;
                }
                let away = (q as isize - p as isize) * CLEAR;
                let beyond = |from: usize, by: isize| {
                    let at = from.checked_add_signed(by)?;
                    let same = self.inside.get(at) == Some(&true)
                        && was[at] == was[from]
                        && now[at] == now[from];
                    same.then_some(at)
                };
                let (Some(a), Some(b)) = (beyond(p, -away), beyond(q, away)) else {
                    continue;
                };
                let (a, b) = (off(a), off(b));
                let line = lines.entry((was[p], was[q])).or_default();
                (0..3).for_each(|k| line.0[k] += a[k] - b[k]);
                line.1 += 1;
            }
        }
        let edge = |l: &&([f32; 3], u32)| l.0.iter().any(|v| v.abs() > EDGE * l.1 as f32);
        lines.values().filter(edge).map(|l| f64::from(l.1)).sum()
    }
}
