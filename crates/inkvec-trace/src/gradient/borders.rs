//! Borders between two fills of nearly one colour, drawn as short as the picture allows.
//!
//! Runs once, after the carving and before the labels are split into faces.
//!
//! # The problem
//!
//! Where two fills meet that differ by a few levels, which of them a pixel belongs to was
//! asked of each pixel alone. There the noise answers, and on a JPEG it has the shape of the
//! codec's blocks: the border between the snowboarder's jacket and sleeve
//! (`noto-emoji/emoji_u1f3c2_1f3fd`) and the highlights of the hair of
//! `noto-emoji/emoji_u1f926_1f3ff` came out in steps and teeth that no one drew.
//!
//! # The method
//!
//! A border is charged for its length. With `D_k(p)` what fill `k` misses pixel `p` by, in
//! nats, the labels `l` are to make
//!
//! ```text
//!     E = Σ_p D_{l(p)}(p)  +  PRICE · (length of the borders)
//! ```
//!
//! small. The length is measured by how much of a Gaussian `G` of width [`REACH`] around each
//! pixel lies in other fills. That is the same for a border in any direction, where a count of
//! neighbouring pairs calls a staircase as short as a straight line. With
//! `W = PRICE · √(2π) / REACH`, each round gives a pixel the fill with the least
//! `D_k − W · (share of G that is k's)`. `G` is positive definite, so no round makes `E`
//! larger, whichever of its moves are made. Two are not:
//!
//! * to a fill that has no side in common with the pixel, and
//! * out of a patch that would fall apart ([`holds_without`]).
//!
//! So no patch is ever split. Patches whose whole border costs more than they mend are then
//! given away ([`give_away`]), and the rounds go on until nothing moves.
//!
//! Only fills within [`FAINT`] of each other at a pixel trade it. Beside an edge that anyone
//! sees a pixel is a blend, and says nothing about a faint border that ends there: its length
//! decides alone.
//!
//! # A JPEG's second run
//!
//! How far a codec moved the colours differs from block to block, and it is known
//! ([`crate::codec_noise`]). The rounds run once more with it, for the pixels within [`STRAY`] of
//! the border that the first run found. It says where a border is, not whether there is a shape:
//! asked that, it gave away the frame of the goggles in `noto-emoji/emoji_u1f469_1f3fb_200d_1f52c`.
//! A draft with gradients goes without: a gradient that does not quite fit has its own misfit
//! forgiven as the codec's, and the draft is there to say what the codec did.
//!
//! Inspired by: S. Esedoḡlu, F. Otto (2015), Threshold dynamics for networks with arbitrary
//! surface tensions, Comm. Pure Appl. Math. 68(5), doi:10.1002/cpa.21527.
//!
//! # Measured
//!
//! On the gate's 246 icons as JPEGs the first run changes 23, those with gradients: the outlines' direction
//! error falls from 0.343 to 0.332, false steps from 0.51 to 0.49 levels, flaws from 0.76 to 0.74
//! an icon. [`FAINT`] of 8 and 28 levels, `PRICE` of 20, and `REACH` of 2 and 4 px
//! are better than nothing on the first two measures, too.

use super::eval::FillEval;
use super::{FillFit, FillModel};
use crate::codec_noise::{along, CodecNoise, BORDER};
use rayon::prelude::*;

/// Most that two fills may differ at a pixel to trade it, sRGB units, in the channel that
/// differs most.
const FAINT: f32 = 16.0 / 255.0;
/// The same in a picture whose codec's noise is known. Without a codec a highlight 25 levels off,
/// a pixel or two wide, is as sure as any other shape, and was given away.
const FAINT_CODED: f32 = 28.0 / 255.0;
/// Width of the Gaussian the length is measured by, px, and how far it is followed.
const REACH: f64 = 3.0;
const RADIUS: usize = 6;
/// What a border costs, nats per px of its length: about the logarithm of how many pixels
/// there are, for saying where it goes on.
pub(super) const PRICE: f64 = 12.0;
/// Least noise reckoned with, sRGB units: a level.
const LEAST_NOISE: f64 = 1.0 / 255.0;
/// How far, px, a codec's noise may have moved a border.
const STRAY: i64 = 3;
/// Most rounds.
const ROUNDS: usize = 40;

/// What the pixels are held against.
struct Picture<'a> {
    rgb: &'a [[f32; 3]],
    w: usize,
    h: usize,
    fills: Vec<FillEval<'a>>,
    /// Most that two fills may differ to trade a pixel.
    faint: f32,
    /// The variance of the noise, the same everywhere,
    even: f64,
    /// and what a codec's adds to it, block by block.
    codec: Option<&'a CodecNoise>,
    /// The labels before the codec's noise counted.
    first: Vec<u16>,
}

/// Move the pixels of `labels` between fills of nearly one colour so that the borders between
/// those are short (module docs). `sigma` is the noise, sRGB units. How many rounds changed
/// something.
pub(crate) fn shorten(
    labels: &mut [u16],
    rgb: &[[f32; 3]],
    (w, h): (usize, usize),
    fills: &[FillFit],
    sigma: f64,
    codec: Option<&CodecNoise>,
) -> usize {
    let mut of = Picture {
        rgb,
        w,
        h,
        fills: fills.iter().map(|f| f.model.eval()).collect(),
        faint: if codec.is_some() { FAINT_CODED } else { FAINT },
        even: sigma.max(LEAST_NOISE).powi(2),
        codec: None,
        first: Vec::new(),
    };
    let bell = bell();
    let run = |of: &Picture, labels: &mut [u16]| {
        let mut asked = Asked {
            open: vec![true; w * h],
            wants: vec![None; w * h],
        };
        (0..ROUNDS)
            .take_while(|_| of.round(labels, &bell, &mut asked) || of.give_away(labels, &mut asked))
            .count()
    };
    let rounds = run(&of, labels);
    let flat = |f: &FillFit| matches!(f.model, FillModel::Flat(_));
    if codec.is_none_or(|noise| noise.draft && !fills.iter().all(flat)) {
        return rounds;
    }
    of.codec = codec;
    of.first = labels.to_vec();
    rounds + run(&of, labels)
}

/// The pixels `all` of the labels `ids`, given to whichever of their two `fills` leaves the border
/// between them short, as in [`shorten`]'s first run. Whether any changed.
pub(super) fn trade(
    group: &mut [u32],
    ids: [u32; 2],
    all: &[usize],
    rgb: &[[f32; 3]],
    (w, h): (usize, usize),
    fills: [&FillModel; 2],
    sigma: f64,
) -> bool {
    let of = Picture {
        rgb,
        w,
        h,
        fills: fills.iter().map(|f| f.eval()).collect(),
        faint: FAINT_CODED,
        even: sigma.max(LEAST_NOISE).powi(2),
        codec: None,
        first: Vec::new(),
    };
    let mut labels = vec![u16::MAX; w * h];
    for &p in all {
        labels[p] = u16::from(group[p] == ids[1]);
    }
    let mut asked = Asked {
        open: vec![false; w * h],
        wants: vec![None; w * h],
    };
    for &p in all {
        asked.open[p] = sides(p, w, h).any(|q| labels[q] != labels[p]);
    }
    let bell = bell();
    let rounds = (0..ROUNDS).take_while(|_| of.round(&mut labels, &bell, &mut asked));
    if rounds.count() == 0 {
        return false;
    }
    for &p in all {
        group[p] = ids[usize::from(labels[p])];
    }
    true
}

/// What a border of so many pairs of neighbours costs, nats: one in no particular direction parts
/// 4/π of them a pixel of its length.
pub(super) fn price(pairs: usize) -> f64 {
    PRICE * std::f64::consts::FRAC_PI_4 * pairs as f64
}

/// The Gaussian a border's length is measured by, by distance.
fn bell() -> [f64; RADIUS + 1] {
    std::array::from_fn(|d| inkvec_core::math::DetMath::det_exp(-0.5 * (d as f64 / REACH).powi(2)))
}

/// What [`Picture::better`] said of each pixel. It reads the labels up to [`RADIUS`] px away, so
/// it says the same again until one of those changes, and after the first rounds few do.
struct Asked {
    /// Whether it is to be asked, for the first time or again.
    open: Vec<bool>,
    wants: Vec<Option<u16>>,
}

impl Asked {
    /// The label of pixel `p` changed.
    fn changed(&mut self, p: usize, (w, h): (usize, usize)) {
        let (x, y) = (p % w, p / w);
        for v in y.saturating_sub(RADIUS)..(y + RADIUS + 1).min(h) {
            let (from, to) = (x.saturating_sub(RADIUS), (x + RADIUS + 1).min(w));
            self.open[v * w + from..v * w + to].fill(true);
        }
    }
}

impl Picture<'_> {
    /// Fill `k`'s colour at pixel `p`.
    fn paint(&self, k: u16, p: usize) -> Option<[f32; 3]> {
        let (x, y) = ((p % self.w) as f64, (p / self.w) as f64);
        Some(self.fills.get(k as usize)?.color_at(x, y))
    }

    /// How much worse the colour `b` is for pixel `p` than the colour `a`, nats. Only what the
    /// pixel is off by along the line from one to the other tells them apart.
    fn worse(&self, p: usize, a: [f32; 3], b: [f32; 3], codec: Option<&CodecNoise>) -> f64 {
        let d: [f64; 3] = std::array::from_fn(|i| f64::from(b[i] - a[i]));
        let whole: f64 = d.iter().map(|v| v * v).sum();
        if whole < 1e-12 {
            return 0.0;
        }
        let at = (0..3)
            .map(|i| d[i] * f64::from(self.rgb[p][i] - a[i]))
            .sum::<f64>()
            / whole;
        let codec = codec.map_or(0.0, |noise| {
            let (x, y) = ((p % self.w) as i64, (p / self.w) as i64);
            along(&noise.at(self.w, (x, y), BORDER), &[d[0], d[1], d[2], 0.0]) / whole
        });
        // `(1 - at)²` against `at²`, of the way.
        0.5 * whole * (1.0 - 2.0 * at) / (self.even + codec)
    }

    /// Whether pixel `p` was within [`STRAY`] px of the border between two fills.
    fn was_near(&self, p: usize, a: u16, b: u16) -> bool {
        let (x, y) = ((p % self.w) as i64, (p / self.w) as i64);
        let has = |k: u16| {
            (-STRAY..=STRAY).any(|dy| {
                (-STRAY..=STRAY).any(|dx| {
                    let (u, v) = (x + dx, y + dy);
                    dx * dx + dy * dy <= STRAY * STRAY
                        && u >= 0
                        && v >= 0
                        && u < self.w as i64
                        && v < self.h as i64
                        && self.first[v as usize * self.w + u as usize] == k
                })
            })
        };
        has(a) && has(b)
    }

    /// One round of moves. Whether there were any.
    fn round(&self, labels: &mut [u16], bell: &[f64], asked: &mut Asked) -> bool {
        let (w, h) = (self.w, self.h);
        let old = &*labels;
        (asked.wants.par_iter_mut().zip(&mut asked.open).enumerate())
            .filter(|(_, (_, open))| **open)
            .for_each(|(p, (wants, open))| {
                (*wants, *open) = (self.better(old, bell, p), false);
            });
        let wanted: Vec<(usize, u16)> = (asked.wants.iter().enumerate())
            .filter_map(|(p, k)| Some((p, (*k)?)))
            .collect();
        let mut any = false;
        for (p, k) in wanted {
            if sides(p, w, h).any(|q| labels[q] == k) && holds_without(labels, w, h, p) {
                labels[p] = k;
                asked.changed(p, (w, h));
                any = true;
            }
        }
        any
    }

    /// The fill beside pixel `p` that it is better given to, if there is one.
    fn better(&self, labels: &[u16], bell: &[f64], p: usize) -> Option<u16> {
        let (w, h) = (self.w, self.h);
        let own = labels[p];
        let beside = |k: u16| sides(p, w, h).any(|q| labels[q] == k);
        if sides(p, w, h).all(|q| labels[q] == own) {
            return None;
        }
        let mine = self.paint(own, p)?;
        let (x, y) = (p % w, p / w);
        let mut share: Vec<(u16, f64)> = Vec::with_capacity(4);
        let mut total = 0.0;
        for v in y.saturating_sub(RADIUS)..(y + RADIUS + 1).min(h) {
            for u in x.saturating_sub(RADIUS)..(x + RADIUS + 1).min(w) {
                let k = labels[v * w + u];
                let g = bell[u.abs_diff(x)] * bell[v.abs_diff(y)];
                total += g;
                match share.iter_mut().find(|s| s.0 == k) {
                    Some(s) => s.1 += g,
                    None => share.push((k, g)),
                }
            }
        }
        let alike = |k: u16| self.paint(k, p).filter(|&c| within(self.faint, c, mine));
        // A blend: something else than these fills is beside it.
        let blend = (y.saturating_sub(1)..(y + 2).min(h))
            .flat_map(|v| (x.saturating_sub(1)..(x + 2).min(w)).map(move |u| v * w + u))
            .any(|q| labels[q] != own && alike(labels[q]).is_none());
        let price = PRICE * (2.0 * std::f64::consts::PI).sqrt() / REACH / total;
        let cost = |&(k, g): &(u16, f64)| {
            let c = alike(k)?;
            let miss = if blend {
                0.0
            } else {
                let codec = self.codec.filter(|_| self.was_near(p, own, k));
                self.worse(p, mine, c, codec)
            };
            Some((miss - price * g, k))
        };
        let now = cost(share.iter().find(|s| s.0 == own)?)?;
        let best = (share.iter().filter(|s| s.0 != own && beside(s.0)))
            .filter_map(cost)
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))?;
        (best.0 < now.0 - 1e-9).then_some(best.1)
    }

    /// Give each patch of one fill to the fill it has the longest border with, if what that
    /// misses costs less than the border does. Whether any went.
    fn give_away(&self, labels: &mut [u16], asked: &mut Asked) -> bool {
        let (w, h) = (self.w, self.h);
        let (patch, fills) = crate::regions::split_components(labels, w, h);
        let mut patches: Vec<Vec<usize>> = vec![Vec::new(); fills.len()];
        for (p, &c) in patch.iter().enumerate() {
            patches[c as usize].push(p);
        }
        let mut any = false;
        for px in &patches {
            let own = labels[px[0]];
            let mut beside: Vec<(u16, usize)> = Vec::new();
            for k in px.iter().flat_map(|&p| sides(p, w, h)).map(|q| labels[q]) {
                match beside.iter_mut().find(|b| b.0 == k) {
                    Some(b) => b.1 += 1,
                    None if k != own => beside.push((k, 1)),
                    None => {}
                }
            }
            let Some((k, pairs)) = (beside.into_iter()).max_by_key(|b| (b.1, u16::MAX - b.0))
            else {
                continue;
            };
            let border = price(pairs);
            let more = px.iter().try_fold(0.0, |sum, &p| {
                let (a, b) = (self.paint(own, p)?, self.paint(k, p)?);
                within(self.faint, a, b).then(|| sum + self.worse(p, a, b, None))
            });
            if more.is_some_and(|m| m < border) {
                for &p in px {
                    labels[p] = k;
                    asked.changed(p, (w, h));
                }
                any = true;
            }
        }
        any
    }
}

/// Whether two colours are within `most` of each other.
fn within(most: f32, a: [f32; 3], b: [f32; 3]) -> bool {
    (0..3).all(|c| (a[c] - b[c]).abs() <= most)
}

/// The pixels that share a side with `p`.
pub(super) fn sides(p: usize, w: usize, h: usize) -> impl Iterator<Item = usize> {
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

/// Whether the patch that pixel `p` is in stays in one piece without it, as far as the eight
/// pixels around it tell: those of its label that share a side with it hang together there.
fn holds_without(labels: &[u16], w: usize, h: usize, p: usize) -> bool {
    /// Around the pixel, a side and a corner in turn.
    const RING: [(isize, isize); 8] = [
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ];
    let (x, y) = ((p % w) as isize, (p / w) as isize);
    let same = RING.map(|(dx, dy)| {
        let (u, v) = (x + dx, y + dy);
        let inside = u >= 0 && v >= 0 && u < w as isize && v < h as isize;
        inside && labels[v as usize * w + u as usize] == labels[p]
    });
    let begins = |&i: &usize| same[i] && !(same[(i + 7) % 8] && same[(i + 6) % 8]);
    (0..8).step_by(2).filter(begins).count() == 1
}

#[cfg(test)]
mod tests;
