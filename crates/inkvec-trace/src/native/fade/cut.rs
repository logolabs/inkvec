//! See-through shading cut at its real edges, one fade to a part.
//!
//! # The problem
//!
//! [`super::merge_fades`] tries one fade for a whole connected see-through area. Bubbles that
//! overlap are one such area and no one gradient, so they came back as the palette found them:
//! rings of one opacity each, with edges drawn by rounding. The bath of
//! `noto-emoji/emoji_u1f6c0_1f3ff` took 4,696 numbers at 512 px where the artist's file has
//! 1,739.
//!
//! # The method
//!
//! What `gradient::bands::recut` does for opaque shading, on colour and opacity at once:
//!
//! 1. The area takes in the clear ground it encloses: a bubble fades to nothing at its centre.
//! 2. It is cut where colour or opacity steps within two pixels, and nowhere else.
//! 3. Each part takes the fade, or the one colour at one opacity, that costs least.
//! 4. The pixels beside an edge go to whichever part around fits them best.
//!
//! 5. A part too small to be one goes to the part around it ([`sweep`]), and a fade that hardly
//!    differs from a flat colour becomes one ([`UNSEEN`]).
//!
//! In a small bubble most pixels are beside an edge, and there is nothing to cut. There its bands
//! are joined two by two instead, for as long as one fade costs less than two ([`knit`]).
//!
//! The new paint is kept if it costs less than the bands, every region charged for its outline.

use super::{alpha_params, fit_colour_stops, Fade, FadeFit};
use crate::gradient::bands::recut::{around, beside_edge, REGION_PARAMS, SHAPE_PRICE, VERBATIM};
use crate::gradient::{self, FillModel};

/// Fewest pixels of a part, as in `recut`.
const LEAST: usize = 2 * gradient::MIN_GRADIENT_PIXELS;
/// Most squared error, per pixel of the whole picture, that a fade may save and still be painted
/// flat. The bath of `noto-emoji/emoji_u1f6c0_1f3ff` at 512 px has 41 gradients without this and 33
/// with it, at the same colour error against the artist's drawing; at four times as much its bubbles
/// show steps.
const UNSEEN: f64 = 2e-6;
/// How far a pixel beside an edge looks for its part, px.
const REACH: usize = 2;

/// What a part is painted with: a fade, or a colour at one opacity.
pub(super) enum Paint {
    /// The opacity varies.
    Fade(Fade),
    /// It does not.
    Wash([f32; 3], f32),
}

impl Paint {
    /// Colour and opacity at pixel `p` of an image `w` wide.
    fn at(&self, p: usize, w: usize) -> ([f32; 3], f32) {
        match self {
            Paint::Fade(f) => f.at(p, w),
            Paint::Wash(c, a) => (*c, *a),
        }
    }

    fn params(&self) -> f64 {
        match self {
            Paint::Fade(f) => alpha_params(&f.alpha) + 3.0 * f.alpha.stops().len() as f64,
            Paint::Wash(..) => 4.0,
        }
    }
}

/// The see-through area `area` (ascending) painted part by part: each paint with its pixels, or
/// `None` where the old paint, `old` per pixel and in `regions` connected pieces, is as cheap.
pub(super) fn cut(
    fit: &FadeFit,
    area: &[usize],
    old: impl Fn(usize) -> ([f32; 3], f32),
    regions: usize,
) -> Option<Vec<(Paint, Vec<usize>)>> {
    let (w, h) = (fit.w, fit.h);
    let price = |params: f64| fit.lambda * (params + REGION_PARAMS) + SHAPE_PRICE * (w * h) as f64;
    let miss = |p: usize, m: ([f32; 3], f32)| {
        (0.5 * super::fade_chi2(&[p], fit.rgb, fit.alpha, fit.sigma, |_| m)).min(VERBATIM)
    };
    let before = area.iter().map(|&p| miss(p, old(p))).sum::<f64>() + price(4.0) * regions as f64;

    let mut own = vec![0u32; w * h];
    area.iter().for_each(|&p| own[p] = 1);
    let look = super::super::rgba_w(fit.rgb, fit.alpha);
    let open: Vec<usize> = (area.iter().copied())
        .filter(|&p| !beside_edge(&look, (w, h), p, false))
        .collect();
    let mut parts = pieces(&open, w, h);
    parts.retain(|p| p.len() >= LEAST);
    if fit.dbg {
        eprintln!(
            "  fades cut: {} px, {} open, parts {:?}, before {before:.0}, a wash {:.0}",
            area.len(),
            open.len(),
            parts.iter().map(Vec::len).collect::<Vec<_>>(),
            price(4.0)
        );
    }
    // Mostly pixels beside an edge: too small to be cut there, so its bands are joined instead.
    let seen: usize = parts.iter().map(Vec::len).sum();
    if 2 * seen < area.len() {
        parts = knit(fit, area, &old, &miss, &price);
    }
    if parts.is_empty() || price(4.0) * parts.len() as f64 >= before {
        return None;
    }
    // Per pixel, one more than its part.
    let mut to = vec![0u32; w * h];
    for (k, part) in parts.iter().enumerate() {
        part.iter().for_each(|&p| to[p] = k as u32 + 1);
    }
    let mut paints: Vec<Paint> = (parts.iter().enumerate())
        .map(|(k, part)| paint(fit, part, |p| to[p] == k as u32 + 1))
        .collect();

    let mut left: Vec<usize> = area.iter().copied().filter(|&p| to[p] == 0).collect();
    while !left.is_empty() {
        let found: Vec<(usize, u32)> = (left.iter())
            .filter_map(|&p| {
                let (x, y) = (p % w, p / w);
                let mut near: Vec<u32> = (y.saturating_sub(REACH)..(y + REACH + 1).min(h))
                    .flat_map(|v| {
                        (x.saturating_sub(REACH)..(x + REACH + 1).min(w)).map(move |u| v * w + u)
                    })
                    .map(|q| to[q])
                    .filter(|&k| k > 0)
                    .collect();
                near.sort_unstable();
                near.dedup();
                (near.into_iter())
                    .map(|k| (miss(p, paints[k as usize - 1].at(p, w)), k))
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(_, k)| (p, k))
            })
            .collect();
        if found.is_empty() {
            return None;
        }
        found.iter().for_each(|&(p, k)| to[p] = k);
        left.retain(|&p| to[p] == 0);
    }
    sweep(area, &mut to, paints.len(), (w, h));
    let mut at: Vec<Vec<usize>> = vec![Vec::new(); paints.len()];
    area.iter().for_each(|&p| at[to[p] as usize - 1].push(p));
    // A fade that nobody would see is a flat colour. Only now: chosen before the pixels beside an
    // edge have their part, the flat colour would draw them to the wrong one.
    for (paint, px) in paints.iter_mut().zip(&at) {
        if px.is_empty() || !matches!(paint, Paint::Fade(_)) {
            continue;
        }
        let flat = wash(fit, px);
        let off = |paint: &Paint| super::fade_chi2(px, fit.rgb, fit.alpha, 1.0, |p| paint.at(p, w));
        if off(&flat) - off(paint) < UNSEEN * (w * h) as f64 {
            *paint = flat;
        }
    }
    let after: f64 = (paints.iter().zip(&at))
        .map(|(paint, px)| {
            let missed: f64 = px.iter().map(|&p| miss(p, paint.at(p, w))).sum();
            missed + price(paint.params()) * pieces(px, w, h).len() as f64
        })
        .sum();
    if fit.dbg {
        eprintln!(
            "  fades cut: {} px, {regions} bands cost {before:.0}, {} parts cost {after:.0}",
            area.len(),
            paints.len()
        );
    }
    (after < before).then(|| paints.into_iter().zip(at).collect())
}

/// Give every crumb, a piece of a part that is too small to be one and not the part's largest, to
/// the part it touches most. `to` holds one more than each pixel's part.
fn sweep(area: &[usize], to: &mut [u32], parts: usize, (w, h): (usize, usize)) {
    for k in 1..=parts as u32 {
        let px: Vec<usize> = area.iter().copied().filter(|&p| to[p] == k).collect();
        let mut pieces = pieces(&px, w, h);
        pieces.sort_by_key(|p| std::cmp::Reverse(p.len()));
        for crumb in pieces.iter().skip(1).filter(|p| p.len() < LEAST) {
            let mut beside = vec![0u32; parts + 1];
            for &p in crumb {
                around(p, w, h).for_each(|q| beside[to[q] as usize] += 1);
            }
            beside[0] = 0;
            beside[k as usize] = 0;
            let most = (1..=parts).max_by_key(|&j| (beside[j], std::cmp::Reverse(j)));
            if let Some(j) = most.filter(|&j| beside[j] > 0) {
                crumb.iter().for_each(|&p| to[p] = j as u32);
            }
        }
    }
}

/// Most pixels of an area whose bands [`knit`] joins: every pair of neighbours is fitted.
const KNIT: usize = 4096;

/// The bands of `area`, `old` telling them apart, joined two by two for as long as that costs
/// less, the best pair first.
fn knit(
    fit: &FadeFit,
    area: &[usize],
    old: &impl Fn(usize) -> ([f32; 3], f32),
    miss: &impl Fn(usize, ([f32; 3], f32)) -> f64,
    price: &impl Fn(f64) -> f64,
) -> Vec<Vec<usize>> {
    let (w, h) = (fit.w, fit.h);
    if area.len() > KNIT {
        return Vec::new();
    }
    let mut to = vec![usize::MAX; w * h];
    let mut parts: Vec<Vec<usize>> = Vec::new();
    let mut inside = vec![false; w * h];
    area.iter().for_each(|&p| inside[p] = true);
    for &first in area {
        if to[first] != usize::MAX {
            continue;
        }
        let (k, band) = (parts.len(), old(first));
        to[first] = k;
        let (mut part, mut at) = (vec![first], 0);
        while at < part.len() {
            for q in around(part[at], w, h) {
                if inside[q] && to[q] == usize::MAX && old(q) == band {
                    to[q] = k;
                    part.push(q);
                }
            }
            at += 1;
        }
        part.sort_unstable();
        parts.push(part);
    }
    // A pixel on the rim of the area is a blend with what is beside it.
    let whole = |p: usize| around(p, w, h).filter(|&q| inside[q]).count() == 4;
    let cost = |px: &[usize]| {
        let seen: Vec<usize> = px.iter().copied().filter(|&p| whole(p)).collect();
        let seen = if seen.len() < gradient::MIN_GRADIENT_PIXELS {
            px
        } else {
            &seen
        };
        let paint = paint(fit, seen, |p| seen.binary_search(&p).is_ok());
        let missed: f64 = px.iter().map(|&p| miss(p, paint.at(p, w))).sum();
        missed + price(paint.params())
    };
    let join = |a: &[usize], b: &[usize]| {
        let mut all = [a, b].concat();
        all.sort_unstable();
        all
    };
    let mut costs: Vec<f64> = parts.iter().map(|p| cost(p)).collect();
    let mut gain: std::collections::BTreeMap<(usize, usize), f64> = Default::default();
    loop {
        for &p in area {
            for q in around(p, w, h).filter(|&q| inside[q] && to[q] > to[p]) {
                let (a, b) = (to[p], to[q]);
                gain.entry((a, b))
                    .or_insert_with(|| costs[a] + costs[b] - cost(&join(&parts[a], &parts[b])));
            }
        }
        let best = gain
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0)));
        let Some((&(a, b), &g)) = best.filter(|b| *b.1 > 0.0) else {
            break;
        };
        let joined = std::mem::take(&mut parts[b]);
        parts[a] = join(&parts[a], &joined);
        parts[a].iter().for_each(|&p| to[p] = a);
        costs[a] = costs[a] + costs[b] - g;
        gain.retain(|k, _| ![k.0, k.1].iter().any(|&k| k == a || k == b));
    }
    parts.retain(|p| !p.is_empty());
    parts
}

/// The cheapest paint of `part`.
fn paint(fit: &FadeFit, part: &[usize], member: impl Fn(usize) -> bool + Sync) -> Paint {
    let least = gradient::least_ramp(fit.sigma);
    let fits = gradient::fit_pixels_with_lin(
        fit.grey,
        None,
        fit.w,
        fit.h,
        part,
        member,
        |_| true,
        &gradient::PLAIN,
        true,
        fit.sigma,
        fit.lambda,
    );
    let best = (fits.into_iter())
        .filter(|f| !matches!(f.model, FillModel::Glazed { .. }) && !f.model.has_edge(least))
        .map(|f| {
            let cost = 0.5 * f.chi2 / 3.0 + fit.lambda * alpha_params(&f.model);
            (f.model, cost)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1));
    match best {
        Some((alpha, _)) if alpha.is_gradient() => {
            let color = fit_colour_stops(&alpha, part, fit.rgb, fit.alpha, fit.w);
            Paint::Fade(Fade { color, alpha })
        }
        _ => wash(fit, part),
    }
}

/// The one colour at one opacity that `part` comes nearest to.
fn wash(fit: &FadeFit, part: &[usize]) -> Paint {
    let sums = super::straight_colour_sums(
        &vec![0; part.len()],
        &pick(fit.rgb, part),
        &pick(fit.alpha, part),
        part.len(),
        1,
    );
    let mut opacity = pick(fit.alpha, part);
    let mid = opacity.len() / 2;
    let a = *opacity.select_nth_unstable_by(mid, |x, y| x.total_cmp(y)).1;
    Paint::Wash(super::straight_colour(&sums[0]).unwrap_or([1.0; 3]), a)
}

fn pick<T: Copy>(of: &[T], px: &[usize]) -> Vec<T> {
    px.iter().map(|&p| of[p]).collect()
}

/// The 4-connected pieces of a pixel set, each ascending, by first pixel.
pub(super) fn pieces(px: &[usize], w: usize, h: usize) -> Vec<Vec<usize>> {
    let mut left = vec![false; w * h];
    px.iter().for_each(|&p| left[p] = true);
    let mut out = Vec::new();
    for &first in px {
        if !std::mem::replace(&mut left[first], false) {
            continue;
        }
        let (mut piece, mut at) = (vec![first], 0);
        while at < piece.len() {
            for q in around(piece[at], w, h) {
                if std::mem::replace(&mut left[q], false) {
                    piece.push(q);
                }
            }
            at += 1;
        }
        piece.sort_unstable();
        out.push(piece);
    }
    out
}
