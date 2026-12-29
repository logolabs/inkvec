//! Faint features: areas a few levels off their region's fill, cut out where a step shows.
//!
//! [`super`] asks each pixel alone whether its fill explains it, and has to ask for eight times
//! the noise. On a JPEG that is 20 levels, and the white frame of the goggles in
//! `noto-emoji/emoji_u1f469_1f3fb_200d_1f52c`, 12 to 17 levels from the lens, was painted over.
//! But noise does not put a thousand pixels on the same side of the fill. So here the area is
//! asked, not the pixel. It becomes a region of its own if
//!
//! * it is no rim of a codec's ringing: some of it is thick, and away from every edge ([`CORE`]);
//! * its border is a step in the picture, not a slope ([`pays`]): a shading that no fill follows
//!   well is as far off, but nobody drew a border there;
//! * what its own colour mends, in nats, is more than its border costs, at the price that
//!   [`super::super::borders`] puts on one.

use super::*;
use crate::gradient::borders;

/// Least residual of a pixel of such an area, averaged over the pixels around it, sRGB units.
const OFF: f64 = 6.0 / 255.0;
/// Fewest pixels of it that have all their neighbours in it, away from every edge.
const CORE: usize = 16;
/// What part of the step to the new colour the picture has to climb within three pixels, all along
/// the border. Artists' borders give 0.8 to 1, the glow of a candle (`noto-emoji/emoji_u1f56f`) 0.5.
const STEEP: f64 = 0.75;
/// The most rounds: with one feature gone, the fill it was cut from fits, and may show another.
const ROUNDS: usize = 3;

/// Cut the faint features out of their regions. Labels, fills and inks are extended as by
/// [`super::mint_features`]. Returns how many there were.
pub(super) fn carve(
    img: &CarveImage,
    labels: &mut [u16],
    fills: &mut Vec<FillFit>,
    ink: &mut Vec<usize>,
) -> usize {
    let mut all = 0;
    for _ in 0..ROUNDS {
        let found = features(img, labels, fills);
        if found.is_empty() {
            break;
        }
        let mut changed: Vec<usize> = Vec::new();
        for group in found {
            let new = fills.len();
            if new >= u16::MAX as usize || all >= CARVE_MAX {
                break;
            }
            let parent = labels[group[0]] as usize;
            let colour = median_colour(img.rgb, &group);
            for &p in &group {
                labels[p] = new as u16;
            }
            fills.push(flat_only(colour, img.lambda));
            ink.push(nearest_ink(img.pal, colour).unwrap_or(parent));
            for l in [parent, new] {
                if !changed.contains(&l) {
                    changed.push(l);
                }
            }
            all += 1;
        }
        refit_parents(img, labels, fills, changed);
    }
    all
}

/// The areas to be cut out, each as its pixels.
fn features(img: &CarveImage, labels: &[u16], fills: &[FillFit]) -> Vec<Vec<usize>> {
    let (w, h) = (img.w, img.h);
    let own = off_fill(img, labels, fills);
    let around = |p: usize| {
        let (x, y) = (p % w, p / w);
        (y.saturating_sub(1)..(y + 2).min(h))
            .flat_map(move |v| (x.saturating_sub(1)..(x + 2).min(w)).map(move |u| v * w + u))
    };
    // Only around a pixel that is off by itself can the mean be.
    let mut near = vec![false; w * h];
    for p in (0..w * h).filter(|&p| own[p].iter().any(|v| v.abs() > OFF)) {
        around(p).for_each(|q| near[q] = true);
    }
    let mean: Vec<[f64; 3]> = (0..w * h)
        .map(|p| {
            if !near[p] {
                return [0.0; 3];
            }
            let (mut sum, mut n) = ([0.0; 3], 0.0);
            for q in around(p).filter(|&q| labels[q] == labels[p]) {
                n += 1.0;
                (0..3).for_each(|k| sum[k] += own[q][k]);
            }
            sum.map(|v| v / n)
        })
        .collect();
    let off = |p: usize| mean[p].iter().any(|v| v.abs() > OFF);
    let mut seen = vec![false; w * h];
    let mut within = vec![false; w * h];
    let mut found = Vec::new();
    for start in 0..w * h {
        if seen[start] || !off(start) {
            continue;
        }
        seen[start] = true;
        let (mut group, mut next) = (vec![start], 0);
        while next < group.len() {
            let p = group[next];
            next += 1;
            for q in sides(p, w, h) {
                let along = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
                if !seen[q] && labels[q] == labels[p] && off(q) && along(mean[p], mean[q]) > 0.0 {
                    seen[q] = true;
                    group.push(q);
                }
            }
        }
        if group.len() < CORE {
            continue;
        }
        group.iter().for_each(|&p| within[p] = true);
        let core = |&&p: &&usize| {
            around(p).all(|q| within[q]) && beyond_band(labels, w, h, p, img.codec_band)
        };
        let cut =
            group.iter().filter(core).count() >= CORE && pays(img, labels, fills, &group, &within);
        group.iter().for_each(|&p| within[p] = false);
        if cut {
            found.push(group);
        }
    }
    found
}

/// What each pixel is off its label's fill by.
fn off_fill(img: &CarveImage, labels: &[u16], fills: &[FillFit]) -> Vec<[f64; 3]> {
    let fills: Vec<_> = fills.iter().map(|f| f.model.eval()).collect();
    (0..labels.len())
        .map(|p| {
            let c = fills[labels[p] as usize].color_at((p % img.w) as f64, (p / img.w) as f64);
            std::array::from_fn(|k| f64::from(img.rgb[p][k] - c[k]))
        })
        .collect()
}

/// Whether the area is worth a region of its own.
fn pays(
    img: &CarveImage,
    labels: &[u16],
    fills: &[FillFit],
    group: &[usize],
    within: &[bool],
) -> bool {
    let (w, h, rgb) = (img.w, img.h, img.rgb);
    let new = median_colour(rgb, group);
    let old = fills[labels[group[0]] as usize].model.eval();
    let old_at = |p: usize| old.color_at((p % w) as f64, (p / w) as f64);
    let miss = |p: usize, c: [f32; 3]| {
        (0..3)
            .map(|k| f64::from(rgb[p][k] - c[k]).powi(2))
            .sum::<f64>()
    };
    let mends = group
        .iter()
        .map(|&p| miss(p, old_at(p)) - miss(p, new))
        .sum::<f64>()
        / (2.0 * img.sigma_noise.max(1.0 / 255.0).powi(2));
    let mut border = 0usize;
    // The climb of the picture along the step, and what a whole step would climb.
    let (mut climb, mut whole) = (0.0, 0.0);
    for &p in group {
        let (x, y) = ((p % w) as isize, (p / w) as isize);
        for q in sides(p, w, h).filter(|&q| labels[q] == labels[p] && !within[q]) {
            border += 1;
            // From one pixel further in to one further out are three, and two more on either side say
            // how the picture slopes there. A slope that just goes on is no step.
            let (dx, dy) = ((q % w) as isize - x, (q / w) as isize - y);
            let at = |s: isize, inner: bool| {
                let (u, v) = (x + s * dx, y + s * dy);
                let there = u >= 0 && v >= 0 && u < w as isize && v < h as isize;
                let i = there.then_some(v as usize * w + u as usize)?;
                (labels[i] == labels[p] && within[i] == inner).then_some(&rgb[i])
            };
            let (Some(a), Some(b)) = (at(-1, true), at(2, false)) else {
                continue;
            };
            let (a3, b3) = (at(-3, true), at(4, false));
            if a3.is_none() && b3.is_none() {
                continue;
            }
            let c = old_at(q);
            for k in 0..3 {
                let d = f64::from(new[k] - c[k]);
                let slope = match (a3.map(|a3| a3[k] - a[k]), b3.map(|b3| b[k] - b3[k])) {
                    (Some(i), Some(o)) => 0.5 * (i + o),
                    (i, o) => i.or(o).unwrap_or(0.0),
                };
                climb += d * f64::from(a[k] - b[k] - 1.5 * slope);
                whole += d * d;
            }
        }
    }
    let price = borders::PRICE * std::f64::consts::FRAC_PI_4 * border as f64;
    whole > 0.0 && climb >= STEEP * whole && mends > price + 4.0 * img.lambda
}

/// The pixels that share a side with `p`.
fn sides(p: usize, w: usize, h: usize) -> impl Iterator<Item = usize> {
    borders::sides(p, w, h)
}

#[cfg(test)]
mod tests;
