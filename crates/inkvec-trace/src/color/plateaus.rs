//! The colours a lossy picture holds beyond doubt, and what follows from them.
//!
//! # The problem
//!
//! Quality used to judge every colour of a JPEG by one noise level for the whole image. So two
//! inks 24 levels apart in one channel were one (`synthetic/mosaic_grid6` came back with
//! gradients where neighbouring tiles had been taken for one), while one black came back as
//! `#000000`, `#000413` and `#0e0000`, depending on what lay beside it.
//!
//! # What a codec does
//!
//! A JPEG throws detail away by blocks, so a colour step damages the blocks it crosses and no
//! others. On 82 icons of the `web` tier (400 px), against the artist's own drawing at that
//! size, the channel furthest off is, in 8-bit levels, by distance to a step ([`STEP`]):
//!
//! | px | 0 | 1 | 2 | 3-4 | 5-6 | 7-8 | 9-12 | 13 on |
//! |---|---|---|---|---|---|---|---|---|
//! | median | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
//! | 90 % | 11 | 5 | 3 | 2 | 1 | 1 | 1 | 1 |
//! | 99 % | 18 | 9 | 6 | 5 | 4 | 3 | 1 | 1 |
//!
//! So a flat patch out of a step's reach has the artist's colour to a level, however near
//! another ink that is. Closer in, the brightness is right and the colour is not: chroma is
//! stored at half the resolution, and bleeds.
//!
//! # The method
//!
//! 1. **Plateaus** ([`find`]): the colours of flat patches out of reach of every step. A slow
//!    gradient is flat too, over a few pixels, but shows the next colours as often.
//! 2. **Palette** (`super::mdl::extract`): the walk's inks, with the plateaus in place of those
//!    that are the same colour, and beside those that are not.
//! 3. **Colours** ([`settle`]): a flat region is judged by its pixels farthest from a step. If
//!    they are as near to a plateau, to black or white, or to a region that shows more, as the
//!    codec's error at that distance, it has that colour. Regions that touch and have become
//!    one colour become one region.
//!
//! # Measured
//!
//! The gate's 246 icons as JPEGs. The 217 without gradients came back in 967 colours and now do
//! in 750, where the artists used 637; their colour error fell by 5 % and the false steps in
//! them by two thirds. On the 29 with gradients 921 colours became 667, at 2 % more colour
//! error. An image that is not from a lossy codec is not touched.

use crate::fast::ycc;
use crate::gradient::{FillFit, FillModel};
use std::collections::BTreeMap;

/// Least difference between neighbours that is a step, in one channel.
const STEP: f32 = 6.0 / 255.0;
/// How far a step reaches, px: a block of the codec.
pub(crate) const REACH: u8 = 8;
/// Colours this far apart in no channel are one plateau's, 8-bit levels.
const SPREAD: i32 = 2;
/// An ink of the palette this near a plateau in every channel is that plateau's colour.
pub(crate) const SAME: f32 = 3.0 / 255.0;
/// How far around it a pixel of a plateau sees nothing else, px.
const FLAT: usize = 3;
/// Fewest pixels of a plateau, and fewest a region's colour is read from.
const LEAST: u32 = 24;
/// How far, in 8-bit levels, the codec may move the colour of a region whose best pixels are
/// 0, 1, 2 ... px from a step, with chroma counted half (`crate::fast`'s metric for the same).
const MOVED: [f32; REACH as usize + 2] = [10.0, 10.0, 5.0, 3.6, 2.4, 2.4, 2.0, 2.0, 2.0, 2.0];
/// The two colours nobody arrives at by accident.
const PURE: [[f32; 3]; 2] = [[0.0; 3], [1.0; 3]];

/// Per pixel, the distance to the nearest colour step, px along the longer axis: 0 beside one,
/// and `REACH + 1` for all that is out of reach.
pub(crate) fn step_distance(rgb: &[[f32; 3]], w: usize, h: usize) -> Vec<u8> {
    let step = |p: usize, q: usize| (0..3).any(|k| (rgb[p][k] - rgb[q][k]).abs() >= STEP);
    let far = REACH + 1;
    let mut d = vec![far; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            if x + 1 < w && step(p, p + 1) {
                (d[p], d[p + 1]) = (0, 0);
            }
            if y + 1 < h && step(p, p + w) {
                (d[p], d[p + w]) = (0, 0);
            }
        }
    }
    // Out from every step, down and then back up.
    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            let mut near = d[p];
            if x > 0 {
                near = near.min(d[p - 1] + 1);
            }
            if y > 0 {
                let above = &d[p - w - usize::from(x > 0)..=p - w + usize::from(x + 1 < w)];
                near = above.iter().fold(near, |m, &v| m.min(v + 1));
            }
            d[p] = near;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let p = y * w + x;
            let mut near = d[p];
            if x + 1 < w {
                near = near.min(d[p + 1] + 1);
            }
            if y + 1 < h {
                let below = &d[p + w - usize::from(x > 0)..=p + w + usize::from(x + 1 < w)];
                near = below.iter().fold(near, |m, &v| m.min(v + 1));
            }
            d[p] = near.min(far);
        }
    }
    d
}

/// Per pixel, how far any channel of any pixel up to `reach` px away, on both axes, is from its
/// own: `levels` holds the channels of one pixel after the other, `w` pixels to a row. The least
/// and the greatest value of a square are found along the rows and then along the columns.
fn spread(levels: &[u8], w: usize, reach: usize) -> Vec<u8> {
    let row = 3 * w;
    let extreme = |of: fn(u8, u8) -> u8| {
        let fold = |to: &mut [u8], with: &[u8]| {
            to.iter_mut().zip(with).for_each(|(t, &v)| *t = of(*t, v));
        };
        let mut across = levels.to_vec();
        for (to, own) in across.chunks_exact_mut(row).zip(levels.chunks_exact(row)) {
            for d in (1..=reach.min(w - 1)).map(|k| 3 * k) {
                fold(&mut to[..row - d], &own[d..]);
                fold(&mut to[d..], &own[..row - d]);
            }
        }
        let mut all = across.clone();
        for d in (1..=reach)
            .map(|k| k * row)
            .take_while(|&d| d < across.len())
        {
            let n = all.len() - d;
            fold(&mut all[..n], &across[d..]);
            fold(&mut all[d..], &across[..n]);
        }
        all
    };
    let (low, high) = (extreme(u8::min), extreme(u8::max));
    let of = |v: &[u8]| v.as_chunks::<3>().0.to_vec();
    (of(levels).iter().zip(of(&low)).zip(of(&high)))
        .map(|((c, l), h)| (0..3).fold(0, |m, k| m.max(c[k] - l[k]).max(h[k] - c[k])))
        .collect()
}

/// The plateaus of a lossy intake.
pub(crate) struct Plateaus {
    /// Their colours, those that show most first ([`find`]).
    pub(crate) colours: Vec<[f32; 3]>,
    steps: Vec<u8>,
}

impl Plateaus {
    pub(crate) fn of(rgb: &[[f32; 3]], w: usize, h: usize) -> Self {
        let steps = step_distance(rgb, w, h);
        let colours = find(rgb, w, h, &steps);
        crate::diag!("palette", "lossy intake: {} plateaus", colours.len());
        Self { colours, steps }
    }

    /// Give the flat regions their colours ([`settle`]).
    pub(crate) fn settle(&self, labels: &mut [u16], fills: &mut [FillFit], rgb: &[[f32; 3]]) {
        let n = settle(labels, fills, rgb, &self.colours, &self.steps);
        crate::diag!(
            "fills",
            "given a colour the picture holds beyond doubt: {n}"
        );
    }
}

/// The plateaus of an image, those that show most first, `steps` being [`step_distance`].
fn find(rgb: &[[f32; 3]], w: usize, h: usize, steps: &[u8]) -> Vec<[f32; 3]> {
    if w * h == 0 {
        return Vec::new();
    }
    let levels: Vec<u8> = (rgb.iter().flatten())
        .map(|v| (v * 255.0 + 0.5) as u8)
        .collect();
    let spread = spread(&levels, w, FLAT);
    let off = |a: [i32; 3], b: [i32; 3]| (0..3).fold(0, |m, k| m.max((a[k] - b[k]).abs()));
    // Per colour out of every step's reach: its pixels, and those in a flat patch.
    let mut seen: BTreeMap<[i32; 3], (u32, u32)> = BTreeMap::new();
    let mut run = ([0; 3], (0, 0));
    for ((c, &step), &spread) in levels.as_chunks::<3>().0.iter().zip(steps).zip(&spread) {
        if step <= REACH {
            continue;
        }
        let c = c.map(i32::from);
        if c != run.0 {
            let n = seen.entry(run.0).or_default();
            *n = (n.0 + run.1 .0, n.1 + run.1 .1);
            run = (c, (0, 0));
        }
        run.1 .0 += 1;
        run.1 .1 += u32::from(i32::from(spread) <= SPREAD);
    }
    let n = seen.entry(run.0).or_default();
    *n = (n.0 + run.1 .0, n.1 + run.1 .1);
    let mut left: Vec<([i32; 3], u32)> = seen.iter().map(|(&c, n)| (c, n.1)).collect();
    left.sort_by_key(|q| std::cmp::Reverse(q.1));
    let mut out: Vec<[f32; 3]> = Vec::new();
    while let Some(&(top, most)) = left.first() {
        // Most pixels of a plateau show its colour to the level.
        if most < LEAST / 4 {
            break;
        }
        let (mut n, mut sum) = (0u32, [0.0f64; 3]);
        left.retain(|&(c, m)| {
            let own = off(top, c) <= SPREAD;
            if own {
                n += m;
                (0..3).for_each(|k| sum[k] += f64::from(m) * f64::from(c[k]));
            }
            !own
        });
        let next = SPREAD + 1..=SPREAD + 2;
        let slope: u32 = (seen.iter())
            .filter(|q| next.contains(&off(top, *q.0)))
            .map(|q| q.1 .0)
            .sum();
        if n < LEAST || slope > n / 10 {
            continue;
        }
        let mean = sum.map(|s| ((s / f64::from(n)).round() / 255.0) as f32);
        let near = |c: &[f32; 3]| (0..3).all(|k| (c[k] - mean[k]).abs() * 255.0 < 2.5);
        let color = PURE.into_iter().find(near).unwrap_or(mean);
        if !out.contains(&color) {
            out.push(color);
        }
    }
    out
}

/// Give every flat region its artist's colour, as far as the picture can tell (module docs,
/// step 3), `steps` being [`step_distance`], and merge the regions that have become one.
/// Returns how many regions changed colour.
fn settle(
    labels: &mut [u16],
    fills: &mut [FillFit],
    rgb: &[[f32; 3]],
    plateaus: &[[f32; 3]],
    steps: &[u8],
) -> usize {
    let flat = |fill: &FillFit| match fill.model {
        FillModel::Flat(c) => Some(c),
        _ => None,
    };
    // Per region and distance to a step: how many pixels, and the sum of their colours.
    let mut seen = vec![[(0u32, [0.0f64; 3]); MOVED.len()]; fills.len()];
    for ((&l, &d), c) in labels.iter().zip(steps).zip(rgb) {
        if let Some(region) = seen.get_mut(l as usize) {
            let n = &mut region[d as usize];
            n.0 += 1;
            (0..3).for_each(|k| n.1[k] += f64::from(c[k]));
        }
    }
    // What a region's best pixels say: how far from a step they are, how many, their colour.
    let told = |region: &[(u32, [f64; 3]); MOVED.len()]| {
        let (mut n, mut sum) = (0u32, [0.0f64; 3]);
        let mut far = 0;
        for (d, at) in region.iter().enumerate().rev() {
            if at.0 > 0 && n < LEAST {
                n += at.0;
                (0..3).for_each(|k| sum[k] += at.1[k]);
                far = d;
            }
        }
        (n > 0).then(|| (far, n, sum.map(|s| (s / f64::from(n)) as f32)))
    };
    let mut order: Vec<_> = (0..fills.len())
        .filter_map(|l| Some((l, flat(&fills[l])?, told(&seen[l])?)))
        .collect();
    order.sort_by_key(|&(l, _, (far, n, _))| (std::cmp::Reverse((far, n)), l));
    let mut inks: Vec<[f32; 3]> = plateaus.iter().chain(&PURE).copied().collect();
    let mut first: BTreeMap<[u32; 3], u16> = BTreeMap::new();
    let mut to: Vec<u16> = (0..fills.len()).map(|l| l as u16).collect();
    let mut changed = 0;
    for (l, own, (far, _, says)) in order {
        // Of a line this thin every pixel is half something else's.
        let says = if far == 0 { own } else { says };
        let off = |ink: &[f32; 3]| {
            let d: [f32; 3] = std::array::from_fn(|k| (ink[k] - says[k]) * 255.0);
            let d = ycc([d[0], d[1], d[2], 1.0]);
            (d[0].powi(2) + 0.25 * (d[1].powi(2) + d[2].powi(2))).sqrt()
        };
        let nearest = inks.iter().min_by(|a, b| off(a).total_cmp(&off(b)));
        let ink = match nearest {
            Some(ink) if off(ink) <= MOVED[far] => *ink,
            _ => {
                inks.push(own);
                own
            }
        };
        if ink != own {
            fills[l].model = FillModel::Flat(ink);
            changed += 1;
        }
        // One label to a colour: what touches is then one region.
        to[l] = *first.entry(ink.map(f32::to_bits)).or_insert(l as u16);
    }
    for l in labels.iter_mut() {
        *l = to.get(*l as usize).copied().unwrap_or(*l);
    }
    changed
}

#[cfg(test)]
mod tests;
