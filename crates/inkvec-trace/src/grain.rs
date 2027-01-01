//! Noise taken out of a picture before anything reads it: every pixel becomes the average of the
//! pixels near it whose surroundings look like its own.
//!
//! # The problem
//!
//! Everything after this looks for flat places, and noise leaves none. Fast finds its inks by
//! pixels whose four neighbours fall into the same colour bin, eight grey levels wide
//! ([`crate::fast`]). With noise of 8 levels on it no pixel of `synthetic/mosaic_grid6` passes, and
//! its 36 colours came back as one. Quality allows for noise where it fits, and still drew soft
//! shading as patches.
//!
//! # What is done
//!
//! 1. **How strong the noise is** ([`level`]): in every tile of the picture, how far the values are
//!    from their median, on the side where they are farther. At white and at black half of the noise
//!    is cut off, and the other half still says how strong it was.
//! 2. **Averaging** ([`Planes::averaged`]): a pixel and one near it count as alike when the 3 x 3 pixels around
//!    the one differ from those around the other by what the noise explains. Along an edge the pixels
//!    alike lie along the edge, so it stays where it is and as sharp as it was.
//!    This is done twice, the second time for what the first leaves ([`REST`]).
//! 3. **What was cut off** ([`Cut`]): the average of white with noise is not white, as nothing is
//!    brighter than white. How much is missing follows from the strength of the noise.
//!
//! A pixel whose surroundings come back unchanged at several places near it has no noise on it, and
//! is left alone: in a picture that is noisy in part the rest stays as it was.
//!
//! # Literature
//!
//! - Method from: A. Buades, B. Coll, J.-M. Morel, "A non-local algorithm for image denoising", CVPR
//!   2005; the weights, zero from a distance on, after J. V. Manjón et al., "MRI denoising using
//!   non-local means", 2008, and P. Coupé et al. of the same year.
//! - Step 3 is the mean of a normal variable censored at one end (J. Tobin, 1958), turned round.
//!
//! The distances are sums of whole numbers and the rest is `+ - * /`, so every machine gets the same
//! picture.

use crate::Rgba;
use rayon::prelude::*;

/// How far away a pixel may be to count, px along each axis.
const REACH: usize = 3;
/// And with noise of [`STRONG`] grey levels or more, of which more pixels have to be averaged.
const FAR_REACH: usize = 5;
const STRONG: f32 = 12.0;
/// Patches that differ by this many times what noise makes two patches of one colour differ by, or
/// by more, are not alike.
const ALIKE: f32 = 2.0;
/// Rows that are worked on together. Fixed, so the sums are the same whatever the threads.
const BAND: usize = 32;
/// The side of the tiles that [`level`] reads, px.
const TILE: usize = 16;
/// The least noise a tile counts with, in grey levels, and the fewest such tiles.
const LEAST: f32 = 1.5;
const LEAST_TILES: usize = 8;
/// Mean distance from the median of the half of a normal variable that lies below it.
const HALF_MEAN: f32 = 0.797_885;
/// The averaging is done again for the noise it leaves, as this part of what there was. The first
/// time every weight is as uncertain as the noise makes it, and some 1.5 levels of 8 stay: enough
/// to fray the border between two shades of a soft shading. Raggedness on the gate's 91 noisy emoji
/// in Fast: 0.20 sides of the picture without, 0.07 with this at 0.45 to 0.8.
const REST: f32 = 0.5;
/// Patches differ by less than a grey level: one is the other.
const SAME: f32 = 27.0;
/// This many of them near a pixel, and there is no noise on it.
const SAME_ENOUGH: f32 = 6.0;

/// `img` with its noise averaged away, and how strong it was in grey levels; `None` where too little
/// of the picture has any. Call it where [`crate::coverage::noisy`] says so.
pub fn taken_out(img: &Rgba) -> Option<(Rgba, f64)> {
    let (w, h) = (img.width, img.height);
    if w <= 2 * FAR_REACH || h <= 2 * FAR_REACH || img.data.len() != 4 * w * h {
        return None;
    }
    let picture = Planes::of(img);
    let sigma = level(&picture)?;
    let cut = Cut(sigma / 255.0);
    let (mut clean, mut noisy) = (img.clone(), vec![true; w * h]);
    picture.average(&mut clean, &mut noisy, sigma, true, |seen| cut.undone(seen));
    let picture = Planes::of(&clean);
    picture.average(&mut clean, &mut noisy, REST * sigma, false, |seen| seen);
    Some((clean, f64::from(sigma)))
}

/// How strong the noise is, as a standard deviation in grey levels: the lower quartile over the
/// tiles that have any, as an edge or a shading only ever adds to it.
fn level(picture: &Planes) -> Option<f32> {
    let w = picture.w;
    let corners: Vec<usize> = (0..picture.h / TILE)
        .flat_map(|y| (0..w / TILE).map(move |x| (y * w + x) * TILE))
        .collect();
    let of_tile = |&at: &usize| {
        let tile = |k: usize| {
            let rows = (at..).step_by(w).take(TILE);
            rows.flat_map(move |i| &picture.seen[k][i..i + TILE])
        };
        if tile(3).any(|&a| a < 255.0) {
            return None;
        }
        let mut total = 0.0;
        for k in 0..3 {
            let mut v: Vec<f32> = tile(k).copied().collect();
            let middle = *v.select_nth_unstable_by(TILE * TILE / 2, f32::total_cmp).1;
            // The distances from the median, summed over the half on either side of it.
            let below: f32 = v.iter().map(|v| (middle - v).max(0.0)).sum();
            let above: f32 = v.iter().map(|v| (v - middle).max(0.0)).sum();
            total += below.max(above);
        }
        let half = (TILE * TILE / 2) as f32;
        Some(total / (3.0 * half * HALF_MEAN)).filter(|&s| s >= LEAST)
    };
    let mut found: Vec<f32> = corners.par_iter().filter_map(of_tile).collect();
    let at = found.len() / 4;
    (found.len() >= LEAST_TILES).then(|| *found.select_nth_unstable_by(at, f32::total_cmp).1)
}

/// A picture, one plane a channel, so that a row is gone through several pixels at a time.
struct Planes {
    w: usize,
    h: usize,
    /// What pixels are compared by: the colour over white, and the opacity, in whole grey levels.
    /// Sums of squares over a patch stay below 2^24, so they are exact.
    seen: [Vec<f32>; 4],
    /// What is averaged: the colour times the opacity, and the opacity.
    paint: [Vec<f32>; 4],
}

impl Planes {
    fn of(img: &Rgba) -> Self {
        let source: &[[f32; 4]] = img.data.as_chunks().0;
        let plane = |f: &(dyn Fn(&[f32; 4]) -> f32 + Sync)| source.par_iter().map(f).collect();
        let grey = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor();
        Self {
            w: img.width,
            h: img.height,
            seen: [0, 1, 2, 3].map(|k| match k {
                3 => plane(&|p| grey(p[3])),
                k => plane(&move |p| grey(p[k] * p[3] + 1.0 - p[3])),
            }),
            paint: [0, 1, 2, 3].map(|k| match k {
                3 => plane(&|p| p[3]),
                k => plane(&move |p| p[k] * p[3]),
            }),
        }
    }

    /// Give the pixels of `out` that are `noisy` the average of what is like them here, under noise
    /// of `sigma` grey levels, `corrected`, and in whole grey levels. With `ask`, those that turn
    /// out to have no noise are left as they are and are not `noisy` any more.
    fn average(
        &self,
        out: &mut Rgba,
        noisy: &mut [bool],
        sigma: f32,
        ask: bool,
        corrected: impl Fn(f32) -> f32 + Sync,
    ) {
        out.data
            .par_chunks_mut(4 * self.w * BAND)
            .zip(noisy.par_chunks_mut(self.w * BAND))
            .enumerate()
            .for_each(|(band, (out, noisy))| {
                let rows = noisy.len() / self.w;
                let (sums, same) = self.averaged(band * BAND, rows, sigma);
                let pixels = out.as_chunks_mut::<4>().0.iter_mut().zip(noisy);
                for (i, (to, noisy)) in pixels.enumerate() {
                    *noisy &= !(ask && same[i] >= SAME_ENOUGH);
                    if *noisy && sums[3][i] > 0.0 {
                        for k in 0..3 {
                            let v = corrected(sums[k][i] / sums[3][i]);
                            to[k] = (v * 255.0 + 0.5).floor() / 255.0;
                        }
                    }
                }
            });
    }

    /// For the `n` rows from `first` on: the weighted sums of the colours alike, with the sum of the
    /// weights fourth, and how many places near each pixel are the same as the one it is at.
    ///
    /// Every pair of pixels is compared once and counts for both.
    fn averaged(&self, first: usize, n: usize, sigma: f32) -> ([Vec<f32>; 4], Vec<f32>) {
        let (w, h) = (self.w, self.h);
        let mut sums = [0, 1, 2, 3].map(|k| self.paint[k][first * w..(first + n) * w].to_vec());
        let mut same = vec![0.0f32; n * w];
        // One over the distance at which nothing is alike: 27 differences of variance 2 s^2.
        let far = 1.0 / (ALIKE * 27.0 * 2.0 * sigma * sigma);
        let reach = if sigma < STRONG { REACH } else { FAR_REACH } as isize;
        let shifts = (0..=reach).flat_map(|dy| (-reach..=reach).map(move |dx| (dy as usize, dx)));
        let mut apart = [const { Vec::new() }; 3];
        let (mut alone, mut weight, mut is_same) = (Vec::new(), vec![0.0; w], vec![0.0; w]);
        for (dy, dx) in shifts.filter(|&(dy, dx)| dy > 0 || dx > 0) {
            // The pixels of a row that have their partner, `dx` on, in the picture too.
            let left = (-dx).max(0) as usize;
            let from = left.wrapping_add_signed(dx);
            let len = w - left - dx.max(0) as usize;
            let last = h - 1 - dy;
            let begin = first.saturating_sub(dy);
            let mut row = |y: usize, into: &mut Vec<f32>| {
                self.apart(y * w + left, (y + dy) * w + from, len, &mut alone, into);
            };
            for y in begin..(first + n).min(last + 1) {
                // The rows above, at and below `y`; past the last one the last one again.
                if y == begin {
                    row(y.saturating_sub(1), &mut apart[0]);
                    row(y, &mut apart[1]);
                } else {
                    apart.rotate_left(1);
                }
                row((y + 1).min(last), &mut apart[2]);
                let [above, at, below] = &apart;
                for (x, (t, s)) in weight.iter_mut().zip(&mut is_same).take(len).enumerate() {
                    let d = above[x] + at[x] + below[x];
                    let near = (1.0 - d * far).max(0.0);
                    *t = near * near;
                    *s = f32::from(u8::from(d < SAME));
                }
                let (here, there) = (y * w + left, (y + dy) * w + from);
                let mut give = |to: usize, of: usize| {
                    let to = to - first * w;
                    for (sum, paint) in sums.iter_mut().zip(&self.paint) {
                        let paint = weight.iter().zip(&paint[of..of + len]);
                        for (s, (t, p)) in sum[to..to + len].iter_mut().zip(paint) {
                            *s += t * p;
                        }
                    }
                    for (n, s) in same[to..to + len].iter_mut().zip(&is_same) {
                        *n += s;
                    }
                };
                if y >= first {
                    give(here, there);
                }
                if y + dy < first + n {
                    give(there, here);
                }
            }
        }
        (sums, same)
    }

    /// How far each of `len` pixels from `a` on is from its partner from `b` on, squared, summed
    /// over it and the two beside it. `alone` is scratch.
    fn apart(&self, a: usize, b: usize, len: usize, alone: &mut Vec<f32>, into: &mut Vec<f32>) {
        alone.clear();
        alone.resize(len, 0.0);
        for plane in &self.seen {
            let pairs = plane[a..a + len].iter().zip(&plane[b..b + len]);
            for (to, (a, b)) in alone.iter_mut().zip(pairs) {
                *to += (a - b) * (a - b);
            }
        }
        into.clear();
        into.resize(len, 0.0);
        let (one, two) = (&alone[1..], &alone[2..]);
        for (to, ((a, b), c)) in into[1..].iter_mut().zip(alone.iter().zip(one).zip(two)) {
            *to = a + b + c;
        }
        into[0] = 2.0 * alone[0] + alone[1];
        into[len - 1] = 2.0 * alone[len - 1] + alone[len - 2];
    }
}

/// Noise of this strength, in sRGB units, cut off at 0 and 1.
struct Cut(f32);

impl Cut {
    /// How far a colour is from the end when its average is `0.4 + 0.1 i` from it, both in standard
    /// deviations: `m` where `m P(m) + p(m)` is that, `p` and `P` being the normal density and its
    /// integral. Colours at the end itself average 0.3989.
    const TRUE: [f32; 27] = [
        0.0000, 0.1880, 0.3529, 0.5032, 0.6427, 0.7742, 0.8995, 1.0198, 1.1361, 1.2493, 1.3600,
        1.4685, 1.5754, 1.6808, 1.7852, 1.8886, 1.9913, 2.0934, 2.1950, 2.2963, 2.3973, 2.4980,
        2.5985, 2.6989, 2.7992, 2.8995, 2.9996,
    ];

    /// So near an end, in standard deviations, a colour is the end. An average of some thirty
    /// pixels is this uncertain, and one that can be off to one side only would leave a white page
    /// `#fefefe`.
    const AT_THE_END: f32 = 0.25;

    /// The colour whose average is `seen`.
    fn undone(&self, seen: f32) -> f32 {
        let from_end = |d: f32| {
            let at = (d / self.0 - 0.4).max(0.0) * 10.0;
            let i = at as usize;
            match (Self::TRUE.get(i), Self::TRUE.get(i + 1)) {
                (Some(a), Some(b)) => match a + (b - a) * (at - i as f32) {
                    m if m < Self::AT_THE_END => 0.0,
                    m => self.0 * m,
                },
                _ => d,
            }
        };
        if seen > 0.5 {
            1.0 - from_end(1.0 - seen)
        } else {
            from_end(seen)
        }
    }
}

#[cfg(test)]
mod tests;
