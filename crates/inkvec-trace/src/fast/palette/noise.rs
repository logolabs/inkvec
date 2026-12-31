//! The noisy picture's way into the Fast palette: average the noise out, then bin.
//!
//! The palette's evidence for an ink is its *flat* pixels, those whose whole 4-cross falls
//! in one 8-level bin. Independent noise of nine grey levels on each channel spreads one
//! colour over 27 bins or more, so a filled region has no flat pixel left (a 120 px disc on
//! a page) or a handful by luck; the palette then fell back to the picture's mean colour and
//! the trace came out as one flat rectangle, or it founded inks on the lucky pixels and
//! traced specks. The inks are still plain to see once neighbouring pixels are averaged.
//!
//! Two tests keep this away from clean art. [`lacks_flat_evidence`] reads only the finished
//! histogram, so it is all a clean picture pays; [`averaged`] then asks whether the pixels
//! really look like noise, which rules out clean patterns too fine to have a flat pixel (a
//! checkerboard, a hatch, a steep gradient).

use super::Bins;
use crate::coverage;

/// Share of the pixels that must be flat for the histogram to be trusted as it is.
///
/// Every raster of the bench corpus (3826, from 32 to 1024 px) has at least 23 %; the noisy
/// discs that came out as their mean colour have under 0.1 %, and those traced as specks up
/// to 3.4 % (grey noise of nine levels).
const FLAT_SHARE: f64 = 0.05;
/// Least noise (standard deviation of a channel, sRGB) worth averaging: one 8-bit level.
const MIN_SIGMA: f64 = 1.0 / 255.0;
/// A picture is noise only when fewer than this share of its pixels have a twin, a pixel
/// of exactly their colour among their eight neighbours. Clean art repeats its colours even
/// where nothing is flat, a checkerboard along its diagonals.
const TWIN_SHARE: f64 = 0.5;
/// Noise to leave after averaging (standard deviation, sRGB): 1.5 levels, well inside one
/// 8-level bin.
const LEFT_SIGMA: f64 = 1.5 / 255.0;
/// Largest averaging window's radius, in pixels: 9 x 9.
const MAX_RADIUS: usize = 4;
/// How far a neighbour's channel may lie from the centre's, in noise sigmas, to be averaged
/// with it. Uniform noise puts two pixels of one colour at most 3.46 sigmas apart.
const REACH_SIGMAS: f64 = 3.5;

/// Whether too few of the `n` pixels are flat to found inks on. O(bins).
pub(super) fn lacks_flat_evidence(bins: &Bins, n: usize) -> bool {
    let flat: usize = bins.flat.iter().map(|&f| f as usize).sum();
    (flat as f64) < FLAT_SHARE * n as f64
}

/// The opaque `w x h` picture `rgb` (sRGB 0..1) with its noise averaged out, or `None` when
/// it is not a noisy picture.
///
/// The noise is the largest of the three channels' [`coverage::estimate_noise`]; the window
/// is the smallest that brings it down to [`LEFT_SIGMA`], up to [`MAX_RADIUS`].
pub(super) fn averaged(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    parallel: bool,
) -> Option<Vec<[f32; 3]>> {
    if w < 3 || h < 3 || twins(rgb, w, h) as f64 >= TWIN_SHARE * (w * h) as f64 {
        return None;
    }
    let sigma = (0..3)
        .map(|c| {
            let channel: Vec<f32> = rgb.iter().map(|p| p[c]).collect();
            coverage::estimate_noise(&channel, w, h)
        })
        .fold(0.0, f64::max);
    if sigma < MIN_SIGMA {
        return None;
    }
    // The mean of (2r + 1)^2 independent pixels has 1 / (2r + 1) of their deviation.
    let radius = (1..MAX_RADIUS)
        .find(|&r| sigma <= LEFT_SIGMA * (2 * r + 1) as f64)
        .unwrap_or(MAX_RADIUS);
    let reach = (REACH_SIGMAS * sigma) as f32;
    Some(sigma_mean(rgb, w, h, radius, reach, parallel))
}

/// How many pixels have a twin: one of their eight neighbours has exactly their colour.
fn twins(rgb: &[[f32; 3]], w: usize, h: usize) -> usize {
    (0..w * h)
        .filter(|&p| {
            let (x, y) = (p % w, p / w);
            (y.saturating_sub(1)..(y + 2).min(h)).any(|yy| {
                (x.saturating_sub(1)..(x + 2).min(w))
                    .any(|xx| (xx, yy) != (x, y) && rgb[yy * w + xx] == rgb[p])
            })
        })
        .count()
}

/// Each pixel's mean over the pixels of its `(2r + 1)^2` window (cut at the border) whose
/// every channel lies within `reach` of its own.
///
/// A plain box mean blurs edges as well as noise: it turned a black stroke 3 px wide into a
/// grey one and shrank small shapes. Leaving out pixels too far off to be the
/// same colour plus noise keeps the two sides of an edge apart. The centre always counts, so
/// the mean exists. A pure function of the input per pixel, so the rows may run in parallel.
///
/// Method from: J.-S. Lee, "Digital Image Smoothing and the Sigma Filter", Computer Vision,
/// Graphics, and Image Processing 24(2):255-269, 1983, DOI 10.1016/0734-189X(83)90047-6.
/// Adapted: the reach is tested on each colour channel, and is 3.5 sigmas, not two, because
/// the centre is as noisy as its neighbours.
fn sigma_mean(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    r: usize,
    reach: f32,
    parallel: bool,
) -> Vec<[f32; 3]> {
    use rayon::prelude::*;
    let mut out = vec![[0f32; 3]; w * h];
    let row = |(y, row): (usize, &mut [[f32; 3]])| {
        for (x, o) in row.iter_mut().enumerate() {
            let c = rgb[y * w + x];
            let (mut s, mut n) = ([0f32; 3], 0f32);
            let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(w));
            for yy in y.saturating_sub(r)..(y + r + 1).min(h) {
                for q in &rgb[yy * w + x0..yy * w + x1] {
                    let near = (q[0] - c[0]).abs() <= reach
                        && (q[1] - c[1]).abs() <= reach
                        && (q[2] - c[2]).abs() <= reach;
                    let k = f32::from(u8::from(near));
                    n += k;
                    for (t, v) in s.iter_mut().zip(q) {
                        *t += k * v;
                    }
                }
            }
            *o = s.map(|v| v / n);
        }
    };
    if parallel {
        out.par_chunks_mut(w).enumerate().for_each(row);
    } else {
        out.chunks_mut(w).enumerate().for_each(row);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `w x w` picture from a colour per pixel.
    fn picture(w: usize, f: impl Fn(usize, usize) -> [f32; 3]) -> Vec<[f32; 3]> {
        (0..w * w).map(|p| f(p % w, p / w)).collect()
    }

    #[test]
    fn clean_patterns_with_nothing_flat_are_not_noise() {
        let checker = picture(32, |x, y| [((x + y) % 2) as f32; 3]);
        assert!(averaged(&checker, 32, 32, false).is_none(), "checkerboard");
        // Twelve levels a pixel both ways: every colour differs from its eight neighbours'.
        let steep = picture(16, |x, y| {
            [x as f32 * 12.0 / 255.0, y as f32 * 12.0 / 255.0, 0.5]
        });
        assert_eq!(twins(&steep, 16, 16), 0);
        assert!(averaged(&steep, 16, 16, false).is_none(), "steep gradient");
    }

    #[test]
    fn averaging_does_not_cross_an_edge() {
        // Two sides 200 levels apart, each with a level of its own per pixel.
        let img = picture(12, |x, y| {
            let base = if x < 6 { 20.0 } else { 220.0 };
            [(base + ((x * 5 + y * 3) % 7) as f32) / 255.0; 3]
        });
        let out = sigma_mean(&img, 12, 12, 4, 30.0 / 255.0, false);
        for (p, c) in out.iter().enumerate() {
            let base = if p % 12 < 6 { 20.0 } else { 220.0 };
            let v = c[0] * 255.0;
            assert!((base - 0.01..=base + 6.01).contains(&v), "pixel {p}: {v}");
        }
        let parallel = sigma_mean(&img, 12, 12, 4, 30.0 / 255.0, true);
        assert!(out == parallel, "rows in parallel give other means");
    }
}
