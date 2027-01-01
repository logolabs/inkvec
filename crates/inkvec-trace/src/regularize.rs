//! How far a labelled picture's pixels sit from their inks: the noise the picture shows.
//!
//! # Where this sits
//!
//! Between labelling and the planar map, in the crate root's colour trace. Every pixel
//! already carries the index of its nearest palette ink; this module measures how far
//! the pixels sit from their inks ([`residual_sigma`], [`residual_incoherence`], which
//! feed the noise estimate and its diagnostics on every trace). Colours are sRGB `0..1`; label maps are
//! row-major `u16` indices into the palette.

use crate::color::Palette;

/// How much of the colour residual is INCOHERENT, in display levels: a codec-free damage signal.
///
/// **Why neither existing signal is enough.** [`residual_sigma`] measures how far interior
/// pixels sit from their own ink, and every degradation inflates it, so it is general. But
/// artwork that genuinely is not flat inflates it too: measured on clean renders it reads a
/// median of 1.41 levels on brand logos and 2.09 on diagrams against 0.50 on flat classes, and
/// a threshold sensitive enough to catch 98% of VAE output fires on 36% of clean images.
/// `crate::coverage::ringing_score` has the opposite problem: zero false positives on clean
/// input, but it looks for Gibbs ringing, which is a JPEG artefact, so it catches 86% of JPEG
/// and only 16% of VAE.
///
/// **What separates them is smoothness, not size.** A gradient's residual varies slowly across
/// a region; compression damage, latent-decoder error and resampling error are all incoherent
/// from pixel to pixel. So take the Laplacian of the residual field rather than the residual
/// itself: a smooth ramp annihilates, and anything incoherent survives. That is the same
/// argument [`crate::coverage::estimate_noise`] makes about the image, applied to a field where
/// the ink has already been subtracted, which is what rescues it from the degeneracy that makes
/// the image version useless here (90% of an icon's pixels are exactly flat, so its median
/// Laplacian is zero however damaged the file is).
///
/// Boundary pixels are excluded outright rather than projected, because a one-pixel
/// anti-aliasing ramp is incoherent by construction at this scale and would dominate.
///
/// The scale is an RMS rather than a median, deliberately: on clean artwork the residual field
/// is exactly zero over most of its area, and a median over that population is zero whatever
/// the tail does, which is precisely the trap the image-domain estimator fell into. Outliers
/// are already excluded by the boundary mask.
///
/// Returns display levels (0 to 255), so it can be compared with a threshold written in the
/// same units a designer would use.
///
/// In symbols, with `r_i = sqrt(|I_i − c(L_i)|² / 3)` each pixel's RMS-over-channels
/// residual against its own ink and `L` the 4-neighbour Laplacian of `r`:
///
/// ```text
///     incoherence = 255 · sqrt(mean_{interior i}(L_i²) / 20)
/// ```
///
/// over pixels at least two in from the border whose four neighbours share their label.
/// Zero for images under 5x5, mismatched buffers, or fewer than 256 such pixels.
pub fn residual_incoherence(
    rgb: &[[f32; 3]],
    labels: &[u16],
    w: usize,
    h: usize,
    pal: &Palette,
) -> f64 {
    /// Sum of squared coefficients of the 4-neighbour Laplacian, `4² + 4·1² = 20`: the
    /// factor by which it multiplies the *variance* of independent noise. The mean square
    /// is divided by it before the square root, which divides the RMS by `sqrt(20)`, the
    /// kernel's amplitude gain. (Written as a literal here; `coverage` derives the same
    /// number from its `LAPLACIAN_KERNEL`.)
    const GAIN: f64 = 20.0;
    /// Too few interior samples and the statistic is meaningless.
    const MIN_SAMPLES: usize = 256;

    if w < 5 || h < 5 || rgb.len() < w * h || labels.len() < w * h {
        return 0.0;
    }
    // Residual of every pixel against its own ink, one channel-averaged magnitude per pixel.
    let mut res = vec![0f32; w * h];
    for i in 0..w * h {
        let ink = pal.rgb[labels[i] as usize];
        let mut e = 0f32;
        for c in 0..3 {
            let d = rgb[i][c] - ink[c];
            e += d * d;
        }
        res[i] = (e / 3.0).sqrt();
    }
    // A pixel is usable when it and all four neighbours carry the same label, so no
    // anti-aliasing ramp enters the Laplacian.
    let mut acc = 0f64;
    let mut n = 0usize;
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = y * w + x;
            let l = labels[i];
            if labels[i - 1] != l || labels[i + 1] != l || labels[i - w] != l || labels[i + w] != l
            {
                continue;
            }
            let lap = 4.0 * res[i] - res[i - 1] - res[i + 1] - res[i - w] - res[i + w];
            acc += (lap as f64) * (lap as f64);
            n += 1;
        }
    }
    if n < MIN_SAMPLES {
        return 0.0;
    }
    ((acc / n as f64) / GAIN).sqrt() * 255.0
}

/// Estimate active-region residual noise, excluding label boundaries and exact flats.
/// JPEG error is spatially heterogeneous: an empty background must not dominate it.
///
/// Two populations, each summarised by its median (when it has at least 32 samples,
/// otherwise [`crate::coverage::NOISE_FLOOR`]):
///
/// * interior pixels (all four neighbours share the label): the RMS-over-channels
///   residual `sqrt(|I − c|² / 3)` against their own ink, counting only pixels off it by
///   more than half a level, so exactly flat areas do not vote;
/// * boundary pixels: the distance from the pixel to the segment between its own ink and
///   a neighbouring ink (the best such neighbour), as `sqrt(|residual⊥|² / 2)`. The
///   component along the segment is what anti-aliasing explains and is removed, leaving
///   two degrees of freedom.
///
/// Returns the larger of the two, in sRGB units, clamped to `[NOISE_FLOOR, 8/255]`.
/// Images under 3x3 return the floor.
pub fn residual_sigma(rgb: &[[f32; 3]], labels: &[u16], w: usize, h: usize, pal: &Palette) -> f64 {
    let (interior, edge) = residual_sigmas(rgb, labels, w, h, pal);
    interior.max(edge)
}

/// [`residual_sigma`]'s two populations apart: `(interior, edge)`, each clamped to
/// `[NOISE_FLOOR, 8/255]`. Compression noise is not stationary: on the gate's `web` tier
/// (`bench/theory/noise_profile.py`) the JPEG's error is 4.5 levels within a pixel of an
/// edge and 0.2 eight pixels from one, so a decision about interiors and a decision about
/// edges each want their own.
pub fn residual_sigmas(
    rgb: &[[f32; 3]],
    labels: &[u16],
    w: usize,
    h: usize,
    pal: &Palette,
) -> (f64, f64) {
    let mut errors = Vec::new();
    let mut edge_errors = Vec::new();
    let clamp = |v: f64| v.clamp(crate::coverage::NOISE_FLOOR, 8.0 / 255.0);
    if w < 3 || h < 3 {
        return (crate::coverage::NOISE_FLOOR, crate::coverage::NOISE_FLOOR);
    }
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let l = labels[i];
            let ink = pal.rgb[l as usize];
            let neighbours = [i - 1, i + 1, i - w, i + w];
            if neighbours.iter().any(|&j| labels[j] != l) {
                // Coverage can explain an arbitrary point on the two-ink colour line.
                // Only the orthogonal residual is evidence of compression, not the
                // anti-aliasing ramp itself. Take the best available neighbouring ink.
                let mut best = f64::INFINITY;
                for &j in &neighbours {
                    if labels[j] == l {
                        continue;
                    }
                    let other = pal.rgb[labels[j] as usize];
                    let delta = std::array::from_fn::<_, 3, _>(|c| other[c] - ink[c]);
                    let norm = delta.iter().map(|v| v * v).sum::<f32>();
                    if norm < 1e-8 {
                        continue;
                    }
                    let t = ((0..3).map(|c| (rgb[i][c] - ink[c]) * delta[c]).sum::<f32>() / norm)
                        .clamp(0.0, 1.0);
                    let e = (0..3)
                        .map(|c| (rgb[i][c] - ink[c] - t * delta[c]).powi(2) as f64)
                        .sum::<f64>()
                        / 2.0;
                    best = best.min(e.sqrt());
                }
                if best.is_finite() {
                    edge_errors.push(best);
                }
                continue;
            }
            let e = (0..3)
                .map(|c| (rgb[i][c] - ink[c]).powi(2) as f64)
                .sum::<f64>()
                / 3.0;
            if e > (0.5f64 / 255.0).powi(2) {
                errors.push(e.sqrt());
            }
        }
    }
    // Residual includes palette bias, so limit its influence to 8 display levels. Each
    // median is found by selection (the element a `total_cmp` sort puts there, exactly).
    let median = |v: &mut Vec<f64>| {
        let k = v.len() / 2;
        *v.select_nth_unstable_by(k, f64::total_cmp).1
    };
    let interior = if errors.len() >= 32 {
        median(&mut errors)
    } else {
        crate::coverage::NOISE_FLOOR
    };
    let edge = if edge_errors.len() >= 32 {
        median(&mut edge_errors)
    } else {
        crate::coverage::NOISE_FLOOR
    };
    (clamp(interior), clamp(edge))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn palette(rgb: Vec<[f32; 3]>) -> Palette {
        let n = rgb.len();
        Palette {
            colors: rgb
                .iter()
                .copied()
                .map(crate::color::rgb_to_oklab)
                .collect(),
            rgb,
            weight: vec![1.0 / n as f32; n],
            alpha: vec![1.0; n],
        }
    }
    #[test]
    fn exact_flats_do_not_invent_noise() {
        let p = palette(vec![[0.5; 3]]);
        assert_eq!(
            residual_sigma(&vec![[0.5; 3]; 100], &[0; 100], 10, 10, &p),
            crate::coverage::NOISE_FLOOR
        );
    }
    #[test]
    fn interior_and_edge_noise_are_read_apart() {
        // Two inks split down the middle of a 16 x 24 image (44 edge pixels off the frame,
        // over the 32 a median needs); the edge columns carry a colour off the line between
        // the inks (compression damage), the interiors a small wobble.
        let p = palette(vec![[0.2; 3], [0.8; 3]]);
        let (w, h) = (16usize, 24usize);
        let mut rgb = vec![[0.0f32; 3]; w * h];
        let mut labels = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                labels[i] = u16::from(x >= w / 2);
                let ink = p.rgb[labels[i] as usize];
                let wobble = if (x + y) % 2 == 0 { 2.0 } else { -2.0 } / 255.0;
                let damage = if x == w / 2 - 1 || x == w / 2 {
                    10.0 / 255.0
                } else {
                    0.0
                };
                rgb[i] = [
                    ink[0] + wobble + damage,
                    ink[1] + wobble - damage,
                    ink[2] + wobble,
                ];
            }
        }
        let (interior, edge) = residual_sigmas(&rgb, &labels, w, h, &p);
        assert!(edge > 3.0 * interior, "edge {edge} interior {interior}");
        assert!(
            (interior * 255.0 - 2.0).abs() < 0.01,
            "interior {}",
            interior * 255.0
        );
        assert_eq!(residual_sigma(&rgb, &labels, w, h, &p), interior.max(edge));
    }
}
