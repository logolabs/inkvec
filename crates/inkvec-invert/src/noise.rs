//! How noisy the areas of a picture are, told by its outlines.
//!
//! An area comes with the doubt that the colours around it leave. Some pictures are worse than
//! they look there: a renderer that takes four by four samples of every pixel moves a slanting
//! edge by up to an eighth of a pixel, to the same side for several pixels in a row, and colours
//! that no edge runs through show nothing of it. Drawn faithfully that is a stair.
//!
//! So the outlines are asked themselves. The best smooth piece through a few cells in a row
//! leaves of their areas what is noise, and where the doubts are right that is as much as they
//! allow. Where a corner or a small part lies among the cells it is far more; but those are few,
//! and the quieter half of all the places tells what is the picture's.

use crate::arc;
use crate::cells::{cross, Cells};

/// How many cells in a row are looked at.
const WINDOW: usize = 8;

/// The numbers that a smooth piece through them has of its own.
const FREE: usize = 4;

/// The share of the places that are quieter than what is taken for the noise.
const QUIET: f64 = 0.35;

/// And what these leave, as a share of what they do on average: the quantile of chi squared at
/// [`QUIET`] with four degrees of freedom, over four.
const TYPICAL: f64 = 0.6175;

/// How many cells to either side the noise of a place is taken from.
const REACH: i64 = 16;

/// How many times the picture's noise a place may have. What leaves more has a shape.
const MOST: f64 = 3.0;

/// What the best smooth piece through every [`WINDOW`] cells in a row leaves of their areas, as a
/// share of what their doubts allow. Nothing for those along the grid of the pixels, which all say
/// the same.
pub(crate) fn windows(cells: &Cells) -> Vec<Option<f64>> {
    if cells.n < WINDOW + 2 {
        return Vec::new();
    }
    let last = if cells.closed {
        cells.n - 1
    } else {
        cells.n - WINDOW
    };
    (0..=last)
        .map(|a| {
            let b = a + WINDOW;
            let (p, q) = (cells.cuts[a].at, cells.cuts[b].at);
            let d = q - p;
            let bulge = cells.area(a, b) - 0.5 * cross(p, q);
            if d.x.abs().min(d.y.abs()) < 0.05 && bulge.abs() < 0.05 * d.norm() {
                return None;
            }
            arc::calm(cells, a, b).map(|c| 2.0 * c.least / (WINDOW - FREE) as f64)
        })
        .collect()
}

/// What the quieter ones of some windows say of the noise; nothing if there are none.
fn typical(windows: &mut [f64]) -> Option<f64> {
    let k = (windows.len() as f64 * QUIET) as usize;
    (k < windows.len()).then(|| *windows.select_nth_unstable_by(k, f64::total_cmp).1 / TYPICAL)
}

/// How large the variance of the areas of a picture is, by all its outlines, as a share of what
/// their doubts say.
pub fn level<'a>(outlines: impl IntoIterator<Item = &'a Cells>) -> f64 {
    let mut all: Vec<f64> = outlines
        .into_iter()
        .flat_map(|c| c.uneven.iter().flatten().copied())
        .collect();
    typical(&mut all).unwrap_or(1.0)
}

/// By how much to raise the variance of each cell of an outline in a picture as noisy as `level`:
/// to what the places around it show, as far as that may be noise. It is never lowered. Where an
/// outline is quieter than its doubts allow, nothing says that the next one is.
pub(crate) fn raised(cells: &Cells, level: f64) -> Vec<f64> {
    let m = cells.uneven.len() as i64;
    let mut near = Vec::new();
    (0..cells.n as i64)
        .map(|i| {
            near.clear();
            // The windows whose middle is near.
            let c = i - WINDOW as i64 / 2;
            for a in c - REACH..=c + REACH {
                let a = if cells.closed && m > 0 {
                    a.rem_euclid(m)
                } else {
                    a
                };
                near.extend(cells.uneven.get(a as usize).copied().flatten());
            }
            let here = typical(&mut near).unwrap_or(0.0);
            here.min(MOST * level).max(level).max(1.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkvec_core::math::DetMath;
    use inkvec_core::Point;

    /// A circle of radius 20 whose points are off by `far` px, to the same side for a few pixels
    /// in a row, over the part of it from 0 to 1.
    fn circle(far: f64, part: f64) -> Cells {
        let n = 720;
        let points: Vec<Point> = (0..n)
            .map(|i| {
                let u = i as f64 / n as f64;
                let (s, c) = (std::f64::consts::TAU * u).det_sin_cos();
                let wave = (std::f64::consts::TAU * 31.0 * u).det_sin()
                    + (std::f64::consts::TAU * 47.3 * u).det_sin();
                let r = 20.0 + if u < part { far * wave } else { 0.0 };
                Point::new(32.3 + r * c, 31.6 + r * s)
            })
            .collect();
        Cells::new(&points, &vec![0.01; n], &[], true)
    }

    #[test]
    fn a_quiet_picture_keeps_its_doubts() {
        let c = circle(0.0, 1.0);
        let level = level([&c]);
        assert!(level < 0.1, "{level}");
        let was = c.doubt2.clone();
        assert_eq!(c.noisier(level).doubt2, was);
    }

    #[test]
    fn a_noisy_outline_is_doubted_as_much_as_it_is_noisy() {
        // Points off by a sine of .05 px are off by .035 on average, 3.5 times the doubt.
        let c = circle(0.035, 1.0);
        let level = level([&c]);
        assert!((3.0..30.0).contains(&level), "{level}");
        let (was, now) = (c.doubt2[c.n], c.clone().noisier(level).doubt2[c.n]);
        assert!(now >= level * was * 0.999, "{now} {was}");
    }

    #[test]
    fn a_shape_is_not_taken_for_noise() {
        // One tenth of the outline is uneven, the rest is not: that is a part of the drawing.
        let c = circle(0.1, 0.1);
        let level = level([&c]);
        assert!(level < 1.0, "{level}");
        let (was, now) = (c.doubt2[c.n], c.clone().noisier(level).doubt2[c.n]);
        assert!(now < 1.5 * was, "{now} {was}");
    }
}
