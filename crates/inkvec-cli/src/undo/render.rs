//! A drawing as a renderer would sample it, and as each resize filter would.
//!
//! The drawing is rasterised at [`U`] sub-squares to a pixel side, a strip of rows at a time,
//! and the sub-squares are summed with each filter's weights. Only the pixels that have an
//! edge within a filter's reach need that: over one flat colour every filter gives the colour
//! back.

use inkvec_sr::detect::Drawing;
use rayon::prelude::*;

/// Premultiplied red, green, blue and opacity, from 0 to 255.
pub(super) type Px = [f32; 4];

/// Sub-squares per pixel side.
const U: usize = 4;
/// Pixels to either side that the widest filter reaches.
const REACH: usize = 3;
/// Sub-squares under one filter, across or down.
const TAPS: usize = 2 * REACH * U;
/// Rows of pixels drawn at a time.
const STRIP: usize = 32;
/// Colours this close, in levels, are one colour.
const ONE: f32 = 1.5;

/// The filters: linear, cubic (Catmull–Rom), and Lanczos over three pixels. Other resize
/// filters in use lie between these.
pub(super) const FILTERS: usize = 3;

/// Each filter's weights from the pixel's centre outwards, at the sub-squares' centres.
///
/// Method from: C. E. Duchon, "Lanczos filtering in one and two dimensions", Journal of
/// Applied Meteorology 18(8), 1979, 1016–1022; R. G. Keys, "Cubic convolution interpolation
/// for digital image processing", IEEE Trans. ASSP 29(6), 1981, 1153–1160.
pub(super) const HALVES: [[f32; TAPS / 2]; FILTERS] = [
    [
        0.875, 0.625, 0.375, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
    [
        0.963_867_2,
        0.727_539_06,
        0.389_648_44,
        0.090_820_31,
        -0.047_851_56,
        -0.073_242_19,
        -0.043_945_31,
        -0.006_835_94,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.971_714_8,
        0.764_212_2,
        0.437_647,
        0.120_534_6,
        -0.084_912_47,
        -0.147_265_16,
        -0.105_438_37,
        -0.030_568_49,
        0.020_436_66,
        0.030_307_96,
        0.015_596_17,
        0.001_836_89,
    ],
];

/// The weights over the whole width of each filter.
fn weights() -> [[f32; TAPS]; FILTERS] {
    HALVES.map(|half| {
        std::array::from_fn(|t| {
            half[if t < TAPS / 2 {
                TAPS / 2 - 1 - t
            } else {
                t - TAPS / 2
            }]
        })
    })
}

/// A pixel with an edge near it.
pub(super) struct Near {
    /// Where: its index, row by row.
    pub at: usize,
    /// Whether the drawing fills the pixel with one colour.
    pub pure: bool,
    /// What each filter shows there, less what a renderer does.
    pub change: [Px; FILTERS],
}

/// A drawing, sampled.
pub(super) struct Sampled {
    /// Every pixel as a renderer makes it: the average of what it covers.
    pub exact: Vec<Px>,
    /// The pixels where a filter makes a difference.
    pub near: Vec<Near>,
}

/// Sample `svg` on a grid of `w` by `h` pixels. `None` if it cannot be drawn.
pub(super) fn sample(svg: &str, w: usize, h: usize) -> Option<Sampled> {
    let drawing = Drawing::parse(svg).ok()?;
    let weights = weights();
    let strips: Vec<Option<(Vec<Px>, Vec<Near>)>> = (0..h.div_ceil(STRIP))
        .into_par_iter()
        .map(|i| {
            strip(
                &drawing,
                &weights,
                (w, h),
                (i * STRIP, ((i + 1) * STRIP).min(h)),
            )
        })
        .collect();
    let mut out = Sampled {
        exact: Vec::with_capacity(w * h),
        near: Vec::new(),
    };
    for s in strips {
        let (exact, near) = s?;
        out.exact.extend(exact);
        out.near.extend(near);
    }
    Some(out)
}

/// The rows `from..to`.
fn strip(
    drawing: &Drawing,
    weights: &[[f32; TAPS]; FILTERS],
    (w, h): (usize, usize),
    (from, to): (usize, usize),
) -> Option<(Vec<Px>, Vec<Near>)> {
    let (top, end) = (from.saturating_sub(REACH), (to + REACH).min(h));
    let (cw, tall) = (w * U, end - top);
    let cells = drawing
        .window((cw, h * U), (0, top * U), (cw, tall * U))
        .ok()?;
    let (exact, pure) = averages(&cells, w, tall);

    // An edge: a pixel of several colours, or a step from a pixel to the next.
    let apart = |a: &Px, b: &Px| (0..4).any(|k| (a[k] - b[k]).abs() > ONE);
    let mut edge = vec![false; w * tall];
    for (p, e) in edge.iter_mut().enumerate() {
        *e = !pure[p]
            || ((p + 1) % w != 0 && apart(&exact[p], &exact[p + 1]))
            || (p + w < exact.len() && apart(&exact[p], &exact[p + w]));
    }
    // Within reach of one a filter makes a difference; and for that it needs the lines of
    // sub-squares above and below.
    let busy = widen(&widen(&edge, w, true), w, false);
    let lines = widen(&busy, w, false);

    // Every filter's sums along the lines, then down the columns. Whole runs of pixels are
    // summed one weight at a time, which the compiler turns into wide instructions.
    let wide = w * 4;
    let mut across: [Vec<f32>; FILTERS] = std::array::from_fn(|_| vec![0.0; wide * tall * U]);
    let mut phases: [Vec<f32>; U] = std::array::from_fn(|_| vec![0.0; wide + 8 * REACH]);
    for y in 0..tall {
        let runs = runs(&lines[y * w..][..w]);
        if runs.is_empty() {
            continue;
        }
        for r in y * U..(y + 1) * U {
            let line = cells[r * cw..][..cw].as_flattened();
            for (i, phase) in phases.iter_mut().enumerate() {
                let own = phase[4 * REACH..][..wide].as_chunks_mut::<4>().0;
                for (to, from) in own.iter_mut().zip(line[i * 4..].chunks(4 * U)) {
                    for k in 0..4 {
                        to[k] = f32::from(from[k]);
                    }
                }
            }
            for (sums, weights) in across.iter_mut().zip(weights) {
                let sums = &mut sums[r * wide..][..wide];
                for &(a, b) in &runs {
                    for (t, weight) in weights.iter().enumerate().filter(|(_, w)| **w != 0.0) {
                        // Sub-square `t` of the filter at pixel `x` is number `at % U` of
                        // pixel `x + at / U - REACH`.
                        let at = t + REACH * U - FIRST;
                        let from = &phases[at % U][(a + at / U) * 4..][..(b - a) * 4];
                        add(&mut sums[a * 4..b * 4], *weight, from);
                    }
                }
            }
        }
    }
    let share = |x: usize, n: usize| -> [f32; FILTERS] {
        let (a, b) = taps(x, n);
        let skip = a + FIRST - x * U;
        weights.map(|w| w[skip..skip + b - a].iter().sum())
    };
    let shares: Vec<[f32; FILTERS]> = (0..w).map(|x| share(x, w)).collect();
    let mut near = Vec::new();
    let mut sums: [Vec<f32>; FILTERS] = std::array::from_fn(|_| vec![0.0; wide]);
    for y in from - top..to - top {
        let row = &busy[y * w..][..w];
        // Clipped to the picture, not to the strip: the strip has all it needs.
        let (first, last) = taps(y, tall);
        let down = share(y, tall);
        for (a, b) in runs(row) {
            for f in 0..FILTERS {
                let sums = &mut sums[f][a * 4..b * 4];
                sums.fill(0.0);
                for r in first..last {
                    let weight = weights[f][r + FIRST - y * U];
                    if weight != 0.0 {
                        add(sums, weight, &across[f][r * wide + a * 4..][..(b - a) * 4]);
                    }
                }
            }
            for x in (a..b).filter(|x| row[*x]) {
                let p = y * w + x;
                let change = std::array::from_fn(|f| {
                    let all = down[f] * shares[x][f];
                    std::array::from_fn(|k| sums[f][x * 4 + k] / all - exact[p][k])
                });
                near.push(Near {
                    at: (top + y) * w + x,
                    pure: pure[p],
                    change,
                });
            }
        }
    }
    Some((exact[(from - top) * w..(to - top) * w].to_vec(), near))
}

/// From a filter's first sub-square to its pixel's own.
const FIRST: usize = TAPS / 2 - U / 2;

/// The sub-squares under a filter at pixel `x` of a line of `n` pixels.
fn taps(x: usize, n: usize) -> (usize, usize) {
    (
        (x * U).saturating_sub(FIRST),
        (x * U + TAPS - FIRST).min(n * U),
    )
}

/// Add `weight` times `from` to `sums`.
fn add(sums: &mut [f32], weight: f32, from: &[f32]) {
    for (s, v) in sums.iter_mut().zip(from) {
        *s += weight * v;
    }
}

/// Where a line is marked, from and to; places a few pixels apart as one.
fn runs(marked: &[bool]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (x, _) in marked.iter().enumerate().filter(|(_, m)| **m) {
        match out.last_mut() {
            Some(last) if x <= last.1 + REACH => last.1 = x + 1,
            _ => out.push((x, x + 1)),
        }
    }
    out
}

/// Each pixel's average, and whether it has one colour only.
fn averages(cells: &[[u8; 4]], w: usize, tall: usize) -> (Vec<Px>, Vec<bool>) {
    let mut exact = vec![[0.0f32; 4]; w * tall];
    let mut pure = vec![true; w * tall];
    for (p, (exact, pure)) in exact.iter_mut().zip(&mut pure).enumerate() {
        let at = p / w * U * w * U + p % w * U;
        let rows: [&[[u8; 4]]; U] = std::array::from_fn(|r| &cells[at + r * w * U..][..U]);
        let first = rows[0][0];
        if rows.iter().all(|r| *r == [first; U]) {
            for (e, v) in exact.iter_mut().zip(first) {
                *e = f32::from(v);
            }
            continue;
        }
        let (mut sum, mut low, mut high) = ([0u32; 4], first, first);
        for c in rows.into_iter().flatten() {
            for k in 0..4 {
                sum[k] += u32::from(c[k]);
                low[k] = low[k].min(c[k]);
                high[k] = high[k].max(c[k]);
            }
        }
        *exact = sum.map(|v| v as f32 / (U * U) as f32);
        *pure = (0..4).all(|k| f32::from(high[k] - low[k]) <= ONE);
    }
    (exact, pure)
}

/// Every pixel within [`REACH`] of a marked one, along its row or its column.
fn widen(marked: &[bool], w: usize, across: bool) -> Vec<bool> {
    let mut out = marked.to_vec();
    for d in 1..=REACH {
        let step = if across { d } else { d * w };
        for p in step..marked.len() {
            if !across || p % w >= d {
                out[p] |= marked[p - step];
                out[p - step] |= marked[p];
            }
        }
    }
    out
}
