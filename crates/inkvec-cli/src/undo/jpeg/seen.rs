//! Finding a JPEG's history in the pixels alone.
//!
//! A logo that was a JPEG once and was then saved as a PNG, or copied off a web page, is as
//! damaged as the JPEG was, and its file no longer says so. Its pixels do. The codec rounded
//! every frequency of every 8 by 8 block to a multiple of a step from its table, and a
//! lossless copy keeps them there. So rounding the blocks to the right table again changes
//! next to nothing, and it changes the same picture's blocks a good deal when they are taken
//! half a block further on, where no codec ever rounded. The comparison is of a picture with
//! itself: how detailed or how noisy it is counts on both sides alike.
//!
//! Method from: Z. Fan and R. L. de Queiroz, "Identification of bitmap compression history:
//! JPEG detection and quantizer estimation", IEEE Transactions on Image Processing 12(2),
//! 2003, pp. 230-235. Two things differ. They read the steps off histograms, one frequency at
//! a time, and a flat logo has too few blocks with anything in them for that; nearly every
//! encoder scales the two tables of T.81 annex K by one number, so here the hundred scalings
//! are tried. And a pixel at pure white or black may have been further out before it was cut
//! off, which is most of the ringing in a logo on white: such a pixel is free to move outwards
//! until its block fits (alternating projections, as D. C. Youla and H. Webb, "Image
//! restoration by the method of convex projections", IEEE Transactions on Medical Imaging
//! 1(2), 1982).
//!
//! What it cannot see: a picture that was resized after the codec, or cropped by anything but
//! whole blocks at its left and top, and a codec with tables of its own.

use inkvec_trace::Rgba;

use super::{brightness, turn, whole, Block, Channel, Codec, BACK, N, WAVES};

/// T.81 tables K.1 and K.2: the steps for brightness and for colour, row by row.
#[rustfmt::skip]
const BRIGHTNESS_STEPS: [u16; N * N] = [
    16, 11, 10, 16,  24,  40,  51,  61,
    12, 12, 14, 19,  26,  58,  60,  55,
    14, 13, 16, 24,  40,  57,  69,  56,
    14, 17, 22, 29,  51,  87,  80,  62,
    18, 22, 37, 56,  68, 109, 103,  77,
    24, 35, 55, 64,  81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99,
];
#[rustfmt::skip]
const COLOUR_STEPS: [u16; N * N] = [
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
];

/// The blocks looked at, spread over the picture, on the codec's grid and off it. Their
/// number sets what the question costs a clean picture: 3.5 ms of CPU at 512 px, opaque.
const BLOCKS: usize = 80;
/// Fewer blocks than this with anything in them are no evidence.
const LEAST_BLOCKS: usize = 4;
/// The scalings that are tried with the cut-off pixels let go, best first without that.
const TRIED: usize = 4;
/// Samples of one block no further apart than this, in levels, are one level: whole levels of
/// red, green and blue leave a grey's colour channels this little.
const FLAT: f32 = 1e-3;
/// How often a block's cut-off pixels are let out. Most blocks have none and are done at once.
const ROUNDS: usize = 4;
/// And in a picture that is known to have been through a codec, to tell its table from the
/// next.
const ROUNDS_FOUND: usize = 16;
/// The most that rounding may change the blocks on the grid, as a share of what it changes the
/// ones off it. Over 300 clean renders (half at 128 px, half at 512 px), looked at closer than
/// here, the least share was 0.38 and the median 0.9; saved at quality 30 to 92 the same
/// pictures gave a median of 0.03 to 0.06. Of 1,200 other clean renders none is below it here,
/// and of 1,200 saved at quality 30 to 95, 1,191 are (2027-01-01).
const SHARE: f32 = 0.25;

/// One sample of a channel about zero, and whether it may have been further down or up before
/// its pixel was cut off at black or white.
#[derive(Clone, Copy)]
struct Sample {
    value: f32,
    black: bool,
    white: bool,
}

/// A block of [`Sample`]s.
struct Seen {
    block: Block,
    black: [bool; N * N],
    white: [bool; N * N],
    cut: bool,
}

/// The step table that `quality` (1 to 100) stands for, as the IJG's library scales it.
fn scaled(table: &[u16; N * N], quality: u32) -> Block {
    let percent = if quality < 50 {
        5000 / quality
    } else {
        200 - 2 * quality
    };
    table.map(|v| ((u32::from(v) * percent + 50) / 100).clamp(1, 255) as f32)
}

impl Codec {
    /// The codec that `picture` has been through, if its pixels show one.
    pub(crate) fn seen_in(picture: &Rgba) -> Option<Self> {
        let rgba = picture.data.as_chunks::<4>().0;
        // A JPEG has no transparency.
        if rgba.iter().any(|p| p[3] < 1.0) {
            return None;
        }
        let pixels: Vec<[f32; 3]> = (rgba.iter())
            .map(|&[r, g, b, _]| [r, g, b].map(|v| v * 255.0))
            .collect();
        let size = (picture.width, picture.height);
        let shade = |x: usize, y: usize| {
            let p = pixels[y * size.0 + x];
            Sample {
                value: brightness(p) - 128.0,
                black: p.iter().any(|v| *v <= 0.0),
                white: p.iter().any(|v| *v >= 255.0),
            }
        };
        let (on, off) = (blocks(shade, size, 0), blocks(shade, size, N / 2));
        if on.len() < LEAST_BLOCKS || off.len() < LEAST_BLOCKS {
            return None;
        }
        let quality = quality(&on, &off)?;
        Some(Self::of(size, quality, colour_step(&pixels, size, quality)))
    }

    /// The codec that saves at `quality`, with its colours reduced by `step`.
    fn of((width, height): (usize, usize), quality: u32, step: (usize, usize)) -> Self {
        let colour = Channel {
            step,
            table: scaled(&COLOUR_STEPS, quality),
        };
        let brightness = Channel {
            step: (1, 1),
            table: scaled(&BRIGHTNESS_STEPS, quality),
        };
        Self {
            width,
            height,
            channels: vec![brightness, colour.clone(), colour],
        }
    }
}

/// The quality whose rounding is in the blocks `on` the grid, if any is: the one that changes
/// them least, as a share of what it changes those `off` it.
fn quality(on: &[Seen], off: &[Seen]) -> Option<u32> {
    let waves = |seen: &[Seen]| -> Vec<Block> {
        let blocks = seen.iter().map(|s| turn(&s.block, &WAVES));
        blocks.collect()
    };
    let (on_waves, off_waves) = (waves(on), waves(off));
    let table = |quality| scaled(&BRIGHTNESS_STEPS, quality);
    let mut likely: Vec<(f32, u32)> = (1..=100)
        .map(|quality| {
            let of = |waves| rounding(waves, &table(quality));
            (share(of(&on_waves), of(&off_waves)), quality)
        })
        .collect();
    likely.sort_by(|a, b| a.0.total_cmp(&b.0));
    // The best of `tried` that is better than `so_far`.
    let best = |tried: &[(f32, u32)], rounds, so_far: (f32, Option<u32>)| {
        tried.iter().fold(so_far, |best, &(_, quality)| {
            let table = table(quality);
            // Letting pixels go can only bring the blocks off the grid nearer, so one that is
            // too far from this table already needs no second look.
            let most = best.0 * rounding(&off_waves, &table);
            let Some(changed) = loosened(on, &table, rounds, most) else {
                return best;
            };
            let off = loosened(off, &table, rounds, f32::INFINITY).unwrap_or(0.0);
            let share = share(changed, off);
            if share < best.0 {
                (share, Some(quality))
            } else {
                best
            }
        })
    };
    // Few are tried on every picture, and all of them on one that a codec has been at: with
    // many pixels cut off, the first order is a rough one.
    let found = best(&likely[..TRIED], ROUNDS, (SHARE, None));
    found.1?;
    best(&likely, ROUNDS_FOUND, found).1
}

/// How the codec of this `quality` reduced the colours: the step at which their blocks, too,
/// are the ones it rounded.
fn colour_step(pixels: &[[f32; 3]], (w, h): (usize, usize), quality: u32) -> (usize, usize) {
    let table = scaled(&COLOUR_STEPS, quality);
    let fit = |step: (usize, usize)| {
        let parts = [
            [-0.168_735_9, -0.331_264_1, 0.5],
            [0.5, -0.418_687_6, -0.081_312_4],
        ];
        let seen = |from| -> Vec<Seen> {
            let of = |part: [f32; 3]| {
                let sample = move |x, y| reduced(pixels, (w, h), step, part, (x, y));
                blocks(sample, (w / step.0, h / step.1), from)
            };
            parts.into_iter().flat_map(of).collect()
        };
        let change = |from| {
            loosened(&seen(from), &table, ROUNDS_FOUND, f32::INFINITY).unwrap_or(f32::INFINITY)
        };
        share(change(0), change(N / 2))
    };
    ([(1, 1), (2, 1), (2, 2)].into_iter())
        .map(|step| (fit(step), step))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or((1, 1), |(_, step)| step)
}

/// The sample that a colour channel, `part` of red, green and blue, had at `(x, y)` before the
/// decoder enlarged it by `step`: the decoder put three quarters of it and one of the next
/// into a pixel, and the other way round into the one after, and two such sums give both back.
/// Where a pixel was cut off at black or white its colour says nothing, either way.
fn reduced(
    pixels: &[[f32; 3]],
    (w, h): (usize, usize),
    step: (usize, usize),
    part: [f32; 3],
    (x, y): (usize, usize),
) -> Sample {
    let weights = |v: usize, step: usize, n: usize| match step {
        1 => [(v, 1.0), (v, 0.0)],
        _ => [(2 * v + 1, 1.5), ((2 * v + 2).min(n - 1), -0.5)],
    };
    let (mut value, mut cut) = (0.0, false);
    for (y, down) in weights(y, step.1, h) {
        for (x, across) in weights(x, step.0, w) {
            let p = pixels[y * w + x];
            value += down * across * (part[0] * p[0] + part[1] * p[1] + part[2] * p[2]);
            cut |= p.iter().any(|v| *v <= 0.0 || *v >= 255.0);
        }
    }
    Sample {
        value,
        black: cut,
        white: cut,
    }
}

/// What rounding changes the blocks on the grid by, as a share of the ones off it.
fn share(on: f32, off: f32) -> f32 {
    if off > 0.0 {
        on / off
    } else {
        f32::INFINITY
    }
}

/// Up to [`BLOCKS`] blocks of a channel that are more than one level all over, the grid
/// beginning `from` samples in.
fn blocks(
    sample: impl Fn(usize, usize) -> Sample,
    (w, h): (usize, usize),
    from: usize,
) -> Vec<Seen> {
    let corners = |n: usize| (from..(n + 1).saturating_sub(N)).step_by(N);
    let found: Vec<(usize, usize)> = corners(h)
        .flat_map(|y| corners(w).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let first = sample(x, y).value;
            (0..N * N).any(|i| (sample(x + i % N, y + i / N).value - first).abs() > FLAT)
        })
        .collect();
    let every = found.len().div_ceil(BLOCKS).max(1);
    (found.into_iter().step_by(every))
        .map(|(x, y)| {
            let samples: [Sample; N * N] = std::array::from_fn(|i| sample(x + i % N, y + i / N));
            Seen {
                block: samples.map(|s| s.value),
                black: samples.map(|s| s.black),
                white: samples.map(|s| s.white),
                cut: samples.iter().any(|s| s.black || s.white),
            }
        })
        .collect()
}

/// The mean square that rounding to `table` changes blocks by, from their frequencies.
fn rounding(waves: &[Block], table: &Block) -> f32 {
    let of = |b: &Block| -> f32 {
        let parts = b.iter().zip(table);
        parts.map(|(f, q)| (f - whole(f / q) * q).powi(2)).sum()
    };
    waves.iter().map(of).sum::<f32>() / waves.len() as f32
}

/// [`rounding`], with every cut-off pixel where it suits its block best, outwards only. `None`
/// once it is sure to be more than `most`.
fn loosened(seen: &[Seen], table: &Block, rounds: usize, most: f32) -> Option<f32> {
    let of = |s: &Seen| -> f32 {
        let mut block = s.block;
        for round in 1.. {
            let mut waves = turn(&block, &WAVES);
            for (f, q) in waves.iter_mut().zip(table) {
                *f = whole(*f / q) * q;
            }
            let back = turn(&waves, &BACK);
            let beyond =
                |i: usize| s.white[i] && back[i] > s.block[i] || s.black[i] && back[i] < s.block[i];
            if !s.cut || round == rounds {
                let kept = (0..N * N).filter(|&i| !beyond(i));
                return kept.map(|i| (back[i] - s.block[i]).powi(2)).sum();
            }
            block = std::array::from_fn(|i| if beyond(i) { back[i] } else { s.block[i] });
        }
        unreachable!("the last round returns")
    };
    let count = seen.len() as f32;
    let sum = seen.iter().try_fold(0.0, |sum, s| {
        let sum = sum + of(s);
        (sum <= most * count).then_some(sum)
    })?;
    Some(sum / count)
}
