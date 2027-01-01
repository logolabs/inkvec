//! Where inside a pixel each ink lies, by a small network.
//!
//! A pixel that shows 40 % skin and 60 % page says how much, not where. Its neighbours know
//! more: the tracer enlarges the shares around it like a picture (`fine::place` in
//! `inkvec-trace`), which is right for an edge and too blunt for two gaps side by side or the
//! tip of a finger. This network has seen what drawings look like there. It is given what the
//! enlargement is given, a few pixels to every side, and the colours that go with it; it
//! answers with one score for each of the sixteen sub-squares.
//!
//! **It cannot make anything up.** The scores only say which sub-squares of a pixel an ink
//! takes first; how many it takes is what the pixel shows, dealt out by the same exact
//! transport as without the network. No ink and no colour comes from here.
//!
//! It is optional: the command line's `--subpixel-net` turns it on, and nothing else in the
//! tracer calls it. It is ordinary arithmetic in a fixed order, with no runtime and no
//! download, so the same picture gives the same drawing on every machine.
//!
//! The network is residual: one 5 by 5 convolution, then `LAYERS` of 3 by 3 that add to
//! what they are given, `WIDTH` channels wide, and one 1 by 1 that gives the scores.
//! `bench/subpixel_net/` trains it, writes `weights.bin` and says on which drawings.
//!
//! Inspired by: C. Dong et al., "Learning a Deep Convolutional Network for Image
//! Super-Resolution", ECCV 2014 (arXiv:1501.00092), a few plain convolutions that enlarge a
//! picture; and K. He et al., "Deep Residual Learning for Image Recognition", CVPR 2016
//! (arXiv:1512.03385). Here it is not a picture that is enlarged but the share of one ink,
//! and what comes out ranks places instead of being believed.

use inkvec_core::math::DetMath;
use rayon::prelude::*;
use std::sync::OnceLock;

#[cfg(test)]
mod tests;

/// Sub-squares of a pixel, four to a side, row by row.
pub const CELLS: usize = 16;

/// What the network knows of a pixel: the ink's share, whether that is none and whether it is
/// all, and how the pixel's colour differs from the ink's.
const INPUTS: usize = 7;
/// Channels of every layer between.
const WIDTH: usize = 24;
/// Layers that add to what they are given.
const LAYERS: usize = 6;
/// Pixels to every side that the network sees.
const REACH: usize = LAYERS + 2;
/// Pixels to a side of the squares that are worked out at a time.
const TILE: usize = 24;

/// One convolution: for every place under it and every channel in, what each channel out gets.
struct Layer<const OUT: usize> {
    weights: Vec<[f32; OUT]>,
    bias: [f32; OUT],
}

struct Network {
    first: Layer<WIDTH>,
    middle: Vec<Layer<WIDTH>>,
    last: Layer<CELLS>,
}

impl<const OUT: usize> Layer<OUT> {
    /// Read a layer of `n` places times channels in: a scale and a bias for every channel
    /// out, then the weights in units of the scale, one byte each.
    fn read(from: &mut &[u8], n: usize) -> Self {
        let numbers = |from: &mut &[u8]| -> [f32; OUT] {
            std::array::from_fn(|_| {
                let (four, rest) = from.split_first_chunk().expect("the weights are whole");
                *from = rest;
                f32::from_le_bytes(*four)
            })
        };
        let (scale, bias) = (numbers(from), numbers(from));
        let (bytes, rest) = from.split_at(n * OUT);
        *from = rest;
        let row = |b: &[u8; OUT]| std::array::from_fn(|o| f32::from(b[o] as i8) * scale[o]);
        Self {
            weights: bytes.as_chunks().0.iter().map(row).collect(),
            bias,
        }
    }
}

/// The network as it was trained.
fn network() -> &'static Network {
    static READ: OnceLock<Network> = OnceLock::new();
    READ.get_or_init(|| {
        let mut from: &[u8] = include_bytes!("weights.bin");
        let net = Network {
            first: Layer::read(&mut from, 25 * INPUTS),
            middle: (0..LAYERS)
                .map(|_| Layer::read(&mut from, 9 * WIDTH))
                .collect(),
            last: Layer::read(&mut from, WIDTH),
        };
        assert!(from.is_empty(), "the weights are of another network");
        net
    })
}

/// Score the sub-squares of the pixels `at` of a `w` by `h` picture for one ink: the higher,
/// the sooner the ink belongs there. `share` is how much of every pixel is the ink's, and
/// `beside` its colour less the ink's, premultiplied red, green, blue and opacity from 0 to 1.
pub fn scores(
    (w, h): (usize, usize),
    share: &[f32],
    beside: &[[f32; 4]],
    at: &[usize],
) -> Vec<[f32; CELLS]> {
    assert!(share.len() == w * h && beside.len() == w * h);
    // The questions of every tile, by their place in `at`.
    let across = w.div_ceil(TILE);
    let mut tiles = vec![Vec::new(); across * h.div_ceil(TILE)];
    for (i, &p) in at.iter().enumerate() {
        tiles[p / w / TILE * across + p % w / TILE].push(i);
    }
    let input = |x: usize, y: usize| -> [f32; INPUTS] {
        let p = y.min(h - 1) * w + x.min(w - 1);
        let (s, [r, g, b, a]) = (share[p], beside[p]);
        let is = |yes: bool| if yes { 0.5 } else { -0.5 };
        [s - 0.5, is(s <= 0.0), is(s >= 1.0), r, g, b, a]
    };
    let answers: Vec<_> = tiles
        .par_iter()
        .filter(|t| !t.is_empty())
        .map(|t| {
            let places: Vec<_> = t.iter().map(|&i| (at[i] % w, at[i] / w)).collect();
            (t, network().tile(&places, input))
        })
        .collect();
    let mut out = vec![[0.0; CELLS]; at.len()];
    for (t, scores) in answers {
        for (&i, s) in t.iter().zip(scores) {
            out[i] = s;
        }
    }
    out
}

impl Network {
    /// The scores at a few places near each other. Every layer is worked out only where a
    /// later one needs it.
    fn tile(
        &self,
        places: &[(usize, usize)],
        input: impl Fn(usize, usize) -> [f32; INPUTS],
    ) -> Vec<[f32; CELLS]> {
        let span = |v: fn(&(usize, usize)) -> usize| {
            let (low, high) = (places.iter().map(v).min(), places.iter().map(v).max());
            (low.unwrap_or(0), high.unwrap_or(0))
        };
        let ((x0, x1), (y0, y1)) = (span(|p| p.0), span(|p| p.1));
        let (w, h) = (x1 - x0 + 1 + 2 * REACH, y1 - y0 + 1 + 2 * REACH);
        // Steps from every pixel to the nearest place that is asked for.
        let mut far = vec![REACH; w * h];
        for (x, y) in places {
            let (x, y) = (x - x0 + REACH, y - y0 + REACH);
            for v in y - REACH + 1..y + REACH {
                for u in x - REACH + 1..x + REACH {
                    let f = &mut far[v * w + u];
                    *f = (*f).min(u.abs_diff(x).max(v.abs_diff(y)));
                }
            }
        }
        let given: Vec<_> = (0..w * h)
            .map(|p| {
                let on = |v: usize| v.saturating_sub(REACH);
                input(on(p % w + x0), on(p / w + y0))
            })
            .collect();
        let mut now = vec![[0.0; WIDTH]; w * h];
        for p in (0..w * h).filter(|&p| far[p] <= LAYERS) {
            now[p] = self.first.at(&given, w, p, 2).map(|v| v.max(0.0));
        }
        for (i, layer) in self.middle.iter().enumerate() {
            let mut next = now.clone();
            for p in (0..w * h).filter(|&p| far[p] < LAYERS - i) {
                for (n, v) in next[p].iter_mut().zip(layer.at(&now, w, p, 1)) {
                    *n += v.max(0.0);
                }
            }
            now = next;
        }
        let score = |(x, y): &(usize, usize)| {
            let p = (y - y0 + REACH) * w + x - x0 + REACH;
            // Kept from running off, and as the logarithm of a share.
            let ln_share = |v: f32| -(1.0 + (-16.0 * (v / 16.0).det_tanh()).det_exp()).det_ln();
            self.last.at(&now, w, p, 0).map(ln_share)
        };
        places.iter().map(score).collect()
    }
}

impl<const OUT: usize> Layer<OUT> {
    /// What the layer makes of the square around `p`, `r` pixels to every side.
    fn at<const IN: usize>(&self, from: &[[f32; IN]], w: usize, p: usize, r: usize) -> [f32; OUT] {
        let mut out = self.bias;
        let mut weights = self.weights.as_chunks::<IN>().0.iter();
        for y in 0..=2 * r {
            for x in 0..=2 * r {
                let from = &from[p + y * w + x - r * w - r];
                let weights = weights.next().expect("a weight for every place");
                for (v, weights) in from.iter().zip(weights) {
                    if *v != 0.0 {
                        for (out, k) in out.iter_mut().zip(weights) {
                            *out += v * k;
                        }
                    }
                }
            }
        }
        out
    }
}
