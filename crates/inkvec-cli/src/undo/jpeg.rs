//! The JPEG codec, run over a drawing of our own.
//!
//! A JPEG file says how it was made: how far each colour channel was reduced and how coarsely
//! each frequency was rounded (`DQT` and `SOF` in the file). Given those, everything the
//! encoder and the decoder do to a picture is arithmetic, so it can be done again to any other
//! picture. The entropy coder in between loses nothing and is left out.
//!
//! Method from: ITU-T Recommendation T.81 (1992), "Digital compression and coding of
//! continuous-tone still images", annexes A (transform, quantisation) and B (markers),
//! <https://www.w3.org/Graphics/JPEG/itu-t81.pdf>; colour conversion from JFIF 1.02 (1992).
//! The decoder's own choice, how a reduced channel is enlarged again, follows `zune-jpeg`,
//! which this tracer reads JPEG files with: three quarters of the nearest sample and one
//! quarter of the next.

use rayon::prelude::*;

mod seen;

/// Samples per block side.
const N: usize = 8;
type Block = [f32; N * N];

/// How one JPEG file was made.
#[derive(Clone, Debug, PartialEq)]
pub struct Codec {
    width: usize,
    height: usize,
    channels: Vec<Channel>,
}

/// One colour channel of the file.
#[derive(Clone, Debug, PartialEq)]
struct Channel {
    /// Picture pixels per sample, across and down: 1 or 2.
    step: (usize, usize),
    /// The rounding step of every frequency, row by row.
    table: Block,
}

/// Row by row index of the `i`-th coefficient of the zigzag order.
const ZIGZAG: [usize; N * N] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `cos(k·π/16)` for `k` from 0 to 8.
///
/// The one for `k` = 4 is 1/√2 rounded up, not to the nearest number: its square is then not
/// below a half, so a block's mean that lies half-way between two steps of the table goes away
/// from zero, as it does in the whole numbers real codecs reckon in. With the nearest one it
/// went towards zero, and 13 % of a real JPEG's values came out otherwise than its own reader
/// gave them, against 9 % so.
#[allow(clippy::approx_constant)]
const COS: [f32; 9] = [
    1.0,
    0.980_785_25,
    0.923_879_5,
    0.831_469_6,
    0.707_106_8,
    0.555_570_24,
    0.382_683_43,
    0.195_090_32,
    0.0,
];

/// The cosine transform's matrix: `WAVES[u][x] = c(u)/2 · cos((2x + 1)·u·π/16)`.
const WAVES: [[f32; N]; N] = waves(false);
/// The inverse's: the same, turned over.
const BACK: [[f32; N]; N] = waves(true);

const fn waves(back: bool) -> [[f32; N]; N] {
    let mut out = [[0.0; N]; N];
    let mut u = 0;
    while u < N {
        let scale = if u == 0 { 0.5 * COS[4] } else { 0.5 };
        let mut x = 0;
        while x < N {
            // The angle in sixteenths of pi, folded into the first quarter turn.
            let a = (2 * x + 1) * u % 32;
            let a = if a > 16 { 32 - a } else { a };
            let v = scale * if a > 8 { -COS[16 - a] } else { COS[a] };
            if back {
                out[x][u] = v;
            } else {
                out[u][x] = v;
            }
            x += 1;
        }
        u += 1;
    }
    out
}

impl Codec {
    /// Read how the JPEG in `bytes` was made; its beginning is enough. `None` for anything
    /// that is not a JPEG of brightness alone, or of brightness and two colour channels at
    /// full or half size, 8 bits each.
    pub fn read(bytes: &[u8]) -> Option<Self> {
        let mut rest = bytes.strip_prefix(&[0xFF, 0xD8])?;
        let mut tables: [Option<Block>; 4] = [None; 4];
        let mut frame = None;
        let mut converted = true;
        loop {
            let at = rest.iter().position(|&b| b == 0xFF)?;
            rest = &rest[at + 1..];
            let marker = *rest.first()?;
            if marker == 0xFF {
                continue; // a fill byte
            }
            rest = &rest[1..];
            if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
                continue; // these stand alone
            }
            let len = usize::from(u16::from_be_bytes([*rest.first()?, *rest.get(1)?]));
            let body = rest.get(2..len)?;
            match marker {
                0xDB => read_tables(body, &mut tables)?,
                // Baseline, extended and progressive frames, Huffman coded.
                0xC0..=0xC2 => frame = Some(body),
                // Adobe's own segment says whether the channels are brightness and colour.
                0xEE if body.starts_with(b"Adobe") => converted = body.get(11) != Some(&0),
                0xDA => break, // the picture itself: every table came before it
                _ => {}
            }
            rest = &rest[len..];
        }
        let frame: &[u8] = frame?;
        let size = |i: usize| {
            Some(usize::from(u16::from_be_bytes([
                *frame.get(i)?,
                *frame.get(i + 1)?,
            ])))
        };
        let (height, width, count) = (size(1)?, size(3)?, usize::from(*frame.get(5)?));
        if frame[0] != 8 || !(count == 1 || count == 3 && converted) || width == 0 || height == 0 {
            return None;
        }
        let parts = frame.get(6..6 + 3 * count)?;
        let share = |c: &[u8]| (usize::from(c[1] >> 4), usize::from(c[1] & 15));
        let most = parts
            .chunks(3)
            .map(share)
            .fold((1, 1), |m, s| (m.0.max(s.0), m.1.max(s.1)));
        let mut channels = Vec::with_capacity(count);
        for c in parts.chunks(3) {
            let (h, v) = share(c);
            // A single channel is stored whole, whatever it says.
            let step = if count == 1 {
                (1, 1)
            } else {
                (most.0.checked_div(h)?, most.1.checked_div(v)?)
            };
            if step.0 > 2 || step.1 > 2 || (count == 3 && (step.0 * h, step.1 * v) != most) {
                return None;
            }
            channels.push(Channel {
                step,
                table: (*tables.get(usize::from(c[2]))?)?,
            });
        }
        Some(Self {
            width,
            height,
            channels,
        })
    }

    /// The picture's size in the file.
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// How coarsely colours are rounded, in units of the steps at quality 80: the mean step of
    /// a block's mean colour and of its slowest wave each way. 1 for a picture without colours.
    pub fn colour_step(&self) -> f32 {
        /// The same at quality 80 (T.81 table K.2, as the IJG's library scales it).
        const AT_80: f32 = 7.0;
        let Some(colours) = self.channels.get(1..).filter(|c| !c.is_empty()) else {
            return 1.0;
        };
        let steps = (colours.iter()).flat_map(|c| [c.table[0], c.table[1], c.table[N]]);
        steps.sum::<f32>() / (3 * colours.len()) as f32 / AT_80
    }

    /// The pixels that a block of brightness and of each of the two colours covers, across and
    /// down.
    pub fn blocks(&self) -> [(usize, usize); 3] {
        [0, 1, 2].map(|i| {
            let (x, y) = self.channels.get(i).map_or((1, 1), |c| c.step);
            (x * N, y * N)
        })
    }

    /// What is left of `picture` (red, green and blue from 0 to 255, row by row) after this
    /// codec has saved it and opened it again.
    pub fn pass(&self, picture: &[[f32; 3]]) -> Vec<[f32; 3]> {
        debug_assert_eq!(picture.len(), self.width * self.height);
        let planes: Vec<Vec<f32>> = (self.channels.par_iter().enumerate())
            .map(|(i, channel)| {
                let of = |p: &[f32; 3]| {
                    let p = p.map(stored);
                    let [r, g, b] = p;
                    stored(match i {
                        0 => brightness(p),
                        1 => 128.0 - 0.168_735_9 * r - 0.331_264_1 * g + 0.5 * b,
                        _ => 128.0 + 0.5 * r - 0.418_687_6 * g - 0.081_312_4 * b,
                    })
                };
                let plane: Vec<f32> = picture.iter().map(of).collect();
                channel.pass(&plane, self.width, self.height)
            })
            .collect();
        let [y, cb, cr] = &planes[..] else {
            return planes[0].iter().map(|y| [*y; 3]).collect();
        };
        (y.iter().zip(cb).zip(cr))
            .map(|((y, cb), cr)| {
                let (cb, cr) = (cb - 128.0, cr - 128.0);
                [
                    y + 1.402 * cr,
                    y - 0.344_136_3 * cb - 0.714_136_3 * cr,
                    y + 1.772 * cb,
                ]
                .map(stored)
            })
            .collect()
    }

    /// What is left of a picture's [`brightness`].
    pub(super) fn pass_brightness(&self, plane: &[f32]) -> Vec<f32> {
        let plane: Vec<f32> = plane.iter().map(|v| stored(*v)).collect();
        self.channels[0].pass(&plane, self.width, self.height)
    }
}

/// A JPEG's first channel: the brightness of a colour.
pub(super) fn brightness([r, g, b]: [f32; 3]) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

/// The quantisation tables of one `DQT` segment.
fn read_tables(mut body: &[u8], tables: &mut [Option<Block>; 4]) -> Option<()> {
    while let Some((&head, rest)) = body.split_first() {
        let (wide, id) = (usize::from(head >> 4), usize::from(head & 15));
        let bytes = N * N * (1 + wide.min(1));
        let values = rest.get(..bytes)?;
        let mut table = [0.0; N * N];
        for (i, v) in values.chunks(1 + wide.min(1)).enumerate() {
            let v = v.iter().fold(0u32, |a, &b| a << 8 | u32::from(b));
            table[ZIGZAG[i]] = v.max(1) as f32;
        }
        *tables.get_mut(id)? = Some(table);
        body = &rest[bytes..];
    }
    Some(())
}

/// The nearest whole number: past `1.5 · 2²³` an `f32` has no room for a fraction, and two
/// additions are what a compiler can do to many numbers at once.
fn whole(v: f32) -> f32 {
    const PAST: f32 = 12_582_912.0;
    (v + PAST) - PAST
}

/// Whole levels from 0 to 255.
fn stored(v: f32) -> f32 {
    whole(v.clamp(0.0, 255.0))
}

impl Channel {
    /// One channel, reduced, transformed, rounded and brought back.
    fn pass(&self, plane: &[f32], w: usize, h: usize) -> Vec<f32> {
        let (sx, sy) = self.step;
        // Whole blocks: beyond the picture stand the last column and row again.
        let (bw, bh) = (w.div_ceil(sx * N), h.div_ceil(sy * N));
        let row = bw * N;
        let mut small = vec![0.0f32; row * bh * N];
        small
            .par_chunks_mut(row * N)
            .enumerate()
            .for_each(|(by, band)| {
                for bx in 0..bw {
                    let b = self.block(plane, (w, h), (bx, by));
                    for (i, line) in self.rounded(&b).as_chunks::<N>().0.iter().enumerate() {
                        band[i * row + bx * N..][..N].copy_from_slice(line);
                    }
                }
            });
        if (sx, sy) == (1, 1) {
            let mut out = Vec::with_capacity(w * h);
            for line in small.chunks_exact(row).take(h) {
                out.extend_from_slice(&line[..w]);
            }
            return out;
        }
        // Three quarters of the nearest sample and one quarter of the next one over.
        let two = |v: usize, step: usize, n: usize| -> (usize, usize) {
            let s = v / step;
            let next = if v.is_multiple_of(2) {
                s.saturating_sub(1)
            } else {
                (s + 1).min(n - 1)
            };
            (s, if step == 1 { s } else { next })
        };
        // Rounded down, as the decoder does it: the sum is a whole number of quarters.
        let mix = |near: f32, far: f32| whole(0.75 * near + 0.25 * far + 0.125);
        let mut out = vec![0.0f32; w * h];
        out.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
            let (y0, y1) = two(y, sy, bh * N);
            let (near, far) = (&small[y0 * row..][..row], &small[y1 * row..][..row]);
            let line: Vec<f32> = near.iter().zip(far).map(|(a, b)| mix(*a, *b)).collect();
            for (x, v) in out.iter_mut().enumerate() {
                let (x0, x1) = two(x, sx, row);
                *v = mix(line[x0], line[x1]);
            }
        });
        out
    }

    /// The samples of one block, about zero.
    fn block(&self, plane: &[f32], (w, h): (usize, usize), (bx, by): (usize, usize)) -> Block {
        let (sx, sy) = self.step;
        let (left, up) = (bx * N * sx, by * N * sy);
        let mut b = [0.0f32; N * N];
        if (sx, sy) == (1, 1) && left + N <= w && up + N <= h {
            for (i, line) in b.as_chunks_mut::<N>().0.iter_mut().enumerate() {
                for (b, v) in line.iter_mut().zip(&plane[(up + i) * w + left..][..N]) {
                    *b = v - 128.0;
                }
            }
            return b;
        }
        for (i, b) in b.iter_mut().enumerate() {
            let (x, y) = (left + i % N * sx, up + i / N * sy);
            let mut sum = 0.0;
            for v in 0..sy {
                for u in 0..sx {
                    sum += plane[(y + v).min(h - 1) * w + (x + u).min(w - 1)];
                }
            }
            *b = stored(sum / (sx * sy) as f32) - 128.0;
        }
        b
    }

    /// The block as the file's rounding steps leave it, in levels.
    fn rounded(&self, b: &Block) -> Block {
        // One level all over has one frequency only.
        if b.iter().all(|v| *v == b[0]) {
            let q = self.table[0] / N as f32;
            return [stored(whole(b[0] / q) * q + 128.0); N * N];
        }
        let mut f = turn(b, &WAVES);
        for (f, q) in f.iter_mut().zip(&self.table) {
            *f = whole(*f / q) * q;
        }
        turn(&f, &BACK).map(|v| stored(v + 128.0))
    }
}

/// `m · b · mᵀ`: the cosine transform of a block, or its inverse.
fn turn(b: &Block, m: &[[f32; N]; N]) -> Block {
    let mut half = [0.0f32; N * N];
    let mut out = [0.0f32; N * N];
    // Down the columns, a whole row at a time.
    for (row, half) in m.iter().zip(half.as_chunks_mut::<N>().0) {
        for (w, line) in row.iter().zip(b.as_chunks::<N>().0) {
            for (h, v) in half.iter_mut().zip(line) {
                *h += w * v;
            }
        }
    }
    // And across, likewise: every output row is a sum of rows of `mᵀ`.
    for (line, out) in half
        .as_chunks::<N>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<N>().0)
    {
        for (x, v) in line.iter().enumerate() {
            for (o, row) in out.iter_mut().zip(m) {
                *o += row[x] * v;
            }
        }
    }
    out
}
