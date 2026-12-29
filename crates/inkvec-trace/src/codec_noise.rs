//! How far off the colours may still be in a picture that was a JPEG.
//!
//! A JPEG cuts every channel into blocks and rounds each frequency of a block to a step from its
//! table, colour more coarsely than brightness and mostly at half the size. The marks this leaves
//! are taken out by drawing the picture and passing the drawing through the same codec (the
//! command line's `undo`). But where the picture and the drawing round to the same step, the file
//! says no more than that both are within it: the repaired picture has the drawing's own
//! mistakes there. So what the codec does to such a drawing is also how far the repaired picture
//! may be off, block by block and channel by channel.
//!
//! It matters most for an edge between two colours of the same brightness, yellow hair on a pale
//! face. Only the colour channels tell where that runs, and an outline there is known several
//! times worse than one from dark to light beside it.

/// Red, green and blue of one unit of brightness and of each of the two colours (JFIF 1.02, 1992).
const COLOUR: [[f64; 3]; 3] = [
    [1.0, 1.0, 1.0],
    [0.0, -0.344_136, 1.772],
    [1.402, -0.714_136, 0.0],
];

/// How many times as much the noise of a pixel counts as it would if its neighbours were off
/// independently of it. A rounded frequency is a wave over the whole block, and a colour sample
/// covers two pixels each way: along an outline three or four pixels in a row are off alike.
/// On 62 icons as JPEGs of quality 80 at 400 px the drawings came closest to the artists' with 4;
/// with 1 they had 6 % more coordinates, drawn after the noise, and with 16 corners were lost.
const ALIKE: f64 = 4.0;

/// How many times as much again the noise of the two colours counts where a border runs between two
/// fills: a JPEG keeps one colour sample for two pixels each way, so what is wrong with it runs on
/// twice as far as what is wrong with the brightness.
pub(crate) const BORDER: f64 = 2.0;

/// And where an outline is read from areas. There a row of pixels that are off alike looks like a
/// bump that all of them agree on, and it was drawn: teeth between two greens of
/// `synthetic/mosaic_grid6`. Of 1, 2, 4, 8 and 16 the outlines run closest to the artists' with 8
/// and 16, on the gate's 246 icons as JPEGs.
pub(crate) const OUTLINE: f64 = 8.0;

/// The variance of a picture's brightness and two colours, block by block.
#[derive(Clone, Debug, PartialEq)]
pub struct CodecNoise {
    width: usize,
    height: usize,
    /// Pixels per block of each channel, across and down.
    blocks: [(usize, usize); 3],
    /// Of every block of each channel, row by row, colours from 0 to 1.
    variance: [Vec<f32>; 3],
    /// See [`Self::for_a_draft`].
    pub(crate) draft: bool,
}

impl CodecNoise {
    /// From what the codec does to a drawing of a `width` x `height` picture: by how much it
    /// changes red, green and blue of every pixel, row by row, from 0 to 255. `blocks` is how many
    /// pixels a block covers of brightness and of the two colours, across and down.
    pub fn new(
        (width, height): (usize, usize),
        blocks: [(usize, usize); 3],
        change: &[[f32; 3]],
    ) -> Self {
        debug_assert_eq!(change.len(), width * height);
        let level = |[r, g, b]: [f32; 3]| {
            let y = 0.299 * r + 0.587 * g + 0.114 * b;
            [y, (b - y) / 1.772, (r - y) / 1.402].map(|v| v / 255.0)
        };
        let of: Vec<[f32; 3]> = change.iter().map(|c| level(*c)).collect();
        let variance = std::array::from_fn(|k| {
            let (w, h) = blocks[k];
            let across = width.div_ceil(w);
            let mut sum = vec![(0.0f32, 0u32); across * height.div_ceil(h)];
            for (i, v) in of.iter().enumerate() {
                let s = &mut sum[i / width / h * across + i % width / w];
                *s = (s.0 + v[k] * v[k], s.1 + 1);
            }
            sum.iter().map(|s| s.0 / s.1.max(1) as f32).collect()
        });
        Self {
            width,
            height,
            blocks,
            variance,
            draft: false,
        }
    }

    /// The same for a drawing that is only made to take the codec's marks out of the picture. It
    /// keeps closer to the pixels ([`BORDER`] and [`OUTLINE`] do not count): what a draft leaves
    /// out goes from the picture, too. The snowboarder's goggles, `noto-emoji/emoji_u1f3c2_1f3fd`,
    /// lost their pale frame that way.
    pub fn for_a_draft(self) -> Self {
        Self {
            draft: true,
            ..self
        }
    }

    /// The covariance of red, green, blue and opacity (which a JPEG has none of) in a pixel of the
    /// picture traced, which is `across` px wide: as wide as the JPEG, or with as many pixels
    /// more on either side. The noise of the two colours counts `colours` times,
    /// but in a draft.
    pub(crate) fn at(&self, across: usize, (x, y): (i64, i64), colours: f64) -> [[f64; 4]; 4] {
        let before = across.saturating_sub(self.width) as i64 / 2;
        let inside = |v: i64, n: usize| (v - before).clamp(0, n as i64 - 1) as usize;
        let (x, y) = (inside(x, self.width), inside(y, self.height));
        let mut out = [[0.0; 4]; 4];
        for (k, by) in COLOUR.iter().enumerate() {
            let (w, h) = self.blocks[k];
            let v = f64::from(self.variance[k][y / h * self.width.div_ceil(w) + x / w]);
            let times = if k == 0 || self.draft {
                ALIKE
            } else {
                ALIKE * colours
            };
            for (row, a) in out.iter_mut().zip(by) {
                for (o, b) in row.iter_mut().zip(by) {
                    *o += times * v * a * b;
                }
            }
        }
        out
    }
}

/// `v·m·v`.
pub(crate) fn along(m: &[[f64; 4]; 4], v: &[f64; 4]) -> f64 {
    let row = |r: &[f64; 4]| r.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
    m.iter().zip(v).map(|(r, a)| a * row(r)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture 32 px wide and 16 high whose left half is off by `c`.
    fn half(c: [f32; 3]) -> CodecNoise {
        let change: Vec<[f32; 3]> = (0..32 * 16)
            .map(|i| if i % 32 < 16 { c } else { [0.0; 3] })
            .collect();
        CodecNoise::new((32, 16), [(8, 8), (16, 16), (16, 16)], &change)
    }

    #[test]
    fn noise_stays_in_its_block_and_its_channel() {
        // How a brightness and a blue are read off red, green and blue.
        let bright = [0.299, 0.587, 0.114, 0.0];
        let blue = [-0.299 / 1.772, -0.587 / 1.772, 0.886 / 1.772, 0.0];
        let level = ALIKE / (255.0 * 255.0);
        for (change, off, still) in [
            ([1.0; 3], bright, blue),
            ([0.0, -0.344_136, 1.772], blue, bright),
        ] {
            let n = half(change);
            let v = along(&n.at(32, (5, 5), 1.0), &off);
            assert!((v - level).abs() < 1e-3 * level, "{v}");
            assert!(along(&n.at(32, (5, 5), 1.0), &still) < 1e-6 * level);
            assert!(along(&n.at(32, (20, 5), 1.0), &off) < 1e-6 * level);
        }
    }

    #[test]
    fn only_the_colours_are_doubted_more() {
        let along_bright =
            |n: &CodecNoise, c| along(&n.at(32, (5, 5), c), &[0.299, 0.587, 0.114, 0.0]);
        let along_blue =
            |n: &CodecNoise, c| along(&n.at(32, (5, 5), c), &[-0.169, -0.331, 0.5, 0.0]);
        let (grey, blue) = (half([1.0; 3]), half([0.0, -0.344_136, 1.772]));
        assert!((along_bright(&grey, OUTLINE) / along_bright(&grey, 1.0) - 1.0).abs() < 1e-6);
        assert!((along_blue(&blue, OUTLINE) / along_blue(&blue, 1.0) - OUTLINE).abs() < 1e-6);
    }

    #[test]
    fn a_picture_with_a_border_keeps_its_blocks() {
        let n = half([1.0; 3]);
        for (x, y) in [(0, 0), (15, 3), (16, 15), (31, 8)] {
            assert_eq!(n.at(32, (x, y), 1.0), n.at(36, (x + 2, y + 2), 1.0));
        }
        // The border is like the pixels beside it.
        assert_eq!(n.at(36, (0, 0), 1.0), n.at(32, (0, 0), 1.0));
        assert_eq!(n.at(36, (35, 19), 1.0), n.at(32, (31, 15), 1.0));
    }
}
