//! The page that shows between two shapes which only touch, taken out of the picture.
//!
//! A renderer paints one shape after the other. Where an edge that two of them share crosses a
//! pixel, the lower covers `1 − s` of it and the upper `s`, together all of it, but the renderer
//! does not know that they fit: the upper one covers `s` of what is *there*, page included. With
//! the lower colour `a`, the upper `b` and the page `g`,
//!
//! ```text
//! pixel = s·b + (1 − s)·((1 − s)·a + s·g) = s·b + (1 − s)²·a + s(1 − s)·g
//! ```
//!
//! and up to a quarter of it is page. (Renderers know this as conflation: T. Porter, T. Duff,
//! "Compositing digital images", SIGGRAPH 1984, doi:10.1145/800031.808606, section 4.) A picture that was
//! drawn larger and made smaller holds the average of such pixels, a few hundredths of page.
//!
//! Between two colours much alike that is not little. Read as a mix of the two, a pixel of the
//! artwork `synthetic/mosaic_grid6` with four hundredths of page has its edge as much as half a
//! pixel off, now to one side and now to the other, and 36 tiles of four corners came to 1,250
//! coordinates.
//!
//! The first term says how to undo it: the upper shape's share is right as it is, before averaging and
//! after, and **all of the page is the lower one's**. So `c·(a − g)` is added, `c` the
//! page's share of the pixel. What is left is a mix of `a` and `b` alone.
//!
//! It is done only where the picture proves it. For every two colours that touch, the pixels
//! between them that no mix of the two explains are counted, and nearly all have to be
//! explained by some page. A thin line that the artist drew between two shapes has a colour
//! of its own somewhere, or holds more of it than a renderer lets through.

use inkvec_trace::Rgba;
use std::collections::HashMap;

/// A colour, premultiplied, with its opacity. Renderers mix these in proportion.
type Ink = [f64; 4];

const LEVEL: f64 = 1.0 / 255.0;
/// A pixel is flat if none beside it differs by more: a flat colour, rounded.
const FLAT: f64 = 0.6 * LEVEL;
/// Two flat colours nearer than this are one.
const ONE: f64 = 1.5 * LEVEL;
/// Two inks have to differ by this much, or nothing about their edge can be read.
const APART: f64 = 6.0 * LEVEL;
/// A pixel further from every mix of two inks is none.
const OFF: f64 = 2.0 * LEVEL;
/// A pixel this near to a mix of the two and the page is one.
const FITS: f64 = 1.5 * LEVEL;
/// Most page there can be in a pixel (`s(1 − s)` is at most a quarter), with some room.
const MOST: f64 = 0.27;
/// What part of the pixels off the mix of two inks the page has to explain, and how many of
/// them there have to be, between these two and in the whole picture.
const PROOF: f64 = 0.95;
const FEW: usize = 4;
const ENOUGH: usize = 40;
/// What part of all pixels between two inks it has to show in: shapes were drawn side by side all
/// over the picture, or none was. A thin light line between two darks
/// (`noto-emoji/emoji_u1f9d1_1f3fe_200d_1f9bc_200d_27a1` at 128 px, its headrest) can be read as a white page.
const MOSTLY: f64 = 0.5;
/// How far from a mixed pixel its inks are looked for.
const AROUND: std::ops::RangeInclusive<usize> = 2..=4;

/// [`seal`] if `on`, and a line for the report, after those of `note`, if there was anything to take out.
pub(crate) fn sealed(mut img: Rgba, note: Option<String>, on: bool) -> (Rgba, Option<String>) {
    let n = if on { seal(&mut img) } else { 0 };
    if n == 0 {
        return (img, note);
    }
    let said = note.map_or_else(String::new, |n| n + "\n");
    let own = format!("  leak          took the page out of {n} pixels between shapes");
    (img, Some(said + &own))
}

/// Take the page out of `img`, if it shows between shapes; how many pixels that changed.
fn seal(img: &mut Rgba) -> usize {
    let pixels: Vec<Ink> = (img.data.as_chunks::<4>().0.iter())
        .map(|p| {
            let a = f64::from(p[3]);
            [0, 1, 2, 3].map(|k| if k == 3 { a } else { f64::from(p[k]) * a })
        })
        .collect();
    let picture = Picture::new(&pixels, (img.width, img.height));
    let pages = [[0.0; 4], [1.0; 4]].map(|page| picture.leaks(page));
    // One page lies under a picture.
    let Some(leaks) = (pages.into_iter())
        .filter(|l| l.proof >= ENOUGH && l.shows as f64 >= MOSTLY * l.of as f64)
        .max_by_key(|l| l.proof)
    else {
        return 0;
    };
    let mended = picture.mended(&leaks);
    for &(at, ink) in &mended {
        let a = ink[3];
        for (out, v) in img.data[4 * at..4 * at + 3].iter_mut().zip(ink) {
            *out = (v / a.max(LEVEL)) as f32;
        }
        img.data[4 * at + 3] = a as f32;
    }
    mended.len()
}

/// A picture as its flat inks and the pixels that mix them.
struct Picture<'a> {
    pixels: &'a [Ink],
    size: (usize, usize),
    inks: Vec<Ink>,
    /// Every pixel that is not flat, with the inks beside it if they are two or more.
    mixed: Vec<(usize, Vec<usize>)>,
}

/// Where the page shows.
struct Leaks {
    page: Ink,
    /// Per two inks that it shows between, what part of it the first one of them is to get.
    between: HashMap<(usize, usize), f64>,
    /// How many pixels say so.
    proof: usize,
    /// How many pixels lie between two inks that it shows between, and between any two.
    shows: usize,
    of: usize,
}

/// How two inks and the page make up a pixel: the second ink's part, the page's, and by how much
/// they miss it.
struct Mix {
    second: f64,
    page: f64,
    miss: f64,
}

impl<'a> Picture<'a> {
    fn new(pixels: &'a [Ink], (w, h): (usize, usize)) -> Self {
        let beside = |at: usize, r: usize| {
            let (x, y) = (at % w, at / w);
            let rows = y.saturating_sub(r)..(y + r + 1).min(h);
            rows.flat_map(move |j| {
                (x.saturating_sub(r)..(x + r + 1).min(w)).map(move |i| j * w + i)
            })
        };
        let flat: Vec<bool> = (0..w * h)
            .map(|at| beside(at, 1).all(|q| far(&pixels[at], &pixels[q]) <= FLAT))
            .collect();
        let mut inks: Vec<Ink> = Vec::new();
        let mut known: HashMap<[u8; 4], usize> = HashMap::new();
        let mut name = |ink: Ink| {
            let key = ink.map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8);
            *known.entry(key).or_insert_with(|| {
                inks.push(ink);
                inks.len() - 1
            })
        };
        let mut mixed = Vec::new();
        for at in (0..w * h).filter(|&at| !flat[at]) {
            let mut near: Vec<usize> = Vec::new();
            for r in AROUND {
                near.clear();
                for q in beside(at, r).filter(|&q| flat[q]) {
                    let ink = name(pixels[q]);
                    if !near.contains(&ink) {
                        near.push(ink);
                    }
                }
                if near.len() > 1 {
                    break;
                }
            }
            near.sort_unstable();
            mixed.push((at, near));
        }
        let mut out = Self {
            pixels,
            size: (w, h),
            inks,
            mixed,
        };
        out.join();
        out
    }

    /// Names inks that are one by one name: the same flat colour is a level apart at times.
    fn join(&mut self) {
        let one: Vec<usize> = (0..self.inks.len())
            .map(|i| {
                (0..i)
                    .find(|&j| far(&self.inks[i], &self.inks[j]) <= ONE)
                    .unwrap_or(i)
            })
            .collect();
        for (_, near) in &mut self.mixed {
            for i in &mut *near {
                *i = one[*i];
            }
            near.sort_unstable();
            near.dedup();
        }
    }

    /// The pixel `at` as a mix of two inks and `page`.
    fn unmix(&self, at: usize, (a, b): (usize, usize), page: &Ink) -> Mix {
        let (p, a, b) = (&self.pixels[at], &self.inks[a], &self.inks[b]);
        let (e, g, d) = (less(b, a), less(page, a), less(p, a));
        let (ee, eg, gg) = (dot(&e, &e), dot(&e, &g), dot(&g, &g));
        let det = ee * gg - eg * eg;
        // The three on one line: whatever the page would do, the inks do too.
        let (second, page) = if det <= 1e-6 * ee * gg {
            (dot(&e, &d) / ee, 0.0)
        } else {
            let (ed, gd) = (dot(&e, &d), dot(&g, &d));
            ((ed * gg - gd * eg) / det, (gd * ee - ed * eg) / det)
        };
        let is: Ink = std::array::from_fn(|k| a[k] + second * e[k] + page * g[k]);
        Mix {
            second,
            page,
            miss: far(p, &is),
        }
    }

    /// Between which inks `page` shows.
    fn leaks(&self, page: Ink) -> Leaks {
        let mut pairs: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        for (at, near) in &self.mixed {
            if let [a, b] = near[..] {
                pairs.entry((a, b)).or_default().push(*at);
            }
        }
        let mut out = Leaks {
            page,
            between: HashMap::new(),
            proof: 0,
            shows: 0,
            of: 0,
        };
        for (pair, at) in pairs {
            let (a, b) = (&self.inks[pair.0], &self.inks[pair.1]);
            let opaque = a[3].min(b[3]) >= 1.0 - LEVEL;
            if !opaque || far(a, b) < APART || far(a, &page) < APART || far(b, &page) < APART {
                continue;
            }
            out.of += at.len();
            let off: Vec<Mix> = (at.iter())
                .filter(|&&at| self.off(at, pair) > OFF)
                .map(|&at| self.unmix(at, pair, &page))
                .collect();
            let explained: Vec<&Mix> = (off.iter())
                .filter(|m| {
                    let first = 1.0 - m.second - m.page;
                    m.miss <= FITS && (0.0..=MOST).contains(&m.page) && first.min(m.second) >= -0.05
                })
                .collect();
            if explained.len() >= FEW && explained.len() as f64 >= PROOF * off.len() as f64 {
                out.proof += explained.len();
                out.shows += at.len();
                out.between.insert(pair, lower(&explained));
            }
        }
        out
    }

    /// How far a pixel is from the nearest mix of two inks.
    fn off(&self, at: usize, (a, b): (usize, usize)) -> f64 {
        let (p, a, b) = (&self.pixels[at], &self.inks[a], &self.inks[b]);
        let e = less(b, a);
        let s = (dot(&e, &less(p, a)) / dot(&e, &e)).clamp(0.0, 1.0);
        far(p, &std::array::from_fn(|k| a[k] + s * e[k]))
    }

    /// Every pixel that the page shows in, without it.
    fn mended(&self, leaks: &Leaks) -> Vec<(usize, Ink)> {
        let page = &leaks.page;
        let mut shows: HashMap<usize, f64> = HashMap::new();
        let mut out = Vec::new();
        for (at, near) in &self.mixed {
            let [a, b] = near[..] else { continue };
            let Some(first) = leaks.between.get(&(a, b)) else {
                continue;
            };
            let mix = self.unmix(*at, (a, b), page);
            let c = mix.page.clamp(0.0, MOST);
            shows.insert(*at, c);
            let s = (mix.second + (1.0 - first) * c).clamp(0.0, 1.0);
            let (a, b) = (&self.inks[a], &self.inks[b]);
            out.push((*at, std::array::from_fn(|k| a[k] + s * (b[k] - a[k]))));
        }
        // Where three shapes meet, a mix of them and the page can be told in too many ways. It
        // shows there as it does beside, and is taken out of all of them alike.
        let (w, h) = self.size;
        for (at, near) in &self.mixed {
            let leaky = |(i, a): (usize, &usize)| {
                (near[i + 1..].iter()).any(|b| leaks.between.contains_key(&(*a, *b)))
            };
            if near.len() < 3 || !near.iter().enumerate().any(leaky) {
                continue;
            }
            let (x, y) = (at % w, at / w);
            let beside: Vec<f64> = (y.saturating_sub(2)..(y + 3).min(h))
                .flat_map(|j| (x.saturating_sub(2)..(x + 3).min(w)).map(move |i| j * w + i))
                .filter_map(|q| shows.get(&q).copied())
                .collect();
            if beside.is_empty() {
                continue;
            }
            let c = beside.iter().sum::<f64>() / beside.len() as f64;
            let p = &self.pixels[*at];
            let is = std::array::from_fn(|k| ((p[k] - c * page[k]) / (1.0 - c)).clamp(0.0, 1.0));
            out.push((*at, is));
        }
        out
    }
}

/// What part of the page the first of two inks is to get: all of it if it is the lower one, none
/// if it is the upper. If the picture was drawn at its own size the pixels tell, because the lower
/// one holds `(1 − s)²` where the upper holds `s`. If not they are averages of such, and it is
/// halved, which is off by a fiftieth of a pixel.
fn lower(mixes: &[&Mix]) -> f64 {
    let miss = |under: fn(&Mix) -> (f64, f64)| {
        let all = mixes.iter().map(|m| {
            let (low, up) = under(m);
            (low - (1.0 - up).powi(2)).abs()
        });
        all.sum::<f64>() / mixes.len() as f64
    };
    let first = miss(|m| (1.0 - m.second - m.page, m.second));
    let second = miss(|m| (m.second, 1.0 - m.second - m.page));
    if first.min(second) > 0.02 {
        0.5
    } else if first < second {
        1.0
    } else {
        0.0
    }
}

fn less(a: &Ink, b: &Ink) -> Ink {
    std::array::from_fn(|k| a[k] - b[k])
}

fn dot(a: &Ink, b: &Ink) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The most two colours differ by in one of their four numbers.
fn far(a: &Ink, b: &Ink) -> f64 {
    less(a, b).iter().fold(0.0, |m, d| d.abs().max(m))
}

#[cfg(test)]
mod tests;
