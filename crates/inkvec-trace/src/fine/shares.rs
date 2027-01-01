//! How much of each ink every pixel holds.
//!
//! A pixel that an edge crosses, or that a hair-thin gap runs through, shows a mixture:
//! `Σ share · colour`, premultiplied, with the shares adding up to one. Most mixtures are of
//! two inks and a few of three, so each pixel is read as the cheapest mixture of at most
//! three that explains its colour: half the squared misfit in noise units, plus a price for
//! every further ink.
//!
//! Which inks may be in a pixel is found from the plain cases outwards. First the pixels
//! that show their own label's ink and nothing else ([`Reading::pure`]); then runs of one
//! equal colour that is nobody's ink, which are inks the palette has missed
//! ([`Reading::solids`]); then the mixtures of the inks around a pixel ([`Reading::near`]).
//! That explains most pictures. Where it does not, inks spread on from pixel to pixel
//! ([`Reading::grow`]), which follows a gap between two fingers into its narrow end; and a
//! spot that no neighbour explains gets one of the picture's other inks, or one of its own,
//! if that is worth its price ([`Reading::births`]).
//!
//! Every step reads the state the step before left and writes afterwards, so the order of
//! the pixels does not matter, and a symmetric picture is read symmetrically.
//!
//! Inspired by: the linear mixing model and its selection of endmembers per pixel in remote
//! sensing (D. A. Roberts et al., "Mapping chaparral in the Santa Monica Mountains using
//! multiple endmember spectral mixture models", Remote Sensing of Environment 65(3), 1998,
//! 267–279): there, too, a pixel is a mixture of a few of many known spectra, two or three
//! at a time, and more are taken only where fewer fail. Here the noise is known, so the
//! number is chosen by description length, and the candidates come from the neighbours.

use crate::gradient::FillModel;
use crate::symmetry::Mirror;
use rayon::prelude::*;
use std::collections::HashMap;

/// Premultiplied red, green, blue and opacity, in 8-bit levels.
pub(super) type Colour = [f64; 4];

/// The most inks one pixel mixes.
pub(super) const MOST: usize = 3;
/// The most inks tried in one pixel.
const TRIED: usize = 7;
/// The price of one more ink in a pixel, in nats.
const FEW: f64 = 4.0;
/// Shares below this are noise in the pixel's last digit.
const LEAST: f64 = 0.03;
/// A pixel is explained when its misfit costs no more than this, in nats.
const EXPLAINED: f64 = 6.0;
/// Root mean square misfit, in levels, from which an unexplained pixel may ask for a new ink.
const VISIBLE: f64 = 5.0;
/// The price of a new ink, in nats.
const NEW_INK: f64 = 20.0;
/// The price of one of the picture's own inks where it was not seen, in nats.
const OWN_INK: f64 = 6.0;
/// The price of an ink that no pixel next to this one shows by itself, in nats.
const FROM_AFAR: f64 = 3.0;
/// A share that counts as the ink being there.
const PRESENT: f64 = 0.08;
/// The most new inks a picture may get.
pub(super) const MOST_NEW: usize = 16;
/// Pixels this close, in levels, show the same colour.
const SAME: f64 = 1.0;
/// A colour this close to an ink, in levels, is that ink.
const APART: f64 = 8.0;
/// How far a shading may stray from the fill it was given, in levels.
const SHADE: f64 = 20.0;
/// How far a pixel of a fading colour may be from the middle of the two beside it, twice, in levels:
/// what rounding does to three pixels, and a little for the curve of the shading. 1.5 and 5 give the
/// same shapes.
const BEND: f64 = 3.0;
/// Pixels a gradient's correction looks around itself.
const REACH: isize = 5;
/// The share of a pixel that must have been lost to the labels for the picture to be read
/// again.
const LOST: f64 = 0.15;
/// Shares that differ by no more than this are the same on both sides of a mirror.
const ALIKE: f64 = 0.25;
/// Pixels a thread takes at a time.
const JOB: usize = 256;

/// One ink: the paint of one or more faces.
pub(super) enum Ink<'a> {
    /// One colour everywhere.
    Flat(Colour),
    /// A gradient as it shows over white, and its opacity: the same everywhere, or a fade.
    Ramp(&'a FillModel, Opacity<'a>),
}

/// How opaque a gradient is.
pub(super) enum Opacity<'a> {
    Even(f32),
    Fade(&'a FillModel),
}

/// A colour over white, premultiplied, in levels.
pub(super) fn over_white(c: [f32; 3], alpha: f32) -> Colour {
    let level = |v: f32| (f64::from(v) - (1.0 - f64::from(alpha))) * 255.0;
    [
        level(c[0]),
        level(c[1]),
        level(c[2]),
        f64::from(alpha) * 255.0,
    ]
}

impl Ink<'_> {
    /// Its colour at a point.
    fn at(&self, x: f64, y: f64) -> Colour {
        match self {
            Self::Flat(c) => *c,
            Self::Ramp(model, alpha) => {
                let a = match alpha {
                    Opacity::Even(a) => *a,
                    Opacity::Fade(m) => m.color_at(x, y)[0].clamp(0.0, 1.0),
                };
                over_white(model.color_at(x, y), a)
            }
        }
    }

    /// A pixel's noise in it, in levels: a gradient's fit is looser than a flat colour's.
    fn noise(&self) -> f64 {
        match self {
            Self::Flat(_) => 1.0,
            Self::Ramp(..) => 1.5,
        }
    }
}

/// The inks of one pixel and how much of each it holds.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Mix {
    pub(super) n: usize,
    pub(super) ink: [u16; MOST],
    pub(super) share: [f64; MOST],
}

impl Mix {
    fn pure(ink: u16) -> Self {
        Self {
            n: 1,
            ink: [ink, 0, 0],
            share: [1.0, 0.0, 0.0],
        }
    }

    /// The inks and their shares.
    fn parts(&self) -> impl Iterator<Item = (u16, f64)> + '_ {
        (0..self.n).map(|i| (self.ink[i], self.share[i]))
    }

    /// How much of `ink` the pixel holds.
    pub(super) fn of(&self, ink: u16) -> f64 {
        self.parts().find(|p| p.0 == ink).map_or(0.0, |p| p.1)
    }

    /// Without the shares too small to mean anything.
    fn tidy(self) -> Self {
        let mut out = Self::default();
        let sum: f64 = self.parts().map(|p| p.1).filter(|&s| s >= LEAST).sum();
        for (ink, share) in self.parts().filter(|p| p.1 >= LEAST) {
            out.ink[out.n] = ink;
            out.share[out.n] = share / sum;
            out.n += 1;
        }
        out
    }
}

/// An ink at one pixel: its number, its colour there and its noise.
type Here = (u16, Colour, f64);

/// A mixture that was tried: what it costs, in nats, and what it leaves unexplained, in
/// levels.
#[derive(Clone, Copy)]
struct Tried {
    cost: f64,
    mix: Mix,
    rms: f64,
}

fn dot(a: Colour, b: Colour) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn less(a: Colour, b: Colour) -> Colour {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

/// The largest difference in any channel.
fn far(c: Colour) -> f64 {
    c.iter().fold(0.0, |m, v| v.abs().max(m))
}

impl Tried {
    /// Take the mixture `v` of the inks `which` if it is one and cheaper than this.
    fn offer<const M: usize>(&mut self, p: Colour, which: [&Here; M], mut v: [f64; M]) {
        if v.iter().any(|&t| t < -0.02) {
            return;
        }
        let sum: f64 = v.iter().map(|t| t.max(0.0)).sum();
        let (mut e, mut noise) = (p, 0.0f64);
        for (t, ink) in v.iter_mut().zip(which) {
            *t = t.max(0.0) / sum;
            for (e, c) in e.iter_mut().zip(ink.1) {
                *e -= *t * c;
            }
            noise = noise.max(ink.2);
        }
        let e2 = dot(e, e);
        let cost = e2 / (2.0 * noise * noise) + FEW * (M - 1) as f64;
        if cost < self.cost {
            let mut mix = Mix {
                n: M,
                ..Mix::default()
            };
            for (i, (t, ink)) in v.iter().zip(which).enumerate() {
                mix.ink[i] = ink.0;
                mix.share[i] = *t;
            }
            *self = Self {
                cost,
                mix,
                rms: (e2 / 4.0).sqrt(),
            };
        }
    }

    /// The cheapest mixture of at most [`MOST`] of the inks `a` for the colour `p`: the
    /// least-squares shares of every ink, pair and triple, fewer first, and more only where
    /// they can still save something.
    fn best(p: Colour, a: &[Here]) -> Self {
        let mut best = Self {
            cost: f64::INFINITY,
            mix: Mix::default(),
            rms: 0.0,
        };
        for i in a {
            best.offer(p, [i], [1.0]);
        }
        if best.cost <= FEW + 0.5 {
            return best;
        }
        for (n, i) in a.iter().enumerate() {
            for j in &a[n + 1..] {
                let x = less(i.1, j.1);
                let xx = dot(x, x);
                if xx >= 16.0 {
                    let t = dot(x, less(p, j.1)) / xx;
                    best.offer(p, [i, j], [t, 1.0 - t]);
                }
            }
        }
        if best.cost <= 2.0 * FEW + 0.5 {
            return best;
        }
        for (n, i) in a.iter().enumerate() {
            for (m, j) in a.iter().enumerate().skip(n + 1) {
                for k in &a[m + 1..] {
                    let (x, y, q) = (less(i.1, k.1), less(j.1, k.1), less(p, k.1));
                    let (xx, xy, yy) = (dot(x, x), dot(x, y), dot(y, y));
                    let det = xx * yy - xy * xy;
                    if det >= 4096.0 {
                        let (xq, yq) = (dot(x, q), dot(y, q));
                        let s = (yy * xq - xy * yq) / det;
                        let t = (xx * yq - xy * xq) / det;
                        best.offer(p, [i, j, k], [s, t, 1.0 - s - t]);
                    }
                }
            }
        }
        best
    }

    /// Whether the misfit alone is what noise makes.
    fn explains(&self) -> bool {
        self.cost - FEW * (self.mix.n.max(1) - 1) as f64 <= EXPLAINED
    }
}

/// The picture read as mixtures of inks.
pub(super) struct Reading<'a> {
    w: usize,
    h: usize,
    pixels: &'a [[f32; 4]],
    /// The ink of every pixel's label.
    own: Vec<u16>,
    /// The picture's inks, and after them the ones found here, which are flat.
    pub(super) inks: Vec<Ink<'a>>,
    /// How many of them the picture had.
    pub(super) known: usize,
    pub(super) mix: Vec<Mix>,
    /// What the clean pixels inside a gradient read beyond its fill; empty without gradients.
    beyond: Vec<Option<[f32; 4]>>,
    rms: Vec<f64>,
    cost: Vec<f64>,
    done: Vec<bool>,
}

impl<'a> Reading<'a> {
    /// Read every pixel. `inks[own[p]]` is the paint the label map gives pixel `p`, and
    /// `small` the pixels of its small faces. `None` when the labels tell all there is: no
    /// pixel has lost a visible share of itself to them.
    pub(super) fn new(
        (w, h): (usize, usize),
        pixels: &'a [[f32; 4]],
        own: Vec<u16>,
        inks: Vec<Ink<'a>>,
        small: &[Vec<usize>],
    ) -> Option<Self> {
        let n = w * h;
        let mut r = Self {
            w,
            h,
            pixels,
            own,
            known: inks.len(),
            inks,
            mix: vec![Mix::default(); n],
            beyond: Vec::new(),
            rms: vec![0.0; n],
            cost: vec![f64::INFINITY; n],
            done: vec![false; n],
        };
        r.pure();
        r.accidents(small);
        r.solids();
        r.even();
        r.near();
        let open: Vec<usize> = (0..n).filter(|&p| !r.done[p]).collect();
        if open.is_empty() && r.inks.len() == r.known {
            return None;
        }
        r.grow(&open);
        r.births();
        r.leftovers();
        r.has_lost().then_some(r)
    }

    pub(super) fn pixel(&self, p: usize) -> Colour {
        self.pixels[p].map(f64::from)
    }

    /// The fill of ink `k` at pixel `p`.
    fn paint(&self, k: u16, p: usize) -> Colour {
        self.inks[k as usize].at((p % self.w) as f64, (p / self.w) as f64)
    }

    /// The colour of ink `k` at pixel `p`: its fill, a gradient's corrected by what its own
    /// clean pixels around read.
    pub(super) fn colour(&self, k: u16, p: usize) -> Colour {
        let mut c = self.paint(k, p);
        if self.beyond.is_empty() || matches!(self.inks[k as usize], Ink::Flat(_)) {
            return c;
        }
        let (x, y) = ((p % self.w) as isize, (p / self.w) as isize);
        // A little weight on the fill itself, so that a far pixel does not speak for this one.
        let (mut sum, mut e) = (0.004, [0.0; 4]);
        for v in (y - REACH).max(0)..=(y + REACH).min(self.h as isize - 1) {
            for u in (x - REACH).max(0)..=(x + REACH).min(self.w as isize - 1) {
                let q = v as usize * self.w + u as usize;
                if self.own[q] != k {
                    continue;
                }
                if let Some(b) = self.beyond[q] {
                    let near = BELL[(v - y).unsigned_abs()] * BELL[(u - x).unsigned_abs()];
                    sum += near;
                    for (e, b) in e.iter_mut().zip(b) {
                        *e += near * f64::from(b);
                    }
                }
            }
        }
        for (c, e) in c.iter_mut().zip(e) {
            *c += e / sum;
        }
        c
    }

    /// The ink `k` at `p`, ready to be mixed.
    fn here(&self, k: u16, p: usize) -> Here {
        (k, self.colour(k, p), self.inks[k as usize].noise())
    }

    /// The pixels that hold their own label's ink and nothing else.
    fn pure(&mut self) {
        let (w, h, own) = (self.w, self.h, &self.own);
        let inside = |p: usize| {
            let (x, y, k) = (p % w, p / w, own[p]);
            (x == 0 || own[p - 1] == k)
                && (x + 1 == w || own[p + 1] == k)
                && (y == 0 || own[p - w] == k)
                && (y + 1 == h || own[p + w] == k)
        };
        let ramp = |p: usize| matches!(self.inks[own[p] as usize], Ink::Ramp(..));
        if self.inks.iter().any(|i| matches!(i, Ink::Ramp(..))) {
            let miss: Vec<Option<[f32; 4]>> = (0..w * h)
                .into_par_iter()
                .with_min_len(JOB)
                .map(|p| {
                    let clean = ramp(p) && inside(p);
                    clean.then(|| less(self.pixel(p), self.paint(own[p], p)).map(|v| v as f32))
                })
                .collect();
            // How far a clean pixel of each gradient may read from its fill.
            let mut read: Vec<Vec<f64>> = vec![Vec::new(); self.inks.len()];
            for (m, &k) in miss.iter().zip(own) {
                if let Some(m) = m {
                    read[k as usize].push(far(m.map(f64::from)));
                }
            }
            let reach: Vec<f64> = (read.iter_mut())
                .map(|r| {
                    let half = r.len() / 2;
                    let median =
                        (!r.is_empty()).then(|| *r.select_nth_unstable_by(half, f64::total_cmp).1);
                    (4.0 * median.unwrap_or(0.0)).max(6.0)
                })
                .collect();
            self.beyond = (miss.into_iter().zip(&self.own))
                .map(|(m, &k)| m.filter(|m| far(m.map(f64::from)) < reach[k as usize]))
                .collect();
        }
        let read: Vec<f64> = (0..w * h)
            .into_par_iter()
            .with_min_len(JOB)
            .map(|p| {
                let (k, noise) = (own[p], self.inks[own[p] as usize].noise());
                let mut e = less(self.pixel(p), self.paint(k, p));
                if far(e) > noise && ramp(p) {
                    e = less(self.pixel(p), self.colour(k, p));
                }
                let off = far(e);
                if off <= noise || (off <= 2.5 * noise && inside(p)) {
                    return -1.0;
                }
                (dot(e, e) / 4.0).sqrt()
            })
            .collect();
        for (p, rms) in read.into_iter().enumerate() {
            if rms < 0.0 {
                self.mix[p] = Mix::pure(own[p]);
                self.cost[p] = 0.0;
                self.done[p] = true;
            } else {
                self.rms[p] = rms;
            }
        }
    }

    /// Give up the small faces that are only what mixtures of the inks around them look like:
    /// where that explains all their pixels for less than the price of an ink, they are no
    /// shapes. Another small face does not count: along a slanted edge they stand corner to
    /// corner, and each would vouch for the next.
    fn accidents(&mut self, small: &[Vec<usize>]) {
        let mut dot = vec![false; self.own.len()];
        for &p in small.iter().flatten() {
            dot[p] = true;
        }
        let given_up: Vec<(usize, u16)> = (small.par_iter())
            .filter_map(|face| {
                let mut left = NEW_INK;
                let mut main = Vec::with_capacity(face.len());
                for &p in face {
                    let mut c: Vec<u16> = (self.around(p))
                        .filter(|&q| !dot[q])
                        .map(|q| self.own[q])
                        .collect();
                    c.sort_unstable();
                    c.dedup();
                    let a: Vec<Here> = c.iter().take(TRIED).map(|&k| self.here(k, p)).collect();
                    let t = Tried::best(self.pixel(p), &a);
                    left -= t.cost;
                    if !t.explains() || left < 0.0 {
                        return None;
                    }
                    let most = t
                        .mix
                        .parts()
                        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
                    main.push((p, most?.0));
                }
                Some(main)
            })
            .flatten()
            .collect();
        for (p, k) in given_up {
            self.own[p] = k;
            self.mix[p] = Mix::default();
            self.cost[p] = f64::INFINITY;
            self.done[p] = false;
        }
    }

    /// The pixels around `p`, itself included.
    pub(super) fn around(&self, p: usize) -> impl Iterator<Item = usize> + use<> {
        let (w, h) = (self.w, self.h);
        let (x, y) = (p % w, p / w);
        (y.saturating_sub(1)..(y + 2).min(h))
            .flat_map(move |v| (x.saturating_sub(1)..(x + 2).min(w)).map(move |u| v * w + u))
    }

    /// Whether a pixel next to `p` holds ink `k` and nothing else.
    fn seen_by(&self, k: u16, p: usize) -> bool {
        (self.around(p)).any(|q| self.mix[q].n == 1 && self.mix[q].ink[0] == k)
    }

    /// The best mixture of the inks `c` at `p`, tidied, and what it costs there: more where
    /// it needs an ink that no pixel next to it shows by itself.
    fn try_inks(&self, p: usize, c: &[u16]) -> (Tried, f64) {
        let a: Vec<Here> = c.iter().take(TRIED).map(|&k| self.here(k, p)).collect();
        let mut t = Tried::best(self.pixel(p), &a);
        t.mix = t.mix.tidy();
        let from_afar = t.mix.parts().filter(|i| !self.seen_by(i.0, p)).count();
        (t, t.cost + FROM_AFAR * from_afar as f64)
    }

    /// Try every pixel of `open` with the inks `which` names for it, all from the same state.
    fn try_each(
        &self,
        open: &[usize],
        which: impl Fn(usize) -> Vec<u16> + Sync,
    ) -> Vec<(usize, Tried, f64)> {
        (open.par_iter().with_min_len(JOB))
            .filter_map(|&p| {
                let c = which(p);
                (!c.is_empty()).then(|| {
                    let (t, cost) = self.try_inks(p, &c);
                    (p, t, cost)
                })
            })
            .collect()
    }

    /// Take a mixture; a pixel that is still not explained holds nothing for its neighbours.
    fn put(&mut self, p: usize, t: &Tried, cost: f64) {
        self.cost[p] = cost;
        self.rms[p] = t.rms;
        self.done[p] = t.explains();
        self.mix[p] = if self.done[p] { t.mix } else { Mix::default() };
    }

    /// The inks that the label map has around `p`, the most frequent first, and those of its
    /// neighbours that hold one ink only.
    fn labelled(&self, p: usize) -> Vec<u16> {
        let mut c: Vec<(u16, usize)> = Vec::with_capacity(9);
        for q in self.around(p) {
            match c.iter_mut().find(|e| e.0 == self.own[q]) {
                Some(e) => e.1 += 1,
                None => c.push((self.own[q], 1)),
            }
        }
        c.sort_by_key(|e| (std::cmp::Reverse(e.1), e.0));
        let mut c: Vec<u16> = c.iter().map(|e| e.0).collect();
        let known = c.len();
        for q in self.around(p) {
            let m = &self.mix[q];
            if m.n == 1 && !c.contains(&m.ink[0]) {
                c.push(m.ink[0]);
            }
        }
        c[known..].sort_unstable();
        c
    }

    /// First, only the inks that are around the pixel.
    fn near(&mut self) {
        let open: Vec<usize> = (0..self.w * self.h).filter(|&p| !self.done[p]).collect();
        for (p, t, cost) in self.try_each(&open, |p| self.labelled(p)) {
            self.put(p, &t, cost);
            if !self.done[p] {
                self.cost[p] = f64::INFINITY;
            }
        }
    }

    /// The groups of pixels, corners included, that `open` marks and `joined` joins.
    fn groups(
        &self,
        open: impl Fn(usize) -> bool,
        joined: impl Fn(usize, usize) -> bool,
    ) -> Vec<Vec<usize>> {
        let mut seen: Vec<bool> = (0..self.w * self.h).map(|p| !open(p)).collect();
        let mut out = Vec::new();
        for s in 0..seen.len() {
            if std::mem::replace(&mut seen[s], true) {
                continue;
            }
            let (mut group, mut i) = (vec![s], 0);
            while i < group.len() {
                for q in self.around(group[i]) {
                    if !seen[q] && joined(group[i], q) {
                        seen[q] = true;
                        group.push(q);
                    }
                }
                i += 1;
            }
            out.push(group);
        }
        out
    }

    /// Inks that the palette has not told apart. Pixel after pixel of one and the same colour
    /// along a bend is no accident of coverage: it is an ink, unless it is a plain edge
    /// between two inks that both show beside it.
    fn solids(&mut self) {
        let same = |a: usize, b: usize| far(less(self.pixel(a), self.pixel(b))) <= SAME;
        let mut runs = self.groups(|p| !self.done[p], same);
        runs.retain(|r| r.len() >= 4);
        runs.sort_by_key(|r| (std::cmp::Reverse(r.len()), r[0]));
        for run in runs {
            if self.inks.len() == self.known + MOST_NEW {
                break;
            }
            let Some(own) = self.solid(&run) else {
                continue;
            };
            let found = (self.known..self.inks.len()).find(|&k| match self.inks[k] {
                Ink::Flat(c) => far(less(c, own)) <= 2.0 * SAME,
                Ink::Ramp(..) => false,
            });
            let k = found.unwrap_or_else(|| {
                self.inks.push(Ink::Flat(own));
                self.inks.len() - 1
            });
            for &p in &run {
                self.mix[p] = Mix::pure(k as u16);
                self.cost[p] = FROM_AFAR;
                self.done[p] = true;
                self.rms[p] = 0.0;
            }
        }
    }

    /// Pixels that are off their label's ink but no more so than those around them hold that
    /// ink alone: what is off is the fill, and no edge runs there.
    ///
    /// Say a pixel holds a share `t` of its lesser ink because an edge or a strip thinner than a
    /// pixel runs through it. Beside an edge one side is all of one ink and the other all of the
    /// other, and beside a strip there is none of it, so some pixel next to this one shows a share
    /// that differs by `t` or more. Inside a shading, or an area whose colour the palette has a
    /// little wrong, they all look alike. Read as mixtures those would be laid out as crumbs that
    /// average to the right colour, which is dithering. Three quarters of `t` are asked, for the noise.
    ///
    /// A shading fades out, and where it does the pixels beside one are off by as much as the
    /// pixel itself. So it goes on from pixel to pixel of a label for as long as it gets no
    /// stronger. What is off by more than [`SHADE`] is no slip of a fill, unless it [fades](Self::fades).
    fn even(&mut self) {
        let off: Vec<f64> = (0..self.w * self.h)
            .into_par_iter()
            .with_min_len(JOB)
            .map(|p| match self.done[p] {
                true => 0.0,
                false => far(less(self.pixel(p), self.colour(self.own[p], p))),
            })
            .collect();
        let flat = |p: usize| {
            (off[p] < SHADE || self.fades(p))
                && (self.around(p)).all(|q| far(less(self.pixel(q), self.pixel(p))) < 0.75 * off[p])
        };
        let mut found: Vec<usize> = (0..self.w * self.h)
            .into_par_iter()
            .with_min_len(JOB)
            .filter(|&p| !self.done[p] && flat(p))
            .collect();
        for &p in &found {
            self.done[p] = true;
        }
        let mut i = 0;
        while let Some(&p) = found.get(i) {
            for q in self.around(p) {
                if !self.done[q] && self.own[q] == self.own[p] && off[q] <= off[p] + SAME {
                    self.done[q] = true;
                    found.push(q);
                }
            }
            i += 1;
        }
        for p in found {
            self.mix[p] = Mix::pure(self.own[p]);
            self.cost[p] = 0.0;
            self.rms[p] = 0.0;
        }
    }

    /// Whether the colour changes at `p` as it does in a shading: from pixel to pixel by as much as
    /// before. An edge does all of its change in the one pixel it crosses.
    fn fades(&self, p: usize) -> bool {
        let (x, y, w) = (p % self.w, p / self.w, self.w);
        if x == 0 || y == 0 || x + 1 == w || y + 1 == self.h {
            return false;
        }
        let mut steep = 0.0f64;
        for d in [1, w - 1, w, w + 1] {
            let (a, b, m) = (self.pixel(p - d), self.pixel(p + d), self.pixel(p));
            if far(std::array::from_fn(|c| a[c] + b[c] - 2.0 * m[c])) > BEND {
                return false;
            }
            steep = steep.max(far(less(a, b)));
        }
        steep > 2.0 * SAME
    }

    /// The colour of a run of equal pixels, if it is an ink of its own.
    fn solid(&self, run: &[usize]) -> Option<Colour> {
        // Three equal pixels in an L: a straight edge covers no three such pixels alike, at
        // whatever angle, and neither does a thin straight line.
        let mut count: HashMap<(usize, usize), usize> = HashMap::new();
        for &p in run {
            let (x, y) = (p % self.w, p / self.w);
            for corner in [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)] {
                *count.entry(corner).or_default() += 1;
            }
        }
        let block = count.values().any(|&n| n == 4);
        if !block && count.values().filter(|&&n| n == 3).count() < 2 {
            return None;
        }
        let own: Colour = std::array::from_fn(|c| {
            let mut v: Vec<f64> = run.iter().map(|&p| self.pixel(p)[c]).collect();
            let half = v.len() / 2;
            *v.select_nth_unstable_by(half, f64::total_cmp).1
        });
        let mut plain = 0;
        for &p in run {
            let mut c: Vec<u16> = Vec::with_capacity(9);
            for q in self.around(p) {
                let m = &self.mix[q];
                let k = if m.n == 1 { m.ink[0] } else { self.own[q] };
                if !c.contains(&k) {
                    c.push(k);
                }
            }
            if (c.iter()).any(|&k| far(less(own, self.colour(k, p))) < APART) {
                return None;
            }
            let (t, _) = self.try_inks(p, &c);
            let shown = t.mix.parts().all(|i| i.1 < 0.1 || self.seen_by(i.0, p));
            plain += usize::from(t.explains() && shown);
        }
        (block || 2 * plain <= run.len()).then_some(own)
    }

    /// The inks that pixel `p` may hold: those of the label map around it and those its
    /// neighbours were found to hold, the most plentiful first.
    fn candidates(&self, p: usize) -> Vec<u16> {
        let mut c: Vec<(u16, f64, bool)> = Vec::with_capacity(9);
        for q in self.around(p) {
            let k = self.own[q];
            if !c.iter().any(|e| e.0 == k) {
                c.push((k, 0.0, true));
            }
        }
        for q in self.around(p) {
            for (ink, share) in self.mix[q].parts() {
                match c.iter_mut().find(|e| e.0 == ink) {
                    Some(e) => {
                        e.1 += share;
                        e.2 |= share > PRESENT;
                    }
                    None => c.push((ink, share, share > PRESENT)),
                }
            }
        }
        c.retain(|e| e.2);
        c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        c.iter().map(|e| e.0).collect()
    }

    /// Let inks spread between the pixels `open` until nothing gets cheaper.
    fn grow(&mut self, open: &[usize]) {
        // What each pixel was last tried with: the same inks again are no news.
        let mut tried: HashMap<usize, Vec<u16>> = HashMap::new();
        for _ in 0..40 {
            let news: Vec<(usize, Vec<u16>)> = (open.par_iter().with_min_len(JOB))
                .filter_map(|&p| {
                    let mut c = self.candidates(p);
                    c.sort_unstable();
                    (!c.is_empty() && tried.get(&p) != Some(&c)).then_some((p, c))
                })
                .collect();
            let which: Vec<usize> = news.iter().map(|n| n.0).collect();
            tried.extend(news);
            let mut better = self.try_each(&which, |p| self.candidates(p));
            better.retain(|(p, _, cost)| *cost < self.cost[*p] - 1e-6);
            if better.is_empty() {
                break;
            }
            for (p, t, cost) in better {
                self.put(p, &t, cost);
            }
        }
    }

    /// Give the worst spots an ink of their own where that is worth its price, or let the
    /// inks around them in.
    fn births(&mut self) {
        for _ in 0..MOST_NEW {
            // Spots of pixels that nothing explains and that a person would see.
            let open = |p: usize| !self.done[p] && self.rms[p] > VISIBLE;
            let weight = |s: &[usize]| s.iter().map(|&p| self.rms[p] * self.rms[p]).sum::<f64>();
            let worst = (self.groups(open, |_, _| true).into_iter())
                .filter(|s| s.len() > 1)
                .map(|s| (weight(&s), s))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            let Some((_, spot)) = worst.filter(|s| s.0 > 4.0 * VISIBLE * VISIBLE) else {
                break;
            };
            let names = self.inks_for(&spot);
            // Let them in: a trace of each in every pixel of the spot, then as before.
            for &p in &spot {
                self.mix[p] = Mix::default();
                self.cost[p] = f64::INFINITY;
            }
            let first = self.try_each(&spot, |p| {
                let others = self.candidates(p);
                let others = others.into_iter().filter(|k| !names.contains(k));
                names.iter().copied().chain(others).collect()
            });
            for (p, t, cost) in first {
                self.put(p, &t, cost);
            }
            self.grow(&spot);
            for &p in &spot {
                if !self.done[p] {
                    // Once is enough.
                    self.rms[p] = self.rms[p].min(VISIBLE);
                }
            }
        }
    }

    /// What explains a spot best, each at its price: the inks around it, one more of the
    /// picture's own, or a new one, which joins the inks.
    fn inks_for(&mut self, spot: &[usize]) -> Vec<u16> {
        let mut near: Vec<u16> = Vec::new();
        for q in spot.iter().flat_map(|&p| self.around(p)) {
            let label = (!spot.contains(&q)).then_some(self.own[q]);
            for k in label.into_iter().chain(self.mix[q].parts().map(|i| i.0)) {
                if !near.contains(&k) {
                    near.push(k);
                }
            }
        }
        near.sort_unstable();
        near.truncate(8);
        let worst = *(spot.iter())
            .max_by(|&&a, &&b| self.rms[a].total_cmp(&self.rms[b]).then(b.cmp(&a)))
            .expect("a spot has pixels");
        let mut own = self.pixel(worst);
        // Beside the open page a see-through pixel is one that its ink covers in part.
        if own[3] > 0.0 && near.iter().any(|&k| self.colour(k, worst)[3] < 1.0) {
            own = own.map(|c| c * 255.0 / own[3]);
        }
        let fresh = self.inks.len() as u16;
        let ink = |k: u16, p: usize| {
            if k == fresh {
                (k, own, 1.0)
            } else {
                self.here(k, p)
            }
        };
        let price = |p: usize, more: Option<u16>| {
            let a: Vec<Here> = near
                .iter()
                .copied()
                .chain(more)
                .map(|k| ink(k, p))
                .collect();
            Tried::best(self.pixel(p), &a).cost.min(1e4)
        };
        let some = &spot[..spot.len().min(120)];
        let total = |more: Option<u16>| some.iter().map(|&p| price(p, more)).sum::<f64>();
        let mut best = (total(None), None);
        // An ink that does nothing for the worst pixel is not what the spot is made of.
        let there = price(worst, None);
        let others: Vec<(f64, u16)> = (0..fresh)
            .into_par_iter()
            .filter(|k| !near.contains(k) && price(worst, Some(*k)) < there)
            .map(|k| (OWN_INK + total(Some(k)), k))
            .collect();
        for (cost, k) in others {
            if cost < best.0 {
                best = (cost, Some(k));
            }
        }
        if NEW_INK + total(Some(fresh)) < best.0 {
            best.1 = Some(fresh);
        }
        match best.1 {
            None => near,
            Some(k) => {
                if k == fresh {
                    self.inks.push(Ink::Flat(own));
                }
                vec![k]
            }
        }
    }

    /// What is still open takes the best mixture of what is around it, explained or not.
    fn leftovers(&mut self) {
        let open: Vec<usize> = (0..self.mix.len())
            .filter(|&p| self.mix[p].n == 0)
            .collect();
        for (p, t, _) in self.try_each(&open, |p| self.candidates(p)) {
            self.mix[p] = t.mix;
        }
    }

    /// Whether some pixel holds a visible share of inks that the label map has nowhere
    /// around it.
    fn has_lost(&self) -> bool {
        self.mix.iter().enumerate().any(|(p, m)| {
            let home = |k: u16| self.around(p).any(|q| self.own[q] == k);
            m.parts().filter(|i| !home(i.0)).map(|i| i.1).sum::<f64>() > LOST
        })
    }

    /// Whether the picture is read alike on both sides of a mirror, down to a part of a
    /// pixel.
    pub(super) fn has(&self, m: Mirror) -> bool {
        (0..self.w * self.h).all(|p| {
            let (x, y) = m.pixel((p % self.w) as i64, (p / self.w) as i64);
            let (a, b) = (&self.mix[p], &self.mix[y as usize * self.w + x as usize]);
            (a.parts()).all(|(k, share)| (share - b.of(k)).abs() <= ALIKE)
        })
    }
}

/// `exp(−d² / 4.5)`: a bell of one and a half pixels.
const BELL: [f64; REACH as usize + 1] = [
    1.0,
    0.800_737_402_9,
    0.411_112_290_5,
    0.135_335_283_2,
    0.028_565_500_8,
    0.003_865_920_1,
];
