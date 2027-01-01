//! Solving for a fill and the see-through layers over it, together.
//!
//! The colour of a pixel is the base under every layer in turn, `c ← c + a·(C − c)`, with `C`
//! the layer's colour and `a` its opacity there, a ramp of the elliptical radius
//! ([`Glaze`]). All of it is smooth in its parameters, so they are solved for at once by
//! Levenberg–Marquardt with exact derivatives. Layers are added one by one, each where the
//! drawing so far is furthest off, for as long as they pay.
//!
//! Two rules about what may be drawn are kept while solving, and not only checked afterwards.
//! No layer or its ramp is narrower than an edge ([`Seen::least_ramp`]): what the solver would
//! find without that is no drawing that is allowed, and the best one that is lies elsewhere.
//! And a stop of the base that the pixels do not pay for goes ([`plainest`]): one in excess
//! drifts to where hardly any pixel is, takes any colour there and looks like an edge. On
//! `noto-emoji/emoji_u1f351` that ended the search before the first layer.
//!
//! An ellipse is held as the matrix `L = [l11 l12; 0 l22]` with `ρ = |L·(p − c)|`. An angle
//! and an aspect say the same, but the angle has no derivative at a circle, and every patch
//! starts out as nearly one.
//!
//! See also: K. Levenberg (1944), A Method for the Solution of Certain Non-Linear Problems in
//! Least Squares, Quart. Appl. Math. 2(2):164–168, doi:10.1090/qam/10666.

use super::super::{FillModel, Interp};
use super::Glaze;
use inkvec_core::math::DetMath;
use rayon::prelude::*;
use std::ops::Range;

/// Parameters of a layer: centre 2, `L` 3, the ramp's start, colour 3.
const GLAZE: usize = 9;
/// Most layers over one base.
const MAX_GLAZES: usize = 8;
/// Points the solver sees, at most about twice this. 700 and 2048 cost 1.008 and 0.992 of
/// this many's, in the cost of 182 smooth areas on 63 icons at 128 px.
const POINTS: usize = 1024;
/// Points the missed patches are looked for on, at most about.
const LATTICE: usize = 8192;
/// Residual at which a point starts to count less than its square, sRGB units.
const ROBUST: f64 = 1.5 / 255.0;
/// Steps of one descent, at most. 12 and 30 cost the same.
const MAX_STEPS: usize = 20;
/// A descent ends with a step that gains less than this share.
const MIN_GAIN: f64 = 2e-3;
/// Layers for which every start is solved for along with the rest. After that only the one
/// that does best by itself is: the systems grow, and it is nearly always the same one.
pub(crate) const THOROUGH: usize = 2;
/// Stops a gradient for several shapes starts with: [`super::super::MAX_MID_STOPS`] and the ends.
const MOST_STOPS: usize = 4;
/// Share of its radius a highlight's solid core is first taken for: over a missed patch, and
/// over a patch known to be solid.
const SOFT: f64 = 0.3;
const SOLID: f64 = 0.6;

/// The colour a base takes at its coordinate `t`.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Fixed, point by point ([`Points::under`]).
    Given,
    Flat,
    Linear,
    Radial,
}

impl Kind {
    /// Parameters of the coordinate.
    fn place(self) -> usize {
        match self {
            Kind::Given | Kind::Flat => 0,
            Kind::Linear => 3,
            Kind::Radial => 5,
        }
    }
}

/// What the solver fits: points, with the colour each should have.
#[derive(Clone, Default)]
struct Points {
    xy: Vec<(f64, f64)>,
    c: Vec<[f64; 3]>,
    /// How much each point counts.
    weight: Vec<f64>,
    /// The colour under each point where the base is [`Kind::Given`], and empty elsewhere.
    under: Vec<[f64; 3]>,
}

/// A base and its layers, as one vector of parameters.
#[derive(Clone)]
struct Solver {
    kind: Kind,
    /// Stops of the base between its ends.
    mids: usize,
    /// Of every layer, whether it is a highlight ([`Glaze::highlight`]).
    highlight: Vec<bool>,
    /// The longer side of the image, px.
    size: f64,
    /// Least and greatest value of the base's colours, per channel.
    range: [(f64, f64); 3],
    /// The least width of a layer's ramp, px.
    least_ramp: f64,
    /// The base's place, its middle stops' offsets, its colours; then [`GLAZE`] per layer.
    p: Vec<f64>,
}

/// `(ρ, ∂ρ/∂(cx, cy, l11, l12, l22))`.
fn rho(q: &[f64], x: f64, y: f64) -> (f64, [f64; 5]) {
    let (dx, dy) = (x - q[0], y - q[1]);
    let (u, v) = (q[2] * dx + q[3] * dy, q[4] * dy);
    let r = (u * u + v * v).sqrt().max(1e-9);
    let (u, v) = (u / r, v / r);
    (
        r,
        [-u * q[2], -(u * q[3] + v * q[4]), u * dx, u * dy, v * dy],
    )
}

/// Where `t` lies between stops at 0, `mids` and 1: the stop before it, how far on it is to
/// the next, and the length of that piece (0 outside).
fn piece(t: f64, mids: &[f64]) -> (usize, f64, f64) {
    if t <= 0.0 {
        return (0, 0.0, 0.0);
    }
    if t >= 1.0 {
        return (mids.len(), 1.0, 0.0);
    }
    let i = mids.iter().take_while(|&&m| m <= t).count();
    let from = if i == 0 { 0.0 } else { mids[i - 1] };
    let long = mids.get(i).copied().unwrap_or(1.0) - from;
    (i, (t - from) / long, long)
}

impl Points {
    fn under(&self, i: usize) -> [f64; 3] {
        self.under.get(i).copied().unwrap_or([0.0; 3])
    }
}

impl Solver {
    /// Parameters of the base: its place, its middle stops' offsets, its colours.
    fn base(&self) -> usize {
        match self.kind {
            Kind::Given => 0,
            Kind::Flat => 3,
            _ => self.kind.place() + self.mids + 3 * (self.mids + 2),
        }
    }

    /// The one colour channel the parameter `i` has a say in, if it is a colour.
    fn channel(&self, i: usize) -> Option<usize> {
        let n = self.base();
        let place = match self.kind {
            Kind::Given | Kind::Flat => 0,
            _ => self.kind.place() + self.mids,
        };
        if i >= n {
            return ((i - n) % GLAZE).checked_sub(6);
        }
        i.checked_sub(place).map(|c| c % 3)
    }

    /// The colour at a point. With `jac`, its derivatives too: three numbers per parameter.
    fn color(&self, x: f64, y: f64, under: [f64; 3], mut jac: Option<&mut [[f64; 3]]>) -> [f64; 3] {
        let n = self.base();
        let b = &self.p[..n];
        let mut c;
        if self.kind == Kind::Given {
            c = under;
        } else if self.kind == Kind::Flat {
            c = [b[0], b[1], b[2]];
            if let Some(j) = jac.as_deref_mut() {
                for k in 0..3 {
                    j[k] = [0.0; 3];
                    j[k][k] = 1.0;
                }
            }
        } else {
            let g = self.kind.place();
            let (t, dt) = if self.kind == Kind::Linear {
                (b[0] * x + b[1] * y + b[2], [x, y, 1.0, 0.0, 0.0])
            } else {
                rho(b, x, y)
            };
            let first = g + self.mids;
            let (i, u, long) = piece(t, &b[g..first]);
            let s = &b[first + 3 * i..first + 3 * i + 6];
            c = std::array::from_fn(|k| s[k] + (s[3 + k] - s[k]) * u);
            if let Some(j) = jac.as_deref_mut() {
                j[g..n].fill([0.0; 3]);
                let slope: [f64; 3] = std::array::from_fn(|k| {
                    if long > 0.0 {
                        (s[3 + k] - s[k]) / long
                    } else {
                        0.0
                    }
                });
                for i in 0..g {
                    j[i] = slope.map(|s| s * dt[i]);
                }
                if i > 0 {
                    j[g + i - 1] = slope.map(|s| s * (u - 1.0));
                }
                if i < self.mids {
                    j[g + i] = slope.map(|s| s * -u);
                }
                for k in 0..3 {
                    j[first + 3 * i + k][k] = 1.0 - u;
                    j[first + 3 * i + 3 + k][k] = u;
                }
            }
        }
        let layers = self.p[n..]
            .as_chunks::<GLAZE>()
            .0
            .iter()
            .zip(&self.highlight);
        for (i, (q, &highlight)) in layers.enumerate() {
            let (r, dr) = rho(q, x, y);
            let from = q[5];
            let u = ((r - from) / (1.0 - from)).clamp(0.0, 1.0);
            let (a, rise) = if highlight { (1.0 - u, -1.0) } else { (u, 1.0) };
            let to = [q[6] - c[0], q[7] - c[1], q[8] - c[2]];
            if let Some(j) = jac.as_deref_mut() {
                let (done, own) = j.split_at_mut(n + i * GLAZE);
                if a != 0.0 {
                    for d in done {
                        *d = d.map(|v| v * (1.0 - a));
                    }
                }
                let on = u > 0.0 && u < 1.0;
                let st = if on { rise / (1.0 - from) } else { 0.0 };
                let sm = if on {
                    rise * (u - 1.0) / (1.0 - from)
                } else {
                    0.0
                };
                for (o, d) in own.iter_mut().zip(dr) {
                    *o = to.map(|v| v * st * d);
                }
                own[5] = to.map(|v| v * sm);
                for k in 0..3 {
                    own[6 + k] = [0.0; 3];
                    own[6 + k][k] = a;
                }
            }
            for k in 0..3 {
                c[k] += a * to[k];
            }
        }
        c
    }

    /// The least and greatest value of every parameter.
    fn bounds(&self) -> Vec<(f64, f64)> {
        let free = (f64::NEG_INFINITY, f64::INFINITY);
        let scale = (0.125 / self.size, 0.7);
        let ellipse = [free, free, scale, (-1.0, 1.0), scale];
        let mut out = match self.kind {
            Kind::Given | Kind::Flat => Vec::new(),
            Kind::Linear => vec![free; 3],
            Kind::Radial => ellipse.to_vec(),
        };
        out.resize(out.len() + self.mids, (0.02, 0.98));
        while out.len() < self.base() {
            out.extend(self.range);
        }
        for _ in &self.highlight {
            out.extend(ellipse);
            out.push((0.0, 0.97));
            out.extend([(0.0, 1.0); 3]);
        }
        out
    }

    /// Whether the base's stops still follow one another.
    fn in_order(&self) -> bool {
        let g = self.kind.place();
        self.p[g..g + self.mids]
            .windows(2)
            .all(|m| m[1] - m[0] >= 0.01)
    }

    /// The robust loss `Σ 2s²(√(1 + r²/s²) − 1)` over the points.
    fn loss(&self, pts: &Points) -> f64 {
        let s2 = ROBUST * ROBUST;
        let one = |i: usize| {
            let ((x, y), c, w) = (pts.xy[i], &pts.c[i], pts.weight[i]);
            let m = self.color(x, y, pts.under(i), None);
            let r2: f64 = (0..3).map(|k| (c[k] - m[k]) * (c[k] - m[k])).sum();
            w * 2.0 * s2 * ((1.0 + r2 / s2).sqrt() - 1.0)
        };
        (0..pts.xy.len()).map(one).sum()
    }

    /// The latest that the ramp of the layer `q` may start: [`Self::least_ramp`] before its
    /// end, along the short axis.
    fn latest(&self, q: &[f64]) -> f64 {
        let (a, b, c) = (q[2] * q[2], q[2] * q[3], q[3] * q[3] + q[4] * q[4]);
        let most = 0.5 * (a + c) + (0.25 * (a - c) * (a - c) + b * b).sqrt();
        (1.0 - self.least_ramp * most.sqrt()).clamp(0.0, 0.97)
    }

    /// Start every ramp that is too narrow earlier.
    fn widen(&mut self) {
        for i in (self.base()..self.p.len()).step_by(GLAZE) {
            self.p[i + 5] = self.p[i + 5].min(self.latest(&self.p[i..i + GLAZE]));
        }
    }

    /// Grow every needle, a layer narrower altogether than its ramp may be, to that width.
    /// Whether there was one.
    fn grow(&mut self) -> bool {
        let mut any = false;
        for i in (self.base()..self.p.len()).step_by(GLAZE) {
            let (r, aspect, angle) = axes(&self.p[i..i + GLAZE]);
            if r < self.least_ramp * aspect {
                let r = r.max(self.least_ramp);
                let l = matrix(r, r / self.least_ramp, angle.det_sin_cos());
                self.p[i + 2..i + 5].copy_from_slice(&l);
                any = true;
            }
        }
        any
    }

    /// Solve for all parameters, from where they are. Most needles on the way are none at the
    /// end, and one that is may not be drawn: only then is it grown, and kept from shrinking.
    /// Growing them on the way cost `noto-emoji/emoji_u1f351` 1.2 times as much.
    fn descend(&mut self, pts: &Points) -> f64 {
        let loss = self.steps(pts, false);
        if self.grow() {
            self.steps(pts, true)
        } else {
            loss
        }
    }

    /// Levenberg–Marquardt from the current parameters, with every needle grown at every step
    /// if `grow`.
    fn steps(&mut self, pts: &Points, grow: bool) -> f64 {
        let (n, m) = (self.p.len(), 3 * pts.xy.len());
        let mut bounds = self.bounds();
        self.widen();
        let mut loss = self.loss(pts);
        let mut damp = 1e-3;
        let mut jac = vec![[0.0; 3]; n];
        // One row per parameter: its derivatives over all points, and then the residuals.
        let mut rows = vec![0.0_f32; (n + 1) * m];
        let mut weights = vec![0.0_f32; m];
        let mut row = vec![0.0_f32; m];
        let channel: Vec<Option<usize>> = (0..n).map(|i| self.channel(i)).collect();
        for _ in 0..MAX_STEPS {
            for (i, (&(x, y), c)) in pts.xy.iter().zip(&pts.c).enumerate() {
                let drawn = self.color(x, y, pts.under(i), Some(&mut jac));
                let r: [f64; 3] = std::array::from_fn(|k| c[k] - drawn[k]);
                let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                let w = pts.weight[i] / (1.0 + r2 / (ROBUST * ROBUST)).sqrt();
                weights[3 * i..3 * i + 3].fill(w as f32);
                for (j, d) in jac.iter().chain([&r]).enumerate() {
                    for k in 0..3 {
                        rows[j * m + 3 * i + k] = d[k] as f32;
                    }
                }
            }
            let (mut h, mut g) = (vec![0.0; n * n], vec![0.0; n]);
            let on: Vec<Range<usize>> = rows.chunks_exact(m).map(support).collect();
            for i in 0..n {
                let own = &rows[i * m..(i + 1) * m];
                for ((o, d), w) in row.iter_mut().zip(own).zip(&weights) {
                    *o = d * w;
                }
                for j in 0..=i {
                    let apart = matches!((channel[i], channel[j]), (Some(a), Some(b)) if a != b);
                    let both = on[i].start.max(on[j].start)..on[i].end.min(on[j].end);
                    if !apart && !both.is_empty() {
                        h[i * n + j] = dot(&row[both.clone()], &rows[j * m..(j + 1) * m][both]);
                    }
                }
                g[i] = dot(&row[on[i].clone()], &rows[n * m..][on[i].clone()]);
            }
            for i in (self.base()..n).step_by(GLAZE) {
                bounds[i + 5].1 = self.latest(&self.p[i..i + GLAZE]);
            }
            // A parameter on its bound that would leave it is held there.
            let held: Vec<bool> = (0..n)
                .map(|i| {
                    let (lo, hi) = bounds[i];
                    (self.p[i] <= lo && g[i] < 0.0) || (self.p[i] >= hi && g[i] > 0.0)
                })
                .collect();
            let mut moved = false;
            for _ in 0..8 {
                let Some(step) = damped(&h, &g, &held, damp) else {
                    damp *= 8.0;
                    continue;
                };
                let mut next = Solver {
                    p: (0..n)
                        .map(|i| (self.p[i] + step[i]).clamp(bounds[i].0, bounds[i].1))
                        .collect(),
                    ..self.clone()
                };
                if grow {
                    next.grow();
                }
                next.widen();
                let got = if next.in_order() {
                    next.loss(pts)
                } else {
                    f64::INFINITY
                };
                if got < loss {
                    moved = loss - got > MIN_GAIN * loss;
                    loss = got;
                    self.p = next.p;
                    damp = (damp * 0.2).max(1e-9);
                    break;
                }
                damp *= 6.0;
            }
            if !moved {
                break;
            }
        }
        loss
    }

    /// The fill, every stop that says nothing left out.
    fn model(&self) -> FillModel {
        let color = |s: &[f64]| [s[0] as f32, s[1] as f32, s[2] as f32];
        let level = 0.5 / 255.0;
        let n = self.base();
        let b = &self.p[..n];
        let g = self.kind.place();
        let ends = || {
            let s = &b[g + self.mids..];
            let at = |i: usize| match i {
                0 => 0.0,
                i if i > self.mids => 1.0,
                i => b[g + i - 1],
            };
            // The stops that are not simply on the way from the last one kept to the next.
            let mut last = 0;
            let mut mids = Vec::new();
            for i in 1..=self.mids {
                let u = (at(i) - at(last)) / (at(i + 1) - at(last));
                let bent = (0..3).any(|k| {
                    let (a, b) = (s[3 * last + k], s[3 * i + 3 + k]);
                    (s[3 * i + k] - a - (b - a) * u).abs() > level
                });
                if bent {
                    mids.push((at(i), color(&s[3 * i..])));
                    last = i;
                }
            }
            (color(s), color(&s[3 * self.mids + 3..]), mids)
        };
        let base = match self.kind {
            Kind::Given | Kind::Flat => FillModel::Flat(color(b)),
            Kind::Linear => {
                let (c0, c1, mids) = ends();
                // `t = a·x + b·y + c`: the axis runs along (a, b), 1/|(a, b)| long.
                let nn = (b[0] * b[0] + b[1] * b[1]).max(1e-18);
                let p0 = (-b[2] * b[0] / nn, -b[2] * b[1] / nn);
                let p1 = (p0.0 + b[0] / nn, p0.1 + b[1] / nn);
                let interp = Interp::Srgb;
                FillModel::Linear {
                    p0,
                    p1,
                    c0,
                    c1,
                    interp,
                    mids,
                }
            }
            Kind::Radial => {
                let (c0, c1, mids) = ends();
                let (r, aspect, angle) = axes(b);
                let c = (b[0], b[1]);
                let interp = Interp::Srgb;
                FillModel::Radial {
                    c,
                    r,
                    c0,
                    c1,
                    interp,
                    aspect,
                    angle,
                    mids,
                }
            }
        };
        let layers = self.p[n..]
            .as_chunks::<GLAZE>()
            .0
            .iter()
            .zip(&self.highlight);
        let glazes = layers.map(|(q, &highlight)| {
            let (r, aspect, angle) = axes(q);
            Glaze {
                c: (q[0], q[1]),
                r,
                aspect,
                angle,
                color: color(&q[6..]),
                from: if q[5] < 0.005 { 0.0 } else { q[5] },
                highlight,
            }
        });
        let glazes: Vec<Glaze> = glazes.collect();
        if glazes.is_empty() {
            return base;
        }
        FillModel::Glazed {
            base: Box::new(base),
            glazes,
        }
    }
}

/// Where `row` is not zero, in whole blocks of the eight that [`dot`] takes at once: what is left
/// out adds nothing to any of its sums, so they come out the same to the last bit.
fn support(row: &[f32]) -> Range<usize> {
    let zero = |block: &&[f32]| block.iter().all(|v| *v == 0.0);
    let first = 8 * row.chunks(8).take_while(zero).count();
    let last = 8 * row.chunks(8).rev().take_while(zero).count();
    let blocks = 8 * row.len().div_ceil(8);
    first.min(row.len())
        ..(blocks - last.min(blocks))
            .min(row.len())
            .max(first.min(row.len()))
}

/// `a · b`, eight sums side by side so that the compiler can keep them in one register.
fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut sums = [0.0_f32; 8];
    let ((a, a_tail), (b, b_tail)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    for (x, y) in a.iter().zip(b) {
        for k in 0..8 {
            sums[k] += x[k] * y[k];
        }
    }
    f64::from(sums.iter().sum::<f32>() + tail)
}

/// The step `(H + damp·diag H)·d = g`, `H` given by its lower half, or `None` where it is
/// not positive.
fn damped(h: &[f64], g: &[f64], held: &[bool], damp: f64) -> Option<Vec<f64>> {
    let n = g.len();
    let mut l = h.to_vec();
    let mut d = g.to_vec();
    for i in 0..n {
        if held[i] {
            l[i * n..i * n + i].fill(0.0);
            for j in i + 1..n {
                l[j * n + i] = 0.0;
            }
            (l[i * n + i], d[i]) = (1.0, 0.0);
        } else {
            l[i * n + i] = l[i * n + i] * (1.0 + damp) + 1e-12;
        }
    }
    for i in 0..n {
        for j in 0..=i {
            let (above, row) = l.split_at_mut(i * n);
            let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
            if j < i {
                let rj = &above[j * n..j * n + j + 1];
                row[j] = (row[j] - dot(&row[..j], &rj[..j])) / rj[j];
            } else {
                let v = row[i] - dot(&row[..i], &row[..i]);
                if v <= 0.0 || !v.is_finite() {
                    return None;
                }
                row[i] = v.sqrt();
            }
        }
    }
    for i in 0..n {
        let s: f64 = (0..i).map(|j| l[i * n + j] * d[j]).sum();
        d[i] = (d[i] - s) / l[i * n + i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|j| l[j * n + i] * d[j]).sum();
        d[i] = (d[i] - s) / l[i * n + i];
    }
    Some(d)
}

/// Radius, aspect and angle of the ellipse `|L·d| = 1`.
fn axes(q: &[f64]) -> (f64, f64, f64) {
    let (a, b, c) = (q[2] * q[2], q[2] * q[3], q[3] * q[3] + q[4] * q[4]);
    let (mid, half) = (0.5 * (a + c), (0.25 * (a - c) * (a - c) + b * b).sqrt());
    // The long axis is the direction in which the form grows least.
    let (least, most) = ((mid - half).max(1e-18), mid + half);
    let aspect = (most / least).sqrt();
    if aspect < 1.005 {
        return (1.0 / mid.sqrt(), 1.0, 0.0);
    }
    (
        1.0 / least.sqrt(),
        aspect,
        0.5 * (-2.0 * b).det_atan2(c - a),
    )
}

/// `L` of the ellipse with radius `r` along the direction (cos, sin) = `(c, s)` and `r /
/// aspect` across it.
fn matrix(r: f64, aspect: f64, (s, c): (f64, f64)) -> [f64; 3] {
    let (a, b) = (1.0 / (r * r), aspect * aspect / (r * r));
    let (m11, m12, m22) = (
        a * c * c + b * s * s,
        (a - b) * s * c,
        a * s * s + b * c * c,
    );
    let l11 = m11.sqrt();
    let l12 = m12 / l11;
    [l11, l12, (m22 - l12 * l12).max(1e-18).sqrt()]
}

/// A coarse lattice of the pixels.
struct Lattice {
    /// The image's width, px, and the lattice's own size.
    full: usize,
    w: usize,
    h: usize,
    /// Pixels between lattice points.
    pitch: usize,
    /// The pixel of every point, `usize::MAX` where the area has none.
    px: Vec<usize>,
}

impl Lattice {
    fn of(px: &[usize], w: usize, h: usize) -> Self {
        let mut pitch = 1;
        while px.len() > LATTICE * pitch * pitch {
            pitch += 1;
        }
        let (lw, lh) = (w.div_ceil(pitch), h.div_ceil(pitch));
        let mut at = vec![usize::MAX; lw * lh];
        for &p in px {
            let (x, y) = (p % w, p / w);
            if x % pitch == 0 && y % pitch == 0 {
                at[y / pitch * lw + x / pitch] = p;
            }
        }
        Lattice {
            full: w,
            w: lw,
            h: lh,
            pitch,
            px: at,
        }
    }

    /// The points to fit: evenly some of the lattice's and of the rim's.
    fn points(&self, seen: &Seen) -> Points {
        let on: Vec<usize> = (self.px.iter().copied())
            .filter(|&p| p != usize::MAX)
            .collect();
        let every = (on.len() / POINTS).max(1);
        let inside = on.iter().step_by(every).map(|&p| (p, seen.rgb[p], 1.0));
        let rim = seen.rim.iter().step_by(every * self.pitch);
        let mut pts = Points::default();
        for (p, c, weight) in inside.chain(rim.map(|&(p, c)| (p, c, seen.rim_weight))) {
            pts.xy
                .push(((p % self.full) as f64, (p / self.full) as f64));
            pts.c.push(c.map(f64::from));
            pts.weight.push(weight);
        }
        pts
    }

    /// The parameters of a new layer over the patch `s` misses most: as a highlight on it,
    /// and as a shading around the rest that reaches it.
    fn patch(&self, s: &Solver, rgb: &[[f32; 3]]) -> Option<[[f64; GLAZE]; 2]> {
        let (w, none) = (self.full, usize::MAX);
        let raw: Vec<[f64; 3]> = (self.px.iter())
            .map(|&p| {
                if p == none {
                    return [0.0; 3];
                }
                let m = s.color((p % w) as f64, (p / w) as f64, [0.0; 3], None);
                std::array::from_fn(|k| rgb[p][k] as f64 - m[k])
            })
            .collect();
        // Averaged over the 3 × 3 points around, so that one pixel is no patch.
        let mut r = vec![[0.0; 3]; raw.len()];
        for (i, out) in r.iter_mut().enumerate() {
            if self.px[i] == none {
                continue;
            }
            let (x, y) = (i % self.w, i / self.w);
            let mut n = 0.0;
            for v in y.saturating_sub(1)..(y + 2).min(self.h) {
                for u in x.saturating_sub(1)..(x + 2).min(self.w) {
                    let q = v * self.w + u;
                    if self.px[q] != none {
                        n += 1.0;
                        (0..3).for_each(|k| out[k] += raw[q][k]);
                    }
                }
            }
            *out = out.map(|v| v / n);
        }
        let size = |r: &[f64; 3]| r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        let top = (0..r.len())
            .rev()
            .max_by(|&a, &b| size(&r[a]).total_cmp(&size(&r[b])))?;
        let most = size(&r[top]).sqrt();
        if most < 0.5 / 255.0 {
            return None;
        }
        let dir = r[top].map(|v| v / most);
        // The patch that way, and the largest the other way: whichever holds more.
        let (a, b) = (self.around(&r, dir), self.around(&r, dir.map(|v| -v)));
        let (_, patch, dir) = if a.0 >= b.0 { a } else { b };
        let at = |i: usize| {
            let p = self.px[i];
            ((p % w) as f64, (p / w) as f64)
        };
        let on = |i: usize| (0..3).map(|k| r[i][k] * dir[k]).sum::<f64>().max(0.0);
        let total: f64 = patch.iter().map(|&i| on(i)).sum();
        if total <= 0.0 {
            return None;
        }
        let mean = |f: &dyn Fn(f64, f64) -> f64| {
            patch
                .iter()
                .map(|&i| on(i) * f(at(i).0, at(i).1))
                .sum::<f64>()
                / total
        };
        let (cx, cy) = (mean(&|x, _| x), mean(&|_, y| y));
        let floor = 0.5 * (self.pitch * self.pitch) as f64;
        let xx = mean(&|x, _| (x - cx) * (x - cx)) + floor;
        let yy = mean(&|_, y| (y - cy) * (y - cy)) + floor;
        let xy = mean(&|x, y| (x - cx) * (y - cy));
        // A patch is seen down to a third of its height, so its rim lies further out.
        let l = reaching((xx, xy, yy), 2.5);
        // Solid where most is missing.
        let c = rgb[self.px[patch[0]]].map(f64::from);
        let on_it = [cx, cy, l[0], l[1], l[2], SOFT, c[0], c[1], c[2]];
        // Clear where the patch's own colour is hardly missing, full at its peak.
        let peak = patch[0];
        let (mut n, mut x0, mut y0) = (0.0, 0.0, 0.0);
        for i in (0..r.len()).filter(|&i| self.px[i] != none && on(i) < 0.1 * on(peak)) {
            n += 1.0;
            x0 += at(i).0;
            y0 += at(i).1;
        }
        let (x0, y0) = if n > 0.0 { (x0 / n, y0 / n) } else { (cx, cy) };
        let far = (at(peak).0 - x0).det_hypot(at(peak).1 - y0).max(2.0);
        let around = [x0, y0, 1.0 / far, 0.0, 1.0 / far, 0.5, c[0], c[1], c[2]];
        Some([on_it, around])
    }

    /// The patch around the largest residual along `dir`: its weight, its points and `dir`.
    fn around(&self, r: &[[f64; 3]], dir: [f64; 3]) -> (f64, Vec<usize>, [f64; 3]) {
        let v: Vec<f64> = r
            .iter()
            .map(|r| (r[0] * dir[0] + r[1] * dir[1] + r[2] * dir[2]).max(0.0))
            .collect();
        let top = (0..v.len())
            .rev()
            .max_by(|&a, &b| v[a].total_cmp(&v[b]))
            .unwrap_or(0);
        let least = 0.35 * v[top];
        let mut seen = vec![false; v.len()];
        let mut patch = vec![top];
        seen[top] = true;
        let mut at = 0;
        while at < patch.len() {
            let i = patch[at];
            at += 1;
            let (x, y) = (i % self.w, i / self.w);
            let next = [
                (x > 0).then(|| i - 1),
                (x + 1 < self.w).then(|| i + 1),
                (y > 0).then(|| i - self.w),
                (y + 1 < self.h).then(|| i + self.w),
            ];
            for q in next.into_iter().flatten() {
                if v[q] > least && !std::mem::replace(&mut seen[q], true) {
                    patch.push(q);
                }
            }
        }
        (patch.iter().map(|&i| v[i] * v[i]).sum(), patch, dir)
    }
}

/// A patch of one colour: where a layer is solid.
pub(crate) struct Core {
    pub(crate) color: [f32; 3],
    /// Mean of its pixels and their covariance `(xx, xy, yy)`.
    pub(crate) at: (f64, f64),
    pub(crate) spread: (f64, f64, f64),
}

impl Core {
    /// A highlight solid just there, if the patch is a whole ellipse.
    fn glaze(&self) -> [f64; GLAZE] {
        // A uniform ellipse reaches out two deviations.
        let [l0, l1, l2] = reaching(self.spread, 2.0 / SOLID);
        let c = self.color.map(f64::from);
        [self.at.0, self.at.1, l0, l1, l2, SOLID, c[0], c[1], c[2]]
    }
}

/// `L` of the ellipse that reaches `k` deviations out, for a covariance `(xx, xy, yy)`.
fn reaching((xx, xy, yy): (f64, f64, f64), k: f64) -> [f64; 3] {
    let (xx, yy) = (xx + 0.5, yy + 0.5);
    let (mid, half) = (
        0.5 * (xx + yy),
        (0.25 * (xx - yy) * (xx - yy) + xy * xy).sqrt(),
    );
    let (long, short) = ((mid + half).sqrt(), (mid - half).max(0.25).sqrt());
    let turn = (0.5 * (2.0 * xy).det_atan2(xx - yy)).det_sin_cos();
    matrix(k * long, long / short, turn)
}

/// What there is to paint.
pub(crate) struct Seen<'a> {
    pub(crate) rgb: &'a [[f32; 3]],
    /// Of the image.
    pub(crate) size: (usize, usize),
    /// The pixels, ascending.
    pub(crate) px: &'a [usize],
    /// Pixels beyond them, with the colour they should have, and how much each counts.
    pub(crate) rim: &'a [(usize, [f32; 3])],
    pub(crate) rim_weight: f64,
    /// The least width of a layer's ramp, px: what is narrower is an edge.
    pub(crate) least_ramp: f64,
    /// Layers for which every start is solved for along with the rest.
    pub(crate) thorough: usize,
}

/// A base with layers over it for the pixels `seen`. The base starts as whichever of `starts`
/// does best once solved for. `cost` prices a fill, of which each layer is `layer` at least;
/// layers are added for as long as they lower it, and until it is `late`.
pub(crate) fn solve(
    seen: &Seen,
    starts: &[FillModel],
    cores: &[Core],
    cost: impl Fn(&FillModel) -> f64 + Sync,
    layer: f64,
    late: impl Fn() -> bool,
) -> FillModel {
    let (w, h) = seen.size;
    let lattice = Lattice::of(seen.px, w, h);
    let pts = lattice.points(seen);
    // Both ends of every base's descent: the fitter's own may be the better.
    let bases: Vec<(Solver, (f64, FillModel), f64)> = starts
        .par_iter()
        .map(|start| {
            let mut s = Solver::start(start, w.max(h) as f64);
            s.least_ramp = seen.least_ramp;
            s.descend(&pts);
            let solved = plainest(s.model(), &cost);
            (s, solved, cost(start))
        })
        .collect();
    let Some((mut s, mut best, _)) =
        (bases.iter().min_by(|a, b| a.1 .0.total_cmp(&b.1 .0))).cloned()
    else {
        return FillModel::Flat([0.0; 3]);
    };
    for (start, base) in starts.iter().zip(&bases) {
        if base.2 <= best.0 {
            best = (base.2, start.clone());
        }
    }
    // One more is not worth looking for where the layers alone would cost as much.
    let pays = |n: usize, best: f64| n <= MAX_GLAZES && layer * (n as f64) < best;
    while pays(s.highlight.len() + 1, best.0) && !late() {
        let Some(next) = s.with_one_more(&lattice, &pts, seen.rgb, cores, seen.thorough) else {
            break;
        };
        s = next;
        let more = plainest(s.model(), &cost);
        if more.0 >= best.0 {
            break;
        }
        best = more;
    }
    best.1
}

/// `fill`, and its cost, without the stops of its base that the pixels do not pay for.
fn plainest(fill: FillModel, cost: &impl Fn(&FillModel) -> f64) -> (f64, FillModel) {
    let mut best = (cost(&fill), fill);
    loop {
        let fewer = fewer_stops(&best.1).into_iter().map(|f| (cost(&f), f));
        match fewer.min_by(|a, b| a.0.total_cmp(&b.0)) {
            Some(plainer) if plainer.0 <= best.0 => best = plainer,
            _ => return best,
        }
    }
}

/// `fill` with one colour fewer in its base, in every way: a middle stop left out, or an end
/// that takes the colour of the stop beside it.
fn fewer_stops(fill: &FillModel) -> Vec<FillModel> {
    let stops = fill.stops();
    let last = stops.len() - 1;
    let without = |at: usize| {
        let mut fill = fill.clone();
        let base = match &mut fill {
            FillModel::Glazed { base, .. } => base.as_mut(),
            bare => bare,
        };
        if let FillModel::Linear { c0, c1, mids, .. } | FillModel::Radial { c0, c1, mids, .. } =
            base
        {
            match at {
                0 => *c0 = stops[1].1,
                _ if at == last => *c1 = stops[last - 1].1,
                _ => drop(mids.remove(at - 1)),
            }
        }
        fill
    };
    let says = |&at: &usize| match at {
        0 => stops[0].1 != stops[1].1,
        _ => at < last || stops[last].1 != stops[last - 1].1,
    };
    // A gradient needs two stops, and those differ.
    let all = if last > 1 { 0..last + 1 } else { 0..0 };
    all.filter(says).map(without).collect()
}

/// One gradient being fitted to the pixels of several shapes.
pub(crate) struct Over {
    solver: Solver,
    pts: Points,
}

impl Over {
    /// `like`'s axis or ellipses, with stops spread over where the pixels `px` lie, each with
    /// the weight it counts. `None` where `like` is flat.
    pub(crate) fn like(
        like: &FillModel,
        px: impl Iterator<Item = (usize, f64)>,
        rgb: &[[f32; 3]],
        (w, h): (usize, usize),
    ) -> Option<Self> {
        let mut solver = Solver::start(like.base(), w.max(h) as f64);
        if solver.kind == Kind::Flat {
            return None;
        }
        let mut pts = Points::default();
        for (p, weight) in px {
            pts.xy.push(((p % w) as f64, (p / w) as f64));
            pts.c.push(rgb[p].map(f64::from));
            pts.weight.push(weight);
        }
        // A stop where hardly any pixel is could take any colour, and the outline's own pixels,
        // which are no evidence, would be painted with it: the lower half of a pony tail on
        // `noto-emoji/emoji_u1f93c_1f3fe_200d_2640` came out white. The stops start where the
        // pixels are, so their colours are the pixels' too.
        let ends = |a: (f64, f64), v: f64| (a.0.min(v), a.1.max(v));
        solver.range = std::array::from_fn(|k| {
            let seen = pts.c.iter().map(|c| c[k]);
            let (lo, hi) = seen.fold((1.0, 0.0), ends);
            ((lo - ROBUST).max(0.0), (hi + ROBUST).min(1.0))
        });
        solver.restop(&pts, MOST_STOPS)?;
        Some(Over { solver, pts })
    }

    pub(crate) fn model(&self) -> FillModel {
        self.solver.model()
    }

    /// How far the colours are off, root mean square, sRGB units.
    pub(crate) fn miss(&self) -> f64 {
        let (mut sum, mut n) = (0.0, 0.0);
        for ((&(x, y), c), w) in self.pts.xy.iter().zip(&self.pts.c).zip(&self.pts.weight) {
            let m = self.solver.color(x, y, [0.0; 3], None);
            sum += w * (0..3).map(|k| (c[k] - m[k]) * (c[k] - m[k])).sum::<f64>();
            n += w;
        }
        (sum / n.max(1e-9)).sqrt()
    }

    /// Solve for all of it.
    pub(crate) fn descend(&mut self) {
        self.solver.descend(&self.pts);
    }

    /// Solve for all of it, with as few stops as `cost` likes best.
    pub(crate) fn settle(mut self, cost: impl Fn(&FillModel) -> f64) -> (f64, FillModel) {
        let priced = |s: &Solver| {
            let model = s.model();
            (cost(&model), model)
        };
        self.descend();
        let mut best = priced(&self.solver);
        for stops in (2..MOST_STOPS).rev() {
            if self.solver.restop(&self.pts, stops).is_none() {
                break;
            }
            self.descend();
            let next = priced(&self.solver);
            if next.0 >= best.0 {
                break;
            }
            best = next;
        }
        best
    }
}

impl Solver {
    /// These layers and the one more that helps most, all solved for together. `None` where
    /// nothing is missing. The new one goes on top: trying it under each of the others too
    /// cost 0.999 of this on 339 areas, and four descents a layer more.
    fn with_one_more(
        &self,
        lattice: &Lattice,
        pts: &Points,
        rgb: &[[f32; 3]],
        cores: &[Core],
        thorough: usize,
    ) -> Option<Solver> {
        let [on_it, around] = lattice.patch(self, rgb)?;
        let mut tries = vec![(true, on_it), (false, around)];
        let new = cores.iter().filter(|c| !self.has(c.color));
        tries.extend(new.map(|c| (true, c.glaze())));
        // Each by itself over the drawing as it is.
        let under = pts.xy.iter();
        let over = Points {
            under: under
                .map(|&(x, y)| self.color(x, y, [0.0; 3], None))
                .collect(),
            ..pts.clone()
        };
        let alone: Vec<(f64, Solver)> = tries
            .par_iter()
            .map(|&(highlight, glaze)| {
                let mut one = Solver {
                    kind: Kind::Given,
                    mids: 0,
                    highlight: vec![highlight],
                    size: self.size,
                    range: self.range,
                    least_ramp: self.least_ramp,
                    p: glaze.to_vec(),
                };
                (one.descend(&over), one)
            })
            .collect();
        if self.highlight.len() >= thorough {
            tries.clear();
        }
        let (_, one) = alone.into_iter().min_by(|a, b| a.0.total_cmp(&b.0))?;
        tries.push((one.highlight[0], std::array::from_fn(|i| one.p[i])));
        let all: Vec<(f64, Solver)> = tries
            .into_par_iter()
            .map(|(highlight, glaze)| {
                let mut next = self.clone();
                next.p.extend(glaze);
                next.highlight.push(highlight);
                (next.descend(pts), next)
            })
            .collect();
        all.into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|best| best.1)
    }

    /// Put `n` stops where the points lie along this base, and find their colours by least
    /// squares.
    fn restop(&mut self, pts: &Points, n: usize) -> Option<()> {
        let g = self.kind.place();
        let along = |b: &[f64], (x, y): (f64, f64)| {
            if b.len() == 3 {
                b[0] * x + b[1] * y + b[2]
            } else {
                rho(b, x, y).0
            }
        };
        let t = pts.xy.iter().map(|&q| along(&self.p[..g], q));
        let (mut lo, hi) = t.fold((f64::INFINITY, f64::NEG_INFINITY), |a, t| {
            (a.0.min(t), a.1.max(t))
        });
        if self.kind == Kind::Linear {
            let long = (hi - lo).max(1e-9);
            self.p[2] -= lo;
            self.p[..3].iter_mut().for_each(|v| *v /= long);
            lo = 0.0;
        } else {
            let long = hi.max(1e-9);
            self.p[2..5].iter_mut().for_each(|v| *v /= long);
            lo /= long;
        }
        let at = |i: usize| lo + (1.0 - lo) * i as f64 / (n - 1) as f64;
        // Hats: a point between two stops has their colours in its shares of the way.
        let (mut a, mut b) = ([[0.0; MOST_STOPS]; MOST_STOPS], [[0.0; 3]; MOST_STOPS]);
        for ((&q, c), w) in pts.xy.iter().zip(&pts.c).zip(&pts.weight) {
            let v = (along(&self.p[..g], q) - lo) / (1.0 - lo).max(1e-9);
            let v = v.clamp(0.0, 1.0) * (n - 1) as f64;
            let i = (v as usize).min(n - 2);
            let u = v - i as f64;
            for (m, wm) in [(i, 1.0 - u), (i + 1, u)] {
                for (o, wn) in [(i, 1.0 - u), (i + 1, u)] {
                    a[m][o] += w * wm * wn;
                }
                (0..3).for_each(|k| b[m][k] += w * wm * c[k]);
            }
        }
        // A stop no point is near follows its neighbours: a little stiffness.
        let stiff = 1e-3 * pts.weight.iter().sum::<f64>();
        for i in 0..n - 1 {
            a[i][i] += stiff;
            a[i + 1][i + 1] += stiff;
            a[i][i + 1] -= stiff;
            a[i + 1][i] -= stiff;
        }
        for i in 0..n {
            for j in i + 1..n {
                let f = a[j][i] / a[i][i];
                for k in i..n {
                    a[j][k] -= f * a[i][k];
                }
                for k in 0..3 {
                    b[j][k] -= f * b[i][k];
                }
            }
        }
        for i in (0..n).rev() {
            for k in 0..3 {
                let s: f64 = (i + 1..n).map(|j| a[i][j] * b[j][k]).sum();
                b[i][k] = (b[i][k] - s) / a[i][i];
            }
        }
        if b.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        // A radial base's first stop is at its centre, where there may be no point: two of
        // the first colour then.
        let far = lo > 0.05;
        self.mids = if far { n - 1 } else { n - 2 };
        self.p.truncate(g);
        let first = usize::from(!far);
        self.p
            .extend((first..n - 1).map(|i| at(i).clamp(0.02, 0.98)));
        let range = self.range;
        let on = |c: &[f64; 3]| -> [f64; 3] {
            std::array::from_fn(|k| c[k].clamp(range[k].0, range[k].1))
        };
        if far {
            self.p.extend(on(&b[0]));
        }
        self.p.extend(b[..n].iter().flat_map(on));
        Some(())
    }

    /// Whether a layer, or a flat base, has about this colour already.
    fn has(&self, color: [f32; 3]) -> bool {
        let n = self.base();
        let near = |c: &[f64]| (0..3).all(|k| (c[k] - f64::from(color[k])).abs() < 4.0 / 255.0);
        let mut layers = self.p[n..].as_chunks::<GLAZE>().0.iter();
        (self.kind == Kind::Flat && near(&self.p)) || layers.any(|q| near(&q[6..]))
    }

    fn start(base: &FillModel, size: f64) -> Self {
        let (mut mids, mut stops) = (Vec::new(), Vec::new());
        let ends = base.stops();
        for (t, c) in &ends {
            stops.extend(c.map(f64::from));
            if *t > 0.0 && *t < 1.0 {
                mids.push(t.clamp(0.02, 0.98));
            }
        }
        if mids.is_empty() && ends.len() == 2 {
            mids.push(0.5);
            let half: Vec<f64> = (0..3).map(|k| 0.5 * (stops[k] + stops[3 + k])).collect();
            stops.splice(3..3, half);
        }
        let (kind, place) = match *base {
            FillModel::Linear { p0, p1, .. } => {
                let (dx, dy) = (p1.0 - p0.0, p1.1 - p0.1);
                let nn = (dx * dx + dy * dy).max(1e-9);
                let (a, b) = (dx / nn, dy / nn);
                (Kind::Linear, vec![a, b, -(a * p0.0 + b * p0.1)])
            }
            FillModel::Radial {
                c,
                r,
                aspect,
                angle,
                ..
            } => {
                let l = matrix(r.max(1.0), aspect, angle.det_sin_cos());
                (Kind::Radial, vec![c.0, c.1, l[0], l[1], l[2]])
            }
            ref flat => {
                mids.clear();
                stops = flat.representative().map(f64::from).to_vec();
                (Kind::Flat, Vec::new())
            }
        };
        Solver {
            kind,
            mids: mids.len(),
            highlight: Vec::new(),
            size,
            range: [(0.0, 1.0); 3],
            least_ramp: 0.0,
            p: [place, mids, stops].concat(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every derivative against a difference quotient, over a radial base with a middle stop
    /// under a highlight and a shading.
    #[test]
    fn derivatives_match_difference_quotients() {
        let base = FillModel::Radial {
            c: (20.0, 14.0),
            r: 40.0,
            c0: [0.9, 0.5, 0.2],
            c1: [0.3, 0.1, 0.4],
            interp: Interp::Srgb,
            aspect: 1.4,
            angle: 0.5,
            mids: vec![(0.4, [0.6, 0.6, 0.3])],
        };
        let mut s = Solver::start(&base, 64.0);
        for (highlight, x) in [(true, 18.0), (false, 30.0)] {
            let l = matrix(26.0, 1.3, 0.8f64.det_sin_cos());
            s.p.extend([x, 22.0, l[0], l[1], l[2], 0.2, 0.7, 0.4, 0.9]);
            s.highlight.push(highlight);
        }
        let mut jac = vec![[0.0; 3]; s.p.len()];
        for (x, y) in [(11.3, 9.7), (24.1, 30.2), (37.9, 17.4), (16.2, 21.3)] {
            s.color(x, y, [0.0; 3], Some(&mut jac));
            for i in 0..s.p.len() {
                let at = |d: f64| {
                    let mut t = s.clone();
                    t.p[i] += d;
                    t.color(x, y, [0.0; 3], None)
                };
                let (a, b) = (at(1e-6), at(-1e-6));
                for k in 0..3 {
                    let slope = (a[k] - b[k]) / 2e-6;
                    let gap = (jac[i][k] - slope).abs();
                    assert!(
                        gap < 1e-5 * (1.0 + slope.abs()),
                        "{i} {k} at {x},{y}: {gap}"
                    );
                }
            }
        }
    }

    #[test]
    fn an_ellipse_survives_the_way_to_its_matrix_and_back() {
        for (r, aspect, angle) in [(20.0, 1.0, 0.0), (35.0, 2.5, 0.7), (900.0, 60.0, -1.1)] {
            let l = matrix(r, aspect, f64::det_sin_cos(angle));
            let (r2, aspect2, angle2) = axes(&[0.0, 0.0, l[0], l[1], l[2]]);
            assert!((r2 / r - 1.0).abs() < 1e-6 && (aspect2 / aspect - 1.0).abs() < 1e-6);
            assert!(
                (angle2 - angle).abs() < 1e-6,
                "{angle} came back as {angle2}"
            );
        }
    }
}
