//! The colours of every gradient, settled on the pixels it paints.
//!
//! Runs once after [`super::share`]. The searches before it ask which gradient, and where: they
//! look at a sample of the pixels and forgive each a level and a half ([`FORGIVEN`]), which
//! leaves the colours a level off here and there. Over half a picture that shows more than an
//! edge does: the white page that a candle's glow runs out into came back as `#fffffe`
//! (`noto-emoji/emoji_u1f56f`, 512 px on white).
//!
//! # The method
//!
//! With the place, the offsets and the opacities held, all the colours `c_j` of a fill enter a
//! pixel linearly,
//!
//! `rgb(p) = Σ_j a_j(p) · c_j`, `a_j ≥ 0`, `Σ_j a_j = 1`:
//!
//! a stop's share of the way between its neighbours, dimmed by the layers over it. So the best
//! ones are one weighted least-squares problem per channel, in linear light for a gradient that
//! is mixed there. The weights are those of the robust loss that [`glaze`]'s solver minimises.
//!
//! It is solved twice. Where a gradient is level, before its first stop or after its last, the
//! pixels show that stop's colour alone, and on a clean image exactly as the artist wrote it:
//! the second time those are read off the pixels and held. Of the two and the colours the fill
//! came with, the ones with the least loss stay, all written as they will be, in 8 bits.
//!
//! # Measured
//!
//! On the gate's 29 icons with gradients: colour error -2.0 % at 512 px, -0.3 % at 128 px and
//! -2.0 % on JPEGs; the artist's outlines are met 9 % closer at 512 px, where a level's
//! difference decides which of two near colours a pixel is taken for.

use super::*;
use crate::gradient::eval::segment;
use rayon::prelude::*;

/// Rounds of the solve, each weighing the pixels by how far the last one left them.
const ROUNDS: usize = 3;
/// Most pixels of one fill that are looked at, spread over it.
const MOST: usize = 1 << 16;
/// How far a pixel may be from its fill before it counts for less, sRGB units, on an image
/// without noise.
const STRAY: f64 = 1.5 / 255.0;

/// Fewest pixels a level's colour is read from, and the furthest it may be from the fitted
/// one, sRGB units.
const LEAST: u32 = 24;
const SAME: f32 = 2.5 / 255.0;
/// A held colour's weight, pixels.
const HELD: f64 = 1e12;

/// Settle the colours of every gradient, those that share one together.
pub(super) fn settle(m: &mut Agglomeration) {
    let mut alike: Vec<Vec<usize>> = Vec::new();
    for c in (0..m.members.len()).filter(|&c| m.alive[c] && m.fits[c].model.is_gradient()) {
        match (alike.iter_mut()).find(|a| m.fits[a[0]].model == m.fits[c].model) {
            Some(a) => a.push(c),
            None => alike.push(vec![c]),
        }
    }
    let merged = &*m;
    let new: Vec<_> = alike.par_iter().map(|a| merged.recoloured(a)).collect();
    for (alike, model) in alike.iter().zip(new) {
        if let Some(model) = model {
            alike.iter().for_each(|&c| m.fits[c].model = model.clone());
        }
    }
}

impl Agglomeration<'_> {
    /// The fill of the components `alike` in better colours, if there are any.
    fn recoloured(&self, alike: &[usize]) -> Option<FillModel> {
        let f = &self.fitter;
        let mut px: Vec<usize> = Vec::new();
        for &c in alike {
            let inside = |q: usize| self.group[q] == c as u32;
            let own = self.members[c].iter().copied();
            px.extend(own.filter(|&p| f.is_evidence(p, inside)));
        }
        px.sort_unstable();
        let every = px.len().div_ceil(MOST).max(1);
        let px: Vec<usize> = px.into_iter().step_by(every).collect();
        let old = &self.fits[alike[0]].model;
        let mut mix = Mix::of(old, &px, f.rgb, f.w)?;
        let s2 = STRAY.max(f.sigma_noise).powi(2);
        let free = vec![false; mix.colors.len()];
        (0..ROUNDS).for_each(|_| mix.solve(s2, &free));
        let fitted = mix.model(old);
        let held = mix.hold_levels(&px, f.rgb);
        (0..ROUNDS).for_each(|_| mix.solve(s2, &held));
        let new = [fitted, mix.model(old)];
        let loss = |fill: &FillModel| -> f64 {
            let (fill, w) = (Mix::written(fill), f.w);
            let eval = fill.eval();
            px.iter()
                .map(|&p| {
                    let (own, is) = (f.rgb[p], eval.color_at((p % w) as f64, (p / w) as f64));
                    let r2: f64 = (0..3).map(|k| f64::from(own[k] - is[k]).powi(2)).sum();
                    (1.0 + r2 / s2).sqrt() - 1.0
                })
                .sum()
        };
        let least = loss(old);
        let new = new.map(|m| (loss(&m), m)).into_iter();
        let best = new.min_by(|a, b| a.0.total_cmp(&b.0))?;
        (best.0 < least).then_some(best.1)
    }
}

/// A fill as shares of its colours: its stops, then its layers'.
struct Mix {
    /// The colours, in the light they are mixed in.
    colors: Vec<[f64; 3]>,
    /// Per pixel, its colour in that light, and per channel how much sRGB one unit of it is.
    own: Vec<([f64; 3], [f64; 3])>,
    /// Which share of which colour is in a pixel, one pixel after the other.
    shares: Vec<(usize, f64)>,
    /// Where each pixel's begin, and the end.
    from: Vec<usize>,
    linear: bool,
}

impl Mix {
    /// `None` for a fill with layers over a base mixed in linear light: they mix in sRGB.
    fn of(fill: &FillModel, px: &[usize], rgb: &[[f32; 3]], w: usize) -> Option<Self> {
        let (glazes, base) = match fill {
            FillModel::Glazed { base, glazes } => (&glazes[..], &**base),
            _ => (&[][..], fill),
        };
        let (mids, linear) = match base {
            FillModel::Flat(_) | FillModel::Glazed { .. } => (&[][..], false),
            FillModel::Linear { mids, interp, .. } | FillModel::Radial { mids, interp, .. } => {
                (&mids[..], *interp == Interp::LinearRgb)
            }
        };
        if linear && !glazes.is_empty() {
            return None;
        }
        let light = |c: [f32; 3]| if linear { to_lin(c) } else { c.map(f64::from) };
        let stops = base.stops();
        let mut colors: Vec<[f64; 3]> = stops.iter().map(|s| light(s.1)).collect();
        colors.extend(glazes.iter().map(|g| light(g.color)));
        let turns: Vec<_> = glazes.iter().map(Glaze::sin_cos).collect();
        let eval = base.eval();
        let (mut own, mut shares, mut from) = (Vec::new(), Vec::new(), vec![0]);
        for &p in px {
            let (x, y) = ((p % w) as f64, (p / w) as f64);
            let first = shares.len();
            let (i, u) = segment(mids, eval.t_at(x, y));
            shares.push((i, 1.0 - u));
            if stops.len() > 1 {
                shares.push((i + 1, u));
            }
            for (j, (g, &turn)) in glazes.iter().zip(&turns).enumerate() {
                let a = g.opacity_at(x, y, turn);
                if a > 0.0 {
                    shares[first..].iter_mut().for_each(|s| s.1 *= 1.0 - a);
                    shares.push((stops.len() + j, a));
                }
            }
            from.push(shares.len());
            let seen = light(rgb[p]);
            let slope = |v: f64| match linear {
                // The derivative of the sRGB curve, whose toe is a line.
                true if v > 0.003_130_8 => 1.055 / 2.4 * v.det_powf(1.0 / 2.4 - 1.0),
                true => 12.92,
                false => 1.0,
            };
            own.push((seen, seen.map(slope)));
        }
        Some(Self {
            colors,
            own,
            shares,
            from,
            linear,
        })
    }

    /// One round: the colours that minimise the squared misfit, the pixels weighed by how far
    /// the present ones are off, `s2` being the square of how far they may be at full weight.
    /// Each present colour counts as one pixel more, so that a stop no pixel shows stays, and
    /// a `held` one as very many.
    fn solve(&mut self, s2: f64, held: &[bool]) {
        let n = self.colors.len();
        let mut a = vec![[0.0; 3]; n * n];
        let mut b = self.colors.clone();
        (0..n).for_each(|j| a[j * n + j] = [1.0; 3]);
        for (q, (seen, slope)) in self.own.iter().enumerate() {
            let shares = &self.shares[self.from[q]..self.from[q + 1]];
            let r2: f64 = (0..3)
                .map(|k| {
                    let is: f64 = shares.iter().map(|&(j, s)| s * self.colors[j][k]).sum();
                    ((seen[k] - is) * slope[k]).powi(2)
                })
                .sum();
            let robust = 1.0 / (1.0 + r2 / s2).sqrt();
            let weight = slope.map(|g| robust * g * g);
            for &(i, s) in shares {
                for &(j, t) in shares {
                    (0..3).for_each(|k| a[i * n + j][k] += weight[k] * s * t);
                }
                (0..3).for_each(|k| b[i][k] += weight[k] * s * seen[k]);
            }
        }
        for j in (0..n).filter(|&j| held[j]) {
            a[j * n + j] = [HELD; 3];
            b[j] = self.colors[j].map(|v| v * HELD);
        }
        // Gaussian elimination; the matrix is positive definite, so no pivot is small.
        for i in 0..n {
            for r in i + 1..n {
                for k in 0..3 {
                    let f = a[r * n + i][k] / a[i * n + i][k];
                    (i..n).for_each(|c| a[r * n + c][k] -= f * a[i * n + c][k]);
                    b[r][k] -= f * b[i][k];
                }
            }
        }
        for i in (0..n).rev() {
            for k in 0..3 {
                let done: f64 = (i + 1..n).map(|c| a[i * n + c][k] * b[c][k]).sum();
                b[i][k] = ((b[i][k] - done) / a[i * n + i][k]).clamp(0.0, 1.0);
            }
        }
        self.colors = b;
    }

    /// Take each colour that enough pixels show alone from them, their median, and say which
    /// those are. One that is far from the fitted colour is another thing in the way.
    fn hold_levels(&mut self, px: &[usize], rgb: &[[f32; 3]]) -> Vec<bool> {
        let mut seen = vec![[[0u32; 256]; 3]; self.colors.len()];
        for (q, &p) in px.iter().enumerate() {
            let shares = &self.shares[self.from[q]..self.from[q + 1]];
            if let Some(&(j, _)) = shares.iter().find(|s| s.1 >= 0.999) {
                (0..3).for_each(|k| seen[j][k][(rgb[p][k] * 255.0).round() as usize] += 1);
            }
        }
        let median = |of: &[u32; 256]| {
            let n: u32 = of.iter().sum();
            let mut below = 0;
            let at = of.iter().position(|v| {
                below += v;
                2 * below >= n
            });
            at.unwrap_or(0) as f32 / 255.0
        };
        let linear = self.linear;
        (self.colors.iter_mut().zip(&seen))
            .map(|(c, seen)| {
                let level = seen.each_ref().map(median);
                let now = if linear {
                    to_srgb(*c)
                } else {
                    c.map(|v| v as f32)
                };
                let near = (0..3).all(|k| (level[k] - now[k]).abs() <= SAME);
                let hold = near && seen[0].iter().sum::<u32>() >= LEAST;
                if hold {
                    *c = if linear {
                        to_lin(level)
                    } else {
                        level.map(f64::from)
                    };
                }
                hold
            })
            .collect()
    }

    /// `like` in these colours.
    fn model(&self, like: &FillModel) -> FillModel {
        let srgb = |c: [f64; 3]| {
            if self.linear {
                to_srgb(c)
            } else {
                c.map(|v| v as f32)
            }
        };
        Self::painted(like, |i, _| srgb(self.colors[i]))
    }

    /// `fill` as the file will have it.
    fn written(fill: &FillModel) -> FillModel {
        Self::painted(fill, |_, c| c.map(|v| (v * 255.0).round() / 255.0))
    }

    /// `fill` with every colour, stops first and then layers', put through `new`.
    fn painted(fill: &FillModel, new: impl Fn(usize, [f32; 3]) -> [f32; 3]) -> FillModel {
        let stops: Vec<[f32; 3]> = (fill.stops().iter().enumerate())
            .map(|(i, s)| new(i, s.1))
            .collect();
        let mut out = fill.clone();
        let base = match &mut out {
            FillModel::Glazed { base, glazes } => {
                for (j, g) in glazes.iter_mut().enumerate() {
                    g.color = new(stops.len() + j, g.color);
                }
                &mut **base
            }
            _ => &mut out,
        };
        match base {
            FillModel::Flat(c) => *c = stops[0],
            FillModel::Glazed { .. } => {}
            FillModel::Linear { c0, c1, mids, .. } | FillModel::Radial { c0, c1, mids, .. } => {
                (*c0, *c1) = (stops[0], stops[stops.len() - 1]);
                mids.iter_mut().zip(&stops[1..]).for_each(|(m, c)| m.1 = *c);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gradient::Glaze;

    /// The colours of a fill come back from its own pixels, whatever they started as: of a
    /// gradient with stops between its ends, of one mixed in linear light, and of see-through
    /// layers over a base.
    #[test]
    fn the_colours_come_back_from_the_pixels() {
        let (w, h) = (64usize, 48usize);
        let color = |c: [u8; 3]| c.map(|v| f32::from(v) / 255.0);
        let ramp = |interp| FillModel::Linear {
            p0: (6.0, 4.0),
            p1: (56.0, 40.0),
            c0: color([230, 102, 51]),
            c1: color([26, 128, 204]),
            interp,
            mids: vec![(0.3, color([179, 178, 25])), (0.8, color([51, 50, 77]))],
        };
        let glaze = |c, r, highlight| Glaze {
            c,
            r,
            aspect: 0.7,
            angle: 0.4,
            color: color([242, 230, 128]),
            from: 0.2,
            highlight,
        };
        let layered = FillModel::Glazed {
            base: Box::new(ramp(Interp::Srgb)),
            glazes: vec![
                glaze((20.0, 16.0), 26.0, true),
                glaze((30.0, 22.0), 60.0, false),
            ],
        };
        for fill in [ramp(Interp::Srgb), ramp(Interp::LinearRgb), layered] {
            let eval = fill.eval();
            let px: Vec<usize> = (0..w * h).collect();
            let at = |&p: &usize| eval.color_at((p % w) as f64, (p / w) as f64);
            let rgb: Vec<[f32; 3]> = px.iter().map(at).collect();
            let start = Mix::painted(&fill, |_, c| c.map(|v| (v + 0.04).min(1.0)));
            let mut mix = Mix::of(&start, &px, &rgb, w).unwrap();
            let free = vec![false; mix.colors.len()];
            (0..ROUNDS).for_each(|_| mix.solve(STRAY * STRAY, &free));
            let (got, want) = (Mix::written(&mix.model(&start)), Mix::written(&fill));
            assert_eq!(got, want);
        }
    }
}
