//! The ramp fitters: flat, linear, circular and elliptical radial.
//!
//! Each fitter takes a region's [`Samples`] and the samples' colours in one fitting space
//! (`cols`: linear light or sRGB, both 0..1, see [`Interp`]) and returns one
//! [`FillModel`] with two end stops, or `None` when the region cannot support that model.
//! Scoring, the choice between models and the multi-stop refinement happen in the parent
//! module ([`super::fit_samples`]); these functions only place the geometry and the
//! stops. Every ramp reduces to the same one-dimensional problem once its geometry is
//! fixed: a scalar coordinate `t` per sample (distance along an axis, or from a centre)
//! and a least-squares line `colour = a + g·t` per channel ([`fit_1d`]). The fitters
//! differ in how they search for the geometry that makes that line fit best.
//!
//! The profile-aware radial search ([`profile`]) scores circular and elliptical geometries
//! under a continuous piecewise-linear profile instead of a line ([`Resid1d::finish_spline`])
//! and refines them by Levenberg–Marquardt; [`restop_radial`] puts the stops of each fitting
//! space on the geometry it finds (research prototype A10's part `profile`, the default
//! since Wave B).
//!
//! Positions are pixel centres, px. Moved out of `gradient.rs` unchanged, to keep that
//! file under the workspace's line cap.

use super::*;
use inkvec_core::math::DetMath;

/// Least squares of `colour = a + g·t` per channel.
///
/// Ordinary least squares on centred moments: with `t̄`, `c̄` the means,
/// `S_tt = Σ (t_i − t̄)²`, `S_tc = Σ (t_i − t̄)(c_i − c̄)` and `S_cc = Σ (c_i − c̄)²`
/// per channel, the slope is `g = S_tc / S_tt`, the intercept `a = c̄ − g·t̄`, and the
/// residual sum of squares `S_cc − g²·S_tt` (clamped at 0 against rounding).
///
/// Returns the residual summed over the three channels, `a` and `g`. When `t` has no
/// spread (`S_tt ≤ 1e-12`) the slope is 0 and the line is the mean colour. An empty
/// input divides by zero and yields NaN; callers guarantee at least
/// [`MIN_GRADIENT_PIXELS`] samples.
pub(super) fn fit_1d(cols: &[[f64; 3]], t: &[f64]) -> (f64, [f64; 3], [f64; 3]) {
    let n = cols.len() as f64;
    let tbar = t.iter().sum::<f64>() / n;
    let cbar = mean3(cols);
    let mut stt = 0.0;
    let mut stc = [0.0; 3];
    let mut scc = [0.0; 3];
    for (c, &ti) in cols.iter().zip(t) {
        let dt = ti - tbar;
        stt += dt * dt;
        for k in 0..3 {
            let dc = c[k] - cbar[k];
            stc[k] += dt * dc;
            scc[k] += dc * dc;
        }
    }
    let mut g = [0.0; 3];
    let mut a = [0.0; 3];
    let mut resid = 0.0;
    for k in 0..3 {
        g[k] = if stt > 1e-12 { stc[k] / stt } else { 0.0 };
        a[k] = cbar[k] - g[k] * tbar;
        resid += (scc[k] - g[k] * g[k] * stt).max(0.0);
    }
    (resid, a, g)
}

/// Knots of the spline profile score ([`Resid1d::finish_spline`]), uniform over the
/// subsample's range of `t`: seven pieces, enough to bend at a clamp and at both ends of a
/// bump (97 % of the corpus's artist gradients have at most four stops), few enough that a
/// 1024-sample search does not fit noise. The round-2 research measured this value
/// (`INKVEC_R2_SPLINE`, 2ca274f); it was not tuned.
pub(super) const SPLINE_KNOTS: usize = 8;

mod profile;
pub(super) use profile::profile_geometries;

/// The half of [`fit_1d`] a centre search recomputes for nothing.
///
/// `fit_1d` forms five sums. Two of them -- the colour mean and the per-channel colour
/// variance -- are properties of the samples alone and do not mention `t`, so a search
/// that moves a centre, an angle or an aspect around recomputes the same two numbers on
/// every evaluation. There are up to 600 of those for a circular gradient and 836 for an
/// elliptical one, on a subsample of a thousand pixels: the elliptical fit was 663 ms of
/// the 683 ms `merge_bands` spent on one emoji.
///
/// So they are formed once, here, over the same slice in the same order -- and the sums
/// that do depend on the geometry are formed exactly as `fit_1d` forms them. Every number
/// is bit for bit the one the search would have arrived at anyway; only the arithmetic
/// that was redundant is gone. The distances land in a buffer the struct owns, which also
/// retires one allocation per evaluation.
pub(super) struct Resid1d<'a> {
    /// The sample coordinates, gathered contiguous: the search reads them once per
    /// evaluation and the stride made every read a scattered one.
    xs: Vec<f64>,
    ys: Vec<f64>,
    /// The subsample's colours in the fitting space, parallel to `xs`/`ys`.
    cols: &'a [[f64; 3]],
    /// Per-channel mean colour `c̄`.
    cbar: [f64; 3],
    /// Per-channel `S_cc = Σ (c_i − c̄)²`.
    scc: [f64; 3],
    /// Scratch: the geometric coordinate `t_i` of each sample for the current candidate.
    t: Vec<f64>,
}

impl<'a> Resid1d<'a> {
    /// Precompute the geometry-free sums over the samples `idx` of `s`, whose colours
    /// `cols` must be given in the same order (`cols[j]` belongs to sample `idx[j]`).
    pub(super) fn new(s: &Samples, idx: &[usize], cols: &'a [[f64; 3]]) -> Self {
        let cbar = mean3(cols);
        let mut scc = [0.0; 3];
        for c in cols {
            for k in 0..3 {
                let dc = c[k] - cbar[k];
                scc[k] += dc * dc;
            }
        }
        Self {
            xs: idx.iter().map(|&i| s.x[i]).collect(),
            ys: idx.iter().map(|&i| s.y[i]).collect(),
            cols,
            cbar,
            scc,
            t: vec![0.0; idx.len()],
        }
    }

    /// The 1-D residual with `t_i = |P_i − c|`, the Euclidean distance to a candidate
    /// centre `c` (px): the residual a circular gradient centred there would leave.
    pub(super) fn radial(&mut self, c: (f64, f64)) -> f64 {
        for j in 0..self.t.len() {
            self.t[j] = ((self.xs[j] - c.0).powi(2) + (self.ys[j] - c.1).powi(2)).sqrt();
        }
        self.finish()
    }

    /// The 1-D residual with `t_i` the elliptical distance about `c` in the frame
    /// `(angle, aspect)`: `u = dx·cos + dy·sin`, `v = (−dx·sin + dy·cos)·k`,
    /// `t = √(u² + v²)`, where `(dx, dy) = P_i − c`, `sn`/`cs` are the angle's sine and
    /// cosine, and `k` is the aspect. This is [`super::eval::radial_t_rot`] before its
    /// division by the radius, which a line fit absorbs into its slope.
    pub(super) fn elliptic(&mut self, c: (f64, f64), sn: f64, cs: f64, k: f64) -> f64 {
        self.elliptic_t(c, sn, cs, k);
        self.finish()
    }

    /// Fill `self.t` with the elliptical distances of [`Resid1d::elliptic`], without
    /// scoring them. The arithmetic of that method, moved here unchanged so the spline
    /// score ([`profile`]) can share it.
    fn elliptic_t(&mut self, c: (f64, f64), sn: f64, cs: f64, k: f64) {
        for j in 0..self.t.len() {
            let (dx, dy) = (self.xs[j] - c.0, self.ys[j] - c.1);
            let u = dx * cs + dy * sn;
            let v = (-dx * sn + dy * cs) * k;
            self.t[j] = (u * u + v * v).sqrt();
        }
    }

    /// The residual of the least-squares line through `(t, colour)`, the `.0` of `fit_1d`:
    /// `Σ_ch max(S_cc − S_tc²/S_tt, 0)` with `S_tc`, `S_tt` formed from the current `t`.
    fn finish(&self) -> f64 {
        let n = self.cols.len() as f64;
        let tbar = self.t.iter().sum::<f64>() / n;
        let mut stt = 0.0;
        let mut stc = [0.0; 3];
        for (c, &ti) in self.cols.iter().zip(&self.t) {
            let dt = ti - tbar;
            stt += dt * dt;
            for k in 0..3 {
                stc[k] += dt * (c[k] - self.cbar[k]);
            }
        }
        let mut resid = 0.0;
        for k in 0..3 {
            let g = if stt > 1e-12 { stc[k] / stt } else { 0.0 };
            resid += (self.scc[k] - g * g * stt).max(0.0);
        }
        resid
    }

    /// The residual of the least-squares continuous piecewise-linear profile through
    /// `(t, colour)`: the spline score of the profile-aware search ([`profile`]).
    ///
    /// Model: `K =` [`SPLINE_KNOTS`] knots `τ_j = lo + j·h`, `h = (hi − lo)/(K − 1)`, over
    /// the range `[lo, hi]` of the current `t`; a sample at `u = (t − lo)/h`, in piece
    /// `j = ⌊u⌋` at fraction `f = u − j`, is predicted `(1 − f)·x_j + f·x_{j+1}` per
    /// channel (the hat basis, which spans the constants, so the colours can be centred on
    /// `c̄` without changing the residual). The normal equations `AᵀA x = Aᵀc` are
    /// tridiagonal -- diagonal `d_j = Σ w_j²`, off-diagonal `e_j = Σ (1−f)·f` coupling `j`
    /// and `j+1`, right-hand side `b_j = Σ w_j·(c − c̄)` -- and are solved per channel by
    /// the Thomas algorithm with a 1e-9 ridge on the diagonal (a knot no sample reaches
    /// gets 0 instead of a singular pivot). The residual is then `Σ_ch (S_cc − xᵀb)`,
    /// clamped at 0 against rounding, with `S_cc` the centred colour variance already held
    /// in `self`.
    ///
    /// Why: this is the variable-projection functional (Golub & Pereyra 1973,
    /// doi:10.1137/0710036) for a richer, still linear, profile family. A clamped artist
    /// profile -- a flat core and a ramp at the rim -- is fitted by it nearly exactly at
    /// the true centre and worse elsewhere, where the straight line's residual is lowest
    /// wherever a straight ramp fits the region best. Inspired by Chakraborty et al. 2025
    /// (doi:10.1111/cgf.70055) §3.3, whose radial geometry does not depend on the profile
    /// at all; ours searches the geometry by this residual ([`profile`]). The stops
    /// the model finally carries are still fitted afterwards (two by [`fit_1d`], interior
    /// ones by `fit_mid_stops`): the spline only chooses the geometry.
    ///
    /// Edge cases: all `t` equal (a single point or a ring of zero width) gives the total
    /// variance, as a line through one abscissa would. Cost O(n + K) per call, on the
    /// stack; `n` is at most [`CENTRE_SEARCH_SAMPLES`].
    fn finish_spline(&self) -> f64 {
        const K: usize = SPLINE_KNOTS;
        let total: f64 = self.scc.iter().sum();
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for &t in &self.t {
            lo = lo.min(t);
            hi = hi.max(t);
        }
        // No spread in `t` (also no samples: then `hi − lo` is −∞).
        if hi - lo <= 1e-9 {
            return total;
        }
        let h = (hi - lo) / (K - 1) as f64;
        // The last knot's index, minus a whisker, so `t = hi` falls in the last piece
        // with f = 1 rather than one past it.
        let u_max = (K - 1) as f64 - 1e-12;
        let mut d = [0.0f64; K];
        let mut e = [0.0f64; K];
        let mut b = [[0.0f64; 3]; K];
        for (c, &t) in self.cols.iter().zip(&self.t) {
            let u = ((t - lo) / h).min(u_max);
            let j = u as usize; // u ≥ 0, so this is ⌊u⌋, and j ≤ K − 2
            let f = u - j as f64;
            let (w0, w1) = (1.0 - f, f);
            d[j] += w0 * w0;
            d[j + 1] += w1 * w1;
            e[j] += w0 * w1;
            for ch in 0..3 {
                let dc = c[ch] - self.cbar[ch];
                b[j][ch] += w0 * dc;
                b[j + 1][ch] += w1 * dc;
            }
        }
        for v in d.iter_mut() {
            *v += 1e-9;
        }
        // Thomas algorithm: forward sweep (cp, dp), back substitution, per channel. The
        // modified pivots `m` depend only on the matrix, so they are shared by the three
        // channels.
        let mut cp = [0.0f64; K];
        let mut m = [0.0f64; K];
        m[0] = d[0];
        cp[0] = e[0] / m[0];
        for i in 1..K {
            m[i] = d[i] - e[i - 1] * cp[i - 1];
            cp[i] = if i + 1 < K { e[i] / m[i] } else { 0.0 };
        }
        let mut explained = 0.0;
        for ch in 0..3 {
            let mut dp = [0.0f64; K];
            dp[0] = b[0][ch] / m[0];
            for i in 1..K {
                dp[i] = (b[i][ch] - e[i - 1] * dp[i - 1]) / m[i];
            }
            let mut x = [0.0f64; K];
            x[K - 1] = dp[K - 1];
            for i in (0..K - 1).rev() {
                x[i] = dp[i] - cp[i] * x[i + 1];
            }
            for i in 0..K {
                explained += x[i] * b[i][ch];
            }
        }
        (total - explained).max(0.0)
    }
}

/// The flat fill: the per-channel median of the samples' sRGB colours, over a strided
/// subsample of at most [`fit_cap`] samples. No samples gives black.
///
/// Not the mean in linear light, the average of the light the region emits, although
/// that is the physically natural choice. The flat model is scored by the same sRGB
/// residual as every other candidate, so it has to be the colour that minimises that
/// residual, not the linear-light mean converted back: for a dark region with a few light outliers (blend pixels the evidence test
/// let through, a lost dot) the linear mean lands at a grey no pixel has, every pure
/// pixel then pays for the outliers, and a gradient that puts the true colour in the
/// middle and the outliers at its rim wins on solid black (luanti: flat fitted at 0.16
/// on a region whose interior is 0.00). The per-channel sRGB median is a robust estimate
/// of the sRGB residual's optimum: a minority of outliers cannot move it, and on a clean
/// region it agrees with the sRGB mean that would minimise the squared residual exactly.
pub(super) fn fit_flat(s: &Samples) -> FillModel {
    let n = s.len();
    if n == 0 {
        return FillModel::Flat([0.0; 3]);
    }
    let stride = (n / fit_cap()).max(1);
    let mut c = [0.0f32; 3];
    for k in 0..3 {
        let mut v: Vec<f32> = (0..n).step_by(stride).map(|i| s.srgb[i][k]).collect();
        let m = v.len() / 2;
        let (_, med, _) = v.select_nth_unstable_by(m, |a, b| a.total_cmp(b));
        c[k] = *med;
    }
    FillModel::Flat(c)
}

/// Linear gradient: axis by PCA of the colour-versus-position slope, direction refined
/// by golden-section search on the exact 1-D residual, stops by least squares.
///
/// The full affine model `colour = a + B·(x, y)` is a 3x2 slope matrix `B`; a linear
/// gradient is the rank-1 case where every channel varies along one direction. The top
/// right-singular vector of `B` is that direction's PCA estimate. Given the direction,
/// the residual of the 1-D fit is a closed form in the second moments, so refining the
/// angle costs nothing per step: a coarse scan around the PCA angle guards against the
/// estimate being poor when the channels disagree, and golden section finishes it.
///
/// In symbols, with positions centred on the centroid `(x̄, ȳ)` and colours on `c̄`:
///
/// * second moments `Sxx, Sxy, Syy` of position and `Sxc, Syc, Scc` per channel;
/// * affine slope per channel `(Bx, By) = [Sxx Sxy; Sxy Syy]⁻¹ (Sxc, Syc)`;
/// * seed angle `θ0 = ½·atan2(2·M01, M00 − M11)` with `M = Σ_ch (Bx, By)ᵀ(Bx, By)`,
///   the leading eigenvector of the 2x2 matrix `M`;
/// * residual along direction `d = (cos θ, sin θ)`:
///   `R(θ) = Σ_ch Scc − Σ_ch (d·(Sxc, Syc))² / (dᵀ S d)`, the unexplained variance of
///   the best line in `t = d·(P − P̄)`;
/// * scan `θ0 ± 45°` in 1° steps, then 40 golden-section steps within ±1° of the best.
///
/// The stops are the line's values at the extreme projections `t_min`, `t_max`, and the
/// axis runs between the corresponding points, so the gradient spans exactly the region.
/// `None` when there are fewer than [`MIN_GRADIENT_PIXELS`] samples, the positions are
/// collinear (a 1-pixel line has no 2-D axis), or the projections have no spread.
pub(super) fn fit_linear(s: &Samples, cols: &[[f64; 3]], space: Interp) -> Option<FillModel> {
    let n = s.len();
    if n < MIN_GRADIENT_PIXELS {
        return None;
    }
    let (xc, yc) = s.centroid();
    let cbar = mean3(cols);
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    let mut sxc = [0.0; 3];
    let mut syc = [0.0; 3];
    let mut scc = [0.0; 3];
    for (i, c) in cols.iter().enumerate() {
        let (dx, dy) = (s.x[i] - xc, s.y[i] - yc);
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
        for k in 0..3 {
            let dc = c[k] - cbar[k];
            sxc[k] += dx * dc;
            syc[k] += dy * dc;
            scc[k] += dc * dc;
        }
    }
    let det = sxx * syy - sxy * sxy;
    if det <= 1e-9 * (sxx + syy).powi(2) {
        return None; // positions collinear: no 2-D axis to find
    }

    // PCA of the affine slope matrix.
    let (mut m00, mut m01, mut m11) = (0.0, 0.0, 0.0);
    for k in 0..3 {
        let bx = (syy * sxc[k] - sxy * syc[k]) / det;
        let by = (sxx * syc[k] - sxy * sxc[k]) / det;
        m00 += bx * bx;
        m01 += bx * by;
        m11 += by * by;
    }
    let theta0 = 0.5 * (2.0 * m01).det_atan2(m00 - m11);

    // Exact residual of the 1-D fit along direction theta, from the moments.
    let resid = |theta: f64| -> f64 {
        let (c, sn) = (theta.det_cos(), theta.det_sin());
        let sss = c * c * sxx + 2.0 * c * sn * sxy + sn * sn * syy;
        if sss <= 1e-12 {
            return f64::MAX;
        }
        let mut explained = 0.0;
        for k in 0..3 {
            let ssc = c * sxc[k] + sn * syc[k];
            explained += ssc * ssc / sss;
        }
        scc.iter().sum::<f64>() - explained
    };

    let deg = std::f64::consts::PI / 180.0;
    let mut best = (theta0, resid(theta0));
    for k in -45..=45 {
        let th = theta0 + k as f64 * deg;
        let r = resid(th);
        if r < best.1 {
            best = (th, r);
        }
    }
    let (mut lo, mut hi) = (best.0 - deg, best.0 + deg);
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    let (mut a, mut b) = (hi - phi * (hi - lo), lo + phi * (hi - lo));
    let (mut fa, mut fb) = (resid(a), resid(b));
    for _ in 0..40 {
        if fa < fb {
            hi = b;
            b = a;
            fb = fa;
            a = hi - phi * (hi - lo);
            fa = resid(a);
        } else {
            lo = a;
            a = b;
            fa = fb;
            b = lo + phi * (hi - lo);
            fb = resid(b);
        }
    }
    let theta = 0.5 * (lo + hi);
    let (dc, ds) = (theta.det_cos(), theta.det_sin());

    let t: Vec<f64> = (0..n)
        .map(|i| (s.x[i] - xc) * dc + (s.y[i] - yc) * ds)
        .collect();
    let smin = t.iter().cloned().fold(f64::MAX, f64::min);
    let smax = t.iter().cloned().fold(f64::MIN, f64::max);
    if smax - smin < 1e-6 {
        return None;
    }
    let (_, a, g) = fit_1d(cols, &t);
    let at = |sv: f64| [a[0] + g[0] * sv, a[1] + g[1] * sv, a[2] + g[2] * sv];
    Some(FillModel::Linear {
        p0: (xc + smin * dc, yc + smin * ds),
        p1: (xc + smax * dc, yc + smax * ds),
        c0: from_space(at(smin), space),
        c1: from_space(at(smax), space),
        interp: space,
        mids: Vec::new(),
    })
}

/// Principal direction of the colours, by power iteration on their covariance.
///
/// Forms the 3x3 scatter matrix `C = Σ_i (c_i − c̄)(c_i − c̄)ᵀ` of the colours (in
/// whatever space `cols` is in) and iterates `v ← C v / |C v|` thirty times from the grey
/// direction `(1, 1, 1)/√3`. The result is a unit vector; its sign is arbitrary. `None`
/// when the colours have no variance (trace of `C` ≤ 1e-12) or the iterate collapses,
/// i.e. every colour difference is orthogonal to the start vector's image. Used by
/// [`fit_radial`] to reduce colour to one scalar whose spatial gradient points at the
/// centre.
pub(super) fn color_axis(cols: &[[f64; 3]]) -> Option<[f64; 3]> {
    let cbar = mean3(cols);
    let mut cov = [[0.0f64; 3]; 3];
    for c in cols {
        let d = [c[0] - cbar[0], c[1] - cbar[1], c[2] - cbar[2]];
        for (i, row) in cov.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v += d[i] * d[j];
            }
        }
    }
    let trace = cov[0][0] + cov[1][1] + cov[2][2];
    if trace <= 1e-12 {
        return None;
    }
    let mut v = [1.0 / 3.0f64.sqrt(); 3];
    for _ in 0..30 {
        let mut nv = [0.0; 3];
        for i in 0..3 {
            for j in 0..3 {
                nv[i] += cov[i][j] * v[j];
            }
        }
        let norm = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt();
        if norm <= 1e-15 {
            return None;
        }
        v = [nv[0] / norm, nv[1] / norm, nv[2] / norm];
    }
    Some(v)
}

/// The weighted least-squares point nearest every gradient line of the scalar field `f`
/// (one value per sample), the seed of [`fit_radial`]'s centre search; see there for the
/// formula. `None` when the 2x2 system is near singular (`det ≤ 1e-9·trace²`), which
/// happens when the lines are all parallel (the data is a linear ramp) or there are none.
fn gradient_line_centre(s: &Samples, f: &[f64], w: usize) -> Option<(f64, f64)> {
    let n = s.len();
    // Weighted least squares for the point nearest all gradient lines.
    let (mut a00, mut a01, mut a11, mut b0, mut b1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let stride = (n / fit_cap()).max(1);
    for i in (0..n).step_by(stride) {
        let p = s.px[i];
        let x = p % w;
        if x == 0 || p < w {
            continue;
        }
        let (Some(l), Some(r), Some(u), Some(d)) = (
            s.sample_at(p - 1),
            s.sample_at(p + 1),
            s.sample_at(p - w),
            s.sample_at(p + w),
        ) else {
            continue;
        };
        let gx = 0.5 * (f[r] - f[l]);
        let gy = 0.5 * (f[d] - f[u]);
        let mag = (gx * gx + gy * gy).sqrt();
        if mag <= 1e-9 {
            continue;
        }
        // Perpendicular to the gradient: distance of C from the line through P along g.
        let (nx, ny) = (-gy / mag, gx / mag);
        let rhs = nx * s.x[i] + ny * s.y[i];
        a00 += mag * nx * nx;
        a01 += mag * nx * ny;
        a11 += mag * ny * ny;
        b0 += mag * nx * rhs;
        b1 += mag * ny * rhs;
    }
    let det = a00 * a11 - a01 * a01;
    if det > 1e-9 * (a00 + a11).powi(2) {
        Some(((a11 * b0 - a01 * b1) / det, (a00 * b1 - a01 * b0) / det))
    } else {
        None
    }
}

/// Radial gradient: centre by a weighted least-squares intersection of the gradient
/// lines, refined by pattern search on the exact 1-D residual; stops by least squares.
///
/// In a radial gradient the spatial gradient of any scalar function of colour points at
/// (or away from) the centre, so every interior pixel with a measurable gradient
/// contributes a line the centre must lie on. The centre that minimises the weighted
/// squared distance to all of those lines is a 2x2 linear solve. That estimate is then
/// polished by pattern search on the residual of `colour = a + g·|P - C|`, which is a
/// 1-D least squares per candidate centre.
///
/// The centre is confined to within one bounding-box width of the region. Any radial
/// gradient with its centre farther out than that is, across this region, a linear
/// gradient — and should be described as one.
///
/// In symbols: `f_i = c_i·v` is each colour projected on the principal colour axis `v`
/// ([`color_axis`]); `g_i = (∂f/∂x, ∂f/∂y)` its central difference (only at samples whose
/// four neighbours are samples); `n_i = (−g_y, g_x)/|g_i|` the normal to the gradient
/// line through `P_i`. The centre minimises `Σ_i |g_i| (n_i·(C − P_i))²`, whose normal
/// equations are the 2x2 system `A C = b` with `A = Σ |g| n nᵀ`, `b = Σ |g| n (n·P)`.
/// When `A` is near singular (all lines parallel: the data is a linear ramp) the start
/// is the centroid. The pattern search then tries steps of 4 px along the eight compass
/// directions, halves the step whenever none improves the residual, and stops below
/// 0.03 px or after 600 evaluations, each on at most [`CENTRE_SEARCH_SAMPLES`] samples.
///
/// The radius `r` is the largest sample distance from the centre, so the whole region
/// lies inside `t ∈ [0, 1]`; the stops are the fitted line at `ρ = 0` and `ρ = r`.
/// `None` below [`MIN_GRADIENT_PIXELS`] samples, with no colour variance, or when
/// `r < 0.5` px. `w` is the image width, to find neighbours by pixel index.
pub(super) fn fit_radial(
    s: &Samples,
    cols: &[[f64; 3]],
    space: Interp,
    w: usize,
) -> Option<FillModel> {
    let n = s.len();
    if n < MIN_GRADIENT_PIXELS {
        return None;
    }
    let axis = color_axis(cols)?;
    let f: Vec<f64> = cols
        .iter()
        .map(|c| c[0] * axis[0] + c[1] * axis[1] + c[2] * axis[2])
        .collect();

    let c = gradient_line_centre(s, &f, w).unwrap_or_else(|| s.centroid());

    let xmin = s.x.iter().cloned().fold(f64::MAX, f64::min);
    let xmax = s.x.iter().cloned().fold(f64::MIN, f64::max);
    let ymin = s.y.iter().cloned().fold(f64::MAX, f64::min);
    let ymax = s.y.iter().cloned().fold(f64::MIN, f64::max);
    let (bw, bh) = ((xmax - xmin).max(4.0), (ymax - ymin).max(4.0));
    let clamp = |p: (f64, f64)| {
        (
            p.0.clamp(xmin - bw, xmax + bw),
            p.1.clamp(ymin - bh, ymax + bh),
        )
    };

    let radii = |c: (f64, f64)| -> Vec<f64> {
        (0..n)
            .map(|i| ((s.x[i] - c.0).powi(2) + (s.y[i] - c.1).powi(2)).sqrt())
            .collect()
    };
    // The centre search evaluates its residual up to six hundred times; on a strided
    // subsample each evaluation is O(MAX_FIT_SAMPLES) instead of O(n). The final fit
    // below still uses every pixel.
    let cstride = (n / CENTRE_SEARCH_SAMPLES).max(1);
    let idx: Vec<usize> = (0..n).step_by(cstride).collect();
    let cols_sub: Vec<[f64; 3]> = idx.iter().map(|&i| cols[i]).collect();
    let mut rz = Resid1d::new(s, &idx, &cols_sub);

    let c = radial_search(&mut rz, c, clamp);

    let rho = radii(c);
    let r = rho.iter().cloned().fold(f64::MIN, f64::max);
    if r < 0.5 {
        return None;
    }
    let (c0, mids, c1) = rim_stops(cols, &rho, r, space);
    Some(FillModel::Radial {
        c,
        r,
        c0,
        c1,
        interp: space,
        aspect: 1.0,
        angle: 0.0,
        mids,
    })
}

/// Whether a file can hold the colour `c` (either space).
pub(super) fn in_gamut(c: &[f64; 3]) -> bool {
    c.iter().all(|v| (0.0..=1.0).contains(v))
}

/// A radial's centre is seen when a sample lies this near it, px. The colour carried back to
/// it then leaves the gamut by no more than one step of the ramp.
pub(super) const RIM_REACH: f64 = 1.0;

/// A gradient's first colour, interior stops and last colour.
type Stops = ([f32; 3], Vec<(f64, [f32; 3])>, [f32; 3]);

/// The stops of the least-squares line through `(rho, colour)` over `0..r`.
///
/// The centre need not be on the region: on a rim, or a highlight cut off by a neighbour,
/// the nearest sample can be most of a radius out, and the line carried back from there to
/// the centre can leave the colours a file can hold. Clamping it bends the ramp where it is
/// seen. So the ramp then starts at the nearest sample, and the centre takes that colour.
fn rim_stops(cols: &[[f64; 3]], rho: &[f64], r: f64, space: Interp) -> Stops {
    let (_, a, g) = fit_1d(cols, rho);
    let at = |x: f64| -> [f64; 3] { std::array::from_fn(|k| a[k] + g[k] * x) };
    let near = rho.iter().cloned().fold(f64::MAX, f64::min);
    if !in_gamut(&at(0.0)) && near > RIM_REACH {
        let c0 = from_space(at(near), space);
        return (c0, vec![(near / r, c0)], from_space(at(r), space));
    }
    (from_space(a, space), Vec::new(), from_space(at(r), space))
}

/// Colour lines that bow by less than this are drawn straight, px.
const STRAIGHT_BOW: f64 = 1.0;

/// Whether `model`, one of [`fit_radial`]'s and its kin's, is a linear gradient written as a
/// radial: its ramp starts at the rim ([`rim_stops`]), and across the region its colour lines
/// bow by less than [`STRAIGHT_BOW`].
///
/// An ellipse far outside the region copies any linear ramp, slightly distorted, and where
/// neither fits to the last grey level the distortion can win by luck. The linear gradient is
/// a candidate already, and it is what the artist drew.
///
/// The bow is `κ·L²/8`, with `L` the region's extent along the colour line through its
/// centroid and `κ` that line's curvature there. On a ring the centroid is near the centre,
/// where `κ` is large, so the rim of a ball stays a radial.
///
/// Measured: refusing every such radial, those whose centre has a colour of its own too,
/// lost half of what the rim start gained (29 gate icons at 512 px, 0.974 of the colour
/// error instead of 0.943).
pub(super) fn is_straight(s: &Samples, model: &FillModel) -> bool {
    let FillModel::Radial {
        c,
        aspect,
        angle,
        mids,
        ..
    } = model
    else {
        return false;
    };
    if mids.is_empty() {
        return false;
    }
    let ((sn, cs), k2) = (angle.det_sin_cos(), aspect * aspect);
    // Along the long axis and across it, from the centre.
    let at = |x: f64, y: f64| {
        let (dx, dy) = (x - c.0, y - c.1);
        (dx * cs + dy * sn, -dx * sn + dy * cs)
    };
    let g = s.centroid();
    let (u, v) = at(g.0, g.1);
    // Half the gradient of `u² + k²v²` there, and the direction across it.
    let n2 = u * u + k2 * k2 * v * v;
    let n = n2.sqrt();
    if n < 1e-9 {
        return false;
    }
    let (tu, tv) = (-k2 * v / n, u / n);
    let along = s.x.iter().zip(&s.y).map(|(x, y)| {
        let (u, v) = at(*x, *y);
        u * tu + v * tv
    });
    let (lo, hi) = along.fold((f64::MAX, f64::MIN), |(lo, hi), t| (lo.min(t), hi.max(t)));
    let curvature = k2 * (u * u + k2 * v * v) / (n2 * n);
    curvature * (hi - lo) * (hi - lo) / 8.0 < STRAIGHT_BOW
}

/// The residuals a compass search has already scored, keyed by the exact bits of the
/// point it scored them at.
///
/// A compass search restarts its sweep after every accepted move, so it scores again
/// points it has already scored: the reverse of the move just taken lands on the point it
/// moved from, and after a diagonal move two of the axis neighbours are neighbours it had
/// tried before. The residual is a pure function of the point ([`Resid1d`] keeps no state
/// between evaluations but its scratch), so the value found the first time is the bits a
/// second evaluation would compute. A point reached by different arithmetic that rounds
/// differently is a different key and is simply scored again.
/// Not from the literature: a repeated evaluation skipped.
struct ScoredPoints<const N: usize> {
    seen: HashMap<[u64; N], f64>,
}

impl<const N: usize> ScoredPoints<N> {
    fn new() -> Self {
        Self {
            seen: HashMap::new(),
        }
    }

    /// The residual at `point`: remembered, or computed by `score` and remembered.
    fn get(&mut self, point: [f64; N], score: impl FnOnce() -> f64) -> f64 {
        use std::collections::hash_map::Entry;
        match self.seen.entry(point.map(f64::to_bits)) {
            Entry::Occupied(e) => {
                #[cfg(test)]
                tests::HITS.with(|h| h.set(h.get() + 1));
                *e.get()
            }
            Entry::Vacant(e) => *e.insert(score()),
        }
    }
}

/// The compass search of [`fit_radial`] from the start `c`, clamped first: steps of
/// 4 px along the eight compass directions, the first that improves the residual by more
/// than 1e-12 taken, the step halved when none does, until it falls to 0.03 px or 600
/// evaluations have been made. A point already scored is answered from [`ScoredPoints`]
/// and still counts as an evaluation, so the cap binds where it always did.
fn radial_search(
    rz: &mut Resid1d,
    mut c: (f64, f64),
    clamp: impl Fn((f64, f64)) -> (f64, f64),
) -> (f64, f64) {
    c = clamp(c);
    let mut seen = ScoredPoints::new();
    let mut best = seen.get([c.0, c.1], || rz.radial(c));
    let mut step = 4.0;
    let mut evals = 0;
    const DIRS: [(f64, f64); 8] = [
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (1.0, 1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (-1.0, -1.0),
    ];
    while step > 0.03 && evals < 600 {
        let mut improved = false;
        for (dx, dy) in DIRS {
            let cand = clamp((c.0 + dx * step, c.1 + dy * step));
            let r = seen.get([cand.0, cand.1], || rz.radial(cand));
            evals += 1;
            if r < best - 1e-12 {
                best = r;
                c = cand;
                improved = true;
                break;
            }
        }
        if !improved {
            step *= 0.5;
        }
    }
    c
}

/// The search of [`fit_radial_elliptic`] over `st = (cx, cy, angle, ln aspect)` from the
/// start `st` (the circular centre, angle 0, aspect 1): the 15° angle sweep at aspects 2
/// and 3, then the compass search, with points already scored answered from
/// [`ScoredPoints`] (still counted against the 800 evaluations).
fn elliptic_search(
    rz: &mut Resid1d,
    mut st: [f64; 4],
    clamp: impl Fn([f64; 4]) -> [f64; 4],
) -> [f64; 4] {
    let mut seen = ScoredPoints::new();
    let mut resid = |rz: &mut Resid1d, st: [f64; 4]| -> f64 {
        seen.get(st, || {
            let (sn, cs) = st[2].det_sin_cos();
            rz.elliptic((st[0], st[1]), sn, cs, st[3].det_exp())
        })
    };
    // Seed the orientation: a coarse sweep at a moderate aspect is cheap and keeps the
    // pattern search out of the wrong local minimum of the angle.
    let mut best = resid(rz, st);
    for deg in (0..180).step_by(15) {
        // Aspects 2 and 3. There is no need for the reciprocals: the angle sweep
        // already reaches a 1:2 ellipse as a 2:1 one turned ninety degrees. (A fourth
        // seed used to sit here written `0.5f64.ln() * -1.0`, which is ln 2 — the same
        // candidate as the second, scored twice for nothing.)
        for &la in &[2.0f64.det_ln(), 3.0f64.det_ln()] {
            let cand = clamp([st[0], st[1], (deg as f64).to_radians(), la]);
            let r = resid(rz, cand);
            if r < best - 1e-12 {
                best = r;
                st = cand;
            }
        }
    }
    let scale = [1.0, 1.0, 10f64.to_radians(), 0.25];
    let mut step = 4.0;
    let mut evals = 0;
    while step > 0.03 && evals < 800 {
        let mut improved = false;
        'axes: for ax in 0..4 {
            for sign in [1.0, -1.0] {
                let mut cand = st;
                cand[ax] += sign * step * scale[ax];
                let cand = clamp(cand);
                let r = resid(rz, cand);
                evals += 1;
                if r < best - 1e-12 {
                    best = r;
                    st = cand;
                    improved = true;
                    break 'axes;
                }
            }
        }
        if !improved {
            step *= 0.5;
        }
    }
    st
}

/// Largest aspect ratio an elliptical gradient may take. Beyond this the gradient is,
/// across any region it could plausibly fill, a linear one.
const MAX_ASPECT: f64 = 8.0;

/// Elliptical radial gradient: the circular fit's centre, then a pattern search over
/// centre, orientation and aspect on the exact 1-D residual.
///
/// The centre search of [`fit_radial`] is a good start even when the truth is
/// elliptical - the weighted line intersection lands near the middle of the ellipse -
/// but its residual is left with the whole anisotropy. Four coordinates, `(cx, cy,
/// angle, ln aspect)`, are then searched together: with the aspect free the centre
/// often moves, so the two cannot be settled one after the other. Each evaluation is a
/// 1-D least squares on the strided subsample; the final stops use every pixel.
///
/// The search is a compass (coordinate pattern) search: an angle sweep every 15° at
/// aspects 2 and 3 seeds the orientation, then each coordinate is stepped by
/// `±step·scale` with scales `(1 px, 1 px, 10°, 0.25)`, the first improvement taken,
/// and the step halved when none improves, from 4 down to 0.03 or 800 evaluations. The
/// centre stays within one bounding-box size of the region and `ln aspect` within
/// `[0, ln MAX_ASPECT]`. The residual minimised is [`Resid1d::elliptic`].
///
/// `circular` must be the [`fit_radial`] result for the same samples (anything else
/// gives `None`). Also `None` below `2·MIN_GRADIENT_PIXELS` samples, when the best
/// aspect is under 1.02 (the circle already describes it), or when the radius is under
/// 0.5 px.
pub(super) fn fit_radial_elliptic(
    s: &Samples,
    cols: &[[f64; 3]],
    space: Interp,
    circular: &FillModel,
) -> Option<FillModel> {
    let FillModel::Radial { c: c_start, .. } = *circular else {
        return None;
    };
    let n = s.len();
    if n < 2 * MIN_GRADIENT_PIXELS {
        return None;
    }
    let cstride = (n / CENTRE_SEARCH_SAMPLES).max(1);
    let idx: Vec<usize> = (0..n).step_by(cstride).collect();
    let cols_sub: Vec<[f64; 3]> = idx.iter().map(|&i| cols[i]).collect();
    let mut rz = Resid1d::new(s, &idx, &cols_sub);

    let xmin = s.x.iter().cloned().fold(f64::MAX, f64::min);
    let xmax = s.x.iter().cloned().fold(f64::MIN, f64::max);
    let ymin = s.y.iter().cloned().fold(f64::MAX, f64::min);
    let ymax = s.y.iter().cloned().fold(f64::MIN, f64::max);
    let (bw, bh) = ((xmax - xmin).max(4.0), (ymax - ymin).max(4.0));

    // State: centre, angle, ln(aspect). Radius is not searched: the residual of a
    // 1-D fit on unnormalised elliptical distance is what the search minimises, and
    // the radius falls out of the final fit as the largest distance seen.
    let st = [c_start.0, c_start.1, 0.0, 0.0];
    let clamp = |st: [f64; 4]| -> [f64; 4] {
        [
            st[0].clamp(xmin - bw, xmax + bw),
            st[1].clamp(ymin - bh, ymax + bh),
            st[2],
            st[3].clamp(0.0, MAX_ASPECT.det_ln()),
        ]
    };

    let st = elliptic_search(&mut rz, st, clamp);
    let aspect = st[3].det_exp();
    if aspect < 1.02 {
        return None; // the circle already has it
    }
    let (sn, cs) = st[2].det_sin_cos();
    let rho: Vec<f64> = (0..n)
        .map(|i| {
            let (dx, dy) = (s.x[i] - st[0], s.y[i] - st[1]);
            let u = dx * cs + dy * sn;
            let v = (-dx * sn + dy * cs) * aspect;
            (u * u + v * v).sqrt()
        })
        .collect();
    let r = rho.iter().cloned().fold(f64::MIN, f64::max);
    if r < 0.5 {
        return None;
    }
    let (c0, mids, c1) = rim_stops(cols, &rho, r, space);
    Some(FillModel::Radial {
        c: (st[0], st[1]),
        r,
        c0,
        c1,
        interp: space,
        aspect,
        angle: st[2],
        mids,
    })
}

/// A radial geometry found by a search (`geometry`, a [`FillModel::Radial`]) with its two
/// stops refitted in another interpolation space: the samples' coordinate `ρ_i` under that
/// geometry, `r = max ρ_i`, and the least-squares line `colour = a + g·ρ` in `space`
/// ([`fit_1d`]), exactly as the tails of [`fit_radial`] (aspect 1: the Euclidean distance)
/// and [`fit_radial_elliptic`] (the elliptical distance) compute them.
///
/// The profile-aware search ([`profile_geometries`]) runs once, on the sRGB colours, and
/// its geometry serves both spaces through this: a free piecewise-linear profile absorbs
/// the per-channel transfer curve between the spaces, so the level sets it finds, and with
/// them the geometry, do not depend on the space; only the stops do. `None` for a
/// non-radial model, or when `r < 0.5` px.
pub(super) fn restop_radial(
    s: &Samples,
    cols: &[[f64; 3]],
    space: Interp,
    geometry: &FillModel,
) -> Option<FillModel> {
    let FillModel::Radial {
        c, aspect, angle, ..
    } = *geometry
    else {
        return None;
    };
    let n = s.len();
    let rho: Vec<f64> = if aspect == 1.0 {
        (0..n)
            .map(|i| ((s.x[i] - c.0).powi(2) + (s.y[i] - c.1).powi(2)).sqrt())
            .collect()
    } else {
        let (sn, cs) = angle.det_sin_cos();
        (0..n)
            .map(|i| {
                let (dx, dy) = (s.x[i] - c.0, s.y[i] - c.1);
                let u = dx * cs + dy * sn;
                let v = (-dx * sn + dy * cs) * aspect;
                (u * u + v * v).sqrt()
            })
            .collect()
    };
    let r = rho.iter().cloned().fold(f64::MIN, f64::max);
    if r < 0.5 {
        return None;
    }
    let (c0, mids, c1) = rim_stops(cols, &rho, r, space);
    Some(FillModel::Radial {
        c,
        r,
        c0,
        c1,
        interp: space,
        aspect,
        angle,
        mids,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// Points [`ScoredPoints`] answered from memory, on this test's thread.
        pub(super) static HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// The compass search of `fit_radial` as it was before [`ScoredPoints`]: every point
    /// scored afresh.
    fn reference_radial_search(
        rz: &mut Resid1d,
        mut c: (f64, f64),
        clamp: impl Fn((f64, f64)) -> (f64, f64),
    ) -> (f64, f64) {
        let mut best = rz.radial(c);
        let mut step = 4.0;
        let mut evals = 0;
        const DIRS: [(f64, f64); 8] = [
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (1.0, 1.0),
            (1.0, -1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
        ];
        while step > 0.03 && evals < 600 {
            let mut improved = false;
            for (dx, dy) in DIRS {
                let cand = clamp((c.0 + dx * step, c.1 + dy * step));
                let r = rz.radial(cand);
                evals += 1;
                if r < best - 1e-12 {
                    best = r;
                    c = cand;
                    improved = true;
                    break;
                }
            }
            if !improved {
                step *= 0.5;
            }
        }
        c
    }

    /// The search of `fit_radial_elliptic` as it was before [`ScoredPoints`].
    fn reference_elliptic_search(
        rz: &mut Resid1d,
        mut st: [f64; 4],
        clamp: impl Fn([f64; 4]) -> [f64; 4],
    ) -> [f64; 4] {
        let resid = |rz: &mut Resid1d, st: [f64; 4]| -> f64 {
            let (sn, cs) = st[2].det_sin_cos();
            rz.elliptic((st[0], st[1]), sn, cs, st[3].det_exp())
        };
        let mut best = resid(rz, st);
        for deg in (0..180).step_by(15) {
            for &la in &[2.0f64.det_ln(), 3.0f64.det_ln()] {
                let cand = clamp([st[0], st[1], (deg as f64).to_radians(), la]);
                let r = resid(rz, cand);
                if r < best - 1e-12 {
                    best = r;
                    st = cand;
                }
            }
        }
        let scale = [1.0, 1.0, 10f64.to_radians(), 0.25];
        let mut step = 4.0;
        let mut evals = 0;
        while step > 0.03 && evals < 800 {
            let mut improved = false;
            'axes: for ax in 0..4 {
                for sign in [1.0, -1.0] {
                    let mut cand = st;
                    cand[ax] += sign * step * scale[ax];
                    let cand = clamp(cand);
                    let r = resid(rz, cand);
                    evals += 1;
                    if r < best - 1e-12 {
                        best = r;
                        st = cand;
                        improved = true;
                        break 'axes;
                    }
                }
            }
            if !improved {
                step *= 0.5;
            }
        }
        st
    }

    /// A small deterministic generator, uniform in `[0, 1)`.
    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Samples of an elliptical ramp (`aspect` 1 is circular) about `(cx, cy)` over a
    /// `w`×`w` square, with noise.
    fn ramp(w: usize, cx: f64, cy: f64, aspect: f64, angle: f64, st: &mut u64) -> Samples {
        let mut s = Samples {
            px: vec![],
            x: vec![],
            y: vec![],
            srgb: vec![],
            lin: vec![],
        };
        let (sn, cs) = angle.det_sin_cos();
        for p in 0..w * w {
            let (x, y) = ((p % w) as f64, (p / w) as f64);
            let (dx, dy) = (x - cx, y - cy);
            let u = dx * cs + dy * sn;
            let v = (-dx * sn + dy * cs) * aspect;
            let t = ((u * u + v * v).sqrt() / w as f64).min(1.0);
            let c = [
                0.9 - 0.7 * t + 0.02 * (lcg(st) - 0.5),
                0.3 + 0.5 * t,
                0.5 + 0.01 * (lcg(st) - 0.5),
            ];
            s.px.push(p);
            s.x.push(x);
            s.y.push(y);
            s.lin.push(c);
            s.srgb.push(c.map(|v| v as f32));
        }
        s
    }

    /// Both compass searches end on the bits the searches without the memo end on, from
    /// starts near and far from the truth, with the clamp active and not.
    #[test]
    fn remembered_scores_leave_the_centre_searches_bit_for_bit() {
        let mut seed = 11u64;
        for case in 0..16 {
            let w = 24 + case;
            let (cx, cy) = (w as f64 * (0.2 + 0.04 * case as f64), w as f64 * 0.55);
            let aspect = [1.0, 1.6, 2.5, 4.0][case % 4];
            let s = ramp(w, cx, cy, aspect, 0.3 * case as f64, &mut seed);
            let idx: Vec<usize> = (0..s.len()).step_by(1 + case % 3).collect();
            let cols: Vec<[f64; 3]> = idx.iter().map(|&i| s.lin[i]).collect();
            let lim = [-0.5 * w as f64, 1.5 * w as f64];
            let tight = [0.0, w as f64 - 1.0];
            let bounds = if case % 5 == 4 { tight } else { lim };
            let clamp2 = |p: (f64, f64)| {
                (
                    p.0.clamp(bounds[0], bounds[1]),
                    p.1.clamp(bounds[0], bounds[1]),
                )
            };
            let clamp4 = |q: [f64; 4]| {
                [
                    q[0].clamp(bounds[0], bounds[1]),
                    q[1].clamp(bounds[0], bounds[1]),
                    q[2],
                    q[3].clamp(0.0, MAX_ASPECT.det_ln()),
                ]
            };
            let start = clamp2((cx + 7.3 - case as f64, cy - 3.1 + 0.5 * case as f64));
            let mut rz = Resid1d::new(&s, &idx, &cols);
            let got = radial_search(&mut rz, start, clamp2);
            let want = reference_radial_search(&mut rz, start, clamp2);
            assert_eq!(
                [got.0.to_bits(), got.1.to_bits()],
                [want.0.to_bits(), want.1.to_bits()],
                "radial case {case}"
            );
            let st = [got.0, got.1, 0.0, 0.0];
            let got = elliptic_search(&mut rz, st, clamp4);
            let want = reference_elliptic_search(&mut rz, st, clamp4);
            assert_eq!(
                got.map(f64::to_bits),
                want.map(f64::to_bits),
                "elliptic case {case}"
            );
        }
        // The memo was exercised, not bypassed.
        assert!(HITS.with(|h| h.get()) > 0);
    }
}
