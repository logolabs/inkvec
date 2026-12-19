//! Rounded-rectangle geometry and orthogonal-distance fitting.
//!
//! Used by the whole-ring primitive search (`super::fit_primitive_or_arcs`), which asks
//! for both a free corner radius and a radius pinned to zero (a plain rectangle) and lets
//! the objective choose. Axis-aligned only; px throughout.

use inkvec_core::math::DetMath;
use inkvec_core::Point;

use super::solver::levenberg_marquardt;
use super::weights;

/// A fitted rounded rectangle with its weighted orthogonal-distance chi².
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoundRectFit {
    /// Left edge.
    pub x: f64,
    /// Top edge.
    pub y: f64,
    /// Width.
    pub w: f64,
    /// Height.
    pub h: f64,
    /// Corner radius, equal on both axes.
    pub rx: f64,
    /// Weighted sum of squared orthogonal distances from the measured points.
    pub chi2: f64,
}

/// Signed orthogonal distance to an axis-aligned rounded rectangle.
///
/// The rounded rectangle is the Minkowski sum of the inner rectangle (half-extents
/// `hw − rx`, `hh − rx`) with a disc of radius `rx`, so its distance field is the inner
/// rectangle's distance field minus `rx`. That is exact, not an approximation, and it
/// gives the true orthogonal distance whether the contact point is on a side or a
/// corner arc — which is what makes "do the corners fit equal-radius quarter arcs and
/// the sides straight lines" a single least-squares problem instead of a case analysis.
pub fn round_rect_distance(p: Point, cx: f64, cy: f64, hw: f64, hh: f64, rx: f64) -> f64 {
    let qx = (p.x - cx).abs() - (hw - rx);
    let qy = (p.y - cy).abs() - (hh - rx);
    // The inner rectangle's signed distance: Euclidean outside it, the (negative) distance
    // to the nearer side inside it.
    let outside = outside_norm(qx.max(0.0), qy.max(0.0));
    let inside = qx.max(qy).min(0.0);
    outside + inside - rx
}

/// `ox.det_hypot(oy)`, without the square root when either is zero, as it is for every
/// point beside a side rather than a corner.
///
/// The same bits: `det_hypot(x, ±0)` is `|x|` for every `x`. Its sum `x·x + 0` is `x·x`;
/// where that is normal it returns `√fl(x²)`, which is exactly `|x|` in binary under
/// round-to-nearest: for `|x| = 2^e·m`, `m ∈ [1, 2)`, `fl(x²) = x²(1 + δ)` with `|δ| ≤ u =
/// 2⁻⁵³` (exact when `m = 1`), so `√fl(x²)` is within `|x|·(u/2 + u²/8)` of `|x|`, less
/// than the half-spacing `|x|·u/m` of the doubles next to `|x|` since `m ≤ 2 − 2u`, and
/// the correctly rounded square root returns `|x|`. Otherwise (zero, subnormal, infinite
/// or NaN sums) it returns `0` for two zeros and else `libm::hypot(x, ±0)`, which returns
/// `|x|` when the smaller argument is zero (musl's special case, which `libm` ports). The
/// test below checks this across every exponent.
#[inline]
fn outside_norm(ox: f64, oy: f64) -> f64 {
    if oy == 0.0 {
        ox.abs()
    } else if ox == 0.0 {
        oy.abs()
    } else {
        ox.det_hypot(oy)
    }
}

/// `Σ w_k·d_k²` for the rounded rectangle `p = [cx, cy, hw, hh, rx]` (centre, half-width,
/// half-height, corner radius; px), with `w` the per-point weights `1/σ²`.
pub(crate) fn round_rect_chi2(pts: &[Point], w: &[f64], p: &[f64]) -> f64 {
    pts.iter()
        .zip(w)
        .map(|(pt, wk)| {
            let d = round_rect_distance(*pt, p[0], p[1], p[2], p[3], p[4]);
            wk * d * d
        })
        .sum()
}

/// Starting corner radii for [`fit_round_rect`]'s Levenberg–Marquardt runs.
///
/// With `fixed_rx` there is one, the pinned radius clamped to `[0, rmax]`. Otherwise six
/// fractions of `rmax` (0, 0.1, 0.25, 0.5, 0.8, 1) plus one read off the data: a straight
/// side stops where its corner arc begins, one radius short of the bounding box's corner.
/// For each side of the box (`bounds = [x0, x1, y0, y1]`), the points within
/// `3·max(σ_max, 0.05)` px of it are gathered, and how far each end of their extent falls
/// short of the box is a radius estimate; the median of those estimates is added.
fn corner_radius_guesses(
    pts: &[Point],
    sigma: &[f64],
    bounds: [f64; 4],
    rmax: f64,
    fixed_rx: Option<f64>,
) -> Vec<f64> {
    if let Some(r) = fixed_rx {
        return vec![r.clamp(0.0, rmax)];
    }
    let [x0, x1, y0, y1] = bounds;
    let tol = 3.0 * sigma.iter().copied().fold(0.0f64, f64::max).max(0.05);
    let mut guesses = vec![0.0, 0.1 * rmax, 0.25 * rmax, 0.5 * rmax, 0.8 * rmax, rmax];
    let mut side_est = Vec::new();
    let mut extent =
        |sel: &dyn Fn(&Point) -> bool, coord: &dyn Fn(&Point) -> f64, lo: f64, hi: f64| {
            let vals: Vec<f64> = pts.iter().filter(|p| sel(p)).map(coord).collect();
            if vals.len() >= 2 {
                let a = vals.iter().copied().fold(f64::MAX, f64::min);
                let b = vals.iter().copied().fold(f64::MIN, f64::max);
                side_est.push(a - lo);
                side_est.push(hi - b);
            }
        };
    extent(&|p| (p.y - y0).abs() <= tol, &|p| p.x, x0, x1);
    extent(&|p| (p.y - y1).abs() <= tol, &|p| p.x, x0, x1);
    extent(&|p| (p.x - x0).abs() <= tol, &|p| p.y, y0, y1);
    extent(&|p| (p.x - x1).abs() <= tol, &|p| p.y, y0, y1);
    if !side_est.is_empty() {
        side_est.sort_by(f64::total_cmp);
        guesses.push(side_est[side_est.len() / 2].clamp(0.0, rmax));
    }
    guesses
}

/// `(χ², JᵀWJ, JᵀWr)` of the rounded rectangle `base = [cx, cy, hw, hh, rx]` against
/// `pts` with weights `w`, the Jacobian of the first `k` parameters by central differences
/// of step `h`: [`fit_round_rect`]'s normal equations.
///
/// `round_rect_distance` is wanted at the base and at each of the `2k` nudged parameter
/// sets, and its common parts are computed once: `hw − rx`, `hh − rx` and `rx` per set,
/// and per point `|x − cx|` for the three centres the sets use (the base's, and only the
/// first parameter's two nudges move `cx`), `|y − cy|` likewise. Every distance is the same
/// expression on the same values as the plain call, so the same bits.
fn normal_equations(
    pts: &[Point],
    w: &[f64],
    base: &[f64],
    k: usize,
    h: f64,
) -> (f64, Vec<Vec<f64>>, Vec<f64>) {
    let mut jtj = vec![vec![0.0; k]; k];
    let mut jtr = vec![0.0; k];
    let mut chi2 = 0.0;
    let mut plus = Vec::with_capacity(k);
    let mut minus = Vec::with_capacity(k);
    for a in 0..k {
        let mut pp = base.to_vec();
        pp[a] += h;
        let mut pm = base.to_vec();
        pm[a] -= h;
        plus.push(pp);
        minus.push(pm);
    }
    // Set `v`: 0 the base, `2a + 1` and `2a + 2` parameter `a` nudged up and down.
    let set = |v: usize| -> &[f64] {
        match v {
            0 => base,
            v if v % 2 == 1 => &plus[v / 2],
            v => &minus[v / 2 - 1],
        }
    };
    let mut ext = [[0.0; 3]; 11];
    // Which `|x − cx|` (0 base, 1 `cx + h`, 2 `cx − h`) and `|y − cy|` each set reads.
    let mut sel = [[0usize; 2]; 11];
    for (v, (e, s)) in ext
        .iter_mut()
        .zip(sel.iter_mut())
        .enumerate()
        .take(1 + 2 * k)
    {
        let q = set(v);
        *e = [q[2] - q[4], q[3] - q[4], q[4]];
        *s = match v {
            1 => [1, 0],
            2 => [2, 0],
            3 => [0, 1],
            4 => [0, 2],
            _ => [0, 0],
        };
    }
    let (cx, cy) = (
        [base[0], plus[0][0], minus[0][0]],
        [base[1], plus[1][1], minus[1][1]],
    );
    for (pt, wk) in pts.iter().zip(w) {
        let ax = [
            (pt.x - cx[0]).abs(),
            (pt.x - cx[1]).abs(),
            (pt.x - cx[2]).abs(),
        ];
        let ay = [
            (pt.y - cy[0]).abs(),
            (pt.y - cy[1]).abs(),
            (pt.y - cy[2]).abs(),
        ];
        let dist = |v: usize| {
            let qx = ax[sel[v][0]] - ext[v][0];
            let qy = ay[sel[v][1]] - ext[v][1];
            let outside = outside_norm(qx.max(0.0), qy.max(0.0));
            let inside = qx.max(qy).min(0.0);
            outside + inside - ext[v][2]
        };
        let d = dist(0);
        let mut j = [0.0; 5];
        for (a, ja) in j.iter_mut().enumerate().take(k) {
            let dp = dist(2 * a + 1);
            let dm = dist(2 * a + 2);
            *ja = (dp - dm) / (2.0 * h);
        }
        chi2 += wk * d * d;
        for a in 0..k {
            jtr[a] += wk * j[a] * d;
            for b in 0..k {
                jtj[a][b] += wk * j[a] * j[b];
            }
        }
    }
    (chi2, jtj, jtr)
}

/// Orthogonal-distance rounded-rectangle fit. `fixed_rx` pins the corner radius (to
/// zero, for a plain rectangle) so that the alternative can be costed on its own terms.
///
/// Levenberg–Marquardt over `(cx, cy, hw, hh[, rx])` on the exact signed distance
/// [`round_rect_distance`], weighted by `1/σ²`, started from the points' bounding box and
/// each radius of `corner_radius_guesses`; the lowest χ² wins. The distance field has
/// creases where the contact point moves from a side to an arc, so the Jacobian is taken
/// by central differences (step `1e-6·max(rmax, 1)` px) rather than analytically. After
/// each step the half-extents are kept at least 1e-3 px and the radius within
/// `[0, min(hw, hh)]`; each run is capped at 100 iterations.
///
/// `None` for fewer than eight points, a bounding box thinner than 2e-6 px, or when every
/// run fails. The result gives the top-left corner, the full width and height, the
/// radius and the χ².
pub fn fit_round_rect(pts: &[Point], sigma: &[f64], fixed_rx: Option<f64>) -> Option<RoundRectFit> {
    let n = pts.len();
    if n < 8 {
        return None;
    }
    let w = weights(sigma, n);
    let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for p in pts {
        x0 = x0.min(p.x);
        x1 = x1.max(p.x);
        y0 = y0.min(p.y);
        y1 = y1.max(p.y);
    }
    let (hw, hh) = (0.5 * (x1 - x0), 0.5 * (y1 - y0));
    if hw < 1e-6 || hh < 1e-6 {
        return None;
    }
    let (cx, cy) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
    let rmax = hw.min(hh);

    let guesses = corner_radius_guesses(pts, sigma, [x0, x1, y0, y1], rmax, fixed_rx);

    let k = if fixed_rx.is_some() { 4 } else { 5 };
    let scale = rmax.max(1.0);
    let eval = |p: &[f64]| -> Option<(f64, Vec<Vec<f64>>, Vec<f64>)> {
        let mut base = p.to_vec();
        if let Some(r) = fixed_rx {
            base.push(r);
        }
        Some(normal_equations(pts, &w, &base, k, 1e-6 * scale))
    };
    // The chi² `eval` sums, alone: the same distances added in the same order.
    let cost = |p: &[f64]| -> Option<f64> {
        let rx = fixed_rx.unwrap_or_else(|| p[4]);
        let mut chi2 = 0.0;
        for (pt, wk) in pts.iter().zip(&w) {
            let d = round_rect_distance(*pt, p[0], p[1], p[2], p[3], rx);
            chi2 += wk * d * d;
        }
        Some(chi2)
    };
    let project = |p: &mut [f64]| {
        p[2] = p[2].abs().max(1e-3);
        p[3] = p[3].abs().max(1e-3);
        if p.len() > 4 {
            p[4] = p[4].clamp(0.0, p[2].min(p[3]));
        }
    };

    let mut best: Option<(Vec<f64>, f64)> = None;
    for (gi, &g) in guesses.iter().enumerate() {
        // A guess equal to an earlier one starts the same run to the same answer, which
        // could not replace it (only a strictly lower χ² does): skip it.
        if guesses[..gi].iter().any(|e| e.to_bits() == g.to_bits()) {
            continue;
        }
        let mut p0 = vec![cx, cy, hw, hh];
        if fixed_rx.is_none() {
            p0.push(g);
        }
        if let Some((p, chi2)) = levenberg_marquardt(p0, 100, cost, eval, project) {
            match best {
                Some((_, c)) if c <= chi2 => {}
                _ => best = Some((p, chi2)),
            }
        }
    }
    let (p, _) = best?;
    let rx = fixed_rx.unwrap_or_else(|| p[4]);
    let full = [p[0], p[1], p[2], p[3], rx];
    Some(RoundRectFit {
        x: p[0] - p[2],
        y: p[1] - p[3],
        w: 2.0 * p[2],
        h: 2.0 * p[3],
        rx,
        chi2: round_rect_chi2(pts, &w, &full),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `outside_norm` is `det_hypot` bit for bit: with a zero (of either sign) on either
    /// side, against values of every exponent, subnormals, infinities and NaNs, and on
    /// ordinary pairs, where it is `det_hypot` itself.
    #[test]
    fn outside_norm_is_det_hypot_bit_for_bit() {
        let mut st = 19u64;
        let mut next = || {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            st
        };
        let mut xs = vec![
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
            f64::from_bits(1),
            1.5e-154,
            1.0e-154,
            1.4916681462400413e-154,
            1.3407807929942596e154,
        ];
        for _ in 0..2_000_000 {
            xs.push(f64::from_bits(next()));
        }
        let mut zeros = 0usize;
        for &x in &xs {
            for z in [0.0, -0.0] {
                for (a, b) in [(x, z), (z, x)] {
                    assert_eq!(
                        outside_norm(a, b).to_bits(),
                        a.det_hypot(b).to_bits(),
                        "{a:e} {b:e}"
                    );
                    zeros += 1;
                }
            }
            let y = f64::from_bits(next() >> 2);
            assert_eq!(outside_norm(x, y).to_bits(), x.det_hypot(y).to_bits());
        }
        assert!(zeros > 8_000_000);
    }

    /// `(χ², JᵀWJ, JᵀWr)` of a parameter vector.
    type NormalEquations = Option<(f64, Vec<Vec<f64>>, Vec<f64>)>;

    /// The solver loop as it was: every trial step evaluated in full.
    fn reference_lm(
        p0: Vec<f64>,
        eval: &dyn Fn(&[f64]) -> NormalEquations,
        project: &dyn Fn(&mut [f64]),
    ) -> Option<(Vec<f64>, f64)> {
        let mut p = p0;
        project(&mut p);
        let (mut chi2, mut jtj, mut jtr) = eval(&p)?;
        let mut mu = 1e-3;
        for _ in 0..100 {
            let mut a = jtj.clone();
            for (i, row) in a.iter_mut().enumerate() {
                row[i] += mu * row[i].abs().max(1e-12);
            }
            let rhs: Vec<f64> = jtr.iter().map(|v| -v).collect();
            let Some(delta) = super::super::solve(a, rhs) else {
                mu *= 10.0;
                if mu > 1e12 {
                    break;
                }
                continue;
            };
            let mut q: Vec<f64> = (0..p.len()).map(|i| p[i] + delta[i]).collect();
            project(&mut q);
            match eval(&q) {
                Some((c2, j2, r2)) if c2 <= chi2 && c2.is_finite() => {
                    let improvement = chi2 - c2;
                    (p, chi2, jtj, jtr) = (q, c2, j2, r2);
                    mu = (mu / 3.0).max(1e-15);
                    if improvement <= 1e-10 * chi2.max(1e-12) {
                        break;
                    }
                }
                _ => {
                    mu *= 4.0;
                    if mu > 1e12 {
                        break;
                    }
                }
            }
        }
        Some((p, chi2))
    }

    /// `fit_round_rect` as it was before the trial steps were judged on χ² alone and the
    /// distances shared their common parts: every evaluation in full, every distance by
    /// `round_rect_distance`, every guess run. Kept to prove the same bits come out.
    fn reference_fit(pts: &[Point], sigma: &[f64], fixed_rx: Option<f64>) -> Option<RoundRectFit> {
        let n = pts.len();
        if n < 8 {
            return None;
        }
        let w = weights(sigma, n);
        let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in pts {
            x0 = x0.min(p.x);
            x1 = x1.max(p.x);
            y0 = y0.min(p.y);
            y1 = y1.max(p.y);
        }
        let (hw, hh) = (0.5 * (x1 - x0), 0.5 * (y1 - y0));
        if hw < 1e-6 || hh < 1e-6 {
            return None;
        }
        let (cx, cy) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
        let rmax = hw.min(hh);
        let guesses = corner_radius_guesses(pts, sigma, [x0, x1, y0, y1], rmax, fixed_rx);
        let k = if fixed_rx.is_some() { 4 } else { 5 };
        let scale = rmax.max(1.0);
        let eval = |p: &[f64]| -> Option<(f64, Vec<Vec<f64>>, Vec<f64>)> {
            let mut base = p.to_vec();
            if let Some(r) = fixed_rx {
                base.push(r);
            }
            let mut jtj = vec![vec![0.0; k]; k];
            let mut jtr = vec![0.0; k];
            let mut chi2 = 0.0;
            let h = 1e-6 * scale;
            for (pt, wk) in pts.iter().zip(&w) {
                let d = round_rect_distance(*pt, base[0], base[1], base[2], base[3], base[4]);
                let mut j = [0.0; 5];
                for a in 0..k {
                    let (mut pp, mut pm) = (base.clone(), base.clone());
                    pp[a] += h;
                    pm[a] -= h;
                    let dp = round_rect_distance(*pt, pp[0], pp[1], pp[2], pp[3], pp[4]);
                    let dm = round_rect_distance(*pt, pm[0], pm[1], pm[2], pm[3], pm[4]);
                    j[a] = (dp - dm) / (2.0 * h);
                }
                chi2 += wk * d * d;
                for a in 0..k {
                    jtr[a] += wk * j[a] * d;
                    for b in 0..k {
                        jtj[a][b] += wk * j[a] * j[b];
                    }
                }
            }
            Some((chi2, jtj, jtr))
        };
        let project = |p: &mut [f64]| {
            p[2] = p[2].abs().max(1e-3);
            p[3] = p[3].abs().max(1e-3);
            if p.len() > 4 {
                p[4] = p[4].clamp(0.0, p[2].min(p[3]));
            }
        };
        let mut best: Option<(Vec<f64>, f64)> = None;
        for g in guesses {
            let mut p0 = vec![cx, cy, hw, hh];
            if fixed_rx.is_none() {
                p0.push(g);
            }
            if let Some((p, chi2)) = reference_lm(p0, &eval, &project) {
                match best {
                    Some((_, c)) if c <= chi2 => {}
                    _ => best = Some((p, chi2)),
                }
            }
        }
        let (p, _) = best?;
        let rx = fixed_rx.unwrap_or_else(|| p[4]);
        let full = [p[0], p[1], p[2], p[3], rx];
        Some(RoundRectFit {
            x: p[0] - p[2],
            y: p[1] - p[3],
            w: 2.0 * p[2],
            h: 2.0 * p[3],
            rx,
            chi2: round_rect_chi2(pts, &w, &full),
        })
    }

    /// The fit is the reference's, bit for bit, on noisy rounded rectangles, sharp ones
    /// (whose side-extent guess repeats the zero guess), ellipses and blobs.
    #[test]
    fn fit_round_rect_matches_the_full_evaluation_reference() {
        let mut st = 13u64;
        let mut rnd = || {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let bits = |f: Option<RoundRectFit>| {
            f.map(|f| [f.x, f.y, f.w, f.h, f.rx, f.chi2].map(f64::to_bits))
        };
        for case in 0..90 {
            let (cx, cy) = (40.0 * rnd(), 40.0 * rnd());
            let (hw, hh) = (3.0 + 30.0 * rnd(), 3.0 + 30.0 * rnd());
            let r = match case % 3 {
                0 => 0.0,
                1 => hw.min(hh) * rnd(),
                _ => hw.min(hh),
            };
            let noise = [0.0, 0.05, 0.5][case % 3];
            let n = 24 + (rnd() * 150.0) as usize;
            let mut pts = Vec::with_capacity(n);
            let mut sigma = Vec::with_capacity(n);
            for i in 0..n {
                // Walk the rounded-rectangle boundary by angle, pushed out to the shape.
                let a = std::f64::consts::TAU * i as f64 / n as f64;
                let (dy, dx) = a.det_sin_cos();
                let mut lo = 0.0;
                let mut hi = 2.0 * (hw + hh);
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    let q = Point::new(cx + mid * dx, cy + mid * dy);
                    if round_rect_distance(q, cx, cy, hw, hh, r) < 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let wobble = if case % 5 == 4 {
                    0.2 * hw * (3.0 * a).det_sin()
                } else {
                    0.0
                };
                pts.push(Point::new(
                    cx + (lo + wobble) * dx + noise * (rnd() - 0.5),
                    cy + (lo + wobble) * dy + noise * (rnd() - 0.5),
                ));
                sigma.push(0.05 + 0.3 * rnd());
            }
            for fixed in [None, Some(0.0)] {
                assert_eq!(
                    bits(fit_round_rect(&pts, &sigma, fixed)),
                    bits(reference_fit(&pts, &sigma, fixed)),
                    "case {case}, fixed {fixed:?}"
                );
            }
        }
    }

    #[test]
    fn test_round_rect_distance_points() {
        // Round rect at (0, 0), half-width 10, half-height 5, rx 2
        // Center is (0, 0), hw = 10, hh = 5, rx = 2
        // On side x = 10, y = 0: distance should be 0.0
        let d1 = round_rect_distance(Point::new(10.0, 0.0), 0.0, 0.0, 10.0, 5.0, 2.0);
        assert!(d1.abs() < 1e-10);

        // Outside at x = 12, y = 0: distance should be 2.0
        let d2 = round_rect_distance(Point::new(12.0, 0.0), 0.0, 0.0, 10.0, 5.0, 2.0);
        assert!((d2 - 2.0).abs() < 1e-10);

        // Inside at (0, 0): distance should be -5.0
        let d3 = round_rect_distance(Point::new(0.0, 0.0), 0.0, 0.0, 10.0, 5.0, 2.0);
        assert!((d3 - (-5.0)).abs() < 1e-10);
    }
}
