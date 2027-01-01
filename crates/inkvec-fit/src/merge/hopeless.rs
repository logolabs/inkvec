//! Which runs no free cubic can win: a guided search that costs a fraction of the real one.
//!
//! # The question
//!
//! A merge is made when the run's best free cubic has a residual below `need`, the largest
//! `χ²` at which it would still be cheaper than the segments it replaces. Six runs in seven
//! never get there, and `FreeCubicSearch::solve` used to spend nine tenths of its time
//! finding that out, one candidate at a time.
//!
//! The nearest *sample* of a curve is never closer than the curve, so the residual the
//! search minimises is at least
//!
//! ```text
//!     F(P1, P2) = Σ_k (min_t |p_k − B(t)| / σ_k)²,
//! ```
//!
//! the residual to the curve itself, and the least `F` over *all* control points is at most
//! the least over the ones the search may use (arms, rotations, no self-crossing). So if
//! even that minimum is too large, the run is hopeless and need not be searched.
//!
//! # The method
//!
//! Unlike the sampled residual, `F` has a slope. With each point's foot `t_k` and the
//! curve's unit normal `n_k` there, moving the control points by `δ1`, `δ2` changes the
//! signed distance by `b1(t_k)·n_k·δ1 + b2(t_k)·n_k·δ2` to first order (the foot slides
//! along the curve, which costs nothing), which is linear least squares in four numbers:
//! Gauss-Newton, damped (Levenberg-Marquardt). It starts from three curves (the
//! least-squares cubic at chord-length parameters, and two that leave along the contour,
//! [`ARMS`]) and stops as soon as one brings `F` low enough that the run is worth searching.
//!
//! # What is proven and what is measured
//!
//! That `F`'s minimum bounds the search's from below is exact. That a descent finds that
//! minimum is not: it can stop in a worse valley. Three starts and [`MARGIN`] cover that; a
//! run wrongly turned down would keep the segments it has. On 1,181 images (63,288 searches,
//! 9,108 of them merged) none was: a third of the searches are skipped, 44 % of their time,
//! for 7 % spent asking, and every drawing is byte-identical.
//!
//! The descent only ever *skips* a search; it never chooses a curve, because the curve closest to the traced
//! points is not the one closest to the artist's: used to pick the cubic, on 318 icons
//! outside the gate's set, it left the colour error where it was or up to 1.3 % higher and
//! the turning 0.4 to 8 % further from the artist's.
//!
//! # Literature
//!
//! - Method from: Wang, W., Pottmann, H. & Liu, Y. (2006), "Fitting B-spline curves to point
//!   clouds by curvature-based squared distance minimization", *ACM Trans. Graph.*
//!   25(2):214–238, doi:10.1145/1138450.1138453 -- the step above is their "tangent distance
//!   minimization", a Gauss-Newton iteration they find unstable where the target curves
//!   sharply; hence the damping.
//! - Not from the literature: using it as a relaxation, to turn runs down.

use inkvec_core::{Point, Vec2};

use super::FreeCubicSearch;
use crate::candidates::Cubic;
use crate::primitives::solver::{back_sub_t, cholesky, forward_sub, Mat};

/// How many times too large the least residual found must be before a run is turned down.
///
/// Measured on 9,108 runs that were merged: the descents rested above what was needed on one
/// of them, at 1.29 times it.
const MARGIN: f64 = 2.0;

/// The arms, in chords, of the two starts that leave along the contour. Chord length is no
/// guide to the parameters where a run doubles back; the short arms still are a start there,
/// and the long ones reach round the tip of a hairpin, which short ones settle beside.
const ARMS: [f64; 2] = [0.35, 0.8];

/// Most damped steps tried.
const MAX_STEPS: usize = 40;

/// A step that lowers the residual by less than this fraction ends the descent.
const REL_TOL: f64 = 1e-3;

/// Damping past which no step helps.
const MAX_DAMPING: f64 = 1e8;

/// Even steps along the curve among whose ends each point's foot is first looked for.
const LOOK: usize = 16;

/// Gauss-Newton steps from there to the foot itself.
const FOOT_STEPS: usize = 3;

/// The residual to the curve and its normal equations in `(P1, P2)`.
struct Model {
    chi2: f64,
    /// `JᵀJ`; only the lower triangle is filled.
    jtj: Mat<4>,
    /// `Jᵀr`.
    jtr: [f64; 4],
}

impl FreeCubicSearch<'_> {
    /// Whether no free cubic of this run comes near a residual of `need`: see the module
    /// comment. `false` whenever that is not established. O(m) per step for `m` points.
    pub(super) fn hopeless(&self, need: f64) -> bool {
        let enough = MARGIN * need;
        self.by_chord_length()
            .is_some_and(|start| self.settles_above(start, enough))
            && ARMS.iter().all(|&arm| {
                let [p0, p1, p2, p3] = self.build(0.0, 0.0, arm, arm);
                self.settles_above(Cubic { p0, p1, p2, p3 }, enough)
            })
    }

    /// Whether the descent from `c` comes to rest at a residual above `enough`. Stops, with
    /// `false`, as soon as it is not above it; a descent that has not come to rest after
    /// [`MAX_STEPS`] has established nothing, so that is `false` too.
    fn settles_above(&self, mut c: Cubic, enough: f64) -> bool {
        let mut m = self.model(&c);
        let mut damping = 1e-3;
        for _ in 0..MAX_STEPS {
            // Also the answer for a residual that is not a number.
            if m.chi2.partial_cmp(&enough) != Some(std::cmp::Ordering::Greater) {
                return false;
            }
            let trial = m.step(damping).map(|d| {
                let moved = Cubic {
                    p1: Point::new(c.p1.x + d[0], c.p1.y + d[1]),
                    p2: Point::new(c.p2.x + d[2], c.p2.y + d[3]),
                    ..c
                };
                (self.model(&moved), moved)
            });
            match trial {
                Some((next, moved)) if next.chi2 < m.chi2 => {
                    let settled = m.chi2 - next.chi2 < REL_TOL * m.chi2;
                    (m, c) = (next, moved);
                    if settled {
                        return m.chi2 > enough;
                    }
                    damping *= 0.2;
                }
                _ => {
                    damping *= 8.0;
                    if damping > MAX_DAMPING {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// The least-squares cubic through the run's points at their chord-length parameters,
    /// or `None` when they do not determine one.
    fn by_chord_length(&self) -> Option<Cubic> {
        let (p0, p3) = (self.p0, self.p3);
        let points = &self.poly.points[self.a..=self.b];
        let mut total = p3.dist(points[points.len() - 1]);
        let mut last = p0;
        for p in points {
            total += last.dist(*p);
            last = *p;
        }
        let (mut a11, mut a12, mut a22) = (0.0, 0.0, 0.0);
        let mut r = [0.0; 4];
        let (mut s, mut last) = (0.0, p0);
        for (p, sigma) in points.iter().zip(&self.poly.sigma[self.a..=self.b]) {
            s += last.dist(*p);
            last = *p;
            let t = s / total;
            let u = 1.0 - t;
            let w = 1.0 / sigma.max(inkvec_core::MIN_SIGMA);
            let (b1, b2) = (3.0 * u * u * t * w, 3.0 * u * t * t * w);
            // What `P1` and `P2` have to add to the curve with both on their end points.
            let (e0, e3) = (u * u * (u + 3.0 * t), t * t * (t + 3.0 * u));
            let ex = (p.x - e0 * p0.x - e3 * p3.x) * w;
            let ey = (p.y - e0 * p0.y - e3 * p3.y) * w;
            a11 += b1 * b1;
            a12 += b1 * b2;
            a22 += b2 * b2;
            r[0] += b1 * ex;
            r[1] += b1 * ey;
            r[2] += b2 * ex;
            r[3] += b2 * ey;
        }
        let det = a11 * a22 - a12 * a12;
        if det.is_nan() || det <= 1e-12 * a11 * a22 {
            return None;
        }
        let solve = |r1: f64, r2: f64| ((a22 * r1 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det);
        let ((x1, x2), (y1, y2)) = (solve(r[0], r[2]), solve(r[1], r[3]));
        Some(Cubic {
            p0,
            p1: Point::new(p0.x + x1, p0.y + y1),
            p2: Point::new(p3.x + x2, p3.y + y2),
            p3,
        })
    }

    /// The residual to the curve `c` and its normal equations. Each point's foot is looked
    /// for along the whole curve every time: followed from step to step instead, a foot can
    /// be left behind on a part of the curve that is no longer the nearest.
    fn model(&self, c: &Cubic) -> Model {
        let look: [Point; LOOK + 1] = std::array::from_fn(|k| c.eval(k as f64 / LOOK as f64));
        let mut m = Model {
            chi2: 0.0,
            jtj: [[0.0; 4]; 4],
            jtr: [0.0; 4],
        };
        let points = &self.poly.points[self.a..=self.b];
        let sigma = &self.poly.sigma[self.a..=self.b];
        for (p, s) in points.iter().zip(sigma) {
            let (mut t, mut best) = (0.0, f64::INFINITY);
            for (k, q) in look.iter().enumerate() {
                let d = *q - *p;
                if d.dot(d) < best {
                    best = d.dot(d);
                    t = k as f64 / LOOK as f64;
                }
            }
            let found = t;
            for _ in 0..FOOT_STEPS {
                let (d, v) = (c.eval(t) - *p, c.deriv(t));
                let vv = v.dot(v);
                if vv > 1e-18 {
                    t = (t - d.dot(v) / vv).clamp(0.0, 1.0);
                }
            }
            // A step can overshoot. A distance overstated could turn down a good run.
            let mut d = c.eval(t) - *p;
            if d.dot(d) > best {
                t = found;
                d = c.eval(t) - *p;
            }
            let v = c.deriv(t);
            let w = 1.0 / s.max(inkvec_core::MIN_SIGMA);
            m.chi2 += d.dot(d) * w * w;
            let speed = v.dot(v).sqrt();
            if speed <= 1e-9 {
                continue;
            }
            let normal = Vec2 {
                x: -v.y / speed,
                y: v.x / speed,
            };
            let r = d.dot(normal) * w;
            let u = 1.0 - t;
            let (b1, b2) = (3.0 * u * u * t * w, 3.0 * u * t * t * w);
            let j = [b1 * normal.x, b1 * normal.y, b2 * normal.x, b2 * normal.y];
            for (row, jr) in j.iter().enumerate() {
                m.jtr[row] += jr * r;
                for (cell, jc) in m.jtj[row][..=row].iter_mut().zip(&j) {
                    *cell += jr * jc;
                }
            }
        }
        m
    }
}

impl Model {
    /// The damped step `−(JᵀJ + μ·diag JᵀJ)⁻¹·Jᵀr`, or `None` when the system is singular.
    fn step(&self, damping: f64) -> Option<[f64; 4]> {
        let mut a = self.jtj;
        for (k, row) in a.iter_mut().enumerate() {
            row[k] += damping * row[k] + 1e-12;
        }
        let l = cholesky(&a)?;
        let down = back_sub_t(&l, &forward_sub(&l, &self.jtr));
        Some(down.map(|d| -d))
    }
}
