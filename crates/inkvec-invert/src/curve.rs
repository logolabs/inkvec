//! One piece of a drawing, line or cubic, and the exact area under it.
//!
//! Along a polynomial curve the area swept from the origin is a polynomial too, of degree 5 for
//! a cubic, so the area a piece leaves in a pixel costs one place where it crosses the pixel's
//! border and one polynomial there. Nothing is sampled and nothing is approximated. The same
//! goes for how that area answers to each of the piece's numbers ([`Poly::flux`]).

use crate::cells::{cross, Cut};
use inkvec_core::{Point, Vec2};

/// A piece as two polynomials of its parameter, `0` at its start and `1` at its end: the
/// coefficients of `1, t, t², t³`.
#[derive(Clone, Copy, Debug)]
pub struct Poly {
    /// Of the horizontal coordinate.
    pub x: [f64; 4],
    /// Of the vertical coordinate.
    pub y: [f64; 4],
}

impl Poly {
    /// The line from `a` to `b`.
    pub fn line(a: Point, b: Point) -> Self {
        Self {
            x: [a.x, b.x - a.x, 0.0, 0.0],
            y: [a.y, b.y - a.y, 0.0, 0.0],
        }
    }

    /// The cubic with these control points.
    pub fn cubic(p: &[Point; 4]) -> Self {
        let c = |a: f64, b: f64, c: f64, d: f64| {
            [
                a,
                3.0 * (b - a),
                3.0 * (a - 2.0 * b + c),
                d - a + 3.0 * (b - c),
            ]
        };
        Self {
            x: c(p[0].x, p[1].x, p[2].x, p[3].x),
            y: c(p[0].y, p[1].y, p[2].y, p[3].y),
        }
    }

    /// The point at `t`.
    #[inline]
    pub fn at(&self, t: f64) -> Point {
        let h = |c: &[f64; 4]| ((c[3] * t + c[2]) * t + c[1]) * t + c[0];
        Point::new(h(&self.x), h(&self.y))
    }

    /// The velocity at `t`.
    #[inline]
    pub fn velocity(&self, t: f64) -> Vec2 {
        let h = |c: &[f64; 4]| (3.0 * c[3] * t + 2.0 * c[2]) * t + c[1];
        Vec2 {
            x: h(&self.x),
            y: h(&self.y),
        }
    }

    /// How the velocity changes at `t`.
    #[inline]
    pub fn acceleration(&self, t: f64) -> Vec2 {
        let h = |c: &[f64; 4]| 6.0 * c[3] * t + 2.0 * c[2];
        Vec2 {
            x: h(&self.x),
            y: h(&self.y),
        }
    }

    /// Where on the curve, from 0 to 1, it comes closest to a point, looked for from `t`.
    pub fn closest(&self, to: Point, t: f64) -> f64 {
        let miss = |t: f64| (self.at(t) - to).dot(self.velocity(t));
        let mut t = t;
        for _ in 0..4 {
            let v = self.velocity(t);
            // Half the second derivative of the squared distance, without the bend's part where
            // that would point the wrong way.
            let h = 1e-4;
            let slope = (miss(t + h) - miss(t - h)) / (2.0 * h);
            let slope = if slope > 0.0 { slope } else { v.dot(v) };
            t = (t - miss(t) / slope.max(1e-12)).clamp(0.0, 1.0);
        }
        t
    }

    /// The coefficients of `t, t², …, t⁵` of the area swept from the origin, half of
    /// `x dy − y dx`. The sixth power drops out.
    pub fn swept(&self) -> [f64; 5] {
        let c = |i: usize, j: usize| self.x[i] * self.y[j] - self.y[i] * self.x[j];
        [
            0.5 * c(0, 1),
            0.5 * c(0, 2),
            0.5 * c(0, 3) + c(1, 2) / 6.0,
            0.25 * c(1, 3),
            0.1 * c(2, 3),
        ]
    }

    /// Where the piece passes `cut`, looked for from `t`.
    #[inline]
    pub fn meet(&self, cut: &Cut, t: f64) -> Option<f64> {
        let d = cut.along;
        let c = [0, 1, 2, 3].map(|m| d.x * self.x[m] + d.y * self.y[m]);
        let goal = d.x * cut.at.x + d.y * cut.at.y;
        let mut t = t;
        for _ in 0..12 {
            let f = ((c[3] * t + c[2]) * t + c[1]) * t + c[0] - goal;
            let d = (3.0 * c[3] * t + 2.0 * c[2]) * t + c[1];
            if d == 0.0 {
                return None;
            }
            let step = f / d;
            t -= step.clamp(-0.25, 0.25);
            if step.abs() < 1e-11 {
                return Some(t);
            }
        }
        None
    }

    /// How the area swept up to `t` answers to the coefficients: for each power `m` of the
    /// parameter, the change per unit of `x[m]` and of `y[m]`.
    #[inline]
    pub fn flux(&self, t: f64) -> [Vec2; 4] {
        let mut out = [Vec2 { x: 0.0, y: 0.0 }; 4];
        let mut p = t;
        for (m, o) in out.iter_mut().enumerate() {
            let m = m as f64;
            let k = [1.0 / (m + 1.0), 2.0 / (m + 2.0), 3.0 / (m + 3.0)];
            let h = |c: &[f64; 4]| (c[3] * k[2] * t + c[2] * k[1]) * t + c[1] * k[0];
            *o = Vec2 {
                x: p * h(&self.y),
                y: -p * h(&self.x),
            };
            p *= t;
        }
        out
    }

    /// How the area swept up to `t` answers to the four control points of the cubic.
    pub fn answers(&self, t: f64) -> [Vec2; 4] {
        let f = self.flux(t);
        let c = [
            [1.0, -3.0, 3.0, -1.0],
            [0.0, 3.0, -6.0, 3.0],
            [0.0, 0.0, 3.0, -3.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        c.map(|c| Vec2 {
            x: c[0] * f[0].x + c[1] * f[1].x + c[2] * f[2].x + c[3] * f[3].x,
            y: c[0] * f[0].y + c[1] * f[1].y + c[2] * f[2].y + c[3] * f[3].y,
        })
    }
}

/// The area swept up to `t`, of the coefficients [`Poly::swept`] gives.
#[inline]
pub fn swept_to(w: &[f64; 5], t: f64) -> f64 {
    ((((w[4] * t + w[3]) * t + w[2]) * t + w[1]) * t + w[0]) * t
}

/// The area between a piece and the measured outline, up to a cut: what the piece has swept by
/// the time it passes the cut, closed along the cut.
#[inline]
pub fn up_to(poly: &Poly, w: &[f64; 5], cut: &Cut, t: f64) -> f64 {
    swept_to(w, t) + 0.5 * cross(poly.at(t), cut.at)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wavy() -> Poly {
        Poly::cubic(&[
            Point::new(0.5, 2.0),
            Point::new(3.0, 5.0),
            Point::new(6.0, -1.0),
            Point::new(9.5, 3.0),
        ])
    }

    /// The area swept is the area of the shape: checked against a fine polygon.
    #[test]
    fn swept_area_is_exact() {
        let p = wavy();
        let w = p.swept();
        let n = 200_000;
        let mut sum = 0.0;
        for i in 0..n {
            let (a, b) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
            sum += 0.5 * cross(p.at(a), p.at(b));
        }
        assert!((swept_to(&w, 1.0) - sum).abs() < 1e-8);
    }

    /// The area a piece leaves in a cell answers to its coefficients as `flux` says, although
    /// the places where it passes the cuts move as well.
    #[test]
    fn flux_is_the_derivative_of_a_cells_area() {
        let p = wavy();
        let cuts = [0.3, 0.5].map(|t| {
            let v = p.velocity(t);
            Cut {
                at: p.at(t),
                along: Vec2 {
                    x: v.x / v.norm(),
                    y: v.y / v.norm(),
                },
            }
        });
        let area = |p: &Poly| {
            let w = p.swept();
            let h = cuts.map(|c| up_to(p, &w, &c, p.meet(&c, 0.4).unwrap()));
            h[1] - h[0]
        };
        let t = cuts.map(|c| p.meet(&c, 0.4).unwrap());
        let (a, b) = (p.flux(t[0]), p.flux(t[1]));
        for m in 0..4 {
            for upright in [true, false] {
                let nudge = |by: f64| {
                    let mut q = p;
                    if upright {
                        q.x[m] += by;
                    } else {
                        q.y[m] += by;
                    }
                    q
                };
                let slope = (area(&nudge(1e-6)) - area(&nudge(-1e-6))) / 2e-6;
                let said = if upright {
                    b[m].x - a[m].x
                } else {
                    b[m].y - a[m].y
                };
                assert!(
                    (slope - said).abs() < 1e-7,
                    "power {m}: {slope} against {said}"
                );
            }
        }
    }
}
