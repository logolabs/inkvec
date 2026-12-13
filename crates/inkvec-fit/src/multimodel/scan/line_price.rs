//! Line pricing with cached tangents for the span scan.

use super::SpanScorer;
use crate::PARAMS_LINE;

impl SpanScorer<'_> {
    /// The line's price with one chord length and the precomputed tangent lengths.
    #[inline]
    pub(super) fn line_cost(&self, i: usize, j: usize, chi2: f64) -> f64 {
        let lambda = self.cfg.lambda;
        let chord = self.pts[j] - self.pts[i];
        let length = chord.norm();
        let corner = |a, b, na, nb| {
            let cosine = crate::tangents::turn_cosine(a, b, na, nb);
            if cosine.is_some_and(|c| c < self.full_corner_cosine)
                && self.break_radians > 0.0
                && self.break_radians <= std::f64::consts::PI
            {
                return lambda;
            }
            let fraction = cosine.map_or(0.0, f64::acos) / self.break_radians;
            lambda * (fraction * fraction).min(1.0)
        };
        let mut breaks = 0.0;
        if i > 0 || self.joins_at_ends {
            breaks += corner(self.tan.outgoing[i], chord, self.outgoing[i].length, length);
        }
        if j + 1 < self.pts.len() || self.joins_at_ends {
            breaks += corner(chord, self.tan.incoming[j], length, self.incoming[j].length);
        }
        0.5 * chi2 + lambda * PARAMS_LINE + breaks
    }
}

#[cfg(test)]
mod tests {
    use super::SpanScorer;
    use crate::candidates::line_cost_terms;
    use crate::multimodel::Prefix;
    use crate::tangents::{Tangents, G1_BREAK_DEGREES};
    use crate::FitConfig;
    use inkvec_core::{Point, Vec2};

    #[test]
    fn cached_line_prices_match_direct_prices_bit_for_bit() {
        let pts = [
            Point::new(0.0, 0.0),
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(1.0, 1.0),
        ];
        let sigma = [0.5; 4];
        let cfg = FitConfig::default();
        let pre = Prefix::new(&pts, &sigma);
        let degrees = G1_BREAK_DEGREES;
        let directions = [degrees - 1e-10, degrees, degrees + 1e-10, 180.0].map(|deg| Vec2 {
            x: deg.to_radians().cos(),
            y: deg.to_radians().sin(),
        });
        let tan = Tangents {
            incoming: directions.to_vec(),
            outgoing: directions.to_vec(),
        };
        for closed in [false, true] {
            let scoring = SpanScorer::new(&pts, &sigma, &tan, &pre, &cfg, closed);
            for j in 1..pts.len() {
                for i in 0..j {
                    let chi2 = pre.chi2_line(i, j);
                    let direct = line_cost_terms(&pts, &tan, i, j, chi2, &cfg, closed);
                    assert_eq!(scoring.line_cost(i, j, chi2).to_bits(), direct.to_bits());
                }
            }
        }
    }
}
