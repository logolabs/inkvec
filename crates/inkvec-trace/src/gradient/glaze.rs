//! Glazes: see-through radial layers that fade to nothing, painted over a fill.

mod solve;

pub(crate) use solve::{solve, Core, Over, Seen, THOROUGH};

use super::eval::radial_t_rot;
use crate::color::to_hex;
use inkvec_core::math::DetMath;

/// One see-through layer: a single colour that goes from solid to clear along the elliptical
/// radius, between `from` of the ellipse and the ellipse itself. A highlight is clear
/// outside, a shading that closes in from the outline clear inside; neither has an edge.
///
/// This is how the artists do it. Of the 717 see-through gradients in the Noto emoji, 643
/// are radial, 517 of them clear at the centre and 126 at the rim, and 628 go all the way
/// from solid to clear; 703 have two stops and 657 one colour. So the opacity is no number
/// to fit, and a faint strong colour is not confused with a solid weak one.
#[derive(Debug, Clone, PartialEq)]
pub struct Glaze {
    /// Centre, in pixel-centre coordinates.
    pub c: (f64, f64),
    /// Semi-axis along `angle`.
    pub r: f64,
    /// Ratio of `r` to the semi-axis across `angle`.
    pub aspect: f64,
    /// Direction of the `r` semi-axis, radians from +x towards +y.
    pub angle: f64,
    /// Its colour, sRGB.
    pub color: [f32; 3],
    /// Where the ramp starts, as a share of the radius, in `[0, 1)`.
    pub from: f64,
    /// Whether it is the outside that is clear, and not the inside.
    pub highlight: bool,
}

impl Glaze {
    /// The fewest numbers a layer is written in ([`Self::params`]).
    pub(super) const LEAST_PARAMS: f64 = 6.0;

    /// The numbers it is written in: geometry, colour and the ramp's start.
    pub(super) fn params(&self) -> f64 {
        let place = if self.aspect == 1.0 { 3.0 } else { 5.0 };
        place + 3.0 + f64::from(u8::from(self.from > 0.0))
    }

    pub(super) fn sin_cos(&self) -> (f64, f64) {
        self.angle.det_sin_cos()
    }

    /// The opacity at a pixel-centre position, `sin_cos` being [`Self::sin_cos`].
    #[inline]
    pub(super) fn opacity_at(&self, x: f64, y: f64, sin_cos: (f64, f64)) -> f64 {
        let t = radial_t_rot(x, y, self.c, self.r, self.aspect, sin_cos);
        let u = ((t - self.from) / (1.0 - self.from)).max(0.0);
        let u = u.min(1.0);
        if self.highlight {
            1.0 - u
        } else {
            u
        }
    }

    /// `under` seen through this glaze.
    #[inline]
    pub(super) fn over(&self, under: [f32; 3], x: f64, y: f64, sin_cos: (f64, f64)) -> [f32; 3] {
        let a = self.opacity_at(x, y, sin_cos) as f32;
        if a <= 0.0 {
            return under;
        }
        std::array::from_fn(|k| under[k] + (self.color[k] - under[k]) * a)
    }

    /// The `<defs>` fragment of this glaze's gradient, with the given id.
    pub fn to_svg(&self, id: &str) -> String {
        let hex = to_hex(self.color);
        let stop = |t: f64, clear: bool| {
            let clear = if clear { " stop-opacity=\"0\"" } else { "" };
            format!("<stop offset=\"{t:.3}\" stop-color=\"{hex}\"{clear}/>")
        };
        let stops = stop(self.from, !self.highlight) + &stop(1.0, self.highlight);
        format!(
            "<radialGradient id=\"{id}\" gradientUnits=\"userSpaceOnUse\"{} cx=\"{:.3}\" cy=\"{:.3}\" r=\"{:.3}\">{stops}</radialGradient>",
            super::svg::squash(self.c, self.aspect, self.angle),
            self.c.0,
            self.c.1,
            self.r,
        )
    }
}

#[cfg(test)]
mod tests;
