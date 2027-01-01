//! Which gradients are blended in linear light.
//!
//! SVG blends the stops of a gradient in sRGB unless told otherwise, and merging compares
//! thousands of unions, so those are fitted in sRGB alone. What is a gradient at the end is
//! tried in linear light once.

use super::*;

/// What it takes to call a gradient blended in linear light, nats. None of the 9,047 in the
/// corpus's artwork is. At 9 (`ln` of that) up to one in eight of ours was, on the 29 icons
/// with gradients, and at 300 pictures that were made that way were missed.
const LINEAR_LIGHT: f64 = 50.0;

impl Agglomeration<'_> {
    /// The blendings that `comps` together are tried in: linear light too once one of them is.
    pub(super) fn spaces(&self, comps: &[usize]) -> &'static [Interp] {
        if comps.iter().any(|&c| self.fits[c].model.in_linear_light()) {
            &INTERPS
        } else {
            &PLAIN
        }
    }

    /// Fit every gradient once more as one blended in linear light, and keep that where it is
    /// cheaper by more than [`LINEAR_LIGHT`]. Returns whether any was: merging can go on with
    /// those then, since their unions are tried in linear light too ([`Self::spaces`]).
    pub(super) fn try_linear_light(&mut self) -> bool {
        use rayon::prelude::*;
        let this = &*self;
        let space = [Interp::LinearRgb];
        let cheaper: Vec<(usize, FillFit)> = (0..this.members.len())
            .into_par_iter()
            .filter(|&c| this.alive[c] && this.fits[c].model.is_gradient())
            // Even a perfect fit could not win against one this good.
            .filter(|&c| this.fits[c].cost - this.fitter.lambda * PARAMS_RADIAL > LINEAR_LIGHT)
            .filter_map(|c| {
                let (px, id) = ([&this.members[c][..], &[]], c as u32);
                let fit = this
                    .fitter
                    .fit(&this.group, px, id, id, this.inner_blends, &space);
                (fit.cost + LINEAR_LIGHT < this.fits[c].cost).then_some((c, fit))
            })
            .collect();
        for (c, fit) in &cheaper {
            let other = |k: &(u32, u32)| k.0 as usize != *c && k.1 as usize != *c;
            self.cache.retain(|k, _| other(k));
            self.gains.retain(|k, _| other(k));
            self.fits[*c] = fit.clone();
        }
        !cheaper.is_empty()
    }
}
