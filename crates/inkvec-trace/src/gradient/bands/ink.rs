//! The colour of a shape too small to have an interior ([`Agglomeration::foreign_ink`]).

use super::*;

/// A pixel further than this in some channel (sRGB) from every blend of an ink with what lies
/// under it is not of that ink, and how many pixels a component needs to be asked.
const FOREIGN_INK: f32 = 30.0 / 255.0;
const MIN_FOREIGN: usize = 6;

impl Agglomeration<'_> {
    /// The colour of the flat component `c` where its palette ink cannot be it: most of its pixels
    /// are no blend of that ink with what the component lies on. It is the pixel least like what is
    /// under it, the one a small shape covers most, if a quarter of the others are like it.
    ///
    /// The brown eyebrow of `noto-emoji/emoji_u1f3cb_200d_2642` shared an ink with the grey bar of
    /// the dumbbell at 128 px, had no interior to say otherwise, and was drawn grey.
    pub(super) fn foreign_ink(&self, c: usize) -> Option<[f32; 3]> {
        let FillModel::Flat(_) = self.fits[c].model else {
            return None;
        };
        let (px, rgb) = (&self.members[c], self.fitter.rgb);
        if px.len() < MIN_FOREIGN {
            return None;
        }
        let on_most = *(self.adj.get(c)?.iter())
            .max_by_key(|&(&b, &shared)| (shared, std::cmp::Reverse(b)))?
            .0;
        let under = self.ink_rgb[self.comp_label[on_most as usize] as usize];
        let from = |q: [f32; 3]| -> [f32; 3] { std::array::from_fn(|k| q[k] - under[k]) };
        let dot = |a: [f32; 3], b: [f32; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f32>();
        // Most of the pixels are blends of `ink` with what is under them.
        let explains = |ink: [f32; 3]| {
            let to = from(ink);
            let blend = |p: usize| {
                let d = from(rgb[p]);
                let t = (dot(d, to) / dot(to, to).max(1e-9)).clamp(0.0, 1.0);
                (0..3).all(|k| (d[k] - t * to[k]).abs() <= FOREIGN_INK)
            };
            2 * px.iter().filter(|&&p| blend(p)).count() >= px.len()
        };
        if explains(self.ink_rgb[self.comp_label[c] as usize]) {
            return None;
        }
        let far = |p: usize| dot(from(rgb[p]), from(rgb[p]));
        let most =
            (px.iter().copied()).max_by(|&p, &q| far(p).total_cmp(&far(q)).then(q.cmp(&p)))?;
        // One pixel may be anything; a colour has several.
        let near = |p: usize| (0..3).all(|k| (rgb[p][k] - rgb[most][k]).abs() <= FOREIGN_INK / 2.0);
        (4 * px.iter().filter(|&&p| near(p)).count() >= px.len()).then_some(rgb[most])
    }
}
