//! The stops of a ramp's gradient, written as what the drawing shows of them.
//!
//! The fit places stops where they explain the pixels, and two things about them are left over
//! that no pixel asks for: a colour outside the shape, and one colour written twice, a level
//! apart. Neither shows, and both are in the way of whoever edits the file. Only an exact
//! picture's stops are tidied: a codec's noise is larger than a level.

use crate::gradient::{eval_stops, FillModel};

/// Whether two colours are at most a level apart in every channel as the file writes them.
fn same(a: [f32; 3], b: [f32; 3]) -> bool {
    let level = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round();
    a.iter()
        .zip(b)
        .all(|(&a, b)| (level(a) - level(b)).abs() <= 1.0)
}

/// The gradient `model` of the pixels `px` with no colour at its ends that they do not show:
/// where there is one, it is level before the first offset among them, or after the last.
///
/// The centre of a radial gradient may lie far off the shape, and the fit runs the profile on
/// to it. The sleeve of `noto-emoji/emoji_u1f926_1f3ff` at 512 px had a stop `#ca012f`, a red
/// that is nowhere in it.
pub(super) fn seen(mut model: FillModel, px: &[usize], w: usize) -> FillModel {
    let (mut from, mut to) = (1.0f64, 0.0f64);
    for &p in px {
        let t = model.offset_at((p % w) as f64, (p / w) as f64);
        (from, to) = (from.min(t), to.max(t));
    }
    let (FillModel::Linear {
        c0,
        c1,
        mids,
        interp,
        ..
    }
    | FillModel::Radial {
        c0,
        c1,
        mids,
        interp,
        ..
    }) = &mut model
    else {
        return model;
    };
    if from >= to {
        return model;
    }
    let ends = [from, to].map(|t| eval_stops(*c0, mids, *c1, t, *interp));
    if !same(*c0, ends[0]) {
        mids.retain(|m| from < m.0);
        *c0 = ends[0];
        mids.insert(0, (from, ends[0]));
    }
    if !same(*c1, ends[1]) {
        mids.retain(|m| m.0 < to);
        *c1 = ends[1];
        mids.push((to, ends[1]));
    }
    model
}

/// `model` with every colour that is the [`same`] as one of `known` written as that one; its
/// other colours are added there.
pub(super) fn share_colours(model: &FillModel, known: &mut Vec<[f32; 3]>) -> FillModel {
    model.painted(|_, c| {
        if let Some(&k) = known.iter().find(|&&k| same(k, c)) {
            return k;
        }
        known.push(c);
        c
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gradient::Interp;

    /// A linear gradient along a row whose shape covers its middle only.
    fn row() -> FillModel {
        FillModel::Linear {
            p0: (0.0, 0.0),
            p1: (100.0, 0.0),
            c0: [0.9, 0.0, 0.1],
            c1: [0.2, 0.4, 1.0],
            interp: Interp::Srgb,
            mids: vec![(0.1, [0.5; 3]), (0.5, [0.6, 0.5, 0.3])],
        }
    }

    #[test]
    fn stops_outside_the_shape_go_and_its_pixels_stay() {
        let px: Vec<usize> = (30..=70).collect();
        let (old, new) = (row(), seen(row(), &px, 1000));
        for &p in &px {
            let (a, b) = (old.color_at(p as f64, 0.0), new.color_at(p as f64, 0.0));
            assert!(
                a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5),
                "{p}: {a:?} {b:?}"
            );
        }
        let (first, last) = (old.color_at(30.0, 0.0), old.color_at(70.0, 0.0));
        let colours: Vec<[f32; 3]> = new.stops().iter().map(|s| s.1).collect();
        assert_eq!(colours, [first, first, [0.6, 0.5, 0.3], last, last]);
    }

    #[test]
    fn a_colour_written_twice_a_level_apart_is_one() {
        let mut known = vec![[0.5 + 1.0 / 255.0; 3]];
        let stops = share_colours(&row(), &mut known).stops();
        assert_eq!(stops[1].1, known[0]);
        assert_eq!(stops[0].1, [0.9, 0.0, 0.1]);
        assert_eq!(known.len(), 4);
        assert!(!same([0.5; 3], [0.5 + 2.0 / 255.0, 0.5, 0.5]));
    }
}
