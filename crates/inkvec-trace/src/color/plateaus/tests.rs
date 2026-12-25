use super::*;
use crate::gradient::PARAMS_FLAT;

/// A picture `w` by `h` with `at(x, y)` at every pixel, in 8-bit levels.
fn picture(w: usize, h: usize, at: impl Fn(usize, usize) -> [i32; 3]) -> Vec<[f32; 3]> {
    (0..w * h)
        .map(|p| at(p % w, p / w).map(|v| v as f32 / 255.0))
        .collect()
}

fn hex(c: [f32; 3]) -> String {
    crate::color::to_hex(c)
}

/// The distance to a step, against the definition.
#[test]
fn step_distance_is_the_distance_to_the_nearest_step() {
    let (w, h) = (41usize, 29usize);
    let rgb = picture(w, h, |x, y| {
        let inside = (5..19).contains(&x) && (7..18).contains(&y) || (x, y) == (33, 22);
        [if inside { 90 } else { 100 }, 100, 100]
    });
    let own = step_distance(&rgb, w, h);
    let beside = |p: usize, q: usize| rgb[p] != rgb[q];
    let steps: Vec<(usize, usize)> = (0..w * h)
        .filter(|&p| {
            let (x, y) = (p % w, p / w);
            (x > 0 && beside(p, p - 1))
                || (x + 1 < w && beside(p, p + 1))
                || (y > 0 && beside(p, p - w))
                || (y + 1 < h && beside(p, p + w))
        })
        .map(|p| (p % w, p / w))
        .collect();
    for (p, &d) in own.iter().enumerate() {
        let far = |s: &(usize, usize)| (s.0.abs_diff(p % w)).max(s.1.abs_diff(p / w));
        let nearest = steps.iter().map(far).min().unwrap();
        assert_eq!(usize::from(d), nearest.min(REACH as usize + 1), "{p}");
    }
}

/// The spread around a pixel, against the definition, up to the borders and beyond them.
#[test]
fn spread_is_the_furthest_colour_of_the_square() {
    for (w, h, reach) in [(23usize, 17usize, 3usize), (2, 9, 3), (9, 2, 3), (1, 1, 3)] {
        let level = |p: usize, k: usize| ((p * 7919 + k * 104_729) % 251) as u8;
        let levels: Vec<u8> = (0..3 * w * h).map(|i| level(i / 3, i % 3)).collect();
        for (p, &got) in spread(&levels, w, reach).iter().enumerate() {
            let near =
                |q: &usize| (q % w).abs_diff(p % w) <= reach && (q / w).abs_diff(p / w) <= reach;
            let off = |q: usize| (0..3).map(move |k| level(p, k).abs_diff(level(q, k)));
            let want = (0..w * h).filter(near).flat_map(off).max();
            assert_eq!(Some(got), want, "{w} x {h}, pixel {p}");
        }
    }
}

/// Two inks a hair apart are both certain where there is room; what has no pixel away from a
/// step is not, and neither is a slow gradient, though any few of its pixels are flat.
#[test]
fn flat_patches_are_certain_and_slow_gradients_are_not() {
    let (w, h) = (160usize, 60usize);
    let rgb = picture(w, h, |x, _| match x {
        0..=39 => [210, 92, 69],
        40..=79 => [210, 69, 69],
        80..=93 => [0, 3, 17],
        _ => [60 + (x as i32 - 94) / 5, 120, 200],
    });
    let steps = step_distance(&rgb, w, h);
    let mut found: Vec<String> = find(&rgb, w, h, &steps).into_iter().map(hex).collect();
    found.sort();
    assert_eq!(found, ["#d24545", "#d25c45"]);
}

/// A flat fill for every label of `labels`, settled.
fn settled(rgb: &[[f32; 3]], w: usize, labels: &mut [u16], inks: &[[i32; 3]]) -> Vec<String> {
    let flat = |c: &[i32; 3]| FillFit {
        model: FillModel::Flat(c.map(|v| v as f32 / 255.0)),
        chi2: 0.0,
        params: PARAMS_FLAT,
        cost: 0.0,
    };
    let mut fills: Vec<FillFit> = inks.iter().map(flat).collect();
    let h = rgb.len() / w;
    let steps = step_distance(rgb, w, h);
    let plateaus = find(rgb, w, h, &steps);
    settle(labels, &mut fills, rgb, &plateaus, &steps);
    let ink = |l: &u16| match fills[*l as usize].model {
        FillModel::Flat(c) => hex(c),
        _ => unreachable!(),
    };
    labels.iter().map(ink).collect()
}

/// One black that a codec made three of is black again, and one region where it touches itself;
/// a dark brown with a patch of its own stays brown (`twemoji/1f486-1f3ff`'s hair).
#[test]
fn an_ink_the_codec_split_is_one_again() {
    let (w, h) = (100usize, 40usize);
    // White, a thin line tinted by the blue beside it, blue, a line that is not, white, brown.
    let label = |x: usize| match x {
        0..=19 => 0u16,
        20..=22 => 1,
        23..=49 => 2,
        50..=52 => 3,
        53..=69 => 0,
        _ => 4,
    };
    let inks = [
        [255, 255, 255],
        [0, 4, 19],
        [96, 178, 228],
        [1, 0, 0],
        [11, 2, 0],
    ];
    let rgb = picture(w, h, |x, _| inks[label(x) as usize]);
    let mut labels: Vec<u16> = (0..w * h).map(|p| label(p % w)).collect();
    let seen = settled(&rgb, w, &mut labels, &inks);
    let at = |x: usize| seen[20 * w + x].as_str();
    assert_eq!([at(21), at(51), at(85)], ["#000000", "#000000", "#0b0200"]);
    assert_eq!([at(5), at(35)], ["#ffffff", "#60b2e4"]);
    assert_eq!(labels[21], labels[51]);
}
