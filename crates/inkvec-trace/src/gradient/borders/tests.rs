//! Tests of the short borders.

use super::*;
use crate::gradient::FillModel;

const W: usize = 48;
const H: usize = 40;
const WHITE: [f32; 3] = [1.0; 3];
const DARK: [f32; 3] = [240.0 / 255.0, 120.0 / 255.0, 32.0 / 255.0];
const LIGHT: [f32; 3] = [243.0 / 255.0, 126.0 / 255.0, 32.0 / 255.0];

fn fills(colours: &[[f32; 3]]) -> Vec<FillFit> {
    let fill = |&c: &[f32; 3]| FillFit {
        model: FillModel::Flat(c),
        chi2: 0.0,
        params: 3.0,
        cost: 0.0,
    };
    colours.iter().map(fill).collect()
}

/// How far, in px, the border right of fill 0 is from where `line` has it, at worst.
fn off(labels: &[u16], line: impl Fn(usize) -> f64) -> f64 {
    (0..H)
        .map(|y| {
            let n = (0..W).filter(|x| labels[y * W + x] == 0).count();
            (n as f64 - line(y)).abs()
        })
        .fold(0.0, f64::max)
}

/// The sleeve of the snowboarder: two oranges a few levels apart, parted by a slanting line,
/// under a codec's noise in blocks of 8 px. Pixel by pixel the border strays 5.7 px;
/// charged for its length, 2.1.
#[test]
fn a_faint_border_under_block_noise_is_straight() {
    let line = |y: usize| 18.0 + 0.3 * y as f64;
    let colour = |x: usize, y: usize| if (x as f64) < line(y) { DARK } else { LIGHT };
    let rgb: Vec<[f32; 3]> = (0..W * H)
        .map(|p| {
            let (x, y) = (p % W, p / W);
            let block = ((x / 8 * 5 + y / 8 * 3) % 7) as f32 / 6.0 - 0.5;
            let fine = ((x * 7 + y * 13) % 11) as f32 / 10.0 - 0.5;
            colour(x, y).map(|c| c + (4.0 * block + 6.0 * fine) / 255.0)
        })
        .collect();
    let miss = |p: usize, c: [f32; 3]| (0..3).map(|i| (rgb[p][i] - c[i]).powi(2)).sum::<f32>();
    let mut labels: Vec<u16> = (0..W * H)
        .map(|p| {
            let near = ((p % W) as f64 - line(p / W)).abs() < 6.0;
            let alone = miss(p, LIGHT) < miss(p, DARK);
            u16::from(if near { alone } else { p % W > 20 })
        })
        .collect();
    assert!(off(&labels, line) > 5.0);
    shorten(
        &mut labels,
        &rgb,
        (W, H),
        &fills(&[DARK, LIGHT]),
        3.0 / 255.0,
        None,
    );
    assert!(off(&labels, line) < 2.5, "{}", off(&labels, line));
    let (_, patches) = crate::regions::split_components(&labels, W, H);
    assert_eq!(patches.len(), 2);
}

/// One block of a JPEG is off by most of the way from one tile to the next: where its noise is
/// known, the border crosses it straight, and where it is not, three pixels to the side.
#[test]
fn a_border_goes_straight_through_a_block_known_to_be_off() {
    let shade = |v: f32| [v / 255.0; 3];
    let bad = |p: usize| (16..24).contains(&(p % W)) && (16..24).contains(&(p / W));
    let rgb: Vec<[f32; 3]> = (0..W * H)
        .map(|p| match (p % W < 19, bad(p)) {
            (true, false) => shade(100.0),
            (true, true) => shade(114.0),
            _ => shade(120.0),
        })
        .collect();
    let change: Vec<[f32; 3]> = (0..W * H)
        .map(|p| if bad(p) { [14.0; 3] } else { [0.5; 3] })
        .collect();
    let noise = CodecNoise::new((W, H), [(8, 8), (16, 16), (16, 16)], &change);
    let border = |codec| {
        let mut labels: Vec<u16> = rgb.iter().map(|c| u16::from(c[0] > 0.43)).collect();
        let two = fills(&[shade(100.0), shade(120.0)]);
        shorten(&mut labels, &rgb, (W, H), &two, 2.0 / 255.0, codec);
        off(&labels, |_| 19.0)
    };
    assert!(border(None) >= 2.0);
    assert!(border(Some(&noise)) <= 1.0, "{}", border(Some(&noise)));
}

/// The same beside a shading. The final drawing has the border straight; a draft leaves it where the
/// pixels have it, for what it misses is taken out of the picture.
#[test]
fn beside_a_gradient_only_a_draft_goes_without_the_codecs_noise() {
    let shade = |v: f32| [v / 255.0; 3];
    let bad = |p: usize| (16..24).contains(&(p % W)) && (16..24).contains(&(p / W));
    let rgb: Vec<[f32; 3]> = (0..W * H)
        .map(|p| match (p % W < 19, bad(p)) {
            (true, false) => shade(100.0),
            (true, true) => shade(114.0),
            _ => shade(120.0),
        })
        .collect();
    let change: Vec<[f32; 3]> = (0..W * H)
        .map(|p| if bad(p) { [14.0; 3] } else { [0.5; 3] })
        .collect();
    let mut two = fills(&[shade(100.0), shade(120.0)]);
    two[1].model = FillModel::Linear {
        p0: (0.0, 0.0),
        p1: (W as f64, 0.0),
        c0: shade(120.0),
        c1: shade(120.5),
        interp: crate::gradient::Interp::Srgb,
        mids: Vec::new(),
    };
    let border = |noise: CodecNoise| {
        let mut labels: Vec<u16> = rgb.iter().map(|c| u16::from(c[0] > 0.43)).collect();
        shorten(&mut labels, &rgb, (W, H), &two, 2.0 / 255.0, Some(&noise));
        off(&labels, |_| 19.0)
    };
    let noise = CodecNoise::new((W, H), [(8, 8), (16, 16), (16, 16)], &change);
    assert!(border(noise.clone().for_a_draft()) >= 2.0);
    assert!(border(noise) <= 1.0);
}

/// A shape that the picture does show stays, however faint: 12 by 12 px, six levels off, and
/// so does a corner of it. A stray of two pixels does not.
#[test]
fn a_shape_the_pixels_pay_for_stays() {
    let inside = |p: usize| (10..22).contains(&(p % W)) && (10..22).contains(&(p / W));
    let rgb: Vec<[f32; 3]> = (0..W * H)
        .map(|p| if inside(p) { DARK } else { LIGHT })
        .collect();
    let truth: Vec<u16> = (0..W * H).map(|p| u16::from(!inside(p))).collect();
    let mut labels = truth.clone();
    labels[30 * W + 30] = 0;
    labels[30 * W + 31] = 0;
    shorten(&mut labels, &rgb, (W, H), &fills(&[DARK, LIGHT]), 0.0, None);
    assert_eq!(labels, truth);
}

/// An edge anyone sees is not this stage's: a staircase between orange and white stays as it is.
#[test]
fn a_visible_edge_is_left_alone() {
    let mut labels: Vec<u16> = (0..W * H)
        .map(|p| u16::from(p % W > 20 + 5 * (p / W % 2)))
        .collect();
    let rgb = vec![DARK; W * H];
    let before = labels.clone();
    shorten(
        &mut labels,
        &rgb,
        (W, H),
        &fills(&[DARK, WHITE]),
        3.0 / 255.0,
        None,
    );
    assert_eq!(labels, before);
}

/// A bridge one pixel wide is not cut, so a patch never falls into two.
#[test]
fn no_patch_is_split() {
    let of = |p: usize| {
        let (x, y) = (p % W, p / W);
        let ends = (8..16).contains(&y) && (x < 12 || (24..36).contains(&x));
        u16::from(!(ends || (y == 12 && x < 36)))
    };
    let mut labels: Vec<u16> = (0..W * H).map(of).collect();
    // The bridge has the ground's colour: only cutting it would mend the picture.
    let rgb: Vec<[f32; 3]> = (0..W * H)
        .map(|p| match of(p) == 0 && (p % W < 12 || p % W >= 24) {
            true => DARK,
            false => LIGHT,
        })
        .collect();
    shorten(&mut labels, &rgb, (W, H), &fills(&[DARK, LIGHT]), 0.0, None);
    let (_, patches) = crate::regions::split_components(&labels, W, H);
    assert_eq!(patches.iter().filter(|&&k| k == 0).count(), 1);
}
