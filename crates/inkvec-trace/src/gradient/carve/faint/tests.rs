use super::*;

const SIDE: usize = 80;
/// The lens of the goggles, and their frame.
const LENS: [f32; 3] = [224.0 / 255.0, 226.0 / 255.0, 221.0 / 255.0];
const FRAME: [f32; 3] = [238.0 / 255.0, 238.0 / 255.0, 240.0 / 255.0];
/// What the noise is taken for on the scientist's JPEG.
const NOISE: f64 = 2.7 / 255.0;

/// A picture that is `at` of the way from the lens to the frame, with noise of up to three levels.
fn drawn(at: impl Fn(usize, usize) -> f32) -> Vec<[f32; 3]> {
    let mut seed = 7u32;
    let mut noise = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((seed >> 16) as f32 / 65_535.0 - 0.5) * 6.0 / 255.0
    };
    (0..SIDE * SIDE)
        .map(|p| {
            let t = at(p % SIDE, p / SIDE);
            std::array::from_fn(|k| LENS[k] + t * (FRAME[k] - LENS[k]) + noise())
        })
        .collect()
}

/// What [`carve`] makes of it if it was all taken for lens.
fn carved(rgb: &[[f32; 3]]) -> (usize, Vec<u16>) {
    let pal = Palette {
        colors: vec![crate::color::rgb_to_oklab(LENS)],
        rgb: vec![LENS],
        weight: vec![1.0],
        alpha: vec![1.0],
    };
    let img = CarveImage {
        rgb,
        w: SIDE,
        h: SIDE,
        pal: &pal,
        sigma_noise: NOISE,
        lambda: 4.0,
        codec_band: CODEC_BAND,
    };
    let mut labels = vec![0; SIDE * SIDE];
    let n = carve(
        &img,
        &mut labels,
        &mut vec![flat_only(LENS, 4.0)],
        &mut vec![0],
    );
    (n, labels)
}

/// Fourteen levels off at most, and the noise is reckoned at a fifth of that: no pixel is far enough
/// off to be cut out for itself, but the frame is.
#[test]
fn a_faint_frame_is_cut_out() {
    let frame =
        |x: usize, y: usize| (20..30).contains(&x.min(SIDE - 1 - x).min(y).min(SIDE - 1 - y));
    let (n, labels) = carved(&drawn(|x, y| f32::from(u8::from(frame(x, y)))));
    assert_eq!(n, 1);
    let wrong = (0..SIDE * SIDE)
        .filter(|&p| (labels[p] != 0) != frame(p % SIDE, p / SIDE))
        .count();
    // Less than a pixel along its 240 px of border, which `borders` then makes short.
    assert!(wrong < 240, "{wrong}");
}

/// A glow is as far off, over as many pixels, but nobody drew a border in it.
#[test]
fn a_soft_glow_is_not() {
    let (n, _) = carved(&drawn(|x, y| {
        let off = |v: usize| v as f32 - SIDE as f32 / 2.0;
        (1.0 - (off(x).powi(2) + off(y).powi(2)).sqrt() / 32.0).max(0.0) * 1.6
    }));
    assert_eq!(n, 0);
}
