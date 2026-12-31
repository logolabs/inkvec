//! Fast mode must trace the shape in a small noisy picture, not return its mean colour.
//!
//! Independent noise on every channel leaves no pixel in the same colour bin as its four
//! neighbours, which is the only evidence Fast mode's palette takes for an ink: a plain
//! dark disc on a light page came out as one flat rectangle.

use inkvec_trace::{trace_color_full, ColorOptions, ColorTrace, Rgba};

const SIDE: usize = 120;
const RADIUS: f32 = 40.0;
const DISC: f32 = 0.15;
const PAGE: f32 = 0.95;

/// Share of pixel (x, y) the centred disc covers, from 8 x 8 samples.
fn coverage(x: usize, y: usize) -> f32 {
    let c = SIDE as f32 / 2.0;
    let at = |p: usize, i: usize| p as f32 + (i as f32 + 0.5) / 8.0 - c;
    let inside = (0..64)
        .map(|s| (at(x, s % 8), at(y, s / 8)))
        .filter(|&(dx, dy)| dx * dx + dy * dy <= RADIUS * RADIUS)
        .count();
    inside as f32 / 64.0
}

/// An 8-bit opaque picture of `grey(x, y)` (0..1) with independent uniform noise of
/// `+-amplitude` grey levels on every channel of every pixel.
fn noisy(amplitude: f32, seed: u64, grey: impl Fn(usize, usize) -> f32) -> Rgba {
    let mut state = seed;
    let mut noise = || {
        // Knuth's MMIX generator; the high bits are the random ones.
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amplitude
    };
    let mut data = Vec::with_capacity(SIDE * SIDE * 4);
    for p in 0..SIDE * SIDE {
        let v = grey(p % SIDE, p / SIDE) * 255.0;
        data.extend((0..3).map(|_| (v + noise()).round().clamp(0.0, 255.0) / 255.0));
        data.push(1.0);
    }
    Rgba {
        width: SIDE,
        height: SIDE,
        data,
    }
}

fn trace(img: &Rgba) -> ColorTrace {
    let opts = ColorOptions {
        fast: true,
        ..ColorOptions::default()
    };
    trace_color_full(img, &opts)
}

#[test]
fn a_noisy_disc_is_a_disc() {
    for amplitude in [9.0, 12.0, 15.0, 20.0, 25.0, 30.0] {
        for seed in 1..=3 {
            let what = format!("+-{amplitude} levels, seed {seed}");
            let img = noisy(amplitude, seed, |x, y| {
                PAGE + (DISC - PAGE) * coverage(x, y)
            });
            let t = trace(&img);
            assert_eq!(t.palette.rgb.len(), 2, "{what}: {:?}", t.palette.rgb);
            assert_eq!(t.face_fill.len(), 2, "{what}: faces");
            let mut wrong = 0;
            for (p, &face) in t.labels.iter().enumerate() {
                let fill = t.face_fill[face as usize].model.representative();
                let cover = coverage(p % SIDE, p / SIDE);
                // Clamping at white pulls the noisy page's own mean down a few levels.
                let want = if cover > 0.5 { DISC } else { PAGE };
                let right = fill.iter().all(|v| (v - want).abs() < 0.03);
                // A half-covered pixel may fall on either side.
                wrong += usize::from(!right && (cover == 0.0 || cover == 1.0));
            }
            assert!(wrong <= 10, "{what}: {wrong} pixels on the wrong side");
        }
    }
}

#[test]
fn a_noisy_blank_page_stays_one_colour() {
    for amplitude in [9.0, 30.0] {
        let t = trace(&noisy(amplitude, 1, |_, _| 0.6));
        assert_eq!(t.palette.rgb.len(), 1, "+-{amplitude}: {:?}", t.palette.rgb);
    }
}

#[test]
fn a_thin_noisy_stroke_keeps_its_black() {
    // Averaging across the edges of a stroke 3 px wide would turn it grey.
    let img = noisy(
        12.0,
        1,
        |_, y| {
            if (50..53).contains(&y) {
                DISC
            } else {
                PAGE
            }
        },
    );
    let t = trace(&img);
    assert_eq!(t.palette.rgb.len(), 2, "{:?}", t.palette.rgb);
    assert!(
        t.palette.rgb.iter().any(|c| (c[0] - DISC).abs() < 0.03),
        "{:?}",
        t.palette.rgb
    );
}
