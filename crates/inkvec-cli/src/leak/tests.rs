use super::*;

const SIDE: usize = 60;

/// Two shapes that share the line `x = 20 + 0.37 y` over a page, drawn as a renderer draws them: at
/// `times` the size, each pixel mixed by what it covers, and then made smaller.
fn drawn(lower: Ink, upper: Ink, page: Ink, times: usize) -> Vec<Ink> {
    let fine = SIDE * times;
    // What the upper shape, to the right, covers of a fine pixel.
    let share = |x: usize, y: usize| {
        let n = 16;
        let on = (0..n).map(|k| {
            let y = (y as f64 + (k as f64 + 0.5) / f64::from(n)) / times as f64;
            ((x + 1) as f64 - (20.0 + 0.37 * y) * times as f64).clamp(0.0, 1.0)
        });
        on.sum::<f64>() / f64::from(n)
    };
    let mut out = vec![[0.0; 4]; SIDE * SIDE];
    for y in 0..fine {
        for x in 0..fine {
            let s = share(x, y);
            for k in 0..4 {
                let under = (1.0 - s) * lower[k] + s * page[k];
                out[y / times * SIDE + x / times][k] +=
                    (s * upper[k] + (1.0 - s) * under) / (times * times) as f64;
            }
        }
    }
    out.iter()
        .map(|p| p.map(|v| (v * 255.0).round() / 255.0))
        .collect()
}

fn image(pixels: &[Ink]) -> Rgba {
    Rgba {
        width: SIDE,
        height: SIDE,
        data: (pixels.iter())
            .flat_map(|p| [0, 1, 2, 3].map(|k| if k == 3 { p[3] } else { p[k] / p[3].max(1e-9) }))
            .map(|v| v as f32)
            .collect(),
    }
}

/// How far the edge that is read off the two colours' mix is from where it is, in pixels, at most.
fn off(img: &Rgba, lower: Ink, upper: Ink) -> f64 {
    let e = less(&upper, &lower);
    let row = |y: usize| {
        let right: f64 = (0..SIDE)
            .map(|x| {
                let p = img.pixel(x, y).map(f64::from);
                let p = [0, 1, 2, 3].map(|k| if k == 3 { p[3] } else { p[k] * p[3] });
                (dot(&e, &less(&p, &lower)) / dot(&e, &e)).clamp(0.0, 1.0)
            })
            .sum();
        (SIDE as f64 - right - (20.0 + 0.37 * (y as f64 + 0.5))).abs()
    };
    (2..SIDE - 2).map(row).fold(0.0, f64::max)
}

const WHITE: Ink = [1.0; 4];
const CLEAR: Ink = [0.0; 4];
/// Two tiles of `synthetic/mosaic_grid6`.
const RED: Ink = [211.0 / 255.0, 69.0 / 255.0, 69.0 / 255.0, 1.0];
const RUST: Ink = [211.0 / 255.0, 93.0 / 255.0, 69.0 / 255.0, 1.0];

/// The mosaic's case: between two colours this alike the page moved the edge by up to half a
/// pixel. Drawn at its own size, or larger and made smaller; on a white page or on none; whichever
/// of the two is on top. They are 24 levels apart, so half a level of rounding is 0.02 px in each
/// of the pixels an edge crosses in a row.
#[test]
fn the_edge_between_two_touching_shapes_is_where_it_was_drawn() {
    for (lower, upper) in [(RED, RUST), (RUST, RED)] {
        for page in [WHITE, CLEAR] {
            for (times, least, most) in [(1, 0.5, 0.08), (4, 0.1, 0.08)] {
                let mut img = image(&drawn(lower, upper, page, times));
                let before = off(&img, lower, upper);
                assert!(before > least, "{page:?} {times}: {before}");
                assert!(seal(&mut img) > 50);
                let after = off(&img, lower, upper);
                assert!(after < most, "{page:?} {times}: {before} -> {after}");
            }
        }
    }
}

/// Shapes that overlap leave no page, and a picture of them is left as it is, to the last bit.
#[test]
fn nothing_is_taken_out_where_nothing_shows() {
    let whole: Vec<Ink> = drawn(RED, RUST, RED, 4);
    let mut img = image(&whole);
    let was = img.data.clone();
    assert_eq!(seal(&mut img), 0);
    assert_eq!(img.data, was);
}

/// A white line that somebody drew stays, thin as it is.
#[test]
fn a_thin_line_between_two_shapes_is_kept() {
    for wide in [0.4, 1.0, 2.0] {
        let mut pixels = drawn(RED, RUST, RED, 1);
        for y in 0..SIDE {
            for x in 0..SIDE {
                let from = 20.0 + 0.37 * (y as f64 + 0.5) - 0.5 * wide;
                let on = ((x + 1) as f64).min(from + wide) - (x as f64).max(from);
                let p = &mut pixels[y * SIDE + x];
                for k in 0..4 {
                    p[k] += on.clamp(0.0, 1.0) * (1.0 - p[k]);
                }
            }
        }
        let mut img = image(&pixels);
        let was = img.data.clone();
        assert_eq!(seal(&mut img), 0, "{wide}");
        assert_eq!(img.data, was);
    }
}
