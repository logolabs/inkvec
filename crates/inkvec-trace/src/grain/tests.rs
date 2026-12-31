use super::*;

/// A repeatable normal variable: twelve uniform ones, less their mean.
struct Noise(u32);

impl Noise {
    fn next(&mut self) -> f32 {
        let mut one = || {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f32 / (1 << 24) as f32
        };
        (0..12).map(|_| one()).sum::<f32>() - 6.0
    }
}

/// `w` x `h` pixels of `colour`, with noise of `sigma` grey levels where `noisy`, in whole levels.
fn picture(
    (w, h): (usize, usize),
    sigma: f32,
    colour: impl Fn(usize, usize) -> [f32; 4],
    noisy: impl Fn(usize, usize) -> bool,
) -> Rgba {
    let mut noise = Noise(5);
    let mut data = Vec::with_capacity(4 * w * h);
    for i in 0..w * h {
        let (x, y) = (i % w, i / w);
        let c = colour(x, y);
        for v in &c[..3] {
            let off = if noisy(x, y) {
                sigma * noise.next()
            } else {
                0.0
            };
            data.push((v + off).round().clamp(0.0, 255.0) / 255.0);
        }
        data.push(c[3] / 255.0);
    }
    Rgba {
        width: w,
        height: h,
        data,
    }
}

/// White, and on it six squares of 40 px that touch, two of them ten grey levels apart.
fn squares(x: usize, y: usize) -> [f32; 4] {
    const INK: [[f32; 4]; 6] = [
        [200.0, 40.0, 40.0, 255.0],
        [210.0, 50.0, 50.0, 255.0],
        [40.0, 120.0, 60.0, 255.0],
        [0.0, 0.0, 0.0, 255.0],
        [250.0, 250.0, 250.0, 255.0],
        [90.0, 90.0, 200.0, 255.0],
    ];
    match (x.wrapping_sub(20) / 40, y.wrapping_sub(20) / 40) {
        (c @ 0..3, r @ 0..2) => INK[3 * r + c],
        _ => [255.0; 4],
    }
}

fn levels(img: &Rgba, x: usize, y: usize) -> [f32; 4] {
    let at = 4 * (y * img.width + x);
    [0, 1, 2, 3].map(|k| img.data[at + k] * 255.0)
}

#[test]
fn the_strength_is_read_off_colours_and_off_white() {
    for sigma in [3.0f32, 8.0, 20.0] {
        for paper in [128.0, 255.0, 0.0] {
            let page = picture(
                (160, 128),
                sigma,
                |_, _| [paper, paper, paper, 255.0],
                |_, _| true,
            );
            let (_, found) = taken_out(&page).expect("noisy all over");
            let off = (found as f32 / sigma - 1.0).abs();
            assert!(off < 0.1, "{sigma} on {paper}: {found}");
        }
    }
}

#[test]
fn flat_colours_come_back_and_edges_stay_where_they_are() {
    let (clean, _) = taken_out(&picture((160, 128), 8.0, squares, |_, _| true)).expect("noisy");
    // The middle of every square, and the page.
    for (x, y) in [
        (40, 40),
        (80, 40),
        (120, 40),
        (40, 80),
        (80, 80),
        (120, 80),
        (150, 110),
    ] {
        let truth = squares(x, y);
        for k in 0..3 {
            let near = (x - 8..x + 8).flat_map(|x| (y - 8..y + 8).map(move |y| (x, y)));
            let mean = near.map(|(x, y)| levels(&clean, x, y)[k]).sum::<f32>() / 256.0;
            assert!(
                (mean - truth[k]).abs() < 1.0,
                "{x} {y} {k}: {mean} not {}",
                truth[k]
            );
        }
    }
    // Beside the edges of the strong contrasts the pixels are their own square's still, with less
    // noise than they had. An edge that moved or blurred would be off by its contrast.
    for x in [19, 20, 99, 100, 139, 140] {
        let mut off = 0.0;
        for y in 24..56 {
            let (got, truth) = (levels(&clean, x, y), squares(x, y));
            off += (0..3).map(|k| (got[k] - truth[k]).powi(2)).sum::<f32>();
        }
        let off = (off / 96.0).sqrt();
        assert!(off < 5.0, "column {x}: {off}");
    }
}

/// The mean of a white page with noise is some three levels under white.
#[test]
fn white_and_black_come_back_as_they_were() {
    for (paper, end) in [(255.0, 255.0f32), (0.0, 0.0)] {
        let page = picture(
            (128, 128),
            8.0,
            |_, _| [paper, paper, paper, 255.0],
            |_, _| true,
        );
        let mean = |p: &Rgba| p.data.iter().step_by(4).sum::<f32>() * 255.0 / (128.0 * 128.0);
        let (clean, _) = taken_out(&page).expect("noisy all over");
        assert!((mean(&page) - end).abs() > 2.5);
        assert!((mean(&clean) - end).abs() < 0.5, "{}", mean(&clean));
    }
}

#[test]
fn what_has_no_noise_is_left_alone() {
    // A clean left half with a faint shading and a hairline, a noisy right one.
    let faint = |x: usize, y: usize| {
        let v = if y == 40 {
            30.0
        } else {
            200.0 + (y / 8) as f32
        };
        if x < 96 {
            [v, v, v, 255.0]
        } else {
            squares(x - 60, y)
        }
    };
    let img = picture((224, 128), 8.0, faint, |x, _| x >= 96);
    let (clean, _) = taken_out(&img).expect("half of it is noisy");
    for (x, y) in (0..128).flat_map(|y| (0..92).map(move |x| (x, y))) {
        assert_eq!(levels(&clean, x, y), levels(&img, x, y), "{x} {y}");
    }
    // Where there is no noise at all it is not asked.
    assert!(!crate::coverage::noisy(&picture(
        (160, 128),
        0.0,
        squares,
        |_, _| false
    )));
}

#[test]
fn the_opacity_stays_and_clear_pixels_give_no_colour() {
    // A blue disc on a clear ground whose hidden colour is a loud red.
    let disc = |x: usize, y: usize| {
        if (x as f32 - 80.0).hypot(y as f32 - 80.0) < 60.0 {
            [40.0, 60.0, 200.0, 255.0]
        } else {
            [255.0, 0.0, 0.0, 0.0]
        }
    };
    let img = picture((160, 160), 8.0, disc, |x, y| disc(x, y)[3] > 0.0);
    let (clean, _) = taken_out(&img).expect("the disc is noisy");
    let (mut off, mut n) = (0.0f32, 0.0f32);
    for (x, y) in (0..160).flat_map(|y| (0..160).map(move |x| (x, y))) {
        let (got, truth) = (levels(&clean, x, y), disc(x, y));
        assert_eq!(got[3], truth[3]);
        // The rim, which the red would have got into.
        let from = (x as f32 - 80.0).hypot(y as f32 - 80.0);
        if (57.0..60.0).contains(&from) {
            off += (0..3).map(|k| (got[k] - truth[k]).powi(2)).sum::<f32>();
            n += 3.0;
        }
    }
    assert!((off / n).sqrt() < 5.0, "{}", (off / n).sqrt());
}

/// [`Planes::average`] by its description, one pixel at a time.
#[test]
fn the_bands_do_what_the_description_says() {
    for (sigma, reach) in [(8.0, REACH as isize), (20.0, FAR_REACH as isize)] {
        // Two bands and a bit, and not a multiple of anything.
        let (w, h) = (83isize, 71isize);
        let img = picture((83, 71), sigma, squares, |_, _| true);
        let s = level(&Planes::of(&img)).expect("noisy");
        let (mut fast, mut noisy) = (img.clone(), vec![true; img.data.len() / 4]);
        let at = |x: isize, y: isize| levels(&img, x as usize, y as usize);
        let cut = Cut(s / 255.0);
        Planes::of(&img).average(&mut fast, &mut noisy, s, true, |v| cut.undone(v));
        assert!(noisy.iter().all(|&n| n));
        let s = f64::from(s);
        for (x, y) in (0..h).flat_map(|y| (0..w).map(move |x| (x, y))) {
            let (mut sum, mut all) = ([0.0f64; 3], 0.0f64);
            for (dx, dy) in (-reach..=reach).flat_map(|a| (-reach..=reach).map(move |b| (a, b))) {
                let inside = |x: isize, y: isize| (0..w).contains(&x) && (0..h).contains(&y);
                if !inside(x + dx, y + dy) {
                    continue;
                }
                let mut apart = 0.0f64;
                for (i, j) in (-1..=1).flat_map(|i| (-1..=1).map(move |j| (i, j))) {
                    // Pixels that lack a partner are stood in for by the nearest that has one.
                    let px = (x + i).clamp((-dx).max(0), w - 1 - dx.max(0));
                    let py = (y + j).clamp((-dy).max(0), h - 1 - dy.max(0));
                    let (a, b) = (at(px, py), at(px + dx, py + dy));
                    apart += (0..3)
                        .map(|k| f64::from(a[k].round() - b[k].round()).powi(2))
                        .sum::<f64>();
                }
                let near = (1.0 - apart / (f64::from(ALIKE) * 54.0 * s * s)).max(0.0);
                let c = at(x + dx, y + dy);
                all += near * near;
                for k in 0..3 {
                    sum[k] += near * near * f64::from(c[k]);
                }
            }
            for k in 0..3 {
                let slow = cut.undone((sum[k] / all / 255.0) as f32) * 255.0;
                let got = levels(&fast, x as usize, y as usize)[k];
                assert!((got - slow).abs() < 0.51, "{x} {y} {k}: {got} not {slow}");
            }
        }
    }
}

#[test]
fn small_and_broken_pictures_are_none_of_its_business() {
    for (w, h) in [(0, 0), (1, 1), (10, 200), (200, 10), (24, 24)] {
        let _ = taken_out(&picture((w, h), 8.0, squares, |_, _| true));
    }
    let short = Rgba {
        width: 40,
        height: 40,
        data: vec![0.5; 7],
    };
    assert!(taken_out(&short).is_none());
}
