//! Tests of the band merge: the common-pixel score, the strided union, the work cap and
//! the merge itself on small synthetic label maps.

use super::*;

#[test]
fn common_score_ignores_incomparable_cached_residuals() {
    let (w, h) = (12, 8);
    let rgb = vec![[0.4; 3]; w * h];
    let group: Vec<u32> = (0..w * h).map(|p| u32::from(p % w >= 6)).collect();
    let pixels: Vec<_> = (0..w * h).collect();
    let pure = vec![true; w * h];
    let left = flat_only([0.4; 3], 2.0);
    let mut right = left.clone();
    right.cost = 1e12; // Measured on another population; must not enter comparison.
    right.chi2 = 1e12;
    let gain = common_pixel_gain(
        &rgb,
        None,
        w,
        h,
        &pixels,
        &group,
        &|p: usize| pure[p],
        0,
        1,
        &left,
        &right,
        &left,
        1.0 / 255.0,
        2.0,
    )
    .unwrap();
    assert!((gain - 2.0 * PARAMS_FLAT).abs() < 1e-6);
}

#[test]
fn common_score_rejects_erasing_a_real_color_step() {
    let (w, h) = (12, 8);
    let group: Vec<u32> = (0..w * h).map(|p| u32::from(p % w >= 6)).collect();
    let rgb: Vec<_> = group
        .iter()
        .map(|&g| if g == 0 { [0.2; 3] } else { [0.8; 3] })
        .collect();
    let pixels: Vec<_> = (0..w * h).collect();
    let pure = vec![true; w * h];
    let gain = common_pixel_gain(
        &rgb,
        None,
        w,
        h,
        &pixels,
        &group,
        &|p: usize| pure[p],
        0,
        1,
        &flat_only([0.2; 3], 2.0),
        &flat_only([0.8; 3], 2.0),
        &flat_only([0.5; 3], 2.0),
        1.0 / 255.0,
        2.0,
    )
    .unwrap();
    assert!(gain < -1000.0);
}

#[test]
fn common_score_declines_without_evidence() {
    let model = flat_only([0.0; 3], 1.0);
    assert!(common_pixel_gain(
        &[[0.0; 3]; 16],
        None,
        4,
        4,
        &(0..16).collect::<Vec<_>>(),
        &[0; 16],
        &|_: usize| false,
        0,
        1,
        &model,
        &model,
        &model,
        0.01,
        1.0
    )
    .is_none());
}

#[test]
fn strided_union_takes_the_concatenations_stride_without_building_it() {
    for &(la, lb) in &[
        (0usize, 0usize),
        (5, 0),
        (0, 7),
        (3, 4),
        (FIT_PIXELS_CAP, 0),
        (FIT_PIXELS_CAP, 1),
        (1, FIT_PIXELS_CAP),
        (40_000, 40_000),
        (1_260_000, 9),
        (7, 200_001),
    ] {
        let a: Vec<usize> = (0..la).map(|i| 3 * i + 1).collect();
        let b: Vec<usize> = (0..lb).map(|i| 5 * i + 2).collect();
        let concat: Vec<usize> = a.iter().chain(&b).copied().collect();
        let want: Vec<usize> = if concat.len() > FIT_PIXELS_CAP {
            concat
                .iter()
                .copied()
                .step_by(concat.len() / FIT_PIXELS_CAP)
                .collect()
        } else {
            concat.clone()
        };
        assert_eq!(&strided_union([&a, &b])[..], &want[..], "{la} + {lb}");
    }
}

/// `union_work`'s gathered count is the length of what `strided_union` gathers, for
/// every size class (under, at and over the cap, and far over it).
#[test]
fn union_work_charges_what_a_fit_gathers() {
    for n in [
        0usize,
        1,
        4095,
        4096,
        4097,
        FIT_PIXELS_CAP - 1,
        FIT_PIXELS_CAP,
        FIT_PIXELS_CAP + 1,
        2 * FIT_PIXELS_CAP - 1,
        2 * FIT_PIXELS_CAP,
        1_260_000,
        4_194_304,
    ] {
        let a: Vec<usize> = (0..n).collect();
        let gathered = strided_union([&a, &[]]).len();
        let want = gathered as u64 + MODEL_WORK_PER_SAMPLE * gathered.min(MAX_FIT_SAMPLES) as u64;
        assert_eq!(union_work(n), want, "{n}");
    }
}

/// The cap is a strict upper bound, a refused charge spends nothing, and the clock is
/// not read without a deadline.
#[test]
fn the_merge_budget_charges_up_to_its_cap() {
    let mut b = MergeBudget::new(10, 10, None);
    b.cap = 100;
    assert!(b.charge(60));
    assert!(b.charge(40), "exactly the cap is allowed");
    assert!(!b.charge(1), "one over is refused");
    assert_eq!((b.spent, b.stop), (100, Some(MergeStop::Work)));
    assert!(!b.out_of_time(), "no deadline, no clock");
    let mut late = MergeBudget::new(10, 10, Some(inkvec_core::clock::Instant::now()));
    assert!(late.out_of_time());
    assert_eq!(late.stop, Some(MergeStop::Clock));
    // Saturating, so an enormous image cannot wrap the cap round to a small number.
    assert_eq!(MergeBudget::new(usize::MAX, usize::MAX, None).cap, u64::MAX);
}

/// A ramp in thin flat bands, which region recovery joins into one gradient: the
/// default cap does not bind (the result is the unbounded result), a cap of zero stops
/// the loop before its first wave (every band stays a separate flat fill, a correct
/// trace), and so does a deadline that has already passed.
#[test]
fn the_merge_stops_at_the_cap_and_otherwise_is_unchanged() {
    let (w, h, band) = (40usize, 20usize, 2usize);
    let q8 = |v: f32| (v * 255.0).round() / 255.0;
    let ramp = |x: usize| 0.25 + 0.5 * x as f32 / (w - 1) as f32;
    let rgb: Vec<[f32; 3]> = (0..w * h).map(|p| [q8(ramp(p % w)); 3]).collect();
    let inks: Vec<[f32; 3]> = (0..w / band)
        .map(|b| [q8(ramp(b * band) * 0.5 + ramp(b * band + 1) * 0.5); 3])
        .collect();
    let pal = Palette {
        colors: inks
            .iter()
            .map(|&c| crate::color::rgb_to_oklab(c))
            .collect(),
        weight: vec![1.0; inks.len()],
        alpha: vec![1.0; inks.len()],
        rgb: inks,
    };
    let base: Vec<u16> = (0..w * h).map(|p| ((p % w) / band) as u16).collect();
    let (sigma, lambda) = (0.5 / 255.0, bic_lambda(w * h));
    let spend = |budget: MergeBudget| {
        let mut labels = base.clone();
        let (fills, ink, left) = merge_bands_budgeted(
            &mut labels,
            &rgb,
            w,
            h,
            &pal,
            sigma,
            lambda,
            None,
            true,
            budget,
        );
        ((labels, format!("{fills:?}"), ink), left)
    };
    let run = |budget: MergeBudget| spend(budget).0;
    let capped = |cap: u64| MergeBudget {
        cap,
        spent: 0,
        deadline: None,
        stop: None,
        draft: false,
    };
    let (unbounded, all) = spend(capped(u64::MAX));
    assert_eq!(all.stop, None, "the unbounded loop ends by itself");
    assert_eq!(run(MergeBudget::new(w, h, None)), unbounded);
    // The cap is strict and every unit charged is spent: a cap of exactly what the whole
    // loop spent changes nothing, one unit less stops it early, with a different result.
    assert_eq!(run(capped(all.spent)), unbounded);
    let (short, left) = spend(capped(all.spent - 1));
    assert_eq!(left.stop, Some(MergeStop::Work));
    assert_ne!(short, unbounded);
    let first = unbounded.0[0];
    assert!(unbounded.0.iter().all(|&l| l == first), "one region");
    let mut none = MergeBudget::new(w, h, None);
    none.cap = 0;
    let stopped = run(none);
    let past = run(MergeBudget::new(
        w,
        h,
        Some(inkvec_core::clock::Instant::now()),
    ));
    assert_eq!(stopped, past, "both stop before the first wave");
    let mut kinds: Vec<u16> = stopped.0.clone();
    kinds.sort_unstable();
    kinds.dedup();
    assert_eq!(kinds.len(), w / band, "every band stays its own region");
}

#[test]
fn test_merge_gradient_bands_flat_regions() {
    let w = 4;
    let h = 4;
    let rgb = vec![[0.0f32, 0.0, 0.0]; w * h];
    let mut labels = vec![0u16; w * h];
    let pal = Palette {
        colors: vec![crate::color::rgb_to_oklab([0.0, 0.0, 0.0])],
        rgb: vec![[0.0, 0.0, 0.0]],
        weight: vec![1.0],
        alpha: vec![1.0],
    };
    let fits = merge_gradient_bands(&mut labels, &rgb, w, h, &pal, 1.0 / 255.0, 1.0);
    assert!(!fits.is_empty());
}

/// `rgb` in as many bands of grey as `inks`, merged: the fill of every pixel, and how many.
fn merged(rgb: &[[f32; 3]], w: usize, h: usize, inks: &[f32]) -> (Vec<[f32; 3]>, usize) {
    let (drawn, fills) = merged_at(rgb, w, h, inks, 0.5 / 255.0);
    (drawn, fills.len())
}

/// [`merged`] at this much noise: the colour of every pixel, and the fill of every region.
fn merged_at(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    inks: &[f32],
    sigma: f64,
) -> (Vec<[f32; 3]>, Vec<FillModel>) {
    merged_in(rgb, w, h, inks.iter().map(|&v| [v; 3]).collect(), sigma)
}

/// [`merged_at`] in any colours.
fn merged_in(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    inks: Vec<[f32; 3]>,
    sigma: f64,
) -> (Vec<[f32; 3]>, Vec<FillModel>) {
    let near = |c: &[f32; 3]| {
        let d = |k: &usize| (0..3).map(|i| (inks[*k][i] - c[i]).abs()).sum::<f32>();
        (0..inks.len())
            .min_by(|a, b| d(a).total_cmp(&d(b)))
            .unwrap()
    };
    let mut labels: Vec<u16> = rgb.iter().map(|c| near(c) as u16).collect();
    let pal = Palette {
        colors: inks
            .iter()
            .map(|&c| crate::color::rgb_to_oklab(c))
            .collect(),
        weight: vec![1.0; inks.len()],
        alpha: vec![1.0; inks.len()],
        rgb: inks,
    };
    let fills = merge_gradient_bands(&mut labels, rgb, w, h, &pal, sigma, bic_lambda(w * h));
    let evals: Vec<_> = fills.iter().map(|f| f.model.eval()).collect();
    let mut used = labels.clone();
    used.sort_unstable();
    used.dedup();
    let at = |p: usize| evals[labels[p] as usize].color_at((p % w) as f64, (p / w) as f64);
    let own = |l: &u16| fills[*l as usize].model.clone();
    ((0..w * h).map(at).collect(), used.iter().map(own).collect())
}

/// Two greys with a soft edge between them stay two flats. The blends along a wide edge are a
/// steep ramp, and bought one gradient for all three that neither side agreed with; along a
/// narrow one they came back as a strip of their own when the area was cut again. An edge too
/// wide to be one may be drawn as a ramp, if it is the picture's.
#[test]
fn two_flats_with_a_soft_edge_stay_two() {
    let (w, h) = (60usize, 40usize);
    for steps in [1.0f32, 2.0, 3.0, 4.0] {
        let rgb: Vec<[f32; 3]> = (0..w * h)
            .map(|p| {
                let x = (p % w) as f32;
                let v = 0.55 + 0.05 * ((x - 28.0) / steps).clamp(0.0, 1.0);
                [(v * 255.0).round() / 255.0; 3]
            })
            .collect();
        let (drawn, regions) = merged(&rgb, w, h, &[rgb[0][0], rgb[w - 1][0]]);
        assert!(
            regions == 2 || steps == 4.0,
            "{steps} steps: {regions} regions"
        );
        for (p, (a, b)) in drawn.iter().zip(&rgb).enumerate() {
            // Up to three steps wide, the edge is drawn sharp, and its own pixels are blends.
            let blend = steps < 4.0 && (28..=28 + steps as usize).contains(&(p % w));
            let level = if steps < 4.0 { 0.6 } else { 1.1 };
            let right = blend || (a[0] - b[0]).abs() < level / 255.0;
            assert!(right, "{steps} steps, {} across: {a:?} for {b:?}", p % w);
        }
    }
}

/// The bar of a dumbbell on white: five rows, each twelve levels darker than the last, is one
/// shape with one gradient, not a strip for every shade (`emoji_u1f3cb_200d_2642` at 128 px).
#[test]
fn a_shaded_bar_five_pixels_thick_is_one_gradient() {
    let (w, h) = (60usize, 40usize);
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .map(|p| match p / w {
            y @ 18..=22 if (5..55).contains(&(p % w)) => [(176 - 12 * (y - 18)) as f32 / 255.0; 3],
            _ => [1.0; 3],
        })
        .collect();
    let inks = [1.0, 164.0 / 255.0, 134.0 / 255.0];
    let (drawn, regions) = merged(&rgb, w, h, &inks);
    assert_eq!(regions, 2, "the bar and the page");
    // Its ends are rounder than the artist's: a gradient under three pixels wide is taken for an
    // edge, and the rows at the bar's edges, which may be blends, are not measured.
    for x in 15..45 {
        let row = |y: usize| drawn[y * w + x][0];
        for y in 18..=22 {
            let off = (row(y) - rgb[y * w + x][0]).abs();
            assert!(off < 8.0 / 255.0, "{x},{y}: {off}");
            assert!(
                y == 18 || row(y) < row(y - 1),
                "{x},{y}: darker down the bar"
            );
        }
    }
}

/// A small brown shape on yellow whose nearest ink is the grey of a bar elsewhere is brown: an
/// eyebrow two pixels thick has no interior, and took the grey (`emoji_u1f3cb_200d_2642`).
#[test]
fn a_small_shape_takes_no_colour_it_does_not_show() {
    let (w, h) = (60usize, 40usize);
    let (yellow, grey, brown) = ([1.0, 0.79, 0.16], [0.48f32; 3], [0.43f32, 0.3, 0.25]);
    let at = |p: usize| match (p % w, p / w) {
        (10..=50, 25..=34) => grey,
        (20..=29, 8..=9) => brown,
        _ => yellow,
    };
    let rgb: Vec<[f32; 3]> = (0..w * h).map(at).collect();
    let (drawn, _) = merged_in(&rgb, w, h, vec![yellow, grey], 0.5 / 255.0);
    for p in [8 * w + 24, 30 * w + 30, 0] {
        let near = (0..3).all(|k| (drawn[p][k] - rgb[p][k]).abs() < 2.0 / 255.0);
        assert!(near, "{:?} for {:?}", drawn[p], rgb[p]);
    }
}

/// See-through highlights that overlap over one colour are one shape. Every band of the palette
/// goes round both, so no union of bands is one gradient, and whole bands came back as flat
/// strips. Cut into a region each, the overlap, where the colour is neither's, came out in
/// slivers with jagged edges (the peach, `noto-emoji/emoji_u1f351`).
#[test]
fn see_through_highlights_that_overlap_are_one_shape() {
    let (w, h) = (96usize, 64usize);
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .map(|p| {
            let (x, y) = ((p % w) as f64, (p / w) as f64);
            let over = |under: f64, to: f64, cx: f64, cy: f64, r: f64| {
                let a = ((1.0 - (x - cx).hypot(y - cy) / r) / 0.7).clamp(0.0, 1.0);
                under + (to - under) * a
            };
            let v = over(over(0.35, 0.6, 38.0, 30.0, 34.0), 0.8, 58.0, 36.0, 24.0);
            [(v * 255.0).round() as f32 / 255.0; 3]
        })
        .collect();
    let inks: Vec<f32> = (0..8).map(|i| 0.35 + 0.065 * i as f32).collect();
    let (drawn, regions) = merged(&rgb, w, h, &inks);
    let off = |p: &usize| (drawn[*p][0] - rgb[*p][0]).abs() > 2.0 / 255.0;
    let wrong = (0..w * h).filter(off).count();
    assert!(wrong < w * h / 100, "{wrong} px off");
    assert_eq!(regions, 1);
}

/// Lines of other colours through a shaded area are real edges on both sides, and stay: the
/// gaps between the bristles of `noto-emoji/emoji_u1faa5` were painted over. Each keeps its own
/// colour, thin ones too: they used to share the palette entry of what is around them.
#[test]
fn lines_through_a_shaded_area_stay() {
    let (w, h) = (96usize, 64usize);
    for wide in [2, 3, 4] {
        let on =
            |p: usize, at: usize| (at..at + wide).contains(&(p % w)) && (12..52).contains(&(p / w));
        let rgb: Vec<[f32; 3]> = (0..w * h)
            .map(|p| {
                let (x, y) = ((p % w) as f64, (p / w) as f64);
                let glow = |cx: f64, r: f64| (1.0 - (x - cx).hypot(y - 32.0) / r).max(0.0);
                let v = if on(p, 20) {
                    0.5
                } else if on(p, 40) {
                    0.6
                } else {
                    0.7 + 0.2 * glow(60.0, 30.0) + 0.1 * glow(80.0, 24.0)
                };
                [(v * 255.0).round() as f32 / 255.0; 3]
            })
            .collect();
        let inks: Vec<f32> = (0..6).map(|i| 0.7 + 0.05 * i as f32).collect();
        let (drawn, _) = merged(&rgb, w, h, &inks);
        let line = |p: &usize| on(*p, 20) || on(*p, 40);
        let kept = (0..w * h).filter(line);
        let kept = kept.filter(|&p| (drawn[p][0] - rgb[p][0]).abs() < 0.02);
        assert_eq!(kept.count(), 2 * wide * 40, "{wide} px wide");
    }
}

/// A colour that changes within a few pixels and is level to either side is an edge between two
/// shapes, however well a ramp fits it; the same change over many pixels is shading, and so is
/// a steep stretch that goes on to either side.
#[test]
fn a_ramp_between_two_level_colours_is_shading_only_if_it_is_wide() {
    let ramp = |wide: f64, at: [f32; 4]| FillModel::Linear {
        p0: (10.0, 0.0),
        p1: (70.0, 0.0),
        c0: [at[0]; 3],
        c1: [at[3]; 3],
        interp: Interp::Srgb,
        mids: vec![(0.5, [at[1]; 3]), (0.5 + wide / 60.0, [at[2]; 3])],
    };
    let step = [0.4, 0.4, 0.6, 0.6];
    for (wide, clean, lossy) in [(2.0, true, true), (6.0, false, true), (12.0, false, false)] {
        assert_eq!(ramp(wide, step).has_edge(LEAST_RAMP), clean, "{wide} px");
        assert_eq!(ramp(wide, step).has_edge(LEAST_RAMP_LOSSY), lossy, "{wide}");
    }
    assert!(!ramp(2.0, [0.2, 0.4, 0.6, 0.8]).has_edge(LEAST_RAMP));
    assert!(!ramp(2.0, [0.4, 0.4, 0.42, 0.42]).has_edge(LEAST_RAMP));
}

/// Two flat tiles whose edge a codec drew over four pixels, in an image noisy enough for one
/// gradient to pass for both: `synthetic/mosaic_grid6` as a JPEG had five.
#[test]
fn an_edge_a_codec_blurred_is_still_an_edge() {
    let (w, h) = (80usize, 48usize);
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .map(|p| [0.4 + 0.1 * (((p % w) as f32 - 38.0) / 4.0).clamp(0.0, 1.0); 3])
        .collect();
    // One ink for both, as a palette that allows for the noise has it.
    let (drawn, fills) = merged_at(&rgb, w, h, &[0.45], 4.7 / 255.0);
    assert!(fills.iter().all(|f| !f.is_gradient()), "{fills:?}");
    for (p, (a, b)) in drawn.iter().zip(&rgb).enumerate() {
        let blend = (37..=43).contains(&(p % w));
        assert!(blend || (a[0] - b[0]).abs() < 0.01, "{}: {a:?}", p % w);
    }
}

/// A thin dark wedge on a light area has hardly a pixel that is not half its ground's colour:
/// it is one flat colour, and no gradient (the gaps between the bristles of
/// `noto-emoji/emoji_u1faa5` had six).
#[test]
fn a_thin_wedge_is_one_colour() {
    let (w, h) = (72usize, 60usize);
    let half = |y: f64| 1.6 * (1.0 - (y - 8.0) / 44.0);
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .map(|p| {
            let (x, y) = ((p % w) as f64, (p / w) as f64);
            let ground = 0.75 + 0.003 * x;
            let over = |a: f64, b: f64| (a.min(x + 0.5) - b.max(x - 0.5)).max(0.0);
            let cover = if (8.0..=52.0).contains(&y) {
                over(36.3 + half(y), 36.3 - half(y))
            } else {
                0.0
            };
            [((ground + (0.35 - ground) * cover) * 255.0).round() as f32 / 255.0; 3]
        })
        .collect();
    let inks: Vec<f32> = (0..6).map(|i| 0.75 + 0.04 * i as f32).collect();
    let (drawn, fills) = merged_at(&rgb, w, h, &inks, 0.5 / 255.0);
    let wedge = fills
        .iter()
        .filter(|f| f.stops().iter().any(|s| s.1[0] < 0.6));
    let wedge: Vec<_> = wedge.collect();
    assert!(matches!(wedge[..], [FillModel::Flat(_)]), "{wedge:?}");
    assert!((drawn[20 * w + 36][0] - 0.35).abs() < 0.02);
}

/// A gradient that something else cuts in two is drawn with one definition, not with two that
/// nearly agree, and one that runs another way keeps its own.
#[test]
fn a_gradient_cut_in_two_is_one_gradient() {
    let (w, h) = (90usize, 40usize);
    for one in [true, false] {
        let rgb: Vec<[f32; 3]> = (0..w * h)
            .map(|p| {
                let (x, y) = ((p % w) as f64, (p / w) as f64);
                let v = match p % w {
                    42..=47 => 0.1,
                    48.. if !one => 0.3 + 0.01 * y,
                    _ => 0.3 + 0.006 * x,
                };
                [(v * 255.0).round() as f32 / 255.0; 3]
            })
            .collect();
        let mut inks: Vec<f32> = (0..9).map(|i| 0.3 + 0.075 * i as f32).collect();
        inks.push(0.1);
        let (_, fills) = merged_at(&rgb, w, h, &inks, 0.5 / 255.0);
        let mut ramps: Vec<_> = fills.iter().filter(|f| f.is_gradient()).collect();
        ramps.dedup();
        assert_eq!(ramps.len(), if one { 1 } else { 2 }, "{ramps:?}");
    }
}

/// The page that a glow runs out into has its own colour to the last level, though no gradient
/// of a few stops follows the glow exactly: fitted together with the rest it came back as
/// `#fffffe` everywhere (`noto-emoji/emoji_u1f56f` on white).
#[test]
fn the_page_around_a_glow_keeps_its_colour() {
    let (w, h) = (120usize, 80usize);
    let level = |c: [f32; 3]| c.map(|v| (v * 255.0).round() as i32);
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .map(|p| {
            let (x, y) = ((p % w) as f64, (p / w) as f64);
            let glow = (1.0 - (x - 60.0).hypot(y - 40.0) / 36.0).max(0.0).powi(3);
            [0.02, 0.2, 0.6].map(|k| ((1.0 - k * glow) * 255.0).round() as f32 / 255.0)
        })
        .collect();
    let inks: Vec<f32> = (0..6).map(|i| 0.4 + 0.12 * i as f32).collect();
    let (drawn, _) = merged_at(&rgb, w, h, &inks, 0.5 / 255.0);
    let page = (0..w * h).filter(|&p| rgb[p] == [1.0; 3]);
    let off = page.filter(|&p| level(drawn[p]) != [255; 3]).count();
    assert_eq!(off, 0, "{:?}", drawn[0]);
}

/// What a codec leaves in a small shape is not shading: ripples of its blocks in all channels,
/// and the colour of a larger block a shade off. A disc like that is one flat colour.
#[test]
fn noise_in_a_small_shape_is_not_shading() {
    let (w, h) = (48usize, 48usize);
    for seed in 0..8usize {
        let noise = |i: usize, k: usize| {
            let mut s = (i * 7919 + k * 104_729 + seed * 1_299_709) as u32 | 1;
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            f64::from(s % 2001) / 1000.0 - 1.0
        };
        let rgb: Vec<[f32; 3]> = (0..w * h)
            .map(|p| {
                let (x, y) = ((p % w) as f64, (p / w) as f64);
                let inside = (11.5 - (x - 23.0).hypot(y - 24.0)).clamp(0.0, 1.0);
                let ripple = 6.0 * ((x * 0.8).cos() + (y * 0.8).cos());
                let light = ripple * noise(p / w / 8 * 6 + p % w / 8, 0);
                let blue = 48.0 * noise(p / w / 16 * 3 + p % w / 16, 1);
                let disc = [252.0 + light, 234.0 + light, 43.0 + light + blue];
                disc.map(|c| {
                    let v = 40.0 + light + (c - 40.0 - light) * inside;
                    v.round().clamp(0.0, 255.0) as f32 / 255.0
                })
            })
            .collect();
        let (_, fills) = merged_at(&rgb, w, h, &[40.0 / 255.0, 0.72], 3.3 / 255.0);
        assert!(fills.iter().all(|f| !f.is_gradient()), "{seed}: {fills:?}");
    }
}

/// A few pixels that no colour explains do not buy a shape, however far off they are: written
/// out as they are they cost less. Each used to count for its full misfit, thousands of nats,
/// and a colour that missed them all by a little less paid for itself. (The half covered pixels
/// round the disc of `bindings/contract/tiny.png` came back as a sliver of a red of their own.)
/// As many of one colour are a shape.
#[test]
fn strays_do_not_buy_a_shape() {
    let (w, h) = (128usize, 128usize);
    for (strays, want) in [([150, 114, 174, 126, 162, 138], 2), ([150; 6], 3)] {
        let rgb = (0..w * h).map(|p| {
            let (x, y) = (p % w, p / w);
            let v = match () {
                _ if !(20..108).contains(&x) || !(30..90).contains(&y) => 255,
                _ if (60..66).contains(&x) && y == 60 => strays[x - 60],
                _ => 102,
            };
            [v as f32 / 255.0; 3]
        });
        let rgb: Vec<[f32; 3]> = rgb.collect();
        let (_, fills) = merged(&rgb, w, h, &[0.4, 1.0]);
        assert_eq!(fills, want, "{strays:?}");
    }
}

/// The line around a shape, of a colour between the two it parts, is no shading where it runs
/// along a diagonal either, though its flank is not as steep there as an edge is along a row.
/// See-through layers over a few of its pixels made one of it (eight on
/// `twemoji/1f486-1f3fb-200d-2642-fe0f`, which has none).
#[test]
fn a_contour_along_a_diagonal_is_not_shading() {
    let (w, h) = (48usize, 48usize);
    let (skin, line, hair) = (
        [247.0, 222.0, 206.0],
        [200.0, 116.0, 88.0],
        [41.0, 2.0, 5.0],
    );
    let mix = |a: [f64; 3], b: [f64; 3], t: f64| -> [f64; 3] {
        std::array::from_fn(|k| a[k] + t * (b[k] - a[k]))
    };
    let across = [
        mix(skin, line, 0.29),
        mix(skin, line, 0.49),
        mix(mix(skin, line, 0.55), hair, 0.2),
        mix(line, hair, 0.9),
        hair,
    ];
    for long in [5usize, 7, 10] {
        // Skin at the top left. Its edge runs down, `long` pixels along the diagonal, and left.
        let edge = 26 + long;
        let rgb: Vec<[f32; 3]> = (0..w * h)
            .map(|p| {
                let (x, y) = (p % w, p / w);
                let past = (x + y + long).checked_sub(2 * edge + 1);
                let c = match past {
                    _ if x.min(y) < 3 || x.max(y) >= 45 => [255.0; 3],
                    _ if x.max(y) > edge => hair,
                    Some(past) => across[past.min(4)],
                    None if x.max(y) == edge => mix(skin, line, 0.5),
                    None => skin,
                };
                c.map(|v| v.round() as f32 / 255.0)
            })
            .collect();
        // The line is too thin for a colour of its own in the palette.
        let inks = [skin, hair, [255.0; 3]].map(|c| c.map(|v| v as f32 / 255.0));
        let (_, fills) = merged_in(&rgb, w, h, inks.to_vec(), 0.5 / 255.0);
        assert!(fills.iter().all(|f| !f.is_gradient()), "{long}: {fills:?}");
    }
}

/// A strip of hair on white as a JPEG shows it: its edges spread over four pixels, and brightness
/// that wavers beside them. `shade` is its colour, by row.
fn hair_in_a_jpeg((w, h): (usize, usize), shade: impl Fn(f32, f32) -> f32) -> Vec<[f32; 3]> {
    let pixel = |p: usize| {
        let (x, y) = ((p % w) as f32, (p / w) as f32);
        let bent = 6.0 * (y / 14.0).sin();
        let from_edge = (x - 14.0 - bent).min(w as f32 - 15.0 + bent - x);
        let from_edge = from_edge.min(y - 8.0).min(h as f32 - 9.0 - y);
        let ripple = 5.0 * (-(from_edge / 5.0).powi(2)).exp() * ((x * 0.8).cos() + (y * 0.8).cos());
        let t = ((from_edge + 2.0) / 4.0).clamp(0.0, 1.0);
        let inside = t * t * (3.0 - 2.0 * t);
        let v = 255.0 + (shade(x, y) - 255.0) * inside + ripple;
        [v.round().clamp(0.0, 255.0) / 255.0; 3]
    };
    (0..w * h).map(pixel).collect()
}

/// Hair that is lit from above has one gradient, not a light piece and a dark one with a line
/// between them that the picture has not (the ponytails of
/// `noto-emoji/emoji_u1f469_1f3fe_200d_1faef_200d_1f469_1f3fd`).
#[test]
fn a_shading_in_a_jpeg_is_one_shape() {
    let (w, h) = (72usize, 110usize);
    let rgb = hair_in_a_jpeg((w, h), |_, y| {
        55.0 + 18.0 * (1.0 - (y - 8.0) / 20.0).clamp(0.0, 1.0)
    });
    let (drawn, fills) = merged_at(&rgb, w, h, &[55.0 / 255.0, 73.0 / 255.0, 1.0], 2.5 / 255.0);
    let step = |p: usize| 255.0 * (drawn[p][0] - drawn[p + w][0]).abs();
    let hair = |p: &usize| (24..48).contains(&(p % w)) && (14..h - 14).contains(&(p / w));
    let worst = (0..w * h).filter(hair).map(step).fold(0.0, f32::max);
    assert!(worst < 3.0, "{worst}: {fills:?}");
}

/// And where the picture has an edge, however faint, the two sides stay two: one gradient for a head
/// of hair and the ponytail behind it cost less than both, and had no line between them.
#[test]
fn a_faint_edge_in_a_jpeg_is_kept() {
    let (w, h) = (72usize, 110usize);
    let edge = |y: f32| ((y - 48.0) / 3.0).clamp(0.0, 1.0);
    let rgb = hair_in_a_jpeg((w, h), |_, y| {
        let above = 50.0 + 24.0 * ((y - 20.0) / 28.0).clamp(0.0, 1.0);
        above + (52.0 - above) * edge(y)
    });
    let (drawn, fills) = merged_at(&rgb, w, h, &[52.0 / 255.0, 70.0 / 255.0, 1.0], 2.5 / 255.0);
    let at = |y: usize| 255.0 * drawn[y * w + w / 2][0];
    assert!(at(46) - at(52) > 14.0, "{} {}: {fills:?}", at(46), at(52));
}

/// What `paint` says of a pixel, with a codec's ripple of a few levels on it.
fn rippled((w, h): (usize, usize), paint: impl Fn(f32, f32) -> f32) -> Vec<[f32; 3]> {
    let pixel = |p: usize| {
        let (x, y) = ((p % w) as f32, (p / w) as f32);
        let ripple = 2.5 * (x * 0.8 + 2.0 * (y / 8.0).floor()).cos() * (y * 0.5).cos();
        [(paint(x, y) + ripple).round().clamp(0.0, 255.0) / 255.0; 3]
    };
    (0..w * h).map(pixel).collect()
}

/// A band that fades into the shape beside it is one shape. Its strips were cut where the ripple
/// had put them, by 14 levels here, and drawn as teeth across the cuff of
/// `noto-emoji/emoji_u1f9be`.
#[test]
fn a_band_that_fades_in_a_jpeg_is_one_shape() {
    let (w, h) = (60usize, 100usize);
    let rgb = rippled((w, h), |x, y| {
        let band = 212.0 - 60.0 * ((y - 35.0) / 40.0).clamp(0.0, 1.0);
        let inside = ((x - 20.0).min(31.0 - x) / 2.0 + 0.5).clamp(0.0, 1.0);
        150.0 + (band - 150.0) * inside
    });
    let inks = [150.0 / 255.0, 172.0 / 255.0, 212.0 / 255.0];
    let (drawn, fills) = merged_at(&rgb, w, h, &inks, 2.5 / 255.0);
    let at = |y: usize| 255.0 * drawn[y * w + 25][0];
    let worst = (6..80)
        .map(|y| (at(y) - at(y + 1)).abs())
        .fold(0.0, f32::max);
    assert!(worst < 5.0, "{worst}: {fills:?}");
}

/// A faint shape is none of the shading around it: each of its pixels takes its edge for noise, all
/// of them together do not (the drops on the snow of `noto-emoji/emoji_u1f3c2_1f3fd`).
#[test]
fn a_faint_drop_in_a_jpeg_stays() {
    let (w, h) = (80usize, 80usize);
    let rgb = rippled((w, h), |x, y| {
        let from = ((x - 40.0).powi(2) + (y - 40.0).powi(2)).sqrt();
        let snow = 215.0 + 0.3 * x;
        snow + (235.0 - snow) * (8.5 - from).clamp(0.0, 1.0)
    });
    let (drawn, fills) = merged_at(&rgb, w, h, &[227.0 / 255.0, 235.0 / 255.0], 5.0 / 255.0);
    let at = |x: usize| 255.0 * drawn[40 * w + x][0];
    let rise = at(40) - 0.5 * (at(26) + at(54));
    assert!(rise > 6.0, "{rise}: {fills:?}");
}
