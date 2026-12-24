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
        w,
        h,
        [&pixels, &[]],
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
        w,
        h,
        [&pixels, &[]],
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
        4,
        4,
        [&(0..16).collect::<Vec<_>>(), &[]],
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
    };
    let (unbounded, all) = spend(capped(u64::MAX));
    assert_eq!(all.stop, None, "the unbounded loop ends by itself");
    assert_eq!(run(MergeBudget::new(w, h, None)), unbounded);
    // Waves and common-pixel gains are shared between threads: the same merges, fills and
    // work on any number of them.
    for threads in [1, 2, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a pool");
        let (got, left) = pool.install(|| share::always(|| spend(capped(u64::MAX))));
        assert_eq!(got, unbounded, "{threads} threads");
        assert_eq!(left.spent, all.spent, "{threads} threads");
    }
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

/// The gain reads colours only at the pixels it prices; it is the number it was when it
/// gathered a full [`Samples`] of the union first, bit for bit.
#[test]
fn the_gain_without_gathered_colours_is_the_gathered_one() {
    let (w, h) = (300usize, 260usize);
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .map(|p| {
            let (x, y) = ((p % w) as f32 / w as f32, (p / w) as f32 / h as f32);
            [x, 0.3 + 0.4 * y, ((p * 7919) % 101) as f32 / 400.0]
        })
        .collect();
    let group: Vec<u32> = (0..w * h)
        .map(|p| u32::from(p % w > 140) + 2 * u32::from(p % w > 280))
        .collect();
    let side = |g: u32| {
        (0..w * h)
            .rev()
            .filter(|&p| group[p] == g)
            .collect::<Vec<_>>()
    };
    let (a, b) = (side(0), side(1));
    let evidence = |p: usize| p % 7 != 3;
    let (left, right) = (
        flat_only([0.2, 0.5, 0.1], 2.0),
        flat_only([0.7, 0.5, 0.1], 2.0),
    );
    let mut union = flat_only([0.5; 3], 2.0);
    union.model = FillModel::Linear {
        p0: (0.0, 0.0),
        p1: (w as f64, 0.0),
        c0: [0.0, 0.5, 0.1],
        c1: [1.0, 0.5, 0.1],
        interp: Interp::Srgb,
        mids: Vec::new(),
    };
    let (sigma, lambda) = (0.004, 2.0);
    let all: Vec<usize> = a.iter().chain(&b).copied().collect();
    let member = |p: usize| group[p] < 2;
    let s = collect_samples(&rgb, None, w, h, &all, member, evidence, true);
    let stride = (s.len() / fit_cap()).max(1);
    let (mut difference, mut used) = (0.0, 0);
    for i in (0..s.len()).step_by(stride) {
        let own = if group[s.px[i]] == 0 { &left } else { &right };
        let split = own.model.eval().color_at(s.x[i], s.y[i]);
        let merged = union.model.eval().color_at(s.x[i], s.y[i]);
        for c in 0..3 {
            let old = ((s.srgb[i][c] - split[c]).abs() as f64 - QUANT_HALF_STEP).max(0.0);
            let new = ((s.srgb[i][c] - merged[c]).abs() as f64 - QUANT_HALF_STEP).max(0.0);
            difference += old * old - new * new;
        }
        used += 1;
    }
    let want = 0.5 * difference / (sigma * sigma) * s.len() as f64 / used as f64
        + lambda * (left.params + right.params - union.params);
    let got = common_pixel_gain(
        &rgb,
        w,
        h,
        [&a, &b],
        &group,
        &evidence,
        0,
        1,
        &left,
        &right,
        &union,
        sigma,
        lambda,
    );
    assert!(stride > 1, "the subsample is exercised");
    assert_eq!(got.map(f64::to_bits), Some(want.to_bits()));
}

/// Sampling in raster order takes what filtering the lists and sorting the rest took: long
/// and short lists, lists that reach the last pixel, and one that holds a pixel twice.
#[test]
fn samples_in_raster_order_are_the_filtered_list_sorted() {
    let (w, h) = (250usize, 200usize);
    let n = w * h;
    let group = |p: usize| (p % w) / 40 + (p / w) / 30;
    let evidence = |p: usize| p % 11 != 5;
    let member = |p: usize| group(p) % 3 != 1;
    for (step, twice) in [(1usize, false), (3, false), (2, true), (700, false)] {
        let mut px: Vec<usize> = (0..n).step_by(step).chain([n - 1]).collect();
        px.dedup();
        let len = px.len();
        for k in 0..len {
            px.swap(k, (k * 7919 + 13) % len);
        }
        if twice {
            px.push(px[len / 2]);
        }
        let (a, b) = px.split_at(len / 3);
        for strict in [false, true] {
            let mut want: Vec<usize> = px
                .iter()
                .copied()
                .filter(|&p| {
                    let (x, y) = (p % w, p / w);
                    evidence(p)
                        && (!strict
                            || (x > 0
                                && x + 1 < w
                                && y > 0
                                && y + 1 < h
                                && [p - 1, p + 1, p - w, p + w].into_iter().all(member)))
                })
                .collect();
            want.sort_unstable();
            assert!(!want.is_empty());
            let marks = raster_marks([a, b], n);
            assert_eq!(marks.is_some(), !twice && step < 100, "every {step}");
            let got = sample_pixels(w, h, [a, b], member, evidence, strict);
            assert_eq!(got, want, "every {step}, strict {strict}");
        }
    }
}

/// The seams found on every core and counted in turn are those of the one loop over the
/// pixels, on an image large enough for the search to be split.
#[test]
fn seams_found_in_parallel_equal_the_loop() {
    let (w, h) = (211usize, 157usize);
    assert!(w * h > 4 * 4096);
    let labels: Vec<u16> = (0..w * h)
        .map(|p| (((p % w) / 9 + (p / w) / 7) % 4) as u16)
        .collect();
    let (comp, _, comp_label) = label_components(&labels, w, h);
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .map(|p| {
            let base = [0.2, 0.21, 0.5, 0.9][labels[p] as usize];
            [base + (p * 7919 % 11) as f32 / 900.0; 3]
        })
        .collect();
    let same = |a: u16, b: u16| a + b != 3;
    let classes: [Option<&(dyn Fn(u16, u16) -> bool + Sync)>; 2] = [None, Some(&same)];
    for (same_class, inner) in classes.into_iter().zip([true, false]) {
        let empty: SeamCounts = vec![HashMap::new(); comp_label.len()];
        let (mut adj, mut smooth, mut sharp) = (empty.clone(), empty.clone(), empty);
        let mut add = |a: u32, b: u32, p: usize, q: usize| {
            *adj[a as usize].entry(b).or_insert(0) += 1;
            if inner && regions::smooth_step(rgb[p], rgb[q]) {
                *smooth[a as usize].entry(b).or_insert(0) += 1;
            }
            if regions::edge_step(rgb[p], rgb[q]) {
                *sharp[a as usize].entry(b).or_insert(0) += 1;
            }
        };
        for p in 0..w * h {
            let right = (p % w + 1 < w).then_some(p + 1);
            let below = (p / w + 1 < h).then_some(p + w);
            for q in right.into_iter().chain(below) {
                let (a, b) = (comp[p], comp[q]);
                let admitted =
                    same_class.is_none_or(|f| f(comp_label[a as usize], comp_label[b as usize]));
                if a != b && admitted {
                    add(a, b, p, q);
                    add(b, a, p, q);
                }
            }
        }
        assert!(sharp.iter().any(|m| !m.is_empty()));
        assert!(!inner || smooth.iter().any(|m| !m.is_empty()));
        let want = (adj, smooth, sharp);
        for threads in [1, 2, 16] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
            let got = pool.expect("a pool").install(|| {
                share::always(|| {
                    component_adjacency(&comp, &comp_label, &rgb, w, h, same_class, inner)
                })
            });
            assert!(got == want, "{threads} threads");
        }
    }
}
