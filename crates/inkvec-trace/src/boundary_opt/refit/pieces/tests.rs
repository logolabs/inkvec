//! The stage as a whole, judged by the refit's tests' own rasteriser, and how it measures
//! turning.

use super::super::tests::{
    coverage, disc, error, image, leaf, map_of, noise, outline, polygon, pt, INK, PAPER,
};
use super::*;
use std::f64::consts::{FRAC_PI_2, PI};

const LAMBDA: f64 = 7.0;

fn half_turn(p: Point, r: f64, end: Point) -> (Point, Segment) {
    (p, Segment::circular_arc(r, false, true, end))
}

/// Points along closed outlines, close together, as the tracer would have measured them.
fn measured(shape: &[Point]) -> Vec<Point> {
    let mut out = Vec::new();
    for (i, &a) in shape.iter().enumerate() {
        let b = shape[(i + 1) % shape.len()];
        let n = (a.dist(b) / 0.7).ceil().max(1.0);
        out.extend((0..n as usize).map(|j| {
            let t = j as f64 / n;
            pt(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y))
        }));
    }
    out
}

/// Run the stage on one boundary measured along `truth`.
fn run(rgb: &[[f32; 3]], truth: &[Point], d: &mut Drawing, written: u32) -> Option<Changes> {
    let mut map = map_of(1);
    map.edges[0].points = measured(truth);
    map.edges[0].sigma = vec![0.1; map.edges[0].points.len()];
    let fills = [FillModel::Flat(PAPER), FillModel::Flat(INK)];
    let target = Target {
        rgb,
        alpha: None,
        fills: &fills,
        symmetry: &crate::symmetry::detect(&map, &[], &[]),
        decimals: 2,
        written: &[written],
        noise: NOISE,
    };
    let cfg = FitConfig {
        lambda: LAMBDA,
        ..FitConfig::default()
    };
    improve(&map, &target, &cfg, d, &[false], &|_, _| {})
}

/// What the stage lowers: half the squared error, in grey levels, and the price of the
/// numbers.
fn total(rgb: &[[f32; 3]], d: &Drawing) -> f64 {
    0.5 * 255.0 * 255.0 * error(rgb, &d.0, &d.1)
        + LAMBDA * NOISE * NOISE * numbers(&d.0[0].segments)
}

fn sampled(shape: &[Point], n: usize) -> FittedPath {
    let at: Vec<Point> = (0..n).map(|i| shape[i * shape.len() / n]).collect();
    FittedPath {
        start: at[0],
        segments: at[1..]
            .iter()
            .chain([&at[0]])
            .map(|&q| Segment::Line(q))
            .collect(),
        closed: true,
    }
}

#[test]
fn turning_is_the_tangents_not_the_chords() {
    let of = |p: Point, s: Segment| bends([(p, &s)]).turn;
    let (p, half) = half_turn(pt(0.0, 0.0), 5.0, pt(10.0, 0.0));
    assert!((of(p, half) - 180.0).abs() < 1e-6);
    // Three quarters of an ellipse lying askew: its tangent turns as far as its normal does.
    let (rx, ry, phi) = (9.0, 4.0, 0.7f64);
    let on = |t: f64| {
        let ((s, c), (sp, cp)) = (t.sin_cos(), phi.sin_cos());
        pt(
            20.0 + rx * c * cp - ry * s * sp,
            20.0 + rx * c * sp + ry * s * cp,
        )
    };
    let arc = Segment::Arc {
        rx,
        ry,
        phi,
        large_arc: true,
        sweep: true,
        end: on(3.0 * FRAC_PI_2),
    };
    assert!((of(on(0.0), arc) - 270.0).abs() < 1e-6);
    assert_eq!(of(p, Segment::Line(pt(3.0, 4.0))), 0.0);
    let s = Segment::Cubic(pt(1.0, 0.0), pt(1.0, 1.0), pt(2.0, 1.0));
    assert!((of(p, s) - 180.0).abs() < 1e-6);
    // Round a closed path, and round each of its joins.
    let square = polygon(&[pt(5.0, 5.0), pt(9.0, 5.0), pt(9.0, 9.0), pt(5.0, 9.0)]);
    let n = square.segments.len();
    let (all, one) = (bending(&square, &(0..n)), bending(&square, &(2..3)));
    assert!((all.turn - 360.0).abs() < 1e-6 && (one.turn - 180.0).abs() < 1e-6);
    // Each of its corners turns by 60° more than makes a corner.
    assert!((all.sharp - 240.0).abs() < 1e-6 && (one.sharp - 120.0).abs() < 1e-6);
}

/// Chains of so many lines that both tips of the leaf are within the band around them.
#[test]
fn a_chain_of_lines_becomes_a_few_curves() {
    let truth = outline(&leaf(&mut || 0.0), None);
    let rgb = image(&coverage(std::slice::from_ref(&truth)));
    for n in [16, 20, 40] {
        let mut d: Drawing = (vec![sampled(&truth, n)], vec![None]);
        let (was, before) = (numbers(&d.0[0].segments), error(&rgb, &d.0, &d.1));
        let changes = run(&rgb, &truth, &mut d, 1).expect("there is something to gain");
        let (now, after) = (numbers(&d.0[0].segments), error(&rgb, &d.0, &d.1));
        assert_eq!(changes.numbers, now - was);
        assert!(after < 0.02 * before, "{n}: {before} to {after}");
        assert!(now <= was + 6.0, "{n}: {was} to {now}");
        let curved = |s: &Segment| !matches!(s, Segment::Line(_));
        assert!(d.0[0].segments.iter().any(curved), "{n}");
    }
}

#[test]
fn one_curve_where_the_image_has_two_becomes_two() {
    let truth = leaf(&mut || 0.0);
    let line = outline(&truth, None);
    let rgb = image(&coverage(std::slice::from_ref(&line)));
    // The whole lower side as one cubic: it cannot follow it.
    let mut path = truth;
    let one = Segment::Cubic(pt(6.0, 30.0), pt(28.0, 42.0), pt(33.0, 26.0));
    path.segments.splice(0..2, [one]);
    let mut d: Drawing = (vec![path], vec![None]);
    let before = error(&rgb, &d.0, &d.1);
    let changes = run(&rgb, &line, &mut d, 1).expect("there is something to gain");
    assert!(changes.made > 0 && changes.numbers > 0.0, "{changes:?}");
    let after = error(&rgb, &d.0, &d.1);
    assert!(after < 0.1 * before, "{before} to {after}");
}

#[test]
fn two_curves_where_one_would_do_become_one() {
    let truth = leaf(&mut || 0.0);
    let line = outline(&truth, None);
    let rgb = image(&coverage(std::slice::from_ref(&line)));
    // Its first cubic cut in two: the same outline to the last digit, at the price of one more.
    let mut path = truth.clone();
    let (i, a) = (0..path.segments.len())
        .map(|i| (i, vertex(&path, i)))
        .find(|(i, _)| matches!(path.segments[*i], Segment::Cubic(..)))
        .expect("the leaf has cubics");
    let Segment::Cubic(b, c, d) = path.segments[i] else {
        unreachable!()
    };
    let mid = |p: Point, q: Point| pt(0.5 * (p.x + q.x), 0.5 * (p.y + q.y));
    let (ab, bc, cd) = (mid(a, b), mid(b, c), mid(c, d));
    let (abc, bcd) = (mid(ab, bc), mid(bc, cd));
    let halves = [
        Segment::Cubic(ab, abc, mid(abc, bcd)),
        Segment::Cubic(bcd, cd, d),
    ];
    path.segments.splice(i..=i, halves);
    let mut d: Drawing = (vec![path], vec![None]);
    let changes = run(&rgb, &line, &mut d, 1).expect("a curve to save");
    assert_eq!(changes.numbers, -inkvec_fit::cost::cubic_params());
    assert_eq!(d.0[0].segments.len(), truth.segments.len());
    assert!(error(&rgb, &d.0, &d.1) < 2e-3);
}

/// A side that waves by `a` px in the image and is straight in the drawing. Following it takes
/// a few numbers, which even a faint wave is worth, and turning, which only a strong one is:
/// what it gains grows with the square of `a` and what it turns by with `a`.
#[test]
fn a_faint_wave_is_not_followed_and_a_strong_one_is() {
    let turned = |a: f64| {
        let wave = (0..=112).map(|i| 6.0 + f64::from(i) / 4.0);
        let top = wave.map(|x| pt(x, 10.0 + a * (2.0 * PI * (x - 6.0) / 14.0).sin()));
        let truth: Vec<Point> = top.chain([pt(34.0, 30.0), pt(6.0, 30.0)]).rev().collect();
        let rgb = image(&coverage(std::slice::from_ref(&truth)));
        let sides = [pt(6.0, 10.0), pt(34.0, 10.0), pt(34.0, 30.0), pt(6.0, 30.0)];
        let mut d: Drawing = (vec![polygon(&sides)], vec![None]);
        run(&rgb, &truth, &mut d, 1);
        bending(&d.0[0], &(0..d.0[0].segments.len())).turn - 360.0
    };
    assert!(turned(0.05) < 1.0);
    assert!(turned(0.2) > 20.0);
}

/// Two lines are written with five numbers fewer than the arc of a rounded corner, and at this
/// size they are worth more than the few grey levels they cost. The corner still stays round.
#[test]
fn a_rounded_corner_is_not_cut_off_to_save_numbers() {
    let (r, a, b) = (1.3, pt(7.3, 9.1), pt(32.6, 30.4));
    let arc = |x, y| Segment::circular_arc(r, false, false, pt(x, y));
    let line = |x, y| Segment::Line(pt(x, y));
    let truth = FittedPath {
        start: pt(a.x + r, a.y),
        segments: vec![
            arc(a.x, a.y + r),
            line(a.x, b.y - r),
            arc(a.x + r, b.y),
            line(b.x - r, b.y),
            arc(b.x, b.y - r),
            line(b.x, a.y + r),
            arc(b.x - r, a.y),
            line(a.x + r, a.y),
        ],
        closed: true,
    };
    let shape = outline(&truth, None);
    let rgb = image(&coverage(std::slice::from_ref(&shape)));
    let mut d: Drawing = (vec![truth], vec![None]);
    run(&rgb, &shape, &mut d, 1);
    let arcs = |s: &&Segment| matches!(s, Segment::Arc { .. });
    let left = d.0[0].segments.iter().filter(arcs).count();
    assert_eq!(left, 4, "{:?}", d.0[0].segments);
}

/// A finger two pixels wide, drawn with a flat end, and a bar with sharp corners where the image
/// has them round by less than a pixel: nothing that is fitted to a point a pixel can tell.
#[test]
fn small_ends_and_corners_become_round() {
    let line = |x, y| Segment::Line(pt(x, y));
    let round = |r, x, y| Segment::circular_arc(r, false, true, pt(x, y));
    let finger = FittedPath {
        start: pt(10.2, 34.0),
        segments: vec![
            line(10.2, 11.0),
            round(1.0, 12.2, 11.0),
            line(12.2, 34.0),
            line(10.2, 34.0),
        ],
        closed: true,
    };
    // The same area under a flat end.
    let flat = 11.0 - PI / 4.0;
    let drawn = polygon(&[
        pt(10.2, 34.0),
        pt(10.2, flat),
        pt(12.2, flat),
        pt(12.2, 34.0),
    ]);
    let bar = FittedPath {
        start: pt(8.0, 12.3),
        segments: vec![
            line(29.2, 12.3),
            round(0.8, 30.0, 13.1),
            line(30.0, 24.9),
            round(0.8, 29.2, 25.7),
            line(8.0, 25.7),
            line(8.0, 12.3),
        ],
        closed: true,
    };
    let sharp = polygon(&[pt(8.0, 12.3), pt(30.0, 12.3), pt(30.0, 25.7), pt(8.0, 25.7)]);
    for (truth, drawn, most) in [(finger, drawn, 0.1), (bar, sharp, 0.1)] {
        let shape = outline(&truth, None);
        let rgb = image(&coverage(std::slice::from_ref(&shape)));
        let mut d: Drawing = (vec![drawn], vec![None]);
        let before = error(&rgb, &d.0, &d.1);
        run(&rgb, &shape, &mut d, 1);
        let after = error(&rgb, &d.0, &d.1);
        assert!(after < most * before, "{before} to {after}: {:?}", d.0[0]);
        let curved = |s: &&Segment| !matches!(s, Segment::Line(_));
        assert!(d.0[0].segments.iter().filter(curved).count() <= 2);
    }
}

/// The promise the stage makes, over drawings of the right shape and the wrong pieces, a
/// little off and badly off, clean images and noisy ones.
#[test]
fn the_total_never_rises() {
    let mut changed = 0;
    for seed in 1..=24u64 {
        let mut n = noise(seed);
        let truth = outline(&leaf(&mut || 0.5 * n()), None);
        let mut rgb = image(&coverage(std::slice::from_ref(&truth)));
        if seed % 3 == 0 {
            for p in &mut rgb {
                *p = p.map(|c| (c + 0.15 * n() as f32).clamp(0.0, 1.0));
            }
        }
        let by = [0.02, 0.2, 0.6][seed as usize % 3];
        let mut path = sampled(&truth, 6 + 3 * (seed as usize % 9));
        for s in &mut path.segments {
            if let Segment::Line(q) = s {
                (q.x, q.y) = (q.x + by * n(), q.y + by * n());
            }
        }
        path.start = path.segments[path.segments.len() - 1].end();
        let mut d: Drawing = (vec![path], vec![None]);
        let before = total(&rgb, &d);
        let turned = bending(&d.0[0], &(0..d.0[0].segments.len())).turn;
        let changes = run(&rgb, &truth, &mut d, 1);
        let after = total(&rgb, &d);
        // The judge samples scan lines, so it is only good to about this much.
        let slack = 0.5 * 255.0 * 255.0 * 2e-3;
        assert!(after <= before + slack, "{seed}: {before} to {after}");
        let turns = bending(&d.0[0], &(0..d.0[0].segments.len())).turn;
        // More turning has to be paid for as well; the last refits move it by a few degrees.
        let bends = LAMBDA * NOISE * NOISE * BEND * (turns - turned - 5.0);
        assert!(
            after + bends <= before + slack,
            "{seed}: {before} to {after}, turning {turned} to {turns}"
        );
        assert!(d.0[0].closed && d.0[0].start.dist(d.0[0].segments.last().unwrap().end()) < 1e-9);
        changed += usize::from(changes.is_some_and(|c| c.made > 0));
    }
    assert!(changed >= 16, "only {changed} of 24 drawings changed");
}

/// Two boundaries that meet at both their ends still do after a round, whichever of its
/// changes were taken back. One given up next to one that was kept went back to where the
/// junction had been, and the ground showed through between the shapes on either side
/// (`noto-emoji/emoji_u1f64b_1f3fe_200d_2640`, 512 px).
#[test]
fn boundaries_that_met_still_meet() {
    let mut rounds = 0;
    for seed in 1..=120u64 {
        let mut n = noise(seed);
        let truth = outline(&leaf(&mut || 0.5 * n()), None);
        let rgb = image(&coverage(std::slice::from_ref(&truth)));
        let mut path = sampled(&truth, 8 + 2 * (seed as usize % 6));
        for s in &mut path.segments {
            if let Segment::Line(q) = s {
                (q.x, q.y) = (q.x + 0.5 * n(), q.y + 0.5 * n());
            }
        }
        path.start = path.end();
        let half = path.segments.len() / 2;
        let of = |start: Point, pieces: &[Segment]| FittedPath {
            start,
            segments: pieces.to_vec(),
            closed: false,
        };
        let one = of(path.start, &path.segments[..half]);
        let two = of(one.end(), &path.segments[half..]);
        let mut map = map_of(2);
        let points = measured(&truth);
        for (k, e) in map.edges.iter_mut().enumerate() {
            e.points = points[k * points.len() / 2..(k + 1) * points.len() / 2].to_vec();
            e.sigma = vec![0.1; e.points.len()];
            (e.closed, e.start_node, e.end_node) = (false, k as u32, 1 - k as u32);
        }
        let mut d: Drawing = (vec![one, two], vec![None, None]);
        // Every other pair the other way round, so that both the first and the last piece of a
        // boundary are given up beside a junction that moved.
        if seed % 2 == 0 {
            d.0.iter_mut().for_each(|p| *p = p.reversed());
            for e in &mut map.edges {
                e.points.reverse();
                (e.left, e.right) = (e.right, e.left);
                (e.start_node, e.end_node) = (e.end_node, e.start_node);
            }
        }
        let desk = Desk {
            map: &map,
            target: &Target {
                rgb: &rgb,
                alpha: None,
                fills: &[FillModel::Flat(PAPER), FillModel::Flat(INK)],
                symmetry: &crate::symmetry::detect(&map, &[], &[]),
                decimals: 2,
                written: &[1, 1],
                noise: NOISE,
            },
            cfg: &FitConfig {
                lambda: LAMBDA,
                ..FitConfig::default()
            },
            mirror: &|_, _| {},
        };
        let mut now = View::new(&desk, &d).expect("drawable");
        for steps in &ROUNDS {
            let propose = |k| desk.propose(k, &d, &now, steps, &mut HashSet::new());
            let edits: Vec<Edit> = (0..2).flat_map(propose).collect();
            let Some(round) = desk.round(&d, &now, &edits) else {
                continue;
            };
            (d, now) = (round.drawing, round.view);
            rounds += 1;
            let (one, two) = (&d.0[0], &d.0[1]);
            let apart = one.end().dist(two.start).max(two.end().dist(one.start));
            assert!(apart < 1e-9, "{seed}: {apart} px apart");
        }
    }
    assert!(rounds >= 30, "only {rounds} rounds changed anything");
}

/// A boundary two painted faces share is written twice, and then each number has to be worth
/// twice as much.
#[test]
fn what_is_written_more_often_has_to_gain_more() {
    let truth = leaf(&mut || 0.0);
    let line = outline(&truth, None);
    let rgb = image(&coverage(std::slice::from_ref(&line)));
    let added = |written: u32| {
        let mut d: Drawing = (vec![sampled(&line, 7)], vec![None]);
        let was = numbers(&d.0[0].segments);
        run(&rgb, &line, &mut d, written);
        numbers(&d.0[0].segments) - was
    };
    let (once, never) = (added(1), added(1_000_000));
    assert!(once > 0.0, "{once}");
    assert!(never <= 0.0, "{never}");
}

#[test]
fn primitives_and_what_is_already_right_are_left_alone() {
    let truth = leaf(&mut || 0.0);
    let line = outline(&truth, None);
    let rgb = image(&coverage(std::slice::from_ref(&line)));
    let mut d: Drawing = (vec![truth.clone()], vec![None]);
    assert!(run(&rgb, &line, &mut d, 1).is_none());
    assert_eq!(format!("{:?}", d.0[0]), format!("{truth:?}"));

    // A disc over an egg: other pieces would fit it better, but it is a disc.
    let egg: Vec<Point> = (0..200)
        .map(|i| PI * f64::from(i) / 100.0)
        .map(|t| pt(20.0 + 10.0 * t.cos(), 20.0 - 7.0 * t.sin()))
        .collect();
    let rgb = image(&coverage(std::slice::from_ref(&egg)));
    let (path, prim) = disc(20.0, 20.0, 8.4);
    let mut d: Drawing = (vec![path.clone()], vec![prim]);
    assert!(run(&rgb, &egg, &mut d, 1).is_none());
    assert_eq!(format!("{:?}", d.0[0]), format!("{path:?}"));
    assert!(d.1[0].is_some());
}

/// Two shapes, one between the other's arms: changing pieces may not make them cross.
#[test]
fn a_change_that_would_cross_is_taken_back() {
    // What is judged is where the drawing's own chords cross, so count those.
    let bar = polygon(&[pt(6.0, 19.0), pt(34.0, 19.0), pt(34.0, 21.0), pt(6.0, 21.0)]);
    let zig = FittedPath {
        start: pt(6.0, 18.6),
        segments: [
            (13.0, 18.7),
            (20.0, 18.6),
            (27.0, 18.7),
            (34.0, 18.6),
            (34.0, 8.0),
            (6.0, 8.0),
            (6.0, 18.6),
        ]
        .map(|(x, y)| Segment::Line(pt(x, y)))
        .to_vec(),
        closed: true,
    };
    // An image where the upper shape reaches down into the bar.
    let low = [pt(6.0, 19.6), pt(6.0, 8.0), pt(34.0, 8.0), pt(34.0, 19.6)];
    let rgb = image(&coverage(&[low.to_vec()]));
    let mut map = map_of(2);
    for (e, p) in map
        .edges
        .iter_mut()
        .zip([outline(&zig, None), outline(&bar, None)])
    {
        e.points = measured(&p);
        e.sigma = vec![0.1; e.points.len()];
    }
    let fills = [FillModel::Flat(PAPER), FillModel::Flat(INK)];
    let target = Target {
        rgb: &rgb,
        alpha: None,
        fills: &fills,
        symmetry: &crate::symmetry::detect(&map, &[], &[]),
        decimals: 2,
        written: &[1, 1],
        noise: NOISE,
    };
    let cfg = FitConfig {
        lambda: LAMBDA,
        ..FitConfig::default()
    };
    let desk = Desk {
        map: &map,
        target: &target,
        cfg: &cfg,
        mirror: &|_, _| {},
    };
    let mut d: Drawing = (vec![zig, bar], vec![None, None]);
    let before = View::new(&desk, &d).expect("drawable").crossings();
    improve(&map, &target, &cfg, &mut d, &[true, true], &|_, _| {});
    let after = View::new(&desk, &d).expect("drawable").crossings();
    assert_eq!((before, after), (0, 0));
}

/// A tile whose corner the noise put a stub beside, and one of whose sides came out as a curve a
/// tenth of a pixel deep.
#[test]
fn a_stub_and_a_curve_that_is_a_line_go() {
    let at = [pt(7.3, 9.1), pt(9.5, 29.3), pt(30.2, 31.7), pt(32.6, 11.4)];
    let of = |segments| FittedPath {
        start: at[0],
        segments,
        closed: true,
    };
    let line = |x, y| Segment::Line(pt(x, y));
    let last = [line(32.6, 11.4), line(7.3, 9.1)];
    let side = Segment::Cubic(pt(17.0, 30.3), pt(24.0, 30.9), at[2]);
    let mut path = of(vec![line(9.4, 28.2), line(10.7, 29.5), side]);
    path.segments.extend(last.clone());
    let truth = of([line(9.5, 29.3), line(30.2, 31.7)]
        .into_iter()
        .chain(last)
        .collect());
    let shape = outline(&truth, None);
    let rgb = image(&coverage(std::slice::from_ref(&shape)));
    let mut d: Drawing = (vec![path], vec![None]);
    let changes = run(&rgb, &shape, &mut d, 1).expect("there is something to gain");
    assert!(changes.numbers < 0.0, "{changes:?}");
    let lines = |s: &Segment| matches!(s, Segment::Line(_));
    assert!(d.0[0].segments.len() == 4 && d.0[0].segments.iter().all(lines));
    assert!(error(&rgb, &d.0, &d.1) < 1e-4);
}
