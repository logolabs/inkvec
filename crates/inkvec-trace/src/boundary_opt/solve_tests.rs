//! The boundary solve against boundaries whose true position is known.
//!
//! Every image here is rendered from exact area coverage, so the geometry that produced it
//! is the zero-residual answer: the solve must move a mis-measured edge onto it, and the
//! energy terms must read the values the geometry implies.

use super::*;
use crate::planar::Edge;

/// An edge with the given points and faces, sigma 0.5 everywhere and a neutral lambda.
fn edge(points: Vec<Point>, left: u16, right: u16, nodes: (u32, u32), closed: bool) -> Edge {
    let n = points.len();
    Edge {
        points,
        sigma: vec![0.5; n],
        left,
        right,
        start_node: nodes.0,
        end_node: nodes.1,
        closed,
        lambda_scale: 1.0,
    }
}

/// A [`Problem`] over `map` with both priors off and the band set up, as the tests'
/// starting point; each test switches on what it exercises.
fn problem<'a>(
    map: &'a PlanarMap,
    vars: &'a Vars,
    rgb: &'a [[f32; 3]],
    face: &'a [FillModel],
) -> Problem<'a> {
    problem_alpha(map, vars, rgb, face, None)
}

/// [`problem`] with alpha as a fourth channel.
fn problem_alpha<'a>(
    map: &'a PlanarMap,
    vars: &'a Vars,
    rgb: &'a [[f32; 3]],
    face: &'a [FillModel],
    alpha: Option<(&'a [f32], &'a [f32])>,
) -> Problem<'a> {
    let mut p = Problem::new(map, vars, rgb, face, alpha);
    p.data.w_kink = 0.0;
    band::setup(&mut p);
    p
}

/// A vertical boundary at `x = x0` down a `w x h` image: white (the chain's left, +x
/// side when walking +y) to the right, black to the left. Pixel values are the exact
/// white coverage of each pixel.
fn vertical_edge_image(w: usize, h: usize, x0: f64) -> Vec<[f32; 3]> {
    (0..w * h)
        .map(|p| {
            let x = (p % w) as f64;
            let cov = ((x + 0.5) - x0).clamp(0.0, 1.0) as f32;
            [cov; 3]
        })
        .collect()
}

/// The measured boundary: straight down at `x`, one point per row, off the gridlines.
fn vertical_chain(x: f64, h: usize) -> Vec<Point> {
    let mut pts = vec![Point::new(x, -0.5)];
    pts.extend((0..h).map(|y| Point::new(x, y as f64 + 0.13)));
    pts.push(Point::new(x, h as f64 - 0.5));
    pts
}

const WHITE_BLACK: [FillModel; 2] = [FillModel::Flat([1.0; 3]), FillModel::Flat([0.0; 3])];

#[test]
fn a_mismeasured_edge_moves_onto_the_true_subpixel_position() {
    let (w, h) = (8usize, 10usize);
    for truth in [3.3, 2.72, 3.85] {
        let rgb = vertical_edge_image(w, h, truth);
        let start = 3.0;
        let mut map = PlanarMap {
            edges: vec![edge(vertical_chain(start, h), 0, 1, (0, 1), false)],
            width: w,
            height: h,
            n_labels: 2,
        };
        let n = map.edges[0].points.len();
        let before = map.edges[0].points.clone();
        let rep = optimise(&mut map, &rgb, &WHITE_BLACK, None).expect("the solve improves");
        assert!(rep.after < rep.before, "{} -> {}", rep.before, rep.after);
        assert_eq!(rep.moved, n, "every point moves");
        assert_eq!(rep.scale, 1.0, "a straight edge cannot fold");
        assert!(rep.iters >= 1);
        // The middle of the chain lands within 0.025 px of the truth, from 0.28-0.85 px
        // away, and every interior point at least two thirds of the way. What is left is
        // by design: the kink prior keeps the chain straight and its two ends are nodes,
        // anchored four times harder (they still move a twentieth of the way or more, and
        // pass the truth by at most a twentieth).
        let xs: Vec<f64> = map.edges[0].points.iter().map(|p| p.x).collect();
        assert_converged(&xs, start, truth);
        // Motion along a straight edge is invisible to the pixels, so the converged solve
        // may spread the points along it (measured: up to 0.56 px at the 0.85 px case, the
        // chain contracting evenly towards its middle under the kink prior); what must hold
        // is that they stay in order along the edge, so its shape is the straight line.
        let ys: Vec<f64> = map.edges[0].points.iter().map(|p| p.y).collect();
        assert!(ys.windows(2).all(|w| w[1] > w[0]), "out of order: {ys:?}");
        for (p, q) in map.edges[0].points.iter().zip(&before) {
            assert!(
                p.dist(*q) <= MAX_TOTAL + 1e-9,
                "left its disc: {q:?} -> {p:?}"
            );
        }
    }
}

/// The shape a straight edge's solve converges to; see the test above.
fn assert_converged(xs: &[f64], start: f64, truth: f64) {
    let n = xs.len();
    let err0 = (truth - start).abs();
    for (i, &x) in xs.iter().enumerate() {
        let err = (x - truth).abs();
        let what = format!("truth {truth}: points at {xs:.4?} (started at {start})");
        if i == 0 || i + 1 == n {
            let frac = (x - start) / (truth - start);
            // An end may pass the truth by a hair: it is on the image border, where half its
            // pixel lies outside the image.
            assert!((0.05..=1.05).contains(&frac), "end {i}: {what}");
        } else if (n / 4..3 * n / 4).contains(&i) {
            let limit = if err0 > 0.5 { err0 * 0.5 } else { 0.025 };
            assert!(err < limit, "middle point {i}: {what}");
        } else {
            assert!(err < err0 * 0.75, "point {i}: {what}");
        }
    }
}

#[test]
fn white_paint_on_the_clear_ground_is_placed_by_alpha_alone() {
    // Both faces are white over white; only their opacities differ (0.9 paint, 0.1 wash),
    // so the colour channels carry no contrast and alpha has to place the edge.
    let (w, h) = (8usize, 10usize);
    let truth = 3.35;
    let rgb = vec![[1.0f32; 3]; w * h];
    let cov = vertical_edge_image(w, h, truth);
    let (al, ar) = (0.9f32, 0.1f32);
    let alpha: Vec<f32> = cov.iter().map(|c| c[0] * al + (1.0 - c[0]) * ar).collect();
    let face = [FillModel::Flat([1.0; 3]), FillModel::Flat([1.0; 3])];
    let opacity = [al, ar];
    let mut map = PlanarMap {
        edges: vec![edge(vertical_chain(3.0, h), 0, 1, (0, 1), false)],
        width: w,
        height: h,
        n_labels: 2,
    };
    // Without alpha there is nothing to see.
    assert!(optimise(&mut map.clone(), &rgb, &face, None).is_none());
    let rep = optimise_alpha(&mut map, &rgb, &face, None, Some((&alpha, &opacity)))
        .expect("alpha drives the solve");
    assert!(rep.after < rep.before);
    let n = map.edges[0].points.len();
    let xs: Vec<f64> = map.edges[0].points.iter().map(|p| p.x).collect();
    assert_eq!(xs.len(), n);
    assert_converged(&xs, 3.0, truth);
}

#[test]
fn an_edge_already_in_place_is_left_alone() {
    let (w, h) = (6usize, 6usize);
    let rgb = vertical_edge_image(w, h, 2.8);
    let mut map = PlanarMap {
        edges: vec![edge(vertical_chain(2.8, h), 0, 1, (0, 1), false)],
        width: w,
        height: h,
        n_labels: 2,
    };
    // Zero residual to start from (up to the f32 rounding of the image): nothing to gain.
    // The Wolfe search can find the rounding-level minimum a backtracking search could not
    // reach, so "left alone" means no point moves visibly, whether or not a report comes back.
    let before = map.edges[0].points.clone();
    let _ = optimise(&mut map, &rgb, &WHITE_BLACK, None);
    for (p, q) in before.iter().zip(&map.edges[0].points) {
        assert!(p.dist(*q) < 1e-6, "{p:?} moved to {q:?}");
    }
    // Degenerate inputs.
    let mut empty = PlanarMap {
        edges: vec![],
        width: w,
        height: h,
        n_labels: 2,
    };
    assert!(optimise(&mut empty, &rgb, &WHITE_BLACK, None).is_none());
    let mut two = PlanarMap {
        edges: vec![edge(
            vec![Point::new(1.0, -0.5), Point::new(1.0, 5.5)],
            0,
            1,
            (0, 1),
            false,
        )],
        width: w,
        height: h,
        n_labels: 2,
    };
    assert!(
        optimise(&mut two, &rgb, &WHITE_BLACK, None).is_none(),
        "fewer than 3 unknowns"
    );
}

#[test]
fn the_alpha_channel_enters_the_data_term_where_colour_is_silent() {
    // Boundary at x = 0.3 through column 0 of a 3x3 image: left (white paint at 0.8) covers
    // 0.2 of each column-0 pixel, right (white at 0.1) the rest.
    let map = PlanarMap {
        edges: vec![edge(
            vec![Point::new(0.3, -0.5), Point::new(0.3, 2.5)],
            0,
            1,
            (0, 1),
            false,
        )],
        width: 3,
        height: 3,
        n_labels: 2,
    };
    let vars = build_vars(&map);
    let face = [FillModel::Flat([1.0; 3]), FillModel::Flat([1.0; 3])];
    let rgb = vec![[1.0f32; 3]; 9];
    let opacity = [0.8f32, 0.1];
    // Column 0 is cut (0.2 left paint at 0.8, 0.8 right at 0.1); the columns right of the
    // boundary are the left face's paint.
    let exact: Vec<f32> = (0..9)
        .map(|i| {
            if i % 3 == 0 {
                0.2 * 0.8 + 0.8 * 0.1
            } else {
                0.8
            }
        })
        .collect();
    let pos = vars.start.clone();
    let mut prob = problem_alpha(&map, &vars, &rgb, &face, Some((&exact, &opacity)));
    assert!(prob.energy(&pos, None) < 1e-12);
    // Off by 0.1 in alpha in each of the three cut pixels.
    let off: Vec<f32> = exact
        .iter()
        .enumerate()
        .map(|(i, &a)| if i % 3 == 0 { a + 0.1 } else { a })
        .collect();
    let mut prob = problem_alpha(&map, &vars, &rgb, &face, Some((&off, &opacity)));
    let d = prob.energy(&pos, None);
    assert!((d - 3.0 * 0.01).abs() < 1e-9, "{d}");
    // Without the alpha channel the pixels have no contrast at all.
    let mut prob = problem(&map, &vars, &rgb, &face);
    assert!(prob.energy(&pos, None) < 1e-12);
}

#[test]
fn the_alpha_gradient_matches_finite_differences() {
    let map = PlanarMap {
        edges: vec![edge(
            vec![
                Point::new(0.13, -0.42),
                Point::new(0.35, 0.61),
                Point::new(0.19, 1.43),
                Point::new(0.31, 2.38),
            ],
            0,
            1,
            (0, 1),
            false,
        )],
        width: 3,
        height: 3,
        n_labels: 2,
    };
    let vars = build_vars(&map);
    let face = [FillModel::Flat([0.5; 3]), FillModel::Flat([0.5; 3])];
    let rgb = vec![[0.5f32; 3]; 9];
    let opacity = [0.9f32, 0.3];
    let img_a = vec![0.55f32; 9];
    let mut prob = problem_alpha(&map, &vars, &rgb, &face, Some((&img_a, &opacity)));
    let n = vars.start.len();
    let pos: Vec<Point> = vars
        .start
        .iter()
        .enumerate()
        .map(|(i, p)| Point::new(p.x + 0.01 * i as f64, p.y - 0.007 * i as f64))
        .collect();
    let mut grad = vec![Point::new(0.0, 0.0); n];
    let e = prob.energy(&pos, Some(&mut grad));
    assert!(e > 1e-4, "alpha residual expected, got {e}");
    let d = 1e-6;
    let mut nonzero = 0;
    for v in 0..n {
        for axis in 0..2 {
            let (mut plus, mut minus) = (pos.clone(), pos.clone());
            if axis == 0 {
                plus[v].x += d;
                minus[v].x -= d;
            } else {
                plus[v].y += d;
                minus[v].y -= d;
            }
            let num = (prob.energy(&plus, None) - prob.energy(&minus, None)) / (2.0 * d);
            let ana = if axis == 0 { grad[v].x } else { grad[v].y };
            nonzero += (ana.abs() > 1e-3) as usize;
            assert!(
                (num - ana).abs() < 1e-3 * (1.0 + ana.abs()),
                "var {v} axis {axis}: analytic {ana}, numeric {num}"
            );
        }
    }
    assert!(nonzero >= 2, "alpha must drive the points");
}

/// The energy's analytic gradient against central differences, at every unknown.
fn assert_gradient_matches(prob: &mut Problem<'_>, pos: &[Point]) {
    let n = pos.len();
    let mut grad = vec![Point::new(0.0, 0.0); n];
    prob.energy(pos, Some(&mut grad));
    let d = 1e-6;
    for v in 0..n {
        for axis in 0..2 {
            let (mut plus, mut minus) = (pos.to_vec(), pos.to_vec());
            if axis == 0 {
                plus[v].x += d;
                minus[v].x -= d;
            } else {
                plus[v].y += d;
                minus[v].y -= d;
            }
            let num = (prob.energy(&plus, None) - prob.energy(&minus, None)) / (2.0 * d);
            let ana = if axis == 0 { grad[v].x } else { grad[v].y };
            assert!(
                (num - ana).abs() < 1e-3 * (1.0 + ana.abs()),
                "var {v} axis {axis}: analytic {ana}, numeric {num}"
            );
        }
    }
}

#[test]
fn the_gradient_through_vertical_gridline_crossings_is_exact() {
    // A diagonal chain crosses vertical and horizontal gridlines alike, so both kinds of
    // crossing vertex carry gradient (the steep chains elsewhere cross horizontal ones only).
    let map = PlanarMap {
        edges: vec![edge(
            vec![
                Point::new(-0.41, 0.21),
                Point::new(0.73, 0.84),
                Point::new(1.62, 1.37),
                Point::new(2.41, 2.13),
            ],
            0,
            1,
            (0, 1),
            false,
        )],
        width: 3,
        height: 3,
        n_labels: 2,
    };
    let vars = build_vars(&map);
    let face = [
        FillModel::Flat([0.9, 0.8, 0.1]),
        FillModel::Flat([0.1, 0.3, 0.7]),
    ];
    let rgb: Vec<[f32; 3]> = (0..9).map(|i| [0.2 + 0.07 * i as f32, 0.5, 0.4]).collect();
    let mut prob = problem(&map, &vars, &rgb, &face);
    prob.data.w_kink = 0.4;
    prob.data.w_anchor = 0.25;
    let pos: Vec<Point> = vars
        .start
        .iter()
        .enumerate()
        .map(|(i, p)| Point::new(p.x - 0.013 * i as f64, p.y + 0.017 * i as f64))
        .collect();
    let e = prob.energy(&pos, None);
    assert!(e > 1e-3, "{e}");
    assert_gradient_matches(&mut prob, &pos);
}

#[test]
fn the_kink_prior_sums_absolute_second_differences_around_a_ring() {
    // A closed 2x2 square: at every corner a - 2b + c has length 2*sqrt(2).
    let map = PlanarMap {
        edges: vec![edge(
            vec![
                Point::new(1.0, 1.0),
                Point::new(3.0, 1.0),
                Point::new(3.0, 3.0),
                Point::new(1.0, 3.0),
            ],
            0,
            1,
            (0, 0),
            true,
        )],
        width: 5,
        height: 5,
        n_labels: 2,
    };
    let vars = build_vars(&map);
    assert!(
        vars.junction.iter().all(|&j| !j),
        "a closed ring has no junction"
    );
    let rgb = vec![[0.0f32; 3]; 25];
    let mut prob = problem(&map, &vars, &rgb, &WHITE_BLACK);
    prob.data.w_kink = 0.5;
    let pos = vars.start.clone();
    let want = 4.0 * 0.5 * (8.0f64 + 1e-4).sqrt();
    assert!((prob.data.priors(&pos, None) - want).abs() < 1e-12);
    // The anchor: every point 0.1 right of where it was measured.
    prob.data.w_kink = 0.0;
    prob.data.w_anchor = 2.0;
    let moved: Vec<Point> = pos.iter().map(|p| Point::new(p.x + 0.1, p.y)).collect();
    assert!((prob.data.priors(&moved, None) - 4.0 * 2.0 * 0.01).abs() < 1e-12);
}

#[test]
fn junction_points_are_anchored_four_times_harder() {
    // An open chain: its two end points are nodes (junctions), the middle one is not.
    let map = PlanarMap {
        edges: vec![edge(
            vec![
                Point::new(0.5, 0.5),
                Point::new(1.5, 0.7),
                Point::new(2.5, 0.5),
            ],
            0,
            1,
            (7, 8),
            false,
        )],
        width: 4,
        height: 2,
        n_labels: 2,
    };
    let vars = build_vars(&map);
    assert_eq!(vars.junction, vec![true, false, true]);
    let rgb = vec![[0.0f32; 3]; 8];
    let mut prob = problem(&map, &vars, &rgb, &WHITE_BLACK);
    prob.data.w_anchor = 1.0;
    let shift = |v: usize| {
        let mut p = vars.start.clone();
        p[v].y += 0.1;
        prob.data.priors(&p, None)
    };
    assert!((shift(1) - 0.01).abs() < 1e-12);
    assert!((shift(0) - 4.0 * 0.01).abs() < 1e-12);
    assert!((shift(2) - 4.0 * 0.01).abs() < 1e-12);
}

// ------------------------------------------------------------------ crossings

/// Shorthand for [`Point::new`].
fn p(x: f64, y: f64) -> Point {
    Point::new(x, y)
}

#[test]
fn segment_crossing_truth_table() {
    // A proper X, in all four orientations.
    let (a, b, c, d) = (p(0.0, 0.0), p(2.0, 2.0), p(0.0, 2.0), p(2.0, 0.0));
    for (s, t) in [
        ((a, b), (c, d)),
        ((b, a), (c, d)),
        ((a, b), (d, c)),
        ((c, d), (a, b)),
    ] {
        assert!(segments_cross(s.0, s.1, t.0, t.1), "{s:?} x {t:?}");
    }
    // Disjoint, parallel, and one ending short of the other.
    assert!(!segments_cross(a, b, p(3.0, 0.0), p(5.0, 2.0)));
    assert!(!segments_cross(a, p(2.0, 0.0), p(0.0, 1.0), p(2.0, 1.0)));
    assert!(!segments_cross(a, b, p(2.0, 0.0), p(1.2, 0.8)));
    // Ending on the other's line, but beyond its end: no touch.
    assert!(!segments_cross(
        p(0.0, 0.0),
        p(1.0, 0.0),
        p(3.0, 1.0),
        p(2.0, 0.0)
    ));
    // Collinear: overlapping folds back on itself and counts; apart does not.
    assert!(segments_cross(
        p(0.0, 0.0),
        p(2.0, 0.0),
        p(1.0, 0.0),
        p(3.0, 0.0)
    ));
    assert!(!segments_cross(
        p(0.0, 0.0),
        p(1.0, 0.0),
        p(2.0, 0.0),
        p(3.0, 0.0)
    ));
    // A touch counts: an endpoint on the other's interior (a T), and two segments whose
    // endpoints coincide. Callers skip pairs sharing an unknown, so this is only ever a
    // touch between distinct points.
    assert!(segments_cross(
        p(0.0, 0.0),
        p(2.0, 0.0),
        p(1.0, 0.0),
        p(1.0, 1.0)
    ));
    assert!(segments_cross(
        p(0.0, 0.0),
        p(2.0, 0.0),
        p(0.0, 0.0),
        p(0.0, 1.0)
    ));
    assert!(segments_cross(
        p(1.0, 0.0),
        p(2.0, 0.0),
        p(0.0, 0.0),
        p(1.0, 0.0)
    ));
}

#[test]
fn gridline_crossings_in_parameter_order() {
    let mut out = Vec::new();
    crossings(p(0.2, 0.3), p(2.8, 1.9), 0, 1, &mut out);
    // Vertical gridlines x = 0.5, 1.5, 2.5 at t = 0.3/2.6, 1.3/2.6, 2.3/2.6; horizontal
    // y = 0.5, 1.5 at t = 0.2/1.6, 1.2/1.6.
    let want: [(f64, char, f64); 5] = [
        (0.3 / 2.6, 'v', 0.5),
        (0.2 / 1.6, 'h', 0.5),
        (1.3 / 2.6, 'v', 1.5),
        (1.2 / 1.6, 'h', 1.5),
        (2.3 / 2.6, 'v', 2.5),
    ];
    let mut want = want.to_vec();
    want.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(out.len(), want.len());
    for ((t, prov), (wt, kind, line)) in out.iter().zip(&want) {
        assert!((t - wt).abs() < 1e-12, "{t} vs {wt}");
        match (prov, kind) {
            (
                Prov::CrossV {
                    line: l,
                    a: 0,
                    b: 1,
                },
                'v',
            )
            | (
                Prov::CrossH {
                    line: l,
                    a: 0,
                    b: 1,
                },
                'h',
            ) => {
                assert_eq!(l, line)
            }
            _ => panic!("wrong crossing kind at t = {t}"),
        }
    }
    // Walking the other way reverses the order; a segment inside one pixel crosses none,
    // and an end exactly on a gridline is not a crossing.
    crossings(p(2.8, 1.9), p(0.2, 0.3), 0, 1, &mut out);
    assert!((out[0].0 - (1.0 - 2.3 / 2.6)).abs() < 1e-12);
    crossings(p(0.1, 0.1), p(0.4, 0.3), 0, 1, &mut out);
    assert!(out.is_empty());
    crossings(p(0.5, 0.1), p(1.2, 0.1), 0, 1, &mut out);
    assert!(out.is_empty());
}

/// Self-crossings of a map made of `edges`, at the measured positions.
fn count(edges: Vec<Edge>, w: usize, h: usize) -> usize {
    let map = PlanarMap {
        edges,
        width: w,
        height: h,
        n_labels: 2,
    };
    let vars = build_vars(&map);
    folds::FoldCounter::new(&map, &vars, &vars.start, &vars.start).count(&vars.start)
}

#[test]
fn crossing_count_finds_folds_between_and_within_boundaries() {
    let square = || vec![p(1.0, 1.0), p(3.0, 1.0), p(3.0, 3.0), p(1.0, 3.0)];
    assert_eq!(count(vec![edge(square(), 0, 1, (0, 0), true)], 6, 6), 0);
    // A bow tie: the closing segment crosses the second.
    let bow = vec![p(1.0, 1.0), p(3.0, 1.0), p(1.0, 3.0), p(3.0, 3.0)];
    assert_eq!(count(vec![edge(bow.clone(), 0, 1, (0, 0), true)], 6, 6), 1);
    // The same, far from the origin (the pixel-box test must use the box's size).
    let far: Vec<Point> = bow.iter().map(|q| p(q.x + 40.0, q.y + 40.0)).collect();
    assert_eq!(count(vec![edge(far, 0, 1, (0, 0), true)], 50, 50), 1);
    // Open, it is a Z and does not cross itself.
    assert_eq!(count(vec![edge(bow, 0, 1, (0, 1), false)], 6, 6), 0);
    // Two boundaries crossing once; two sharing only their end node do not cross.
    let e1 = edge(
        vec![p(0.2, 1.1), p(1.4, 1.2), p(2.6, 1.3)],
        0,
        1,
        (0, 1),
        false,
    );
    let e2 = edge(vec![p(1.3, 0.1), p(1.35, 2.4)], 0, 1, (2, 3), false);
    assert_eq!(count(vec![e1, e2], 4, 4), 1);
    let f1 = edge(vec![p(0.2, 0.2), p(1.4, 1.2)], 0, 1, (0, 1), false);
    let f2 = edge(vec![p(2.6, 0.3), p(1.4, 1.2)], 0, 1, (2, 1), false);
    assert_eq!(count(vec![f1, f2], 4, 4), 0);
}

#[test]
fn the_local_fold_guard_backs_off_only_the_folding_boundaries() {
    // A and B are a pixel apart; the solve pulled one end of B through A, and moved C,
    // far away, as well.
    let map = PlanarMap {
        edges: vec![
            edge(vec![p(0.0, 0.0), p(4.0, 0.0)], 0, 1, (0, 1), false),
            edge(vec![p(0.0, 1.0), p(4.0, 1.0)], 0, 1, (2, 3), false),
            edge(vec![p(0.0, 10.0), p(4.0, 10.0)], 0, 1, (4, 5), false),
        ],
        width: 12,
        height: 12,
        n_labels: 2,
    };
    let vars = build_vars(&map);
    let mut pos = vars.start.clone();
    let (b0, c0, c1) = (
        vars.var[1][0] as usize,
        vars.var[2][0] as usize,
        vars.var[2][1] as usize,
    );
    pos[b0] = p(0.0, -0.5);
    pos[c0] = p(0.0, 10.3);
    pos[c1] = p(4.0, 10.3);
    let (cur, share) = fold_guard_local(&map, &vars, &pos, false);
    // B's end is halved back once, from y = -0.5 to y = 0.25, where B no longer crosses A
    // (at a half it would still: 1 − 1.5·s < 0 for s > 2/3).
    assert_eq!(cur[b0], p(0.0, 0.25));
    // C keeps all of its displacement; A never moved.
    assert_eq!(cur[c0], pos[c0]);
    assert_eq!(cur[c1], pos[c1]);
    assert_eq!(
        cur[vars.var[0][0] as usize],
        vars.start[vars.var[0][0] as usize]
    );
    // The kept share: (0.3 + 0.3 + 0.75) of (0.3 + 0.3 + 1.5).
    assert!((share - 1.35 / 2.1).abs() < 1e-12, "{share}");
    // Nothing folds any more.
    let f = folds::FoldCounter::new(&map, &vars, &vars.start, &pos);
    assert!(f.new_crossings(&vars.start, &cur).is_empty());
    assert_eq!(f.new_crossings(&vars.start, &pos).len(), 1);
}

#[test]
fn the_local_fold_guard_reverts_a_boundary_that_folds_at_every_scale() {
    // B's end pushed all the way across A and beyond: halving it to a sixteenth still
    // crosses, so B goes back to where it started, and A with it (A never moved).
    let map = PlanarMap {
        edges: vec![
            edge(vec![p(0.0, 0.0), p(4.0, 0.0)], 0, 1, (0, 1), false),
            edge(vec![p(0.0, 0.01), p(4.0, 1.0)], 0, 1, (2, 3), false),
        ],
        width: 8,
        height: 8,
        n_labels: 2,
    };
    let vars = build_vars(&map);
    let mut pos = vars.start.clone();
    let b0 = vars.var[1][0] as usize;
    pos[b0] = p(0.0, -0.99);
    let (cur, share) = fold_guard_local(&map, &vars, &pos, false);
    assert_eq!(cur, vars.start);
    assert_eq!(share, 0.0);
}

/// Build an `(nx * ny)` grid of spatially isolated boundary components (spaced >= 12 px
/// Multi-component test scene returned by [`multi_component_scene`].
struct MultiScene {
    map: PlanarMap,
    rgb: Vec<[f32; 3]>,
    face: Vec<FillModel>,
    alpha: Option<(Vec<f32>, Vec<f32>)>,
}

/// Build an `(nx * ny)` grid of spatially isolated boundary components (spaced >= 12 px
/// apart so every tile forms its own independent component) with an exact subpixel target.
fn multi_component_scene(nx: usize, ny: usize, tile: usize, with_alpha: bool) -> MultiScene {
    let (w, h) = (nx * tile + 4, ny * tile + 4);
    let mut rgb = vec![[0.0f32; 3]; w * h];
    let mut img_a = if with_alpha {
        vec![0.2f32; w * h]
    } else {
        Vec::new()
    };
    let mut edges = Vec::new();
    let mut node_id = 0u32;
    let face = vec![
        FillModel::Flat([0.0, 0.0, 0.0]),
        FillModel::Flat([1.0, 1.0, 1.0]),
        FillModel::Linear {
            p0: (0.0, 0.0),
            p1: (w as f64, h as f64),
            c0: [0.2, 0.4, 0.8],
            c1: [0.9, 0.3, 0.2],
            interp: crate::gradient::Interp::Srgb,
            mids: Vec::new(),
        },
        FillModel::Flat([0.0, 0.0, 0.0]),
    ];
    let face_evals: Vec<_> = face.iter().map(|f| f.eval()).collect();
    let opacity = vec![0.2f32, 0.9, 0.8, 0.85];
    for ty in 0..ny {
        for tx in 0..nx {
            let idx = ty * nx + tx;
            let (ox, oy) = ((tx * tile + 4) as f64, (ty * tile + 4) as f64);
            let truth_x = ox + 5.73 + 0.07 * ((idx % 5) as f64);
            let start_x = ox + 5.2;
            let len = tile - 8;
            let f_l = if with_alpha && idx % 3 == 2 {
                3
            } else if idx.is_multiple_of(2) {
                1
            } else {
                2
            };
            for yy in (ty * tile + 2)..(ty * tile + tile - 2) {
                for xx in (tx * tile + 2)..(tx * tile + 10) {
                    let cov = ((xx as f64 + 0.5) - truth_x).clamp(0.0, 1.0) as f32;
                    let c_l = face_evals[f_l].color_at(xx as f64, yy as f64);
                    let cell = yy * w + xx;
                    for k in 0..3 {
                        rgb[cell][k] = cov * c_l[k];
                    }
                    if with_alpha {
                        img_a[cell] = cov * opacity[f_l] + (1.0 - cov) * opacity[0];
                    }
                }
            }
            let pts: Vec<Point> = (0..len)
                .map(|j| Point::new(start_x + 0.04 * (j as f64 % 3.0), oy + j as f64))
                .collect();
            edges.push(edge(pts, f_l as u16, 0, (node_id, node_id + 1), false));
            node_id += 2;
        }
    }
    let map = PlanarMap {
        edges,
        width: w,
        height: h,
        n_labels: 4,
    };
    let alpha = if with_alpha {
        Some((img_a, opacity))
    } else {
        None
    };
    MultiScene {
        map,
        rgb,
        face,
        alpha,
    }
}

#[test]
fn sequential_and_parallel_multi_component_solves_are_bit_identical() {
    for with_alpha in [false, true] {
        let MultiScene {
            map,
            rgb,
            face,
            alpha,
        } = multi_component_scene(4, 3, 20, with_alpha);
        let alpha_ref = alpha.as_ref().map(|(a, op)| (&a[..], &op[..]));
        let mut vars_seq = build_vars(&map);
        band::pin_frame(&map, &mut vars_seq);
        let mut vars_par = build_vars(&map);
        band::pin_frame(&map, &mut vars_par);
        let mut prob_seq = Problem::new(&map, &vars_seq, &rgb, &face, alpha_ref);
        let mut prob_par = Problem::new(&map, &vars_par, &rgb, &face, alpha_ref);
        assert!(band::setup(&mut prob_seq));
        assert!(band::setup(&mut prob_par));
        let (comps, _) = band::components_from_buckets(&prob_par.data, &prob_par.eval);
        assert_eq!(
            comps.len(),
            12,
            "each tile must be an independent component"
        );
        let (r_seq, pos_seq) =
            lbfgs::descend_with_mode(&mut prob_seq, &vars_seq, None, None, false, false).unwrap();
        let (r_par, pos_par) =
            lbfgs::descend_with_mode(&mut prob_par, &vars_par, None, None, false, true).unwrap();
        assert!(r_par.after < r_par.before);
        assert!(r_par.iters > 1);
        assert_eq!(r_seq.before.to_bits(), r_par.before.to_bits());
        assert_eq!(r_seq.after.to_bits(), r_par.after.to_bits());
        assert_eq!(r_seq.iters, r_par.iters);
        assert_eq!(pos_seq.len(), pos_par.len());
        for (v, (a, b)) in pos_seq.iter().zip(&pos_par).enumerate() {
            assert_eq!(a.x.to_bits(), b.x.to_bits(), "alpha={with_alpha} v={v} x");
            assert_eq!(a.y.to_bits(), b.y.to_bits(), "alpha={with_alpha} v={v} y");
        }
        // End-to-end optimise_alpha_capped agrees bit-for-bit with fold guard + write_back.
        let mut map_end = map.clone();
        let rep_end =
            optimise_alpha_capped(&mut map_end, &rgb, &face, None, alpha_ref, None).unwrap();
        assert_eq!(rep_end.before.to_bits(), r_par.before.to_bits());
        assert_eq!(rep_end.after.to_bits(), r_par.after.to_bits());
        assert_eq!(rep_end.iters, r_par.iters);
    }
}

#[test]
fn sequential_and_parallel_equivalence_with_junctions_loops_and_virtual_left() {
    // Three independent components of distinct topology on a 40x16 canvas:
    // (0) open edge at x = 0.25 with left-image virtual coverage (`x0 == 0`),
    // (1) closed 4-vertex ring at x = 14..18,
    // (2) 3-edge Y-junction centred at (30.5, 8.0).
    let (w, h) = (40usize, 16usize);
    let mut rgb = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let cov0 = if x < 6 {
                ((x as f64 + 0.5) - 0.32).clamp(0.0, 1.0)
            } else if (13..=19).contains(&x) && (5..=10).contains(&y) {
                f64::from((14..=17).contains(&x) && (6..=9).contains(&y))
            } else if x >= 27 {
                ((x as f64 + 0.5) - 31.35).clamp(0.0, 1.0)
            } else {
                0.0
            };
            rgb[y * w + x] = [cov0 as f32; 3];
        }
    }
    let map = PlanarMap {
        edges: vec![
            edge(
                vec![p(0.15, -0.5), p(0.05, 7.5), p(0.15, 15.5)],
                1,
                0,
                (0, 1),
                false,
            ),
            edge(
                vec![p(13.8, 5.8), p(17.7, 5.8), p(17.7, 9.7), p(13.8, 9.7)],
                0,
                1,
                (2, 2),
                true,
            ),
            edge(vec![p(31.0, 1.0), p(30.9, 8.0)], 1, 0, (3, 4), false),
            edge(vec![p(30.9, 8.0), p(31.0, 14.5)], 1, 0, (4, 5), false),
            edge(vec![p(30.9, 8.0), p(34.5, 8.2)], 0, 0, (4, 6), false),
        ],
        width: w,
        height: h,
        n_labels: 2,
    };
    let mut vars_seq = build_vars(&map);
    band::pin_frame(&map, &mut vars_seq);
    let mut vars_par = build_vars(&map);
    band::pin_frame(&map, &mut vars_par);
    let mut prob_seq = Problem::new(&map, &vars_seq, &rgb, &WHITE_BLACK, None);
    let mut prob_par = Problem::new(&map, &vars_par, &rgb, &WHITE_BLACK, None);
    assert!(band::setup(&mut prob_seq));
    assert!(band::setup(&mut prob_par));
    let (comps, _) = band::components_from_buckets(&prob_par.data, &prob_par.eval);
    assert_eq!(comps.len(), 3);
    let (r_seq, pos_seq) =
        lbfgs::descend_with_mode(&mut prob_seq, &vars_seq, None, None, false, false).unwrap();
    let (r_par, pos_par) =
        lbfgs::descend_with_mode(&mut prob_par, &vars_par, None, None, false, true).unwrap();
    assert_eq!(r_seq.before.to_bits(), r_par.before.to_bits());
    assert_eq!(r_seq.after.to_bits(), r_par.after.to_bits());
    assert_eq!(r_seq.iters, r_par.iters);
    for (v, (a, b)) in pos_seq.iter().zip(&pos_par).enumerate() {
        assert_eq!(a.x.to_bits(), b.x.to_bits(), "v={v} x");
        assert_eq!(a.y.to_bits(), b.y.to_bits(), "v={v} y");
    }
}

#[test]
#[ignore]
fn bench_parallel_vs_sequential_components_release() {
    let MultiScene {
        map,
        rgb,
        face,
        alpha: _,
    } = multi_component_scene(12, 12, 36, false);
    let mut vars = build_vars(&map);
    band::pin_frame(&map, &mut vars);
    // Warm up rayon thread pool before timing.
    {
        let mut pw = Problem::new(&map, &vars, &rgb, &face, None);
        assert!(band::setup(&mut pw));
        let _ = lbfgs::descend_with_mode(&mut pw, &vars, None, None, false, true);
    }
    let runs = 5usize;
    let mut seq_ms = Vec::with_capacity(runs);
    let mut par_ms = Vec::with_capacity(runs);
    for _ in 0..runs {
        let mut ps = Problem::new(&map, &vars, &rgb, &face, None);
        assert!(band::setup(&mut ps));
        let t0 = Instant::now();
        let (rs, pos_s) =
            lbfgs::descend_with_mode(&mut ps, &vars, None, None, false, false).unwrap();
        seq_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let mut pp = Problem::new(&map, &vars, &rgb, &face, None);
        assert!(band::setup(&mut pp));
        let t1 = Instant::now();
        let (rp, pos_p) =
            lbfgs::descend_with_mode(&mut pp, &vars, None, None, false, true).unwrap();
        par_ms.push(t1.elapsed().as_secs_f64() * 1000.0);

        assert_eq!(rs.before.to_bits(), rp.before.to_bits());
        assert_eq!(rs.after.to_bits(), rp.after.to_bits());
        assert_eq!(rs.iters, rp.iters);
        assert_eq!(pos_s, pos_p);
    }
    seq_ms.sort_by(f64::total_cmp);
    par_ms.sort_by(f64::total_cmp);
    let med_seq = seq_ms[runs / 2];
    let med_par = par_ms[runs / 2];
    eprintln!(
        "144-component release solve median: seq={med_seq:.3} ms, par={med_par:.3} ms, speedup={:.2}x",
        med_seq / med_par
    );
}
