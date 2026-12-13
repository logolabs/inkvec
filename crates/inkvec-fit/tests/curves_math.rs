//! The geometry vocabulary of `inkvec_fit::curves`, held to exact values and invariants.
//!
//! `curves.rs` is what every later stage evaluates a fitted path with: the Bernstein
//! basis, cubic evaluation and its derivative, the SVG endpoint-to-centre arc conversion
//! and the sampled scoring (`max_deviation`, `chi2`). Its mutation-score floor
//! (`mutation:inkvec-fit/curves` in `bench/quality_budget.json`, 37, the lower confidence
//! bound of the weekly sample) is the lowest of the audited groups, although its lines are
//! nearly all run, so these tests pin the arithmetic itself: hand-computed
//! values, the SVG arc rules (appendix F.6.5/F.6.6) case by case, and the symmetries a
//! correct implementation must have (translation, rotation, reflection, reversal).
//!
//! Every coordinate is in px and every angle in radians, as in the module.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use inkvec_core::Point;
use inkvec_fit::curves::{
    arc_center, arc_ellipse_center, bernstein, chi2, cubic_self_intersects, cubic_tangent,
    eval_cubic, fit_cubics, fit_cubics_smoothed, fit_cubics_with, max_deviation, ArcFrame, Segment,
    PARAMS_ELLIPTICAL_ARC,
};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y)
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn assert_pt(a: Point, b: Point, tol: f64) {
    assert!(
        a.dist(b) <= tol,
        "expected {b:?}, got {a:?} (off by {})",
        a.dist(b)
    );
}

/// Rotate `q` about the origin by a quarter turn: exact in floating point.
fn quarter(q: Point) -> Point {
    p(-q.y, q.x)
}

// ------------------------------------------------------------------ Bernstein basis

#[test]
fn bernstein_has_the_textbook_values() {
    assert_eq!(bernstein(0.0), [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(bernstein(1.0), [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(bernstein(0.5), [0.125, 0.375, 0.375, 0.125]);
    // t = 1/4, u = 3/4: [27/64, 27/64, 9/64, 1/64], all exact in binary.
    assert_eq!(
        bernstein(0.25),
        [27.0 / 64.0, 27.0 / 64.0, 9.0 / 64.0, 1.0 / 64.0]
    );
}

#[test]
fn bernstein_is_a_partition_of_unity_and_symmetric() {
    for i in -20..=40 {
        let t = i as f64 / 20.0;
        let b = bernstein(t);
        assert!(close(b.iter().sum::<f64>(), 1.0, 1e-12), "sum at t={t}");
        // b_k(t) = b_{3-k}(1-t).
        let r = bernstein(1.0 - t);
        for k in 0..4 {
            assert!(close(b[k], r[3 - k], 1e-12), "symmetry k={k} t={t}");
        }
        if (0.0..=1.0).contains(&t) {
            assert!(b.iter().all(|&w| w >= 0.0), "negative weight at t={t}");
        }
    }
    // Outside [0, 1] the basis is not clamped: at t = 2, u = -1.
    assert_eq!(bernstein(2.0), [-1.0, 6.0, -12.0, 8.0]);
}

// ------------------------------------------------------------------ cubic evaluation

#[test]
fn eval_cubic_hits_its_ends_and_the_midpoint_formula() {
    let q = [p(0.0, 0.0), p(8.0, 16.0), p(24.0, 16.0), p(32.0, 0.0)];
    assert_eq!(eval_cubic(q, 0.0), q[0]);
    assert_eq!(eval_cubic(q, 1.0), q[3]);
    // B(1/2) = (p0 + 3 p1 + 3 p2 + p3) / 8.
    assert_eq!(eval_cubic(q, 0.5), p(16.0, 12.0));
}

#[test]
fn eval_cubic_reproduces_an_evenly_parametrised_line() {
    // Controls at the thirds make the cubic the line itself at uniform speed.
    let q = [p(1.0, 2.0), p(4.0, 5.0), p(7.0, 8.0), p(10.0, 11.0)];
    for i in 0..=8 {
        let t = i as f64 / 8.0;
        assert_pt(eval_cubic(q, t), p(1.0 + 9.0 * t, 2.0 + 9.0 * t), 1e-12);
        let d = cubic_tangent(q, t);
        assert!(close(d.x, 9.0, 1e-12) && close(d.y, 9.0, 1e-12), "{d:?}");
    }
}

#[test]
fn eval_cubic_commutes_with_translation_rotation_and_reversal() {
    let q = [p(0.5, -1.0), p(3.0, 7.0), p(9.0, -2.0), p(12.0, 4.0)];
    let shift = |a: Point| p(a.x + 100.25, a.y - 37.5);
    let moved = q.map(shift);
    let turned = q.map(quarter);
    let reversed = [q[3], q[2], q[1], q[0]];
    for i in 0..=16 {
        let t = i as f64 / 16.0;
        let b = eval_cubic(q, t);
        assert_pt(eval_cubic(moved, t), shift(b), 1e-9);
        assert_pt(eval_cubic(turned, t), quarter(b), 1e-12);
        assert_pt(eval_cubic(reversed, 1.0 - t), b, 1e-12);
    }
}

#[test]
fn cubic_tangent_is_the_derivative_of_eval_cubic() {
    let q = [p(0.0, 0.0), p(-5.0, 20.0), p(30.0, 35.0), p(18.0, -4.0)];
    let h = 1e-6;
    for i in 1..20 {
        let t = i as f64 / 20.0;
        let (a, b) = (eval_cubic(q, t - h), eval_cubic(q, t + h));
        let fd = ((b.x - a.x) / (2.0 * h), (b.y - a.y) / (2.0 * h));
        let d = cubic_tangent(q, t);
        assert!(
            close(d.x, fd.0, 1e-5) && close(d.y, fd.1, 1e-5),
            "t={t}: {d:?} vs {fd:?}"
        );
    }
}

#[test]
fn cubic_tangent_vanishes_where_a_control_sits_on_its_end() {
    let q = [p(0.0, 0.0), p(0.0, 0.0), p(10.0, 5.0), p(10.0, 5.0)];
    let (a, b) = (cubic_tangent(q, 0.0), cubic_tangent(q, 1.0));
    assert_eq!((a.x, a.y, b.x, b.y), (0.0, 0.0, 0.0, 0.0));
    // In between it is 6(1-t)t (p2 - p1), so at t = 1/2: 1.5 (10, 5).
    let m = cubic_tangent(q, 0.5);
    assert!(close(m.x, 15.0, 1e-12) && close(m.y, 7.5, 1e-12));
}

// ------------------------------------------------------------------ loop test

#[test]
fn a_loop_is_a_loop_in_every_frame() {
    // The loop from the module's own suite, under the symmetries a crossing must survive.
    let q = [p(0.0, 0.0), p(100.0, 50.0), p(-50.0, 50.0), p(50.0, 0.0)];
    let check = |r: [Point; 4], what: &str| {
        assert!(cubic_self_intersects(r[0], r[1], r[2], r[3]), "{what}");
    };
    check(q, "as given");
    check(q.map(|a| p(a.x + 1000.0, a.y - 250.0)), "translated");
    check(q.map(quarter), "rotated a quarter turn");
    check(q.map(|a| p(-a.x, a.y)), "mirrored");
    check(q.map(|a| p(2.0 * a.x, 2.0 * a.y)), "scaled");
    check([q[3], q[2], q[1], q[0]], "reversed");
}

#[test]
fn a_clean_s_curve_stays_clean_in_every_frame() {
    let q = [p(0.0, 0.0), p(30.0, 0.0), p(70.0, 100.0), p(100.0, 100.0)];
    for r in [
        q,
        q.map(quarter),
        q.map(|a| p(-a.x, a.y)),
        [q[3], q[2], q[1], q[0]],
    ] {
        assert!(!cubic_self_intersects(r[0], r[1], r[2], r[3]));
    }
}

#[test]
fn a_cubic_collapsed_to_a_point_is_not_a_loop() {
    // Degenerate controls (all four on one point) have a singular system.
    let z = p(3.0, 3.0);
    assert!(!cubic_self_intersects(z, z, z, z));
}

// ------------------------------------------------------------------ Segment

#[test]
fn segment_end_reads_each_variant() {
    let e = p(4.0, -2.0);
    assert_eq!(Segment::Line(e).end(), e);
    assert_eq!(Segment::Cubic(p(1.0, 1.0), p(2.0, 2.0), e).end(), e);
    assert_eq!(Segment::circular_arc(3.0, true, false, e).end(), e);
}

#[test]
fn circular_arc_builds_equal_radii_without_rotation() {
    let s = Segment::circular_arc(7.5, true, false, p(1.0, 2.0));
    let Segment::Arc {
        rx,
        ry,
        phi,
        large_arc,
        sweep,
        end,
    } = s
    else {
        panic!("circular_arc must build an Arc");
    };
    assert_eq!(
        (rx, ry, phi, large_arc, sweep, end),
        (7.5, 7.5, 0.0, true, false, p(1.0, 2.0))
    );
    assert!(s.is_circular());
}

#[test]
fn is_circular_tolerates_only_relative_rounding() {
    let arc = |rx: f64, ry: f64| Segment::Arc {
        rx,
        ry,
        phi: 0.0,
        large_arc: false,
        sweep: false,
        end: p(1.0, 0.0),
    };
    // Within 1e-9 relative: circular; beyond it: an ellipse priced as one.
    assert!(arc(1000.0, 1000.0 + 5e-7).is_circular());
    assert!(!arc(1000.0, 1000.0 + 5e-6).is_circular());
    // Below a radius of one the tolerance is absolute (1e-9).
    assert!(arc(0.5, 0.5 + 5e-10).is_circular());
    assert!(!arc(0.5, 0.5 + 5e-9).is_circular());
    assert_eq!(arc(1.0, 2.0).params(), PARAMS_ELLIPTICAL_ARC);
}

// ------------------------------------------------------------------ SVG arcs (F.6.5)

/// The arc's own endpoints, as its centre frame places them.
fn ends(f: &ArcFrame) -> (Point, Point) {
    (f.at(f.theta1), f.at(f.theta1 + f.delta))
}

#[test]
fn a_semicircle_has_its_centre_on_the_chord() {
    for sweep in [false, true] {
        for large in [false, true] {
            let f = arc_ellipse_center(p(0.0, 0.0), 1.0, 1.0, 0.0, large, sweep, p(2.0, 0.0));
            assert_pt(f.c, p(1.0, 0.0), 1e-12);
            assert!(close(f.rx, 1.0, 1e-12) && close(f.ry, 1.0, 1e-12));
            assert!(close(f.delta.abs(), PI, 1e-12), "delta {}", f.delta);
            assert_eq!(f.delta > 0.0, sweep, "delta sign follows the sweep flag");
            let (a, b) = ends(&f);
            assert_pt(a, p(0.0, 0.0), 1e-12);
            assert_pt(b, p(2.0, 0.0), 1e-12);
        }
    }
}

#[test]
fn the_four_flag_combinations_pick_the_four_quarter_arcs() {
    // From (1, 0) to (0, 1) at radius 1 the centre is (0, 0) or (1, 1).
    let (s, e) = (p(1.0, 0.0), p(0.0, 1.0));
    let cases = [
        // (large, sweep, centre, delta)
        (false, true, p(0.0, 0.0), FRAC_PI_2),
        (true, false, p(0.0, 0.0), -3.0 * FRAC_PI_2),
        (false, false, p(1.0, 1.0), -FRAC_PI_2),
        (true, true, p(1.0, 1.0), 3.0 * FRAC_PI_2),
    ];
    for (large, sweep, c, delta) in cases {
        let (centre, r, theta1, d) = arc_center(s, 1.0, large, sweep, e);
        assert_pt(centre, c, 1e-12);
        assert!(close(r, 1.0, 1e-12));
        assert!(
            close(d, delta, 1e-12),
            "large={large} sweep={sweep}: delta {d}"
        );
        let f = arc_ellipse_center(s, 1.0, 1.0, 0.0, large, sweep, e);
        assert_eq!((f.c, f.rx, f.theta1, f.delta), (centre, r, theta1, d));
        let (a, b) = ends(&f);
        assert_pt(a, s, 1e-12);
        assert_pt(b, e, 1e-12);
    }
}

#[test]
fn radii_too_small_for_the_chord_are_scaled_up_together() {
    // F.6.6: chord 4 with r = 0.5 needs r = 2; the centre is then the chord midpoint.
    let f = arc_ellipse_center(p(0.0, 0.0), 0.5, 0.5, 0.0, false, true, p(4.0, 0.0));
    assert!(close(f.rx, 2.0, 1e-12) && close(f.ry, 2.0, 1e-12));
    assert_pt(f.c, p(2.0, 0.0), 1e-12);
    assert!(close(f.delta, PI, 1e-12));
    // Ellipse 2:1 too small for its chord keeps its aspect ratio.
    let g = arc_ellipse_center(p(0.0, 0.0), 1.0, 0.5, 0.0, true, false, p(10.0, 0.0));
    assert!(close(g.rx / g.ry, 2.0, 1e-12));
    assert!(close(g.rx, 5.0, 1e-12));
    let (a, b) = ends(&g);
    assert_pt(a, p(0.0, 0.0), 1e-9);
    assert_pt(b, p(10.0, 0.0), 1e-9);
}

#[test]
fn negative_radii_are_taken_by_absolute_value() {
    let f = arc_ellipse_center(p(1.0, 0.0), -1.0, -1.0, 0.0, false, true, p(0.0, 1.0));
    let g = arc_ellipse_center(p(1.0, 0.0), 1.0, 1.0, 0.0, false, true, p(0.0, 1.0));
    assert_eq!(
        (f.c, f.rx, f.ry, f.theta1, f.delta),
        (g.c, g.rx, g.ry, g.theta1, g.delta)
    );
}

#[test]
fn a_degenerate_arc_sweeps_nothing() {
    // Coincident endpoints.
    let f = arc_ellipse_center(p(3.0, 4.0), 2.0, 2.0, 0.0, true, true, p(3.0, 4.0));
    assert_eq!(f.delta, 0.0);
    assert_eq!(f.span(), 0.0);
    assert_pt(f.at(f.theta1), p(3.0, 4.0), 1e-12);
    // A zero radius.
    let g = arc_ellipse_center(p(0.0, 0.0), 0.0, 3.0, 0.0, false, true, p(5.0, 0.0));
    assert_eq!(g.delta, 0.0);
}

#[test]
fn every_flag_and_rotation_reproduces_the_endpoints() {
    // The defining property of the conversion: the frame passes through both endpoints,
    // sweeps in the flag's direction, and sweeps more than half a turn exactly when it
    // was asked for the large arc (radii large enough not to be rescaled).
    let starts = [p(0.0, 0.0), p(-3.0, 2.0), p(10.0, 10.0)];
    let ends_ = [p(4.0, 1.0), p(2.0, -3.0), p(10.5, 14.0)];
    for (&s, &e) in starts.iter().zip(&ends_) {
        for phi in [0.0, 0.3, FRAC_PI_2, 2.0] {
            for large in [false, true] {
                for sweep in [false, true] {
                    let f = arc_ellipse_center(s, 9.0, 5.0, phi, large, sweep, e);
                    let (a, b) = ends(&f);
                    assert_pt(a, s, 1e-9);
                    assert_pt(b, e, 1e-9);
                    assert_eq!(f.delta > 0.0, sweep);
                    assert!(f.delta.abs() < TAU);
                    assert_eq!(f.delta.abs() > PI, large, "phi={phi} large={large}");
                    // span bounds the drawn length: max radius times |delta|.
                    assert!(close(f.span(), 9.0 * f.delta.abs(), 1e-9));
                }
            }
        }
    }
}

#[test]
fn arc_frame_at_rotates_the_ellipse() {
    let f = ArcFrame {
        c: p(10.0, 20.0),
        rx: 3.0,
        ry: 1.0,
        phi: FRAC_PI_2,
        theta1: 0.0,
        delta: PI,
    };
    // The ellipse's x-axis points along +y after a quarter turn.
    assert_pt(f.at(0.0), p(10.0, 23.0), 1e-12);
    assert_pt(f.at(FRAC_PI_2), p(9.0, 20.0), 1e-12);
    assert!(close(f.span(), 3.0 * PI, 1e-12));
    let g = ArcFrame { delta: -PI, ..f };
    assert!(close(g.span(), 3.0 * PI, 1e-12), "span is unsigned");
}

// ------------------------------------------------------------------ sampled scoring

#[test]
fn max_deviation_is_the_exact_offset_from_a_line() {
    let start = p(0.0, 0.0);
    let line = [Segment::Line(p(10.0, 0.0))];
    let pts = [p(0.0, 0.0), p(2.5, 1.0), p(5.0, -0.75), p(10.0, 0.0)];
    assert!(close(max_deviation(&pts, start, &line), 1.0, 1e-12));
    // Translation moves nothing.
    let sh = |a: Point| p(a.x - 7.0, a.y + 13.0);
    let moved: Vec<Point> = pts.iter().map(|&a| sh(a)).collect();
    let d = max_deviation(&moved, sh(start), &[Segment::Line(sh(p(10.0, 0.0)))]);
    assert!(close(d, 1.0, 1e-12), "{d}");
}

#[test]
fn chi2_weights_each_squared_distance_by_its_sigma() {
    let start = p(0.0, 0.0);
    let line = [Segment::Line(p(10.0, 0.0))];
    let pts = [p(0.0, 0.0), p(5.0, 1.0), p(10.0, 0.0)];
    // (1 / 0.5)^2 = 4 from the middle point only.
    assert!(close(chi2(&pts, &[0.5, 0.5, 0.5], start, &line), 4.0, 1e-9));
    // (1 / 0.25)^2 = 16.
    assert!(close(
        chi2(&pts, &[1.0, 0.25, 1.0], start, &line),
        16.0,
        1e-9
    ));
    // Points beyond the sigma slice take sigma 0.5.
    assert!(close(chi2(&pts, &[], start, &line), 4.0, 1e-9));
    // A zero sigma is floored at 1e-3 rather than dividing by zero.
    let c = chi2(&pts, &[0.0, 0.0, 0.0], start, &line);
    assert!(c.is_finite() && close(c, 1e6, 1e-3), "{c}");
}

#[test]
fn a_circular_arc_scores_points_on_its_circle_as_on_it() {
    // A semicircle of radius 10 about (10, 0), from (0, 0) to (20, 0).
    let start = p(0.0, 0.0);
    let arc = [Segment::circular_arc(10.0, false, true, p(20.0, 0.0))];
    let f = arc_ellipse_center(start, 10.0, 10.0, 0.0, false, true, p(20.0, 0.0));
    let on: Vec<Point> = (0..=24)
        .map(|k| f.at(f.theta1 + f.delta * k as f64 / 24.0))
        .collect();
    // Sampled every 0.25 px, the chord sagitta is 0.25^2 / 80 < 1e-3 px.
    assert!(max_deviation(&on, start, &arc) < 1e-3);
    // Pushed out radially by 0.5 px, each point is 0.5 px off.
    let out: Vec<Point> = on
        .iter()
        .map(|q| {
            let v = *q - f.c;
            let s = (10.5) / v.norm();
            p(f.c.x + v.x * s, f.c.y + v.y * s)
        })
        .collect();
    assert!(close(max_deviation(&out, start, &arc), 0.5, 2e-3));
}

#[test]
fn a_cubic_scores_its_own_samples_as_exact() {
    let q = [p(0.0, 0.0), p(10.0, 30.0), p(40.0, 30.0), p(50.0, 0.0)];
    let seg = [Segment::Cubic(q[1], q[2], q[3])];
    let pts: Vec<Point> = (0..=40).map(|k| eval_cubic(q, k as f64 / 40.0)).collect();
    assert!(max_deviation(&pts, q[0], &seg) < 1e-3);
    let sig = vec![0.05; pts.len()];
    assert!(chi2(&pts, &sig, q[0], &seg) < 1e-2 * pts.len() as f64);
}

// ------------------------------------------------------------------ kurbo fitting

#[test]
fn fitting_needs_a_run_with_length() {
    assert!(fit_cubics(&[], 0.1).is_none());
    assert!(fit_cubics(&[p(1.0, 1.0)], 0.1).is_none());
    assert!(fit_cubics(&[p(1.0, 1.0), p(1.0, 1.0), p(1.0, 1.0)], 0.1).is_none());
}

#[test]
fn a_fitted_quarter_circle_is_few_cubics_within_tolerance() {
    let r = 46.0;
    let pts: Vec<Point> = (0..=60)
        .map(|k| {
            let a = FRAC_PI_2 * k as f64 / 60.0;
            p(r * a.cos(), r * a.sin())
        })
        .collect();
    for optimal in [true, false] {
        let segs = fit_cubics_with(&pts, 0.05, optimal).expect("a quarter circle fits");
        assert!(segs.len() <= 3, "{} segments", segs.len());
        assert_pt(segs.last().unwrap().end(), *pts.last().unwrap(), 1e-9);
        let dev = max_deviation(&pts, pts[0], &segs);
        assert!(dev < 0.1, "deviation {dev}");
    }
}

#[test]
fn smoothing_with_no_window_is_the_plain_fit() {
    let pts: Vec<Point> = (0..30)
        .map(|k| {
            let t = k as f64;
            p(t, (t * 0.3).sin() * 5.0)
        })
        .collect();
    let plain = fit_cubics_with(&pts, 0.05, false).unwrap();
    let smoothed = fit_cubics_smoothed(&pts, 0.05, 0, false, false).unwrap();
    assert_eq!(plain.len(), smoothed.len());
    for (a, b) in plain.iter().zip(&smoothed) {
        assert_eq!(a.end(), b.end());
    }
}

#[test]
fn a_straight_run_fits_on_its_line() {
    let pts: Vec<Point> = (0..=20).map(|k| p(k as f64, 0.5 * k as f64)).collect();
    let segs = fit_cubics(&pts, 0.01).unwrap();
    assert_pt(segs.last().unwrap().end(), p(20.0, 10.0), 1e-9);
    assert!(max_deviation(&pts, pts[0], &segs) < 0.01);
}
