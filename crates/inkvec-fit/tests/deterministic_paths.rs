//! Regression cases for fitting and distance queries with Kurbo std enabled.

use inkvec_core::{Point, Polyline};
use inkvec_fit::curves::{eval_cubic, fit_cubics_with, Segment};
use inkvec_fit::multimodel::{optimal_multimodel, path_chi2, path_max_deviation};
use inkvec_fit::{FitConfig, FittedPath};

const CONTROL: [Point; 4] = [
    Point { x: 0.0, y: 0.0 },
    Point { x: 5.0, y: 52.0 },
    Point { x: 72.0, y: -36.0 },
    Point { x: 80.0, y: 20.0 },
];

fn samples() -> Vec<Point> {
    (0..=32)
        .map(|i| eval_cubic(CONTROL, f64::from(i) / 32.0))
        .collect()
}

fn check_fit(optimal: bool) {
    let points = samples();
    let fitted = fit_cubics_with(&points, 0.25, optimal).expect("nondegenerate fit");
    assert!(fitted.iter().any(|seg| matches!(seg, Segment::Cubic(..))));
    println!("inkvec-fit-value: {fitted:?}");
    let end = fitted.last().unwrap().end();
    assert!((end.x - CONTROL[3].x).abs() < 1e-10);
    assert!((end.y - CONTROL[3].y).abs() < 1e-10);
}

#[test]
fn recursive_curve_fit() {
    check_fit(false);
}

#[test]
fn optimal_curve_fit() {
    check_fit(true);
}

#[test]
fn multimodel_open_and_closed() {
    let open = samples();
    let mut closed = open.clone();
    closed.extend(open.iter().rev().map(|p| Point::new(p.x, p.y - 60.0)));
    for (points, closed) in [(open, false), (closed, true)] {
        let measured = Polyline::with_uniform_sigma(points, 0.2, closed);
        let fitted = optimal_multimodel(&measured, &FitConfig::default());
        assert!(!fitted.is_empty());
        let residual = path_chi2(&measured, &fitted);
        assert!(residual.is_finite());
        println!(
            "inkvec-fit-value: {fitted:?} residual={:016x}",
            residual.to_bits()
        );
    }
}

#[test]
fn nearest_line_cubic_and_arc() {
    let mut measured = samples();
    measured.iter_mut().for_each(|p| p.y += 0.25);
    measured.push(Point::new(-5.0, 0.5));
    measured.push(Point::new(84.0, 16.0));
    let measured = Polyline::with_uniform_sigma(measured, 0.2, false);
    let path = FittedPath {
        start: Point::new(-10.0, 0.0),
        segments: vec![
            Segment::Line(CONTROL[0]),
            Segment::Cubic(CONTROL[1], CONTROL[2], CONTROL[3]),
            Segment::circular_arc(4.0, false, true, Point::new(88.0, 20.0)),
        ],
        closed: false,
    };
    let max = path_max_deviation(&measured, &path);
    assert!((0.49..=0.51).contains(&max), "maximum deviation: {max}");
    let chi2 = path_chi2(&measured, &path);
    assert!(chi2.is_finite() && chi2 > 0.0);
    println!(
        "inkvec-fit-value: {:016x} {:016x}",
        max.to_bits(),
        chi2.to_bits()
    );
}
