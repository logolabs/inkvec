use super::*;
use inkvec_core::math::DetMath;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const CFG: FitConfig = FitConfig {
    tau: 2.0,
    lambda: 3.0,
};

fn v(x: f64, y: f64) -> Vec2 {
    Vec2 { x, y }
}

/// A circle of radius `r` about (256, 256), a measured point per pixel.
/// 80.2 gives a multiple of four, so a point lies at each quarter.
fn circle(r: f64) -> Polyline {
    let n = (TAU * r).round() as usize;
    let points = (0..n)
        .map(|i| {
            let (s, c) = (TAU * i as f64 / n as f64).det_sin_cos();
            Point::new(256.0 + r * c, 256.0 + r * s)
        })
        .collect();
    Polyline::with_uniform_sigma(points, 0.3, true)
}

/// The circle as `n` equal cubics: a fit with too many nodes for `n` above 4.
fn circle_fit(r: f64, n: usize) -> FittedPath {
    let at = |k: usize| {
        let (s, c) = (TAU * k as f64 / n as f64).det_sin_cos();
        (Point::new(256.0 + r * c, 256.0 + r * s), v(-s, c))
    };
    let arm = 4.0 / 3.0 * r * (TAU / n as f64 / 4.0).det_tan();
    FittedPath {
        start: at(0).0,
        segments: (0..n)
            .map(|k| {
                let ((a, ta), (b, tb)) = (at(k), at(k + 1));
                Segment::Cubic(along(a, ta, arm), along(b, tb, -arm), b)
            })
            .collect(),
        closed: true,
    }
}

/// Labels for a contour round (256, 256): a symmetric node at each of the `nodes` points,
/// curves between, true tangents everywhere.
fn circle_labels(contour: &Contour, nodes: &[usize]) -> Vec<PointLabel> {
    contour
        .points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let t = unit(v(256.0 - p.y, p.x - 256.0)).expect("off centre");
            PointLabel {
                node: if nodes.contains(&i) { 0.9 } else { 0.01 },
                kind: NodeKind::Symmetric,
                line: false,
                tin: t,
                tout: t,
            }
        })
        .collect()
}

fn quarters(contour: &Contour) -> Vec<usize> {
    (0..4).map(|k| k * contour.points.len() / 4).collect()
}

#[test]
fn options_parse_every_key_and_refuse_the_rest() {
    let o = Options::parse("thr=0.5, bonus=1,slack=0.2,chi2r=2,pdelta=3,turn=2,snap=4,min_pts=5");
    assert_eq!(
        o,
        Ok(Options {
            threshold: 0.5,
            human_bonus: 1.0,
            max_dev_slack_px: 0.2,
            max_chi2_ratio: 2.0,
            max_param_delta: 3.0,
            max_turning_ratio: 2.0,
            axis_snap_deg: 4.0,
            min_points: 5,
        })
    );
    assert_eq!(Options::parse(""), Ok(Options::default()));
    assert!(Options::parse("thr").is_err());
    assert!(Options::parse("thr=x").is_err());
    assert!(Options::parse("threshold=0.5").is_err());
}

#[test]
fn a_contour_is_resampled_a_pixel_apart_on_a_512_canvas() {
    let poly = circle(40.0);
    let c = Contour::new(&poly, 256.0).expect("long enough");
    // Twice the size on the network's canvas: a circle of radius 80.
    assert_eq!(c.points.len(), (TAU * 80.0).round() as usize);
    let (a, b) = (c.points[10], c.points[11]);
    assert!(((b - a).norm() * c.scale - 1.0).abs() < 0.01);

    let open = Polyline::with_uniform_sigma(
        (0..=20).map(|i| Point::new(i as f64, 0.0)).collect(),
        0.1,
        false,
    );
    let c = Contour::new(&open, 512.0).expect("long enough");
    assert_eq!(c.points.len(), 21);
    assert_eq!(c.points[0], open.points[0]);
    assert!((c.points[c.points.len() - 1] - open.points[20]).norm() < 1e-9);

    let tiny = Polyline::with_uniform_sigma(open.points[..5].to_vec(), 0.1, false);
    assert!(Contour::new(&tiny, 512.0).is_none());
}

/// A contour too long for the network is spaced wider, not cut.
#[test]
fn a_long_contour_still_fits_the_network() {
    let c = Contour::new(&circle(250.0), 512.0).expect("long enough");
    assert_eq!(c.window().len(), MAX_LEN);
    assert!((c.points[1] - c.points[0]).norm() > 1.5);
}

/// The layout the network was trained on: the numbers `model_v2.build_geometry_features`
/// gives for the same points, two before the corner of a 20 + 20 px right angle.
#[test]
fn features_follow_the_training_code() {
    #[rustfmt::skip]
    const WANT: [f32; GEOM_DIM] = [
        0.8, -1.0,
        0.587_785_2, -0.951_056_5, -0.587_785_5, 0.951_056_7,
        -0.809_017, 0.309_017_12, -0.809_016_8, 0.309_016_47,
        0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 1.0, 1.0,
        1.0, 0.0, 0.980_580_7, 0.196_116_13, 0.857_493, 0.514_495_8,
        0.0, 0.463_647_6, 1.249_045_7,
        0.45, 0.281_25,
        0.0, 0.0, 0.0, 0.0,
        -3.242_592_3, 0.040_039_06, 1.0,
    ];
    let mut points: Vec<Point> = (0..=20).map(|i| Point::new(f64::from(i), 0.0)).collect();
    points.extend((1..=20).map(|i| Point::new(20.0, f64::from(i))));
    let poly = Polyline::with_uniform_sigma(points, 0.1, false);
    let c = Contour::new(&poly, 512.0).expect("long enough");
    let w = c.window();
    let f = w.features();
    assert_eq!((w.len(), f.len()), (41, 41 * GEOM_DIM));
    for (k, (got, want)) in f[18 * GEOM_DIM..].iter().zip(WANT).enumerate() {
        assert!((got - want).abs() < 2e-6, "feature {k}: {got} for {want}");
    }
    // The ends are meeting points.
    assert_eq!((f[30], f[40 * GEOM_DIM + 30]), (1.0, 1.0));
}

#[test]
fn a_closed_window_repeats_its_ends_and_its_labels_leave_them_out() {
    let c = Contour::new(&circle(40.0), 512.0).expect("long enough");
    let w = c.window();
    let n = c.points.len();
    assert_eq!(w.len(), n + 2 * features::WRAP);
    let f = w.features();
    let context = |i: usize| f[i * GEOM_DIM + 32];
    assert_eq!((context(15), context(16)), (1.0, 0.0));
    assert_eq!((context(16 + n - 1), context(16 + n)), (0.0, 1.0));

    // A corner at contour point 7 and tangents straight ahead.
    let len = w.len();
    let mut node = [4.0f32, 0.0, 0.0, 0.0].repeat(len);
    node[4 * 23..4 * 24].copy_from_slice(&[0.0, 6.0, 1.0, 1.0]);
    let line = [0.0f32, 1.0, 0.0].repeat(len);
    let ahead = [2.0f32, 0.0, 2.0, 0.0].repeat(len);
    assert!(w.read(&node[4..], &line, &ahead).is_none());
    let labels = w.read(&node, &line, &ahead).expect("right sizes");
    assert_eq!(labels.len(), n);
    let top = (0..n).max_by(|&i, &j| labels[i].node.total_cmp(&labels[j].node));
    assert_eq!(top, Some(7));
    assert_eq!(labels[7].kind, NodeKind::Corner);
    let p = c.points[7];
    let true_dir = unit(v(256.0 - p.y, p.x - 256.0)).expect("off centre");
    assert!(labels[7].tin.dot(true_dir) > 0.999);
}

#[test]
fn handles_recover_a_quarter_circle() {
    let points: Vec<Point> = (0..=40)
        .map(|i| {
            let (s, c) = (i as f64 / 40.0 * FRAC_PI_2).det_sin_cos();
            Point::new(100.0 * c, 100.0 * s)
        })
        .collect();
    for equal in [true, false] {
        let (a, b) = refit::handles(&points, v(0.0, 1.0), v(-1.0, 0.0), equal, 5);
        // The usual 0.5523 of the radius.
        assert!((a.y - 55.23).abs() < 0.3, "{a:?}");
        assert!((b.x - 55.23).abs() < 0.3, "{b:?}");
        assert!((a.x - 100.0).abs() < 1e-9 && (b.y - 100.0).abs() < 1e-9);
    }
}

#[test]
fn turning_counts_a_square_and_an_arc() {
    let corner = |x: f64, y: f64| Segment::Line(Point::new(x, y));
    let square = FittedPath {
        start: Point::new(0.0, 0.0),
        segments: vec![
            corner(10.0, 0.0),
            corner(10.0, 10.0),
            corner(0.0, 10.0),
            corner(0.0, 0.0),
        ],
        closed: true,
    };
    assert!((guard::turning(&square) - TAU).abs() < 1e-9);
    let half = FittedPath {
        start: Point::new(10.0, 0.0),
        segments: vec![Segment::circular_arc(
            10.0,
            false,
            true,
            Point::new(-10.0, 0.0),
        )],
        closed: false,
    };
    assert!((guard::turning(&half) - PI).abs() < 0.3);
}

#[test]
fn four_nodes_replace_eight_on_a_circle() {
    let poly = circle(80.2);
    let contour = Contour::new(&poly, 512.0).expect("long enough");
    let labels = circle_labels(&contour, &quarters(&contour));
    let fit = circle_fit(80.2, 8);
    let path = propose(&poly, &contour, &labels, &fit, &CFG, &Options::default())
        .expect("the same circle in half the nodes");
    assert_eq!(path.segments.len(), 4);
    assert!(path.closed);
    // The top node lies within the snap of an axis, so its handles are exactly level.
    let Segment::Cubic(_, b, p) = path.segments[0] else {
        panic!("a cubic")
    };
    assert_eq!(b.y, p.y);
}

/// Each check refuses what it is for.
#[test]
fn refusals_name_the_check() {
    let poly = circle(80.2);
    let contour = Contour::new(&poly, 512.0).expect("long enough");
    let four = circle_labels(&contour, &quarters(&contour));
    let fit = circle_fit(80.2, 8);
    let ask = |labels: &[PointLabel], fit: &FittedPath, o: Options| {
        propose(&poly, &contour, labels, fit, &CFG, &o).map(|p| p.segments.len())
    };
    let o = Options::default();
    let refused = |r: Result<usize, Reject>, why: Reject| assert_eq!(r, Err(why));

    refused(ask(&four[1..], &fit, o), Reject::TooFewNodes);
    refused(
        ask(&circle_labels(&contour, &[3]), &fit, o),
        Reject::TooFewNodes,
    );
    let dear = Options {
        max_param_delta: -100.0,
        ..o
    };
    refused(ask(&four, &fit, dear), Reject::Params);
    // Two nodes cannot follow a circle.
    let two = circle_labels(&contour, &[0, contour.points.len() / 2]);
    let strict = Options {
        max_dev_slack_px: -1.0,
        ..o
    };
    let r = ask(&two, &fit, strict);
    assert!(
        matches!(r, Err(Reject::Deviation | Reject::Stray | Reject::Turning)),
        "{r:?}"
    );
    let tight = Options {
        max_chi2_ratio: -1e9,
        ..o
    };
    refused(ask(&four, &fit, tight), Reject::Chi2);
    let unpaid = Options {
        human_bonus: -1e9,
        ..o
    };
    refused(ask(&four, &fit, unpaid), Reject::Price);
}

#[test]
fn an_open_boundary_keeps_its_ends_and_its_corner() {
    // Along x for 60 px, then along y, with the corner between two even samples.
    let mut points: Vec<Point> = (0..=60).map(|i| Point::new(i as f64 + 0.4, 0.0)).collect();
    points.extend((1..=60).map(|i| Point::new(60.4, i as f64)));
    let poly = Polyline::with_uniform_sigma(points, 0.1, false);
    let contour = Contour::new(&poly, 512.0).expect("long enough");
    let n = contour.points.len();
    let labels: Vec<PointLabel> = (0..n)
        .map(|i| PointLabel {
            node: if i == 61 { 0.8 } else { 0.0 },
            kind: NodeKind::Corner,
            line: true,
            tin: v(1.0, 0.0),
            tout: v(0.0, 1.0),
        })
        .collect();
    let nodes = decode::nodes(&poly, &contour, &labels, &Options::default());
    let at: Vec<Point> = nodes.iter().map(|n| n.p).collect();
    assert_eq!(
        at,
        [
            Point::new(0.4, 0.0),
            Point::new(60.4, 0.0),
            Point::new(60.4, 60.0)
        ]
    );
    let path = refit::path(&contour, &labels, &nodes, 0.2);
    assert_eq!(path.segments.len(), 2);
    assert!(!has_curves(&path));
}

#[test]
fn every_reason_has_its_own_name() {
    let mut names: Vec<&str> = Reject::ALL.iter().map(|r| r.name()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), Reject::ALL.len());
}
