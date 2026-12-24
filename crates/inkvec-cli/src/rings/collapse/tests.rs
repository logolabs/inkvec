//! Which collapsed faces are reopened, and which are left as the fit wrote them.

use super::super::repair_ring_crossings;
use super::*;
use inkvec_fit::curves::Segment;

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y)
}

/// An open edge from `(x, y, sigma)` rows.
fn edge(rows: &[(f64, f64, f64)]) -> Polyline {
    Polyline::new(
        rows.iter().map(|r| p(r.0, r.1)).collect(),
        rows.iter().map(|r| r.2).collect(),
        false,
    )
}

/// An edge's fit as the straight line between its ends: what a collapsed face is made of.
fn chord(poly: &Polyline) -> FittedPath {
    FittedPath {
        start: poly.points[0],
        segments: vec![Segment::Line(poly.points[poly.len() - 1])],
        closed: false,
    }
}

/// The two sides of the runner's eye (noto-emoji `emoji_u1f3c3_200d_2642` at 128 px): its
/// right side as measured when the whole eye was lost, and the skin's side of it.
fn eye() -> Vec<Polyline> {
    vec![
        edge(&[
            (50.92991, 19.958544, 0.5),
            (52.40754, 19.680141, 0.05009477),
            (52.885574, 21.396572, 0.050077412),
            (52.403885, 23.027624, 0.050089046),
            (50.965683, 22.95743, 0.5),
        ]),
        edge(&[
            (50.92991, 19.958544, 0.5),
            (50.50021, 20.603654, 0.0501),
            (50.496665, 21.451113, 0.05007),
            (50.505343, 22.301084, 0.05011),
            (50.965683, 22.95743, 0.5),
        ]),
    ]
}

/// The ring down the first edge and back up the second.
fn between_two_edges() -> Ring {
    vec![(0, false), (1, true)]
}

fn drawn_area(ring: &Ring, fitted: &[FittedPath]) -> f64 {
    ring_area(&ring_points(ring, fitted))
}

#[test]
fn an_eye_between_two_junctions_is_not_fitted_away() {
    let (polys, cfg) = (eye(), FitConfig::default());
    let ring = between_two_edges();
    let mut fitted: Vec<FittedPath> = polys
        .iter()
        .map(|poly| multimodel::optimal_multimodel(poly, &cfg))
        .collect();
    repair_ring_crossings(&[vec![ring.clone()]], &mut fitted, &polys, &cfg);

    let measured = ring_area(&measured_points(&ring, &polys));
    let drawn = drawn_area(&ring, &fitted);
    assert!(
        drawn > 0.8 * measured,
        "the eye was measured at {measured:.2} px² and drawn at {drawn:.2}"
    );
    // The edge that failed is written for no more than joining its points costs.
    let joined = FittedPath {
        start: polys[0].points[0],
        segments: polys[0].points[1..]
            .iter()
            .map(|&q| Segment::Line(q))
            .collect(),
        closed: false,
    };
    assert!(
        multimodel::path_cost(&polys[0], &fitted[0], &cfg)
            <= multimodel::path_cost(&polys[0], &joined, &cfg)
    );
}

#[test]
fn a_shared_edge_is_refitted_once_and_faces_that_are_drawn_are_left_alone() {
    let (polys, cfg) = (eye(), FitConfig::default());
    let ring = between_two_edges();
    let mut fitted: Vec<FittedPath> = polys.iter().map(chord).collect();
    assert_eq!(drawn_area(&ring, &fitted), 0.0);
    // The face, and the hole it leaves in the face around it: the same edges walked back.
    let hole: Ring = ring.iter().rev().map(|&(k, rev)| (k, !rev)).collect();
    assert_eq!(
        reopen_collapsed(&[&ring, &hole], &mut fitted, &polys, &cfg),
        2
    );
    // Nothing is collapsed any more, so a second pass changes nothing.
    let drawn = format!("{fitted:?}");
    assert_eq!(
        reopen_collapsed(&[&ring, &hole], &mut fitted, &polys, &cfg),
        0
    );
    assert_eq!(format!("{fitted:?}"), drawn);
}

#[test]
fn a_sliver_and_a_band_stay_collapsed() {
    let cfg = FitConfig::default();
    // The sliver beside the runner's eye: 1.3 px² and 0.4 px wide.
    let sliver = vec![
        edge(&[
            (50.860186, 20.002388, 0.5),
            (51.138875, 21.50961, 0.055),
            (50.945878, 22.959502, 0.5),
        ]),
        edge(&[
            (50.860186, 20.002388, 0.5),
            (50.500215, 20.603654, 0.0501),
            (50.496665, 21.451113, 0.0501),
            (50.505343, 22.301084, 0.0501),
            (50.945878, 22.959502, 0.5),
        ]),
    ];
    // A halo along an edge: 2 px wide, 30 px long.
    let side = |dy: f64| {
        let mut rows = vec![(0.0, 0.0, 0.5)];
        rows.extend((1..30).map(|k| (f64::from(k), dy, 0.05)));
        rows.push((30.0, 0.0, 0.5));
        edge(&rows)
    };
    let band = vec![side(1.0), side(-1.0)];

    for polys in [sliver, band] {
        let ring = between_two_edges();
        let mut fitted: Vec<FittedPath> = polys.iter().map(chord).collect();
        assert_eq!(reopen_collapsed(&[&ring], &mut fitted, &polys, &cfg), 0);
        assert_eq!(drawn_area(&ring, &fitted), 0.0);
    }
}

#[test]
fn a_refit_that_would_cross_its_ring_is_refused() {
    let cfg = FitConfig::default();
    let bump = edge(&[
        (0.0, 0.0, 0.5),
        (1.0, 2.0, 0.05),
        (2.0, 3.0, 0.05),
        (3.0, 2.0, 0.05),
        (4.0, 0.0, 0.5),
    ]);
    let polys = vec![bump.clone(), bump];
    // The other side is drawn straight across the bump, so any fit that follows it crosses.
    let across = FittedPath {
        start: p(0.0, 0.0),
        segments: vec![
            Segment::Line(p(-1.0, 1.5)),
            Segment::Line(p(5.0, 1.5)),
            Segment::Line(p(4.0, 0.0)),
        ],
        closed: false,
    };
    let ring = between_two_edges();
    let mut fitted = vec![chord(&polys[0]), across];
    assert!(!refit_as_written(0, &[&ring], &mut fitted, &polys, &cfg));
    assert_eq!(fitted[0].segments.len(), 1, "the edge keeps the fit it had");
    // Out of its way, the same edge takes a refit.
    fitted[1] = chord(&polys[1]);
    assert!(refit_as_written(0, &[&ring], &mut fitted, &polys, &cfg));
    assert!(fitted[0].segments.len() > 1);
}

#[test]
fn only_compact_shapes_a_pixel_wide_are_worth_reopening() {
    let rect = |w: f64, h: f64| [p(0.0, 0.0), p(w, 0.0), p(w, h), p(0.0, h)];
    assert_eq!(perimeter(&rect(3.0, 2.0)), 10.0);
    assert_eq!(mean_width(6.0, 10.0), 1.2);
    // Too small, though square; then wide enough; then as wide, but a band.
    assert!(!worth_reopening(&rect(1.9, 1.9)));
    assert!(worth_reopening(&rect(2.1, 2.1)));
    assert!(worth_reopening(&rect(5.0, 2.0)));
    assert!(!worth_reopening(&rect(8.0, 2.0)));
    assert!(!worth_reopening(&[p(1.0, 1.0); 4]));
}
