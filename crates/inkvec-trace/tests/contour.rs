//! Marching squares on a coverage field (`inkvec_trace::contour`), on hand-built fields.
//!
//! `contour.rs` had no test of its own: `subpixel.rs` and `lineart_invariants.rs` reach
//! it through the whole bilevel trace, which says the boundary lands near a rendered
//! shape but pins neither the crossing arithmetic nor the topology rules. These tests
//! feed it coverage fields directly, so every expected vertex can be computed by hand:
//!
//! * a crossing lies at `t = (0.5 − a) / (b − a)` along its grid edge, pixel centres at
//!   integer coordinates and the field padded with zero coverage;
//! * a saddle cell is resolved by its centre value (joined at `>= 0.5`);
//! * an outer boundary and a hole wind opposite ways, and the output is deterministic
//!   and moves with the content (translation, transposition);
//! * the curvature inflation of sigma leaves straight runs and true arcs alone, raises a
//!   staircase, and never exceeds its physical cap.

use inkvec_core::{Point, Polyline};
use inkvec_trace::contour::{inflate_for_curvature, signed_area, trace, LEVEL, SIGMA_FLOOR};
use inkvec_trace::coverage::CoverageField;

/// A field from rows of coverage values, with clean-input uncertainties.
fn field(rows: &[&[f32]]) -> CoverageField {
    let height = rows.len();
    let width = rows.first().map_or(0, |r| r.len());
    CoverageField {
        width,
        height,
        data: rows.iter().flat_map(|r| r.iter().copied()).collect(),
        sigma_alpha: 0.0,
        sigma_model: 0.05,
        fg: [0.0; 3],
        bg: [1.0; 3],
        saturation: 1.0,
    }
}

/// A `w x h` field that is 1 where `inside(x, y)` and 0 elsewhere.
fn mask(w: usize, h: usize, inside: impl Fn(usize, usize) -> bool) -> CoverageField {
    let rows: Vec<Vec<f32>> = (0..h)
        .map(|y| (0..w).map(|x| f32::from(u8::from(inside(x, y)))).collect())
        .collect();
    let refs: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
    field(&refs)
}

fn sorted(poly: &Polyline) -> Vec<(i64, i64)> {
    // Every vertex here is a multiple of 1/6 px; compare on that lattice.
    let mut v: Vec<(i64, i64)> = poly
        .points
        .iter()
        .map(|q| ((q.x * 6.0).round() as i64, (q.y * 6.0).round() as i64))
        .collect();
    v.sort_unstable();
    v
}

// ------------------------------------------------------------------ signed area

#[test]
fn signed_area_is_the_shoelace_sum() {
    let sq = |pts: Vec<Point>| Polyline::with_uniform_sigma(pts, 0.1, true);
    let ccw = vec![
        Point::new(0.0, 0.0),
        Point::new(2.0, 0.0),
        Point::new(2.0, 3.0),
        Point::new(0.0, 3.0),
    ];
    assert_eq!(signed_area(&sq(ccw.clone())), 6.0);
    let mut cw = ccw.clone();
    cw.reverse();
    assert_eq!(signed_area(&sq(cw)), -6.0);
    // Starting index and translation do not change it.
    let mut rolled = ccw.clone();
    rolled.rotate_left(2);
    assert_eq!(signed_area(&sq(rolled)), 6.0);
    let moved: Vec<Point> = ccw
        .iter()
        .map(|q| Point::new(q.x + 17.0, q.y - 9.0))
        .collect();
    assert_eq!(signed_area(&sq(moved)), 6.0);
    // Triangle (0,0) (4,0) (0,3): 6.
    let tri = vec![
        Point::new(0.0, 0.0),
        Point::new(4.0, 0.0),
        Point::new(0.0, 3.0),
    ];
    assert_eq!(signed_area(&sq(tri)), 6.0);
}

#[test]
fn signed_area_of_fewer_than_three_points_is_zero() {
    for n in 0..3 {
        let pts: Vec<Point> = (0..n).map(|k| Point::new(k as f64, 5.0)).collect();
        assert_eq!(
            signed_area(&Polyline::with_uniform_sigma(pts, 0.1, true)),
            0.0
        );
    }
}

// ------------------------------------------------------------------ trace

#[test]
fn an_empty_or_blank_field_has_no_contours() {
    assert!(trace(&field(&[])).is_empty());
    assert!(trace(&mask(5, 4, |_, _| false)).is_empty());
    // Coverage just under the level is still outside.
    let below = LEVEL - 1e-3;
    assert!(trace(&field(&[&[below, below], &[below, below]])).is_empty());
}

#[test]
fn one_full_pixel_is_a_diamond_of_area_one_half() {
    let polys = trace(&field(&[&[1.0]]));
    assert_eq!(polys.len(), 1);
    let c = &polys[0];
    assert!(c.closed);
    assert_eq!(c.len(), 4);
    assert_eq!(c.sigma.len(), 4);
    // Crossings half way to the zero padding around the pixel centre (0, 0).
    assert_eq!(sorted(c), vec![(-3, 0), (0, -3), (0, 3), (3, 0)]);
    assert!((signed_area(c).abs() - 0.5).abs() < 1e-12);
}

#[test]
fn crossings_interpolate_linearly_between_samples() {
    // Columns of coverage 1, 1, 0.25 in a tall strip: the right edge crosses between
    // x = 1 (coverage 1) and x = 2 (0.25) at t = (0.5 - 1) / (0.25 - 1) = 2/3.
    let row: &[f32] = &[1.0, 1.0, 0.25];
    let f = field(&[row, row, row, row, row, row]);
    let polys = trace(&f);
    assert_eq!(polys.len(), 1);
    let right: Vec<&Point> = polys[0]
        .points
        .iter()
        .filter(|q| q.x > 1.0 && q.y > 0.0 && q.y < 5.0)
        .collect();
    assert!(!right.is_empty());
    for q in right {
        assert!((q.x - (1.0 + 2.0 / 3.0)).abs() < 1e-6, "{q:?}");
    }
    // The left edge meets the zero padding half way: x = -0.5 along the interior rows.
    assert!(polys[0]
        .points
        .iter()
        .filter(|q| q.y > 0.0 && q.y < 5.0 && q.x < 0.0)
        .all(|q| (q.x + 0.5).abs() < 1e-9));
}

#[test]
fn the_main_diagonal_saddle_is_decided_by_the_cell_centre() {
    // Case 5 (top-left and bottom-right inside). Diagonal pixels at full coverage: the
    // shared cell's centre is exactly 0.5, inside, so the two pixels join into one contour.
    let joined = trace(&field(&[&[1.0, 0.0], &[0.0, 1.0]]));
    assert_eq!(joined.len(), 1, "case 5 joined");
    // At 0.9 the centre is 0.45, outside: two separate pixels.
    let split = trace(&field(&[&[0.9, 0.0], &[0.0, 0.9]]));
    assert_eq!(split.len(), 2, "case 5 separated");
}

// Case 10 (top-right and bottom-left inside) is the case-5 field mirrored, so it must have
// the same topology. `centerline::outline::ms_pairs` resolves it that way; `contour::trace`
// does not: with the centre inside it emits (Top,Right),(Bottom,Left), the segments of
// cases 2 and 8, which cut off the two inside corners and so separate them, and with the
// centre outside it emits the joining pair.

#[test]
#[ignore = "bug: contour::trace resolves saddle case 10 inverted (centre inside separates \
            the inside corners): the anti-diagonal pair at full coverage traces as 2 \
            contours where the mirrored main-diagonal pair traces as 1"]
fn the_anti_diagonal_saddle_joins_when_the_centre_is_inside() {
    let joined = trace(&field(&[&[0.0, 1.0], &[1.0, 0.0]]));
    assert_eq!(joined.len(), 1, "case 10 joined");
}

#[test]
#[ignore = "bug: contour::trace resolves saddle case 10 inverted (centre outside joins \
            the inside corners): the anti-diagonal pair at 0.9 traces as 1 contour where \
            the mirrored main-diagonal pair traces as 2"]
fn the_anti_diagonal_saddle_separates_when_the_centre_is_outside() {
    let split = trace(&field(&[&[0.0, 0.9], &[0.9, 0.0]]));
    assert_eq!(split.len(), 2, "case 10 separated");
}

#[test]
fn separate_blobs_are_separate_contours_and_holes_wind_the_other_way() {
    let two = trace(&mask(7, 3, |x, y| y == 1 && (x == 1 || x == 5)));
    assert_eq!(two.len(), 2);
    let a0 = signed_area(&two[0]);
    let a1 = signed_area(&two[1]);
    assert!(a0 * a1 > 0.0, "two outer boundaries wind the same way");

    // A 5x5 ring with a 1x1 hole: one outer boundary and one hole.
    let ring = trace(&mask(5, 5, |x, y| {
        (1..=3).contains(&x) && (1..=3).contains(&y) && !(x == 2 && y == 2)
    }));
    assert_eq!(ring.len(), 2);
    let (o, h) = (signed_area(&ring[0]), signed_area(&ring[1]));
    assert!(o * h < 0.0, "the hole winds against the outline: {o} {h}");
    assert!(o.abs() > h.abs());
    // The hole is the single-pixel diamond turned inside out: area 1/2.
    let hole = if o.abs() < h.abs() { o } else { h };
    assert!((hole.abs() - 0.5).abs() < 1e-12, "{hole}");
    assert_eq!(a0.signum(), o.signum(), "outer boundaries agree in sign");
}

#[test]
fn a_shape_touching_the_border_still_closes() {
    let polys = trace(&mask(3, 3, |_, _| true));
    assert_eq!(polys.len(), 1);
    // A 3x3 block of full coverage padded with zeros: the half-way crossings trace the
    // square from -0.5 to 2.5 (area 9) with each corner cut off by a right triangle of
    // legs 0.5 (area 0.125).
    let a = signed_area(&polys[0]).abs();
    assert!((a - (9.0 - 4.0 * 0.125)).abs() < 1e-12, "{a}");
    assert!(polys[0]
        .points
        .iter()
        .all(|q| q.x >= -0.5 && q.x <= 2.5 && q.y >= -0.5 && q.y <= 2.5));
}

#[test]
fn tracing_is_deterministic() {
    let f = mask(9, 7, |x, y| (x * 3 + y * 5) % 7 < 3);
    let (a, b) = (trace(&f), trace(&f));
    assert_eq!(a.len(), b.len());
    for (p, q) in a.iter().zip(&b) {
        assert_eq!(p.points, q.points);
        assert_eq!(p.sigma, q.sigma);
    }
}

#[test]
fn contours_move_with_the_content() {
    let shape = |x: usize, y: usize| (x + 2 * y) % 5 < 2 && x < 6 && y < 4;
    let base = trace(&mask(8, 6, shape));
    let shifted = trace(&mask(11, 9, |x, y| x >= 3 && y >= 2 && shape(x - 3, y - 2)));
    assert_eq!(base.len(), shifted.len());
    let mut a: Vec<Vec<(i64, i64)>> = base.iter().map(sorted).collect();
    let mut b: Vec<Vec<(i64, i64)>> = shifted
        .iter()
        .map(|c| {
            sorted(c)
                .into_iter()
                .map(|(x, y)| (x - 18, y - 12))
                .collect()
        })
        .collect();
    a.sort();
    b.sort();
    assert_eq!(a, b);
    // Areas are unchanged by the move.
    let total = |v: &[Polyline]| v.iter().map(signed_area).sum::<f64>();
    assert!((total(&base) - total(&shifted)).abs() < 1e-9);
}

#[test]
fn transposing_the_field_transposes_the_contours_and_keeps_their_winding() {
    let shape = |x: usize, y: usize| x < 5 && y < 3 && (x != 2 || y != 1);
    let base = trace(&mask(6, 4, shape));
    let tr = trace(&mask(4, 6, |x, y| shape(y, x)));
    assert_eq!(base.len(), tr.len());
    let mut a: Vec<Vec<(i64, i64)>> = base.iter().map(sorted).collect();
    let mut b: Vec<Vec<(i64, i64)>> = tr
        .iter()
        .map(|c| {
            let mut v: Vec<(i64, i64)> = sorted(c).into_iter().map(|(x, y)| (y, x)).collect();
            v.sort_unstable();
            v
        })
        .collect();
    a.sort();
    b.sort();
    assert_eq!(a, b);
    let total = |v: &[Polyline]| v.iter().map(signed_area).sum::<f64>();
    // A reflection reverses each loop, but the tracer orients every boundary by which
    // side the ink is on, so the signed areas come back unchanged.
    assert!((total(&base) - total(&tr)).abs() < 1e-9);
}

#[test]
fn every_vertex_carries_a_finite_sigma_at_least_the_model_limit() {
    let f = mask(12, 10, |x, y| {
        let (dx, dy) = (x as f64 - 5.5, y as f64 - 4.5);
        dx * dx + dy * dy < 16.0
    });
    for c in trace(&f) {
        assert_eq!(c.sigma.len(), c.points.len());
        for &s in &c.sigma {
            assert!(s.is_finite());
            assert!(s >= f.sigma_model.max(SIGMA_FLOOR) - 1e-12, "{s}");
            assert!(s <= 4.0f64.hypot(0.354));
        }
    }
}

// ------------------------------------------------------------------ curvature inflation

fn arc(n: usize, r: f64) -> Vec<Point> {
    (0..n)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / n as f64;
            Point::new(r * a.cos(), r * a.sin())
        })
        .collect()
}

#[test]
fn short_runs_are_returned_unchanged() {
    // The window is 2 x 3 + 1 points; fewer than 2 x 3 + 3 leaves sigma alone.
    let pts: Vec<Point> = (0..8)
        .map(|k| Point::new(k as f64, (k % 2) as f64))
        .collect();
    for k in 0..pts.len() {
        assert_eq!(inflate_for_curvature(&pts, k, 0.07, true), 0.07);
        assert_eq!(inflate_for_curvature(&pts, k, 0.07, false), 0.07);
    }
}

#[test]
fn a_straight_run_and_a_true_arc_keep_their_sigma() {
    let line: Vec<Point> = (0..20)
        .map(|k| Point::new(1.5 * k as f64, 0.5 * k as f64))
        .collect();
    for k in 0..line.len() {
        let s = inflate_for_curvature(&line, k, 0.05, false);
        assert!((s - 0.05).abs() < 1e-12, "line k={k}: {s}");
    }
    // A sampled circle turns the same way at every step: consistency 1, no wobble.
    let circle = arc(40, 11.0);
    for k in 0..circle.len() {
        let s = inflate_for_curvature(&circle, k, 0.05, true);
        assert!((s - 0.05).abs() < 1e-9, "arc k={k}: {s}");
    }
}

#[test]
fn a_staircase_is_inflated_but_never_beyond_the_cap() {
    // Alternating steps: turns cancel, so the residual counts as uncertainty.
    let stairs: Vec<Point> = (0..24)
        .map(|k| Point::new(k as f64, if k % 2 == 0 { 0.0 } else { 3.0 }))
        .collect();
    let mut raised = 0;
    for k in 0..stairs.len() {
        let s = inflate_for_curvature(&stairs, k, 0.05, false);
        assert!(s >= 0.05);
        assert!(s <= 0.05f64.hypot(0.354) + 1e-12, "k={k}: {s}");
        raised += usize::from(s > 0.05 + 1e-6);
    }
    assert!(
        raised > 0,
        "a staircase must read as poorly localised somewhere"
    );
    // A wide zigzag (its axis horizontal, so the centre point sits 12/7 px off it) hits
    // the cap exactly: 0.35 x 12/7 x (1 - 1/5) = 0.48 > 0.354.
    let big: Vec<Point> = (0..24)
        .map(|k| Point::new(10.0 * k as f64, if k % 2 == 0 { 0.0 } else { 3.0 }))
        .collect();
    let s = inflate_for_curvature(&big, 12, 0.0, false);
    assert!((s - 0.354).abs() < 1e-12, "{s}");
}

#[test]
fn inflation_is_invariant_under_translation_and_rotation() {
    let pts: Vec<Point> = (0..16)
        .map(|k| {
            let x = k as f64;
            Point::new(x, if k % 3 == 0 { 0.7 } else { 0.0 } + 0.1 * x)
        })
        .collect();
    let moved: Vec<Point> = pts
        .iter()
        .map(|q| Point::new(q.x + 250.0, q.y - 75.0))
        .collect();
    let turned: Vec<Point> = pts.iter().map(|q| Point::new(-q.y, q.x)).collect();
    for k in 0..pts.len() {
        for wrap in [false, true] {
            let s = inflate_for_curvature(&pts, k, 0.05, wrap);
            let m = inflate_for_curvature(&moved, k, 0.05, wrap);
            let t = inflate_for_curvature(&turned, k, 0.05, wrap);
            assert!((s - m).abs() < 1e-9, "translated k={k}: {s} vs {m}");
            assert!((s - t).abs() < 1e-9, "rotated k={k}: {s} vs {t}");
        }
    }
}
