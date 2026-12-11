//! The band data term: exact coverage (also on gridlines, where the per-pixel term chose
//! the wrong side), an analytic gradient that matches finite differences, and an energy
//! that has no jumps.

use super::super::*;
use crate::planar::{self, PlanarMap};

/// A problem over `map` in band mode, set up as the solve sets it up.
fn band_problem<'a>(
    map: &'a PlanarMap,
    vars: &'a Vars,
    rgb: &'a [[f32; 3]],
    face: &'a [FillModel],
) -> Problem<'a> {
    let mut p = Problem::new(map, vars, rgb, face, None);
    p.data.w_kink = 0.0;
    assert!(
        super::setup(&mut p),
        "a small map is within the table budget"
    );
    p
}

/// A problem over `map` with nothing set up yet, so a test can call `setup_within`.
fn bare_problem<'a>(
    map: &'a PlanarMap,
    vars: &'a Vars,
    rgb: &'a [[f32; 3]],
    face: &'a [FillModel],
    alpha: Option<(&'a [f32], &'a [f32])>,
) -> Problem<'a> {
    let mut p = Problem::new(map, vars, rgb, face, alpha);
    p.data.w_kink = 0.0;
    p
}

/// One-pixel vertical stripes of `k` alternating faces: the shape whose band covers whole
/// rows and whose runs hold a face per column, the class `table_budget` exists for.
fn stripes(w: usize, h: usize, k: usize) -> (PlanarMap, Vars, Vec<[f32; 3]>, Vec<FillModel>) {
    let labels: Vec<u16> = (0..w * h).map(|i| ((i % w) % k) as u16).collect();
    let (map, vars) = labelled(&labels, w, h, k);
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .map(|i| [((i % w) % k) as f32 / k as f32; 3])
        .collect();
    let face = (0..k)
        .map(|f| FillModel::Flat([f as f32 / k as f32; 3]))
        .collect();
    (map, vars, rgb, face)
}

/// `table_bytes`, summed over the runs, is exactly what `fill_colours` and `fill_prefix`
/// then allocate, with and without alpha as a channel: the budget measures the real thing.
#[test]
fn the_table_budget_counts_exactly_what_is_allocated() {
    let mut rng = Lcg(17);
    let mut cases = vec![three_faces(&mut rng), stripes(23, 7, 2), stripes(16, 5, 16)];
    cases.push(three_faces(&mut rng));
    for (map, vars, rgb, face) in &cases {
        let opacity: Vec<f32> = (0..face.len()).map(|f| 0.5 + 0.1 * f as f32).collect();
        let img_a: Vec<f32> = (0..rgb.len()).map(|i| (i % 3) as f32 / 2.0).collect();
        for alpha in [None, Some((&img_a[..], &opacity[..]))] {
            let mut p = bare_problem(map, vars, rgb, face, alpha);
            assert!(super::setup_within(&mut p, u64::MAX));
            let band = p.data.band.as_ref().unwrap();
            let counted: u64 = band
                .runs
                .iter()
                .map(|r| super::table_bytes((r.x1 - r.x0 + 1) as u64, r.nf as u64, alpha.is_some()))
                .sum();
            let allocated =
                24 * band.colour.len() as u64 + 8 * (band.opacity.len() + band.prefix.len()) as u64;
            assert_eq!(counted, allocated, "alpha {}", alpha.is_some());
        }
    }
}

/// The budget is a strict upper bound: a band of exactly the budget is solved, one byte
/// over is not, and a refused band leaves nothing set up.
#[test]
fn a_band_over_the_table_budget_is_not_set_up() {
    let (map, vars, rgb, face) = stripes(40, 12, 40);
    let mut p = bare_problem(&map, &vars, &rgb, &face, None);
    assert!(super::setup_within(&mut p, u64::MAX));
    let band = p.data.band.as_ref().unwrap();
    let total: u64 = band
        .runs
        .iter()
        .map(|r| super::table_bytes((r.x1 - r.x0 + 1) as u64, r.nf as u64, false))
        .sum();
    // Whole rows, a face per column: the quadratic growth the budget is for.
    assert!(
        band.runs.iter().all(|r| r.nf as usize >= 38),
        "{:?}",
        band.runs[0]
    );
    let mut at = bare_problem(&map, &vars, &rgb, &face, None);
    assert!(
        super::setup_within(&mut at, total),
        "exactly the budget is allowed"
    );
    let mut over = bare_problem(&map, &vars, &rgb, &face, None);
    assert!(
        !super::setup_within(&mut over, total - 1),
        "one byte over is refused"
    );
    assert!(over.data.band.is_none());
}

/// The budget is its floor up to about 2900 x 2900 px, then 32 bytes a pixel, and the
/// product saturates rather than wrapping.
#[test]
fn the_table_budget_has_a_floor_and_grows_with_the_image() {
    assert_eq!(super::table_budget(128, 128), super::TABLE_BUDGET_FLOOR);
    assert_eq!(super::table_budget(2048, 2048), super::TABLE_BUDGET_FLOOR);
    assert_eq!(super::table_budget(8192, 8192), 32 * 8192 * 8192);
    assert_eq!(super::table_budget(usize::MAX, usize::MAX), u64::MAX);
}

/// The production budget does not bind on a large ordinary map: a 600 x 400 image of a
/// few dozen discs, the kind of art the gate holds, is far inside it.
#[test]
fn an_ordinary_large_map_is_far_inside_the_production_budget() {
    let (w, h) = (600usize, 400usize);
    let labels: Vec<u16> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f64, (i / w) as f64);
            let (cx, cy) = (
                (x / 50.0).floor() * 50.0 + 25.0,
                (y / 50.0).floor() * 50.0 + 25.0,
            );
            u16::from((x - cx).powi(2) + (y - cy).powi(2) < 18.0f64.powi(2)) + u16::from(x > 300.0)
        })
        .collect();
    let (map, vars) = labelled(&labels, w, h, 3);
    let rgb: Vec<[f32; 3]> = labels.iter().map(|&l| [l as f32 / 2.0; 3]).collect();
    let face: Vec<FillModel> = (0..3)
        .map(|f| FillModel::Flat([f as f32 / 2.0; 3]))
        .collect();
    let mut p = bare_problem(&map, &vars, &rgb, &face, None);
    assert!(super::setup_within(&mut p, super::TABLE_BUDGET_FLOOR / 16));
}

/// The planar map of a label image, its unknowns (frame pinned), and the image.
fn labelled(labels: &[u16], w: usize, h: usize, n: usize) -> (PlanarMap, Vars) {
    let map = planar::build(labels, w, h, n);
    let mut vars = build_vars(&map);
    super::pin_frame(&map, &mut vars);
    (map, vars)
}

/// Exact box coverage of the half-plane `x > x0` in pixel column `x`.
fn right_of(x: usize, x0: f64) -> f64 {
    ((x as f64 + 0.5) - x0).clamp(0.0, 1.0)
}

#[test]
fn a_straight_edge_renders_exactly_also_on_a_gridline() {
    let (w, h) = (6usize, 3usize);
    let labels: Vec<u16> = (0..w * h).map(|i| (i % w >= 3) as u16).collect();
    let face = [FillModel::Flat([0.0; 3]), FillModel::Flat([1.0; 3])];
    for delta in [0.0, -0.3, 0.2, -0.5, 0.45] {
        let (mut map, _) = labelled(&labels, w, h, 2);
        // Move the boundary at x = 2.5 (and the frame nodes it ends on) to 2.5 + delta.
        for e in map.edges.iter_mut() {
            for p in e.points.iter_mut() {
                if (p.x - 2.5).abs() < 1e-9 {
                    p.x = 2.5 + delta;
                }
            }
        }
        let mut vars = build_vars(&map);
        super::pin_frame(&map, &mut vars);
        let x0 = 2.5 + delta;
        let rgb: Vec<[f32; 3]> = (0..w * h)
            .map(|i| [right_of(i % w, x0) as f32; 3])
            .collect();
        let mut prob = band_problem(&map, &vars, &rgb, &face);
        let pos = vars.start.clone();
        let e = prob.energy(&pos, None);
        assert!(
            e < 1e-12,
            "delta {delta}: an exact render must have no residual, got {e}"
        );
        // And the wrong side is not interchangeable with the right one.
        let flipped: Vec<[f32; 3]> = rgb.iter().map(|c| [1.0 - c[0]; 3]).collect();
        let mut prob = band_problem(&map, &vars, &flipped, &face);
        assert!(prob.energy(&pos, None) > 1.0, "delta {delta}");
    }
}

/// A small deterministic generator.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Three faces: a disc of face 1 and a bar of face 2 on face 0, with a gradient fill, and
/// every interior point moved off the pixel grid.
fn three_faces(rng: &mut Lcg) -> (PlanarMap, Vars, Vec<[f32; 3]>, Vec<FillModel>) {
    let (w, h) = (10usize, 9usize);
    let labels: Vec<u16> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f64, (i / w) as f64);
            if (x - 4.0).powi(2) + (y - 4.0).powi(2) < 7.0 {
                1
            } else if x >= 7.0 {
                2
            } else {
                0
            }
        })
        .collect();
    let (mut map, _) = labelled(&labels, w, h, 3);
    for e in map.edges.iter_mut() {
        if e.left == band::OUT || e.right == band::OUT {
            continue;
        }
        for p in e.points.iter_mut() {
            p.x += (rng.next() - 0.5) * 0.6;
            p.y += (rng.next() - 0.5) * 0.6;
        }
    }
    let mut vars = build_vars(&map);
    band::pin_frame(&map, &mut vars);
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .map(|_| [rng.next() as f32, rng.next() as f32, rng.next() as f32])
        .collect();
    let face = vec![
        FillModel::Flat([0.9, 0.8, 0.1]),
        FillModel::Linear {
            p0: (2.0, 2.0),
            p1: (6.0, 6.0),
            c0: [0.1, 0.2, 0.9],
            c1: [0.6, 0.1, 0.3],
            interp: crate::gradient::Interp::Srgb,
            mids: Vec::new(),
        },
        FillModel::Flat([0.2, 0.7, 0.4]),
    ];
    (map, vars, rgb, face)
}

#[test]
fn the_band_gradient_matches_finite_differences() {
    let mut rng = Lcg(3);
    for _ in 0..3 {
        let (map, vars, rgb, face) = three_faces(&mut rng);
        let mut prob = band_problem(&map, &vars, &rgb, &face);
        prob.data.w_kink = 0.2;
        prob.data.w_anchor = 0.1;
        let n = vars.start.len();
        let pos: Vec<Point> = vars
            .start
            .iter()
            .enumerate()
            .map(|(v, p)| {
                let (dx, dy) = ((rng.next() - 0.5) * 0.2, (rng.next() - 0.5) * 0.2);
                Point::new(
                    if vars.pin[v] & 1 != 0 { p.x } else { p.x + dx },
                    if vars.pin[v] & 2 != 0 { p.y } else { p.y + dy },
                )
            })
            .collect();
        let mut grad = vec![Point::new(0.0, 0.0); n];
        prob.energy(&pos, Some(&mut grad));
        let d = 1e-6;
        let mut checked = 0;
        for v in 0..n {
            for axis in 0..2 {
                if vars.pin[v] & (1 << axis) != 0 {
                    continue;
                }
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
                assert!(
                    (num - ana).abs() < 1e-4 * (1.0 + ana.abs()),
                    "var {v} axis {axis}: analytic {ana}, numeric {num}"
                );
                checked += (ana.abs() > 1e-3) as usize;
            }
        }
        assert!(checked > 20, "{checked}");
    }
}

#[test]
fn the_band_energy_has_no_jumps() {
    // Slide every interior point together, in steps far smaller than a pixel, across many
    // gridlines: the energy changes by at most its slope times the step. The per-pixel
    // term jumped by a whole pixel's residual whenever a piece changed pixel.
    let mut rng = Lcg(11);
    let (map, vars, rgb, face) = three_faces(&mut rng);
    let mut prob = band_problem(&map, &vars, &rgb, &face);
    let n = vars.start.len();
    let dir: Vec<Point> = (0..n)
        .map(|v| {
            Point::new(
                if vars.pin[v] & 1 != 0 { 0.0 } else { 1.0 },
                if vars.pin[v] & 2 != 0 { 0.0 } else { 0.37 },
            )
        })
        .collect();
    let step = 1e-4;
    let mut prev: Option<f64> = None;
    let mut worst = 0.0f64;
    for k in 0..6000 {
        let t = -0.3 + k as f64 * step;
        let pos: Vec<Point> = vars
            .start
            .iter()
            .zip(&dir)
            .map(|(p, d)| Point::new(p.x + t * d.x, p.y + t * d.y))
            .collect();
        let e = prob.energy(&pos, None);
        if let Some(p) = prev {
            worst = worst.max((e - p).abs());
        }
        prev = Some(e);
    }
    // A slope of a few units per pixel at most: well under 0.01 per step of 1e-4.
    assert!(worst < 1e-2, "largest change over one step: {worst}");
}

#[test]
fn stretches_summed_at_once_equal_the_pixel_by_pixel_sum() {
    let mut rng = Lcg(5);
    for _ in 0..4 {
        let (map, vars, rgb, face) = three_faces(&mut rng);
        let mut prob = band_problem(&map, &vars, &rgb, &face);
        let n = vars.start.len();
        let pos: Vec<Point> = vars
            .start
            .iter()
            .enumerate()
            .map(|(v, p)| {
                let (dx, dy) = ((rng.next() - 0.5) * 0.3, (rng.next() - 0.5) * 0.3);
                Point::new(
                    if vars.pin[v] & 1 != 0 { p.x } else { p.x + dx },
                    if vars.pin[v] & 2 != 0 { p.y } else { p.y + dy },
                )
            })
            .collect();
        let mut g_fast = vec![Point::new(0.0, 0.0); n];
        prob.bucket_band(&pos);
        let band = prob.data.band.take().unwrap();
        let mut bs = std::mem::take(&mut prob.eval.bscratch);
        let e_fast = prob.band_data(&band, &pos, &mut bs, Some(&mut g_fast));
        let mut g_cells = vec![Point::new(0.0, 0.0); n];
        let e_cells = prob.band_data_cells(&band, &pos, Some(&mut g_cells));
        assert!(
            (e_fast - e_cells).abs() < 1e-9 * (1.0 + e_cells.abs()),
            "{e_fast} vs {e_cells}"
        );
        for (a, b) in g_fast.iter().zip(&g_cells) {
            assert!(
                (a.x - b.x).abs() < 1e-8 && (a.y - b.y).abs() < 1e-8,
                "{a:?} vs {b:?}"
            );
        }
    }
}

#[test]
fn tricky_gridlines_virtual_left_and_displaced_cells_match_cell_ref() {
    use crate::planar::Edge;
    let (w, h) = (14usize, 10usize);
    let mk = |pts: Vec<Point>, l: u16, r: u16, nodes: (u32, u32), closed: bool| {
        let n = pts.len();
        Edge {
            points: pts,
            sigma: vec![0.5; n],
            left: l,
            right: r,
            start_node: nodes.0,
            end_node: nodes.1,
            closed,
            lambda_scale: 1.0,
        }
    };
    let map = PlanarMap {
        edges: vec![
            // Left virtual strip (`px < 0.0`) + col 0 crossing, touching gridlines.
            mk(
                vec![Point::new(-0.2, -0.5), Point::new(0.4, 9.5)],
                1,
                0,
                (0, 1),
                false,
            ),
            // Exact half-integer vertical & horizontal gridlines + grid intersection (4.5, 4.5).
            mk(
                vec![
                    Point::new(4.5, 1.5),
                    Point::new(4.5, 4.5),
                    Point::new(7.5, 4.5),
                    Point::new(7.5, 1.5),
                ],
                2,
                0,
                (2, 2),
                true,
            ),
            // Oblique crossing through (10.5, 5.5).
            mk(
                vec![Point::new(9.2, 4.2), Point::new(11.8, 6.8)],
                0,
                2,
                (3, 4),
                false,
            ),
        ],
        width: w,
        height: h,
        n_labels: 3,
    };
    let mut vars = build_vars(&map);
    super::pin_frame(&map, &mut vars);
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .map(|i| [(i % w) as f32 / w as f32, (i / w) as f32 / h as f32, 0.4])
        .collect();
    let face = [
        FillModel::Flat([0.2, 0.3, 0.4]),
        FillModel::Flat([0.9, 0.2, 0.1]),
        FillModel::Flat([0.1, 0.8, 0.5]),
    ];
    let mut prob = band_problem(&map, &vars, &rgb, &face);
    let n = vars.start.len();
    // Perturb vertices including pushing virtual piece further left (`px < 0`) and displacing
    // pieces onto half-integer borders up to ~0.95 px from start (hitting nearest-band fallback).
    for step in [0.0, 0.95, -0.95] {
        let pos: Vec<Point> = vars
            .start
            .iter()
            .enumerate()
            .map(|(v, &p)| {
                let dx = if vars.pin[v] & 1 != 0 { 0.0 } else { step };
                let dy = if vars.pin[v] & 2 != 0 {
                    0.0
                } else {
                    0.45 * step
                };
                Point::new(p.x + dx, p.y + dy)
            })
            .collect();
        let mut g_fast = vec![Point::new(0.0, 0.0); n];
        prob.bucket_band(&pos);
        let band = prob.data.band.take().unwrap();
        let mut bs = std::mem::take(&mut prob.eval.bscratch);
        let e_fast = prob.band_data(&band, &pos, &mut bs, Some(&mut g_fast));
        let mut g_cells = vec![Point::new(0.0, 0.0); n];
        let e_cells = prob.band_data_cells(&band, &pos, Some(&mut g_cells));
        prob.data.band = Some(band);
        prob.eval.bscratch = bs;
        assert!(
            (e_fast - e_cells).abs() < 1e-10 * (1.0 + e_cells.abs()),
            "step={step}: {e_fast} vs {e_cells}"
        );
        for (a, b) in g_fast.iter().zip(&g_cells) {
            assert!(
                (a.x - b.x).abs() < 1e-9 && (a.y - b.y).abs() < 1e-9,
                "step={step}: {a:?} vs {b:?}"
            );
        }
    }
}

#[test]
fn sparse_large_canvas_band_and_buckets_scale_with_boundary_length() {
    use crate::planar::Edge;
    let (w, h) = (1024usize, 1024usize);
    let square = vec![
        Point::new(500.2, 500.2),
        Point::new(508.2, 500.2),
        Point::new(508.2, 508.2),
        Point::new(500.2, 508.2),
    ];
    let map = PlanarMap {
        edges: vec![Edge {
            sigma: vec![0.5; 4],
            points: square,
            left: 1,
            right: 0,
            start_node: 0,
            end_node: 0,
            closed: true,
            lambda_scale: 1.0,
        }],
        width: w,
        height: h,
        n_labels: 2,
    };
    let vars = build_vars(&map);
    let rgb = vec![[0.2f32; 3]; w * h];
    let face = [FillModel::Flat([0.2; 3]), FillModel::Flat([0.8; 3])];
    let mut prob = band_problem(&map, &vars, &rgb, &face);
    let pos = vars.start.clone();
    prob.energy(&pos, None);
    let band = prob.data.band.as_ref().unwrap();
    assert!(band.total_cells < 256, "cells={}", band.total_cells);
    assert_eq!(
        prob.eval.buckets.offsets.len(),
        band.num_vruns + band.total_cells + 1
    );
    let (comps, _) = super::components_from_buckets(&prob.data, &prob.eval);
    assert_eq!(comps.len(), 1);
    assert_eq!(comps[0].total_cells, band.total_cells);
}

#[test]
fn parallel_cells_band_data_matches_cell_ref() {
    // 200x100 with 60 vertical stripes: band covers > 16,384 cells (`PARALLEL_CELLS` path).
    let (w, h) = (200usize, 100usize);
    let (map, vars, rgb, face) = stripes(w, h, 3);
    let mut prob = band_problem(&map, &vars, &rgb, &face);
    let total_cells = prob.data.band.as_ref().unwrap().total_cells;
    assert!(total_cells >= 16_384, "total_cells={total_cells}");
    let mut rng = Lcg(99);
    let n = vars.start.len();
    let pos: Vec<Point> = vars
        .start
        .iter()
        .enumerate()
        .map(|(v, &p)| {
            let dx = if vars.pin[v] & 1 != 0 {
                0.0
            } else {
                (rng.next() - 0.5) * 0.25
            };
            let dy = if vars.pin[v] & 2 != 0 {
                0.0
            } else {
                (rng.next() - 0.5) * 0.25
            };
            Point::new(p.x + dx, p.y + dy)
        })
        .collect();
    let mut g_fast = vec![Point::new(0.0, 0.0); n];
    prob.bucket_band(&pos);
    let band = prob.data.band.take().unwrap();
    let mut bs = std::mem::take(&mut prob.eval.bscratch);
    let e_fast = prob.band_data(&band, &pos, &mut bs, Some(&mut g_fast));
    let mut g_cells = vec![Point::new(0.0, 0.0); n];
    let e_cells = prob.band_data_cells(&band, &pos, Some(&mut g_cells));
    assert!(
        (e_fast - e_cells).abs() < 1e-9 * (1.0 + e_cells.abs()),
        "{e_fast} vs {e_cells}"
    );
    for (a, b) in g_fast.iter().zip(&g_cells) {
        assert!(
            (a.x - b.x).abs() < 1e-8 && (a.y - b.y).abs() < 1e-8,
            "{a:?} vs {b:?}"
        );
    }
}
