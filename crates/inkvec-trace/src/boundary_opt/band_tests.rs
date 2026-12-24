//! The band data term: exact coverage (also on gridlines, where the per-pixel term chose
//! the wrong side), an analytic gradient that matches finite differences, and an energy
//! that has no jumps.

use super::super::*;
use crate::planar::{self, PlanarMap};

/// A problem over `map` in band mode, set up as the solve sets it up.
pub(in crate::boundary_opt) fn band_problem<'a>(
    map: &'a PlanarMap,
    vars: &'a Vars,
    rgb: &'a [[f32; 3]],
    face: &'a [FillModel],
) -> Problem<'a> {
    let (w, h) = (map.width, map.height);
    let mut p = Problem {
        map,
        vars,
        rgb,
        face,
        w,
        h,
        pieces: Vec::new(),
        head: vec![0; w * h],
        rows: 0..h,
        shares: true,
        vhead: vec![0; h],
        scratch: Scratch::default(),
        alpha: None,
        w_kink: 0.0,
        w_anchor: 0.0,
        band: None,
        bscratch: Default::default(),
        band_norm: (0.0, 0.0),
        active: None,
    };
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
    let (w, h) = (map.width, map.height);
    Problem {
        map,
        vars,
        rgb,
        face,
        w,
        h,
        pieces: Vec::new(),
        head: vec![0; w * h],
        rows: 0..h,
        shares: true,
        vhead: vec![0; h],
        scratch: Scratch::default(),
        alpha,
        w_kink: 0.0,
        w_anchor: 0.0,
        band: None,
        bscratch: Default::default(),
        band_norm: (0.0, 0.0),
        active: None,
    }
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
            let band = p.band.as_ref().unwrap();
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
    let band = p.band.as_ref().unwrap();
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
    assert!(over.band.is_none());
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
pub(in crate::boundary_opt) fn labelled(
    labels: &[u16],
    w: usize,
    h: usize,
    n: usize,
) -> (PlanarMap, Vars) {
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
pub(in crate::boundary_opt) struct Lcg(pub(in crate::boundary_opt) u64);
impl Lcg {
    pub(in crate::boundary_opt) fn next(&mut self) -> f64 {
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
        prob.w_kink = 0.2;
        prob.w_anchor = 0.1;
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
        let band = prob.band.take().unwrap();
        let mut bs = std::mem::take(&mut prob.bscratch);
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

/// The parts of the problem solved on two and on sixteen threads give the bits of the
/// one-after-another loop a single thread runs: every point, both energies, the iterations.
#[test]
fn parts_solved_apart_equal_the_parts_solved_in_turn() {
    // Twenty-four discs a tile apart on two grounds, each off the pixel grid by its own
    // amount, so nearly every disc is a part of its own.
    let (w, h) = (150usize, 100usize);
    let coverage = |i: usize| {
        let (x, y) = ((i % w) as f64, (i / w) as f64);
        let tile = |v: f64| (v / 25.0).floor() * 25.0;
        let (tx, ty) = (tile(x), tile(y));
        let off = 0.13 * (tx / 25.0) - 0.17 * (ty / 25.0);
        let r = 7.0 + 0.11 * (tx / 25.0 + ty / 25.0);
        let d = ((x - tx - 12.0 - off).powi(2) + (y - ty - 12.0 + off).powi(2)).sqrt();
        (r - d + 0.5).clamp(0.0, 1.0)
    };
    let labels: Vec<u16> = (0..w * h)
        .map(|i| u16::from(coverage(i) >= 0.5) + 2 * u16::from(i % w >= 75))
        .collect();
    let (map, vars) = labelled(&labels, w, h, 4);
    let ink = |l: u16| [[0.95f32, 0.2, 0.6, 0.1][l as usize]; 3];
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .map(|i| {
            let (c, side) = (coverage(i) as f32, 2 * u16::from(i % w >= 75));
            let (g, d) = (ink(side), ink(side + 1));
            std::array::from_fn(|k| g[k] * (1.0 - c) + d[k] * c)
        })
        .collect();
    let face: Vec<FillModel> = (0..4).map(|l| FillModel::Flat(ink(l))).collect();
    let mut prob = band_problem(&map, &vars, &rgb, &face);
    prob.bucket_band(&vars.start);
    let parts = super::components(&prob).len();
    assert!(parts >= 20, "only {parts} parts");
    let solve = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a pool");
        let mut prob = band_problem(&map, &vars, &rgb, &face);
        // As `optimise_for` starts: `descend` scales the weights by the priors at weight one.
        (prob.w_kink, prob.w_anchor) = (1.0, 0.0);
        let (rep, pos) = pool
            .install(|| crate::share::always(|| lbfgs::descend(prob, &vars, None, None, false)))
            .expect("something to solve");
        let bits: Vec<(u64, u64)> = pos.iter().map(|p| (p.x.to_bits(), p.y.to_bits())).collect();
        (rep.before.to_bits(), rep.after.to_bits(), rep.iters, bits)
    };
    let in_turn = solve(1);
    assert!(f64::from_bits(in_turn.1) < f64::from_bits(in_turn.0));
    for threads in [2, 16] {
        assert_eq!(solve(threads), in_turn, "{threads} threads");
    }
}

/// Discs whose outlines wind as spirals: one ring of many segments each, which together fill
/// most of the picture. Per spiral: its centre, its outer radius and its arms' pitch, px.
fn spirals(
    w: usize,
    h: usize,
    at: &[(f64, f64, f64, f64)],
) -> (Vec<u16>, Vec<[f32; 3]>, Vec<FillModel>) {
    let coverage = |i: usize| -> f64 {
        let (x, y) = ((i % w) as f64, (i / w) as f64);
        let arm = |&(cx, cy, r, pitch): &(f64, f64, f64, f64)| {
            let (dx, dy) = (x - cx, y - cy);
            let (d, turn) = (dx.hypot(dy), dy.atan2(dx) / std::f64::consts::TAU);
            let across = (d / pitch - turn).rem_euclid(1.0) * pitch;
            let arm = (0.25 * pitch - (across - 0.5 * pitch).abs()).min(r - d);
            (arm + 0.5).clamp(0.0, 1.0)
        };
        at.iter().map(arm).fold(0.0, f64::max)
    };
    let share: Vec<f64> = (0..w * h).map(coverage).collect();
    let labels = share.iter().map(|&c| u16::from(c >= 0.5)).collect();
    let rgb = share.iter().map(|&c| [0.95 - 0.8 * c as f32; 3]).collect();
    let face = vec![FillModel::Flat([0.95; 3]), FillModel::Flat([0.15; 3])];
    (labels, rgb, face)
}

/// Large parts take both roads: evaluations cut and integrated by several threads for the
/// part that dominates, and parts of thousands of segments solved side by side. On either,
/// two and sixteen threads give the bits of the one-after-another loop.
#[test]
fn large_spirals_give_the_same_bits_on_any_number_of_threads() {
    let large = [(210.0, 210.0, 204.0, 5.0)];
    let small = [60.0, 160.0, 260.0, 360.0].map(|y| (460.0, y, 36.0, 5.0));
    let alike = [(90.0, 90.0), (270.0, 90.0), (90.0, 270.0), (270.0, 270.0)];
    let alike = alike.map(|(x, y)| (x, y, 82.0, 5.0));
    let one_dominates = [&large[..], &small[..]].concat();
    for (w, h, at, in_turn) in [(500, 420, &one_dominates[..], 1), (360, 360, &alike[..], 0)] {
        let (labels, rgb, face) = spirals(w, h, at);
        let (map, vars) = labelled(&labels, w, h, 2);
        let mut prob = band_problem(&map, &vars, &rgb, &face);
        prob.bucket_band(&vars.start);
        assert!(
            !prob.fork().shares,
            "a fork's evaluations stay on its thread"
        );
        let mut costs: Vec<u64> = super::components(&prob)
            .iter()
            .map(|p| lbfgs::cost(prob.band.as_ref().expect("a band"), p))
            .collect();
        costs.sort_by_key(|&c| std::cmp::Reverse(c));
        assert!(costs.len() >= at.len(), "{} parts", costs.len());
        assert_eq!(lbfgs::dominant(&costs, 16), in_turn);
        if in_turn > 0 {
            // The whole picture is little more than the large part, and is worth cutting on
            // several threads.
            let segments: usize = vars.var.iter().map(Vec::len).sum();
            let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build();
            let shared = pool
                .expect("a pool")
                .install(|| pieces::worth_sharing(segments * 9 / 10));
            assert!(shared, "{segments} segments");
        }
        let solve = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("a pool");
            let mut prob = band_problem(&map, &vars, &rgb, &face);
            (prob.w_kink, prob.w_anchor) = (1.0, 0.0);
            let (rep, pos) = pool
                .install(|| lbfgs::descend(prob, &vars, None, Some(6), false))
                .expect("something to solve");
            let bits: Vec<_> = pos.iter().map(|p| (p.x.to_bits(), p.y.to_bits())).collect();
            (rep.before.to_bits(), rep.after.to_bits(), rep.iters, bits)
        };
        let alone = solve(1);
        assert!(f64::from_bits(alone.1) < f64::from_bits(alone.0));
        for threads in [2, 16] {
            assert!(
                solve(threads) == alone,
                "{threads} threads, {in_turn} in turn"
            );
        }
    }
}

/// How many parts are solved in turn, every evaluation shared, before the rest are solved
/// side by side.
#[test]
fn the_parts_that_would_keep_the_others_waiting_are_solved_first() {
    // Costs in hundredths of a second of one thread's time.
    let dominant = |costs: &[u64], threads: usize| {
        let ns: Vec<u64> = costs.iter().map(|c| c * 10_000_000).collect();
        lbfgs::dominant(&ns, threads)
    };
    assert_eq!(dominant(&[], 16), 0);
    // A part alone gains from its evaluations being shared, when they are long enough; on
    // one thread nothing does.
    assert_eq!(dominant(&[100], 16), 1);
    assert_eq!(dominant(&[10, 1], 16), 0);
    assert_eq!(dominant(&[100, 50, 1], 1), 0);
    // Parts alike keep every thread busy side by side.
    assert_eq!(dominant(&[100; 16], 16), 0);
    assert_eq!(dominant(&[100; 400], 16), 0);
    // One or two much larger than the rest go first.
    assert_eq!(dominant(&[1000, 10, 10, 10], 16), 1);
    assert_eq!(dominant(&[1000, 900, 10, 10], 16), 2);
}
