//! The refit as a whole, judged by a rasteriser that shares nothing with the one it
//! optimises against.

use super::*;
use inkvec_fit::curves::arc_ellipse_center;
use inkvec_fit::primitives::primitive_outline;

const SIZE: usize = 40;
pub(super) const INK: [f32; 3] = [0.1, 0.2, 0.5];
pub(super) const PAPER: [f32; 3] = [1.0, 1.0, 1.0];

pub(super) fn pt(x: f64, y: f64) -> Point {
    Point::new(x, y)
}

/// A closed shape as points close together: a disc, or a path.
pub(super) fn outline(path: &FittedPath, prim: Option<&PrimitiveFit>) -> Vec<Point> {
    if let Some(p) = prim {
        let PrimitiveKind::Circle { c, r } = p.kind else {
            panic!("the only primitive here is a disc");
        };
        return (0..720)
            .map(|i| f64::from(i).to_radians() / 2.0)
            .map(|t| pt(c.x + r * t.cos(), c.y + r * t.sin()))
            .collect();
    }
    let mut out = vec![path.start];
    let mut a = path.start;
    for s in &path.segments {
        match *s {
            Segment::Line(p) => out.push(p),
            Segment::Cubic(b, c, p) => out.extend(
                (1..=64).map(|i| inkvec_fit::curves::eval_cubic([a, b, c, p], f64::from(i) / 64.0)),
            ),
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end,
            } => {
                let f = arc_ellipse_center(a, rx, ry, phi, large_arc, sweep, end);
                out.extend((1..=64).map(|i| f.at(f.theta1 + f.delta * f64::from(i) / 64.0)));
            }
        }
        a = s.end();
    }
    out
}

/// The even-odd coverage of closed outlines, 32 scan lines a pixel, each exact along itself.
/// Pixel `(x, y)` is centred on `(x, y)`.
pub(super) fn coverage(rings: &[Vec<Point>]) -> Vec<f64> {
    const LINES: usize = 32;
    let mut cov = vec![0.0; SIZE * SIZE];
    for line in 0..SIZE * LINES {
        let y = (line as f64 + 0.5) / LINES as f64 - 0.5;
        let mut cuts: Vec<f64> = Vec::new();
        for r in rings {
            for (a, b) in r.iter().zip(r.iter().cycle().skip(1)) {
                if (a.y <= y) != (b.y <= y) {
                    cuts.push(a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y));
                }
            }
        }
        cuts.sort_by(f64::total_cmp);
        for c in cuts.chunks_exact(2) {
            for x in 0..SIZE {
                let (l, r) = (x as f64 - 0.5, x as f64 + 0.5);
                cov[line / LINES * SIZE + x] += (c[1].min(r) - c[0].max(l)).max(0.0) / LINES as f64;
            }
        }
    }
    cov
}

pub(super) fn image(cov: &[f64]) -> Vec<[f32; 3]> {
    cov.iter()
        .map(|&c| std::array::from_fn(|i| PAPER[i] + c as f32 * (INK[i] - PAPER[i])))
        .collect()
}

/// The squared error of a drawing as written against an image.
pub(super) fn error(
    rgb: &[[f32; 3]],
    fitted: &[FittedPath],
    prims: &[Option<PrimitiveFit>],
) -> f64 {
    let rings: Vec<Vec<Point>> = fitted
        .iter()
        .zip(prims)
        .map(|(f, p)| {
            let (f, p) = rounded(f, p.as_ref(), 2);
            outline(&f, p.as_ref())
        })
        .collect();
    let is = image(&coverage(&rings));
    is.iter()
        .zip(rgb)
        .flat_map(|(a, b)| (0..3).map(move |c| f64::from(a[c] - b[c]).powi(2)))
        .sum()
}

/// A map with one ink-on-paper boundary per drawn shape.
pub(super) fn map_of(n: usize) -> PlanarMap {
    let edge = Edge {
        points: Vec::new(),
        sigma: Vec::new(),
        left: 1,
        right: 0,
        start_node: 0,
        end_node: 0,
        closed: true,
        lambda_scale: 1.0,
    };
    PlanarMap {
        edges: vec![edge; n],
        width: SIZE,
        height: SIZE,
        n_labels: 2,
    }
}

fn run(rgb: &[[f32; 3]], drawing: &mut Drawing) -> Option<Report> {
    run_at(rgb, drawing, 2)
}

fn run_at(rgb: &[[f32; 3]], (fitted, prims): &mut Drawing, decimals: usize) -> Option<Report> {
    let map = map_of(fitted.len());
    let fills = [FillModel::Flat(PAPER), FillModel::Flat(INK)];
    let target = Target {
        rgb,
        alpha: None,
        fills: &fills,
        symmetry: &crate::symmetry::detect(&map, &[], &[]),
        decimals,
        written: &vec![1; map.edges.len()],
        noise: pieces::NOISE,
    };
    refit(&map, &target, fitted, prims, &|_, _| {})
}

/// A disc as a primitive, wound with its inside on the left.
pub(super) fn disc(x: f64, y: f64, r: f64) -> (FittedPath, Option<PrimitiveFit>) {
    let kind = PrimitiveKind::Circle { c: pt(x, y), r };
    let path = primitive_outline(&kind, pt(x + r, y), false);
    let fit = PrimitiveFit {
        kind,
        chi2: 0.0,
        params: 3.0,
    };
    (path, Some(fit))
}

/// A closed shape of four cubics and a line with smooth and sharp joins; `d` moves its
/// points one after the other.
pub(super) fn leaf(d: &mut dyn FnMut() -> f64) -> FittedPath {
    let mut p = |x: f64, y: f64| pt(x + d(), y + d());
    FittedPath {
        start: p(8.0, 12.0),
        segments: vec![
            Segment::Cubic(p(7.0, 20.0), p(9.0, 27.0), p(15.0, 31.0)),
            Segment::Cubic(p(21.0, 35.0), p(30.0, 33.0), p(33.0, 26.0)),
            Segment::Line(p(29.0, 11.0)),
            Segment::Cubic(p(24.0, 5.0), p(16.0, 9.0), p(8.0, 12.0)),
        ],
        closed: true,
    }
}

/// Numbers in `-1..1`, always the same ones.
pub(super) fn noise(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % 20_001) as f64 / 10_000.0 - 1.0
    }
}

fn leaf_near(truth: &FittedPath, seed: u64, by: f64) -> FittedPath {
    let mut n = noise(seed);
    let mut path = leaf(&mut || by * n());
    path.start = truth.start;
    let last = path.segments.len() - 1;
    if let Segment::Cubic(a, b, _) = path.segments[last] {
        path.segments[last] = Segment::Cubic(a, b, truth.start);
    }
    path
}

#[test]
fn a_misplaced_disc_goes_where_the_pixels_say() {
    let (truth, was) = (disc(19.3, 20.6, 9.37), disc(19.42, 20.48, 9.2));
    let rgb = image(&coverage(&[outline(&truth.0, truth.1.as_ref())]));
    let mut d: Drawing = (vec![was.0], vec![was.1]);
    let report = run(&rgb, &mut d).expect("there is something to gain");
    assert_eq!((report.parts, report.kept, report.edges), (1, 1, 1));
    let Some(PrimitiveKind::Circle { c, r }) = d.1[0].map(|p| p.kind) else {
        panic!("still a circle");
    };
    assert!(
        c.dist(pt(19.3, 20.6)) < 5e-3 && (r - 9.37).abs() < 5e-3,
        "{c:?} {r}"
    );
}

#[test]
fn a_drawing_that_is_already_right_is_left_alone() {
    let leaf = leaf(&mut || 0.0);
    let rgb = image(&coverage(&[outline(&leaf, None)]));
    let mut d: Drawing = (vec![leaf.clone()], vec![None]);
    assert!(run(&rgb, &mut d).is_none());
    assert_eq!(format!("{:?}", d.0[0]), format!("{leaf:?}"));
}

/// The promise the stage makes, over drawings a little off, badly off, and of something
/// else entirely.
#[test]
fn no_drawing_ends_further_from_the_pixels() {
    let truth = leaf(&mut || 0.0);
    let mut gained = 0;
    for seed in 1..=24u64 {
        let by = [0.05, 0.2, 0.6, 1.2][seed as usize % 4];
        let was = leaf_near(&truth, seed, by);
        let mut rgb = image(&coverage(&[outline(&truth, None)]));
        if seed % 6 == 0 {
            let mut n = noise(seed + 100);
            for p in &mut rgb {
                *p = p.map(|c| (c + 0.5 * n() as f32).clamp(0.0, 1.0));
            }
        }
        let mut d: Drawing = (vec![was.clone()], vec![None]);
        let before = error(&rgb, &d.0, &d.1);
        let report = run(&rgb, &mut d);
        let after = error(&rgb, &d.0, &d.1);
        assert_eq!(d.0[0].segments.len(), was.segments.len());
        // The judge here samples scan lines, so it is only good to about this much.
        assert!(
            after <= before + 2e-3,
            "seed {seed}: {before} became {after}, reported {report:?}"
        );
        gained += usize::from(report.is_some() && after < 0.5 * before);
    }
    assert!(
        gained >= 12,
        "only {gained} of 24 drawings halved their error"
    );
}

/// Two discs want the ink between them, and the pixels would be happiest with an overlap;
/// a third, out of place on its own, is not held back with them.
#[test]
fn boundaries_that_did_not_cross_still_do_not() {
    let ink = [disc(19.5, 20.0, 9.0), disc(8.2, 34.1, 3.3)];
    let rgb = image(&coverage(
        &ink.each_ref().map(|d| outline(&d.0, d.1.as_ref())),
    ));
    let was = [
        disc(15.0, 20.0, 4.4),
        disc(24.0, 20.0, 4.5),
        disc(8.0, 34.0, 3.1),
    ];
    let of = |n: std::ops::Range<usize>| -> Drawing { was[n].iter().cloned().unzip() };
    let circle = |d: &Drawing, i: usize| match d.1[i].map(|p| p.kind) {
        Some(PrimitiveKind::Circle { c, r }) => (c, r),
        _ => panic!("still a circle"),
    };
    // Alone, the first goes where the second is.
    let mut alone = of(0..1);
    assert!(run(&rgb, &mut alone).is_some());
    let (c, r) = circle(&alone, 0);
    assert!(c.x + r > 19.5 + 0.05, "{c:?} {r}");

    let mut d = of(0..3);
    let before = error(&rgb, &d.0, &d.1);
    assert!(run(&rgb, &mut d).is_some());
    let ((c0, r0), (c1, r1), (c2, r2)) = (circle(&d, 0), circle(&d, 1), circle(&d, 2));
    assert!(c0.dist(c1) >= r0 + r1, "{c0:?} {r0} and {c1:?} {r1}");
    assert!(
        c2.dist(pt(8.2, 34.1)) < 0.01 && (r2 - 3.3).abs() < 0.01,
        "{c2:?} {r2}"
    );
    assert!(error(&rgb, &d.0, &d.1) < before);
}

/// Pairs of sides of two polygons that properly cross, in the drawing as written.
fn crossings(d: &Drawing, decimals: usize) -> usize {
    let ring = |i: usize| outline(&rounded(&d.0[i], None, decimals).0, None);
    let side = |r: &[Point], i: usize| (r[i], r[(i + 1) % r.len()]);
    let turn = |a: Point, b: Point, c: Point| (b - a).cross(c - a);
    let (p, q) = (ring(0), ring(1));
    let mut n = 0;
    for (a, b) in (0..p.len()).map(|i| side(&p, i)) {
        for (c, d) in (0..q.len()).map(|i| side(&q, i)) {
            n += usize::from(
                turn(a, b, c) * turn(a, b, d) < 0.0 && turn(c, d, a) * turn(c, d, b) < 0.0,
            );
        }
    }
    n
}

/// A polygon given clockwise as seen, wound with its inside on the left.
pub(super) fn polygon(p: &[Point]) -> FittedPath {
    FittedPath {
        start: p[0],
        segments: p.iter().rev().map(|&q| Segment::Line(q)).collect(),
        closed: true,
    }
}

/// A wedge whose tip hangs just above a slanting roof, in an image where both reach
/// further: they are taken back until they no longer cross, and must not cross in the file
/// either, where every coordinate is rounded.
#[test]
fn what_is_written_does_not_cross_either() {
    let mut moved = 0;
    for (seed, decimals) in (1..=60u64).flat_map(|s| [(s, 2), (s, 4)]) {
        let mut n = noise(seed);
        let (left, right) = (20.0 + 0.8 * n(), 20.0 + 0.8 * n());
        let x = 20.0 + 4.0 * n();
        let gap = 0.01 + 0.2 * n().abs();
        let shapes = |reach: f64, gap: f64| {
            let roof = |x: f64| left + (right - left) * (x - 8.0) / 24.0;
            [
                polygon(&[
                    pt(8.0, left - reach),
                    pt(32.0, right - reach),
                    pt(31.0, 33.0),
                    pt(9.0, 33.0),
                ]),
                polygon(&[
                    pt(x, roof(x) - gap + reach),
                    pt(x - 7.0, 6.0),
                    pt(x + 7.0, 6.5),
                ]),
            ]
        };
        let reach = shapes(0.15, 0.0);
        let sum: Vec<f64> = coverage(&[outline(&reach[0], None)])
            .iter()
            .zip(coverage(&[outline(&reach[1], None)]))
            .map(|(a, b)| a + b)
            .collect();
        let mut d: Drawing = (shapes(0.0, gap).to_vec(), vec![None; 2]);
        let before = crossings(&d, decimals);
        moved += usize::from(run_at(&image(&sum), &mut d, decimals).is_some());
        assert!(
            crossings(&d, decimals) <= before,
            "seed {seed}, {decimals} decimals: {before} became {}: {:?}",
            crossings(&d, decimals),
            d.0
        );
    }
    assert!(moved >= 60, "only {moved} of 120 moved");
}

/// A roof that is level but for a few thousandths of a pixel, a wedge a hair above it, and a
/// post that is out of place. The unknowns hold such a roof exactly level, so a roof and a
/// wedge that gave back all of their move are still not quite where they were; where that
/// alone makes them cross, everything that moves with them has to go back too.
#[test]
fn what_gave_back_its_move_does_not_cross_either() {
    let mut moved = 0;
    for seed in 1..=60u64 {
        let mut n = noise(seed);
        let tilt = 0.0045 * n();
        let x = 20.0 + 9.0 * n();
        let gap = 0.0002 + 0.002 * n().abs();
        let roof = |x: f64| 20.0 + tilt * (x - 20.0) / 24.0;
        let shapes = |reach: f64, gap: f64, post: f64| {
            [
                polygon(&[
                    pt(8.0, roof(8.0) - reach),
                    pt(32.0, roof(32.0) - reach),
                    pt(31.0, 27.0),
                    pt(9.0, 27.0),
                ]),
                polygon(&[
                    pt(x, roof(x) - gap + reach),
                    pt(x - 5.0, 6.0),
                    pt(x + 5.0, 6.5),
                ]),
                polygon(&[
                    pt(12.0 + post, 28.1),
                    pt(26.0 + post, 28.3),
                    pt(25.0 + post, 34.0),
                    pt(13.0 + post, 34.2),
                ]),
            ]
        };
        let mut sum = vec![0.0; SIZE * SIZE];
        for s in &shapes(0.15, 0.0, 0.3) {
            for (t, c) in sum.iter_mut().zip(coverage(&[outline(s, None)])) {
                *t += c;
            }
        }
        let mut d: Drawing = (shapes(0.0, gap, 0.0).to_vec(), vec![None; 3]);
        let before = crossings(&d, 4);
        moved += usize::from(run_at(&image(&sum), &mut d, 4).is_some());
        assert!(
            crossings(&d, 4) <= before,
            "seed {seed}: {before} became {}: {:?}",
            crossings(&d, 4),
            d.0
        );
    }
    assert!(moved >= 40, "only {moved} of 60 moved");
}

/// Whether a shape is one a renderer can draw: sides the right way round, room for the corners.
fn drawable(kind: &PrimitiveKind) -> bool {
    match *kind {
        PrimitiveKind::Circle { r, .. } => r > 0.0,
        PrimitiveKind::Ellipse { rx, ry, .. } => rx > 0.0 && ry > 0.0,
        PrimitiveKind::RoundRect { w, h, rx, .. } => {
            w > 0.0 && h > 0.0 && (0.0..=0.5 * w.min(h) + 0.01).contains(&rx)
        }
    }
}

/// Where the paper is lighter than its fill, less than no ink would fit the pixels best, and
/// a thin shape's sides are pulled through each other. `simple-icons/chupachups` did that at
/// 128 px, and the emitter panicked on the width it was left with.
#[test]
fn no_shape_turns_inside_out() {
    let rgb = vec![[1.1f32; 3]; SIZE * SIZE];
    let rect = |w: f64, h: f64, rx: f64| PrimitiveKind::RoundRect {
        x: 20.0 - 0.5 * w,
        y: 20.0 - 0.5 * h,
        w,
        h,
        rx,
    };
    let round = PrimitiveKind::Ellipse {
        c: pt(20.0, 20.0),
        rx: 6.0,
        ry: 0.6,
        angle: 0.2,
    };
    for kind in [
        rect(1.2, 14.0, 0.0),
        rect(14.0, 1.2, 0.0),
        rect(1.2, 14.0, 0.5),
        rect(14.0, 1.2, 0.5),
        rect(1.2, 1.2, 0.3),
        round,
    ] {
        let path = primitive_outline(&kind, pt(0.0, 0.0), false);
        let fit = PrimitiveFit {
            kind,
            chi2: 0.0,
            params: 5.0,
        };
        let mut drawing = (vec![path], vec![Some(fit)]);
        let report = run(&rgb, &mut drawing);
        assert!(report.is_some(), "{kind:?} was left as it was");
        let now = drawing.1[0].expect("still a primitive").kind;
        assert!(drawable(&now), "{kind:?} became {now:?}");
    }
}
