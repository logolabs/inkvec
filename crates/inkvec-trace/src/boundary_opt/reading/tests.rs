//! Polygon and readings together against shapes whose area in every pixel is known.

use super::super::{settle, solve};
use crate::gradient::FillModel;
use crate::planar::{Edge, PlanarMap};
use inkvec_core::Point;

const SIDE: usize = 24;

/// The point a share `t` of the way from `p` to `q`.
fn between(p: Point, q: Point, t: f64) -> Point {
    Point::new(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t)
}

/// The area, px², that a polygon has in a pixel; positive if it goes round it counterclockwise
/// with `y` pointing up, as in [`super::Reading`].
fn share(polygon: &[Point], (x, y): (usize, usize)) -> f64 {
    let sides: [(f64, f64, f64); 4] = [
        (1.0, 0.0, x as f64 - 0.5),
        (-1.0, 0.0, -(x as f64) - 0.5),
        (0.0, 1.0, y as f64 - 0.5),
        (0.0, -1.0, -(y as f64) - 0.5),
    ];
    let mut left = polygon.to_vec();
    for (a, b, c) in sides {
        let inside = |p: Point| a * p.x + b * p.y - c;
        let mut kept = Vec::new();
        for (i, &p) in left.iter().enumerate() {
            let q = left[(i + 1) % left.len()];
            let (u, v) = (inside(p), inside(q));
            if u >= 0.0 {
                kept.push(p);
            }
            if (u >= 0.0) != (v >= 0.0) {
                kept.push(between(p, q, u / (u - v)));
            }
        }
        left = kept;
    }
    let next = |i: usize| left[(i + 1) % left.len()];
    let twice: f64 = left
        .iter()
        .enumerate()
        .map(|(i, p)| p.x * next(i).y - next(i).x * p.y)
        .sum();
    0.5 * twice
}

/// Black shapes on white, each to the left of its outline (which is clockwise with `y` pointing
/// up), read from their picture: for every pixel what the shapes have in it, what the polygons and
/// the readings have, and their doubt.
fn read_back(shapes: &[Vec<Point>], start: &[Vec<Point>]) -> Vec<((usize, usize), [f64; 3])> {
    let all = || (0..SIDE * SIDE).map(|p| (p % SIDE, p / SIDE));
    let true_share = |p| -shapes.iter().map(|s| share(s, p)).sum::<f64>();
    let rgb: Vec<[f32; 3]> = all()
        .map(|p| [((255.0 * (1.0 - true_share(p))).round() / 255.0) as f32; 3])
        .collect();
    let edge = |points: Vec<Point>, left: u16, right: u16| Edge {
        sigma: vec![0.05; points.len()],
        points,
        left,
        right,
        start_node: 0,
        end_node: 0,
        closed: true,
        lambda_scale: 1.0,
    };
    let mut edges: Vec<Edge> = start.iter().map(|s| edge(s.clone(), 1, 0)).collect();
    // The picture's frame.
    let (a, b) = (-0.5, SIDE as f64 - 0.5);
    let frame = [(a, a), (a, b), (b, b), (b, a)].map(|(x, y)| Point::new(x, y));
    edges.push(edge(dense(&frame), 0, u16::MAX));
    let mut map = PlanarMap {
        edges,
        width: SIDE,
        height: SIDE,
        n_labels: 2,
    };
    let faces = [1.0, 0.0].map(|c| FillModel::Flat([c; 3]));
    let mut report = solve(&mut map, &rgb, &faces, None, None, None, true);
    let solved = settle(&mut map, report.as_mut(), (&rgb, &faces, None), None);
    all()
        .map(|p| {
            let (mut read, mut doubt) = (0.0, 0.0);
            for s in &solved[..start.len()] {
                read -= share(&s.points, p);
                let here = |r: &&super::Reading| r.pixel == (p.0 as i64, p.1 as i64);
                for r in s.readings.iter().filter(here) {
                    read -= r.area;
                    doubt += r.doubt * r.doubt;
                }
            }
            (p, [true_share(p), read, f64::sqrt(doubt)])
        })
        .collect()
}

/// A polygon with a point every pixel or so.
fn dense(corners: &[Point]) -> Vec<Point> {
    let n = corners.len();
    let side = |i: usize| {
        let (p, q) = (corners[i], corners[(i + 1) % n]);
        let k = p.dist(q).ceil().max(1.0) as usize;
        (0..k).map(move |j| between(p, q, j as f64 / k as f64))
    };
    (0..n).flat_map(side).collect()
}

/// The outline found first ends where a tip is half a pixel wide, and the solve moves it by a
/// pixel at most. What the tip has beyond that is in a pixel the outline does not run through, and
/// comes out with the readings: polygon and readings together have the area of every pixel.
#[test]
fn a_tip_is_read_to_its_end() {
    for degrees in [20.0f64, 30.0, 60.0] {
        for turn in [0.0f64, 0.4, 2.0, 3.3, 5.1] {
            let half = 0.5 * degrees.to_radians();
            // From a tip near the picture's edge into its middle.
            let from = |p: Point, angle: f64, far: f64| {
                Point::new(p.x + angle.cos() * far, p.y + angle.sin() * far)
            };
            let tip = from(Point::new(11.6, 11.7), turn, -8.0);
            let side = |far: f64| [half, -half].map(|a| from(tip, turn + a, far));
            let wedge = [tip, side(15.0)[0], side(15.0)[1]];
            // Cut off where it is half a pixel wide, and half a pixel off to one side.
            let cut = side(0.25 / half.sin());
            let blunt = [cut[1], cut[0], wedge[1], wedge[2]].map(|p| from(p, -0.9, 0.5));
            for (p, [really, read, doubt]) in read_back(&[wedge.to_vec()], &[dense(&blunt)]) {
                assert!(
                    (read - really).abs() < 0.01 && doubt < 0.03,
                    "{degrees}° turned {turn}: pixel {p:?} has {really}, read {read} ± {doubt}"
                );
            }
        }
    }
}

/// Between two shades of one shading the outline may be a pixel off; at an edge that can be seen it
/// may not.
#[test]
fn only_a_seam_is_doubted() {
    let levels = |d: f64| super::seam(&[d / 255.0, d / 255.0, d / 255.0, 0.0]);
    assert_eq!((levels(0.0), levels(8.0)), (1.0, 1.0));
    assert!((levels(16.0).sqrt() - 0.25).abs() < 1e-12);
    assert!(levels(100.0).sqrt() < 0.007);
}
