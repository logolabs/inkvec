//! The points and their doubts against outlines whose true place is known.

use super::super::{solve, Report};
use super::*;
use crate::gradient::FillModel;

const SIDE: usize = 24;
const CENTRE: Point = Point { x: 11.3, y: 11.6 };
const RADIUS: f64 = 7.0;

/// A shape: its signed distance, px, negative inside; and the length of its outline, px.
type Shape = (fn(Point) -> f64, u32);

const DISC: Shape = (|p| p.dist(CENTRE) - RADIUS, 44);

/// A box of 18 px, its sides on the borders of pixels and its corners rounded by 3 px.
const TILE: Shape = (
    |p| {
        let (x, y) = ((p.x - 11.5).abs() - 6.0, (p.y - 11.5).abs() - 6.0);
        x.max(0.0).hypot(y.max(0.0)) + x.max(y).min(0.0) - 3.0
    },
    67,
);

/// The shape in colour `ink` on `ground`, every pixel the mean of `n × n` places in it.
fn picture(shape: Shape, n: usize, ground: f64, ink: f64) -> Vec<[f32; 3]> {
    let place = |i: usize, p: usize| p as f64 - 0.5 + (i as f64 + 0.5) / n as f64;
    let share = |p: usize| {
        let at = |i: usize| Point::new(place(i % n, p % SIDE), place(i / n, p / SIDE));
        (0..n * n).filter(|&i| shape.0(at(i)) < 0.0).count() as f64 / (n * n) as f64
    };
    (0..SIDE * SIDE)
        .map(|p| [(ground + (ink - ground) * share(p)) as f32; 3])
        .collect()
}

/// Round every channel to one of 256 levels, after adding up to `noise` of them either way.
fn stored(rgb: &[[f32; 3]], noise: f64) -> Vec<[f32; 3]> {
    let mut seed = 7u64;
    let mut any = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) as f64 / f64::from(1u32 << 31) * 2.0 - 1.0
    };
    (rgb.iter())
        .map(|p| {
            let n = any() * noise;
            p.map(|c| ((f64::from(c) * 255.0 + n).round().clamp(0.0, 255.0) / 255.0) as f32)
        })
        .collect()
}

/// The shape's outline, measured a quarter of a pixel off once a pixel and solved against `rgb`.
fn solved(shape: Shape, rgb: &[[f32; 3]], ground: f64, ink: f64) -> (PlanarMap, Report) {
    let n = shape.1;
    let points = (0..n)
        .map(|i| {
            // The shape lies to the left of the walk: y points down.
            let a = -std::f64::consts::TAU * f64::from(i) / f64::from(n);
            let at = |r: f64| Point::new(CENTRE.x + r * a.cos(), CENTRE.y + r * a.sin());
            let (mut r, mut step) = (0.0, SIDE as f64 / 2.0);
            while step > 1e-9 {
                if shape.0(at(r + step)) < 0.25 {
                    r += step;
                }
                step *= 0.5;
            }
            at(r)
        })
        .collect();
    let mut map = PlanarMap {
        edges: vec![Edge {
            points,
            sigma: vec![0.05; n as usize],
            left: 1,
            right: 0,
            start_node: 0,
            end_node: 0,
            closed: true,
            lambda_scale: 1.0,
        }],
        width: SIDE,
        height: SIDE,
        n_labels: 2,
    };
    let faces = [ground, ink].map(|c| FillModel::Flat([c as f32; 3]));
    let report = solve(&mut map, rgb, &faces, None, None, None, true).expect("the solve gains");
    (map, report)
}

/// How far each point lies outside the shape, px.
fn outside(shape: Shape, map: &PlanarMap) -> Vec<f64> {
    map.edges[0].points.iter().map(|&p| shape.0(p)).collect()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn rms(v: &[f64]) -> f64 {
    mean(&v.iter().map(|x| x * x).collect::<Vec<_>>()).sqrt()
}

/// Solve and settle: how far off each point really is, and how far it says it may be.
fn settled(shape: Shape, rgb: &[[f32; 3]], ground: f64, ink: f64) -> (Vec<f64>, Vec<f64>) {
    let (mut map, report) = solved(shape, rgb, ground, ink);
    let seen = report.seen.as_ref().expect("asked to look");
    let scatter = jitter(&map, seen);
    settle(&mut map, seen, scatter);
    (outside(shape, &map), map.edges[0].sigma.clone())
}

/// A picture as good as exact: 48 × 48 places a pixel.
fn exact(shape: Shape, ground: f64, ink: f64) -> Vec<[f32; 3]> {
    picture(shape, 48, ground, ink)
}

#[test]
fn a_solved_disc_is_too_large_until_the_overhang_is_taken_back() {
    let rgb = exact(DISC, 1.0, 0.0);
    let was = mean(&outside(DISC, &solved(DISC, &rgb, 1.0, 0.0).0));
    let now = mean(&settled(DISC, &rgb, 1.0, 0.0).0);
    // 44 sides of one pixel on a radius of 7: a twelfth of 1/7 of a pixel.
    assert!((was - 1.0 / 84.0).abs() < 0.002, "overhang {was}");
    assert!(now.abs() < was / 6.0, "{was} -> {now}");
}

#[test]
fn the_overhang_of_a_parabola_goes_and_a_corner_stays() {
    let open = |points: Vec<Point>| Edge {
        sigma: vec![0.05; points.len()],
        points,
        left: 0,
        right: 1,
        start_node: 0,
        end_node: 1,
        closed: false,
        lambda_scale: 1.0,
    };
    // Heights of the polygon with the column means of x²/20: a twelfth of the bend too low.
    let f = |x: f64| x * x / 20.0;
    let low = |k: i32| Point::new(f64::from(k), f(f64::from(k)) - 0.1 / 12.0);
    let bent = open((-6..=6).map(low).collect());
    for p in &without_overhang(&bent)[2..11] {
        let off = p.y - f(p.x);
        assert!(off.abs() < 0.1 / 12.0 / 8.0, "at {}: {off}", p.x);
    }
    // A right angle whose tip is a vertex.
    let tip = |k: i32| {
        let k = f64::from(k);
        Point::new(k.min(0.0), k.max(0.0))
    };
    let corner = open((-6..=6).map(tip).collect());
    assert_eq!(without_overhang(&corner), corner.points);
}

#[test]
fn the_doubt_follows_how_wrong_the_points_are() {
    // (colour of the disc on white, levels of noise)
    let mut last = 0.0;
    for (ink, noise) in [(0.0, 0.0), (0.0, 6.0), (0.75, 6.0)] {
        let rgb = stored(&exact(DISC, 1.0, ink), noise);
        let (off, doubt) = settled(DISC, &rgb, 1.0, ink);
        let (real, claimed) = (rms(&off), rms(&doubt));
        assert!(
            claimed > real && claimed < 4.0 * real.max(FLOOR / 3.0),
            "ink {ink}, noise {noise}: really {real}, claimed {claimed}"
        );
        assert!(claimed > last, "{claimed} after {last}");
        last = claimed;
    }
}

/// The sides of a tile lie on the pixel grid, so they come out exact however roughly the
/// picture was sampled. Its corners do not: here they are up to 0.12 px off, and claimed to be
/// good to 0.016 px while the sides vouched for them.
#[test]
fn straight_sides_do_not_vouch_for_a_rough_picture() {
    let (off, doubt) = settled(TILE, &picture(TILE, 2, 1.0, 0.0), 1.0, 0.0);
    let sides = off.iter().filter(|d| d.abs() < 0.01).count();
    assert!(2 * sides > off.len(), "{sides} of {}", off.len());
    let (real, claimed) = (rms(&off), rms(&doubt));
    assert!(claimed > real, "really {real}, claimed {claimed}");
}

#[test]
fn the_doubt_has_a_floor_and_a_ceiling() {
    let clean = settled(DISC, &exact(DISC, 1.0, 0.0), 1.0, 0.0).1;
    let floor = FLOOR..1.5 * FLOOR;
    assert!(clean.iter().all(|d| floor.contains(d)), "{clean:?}");
    // A larger picture leaves more open, but no more than renderers get wrong.
    assert_eq!(
        [64, 128, 256, 4096].map(least),
        [FLOOR, FLOOR, 2.0 * FLOOR, RENDERED]
    );
    // Four levels of contrast and three of noise.
    let ink = 1.0 - 4.0 / 255.0;
    let faint = settled(DISC, &stored(&exact(DISC, 1.0, ink), 3.0), 1.0, ink).1;
    assert!(faint.iter().all(|&d| d == CEILING), "{faint:?}");
}
