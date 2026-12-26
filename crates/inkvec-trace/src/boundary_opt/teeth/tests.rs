use super::*;
use crate::planar::Edge;

/// A line of `n` points at 45 degrees, a pixel apart, each off it by `off(k)` px.
fn line(n: usize, off: impl Fn(usize) -> f64) -> Vec<Point> {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let at = |k: usize| {
        let (s, d) = (k as f64, off(k));
        Point::new(10.0 + h * (s - d), 10.0 + h * (s + d))
    };
    (0..n).map(at).collect()
}

/// How far the points `ks` of `line` are from the straight line it was made around.
fn off_line(line: &[Point], ks: impl Iterator<Item = usize>) -> f64 {
    let d = |p: Point| ((p.y - p.x) * std::f64::consts::FRAC_1_SQRT_2).abs();
    ks.map(|k| d(line[k])).fold(0.0, f64::max)
}

/// A map of one boundary through `points`, its unknowns, and a solve that left them there.
fn solved(points: &[Point], closed: bool) -> (PlanarMap, Vars, Vec<Point>) {
    let edge = Edge {
        points: points.to_vec(),
        sigma: vec![0.05; points.len()],
        left: 0,
        right: 1,
        start_node: 0,
        end_node: if closed { 0 } else { 1 },
        closed,
        lambda_scale: 1.0,
    };
    let map = PlanarMap {
        edges: vec![edge],
        width: 40,
        height: 40,
        n_labels: 2,
    };
    let vars = super::super::build_vars(&map);
    let pos = vars.start.clone();
    (map, vars, pos)
}

#[test]
fn a_tooth_to_a_point_becomes_the_line_down_the_middle() {
    let teeth = line(20, |k| {
        if (4..16).contains(&k) {
            0.7 * (1 - 2 * (k as i32 % 2)) as f64
        } else {
            0.0
        }
    });
    let (mut map, vars, mut pos) = solved(&teeth, false);
    assert!(take_out(&mut map, &vars, &mut pos) >= 10);
    assert!(off_line(&pos, 5..15) < 1e-9, "{pos:?}");
    // What the solve made up is what it did not know.
    let sigma = &map.edges[0].sigma;
    assert!((5..15).all(|k| (sigma[k] - 0.7).abs() < 1e-9), "{sigma:?}");
    assert!(sigma[..3].iter().all(|&s| s == 0.05), "{sigma:?}");
}

/// Where a point falls on the side of a tooth, the teeth go on after it.
#[test]
fn a_run_goes_on_over_a_point_on_the_side_of_a_tooth() {
    let off = [
        0.7, -0.7, 0.7, -0.7, 0.7, 0.0, -0.7, 0.7, -0.7, 0.0, 0.7, -0.7,
    ];
    let teeth = line(24, |k| off.get(k.wrapping_sub(6)).copied().unwrap_or(0.0));
    let (mut map, vars, mut pos) = solved(&teeth, false);
    assert!(take_out(&mut map, &vars, &mut pos) >= 12);
    assert!(off_line(&pos, 0..24) < 0.18, "{pos:?}");
}

/// Shapes that points a pixel apart can show, however sharp, stay where they are to the bit.
#[test]
fn detail_that_can_be_measured_is_kept() {
    let saw = line(24, |k| [0.7, -0.7, 0.0][k % 3]);
    let scallops = line(24, |k| [0.0, 0.7, 0.7, 0.0, -0.3][k % 5]);
    let notch = line(20, |k| if k == 9 { -1.2 } else { 0.0 });
    let gentle = line(20, |k| 0.2 * (1 - 2 * (k as i32 % 2)) as f64);
    let steps = |k: usize| {
        let (stair, part) = (2 * (k / 4), k % 4);
        Point::new(
            (stair + part.min(2)) as f64,
            (stair + part.max(2) - 2) as f64,
        )
    };
    for shape in [saw, scallops, notch, gentle, (0..20).map(steps).collect()] {
        let (mut map, vars, mut pos) = solved(&shape, false);
        assert_eq!(take_out(&mut map, &vars, &mut pos), 0, "{shape:?}");
        assert_eq!(pos, shape);
    }
}

/// A star a few pixels across turns back at every point too, and is a shape.
#[test]
fn a_small_star_is_kept_and_a_long_outline_is_not() {
    let star = |n: usize, r: f64, tooth: f64| -> Vec<Point> {
        let at = |k: usize| {
            let t = std::f64::consts::TAU * k as f64 / n as f64;
            let r = if k % 2 == 0 { r + tooth } else { r - tooth };
            Point::new(20.0 + r * t.cos(), 20.0 + r * t.sin())
        };
        (0..n).map(at).collect()
    };
    let (mut map, vars, mut pos) = solved(&star(10, 2.0, 0.9), true);
    assert_eq!(take_out(&mut map, &vars, &mut pos), 0);
    let ragged = star(64, 10.0, 0.7);
    let (mut map, vars, mut pos) = solved(&ragged, true);
    assert_eq!(take_out(&mut map, &vars, &mut pos), 64);
    let centre = Point::new(20.0, 20.0);
    assert!(pos.iter().all(|p| (p.dist(centre) - 10.0).abs() < 0.05));
}
