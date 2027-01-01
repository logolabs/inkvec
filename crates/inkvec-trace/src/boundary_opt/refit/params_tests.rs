//! The parameter layer against its own geometry: the drawing survives the change of
//! variables, and every derivative is the finite difference of the chain.

use super::*;
use crate::planar::Edge;

fn edge(closed: bool, nodes: (u32, u32), left: u16, right: u16) -> Edge {
    Edge {
        points: Vec::new(),
        sigma: Vec::new(),
        left,
        right,
        start_node: nodes.0,
        end_node: nodes.1,
        closed,
        lambda_scale: 1.0,
    }
}

fn pt(x: f64, y: f64) -> Point {
    Point::new(x, y)
}

fn arc(rx: f64, ry: f64, phi: f64, large_arc: bool, sweep: bool, end: Point) -> Segment {
    Segment::Arc {
        rx,
        ry,
        phi,
        large_arc,
        sweep,
        end,
    }
}

/// Paths and primitives with every kind of piece, join and handle.
pub(in super::super) fn zoo() -> (PlanarMap, Vec<FittedPath>, Vec<Option<PrimitiveFit>>) {
    use Segment::{Cubic, Line};
    let open = FittedPath {
        start: pt(4.0, 5.0),
        segments: vec![
            // Level, then a cubic leaving along it, a smooth join with two arms, one with
            // equal arms, a corner with a stuck handle, and a slanted line with a cubic
            // leaving along it.
            Line(pt(9.0, 5.0)),
            Cubic(pt(12.0, 5.0), pt(14.0, 6.0), pt(15.0, 9.0)),
            Cubic(pt(15.5, 10.5), pt(15.0, 14.0), pt(12.0, 15.0)),
            Cubic(pt(9.0, 16.0), pt(8.0, 14.0), pt(6.0, 14.0)),
            Cubic(pt(6.0, 14.0), pt(3.0, 17.0), pt(4.0, 20.0)),
            Line(pt(8.0, 23.0)),
            Cubic(pt(12.0, 26.0), pt(14.0, 20.0), pt(17.0, 21.0)),
            arc(6.0, 6.0, 0.0, false, true, pt(22.0, 23.0)),
            arc(5.0, 3.0, 0.4, true, false, pt(25.0, 21.0)),
        ],
        closed: false,
    };
    let ring = FittedPath {
        start: pt(30.0, 6.0),
        segments: vec![
            Line(pt(38.0, 6.0)),
            arc(3.0, 3.0, 0.0, false, true, pt(41.0, 9.0)),
            Line(pt(41.0, 14.0)),
            Cubic(pt(41.0, 18.0), pt(33.0, 19.0), pt(30.0, 6.0)),
        ],
        closed: true,
    };
    let circle = PrimitiveKind::Circle {
        c: pt(35.0, 30.0),
        r: 5.5,
    };
    let ellipse = PrimitiveKind::Ellipse {
        c: pt(12.0, 36.0),
        rx: 7.0,
        ry: 4.0,
        angle: 0.3,
    };
    let rect = PrimitiveKind::RoundRect {
        x: 24.0,
        y: 38.0,
        w: 14.0,
        h: 7.0,
        rx: 2.0,
    };
    let sharp = PrimitiveKind::RoundRect {
        x: 3.0,
        y: 42.5,
        w: 9.0,
        h: 3.0,
        rx: 0.0,
    };
    let mut fitted = vec![open, ring];
    let mut prims: Vec<Option<PrimitiveFit>> = vec![None, None];
    let mut edges = vec![edge(false, (1, 2), 1, 0), edge(true, (0, 0), 1, 0)];
    for (i, kind) in [circle, ellipse, rect, sharp].into_iter().enumerate() {
        fitted.push(primitive_outline(&kind, pt(0.0, 0.0), i % 2 == 0));
        prims.push(Some(PrimitiveFit {
            kind,
            chi2: 0.0,
            params: 3.0,
        }));
        edges.push(if i % 2 == 0 {
            edge(true, (0, 0), 1, 0)
        } else {
            edge(true, (0, 0), 0, 1)
        });
    }
    // Back round from the first path's end to its start, so that it bounds something.
    fitted.push(FittedPath {
        start: pt(25.0, 21.0),
        segments: vec![Line(pt(27.0, 2.5)), Line(pt(2.0, 2.0)), Line(pt(4.0, 5.0))],
        closed: false,
    });
    prims.push(None);
    edges.push(edge(false, (2, 1), 1, 0));
    let map = PlanarMap {
        edges,
        width: 48,
        height: 48,
        n_labels: 2,
    };
    (map, fitted, prims)
}

fn chain_at(p: &Params, k: usize, x: &[f64]) -> Vec<Point> {
    let (path, prim) = p.edge(k, x);
    let mut out = Vec::new();
    p.chain(k, &path, prim.as_ref(), &mut out);
    out
}

#[test]
fn the_drawing_survives_the_change_of_variables() {
    let (map, fitted, prims) = zoo();
    let p = Params::new(&map, &fitted, &prims);
    for k in 0..fitted.len() {
        let mut was = Vec::new();
        p.chain(k, &fitted[k], prims[k].as_ref(), &mut was);
        let is = chain_at(&p, k, &p.start);
        assert_eq!(was.len(), is.len());
        for (a, b) in was.iter().zip(&is) {
            assert!(a.dist(*b) < 1e-6, "edge {k}: {a:?} became {b:?}");
        }
        let (path, _) = p.edge(k, &p.start);
        assert_eq!(path.segments.len(), fitted[k].segments.len());
        assert_eq!(path.closed, fitted[k].closed);
    }
}

#[test]
fn every_derivative_is_the_difference_quotient() {
    let (map, fitted, prims) = zoo();
    let p = Params::new(&map, &fitted, &prims);
    // Away from the start, so that nothing holds only by a coincidence there.
    let mut x: Vec<f64> = p
        .start
        .iter()
        .enumerate()
        .map(|(i, v)| v + 0.05 * ((i * 37 % 11) as f64 / 11.0 - 0.5) / p.scale[i].max(1.0))
        .collect();
    for k in 0..fitted.len() {
        let (mut pos, mut rows, mut ends) = (Vec::new(), Vec::new(), Vec::new());
        p.linear(k, &x, &mut pos, &mut rows, &mut ends);
        let chain = chain_at(&p, k, &x);
        assert_eq!(pos.len(), chain.len());
        assert_eq!(pos.len(), ends.len());
        for (a, b) in pos.iter().zip(&chain) {
            assert!(a.dist(*b) < 1e-8, "edge {k}: {a:?} against {b:?}");
        }
        for &i in &p.of_edge[k] {
            let (i, h) = (i as usize, 1e-6);
            let keep = x[i];
            x[i] = keep + h;
            let up = chain_at(&p, k, &x);
            x[i] = keep - h;
            let down = chain_at(&p, k, &x);
            x[i] = keep;
            let mut from = 0usize;
            for (v, &to) in ends.iter().enumerate() {
                let row = &rows[from..to as usize];
                from = to as usize;
                let (dx, dy) = row
                    .iter()
                    .filter(|e| e.0 as usize == i)
                    .fold((0.0, 0.0), |s, e| (s.0 + e.1, s.1 + e.2));
                let (fx, fy) = (
                    (up[v].x - down[v].x) / (2.0 * h),
                    (up[v].y - down[v].y) / (2.0 * h),
                );
                assert!(
                    (dx - fx).abs() < 1e-5 && (dy - fy).abs() < 1e-5,
                    "edge {k} vertex {v} unknown {i}: ({dx}, {dy}) against ({fx}, {fy})"
                );
            }
        }
    }
}

#[test]
fn what_the_fit_decided_cannot_be_broken() {
    let (map, fitted, prims) = zoo();
    let p = Params::new(&map, &fitted, &prims);
    let x: Vec<f64> = p
        .start
        .iter()
        .enumerate()
        .map(|(i, v)| v + 0.4 * ((i * 29 % 13) as f64 / 13.0 - 0.5) / p.scale[i].max(1.0))
        .collect();
    let (path, _) = p.edge(0, &x);
    let end = |i: usize| path.segments[i].end();
    let handle = |i: usize| match path.segments[i] {
        Segment::Cubic(a, b, _) => (a, b),
        _ => panic!("segment {i} is not a cubic"),
    };
    // The level line is level and the cubic leaves it along it.
    assert_eq!(path.start.y, end(0).y);
    assert_eq!(handle(1).0.y, end(0).y);
    let straight = |a: Point, b: Point, c: Point| (b - a).cross(c - b).abs() < 1e-9;
    // The joins with one tangent keep one, and the equal arms stay equal.
    assert!(straight(handle(1).1, end(1), handle(2).0));
    assert!(straight(handle(2).1, end(2), handle(3).0));
    let (a, b) = (handle(2).1.dist(end(2)), handle(3).0.dist(end(2)));
    assert!((a - b).abs() < 1e-12, "arms {a} and {b}");
    // The stuck handle stays stuck; the slanted line's cubic follows the line.
    assert_eq!(handle(4).0, end(3));
    assert!(straight(end(4), end(5), handle(6).0));
}

#[test]
fn a_leg_is_priced_by_its_own_length() {
    let (map, fitted, prims) = zoo();
    let p = Params::new(&map, &fitted, &prims);
    let mut x: Vec<f64> = p
        .start
        .iter()
        .enumerate()
        .map(|(i, v)| v + 0.1 * ((i * 41 % 13) as f64 / 13.0 - 0.5) / p.scale[i].max(1.0))
        .collect();
    // Three legs a cubic (two where a handle is stuck), one a line or an arc.
    assert_eq!(p.legs.iter().filter(|l| l.edge == 1).count(), 6);
    let mut row = Vec::new();
    for &l in &p.legs {
        let still = p.leg_change(l, &p.start);
        assert!(
            still.norm() < 1e-9,
            "{l:?} has changed at the start: {still:?}"
        );
        p.leg_row(l, &x, &mut row);
        for i in 0..x.len() {
            let h = 1e-6;
            let keep = x[i];
            x[i] = keep + h;
            let up = p.leg_change(l, &x);
            x[i] = keep - h;
            let down = p.leg_change(l, &x);
            x[i] = keep;
            let (dx, dy) = row
                .iter()
                .filter(|e| e.0 as usize == i)
                .fold((0.0, 0.0), |s, e| (s.0 + e.1, s.1 + e.2));
            let (fx, fy) = ((up.x - down.x) / (2.0 * h), (up.y - down.y) / (2.0 * h));
            assert!(
                (dx - fx).abs() < 1e-5 && (dy - fy).abs() < 1e-5,
                "{l:?} unknown {i}: ({dx}, {dy}) against ({fx}, {fy})"
            );
        }
    }
}
