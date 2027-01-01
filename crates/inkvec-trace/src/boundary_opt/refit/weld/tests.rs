use super::*;
use crate::planar::build;

const SIDE: usize = 30;

/// The map of a picture of four faces, and a line from pixel to pixel along each boundary.
fn drawn(face: impl Fn(usize, usize) -> u16) -> (PlanarMap, Vec<FittedPath>) {
    let labels: Vec<u16> = (0..SIDE * SIDE).map(|p| face(p % SIDE, p / SIDE)).collect();
    let map = build(&labels, SIDE, SIDE, 4);
    let along = |e: &Edge| FittedPath {
        start: e.points[0],
        segments: e.points[1..].iter().map(|&q| Segment::Line(q)).collect(),
        closed: e.closed,
    };
    let fitted = map.edges.iter().map(along).collect();
    (map, fitted)
}

fn welds(face: impl Fn(usize, usize) -> u16) -> (usize, PlanarMap, Vec<FittedPath>) {
    let (mut map, mut fitted) = drawn(face);
    let prims = vec![None; fitted.len()];
    let done = weld(&mut map, &mut fitted, &prims, |_| true);
    let n = done.count();
    done.settle(&mut fitted);
    (n, map, fitted)
}

/// Four tiles, the side between the left two a pixel above the one between the right two, as a
/// slanting line through the corner has it.
#[test]
fn four_tiles_meet_in_one_point() {
    let (n, map, fitted) = welds(|x, y| match (x < 15, y < if x < 15 { 14 } else { 15 }) {
        (true, true) => 0,
        (false, true) => 1,
        (true, false) => 2,
        (false, false) => 3,
    });
    assert_eq!(n, 1);
    let corner = Point::new(14.5, 14.0);
    let mut ending = Vec::new();
    for (e, p) in map.edges.iter().zip(&fitted) {
        let ends = [(e.start_node, p.start), (e.end_node, vertex(p))];
        if !p.segments.is_empty() {
            ending.extend(ends.into_iter().filter(|(_, at)| at.dist(corner) < 1e-9));
        }
    }
    assert_eq!(ending.len(), 4);
    assert!(ending.iter().all(|(node, _)| *node == ending[0].0));
}

/// A line a pixel wide that ends at a shape: as far as the junctions go it is the same, but its
/// end is not to be closed.
#[test]
fn the_end_of_a_thin_line_stays_open() {
    let (n, map, fitted) = welds(|x, y| match (x < 15, y) {
        (false, _) => 3,
        (true, 14) => 2,
        (true, y) => u16::from(y > 14),
    });
    assert_eq!(n, 0);
    let (before, paths) = drawn(|x, y| match (x < 15, y) {
        (false, _) => 3,
        (true, 14) => 2,
        (true, y) => u16::from(y > 14),
    });
    assert_eq!(map.edges.len(), before.edges.len());
    assert_eq!(format!("{fitted:?}"), format!("{paths:?}"));
}
