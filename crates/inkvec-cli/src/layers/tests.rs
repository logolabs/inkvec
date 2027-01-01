//! The stage on hand-built faces: what it completes, and what it must refuse.

use super::*;

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y)
}

/// A closed polygon as one fitted edge of lines.
fn polygon(pts: &[(f64, f64)]) -> FittedPath {
    let mut segs: Vec<Segment> = pts[1..]
        .iter()
        .map(|&(x, y)| Segment::Line(p(x, y)))
        .collect();
    segs.push(Segment::Line(p(pts[0].0, pts[0].1)));
    FittedPath {
        start: p(pts[0].0, pts[0].1),
        segments: segs,
        closed: true,
    }
}

/// Runs the stage on faces given as one polygon each, painted in the given ranks.
fn run(
    faces: &[Vec<(f64, f64)>],
    rank: &[Option<usize>],
    candidate: &[bool],
    strokes: &[StrokeShape],
) -> HashMap<usize, Completion> {
    let faces: Vec<Vec<FittedPath>> = faces.iter().map(|f| vec![polygon(f)]).collect();
    run_edges(&faces, rank, candidate, strokes)
}

/// [`run`] on faces given as the edges of one ring each.
fn run_edges(
    faces: &[Vec<FittedPath>],
    rank: &[Option<usize>],
    candidate: &[bool],
    strokes: &[StrokeShape],
) -> HashMap<usize, Completion> {
    let painted: Vec<bool> = rank.iter().map(Option::is_some).collect();
    on_stage(faces, &painted, candidate, strokes, |stage| {
        complete_report(stage, rank).0
    })
}

/// The stage of such faces, handed to `ask`.
fn on_stage<R>(
    faces: &[Vec<FittedPath>],
    painted: &[bool],
    candidate: &[bool],
    strokes: &[StrokeShape],
    ask: impl FnOnce(&Stage) -> R,
) -> R {
    let fitted: Vec<FittedPath> = faces.concat();
    let mut edges = 0..fitted.len();
    let order: Vec<FaceRings> = (faces.iter())
        .map(|f| vec![edges.by_ref().take(f.len()).map(|e| (e, false)).collect()])
        .collect();
    let prims = vec![None; fitted.len()];
    let outer = vec![vec![0usize]; faces.len()];
    let holes = vec![Vec::new(); faces.len()];
    let covers = vec![true; faces.len()];
    let decimals = 2;
    let written = |f: usize, _: &Overrides| -> f64 {
        let mut d = String::new();
        crate::pathdata::fmt_ring(&order[f][0], &fitted, decimals, &mut d);
        gate_count(&d)
    };
    let inp = Input {
        order: &order,
        fitted: &fitted,
        prims: &prims,
        outer: &outer,
        holes: &holes,
        painted,
        covers: &covers,
        candidate,
        written: &written,
        lap: &|_, _| Overrides::new(),
        strokes,
        stroke_faces: &[],
        // The faces' own box stands for the image's frame.
        canvas: fitted.iter().fold(None, |b, e| {
            let shape = shape::flatten_path(e);
            shape.iter().fold(b, |b, &Point { x, y }| {
                let (x0, y0, x1, y1) = b.unwrap_or((x, y, x, y));
                Some((x0.min(x), y0.min(y), x1.max(x), y1.max(y)))
            })
        }),
        decimals,
    };
    ask(&Stage::new(&inp))
}

#[test]
fn an_l_under_the_square_in_its_corner_completes_to_the_whole_square() {
    // Face 0 shows an L; face 1, the square in its top-right corner, is painted over it.
    let l = vec![
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 10.0),
        (20.0, 10.0),
        (20.0, 20.0),
        (0.0, 20.0),
    ];
    let corner = vec![(10.0, 0.0), (20.0, 0.0), (20.0, 10.0), (10.0, 10.0)];
    // Both on a page larger than they are, painted first.
    let page = vec![(-20.0, -20.0), (40.0, -20.0), (40.0, 40.0), (-20.0, 40.0)];
    let got = run(
        &[l.clone(), corner.clone(), page],
        &[Some(1), Some(2), Some(0)],
        &[true, false, false],
        &[],
    );
    let c = got.get(&0).expect("the L is completed");
    assert!(c.after < c.before, "{c:?}");
    assert!(c.after <= 6.0, "a square writes six numbers: {c:?}");
    // Alone, the two fill the canvas: completed to the square, the L would become the page.
    let alone = run(&[l, corner], &[Some(0), Some(1)], &[true, false], &[]);
    assert!(alone.is_empty(), "{alone:?}");
}

#[test]
fn nothing_painted_over_a_face_leaves_it_alone() {
    let a = vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
    let b = vec![(20.0, 0.0), (30.0, 0.0), (30.0, 10.0), (20.0, 10.0)];
    let got = run(&[a, b], &[Some(0), Some(1)], &[true, true], &[]);
    assert!(got.is_empty(), "{got:?}");
}

#[test]
fn a_face_painted_over_a_lower_one_cannot_reach_into_it() {
    // Face 1 (upper) is the L; face 0 (lower) the corner square. The L may not grow into
    // the square, which is painted beneath it, and nothing is painted over the L.
    let l = vec![
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 10.0),
        (20.0, 10.0),
        (20.0, 20.0),
        (0.0, 20.0),
    ];
    let corner = vec![(10.0, 0.0), (20.0, 0.0), (20.0, 10.0), (10.0, 10.0)];
    let got = run(&[corner, l], &[Some(0), Some(1)], &[false, true], &[]);
    assert!(got.is_empty(), "{got:?}");
}

#[test]
fn a_face_under_a_stroke_reaches_under_it() {
    // A square whose right side is a staircase under a thick vertical stroke: completed
    // to a square that runs under the stroke.
    let stairs = vec![
        (0.0, 0.0),
        (20.0, 0.0),
        (20.5, 2.0),
        (19.5, 4.0),
        (20.5, 6.0),
        (19.5, 8.0),
        (20.0, 10.0),
        (20.0, 20.0),
        (0.0, 20.0),
    ];
    let stroke = StrokeShape {
        lines: vec![FittedPath {
            start: p(20.0, -2.0),
            segments: vec![Segment::Line(p(20.0, 22.0))],
            closed: false,
        }],
        prims: Vec::new(),
        width: 4.0,
        cap: EndCap::Butt,
        join: JoinKind::Round,
    };
    let got = run(&[stairs], &[Some(0)], &[true], &[stroke]);
    let c = got.get(&0).expect("completed under the stroke");
    assert!(c.after < c.before, "{c:?}");
}

#[test]
fn the_check_refuses_a_shape_that_loses_what_the_face_shows() {
    let v = Region::from_polygons(
        &[vec![p(0.0, 0.0), p(10.0, 0.0), p(10.0, 10.0), p(0.0, 10.0)]],
        Rule::EvenOdd,
    );
    let small = Region::from_polygons(
        &[vec![p(0.0, 0.0), p(9.0, 0.0), p(9.0, 10.0), p(0.0, 10.0)]],
        Rule::EvenOdd,
    );
    let big = Region::from_polygons(
        &[vec![
            p(-1.0, -1.0),
            p(11.0, -1.0),
            p(11.0, 11.0),
            p(-1.0, 11.0),
        ]],
        Rule::EvenOdd,
    );
    assert!(!check::certify_completion(&v, &small, &big));
    assert!(check::certify_completion(&v, &v, &big));
    assert!(!check::certify_completion(&v, &big, &v));
}

#[test]
fn a_corner_a_blur_cut_off_under_the_cover_is_restored() {
    // Face 1, a frame's left bar and arms, is painted over face 0, a triangle whose acute
    // corners sit in the frame's inner corners. A blur took the tips: the fit wrote each as a
    // chamfer along the frame's inner edge. Under the frame nobody sees the tips, so the
    // completion extends the triangle's sides to meet again.
    let tri = vec![
        (31.0, 11.0),
        (1.6, 1.2),
        (0.5, 0.9),
        (0.5, 21.1),
        (1.6, 20.8),
    ];
    let frame = vec![
        (-4.0, -4.0),
        (40.0, -4.0),
        (40.0, 1.0),
        (1.0, 1.0),
        (1.0, 21.0),
        (40.0, 21.0),
        (40.0, 25.0),
        (-4.0, 25.0),
    ];
    let got = run(&[tri, frame], &[Some(0), Some(1)], &[true, false], &[]);
    let c = got.get(&0).expect("the triangle is completed");
    assert!(c.after <= 4.0, "a triangle writes four numbers: {c:?}");
}

#[test]
fn a_run_nothing_can_replace_does_not_cost_the_face_the_others() {
    // A square with a notch in its right side, under one shape, and a bottom that bulges
    // under a thin crescent: a line leaves the bulge or the crescent, and an arc is not moved.
    let line = |x: f64, y: f64| Segment::Line(p(x, y));
    let arc = |r: f64, sweep: bool, x: f64, y: f64| Segment::Arc {
        rx: r,
        ry: r,
        phi: 0.0,
        large_arc: false,
        sweep,
        end: p(x, y),
    };
    let edge = |x: f64, y: f64, segments: Vec<Segment>| FittedPath {
        start: p(x, y),
        segments,
        closed: false,
    };
    let dent = [(30.0, 14.0), (31.0, 20.0), (29.0, 25.0), (40.0, 30.0)];
    let square = vec![
        edge(
            0.0,
            40.0,
            vec![line(0.0, 0.0), line(40.0, 0.0), line(40.0, 10.0)],
        ),
        edge(40.0, 10.0, dent.iter().map(|&(x, y)| line(x, y)).collect()),
        edge(40.0, 30.0, vec![line(40.0, 40.0)]),
        edge(40.0, 40.0, vec![arc(25.0, true, 0.0, 40.0)]),
    ];
    let notch = [&[(40.0, 10.0)], &dent[..]].concat();
    let below = vec![
        edge(0.0, 40.0, vec![arc(25.0, false, 40.0, 40.0)]),
        edge(40.0, 40.0, vec![arc(23.0, true, 0.0, 40.0)]),
    ];
    let page = polygon(&[(-20.0, -20.0), (80.0, -20.0), (80.0, 80.0), (-20.0, 80.0)]);
    let got = run_edges(
        &[square, vec![polygon(&notch)], below, vec![page]],
        &[Some(1), Some(2), Some(3), Some(0)],
        &[true, false, false, false],
        &[],
    );
    let c = got.get(&0).expect("the notch is filled");
    assert!(c.after <= c.before - 6.0, "three corners fewer: {c:?}");
}

#[test]
fn a_smaller_shape_goes_under_a_larger_one_when_it_is_whole_there() {
    // A square, and a strip along two of its sides: larger first, the strip is an L on the
    // square. Behind it, the strip is a larger square, in two corners fewer.
    let square = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)];
    let strip = [
        (40.0, 0.0),
        (48.0, 0.0),
        (48.0, 48.0),
        (0.0, 48.0),
        (0.0, 40.0),
        (40.0, 40.0),
    ];
    let page = [(-20.0, -20.0), (80.0, -20.0), (80.0, 80.0), (-20.0, 80.0)];
    let faces = [&square[..], &strip, &page].map(|f| vec![polygon(f)]);
    let candidate = [true, true, false];
    let lists = vec![vec![], vec![], vec![vec![0], vec![1]], vec![vec![2]]];
    let settled = |ground: usize| {
        on_stage(&faces, &[true; 3], &candidate, &[], |stage| {
            assert!(stage.holds_a_corner(2) && !stage.holds_a_corner(0));
            let mut tree = order::Tree {
                lists: lists.clone(),
                ground: (0..3).map(|f| f == ground).collect(),
            };
            let cost = |f: usize, above: &[usize]| stage.drawn(f, above).cost;
            order::settle(&mut tree, &stage.around, &cost);
            (
                tree.lists[2].concat(),
                complete_report(stage, &tree.ranks()).0,
            )
        })
    };
    let (order, done) = settled(2);
    assert_eq!(order, [1, 0]);
    assert!(done[&1].after <= done[&1].before - 4.0, "{:?}", done[&1]);
    // Were the square ground, nothing would go under it.
    assert_eq!(settled(0).0, [0, 1]);
}
