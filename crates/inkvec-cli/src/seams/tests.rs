//! Tests of the underlap.

use super::*;
use crate::rings::point_in_ring;

fn line_path(a: Point, b: Point) -> FittedPath {
    FittedPath {
        start: a,
        segments: vec![Segment::Line(b)],
        closed: false,
    }
}

/// Two 40-pixel-tall rectangles side by side, the lower one on the left: its shared
/// edge moves right, into the upper one, tapering in from the two junctions.
#[test]
fn a_long_shared_edge_moves_into_the_upper_face_and_tapers_to_its_ends() {
    // The left face walks its ring counter-clockwise in y-up terms, so the shared edge
    // x = 4 runs upward from (4,0) to (4,40) with the face on its left.
    let shared = line_path(Point::new(4.0, 0.0), Point::new(4.0, 40.0));
    let inside_u = |q: Point| q.x > 4.0 && q.x < 8.0 && q.y > 0.0 && q.y < 40.0;
    let inside_v = |q: Point| q.x > 0.0 && q.x < 4.0 && q.y > 0.0 && q.y < 40.0;
    let moved = displace_run(&[shared], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
    let ends: Vec<Point> = moved[0].segments.iter().map(|s| s.end()).collect();
    assert_eq!(moved[0].start, Point::new(4.0, 0.0));
    assert_eq!(ends.len(), 3, "{ends:?}");
    assert!(ends[0].dist(Point::new(4.5, 6.0)) < 1e-9, "{ends:?}");
    assert!(ends[1].dist(Point::new(4.5, 34.0)) < 1e-9, "{ends:?}");
    assert!(ends[2].dist(Point::new(4.0, 40.0)) < 1e-9, "{ends:?}");
}

/// A shape inside its own outline shares its whole ring with one face, so there is no junction
/// where a run could begin, and it was left out: the page showed all round it
/// (`openmoji/1F49B`). It moves all round, the vertex where it begins too, and a rectangle
/// written as one grows by the same.
#[test]
fn a_shape_reaches_under_the_outline_all_round_it() {
    let at = |x: f64, y: f64| Point::new(x, y);
    let square = |lo: f64, hi: f64| FittedPath {
        start: at(lo, lo),
        segments: [at(hi, lo), at(hi, hi), at(lo, hi), at(lo, lo)]
            .map(Segment::Line)
            .to_vec(),
        closed: true,
    };
    let fitted = [square(10.0, 30.0), square(6.0, 34.0)];
    let order: Vec<FaceRings> = vec![
        vec![vec![(0, false)]],
        vec![vec![(1, false)], vec![(0, true)]],
    ];
    let pts: Vec<Vec<Vec<Point>>> = (order.iter())
        .map(|f| f.iter().map(|r| fine_ring(r, &fitted)).collect())
        .collect();
    let faces = Faces {
        order: &order,
        fitted: &fitted,
        pts: &pts,
        drawn: &[vec![0], vec![0]],
        outer: &[vec![0], vec![0]],
        z: &[Some(0), Some(1)],
        lower_ok: &[true, true],
        upper_ok: &[true, true],
        holes: &[vec![], vec![]],
        middle: &|_| None,
        contrast: &|_, _| 1.0,
        under: &|_, _| false,
    };
    let moved = underlap(&faces, 0.5);
    assert_eq!(moved.len(), 1);
    let is = &moved[&(0, 0)];
    assert_eq!(is.start, at(9.5, 9.5));
    let ends: Vec<Point> = is.segments.iter().map(Segment::end).collect();
    assert_eq!(
        ends,
        [at(30.5, 9.5), at(30.5, 30.5), at(9.5, 30.5), at(9.5, 9.5)]
    );
    assert!((least_move(&fitted[0], is) - 0.5).abs() < 1e-9);

    // Where the outline is a line 4 px wide, the colour goes to the middle of it.
    let line = Faces {
        middle: &|u| (u == 1).then_some(2.0),
        ..faces
    };
    assert_eq!(underlap(&line, 0.5)[&(0, 0)].start, at(8.0, 8.0));
}

/// A straight edge between two junctions too short for two full tapers reaches half as
/// far with tapers half as long. For a while it did not move at all, and the page showed
/// along every straight border of 9 to 18 px (`synthetic/mosaic_grid6`, 128 px).
#[test]
fn a_short_straight_edge_moves_half_as_far() {
    let shared = line_path(Point::new(4.0, 0.0), Point::new(4.0, 15.0));
    let inside_u = |q: Point| q.x > 4.0 && q.x < 8.0 && q.y > 0.0 && q.y < 15.0;
    let inside_v = |q: Point| q.x > 0.0 && q.x < 4.0 && q.y > 0.0 && q.y < 15.0;
    let moved = displace(&[shared], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
    let ends: Vec<Point> = moved[0].segments.iter().map(|s| s.end()).collect();
    let want = [(4.25, 3.0), (4.25, 12.0), (4.0, 15.0)].map(|(x, y)| Point::new(x, y));
    assert_eq!(ends.len(), 3, "{ends:?}");
    assert!(
        ends.iter().zip(want).all(|(a, b)| a.dist(b) < 1e-9),
        "{ends:?}"
    );
}

/// Under a cover that comes to a point at both junctions the tapers are longer: the first
/// 6 px of this one are too thin to hide anything, and the edge used to stay where it was.
#[test]
fn a_straight_edge_moves_under_a_lens() {
    let shared = line_path(Point::new(0.0, 0.0), Point::new(0.0, 200.0));
    let thick = |y: f64| 0.15 * y.min(200.0 - y);
    let inside_u = |q: Point| q.x > 0.0 && q.x < thick(q.y);
    let inside_v = |q: Point| q.x < 0.0 && q.y > 0.0 && q.y < 200.0;
    let moved = displace_run(&[shared], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
    let ends: Vec<Point> = moved[0].segments.iter().map(|s| s.end()).collect();
    let want = [(0.5, 12.0), (0.5, 188.0), (0.0, 200.0)].map(|(x, y)| Point::new(x, y));
    assert_eq!(ends.len(), 3, "{ends:?}");
    assert!(
        ends.iter().zip(want).all(|(a, b)| a.dist(b) < 1e-9),
        "{ends:?}"
    );
}

/// A curve that ends in a junction is out at full reach until near it, not only where it
/// begins. The page showed through along the last third of such curves.
#[test]
fn a_curve_into_a_junction_keeps_its_reach() {
    let at = |x: f64, y: f64| Point::new(x, y);
    let q = [at(0.0, 0.0), at(0.0, 40.0), at(8.0, 80.0), at(20.0, 120.0)];
    let normal = |t: Point| Point::new(t.y, -t.x);
    let reach = |ds: Point, de: Point, t: f64| {
        let Some(Segment::Cubic(c1, c2, p)) = move_cubic(q, ds, de, 0.5, &normal) else {
            panic!("it can move");
        };
        let (was, tan) = cubic_at(q, t);
        let (is, _) = cubic_at([add(q[0], ds), c1, c2, p], t);
        dot(sub(is, was), normal(tan.unwrap()))
    };
    let zero = at(0.0, 0.0);
    let (out0, out1) = (
        at(0.5, 0.0),
        scale(normal(unit(at(12.0, 40.0)).unwrap()), 0.5),
    );
    for t in [0.25, 0.5, 0.75] {
        for r in [reach(out0, zero, t), reach(zero, out1, t)] {
            assert!((0.35..0.55).contains(&r), "{r} at {t}");
        }
    }
    // As steep as a taper at the most, off a short leg too.
    let short = [q[0], q[1], at(18.8, 116.0), q[3]];
    let moved = move_cubic(short, out0, zero, 0.5, &normal);
    let Some(Segment::Cubic(_, c2, p)) = moved else {
        panic!("it can move")
    };
    assert_eq!(p, q[3]);
    assert!(c2.dist(short[2]) <= short[2].dist(p) / TAPER + 1e-9);
}

/// A face too thin to hide the reach is left alone.
#[test]
fn nothing_moves_under_a_face_too_thin_to_hide_it() {
    let shared = line_path(Point::new(4.0, 0.0), Point::new(4.0, 40.0));
    let inside_u = |q: Point| q.x > 4.0 && q.x < 4.6 && q.y > 0.0 && q.y < 40.0;
    let inside_v = |q: Point| q.x > 0.0 && q.x < 4.0 && q.y > 0.0 && q.y < 40.0;
    assert!(displace_run(&[shared], false, 1.0, 0.5, &inside_u, &inside_v).is_none());
}

/// The edge between two rectangles `h` tall, moved by as much of [`UNDERLAP`] as is best, with
/// a cover `thick` px wide: how far out its middle is.
fn middle_reach(h: f64, thick: f64) -> f64 {
    let shared = line_path(Point::new(20.0, 0.0), Point::new(20.0, h));
    let inside_u = |q: Point| q.x > 20.0 && q.x < 20.0 + thick && q.y > 0.0 && q.y < h;
    let inside_v = |q: Point| q.x > 0.0 && q.x < 20.0 && q.y > 0.0 && q.y < h;
    let moved = displace(&[shared], false, 1.0, UNDERLAP, &inside_u, &inside_v).unwrap();
    let out = moved[0].segments.iter().map(|s| s.end().x - 20.0);
    out.fold(0.0, f64::max)
}

/// Two shadings of the snowboarder's jacket (`noto-emoji/emoji_u1f3c2_1f3fd`) let the page
/// through between them at 64 px, where half a traced pixel is a twelfth of one on the screen.
/// The lower one now reaches four, or as much less as a thin cover or a short edge asks for.
#[test]
fn an_edge_reaches_as_far_as_its_cover_and_its_length_allow() {
    assert_eq!(middle_reach(300.0, 40.0), 4.0);
    assert_eq!(middle_reach(300.0, 3.0), 2.0);
    assert_eq!(middle_reach(300.0, 1.2), 0.5);
    assert_eq!(middle_reach(40.0, 40.0), 4.0);
    assert!(middle_reach(14.0, 40.0) < 4.0);
}

/// A longer reach does not take longer to be there: the sleeve's edge in the same picture is
/// 45 px, and with a taper of twelve reaches at both ends the page showed along most of it.
#[test]
fn a_long_reach_is_there_as_soon_as_a_short_one() {
    let shared = line_path(Point::new(20.0, 0.0), Point::new(20.0, 45.0));
    let inside_u = |q: Point| q.x > 20.0 && q.x < 60.0 && q.y > 0.0 && q.y < 45.0;
    let inside_v = |q: Point| q.x > 0.0 && q.x < 20.0 && q.y > 0.0 && q.y < 45.0;
    let moved = displace(&[shared], false, 1.0, UNDERLAP, &inside_u, &inside_v).unwrap();
    let ends: Vec<Point> = moved[0].segments.iter().map(Segment::end).collect();
    let steep = TAPER * SHORT;
    assert_eq!(ends[0], Point::new(24.0, steep), "{ends:?}");
    assert_eq!(ends[1], Point::new(24.0, 45.0 - steep), "{ends:?}");
}

/// An arc keeps its ends and bows out by the reach at its middle: still one arc, with
/// the same ends and a larger sagitta.
#[test]
fn an_arc_between_two_junctions_bows_into_the_upper_face() {
    // Quarter circle of radius 10 about the origin from (10,0) to (0,10), sweep=true
    // (increasing angle). The lower face is the disc, whose ring runs this way with
    // positive signed area, so the upper face lies outside the circle.
    let arc = FittedPath {
        start: Point::new(10.0, 0.0),
        segments: vec![Segment::Arc {
            rx: 10.0,
            ry: 10.0,
            phi: 0.0,
            large_arc: false,
            sweep: true,
            end: Point::new(0.0, 10.0),
        }],
        closed: false,
    };
    let inside_u = |q: Point| {
        let r = q.x.hypot(q.y);
        r > 10.0 && r < 20.0
    };
    let inside_v = |q: Point| q.x.hypot(q.y) < 10.0;
    let moved = displace_run(&[arc], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
    let segs = &moved[0].segments;
    assert_eq!(segs.len(), 1, "{segs:?}");
    assert!(matches!(segs[0], Segment::Arc { end, .. } if end == Point::new(0.0, 10.0)));
    let (mid, _) = midpoint(Point::new(10.0, 0.0), &segs[0]).unwrap();
    assert!((mid.x.hypot(mid.y) - 10.5).abs() < 1e-9, "{mid:?}");
}

/// Where an arc meets a line smoothly, their shared point moves with the run and the
/// arc becomes the concentric one through it. Pinning it -- which is what arcs used to
/// do -- left the reach tapering to nothing there, and on the Noto princess's hair that
/// stub of unmended edge was the one hairline the gradient faces still showed.
#[test]
fn a_smooth_join_with_an_arc_moves_with_the_run() {
    // Quarter circle of radius 10 from (10,0) to (0,10), then the line tangent to it
    // there, which runs in -x to (-30,10).
    let run = FittedPath {
        start: Point::new(10.0, 0.0),
        segments: vec![
            Segment::Arc {
                rx: 10.0,
                ry: 10.0,
                phi: 0.0,
                large_arc: false,
                sweep: true,
                end: Point::new(0.0, 10.0),
            },
            Segment::Line(Point::new(-30.0, 10.0)),
        ],
        closed: false,
    };
    // Lower face inside (the disc and the band under the line); upper face outside.
    let inside_v = |q: Point| {
        if q.x >= 0.0 {
            q.x.hypot(q.y) < 10.0 && q.y > 0.0
        } else {
            q.x > -30.0 && q.y > 0.0 && q.y < 10.0
        }
    };
    let inside_u = |q: Point| {
        let outer = if q.x >= 0.0 {
            q.x.hypot(q.y) < 20.0
        } else {
            q.x > -30.0 && q.y < 20.0
        };
        outer && !inside_v(q) && q.y > 0.0
    };
    let moved = displace_run(&[run], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
    let segs = &moved[0].segments;
    let Segment::Arc { rx, end, .. } = segs[0] else {
        panic!("{segs:?}");
    };
    assert!((rx - 10.25).abs() < 1e-9, "{segs:?}");
    assert!(end.dist(Point::new(0.0, 10.5)) < 1e-9, "{segs:?}");
}

/// The light wedge beside the thumb of `twemoji/1f91c-1f3fe`, where a curve runs into a tip: moved
/// the whole reach, the curve would cut into the wedge. It used to leave the whole outline as
/// it was, 17 pieces, with the page showing all along it.
#[test]
fn a_piece_that_cannot_move_does_not_keep_the_others() {
    let run = FittedPath {
        start: Point::new(374.4, 266.68),
        segments: vec![
            Segment::Line(Point::new(376.39, 263.72)),
            Segment::Cubic(
                Point::new(387.57, 234.89),
                Point::new(381.07, 213.0),
                Point::new(380.57, 213.33),
            ),
            Segment::Line(Point::new(342.65, 306.31)),
        ],
        closed: false,
    };
    let wedge = fine_ring(&[(0, false)], std::slice::from_ref(&run));
    let area = signed_area(&wedge);
    let inside_v = |q: Point| point_in_ring(q, &wedge) && distance(q, &wedge) > 2.0 * FLAT_TOL;
    let inside_u = |q: Point| !point_in_ring(q, &wedge);
    let moved = displace_run(
        std::slice::from_ref(&run),
        false,
        area.signum(),
        0.5,
        &inside_u,
        &inside_v,
    )
    .expect("two of the three can move");
    // The curve keeps to half the reach, and the long side beside it goes with it.
    let tip = (moved[0].segments.iter())
        .find(|s| matches!(s, Segment::Cubic(..)))
        .map(Segment::end)
        .expect("the curve is still there");
    let off = tip.dist(Point::new(380.57, 213.33));
    assert!((0.2..0.3).contains(&off), "{moved:?}");
}

/// The part of the ellipse with radii 30 and 12, its first axis turned by `phi`, from the
/// angle `from` to `to`: where it starts, and the arc.
fn elliptic(phi: f64, from: f64, to: f64) -> (Point, Segment) {
    let f = inkvec_fit::curves::ArcFrame {
        c: Point::new(0.0, 0.0),
        rx: 30.0,
        ry: 12.0,
        phi,
        theta1: from,
        delta: to - from,
    };
    let arc = Segment::Arc {
        rx: 30.0,
        ry: 12.0,
        phi,
        large_arc: false,
        sweep: true,
        end: f.at(to),
    };
    (f.at(from), arc)
}

/// How far outside the ellipse of [`elliptic`] a point is, along the ellipse's normal
/// near it; negative inside.
fn outside(phi: f64, p: Point) -> f64 {
    let on = |i: i32| {
        let (s, c) = (f64::from(i) * 1e-4).sin_cos();
        let (sp, cp) = phi.sin_cos();
        let (x, y) = (30.0 * c, 12.0 * s);
        Point::new(cp * x - sp * y, sp * x + cp * y)
    };
    let d = (0..62_832).map(|i| p.dist(on(i))).fold(f64::MAX, f64::min);
    let (sp, cp) = phi.sin_cos();
    let (x, y) = ((cp * p.x + sp * p.y) / 30.0, (cp * p.y - sp * p.x) / 12.0);
    d.copysign(x * x + y * y - 1.0)
}

/// An ellipse's arc between two junctions bows by the reach at its middle, outward and,
/// where the upper face is the inner one, inward.
#[test]
fn an_elliptic_arc_bows_by_the_reach() {
    for (phi, from, to) in [(0.0, 0.3, 1.4), (0.6, 0.2, 1.9), (-1.1, 2.0, 4.1)] {
        let (a, arc) = elliptic(phi, from, to);
        for side in [1.0, -1.0] {
            let normal = |t: Point| scale(Point::new(t.y, -t.x), side);
            let b = bulge(a, &arc, 0.5, &normal).expect("bows");
            assert_eq!(b.end(), arc.end());
            let ((m0, t), (m1, _)) = (midpoint(a, &arc).unwrap(), midpoint(a, &b).unwrap());
            assert!((dot(sub(m1, m0), normal(t)) - 0.5).abs() < 1e-9);
            for i in 1..16 {
                let d = side * outside(phi, eval_segment(&b, a, f64::from(i) / 16.0));
                assert!(d > 0.0 && d < 0.75, "{phi} {side} {i}: {d}");
            }
        }
    }
}

/// A run holding an ellipse's arc moves whole. It used to stay where it was from end to
/// end, and the ground showed along all of it: `simple-icons/osano` at 512 px on white.
#[test]
fn an_elliptic_arc_moves_with_its_run() {
    for phi in [0.0, 0.6, -1.1] {
        let (a, first) = elliptic(phi, 0.3, 1.2);
        let (_, second) = elliptic(phi, 1.2, 2.3);
        let run = FittedPath {
            start: a,
            segments: vec![first, second],
            closed: false,
        };
        let inside_v = |q: Point| outside(phi, q) < 0.0;
        let inside_u = |q: Point| (0.0..8.0).contains(&outside(phi, q));
        let moved = displace_run(&[run], false, 1.0, 0.5, &inside_u, &inside_v).unwrap();
        let mut at = moved[0].start;
        assert_eq!(moved[0].segments.len(), 2);
        for (n, s) in moved[0].segments.iter().enumerate() {
            for i in 1..8 {
                let d = outside(phi, eval_segment(s, at, f64::from(i) / 8.0));
                assert!(d > 0.0 && d < 0.6, "{phi}, arc {n} at {i}/8: {d}");
            }
            at = s.end();
        }
        assert!((outside(phi, moved[0].segments[0].end()) - 0.5).abs() < 1e-6);
    }
}

/// A cubic pinned at both ends bows by moving its two inner control points: its middle
/// moves exactly the reach, its ends not at all, and it gains no numbers.
#[test]
fn a_cubic_between_two_junctions_bows_without_new_points() {
    let a = Point::new(0.0, 0.0);
    let seg = Segment::Cubic(
        Point::new(10.0, 1.0),
        Point::new(20.0, 1.0),
        Point::new(30.0, 0.0),
    );
    // Lower face below (y < curve), walked left to right with it on the right: sgn -1.
    let normal = |t: Point| scale(Point::new(t.y, -t.x), -1.0);
    let b = bulge(a, &seg, 0.5, &normal).unwrap();
    let (m0, _) = midpoint(a, &seg).unwrap();
    let (m1, _) = midpoint(a, &b).unwrap();
    assert!((m1.y - m0.y - 0.5).abs() < 1e-9 && (m1.x - m0.x).abs() < 1e-9);
    assert_eq!(b.end(), Point::new(30.0, 0.0));
}

/// The lower face reaches under its cover along one long curve that bulges out of the
/// cover: the parting of the hair of `noto-emoji/emoji_u1f64b_1f3fe_200d_2640`, where
/// the nesting's polygon of the cover runs 3.7 px inside it and the page showed through.
#[test]
fn a_long_curve_moves_under_the_cover_it_bulges_out_of() {
    let (a, b) = (Point::new(144.26, 107.55), Point::new(415.85, 201.91));
    let path = |start: Point, segments: Vec<Segment>| FittedPath {
        start,
        segments,
        closed: false,
    };
    let shared = Segment::Cubic(Point::new(255.57, 2.81), Point::new(382.57, 74.72), b);
    let by = |y: f64| {
        let corners = [Point::new(b.x, y), Point::new(a.x, y), a];
        path(b, corners.map(Segment::Line).to_vec())
    };
    // Face 0 above the curve, face 1 below it and painted over face 0.
    let fitted = [path(a, vec![shared]), by(0.0), by(400.0)];
    let order: Vec<FaceRings> = vec![
        vec![vec![(0, false), (1, false)]],
        vec![vec![(0, false), (2, false)]],
    ];
    let pts: Vec<Vec<Vec<Point>>> = (order.iter())
        .map(|f| (f.iter().map(|r| crate::rings::ring_points(r, &fitted))).collect())
        .collect();
    let moved = underlap(
        &Faces {
            order: &order,
            fitted: &fitted,
            pts: &pts,
            drawn: &[vec![0], vec![0]],
            outer: &[vec![0], vec![0]],
            z: &[Some(0), Some(1)],
            lower_ok: &[true, true],
            upper_ok: &[true, true],
            holes: &[vec![], vec![]],
            middle: &|_| None,
            contrast: &|_, _| 1.0,
            under: &|_, _| false,
        },
        0.5,
    );
    let edge = moved.get(&(0, 0)).expect("the shared edge moves");
    let mid = |e: &FittedPath| midpoint(e.start, &e.segments[0]).unwrap().0;
    assert!((mid(edge).dist(mid(&fitted[0])) - 0.5).abs() < 1e-6);
    assert!(mid(edge).y > mid(&fitted[0]).y);
}

/// The lower face's polygon follows a long, far-turning cubic to within `FLAT_TOL`, where
/// the nesting's four points per curve leave its middle half a pixel off.
#[test]
fn the_lower_face_is_flattened_close_to_its_curves() {
    // The cubic of `noto-emoji/emoji_u1f3c4_1f3fe` between two extrema, closed by a line.
    let a = Point::new(183.43, 207.42);
    let cubic = Segment::Cubic(
        Point::new(187.34, 194.13),
        Point::new(198.76, 163.49),
        Point::new(239.90, 163.49),
    );
    let path = FittedPath {
        start: a,
        segments: vec![cubic.clone(), Segment::Line(a)],
        closed: true,
    };
    let fine = fine_ring(&[(0, false)], std::slice::from_ref(&path));
    let mid = eval_segment(&cubic, a, 0.5);
    assert!(distance(mid, &fine) <= FLAT_TOL, "{}", distance(mid, &fine));
    let coarse = crate::rings::ring_points(&vec![(0, false)], std::slice::from_ref(&path));
    assert!(distance(mid, &coarse) > 0.3, "{}", distance(mid, &coarse));
    // A point on the outline is not inside it; one well inside is.
    assert!(!(point_in_ring(mid, &fine) && distance(mid, &fine) > 2.0 * FLAT_TOL));
    assert!(point_in_ring(Point::new(200.0, 190.0), &fine));
}

/// The distance from `q` to the closed polygon `r`, px.
fn distance(q: Point, r: &[Point]) -> f64 {
    let n = r.len();
    (0..n)
        .map(|k| to_chord(q, r[k], r[(k + 1) % n]))
        .fold(f64::INFINITY, f64::min)
}

/// Sorted by rows, an outline answers as it does when it is walked whole.
#[test]
fn rows_answer_as_the_whole_outline_does() {
    let mut seed = 7_u64;
    let mut next = |most: f64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 40) as f64 / (1_u64 << 24) as f64 * most
    };
    for sides in [3_usize, 4, 9, 60, 400] {
        for tall in [0.5, 30.0, 300.0] {
            // Some points on whole heights, where a ray meets a corner or a flat side.
            let mut at = |k: usize| {
                let y = next(tall);
                Point::new(next(80.0), if k % 3 == 0 { y.floor() } else { y })
            };
            let ring: Vec<Point> = (0..sides).map(&mut at).collect();
            let rows = Rows::new(ring.clone());
            for k in 0..400 {
                let mut q = at(k);
                if k % 5 == 0 {
                    q = Point::new(q.x - 5.0, 1.4 * q.y - 0.2 * tall);
                }
                assert_eq!(
                    rows.inside(q),
                    point_in_ring(q, &ring),
                    "{sides} {tall} {q:?}"
                );
                for d in [0.02, 1.0] {
                    assert_eq!(
                        rows.near(q, d),
                        distance(q, &ring) <= d,
                        "{sides} {tall} {q:?}"
                    );
                }
            }
        }
    }
}
