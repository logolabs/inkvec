use super::*;
use inkvec_trace::{trace_color_full, ColorOptions, Rgba};
use std::f64::consts::FRAC_PI_4;

/// What boundary `of` says that runs through `by`, seen from the solve's place, in direction
/// `angle` (degrees): how far to its side the junction is, to within `aside` px, and its direction,
/// to within `turn` radians. Of where along itself the junction is it knows what the solve does.
fn voice(of: usize, by: (f64, f64), angle: f64, aside: f64, turn: f64) -> Voice {
    let angle = angle.to_radians();
    let (s, c) = angle.det_sin_cos();
    let (l, a) = (JUNCTION * JUNCTION, aside * aside);
    Voice {
        of: Some((of, false)),
        says: [by.0, by.1, angle],
        spread: [
            [l * c * c + a * s * s, (l - a) * s * c, 0.0],
            [(l - a) * s * c, l * s * s + a * c * c, 0.0],
            [0.0, 0.0, turn * turn],
        ],
    }
}

/// Nothing asked for.
fn usual() -> Asked {
    Asked::new(&Args::default(), 1.0)
}

/// How sure the solve is of its place.
fn solve() -> [f64; 2] {
    [1.0 / (JUNCTION * JUNCTION); 2]
}

#[test]
fn a_junction_is_where_the_boundaries_cross() {
    let to = (0.06, -0.04);
    let v = [20.0, 130.0, 260.0].map(|a| voice(a as usize, to, a, 0.004, 0.01));
    let (at, through) = settle(&v, solve());
    assert!((at[0] - to.0).hypot(at[1] - to.1) < 0.003, "{at:?}");
    assert!(through.is_none(), "{through:?}");
}

#[test]
fn two_boundaries_that_all_but_run_on_into_one_another_do() {
    let v = [
        voice(0, (0.0, 0.0), 33.0, 0.004, 0.01),
        voice(1, (0.0, 0.0), 213.6, 0.004, 0.01),
        voice(2, (0.0, 0.0), 121.0, 0.004, 0.01),
    ];
    let (_, through) = settle(&v, solve());
    let (i, j, along) = through.expect("two of them run on");
    assert_eq!((i, j), (1, 0));
    assert!(
        turn(along, 213.3f64.to_radians()).abs() < 0.005,
        "{}",
        along.to_degrees()
    );
}

/// Three outlines that run past the junction side by side, fifteen hundredths of a pixel apart and
/// at a degree and a half to one another, do all cross in one point, six pixels away. None of them
/// says that the junction is there: only that they do not meet where the solve has it.
#[test]
fn boundaries_side_by_side_do_not_carry_the_junction_away() {
    let v = [
        voice(0, (0.0, 0.0), 0.0, 0.003, 0.01),
        voice(1, (0.0, 0.3), 3.0, 0.003, 0.01),
        voice(2, (0.0, 0.15), 181.5, 0.003, 0.01),
    ];
    let (at, _) = settle(&v, solve());
    assert!(at[0].abs() < 0.2 && (0.0..0.3).contains(&at[1]), "{at:?}");
}

#[test]
fn an_arc_is_written_as_cubics_on_its_circle() {
    let (from, end) = (Point::new(3.0, 5.0), Point::new(17.0, 11.0));
    let c = end - from;
    for half in [0.03, 0.4, FRAC_PI_4, 0.95, 1.3, 1.6, -0.6, -1.5] {
        let mut out = Vec::new();
        arc(from, end, half, &mut out);
        assert_eq!(out.len(), if half.abs() > MOST { 2 } else { 1 });
        assert_eq!(out.last().map(Segment::end), Some(end));
        // An arc that turns to the left has its centre to the left of its chord.
        let radius = 0.5 * c.norm() / half.sin();
        let up = 0.5 / half.tan();
        let middle = Point::new(from.x + 0.5 * c.x - up * c.y, from.y + 0.5 * c.y + up * c.x);
        let mut p = from;
        for s in &out {
            let Segment::Cubic(a, b, q) = *s else {
                panic!("{s:?}")
            };
            for i in 0..=20 {
                let (t, u) = (f64::from(i) / 20.0, 1.0 - f64::from(i) / 20.0);
                let w = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
                let at = Point::new(
                    w[0] * p.x + w[1] * a.x + w[2] * b.x + w[3] * q.x,
                    w[0] * p.y + w[1] * a.y + w[2] * b.y + w[3] * q.y,
                );
                let off = (at.dist(middle) - radius.abs()).abs();
                assert!(off < 1e-3 * radius.abs(), "{half}: {off} at {t}");
            }
            p = q;
        }
    }
}

/// Where the slices of the [`pie`] meet.
const MIDDLE: Point = Point { x: 31.3, y: 30.8 };

/// Three areas round one junction, on a picture that has them exactly: a pie of three slices, cut
/// at three angles, degrees.
fn pie(cuts: [f64; 3]) -> Rgba {
    let (w, h) = (64, 64);
    let (cx, cy) = (MIDDLE.x, MIDDLE.y);
    let ink = [[0.85, 0.2, 0.15], [0.15, 0.55, 0.25], [0.2, 0.3, 0.8]];
    let mut data = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0.0f32; 3];
            const K: usize = 32;
            for j in 0..K * K {
                let (u, v) = ((j % K) as f64 + 0.5, (j / K) as f64 + 0.5);
                let (px, py) = (x as f64 - 0.5 + u / K as f64, y as f64 - 0.5 + v / K as f64);
                let a = (py - cy).atan2(px - cx).to_degrees().rem_euclid(360.0);
                let slice = cuts.iter().filter(|&&c| a >= c).count() % 3;
                (0..3).for_each(|c| sum[c] += ink[slice][c]);
            }
            let [r, g, b] = sum.map(|s| s / (K * K) as f32);
            data.extend([r, g, b, 1.0]);
        }
    }
    Rgba {
        width: w,
        height: h,
        data,
    }
}

/// However a boundary is drawn, from its areas or by whatever else is given the measured points, it
/// ends where the others do, and that is where the slices meet.
#[test]
fn all_that_is_drawn_ends_at_the_settled_junctions() {
    let trace = trace_color_full(&pie([25.0, 140.0, 265.0]), &ColorOptions::default());
    let map = &trace.map;
    let areas = Areas::new(map, &trace.solved, &Symmetry::default(), &usual(), |_| {
        false
    });
    let mut polys: Vec<Polyline> = map.edges.iter().map(|e| e.as_polyline()).collect();
    areas.move_ends(&mut polys);
    let mut met = 0;
    for (k, e) in map.edges.iter().enumerate().filter(|(_, e)| !e.closed) {
        let [from, to] = areas.ends(k);
        let p = &polys[k].points;
        assert_eq!((p[0], p[p.len() - 1]), (from, to));
        let old = inkvec_fit::multimodel::optimal_multimodel(&polys[k], &Default::default());
        for path in [areas.take(k).expect("a drawing"), areas.attach(k, old)] {
            assert!(
                path.start.dist(from) < 1e-9 && path.segments.last().unwrap().end().dist(to) < 1e-9
            );
        }
        for (node, at) in [(e.start_node, from), (e.end_node, to)] {
            assert!(areas.nodes[&node].at.dist(at) < 1e-9);
            met += usize::from(at.dist(MIDDLE) < 0.02);
        }
    }
    assert_eq!(met, 3, "{:?}", areas.nodes);
}

/// Where one boundary runs on into another through a junction, curves that all but do so are made
/// to: the two handles end up on one line.
#[test]
fn handles_that_all_but_agree_across_a_junction_are_made_to() {
    let trace = trace_color_full(&pie([25.0, 120.0, 205.0]), &ColorOptions::default());
    let map = &trace.map;
    let areas = Areas::new(map, &trace.solved, &Symmetry::default(), &usual(), |_| {
        false
    });
    let node = areas.nodes.values().find(|j| j.at.dist(MIDDLE) < 0.02);
    let (pair, out) = node.unwrap().through.expect("two boundaries on one line");
    assert!(turn(out, 25f64.to_radians()).sin().abs() < 1e-3, "{out}");
    let leaves = pair.map(|(k, end)| {
        // A curve that misses the line by a quarter of a degree at either end.
        let [from, to] = areas.ends(k);
        let (s, c) = 0.004f64.det_sin_cos();
        let v = to - from;
        let h = Point::new(0.3 * (v.x * c - v.y * s), 0.3 * (v.x * s + v.y * c));
        let path = FittedPath {
            start: from,
            segments: vec![Segment::Cubic(
                Point::new(from.x + h.x, from.y + h.y),
                Point::new(to.x - h.x, to.y - h.y),
                to,
            )],
            closed: false,
        };
        let path = areas.attach(k, path);
        let Segment::Cubic(a, b, q) = path.segments[0] else {
            unreachable!()
        };
        let h = if end { b - q } else { a - path.start };
        h.y.det_atan2(h.x)
    });
    assert!(turn(leaves[0], leaves[1] + PI).abs() < 1e-9, "{leaves:?}");
}
