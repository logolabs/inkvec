//! Whole outlines, measured of drawings that are known.

use crate::arc::round;
use crate::curve::Poly;
use crate::hang::{Crossing, Lay};
use crate::meet::straight;
use crate::price::Kind;
use crate::search::{Joint, Piece};
use crate::whole::Whole;
use crate::{draw, Cells, Drawn, Prices, Reading, Segment};
use inkvec_core::math::DetMath;
use inkvec_core::Point;
use std::f64::consts::{FRAC_PI_2, TAU};

/// A piece as [`Prices::of`] takes it: what it is, whether it carries on smoothly from the one
/// before, whether it is held to an axis there, and its control points.
pub(crate) type Shape = (Kind, bool, bool, [Point; 4]);

/// Numbers that are normally distributed, the same ones every time.
pub(crate) struct Normal(pub(crate) u64);

impl Normal {
    pub(crate) fn uniform(&mut self) -> f64 {
        self.0 = (self.0.wrapping_mul(6_364_136_223_846_793_005))
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    pub(crate) fn next(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// A closed drawing that is given, its pieces as [`Whole::shapes`] has them, how it lies on the
/// cells of an outline, and where it passes each cut.
pub(crate) fn given(pieces: &[Shape], cells: &Cells) -> (Whole, Lay, Vec<Crossing>) {
    let found: Vec<Piece> = pieces
        .iter()
        .map(|&(kind, smooth, level, shape)| {
            let out = shape[1] - shape[0];
            let quarter = FRAC_PI_2;
            Piece {
                kind,
                joint: if smooth { Joint::Smooth } else { Joint::Corner },
                level,
                axis: (out.y.det_atan2(out.x) / quarter).round() * quarter,
                paid: [0.0; 2],
                a: 0,
                b: 0,
                shape,
            }
        })
        .collect();
    let lay = Lay {
        first: 0,
        last: cells.n,
        closed: true,
        corner: !pieces[0].1,
        ends: None,
    };
    let near: Vec<(Crossing, Point)> = pieces
        .iter()
        .enumerate()
        .flat_map(|(k, x)| {
            let poly = Poly::cubic(&x.3);
            let steps = 64 + (12.0 * x.3[0].dist(x.3[3])) as usize;
            (0..=steps).map(move |i| {
                let t = i as f64 / steps as f64;
                ((k, t), poly.at(t))
            })
        })
        .collect();
    let crossings = (0..=cells.n)
        .filter_map(|i| {
            let far = |x: &(Crossing, Point)| x.1.dist(cells.cuts[i].at);
            near.iter().min_by(|a, b| far(a).total_cmp(&far(b)))
        })
        .map(|x| x.0)
        .collect();
    (Whole::new(&found, cells, &lay), lay, crossings)
}

/// The areas of a drawing as a picture has them that is off by `noise` px² a pixel, and known to be
/// by `doubt`. And what the drawing itself pays for that noise.
pub(crate) fn measured(
    drawing: &[Shape],
    closed: bool,
    (noise, doubt): (f64, f64),
    seed: u64,
) -> (Cells, f64) {
    let mut p = Vec::new();
    for (.., shape) in drawing {
        let poly = Poly::cubic(shape);
        p.extend((0..2_000).map(|i| poly.at(f64::from(i) / 2_000.0)));
    }
    if !closed {
        p.extend(drawing.last().map(|x| x.3[3]));
    }
    let n = p.len();
    let sides = if closed { n } else { n - 1 };
    let pixel = |k: usize| {
        let (a, b) = (p[k], p[(k + 1) % n]);
        let of = |a: f64, b: f64| (0.5 * (a + b)).round() as i64;
        (of(a.x, b.x), of(a.y, b.y))
    };
    let mut random = Normal(seed);
    let (mut readings, mut paid, mut k) = (Vec::new(), 0.0, 0);
    while k < sides {
        let from = k;
        while k < sides && pixel(k) == pixel(from) {
            k += 1;
        }
        let area = noise * random.next();
        paid += 0.5 * (area / doubt).powi(2);
        let side = ((from + k) / 2, 0.5);
        readings.push(Reading {
            side,
            pixel: pixel(from),
            area,
            doubt,
        });
    }
    (Cells::new(&p, &vec![doubt; n], &readings, closed), paid)
}

/// The areas of a closed drawing in a picture that has them almost exactly.
pub(crate) fn exact(drawing: &[Shape]) -> Cells {
    measured(drawing, true, (0.0, 0.006), 0).0
}

fn drawn(cells: Cells) -> Drawn {
    draw(cells, [[0.0; 2]; 2], &Prices::default()).expect("a drawing")
}

pub(crate) fn line(a: Point, b: Point) -> Shape {
    let level = (b.x - a.x).abs().min((b.y - a.y).abs()) < 1e-9;
    (Kind::Line, false, level, straight(a, b))
}

pub(crate) fn polygon(corners: &[(f64, f64)]) -> Vec<Shape> {
    let at = |i: usize| corners[i % corners.len()];
    (0..corners.len())
        .map(|i| {
            line(
                Point::new(at(i).0, at(i).1),
                Point::new(at(i + 1).0, at(i + 1).1),
            )
        })
        .collect()
}

/// A polygon with its corners rounded, each by its radius.
fn rounded(corners: &[(f64, f64, f64)]) -> Vec<Shape> {
    let n = corners.len();
    let at = |i: usize| Point::new(corners[i % n].0, corners[i % n].1);
    // Where the rounding of corner `i` starts and ends, and half its turn.
    let cut = |i: usize| {
        let (p, c, q) = (at(i + n - 1), at(i), at(i + 1));
        let (u, v) = (c - p, q - c);
        let half = 0.5 * u.cross(v).det_atan2(u.dot(v));
        let far = corners[i % n].2 * half.abs().det_tan();
        let to = |d: inkvec_core::Vec2, s: f64| {
            Point::new(c.x + s * d.x / d.norm(), c.y + s * d.y / d.norm())
        };
        (to(u, -far), to(v, far), half)
    };
    let mut out = Vec::new();
    for (i, corner) in corners.iter().enumerate() {
        let ((from, to, half), next) = (cut(i), cut(i + 1));
        let sharp = corner.2 == 0.0;
        if !sharp {
            out.push((Kind::Round, true, false, round(from, to, half)));
        }
        let (kind, _, level, shape) = line(to, next.0);
        out.push((kind, !sharp, level, shape));
    }
    out
}

/// How far a place is from the nearest corner.
fn off(p: Point, corners: &[(f64, f64)]) -> f64 {
    corners
        .iter()
        .map(|c| p.dist(Point::new(c.0, c.1)))
        .fold(f64::INFINITY, f64::min)
}

/// The corners of a drawing of lines alone.
fn corners(d: &Drawn) -> Vec<Point> {
    let of = |s: &Segment| match s {
        Segment::Line(p) => *p,
        other => panic!("{other:?}"),
    };
    d.drawing.segments.iter().map(of).collect()
}

#[test]
fn a_polygon_comes_back_as_its_corners() {
    let truth = [(3.3, 4.1), (31.7, 9.6), (24.2, 30.9), (8.8, 27.4)];
    let found = corners(&drawn(exact(&polygon(&truth))));
    assert_eq!(found.len(), 4);
    for p in found {
        assert!(off(p, &truth) < 0.01, "{p:?}");
    }
}

/// An outline that runs along the borders between pixels crosses them nowhere, or everywhere.
#[test]
fn a_rectangle_on_the_borders_of_pixels_comes_back() {
    let truth = [(4.5, 6.5), (29.5, 6.5), (29.5, 20.5), (4.5, 20.5)];
    let found = corners(&drawn(exact(&polygon(&truth))));
    assert_eq!(found.len(), 4);
    for p in found {
        assert!(off(p, &truth) < 0.01, "{p:?}");
    }
}

#[test]
fn a_rounded_square_comes_back_as_eight_pieces() {
    let (a, b, r) = (5.2, 30.4, 5.0);
    let truth = rounded(&[(a, a, r), (b, a, r), (b, b, r), (a, b, r)]);
    let d = drawn(exact(&truth)).drawing;
    assert_eq!(d.segments.len(), 8, "{d:?}");
}

#[test]
fn a_circle_comes_back_as_arcs_of_it() {
    let (c, r) = (Point::new(31.2, 29.8), 14.3);
    let at = |a: f64| Point::new(c.x + r * a.det_cos(), c.y + r * a.det_sin());
    let truth: Vec<Shape> = (0..4)
        .map(|k| {
            let a = FRAC_PI_2 * f64::from(k);
            (
                Kind::Round,
                true,
                true,
                round(at(a), at(a + FRAC_PI_2), 0.5 * FRAC_PI_2),
            )
        })
        .collect();
    let d = drawn(exact(&truth)).drawing;
    let (mut from, mut turned) = (d.start, 0.0);
    for s in &d.segments {
        let Segment::Arc(half, to) = *s else {
            panic!("{s:?}")
        };
        // The radius that goes with the chord and the turn.
        let radius = 0.5 * from.dist(to) / half.det_sin();
        assert!(
            (to.dist(c) - r).abs() < 0.01 && (radius - r).abs() < 0.05,
            "{d:?}"
        );
        turned += 2.0 * half;
        from = to;
    }
    assert!((turned - TAU).abs() < 0.01, "{turned}");
}

/// Noise that is as large as it is said to be buys no piece: neither where it bends a run of
/// pixels to one side, nor where one of them alone is far off and looks like a corner.
#[test]
fn noise_buys_no_pieces() {
    let truth = polygon(&[(6.2, 9.1), (93.4, 21.7), (38.9, 88.3)]);
    for seed in 0..12 {
        for doubt in [0.005, 0.03] {
            let d = drawn(measured(&truth, true, (doubt, doubt), seed).0).drawing;
            assert_eq!(d.segments.len(), 3, "{seed} {doubt}: {d:?}");
        }
    }
}

/// `Invert/Zone.lean`, `never_dearer_than_the_artist`: the simplest drawing costs no more than the
/// one that was measured, whatever the noise. On paper there is nothing to it; a search that gives
/// up the wrong thing, or a solve that gets stuck, shows here at once. (Of the first 3,000 cases
/// nine fail: what is lost where a corner of a few degrees lies in merged cells.)
#[test]
fn no_drawing_costs_more_than_the_one_it_was_measured_of() {
    let prices = Prices::default();
    let mut random = Normal(7);
    for case in 0..120u64 {
        // Three to seven corners around a middle, about half of them rounded.
        let n = 3 + (case % 5) as usize;
        let around: Vec<(f64, f64, f64)> = (0..n)
            .map(|i| {
                let a = TAU * (i as f64 + 0.6 * random.uniform()) / n as f64;
                let r = 14.0 + 22.0 * random.uniform();
                let soft = if random.uniform() < 0.5 {
                    1.5 + 2.5 * random.uniform()
                } else {
                    0.0
                };
                (45.3 + r * a.det_cos(), 44.9 + r * a.det_sin(), soft)
            })
            .collect();
        let mut truth = rounded(&around);
        // Between two plain corners, every other time, a cubic.
        for k in 0..truth.len() {
            let after = truth[(k + 1) % truth.len()].1;
            if truth[k].0 == Kind::Line && !truth[k].1 && !after && random.uniform() < 0.5 {
                let p = truth[k].3;
                let d = p[3] - p[0];
                let mut aside = |q: Point| {
                    let by = 0.25 * random.next();
                    Point::new(q.x - by * d.y, q.y + by * d.x)
                };
                truth[k] = (
                    Kind::Cubic,
                    false,
                    false,
                    [p[0], aside(p[1]), aside(p[2]), p[3]],
                );
            }
        }
        let doubt = [0.005, 0.02][(case % 2) as usize];
        let (cells, paid) = measured(&truth, true, (doubt, doubt), case);
        let most = prices.of(&truth, true) + paid;
        let d = drawn(cells).drawing;
        assert!(
            d.cost < most + 1.0,
            "{case}: {} against {most}, {truth:?}",
            d.cost
        );
    }
}

/// Along a leaf's tip the two sides run side by side in neighbouring pixels. No handle may run
/// away from there, and what is drawn covers what the leaf covers.
#[test]
fn a_narrow_tip_has_no_spike() {
    for (tip, half) in [(20.5, 1.1), (20.3, 1.9), (19.9, 2.6)] {
        let (a, b) = (Point::new(4.3, tip), Point::new(41.6, tip + 0.2));
        let bow = |s: f64| {
            let y = tip + 0.1 + s * 4.0 / 3.0 * half;
            [Point::new(16.0, y), Point::new(30.0, y)]
        };
        let (up, down) = (bow(-1.0), bow(1.0));
        let truth = [
            (Kind::Cubic, false, false, [a, up[0], up[1], b]),
            (Kind::Cubic, false, false, [b, down[1], down[0], a]),
        ];
        let d = drawn(exact(&truth)).drawing;
        let mut p = vec![d.start];
        for s in &d.segments {
            match *s {
                Segment::Line(q) | Segment::Arc(_, q) => p.push(q),
                Segment::Cubic(h, g, q) => p.extend([h, g, q]),
            }
        }
        for q in p {
            let inside =
                (a.x - 1.0..b.x + 1.0).contains(&q.x) && (q.y - tip).abs() < 4.0 / 3.0 * half + 1.0;
            assert!(inside, "{tip} {half}: {q:?} of {d:?}");
        }
    }
}

/// A round outline with waves on it, large and small.
fn wavy() -> Vec<Shape> {
    let points: Vec<(f64, f64)> = (0..600)
        .map(|i| {
            let a = TAU * f64::from(i) / 600.0;
            let wave = |n: f64, high: f64| high * (n * a).det_sin();
            let r = 22.0 + wave(5.0, 0.6) + wave(13.0, 0.1) + wave(23.0, 0.03);
            (32.3 + r * a.det_cos(), 31.8 + r * a.det_sin())
        })
        .collect();
    polygon(&points)
}

/// What the settings of a trace ask of the core: to follow the areas less closely, to draw lines
/// sooner than curves, and to draw gentle corners round.
#[test]
fn what_is_asked_for_is_what_is_drawn() {
    let ask = |outline: &[Shape], looser: f64, prices: Prices| {
        let cells = exact(outline).looser(looser);
        draw(cells, [[0.0; 2]; 2], &prices)
            .expect("a drawing")
            .whole
            .shapes()
    };
    let wavy = wavy();
    let pieces = [0.05, 1.0, 20.0, 400.0].map(|f| ask(&wavy, f, Prices::default()).len());
    assert!(pieces.is_sorted_by(|a, b| a > b), "{pieces:?}");

    let curves = [0.7, 1.0, 4.0].map(|f| {
        let s = ask(&wavy, 1.0, Prices::default().with_curves(f));
        s.iter().filter(|s| !s.0.is_line()).count()
    });
    assert!(
        curves[0] >= curves[1] && curves[1] > curves[2],
        "{curves:?}"
    );

    // Fourteen corners of 26 degrees each.
    let round: Vec<(f64, f64)> = (0..14)
        .map(|i| {
            let (s, c) = (TAU * (f64::from(i) + 0.3) / 14.0).det_sin_cos();
            (32.3 + 24.0 * c, 31.8 + 24.0 * s)
        })
        .collect();
    let corners = [0.0, 10.0, 60.0].map(|angle: f64| {
        let prices = Prices::default().rounder(angle.to_radians());
        let s = ask(&polygon(&round), 1.0, prices);
        s.iter().filter(|s| !s.1).count()
    });
    assert_eq!(corners[..2], [14, 14], "{corners:?}");
    assert!(corners[2] < 3, "{corners:?}");
}
