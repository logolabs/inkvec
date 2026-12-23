//! The network's input: a boundary resampled at even spacing and described point by point.
//!
//! The layout follows the training code (`node_placer/v2/model_v2.py`,
//! `build_geometry_features`, and `train_v2.py`, `_extract_windows`), and has to: the
//! network has only ever seen numbers laid out this way.

use super::{unit, NodeKind, PointLabel};
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Polyline, Vec2};

/// Most points the network reads at once.
pub const MAX_LEN: usize = 1024;
/// Numbers per point.
pub const GEOM_DIM: usize = 36;
/// Points repeated before and after a closed boundary, so its seam has neighbours.
pub(super) const WRAP: usize = 16;
/// How far (in points) either side the directions and turns are measured.
const SPANS: [usize; 3] = [1, 3, 8];
/// The side of the canvas the spacing is measured on, px.
const CANVAS: f64 = 512.0;

/// A boundary resampled at one pixel's spacing.
#[derive(Debug, Clone)]
pub struct Contour {
    /// The samples, in the boundary's own coordinates.
    pub points: Vec<Point>,
    /// Whether the boundary closes on itself (the first point is not repeated).
    pub closed: bool,
    /// From the boundary's coordinates to the network's.
    pub scale: f64,
}

/// A [`Contour`] as the network reads it.
#[derive(Debug, Clone)]
pub struct Window {
    /// The points, in the network's coordinates.
    points: Vec<Point>,
    /// Whether the contour is closed.
    closed: bool,
    /// Points at each end that only give context: their labels are not read.
    context: usize,
    /// Direction of travel at each point, radians: tangents are given relative to it.
    heading: Vec<f32>,
}

impl Contour {
    /// `poly` resampled at a spacing of one pixel of a 512 px canvas, given the longer side
    /// `extent` of the image it was traced from, or wider when it would not fit the network.
    /// `None` when it is too short to describe.
    ///
    /// Training spaced the points in each image's own pixels (224 to 1024 px across) and
    /// read long contours in several windows. Doing the same here was measured on half the
    /// screen icons and is not better: node F1 0.5144 against 0.5147 at 512 px and 0.5968
    /// against 0.5979 at 128 px.
    pub fn new(poly: &Polyline, extent: f64) -> Option<Self> {
        let n = poly.points.len();
        if n < 4 {
            return None;
        }
        let scale = if extent > 1.0 { CANVAS / extent } else { 1.0 };
        let sides = if poly.closed { n } else { n - 1 };
        let mut reach = Vec::with_capacity(sides + 1);
        reach.push(0.0);
        let mut total = 0.0;
        for i in 0..sides {
            total += (poly.points[(i + 1) % n] - poly.points[i]).norm() * scale;
            reach.push(total);
        }
        if !total.is_finite() || total < 8.0 {
            return None;
        }
        let most = if poly.closed {
            MAX_LEN - 2 * WRAP
        } else {
            MAX_LEN
        };
        let len = (total.round() as usize + usize::from(!poly.closed)).clamp(8, most);
        let step = total / if poly.closed { len } else { len - 1 } as f64;
        let mut side = 0;
        let points = (0..len)
            .map(|k| {
                let s = (k as f64 * step).min(total);
                while side + 1 < sides && reach[side + 1] < s {
                    side += 1;
                }
                let run = reach[side + 1] - reach[side];
                let t = if run > 1e-12 {
                    ((s - reach[side]) / run).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let (a, b) = (poly.points[side], poly.points[(side + 1) % n]);
                Point::new(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y))
            })
            .collect();
        Some(Self {
            points,
            closed: poly.closed,
            scale,
        })
    }

    /// The contour as the network reads it: whole, with [`WRAP`] points of context at each
    /// end when it is closed.
    pub fn window(&self) -> Window {
        let n = self.points.len();
        let context = if self.closed { WRAP } else { 0 };
        let points: Vec<Point> = (0..n + 2 * context)
            .map(|i| {
                let p = self.points[(i + n * context - context) % n];
                Point::new(p.x * self.scale, p.y * self.scale)
            })
            .collect();
        Window {
            heading: headings(&points),
            points,
            closed: self.closed,
            context,
        }
    }
}

/// The points `span` samples before and after `i`, clamped to the ends.
fn around(points: &[Point], i: usize, span: usize) -> (Point, Point) {
    (
        points[i.saturating_sub(span)],
        points[(i + span).min(points.len() - 1)],
    )
}

/// Direction of travel at each point, measured over three samples either side.
fn headings(points: &[Point]) -> Vec<f32> {
    (0..points.len())
        .map(|i| {
            let (prev, next) = around(points, i, SPANS[1]);
            (next.y - prev.y).det_atan2(next.x - prev.x) as f32
        })
        .collect()
}

impl Window {
    /// Points in the window.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the window holds no points (it never does).
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// The network's input: [`GEOM_DIM`] numbers per point. In order: position in the
    /// window's bounding box (2) and its sines and cosines at four frequencies (16);
    /// direction of travel (2) over 1, 3 and 8 points, then the turn over each (3); how far
    /// along, and how near an end (2); closed, meeting point, cut, context (4); the
    /// box's size and the window's length (2); and a constant 1.
    pub fn features(&self) -> Vec<f32> {
        let n = self.len();
        let (mut lo, mut hi) = (self.points[0], self.points[0]);
        for p in &self.points {
            lo = Point::new(lo.x.min(p.x), lo.y.min(p.y));
            hi = Point::new(hi.x.max(p.x), hi.y.max(p.y));
        }
        let half = (0.5 * (hi.x - lo.x).max(hi.y - lo.y)).max(8.0);
        let (cx, cy) = (0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y));
        let size = [(half / 256.0).det_ln() as f32, n as f32 / MAX_LEN as f32];
        let last = n - 1;
        let mut out = Vec::with_capacity(n * GEOM_DIM);
        for (i, p) in self.points.iter().enumerate() {
            let xy = [((p.x - cx) / half) as f32, ((p.y - cy) / half) as f32];
            out.extend(xy);
            push_waves(&mut out, xy);
            self.push_directions(&mut out, i);
            out.push(i as f32 / last.max(1) as f32);
            out.push((i.min(last - i) as f32 / 64.0).min(1.0));
            let flag = |b: bool| f32::from(u8::from(b));
            out.push(flag(self.closed));
            out.push(flag(!self.closed && (i == 0 || i == last)));
            out.push(0.0);
            out.push(flag(i < self.context || i + self.context >= n));
            out.extend(size);
            out.push(1.0);
        }
        out
    }

    /// The directions of travel at point `i` over each of [`SPANS`], then the turns.
    fn push_directions(&self, out: &mut Vec<f32>, i: usize) {
        let p = self.points[i];
        let mut turns = [0.0; 3];
        for (turn, &span) in turns.iter_mut().zip(&SPANS) {
            let (prev, next) = around(&self.points, i, span);
            let (back, ahead) = (p - prev, next - p);
            let through = next - prev;
            let norm = through.norm().max(1e-6);
            out.push((through.x / norm) as f32);
            out.push((through.y / norm) as f32);
            *turn = back.cross(ahead).det_atan2(back.dot(ahead) + 1e-9) as f32;
        }
        out.extend(turns);
    }

    /// The network's raw output as one label per contour point, context left out: four scores (no node, corner, smooth,
    /// symmetric), three (line, cubic, arc) and two directions per point. `None` when an
    /// array has the wrong size.
    pub fn read(&self, node: &[f32], line: &[f32], tangent: &[f32]) -> Option<Vec<PointLabel>> {
        let n = self.len();
        if node.len() != 4 * n || line.len() != 3 * n || tangent.len() != 4 * n {
            return None;
        }
        Some(
            (self.context..n - self.context)
                .map(|i| {
                    let p = softmax(&node[4 * i..4 * i + 4]);
                    let kind = if p[1] >= p[2] && p[1] >= p[3] {
                        NodeKind::Corner
                    } else if p[2] >= p[3] {
                        NodeKind::Smooth
                    } else {
                        NodeKind::Symmetric
                    };
                    let k = &line[3 * i..3 * i + 3];
                    let t = &tangent[4 * i..4 * i + 4];
                    PointLabel {
                        node: 1.0 - p[0],
                        kind,
                        line: k[0] >= k[1] && k[0] >= k[2],
                        tin: turned(t[0], t[1], self.heading[i]),
                        tout: turned(t[2], t[3], self.heading[i]),
                    }
                })
                .collect(),
        )
    }
}

/// Sine and cosine of each coordinate at pi, 2 pi, 4 pi and 8 pi: all the sines of x, its
/// cosines, then the same of y.
fn push_waves(out: &mut Vec<f32>, xy: [f32; 2]) {
    for v in xy {
        let at = [1.0f32, 2.0, 4.0, 8.0].map(|f| v * (f * std::f32::consts::PI));
        out.extend(at.map(DetMath::det_sin));
        out.extend(at.map(DetMath::det_cos));
    }
}

/// Probabilities from four scores.
fn softmax(score: &[f32]) -> [f32; 4] {
    let top = score.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
    let mut p = [0.0; 4];
    for (p, &s) in p.iter_mut().zip(score) {
        *p = (s - top).det_exp();
    }
    let sum: f32 = p.iter().sum();
    p.map(|v| v / sum)
}

/// The direction `(cos, sin)` given relative to `heading`, as a unit vector in the image
/// frame. The network's pair need not have unit length.
fn turned(cos: f32, sin: f32, heading: f32) -> Vec2 {
    let (s, c) = f64::from(heading).det_sin_cos();
    let (x, y) = (f64::from(cos), f64::from(sin));
    unit(Vec2 {
        x: x * c - y * s,
        y: x * s + y * c,
    })
    .unwrap_or(Vec2 { x: c, y: s })
}
