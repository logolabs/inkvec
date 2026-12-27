//! What the picture measured of an outline: one area for every pixel it crosses.
//!
//! The boundary solve leaves a polygon whose area inside every pixel is the picture's. Its
//! vertices are only its way of holding those areas: a row of them can zigzag without changing
//! a single pixel, and none of them knows where inside its pixel a corner is. So the polygon is
//! read here for its areas alone. It is cut wherever it leaves one pixel for the next, and
//! between two cuts lies a [cell](Cells): a stretch of outline of which exactly one number is
//! known, the area on its inner side.
//!
//! A pixel that the outline passes through twice still holds one number, for both passages
//! together. At a sharp tip the two passages are neighbours: everything between them becomes one
//! cell, whose area the picture does know. Along a thin stroke they are far apart, and each is
//! doubted for the other's sake.
//!
//! The areas are kept summed from the start of the outline ([`Cells::swept`]), so the area over
//! any run of pixels is the difference of two numbers, however long the run.

use crate::noise;
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Vec2};
use std::collections::HashMap;

/// Where the outline passes from one pixel into the next, and where a drawing is cut to be held
/// against it: along the line square to the outline there.
///
/// Not along the border itself, which an outline may cross at a grazing angle or follow. Of a
/// drawing `δ` away from the outline that puts at most half of `δ²` into the wrong cell.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    /// The place.
    pub at: Point,
    /// The direction the outline travels in there, of length 1.
    pub along: Vec2,
}

impl Cut {
    /// The direction square to the outline, in which places are counted.
    #[inline]
    pub fn across(&self) -> Vec2 {
        Vec2 {
            x: -self.along.y,
            y: self.along.x,
        }
    }
}

/// What a run of cells says of a straight line through it.
///
/// For a line a cell is as good as one point, the middle of its chord moved out by the area over
/// the chord's length, so a few sums tell what **any** line pays over **all** the cells of a run.
#[derive(Clone, Copy, Debug, Default)]
pub struct Straight {
    /// The sum of the weights.
    pub w: f64,
    /// The weighted sums of the points, seen from the cut the run starts at.
    pub x: f64,
    /// The same, of `y`.
    pub y: f64,
    /// The weighted sums of their products.
    pub xx: f64,
    /// The same.
    pub xy: f64,
    /// The same.
    pub yy: f64,
}

impl Straight {
    /// Add a run that is seen from a point `by` away from this one's.
    pub fn add(&mut self, o: &Self, by: Vec2) {
        self.xx += o.xx + 2.0 * by.x * o.x + by.x * by.x * o.w;
        self.xy += o.xy + by.x * o.y + by.y * o.x + by.x * by.y * o.w;
        self.yy += o.yy + 2.0 * by.y * o.y + by.y * by.y * o.w;
        self.x += o.x + by.x * o.w;
        self.y += o.y + by.y * o.w;
        self.w += o.w;
    }
}

/// What the pixels of a merged cell say of a smooth piece through it.
///
/// How far such a piece is from an arc through the two ends of the cell is next to a cubic along
/// it, given by four numbers: how far it is off at either end, how far on average, and by how much
/// it bends more on one side than on the other. The areas answer to those four in proportion, so
/// what the piece pays over **all** the pixels of the cell is a quadratic function of them, and
/// nothing is lost by merging the cells (`Invert/Merge.lean`).
#[derive(Clone, Copy, Debug)]
pub struct Calm {
    /// How long the arc is, px.
    pub long: f64,
    /// The directions of the arc at its two ends, radians.
    pub along: [f64; 2],
    /// What the arc itself pays, nats.
    pub own: f64,
    /// How that changes with the four numbers.
    pub slope: [f64; 4],
    /// And how that changes with them.
    pub curve: [[f64; 4]; 4],
    /// The least that any smooth piece pays.
    pub least: f64,
    /// The sum of the squared lengths of its passages, over the square of their sum: one over how
    /// many they are, if they are alike.
    pub even: f64,
}

impl Calm {
    /// What a piece pays that is off by `d`, and how that changes with the four numbers.
    #[inline]
    pub fn pays(&self, d: &[f64; 4]) -> (f64, [f64; 4]) {
        let mut g = self.slope;
        let mut cost = self.own;
        for i in 0..4 {
            let by: f64 = (0..4).map(|j| self.curve[i][j] * d[j]).sum();
            cost += d[i] * (self.slope[i] + 0.5 * by);
            g[i] += by;
        }
        (cost, g)
    }
}

/// What the picture says of an outline in one pixel.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    /// Where it is read: a side of the polygon, and how far along it, from 0 to 1.
    pub side: (usize, f64),
    /// The pixel. The polygon may pass by it: then it is the last of a corner's tip.
    pub pixel: (i64, i64),
    /// The area the outline cuts off there beyond the polygon, px², counted as a polygon's own
    /// is: positive if it is gone round counterclockwise with `y` pointing up.
    pub area: f64,
    /// How far off the area is that the two have together, px².
    pub doubt: f64,
}

/// An outline as the picture measured it.
#[derive(Clone, Debug)]
pub struct Cells {
    /// The cuts, in order along the outline. Cell `i` lies between cut `i` and cut `i + 1`. A
    /// closed outline is written twice round, so that a run of cells across its start is a run
    /// like any other: cut `i + n` is cut `i`, one lap later.
    pub cuts: Vec<Cut>,
    /// The area swept from the first point by the outline up to each cut, seen from the origin
    /// (half the sum of cross products), px².
    pub swept: Vec<f64>,
    /// The sum of the squared doubts of the cells before each cut, px⁴.
    pub doubt2: Vec<f64>,
    /// The pixels of each cell: the least and the most `x`, the least and the most `y`.
    pub boxes: Vec<[f64; 4]>,
    /// Whether the outline turns so much inside the cell that no one piece runs through it.
    pub sharp: Vec<bool>,
    /// What each cell says of a line through it, seen from its first cut.
    pub straight: Vec<Straight>,
    /// The largest turn a corner inside the cell can have, radians. Of a cell on its own nothing
    /// is known; the merged ones are smooth at a finer look.
    pub hides: Vec<f64>,
    /// How much the outline has turned up to each cut, radians, to the left if positive.
    pub turned: Vec<f64>,
    /// What each merged cell says beyond its area, once round; nothing if none are merged.
    pub calm: Vec<Option<Calm>>,
    /// What each few cells in a row leave of their areas ([`noise`]).
    pub(crate) uneven: Vec<Option<f64>>,
    /// The number of cells, once round.
    pub n: usize,
    /// Whether the outline closes on itself.
    pub closed: bool,
}

/// How far outside its cell a corner may seem to lie however well the areas are known, px.
const OUTSIDE: f64 = 0.1;

/// How far to either side the direction of the outline is read, px.
const LOOK: f64 = 1.0;

/// The least sine of the angle at which the outline may cross a border for the border to serve
/// as a cut: 25 degrees. One that is grazed is crossed nowhere in particular.
const STEEP: f64 = 0.42;

/// How many passages apart, at most, two passages through one pixel are taken for the two sides
/// of a tip.
const TIP: usize = 6;

/// How far apart the two sides of a tip are at most where they lie in neighbouring pixels, px, and
/// how far round the tip it is from the one to the other.
const NARROW: (f64, f64) = (1.2, 4.0);

/// The doubt of a passage whose pixel holds another one too, where that was not read, px².
const SHARED: f64 = 0.1;

/// How far a cut may lie from the smooth curve through its neighbours and still be given up: in
/// doubts of the cells beside it, and at least this many px.
const CALM: (f64, f64) = (3.0, 0.003);

/// How much the outline may turn over the cells around a cut that is given up: so many radians,
/// or so many times what the doubts of those cells turn it by, if that is more. Without the second
/// a very noisy outline stays in cells of a pixel, and the search takes fifty times as long.
const EVEN: (f64, f64) = (0.35, 2.0);

/// How many times over cells are joined two by two.
const LEVELS: usize = 8;

/// The grade of a cell with a corner in it, which is never joined.
const SHARP: usize = usize::MAX;

/// The shortest passage that is a cell of its own, px.
const SLIVER: f64 = 0.3;

/// How far a passage may bulge from its chord, as a share of the chord squared, before it is
/// taken to hold a corner. A quarter circle bulges by 0.14.
const TURNS: f64 = 0.16;

#[inline]
pub(crate) fn cross(a: Point, b: Point) -> f64 {
    a.x * b.y - a.y * b.x
}

/// A crossing of a pixel border, before it is decided which serve as cuts.
struct Crossing {
    cut: Cut,
    /// The distance along the outline.
    along: f64,
    swept: f64,
    /// The squared doubt of the passage that starts here.
    doubt2: f64,
    /// Whether that was read off the picture.
    read: bool,
    /// The pixel it is in, and that of the tip it has besides.
    pixel: (i64, i64),
    tip: Option<(i64, i64)>,
    /// The sine of the angle at which the border is crossed.
    steep: f64,
    keep: bool,
}

/// A polygon by the distance along it.
struct Way<'a> {
    points: &'a [Point],
    along: Vec<f64>,
    closed: bool,
}

impl Way<'_> {
    fn total(&self) -> f64 {
        self.along[self.along.len() - 1]
    }

    /// The side at a distance along, looked for from side `k`, and the point there.
    fn place(&self, s: f64, k: usize) -> (usize, Point) {
        let total = self.total();
        let s = if self.closed {
            s.rem_euclid(total)
        } else {
            s.clamp(0.0, total)
        };
        let sides = self.along.len() - 1;
        let mut k = k.min(sides - 1);
        while k > 0 && self.along[k] > s {
            k -= 1;
        }
        while k + 1 < sides && self.along[k + 1] < s {
            k += 1;
        }
        let (a, b) = (self.points[k], self.points[(k + 1) % self.points.len()]);
        let l = self.along[k + 1] - self.along[k];
        let u = if l > 0.0 {
            (s - self.along[k]) / l
        } else {
            0.0
        };
        (k, Point::new(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u))
    }
}

impl Cells {
    /// Cut an outline at the pixel borders. `readings` is what the picture says of it beyond its
    /// polygon, and `sigma` the doubt at each point of the area a pixel there holds where nothing
    /// was read, px²; pixel centres are at whole coordinates.
    pub fn new(points: &[Point], sigma: &[f64], readings: &[Reading], closed: bool) -> Self {
        let m = points.len();
        let sides = if closed { m } else { m.saturating_sub(1) };
        if sides < 2 {
            return Self::none(closed);
        }
        let mut along = Vec::with_capacity(sides + 1);
        along.push(0.0);
        for k in 0..sides {
            along.push(along[k] + points[k].dist(points[(k + 1) % m]));
        }
        let way = Way {
            points,
            along,
            closed,
        };
        let (mut all, mut lap) = crossings(&way);
        if all.len() < 3 {
            return Self::none(closed);
        }
        add(&way, readings, &mut all, &mut lap);
        share(&way, sigma, &mut all);
        merge_slivers(&way, &mut all);
        let mut out = Self::from_crossings(&all, lap, closed);
        out.uneven = noise::windows(&out);
        out
    }

    /// The same outline in a picture as noisy as `level` ([`noise::level`]), with its areas doubted
    /// that much more where they are worse than their doubts say.
    pub fn noisier(mut self, level: f64) -> Self {
        let raised = noise::raised(&self, level);
        if raised.iter().all(|&f| f == 1.0) {
            return self;
        }
        let was = std::mem::take(&mut self.doubt2);
        let mut sum = 0.0;
        self.doubt2.push(sum);
        for i in 1..was.len() {
            sum += raised[(i - 1) % self.n] * (was[i] - was[i - 1]);
            self.doubt2.push(sum);
        }
        self.weigh();
        self
    }

    /// The same areas, their squares doubted `by` times as much: a drawing may then stray from
    /// them the further to be the simpler. The same as if every price were `by` times as high.
    pub fn looser(mut self, by: f64) -> Self {
        if by == 1.0 {
            return self;
        }
        self.doubt2.iter_mut().for_each(|d| *d *= by);
        self.weigh();
        self
    }

    pub(crate) fn none(closed: bool) -> Self {
        Self {
            cuts: Vec::new(),
            swept: Vec::new(),
            doubt2: Vec::new(),
            boxes: Vec::new(),
            sharp: Vec::new(),
            straight: Vec::new(),
            hides: Vec::new(),
            turned: Vec::new(),
            calm: Vec::new(),
            uneven: Vec::new(),
            n: 0,
            closed,
        }
    }

    fn from_crossings(all: &[Crossing], lap: f64, closed: bool) -> Self {
        let kept: Vec<usize> = (0..all.len()).filter(|&i| all[i].keep).collect();
        let n = if closed {
            kept.len()
        } else {
            kept.len().saturating_sub(1)
        };
        if n == 0 {
            return Self::none(closed);
        }
        let laps = if closed { 2 * n + 1 } else { n + 1 };
        let mut out = Self {
            cuts: Vec::with_capacity(laps),
            swept: Vec::with_capacity(laps),
            doubt2: Vec::with_capacity(laps),
            boxes: Vec::with_capacity(laps),
            sharp: Vec::with_capacity(laps),
            straight: Vec::with_capacity(laps),
            hides: vec![f64::INFINITY; laps],
            turned: Vec::with_capacity(laps),
            calm: Vec::new(),
            uneven: Vec::new(),
            n,
            closed,
        };
        let (mut sum, mut turned) = (0.0, 0.0);
        for i in 0..laps {
            let q = i % kept.len();
            let c = &all[kept[q]];
            if let Some(b) = out.cuts.last() {
                let (u, v) = (b.along, c.cut.along);
                turned += u.cross(v).det_atan2(u.dot(v));
            }
            out.turned.push(turned);
            out.cuts.push(c.cut);
            out.swept.push(c.swept + lap * (i / kept.len()) as f64);
            out.doubt2.push(sum);
            // The passages up to the next cut: their doubts have nothing to do with each other.
            let next = if q + 1 < kept.len() {
                kept[q + 1]
            } else {
                kept[0] + all.len()
            };
            let mut b = [
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ];
            for p in kept[q]..next {
                let c = &all[p % all.len()];
                sum += c.doubt2;
                for (x, y) in std::iter::once(c.pixel).chain(c.tip) {
                    let (x, y) = (x as f64, y as f64);
                    b = [
                        b[0].min(x - 0.5),
                        b[1].max(x + 0.5),
                        b[2].min(y - 0.5),
                        b[3].max(y + 0.5),
                    ];
                }
            }
            out.boxes.push(b);
        }
        out.weigh();
        out
    }

    /// Hold the area of each cell against its doubt: whether there is a corner in it, and what it
    /// says of a line.
    fn weigh(&mut self) {
        self.sharp.clear();
        self.straight.clear();
        for i in 0..self.last() {
            let (e, x) = (self.cuts[i].at, self.cuts[i + 1].at);
            let bulge = self.area(i, i + 1) - 0.5 * cross(e, x);
            let doubt2 = self.doubt2[i + 1] - self.doubt2[i];
            self.sharp
                .push(bulge.abs() > TURNS * e.dist(x).powi(2) + (3.0 * doubt2.sqrt()).max(0.05));
            let v = x - e;
            let l2 = v.dot(v).max(1e-9);
            let q = Vec2 {
                x: 0.5 * v.x + v.y * bulge / l2,
                y: 0.5 * v.y - v.x * bulge / l2,
            };
            let w = l2 / doubt2;
            self.straight.push(Straight {
                w,
                x: w * q.x,
                y: w * q.y,
                xx: w * q.x * q.x,
                xy: w * q.x * q.y,
                yy: w * q.y * q.y,
            });
        }
    }

    /// Which cuts to keep for the same outline in fewer and longer cells ([`Cells::only`]).
    ///
    /// Where the outline is calm its neighbouring pixels say the same, so their cells are made
    /// one, two by two and level by level: a cut is given up if it lies on the smooth curve
    /// through the two cuts on either side of it, and no cell gets more than twice as long as the
    /// next. So cells stay as they are around anything that happens and grow with the distance
    /// from it: a few dozen are left of an outline, however large the picture.
    ///
    /// Areas and squared doubts add up, so nothing a drawing pays on the merged cells is more than
    /// it pays on all of them (`Invert/Merge.lean`): what is cheapest here is a lower bound there.
    pub fn merged(&self) -> Vec<usize> {
        let count = if self.closed { self.n } else { self.n + 1 };
        let mut kept: Vec<usize> = (0..count).collect();
        // How many times the cell after each cut has been doubled.
        let mut grade: Vec<usize> = (0..count)
            .map(|i| {
                if i < self.n && self.sharp[i] {
                    SHARP
                } else {
                    0
                }
            })
            .collect();
        for level in 0..LEVELS {
            let drop = self.spare(&kept, &grade, level);
            if !drop.contains(&true) {
                break;
            }
            let m = kept.len();
            for j in 0..m {
                if drop[j] {
                    grade[(j + m - 1) % m] = level + 1;
                }
            }
            let mut j = 0;
            grade.retain(|_| {
                j += 1;
                !drop[j - 1]
            });
            j = 0;
            kept.retain(|_| {
                j += 1;
                !drop[j - 1]
            });
        }
        kept
    }

    /// Which of the cuts `kept` can be given up at a level of merging, no two of them neighbours.
    fn spare(&self, kept: &[usize], grade: &[usize], level: usize) -> Vec<bool> {
        let m = kept.len();
        let mut drop = vec![false; m];
        if m < 8 {
            return drop;
        }
        let range = if self.closed { 0..m } else { 2..m - 2 };
        for j in range {
            let near = |k: usize| (j + m + k - 2) % m;
            // The cells before and after are this long, and those beyond them no shorter.
            let of = [grade[near(0)], grade[near(1)], grade[j], grade[near(3)]];
            // The first cut stays, for the laps to start at.
            if kept[j] == 0
                || of[1] != level
                || of[2] != level
                || of.iter().any(|&g| g < level || g == SHARP)
                || drop[near(1)]
                || drop[near(3)]
            {
                continue;
            }
            let at = |k: usize| self.cuts[kept[near(k)]].at;
            let c = self.cuts[kept[j]].at;
            let q = [at(0), at(1), at(3), at(4)];
            let (l1, l2) = (c.dist(q[1]), c.dist(q[2]));
            let s = [-l1 - q[1].dist(q[0]), -l1, l2, l2 + q[2].dist(q[3])];
            let mut to = Vec2 { x: 0.0, y: 0.0 };
            for i in 0..4 {
                let w: f64 = (0..4)
                    .filter(|&k| k != i)
                    .map(|k| s[k] / (s[k] - s[i]))
                    .product();
                to.x += w * (q[i].x - c.x);
                to.y += w * (q[i].y - c.y);
            }
            let along = q[2] - q[1];
            let off = along.cross(to).abs() / along.norm().max(1e-9);
            let (u, v) = (q[1] - q[0], q[3] - q[2]);
            let turn = u.cross(v).det_atan2(u.dot(v)).abs();
            // An area that is off by `d` over a length `l` moves the ends of a cell by `d / l`,
            // and turns it by as much over `l` again; so for the cells on both sides.
            let (a, b) = (kept[near(1)], kept[near(3)]);
            let b = if b < a { b + self.n } else { b };
            let d2 = 0.5 * (self.doubt2[b] - self.doubt2[a]);
            let chance = 2.0 * d2.sqrt() / (0.5 * (l1 + l2)).powi(2).max(1e-9);
            let most = EVEN.0.max(EVEN.1 * chance);
            drop[j] = turn < most && off < self.even(kept[j] - 1..kept[j] + 1);
        }
        drop
    }

    /// How far off a cut may lie among these cells and still pass for calm, px.
    fn even(&self, of: std::ops::Range<usize>) -> f64 {
        let doubt = ((self.doubt2[of.end] - self.doubt2[of.start]) / of.len() as f64).sqrt();
        (CALM.0 * doubt).max(CALM.1)
    }

    /// The outline cut only at some of its cuts.
    pub fn only(&self, kept: &[usize]) -> Self {
        let n = if self.closed {
            kept.len()
        } else {
            kept.len().saturating_sub(1)
        };
        if n == 0 {
            return Self::none(self.closed);
        }
        let laps = if self.closed { 2 * n + 1 } else { n + 1 };
        let old = |i: usize| kept[i % kept.len()] + self.n * (i / kept.len());
        let mut out = Self {
            cuts: Vec::with_capacity(laps),
            swept: Vec::with_capacity(laps),
            doubt2: Vec::with_capacity(laps),
            boxes: Vec::with_capacity(laps),
            sharp: Vec::with_capacity(laps),
            straight: Vec::with_capacity(laps),
            hides: Vec::with_capacity(laps),
            turned: Vec::with_capacity(laps),
            calm: Vec::with_capacity(n),
            uneven: Vec::new(),
            n,
            closed: self.closed,
        };
        for i in 0..n {
            let (a, b) = (old(i), old(i + 1));
            out.calm.push(if b > a + 1 {
                crate::arc::calm(self, a, b)
            } else {
                None
            });
        }
        for i in 0..laps {
            let k = old(i);
            out.cuts.push(self.cuts[k]);
            out.swept.push(self.swept[k]);
            out.doubt2.push(self.doubt2[k]);
            out.turned.push(self.turned[k]);
            if i + 1 < laps {
                let next = old(i + 1);
                out.boxes.extend(self.pixels(k, next));
                out.sharp.push((k..next).any(|q| self.sharp[q % self.n]));
                let from = self.cuts[k].at;
                let mut line = Straight::default();
                for q in k..next {
                    line.add(&self.straight[q], self.cuts[q].at - from);
                }
                out.straight.push(line);
                // A corner in the middle of what was joined last lies a sixth of the length times
                // its turn off the smooth curve through the cuts around it.
                let long = from.dist(self.cuts[next].at).max(1e-9);
                out.hides.push(if next == k + 1 {
                    f64::INFINITY
                } else {
                    12.0 * self.even(k..next) / long
                });
            }
        }
        out
    }

    /// How far out of the pixels of cells `a..b` a corner may seem to lie, px. A tip of 53 degrees
    /// that reaches `d` px into the next pixel covers d²/2 of it, which shows once it is more than
    /// that is in doubt.
    pub(crate) fn past(&self, a: usize, b: usize) -> f64 {
        let doubt2 = (a..b)
            .map(|i| self.doubt2[i + 1] - self.doubt2[i])
            .fold(0.0, f64::max);
        (2.0 * doubt2.sqrt()).sqrt().max(OUTSIDE)
    }

    /// What cell `i` says of a piece through it beyond its area, if it is a merged one.
    #[inline]
    pub fn calm(&self, i: usize) -> Option<&Calm> {
        self.calm.get(i % self.n)?.as_ref()
    }

    /// The least any smooth way through cell `i` pays for what its area does not tell.
    #[inline]
    pub fn least(&self, i: usize) -> f64 {
        self.calm(i).map_or(0.0, |c| c.least)
    }

    /// The area the outline sweeps over cells `a..b`, closed along the borders to the origin.
    #[inline]
    pub fn area(&self, a: usize, b: usize) -> f64 {
        self.swept[b] - self.swept[a]
    }

    /// How far from cut `i` a smooth joint that is put there really is, px, between two pieces
    /// that bend by `bend` more or less than each other. It may be anywhere in the cells on either
    /// side; but one piece run on for `s` in place of the other leaves `bend · s³/6` too much area
    /// there, which has to stay within the doubt of the cell.
    #[inline]
    pub fn off(&self, i: usize, bend: f64) -> f64 {
        let side = |a: usize| {
            let long = 0.3 * self.cuts[a].at.dist(self.cuts[a + 1].at);
            let doubt = (self.doubt2[a + 1] - self.doubt2[a]).sqrt();
            // The cube root is only wanted where it is the smaller of the two.
            if long.powi(3) * bend <= 6.0 * doubt {
                long
            } else {
                (6.0 * doubt / bend).det_cbrt()
            }
        };
        let before = if i > 0 { side(i - 1) } else { 0.0 };
        let after = if i < self.last() { side(i) } else { 0.0 };
        before.max(after)
    }

    /// The box around the pixels of the cells from cut `a` to cut `b`: its least and most `x`, and
    /// its least and most `y`.
    pub(crate) fn pixels(&self, a: usize, b: usize) -> Option<[f64; 4]> {
        (a..b).map(|k| self.boxes[k % self.n]).reduce(|p, q| {
            [
                p[0].min(q[0]),
                p[1].max(q[1]),
                p[2].min(q[2]),
                p[3].max(q[3]),
            ]
        })
    }

    /// The last cut there is.
    #[inline]
    pub fn last(&self) -> usize {
        self.cuts.len().saturating_sub(1)
    }
}

/// Every place where the outline crosses a pixel border, and the area it sweeps in one lap. An
/// open outline begins and ends with its own ends.
fn crossings(way: &Way) -> (Vec<Crossing>, f64) {
    let m = way.points.len();
    let sides = way.along.len() - 1;
    let mut all: Vec<Crossing> = Vec::new();
    let unit = |d: Vec2| {
        let l = d.norm().max(1e-12);
        Vec2 {
            x: d.x / l,
            y: d.y / l,
        }
    };
    let end = |at: Point, d: Vec2, along: f64, swept: f64| Crossing {
        cut: Cut { at, along: unit(d) },
        along,
        swept,
        doubt2: 0.0,
        read: false,
        pixel: (0, 0),
        tip: None,
        steep: 1.0,
        keep: true,
    };
    if !way.closed {
        let from = way.points[0];
        all.push(end(from, way.place(LOOK, 0).1 - from, 0.0, 0.0));
    }
    let mut swept = 0.0;
    let mut hits: Vec<(f64, bool)> = Vec::new();
    for k in 0..sides {
        let (a, b) = (way.points[k], way.points[(k + 1) % m]);
        hits.clear();
        borders(a.x, b.x, |u| hits.push((u, true)));
        borders(a.y, b.y, |u| hits.push((u, false)));
        hits.sort_by(|p, q| p.0.total_cmp(&q.0));
        for &(u, upright) in &hits {
            let s = way.along[k] + u * (way.along[k + 1] - way.along[k]);
            if !way.closed && (s < 1e-9 || s > way.total() - 1e-9) {
                continue;
            }
            let d = way.place(s + LOOK, k).1 - way.place(s - LOOK, k).1;
            let across = if upright { d.x.abs() } else { d.y.abs() };
            let at = Point::new(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u);
            all.push(Crossing {
                cut: Cut { at, along: unit(d) },
                along: s,
                swept: swept + 0.5 * cross(a, at),
                doubt2: 0.0,
                read: false,
                pixel: (0, 0),
                tip: None,
                steep: across / d.norm().max(1e-9),
                keep: across >= STEEP * d.norm() && d.norm() > 0.5 * LOOK,
            });
        }
        swept += 0.5 * cross(a, b);
    }
    if !way.closed {
        let total = way.total();
        let to = way.points[m - 1];
        all.push(end(
            to,
            to - way.place(total - LOOK, sides - 1).1,
            total,
            swept,
        ));
    }
    (all, swept)
}

/// Add what the picture says beyond the polygon to the passages it says it of.
fn add(way: &Way, readings: &[Reading], all: &mut [Crossing], lap: &mut f64) {
    let count = all.len();
    let mut more = vec![0.0; count + 1];
    for r in readings {
        let (k, u) = r.side;
        if k + 1 >= way.along.len() {
            continue;
        }
        let s = way.along[k] + u * (way.along[k + 1] - way.along[k]);
        // The passage it belongs to starts at the last crossing before it.
        let next = all.partition_point(|c| c.along <= s);
        more[next] += r.area;
        let here = &mut all[(next + count - 1) % count];
        here.doubt2 += r.doubt * r.doubt;
        let at = way.place(s, k).1;
        if (at.x.round() as i64, at.y.round() as i64) == r.pixel {
            here.read = true;
        } else {
            here.tip = Some(r.pixel);
        }
    }
    let mut sum = 0.0;
    for (c, more) in all.iter_mut().zip(&more) {
        sum += more;
        c.swept += sum;
    }
    *lap += sum + more[count];
}

/// Give every passage its doubt, make one cell of what lies between the two sides of a tip, and
/// doubt a passage that shares its pixel with a distant one.
fn share(way: &Way, sigma: &[f64], all: &mut [Crossing]) {
    let count = all.len();
    let passages = if way.closed { count } else { count - 1 };
    let total = way.total();
    let mut in_pixel: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(passages);
    let mut k = 0;
    for p in 0..passages {
        let (s, next) = (all[p].along, all[(p + 1) % count].along);
        let len = if next >= s {
            next - s
        } else {
            next + total - s
        };
        let (side, mid) = way.place(s + 0.5 * len, k);
        k = side;
        if !all[p].read {
            all[p].doubt2 += sigma[side].max(sigma[(side + 1) % sigma.len()]).powi(2);
        }
        all[p].pixel = (mid.x.round() as i64, mid.y.round() as i64);
        in_pixel.entry(all[p].pixel).or_default().push(p);
    }
    for of in in_pixel.values().filter(|of| of.len() > 1) {
        for (i, &p) in of.iter().enumerate() {
            for &q in &of[i + 1..] {
                let ahead = q - p;
                let round = if way.closed { count - ahead } else { count };
                if ahead <= TIP {
                    for c in all.iter_mut().take(q + 1).skip(p + 1) {
                        c.keep = false;
                    }
                } else if round <= TIP {
                    for c in q + 1..=p + count {
                        all[c % count].keep = false;
                    }
                } else {
                    for c in [p, q] {
                        if !all[c].read {
                            all[c].doubt2 = all[c].doubt2.max(SHARED * SHARED);
                        }
                    }
                    continue;
                }
                // What was read of one side of a tip is of both.
                if all[p].read != all[q].read {
                    let other = if all[p].read { q } else { p };
                    all[other].doubt2 = 0.0;
                }
            }
        }
    }
    // The two sides may also lie in pixels side by side.
    for p in 0..if count > 4 * TIP { count } else { 0 } {
        for q in p + 2..=p + TIP {
            if q >= count && !way.closed {
                break;
            }
            let (from, to) = (&all[p], &all[q % count]);
            if (to.along - from.along).rem_euclid(total) > NARROW.1 {
                break;
            }
            let back = from.cut.along.dot(to.cut.along) < -0.8;
            if back && from.cut.at.dist(to.cut.at) < NARROW.0 {
                (p + 1..q).for_each(|c| all[c % count].keep = false);
            }
        }
    }
    if !way.closed {
        all[0].keep = true;
        all[count - 1].keep = true;
    }
}

/// Where the outline only clips the corner of a pixel, the cell says nothing its neighbours do
/// not: it is joined to one of them, across the border that is crossed less squarely.
fn merge_slivers(way: &Way, all: &mut [Crossing]) {
    let kept: Vec<usize> = (0..all.len()).filter(|&i| all[i].keep).collect();
    let total = way.total();
    let n = kept.len();
    for i in 0..n {
        let (p, q) = (kept[i], kept[(i + 1) % n]);
        if !way.closed && i + 1 == n || !all[p].keep || !all[q].keep {
            continue;
        }
        let (s, next) = (all[p].along, all[q].along);
        let len = if next >= s {
            next - s
        } else {
            next + total - s
        };
        if len >= SLIVER {
            continue;
        }
        let end = |c: usize| !way.closed && (c == 0 || c + 1 == all.len());
        let drop = if end(p) || !end(q) && all[q].steep < all[p].steep {
            q
        } else {
            p
        };
        if !end(drop) {
            all[drop].keep = false;
        }
    }
}

/// The parameters, from 0 up to but not including 1, at which a coordinate running from `a` to
/// `b` passes a pixel border (half a pixel off a whole number).
fn borders(a: f64, b: f64, mut found: impl FnMut(f64)) {
    if a == b {
        return;
    }
    let (lo, hi) = (a.min(b), a.max(b));
    let mut line = (lo - 0.5).ceil() + 0.5;
    while line <= hi {
        let u = (line - a) / (b - a);
        if (0.0..1.0).contains(&u) {
            found(u);
        }
        line += 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arc::{round, ArcRun};
    use crate::piece::{CubicRun, LineRun};
    use crate::price::Kind;
    use crate::tests::{line, measured, polygon};

    /// `Invert/Merge.lean`, `merged_le`, and that next to nothing is lost by it: over a whole
    /// outline with noise on it, the best piece pays on the merged cells what it pays on all of
    /// them. A curve that hid some of its noise there would be preferred to lines that do not.
    #[test]
    fn a_piece_pays_on_merged_cells_what_it_pays_on_all() {
        let p = |x: f64, y: f64| Point::new(x, y);
        let shapes = [
            line(p(3.2, 7.1), p(118.4, 41.9)),
            (
                Kind::Round,
                false,
                false,
                round(p(3.2, 7.1), p(98.4, 71.9), 0.7),
            ),
            (
                Kind::Cubic,
                false,
                false,
                [p(3.2, 7.1), p(52.0, 3.0), p(81.0, 66.0), p(119.4, 52.3)],
            ),
        ];
        for (seed, shape) in shapes.into_iter().enumerate() {
            let (all, noise) = measured(&[shape], false, (0.03, 0.03), seed as u64);
            let few = all.only(&all.merged());
            assert!(2 * few.n < all.n, "{} of {}", few.n, all.n);
            let pays = |cells: &Cells| match shape.0 {
                Kind::Line => {
                    let mut run = LineRun::new(0);
                    (0..cells.n).for_each(|_| _ = run.grow(cells));
                    run.fit(cells).misfit
                }
                Kind::Round => {
                    ArcRun::along(cells, 0, cells.last())
                        .fit(cells)
                        .unwrap()
                        .misfit
                }
                Kind::Cubic => {
                    let mut run = CubicRun::along(cells, 0, cells.last(), &shape.3);
                    run.fit(cells, 1e3).unwrap().misfit
                }
            };
            let (whole, part) = (pays(&all), pays(&few));
            assert!(
                whole < noise + 0.1,
                "{:?}: {whole} against {noise}",
                shape.0
            );
            assert!(
                (whole - part).abs() < 0.03 * whole,
                "{:?}: {part} of {whole}",
                shape.0
            );
        }
    }

    /// The tip of a wedge turns inside its cell, whatever the noise, and nothing but a corner does.
    #[test]
    fn noise_is_not_taken_for_a_corner() {
        let wedge = polygon(&[(5.3, 6.1), (45.2, 14.8), (6.9, 22.4)]);
        for seed in 0..8 {
            let (cells, _) = measured(&wedge, true, (0.05, 0.05), seed);
            let near = |i: usize, k: usize| cells.cuts[i].at.dist(wedge[k].3[0]) < 5.0;
            let sharp: Vec<usize> = (0..cells.n).filter(|&i| cells.sharp[i]).collect();
            assert!(sharp.iter().any(|&i| near(i, 1)), "{seed}");
            assert!(sharp.iter().all(|&i| (0..3).any(|k| near(i, k))), "{seed}");
        }
    }
    /// Where the border between two rows of pixels runs up into a tip, its two sides are cut apart
    /// a pixel at a time, a tenth of a pixel from each other. Next to the end they are one cell.
    #[test]
    fn the_two_sides_of_a_tip_are_one_cell() {
        let leaf = polygon(&[(4.2, 11.1), (45.3, 14.5), (4.2, 17.9)]);
        let (cells, _) = measured(&leaf, true, (0.01, 0.01), 0);
        let tip = leaf[1].3[0];
        let near = cells.cuts[..cells.n].iter().map(|c| c.at.dist(tip));
        let near = near.fold(f64::INFINITY, f64::min);
        assert!((1.0..3.0).contains(&near), "{near}");
    }
}
