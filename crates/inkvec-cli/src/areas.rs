//! The boundaries drawn from their areas: the bridge to `inkvec_invert`.

use inkvec_core::math::DetMath;
use inkvec_core::{Point, Polyline};
use inkvec_fit::curves::Segment;
use inkvec_fit::FittedPath;
use inkvec_invert::{Drawing, Drawn, Hold, Prices};
use inkvec_trace::boundary_opt::{Reading, Solved};
use inkvec_trace::planar::PlanarMap;
use inkvec_trace::symmetry::{Mirror, Symmetry};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

/// Whether the boundaries are drawn from their areas.
pub(crate) fn wanted() -> bool {
    inkvec_core::env::flag("INKVEC_AREAS")
}

/// How far off the solve may have put a junction, px. It only knows the mixture of three colours
/// in one pixel; where the outlines cross is told by how they run outside it.
const JUNCTION: f64 = 0.1;

/// How far from its polygon an outline may cross the axis it is a mirror image about, px.
const APEX: f64 = 0.5;

/// How near two places are the same, px.
const SAME: f64 = 1e-6;

/// The boundaries of a map, to be drawn from their areas.
///
/// Boundaries that meet are first drawn each on its own, and each says where it would end and how
/// sure it is of that. Where most of them agree is the junction, and there they are held.
pub(crate) struct Areas<'a> {
    map: &'a PlanarMap,
    solved: &'a [Solved],
    /// What a drawing costs in a picture of this size.
    prices: Prices,
    /// The junctions.
    nodes: HashMap<u32, Junction>,
    /// The boundaries as they are drawn, but for those that no drawing meets and those that are
    /// their own mirror image.
    drawn: Vec<Option<FittedPath>>,
}

/// Where boundaries meet, and which two of them run on into one another there.
#[derive(Clone, Copy, Debug)]
struct Junction {
    at: Point,
    /// The two, each by its number and by whether it ends there, and the direction in which the
    /// first of them leaves, radians; the other leaves the opposite way.
    through: Option<([(usize, bool); 2], f64)>,
}

/// What a boundary says of a junction it runs to: where it would have it, seen from where the
/// solve put it, and in which direction it leaves; and how sure it is.
#[derive(Clone, Copy)]
struct Voice {
    /// The boundary, and whether the junction is at its end; nothing for a mirror image's.
    of: Option<(usize, bool)>,
    says: [f64; 3],
    /// The covariance of these.
    spread: [[f64; 3]; 3],
}

impl Voice {
    /// As the mirror image has it.
    fn turned(&self, m: Mirror) -> Self {
        let (flip, angle) = match m {
            Mirror::V(_) => ([-1.0, 1.0, -1.0], PI - self.says[2]),
            Mirror::H(_) => ([1.0, -1.0, -1.0], -self.says[2]),
            Mirror::Rot180(..) => ([-1.0, -1.0, 1.0], PI + self.says[2]),
        };
        let mut out = *self;
        out.of = None;
        out.says = [flip[0] * self.says[0], flip[1] * self.says[1], angle];
        for (i, row) in out.spread.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v *= flip[i] * flip[j];
            }
        }
        out
    }

    /// The certainty of the place and the direction together, but for what `own` says of the place.
    fn sure(&self, own: [f64; 2]) -> [[f64; 3]; 3] {
        let mut c = self.spread;
        c[0][0] += STEADY * STEADY;
        c[1][1] += STEADY * STEADY;
        c[2][2] += STEADY * STEADY;
        let mut w = inverse3(&c);
        for (i, own) in own.into_iter().enumerate() {
            w[i][i] = (w[i][i] - own).max(0.0);
        }
        w
    }
}

/// The least doubt that is reckoned with, px and radians.
const STEADY: f64 = 1e-5;

/// Where two boundaries of those that meet run on into one another, the odds that they do and the
/// range of bends if they do not: of the artists' junctions between longer pieces, four in five
/// bend by less than what the picture leaves in doubt, and the rest by anything up to a right
/// angle. Two that bend by `d ± s` radians are taken to run on when `d²/2s²` is less than
/// `ln(RUNS_ON / s)`.
const RUNS_ON: f64 = 5.0;

/// How much likelier a direction along an axis is where two curves run on into one another, nats.
const AXIS: f64 = 2.2;

/// The normal equations of what several voices say of one place and direction.
#[derive(Clone, Copy, Default)]
struct Said {
    sure: [[f64; 3]; 3],
    pull: [f64; 3],
    /// Twice what they disagree by where the place is the solve's.
    square: f64,
}

impl Said {
    fn add(&mut self, w: &[[f64; 3]; 3], says: [f64; 3]) {
        for i in 0..3 {
            let mut p = 0.0;
            for j in 0..3 {
                self.sure[i][j] += w[i][j];
                p += w[i][j] * says[j];
            }
            self.pull[i] += p;
            self.square += p * says[i];
        }
    }

    /// What suits all of them best, what they still disagree by, nats, and the covariance.
    fn agreed(&self) -> ([f64; 3], f64, [[f64; 3]; 3]) {
        let c = inverse3(&self.sure);
        let x = [0, 1, 2].map(|i| (0..3).map(|j| c[i][j] * self.pull[j]).sum());
        let left = self.square - (0..3).map(|i| x[i] * self.pull[i]).sum::<f64>();
        (x, 0.5 * left.max(0.0), c)
    }
}

/// The certainty of the place alone.
fn of_place(spread: &[[f64; 3]; 3], own: [f64; 2]) -> [[f64; 3]; 3] {
    let e = STEADY * STEADY;
    let (a, b, c) = (spread[0][0] + e, spread[0][1], spread[1][1] + e);
    let det = a * c - b * b;
    [
        [(c / det - own[0]).max(0.0), -b / det, 0.0],
        [-b / det, (a / det - own[1]).max(0.0), 0.0],
        [0.0; 3],
    ]
}

/// The inverse of a symmetric matrix with a positive diagonal.
fn inverse3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let co = |i: usize, j: usize| {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let (c, d) = ((j + 1) % 3, (j + 2) % 3);
        m[a][c] * m[b][d] - m[a][d] * m[b][c]
    };
    let det = m[0][0] * co(0, 0) + m[0][1] * co(0, 1) + m[0][2] * co(0, 2);
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| co(j, i) / det))
}

/// The turn from direction `a` to direction `b`, radians, the short way round.
fn turn(a: f64, b: f64) -> f64 {
    let d = b - a;
    d - 2.0 * PI * (d / (2.0 * PI)).round()
}

/// How the voices at a junction agree best: where it is, seen from the solve's, and which two of
/// them run on into one another, if any, with the direction in which the first leaves. `own` is
/// how sure the solve is.
fn settle(voices: &[Voice], own: [f64; 2]) -> ([f64; 2], Option<(usize, usize, f64)>) {
    let solve = [[own[0], 0.0, 0.0], [0.0, own[1], 0.0], [0.0; 3]];
    let mut apart = Said::default();
    apart.add(&solve, [0.0; 3]);
    for v in voices {
        apart.add(&of_place(&v.spread, own), v.says);
    }
    // Nothing is said of a direction.
    apart.sure[2][2] = 1.0;
    let (place, cost, _) = apart.agreed();
    let mut best = (0.0, [place[0], place[1]], None);
    for i in (0..voices.len()).filter(|&i| voices[i].of.is_some()) {
        for j in (0..i).filter(|&j| voices[j].of.is_some()) {
            let (a, b) = (voices[i].says[2], voices[j].says[2] + PI);
            // Everything is reckoned from the first's direction; a mirror image's voice goes
            // with whichever of the two it is near.
            let mut all = Said::default();
            all.add(&solve, [0.0; 3]);
            let mut loose = 0.0;
            for (k, v) in voices.iter().enumerate() {
                let near = |of: usize| turn(voices[of].says[2], v.says[2]).abs();
                let with = if k == i || v.of.is_none() && near(i) < SAME_WAY.min(near(j)) {
                    Some(turn(a, v.says[2]))
                } else if k == j || v.of.is_none() && near(j) < SAME_WAY {
                    Some(turn(a, v.says[2] + PI))
                } else {
                    None
                };
                match with {
                    Some(d) => {
                        let w = v.sure(own);
                        if k == i || k == j {
                            loose += 1.0 / w[2][2];
                        }
                        all.add(&w, [v.says[0], v.says[1], d]);
                    }
                    None => all.add(&of_place(&v.spread, own), v.says),
                }
            }
            if turn(a, b).abs() > 0.5 * PI {
                continue;
            }
            let (mut x, joined, c) = all.agreed();
            let gain = (RUNS_ON / loose.sqrt()).det_ln() - (joined - cost).max(0.0);
            if gain <= best.0 {
                continue;
            }
            // Along an axis, if that is about as good.
            let quarter = 0.5 * PI;
            let level = [i, j]
                .into_iter()
                .find(|&k| voices[k].spread[2][2] < STEADY * STEADY);
            let to = match level {
                Some(k) if k == i => a,
                Some(_) => b,
                None => ((a + x[2]) / quarter).round() * quarter,
            };
            let off = turn(a + x[2], to);
            let mut along = a + x[2];
            if level.is_some() || 0.5 * off * off / c[2][2] < AXIS {
                let s = off / c[2][2];
                (0..3).for_each(|k| x[k] += s * c[k][2]);
                along = to;
            }
            best = (gain, [x[0], x[1]], Some((i, j, along)));
        }
    }
    (best.1, best.2)
}

/// How near the directions of a boundary and of its mirror image's image are the same, radians.
const SAME_WAY: f64 = 0.35;

impl<'a> Areas<'a> {
    /// Draw every boundary but those `skip` names.
    pub(crate) fn new(
        map: &'a PlanarMap,
        solved: &'a [Solved],
        symmetry: &Symmetry,
        skip: impl Fn(usize) -> bool + Sync,
    ) -> Self {
        let mut out = Self {
            map,
            solved,
            prices: Prices::at(map.width.min(map.height) as f64),
            nodes: HashMap::new(),
            drawn: Vec::new(),
        };
        let first: Vec<Option<Drawn>> = (map.edges.par_iter().zip(solved).enumerate())
            .map(|(k, (e, s))| {
                if skip(k) || s.points.len() < 2 {
                    return None;
                }
                let ends = if e.closed {
                    [[0.0; 2]; 2]
                } else {
                    ends_of(s).map(|p| out.free(p))
                };
                outline(
                    &s.points,
                    &e.sigma,
                    &s.readings,
                    e.closed,
                    ends,
                    &out.prices,
                )
            })
            .collect();
        out.nodes = out.meet(&first, symmetry);
        out.drawn = (first.into_par_iter().enumerate())
            .map(|(k, d)| {
                let d = d.filter(|_| symmetry.self_mirrors(k).is_empty())?;
                Some(match d.ends {
                    None => path(&d.drawing, true),
                    Some(_) => path(&d.hold(out.holds(k)), false),
                })
            })
            .collect();
        out
    }

    /// Boundary `k`, or nothing when no drawing meets it.
    pub(crate) fn take(&self, k: usize) -> Option<FittedPath> {
        self.drawn[k].clone()
    }

    /// Boundary `k` as it was measured, from junction to junction.
    pub(crate) fn polyline(&self, k: usize) -> Polyline {
        let e = &self.map.edges[k];
        let mut points = self.solved[k].points.clone();
        if !e.closed {
            let last = points.len() - 1;
            [points[0], points[last]] = self.ends(k);
        }
        Polyline::new(points, e.sigma.clone(), e.closed)
    }

    /// The part `p` of boundary `k` that lies between the axes it is a mirror image about, or all
    /// of it.
    pub(crate) fn part(&self, k: usize, p: &Polyline, mirrors: &[Mirror]) -> Option<FittedPath> {
        let whole = self.polyline(k);
        let cut: Vec<Mirror> = mirrors
            .iter()
            .copied()
            .filter(|m| m.is_axis() && !p.closed && one_side(p, *m))
            .collect();
        let readings = readings_on(&whole, &self.solved[k].readings, p, &cut);
        let doubt = |at: Point| {
            let mut free = [0.0; 2];
            for m in &cut {
                if off(*m, at).abs() < SAME && !self.ends_at(k, at) {
                    free = if matches!(m, Mirror::V(_)) {
                        [0.0, APEX]
                    } else {
                        [APEX, 0.0]
                    };
                }
            }
            free
        };
        let at = [p.points[0], p.points[p.points.len() - 1]];
        let mut d = outline(
            &p.points,
            &p.sigma,
            &readings,
            p.closed,
            at.map(doubt),
            &self.prices,
        )?;
        // The way boundary `k` runs through the junctions.
        let mut holds = [Hold::default(); 2];
        if !self.map.edges[k].closed {
            for (h, (n, at)) in holds.iter_mut().zip(at.into_iter().enumerate()) {
                for (e, whole) in self
                    .ends(k)
                    .into_iter()
                    .zip(self.holds(k))
                    .enumerate()
                    .map(|(i, x)| ((i, x.0), x.1))
                {
                    if e.1.dist(at) < SAME {
                        // The part may run the other way round.
                        h.along = whole.along.map(|a| if e.0 == n { a } else { a + PI });
                    }
                }
            }
        }
        if holds.iter().any(|h| h.along.is_some()) {
            d.drawing = d.clone().hold(holds);
        }
        Some(path(&d.drawing, p.closed))
    }

    /// Whether boundary `k` ends at `at`.
    fn ends_at(&self, k: usize, at: Point) -> bool {
        !self.map.edges[k].closed && self.ends(k).iter().any(|e| e.dist(at) < SAME)
    }

    /// Let a path of boundary `k` that was drawn otherwise end where the boundary does.
    pub(crate) fn attach(&self, k: usize, mut path: FittedPath) -> FittedPath {
        if self.map.edges[k].closed {
            return path;
        }
        let [from, to] = self.ends(k);
        let holds = self.holds(k);
        // A handle goes with its end, and if it only just misses the way the boundary runs on
        // through the junction it is turned to that.
        let by = |c: Point, a: Point, b: Point, along: Option<f64>, way: f64| {
            let h = c - a;
            let h = match along {
                Some(t) if turn(t, (way * h.y).det_atan2(way * h.x)).abs() < NEARLY => {
                    let (s, c) = t.det_sin_cos();
                    let l = way * h.norm();
                    inkvec_core::Vec2 { x: l * c, y: l * s }
                }
                _ => h,
            };
            Point::new(b.x + h.x, b.y + h.y)
        };
        if let Some(Segment::Cubic(c, _, _)) = path.segments.first_mut() {
            *c = by(*c, path.start, from, holds[0].along, 1.0);
        }
        path.start = from;
        match path.segments.last_mut() {
            Some(Segment::Cubic(_, c, end)) => {
                *c = by(*c, *end, to, holds[1].along, -1.0);
                *end = to;
            }
            Some(Segment::Line(end) | Segment::Arc { end, .. }) => *end = to,
            None => {}
        }
        path
    }

    /// The two junctions boundary `k` runs between.
    fn ends(&self, k: usize) -> [Point; 2] {
        let e = &self.map.edges[k];
        let [p, q] = ends_of(&self.solved[k]);
        let at = |node: u32, home: Point| self.nodes.get(&node).map_or(home, |j| j.at);
        [at(e.start_node, p), at(e.end_node, q)]
    }

    /// What boundary `k` is held to at its two ends.
    fn holds(&self, k: usize) -> [Hold; 2] {
        let e = &self.map.edges[k];
        let ends = self.ends(k);
        [(e.start_node, false), (e.end_node, true)].map(|(node, end)| {
            let through = self.nodes.get(&node).and_then(|j| j.through);
            Hold {
                at: Some(ends[usize::from(end)]),
                along: through.and_then(|(pair, out)| {
                    let i = pair.iter().position(|&p| p == (k, end))?;
                    // Against the way it leaves, if it is at its end, and so for the second.
                    Some(if end == (i == 1) { out } else { out + PI })
                }),
            }
        })
    }

    /// The doubt of a junction, by coordinate: one on the picture's frame stays there.
    fn free(&self, p: Point) -> [f64; 2] {
        let on =
            |c: f64, side: usize| (c + 0.5).abs() < SAME || (c - side as f64 + 0.5).abs() < SAME;
        [on(p.x, self.map.width), on(p.y, self.map.height)]
            .map(|on| if on { 0.0 } else { JUNCTION })
    }

    /// Where the boundaries that meet would have their junctions, mirror images alike, and which
    /// of them run on into one another there.
    fn meet(&self, first: &[Option<Drawn>], symmetry: &Symmetry) -> HashMap<u32, Junction> {
        let mut said: BTreeMap<u32, (Point, Vec<Voice>)> = BTreeMap::new();
        for (k, ((e, s), d)) in self
            .map
            .edges
            .iter()
            .zip(self.solved)
            .zip(first)
            .enumerate()
        {
            if e.closed || s.points.len() < 2 {
                continue;
            }
            let homes = ends_of(s);
            let nodes = [e.start_node, e.end_node];
            for (node, home) in nodes.into_iter().zip(homes) {
                said.entry(node).or_insert((home, Vec::new()));
            }
            let Some((d, loose)) = d.as_ref().and_then(|d| Some((d, d.ends?))) else {
                continue;
            };
            let last = d.drawing.segments.last().map_or(d.drawing.start, end);
            for (i, at) in [d.drawing.start, last].into_iter().enumerate() {
                let by = at - homes[i];
                let voice = Voice {
                    of: Some((k, i == 1)),
                    says: [by.x, by.y, loose[i].angle + if i == 1 { PI } else { 0.0 }],
                    spread: loose[i].spread,
                };
                said.entry(nodes[i]).and_modify(|s| s.1.push(voice));
            }
        }
        let near = |p: Point| ((p.x * 64.0).round() as i64, (p.y * 64.0).round() as i64);
        let mut places: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
        for (&n, (p, _)) in &said {
            places.entry(near(*p)).or_default().push(n);
        }
        said.iter()
            .map(|(&node, (home, own))| {
                let mut voices = own.clone();
                for m in &symmetry.mirrors {
                    let there = m.point(*home);
                    let (x, y) = near(there);
                    let other = (-1..=1)
                        .flat_map(|dx| (-1..=1).map(move |dy| (x + dx, y + dy)))
                        .filter_map(|q| places.get(&q))
                        .flatten()
                        .find(|&n| said[n].0.dist(there) < SAME);
                    if let Some(n) = other {
                        voices.extend(said[n].1.iter().map(|v| v.turned(*m)));
                    }
                }
                let free = self.free(*home);
                let (by, through) = settle(&voices, weight(free));
                // What is certain stays where it is.
                let by = [0, 1].map(|c| if free[c] > 0.0 { by[c] } else { 0.0 });
                let through =
                    through.and_then(|(i, j, along)| Some(([voices[i].of?, voices[j].of?], along)));
                let at = Point::new(home.x + by[0], home.y + by[1]);
                (node, Junction { at, through })
            })
            .collect()
    }
}

/// By how much a handle that was solved for a direction may miss it, radians.
const NEARLY: f64 = 0.01;

/// How far a point is from a mirror's axis, and on which side.
fn off(m: Mirror, p: Point) -> f64 {
    let q = m.point(p);
    0.5 * ((p.x - q.x) + (p.y - q.y))
}

/// Whether all of an open outline lies on one side of the axis, and an end of it on the axis.
fn one_side(p: &Polyline, m: Mirror) -> bool {
    let (mut least, mut most) = (0.0f64, 0.0f64);
    for &q in &p.points {
        let d = off(m, q);
        (least, most) = (least.min(d), most.max(d));
    }
    let on = |q: Point| off(m, q).abs() < SAME;
    (least > -SAME || most < SAME) && (on(p.points[0]) || on(p.points[p.points.len() - 1]))
}

/// What was read of the outline `whole` on its part `p`, which ends at the axes `cut`. A pixel that
/// an axis runs through has as much on the one side as on the other.
fn readings_on(
    whole: &Polyline,
    readings: &[Reading],
    p: &Polyline,
    cut: &[Mirror],
) -> Vec<Reading> {
    let n = whole.points.len();
    let same =
        p.points.len() == n && p.closed == whole.closed && p.points[0].dist(whole.points[0]) < SAME;
    if same && cut.is_empty() {
        return readings.to_vec();
    }
    let sides = if whole.closed { n } else { n - 1 };
    let side = |s: usize| (whole.points[s], whole.points[(s + 1) % n]);
    let on = |q: Point, s: usize| -> Option<f64> {
        let (a, b) = side(s);
        let d = b - a;
        let u = ((q - a).dot(d) / d.dot(d).max(1e-18)).clamp(0.0, 1.0);
        (Point::new(a.x + u * d.x, a.y + u * d.y).dist(q) < SAME).then_some(u)
    };
    let mut at: HashMap<(u64, u64), usize> = HashMap::with_capacity(n);
    for (i, q) in whole.points.iter().enumerate() {
        at.insert((q.x.to_bits(), q.y.to_bits()), i);
    }
    // Which side of the part lies on each side of the whole, and from where to where on it.
    let mut lies: HashMap<usize, (usize, f64, f64)> = HashMap::new();
    let last = p.points.len() - 1;
    for i in 0..if p.closed { last + 1 } else { last } {
        let (a, b) = (p.points[i], p.points[(i + 1) % p.points.len()]);
        let known = [a, b]
            .iter()
            .find_map(|q| at.get(&(q.x.to_bits(), q.y.to_bits())).copied());
        let near = |j: usize| [(j + sides - 1) % sides, j % sides];
        let of: Vec<usize> = known.map_or_else(|| (0..sides).collect(), |j| near(j).to_vec());
        for s in of {
            if let (Some(u), Some(v)) = (on(a, s), on(b, s)) {
                if (u - v).abs() > 1e-9 {
                    lies.insert(s, (i, u, v));
                    break;
                }
            }
        }
    }
    let mut out = Vec::new();
    for t in readings {
        let (s, u) = t.side;
        if s >= sides {
            continue;
        }
        let (a, b) = side(s);
        let x = Point::new(a.x + u * (b.x - a.x), a.y + u * (b.y - a.y));
        let centre = Point::new(t.pixel.0 as f64, t.pixel.1 as f64);
        let halves = cut.iter().filter(|&&m| off(m, centre).abs() < 0.25).count();
        let share = 0.5f64.powi(halves as i32);
        let here = lies
            .get(&s)
            .copied()
            .filter(|&(_, from, to)| (from.min(to) - 1e-9..=from.max(to) + 1e-9).contains(&u));
        if let Some((i, from, to)) = here {
            let turned = if to < from { -1.0 } else { 1.0 };
            out.push(Reading {
                side: (i, ((u - from) / (to - from)).clamp(0.0, 1.0)),
                pixel: t.pixel,
                area: share * turned * t.area,
                doubt: share * t.doubt,
            });
        } else if halves > 0 {
            // It is on the other side: its image is at the nearer end of this one.
            let (first, end) = (p.points[0].dist(x), p.points[last].dist(x));
            if first.min(end) > 2.0 {
                continue;
            }
            // The image runs the other way round, and so does the part next to it: the area
            // counts as it did if the part is gone through as the whole is.
            let turned = if lies.values().any(|&(_, from, to)| to < from) {
                -1.0
            } else {
                1.0
            };
            out.push(Reading {
                side: if first < end {
                    (0, 0.0)
                } else {
                    (last - 1, 1.0)
                },
                pixel: t.pixel,
                area: share * turned * t.area,
                doubt: share * t.doubt,
            });
        }
    }
    out
}

/// The two ends of an open outline.
fn ends_of(s: &Solved) -> [Point; 2] {
    [s.points[0], s.points[s.points.len() - 1]]
}

/// How much what is this far in doubt counts, by coordinate.
fn weight(doubt: [f64; 2]) -> [f64; 2] {
    doubt.map(|d| 1.0 / (d * d).max(STEADY * STEADY))
}

/// Where a piece ends.
fn end(s: &inkvec_invert::Segment) -> Point {
    match *s {
        inkvec_invert::Segment::Line(p)
        | inkvec_invert::Segment::Arc(_, p)
        | inkvec_invert::Segment::Cubic(_, _, p) => p,
    }
}

/// Draw a polygon and what the picture has beyond it, or nothing when no drawing meets them.
/// `ends` is the doubt of where it ends, if it does not close.
fn outline(
    points: &[Point],
    sigma: &[f64],
    readings: &[Reading],
    closed: bool,
    ends: [[f64; 2]; 2],
    prices: &Prices,
) -> Option<Drawn> {
    let k = inkvec_core::env::number("INV_S").unwrap_or(0.4);
    let sigma: Vec<f64> = sigma.iter().map(|s| s * k).collect();
    if let Ok(dir) = std::env::var("INV_DUMP") {
        use std::fmt::Write;
        let mut t = format!("{} {}\n", u8::from(closed), points.len());
        for (q, s) in points.iter().zip(&sigma) {
            let _ = writeln!(t, "{} {} {}", q.x, q.y, s);
        }
        for q in readings {
            let _ = writeln!(
                t,
                "reading {} {} {} {} {} {}",
                q.side.0, q.side.1, q.pixel.0, q.pixel.1, q.area, q.doubt
            );
        }
        let _ = writeln!(
            t,
            "ends {} {} {} {}",
            ends[0][0], ends[0][1], ends[1][0], ends[1][1]
        );
        let _ = std::fs::write(
            format!(
                "{dir}/{:.2}_{:.2}_{}.txt",
                points[0].x,
                points[0].y,
                points.len()
            ),
            t,
        );
    }
    let readings: Vec<inkvec_invert::Reading> = readings
        .iter()
        .map(|t| inkvec_invert::Reading {
            side: t.side,
            pixel: t.pixel,
            area: t.area,
            doubt: t.doubt,
        })
        .collect();
    let outline = inkvec_invert::Outline {
        points,
        sigma: &sigma,
        readings: &readings,
        closed,
        ends,
    };
    inkvec_invert::draw(&outline, prices)
}

/// A drawing as the rest of the engine writes it.
fn path(d: &Drawing, closed: bool) -> FittedPath {
    let mut from = d.start;
    let mut segments = Vec::with_capacity(d.segments.len());
    for s in &d.segments {
        match *s {
            inkvec_invert::Segment::Line(a) => segments.push(Segment::Line(a)),
            inkvec_invert::Segment::Cubic(a, b, c) => segments.push(Segment::Cubic(a, b, c)),
            inkvec_invert::Segment::Arc(half, end) => arc(from, end, half, &mut segments),
        }
        from = segments.last().map_or(from, Segment::end);
    }
    FittedPath {
        start: d.start,
        segments,
        closed,
    }
}

/// An arc that turns by twice `half`, to the left if positive.
///
/// The larger ones become two. An arc is written by its radius and where it ends, and near half
/// a turn that says next to nothing of where its middle is: ends that are rounded, or made one
/// with another shape's, move it by half a pixel.
fn arc(from: Point, end: Point, half: f64, out: &mut Vec<Segment>) {
    if half.abs() > MOST {
        let (c, up) = (end - from, 0.5 * (0.5 * half).det_tan());
        let mid = Point::new(from.x + 0.5 * c.x + up * c.y, from.y + 0.5 * c.y - up * c.x);
        arc(from, mid, 0.5 * half, out);
        arc(mid, end, 0.5 * half, out);
        return;
    }
    if std::env::var("ARCC").map_or(true, |v| v != "0") {
        let (c, k) = (end - from, half.det_cos());
        // handles of a cubic standing for the arc
        let l = c.norm() * (4.0 / 3.0) * (0.5 * half).det_tan() / (2.0 * half.det_sin());
        let l = if half.abs() < 1e-6 { c.norm() / 3.0 } else { l };
        let (e, n) = ((c.x / c.norm(), c.y / c.norm()), half.det_sin());
        let a = Point::new(
            from.x + l * (k * e.0 + n * e.1),
            from.y + l * (k * e.1 - n * e.0),
        );
        let b = Point::new(
            end.x - l * (k * e.0 - n * e.1),
            end.y - l * (k * e.1 + n * e.0),
        );
        if half.abs() < 1e-6 {
            out.push(Segment::Line(end));
        } else {
            out.push(Segment::Cubic(a, b, end));
        }
        return;
    }
    let sin = half.det_sin().abs();
    out.push(if sin < 1e-6 {
        Segment::Line(end)
    } else {
        Segment::circular_arc(0.5 * from.dist(end) / sin, false, half > 0.0, end)
    });
}

/// Half the turn of the largest arc that is written as one, radians: 55 degrees. Of the arcs that
/// artists write one in fifty turns further.
const MOST: f64 = 0.96;
