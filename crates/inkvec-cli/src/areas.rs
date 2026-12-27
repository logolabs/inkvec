//! The boundaries drawn from their areas: the bridge to `inkvec_invert`.

use crate::args::Args;
use crate::units::leeway;
use inkvec_core::math::DetMath;
use inkvec_core::{Point, Polyline};
use inkvec_fit::cost::CostModel;
use inkvec_fit::curves::Segment;
use inkvec_fit::FittedPath;
use inkvec_invert::{draw, noise, Cells, Drawing, Drawn, Hold, Prices};
use inkvec_trace::boundary_opt::{Reading, Solved};
use inkvec_trace::planar::PlanarMap;
use inkvec_trace::symmetry::{Mirror, Symmetry};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

/// Whether the boundaries are drawn from their areas. Without, they are drawn by the curve program
/// over their points (`inkvec_fit::multimodel`).
pub(crate) fn wanted() -> bool {
    inkvec_core::env::switch("INKVEC_AREAS", true)
}

/// How far off the solve may have put a junction, px. It only knows the mixture of three colours
/// in one pixel; where the outlines cross is told by how they run outside it.
const JUNCTION: f64 = 0.1;

/// How far from its polygon an outline may cross the axis it is a mirror image about, px.
const APEX: f64 = 0.5;

/// How near two places are the same, px.
const SAME: f64 = 1e-6;

/// What the settings ask of the drawing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Asked {
    /// How many times the pixels' word is doubted ([`Cells::looser`]).
    looser: f64,
    /// How many times a curve costs what it usually does.
    curves: f64,
    /// The turn below which a corner is to be drawn round, radians.
    round_below: f64,
}

impl Asked {
    /// What `args` ask for, where a detail takes `content` pixels (`--content-units`).
    ///
    /// A price `f` times as high for every number (`--lambda-scale`), and a drawing that may stray
    /// `f` times as far (`--precision`), come to the same as squared doubts `f` and `f²` times as
    /// large. Where one pixel of a drawing was spread over `s` of them, its error comes back `s`
    /// times in a row, and `s` pixels say as much as one: squared doubts `s` times as large. With
    /// `--content-units` the errors are taken to be `s` times as long too, as for the points of
    /// the curve program: `s³`.
    pub(crate) fn new(args: &Args, content: f64) -> Self {
        let usual = CostModel::standard();
        let spread = if content > 1.0 {
            content.powi(3)
        } else {
            args.enlarged
        };
        let model = CostModel::with_overrides(args.bezier_cost, args.corner_angle);
        // The usual angle is not one that was asked for: which corners there are is a matter of
        // what they cost.
        let angle = model.g1_break_degrees;
        Self {
            looser: args.lambda_scale / args.surplus * leeway(args).powi(2) * spread,
            curves: model.cubic_params / usual.cubic_params,
            round_below: if angle > usual.g1_break_degrees {
                angle.to_radians()
            } else {
                0.0
            },
        }
    }

    /// What a drawing costs in a picture whose shorter side is `side` px.
    fn prices(&self, side: f64) -> Prices {
        let mut prices = Prices::at(side).rounder(self.round_below);
        if self.curves != 1.0 {
            prices = prices.with_curves(self.curves);
        }
        prices
    }
}

/// The boundaries of a map, to be drawn from their areas.
///
/// Boundaries that meet are first drawn each on its own, and each says where it would end and how
/// sure it is of that. Where most of them agree is the junction, and there they are held.
pub(crate) struct Areas<'a> {
    map: &'a PlanarMap,
    solved: &'a [Solved],
    /// What a drawing costs in a picture of this size.
    prices: Prices,
    /// How many times the pixels' word is doubted because the settings say so.
    looser: f64,
    /// How noisy the picture's areas are, as a share of what they are doubted by.
    noise: f64,
    /// The junctions.
    nodes: HashMap<u32, Junction>,
    /// The boundaries as they are drawn, but for those that no drawing meets and those that are
    /// their own mirror image.
    drawn: Vec<Option<FittedPath>>,
    /// How many boundaries have a drawing, what those cost together before their ends are held,
    /// and what any drawings of them cost at least, nats.
    paid: (usize, f64, f64),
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

    /// The certainty of the place alone, but for what `own` says of it.
    fn place(&self, own: [f64; 2]) -> [[f64; 3]; 3] {
        let e = STEADY * STEADY;
        let s = &self.spread;
        let (a, b, c) = (s[0][0] + e, s[0][1], s[1][1] + e);
        let det = a * c - b * b;
        [
            [(c / det - own[0]).max(0.0), -b / det, 0.0],
            [-b / det, (a / det - own[1]).max(0.0), 0.0],
            [0.0; 3],
        ]
    }

    /// [`Voice::sure`] and [`Voice::place`], if the outlines miss each other by `apart2` px²,
    /// squared.
    fn loosened(&self, own: [f64; 2], apart2: f64) -> [[[f64; 3]; 3]; 2] {
        [self.sure(own), self.place(own)].map(|w| {
            // (W⁻¹ + T)⁻¹ = (1 + W·T)⁻¹·W, as nothing may be known along the outline.
            let mut m = [[0.0; 3]; 3];
            for i in 0..3 {
                m[i][i] = 1.0;
                (0..2).for_each(|j| m[i][j] += apart2 * w[i][j]);
            }
            let m = inverse3(&m);
            [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| m[i][k] * w[k][j]).sum()))
        })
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

/// The least that outlines which do not meet in one point are apart, px.
const CLOSE: f64 = 0.01;

/// What each voice at a junction may disagree by before they are taken not to meet in one point,
/// nats: √8 = 2.8 times its doubt.
const QUARREL: f64 = 4.0;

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
///
/// They need not meet in one point. A sliver that is let in between two shapes goes on for
/// pixels beyond where anything of it is seen, and the three outlines pass there side by side:
/// drawn on until they met, they would do so far away. So it is asked first how far apart they
/// are, as much as makes their disagreement what chance allows, and each is believed to within
/// that.
fn settle(voices: &[Voice], own: [f64; 2]) -> ([f64; 2], Option<(usize, usize, f64)>) {
    let solve = [[own[0], 0.0, 0.0], [0.0, own[1], 0.0], [0.0; 3]];
    let apart = |sure: &[[[[f64; 3]; 3]; 2]]| {
        let mut all = Said::default();
        all.add(&solve, [0.0; 3]);
        for (v, w) in voices.iter().zip(sure) {
            all.add(&w[1], v.says);
        }
        // Nothing is said of a direction.
        all.sure[2][2] = 1.0;
        all.agreed()
    };
    let at = |d: f64| -> Vec<_> { voices.iter().map(|v| v.loosened(own, d * d)).collect() };
    let mut sure = at(0.0);
    let (mut place, mut cost, _) = apart(&sure);
    let mut wide = CLOSE;
    while cost > QUARREL * voices.len() as f64 && wide < 1.0 {
        sure = at(wide);
        (place, cost, _) = apart(&sure);
        wide *= 1.5;
    }
    let mut best = (0.0, [place[0], place[1]], None);
    for i in (0..voices.len()).filter(|&i| voices[i].of.is_some()) {
        for j in (0..i).filter(|&j| voices[j].of.is_some()) {
            let (a, b) = (voices[i].says[2], voices[j].says[2] + PI);
            // Everything is reckoned from the first's direction; a mirror image's voice goes
            // with whichever of the two it is near.
            let mut all = Said::default();
            all.add(&solve, [0.0; 3]);
            let mut loose = 0.0;
            for (k, (v, w)) in voices.iter().zip(&sure).enumerate() {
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
                        if k == i || k == j {
                            loose += 1.0 / w[0][2][2];
                        }
                        all.add(&w[0], [v.says[0], v.says[1], d]);
                    }
                    None => all.add(&w[1], v.says),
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
        asked: &Asked,
        skip: impl Fn(usize) -> bool + Sync,
    ) -> Self {
        let mut out = Self {
            map,
            solved,
            prices: asked.prices(map.width.min(map.height) as f64),
            looser: asked.looser,
            noise: 1.0,
            nodes: HashMap::new(),
            drawn: Vec::new(),
            paid: (0, 0.0, 0.0),
        };
        let read: Vec<Option<Cells>> = (map.edges.par_iter().zip(solved).enumerate())
            .map(|(k, (e, s))| {
                let some = !skip(k) && s.points.len() >= 2;
                some.then(|| cells(&s.points, &e.sigma, &s.readings, e.closed))
            })
            .collect();
        out.noise = noise::level(read.iter().flatten());
        let first: Vec<Option<Drawn>> = (read.into_par_iter().zip(&map.edges).zip(solved))
            .map(|((cells, e), s)| {
                let ends = if e.closed {
                    [[0.0; 2]; 2]
                } else {
                    ends_of(s).map(|p| out.free(p))
                };
                draw(out.doubted(cells?), ends, &out.prices)
            })
            .collect();
        for d in first.iter().flatten() {
            out.paid.0 += 1;
            out.paid.1 += d.drawing.cost;
            out.paid.2 += d.bound;
        }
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

    /// Cells that are doubted as much as the picture is noisy and the settings say.
    fn doubted(&self, cells: Cells) -> Cells {
        cells.noisier(self.noise).looser(self.looser)
    }

    /// The stage's report line.
    pub(crate) fn report(&self) -> String {
        let (n, cost, least) = self.paid;
        format!("areas         {n} boundaries drawn at {cost:.1} nats, least possible {least:.1}")
    }

    /// Boundary `k`, or nothing when no drawing meets it.
    pub(crate) fn take(&self, k: usize) -> Option<FittedPath> {
        self.drawn[k].clone()
    }

    /// Let the measured boundaries end at the junctions, for whatever else is drawn from them.
    pub(crate) fn move_ends(&self, polys: &mut [Polyline]) {
        for (k, p) in polys.iter_mut().enumerate() {
            if !p.closed && p.points.len() >= 2 && self.solved[k].points.len() >= 2 {
                let last = p.points.len() - 1;
                [p.points[0], p.points[last]] = self.ends(k);
            }
        }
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
        let cells = self.doubted(cells(&p.points, &p.sigma, &readings, p.closed));
        let mut d = draw(cells, at.map(doubt), &self.prices)?;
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

/// What the picture holds of an outline: of its polygon, and beyond it.
fn cells(points: &[Point], sigma: &[f64], readings: &[Reading], closed: bool) -> Cells {
    let sigma: Vec<f64> = sigma.iter().map(|s| UNREAD * s).collect();
    let readings: Vec<_> = (readings.iter())
        .map(|t| inkvec_invert::Reading {
            side: t.side,
            pixel: t.pixel,
            area: t.area,
            doubt: t.doubt,
        })
        .collect();
    Cells::new(points, &sigma, &readings, closed)
}

/// The doubt of an area that was not read, px², by the doubt of the points around it, px: the
/// points of one pixel are not all off to the same side.
const UNREAD: f64 = 0.4;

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

/// An arc that turns by twice `half`, to the left if positive, as cubics: what refines the drawing
/// against the pixels later moves a cubic's joints and leaves an arc's where they are, and what
/// writes it knows an arc of a circle by its handles.
fn arc(from: Point, end: Point, half: f64, out: &mut Vec<Segment>) {
    let c = end - from;
    if half.abs() < 1e-6 {
        out.push(Segment::Line(end));
        return;
    }
    if half.abs() > MOST {
        let up = 0.5 * (0.5 * half).det_tan();
        let mid = Point::new(from.x + 0.5 * c.x + up * c.y, from.y + 0.5 * c.y - up * c.x);
        arc(from, mid, 0.5 * half, out);
        arc(mid, end, 0.5 * half, out);
        return;
    }
    let (sin, cos) = half.det_sin_cos();
    // The handles, as a share of the chord: turned away from it by `half`.
    let l = 2.0 / 3.0 * (0.5 * half).det_tan() / sin;
    let (x, y) = (l * cos, l * sin);
    out.push(Segment::Cubic(
        Point::new(from.x + x * c.x + y * c.y, from.y + x * c.y - y * c.x),
        Point::new(end.x - x * c.x + y * c.y, end.y - x * c.y - y * c.x),
        end,
    ));
}

/// Half the turn of the largest arc that is one cubic, radians: 55 degrees. Up to there it strays
/// from its circle by less than a thousandth of the radius, and of the arcs that artists write one
/// in fifty turns further.
const MOST: f64 = 0.96;

#[cfg(test)]
#[path = "areas_tests.rs"]
mod tests;
