//! Changing the pieces of the finished drawing where the pixels say so.
//!
//! The refit ([`super::refit`]) moves the numbers of the drawing the curve fit chose. It
//! cannot choose another one, and the fit chose against measured boundary points, whose
//! error it can only guess: where it guessed too much, one curve stands where the image shows
//! two, and where it guessed too little, two stand where one would do. This stage looks at the
//! drawing's own error, stretch by stretch, and tries other pieces there:
//!
//! 1. **Propose.** Windows of one to three pieces. Those that miss their pixels by more than
//!    a finer drawing would cost are fitted again at a lower price per number, the others at a
//!    higher one, with the fit's own dynamic program on the points measured there and the
//!    window's ends where they are.
//! 2. **Move.** The new pieces, and the handles of their neighbours, go to where the drawing
//!    renders closest to the image: the refit's solve, on that stretch alone.
//! 3. **Judge.** Rendered as it will be written, the stretch has to come closer to the image
//!    by more than its numbers cost ([`Desk::pays`]): `½·Δ(squared error)/s² > λ·Δnumbers`,
//!    the objective the curve fit minimises, with the image itself for the measured points.
//!    The turning a change adds is priced too, so that no wiggle is bought with a few grey
//!    levels. What does not pay is taken back, and so is what crosses another boundary.
//!
//! Shapes too small to be measured at three points are proposed as they are, a round end or a
//! round corner ([`small`]), before the last of those rounds, and judged the same.
//!
//! The changes of a round are then judged together, on the whole drawing with its mirrored
//! pairs made exact, and the round stands only if that total fell. So the total, squared
//! error and price of the numbers, falls with every round that changes anything, and never
//! rises. Primitives are left as they are, and so is the outline of the image.
//!
//! The parts that changed are refitted once more at the end, as are those that stopped at the
//! edge of the band before. Refitting those first took another 2 % off the error, and with it
//! all that the changes had gained in smoothness.

use std::collections::HashSet;
use std::ops::Range;

use rayon::prelude::*;

use inkvec_core::math::DetMath;
use inkvec_core::{Polyline, Vec2};
use inkvec_fit::curves::{arc_ellipse_center, PARAMS_ARC_WRITTEN};
use inkvec_fit::FitConfig;

use super::*;

mod round;
mod small;
mod tidy;

use round::View;

/// The rounds: in each, windows of so many pieces are fitted again at so many times the price
/// of a number. A split and a merge share a round because they want different windows, the
/// worst and the best ones.
///
/// This and the constants below were measured on icons that are not the gate's, 24 at 512 px
/// and 83 at 128 px, as the error against the artist's file with the stage over the error
/// without it: 0.864 and 0.814. The same steps one at a time, in six rounds: 0.861 and 0.810. A
/// fourth round, of threes at 0.12: 0.858 and 0.807, for a fifth more time. Merging four, five
/// or eight at a time in place of two or three: 0.867 to 0.880 and 0.818 to 0.821.
const ROUNDS: [[(usize, f64); 2]; 3] = [
    [(1, 0.4), (2, 4.0)],
    [(3, 0.4), (3, 4.0)],
    [(1, 0.12), (2, 4.0)],
];

/// What a round tries.
#[derive(Clone, Copy)]
enum Try {
    /// Other pieces for windows of so many, at so many times the price.
    Fits(&'static [(usize, f64)]),
    /// Round ends and corners, with so much taken off the sides.
    Small(f64),
    /// Fewer pieces ([`tidy`]).
    Tidy,
}

/// How many rounds take out pieces that are hardly there, at the end: neighbours take turns.
const TIDY: usize = 3;

/// `s`, the residual a pixel on a boundary is expected to keep, grey levels: what turns the
/// squared error into nats. Set, on icons that are not the gate's, so that the finished
/// drawings are about as long as before. It was 4.5 until the search of the paint order
/// saved numbers; at 2 those are spent here, for 5.7 % less error and 0.5 % fewer numbers
/// with both than with neither.
pub const NOISE: f64 = 2.0;

/// The same for an image the marks of a codec were taken out of: some of them are left. On 31
/// JPEGs of the gate, the squared error against the artist's drawing, enlarged, was 1,145
/// before the marks were taken out, with 1.02 times the artist's numbers. After, it is 606
/// with 1.26 times as many at `s` = 2, 619 with 1.12 at this, and 625 with 1.09 at 6.
pub const NOISE_LEFT: f64 = 4.5;

/// The price of one more degree of turning, in numbers: so that a wiggle is not bought with a
/// few grey levels. This and the next two were set at `s` = 4.5. With turning free the error
/// was 0.847 and 0.759, but at 128 px the drawings ended 5 % further from the artist's turning
/// than without the stage; at this price they end 6 and 2 % closer to it. Three times as high:
/// 0.880 and 0.822. No more turning at all: 0.890 and 0.847.
const BEND: f64 = 5.0;

/// A join that turns by more than this is not merged away, degrees: no single piece follows a
/// corner, so trying costs time, and gained nothing (0.863 and 0.821).
const CORNER: f64 = 30.0;

/// Corners sharper than before by more than this, degrees, have to be paid for by the pixels
/// alone, whatever numbers they save. A rounded right angle cut off makes 30. Below about 10 a
/// curve in place of a chord next to a corner counts as well.
const SHARPER: f64 = 20.0;

/// Most points a window is fitted on; the pixels place it, the points only propose. The fit takes
/// the square of their number in time. 48 scores as 64 does on the gate's icons; at 40 a small
/// rounded corner can be cut off.
const POINTS: usize = 48;

/// Most refits of what changed, each from where the last one ended. One gave 0.898 and 0.837.
const REFITS: usize = 3;

/// What was changed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Changes {
    /// Stretches that were given other pieces.
    pub made: usize,
    /// How many were tried.
    pub tried: usize,
    /// How many numbers they added, each counted once however often it is written.
    pub numbers: f64,
    /// The squared error of the band's pixels before, as written, in units of the full range.
    pub before: f64,
    /// The same after the last round, before the last refits.
    pub after: f64,
}

/// One stretch's other pieces.
#[derive(Clone, Debug)]
struct Edit {
    edge: usize,
    /// The pieces it replaces.
    was: Range<usize>,
    new: Vec<Segment>,
    /// How many numbers it adds.
    numbers: f64,
}

/// The point piece `i` starts at.
fn vertex(p: &FittedPath, i: usize) -> Point {
    if i == 0 {
        p.start
    } else {
        p.segments[i - 1].end()
    }
}

/// What a run of pieces costs, in numbers: the fit's own prices ([`inkvec_fit::cost`]), so that
/// the two agree on which drawing is the simpler one. Only an arc is charged all seven numbers
/// it is written with. The pixels have placed it by now, and where a curve draws the same,
/// the curve is the shorter to write: 2 % fewer coordinates at the same quality, on 194 icons
/// kept apart.
fn numbers(pieces: &[Segment]) -> f64 {
    let of = |s: &Segment| match s {
        Segment::Arc { .. } => PARAMS_ARC_WRITTEN,
        s => s.params(),
    };
    pieces.iter().map(of).sum()
}

/// The directions a piece from `p` takes: a line's own, a cubic's three legs, an arc's tangent
/// every quarter turn or less.
fn directions(p: Point, s: &Segment, out: &mut Vec<Vec2>) {
    match *s {
        Segment::Line(q) => out.push(q - p),
        Segment::Cubic(a, b, q) => out.extend([a - p, b - a, q - b]),
        Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } => {
            let f = arc_ellipse_center(p, rx, ry, phi, large_arc, sweep, end);
            let n = (f.delta.abs() / std::f64::consts::FRAC_PI_2)
                .ceil()
                .max(1.0);
            let (sp, cp) = f.phi.det_sin_cos();
            out.extend((0..=n as usize).map(|i| {
                let (s, c) = (f.theta1 + f.delta * i as f64 / n).det_sin_cos();
                let (x, y) = (-f.rx * s * f.delta, f.ry * c * f.delta);
                Vec2 {
                    x: cp * x - sp * y,
                    y: sp * x + cp * y,
                }
            }));
        }
    }
}

/// How a run of pieces bends.
#[derive(Clone, Copy, Debug, Default)]
struct Bends {
    /// How far it turns in all, degrees.
    turn: f64,
    /// How sharp its corners are: how much further than [`CORNER`] its joins turn, in all,
    /// degrees. Two corners of 45° where an arc went round are 30, one of 90° is 60.
    sharp: f64,
}

/// How pieces one after another bend, each given with the point it starts at.
fn bends<'a>(pieces: impl IntoIterator<Item = (Point, &'a Segment)>) -> Bends {
    let mut out = Bends::default();
    let mut last: Option<Vec2> = None;
    let mut own = Vec::new();
    for (at, s) in pieces {
        own.clear();
        directions(at, s, &mut own);
        let mut join = true;
        for &d in own.iter().filter(|d| d.dot(**d) > 1e-12) {
            if let Some(l) = last {
                let turn = l.cross(d).det_atan2(l.dot(d)).abs().to_degrees();
                out.turn += turn;
                out.sharp += if join { (turn - CORNER).max(0.0) } else { 0.0 };
            }
            (last, join) = (Some(d), false);
        }
    }
    out
}

/// The pieces of a path with one more either side.
fn widened(p: &FittedPath, pieces: &Range<usize>) -> Range<usize> {
    pieces.start.saturating_sub(1)..(pieces.end + 1).min(p.segments.len())
}

/// How a stretch bends with `new` in place of its pieces, and with the pieces either side.
fn bent(p: &FittedPath, pieces: &Range<usize>, new: &[Segment]) -> Bends {
    let n = p.segments.len();
    let own = |i: usize| (vertex(p, i), &p.segments[i]);
    let mut all = Vec::with_capacity(new.len() + 2);
    let other = pieces.len() < n;
    match pieces.start {
        0 if p.closed && other => all.push(own(n - 1)),
        0 => {}
        i => all.push(own(i - 1)),
    }
    let mut at = vertex(p, pieces.start);
    for s in new {
        all.push((at, s));
        at = s.end();
    }
    // Round a whole closed path the first piece comes again.
    match (pieces.end == n, p.closed, other) {
        (false, ..) => all.push((at, &p.segments[pieces.end])),
        (true, true, true) => all.push((at, &p.segments[0])),
        (true, true, false) => all.push((at, &new[0])),
        (true, false, _) => {}
    }
    bends(all)
}

/// The same with its own.
fn bending(p: &FittedPath, pieces: &Range<usize>) -> Bends {
    bent(p, pieces, &p.segments[pieces.clone()])
}

/// Points along pieces of a path, half a pixel apart or closer.
fn along(p: &FittedPath, pieces: Range<usize>, mut f: impl FnMut(Point)) {
    let part = FittedPath {
        start: vertex(p, pieces.start),
        segments: p.segments[pieces].to_vec(),
        closed: false,
    };
    let mut chain = Vec::new();
    sample::chain(&part, &sample::counts(&part), &mut chain);
    f(part.start);
    for c in chain.windows(2) {
        let n = (2.0 * c[0].dist(c[1])).ceil().max(1.0);
        for i in 1..=n as usize {
            let t = i as f64 / n;
            f(Point::new(
                c[0].x + t * (c[1].x - c[0].x),
                c[0].y + t * (c[1].y - c[0].y),
            ));
        }
    }
}

/// What the edits are judged with.
struct Desk<'a> {
    map: &'a PlanarMap,
    target: &'a Target<'a>,
    cfg: &'a FitConfig,
    mirror: &'a Mirror<'a>,
}

impl Desk<'_> {
    /// The cell of a point, if it is in the image.
    fn cell(&self, p: Point) -> Option<(usize, usize)> {
        let (x, y) = ((p.x + 0.5).floor(), (p.y + 0.5).floor());
        let inside =
            x >= 0.0 && y >= 0.0 && x < self.map.width as f64 && y < self.map.height as f64;
        inside.then_some((x as usize, y as usize))
    }

    /// What one number on boundary `k` is worth, in half squared grey levels: `λ·s²`, as many
    /// times as it is written.
    fn price(&self, k: usize) -> f64 {
        price(self.map, self.target, self.cfg, k)
    }

    /// Whether a change to boundary `k` is worth it: `gain`, half the fall of the squared
    /// error, against the numbers and the degrees of turning it adds. The numbers it saves do
    /// not count where it puts a corner: a rounded corner is not cut off to save five.
    fn pays(&self, k: usize, gain: f64, numbers: f64, (was, new): (Bends, Bends)) -> bool {
        let numbers = if new.sharp > was.sharp + SHARPER {
            numbers.max(0.0)
        } else {
            numbers
        };
        gain > self.price(k) * (numbers + BEND * (new.turn - was.turn).max(0.0))
    }

    /// Half the squared error left along each piece, in grey levels: the cut pixels under it.
    fn left(&self, p: &FittedPath, now: &View) -> Vec<f64> {
        let mut last = usize::MAX;
        (0..p.segments.len())
            .map(|i| {
                let mut sum = 0.0;
                along(p, i..i + 1, |q| {
                    let Some((x, y)) = self.cell(q) else { return };
                    let c = y * self.map.width + x;
                    if c != last && now.cut[c] {
                        sum += 0.5 * f64::from(now.error[c]);
                    }
                    last = c;
                });
                sum
            })
            .collect()
    }

    /// Whether boundary `k` keeps the pieces it has.
    fn fixed(&self, k: usize, drawing: &Drawing) -> bool {
        let edge = &self.map.edges[k];
        drawing.1[k].is_some()
            || edge.left == band::OUT
            || edge.right == band::OUT
            || self.target.symmetry.mirror_of(k).is_some()
    }

    /// The other pieces a round tries on boundary `k`. `tried` holds what earlier rounds did.
    fn propose(
        &self,
        k: usize,
        drawing: &Drawing,
        now: &View,
        steps: &[(usize, f64)],
        tried: &mut HashSet<Vec<u64>>,
    ) -> Vec<Edit> {
        let (edge, p) = (&self.map.edges[k], &drawing.0[k]);
        let n = p.segments.len();
        let measured = edge.points.len() == edge.sigma.len();
        if self.fixed(k, drawing) || !measured || n == 0 {
            return Vec::new();
        }
        let price = self.price(k);
        let left = self.left(p, now);
        let mut used = vec![false; n];
        let mut out = Vec::new();
        for &(win, factor) in steps {
            let split = factor < 1.0;
            if !split && n < win {
                continue;
            }
            let win = win.min(n);
            let mut windows: Vec<(f64, usize)> = (0..=n - win)
                .map(|i| (left[i..i + win].iter().sum(), i))
                .filter(|w| !split || w.0 > 2.0 * price)
                .collect();
            if split {
                windows.sort_by(|a, b| b.0.total_cmp(&a.0));
            } else {
                windows.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
            for (left, i) in windows {
                let was = i..i + win;
                if used[widened(p, &was)].contains(&true) || (!split && cornered(p, &was)) {
                    continue;
                }
                if !tried.insert(key(p, &was, factor)) {
                    continue;
                }
                let Some(new) = self.fit(k, p, &was, factor) else {
                    continue;
                };
                let more = numbers(&new) - numbers(&p.segments[was.clone()]);
                let kinds =
                    |s: &[Segment]| -> Vec<_> { s.iter().map(std::mem::discriminant).collect() };
                let same = kinds(&new) == kinds(&p.segments[was.clone()]);
                if same || (!split && more >= 0.0) {
                    continue;
                }
                // Not even a stretch without any error left would pay for these, unless the
                // solve took out some of their turning: it seldom does.
                let bends = (bending(p, &was), bent(p, &was, &new));
                if !self.pays(k, left, more, bends) {
                    continue;
                }
                used[was.clone()].fill(true);
                out.push(Edit {
                    edge: k,
                    was,
                    new,
                    numbers: more,
                });
            }
        }
        out
    }

    /// The measured points under a window, fitted again at `factor` times the price of a
    /// number, between the window's own ends.
    fn fit(
        &self,
        k: usize,
        p: &FittedPath,
        was: &Range<usize>,
        factor: f64,
    ) -> Option<Vec<Segment>> {
        let edge = &self.map.edges[k];
        let m = edge.points.len();
        let ends = [vertex(p, was.start), vertex(p, was.end)];
        let [a, mut b] = ends.map(|v| {
            let by =
                |&i: &usize, &j: &usize| edge.points[i].dist(v).total_cmp(&edge.points[j].dist(v));
            (0..m).min_by(by).unwrap_or(0)
        });
        if edge.closed && b <= a {
            b += m;
        }
        if b < a + 3 {
            return None;
        }
        // Every few points, with the noise of their mean.
        let stride = (b - a).div_ceil(POINTS);
        let mut at: Vec<usize> = (a..b).step_by(stride).chain([b]).collect();
        at.iter_mut().for_each(|i| *i %= m);
        let mut points: Vec<Point> = at.iter().map(|&i| edge.points[i]).collect();
        let calm = (stride as f64).sqrt();
        let sigma = at.iter().map(|&i| edge.sigma[i] / calm).collect();
        let last = points.len() - 1;
        (points[0], points[last]) = (ends[0], ends[1]);
        let cfg = FitConfig {
            lambda: self.cfg.lambda * edge.lambda_scale * factor,
            ..*self.cfg
        };
        let line = Polyline::new(points, sigma, false);
        let mut new = inkvec_fit::multimodel::draft(&line, &cfg).segments;
        match new.last_mut()? {
            Segment::Line(q) | Segment::Cubic(_, _, q) | Segment::Arc { end: q, .. } => {
                *q = ends[1]
            }
        }
        Some(new)
    }
}

/// Whether a join inside the window is a corner.
fn cornered(p: &FittedPath, was: &Range<usize>) -> bool {
    bends(was.clone().map(|i| (vertex(p, i), &p.segments[i]))).sharp > 0.0
}

/// A window and what is asked of it, for telling whether it was tried before.
fn key(p: &FittedPath, was: &Range<usize>, factor: f64) -> Vec<u64> {
    let mut out = vec![factor.to_bits()];
    let mut put = |p: Point| out.extend([p.x.to_bits(), p.y.to_bits()]);
    put(vertex(p, was.start));
    for s in &p.segments[was.clone()] {
        match *s {
            Segment::Line(q) => put(q),
            Segment::Cubic(a, b, q) => [a, b, q].into_iter().for_each(&mut put),
            Segment::Arc { rx, ry, end, .. } => {
                put(Point::new(rx, ry));
                put(end);
            }
        }
    }
    out
}

/// What one number on boundary `k` is worth, in half squared grey levels: `λ·s²`, as many
/// times as it is written.
pub(super) fn price(map: &PlanarMap, target: &Target, cfg: &FitConfig, k: usize) -> f64 {
    let copies = target.written.get(k).copied().unwrap_or(1).max(1);
    let noise = target.noise;
    cfg.lambda * map.edges[k].lambda_scale * noise * noise * f64::from(copies)
}

/// Per pixel, the squared error in grey levels that a drawing leaves as it will be written
/// ([`View::error`]).
pub(super) fn error_left(
    map: &PlanarMap,
    target: &Target,
    cfg: &FitConfig,
    drawing: &Drawing,
    mirror: &Mirror,
) -> Option<Vec<f32>> {
    let desk = Desk {
        map,
        target,
        cfg,
        mirror,
    };
    View::new(&desk, drawing).map(|v| v.error)
}

/// Give stretches of the drawing other pieces where that pays, and refit what changed.
/// `stuck` is the refit's [`Report::stuck`]; `mirror` as for the refit.
///
/// `None` when nothing was changed. `INKVEC_PIECES=0` turns it off.
pub fn improve(
    map: &PlanarMap,
    target: &Target,
    cfg: &FitConfig,
    drawing: &mut Drawing,
    stuck: &[bool],
    mirror: &Mirror,
) -> Option<Changes> {
    let ne = map.edges.len();
    if drawing.0.len() != ne || drawing.1.len() != ne || !drawing.0.iter().all(finite) {
        return None;
    }
    if !inkvec_core::env::switch("INKVEC_PIECES", true) || target.rgb.len() < map.width * map.height
    {
        return None;
    }
    let desk = Desk {
        map,
        target,
        cfg,
        mirror,
    };
    let mut now = View::new(&desk, drawing)?;
    let mut cur = drawing.clone();
    let mut out = Changes {
        before: now.total(),
        ..Changes::default()
    };
    let mut tried: Vec<HashSet<Vec<u64>>> = vec![HashSet::new(); ne];
    let mut again: Vec<bool> = (0..ne).map(|k| stuck.get(k) == Some(&true)).collect();
    let mut changed = vec![false; ne];
    // The small shapes before the last round, which merges what they made of a chain.
    let (first, last) = ROUNDS.split_at(ROUNDS.len() - 1);
    let small = small::SETBACK.map(Try::Small);
    let tidy = [Try::Tidy; TIDY];
    let rounds = (first.iter().map(|r| Try::Fits(r)).chain(small))
        .chain(last.iter().map(|r| Try::Fits(r)))
        .chain(tidy);
    for round in rounds {
        // Closed paths from the other side, so that no window is out of reach for good.
        for (p, prim) in cur.0.iter_mut().zip(&cur.1) {
            let half = p.segments.len() / 2;
            if p.closed && prim.is_none() && half > 0 {
                p.start = vertex(p, half);
                p.segments.rotate_left(half);
            }
        }
        let edits: Vec<Edit> = tried
            .par_iter_mut()
            .enumerate()
            .flat_map_iter(|(k, tried)| match round {
                Try::Fits(steps) => desk.propose(k, &cur, &now, steps, tried),
                Try::Small(by) => desk.small(k, &cur, &now, by, tried),
                Try::Tidy => desk.tidy(k, &cur, tried),
            })
            .collect();
        out.tried += edits.len();
        let Some(round) = desk.round(&cur, &now, &edits) else {
            continue;
        };
        out.made += round.made;
        out.numbers += round.numbers;
        for (c, m) in changed.iter_mut().zip(round.moved) {
            *c |= m;
        }
        (cur, now) = (round.drawing, round.view);
    }
    out.after = now.total();
    for k in (0..ne).filter(|&k| !changed[k] && target.symmetry.mirror_of(k).is_none()) {
        // Only its starting point moved.
        cur.0[k] = drawing.0[k].clone();
    }
    again.iter_mut().zip(&changed).for_each(|(a, &c)| *a |= c);
    let mut moved = out.made > 0;
    for _ in 0..REFITS {
        if !again.contains(&true) {
            break;
        }
        let of = |k: usize| again[k];
        let done = refit_some(map, target, &mut cur.0, &mut cur.1, mirror, of);
        let Some(report) = done else { break };
        moved = true;
        again = report.stuck;
    }
    crate::diag!(
        "refit",
        "pieces: {} of {} changes, numbers {:+}, error {:.5} to {:.5}",
        out.made,
        out.tried,
        out.numbers,
        out.before,
        out.after
    );
    if !moved {
        return None;
    }
    *drawing = cur;
    Some(out)
}

#[cfg(test)]
#[path = "pieces/tests.rs"]
mod tests;
