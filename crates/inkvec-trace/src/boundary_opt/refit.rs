//! Refitting the finished drawing to the pixels.
//!
//! Every stage before this one fits an intermediate result: the boundary points to the
//! image, the curves to the boundary points. The curve fit is a compression, so it leaves a
//! misfit the points did not have, and until here nothing compared the *curves* with the
//! image. This stage does: it takes the fitted drawing as it is, with its segments, joins
//! and primitives, and moves its numbers, all of them together, to where the drawing's
//! exact rendering is closest to the pixels.
//!
//! * [`params`]: the drawing as a vector of unknowns that cannot break what the fit
//!   decided (shared junctions, smooth joins, level lines, primitives).
//! * [`sample`]: its curves as chains of chords for the exact renderer of the boundary
//!   solve (`super::band`).
//! * [`solve`]: the sparse Levenberg–Marquardt solve of each independent part.
//!
//! **It cannot make a drawing worse in the pixels.** The result is judged as it will be
//! written: both drawings, before and after, are rounded to the digits of the document,
//! mirrored pairs made exact again, and rendered. A part is kept only when its rendered
//! error fell; otherwise it is taken half way, a quarter, an eighth, and then left as it was.
//! Boundaries that would cross, as written, where none crossed before are taken back the same
//! way, and only those, unless they still cross with nothing left to give back: then their
//! whole part is. The number of segments and of numbers never changes. That this always ends,
//! with no new crossing and no part further from its pixels, whatever the drawing and the
//! image, is proved in `formal/InkvecTheory/InkvecTheory/Search/TakeBack.lean`.
//!
//! An earlier stage of this kind (the "polish" of the fitter) moved one cubic at a time
//! against a proxy of the image and was removed because it made drawings worse; what differs
//! here is that all boundaries move together, against the exact rendering, and that the
//! rendering has the last word.

use std::collections::BTreeSet;

use inkvec_core::Point;
use inkvec_fit::curves::Segment;
use inkvec_fit::primitives::{PrimitiveFit, PrimitiveKind};
use inkvec_fit::FittedPath;

use super::{band, build_vars, folds, Problem, Vars};
use crate::gradient::FillModel;
use crate::planar::{Edge, PlanarMap};
use crate::symmetry::Symmetry;

mod params;
pub mod pieces;
mod sample;
mod solve;
pub mod weld;

use params::Params;
use solve::{Part, Work};

/// Whether the trace's options ask for the refit: in Quality, on an intake whose pixels can
/// be believed, and never with `INKVEC_REFIT=0`.
///
/// A lossy intake that was not restored is left out, as the boundary solve leaves it out
/// ([`super::solve_wanted`]). Against the artist's files, 50 icons of the gate's JPEG tier:
/// 10 % less error with the refit, but 13 icons worse, by up to 49 %, where the codec's error
/// pulled sides that were right off by a few hundredths of a pixel. There a smaller pixel
/// error does not mean a better drawing. PNGs that had once been JPEGs did not show it
/// (41 icons at 128 px, qualities 95, 80, 50: 19 to 24 % less error, 1 to 3 worse). Once the
/// codec's marks are taken out ([`crate::ColorOptions::undone`]) it runs, too: with this stage
/// and the next the error of 31 of the tier's icons, enlarged, was 652, without them 1,175.
pub(crate) fn wanted(opts: &crate::ColorOptions) -> bool {
    !opts.fast && super::solve_wanted(opts, false) && inkvec_core::env::switch("INKVEC_REFIT", true)
}

/// What the refit is judged against, and how the drawing will be written.
pub struct Target<'a> {
    /// The image, sRGB `0..1`, row-major, composited as the trace saw it.
    pub rgb: &'a [[f32; 3]],
    /// The source's alpha per pixel and each face's opacity, when transparency was traced
    /// natively.
    pub alpha: Option<(&'a [f32], &'a [f32])>,
    /// Each face's fill as it will be written.
    pub fills: &'a [FillModel],
    /// The mirrors of the label map.
    pub symmetry: &'a Symmetry,
    /// Decimals written per coordinate.
    pub decimals: usize,
    /// How many times the document writes each boundary: once for every painted face that has
    /// it on its outline.
    pub written: &'a [u32],
    /// The error a pixel on a boundary is expected to keep, grey levels: [`pieces::NOISE`], or
    /// [`pieces::NOISE_LEFT`] after a codec.
    pub noise: f64,
}

/// What the refit did.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Independent parts with anything to move.
    pub parts: usize,
    /// How many of them were kept, in full or in part.
    pub kept: usize,
    /// Boundaries that moved.
    pub edges: usize,
    /// The squared pixel error of the band before, as written.
    pub before: f64,
    /// The same after.
    pub after: f64,
    /// Levenberg–Marquardt steps over all parts.
    pub steps: usize,
    /// Per boundary, whether its part stopped at the edge of the band around the drawing as
    /// it was: another refit, from where this one ended, would take it further.
    pub stuck: Vec<bool>,
}

/// The drawing's numbers rounded as the emitter writes them.
fn rounded(
    path: &FittedPath,
    prim: Option<&PrimitiveFit>,
    decimals: usize,
) -> (FittedPath, Option<PrimitiveFit>) {
    let unit = 10f64.powi(decimals as i32);
    let r = |v: f64| (v * unit).round() / unit;
    let rp = |p: Point| Point::new(r(p.x), r(p.y));
    let segments = path
        .segments
        .iter()
        .map(|s| match *s {
            Segment::Line(p) => Segment::Line(rp(p)),
            Segment::Cubic(a, b, p) => Segment::Cubic(rp(a), rp(b), rp(p)),
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end,
            } => Segment::Arc {
                rx: r(rx),
                ry: r(ry),
                phi: ((phi.to_degrees() * 1000.0).round() / 1000.0).to_radians(),
                large_arc,
                sweep,
                end: rp(end),
            },
        })
        .collect();
    let path = FittedPath {
        start: rp(path.start),
        segments,
        closed: path.closed,
    };
    let prim = prim.map(|pf| PrimitiveFit {
        kind: match pf.kind {
            PrimitiveKind::Circle { c, r: rad } => PrimitiveKind::Circle {
                c: rp(c),
                r: r(rad),
            },
            PrimitiveKind::Ellipse { c, rx, ry, angle } => PrimitiveKind::Ellipse {
                c: rp(c),
                rx: r(rx),
                ry: r(ry),
                angle,
            },
            PrimitiveKind::RoundRect { x, y, w, h, rx } => PrimitiveKind::RoundRect {
                x: r(x),
                y: r(y),
                w: r(w),
                h: r(h),
                rx: r(rx),
            },
        },
        ..*pf
    });
    (path, prim)
}

/// The planar map with each boundary replaced by the chain of its fitted curve.
fn chain_map(
    map: &PlanarMap,
    params: &Params,
    fitted: &[FittedPath],
    prims: &[Option<PrimitiveFit>],
) -> PlanarMap {
    let edges = map
        .edges
        .iter()
        .enumerate()
        .map(|(k, e)| {
            let mut points = Vec::new();
            params.chain(k, &fitted[k], prims[k].as_ref(), &mut points);
            Edge {
                points,
                sigma: Vec::new(),
                ..*e
            }
        })
        .collect();
    PlanarMap { edges, ..*map }
}

/// A drawing: each boundary's path, and its primitive where it is one.
pub type Drawing = (Vec<FittedPath>, Vec<Option<PrimitiveFit>>);

/// Makes mirrored boundaries of a drawing agree exactly, as the pipeline does after the fit.
pub type Mirror<'a> = dyn Fn(&mut [FittedPath], &mut [Option<PrimitiveFit>]) + Sync + 'a;

/// Smallest share of a boundary's move that is tried before it is given up.
const LEAST: f64 = 0.125;

/// Whether every coordinate of a path is a number.
fn finite(p: &FittedPath) -> bool {
    let ok = |q: Point| q.x.is_finite() && q.y.is_finite();
    ok(p.start)
        && p.segments.iter().all(|s| match *s {
            Segment::Line(q) => ok(q),
            Segment::Cubic(a, b, q) => ok(a) && ok(b) && ok(q),
            Segment::Arc { rx, ry, end, .. } => rx.is_finite() && ry.is_finite() && ok(end),
        })
}

/// Move the numbers of `fitted` and `prims` to where the drawing renders closest to the
/// image. `mirror` is applied to what is judged and to what is returned.
///
/// `None` when nothing was gained (and then nothing was changed).
pub fn refit(
    map: &PlanarMap,
    target: &Target,
    fitted: &mut Vec<FittedPath>,
    prims: &mut Vec<Option<PrimitiveFit>>,
    mirror: &Mirror,
) -> Option<Report> {
    refit_some(map, target, fitted, prims, mirror, |_| true)
}

/// [`refit`] of the parts that hold a boundary `of` picks, the others left as they are.
fn refit_some(
    map: &PlanarMap,
    target: &Target,
    fitted: &mut Vec<FittedPath>,
    prims: &mut Vec<Option<PrimitiveFit>>,
    mirror: &Mirror,
    of: impl Fn(usize) -> bool,
) -> Option<Report> {
    let (w, h) = (map.width, map.height);
    let ne = map.edges.len();
    if w == 0 || h == 0 || ne == 0 || fitted.len() != ne || prims.len() != ne {
        return None;
    }
    if target.rgb.len() < w * h || !fitted.iter().all(finite) {
        return None;
    }
    let old = (fitted.clone(), prims.clone());
    let params = Params::new(map, &old.0, &old.1);
    let chains = chain_map(map, &params, &old.0, &old.1);
    let vars = build_vars(&chains);
    let mut prob = Problem::new(&chains, &vars, target.rgb, target.fills, target.alpha);
    if !band::setup_pixels(&mut prob) {
        return None;
    }
    let mut parts = parts(&prob, &params);
    parts.retain(|p| p.edges().any(&of));
    let runs = parts.iter().flat_map(|p| p.active.runs.iter().copied());
    band::fill_prefix(&mut prob, runs);
    let trial = Trial {
        twins: Twins::new(&parts, ne, target.symmetry),
        seg_edge: folds::segment_edges(&chains, &vars),
        decimals: target.decimals,
        params: &params,
        chains: &chains,
        vars: &vars,
        parts: &parts,
        old: &old,
        mirror,
    };
    let mut work = Work::new(&vars, params.start.len());
    let Proposal {
        x,
        share,
        steps,
        stuck,
    } = trial.propose(&mut prob, &mut work);
    let before = trial.errors(&old, &mut prob, &mut work);
    let was = work.pos.clone();
    let mut after = before.clone();
    // The share of its move each boundary keeps.
    let mut keep = vec![0.0f64; ne];
    for (part, &s) in parts.iter().zip(&share) {
        for k in part.edges() {
            keep[k] = s;
        }
    }
    let new = loop {
        let new = trial.drawing(&x, &keep);
        let halve = trial.objections(
            &new,
            &keep,
            (&was, &before),
            &mut after,
            &mut prob,
            &mut work,
        );
        let mut again = false;
        for (k, s) in keep.iter_mut().enumerate() {
            if *s > 0.0 && halve.contains(&trial.twins.edge[k]) {
                *s = if *s > LEAST { 0.5 * *s } else { 0.0 };
                again = true;
            }
        }
        if !again {
            break new;
        }
    };
    let report = Report {
        parts: parts.len(),
        kept: parts.iter().filter(|p| p.moved(&keep)).count(),
        edges: keep.iter().filter(|&&s| s > 0.0).count(),
        before: before.iter().sum(),
        after: after.iter().sum(),
        steps,
        stuck,
    };
    crate::diag!(
        "refit",
        "parts={} kept={} whole={} error {:.5} to {:.5}",
        report.parts,
        report.kept,
        parts
            .iter()
            .filter(|p| p.edges().all(|k| keep[k] >= 1.0))
            .count(),
        report.before,
        report.after
    );
    if report.kept == 0 {
        return None;
    }
    (*fitted, *prims) = new;
    Some(report)
}

/// What the solves of all the parts ask for.
struct Proposal {
    /// The numbers.
    x: Vec<f64>,
    /// The share of the move each part starts with: all of it or, where the solve gained
    /// nothing, none.
    share: Vec<f64>,
    steps: usize,
    /// [`Report::stuck`].
    stuck: Vec<bool>,
}

/// What the solve's proposal is tried on.
struct Trial<'a> {
    params: &'a Params<'a>,
    /// The planar map of the old drawing's chains.
    chains: &'a PlanarMap,
    vars: &'a Vars,
    parts: &'a [Part],
    twins: Twins,
    /// The boundary each segment of the fold guard belongs to.
    seg_edge: Vec<u32>,
    old: &'a Drawing,
    mirror: &'a Mirror<'a>,
    decimals: usize,
}

impl Trial<'_> {
    /// Solve every part.
    fn propose(&self, prob: &mut Problem, work: &mut Work) -> Proposal {
        let mut stuck = vec![false; self.chains.edges.len()];
        let mut x = self.params.start.clone();
        let mut share: Vec<f64> = Vec::with_capacity(self.parts.len());
        let mut steps = 0;
        for part in self.parts {
            prob.active = Some(part.active.clone());
            let out = solve::solve(prob, self.params, part, &mut x, solve::MAX_STEPS, work);
            steps += out.steps;
            part.edges().for_each(|k| stuck[k] = out.stuck);
            share.push(if out.after < out.before { 1.0 } else { 0.0 });
            crate::diag!(
                "refit",
                "part edges={} unknowns={} joins={} steps={} objective {:.5} to {:.5}",
                part.active.edges.len(),
                part.unknowns.len(),
                part.joins.len(),
                out.steps,
                out.before,
                out.after
            );
        }
        // A part whose mirror image moved moves with it.
        let group = &self.twins.part;
        for g in 0..share.len() {
            if (0..share.len()).any(|i| group[i] == group[g] && share[i] > 0.0) {
                share[g] = 1.0;
            }
        }
        Proposal {
            x,
            share,
            steps,
            stuck,
        }
    }

    /// The drawing with each boundary moved by its share of the way to `x`; a number several
    /// boundaries hang on moves by the smallest of theirs.
    fn drawing(&self, x: &[f64], keep: &[f64]) -> Drawing {
        let start = &self.params.start;
        let mut factor = vec![0.0f64; start.len()];
        for part in self.parts {
            for &i in &part.unknowns {
                factor[i as usize] = 1.0;
            }
            for k in part.edges() {
                for &i in &self.params.of_edge[k] {
                    let f = &mut factor[i as usize];
                    *f = f.min(keep[k]);
                }
            }
        }
        let y: Vec<f64> = (0..x.len())
            .map(|i| start[i] + factor[i] * (x[i] - start[i]))
            .collect();
        let mut new = self.old.clone();
        for part in self.parts.iter().filter(|p| p.moved(keep)) {
            for k in part.edges() {
                (new.0[k], new.1[k]) = self.params.edge(k, &y);
            }
        }
        (self.mirror)(&mut new.0, &mut new.1);
        new
    }

    /// Put a part's boundaries, as they will be written, at their vertices; `false` when one
    /// has left the band.
    fn write(&self, part: &Part, drawing: &Drawing, work: &mut Work) -> bool {
        let mut near = true;
        for k in part.edges() {
            let (path, prim) = rounded(&drawing.0[k], drawing.1[k].as_ref(), self.decimals);
            work.chain.clear();
            self.params.chain(k, &path, prim.as_ref(), &mut work.chain);
            near &= solve::place(self.vars, k, work);
        }
        near
    }

    /// Each part's pixel error, as written.
    fn errors(&self, drawing: &Drawing, prob: &mut Problem, work: &mut Work) -> Vec<f64> {
        self.parts
            .iter()
            .map(|part| {
                self.write(part, drawing, work);
                prob.active = Some(part.active.clone());
                solve::data(prob, work)
            })
            .collect()
    }

    /// The boundaries (by their mirror groups) that have to take back some of their move:
    /// those that cross where none crossed before, and those of a part that is not closer to
    /// the pixels, as written, than it was. `after` is each part's error now.
    fn objections(
        &self,
        new: &Drawing,
        keep: &[f64],
        (was, before): (&[Point], &[f64]),
        after: &mut [f64],
        prob: &mut Problem,
        work: &mut Work,
    ) -> BTreeSet<usize> {
        let mut halve = BTreeSet::new();
        let far: Vec<bool> = self
            .parts
            .iter()
            .map(|part| !self.write(part, new, work))
            .collect();
        let count = folds::FoldCounter::new(self.chains, self.vars, was, &work.pos);
        for (a, b) in count.new_crossings(was, &work.pos) {
            let (a, b) = (self.seg_edge[a as usize], self.seg_edge[b as usize]);
            let (a, b) = (a as usize, b as usize);
            if keep[a] > 0.0 || keep[b] > 0.0 {
                halve.extend([a, b].map(|k| self.twins.edge[k]));
            } else {
                // Neither has anything left to give back, but in a part that moves they are
                // redrawn from the unknowns, which hold a nearly level line exactly level: not
                // quite where they were. The part goes back, to the old drawing itself.
                let of = self
                    .parts
                    .iter()
                    .filter(|p| p.edges().any(|k| k == a || k == b));
                halve.extend(of.flat_map(Part::edges).map(|k| self.twins.edge[k]));
            }
        }
        let live: Vec<bool> = self.parts.iter().map(|p| p.moved(keep)).collect();
        for (i, part) in self.parts.iter().enumerate() {
            after[i] = if !live[i] {
                before[i]
            } else if far[i] {
                f64::INFINITY
            } else {
                prob.active = Some(part.active.clone());
                solve::data(prob, work)
            };
        }
        for g in (0..self.parts.len()).filter(|&g| self.twins.part[g] == g && live[g]) {
            let of: Vec<usize> = (g..self.parts.len())
                .filter(|&i| self.twins.part[i] == g)
                .collect();
            let sum = |v: &[f64]| of.iter().map(|&i| v[i]).sum::<f64>();
            if sum(after) >= sum(before) {
                let edges = of.iter().flat_map(|&i| self.parts[i].edges());
                halve.extend(edges.map(|k| self.twins.edge[k]));
            }
        }
        halve
    }
}

/// What the unknowns are priced by, by boundary.
struct Priced {
    joins: Vec<Vec<params::Join>>,
    legs: Vec<Vec<params::Leg>>,
}

impl Priced {
    fn new(params: &Params, edges: usize) -> Priced {
        let mut out = Priced {
            joins: vec![Vec::new(); edges],
            legs: vec![Vec::new(); edges],
        };
        for &j in &params.joins {
            out.joins[j.edge as usize].push(j);
        }
        for &l in &params.legs {
            out.legs[l.edge as usize].push(l);
        }
        out
    }
}

/// The independent parts with something to move.
fn parts(prob: &Problem, params: &Params) -> Vec<Part> {
    let priced = Priced::new(params, prob.map.edges.len());
    let mut out: Vec<Part> = band::components(prob)
        .into_iter()
        .map(|active| {
            let mut unknowns: Vec<u32> = active
                .edges
                .iter()
                .flat_map(|&k| params.of_edge[k as usize].iter().copied())
                .collect();
            unknowns.sort_unstable();
            unknowns.dedup();
            let edges = || active.edges.iter().map(|&k| k as usize);
            let joins = edges()
                .flat_map(|k| priced.joins[k].iter().copied())
                .collect();
            let legs = edges()
                .flat_map(|k| priced.legs[k].iter().copied())
                .collect();
            Part {
                active,
                unknowns,
                joins,
                legs,
            }
        })
        .collect();
    out.retain(|p| !p.unknowns.is_empty());
    out
}

/// Boundaries that are each other's mirror images move by the same share, and the parts
/// they are in stand or fall together.
struct Twins {
    /// Each boundary's group, named by its first boundary.
    edge: Vec<usize>,
    /// Each part's group, named by its first part.
    part: Vec<usize>,
}

impl Twins {
    fn new(parts: &[Part], edges: usize, sym: &Symmetry) -> Twins {
        let mut out = Twins {
            edge: (0..edges).collect(),
            part: (0..parts.len()).collect(),
        };
        if sym.is_empty() {
            return out;
        }
        let mut of_edge = vec![usize::MAX; edges];
        for (i, p) in parts.iter().enumerate() {
            for &k in &p.active.edges {
                of_edge[k as usize] = i;
            }
        }
        let join = |group: &mut [usize], a: usize, b: usize| {
            let (a, b) = (group[a], group[b]);
            let (lo, hi) = (a.min(b), a.max(b));
            for g in group {
                if *g == hi {
                    *g = lo;
                }
            }
        };
        for k in 0..edges {
            let Some((_, pr)) = sym.mirror_of(k) else {
                continue;
            };
            if pr.edge >= edges {
                continue;
            }
            join(&mut out.edge, k, pr.edge);
            let (a, b) = (of_edge[k], of_edge[pr.edge]);
            if a != usize::MAX && b != usize::MAX {
                join(&mut out.part, a, b);
            }
        }
        out
    }
}

#[cfg(test)]
#[path = "refit/tests.rs"]
mod tests;
