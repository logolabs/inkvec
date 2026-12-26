//! Replace short runs of segments with one cubic whose end tangents are free.
//!
//! # Why this exists
//!
//! Every rounded corner of a traced icon came out as a short chord, a cubic, then another
//! chord — three segments and ten parameters where one cubic costs six, with a visible
//! kink at each join where the straight edge meets the curve.
//!
//! The dynamic program was not making a mistake. A cubic in that program is **G1**: its
//! end tangent directions are inherited from the per-vertex tangent estimator and only the
//! two arm lengths are fitted. That constraint buys nothing in parameters — a cubic is six
//! numbers either way — it exists so the state can be a vertex index alone, which is what
//! makes the residual of any candidate span O(1) from prefix sums. At a corner the
//! inherited tangent is wrong, and the program pays four extra parameters to avoid using
//! it.
//!
//! Measured on the four corners of a traced rounded square, same span and same objective:
//!
//! ```text
//!                              chi2     cost
//!   G1, tangents inherited    284-303   174-183
//!   free tangents              95-101    80-83
//!   the split it chose        111-115   109-111
//! ```
//!
//! So a free cubic beats the split by about 25% and beats the constrained cubic by more
//! than half. The estimator's own bias at a span end is only about 14 degrees, while the
//! fit wants 40 to 55, so correcting the estimate would not have closed this.
//!
//! # Why a pass rather than a candidate in the program
//!
//! Fitting free tangents costs O(span) — the residual is no longer a difference of prefix
//! sums — which would make the program O(n^3). Run afterwards over short runs, the same
//! fit is cheap and touches exactly the case it was built for. It is a peephole
//! optimisation on the result, not a change to the search.
//!
//! # What keeps it honest
//!
//! A free cubic breaks G1 with its neighbours, so it is charged `BREAK_PARAMS`
//! parameters for the two joins it disturbs, and only replaces a run when the same
//! `0.5·chi² + λ·params` that chose the run prefers it. It is also refused if the cubic
//! crosses itself.
//!
//! # Where this sits
//!
//! Stage 6 of the shipping fit (see the crate overview): `crate::multimodel` calls
//! [`merge_free_cubics`] and then [`sharpen_corners`] on every uncapped fit, on the
//! centred polyline, and `inkvec-cli`'s ring assembly calls both again after its own
//! edits. The research-only snaps (`snap`) are the same kind of peephole pass. Paths come
//! in and go out as [`FittedPath`]s in px; `vertices` are indices into the measured
//! polyline and are kept aligned with the segments.
//!
//! # What it costs, and where that is saved
//!
//! The free-cubic search is the hottest code of the fit: r2-qspeed (2026-10-01) measured
//! the post-fit merge at 29 % of all boundary-fit work on the 246-icon screen set, and
//! `merge::chi2_n_below` as the single hottest function (17.6 % self time). Each search is
//! a 2,025-point grid and a compass search, every candidate scored by its residual. Two
//! exact rewrites, in their own modules, cut that work without moving a bit of output:
//!
//! - `residual`: the residual, its early exit, and a screen on lower bounds of its terms
//!   that needs no `hypot`; only a candidate that survives is scored exactly.
//! - `grid`: the coarse grid, with every curve sample assembled from cached partial sums
//!   and the self-crossing test deferred to the candidates that would win.
//!
//! Together they cut the post-fit merge by 46 % in r2-qspeed's prototype (sum over the
//! screen set, one thread), byte-identical on all 246 icons. As shipped (2026-10-02, 16
//! threads, under heavy load, 2 reps interleaved against v0.2.4): `fit_dp` -5 % and
//! process CPU -7 % at 128 px (246 icons, sums), `fit_dp` -4 % and CPU -4 % at 512 px
//! (51 images); the repair stage, which runs the same pass on refitted rings, -19 % at
//! 128 px.
//!
//! A third module saves whole searches: `hopeless` asks, for about a fourteenth of a
//! search's time, whether any cubic could come near what the merge needs, and a third of all
//! runs are turned down there. 7.5 % fewer instructions per trace at 128 px (16 icons) and
//! 5.1 % at 512 px (10 icons); byte-identical on 1,181 images.

use inkvec_core::math::DetMath;
use inkvec_core::{Point, Polyline, Vec2};

use crate::curves::{cubic_self_intersects, eval_cubic, Segment};
use crate::{FitConfig, FittedPath, PARAMS_LINE};

mod grid;
mod hopeless;
mod residual;

pub use residual::chi2;
use residual::chi2_n_below;

/// Charged for the two joins a free-tangent cubic no longer meets smoothly.
///
/// One parameter per join, the same price the program puts on a tangent break, so a merge
/// has to be worth more than the smoothness it gives up rather than merely fitting better.
const BREAK_PARAMS: f64 = 2.0;

/// Longest run, in measured points, worth attempting. Bounds the pass at O(n · span) and
/// keeps it to the short runs that corners produce.
const MAX_SPAN: usize = 96;

/// Most segments a single cubic may absorb in one round.
///
/// This and `MAX_ROUNDS` were once overridable (`INKVEC_MERGE_RUN`,
/// `INKVEC_MERGE_ROUNDS`), but no sweep ever moved either, so they are plain constants
/// again; `SMOOTH_SLACK` below is the merge knob that was actually measured.
const MAX_RUN: usize = 4;

/// Rounds to run the pass for.
///
/// A peephole optimisation that is not run to a fixpoint leaves work on the table, and
/// here it left a lot: the pass advances past whatever it has just merged, so a smooth
/// boundary paved with a dozen two-pixel chords could become three cubics but never one.
/// Traced output was 21% curved where the ground truth is 78%, and the short fragments are
/// most of the difference: lines outnumber cubics 3.6 to 1 while covering only 1.26 times
/// the distance, with a median length of 2.25px.
const MAX_ROUNDS: usize = 6;

/// How much worse, in parameters, a merged curve may score and still be taken.
///
/// In units of lambda; zero leaves the objective in charge. It was the `INKVEC_SMOOTH`
/// experiment, and the default never moved.
const SMOOTH_SLACK: f64 = 0.0;

/// Points sampled along a candidate when measuring its residual.
const SAMPLES: usize = 96;

/// How far the end tangents may swing from the contour's own direction, in degrees.
///
/// Wide on purpose. The search is centred on a two-point chord at each end, which lags the
/// true tangent on a curve, and the fits that matter want 40 to 55 degrees away from the
/// *estimator's* tangent — further still from the chord. A 60-degree clamp put the optimum
/// outside the search and left the fit at chi-squared 172 where it should reach 101.
const SEARCH_DEGREES: f64 = 100.0;

/// Samples used while ranking grid candidates. The winner is then re-scored in full.
const COARSE_SAMPLES: usize = 24;

/// An arm longer than the chord describes more than a half turn.
use crate::multimodel::MAX_ARM;

/// The cubic from `p0` to `p3` that best fits the measured points `a..=b`, with both end
/// tangents free.
///
/// The endpoints are passed in rather than read from the polyline, and that matters. A
/// `Segment::Cubic` stores only its endpoint — a segment starts wherever the previous one
/// ended, at a *refined* vertex position. Fitting through the raw contour point at `a`
/// instead scores a curve that is not the curve that gets emitted, and the difference
/// shows up as a quality regression rather than as an error: DISTS worse on 125 of 180
/// real emoji, with the parameter count going *up*, which a merge cannot do honestly.
///
/// The search is over the residual the merge is decided by — point to curve — because the
/// tidier formulations optimise something else and fail here. Solving for the two control
/// points in closed form is linear and exact for the parameters it is given, but chord
/// length across a quarter turn is not those parameters: it returned chi-squared 210 where
/// the true optimum is 100, and reprojecting between solves did not rescue it. Solving the
/// arms in closed form for fixed directions has the same flaw for the same reason.
///
/// The cubic is parametrised by four numbers: the rotations `r0`, `r1` (degrees) of its end
/// directions away from the contour's own directions at `p0` and `p3` (the chords to the
/// second point in from each end), and the arm lengths `d0`, `d1` as fractions of the
/// chord `|p3 − p0|`. A coarse grid (`FreeCubicSearch::grid`) picks the basin and a
/// compass search (`FreeCubicSearch::refine`) finishes; cubics that cross themselves,
/// arms outside `[0.02, MAX_ARM]` and rotations beyond `SEARCH_DEGREES` score infinity.
///
/// `None` for a zero-length chord, fewer than two interior points, a contour of zero
/// length, or when no admissible cubic was found.
pub fn free_cubic(poly: &Polyline, a: usize, b: usize, p0: Point, p3: Point) -> Option<[Point; 4]> {
    FreeCubicSearch::new(poly, a, b, p0, p3)?
        .solve()
        .map(|(c, _)| c)
}

/// The search space of [`free_cubic`]: the measured run `a..=b`, the fixed end points and
/// chord, and the contour's own unit directions at each end, from which the rotations
/// are measured.
///
/// Pattern search on the residual that actually decides the merge. Solving the arms in
/// closed form is tempting and wrong: that least-squares minimises distance to `B(t_k)`
/// at chord-length parameters, which is not the point-to-curve residual the objective
/// measures. Fitted that way the corner came out at chi-squared 210-250 where searching
/// the true residual finds 100, and the merge never fired.
struct FreeCubicSearch<'a> {
    poly: &'a Polyline,
    a: usize,
    b: usize,
    p0: Point,
    p3: Point,
    /// `|p3 − p0|`, px.
    chord: f64,
    base0: Vec2,
    base1: Vec2,
}

impl<'a> FreeCubicSearch<'a> {
    /// The search over run `a..=b` from `p0` to `p3`, or `None` where [`free_cubic`] has no
    /// answer because the run is degenerate.
    fn new(poly: &'a Polyline, a: usize, b: usize, p0: Point, p3: Point) -> Option<Self> {
        let chord = p0.dist(p3);
        if chord <= 1e-9 || b <= a + 1 {
            return None;
        }
        // Where the contour leaves and arrives, as the centre of the search.
        let d0 = {
            let q = poly.points[(a + 2).min(b)];
            Vec2 {
                x: q.x - p0.x,
                y: q.y - p0.y,
            }
        };
        let d1 = {
            let q = poly.points[b.saturating_sub(2).max(a)];
            Vec2 {
                x: p3.x - q.x,
                y: p3.y - q.y,
            }
        };
        let (n0, n1) = (d0.norm(), d1.norm());
        if n0 <= 1e-9 || n1 <= 1e-9 {
            return None;
        }
        let base0 = Vec2 {
            x: d0.x / n0,
            y: d0.y / n0,
        };
        let base1 = Vec2 {
            x: d1.x / n1,
            y: d1.y / n1,
        };

        // Only the total arc length is used below (as a degeneracy guard); the per-index
        // cumulative lengths this loop used to build into a heap-allocated `Vec` were never
        // read by anything — the chord-length parametrisation they name in the comment above
        // is superseded by the grid-and-pattern search below, which works in the rotation/arm
        // parameters instead. Keeping only the sum removes a dead allocation from every call.
        let mut acc = 0.0;
        for i in a..b {
            acc += poly.points[i].dist(poly.points[i + 1]);
        }
        if acc <= 1e-9 {
            return None;
        }

        Some(FreeCubicSearch {
            poly,
            a,
            b,
            p0,
            p3,
            chord,
            base0,
            base1,
        })
    }
}

impl FreeCubicSearch<'_> {
    /// The best cubic and its residual, `chi2(&cubic, poly, a, b)` bit for bit: the search's
    /// last best score is exactly that call on exactly that cubic, so the merge need not
    /// compute it a second time. `None` when no admissible cubic was found.
    fn solve(&self) -> Option<([Point; 4], f64)> {
        let (cur, best) = self.refine(self.grid()?);
        best.is_finite()
            .then(|| (self.build(cur[0], cur[1], cur[2], cur[3]), best))
    }

    /// The cubic with end directions rotated `r0`, `r1` degrees from the base directions
    /// and arms `d0`, `d1` chords long.
    fn build(&self, r0: f64, r1: f64, d0: f64, d1: f64) -> [Point; 4] {
        let (p0, p3, chord) = (self.p0, self.p3, self.chord);
        let (e0, e1) = (rotate(self.base0, r0), rotate(self.base1, r1));
        [
            p0,
            Point::new(p0.x + e0.x * d0 * chord, p0.y + e0.y * d0 * chord),
            Point::new(p3.x - e1.x * d1 * chord, p3.y - e1.y * d1 * chord),
            p3,
        ]
    }

    /// The full residual ([`chi2`]) of a candidate, or infinity outside the search box or
    /// for a self-crossing cubic. A candidate whose residual is certain to reach `bound`
    /// may be cut short and scored infinity ([`chi2_n_below`]); pass infinity for the
    /// exact value.
    fn score(&self, r0: f64, r1: f64, d0: f64, d1: f64, bound: f64) -> f64 {
        if !(0.02..=MAX_ARM).contains(&d0) || !(0.02..=MAX_ARM).contains(&d1) {
            return f64::INFINITY;
        }
        if r0.abs() > SEARCH_DEGREES || r1.abs() > SEARCH_DEGREES {
            return f64::INFINITY;
        }
        let c = self.build(r0, r1, d0, d1);
        if cubic_self_intersects(c[0], c[1], c[2], c[3]) {
            return f64::INFINITY;
        }
        chi2_n_below(&c, self.poly, self.a, self.b, SAMPLES, bound)
    }

    /// Compass search from `cur` on the full residual: try ± one step in each of the four
    /// coordinates, move on any improvement, repeat until none; then halve the steps
    /// (from 10° and 0.1 chord) and go again, six times. Returns the final point and its
    /// residual.
    fn refine(&self, mut cur: [f64; 4]) -> ([f64; 4], f64) {
        let mut best = self.score(cur[0], cur[1], cur[2], cur[3], f64::INFINITY);
        let mut step = [10.0f64, 10.0, 0.1, 0.1];
        for _ in 0..6 {
            let mut improved = true;
            while improved {
                improved = false;
                for k in 0..4 {
                    for sign in [-1.0f64, 1.0] {
                        let mut trial = cur;
                        trial[k] += sign * step[k];
                        // A trial is taken only below `best`, so it is scored only
                        // until it cannot be; `best` itself is always an exact residual.
                        let x = self.score(trial[0], trial[1], trial[2], trial[3], best);
                        if x < best {
                            best = x;
                            cur = trial;
                            improved = true;
                        }
                    }
                }
            }
            for v in step.iter_mut() {
                *v *= 0.5;
            }
        }
        (cur, best)
    }
}

/// `v` rotated by `deg` degrees (counter-clockwise in a y-up frame, clockwise on a y-down
/// screen).
fn rotate(v: Vec2, deg: f64) -> Vec2 {
    let (s, c) = deg.to_radians().det_sin_cos();
    Vec2 {
        x: v.x * c - v.y * s,
        y: v.x * s + v.y * c,
    }
}

/// Parameters a segment costs under the cost model in force: [`PARAMS_LINE`] for a line,
/// `params_cubic()` for a cubic, and the arc's own count.
fn params_of(s: &Segment) -> f64 {
    match s {
        Segment::Line(_) => PARAMS_LINE,
        Segment::Cubic(..) => crate::multimodel::params_cubic(),
        Segment::Arc { .. } => s.params(),
    }
}

/// Merge runs of segments into single free-tangent cubics wherever the objective prefers
/// it. `vertices` are the measured-point indices the segmentation chose.
///
/// Runs `MAX_ROUNDS` sweeps at most, stopping early when a sweep merges nothing, and
/// returns how many merges were made. Does nothing unless there are at least two
/// segments and exactly one more vertex than segments. The path's start and end never
/// move.
pub fn merge_free_cubics(
    path: &mut FittedPath,
    poly: &Polyline,
    vertices: &[usize],
    cfg: &FitConfig,
) -> usize {
    merge_free_cubics_keeping(path, poly, vertices, cfg, &[])
}

/// [`merge_free_cubics`], never absorbing any of the measured-point indices in `keep`
/// (ascending): a run with one of them strictly inside it is not tried. The crossing repair's
/// pinned refit (`crate::multimodel::optimal_multimodel_forced`) keeps its pins this way, so
/// it gets the same merged, compact curves as the fit it replaces everywhere else. With
/// `keep` empty this is [`merge_free_cubics`].
pub fn merge_free_cubics_keeping(
    path: &mut FittedPath,
    poly: &Polyline,
    vertices: &[usize],
    cfg: &FitConfig,
    keep: &[usize],
) -> usize {
    if path.segments.len() < 2 || vertices.len() != path.segments.len() + 1 {
        return 0;
    }
    // `vertices` has to be kept in step with the segments it indexes. Splicing the path
    // alone leaves every later span misaligned with the segments it is compared against,
    // and the pass then merges on nonsense: parameters rose 34% on a pass whose whole
    // purpose is to remove segments, which is impossible if the bookkeeping is right.
    let mut verts: Vec<usize> = vertices.to_vec();
    let mut merged = 0usize;
    let mut rejected = RejectedRuns::default();
    for _ in 0..MAX_ROUNDS {
        let before = merged;
        merged += merge_round(path, poly, &mut verts, cfg, &mut rejected, keep);
        if merged == before {
            break;
        }
    }
    merged
}

/// The runs a [`merge_free_cubics`] call has already tried and turned down, each named by
/// its vertex indices (`verts[m..=m + run]`, padded with `usize::MAX`).
///
/// Local invalidation, as in the pair-contraction simplifier of Garland & Heckbert (1997),
/// "Surface Simplification Using Quadric Error Metrics", SIGGRAPH,
/// https://www.cs.cmu.edu/~garland/Papers/quadrics.pdf: after a contraction only the
/// candidates that touch the changed element are re-costed. Here the sweep is kept in its
/// own order (so which merges happen does not change) and a run is simply not re-tried
/// unless it touches a segment a merge created. A run is a pure function of its vertices:
/// the path's start and every segment's end point never move (a merged cubic ends where
/// its run ended), and a segment between two consecutive vertices can never be replaced
/// while both survive, because a merge only creates segments between vertices that had
/// others between them. So a run seen again with the same vertices is the same run, with
/// the same free cubic and the same costs, and it would be turned down again. Measured on
/// the 246-icon screen set: 2,467 of 12,248 attempts (20%) were such repeats, all turned
/// down again, and sweeps after the first found 16 merges in 2,996 attempts.
#[derive(Default)]
struct RejectedRuns(std::collections::HashSet<[usize; MAX_RUN + 1]>);

impl RejectedRuns {
    /// The key of the run of `run` segments from segment `m`.
    fn key(verts: &[usize], m: usize, run: usize) -> [usize; MAX_RUN + 1] {
        let mut k = [usize::MAX; MAX_RUN + 1];
        k[..=run].copy_from_slice(&verts[m..=m + run]);
        k
    }
}

/// One sweep of the pass. Repeated by the caller until it stops finding anything.
///
/// At each segment `m`, runs of `MAX_RUN` down to 2 segments starting there are tried,
/// longest first; a run qualifies if it covers more than three and at most [`MAX_SPAN`]
/// measured points and contains no arc. The first run whose free cubic ([`free_cubic`],
/// through the run's actual start and end on the path) costs less than the segments it
/// replaces,
///
/// ```text
///     ½·χ²_new + λ·(params_cubic + BREAK_PARAMS)  <  ½·Σχ²_old + λ·Σparams_old (+ SMOOTH_SLACK·λ)
/// ```
///
/// is spliced in and `verts` loses the absorbed interior vertices. A run with a vertex of
/// `keep` (ascending measured-point indices) strictly inside it is not tried. Returns the
/// number of merges.
fn merge_round(
    path: &mut FittedPath,
    poly: &Polyline,
    verts: &mut Vec<usize>,
    cfg: &FitConfig,
    rejected: &mut RejectedRuns,
    keep: &[usize],
) -> usize {
    let mut merged = 0usize;
    let mut m = 0usize;
    while m + 1 < path.segments.len() {
        let mut best: Option<(usize, [Point; 4], f64)> = None;
        // Longest run first: a corner is usually three segments, and absorbing all of it
        // is what removes the kink rather than moving it.
        for run in (2..=MAX_RUN.min(path.segments.len() - m)).rev() {
            if m + run >= verts.len() {
                continue;
            }
            let (a, b) = (verts[m], verts[m + run]);
            if b <= a + 3 || b - a > MAX_SPAN {
                continue;
            }
            // A pinned vertex stays a vertex.
            if !keep.is_empty()
                && verts[m + 1..m + run]
                    .iter()
                    .any(|v| keep.binary_search(v).is_ok())
            {
                continue;
            }
            // An arc carries its own parametrisation; leave those runs alone.
            if path.segments[m..m + run]
                .iter()
                .any(|s| matches!(s, Segment::Arc { .. }))
            {
                continue;
            }
            // Turned down before with these very vertices, so turned down again.
            let key = RejectedRuns::key(verts, m, run);
            if rejected.0.contains(&key) {
                continue;
            }
            // Both sides are scored by the objective that chose the run. The old side does
            // not depend on the candidate, so it is priced first.
            let mut old_chi2 = 0.0;
            let mut old_params = 0.0;
            let mut cur = if m == 0 {
                path.start
            } else {
                path.segments[m - 1].end()
            };
            for q in m..m + run {
                let (sa, sb) = (verts[q], verts[q + 1]);
                let seg = &path.segments[q];
                old_params += params_of(seg);
                if let Segment::Cubic(c1, c2, e) = *seg {
                    old_params += crate::candidates::turn::over_turn_params_of(cur, c1, c2, e);
                }
                let quad = match *seg {
                    Segment::Cubic(c1, c2, e) => [cur, c1, c2, e],
                    Segment::Line(e) => [cur, cur, e, e],
                    Segment::Arc { end, .. } => [cur, cur, end, end],
                };
                old_chi2 += chi2(&quad, poly, sa, sb);
                cur = seg.end();
            }
            let old_cost = 0.5 * old_chi2 + cfg.lambda * old_params;
            // A smoothness prior, expressed where it can be paid for.
            //
            // The objective has no preference between a curve and a polyline that fit
            // equally well, and a line is a third the price, so runs of short chords
            // survive wherever they are honest. Preferring the curve is a claim about
            // icons rather than about the pixels, and this is the one place it can be made
            // without disturbing anything else: the run's own vertices are kept, only the
            // model through them changes, and the cost of being wrong is bounded by the
            // slack allowed here. Zero slack is the objective's own answer.
            let limit = old_cost + SMOOTH_SLACK * cfg.lambda;
            // The free cubic costs at least its parameters: `½·χ² ≥ 0`, and adding a
            // non-negative number cannot round below the other addend. A run that already
            // costs no more than that floor can never be replaced, so its search, most of
            // the pass's time, is not run. This is the dynamic program's own price-floor
            // argument (`crate::multimodel`) applied to the merge. Not from the literature:
            // it is a bound of this objective.
            let floor = cfg.lambda * (crate::multimodel::params_cubic() + BREAK_PARAMS);
            if floor >= limit {
                rejected.0.insert(key);
                continue;
            }
            // Where this run actually starts and ends on the path, not on the contour.
            let run_start = if m == 0 {
                path.start
            } else {
                path.segments[m - 1].end()
            };
            let run_end = path.segments[m + run - 1].end();
            // A run that no cubic comes near costs a few guided steps, not a whole search.
            // The merge needs `½·χ² + floor < limit`, hence the residual asked about.
            let found = FreeCubicSearch::new(poly, a, b, run_start, run_end)
                .filter(|search| !search.hopeless(2.0 * (limit - floor)))
                .and_then(|search| search.solve());
            let Some((c, new_chi2)) = found else {
                rejected.0.insert(key);
                continue;
            };
            if cubic_self_intersects(c[0], c[1], c[2], c[3]) {
                rejected.0.insert(key);
                continue;
            }
            let new_cost = 0.5 * new_chi2
                + floor
                + cfg.lambda * crate::candidates::turn::over_turn_params_of(c[0], c[1], c[2], c[3]);
            if new_cost < limit {
                best = Some((run, c, new_cost));
                break;
            }
            rejected.0.insert(key);
        }

        if let Some((run, c, _)) = best {
            path.segments
                .splice(m..m + run, [Segment::Cubic(c[1], c[2], c[3])]);
            // Drop the interior vertices the merge absorbed, so the two stay aligned.
            verts.drain(m + 1..m + run);
            debug_assert_eq!(verts.len(), path.segments.len() + 1);
            merged += 1;
            m += 1;
        } else {
            m += 1;
        }
    }
    merged
}

// --- sharp corners the program rounded off --------------------------------------------

/// Longest chord, in pixels, of a cubic that may be a rounded-off corner rather than a
/// curve the artist drew. The anti-aliasing chamfer at a corner spans about one pixel
/// per side, so a cubic bridging two lines over less than this is far more likely to be
/// the chamfer than a fillet: at 128 px intake a genuine fillet that small is invisible.
pub const SHARPEN_MAX_CHORD: f64 = 2.5;
/// Longest chord of a cubic that may be a whole short *edge* with a chamfered corner at
/// each end — the end of a 3-6 px bar, a glyph terminal — which the program fits as one
/// cubic through both chamfers. Replaced by the edge's own line, taken from the cubic's
/// middle, meeting the neighbours at two sharp corners.
pub const SHARPEN_MAX_EDGE: f64 = 8.0;
/// Turn between the two lines from which their meeting is treated as a corner.
///
/// The same 30 degrees as [`crate::CORNER_TURN_MIN`], and deliberately so: a corner is a
/// corner, and the two passes asking the question should not be able to answer it
/// differently. They were independent copies of `PI / 6.0` until 2026-09-08.
pub const SHARPEN_MIN_TURN: f64 = crate::CORNER_TURN_MIN;

/// Replace short cubics that bridge two lines meeting at an angle with the lines' actual
/// intersection: one vertex instead of a cubic, four parameters fewer, and the corner
/// where the artist put it.
///
/// Why the program produces these: the contour samples around a corner lie on the
/// coverage level set, which rounds the corner off by about a pixel. To the residual
/// those samples *are* a small fillet, so a cubic through them beats two lines that
/// miss them — the residual cannot tell a rasterised sharp corner from a sub-pixel
/// fillet. The prior settles it: icon and logo artists draw corners; a fillet under
/// two pixels at this scale is not something they draw, it is something the renderer
/// did. This is the same argument that lets `adjust_vertices_at` cross the chamfer.
///
/// Guarded by geometry, not residual: the two lines must turn by at least
/// [`SHARPEN_MIN_TURN`], their intersection must lie ahead of the first line and behind
/// the second (a convex corner between them, not a crossing behind the cubic), and it
/// must sit within the chamfer allowance of the cubic's endpoints so a genuine long
/// fillet is never collapsed. Returns the number of corners sharpened.
pub fn sharpen_corners(path: &mut FittedPath) -> usize {
    let n = path.segments.len();
    if n < 3 {
        return 0;
    }
    let mut starts: Vec<Point> = Vec::with_capacity(n);
    let mut cur = path.start;
    for s in &path.segments {
        starts.push(cur);
        cur = s.end();
    }
    // A ring: the last segment returns to the start, so segment 0 has a predecessor.
    let looped = cur.dist(path.start) < 1e-9;
    let around = |i: usize| ring_neighbours(i, n, looped);
    let found: Vec<_> = (0..n)
        .map(|i| corner_for(path, &starts, i, around(i).0, around(i).1))
        .collect();
    // Of two pieces side by side only the shorter goes: its corner moves the end of the other.
    let length = |i: usize| (starts[i].dist(path.segments[i].end()), i);
    let goes = |i: usize| {
        let (prev, next) = around(i);
        let first =
            |j: Option<usize>| j.is_none_or(|j| found[j].is_none() || length(i) < length(j));
        found[i].filter(|_| first(prev) && first(next))
    };
    let mut out: Vec<Segment> = Vec::with_capacity(n);
    let mut new_start = path.start;
    // When segment 0 is sharpened its predecessor is the *last* segment, which is not
    // in `out` yet; remember where it must end.
    let mut last_end: Option<Point> = None;
    let mut sharpened = 0usize;
    for (i, segment) in path.segments.iter().enumerate() {
        let Some((h1, h2)) = goes(i) else {
            out.push(segment.clone());
            continue;
        };
        // The segment is dropped; the line before it now runs on to the corner.
        if i == 0 {
            last_end = Some(h1);
            new_start = h1;
        } else {
            end_last_line_at(&mut out, h1);
        }
        if let Some(h2) = h2 {
            out.push(Segment::Line(h2));
            sharpened += 1;
        }
        if i == n - 1 && looped {
            // The ring begins where its last corner is.
            new_start = h2.unwrap_or(h1);
        }
        sharpened += 1;
    }
    if sharpened > 0 {
        if let Some(p) = last_end {
            end_last_line_at(&mut out, p);
        }
        path.start = new_start;
        path.segments = out;
    }
    sharpened
}

/// Indices of the segments before and after segment `i` of `n`, wrapping round a ring;
/// `None` past the ends of an open path.
fn ring_neighbours(i: usize, n: usize, looped: bool) -> (Option<usize>, Option<usize>) {
    let prev = if i >= 1 {
        Some(i - 1)
    } else if looped {
        Some(n - 1)
    } else {
        None
    };
    let next = if i + 1 < n {
        Some(i + 1)
    } else if looped {
        Some(0)
    } else {
        None
    };
    (prev, next)
}

/// If segment `i` (starting at `starts[i]`) should be sharpened away, the corner(s) that
/// replace it: `(h1, None)` when the line before and the line after meet at one corner
/// `h1`, `(h1, Some(h2))` when a short cubic was a whole edge with a corner at each end.
///
/// Only a segment between two lines qualifies. A cubic with a chord up to
/// [`SHARPEN_MAX_EDGE`] is tried as described in [`corners_of_short_cubic`]; a line with
/// a chord up to [`SHARPEN_MAX_CHORD`] is a chamfer the program drew straight, and is
/// replaced by the neighbours' own meeting point ([`corner_between`]). Arcs are left
/// alone.
fn corner_for(
    path: &FittedPath,
    starts: &[Point],
    i: usize,
    prev: Option<usize>,
    next: Option<usize>,
) -> Option<(Point, Option<Point>)> {
    let (Some(p), Some(q)) = (prev, next) else {
        return None;
    };
    if !matches!(path.segments[p], Segment::Line(_))
        || !matches!(path.segments[q], Segment::Line(_))
    {
        return None;
    }
    let a = starts[p];
    let b = path.segments[q].end();
    let s0 = starts[i];
    match path.segments[i] {
        Segment::Cubic(c1, c2, e) if s0.dist(e) <= SHARPEN_MAX_EDGE => {
            let (d0, d1) = (unit_vec(s0 - a)?, unit_vec(b - e)?);
            corners_of_short_cubic([s0, c1, c2, e], (a, d0), (b, d1))
        }
        Segment::Line(e) if s0.dist(e) <= SHARPEN_MAX_CHORD => {
            let (d0, d1) = (unit_vec(s0 - a)?, unit_vec(b - e)?);
            corner_between(a, d0, s0, b, d1, e).map(|hit| (hit, None))
        }
        _ => None,
    }
}

/// The corner(s) that replace a short cubic `c` between the incoming line (through `a`,
/// direction `d0`) and the outgoing one (through `b`, direction `d1`).
///
/// One corner, if the cubic is the chamfer itself: its chord is at most
/// [`SHARPEN_MAX_CHORD`] and the two lines meet within the chamfer allowance of its ends.
/// Otherwise two corners, if it is a short edge with a chamfer at each end: the edge's
/// own line is taken through the cubic's midpoint along its tangent there, and it must
/// meet each neighbour at a corner, the two corners between 1 px and
/// [`SHARPEN_MAX_EDGE`] apart.
fn corners_of_short_cubic(
    c: [Point; 4],
    (a, d0): (Point, Vec2),
    (b, d1): (Point, Vec2),
) -> Option<(Point, Option<Point>)> {
    let (s0, e) = (c[0], c[3]);
    let m = eval_cubic(c, 0.5);
    let dm = unit_vec(cubic_tangent_at(c, 0.5));
    if s0.dist(e) <= SHARPEN_MAX_CHORD {
        if let Some(hit) = corner_between(a, d0, s0, b, d1, e) {
            return Some((hit, None));
        }
    }
    let dm = dm?;
    let h1 = corner_between(a, d0, s0, m, dm, s0);
    let h2 = corner_between(m, dm, e, b, d1, e);
    if let (Some(h1), Some(h2)) = (h1, h2) {
        if h1.dist(h2) >= 1.0 && h1.dist(h2) <= SHARPEN_MAX_EDGE {
            return Some((h1, Some(h2)));
        }
    }
    None
}

/// Move the end of the last segment in `out` to `p`, if that segment is a line.
fn end_last_line_at(out: &mut [Segment], p: Point) {
    if let Some(last @ Segment::Line(_)) = out.last_mut() {
        *last = Segment::Line(p);
    }
}

/// The corner where the line through `a` with direction `d0` meets the line through `b`
/// with direction `d1`, if the two turn by at least [`SHARPEN_MIN_TURN`], the meeting
/// lies ahead of `p0` along the first line and behind `p1` along the second (a convex
/// corner between them, not a crossing behind the cubic), and it is within the chamfer
/// allowance of both `p0` and `p1` — the measured points the corner is recovered from.
///
/// The intersection is `a + t·d0` with `t = ((b − a) × d1) / (d0 × d1)`, and the
/// allowance is `min(3, CORNER_CHAMFER / max(0.2, sin(½(π − turn)))) + 0.5` px, the
/// chamfer allowance of [`crate::adjust_vertices_at`] plus half a pixel. `d0` and `d1`
/// must be unit vectors; near-parallel lines (`|d0 × d1| ≤ 1e-9`) have no corner.
fn corner_between(a: Point, d0: Vec2, p0: Point, b: Point, d1: Vec2, p1: Point) -> Option<Point> {
    let turn = d0.cross(d1).abs().det_atan2(d0.dot(d1));
    let denom = d0.cross(d1);
    if turn < SHARPEN_MIN_TURN || denom.abs() <= 1e-9 {
        return None;
    }
    let t = (b - a).cross(d1) / denom;
    let hit = Point::new(a.x + d0.x * t, a.y + d0.y * t);
    let half_interior = 0.5 * (std::f64::consts::PI - turn);
    let allow = (crate::CORNER_CHAMFER / half_interior.det_sin().max(0.2)).min(3.0) + 0.5;
    // The corner lies ahead of the first line's last sample and behind the second's
    // first, give or take the chamfer: a sample can sit a fraction past the corner along
    // the *other* edge, so the sign test carries the same slack as the distance test.
    let ahead = (hit - p0).dot(d0) >= -allow;
    let behind = (p1 - hit).dot(d1) >= -allow;
    if ahead && behind && hit.dist(p0) <= allow && hit.dist(p1) <= allow {
        Some(hit)
    } else {
        None
    }
}

/// The derivative of a cubic at `t`, `3·((1−t)²(p1−p0) + 2(1−t)t(p2−p1) + t²(p3−p2))`.
/// Kept apart from [`crate::curves::cubic_tangent`], which rounds differently.
fn cubic_tangent_at(p: [Point; 4], t: f64) -> Vec2 {
    let u = 1.0 - t;
    Vec2 {
        x: 3.0
            * (u * u * (p[1].x - p[0].x)
                + 2.0 * u * t * (p[2].x - p[1].x)
                + t * t * (p[3].x - p[2].x)),
        y: 3.0
            * (u * u * (p[1].y - p[0].y)
                + 2.0 * u * t * (p[2].y - p[1].y)
                + t * t * (p[3].y - p[2].y)),
    }
}

/// `v` normalised, or `None` for a length at or below 1e-12.
fn unit_vec(v: Vec2) -> Option<Vec2> {
    let n = v.norm();
    if n > 1e-12 {
        Some(Vec2 {
            x: v.x / n,
            y: v.y / n,
        })
    } else {
        None
    }
}

// The research-only snap passes, `snap_axis_aligned` (`INKVEC_AXIS`) and
// `snap_smooth_joins` (`INKVEC_G1`).
#[cfg(feature = "research")]
mod snap;
#[cfg(feature = "research")]
pub use snap::{snap_axis_aligned, snap_smooth_joins, PARAMS_AXIS_LINE, PARAMS_SMOOTH_CUBIC};

#[cfg(test)]
mod tests;
