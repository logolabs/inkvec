//! The least-squares solve of one independent part of the drawing.
//!
//! The objective, in units of the squared pixel residual:
//!
//! `E(x) = ½·Σ_pixels ‖r(x)‖² + s²·(Σ_joins λ·(turn/θ)² + Σ_legs λ·‖ℓ − ℓ⁰‖²/‖ℓ⁰‖² + ½·Σ_i (dᵢ·(xᵢ − xᵢ⁰))²)`
//!
//! with `r` the exactly rendered residual of the pixels the drawing cuts, `s²` its mean
//! square at the start (what the pixels are worth against a nat), the fit's own price for a
//! turn at a join that is not held smooth, a price for changing a leg `ℓ` of a control polygon
//! by much of its own length, and an anchor of one nat per pixel moved, which only decides
//! what the pixels say nothing about.
//!
//! The legs matter where pieces are short. Between two junctions a piece can be half a pixel
//! long; the pixels then hardly say which way it points, and before it had a price they
//! turned it round (`twemoji/1faa3` at 128 px: one outline of 35 corners went from 2436 to
//! 3740 degrees of turning for a few grey levels). On 123 icons at 128 px the price took the
//! turning gap from +0.4 % to -0.1 % of what it was without the refit, and the error against
//! the artist's file, at sixteen times the raster's resolution, from 0.776 to 0.759 of it.
//!
//! `r` is differentiated exactly and cheaply (`Problem::visit_cut`), one pixel depends on
//! the few numbers of the curves crossing it, and the residuals are small, so this is a
//! sparse Gauss–Newton problem: each step solves `(JᵀJ + μ·D)·d = −Jᵀr` by an envelope
//! Cholesky after a reverse Cuthill–McKee ordering, and is kept only when the re-rendered
//! objective fell (Levenberg–Marquardt).
//!
//! Method from: Marquardt (1963), An algorithm for least-squares estimation of nonlinear
//! parameters, J. SIAM 11(2), <https://doi.org/10.1137/0111030>; Cuthill, McKee (1969),
//! Reducing the bandwidth of sparse symmetric matrices, Proc. 24th ACM Nat. Conf.,
//! <https://doi.org/10.1145/800195.805928>, reversed as in George, Liu (1981), Computer
//! Solution of Large Sparse Positive Definite Systems. The pixel derivative is the boundary
//! term of Li, Aittala, Durand, Lehtinen (2018), Differentiable Monte Carlo ray tracing
//! through edge sampling, ACM TOG 37(6), <https://doi.org/10.1145/3272127.3275109>, which
//! Li, Lukáč, Gharbi, Ragan-Kelley (2020), Differentiable vector graphics rasterization for
//! editing and learning, ACM TOG 39(6), <https://doi.org/10.1145/3414685.3417871>, apply to
//! vector drawings; adapted: they sample it, here it is integrated in closed form, and used
//! for second-order steps instead of a stochastic gradient descent.

use inkvec_core::Point;

use super::super::band::BandScratch;
use super::super::{Problem, Prov, Vars, MAX_TOTAL};
use super::params::{Entry, Params};
use crate::ribbon::skyline::Skyline;

/// Most Levenberg–Marquardt steps of a refit.
pub(super) const MAX_STEPS: usize = 12;
/// The most multiplications one step's equations may take ([`Skyline::work`]); a part that needs
/// more stays as it is. The most that one of the gate's icons takes is 19 million
/// (`noto-emoji/emoji_u1f6c0_1f3ff` as a JPEG); the specks of a noisy logo, 16,000 unknowns that all
/// hang together, took 700 million, a hundred times over.
const MAX_WORK: u64 = 200_000_000;
/// Relative decrease of the objective below which a part is done.
const TOL: f64 = 2e-3;
/// Root-mean-square residual, sRGB per channel over the pixels a part cuts, below which it
/// is left alone: three quarters of a grey level. Rounding coordinates to 0.01 px alone
/// moves a black and white edge's pixels by 0.74 levels (`255·0.01/√12`) and an 8-bit image
/// is only right to half a level, so below this the pixels and the document agree to within
/// what either can say, and a "gain" would be a fit to their rounding.
const SETTLED: f64 = 0.75 / 255.0;
/// The fit's price of a number and of a full corner, nats (`FitConfig::lambda` at the default
/// precision is close to this at every size).
const PRICE: f64 = 8.5;

/// One independent part: the renderer's edges and runs, and the unknowns behind them.
pub(super) struct Part {
    pub active: super::super::lbfgs::Active,
    pub unknowns: Vec<u32>,
    pub joins: Vec<super::params::Join>,
    pub legs: Vec<super::params::Leg>,
}

impl Part {
    /// Its boundaries.
    pub(super) fn edges(&self) -> impl Iterator<Item = usize> + '_ {
        self.active.edges.iter().map(|&k| k as usize)
    }

    /// Whether any of them keeps some of its move, given each boundary's share.
    pub(super) fn moved(&self, keep: &[f64]) -> bool {
        self.edges().any(|k| keep[k] > 0.0)
    }
}

/// What a solve did.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Outcome {
    pub steps: usize,
    pub before: f64,
    pub after: f64,
    /// A step was refused because it left the band: from where it stops, set up anew, the
    /// part can go further.
    pub stuck: bool,
}

/// In [`Work::local`]: an unknown the part being solved does not move.
const HELD: u32 = u32::MAX;

/// Buffers shared by the parts.
pub(super) struct Work {
    pub pos: Vec<Point>,
    /// Per renderer vertex, its derivative entries' range in `rows`, whose unknowns are
    /// numbered as in the part.
    span: Vec<(u32, u32)>,
    rows: Vec<Entry>,
    /// Per unknown, its index in the part being solved, or [`HELD`].
    local: Vec<u32>,
    scratch: BandScratch,
    pub chain: Vec<Point>,
    ends: Vec<u32>,
    pixels: Rows,
}

impl Work {
    pub(super) fn new(vars: &Vars, unknowns: usize) -> Work {
        Work {
            pos: vars.start.clone(),
            span: vec![(0, 0); vars.start.len()],
            rows: Vec::new(),
            local: vec![HELD; unknowns],
            scratch: BandScratch::default(),
            chain: Vec::new(),
            ends: Vec::new(),
            pixels: Rows::default(),
        }
    }
}

/// The pixels' rows of the Jacobian and their residuals.
///
/// A pixel's row has an entry for each unknown its curves hang on, and many pixels hang on the
/// same ones in the same order: those share a set, so that whatever only depends on which
/// unknowns there are is worked out once a set.
#[derive(Default)]
struct Rows {
    /// The sets, one after another, and where each ends.
    sets: Vec<u32>,
    ends: Vec<usize>,
    /// Per pixel, its set.
    of: Vec<u32>,
    /// Per pixel, the derivatives of red by each unknown of its set, then of green, blue and
    /// the opacity.
    val: Vec<f64>,
    res: Vec<[f64; 4]>,
    /// Per unknown, the last set that begins with it, and per set, the one before it that
    /// begins with the same: where to look for a set.
    last: Vec<u32>,
    older: Vec<u32>,
    /// The pixel at hand: its unknowns, their derivatives, and where each unknown is.
    set: Vec<u32>,
    by: Vec<[f64; 4]>,
    slot: Vec<u32>,
}

impl Rows {
    /// Forget the pixels; `n` unknowns.
    fn reset(&mut self, n: usize) {
        self.sets.clear();
        self.ends.clear();
        self.of.clear();
        self.val.clear();
        self.res.clear();
        self.older.clear();
        for v in [&mut self.last, &mut self.slot] {
            v.clear();
            v.resize(n, u32::MAX);
        }
    }

    /// Set number `s`.
    fn set(&self, s: usize) -> &[u32] {
        &self.sets[s.checked_sub(1).map_or(0, |p| self.ends[p])..self.ends[s]]
    }

    fn all_sets(&self) -> impl Iterator<Item = &[u32]> {
        (0..self.ends.len()).map(|s| self.set(s))
    }

    /// Add to the pixel at hand's derivative by unknown `i`.
    fn add(&mut self, i: u32, d: [f64; 4]) {
        let at = self.slot[i as usize] as usize;
        if let Some(by) = self.by.get_mut(at) {
            for (o, d) in by.iter_mut().zip(d) {
                *o += d;
            }
        } else {
            self.slot[i as usize] = self.set.len() as u32;
            self.set.push(i);
            self.by.push(d);
        }
    }

    /// Done with the pixel at hand.
    fn push(&mut self, res: [f64; 4]) {
        let Some(&first) = self.set.first() else {
            return;
        };
        let mut s = self.last[first as usize];
        while s != u32::MAX && self.set(s as usize) != self.set {
            s = self.older[s as usize];
        }
        if s == u32::MAX {
            s = self.ends.len() as u32;
            self.older.push(self.last[first as usize]);
            self.last[first as usize] = s;
            self.sets.extend_from_slice(&self.set);
            self.ends.push(self.sets.len());
        }
        self.of.push(s);
        self.res.push(res);
        for c in 0..4 {
            self.val.extend(self.by.iter().map(|d| d[c]));
        }
        for i in self.set.drain(..) {
            self.slot[i as usize] = u32::MAX;
        }
        self.by.clear();
    }

    /// The pixels: each one's set, derivatives and residual.
    fn pixels(&self) -> impl Iterator<Item = (usize, &[f64], &[f64; 4])> {
        let mut at = 0;
        self.of.iter().zip(&self.res).map(move |(&s, r)| {
            let from = at;
            at += 4 * self.set(s as usize).len();
            (s as usize, &self.val[from..at], r)
        })
    }
}

/// The half sum of squared residuals of the part's pixels with its edges' chains at
/// `work.pos`.
pub(super) fn data(prob: &mut Problem, work: &mut Work) -> f64 {
    prob.bucket_band(&work.pos);
    let band = prob.band.as_ref().expect("the band is set up");
    0.5 * prob.band_data(band, &work.pos, &mut work.scratch, None)
}

/// Place edge `k`'s chain (already in `work.chain`) at its vertices; `false` when a vertex
/// is further from its start than the band reaches.
pub(super) fn place(vars: &Vars, k: usize, work: &mut Work) -> bool {
    let mut near = true;
    for (&v, &p) in vars.var[k].iter().zip(&work.chain) {
        let v = v as usize;
        near &= vars.start[v].dist(p) < MAX_TOTAL - 0.02;
        work.pos[v] = p;
    }
    near
}

/// The objective at `x`, infinite where the drawing has left the band.
fn objective(
    prob: &mut Problem,
    params: &Params,
    part: &Part,
    x: &[f64],
    unit: f64,
    work: &mut Work,
) -> f64 {
    let mut near = true;
    for &k in &part.active.edges {
        let (path, prim) = params.edge(k as usize, x);
        work.chain.clear();
        params.chain(k as usize, &path, prim.as_ref(), &mut work.chain);
        near &= place(prob.vars, k as usize, work);
    }
    if !near {
        return f64::INFINITY;
    }
    data(prob, work) + unit * priors(params, part, x)
}

/// The prior terms, in nats.
fn priors(params: &Params, part: &Part, x: &[f64]) -> f64 {
    let limit = inkvec_fit::cost::g1_break_radians();
    let turns: f64 = part
        .joins
        .iter()
        .map(|&j| {
            let t = params.join_turn(j, x) / limit;
            PRICE * t * t
        })
        .sum();
    let legs: f64 = part
        .legs
        .iter()
        .map(|&l| {
            let d = params.leg_change(l, x);
            PRICE * d.dot(d)
        })
        .sum();
    let anchor: f64 = part
        .unknowns
        .iter()
        .map(|&i| {
            let i = i as usize;
            let d = params.scale[i] * (x[i] - params.start[i]);
            0.5 * d * d
        })
        .sum();
    turns + legs + anchor
}

/// Linearise the pixels at `x`, into `out`.
fn linearise(
    prob: &mut Problem,
    params: &Params,
    part: &Part,
    x: &[f64],
    work: &mut Work,
    out: &mut Rows,
) {
    work.rows.clear();
    for &k in &part.active.edges {
        let k = k as usize;
        work.chain.clear();
        work.ends.clear();
        // The derivatives by the unknowns that move, numbered as they are in the part.
        let (mut at, mut to) = (work.rows.len(), work.rows.len());
        params.linear(k, x, &mut work.chain, &mut work.rows, &mut work.ends);
        for (&v, &end) in prob.vars.var[k].iter().zip(&work.ends) {
            let from = to;
            while at < end as usize {
                let (i, ex, ey) = work.rows[at];
                let i = work.local[i as usize];
                if i != HELD {
                    work.rows[to] = (i, ex, ey);
                    to += 1;
                }
                at += 1;
            }
            work.span[v as usize] = (from as u32, to as u32);
        }
        work.rows.truncate(to);
        place(prob.vars, k, work);
    }
    prob.bucket_band(&work.pos);
    out.reset(part.unknowns.len());
    let (pos, span, rows) = (&work.pos, &work.span, &work.rows);
    let band = prob.band.as_ref().expect("the band is set up");
    prob.visit_cut(band, |res, pieces| {
        for (pc, dc) in pieces {
            let (va, vb) = match (pc.from_prov, pc.to_prov) {
                (Prov::CrossV { a, b, .. } | Prov::CrossH { a, b, .. }, _)
                | (_, Prov::CrossV { a, b, .. } | Prov::CrossH { a, b, .. })
                | (Prov::Vertex(a), Prov::Vertex(b)) => (a as usize, b as usize),
            };
            let (a, b) = (pos[va], pos[vb]);
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let len2 = dx * dx + dy * dy;
            if len2 < 1e-24 {
                continue;
            }
            // Where along the chord the piece's middle is, and its normal times its length.
            let (mx, my) = (
                0.5 * (pc.from.x + pc.to.x) - a.x,
                0.5 * (pc.from.y + pc.to.y) - a.y,
            );
            let m = (mx * dx + my * dy) / len2;
            let (nx, ny) = (-(pc.to.y - pc.from.y), pc.to.x - pc.from.x);
            for (v, w) in [(va, 1.0 - m), (vb, m)] {
                let (s, e) = span[v];
                for &(i, ex, ey) in &rows[s as usize..e as usize] {
                    let q = w * (nx * ex + ny * ey);
                    out.add(i, [q * dc[0], q * dc[1], q * dc[2], q * dc[3]]);
                }
            }
        }
        out.push(res);
    });
}

/// A reverse Cuthill–McKee ordering of `n` unknowns coupled by `rows` and `joins`:
/// `order[i]` is the place of unknown `i`.
fn ordering(n: usize, rows: &Rows, joins: &[Vec<(u32, f64)>]) -> Vec<u32> {
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut couple = |set: &[u32]| {
        for &i in set {
            adj[i as usize].extend(set.iter().copied().filter(|&j| j != i));
        }
    };
    rows.all_sets().for_each(&mut couple);
    for j in joins {
        let set: Vec<u32> = j.iter().map(|e| e.0).collect();
        couple(&set);
    }
    for a in &mut adj {
        a.sort_unstable();
        a.dedup();
    }
    let degree: Vec<usize> = adj.iter().map(Vec::len).collect();
    let mut seen = vec![false; n];
    let mut list: Vec<u32> = Vec::with_capacity(n);
    let mut by_degree: Vec<u32> = (0..n as u32).collect();
    by_degree.sort_by_key(|&i| degree[i as usize]);
    for &root in &by_degree {
        if seen[root as usize] {
            continue;
        }
        let begin = list.len();
        seen[root as usize] = true;
        list.push(root);
        let mut at = begin;
        while at < list.len() {
            let i = list[at] as usize;
            at += 1;
            let mut next: Vec<u32> = adj[i]
                .iter()
                .copied()
                .filter(|&j| !seen[j as usize])
                .collect();
            next.sort_by_key(|&j| degree[j as usize]);
            for j in next {
                seen[j as usize] = true;
                list.push(j);
            }
        }
    }
    let mut order = vec![0u32; n];
    for (place, &i) in list.iter().rev().enumerate() {
        order[i as usize] = place as u32;
    }
    order
}

/// The priors that couple unknowns, joins and legs, as residuals beside the pixels': each
/// one's derivatives, and its value, whose half square is its price in nats.
struct Prices {
    rows: Vec<Vec<(u32, f64)>>,
    values: Vec<f64>,
}

impl Prices {
    fn new(params: &Params, part: &Part, x: &mut [f64], local: &[u32]) -> Prices {
        let mut turns: Vec<Vec<(u32, f64)>> =
            Vec::with_capacity(part.joins.len() + 2 * part.legs.len());
        let mut values = Vec::with_capacity(turns.capacity());
        // A price as a residual whose half square it is.
        let root = (2.0 * PRICE).sqrt();
        for &j in &part.joins {
            let weigh = root / inkvec_fit::cost::g1_break_radians();
            let mut row = Vec::new();
            values.push(weigh * params.turn_row(j, x, &mut row));
            row.retain(|e| local[e.0 as usize] != HELD);
            for e in &mut row {
                *e = (local[e.0 as usize], weigh * e.1);
            }
            turns.push(row);
        }
        for &l in &part.legs {
            let mut row = Vec::new();
            let d = params.leg_row(l, x, &mut row);
            let axis = |of: fn(&Entry) -> f64| -> Vec<(u32, f64)> {
                row.iter()
                    .filter(|e| of(e) != 0.0 && local[e.0 as usize] != HELD)
                    .map(|e| (local[e.0 as usize], root * of(e)))
                    .collect()
            };
            values.extend([root * d.x, root * d.y]);
            turns.extend([axis(|e| e.1), axis(|e| e.2)]);
        }
        Prices {
            rows: turns,
            values,
        }
    }
}

/// `out[i] = u[0]·of[0][i] + u[1]·of[1][i] + …` over the first `C` channels.
#[inline(always)]
fn products<const C: usize>(u: [f64; C], of: [&[f64]; C], out: &mut [f64]) {
    let n = out.len();
    let of = of.map(|v| &v[..n]);
    for (i, o) in out.iter_mut().enumerate() {
        let mut sum = u[0] * of[0][i];
        for c in 1..C {
            sum += u[c] * of[c][i];
        }
        *o = sum;
    }
}

/// Add the pixels' `JᵀJ` and `Jᵀr`, over the first `C` channels (the others hold zeros).
/// `cells` holds, for each set from where `at` says, where in the matrix each pair of its
/// unknowns goes.
fn pixels<const C: usize>(
    rows: &Rows,
    order: &[u32],
    (cells, at): (&[u32], &[usize]),
    hess: &mut Skyline,
    grad: &mut [f64],
) {
    let mut row: Vec<f64> = Vec::new();
    for (s, val, r) in rows.pixels() {
        let set = rows.set(s);
        let m = set.len();
        let of: [&[f64]; C] = std::array::from_fn(|c| &val[c * m..(c + 1) * m]);
        let res: [f64; C] = std::array::from_fn(|c| r[c]);
        row.resize(m.max(row.len()), 0.0);
        let mut to = &cells[at[s]..];
        for (a, &i) in set.iter().enumerate() {
            let u: [f64; C] = std::array::from_fn(|c| of[c][a]);
            let mut g = u[0] * res[0];
            for c in 1..C {
                g += u[c] * res[c];
            }
            grad[order[i as usize] as usize] += g;
            products(u, of, &mut row[..=a]);
            let (own, rest) = to.split_at(a + 1);
            to = rest;
            hess.add_at(own, &row[..=a]);
        }
    }
}

/// The normal equations of the pixels and the prices (`unit` squared residuals to a nat), in
/// the ordering's places: `JᵀJ` and `Jᵀr`. `alpha` is whether the opacity is a channel. `None` if
/// they would take more than [`MAX_WORK`] to solve.
fn normal(
    rows: &Rows,
    prices: &Prices,
    unit: f64,
    order: &[u32],
    alpha: bool,
) -> Option<(Skyline, Vec<f64>)> {
    let n = order.len();
    let place = |i: u32| order[i as usize] as usize;
    let mut first: Vec<usize> = (0..n).collect();
    let mut widen = |set: &mut dyn Iterator<Item = u32>, places: &mut Vec<usize>| {
        places.clear();
        places.extend(set.map(place));
        if let Some(&lo) = places.iter().min() {
            for &p in places.iter() {
                first[p] = first[p].min(lo);
            }
        }
    };
    let mut places = Vec::new();
    for set in rows.all_sets() {
        widen(&mut set.iter().copied(), &mut places);
    }
    for t in &prices.rows {
        widen(&mut t.iter().map(|e| e.0), &mut places);
    }
    if Skyline::work(&first) > MAX_WORK {
        return None;
    }
    let mut hess = Skyline::zeros(first);
    let mut grad = vec![0.0; n];
    let (mut cells, mut at) = (Vec::new(), Vec::with_capacity(rows.ends.len()));
    for set in rows.all_sets() {
        at.push(cells.len());
        for (a, &i) in set.iter().enumerate() {
            let pi = place(i);
            cells.extend(set[..=a].iter().map(|&j| {
                let pj = place(j);
                hess.at(pi.max(pj), pi.min(pj)) as u32
            }));
        }
    }
    let to = (&cells[..], &at[..]);
    if alpha {
        pixels::<4>(rows, order, to, &mut hess, &mut grad);
    } else {
        pixels::<3>(rows, order, to, &mut hess, &mut grad);
    }
    for (t, &q) in prices.rows.iter().zip(&prices.values) {
        for (a, &(i, u)) in t.iter().enumerate() {
            let pi = place(i);
            grad[pi] += unit * u * q;
            for &(j, v) in &t[..=a] {
                let pj = place(j);
                hess.add(pi.max(pj), pi.min(pj), unit * u * v);
            }
        }
    }
    Some((hess, grad))
}

/// Solve one part from `x`, in place, in at most `steps` steps.
pub(super) fn solve(
    prob: &mut Problem,
    params: &Params,
    part: &Part,
    x: &mut [f64],
    steps: usize,
    work: &mut Work,
) -> Outcome {
    let n = part.unknowns.len();
    if n == 0 {
        return Outcome::default();
    }
    for (l, &i) in part.unknowns.iter().enumerate() {
        work.local[i as usize] = l as u32;
    }
    let mut unit = 0.0;
    let mut order: Vec<u32> = Vec::new();
    let mut rows = std::mem::take(&mut work.pixels);
    let mut damped = Skyline::zeros(Vec::new());
    let mut mu = 1e-3;
    let mut current = 0.0;
    let mut out = Outcome::default();
    for step in 0..steps {
        linearise(prob, params, part, x, work, &mut rows);
        let prices = Prices::new(params, part, x, &work.local);
        if step == 0 {
            let sum: f64 = rows.res.iter().flat_map(|r| r.iter().map(|v| v * v)).sum();
            unit = sum / (3.0 * rows.res.len().max(1) as f64);
            if unit < SETTLED * SETTLED {
                break;
            }
            order = ordering(n, &rows, &prices.rows);
            current = objective(prob, params, part, x, unit, work);
            out.before = current;
            if !current.is_finite() {
                break;
            }
        }
        let alpha = prob.alpha.is_some();
        let Some((mut hess, mut grad)) = normal(&rows, &prices, unit, &order, alpha) else {
            break;
        };
        for (l, &i) in part.unknowns.iter().enumerate() {
            let (p, i) = (order[l] as usize, i as usize);
            let d2 = params.scale[i] * params.scale[i];
            grad[p] += unit * d2 * (x[i] - params.start[i]);
            hess.add_diag(p, unit * d2);
        }
        let keep: Vec<f64> = part.unknowns.iter().map(|&i| x[i as usize]).collect();
        let mut gained = None;
        for _ in 0..8 {
            damped.copy_from(&hess);
            for p in 0..n {
                damped.add_diag(p, mu * hess.diag(p));
            }
            let trial = damped.cholesky_solve(&grad).map_or(f64::INFINITY, |d| {
                for (l, &i) in part.unknowns.iter().enumerate() {
                    x[i as usize] = keep[l] - d[order[l] as usize];
                }
                for &k in &part.active.edges {
                    params.clamp(k as usize, x);
                }
                objective(prob, params, part, x, unit, work)
            });
            out.stuck |= trial == f64::INFINITY;
            if trial < current {
                gained = Some(current - trial);
                current = trial;
                mu = (mu * 0.2).max(1e-7);
                break;
            }
            for (l, &i) in part.unknowns.iter().enumerate() {
                x[i as usize] = keep[l];
            }
            mu *= 6.0;
        }
        out.steps = step + 1;
        match gained {
            Some(g) if g > TOL * current => {}
            _ => break,
        }
    }
    work.pixels = rows;
    // The next part starts from clean tables: a stretch shares edges and unknowns with others.
    for &i in &part.unknowns {
        work.local[i as usize] = HELD;
    }
    for &k in &part.active.edges {
        for &v in &prob.vars.var[k as usize] {
            work.span[v as usize] = (0, 0);
        }
    }
    out.after = current;
    out
}

#[cfg(test)]
#[path = "solve_tests.rs"]
mod tests;
