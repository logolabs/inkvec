//! Closed loops: open the loop at a cut, solve the open program, and try once more from a
//! better cut ([`solve_closed`]).

use super::*;

/// Open a closed polyline at `cut`, duplicating the cut vertex at the end, with the
/// wrapped tangent estimates re-indexed to match.
///
/// The result has `n + 1` points: index `k` is original index `(cut + k) mod n`.
pub(super) fn open_at(poly: &Polyline, tan: &Tangents, cut: usize) -> (Polyline, Tangents) {
    let n = poly.len();
    let mut points = Vec::with_capacity(n + 1);
    let mut sigma = Vec::with_capacity(n + 1);
    let mut incoming = Vec::with_capacity(n + 1);
    let mut outgoing = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let i = (cut + k) % n;
        points.push(poly.points[i]);
        sigma.push(poly.sigma[i]);
        incoming.push(tan.incoming[i]);
        outgoing.push(tan.outgoing[i]);
    }
    (
        // Marked closed so vertex adjustment treats the cut as a join.
        Polyline::new(points, sigma, true),
        Tangents { incoming, outgoing },
    )
}

/// Closed loops: cut, solve the open problem, and try once more from a better cut.
///
/// The true optimum is a minimum-cost *cycle*; fixing a cut vertex is an approximation
/// that can cost one segment when the cut lands mid-curve (a rounded rectangle cut in
/// the middle of a fillet needs an extra cubic for that fillet). Two mitigations, both
/// heuristic: the first cut is placed at the sharpest corner when there is one, and
/// otherwise at the point farthest from the centroid; then the program is run again
/// from the chosen vertex farthest from that cut — a vertex of a near-optimal solution
/// is a far better cut than an arbitrary point — and the cheaper result is kept.
/// Potrace solves the cyclic problem exactly; that remains future work.
///
/// The cut vertex itself is charged its [`vertex_cost`], which the opened program cannot
/// see. Returned vertex indices refer to `poly` (the cut appears at both ends).
///
/// With forced vertices in `lim` there is no heuristic: the loop is cut at the first forced
/// vertex, which every admissible solution has, so the opened program's optimum is the
/// cycle's, and it is solved once ([`optimal_multimodel_forced`]). The other forced
/// vertices become indices of the opened polyline, `(f − cut) mod n`.
pub(super) fn solve_closed(poly: &Polyline, cfg: &FitConfig, lim: &Limits) -> MultimodelFit {
    let n = poly.len();
    let tan = estimate_tangents(poly, cfg);
    if let Some(&cut) = lim.forced.first() {
        return solve_forced(poly, &tan, cfg, lim, cut);
    }

    let cut1 = first_cut(poly, &tan);
    // The two cuts' programs share their elliptical-arc candidates (`EllipseMemo`).
    let ellipses = scan::EllipseMemo::new(n);
    let first = CutFit::run(poly, &tan, cfg, lim, cut1, &ellipses);
    let circ = |a: usize, b: usize| -> usize {
        let d = (a + n - b) % n;
        d.min(n - d)
    };
    let cut2 = first
        .solution
        .vertices
        .iter()
        .map(|&i| (cut1 + i) % n)
        .max_by_key(|&v| circ(v, cut1))
        .unwrap_or(cut1);
    let chosen = if cut2 == cut1 {
        first
    } else {
        let second = CutFit::run(poly, &tan, cfg, lim, cut2, &ellipses);
        if second.cost < first.cost {
            second
        } else {
            first
        }
    };
    chosen.into_fit(cfg, lim, n)
}

/// The pinned loop of [`solve_closed`]: cut at the first forced vertex `cut` and solve the
/// opened program once, with the other forced vertices re-indexed to the opened polyline.
fn solve_forced(
    poly: &Polyline,
    tan: &Tangents,
    cfg: &FitConfig,
    lim: &Limits,
    cut: usize,
) -> MultimodelFit {
    let n = poly.len();
    // Opened index of original `f` is `(f + n − cut) mod n`; the cut itself is 0 (and n).
    let mut forced: Vec<usize> = lim
        .forced
        .iter()
        .map(|&f| (f + n - cut) % n)
        .filter(|&f| f > 0)
        .collect();
    forced.sort_unstable();
    let opened_lim = Limits {
        max_span: lim.max_span,
        forced,
    };
    let (opened, otan) = open_at(poly, tan, cut);
    let (sol, path) = solve_and_refine(&opened, &otan, cfg, true, &opened_lim);
    MultimodelFit {
        path,
        vertices: sol.vertices.iter().map(|&i| (cut + i) % n).collect(),
        kinds: sol.kinds,
        cost: sol.cost + vertex_cost(tan, cut, cfg),
    }
}

/// The first cut of [`solve_closed`]: the sharpest corner when there is one, otherwise the
/// point farthest from the centroid.
fn first_cut(poly: &Polyline, tan: &Tangents) -> usize {
    let n = poly.len();
    // `total_cmp` orders these angles (in [0, π], never negative zero) and distances
    // exactly as `partial_cmp` does, and gives NaN an order instead of a panic.
    let sharpest = (0..n)
        .max_by(|&a, &b| {
            turn_angle(tan.incoming[a], tan.outgoing[a])
                .total_cmp(&turn_angle(tan.incoming[b], tan.outgoing[b]))
        })
        .unwrap_or(0);
    if turn_angle(tan.incoming[sharpest], tan.outgoing[sharpest]) >= g1_break_radians() {
        sharpest
    } else {
        let cx = poly.points.iter().map(|p| p.x).sum::<f64>() / n as f64;
        let cy = poly.points.iter().map(|p| p.y).sum::<f64>() / n as f64;
        let c = Point::new(cx, cy);
        (0..n)
            .max_by(|&a, &b| poly.points[a].dist(c).total_cmp(&poly.points[b].dist(c)))
            .unwrap_or(0)
    }
}

/// One cut's solved, not yet refined, open program.
///
/// A cut competes on its discrete cost. Refinement changes the path, but
/// neither that cost nor the vertex indices used to choose the other cut.
struct CutFit {
    cut: usize,
    opened: Polyline,
    tangents: Tangents,
    prefix: Prefix,
    solution: Solution,
    cost: f64,
    elapsed: std::time::Duration,
}

impl CutFit {
    /// Open the loop at `cut` and solve the open program, charging the cut its vertex cost.
    /// `ellipses` holds the loop's elliptical-arc candidates found so far, by any cut.
    fn run(
        poly: &Polyline,
        tan: &Tangents,
        cfg: &FitConfig,
        lim: &Limits,
        cut: usize,
        ellipses: &scan::EllipseMemo,
    ) -> Self {
        let (opened, tangents) = open_at(poly, tan, cut);
        let start = inkvec_core::clock::Instant::now();
        let prefix = Prefix::new(&opened.points, &opened.sigma);
        let solution = solve_open(
            &opened.points,
            &opened.sigma,
            &tangents,
            &prefix,
            cfg,
            true,
            lim,
            Some((ellipses, cut)),
        );
        let elapsed = start.elapsed();
        let cost = solution.cost + vertex_cost(tan, cut, cfg);
        CutFit {
            cut,
            opened,
            tangents,
            prefix,
            solution,
            cost,
            elapsed,
        }
    }

    /// Refine the winning cut into the emitted path, with vertex indices mapped back onto
    /// the `n`-point loop. With `INKVEC_TIMING` set, a constrained fit reports its timings.
    fn into_fit(self, cfg: &FitConfig, lim: &Limits, n: usize) -> MultimodelFit {
        let start = inkvec_core::clock::Instant::now();
        let path = refine(
            &self.opened,
            &self.tangents,
            &self.prefix,
            &self.solution,
            cfg,
        );
        if !lim.is_free() && inkvec_core::env::flag("INKVEC_TIMING") {
            eprintln!(
                "  [t]   capped fit n={} span={} forced={} segs={}: solve {:.1} ms, refine {:.1} ms",
                self.opened.len(),
                lim.max_span,
                lim.forced.len(),
                self.solution.vertices.len().saturating_sub(1),
                self.elapsed.as_secs_f64() * 1e3,
                start.elapsed().as_secs_f64() * 1e3
            );
        }
        MultimodelFit {
            path,
            vertices: self
                .solution
                .vertices
                .iter()
                .map(|&i| (self.cut + i) % n)
                .collect(),
            kinds: self.solution.kinds,
            cost: self.cost,
        }
    }
}
