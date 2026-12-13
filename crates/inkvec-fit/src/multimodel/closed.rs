//! Solve a closed contour by opening it at a candidate cut.

use super::{
    estimate_tangents, g1_break_radians, open_at, refine, solve_and_refine, solve_open, turn_angle,
    vertex_cost, FitConfig, Limits, MultimodelFit, Prefix, Solution, Tangents,
};
use inkvec_core::{Point, Polyline};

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
/// cycle's, and it is solved once ([`super::optimal_multimodel_forced`]). The other forced
/// vertices become indices of the opened polyline, `(f − cut) mod n`.
pub(super) fn solve_closed(poly: &Polyline, cfg: &FitConfig, lim: &Limits) -> MultimodelFit {
    let n = poly.len();
    let tan = estimate_tangents(poly, cfg);

    let run_limited = |cut: usize, lim: &Limits| -> MultimodelFit {
        let (opened, otan) = open_at(poly, &tan, cut);
        let (sol, path) = solve_and_refine(&opened, &otan, cfg, true, lim);
        MultimodelFit {
            path,
            vertices: sol.vertices.iter().map(|&i| (cut + i) % n).collect(),
            kinds: sol.kinds,
            cost: sol.cost + vertex_cost(&tan, cut, cfg),
        }
    };
    if let Some(&cut) = lim.forced.first() {
        // Opened index of original `f` is `(f + n − cut) mod n`; the cut itself is 0 (and n).
        let mut forced: Vec<usize> = lim
            .forced
            .iter()
            .map(|&f| (f + n - cut) % n)
            .filter(|&f| f > 0)
            .collect();
        forced.sort_unstable();
        let opened = Limits {
            max_span: lim.max_span,
            forced,
        };
        return run_limited(cut, &opened);
    }

    // `total_cmp` orders these angles (in [0, π], never negative zero) and distances
    // exactly as `partial_cmp` does, and gives NaN an order instead of a panic.
    let sharpest = (0..n)
        .max_by(|&a, &b| {
            turn_angle(tan.incoming[a], tan.outgoing[a])
                .total_cmp(&turn_angle(tan.incoming[b], tan.outgoing[b]))
        })
        .unwrap_or(0);
    let cut1 = if turn_angle(tan.incoming[sharpest], tan.outgoing[sharpest]) >= g1_break_radians() {
        sharpest
    } else {
        let cx = poly.points.iter().map(|p| p.x).sum::<f64>() / n as f64;
        let cy = poly.points.iter().map(|p| p.y).sum::<f64>() / n as f64;
        let c = Point::new(cx, cy);
        (0..n)
            .max_by(|&a, &b| poly.points[a].dist(c).total_cmp(&poly.points[b].dist(c)))
            .unwrap_or(0)
    };

    let first = CutFit::solve(poly, &tan, cfg, lim, cut1);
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
        let second = CutFit::solve(poly, &tan, cfg, lim, cut2);
        if second.cost < first.cost {
            second
        } else {
            first
        }
    };
    let start = inkvec_core::clock::Instant::now();
    let path = refine(
        &chosen.opened,
        &chosen.tangents,
        &chosen.prefix,
        &chosen.solution,
        cfg,
    );
    if !lim.is_free() && inkvec_core::env::flag("INKVEC_TIMING") {
        eprintln!(
            "  [t]   capped fit n={} span={} forced={} segs={}: solve {:.1} ms, refine {:.1} ms",
            chosen.opened.len(),
            lim.max_span,
            lim.forced.len(),
            chosen.solution.vertices.len().saturating_sub(1),
            chosen.elapsed.as_secs_f64() * 1e3,
            start.elapsed().as_secs_f64() * 1e3
        );
    }
    MultimodelFit {
        path,
        vertices: chosen
            .solution
            .vertices
            .iter()
            .map(|&i| (chosen.cut + i) % n)
            .collect(),
        kinds: chosen.solution.kinds,
        cost: chosen.cost,
    }
}

// A cut competes on its discrete cost. Refinement changes the path, but
// neither that cost nor the vertex indices used to choose the other cut.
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
    fn solve(poly: &Polyline, tan: &Tangents, cfg: &FitConfig, lim: &Limits, cut: usize) -> Self {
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
        );
        let elapsed = start.elapsed();
        let cost = solution.cost + vertex_cost(tan, cut, cfg);
        Self {
            cut,
            opened,
            tangents,
            prefix,
            solution,
            cost,
            elapsed,
        }
    }
}
