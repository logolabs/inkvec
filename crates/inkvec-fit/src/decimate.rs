//! Preserve sharp corners when reducing the dynamic program's sampling grid.
//!
//! Stage 1 of the shipping fit (see the crate overview): the multimodel program is O(n²)
//! in its points, so `crate::multimodel` fits a ring of more than 768 points on every
//! `stride`-th point only, with sigma scaled by `√stride`. A plain stride clips corners
//! that fall between grid points, so [`indices`] lets each grid sample move, within its
//! own cell, onto a sharp bend the coarse polygon would otherwise cut.

use crate::FitConfig;
use inkvec_core::math::DetMath;
use inkvec_core::Polyline;

/// Keep a bounded sampling grid, moving each sample within its own cell to a bend
/// that the chord would otherwise miss by more than the measurement tolerance.
///
/// The grid is every `stride`-th index, plus the last point of an open polyline. Each
/// grid sample `k` (not the two ends of an open polyline) owns the cell of indices
/// halfway to its grid neighbours, `prev` and `next` (wrapping on a closed polyline).
/// Within that cell, a candidate `j` is eligible only where the polyline turns sharply
/// there, by at least the break angle (`crate::tangents::g1_break_radians`), measured
/// between `p_j − p_prev` and `p_next − p_j`: moving samples on smooth arcs or noisy
/// straight runs would only chase noise peaks. The eligible candidate farthest from the
/// chord `p_prev → p_next`, in units of its own sigma,
///
/// ```text
///     r_j = ((p_j − p_prev) × (p_next − p_prev))² / (|p_next − p_prev|²·σ_j²)
/// ```
///
/// replaces sample `k` if `r_j > τ²`. Neighbours are always the original grid positions,
/// so moves do not interact, and the count never changes. Returned ascending. `stride`
/// must be at least 1.
pub(crate) fn indices(poly: &Polyline, stride: usize, cfg: &FitConfig) -> Vec<usize> {
    let n = poly.len();
    if n == 0 {
        return Vec::new();
    }
    let mut grid: Vec<usize> = (0..n).step_by(stride).collect();
    let last = *grid
        .last()
        .expect("the grid holds index 0 of a non-empty polyline");
    if !poly.closed && last != n - 1 {
        grid.push(n - 1);
    }
    let mut keep = grid.clone();
    for k in 0..grid.len() {
        if !poly.closed && (k == 0 || k + 1 == grid.len()) {
            continue;
        }
        let i = grid[k] as isize;
        let prev = if k == 0 {
            grid[grid.len() - 1] as isize - n as isize
        } else {
            grid[k - 1] as isize
        };
        let next = if k + 1 == grid.len() {
            n as isize
        } else {
            grid[k + 1] as isize
        };
        let index = |v: isize| v.rem_euclid(n as isize) as usize;
        let a = poly.points[index(prev)];
        let chord = poly.points[index(next)] - a;
        let length2 = chord.dot(chord);
        if length2 < 1e-12 {
            continue;
        }
        let mut best = cfg.tau * cfg.tau;
        // Disjoint cells: ties at the midpoint belong to the following sample.
        let lo = (prev + i + 1).div_euclid(2);
        let hi = (i + next + 1).div_euclid(2);
        for candidate in lo..hi {
            let j = index(candidate);
            let v = poly.points[j] - a;
            let outgoing = poly.points[index(next)] - poly.points[j];
            // A smooth arc or an uncertain straight run must keep its uniform
            // samples. Moving those to their largest residual selects noise peaks.
            // Restrict relocation to the same sharp-turn class used by vertex repair.
            let norm = v.norm() * outgoing.norm();
            if norm < 1e-12
                || (v.dot(outgoing) / norm).clamp(-1.0, 1.0).det_acos()
                    < crate::multimodel::g1_break_radians()
            {
                continue;
            }
            let cross = v.x * chord.y - v.y * chord.x;
            let residual = cross * cross / (length2 * poly.sigma[j].powi(2).max(1e-12));
            if residual > best {
                best = residual;
                keep[k] = j;
            }
        }
    }
    keep.sort_unstable();
    keep
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkvec_core::Point;

    #[test]
    fn smooth_circle_keeps_the_uniform_grid() {
        let n = 2052;
        let points = (0..n)
            .map(|i| {
                let a = std::f64::consts::TAU * i as f64 / n as f64;
                Point::new(300.0 * a.cos(), 300.0 * a.sin())
            })
            .collect();
        let poly = Polyline::new(points, vec![0.05; n], true);
        assert_eq!(
            indices(&poly, 3, &FitConfig::default()),
            (0..n).step_by(3).collect::<Vec<_>>()
        );
    }

    #[test]
    fn open_grid_keeps_endpoints_and_its_budget() {
        let points = (0..1603)
            .map(|i| {
                if i <= 801 {
                    Point::new(i as f64, 0.0)
                } else {
                    Point::new(801.0, (i - 801) as f64)
                }
            })
            .collect();
        let poly = Polyline::new(points, vec![0.05; 1603], false);
        let kept = indices(&poly, 4, &FitConfig::default());
        assert_eq!(kept.first(), Some(&0));
        assert_eq!(kept.last(), Some(&1602));
        assert_eq!(kept.len(), (0..1603).step_by(4).count() + 1);
        assert!(kept.contains(&801), "exact corner must survive");
        assert!(kept.windows(2).all(|pair| pair[0] < pair[1]));
    }
}
