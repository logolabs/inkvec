//! A closed polygon with its sides sorted by the rows they cross, so that asking about one
//! point reads the few sides beside it and not all of them. An underlap asks some dozens of
//! times an edge, of outlines of hundreds of sides: walked whole, that was 40 % of Fast mode's
//! time on `noto-emoji/emoji_u1f926_1f3ff` at 512 px.

use super::to_chord;
use inkvec_core::Point;

/// See the module.
pub(super) struct Rows {
    ring: Vec<Point>,
    /// The top of the first row, and the rows' height, px.
    top: f64,
    height: f64,
    /// Row `r` holds `sides[start[r]..start[r + 1]]`, each named by the point it ends at.
    start: Vec<usize>,
    sides: Vec<usize>,
}

impl Rows {
    /// `ring` in rows of a pixel or more, no more of them than it has sides.
    pub(super) fn new(ring: Vec<Point>) -> Self {
        let n = ring.len();
        let (top, bottom) = (ring.iter())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p.y), hi.max(p.y))
            });
        let mut out = Self {
            ring,
            top,
            height: ((bottom - top) / n as f64).max(1.0),
            start: vec![0; n + 2],
            sides: Vec::new(),
        };
        let spans: Vec<(usize, usize)> = (0..n)
            .map(|i| {
                let (a, b) = out.side(i);
                (out.row(a.y.min(b.y)), out.row(a.y.max(b.y)))
            })
            .collect();
        for r in spans.iter().flat_map(|&(lo, hi)| lo..=hi) {
            out.start[r + 1] += 1;
        }
        for r in 0..=n {
            out.start[r + 1] += out.start[r];
        }
        let mut next = out.start.clone();
        out.sides = vec![0; out.start[n + 1]];
        for (i, &(lo, hi)) in spans.iter().enumerate() {
            for at in &mut next[lo..=hi] {
                out.sides[*at] = i;
                *at += 1;
            }
        }
        out
    }

    /// The row at height `y`; the first or the last one beyond them.
    fn row(&self, y: f64) -> usize {
        // A float cast saturates, so a height above the first row is in it.
        (((y - self.top) / self.height) as usize).min(self.ring.len())
    }

    /// The side that ends at point `i`, end first.
    fn side(&self, i: usize) -> (Point, Point) {
        let before = if i == 0 { self.ring.len() } else { i };
        (self.ring[i], self.ring[before - 1])
    }

    /// [`crate::rings::point_in_ring`]: only a side that crosses the height of `p` counts.
    pub(super) fn inside(&self, p: Point) -> bool {
        if self.ring.len() < 3 {
            return false;
        }
        let r = self.row(p.y);
        let mut inside = false;
        for &i in &self.sides[self.start[r]..self.start[r + 1]] {
            let (a, b) = self.side(i);
            if (a.y > p.y) != (b.y > p.y) {
                let t = (p.y - a.y) / (b.y - a.y);
                inside ^= p.x < a.x + t * (b.x - a.x);
            }
        }
        inside
    }

    /// Whether the outline comes within `d` of `q`.
    pub(super) fn near(&self, q: Point, d: f64) -> bool {
        // Twice `d`: a side found to be that near after rounding is in one of these rows.
        let (lo, hi) = (self.row(q.y - 2.0 * d), self.row(q.y + 2.0 * d));
        self.sides[self.start[lo]..self.start[hi + 1]]
            .iter()
            .any(|&i| {
                let (a, b) = self.side(i);
                to_chord(q, b, a) <= d
            })
    }
}
