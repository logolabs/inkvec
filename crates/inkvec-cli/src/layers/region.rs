//! Regions of the plane as spans on horizontal scan lines.
//!
//! The layers stage compares sets: what a face shows, what is painted over it, what a
//! completed shape covers. A region here is its cross-section on the lines `y = y_k`,
//! `y_k = -0.5 + (k + ½)·DY` (pixel centres at integers, as everywhere in the emitter, and
//! four lines per pixel row): per line, a sorted list of disjoint open intervals. Each
//! cross-section is exact for the polygons it is built from (the crossings are computed,
//! not sampled), so union, intersection and difference are exact on every line; only what
//! happens between two lines is not seen, which is why the checks that use these regions
//! add a margin of a pixel and more (see [`super::check`]).

use std::cmp::Ordering;

use inkvec_core::Point;

/// Scan-line spacing, px: four lines per pixel row.
pub(crate) const DY: f64 = 0.25;

/// The `y` of scan line `k`.
#[inline]
pub(crate) fn line_y(k: i32) -> f64 {
    -0.5 + (k as f64 + 0.5) * DY
}

/// The first scan line at or above `y` (the smallest `k` with `line_y(k) >= y`).
#[inline]
fn first_line_at_or_after(y: f64) -> i32 {
    ((y + 0.5) / DY - 0.5).ceil() as i32
}

/// A span `[x0, x1)` of a scan line.
type Span = (f64, f64);

/// A region: per scan line `k0 + i`, its spans, sorted and disjoint (touching spans are
/// merged). Lines outside `k0 .. k0 + n` are empty.
///
/// All spans lie in one list, line after line: these operations run thousands of times a
/// trace on lines that hold one or two spans, and a list per line spent most of the stage's
/// time allocating.
#[derive(Clone, Debug, Default)]
pub(crate) struct Region {
    k0: i32,
    spans: Vec<Span>,
    /// Where each line's spans end in `spans`; they start where the previous line's end.
    ends: Vec<usize>,
}

/// The spans of line `i` of a region's lists; none outside them.
#[inline]
fn row<'a>(spans: &'a [Span], ends: &[usize], i: isize) -> &'a [Span] {
    let Ok(i) = usize::try_from(i) else {
        return &[];
    };
    match (ends.get(i), i.checked_sub(1)) {
        (Some(&end), Some(before)) => &spans[ends[before]..end],
        (Some(&end), None) => &spans[..end],
        (None, _) => &[],
    }
}

/// How crossings become spans: even-odd parity, or a non-zero winding number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rule {
    EvenOdd,
    #[cfg_attr(not(test), allow(dead_code))]
    NonZero,
}

impl Region {
    /// The empty region.
    pub(crate) fn empty() -> Self {
        Self::default()
    }

    /// The region of `n` lines from `k0` on, `line` adding each one's spans, sorted and
    /// merged, through [`push_span`] with the list's length before the line.
    fn build(k0: i32, n: usize, room: usize, mut line: impl FnMut(usize, &mut Vec<Span>)) -> Self {
        let mut spans = Vec::with_capacity(room);
        let mut ends = Vec::with_capacity(n);
        for i in 0..n {
            line(i, &mut spans);
            ends.push(spans.len());
        }
        Self { k0, spans, ends }.trimmed()
    }

    /// True when no line has a span.
    pub(crate) fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// The spans of line `k`.
    #[inline]
    pub(crate) fn line(&self, k: i32) -> &[Span] {
        row(&self.spans, &self.ends, k as isize - self.k0 as isize)
    }

    /// The range of lines that may hold spans.
    pub(crate) fn lines(&self) -> std::ops::Range<i32> {
        self.k0..self.k0 + self.ends.len() as i32
    }

    /// The region bounded by closed polygons (each a list of vertices, implicitly closed),
    /// under `rule`. Each edge is entered once per line it crosses, so the cost is the
    /// number of crossings, not lines × edges.
    pub(crate) fn from_polygons(polys: &[Vec<Point>], rule: Rule) -> Self {
        let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
        for p in polys.iter().flatten() {
            if p.y.is_finite() {
                ymin = ymin.min(p.y);
                ymax = ymax.max(p.y);
            }
        }
        // Empty, or NaN on either side.
        if ymin.partial_cmp(&ymax).is_none_or(Ordering::is_gt) {
            return Self::empty();
        }
        let k0 = first_line_at_or_after(ymin);
        let k1 = first_line_at_or_after(ymax); // exclusive: line_y(k1) >= ymax
        if k1 <= k0 {
            return Self::empty();
        }
        let n = (k1 - k0) as usize;
        let mut crossings: Vec<Vec<(f64, i32)>> = vec![Vec::new(); n];
        for poly in polys {
            let m = poly.len();
            if m < 3 {
                continue;
            }
            for i in 0..m {
                let (a, b) = (poly[i], poly[(i + 1) % m]);
                if a.y == b.y || !a.y.is_finite() || !b.y.is_finite() {
                    continue;
                }
                let (lo, hi, dir) = if a.y < b.y { (a, b, 1) } else { (b, a, -1) };
                // Lines with lo.y <= y < hi.y: half-open, so a vertex shared by two edges
                // is counted once.
                let ka = first_line_at_or_after(lo.y).max(k0);
                let kb = first_line_at_or_after(hi.y).min(k1);
                let inv = (hi.x - lo.x) / (hi.y - lo.y);
                for k in ka..kb {
                    let y = line_y(k);
                    if y < lo.y || y >= hi.y {
                        continue;
                    }
                    crossings[(k - k0) as usize].push((lo.x + (y - lo.y) * inv, dir));
                }
            }
        }
        for c in &mut crossings {
            c.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        Self::build(k0, n, 2 * n, |i, out| {
            let (c, from) = (&crossings[i], out.len());
            match rule {
                Rule::EvenOdd => {
                    for pair in c.as_chunks::<2>().0 {
                        push_span(out, from, pair[0].0, pair[1].0);
                    }
                }
                Rule::NonZero => {
                    let mut w = 0;
                    let mut start = 0.0;
                    for &(x, d) in c {
                        let was = w != 0;
                        w += d;
                        if !was && w != 0 {
                            start = x;
                        } else if was && w == 0 {
                            push_span(out, from, start, x);
                        }
                    }
                }
            }
        })
    }

    /// Builds a region from spans added line by line in any order.
    pub(crate) fn from_line_spans(mut items: Vec<(i32, f64, f64)>) -> Self {
        items.retain(|&(_, a, b)| b > a && a.is_finite() && b.is_finite());
        if items.is_empty() {
            return Self::empty();
        }
        items.sort_by(|p, q| {
            (p.0, p.1)
                .partial_cmp(&(q.0, q.1))
                .unwrap_or(Ordering::Equal)
        });
        let (k0, k1) = (items[0].0, items[items.len() - 1].0 + 1);
        let mut rest = items.iter().peekable();
        Self::build(k0, (k1 - k0) as usize, items.len(), |i, out| {
            let from = out.len();
            while let Some(&(_, a, b)) = rest.next_if(|t| t.0 == k0 + i as i32) {
                push_span(out, from, a, b);
            }
        })
    }

    /// Drops empty lines at either end.
    fn trimmed(mut self) -> Self {
        let all = self.spans.len();
        let first = self.ends.partition_point(|&e| e == 0);
        if first == self.ends.len() {
            return Self::empty();
        }
        // The last line with a span is the first one to end where the list does.
        let last = self.ends.partition_point(|&e| e < all);
        self.ends.truncate(last + 1);
        self.ends.drain(..first);
        self.k0 += first as i32;
        self
    }

    /// Applies `f` line by line over the union of both regions' line ranges.
    fn combine(&self, other: &Self, f: impl Fn(&[Span], &[Span], &mut Vec<Span>)) -> Self {
        let lo = self.lines().start.min(other.lines().start);
        let hi = self.lines().end.max(other.lines().end);
        let n = usize::try_from(hi - lo).unwrap_or(0);
        let room = self.spans.len() + other.spans.len();
        Self::build(lo, n, room, |i, out| {
            let k = lo + i as i32;
            f(self.line(k), other.line(k), out);
        })
    }

    /// `self ∪ other`.
    pub(crate) fn union(&self, other: &Self) -> Self {
        if other.is_empty() {
            return self.clone();
        }
        if self.is_empty() {
            return other.clone();
        }
        self.combine(other, union_spans)
    }

    /// `self ∩ other`.
    pub(crate) fn intersect(&self, other: &Self) -> Self {
        self.combine(other, intersect_spans)
    }

    /// `self \ other`.
    pub(crate) fn minus(&self, other: &Self) -> Self {
        if other.is_empty() {
            return self.clone();
        }
        self.combine(other, subtract_spans)
    }

    /// The region within the box `[x0, x1] × [y0, y1]`.
    pub(crate) fn crop(&self, x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        let ka = first_line_at_or_after(y0).max(self.lines().start);
        let kb = first_line_at_or_after(y1).min(self.lines().end);
        if kb <= ka {
            return Self::empty();
        }
        Self::build(ka, (kb - ka) as usize, self.spans.len(), |i, out| {
            intersect_spans(self.line(ka + i as i32), &[(x0, x1)], out);
        })
    }

    /// The region grown by `m` px: every span widened by `m` on each side, and every line
    /// joined by the lines within `m` of it. A square structuring element, which contains
    /// the disc of radius `m`.
    ///
    /// Each line of the result is the union of the `2r + 1` widened lines around it
    /// (`r = m / DY`, rounded), formed by doubling: widened lines are united in pairs, the
    /// pairs in pairs, up to the largest power of two `p ≤ 2r + 1`, and each window is the
    /// union of the two runs of `p` lines that cover it (van Herk 1992, Gil & Werman 1993:
    /// a running maximum in a logarithmic number of passes, for a union instead of a
    /// maximum). The old form sorted all `2r + 1` lines' spans afresh for every line, which
    /// at the twelve-pixel taper of [`super::required_region`] is 97 lines per line.
    ///
    /// Bit for bit the old result: a list of sorted spans merged where they overlap or
    /// touch is the union's maximal intervals, a set function, each starting at its least
    /// start and ending at its greatest end; uniting in any grouping selects the same
    /// widened endpoints, and nothing is computed but the widening `a − m`, `b + m`.
    ///
    /// M. van Herk (1992), A fast algorithm for local minimum and maximum filters on
    /// rectangular and octagonal kernels, Pattern Recognition Letters 13(7), 517-521,
    /// doi:10.1016/0167-8655(92)90069-C; J. Gil, M. Werman (1993), Computing 2-D min, median,
    /// and max filters, IEEE TPAMI 15(5), 504-507, doi:10.1109/34.211471.
    pub(crate) fn dilate(&self, m: f64) -> Self {
        if self.is_empty() || m <= 0.0 {
            return self.clone();
        }
        let r = (m / DY).round() as i32;
        let lo = self.lines().start - r;
        let width = 2 * r as usize + 1;
        let n = self.ends.len();
        let top = 1usize << (usize::BITS - 1 - width.leading_zeros());
        // `runs`' line `i + top − 1` unites the widened lines `i ..= i + p − 1` of the input
        // (indices outside it are empty). Starts `−(top − 1) ..= n − 1` cover every window;
        // fewer at the lower levels would do, but one index range for all keeps the
        // arithmetic plain.
        let mut p = 1usize;
        let span = n + top - 1;
        let shift = top as isize - 1;
        let (mut runs, mut ends) = (
            Vec::with_capacity(self.spans.len()),
            Vec::with_capacity(span),
        );
        for s in 0..span as isize {
            let from = runs.len();
            for &(a, b) in row(&self.spans, &self.ends, s - shift) {
                push_span(&mut runs, from, a - m, b + m);
            }
            ends.push(runs.len());
        }
        let (mut next, mut next_ends) = (Vec::new(), Vec::with_capacity(span));
        while p < top {
            next.clear();
            next_ends.clear();
            for s in 0..span {
                let of = |s: usize| row(&runs, &ends, s as isize);
                union_spans(of(s), of(s + p), &mut next);
                next_ends.push(next.len());
            }
            std::mem::swap(&mut runs, &mut next);
            std::mem::swap(&mut ends, &mut next_ends);
            p *= 2;
        }
        // Output line `o` (line `lo + o`) unites input lines `o − 2r ..= o`: the runs of
        // `top` lines starting at `o − 2r` and at `o + 1 − top`, which overlap.
        Self::build(lo, n + 2 * r as usize, runs.len(), |o, out| {
            let at = |i: isize| row(&runs, &ends, i + shift);
            let o = o as isize;
            union_spans(at(o - 2 * r as isize), at(o - shift), out);
        })
    }

    /// [`Self::dilate`] as it was: every line's window of spans collected and sorted.
    #[cfg(test)]
    fn dilate_by_sorting(&self, m: f64) -> Self {
        if self.is_empty() || m <= 0.0 {
            return self.clone();
        }
        let r = (m / DY).round() as i32;
        let (lo, hi) = (self.lines().start - r, self.lines().end + r);
        Self::build(lo, (hi - lo) as usize, self.spans.len(), |i, out| {
            let k = lo + i as i32;
            let mut v: Vec<Span> = ((k - r)..=(k + r))
                .flat_map(|j| self.line(j).iter().map(|&(a, b)| (a - m, b + m)))
                .collect();
            v.sort_by(|p, q| p.0.total_cmp(&q.0));
            let from = out.len();
            v.iter().for_each(|&(a, b)| push_span(out, from, a, b));
        })
    }

    /// The region shrunk by `m` px: a point stays when the square of half-side `m` about it
    /// lies inside (on every line within `m`, the span shrunk by `m` on each side).
    pub(crate) fn erode(&self, m: f64) -> Self {
        if self.is_empty() || m <= 0.0 {
            return self.clone();
        }
        let r = (m / DY).round() as i32;
        let (lo, hi) = (self.lines().start, self.lines().end);
        let shrunk = |k: i32, out: &mut Vec<Span>| {
            out.clear();
            let kept = self.line(k).iter().filter(|&&(a, b)| b - a > 2.0 * m);
            out.extend(kept.map(|&(a, b)| (a + m, b - m)));
        };
        let (mut acc, mut one, mut both) = (Vec::new(), Vec::new(), Vec::new());
        Self::build(lo, (hi - lo) as usize, self.spans.len(), |i, out| {
            let k = lo + i as i32;
            shrunk(k, &mut acc);
            for j in (k - r)..=(k + r) {
                if j == k || acc.is_empty() {
                    continue;
                }
                shrunk(j, &mut one);
                both.clear();
                intersect_spans(&acc, &one, &mut both);
                std::mem::swap(&mut acc, &mut both);
            }
            out.extend_from_slice(&acc);
        })
    }

    /// Area, px²: each line's span length times the line spacing.
    pub(crate) fn area(&self) -> f64 {
        self.spans.iter().map(|&(a, b)| b - a).sum::<f64>() * DY
    }

    /// The longest total span length on any one line, px: how far a boundary is out at
    /// worst, summed over its crossings of that line.
    pub(crate) fn widest_line(&self) -> f64 {
        self.lines()
            .map(|k| self.line(k).iter().map(|&(a, b)| b - a).sum::<f64>())
            .fold(0.0, f64::max)
    }

    /// Whether `p` is inside, read on the nearest scan line.
    pub(crate) fn contains(&self, p: Point) -> bool {
        let k = ((p.y + 0.5) / DY - 0.5).round() as i32;
        self.line(k).iter().any(|&(a, b)| a <= p.x && p.x < b)
    }

    /// The bounding box `(x0, y0, x1, y1)` of the spans, or `None` when empty. `y` is the
    /// first and last line's `y`, widened by half a line.
    pub(crate) fn bbox(&self) -> Option<(f64, f64, f64, f64)> {
        let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
        for k in self.lines() {
            let r = self.line(k);
            if let (Some(f), Some(l)) = (r.first(), r.last()) {
                x0 = x0.min(f.0);
                x1 = x1.max(l.1);
                let y = line_y(k);
                y0 = y0.min(y - 0.5 * DY);
                y1 = y1.max(y + 0.5 * DY);
            }
        }
        (x0 <= x1).then_some((x0, y0, x1, y1))
    }
}

/// Appends `[a, b)` to the line of sorted, disjoint spans that starts at `from`, merging it
/// with the line's last when they touch.
#[inline]
fn push_span(v: &mut Vec<Span>, from: usize, a: f64, b: f64) {
    if b <= a {
        return;
    }
    if v.len() > from {
        if let Some(last) = v.last_mut() {
            if a <= last.1 {
                last.1 = last.1.max(b);
                return;
            }
        }
    }
    v.push((a, b));
}

/// The union of two lists of spans, each sorted by start and disjoint: merged by start into
/// one sorted list, then merged where they overlap or touch.
fn union_spans(a: &[Span], b: &[Span], out: &mut Vec<Span>) {
    if a.is_empty() || b.is_empty() {
        out.extend_from_slice(if a.is_empty() { b } else { a });
        return;
    }
    let from = out.len();
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let take_a = j == b.len() || (i < a.len() && a[i].0.total_cmp(&b[j].0).is_le());
        let (x, y) = if take_a {
            i += 1;
            a[i - 1]
        } else {
            j += 1;
            b[j - 1]
        };
        push_span(out, from, x, y);
    }
}

/// The intersection of two sorted, disjoint span lists.
fn intersect_spans(a: &[Span], b: &[Span], out: &mut Vec<Span>) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if hi > lo {
            out.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
}

/// `a \ b` for two sorted, disjoint span lists.
fn subtract_spans(a: &[Span], b: &[Span], out: &mut Vec<Span>) {
    let mut j = 0;
    for &(mut lo, hi) in a {
        while j < b.len() && b[j].1 <= lo {
            j += 1;
        }
        let mut jj = j;
        while jj < b.len() && b[jj].0 < hi {
            if b[jj].0 > lo {
                out.push((lo, b[jj].0));
            }
            lo = lo.max(b[jj].1);
            if lo >= hi {
                break;
            }
            jj += 1;
        }
        if lo < hi {
            out.push((lo, hi));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Point> {
        vec![
            Point::new(x0, y0),
            Point::new(x1, y0),
            Point::new(x1, y1),
            Point::new(x0, y1),
        ]
    }

    #[test]
    fn a_square_has_its_area() {
        let r = Region::from_polygons(&[square(0.0, 0.0, 10.0, 4.0)], Rule::EvenOdd);
        assert!((r.area() - 40.0).abs() < 1e-9, "{}", r.area());
    }

    #[test]
    fn set_operations_are_exact_on_each_line() {
        let a = Region::from_polygons(&[square(0.0, 0.0, 10.0, 10.0)], Rule::EvenOdd);
        let b = Region::from_polygons(&[square(5.0, 5.0, 15.0, 15.0)], Rule::EvenOdd);
        assert!((a.union(&b).area() - 175.0).abs() < 1e-9);
        assert!((a.intersect(&b).area() - 25.0).abs() < 1e-9);
        assert!((a.minus(&b).area() - 75.0).abs() < 1e-9);
    }

    #[test]
    fn even_odd_makes_a_hole_and_non_zero_does_not_when_wound_alike() {
        let outer = square(0.0, 0.0, 10.0, 10.0);
        let inner = square(2.0, 2.0, 8.0, 8.0);
        let eo = Region::from_polygons(&[outer.clone(), inner.clone()], Rule::EvenOdd);
        assert!((eo.area() - 64.0).abs() < 1e-9);
        let nz = Region::from_polygons(&[outer, inner], Rule::NonZero);
        assert!((nz.area() - 100.0).abs() < 1e-9);
    }

    #[test]
    fn erosion_and_dilation_move_the_boundary_by_the_margin() {
        let a = Region::from_polygons(&[square(0.0, 0.0, 10.0, 10.0)], Rule::EvenOdd);
        let e = a.erode(1.0);
        assert!((e.area() - 64.0).abs() < 1.0, "{}", e.area());
        let d = a.dilate(1.0);
        assert!((d.area() - 144.0).abs() < 1.5, "{}", d.area());
        assert!(e.minus(&a).is_empty());
        assert!(a.minus(&d).is_empty());
    }

    /// The doubling dilation is the sorting one, bit for bit, on rings, holes, slivers and
    /// touching pieces, at margins from a fraction of a line to many lines.
    #[test]
    fn doubling_dilation_is_the_sorting_one_bit_for_bit() {
        let mut st = 5u64;
        let mut rnd = || {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let bits = |r: &Region| -> (i32, Vec<Vec<(u64, u64)>>) {
            let line = |k| r.line(k).iter().map(|&(a, b)| (a.to_bits(), b.to_bits()));
            (r.k0, r.lines().map(|k| line(k).collect()).collect())
        };
        for case in 0..60 {
            let polys: Vec<Vec<Point>> = (0..1 + case % 5)
                .map(|_| {
                    let (x, y) = (40.0 * rnd() - 5.0, 40.0 * rnd() - 5.0);
                    let (w, h) = (0.3 + 12.0 * rnd(), 0.2 + 9.0 * rnd());
                    if case % 3 == 0 {
                        let c = Point::new(x, y);
                        (0..9)
                            .map(|k| {
                                let a = std::f64::consts::TAU * k as f64 / 9.0;
                                Point::new(c.x + w * a.cos(), c.y + h * (2.0 * a).sin())
                            })
                            .collect()
                    } else {
                        square(x, y, x + w, y + h)
                    }
                })
                .collect();
            let region = Region::from_polygons(&polys, Rule::EvenOdd);
            for m in [0.1, 0.25, 0.5, 1.3, 3.0, 12.0 * rnd(), 12.0] {
                assert_eq!(
                    bits(&region.dilate(m)),
                    bits(&region.dilate_by_sorting(m)),
                    "case {case}, margin {m}"
                );
            }
        }
    }

    #[test]
    fn contains_reads_the_nearest_line() {
        let a = Region::from_polygons(&[square(0.0, 0.0, 10.0, 10.0)], Rule::EvenOdd);
        assert!(a.contains(Point::new(5.0, 5.0)));
        assert!(!a.contains(Point::new(11.0, 5.0)));
    }
}
