//! Cutting the boundary into pieces and filing each under the pixel it lies in: the first
//! half of every energy evaluation (`Problem::bucket_band`), which `band` then integrates.
//!
//! The pieces are kept in pixel order with one linked list per pixel (`Problem::head`) and
//! one per row for those left of the picture (`Problem::vhead`). Both tables hold a piece's
//! index plus one, so that zeroed memory is an empty table.

use super::{Piece, Problem, Prov};
use crate::share;
use inkvec_core::Point;

/// What cutting one segment and laying its pieces out takes, ns.
const SEGMENT_NS: u64 = 75;

/// Whether cutting `segments` of them and laying their pieces out is shared between threads.
pub(super) fn worth_sharing(segments: usize) -> bool {
    share::worth(segments, SEGMENT_NS)
}

/// Segments of one edge cut in one go.
const CUT_SEGMENTS: usize = 256;

/// Segments per band of rows the pieces are laid out in, so that a band's pieces are
/// sorted within the processor's nearest caches.
const SEGMENTS_PER_ROWS: usize = 1024;

/// Most threads' worth of cutting, and most bands of rows.
const MOST_SHARES: usize = 32;

/// Bits of a sort key for a piece's index in its share's list; the share takes the other
/// five of 32 ([`lay_out`]).
const INDEX_BITS: u32 = 27;

/// The pieces cut from one share of the segments, in order along the edges.
#[derive(Default)]
pub(super) struct Cuts {
    /// Per band of rows, each piece with the pixel (index) it is filed under.
    rows: Vec<Vec<(u32, Piece)>>,
    /// The pieces left of the picture, each with its row.
    left: Vec<(u32, Piece)>,
    /// Gridline crossings of the segment being cut.
    cross: Vec<(f64, Prov)>,
}

/// One band of rows being laid out.
#[derive(Default)]
pub(super) struct RowBand {
    /// Its pieces' sort keys; see [`lay_out`].
    order: Vec<u64>,
    /// The pixels holding pieces, in raster order: what `head` must be cleared at.
    touched: Vec<usize>,
}

/// A band of rows waiting to be laid out, with its own stretch of the piece list and of
/// `head`.
struct RowJob<'a> {
    /// The band's pieces, a list per share.
    lists: &'a [&'a [(u32, Piece)]],
    /// The index of the band's first piece among all the pieces.
    base: usize,
    /// The pixel `heads` starts at.
    first_cell: usize,
    pieces: &'a mut [Piece],
    heads: &'a mut [i32],
    band: &'a mut RowBand,
}

impl RowJob<'_> {
    fn run(self) {
        let RowBand { order, touched } = self.band;
        lay_out(self.lists, self.base, self.pieces, order, |cell, link| {
            self.heads[cell - self.first_cell] = link;
            touched.push(cell);
        });
    }
}

/// Lay the pieces of `lists` out in `out`, whose first entry is piece `base` of the problem:
/// by the place each is filed under, and within one place the last one cut first, each
/// linked to the next of its place. `first(place, link)` is told each place's head link (one
/// more than the index of its first piece).
///
/// The order is that of the lists this used to build (each piece pushed at the front of its
/// pixel's list as the edges were walked, then the lists written out in raster order), and
/// so are the sums taken over the pieces; sorting small keys replaces following those lists
/// through tables the size of the image, whose rows, at a power-of-two width, all fall in
/// the same cache sets.
fn lay_out(
    lists: &[&[(u32, Piece)]],
    base: usize,
    out: &mut [Piece],
    order: &mut Vec<u64>,
    mut first: impl FnMut(usize, i32),
) {
    // A key is the place, then the complement of the share and of the index in its list, so
    // that ascending keys are ascending places and, in one place, the last piece cut first.
    order.clear();
    for (c, list) in lists.iter().enumerate() {
        debug_assert!(c < MOST_SHARES && list.len() <= 1 << INDEX_BITS);
        let keys = list.iter().enumerate().map(|(i, &(place, _))| {
            let cut = (c as u32) << INDEX_BITS | i as u32;
            u64::from(place) << 32 | u64::from(!cut)
        });
        order.extend(keys);
    }
    order.sort_unstable();
    let place = |i: usize| (order[i] >> 32) as usize;
    let mut above = None;
    for (i, slot) in out.iter_mut().enumerate() {
        let here = place(i);
        let more = i + 1 < order.len() && place(i + 1) == here;
        let cut = !(order[i] as u32);
        let list = lists[(cut >> INDEX_BITS) as usize];
        *slot = Piece {
            next: if more { (base + i + 1) as i32 } else { -1 },
            ..list[(cut & ((1 << INDEX_BITS) - 1)) as usize].1
        };
        if above != Some(here) {
            first(here, (base + i) as i32 + 1);
        }
        above = Some(here);
    }
}

impl Problem<'_> {
    /// The first piece filed under pixel `cell`, -1 for none.
    #[inline(always)]
    pub(super) fn first_piece(&self, cell: usize) -> i32 {
        self.head[cell - self.rows.start * self.w] - 1
    }

    /// The first of the pieces left of the image in row `y`, -1 for none.
    #[inline(always)]
    pub(super) fn first_left(&self, y: usize) -> i32 {
        self.vhead[y] - 1
    }

    /// Forget where the last pieces were.
    fn clear_head(&mut self) {
        let first = self.rows.start * self.w;
        for band in &mut self.scratch.bands {
            for cell in band.touched.drain(..) {
                self.head[cell - first] = 0;
            }
        }
    }

    /// Make `head` cover the rows of the picture that part `part`'s runs lie in. Its energy
    /// reads the pieces of no other row, and has none there: a piece stays within a pixel
    /// of one at the start, so in a run that belongs to the part
    /// ([`super::band::components`]).
    pub(super) fn cover(&mut self, part: &super::lbfgs::Active) {
        self.clear_head();
        let band = self.band.as_ref().expect("band mode");
        let row = |r: &u32| band.runs[*r as usize].y as usize;
        let (first, last) = (
            part.runs.iter().map(row).min(),
            part.runs.iter().map(row).max(),
        );
        self.rows = first.unwrap_or(0)..last.map_or(0, |y| y + 1);
        let need = self.rows.len() * self.w;
        if self.head.len() < need {
            self.head = vec![0; need];
        }
    }

    /// Cut every segment of every edge at its gridline crossings and file each piece
    /// under the pixel holding its midpoint. Edges on the outside of the image are kept,
    /// pieces left of the image are filed under their row (`vhead`), and a crossing is put
    /// exactly on its gridline, so that the pieces of a chain crossing a row add up to that
    /// row's height exactly.
    ///
    /// The pieces are laid out in pixel order (those left of the image by row, then rows,
    /// then columns; each pixel's pieces together), so that the passes over the band read
    /// them front to back instead of hopping through memory in the order the edges were
    /// walked.
    ///
    /// A segment's pieces depend on its two ends alone and a pixel's list on its own pieces
    /// alone, so from a size on ([`worth_sharing`]) both halves are shared between
    /// threads: shares of the segments are cut, then bands of rows are laid out, each at the
    /// place in the list that the sizes of the bands above give it.
    pub(super) fn bucket_band(&mut self, pos: &[Point]) {
        use rayon::prelude::*;
        self.clear_head();
        let mut scratch = std::mem::take(&mut self.scratch);
        self.vhead.fill(0);

        let spans: Vec<(usize, std::ops::Range<usize>)> = {
            let of = |k: usize| {
                let n = self.segments_of(k);
                (0..n)
                    .step_by(CUT_SEGMENTS)
                    .map(move |i| (k, i..(i + CUT_SEGMENTS).min(n)))
            };
            match &self.active {
                Some(a) => a.edges.iter().flat_map(|&k| of(k as usize)).collect(),
                None => (0..self.map.edges.len()).flat_map(of).collect(),
            }
        };
        let total: usize = spans.iter().map(|(_, r)| r.len()).sum();
        let shared = self.shares && worth_sharing(total);
        let shares = if shared { MOST_SHARES } else { 1 };
        let row_starts = self.row_bands((total / SEGMENTS_PER_ROWS).clamp(1, MOST_SHARES));
        let bands = row_starts.len() - 1;
        let mut band_of = vec![0u32; self.h];
        for b in 0..bands {
            band_of[row_starts[b]..row_starts[b + 1]].fill(b as u32);
        }

        let share = spans.len().div_ceil(shares).max(1);
        let used = spans.len().div_ceil(share);
        if scratch.cuts.len() < used {
            scratch.cuts.resize_with(used, Cuts::default);
        }
        let cut = |(c, spans): (&mut Cuts, &[(usize, std::ops::Range<usize>)])| {
            if c.rows.len() < bands {
                c.rows.resize_with(bands, Vec::new);
            }
            c.rows.iter_mut().for_each(Vec::clear);
            c.left.clear();
            for (k, span) in spans {
                self.cut_edge(pos, *k, span.clone(), &band_of, c);
            }
        };
        let cuts = &mut scratch.cuts[..used];
        if shared {
            cuts.par_iter_mut()
                .zip(spans.par_chunks(share))
                .for_each(cut);
        } else {
            cuts.iter_mut().zip(spans.chunks(share)).for_each(cut);
        }
        self.lay_out_bands(
            &scratch.cuts[..used],
            &row_starts,
            shared,
            &mut scratch.bands,
        );
        self.scratch = scratch;
    }

    /// Lay out what `cuts` hold ([`lay_out`]): the pieces left of the picture, then each band
    /// of rows (`row_starts`) at the place the sizes of the bands above give it, on every
    /// core when `shared`.
    fn lay_out_bands(
        &mut self,
        cuts: &[Cuts],
        row_starts: &[usize],
        shared: bool,
        bands: &mut Vec<RowBand>,
    ) {
        use rayon::prelude::*;
        let count = row_starts.len() - 1;
        let size = |lists: &[&[(u32, Piece)]]| lists.iter().map(|l| l.len()).sum::<usize>();
        let left: Vec<_> = cuts.iter().map(|c| &c.left[..]).collect();
        let in_band: Vec<Vec<_>> = (0..count)
            .map(|b| cuts.iter().map(|c| &c.rows[b][..]).collect())
            .collect();
        let n = size(&left) + in_band.iter().map(|l| size(l)).sum::<usize>();
        self.pieces.resize(n, Piece::BLANK);
        if bands.len() < count {
            bands.resize_with(count, RowBand::default);
        }

        let (at_left, mut out) = self.pieces.split_at_mut(size(&left));
        let mut base = at_left.len();
        let vhead = &mut self.vhead;
        let order = &mut bands[0].order;
        lay_out(&left, 0, at_left, order, |y, link| vhead[y] = link);
        let mut head = &mut self.head[..];
        let mut jobs = Vec::with_capacity(count);
        for ((b, lists), band) in in_band.iter().enumerate().zip(bands) {
            let (mine, below) = std::mem::take(&mut out).split_at_mut(size(lists));
            out = below;
            let rows = row_starts[b + 1] - row_starts[b];
            let (heads, below) = std::mem::take(&mut head).split_at_mut(rows * self.w);
            head = below;
            jobs.push(RowJob {
                lists,
                base,
                first_cell: row_starts[b] * self.w,
                pieces: mine,
                heads,
                band,
            });
            base += size(lists);
        }
        if shared {
            jobs.into_par_iter().for_each(RowJob::run);
        } else {
            jobs.into_iter().for_each(RowJob::run);
        }
    }

    /// The pixels holding pieces, in raster order.
    pub(super) fn touched(&self) -> impl Iterator<Item = usize> + '_ {
        self.scratch.bands.iter().flat_map(|b| &b.touched).copied()
    }

    /// The rows `head` covers cut into at most `bands` bands holding about as many runs of
    /// the solved part each: the first row of every band, then the last one's end. The bands
    /// only share the work out; what is laid out does not depend on them.
    fn row_bands(&self, bands: usize) -> Vec<usize> {
        let mut starts = vec![self.rows.start];
        if let (Some(band), true) = (&self.band, bands > 1) {
            let n = self
                .active
                .as_ref()
                .map_or(band.runs.len(), |a| a.runs.len());
            let row = |i: usize| {
                let r = self.active.as_ref().map_or(i, |a| a.runs[i] as usize);
                band.runs[r].y as usize
            };
            for b in 1..bands.min(n) {
                let y = row(b * n / bands);
                if y > starts[starts.len() - 1] {
                    starts.push(y);
                }
            }
        }
        starts.push(self.rows.end);
        starts
    }

    /// How many segments edge `k` has.
    fn segments_of(&self, k: usize) -> usize {
        match self.vars.var[k].len() {
            0 | 1 => 0,
            n if self.map.edges[k].closed => n,
            n => n - 1,
        }
    }

    /// Cut segments `span` of edge `k` into `cuts`: each piece inside the picture's rows, in
    /// order along the edge, in its row's band (`band_of`) or left of the picture.
    fn cut_edge(
        &self,
        pos: &[Point],
        k: usize,
        span: std::ops::Range<usize>,
        band_of: &[u32],
        cuts: &mut Cuts,
    ) {
        let (w, h) = (self.w, self.h);
        let inb = self.band.as_ref().map(|b| &b.inb[..]);
        let e = &self.map.edges[k];
        let ids = &self.vars.var[k];
        let Cuts { rows, left, cross } = cuts;
        for i in span {
            // The next vertex without `%`: under wazero's arm64 compiler (v1.12.0, the Go
            // package on Apple silicon) this loop's `i32.rem_u` divided a clobbered
            // register and indexed `ids` at 1 - 168 * 6, "len is 6 but the index is
            // 4294966289". The same module ran correctly under wazero on amd64.
            let next = if i + 1 == ids.len() { 0 } else { i + 1 };
            let put = |from, to, from_prov, to_prov, px: f64, py: f64| {
                if py < 0.0 || py >= h as f64 || px >= w as f64 {
                    return;
                }
                let y = py as usize;
                let piece = Piece {
                    edge: k as u32,
                    l: e.left,
                    r: e.right,
                    from,
                    to,
                    from_prov,
                    to_prov,
                    next: -1,
                };
                if px < 0.0 {
                    left.push((y as u32, piece));
                } else if self.rows.contains(&y) {
                    let x = px as usize;
                    let x = inb.map_or(x, |inb| nearest_in_band(inb, w, y, x));
                    rows[band_of[y] as usize].push(((y * w + x) as u32, piece));
                }
            };
            cut_segment(pos, ids[i], ids[next], cross, put);
        }
    }

    /// The faces either side of piece `i`: (left, right).
    #[inline]
    pub(super) fn sides(&self, i: usize) -> (u16, u16) {
        let pc = &self.pieces[i];
        (pc.l, pc.r)
    }
}

/// Cut the segment from unknown `va` to `vb` at its gridline crossings and call `f` with
/// each piece: its ends, their provenance, and the pixel holding its midpoint (rounded,
/// possibly outside the image). A crossing is put exactly on its gridline, so that the
/// pieces of a chain crossing a row add up to that row's height exactly.
fn cut_segment(
    pos: &[Point],
    va: u32,
    vb: u32,
    cr: &mut Vec<(f64, Prov)>,
    mut f: impl FnMut(Point, Point, Prov, Prov, f64, f64),
) {
    let (a, b) = (pos[va as usize], pos[vb as usize]);
    super::crossings(a, b, va, vb, cr);
    let mut t0 = 0.0;
    let mut from = a;
    let mut from_prov = Prov::Vertex(va);
    for idx in 0..=cr.len() {
        let (t1, to, to_prov) = if idx == cr.len() {
            (1.0, b, Prov::Vertex(vb))
        } else {
            let (t, prov) = cr[idx];
            let p = match prov {
                Prov::CrossV { line, .. } => Point::new(line, a.y + (b.y - a.y) * t),
                Prov::CrossH { line, .. } => Point::new(a.x + (b.x - a.x) * t, line),
                _ => Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t),
            };
            (t, p, prov)
        };
        if t1 - t0 > 1e-9 {
            let tm = 0.5 * (t0 + t1);
            let px = (a.x + (b.x - a.x) * tm).round();
            let py = (a.y + (b.y - a.y) * tm).round();
            f(from, to, from_prov, to_prov, px, py);
        }
        t0 = t1;
        from = to;
        from_prov = to_prov;
    }
}

/// The band pixel of row `y` nearest to column `x` (`x` itself when it is in the band).
///
/// A point moves at most 1 px, so a piece lands at most one pixel outside the pixels the
/// band was grown from except when its midpoint sits exactly on a pixel border one and a
/// half pixels away; such a piece is filed under the neighbouring band pixel, which keeps
/// its carried height, and so every coverage in the row, exact.
fn nearest_in_band(inb: &[bool], w: usize, y: usize, x: usize) -> usize {
    let row = &inb[y * w..(y + 1) * w];
    if row[x] {
        return x;
    }
    for d in 1..4usize {
        if x >= d && row[x - d] {
            return x - d;
        }
        if x + d < w && row[x + d] {
            return x + d;
        }
    }
    x
}

#[cfg(test)]
#[path = "pieces_tests.rs"]
mod tests;
