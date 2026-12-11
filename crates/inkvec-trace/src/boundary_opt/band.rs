//! The data term over a fixed narrow band, with each pixel's coverage accumulated from
//! signed areas along its row.
//!
//! # Why
//!
//! The first form of this stage summed the rendering error only over the pixels a boundary
//! cut, decided pixel by pixel. That makes the energy jump whenever a boundary leaves or
//! enters a pixel (the pixel drops out of the sum, or joins it), and it skipped pixels
//! where a chain re-entered or two boundaries met. Measured on the 246-icon screen set, a
//! quarter of every accepted decrease came from pixels leaving the sum, not from fitting
//! them, and 170 of 246 solves stopped because a step of 0.0014 px raised the energy by a
//! whole pixel's residual: the line search was not converging, it was hitting the jumps.
//!
//! # What
//!
//! The error is summed over a set of pixels fixed for the whole solve, the band `B`, and
//! every pixel of the band is rendered exactly from the current geometry:
//!
//! ```text
//! E_data(x) = Σ_{p ∈ B} w_p · Σ_k ( Σ_f cov_f(p; x) · c_{f,k}(p) − t_{p,k} )²
//! ```
//!
//! with `cov_f(p)` the area of face `f` inside pixel `p` (a partition: they sum to 1) and
//! `w_p` a weight fixed at the start. Leaving a pixel now costs exactly what being a pure
//! pixel of the other face costs, so the energy is a continuous function of the points.
//!
//! * **Whole-domain region fidelity.** The residual is the Chan–Vese / Mumford–Shah region
//!   term with each face's fill model as its constant, integrated over the pixels rather
//!   than only over the pixels the curve touches: T. F. Chan, L. A. Vese (2001), *Active
//!   contours without edges*, IEEE TIP 10(2), <https://doi.org/10.1109/83.902291>; formula as
//!   in P. Getreuer (2012), *Chan–Vese Segmentation*, IPOL 2:214–224,
//!   <https://doi.org/10.5201/ipol.2012.g-cv>. Adapted: the faces' models are fixed during
//!   the solve and the domain is restricted to the band below.
//! * **Narrow band.** Only pixels near the boundary can change, so only they are summed:
//!   D. Adalsteinsson, J. A. Sethian (1995), *A fast level set method for propagating
//!   interfaces*, J. Comput. Phys. 118, <https://doi.org/10.1006/jcph.1995.1098>. Adapted:
//!   no point moves more than `MAX_TOTAL` = 1 px, so the band (every pixel within one
//!   pixel of a pixel the starting boundary crosses) never needs rebuilding, and the pixel
//!   set is truly fixed.
//! * **Exact box coverage by signed-area accumulation.** Each piece of boundary inside a
//!   pixel deposits the signed area between itself and the pixel's right side, and its
//!   height is carried to every pixel to its right; the coverage of a pixel is its own
//!   deposits plus the carry. This is the accumulation-buffer rasteriser of libart and
//!   R. Levien's font-rs (<https://github.com/raphlinus/font-rs>), an exact box filter as in
//!   J. Manson, S. Schaefer (2011), *Wavelet Rasterization*, Computer Graphics Forum 30(2),
//!   <https://doi.org/10.1111/j.1467-8659.2011.01887.x>. Adapted: one carry per face instead
//!   of one winding number, since the faces are a partition; and the derivative of the
//!   carry is a suffix sum along the row, so the gradient costs one more pass. No pixel
//!   decides "which side" is which: a piece lying on a pixel's border simply deposits zero
//!   area and a full carry, the case the per-pixel construction got wrong.
//!
//! # The band and its seeds
//!
//! `B` is every pixel within one pixel (Chebyshev) of a pixel holding a piece at the start.
//! A point moves at most 1 px, so a piece can only ever land in `B`. In each row `B` is a set
//! of runs; the pixel left of a run is never touched, so its whole area is one face, found
//! once at the start by carrying from the left edge of the image (where the outside is the
//! only face, and the frame edges on `x = −½` turn it into the first face). A run starting
//! at column 0 also takes the pieces left of the image (the frame, and anything pushed past
//! it) every time.

use super::{scatter, Piece, PieceBuckets, Problem, ProblemData, Prov};
use inkvec_core::Point;

/// The outside of the image, as a face id.
pub(super) const OUT: u16 = u16::MAX;

/// How far around the starting boundary the band reaches, in pixels (Chebyshev). A point
/// moves at most `MAX_TOTAL` = 1 px, so a piece stays within one pixel of a pixel holding a
/// piece at the start (see `lookup_band_cell` for the one exception).
const REACH: i64 = 1;

/// One horizontal run of band pixels, and the faces that can appear in it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Run {
    pub y: u32,
    pub x0: u32,
    /// Last pixel, inclusive.
    pub x1: u32,
    /// Index of the run's first pixel in the per-pixel arrays.
    pub first: u32,
    /// The run's faces are `faces[fstart .. fstart + nf]`.
    pub fstart: u32,
    pub nf: u32,
    /// Slot of the face filling everything left of the run.
    pub seed: u32,
    /// The run's colours are `colour[cstart ..]`, `nf` per pixel.
    pub cstart: u32,
    /// The run's prefix sums are `prefix[pstart ..]` (see `fill_prefix`).
    pub pstart: u32,
    /// Index of this run's virtual-strip bucket when `x0 == 0`, else `u32::MAX`.
    pub vbucket: u32,
}

/// The fixed band: runs, their faces and those faces' colours at every pixel, and the
/// fixed weights.
pub(super) struct Band {
    pub runs: Vec<Run>,
    /// CSR offsets into `runs` per image row, length `h + 1`.
    pub row_runs: Vec<u32>,
    /// Identity indices `0..runs.len()` for passing whole-band runs uniformly.
    pub all_run_ids: Vec<u32>,
    /// Number of runs starting at column 0 (`x0 == 0`).
    pub num_vruns: usize,
    pub faces: Vec<u16>,
    /// Per run, per pixel, per face slot: the face's colour at the pixel centre (the
    /// target colour for the outside, which then carries no residual).
    pub colour: Vec<[f64; 3]>,
    /// Same layout: the face's opacity (the target's alpha for the outside); empty when
    /// alpha is not a channel.
    pub opacity: Vec<f64>,
    /// Data weight of each band pixel, fixed for the solve.
    pub weight: Vec<f64>,
    /// Whether alpha is a fourth channel at each band pixel, fixed for the solve.
    pub alpha: Vec<bool>,
    pub total_cells: usize,
    /// Per run, the starting residual of its pixels no boundary touched at the start.
    pub run_const: Vec<f64>,
    /// Per run, prefix sums over its pixels of `w·c_i·c_j` (`i ≤ j`), `w·c_i·t` and
    /// `w·t·t`, for summing a stretch without pieces at once (see `band_run`).
    pub prefix: Vec<f64>,
}

impl Band {
    /// Runs on row `y`, sorted ascending by `x0`.
    #[inline]
    fn runs_on_row(&self, y: usize) -> &[Run] {
        let r0 = self.row_runs[y] as usize;
        let r1 = self.row_runs[y + 1] as usize;
        &self.runs[r0..r1]
    }

    /// Global run index of row `y`'s column-0 run, if any.
    #[inline]
    fn vrun_at(&self, y: usize) -> Option<u32> {
        let r0 = self.row_runs[y] as usize;
        let r1 = self.row_runs[y + 1] as usize;
        if r0 < r1 && self.runs[r0].x0 == 0 {
            Some(r0 as u32)
        } else {
            None
        }
    }
}

/// Read-only mapping from global runs to per-component local strip buckets.
pub(super) struct CompIndex {
    /// Owning component index for each global run, or `u32::MAX` if unowned.
    pub run_owner: Vec<u32>,
    /// Starting cell offset of each run inside its owning component's `0..comp.total_cells`.
    pub run_local_first: Vec<u32>,
    /// Virtual bucket index of each run inside its owning component's `0..comp.num_vruns`,
    /// or `u32::MAX` when `x0 != 0`.
    pub run_local_vbucket: Vec<u32>,
}

/// Which subset of band runs is being bucketed and evaluated.
#[derive(Clone, Copy)]
pub(super) enum BucketTarget<'a> {
    /// Every run of the band (used during setup, upfront scale evaluation, and cell tests).
    All,
    /// Only one independent component, indexed into compact component-local buckets.
    Comp {
        comp: &'a super::lbfgs::Active,
        index: &'a CompIndex,
    },
}

impl BucketTarget<'_> {
    #[inline]
    fn num_vbuckets(self, band: &Band) -> usize {
        match self {
            BucketTarget::All => band.num_vruns,
            BucketTarget::Comp { comp, .. } => comp.num_vruns,
        }
    }

    #[inline]
    fn num_cells(self, band: &Band) -> usize {
        match self {
            BucketTarget::All => band.total_cells,
            BucketTarget::Comp { comp, .. } => comp.total_cells,
        }
    }

    #[inline]
    fn vbucket(self, band: &Band, run_id: usize) -> u32 {
        match self {
            BucketTarget::All => band.runs[run_id].vbucket,
            BucketTarget::Comp { index, .. } => index.run_local_vbucket[run_id],
        }
    }

    #[inline]
    fn local_first(self, band: &Band, run_id: usize) -> u32 {
        match self {
            BucketTarget::All => band.runs[run_id].first,
            BucketTarget::Comp { index, .. } => index.run_local_first[run_id],
        }
    }
}

/// Scratch for one evaluation of the band term.
#[derive(Default)]
pub(super) struct BandScratch {
    /// Each run's energy.
    pub(super) run_e: Vec<f64>,
    /// Each run's energy in pixels holding pieces (the rest is its stretches without).
    pub(super) run_cut: Vec<f64>,
    /// Each piece's gradient at its two ends.
    piece_g: Vec<[f64; 4]>,
    /// Reused run scratch for sequential evaluation (`cells < PARALLEL_CELLS`).
    rscratch: RunScratch,
}

/// Scratch for one run (one per thread).
#[derive(Default)]
struct RunScratch {
    carry: Vec<f64>,
    cov: Vec<f64>,
    /// Per pixel of the run, per face slot: the derivative of the energy by that coverage.
    g: Vec<f64>,
    /// Suffix sums of `g` along the run.
    suf: Vec<f64>,
    /// The gradients of the run's pieces.
    out: Vec<(u32, [f64; 4])>,
    /// The run's energy in pixels holding pieces.
    cut: f64,
    /// The run's segments in order: `(first pixel, end pixel or u32::MAX for one pixel
    /// holding pieces, offset into kap or g)`.
    segs: Vec<(u32, u32, u32)>,
    /// The carry of each stretch.
    kap: Vec<f64>,
}

/// Below this many band pixels the runs are evaluated on one thread (the result is the
/// same either way).
const PARALLEL_CELLS: usize = 16384;

/// The slot of face `f` among a run's faces. A face with no slot cannot occur (the run's
/// faces are every face within reach of it at the start); it maps to slot 0 rather than
/// failing.
#[inline]
fn slot(faces: &[u16], f: u16) -> usize {
    faces.iter().position(|&g| g == f).unwrap_or(0)
}

/// Find the run and column offset in `band` matching `(x, y)`, or the nearest pixel in
/// row `y` within `1..=3` columns (`nearest_in_band`: smaller distance first, then left
/// before right).
///
/// A point moves at most 1 px, so a piece lands at most one pixel outside the pixels the
/// band was grown from except when its midpoint sits exactly on a pixel border one and a
/// half pixels away; such a piece is filed under the neighbouring band pixel, which keeps
/// its carried height, and so every coverage in the row, exact.
#[inline]
fn lookup_band_cell(band: &Band, y: usize, x: usize) -> Option<(u32, u32)> {
    let r0 = band.row_runs[y] as usize;
    let r1 = band.row_runs[y + 1] as usize;
    let rs = &band.runs[r0..r1];
    if rs.is_empty() {
        return None;
    }
    let xu = x as u32;
    let k = rs.partition_point(|r| r.x0 <= xu);
    if k > 0 && xu <= rs[k - 1].x1 {
        return Some(((r0 + k - 1) as u32, xu - rs[k - 1].x0));
    }
    let d_left = if k > 0 { xu - rs[k - 1].x1 } else { u32::MAX };
    let d_right = if k < rs.len() {
        rs[k].x0 - xu
    } else {
        u32::MAX
    };
    if d_left < 4 && d_left <= d_right {
        let r = &rs[k - 1];
        Some(((r0 + k - 1) as u32, r.x1 - r.x0))
    } else if d_right < 4 {
        Some(((r0 + k) as u32, 0))
    } else {
        None
    }
}

/// Resolve one piece midpoint `(px, py)` into a bucket index inside `target` (`0..num_vbuckets`
/// for virtual pieces left of the image, `num_vbuckets..` for band cells).
#[inline]
fn piece_bucket(
    band: &Band,
    target: BucketTarget<'_>,
    num_vbuckets: usize,
    (w, h): (usize, usize),
    (px, py): (f64, f64),
) -> Option<u32> {
    if py < 0.0 || py >= h as f64 || px >= w as f64 {
        return None;
    }
    let y = py as usize;
    if px < 0.0 {
        let r0 = band.vrun_at(y)?;
        let vb = match target {
            BucketTarget::All => band.runs[r0 as usize].vbucket,
            BucketTarget::Comp { comp, index } => {
                if index.run_owner[r0 as usize] == comp.id {
                    index.run_local_vbucket[r0 as usize]
                } else {
                    u32::MAX
                }
            }
        };
        return (vb != u32::MAX).then_some(vb);
    }
    let (r, off) = lookup_band_cell(band, y, px as usize)?;
    let cell = match target {
        BucketTarget::All => band.runs[r as usize].first + off,
        BucketTarget::Comp { comp, index } => {
            if index.run_owner[r as usize] != comp.id {
                return None;
            }
            index.run_local_first[r as usize] + off
        }
    };
    Some(num_vbuckets as u32 + cell)
}

impl super::EvalScratch {
    /// Cut every edge of the whole problem at `pos` into compact CSR strip buckets.
    pub(super) fn bucket_band_all(&mut self, data: &ProblemData<'_>, band: &Band, pos: &[Point]) {
        self.bucket_band(data, band, BucketTarget::All, pos);
    }

    /// Cut one component's edges at local positions `pos` into compact component-local CSR
    /// strip buckets.
    pub(super) fn bucket_band_comp(
        &mut self,
        data: &ProblemData<'_>,
        band: &Band,
        index: &CompIndex,
        comp: &super::lbfgs::Active,
        pos: &[Point],
    ) {
        self.bucket_band(data, band, BucketTarget::Comp { comp, index }, pos);
    }

    /// Cut every segment of `target`'s edges at its gridline crossings and file each piece
    /// into compact CSR strip buckets over active band cells (and column-0 virtual strips).
    fn bucket_band(
        &mut self,
        data: &ProblemData<'_>,
        band: &Band,
        target: BucketTarget<'_>,
        pos: &[Point],
    ) {
        let num_vbuckets = target.num_vbuckets(band);
        let total_buckets = num_vbuckets + target.num_cells(band);
        self.buckets.reset(total_buckets);
        let dims = (data.w, data.h);
        let count = match target {
            BucketTarget::All => data.map.edges.len(),
            BucketTarget::Comp { comp, .. } => comp.edges.len(),
        };
        for idx in 0..count {
            let (k, ids): (usize, &[u32]) = match target {
                BucketTarget::All => (idx, &data.vars.var[idx]),
                BucketTarget::Comp { comp, .. } => (comp.edges[idx] as usize, comp.edge_vars(idx)),
            };
            let e = &data.map.edges[k];
            let n = ids.len();
            if n < 2 {
                continue;
            }
            let last = if e.closed { n } else { n - 1 };
            for i in 0..last {
                // The next vertex without `%`: under wazero's arm64 compiler (v1.12.0, the Go
                // package on Apple silicon) this loop's `i32.rem_u` divided a clobbered
                // register and indexed `ids` at 1 - 168 * 6, "len is 6 but the index is
                // 4294966289". The same module ran correctly under wazero on amd64.
                let (va, vb) = (ids[i], if i + 1 == n { ids[0] } else { ids[i + 1] });
                let buckets = &mut self.buckets;
                cut_segment(
                    pos,
                    va,
                    vb,
                    &mut self.cross,
                    |from, to, from_prov, to_prov, px, py| {
                        let Some(b) = piece_bucket(band, target, num_vbuckets, dims, (px, py))
                        else {
                            return;
                        };
                        buckets.push(
                            b,
                            Piece {
                                edge: k as u32,
                                l: e.left,
                                r: e.right,
                                from,
                                to,
                                from_prov,
                                to_prov,
                            },
                        );
                    },
                );
            }
        }
        self.buckets.scatter_csr(total_buckets);
    }

    /// Evaluate the band term over all runs after [`Self::bucket_band_all`].
    pub(super) fn band_data_all(
        &mut self,
        data: &ProblemData<'_>,
        band: &Band,
        pos: &[Point],
        grad: Option<&mut [Point]>,
    ) -> f64 {
        self.buckets
            .band_data(data, band, BucketTarget::All, pos, &mut self.bscratch, grad)
    }

    /// Evaluate the band term over one component after [`Self::bucket_band_comp`].
    pub(super) fn band_data_comp(
        &mut self,
        data: &ProblemData<'_>,
        band: &Band,
        index: &CompIndex,
        comp: &super::lbfgs::Active,
        pos: &[Point],
        grad: Option<&mut [Point]>,
    ) -> f64 {
        self.buckets.band_data(
            data,
            band,
            BucketTarget::Comp { comp, index },
            pos,
            &mut self.bscratch,
            grad,
        )
    }
}

impl PieceBuckets {
    /// Prepare raw buffers and zero bucket counts for `total_buckets` strip cells.
    fn reset(&mut self, total_buckets: usize) {
        self.raw_pieces.clear();
        self.raw_bucket.clear();
        self.offsets.clear();
        self.offsets.resize(total_buckets + 1, 0);
    }

    /// Append one piece belonging to `bucket` and count it for the CSR prefix sum.
    #[inline]
    fn push(&mut self, bucket: u32, pc: Piece) {
        self.raw_pieces.push(pc);
        self.raw_bucket.push(bucket);
        self.offsets[bucket as usize + 1] += 1;
    }

    /// Group `raw_pieces` into contiguous CSR slices per bucket in `0..total_buckets`,
    /// preserving reverse insertion order within each bucket.
    fn scatter_csr(&mut self, total_buckets: usize) {
        let n = self.raw_pieces.len();
        if n == 0 {
            self.pieces.clear();
            self.offsets.clear();
            self.offsets.resize(total_buckets + 1, 0);
            return;
        }
        let mut sum = 0u32;
        self.cursor.clear();
        self.cursor.reserve(total_buckets);
        for i in 0..total_buckets {
            self.cursor.push(sum);
            let c = self.offsets[i + 1];
            self.offsets[i] = sum;
            sum += c;
        }
        self.offsets[total_buckets] = sum;
        self.pieces.resize(n, self.raw_pieces[0]);
        for i in (0..n).rev() {
            let b = self.raw_bucket[i] as usize;
            let dst = self.cursor[b] as usize;
            self.cursor[b] = dst as u32 + 1;
            self.pieces[dst] = self.raw_pieces[i];
        }
    }

    /// The band term at `pos`, with its gradient added into `grad` when asked for, over
    /// `target`'s runs.
    ///
    /// The runs are independent, so large bands are evaluated in parallel; each run's
    /// energy is kept apart and summed in run order, and each piece's gradient is kept
    /// apart and pushed onto the unknowns in piece order, so the result does not depend on
    /// how the runs were shared between threads.
    pub(super) fn band_data(
        &self,
        data: &ProblemData<'_>,
        band: &Band,
        target: BucketTarget<'_>,
        pos: &[Point],
        bs: &mut BandScratch,
        grad: Option<&mut [Point]>,
    ) -> f64 {
        use rayon::prelude::*;
        let with_grad = grad.is_some();
        let run_ids: &[u32] = match target {
            BucketTarget::All => &band.all_run_ids,
            BucketTarget::Comp { comp, .. } => &comp.runs,
        };
        let runs = run_ids.len();
        let cells = target.num_cells(band);
        bs.run_e.clear();
        bs.run_e.resize(runs, 0.0);
        bs.run_cut.clear();
        bs.run_cut.resize(runs, 0.0);
        if with_grad {
            bs.piece_g.clear();
            bs.piece_g.resize(self.pieces.len(), [0.0; 4]);
        }
        if cells < PARALLEL_CELLS {
            let mut rs = std::mem::take(&mut bs.rscratch);
            for (k, &r) in run_ids.iter().enumerate() {
                let (e, pg) = self.band_run(data, band, target, r as usize, &mut rs, with_grad);
                bs.run_e[k] = e;
                for &(id, v) in pg {
                    bs.piece_g[id as usize] = v;
                }
                bs.run_cut[k] = rs.cut;
            }
            bs.rscratch = rs;
        } else {
            let chunk = runs.div_ceil(64).max(1);
            type Part = (usize, Vec<(f64, f64)>, Vec<(u32, [f64; 4])>);
            let parts: Vec<Part> = inkvec_core::progress::detached(|| {
                run_ids
                    .par_chunks(chunk)
                    .enumerate()
                    .map_init(RunScratch::default, |rs, (c, part)| {
                        let mut es = Vec::with_capacity(part.len());
                        let mut pgs = Vec::new();
                        for &r in part {
                            let (e, pg) =
                                self.band_run(data, band, target, r as usize, rs, with_grad);
                            pgs.extend_from_slice(pg);
                            es.push((e, rs.cut));
                        }
                        (c * chunk, es, pgs)
                    })
                    .collect()
            });
            for (start, es, pgs) in parts {
                for (k, (e, c)) in es.into_iter().enumerate() {
                    bs.run_e[start + k] = e;
                    bs.run_cut[start + k] = c;
                }
                for (id, v) in pgs {
                    bs.piece_g[id as usize] = v;
                }
            }
        }
        if let Some(g) = grad {
            for (pc, v) in self.pieces.iter().zip(&bs.piece_g) {
                if v[0] != 0.0 || v[1] != 0.0 {
                    scatter(pc.from_prov, v[0], v[1], pos, g);
                }
                if v[2] != 0.0 || v[3] != 0.0 {
                    scatter(pc.to_prov, v[2], v[3], pos, g);
                }
            }
        }
        bs.run_e.iter().sum()
    }

    /// [`PieceBuckets::band_data`] pixel by pixel, the reference `band_run` is tested against.
    #[cfg(test)]
    pub(super) fn band_data_cells(
        &self,
        data: &ProblemData<'_>,
        band: &Band,
        pos: &[Point],
        grad: Option<&mut [Point]>,
    ) -> f64 {
        let with_grad = grad.is_some();
        let mut rs = RunScratch::default();
        let mut total = 0.0;
        let mut piece_g = vec![[0.0; 4]; self.pieces.len()];
        for run in &band.runs {
            let (e, pg) = self.band_run_cells(data, band, run, &mut rs, with_grad);
            total += e;
            for &(id, v) in pg {
                piece_g[id as usize] = v;
            }
        }
        if let Some(g) = grad {
            for (pc, v) in self.pieces.iter().zip(&piece_g) {
                scatter(pc.from_prov, v[0], v[1], pos, g);
                scatter(pc.to_prov, v[2], v[3], pos, g);
            }
        }
        total
    }

    /// One run of the band term, pixel by pixel: the reference [`PieceBuckets::band_run`] is
    /// tested against. Returns the energy and the gradient at both ends of each piece, as
    /// `(piece, [dE/dfrom.x, dE/dfrom.y, dE/dto.x, dE/dto.y])`.
    #[cfg(test)]
    fn band_run_cells<'s>(
        &self,
        data: &ProblemData<'_>,
        band: &Band,
        run: &Run,
        bs: &'s mut RunScratch,
        with_grad: bool,
    ) -> (f64, &'s [(u32, [f64; 4])]) {
        let len = (run.x1 - run.x0 + 1) as usize;
        let nf = run.nf as usize;
        let faces = &band.faces[run.fstart as usize..run.fstart as usize + nf];
        let cell_base = band.num_vruns + run.first as usize;
        let (v_pid0, vslice) = if run.vbucket != u32::MAX {
            let s = self.offsets[run.vbucket as usize] as usize;
            let e = self.offsets[run.vbucket as usize + 1] as usize;
            (s as u32, &self.pieces[s..e])
        } else {
            (0, &[][..])
        };
        start_run(run, faces, vslice, bs);
        bs.g.resize(len * nf, 0.0);
        let mut total = 0.0;
        for i in 0..len {
            let s = self.offsets[cell_base + i] as usize;
            let e = self.offsets[cell_base + i + 1] as usize;
            deposit(
                faces,
                &self.pieces[s..e],
                (run.x0 as usize + i) as f64 + 0.5,
                bs,
            );
            let g = if with_grad {
                Some(&mut bs.g[i * nf..(i + 1) * nf])
            } else {
                None
            };
            total += pixel_energy(data, band, run, i, &bs.cov[..nf], g);
        }
        if !with_grad {
            return (total, &bs.out);
        }
        // Suffix sums: `suf[i]` is the sum of `g` over the run's pixels from `i` on.
        bs.suf.clear();
        bs.suf.resize((len + 1) * nf, 0.0);
        for i in (0..len).rev() {
            for j in 0..nf {
                bs.suf[i * nf + j] = bs.suf[(i + 1) * nf + j] + bs.g[i * nf + j];
            }
        }
        let mut out = std::mem::take(&mut bs.out);
        virtual_grads(faces, v_pid0, vslice, &bs.suf[..nf], &mut out);
        for i in 0..len {
            let (g, suf) = (
                &bs.g[i * nf..(i + 1) * nf],
                &bs.suf[(i + 1) * nf..(i + 2) * nf],
            );
            let s = self.offsets[cell_base + i] as usize;
            let e = self.offsets[cell_base + i + 1] as usize;
            piece_grads(
                faces,
                s as u32,
                &self.pieces[s..e],
                (run.x0 as usize + i) as f64 + 0.5,
                g,
                suf,
                &mut out,
            );
        }
        bs.out = out;
        (total, &bs.out)
    }

    /// One run of the band term: its energy, and (with `with_grad`) the gradient at both
    /// ends of each of its pieces.
    ///
    /// The pixels holding pieces are rendered one by one (`deposit`, `pixel_energy`).
    /// Between two of them the carry `κ` is constant, so over such a stretch the energy is
    /// the quadratic form `κᵀ(ΣA)κ − 2κᵀ(Σb) + Σc`, with `A_ij = w·c_i·c_j`, `b_i = w·c_i·t`
    /// and `c = w·t·t` per pixel (and the opacities as a fourth channel where alpha is one),
    /// and the stretch's share of each face's suffix sum is `2((ΣA)κ − Σb)`. The sums over
    /// the stretch are differences of prefix sums fixed at the start (`fill_prefix`), so a
    /// run costs its pixels holding pieces plus one quadratic form per stretch instead of
    /// every pixel: the same energy and gradient as `band_run_cells`, summed in another
    /// order.
    fn band_run<'s>(
        &self,
        data: &ProblemData<'_>,
        band: &Band,
        target: BucketTarget<'_>,
        run_id: usize,
        bs: &'s mut RunScratch,
        with_grad: bool,
    ) -> (f64, &'s [(u32, [f64; 4])]) {
        let run = &band.runs[run_id];
        let len = (run.x1 - run.x0 + 1) as usize;
        let nf = run.nf as usize;
        let kk = nf * (nf + 1) / 2 + nf + 1;
        let pre = &band.prefix[run.pstart as usize..run.pstart as usize + (len + 1) * kk];
        let faces = &band.faces[run.fstart as usize..run.fstart as usize + nf];
        let num_vbuckets = target.num_vbuckets(band);
        let cell_base = num_vbuckets + target.local_first(band, run_id) as usize;
        let vb = target.vbucket(band, run_id);
        let (v_pid0, vslice) = if vb != u32::MAX {
            let s = self.offsets[vb as usize] as usize;
            let e = self.offsets[vb as usize + 1] as usize;
            (s as u32, &self.pieces[s..e])
        } else {
            (0, &[][..])
        };
        start_run(run, faces, vslice, bs);
        let mut total = 0.0;
        let mut i = 0usize;
        while i < len {
            let s = self.offsets[cell_base + i] as usize;
            let e = self.offsets[cell_base + i + 1] as usize;
            if s == e {
                let mut j = i + 1;
                while j < len && self.offsets[cell_base + j] == self.offsets[cell_base + j + 1] {
                    j += 1;
                }
                total += stretch_energy(
                    &pre[i * kk..(i + 1) * kk],
                    &pre[j * kk..(j + 1) * kk],
                    &bs.carry[..nf],
                );
                if with_grad {
                    bs.segs.push((i as u32, j as u32, bs.kap.len() as u32));
                    bs.kap.extend_from_slice(&bs.carry[..nf]);
                }
                i = j;
                continue;
            }
            deposit(
                faces,
                &self.pieces[s..e],
                (run.x0 as usize + i) as f64 + 0.5,
                bs,
            );
            let g0 = bs.g.len();
            if with_grad {
                bs.segs.push((i as u32, u32::MAX, g0 as u32));
                bs.g.resize(g0 + nf, 0.0);
            }
            let g = if with_grad {
                Some(&mut bs.g[g0..g0 + nf])
            } else {
                None
            };
            let en = pixel_energy(data, band, run, i, &bs.cov[..nf], g);
            total += en;
            bs.cut += en;
            i += 1;
        }
        if !with_grad {
            return (total, &bs.out);
        }
        band_run_grad(
            &self.pieces,
            &self.offsets[cell_base..cell_base + len + 1],
            (v_pid0, vslice),
            (run, faces, pre, kk),
            bs,
        );
        (total, &bs.out)
    }
}

/// Backward suffix-sum pass for one run's piece gradients.
fn band_run_grad(
    pieces: &[Piece],
    cell_off: &[u32],
    (v_pid0, vslice): (u32, &[Piece]),
    (run, faces, pre, kk): (&Run, &[u16], &[f64], usize),
    bs: &mut RunScratch,
) {
    let nf = faces.len();
    // Backwards: `suf` is the sum of each face's `g` over everything after the current
    // segment; a stretch adds `2((ΣA)κ − Σb)`, a pixel its own `g`.
    bs.suf.clear();
    bs.suf.resize(nf, 0.0);
    let mut out = std::mem::take(&mut bs.out);
    for k in (0..bs.segs.len()).rev() {
        let (i, j, at) = bs.segs[k];
        let (i, at) = (i as usize, at as usize);
        if j != u32::MAX {
            let (p0, p1) = (
                &pre[i * kk..(i + 1) * kk],
                &pre[j as usize * kk..(j as usize + 1) * kk],
            );
            stretch_grad(p0, p1, &bs.kap[at..at + nf], &mut bs.suf);
            continue;
        }
        let g = &bs.g[at..at + nf];
        let s = cell_off[i] as usize;
        let e = cell_off[i + 1] as usize;
        piece_grads(
            faces,
            s as u32,
            &pieces[s..e],
            (run.x0 as usize + i) as f64 + 0.5,
            g,
            &bs.suf,
            &mut out,
        );
        for a in 0..nf {
            bs.suf[a] += bs.g[at + a];
        }
    }
    virtual_grads(faces, v_pid0, vslice, &bs.suf, &mut out);
    bs.out = out;
}

/// Start a run: the carry is the seed face, plus the heights of the pieces left of the
/// image when the run starts at column 0.
fn start_run(run: &Run, faces: &[u16], vpieces: &[Piece], bs: &mut RunScratch) {
    let nf = faces.len();
    bs.carry.clear();
    bs.carry.resize(nf, 0.0);
    bs.carry[run.seed as usize] = 1.0;
    bs.cov.resize(nf, 0.0);
    bs.out.clear();
    bs.segs.clear();
    bs.g.clear();
    bs.kap.clear();
    bs.cut = 0.0;
    for pc in vpieces {
        let s = pc.to.y - pc.from.y;
        bs.carry[slot(faces, pc.l)] += s;
        bs.carry[slot(faces, pc.r)] -= s;
    }
}

/// The coverage of one pixel (right side at `xr`): the carry plus the area each of its
/// pieces deposits, `A = s·(x_r − (a.x + b.x)/2)` to its left face and `−A` to its right,
/// with `s = b.y − a.y`; then each piece's height `±s` joins the carry.
fn deposit(faces: &[u16], pieces: &[Piece], xr: f64, bs: &mut RunScratch) {
    let nf = faces.len();
    bs.cov[..nf].copy_from_slice(&bs.carry[..nf]);
    for pc in pieces {
        let s = pc.to.y - pc.from.y;
        let a = s * (xr - 0.5 * (pc.from.x + pc.to.x));
        let (sl, sr) = (slot(faces, pc.l), slot(faces, pc.r));
        bs.cov[sl] += a;
        bs.cov[sr] -= a;
        bs.carry[sl] += s;
        bs.carry[sr] -= s;
    }
}

/// The weighted residual `w·‖Σ_f cov_f·c_f − t‖²` of pixel `i` of `run` at the coverage
/// in `cov`, and, into `g` when given, `∂E/∂cov_f = 2·w·r·c_f` per face slot.
fn pixel_energy(
    data: &ProblemData<'_>,
    band: &Band,
    run: &Run,
    i: usize,
    cov: &[f64],
    g: Option<&mut [f64]>,
) -> f64 {
    let nf = cov.len();
    let bi = run.first as usize + i;
    let wgt = band.weight[bi];
    if wgt == 0.0 {
        return 0.0;
    }
    let cell = run.y as usize * data.w + run.x0 as usize + i;
    let t = data.rgb[cell];
    let col = &band.colour[run.cstart as usize + i * nf..][..nf];
    let mut r = [-(t[0] as f64), -(t[1] as f64), -(t[2] as f64), 0.0];
    for (cv, c) in cov.iter().zip(col) {
        r[0] += cv * c[0];
        r[1] += cv * c[1];
        r[2] += cv * c[2];
    }
    let mut e = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    let alpha_img = data.alpha.map(|(a, _)| a).filter(|_| band.alpha[bi]);
    let op: &[f64] = match alpha_img {
        Some(_) => &band.opacity[run.cstart as usize + i * nf..][..nf],
        None => &[],
    };
    if let Some(img_a) = alpha_img {
        let mut c = -(img_a[cell] as f64);
        for (cv, o) in cov.iter().zip(op) {
            c += cv * o;
        }
        r[3] = c;
        e += c * c;
    }
    if let Some(g) = g {
        for (j, (gj, c)) in g.iter_mut().zip(col).enumerate() {
            let mut d = r[0] * c[0] + r[1] * c[1] + r[2] * c[2];
            if !op.is_empty() {
                d += r[3] * op[j];
            }
            *gj = 2.0 * wgt * d;
        }
    }
    wgt * e
}

/// The gradient at both ends of each piece of a pixel: its area moves the energy by
/// `da = g_L − g_R` here and its height by `ds`, the same difference summed over the
/// pixels after it (`suf`). `A = s·off` gives `∂A/∂x = −s/2` at either end and
/// `∂A/∂y = ∓off`; `s = y_to − y_from`.
fn piece_grads(
    faces: &[u16],
    pid0: u32,
    pieces: &[Piece],
    xr: f64,
    g: &[f64],
    suf: &[f64],
    out: &mut Vec<(u32, [f64; 4])>,
) {
    for (off_id, pc) in pieces.iter().enumerate() {
        let (sl, sr) = (slot(faces, pc.l), slot(faces, pc.r));
        let da = g[sl] - g[sr];
        let ds = suf[sl] - suf[sr];
        let s = pc.to.y - pc.from.y;
        let off = xr - 0.5 * (pc.from.x + pc.to.x);
        let gx = -0.5 * s * da;
        out.push((
            pid0 + off_id as u32,
            [gx, -off * da - ds, gx, off * da + ds],
        ));
    }
}

/// The gradient of the pieces left of the image: their height reaches every pixel of
/// the run (`suf` is the sum over all of them).
fn virtual_grads(
    faces: &[u16],
    pid0: u32,
    pieces: &[Piece],
    suf: &[f64],
    out: &mut Vec<(u32, [f64; 4])>,
) {
    for (off_id, pc) in pieces.iter().enumerate() {
        let ds = suf[slot(faces, pc.l)] - suf[slot(faces, pc.r)];
        out.push((pid0 + off_id as u32, [0.0, -ds, 0.0, ds]));
    }
}

/// The energy of a stretch of pixels with the constant coverage `kap`, from the prefix sums
/// at its two ends: `κᵀ(ΣA)κ − 2κᵀ(Σb) + Σc` (see `Problem::band_run`).
fn stretch_energy(p0: &[f64], p1: &[f64], kap: &[f64]) -> f64 {
    let nf = kap.len();
    let kk = p0.len();
    let d = |k: usize| p1[k] - p0[k];
    let mut e = d(kk - 1);
    let mut t = 0;
    for a in 0..nf {
        for b in a..nf {
            let f = if a == b { 1.0 } else { 2.0 };
            e += f * kap[a] * kap[b] * d(t);
            t += 1;
        }
    }
    for a in 0..nf {
        e -= 2.0 * kap[a] * d(t + a);
    }
    e
}

/// Add a stretch's share of each face's suffix sum, `2((ΣA)κ − Σb)`, to `suf`.
fn stretch_grad(p0: &[f64], p1: &[f64], kap: &[f64], suf: &mut [f64]) {
    let nf = kap.len();
    let mut t = 0;
    for a in 0..nf {
        for b in a..nf {
            let dab = p1[t] - p0[t];
            suf[a] += 2.0 * dab * kap[b];
            if a != b {
                suf[b] += 2.0 * dab * kap[a];
            }
            t += 1;
        }
    }
    for a in 0..nf {
        suf[a] -= 2.0 * (p1[t + a] - p0[t + a]);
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

/// One raw cut piece recorded at setup, with its grid cell key and insertion sequence.
#[derive(Clone, Copy)]
struct InitEntry {
    row: u32,
    col_key: u32,
    seq: u32,
    piece: Piece,
}

/// Non-empty `(row, col_key)` bucket slice in [`InitialBuckets::pieces`].
/// `col_key == 0` denotes pieces left of the image (`px < 0`), while `col_key == x + 1`
/// denotes column `x`.
#[derive(Clone, Copy)]
struct CellSpan {
    col_key: u32,
    start: u32,
    end: u32,
}

/// Sparse `O(h + P)` piece index at starting positions, used once during [`setup_within`]
/// so band construction never allocates a `w * h` grid.
struct InitialBuckets {
    pieces: Vec<Piece>,
    spans: Vec<CellSpan>,
    row_spans: Vec<u32>,
}

/// Cut all edges at `pos` into per-row `InitEntry` records and return `(entries, row_counts)`.
fn collect_initial_entries(
    data: &ProblemData<'_>,
    pos: &[Point],
    cross: &mut Vec<(f64, Prov)>,
) -> (Vec<InitEntry>, Vec<u32>) {
    let (w, h) = (data.w, data.h);
    let mut raw = Vec::new();
    let mut row_counts = vec![0u32; h + 1];
    let mut seq = 0u32;
    for (k, e) in data.map.edges.iter().enumerate() {
        let ids = &data.vars.var[k];
        let n = ids.len();
        if n < 2 {
            continue;
        }
        let last = if e.closed { n } else { n - 1 };
        for i in 0..last {
            let (va, vb) = (ids[i], if i + 1 == n { ids[0] } else { ids[i + 1] });
            cut_segment(
                pos,
                va,
                vb,
                cross,
                |from, to, from_prov, to_prov, px, py| {
                    if py < 0.0 || py >= h as f64 || px >= w as f64 {
                        return;
                    }
                    let y = py as usize;
                    let col_key = if px < 0.0 { 0 } else { px as u32 + 1 };
                    row_counts[y + 1] += 1;
                    raw.push(InitEntry {
                        row: y as u32,
                        col_key,
                        seq,
                        piece: Piece {
                            edge: k as u32,
                            l: e.left,
                            r: e.right,
                            from,
                            to,
                            from_prov,
                            to_prov,
                        },
                    });
                    seq += 1;
                },
            );
        }
    }
    (raw, row_counts)
}

impl InitialBuckets {
    /// Group cut pieces at `pos` by `(row, col_key)` with reverse insertion order within
    /// each cell, allocating only `O(h + pieces)` memory.
    fn build(data: &ProblemData<'_>, pos: &[Point], cross: &mut Vec<(f64, Prov)>) -> Self {
        let h = data.h;
        let (raw, mut row_off) = collect_initial_entries(data, pos, cross);
        if raw.is_empty() {
            return Self {
                pieces: Vec::new(),
                spans: Vec::new(),
                row_spans: vec![0; h + 1],
            };
        }
        for i in 1..=h {
            row_off[i] += row_off[i - 1];
        }
        let mut cursor = row_off[..h].to_vec();
        let mut ordered = vec![raw[0]; raw.len()];
        for entry in raw {
            let y = entry.row as usize;
            let dst = cursor[y] as usize;
            cursor[y] += 1;
            ordered[dst] = entry;
        }
        let mut pieces = Vec::with_capacity(ordered.len());
        let mut spans = Vec::new();
        let mut row_spans = Vec::with_capacity(h + 1);
        for y in 0..h {
            row_spans.push(spans.len() as u32);
            let slice = &mut ordered[row_off[y] as usize..row_off[y + 1] as usize];
            slice
                .sort_unstable_by(|a, b| a.col_key.cmp(&b.col_key).then_with(|| b.seq.cmp(&a.seq)));
            let mut idx = 0;
            while idx < slice.len() {
                let col_key = slice[idx].col_key;
                let start = pieces.len() as u32;
                while idx < slice.len() && slice[idx].col_key == col_key {
                    pieces.push(slice[idx].piece);
                    idx += 1;
                }
                spans.push(CellSpan {
                    col_key,
                    start,
                    end: pieces.len() as u32,
                });
            }
        }
        row_spans.push(spans.len() as u32);
        Self {
            pieces,
            spans,
            row_spans,
        }
    }

    #[inline]
    fn row_spans(&self, y: usize) -> &[CellSpan] {
        let s = self.row_spans[y] as usize;
        let e = self.row_spans[y + 1] as usize;
        &self.spans[s..e]
    }

    #[inline]
    fn span_pieces(&self, sp: CellSpan) -> &[Piece] {
        &self.pieces[sp.start as usize..sp.end as usize]
    }
}

/// Merge every `REACH`-expanded pixel span affecting row `y` into sorted non-adjacent runs.
fn row_intervals(w: usize, h: usize, ib: &InitialBuckets, y: usize, ivs: &mut Vec<(u32, u32)>) {
    ivs.clear();
    if w == 0 || h == 0 {
        return;
    }
    let y0 = y.saturating_sub(REACH as usize);
    let y1 = (y + REACH as usize).min(h - 1);
    for yy in y0..=y1 {
        for &sp in ib.row_spans(yy) {
            let cx = sp.col_key as i64 - 1;
            let xa = (cx - REACH).max(0) as u32;
            let xb = (cx + REACH).min(w as i64 - 1) as u32;
            if xa <= xb {
                ivs.push((xa, xb));
            }
        }
    }
    if ivs.len() <= 1 {
        return;
    }
    ivs.sort_unstable();
    let mut out = 0usize;
    for i in 1..ivs.len() {
        let (a, b) = ivs[i];
        if a <= ivs[out].1.saturating_add(1) {
            ivs[out].1 = ivs[out].1.max(b);
        } else {
            out += 1;
            ivs[out] = (a, b);
        }
    }
    ivs.truncate(out + 1);
}

/// Adds `s` to face `f`'s entry of a small carry list.
fn bump(carry: &mut Vec<(u16, f64)>, f: u16, s: f64) {
    if let Some(c) = carry.iter_mut().find(|c| c.0 == f) {
        c.1 += s;
    } else {
        carry.push((f, s));
    }
}

/// The face on the far left of row `y` at the start: the outside when the frame crosses
/// the row, otherwise the face on the left of the leftmost boundary in it (a map without a
/// frame, as some tests build). `None` for a row no boundary crosses.
fn row_seed(ib: &InitialBuckets, y: usize) -> Option<u16> {
    let mut best: Option<(f64, u16)> = None;
    let consider = |pc: &Piece, best: &mut Option<(f64, u16)>| {
        let s = pc.to.y - pc.from.y;
        if s == 0.0 {
            return;
        }
        let xm = 0.5 * (pc.from.x + pc.to.x);
        // Walking down (s > 0) the left face is on +x, so the face towards −x is `r`.
        let west = if s > 0.0 { pc.r } else { pc.l };
        if best.is_none_or(|b| xm < b.0) {
            *best = Some((xm, west));
        }
    };
    for &sp in ib.row_spans(y) {
        if sp.col_key == 0 {
            for pc in ib.span_pieces(sp) {
                if pc.l == OUT || pc.r == OUT {
                    return Some(OUT);
                }
                consider(pc, &mut best);
            }
            continue;
        }
        if best.is_some() && sp.col_key > 1 {
            break;
        }
        for pc in ib.span_pieces(sp) {
            consider(pc, &mut best);
        }
        if best.is_some() {
            // Pieces further right cannot be further left than x − 1.
            break;
        }
    }
    best.map(|b| b.1)
}

/// The floor of the band-table budget, in bytes (see [`table_budget`]).
pub(super) const TABLE_BUDGET_FLOOR: u64 = 256 << 20;

/// Bytes per image pixel the band-table budget grows by above its floor (see
/// [`table_budget`]).
pub(super) const TABLE_BUDGET_PER_PIXEL: u64 = 32;

/// Most bytes the band's per-run tables may take for a `w x h` image:
/// `max(TABLE_BUDGET_FLOOR, TABLE_BUDGET_PER_PIXEL · w · h)`, i.e. 256 MiB up to about
/// 2900 x 2900 px and 32 bytes a pixel beyond. The tables are the colours (and opacities)
/// of every face of a run at every pixel of it, and the run's prefix sums (see
/// [`table_bytes`]).
///
/// # Why a budget
///
/// The tables grow as `Σ_runs len · nf²` for a run of `len` pixels holding pieces of `nf`
/// faces, and `nf` is bounded by nothing but the image. On art whose boundaries are dense
/// enough that the band covers whole rows, a run is a whole row and `nf` is every face the
/// row crosses: 1-px vertical stripes at 512 px made `nf = 513` and asked for a 265 GB
/// prefix table (the process aborted on a 34.7 GB allocation after 19.7 GB of working set),
/// a 512 px pixel checkerboard took 398 MB (`nf = 259`), a baked grey-and-white
/// "transparency" checkerboard behind an icon 116–711 MB, a 3.5x nearest-neighbour
/// upscale of a wordmark 497 MB (all measured 2026-10-02 by the r2-inputs research,
/// `bandstats.py`). Halftone screens, hatched or engraved logos and dense labyrinth
/// textures build bands of the same shape.
///
/// What the solve buys on such an image is small (on the stripes it reports no gain at
/// all: every pixel is a mixture of two faces whatever the boundary does), so when the
/// tables would exceed the budget the solve is skipped and the map keeps the boundary the
/// sub-pixel and junction refinements placed, exactly as when the solve finds nothing to gain.
///
/// # Why these numbers
///
/// It never binds on the art the tracer is judged on. Measured 2026-10-02 (`INKVEC_DIAG`,
/// `band ... table_bytes`, the largest solve per image): 2.8 MB on the 246-icon screen set
/// at 128 px, 5.7 MB on the same icons at 512 px, 2.0 MB on `held_a`, 5.9 MB on the
/// 51-image 512 px set, 22.2 MB on the seven opaque 2048 px inputs (the masthead, 14 bytes a
/// pixel) and 16.3 MB on the three transparent ones. On the 772 non-pathological images of
/// the r2-inputs stress set (clean, compressed, resampled, palette, glow, shadow, 4k and
/// 8k, tiny) the largest was 106 MB, a 4x bicubic upscale of a dense wordmark at 512 x 313
/// px, 2.4 times under the floor. The pathological class above starts at 116 MB and runs to
/// hundreds of gigabytes. The floor is 256 MiB, 11 times the gate's largest table, about
/// what a 2048 px trace already holds; the per-pixel term lets an uncapped 8192 px trace
/// (`--max-dim 0`) keep twice the masthead's 14 bytes a pixel.
///
/// Not from the literature: a resource bound on our own data structure. See also: the
/// narrow-band level set of D. Adalsteinsson, J. A. Sethian (1995), *A fast level set method
/// for propagating interfaces*, J. Comput. Phys. 118,
/// <https://doi.org/10.1006/jcph.1995.1098>, whose band is what grows here; the paper bounds
/// the band's width, not the number of regions meeting inside it.
pub(super) fn table_budget(w: usize, h: usize) -> u64 {
    TABLE_BUDGET_PER_PIXEL
        .saturating_mul((w as u64).saturating_mul(h as u64))
        .max(TABLE_BUDGET_FLOOR)
}

/// The bytes [`fill_colours`] and [`fill_prefix`] allocate for one run of `len` pixels and
/// `nf` faces: `24·nf·len` for the colours (three f64 per face per pixel), `8·nf·len` more for
/// the opacities when alpha is a channel (`alpha`), and `8·(len + 1)·kk` for the prefix sums,
/// with `kk = nf(nf + 1)/2 + nf + 1` sums per pixel (one per unordered face pair, one per
/// face against the target, one for the target against itself) and one leading row of
/// zeros. In u64, so the count itself cannot overflow on any image (`nf`, `len` < 2³²).
pub(super) fn table_bytes(len: u64, nf: u64, alpha: bool) -> u64 {
    let colour = (24 + if alpha { 8 } else { 0 }) * nf * len;
    let kk = nf * (nf + 1) / 2 + nf + 1;
    colour.saturating_add((len + 1).saturating_mul(kk).saturating_mul(8))
}

/// Build the band around the boundary at the start. `bucket_band` must have run on the
/// start. Finds the runs, each run's seed (by carrying along its row from the far left),
/// the faces that can appear in it (every face of a piece within reach of it), and those
/// faces' colours; weights start at 1 except for runs whose seed is not one clean face,
/// which are left out.
///
/// `None` when the band's tables would take more than `budget` bytes ([`table_bytes`],
/// summed over the runs as they are found, so building stops at the run that crosses the
/// budget and nothing of the size of the tables is ever allocated).
/// Pick the starting carry seed `(seed, ok)` left of run `[x0..=x1]` on a row whose far-left
/// face is `seed0`.
fn run_seed(x0: usize, seed0: Option<u16>, carry: &[(u16, f64)]) -> (u16, bool) {
    if x0 == 0 {
        return (seed0.unwrap_or(OUT), seed0.is_some());
    }
    let top = carry.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1));
    let pure = top.is_some_and(|t| {
        t.0 != OUT
            && (t.1 - 1.0).abs() < 1e-6
            && carry.iter().all(|c| c.0 == t.0 || c.1.abs() < 1e-6)
    });
    (top.map_or(OUT, |t| t.0), pure)
}

/// Build the band around the boundary at the start from compact row-sorted pieces.
///
/// `None` when the band's tables would take more than `budget` bytes ([`table_bytes`],
/// summed over the runs as they are found, so building stops at the run that crosses the
/// budget and nothing of the size of the tables is ever allocated).
fn build(data: &ProblemData<'_>, ib: &InitialBuckets, budget: u64) -> Option<Band> {
    let (w, h) = (data.w, data.h);
    let mut band = Band {
        runs: Vec::new(),
        row_runs: Vec::with_capacity(h + 1),
        all_run_ids: Vec::new(),
        num_vruns: 0,
        faces: Vec::new(),
        colour: Vec::new(),
        opacity: Vec::new(),
        weight: Vec::new(),
        alpha: Vec::new(),
        total_cells: 0,
        prefix: Vec::new(),
        run_const: Vec::new(),
    };
    let mut cstart = 0u32;
    let alpha = data.alpha.is_some();
    // Running total of `table_bytes` over the runs found so far, and the largest run.
    let (mut bytes, mut max_nf) = (0u64, 0usize);
    let mut ivs: Vec<(u32, u32)> = Vec::new();
    for y in 0..h {
        band.row_runs.push(band.runs.len() as u32);
        row_intervals(w, h, ib, y, &mut ivs);
        if ivs.is_empty() {
            continue;
        }
        let spans = ib.row_spans(y);
        let mut sp_i = 0usize;
        let seed0 = row_seed(ib, y);
        let mut carry: Vec<(u16, f64)> = vec![(seed0.unwrap_or(OUT), 1.0)];
        if spans.first().is_some_and(|s| s.col_key == 0) {
            carry_pieces(ib.span_pieces(spans[0]), &mut carry);
            sp_i = 1;
        }
        for &(x0u, x1u) in &ivs {
            let (x0, x1) = (x0u as usize, x1u as usize);
            // The seed: everything left of a run at column 0 is the row's far-left face
            // (the run takes the pieces left of the image itself); left of any other run is
            // an untouched pixel, all one face.
            let (seed, ok) = run_seed(x0, seed0, &carry);
            let fstart = band.faces.len();
            band.faces.push(seed);
            run_faces(w, h, ib, (y, x0, x1), &mut band.faces, fstart);
            let nf = band.faces.len() - fstart;
            max_nf = max_nf.max(nf);
            bytes = bytes.saturating_add(table_bytes((x1 - x0 + 1) as u64, nf as u64, alpha));
            if bytes > budget {
                crate::diag::saturated(
                    "bopt",
                    "band_table_bytes",
                    bytes as f64,
                    budget as f64,
                    crate::diag::Stop::Cap,
                );
                crate::diag!(
                    "bopt",
                    "band over budget at row={y} of {h} max_nf={max_nf}: solve skipped"
                );
                return None;
            }
            // Carry across the run for the next seed.
            if x0 != 0 {
                carry = vec![(seed, 1.0)];
            }
            while sp_i < spans.len() && spans[sp_i].col_key <= x1u + 1 {
                if spans[sp_i].col_key > x0u {
                    carry_pieces(ib.span_pieces(spans[sp_i]), &mut carry);
                }
                sp_i += 1;
            }
            let vbucket = if x0 == 0 {
                let vb = band.num_vruns as u32;
                band.num_vruns += 1;
                vb
            } else {
                u32::MAX
            };
            band.runs.push(Run {
                y: y as u32,
                x0: x0u,
                x1: x1u,
                first: band.total_cells as u32,
                fstart: fstart as u32,
                nf: nf as u32,
                seed: 0,
                cstart,
                pstart: 0,
                vbucket,
            });
            band.total_cells += x1 - x0 + 1;
            cstart += ((x1 - x0 + 1) * nf) as u32;
            band.weight
                .extend(std::iter::repeat_n(if ok { 1.0 } else { 0.0 }, x1 - x0 + 1));
        }
    }
    band.row_runs.push(band.runs.len() as u32);
    band.all_run_ids = (0..band.runs.len() as u32).collect();
    band.alpha = vec![false; band.total_cells];
    crate::diag!(
        "bopt",
        "band runs={} cells={} max_nf={max_nf} table_bytes={bytes}",
        band.runs.len(),
        band.total_cells
    );
    Some(band)
}

/// Add the heights of one bucket's pieces to a carry.
fn carry_pieces(pieces: &[Piece], carry: &mut Vec<(u16, f64)>) {
    for pc in pieces {
        let s = pc.to.y - pc.from.y;
        bump(carry, pc.l, s);
        bump(carry, pc.r, -s);
    }
}

/// Append to `faces[fstart..]` every face of a piece within `REACH` of the run
/// `x0..=x1` of row `y` (with the pieces left of the image for a run at column 0).
fn run_faces(
    w: usize,
    h: usize,
    ib: &InitialBuckets,
    (y, x0, x1): (usize, usize, usize),
    faces: &mut Vec<u16>,
    fstart: usize,
) {
    let k_lo = if x0 == 0 {
        0
    } else {
        (x0 as i64 - REACH).max(0) as u32 + 1
    };
    let k_hi = (x1 as i64 + REACH).min(w as i64 - 1) as u32 + 1;
    let y0 = y.saturating_sub(REACH as usize);
    let y1 = (y + REACH as usize).min(h - 1);
    for yy in y0..=y1 {
        let spans = ib.row_spans(yy);
        let start = spans.partition_point(|s| s.col_key < k_lo);
        for &sp in &spans[start..] {
            if sp.col_key > k_hi {
                break;
            }
            for pc in ib.span_pieces(sp) {
                for f in [pc.l, pc.r] {
                    if !faces[fstart..].contains(&f) {
                        faces.push(f);
                    }
                }
            }
        }
    }
}

/// Fill the band's colour (and opacity) tables: every face of every run at every pixel of
/// it, evaluated once for the whole solve.
fn fill_colours(data: &ProblemData<'_>, band: &mut Band) {
    let evals: Vec<_> = data.face.iter().map(|m| m.eval()).collect();
    let w = data.w;
    band.colour = Vec::with_capacity(
        band.runs
            .iter()
            .map(|r| r.nf as usize * (r.x1 - r.x0 + 1) as usize)
            .sum(),
    );
    let alpha = data.alpha;
    for run in &band.runs {
        let faces = &band.faces[run.fstart as usize..(run.fstart + run.nf) as usize];
        for x in run.x0..=run.x1 {
            let cell = run.y as usize * w + x as usize;
            for &f in faces {
                let c = if f == OUT {
                    data.rgb[cell]
                } else {
                    evals[f as usize].color_at(x as f64, run.y as f64)
                };
                band.colour.push([c[0] as f64, c[1] as f64, c[2] as f64]);
                if let Some((img_a, fa)) = alpha {
                    band.opacity.push(if f == OUT {
                        img_a[cell] as f64
                    } else {
                        fa.get(f as usize).copied().unwrap_or(1.0) as f64
                    });
                }
            }
        }
    }
}

/// Fill each run's prefix sums (see [`Band::prefix`]), once the weights and the alpha
/// channels are fixed.
fn fill_prefix(data: &ProblemData<'_>, band: &mut Band) {
    let w = data.w;
    let alpha_img = data.alpha.map(|(a, _)| a);
    let mut out: Vec<f64> = Vec::new();
    let mut runs = std::mem::take(&mut band.runs);
    for run in runs.iter_mut() {
        let nf = run.nf as usize;
        let kk = nf * (nf + 1) / 2 + nf + 1;
        run.pstart = out.len() as u32;
        let len = (run.x1 - run.x0 + 1) as usize;
        let mut acc = vec![0.0; kk];
        out.extend_from_slice(&acc);
        for i in 0..len {
            let bi = run.first as usize + i;
            let cell = run.y as usize * w + run.x0 as usize + i;
            let wgt = band.weight[bi];
            let col = &band.colour[run.cstart as usize + i * nf..][..nf];
            let t = data.rgb[cell];
            let t = [t[0] as f64, t[1] as f64, t[2] as f64];
            let alpha = band.alpha[bi] && alpha_img.is_some();
            let op: &[f64] = if alpha {
                &band.opacity[run.cstart as usize + i * nf..][..nf]
            } else {
                &[]
            };
            let ta = alpha_img.map_or(0.0, |a| a[cell] as f64);
            let mut k = 0;
            for a in 0..nf {
                for b in a..nf {
                    let mut v =
                        col[a][0] * col[b][0] + col[a][1] * col[b][1] + col[a][2] * col[b][2];
                    if alpha {
                        v += op[a] * op[b];
                    }
                    acc[k] += wgt * v;
                    k += 1;
                }
            }
            for a in 0..nf {
                let mut v = col[a][0] * t[0] + col[a][1] * t[1] + col[a][2] * t[2];
                if alpha {
                    v += op[a] * ta;
                }
                acc[k + a] += wgt * v;
            }
            let mut v = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
            if alpha {
                v += ta * ta;
            }
            acc[kk - 1] += wgt * v;
            out.extend_from_slice(&acc);
        }
    }
    band.runs = runs;
    band.prefix = out;
}

/// Hold the image frame where it is.
///
/// The frame edges (the ones with the outside on one side) lie on the lines `x = −½`,
/// `x = w − ½`, `y = −½`, `y = h − ½`. Their points, and the junction nodes they share with
/// interior boundaries, keep the coordinate that puts them on that line (snapped exactly
/// onto it, from within 1e-3 px) and move only along it: the frame is the edge of the
/// image, not something the image measures. Not from the literature: a boundary
/// condition, needed here because the accumulation starts from the outside at `x = −½`.
pub(super) fn pin_frame(map: &super::PlanarMap, vars: &mut super::Vars) {
    let (w, h) = (map.width as f64, map.height as f64);
    let near = |v: f64, line: f64| (v - line).abs() < 1e-3;
    for (k, e) in map.edges.iter().enumerate() {
        if e.left != OUT && e.right != OUT {
            continue;
        }
        for &v in &vars.var[k] {
            let p = &mut vars.start[v as usize];
            for line in [-0.5, w - 0.5] {
                if near(p.x, line) {
                    p.x = line;
                    vars.pin[v as usize] |= 1;
                }
            }
            for line in [-0.5, h - 0.5] {
                if near(p.y, line) {
                    p.y = line;
                    vars.pin[v as usize] |= 2;
                }
            }
        }
    }
}

/// Whether both faces of `e` have a fill model (the frame's outside has none).
fn modelled(data: &ProblemData<'_>, e: &crate::planar::Edge) -> bool {
    (e.left as usize) < data.face.len() && (e.right as usize) < data.face.len()
}

/// Where alpha is a fourth channel: every boundary that can reach the pixel separates
/// faces the colour over white cannot tell apart but their opacities can (the rule of the
/// per-pixel term: white paint on the clear ground, the bands of one fade).
fn alpha_channels(data: &ProblemData<'_>, ib: &InitialBuckets, band: &mut Band) {
    let Some((_, fa)) = data.alpha else {
        return;
    };
    let (w, h) = (data.w, data.h);
    let op = |f: u16| fa.get(f as usize).copied().unwrap_or(1.0);
    let evals: Vec<_> = data.face.iter().map(|m| m.eval()).collect();
    // Per band pixel: bit 0 an edge within reach separates colours, bit 1 one separates
    // only opacities. Each boundary is judged at the pixel holding its piece.
    let mut flags = vec![0u8; band.total_cells];
    for y in 0..h {
        for &sp in ib.row_spans(y) {
            if sp.col_key == 0 {
                continue;
            }
            let cx = sp.col_key as usize - 1;
            let (mut high, mut low) = (false, false);
            for pc in ib.span_pieces(sp) {
                let e = &data.map.edges[pc.edge as usize];
                if modelled(data, e) {
                    let (px, py) = (cx as f64, y as f64);
                    let cl = evals[e.left as usize].color_at(px, py);
                    let cr = evals[e.right as usize].color_at(px, py);
                    let c = (0..3).map(|k| (cl[k] - cr[k]).abs()).fold(0.0f32, f32::max);
                    if c >= super::MIN_CONTRAST {
                        high = true;
                    } else if (op(e.left) - op(e.right)).abs() >= super::MIN_CONTRAST {
                        low = true;
                    }
                }
            }
            let bits = (high as u8) | ((low as u8) << 1);
            if bits == 0 {
                continue;
            }
            let x_lo = cx.saturating_sub(REACH as usize) as u32;
            let x_hi = (cx + REACH as usize).min(w - 1) as u32;
            let yy0 = y.saturating_sub(REACH as usize);
            let yy1 = (y + REACH as usize).min(h - 1);
            for yy in yy0..=yy1 {
                for run in band.runs_on_row(yy) {
                    if run.x1 < x_lo {
                        continue;
                    }
                    if run.x0 > x_hi {
                        break;
                    }
                    let xa = run.x0.max(x_lo);
                    let xb = run.x1.min(x_hi);
                    for x in xa..=xb {
                        flags[(run.first + (x - run.x0)) as usize] |= bits;
                    }
                }
            }
        }
    }
    for (a, f) in band.alpha.iter_mut().zip(&flags) {
        *a = *f == 2;
    }
}

/// Build the band at the start positions and fix everything about it for the solve: the
/// weights (zero only for runs whose seed is uncertain), where alpha is a channel, and the normalisation
/// (`band_norm`: the starting residual of the pixels the boundary cuts, and of the rest).
///
/// Returns false, with nothing set up, when the band's tables would exceed
/// [`table_budget`]; the caller then skips the solve.
pub(super) fn setup(prob: &mut Problem) -> bool {
    let budget = table_budget(prob.data.w, prob.data.h);
    setup_within(prob, budget)
}

/// [`setup`] with the table budget given, so the tests can make it bind on a small map.
pub(super) fn setup_within(prob: &mut Problem, budget: u64) -> bool {
    let ib = InitialBuckets::build(&prob.data, &prob.data.vars.start, &mut prob.eval.cross);
    let Some(mut band) = build(&prob.data, &ib, budget) else {
        return false;
    };
    fill_colours(&prob.data, &mut band);
    // Every band pixel counts, including the ones holding pieces of two or more boundaries
    // at the start (a junction, or both sides of a stroke too thin to have an interior).
    // Those used to be left out (weight zero for the whole solve): their colour is a
    // three-way mixture the fills are least reliable at, and on a thin stroke the two sides
    // compete for one pixel's evidence (the sawtooth of the module docs of
    // `boundary_opt`). With the solver of the time that measured better, objective 0.3713
    // against 0.3908 on the screen set. Under the converged solve it no longer does: it took
    // the only evidence a two-pixel stroke has away from both of its sides (simple-icons
    // `luanti`'s strokes are about two pixels wide, so nearly every stroke pixel had weight
    // zero). Re-measured 2026-10-03 on the 246-icon screen set against v0.2.5 (128
    // iterations, local fold guard): dE00 −4.37 % keeping them against −4.35 % leaving them
    // out at 512 px, −8.40 % against −7.58 % at 128 px; the r2-fidelity research measured
    // −1.6 % on the screen set and −3.4 % on `held_a` at 128 px for keeping them alone.
    alpha_channels(&prob.data, &ib, &mut band);
    fill_prefix(&prob.data, &mut band);
    // The starting residual, split into the pixels the boundary cuts (what the prior
    // weights are scaled to, as before) and the rest, per run.
    let start = &prob.data.vars.start;
    prob.eval.bucket_band_all(&prob.data, &band, start);
    let _ = prob.eval.band_data_all(&prob.data, &band, start, None);
    let bs = &prob.eval.bscratch;
    let cut: f64 = bs.run_cut.iter().sum();
    band.run_const = bs
        .run_e
        .iter()
        .zip(&bs.run_cut)
        .map(|(e, c)| e - c)
        .collect();
    let rest: f64 = band.run_const.iter().sum();
    prob.data.band_norm = (cut, rest);
    prob.data.band = Some(band);
    true
}

#[inline]
fn uf_find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        p[x as usize] = p[p[x as usize] as usize];
        x = p[x as usize];
    }
    x
}

#[inline]
fn uf_union(p: &mut [u32], a: u32, b: u32) {
    let (ra, rb) = (uf_find(p, a), uf_find(p, b));
    if ra != rb {
        p[ra.max(rb) as usize] = ra.min(rb);
    }
}

/// Union each band run with every edge holding a piece within `REACH` of it, using the
/// already-populated whole-band CSR buckets.
fn union_band_reach(
    data: &ProblemData<'_>,
    band: &Band,
    buckets: &PieceBuckets,
    parent: &mut [u32],
) {
    let ne = data.map.edges.len();
    let (w, h) = (data.w, data.h);
    for (r, run) in band.runs.iter().enumerate() {
        let node = (ne + r) as u32;
        let x_lo = run.x0.saturating_sub(REACH as u32);
        let x_hi = (run.x1 + REACH as u32).min(w as u32 - 1);
        let y0 = (run.y as usize).saturating_sub(REACH as usize);
        let y1 = (run.y as usize + REACH as usize).min(h - 1);
        for yy in y0..=y1 {
            if run.x0 == 0 {
                if let Some(r_yy) = band.vrun_at(yy) {
                    let vb = band.runs[r_yy as usize].vbucket as usize;
                    let s = buckets.offsets[vb] as usize;
                    let e = buckets.offsets[vb + 1] as usize;
                    for pc in &buckets.pieces[s..e] {
                        uf_union(parent, node, pc.edge);
                    }
                }
            }
            for run2 in band.runs_on_row(yy) {
                if run2.x1 < x_lo {
                    continue;
                }
                if run2.x0 > x_hi {
                    break;
                }
                let xa = run2.x0.max(x_lo);
                let xb = run2.x1.min(x_hi);
                let b0 = band.num_vruns + run2.first as usize + (xa - run2.x0) as usize;
                let b1 = band.num_vruns + run2.first as usize + (xb - run2.x0) as usize;
                let p0 = buckets.offsets[b0] as usize;
                let p1 = buckets.offsets[b1 + 1] as usize;
                for pc in &buckets.pieces[p0..p1] {
                    uf_union(parent, node, pc.edge);
                }
            }
        }
    }
}

/// Populate per-component local strip offsets and the read-only global-run-to-component
/// lookup table.
fn build_comp_index(
    data: &ProblemData<'_>,
    band: &Band,
    parts: &mut [super::lbfgs::Active],
) -> CompIndex {
    let nr = band.runs.len();
    let mut index = CompIndex {
        run_owner: vec![u32::MAX; nr],
        run_local_first: vec![0; nr],
        run_local_vbucket: vec![u32::MAX; nr],
    };
    let mut g2l = vec![u32::MAX; data.vars.start.len()];
    for (ci, part) in parts.iter_mut().enumerate() {
        part.id = ci as u32;
        for (lv, &gv) in part.vars.iter().enumerate() {
            g2l[gv as usize] = lv as u32;
        }
        part.edge_var_off.push(0);
        for &k in &part.edges {
            for &gv in &data.vars.var[k as usize] {
                part.edge_vars.push(g2l[gv as usize]);
            }
            part.edge_var_off.push(part.edge_vars.len() as u32);
        }
        for &r in &part.runs {
            let ru = r as usize;
            let run = &band.runs[ru];
            index.run_owner[ru] = ci as u32;
            index.run_local_first[ru] = part.total_cells as u32;
            part.total_cells += (run.x1 - run.x0 + 1) as usize;
            if run.x0 == 0 {
                index.run_local_vbucket[ru] = part.num_vruns as u32;
                part.num_vruns += 1;
            }
        }
    }
    index
}

/// The problem's independent parts, at the start (`bucket_band_all` must have run there).
///
/// Two boundaries are in one part when they share an unknown (a junction) or when pieces of
/// both lie within reach of one run of the band (a piece can only ever land in a run it
/// was within a pixel of at the start, see `lookup_band_cell`). The energy is then the sum of
/// the parts' energies exactly. Parts without a run (the frame's top, right and bottom,
/// which no pixel reads) have nothing to solve and are left out. Ordered by their first
/// boundary, so the result does not depend on hashing.
pub(super) fn components_from_buckets(
    data: &ProblemData<'_>,
    eval: &super::EvalScratch,
) -> (Vec<super::lbfgs::Active>, CompIndex) {
    let band = data.band.as_ref().expect("band mode");
    let ne = data.map.edges.len();
    let nr = band.runs.len();
    let mut parent: Vec<u32> = (0..(ne + nr) as u32).collect();
    // Junctions.
    let mut first_edge: Vec<u32> = vec![u32::MAX; data.vars.start.len()];
    for (k, ids) in data.vars.var.iter().enumerate() {
        for &v in ids {
            let f = &mut first_edge[v as usize];
            if *f == u32::MAX {
                *f = k as u32;
            } else {
                uf_union(&mut parent, *f, k as u32);
            }
        }
    }
    union_band_reach(data, band, &eval.buckets, &mut parent);
    let mut group: Vec<u32> = vec![u32::MAX; ne + nr];
    let mut parts: Vec<super::lbfgs::Active> = Vec::new();
    for k in 0..ne {
        let root = uf_find(&mut parent, k as u32) as usize;
        if group[root] == u32::MAX {
            group[root] = parts.len() as u32;
            parts.push(super::lbfgs::Active::default());
        }
        parts[group[root] as usize].edges.push(k as u32);
    }
    for r in 0..nr {
        let root = uf_find(&mut parent, (ne + r) as u32) as usize;
        if group[root] == u32::MAX {
            continue;
        }
        parts[group[root] as usize].runs.push(r as u32);
    }
    let mut seen = vec![false; data.vars.start.len()];
    for part in parts.iter_mut() {
        for &k in &part.edges {
            for &v in &data.vars.var[k as usize] {
                if !seen[v as usize] {
                    seen[v as usize] = true;
                    part.vars.push(v);
                }
            }
        }
    }
    parts.retain(|p| !p.runs.is_empty());
    let index = build_comp_index(data, band, &mut parts);
    (parts, index)
}

#[cfg(test)]
#[path = "band_tests.rs"]
mod tests;
