//! Building the band: its runs, the faces of each, and the tables the data term is summed
//! from.

use super::*;
use crate::gradient::eval::FillEval;
use std::ops::Range;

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

/// The cut pixels at the start, row by row.
struct Cut<'a> {
    prob: &'a Problem<'a>,
    /// Where each row's begin in `Problem::touched`.
    row: Vec<usize>,
}

impl<'a> Cut<'a> {
    fn new(prob: &'a Problem) -> Cut<'a> {
        let mut row = vec![0; prob.h + 1];
        for &cell in &prob.touched {
            row[cell / prob.w + 1] += 1;
        }
        for y in 0..prob.h {
            row[y + 1] += row[y];
        }
        Cut { prob, row }
    }

    /// The indices into `Problem::touched` of row `y`'s cut pixels in columns `xs`.
    fn within(&self, y: usize, xs: Range<usize>) -> Range<usize> {
        let (from, first) = (self.row[y], y * self.prob.w);
        let row = &self.prob.touched[from..self.row[y + 1]];
        let at = |x: usize| from + row.partition_point(|&c| c < first + x);
        at(xs.start)..at(xs.end)
    }

    /// The rows within `REACH` of row `y`.
    fn rows(&self, y: usize) -> Range<usize> {
        y.saturating_sub(REACH as usize)..(y + REACH as usize + 1).min(self.prob.h)
    }

    /// The runs of row `y`, first and last pixel: every pixel within `REACH` of a cut one (a
    /// piece left of the image counts as holding column −1 of its row).
    fn runs(&self, y: usize, out: &mut Vec<(usize, usize)>) {
        let w = self.prob.w;
        let mut left: [Range<usize>; 3] = Default::default();
        for (l, yy) in left.iter_mut().zip(self.rows(y)) {
            *l = self.row[yy]..self.row[yy + 1];
        }
        out.clear();
        if self.rows(y).any(|yy| self.prob.vhead[yy] >= 0) {
            out.push((0, 0));
        }
        // The three rows' cut pixels, by column.
        loop {
            let mut next: Option<(usize, usize)> = None;
            for (i, l) in left.iter().enumerate().filter(|(_, l)| !l.is_empty()) {
                let x = self.prob.touched[l.start] % w;
                if next.is_none_or(|n| x < n.0) {
                    next = Some((x, i));
                }
            }
            let Some((x, i)) = next else { break };
            left[i].start += 1;
            let (a, b) = (
                x.saturating_sub(REACH as usize),
                (x + REACH as usize).min(w - 1),
            );
            match out.last_mut() {
                Some(r) if a <= r.1 + 1 => r.1 = r.1.max(b),
                _ => out.push((a, b)),
            }
        }
    }

    /// The pieces of a list, from `id` on.
    fn list(&self, mut id: i32) -> impl Iterator<Item = &'a Piece> + 'a {
        let pieces = &self.prob.pieces;
        std::iter::from_fn(move || {
            let pc = pieces.get(usize::try_from(id).ok()?)?;
            id = pc.next;
            Some(pc)
        })
    }

    /// The face on the far left of row `y` at the start: the outside when the frame crosses
    /// the row, otherwise the face on the left of the leftmost boundary in it (a map without a
    /// frame, as some tests build). `None` for a row no boundary crosses.
    fn seed(&self, y: usize) -> Option<u16> {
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
        for pc in self.list(self.prob.vhead[y]) {
            if pc.l == OUT || pc.r == OUT {
                return Some(OUT);
            }
            consider(pc, &mut best);
        }
        for i in self.row[y]..self.row[y + 1] {
            self.list(self.prob.head[self.prob.touched[i]])
                .for_each(|pc| consider(pc, &mut best));
            if best.is_some() {
                // Pieces further right cannot be further left than x − 1.
                break;
            }
        }
        best.map(|b| b.1)
    }

    /// Add the heights of the pieces of one list (from `id` on) to a carry.
    fn carry(&self, id: i32, carry: &mut Vec<(u16, f64)>) {
        for pc in self.list(id) {
            let s = pc.to.y - pc.from.y;
            for (f, s) in [(pc.l, s), (pc.r, -s)] {
                match carry.iter_mut().find(|c| c.0 == f) {
                    Some(c) => c.1 += s,
                    None => carry.push((f, s)),
                }
            }
        }
    }

    /// Append to `faces[from..]` every face of a piece within `REACH` of the run `x0..=x1` of
    /// row `y` (with the pieces left of the image for a run at column 0).
    fn faces(&self, y: usize, (x0, x1): (usize, usize), faces: &mut Vec<u16>, from: usize) {
        let mut add = |pc: &Piece| {
            for f in [pc.l, pc.r] {
                if !faces[from..].contains(&f) {
                    faces.push(f);
                }
            }
        };
        for yy in self.rows(y) {
            if x0 == 0 {
                self.list(self.prob.vhead[yy]).for_each(&mut add);
            }
            let xs = x0.saturating_sub(REACH as usize)..x1 + REACH as usize + 1;
            for i in self.within(yy, xs) {
                self.list(self.prob.head[self.prob.touched[i]])
                    .for_each(&mut add);
            }
        }
    }
}

/// Where alpha is a fourth channel: every boundary that can reach the pixel separates
/// faces the colour over white cannot tell apart but their opacities can (the rule of the
/// per-pixel term: white paint on the clear ground, the bands of one fade).
///
/// Per cut pixel, bit 0 an edge in it separates colours, bit 1 one separates only
/// opacities; a band pixel has alpha when the bits within `REACH` of it are 2.
fn contrast(cut: &Cut, evals: &[FillEval], opacity: &[f32], cell: usize) -> u8 {
    let prob = cut.prob;
    let op = |f: u16| opacity.get(f as usize).copied().unwrap_or(1.0);
    let (px, py) = ((cell % prob.w) as f64, (cell / prob.w) as f64);
    let mut bits = 0;
    for pc in cut.list(prob.head[cell]) {
        // The frame's outside has no fill model.
        let of = |f: u16| evals.get(f as usize).map(|e| e.color_at(px, py));
        let (Some(cl), Some(cr)) = (of(pc.l), of(pc.r)) else {
            continue;
        };
        let c = (0..3).map(|k| (cl[k] - cr[k]).abs()).fold(0.0f32, f32::max);
        if c >= super::super::MIN_CONTRAST {
            bits |= 1;
        } else if (op(pc.l) - op(pc.r)).abs() >= super::super::MIN_CONTRAST {
            bits |= 2;
        }
    }
    bits
}

/// The band around the boundary at the start, without its prefix sums, and the bytes its
/// tables take; the bytes alone once they are more than `budget`.
///
/// Finds the runs, each run's seed (by carrying along its row from the far left), the faces
/// that can appear in it (every face of a piece within reach of it), and those faces' colours.
/// The weights are 1 except for runs whose seed is not one clean face, which are left out.
///
/// Every band pixel counts, including the ones holding pieces of two or more boundaries
/// at the start (a junction, or both sides of a stroke too thin to have an interior).
/// Those used to be left out (weight zero for the whole solve): their colour is a
/// three-way mixture the fills are least reliable at, and on a thin stroke the two sides
/// compete for one pixel's evidence (the sawtooth of the module docs of
/// `boundary_opt`). With the solver of the time that measured better, objective 0.3713
/// against 0.3908 on the screen set. Under the converged solve it no longer does: it took
/// the only evidence a two-pixel stroke has away from both of its sides (simple-icons
/// `luanti`'s strokes are about two pixels wide, so nearly every stroke pixel had weight
/// zero). Re-measured 2026-10-03 on the 246-icon screen set against v0.2.5 (128
/// iterations, local fold guard): dE00 −4.37 % keeping them against −4.35 % leaving them
/// out at 512 px, −8.40 % against −7.58 % at 128 px; the r2-fidelity research measured
/// −1.6 % on the screen set and −3.4 % on `held_a` at 128 px for keeping them alone.
fn tables(prob: &Problem, budget: u64) -> Result<(Band, u64), u64> {
    let w = prob.w;
    let cut = Cut::new(prob);
    let evals: Vec<FillEval> = prob.face.iter().map(|m| m.eval()).collect();
    let mut out = Band {
        runs: Vec::new(),
        faces: Vec::new(),
        colour: Vec::new(),
        opacity: Vec::new(),
        weight: Vec::new(),
        alpha: Vec::new(),
        total_cells: 0,
        inb: vec![false; w * prob.h],
        prefix: Vec::new(),
    };
    let mut bytes = 0u64;
    // The bits of the cut pixels (see `contrast`).
    let bits: Vec<u8> = prob.alpha.map_or(Vec::new(), |(_, opacity)| {
        let cells = prob.touched.iter();
        cells.map(|&c| contrast(&cut, &evals, opacity, c)).collect()
    });
    let mut carry: Vec<(u16, f64)> = Vec::new();
    let mut spans = Vec::new();
    for y in 0..prob.h {
        cut.runs(y, &mut spans);
        if spans.is_empty() {
            continue;
        }
        let seed0 = cut.seed(y);
        carry.clear();
        carry.push((seed0.unwrap_or(OUT), 1.0));
        cut.carry(prob.vhead[y], &mut carry);
        for &(x0, x1) in &spans {
            // The seed: everything left of a run at column 0 is the row's far-left face
            // (the run takes the pieces left of the image itself); left of any other run is
            // an untouched pixel, all one face.
            let (seed, ok) = if x0 == 0 {
                (seed0.unwrap_or(OUT), seed0.is_some())
            } else {
                let top = carry.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1));
                let pure = top.is_some_and(|t| {
                    t.0 != OUT
                        && (t.1 - 1.0).abs() < 1e-6
                        && carry.iter().all(|c| c.0 == t.0 || c.1.abs() < 1e-6)
                });
                (top.map_or(OUT, |t| t.0), pure)
            };
            let fstart = out.faces.len();
            out.faces.push(seed);
            cut.faces(y, (x0, x1), &mut out.faces, fstart);
            let nf = out.faces.len() - fstart;
            let len = x1 - x0 + 1;
            let more = table_bytes(len as u64, nf as u64, prob.alpha.is_some());
            bytes = bytes.saturating_add(more);
            if bytes > budget {
                return Err(bytes);
            }
            out.inb[y * w + x0..=y * w + x1].fill(true);
            // Carry across the run for the next seed.
            if x0 != 0 {
                carry.clear();
                carry.push((seed, 1.0));
            }
            for i in cut.within(y, x0..x1 + 1) {
                cut.carry(prob.head[prob.touched[i]], &mut carry);
            }
            out.runs.push(Run {
                y: y as u32,
                x0: x0 as u32,
                x1: x1 as u32,
                first: out.weight.len() as u32,
                fstart: fstart as u32,
                nf: nf as u32,
                seed: 0,
                cstart: out.colour.len() as u32,
                pstart: u32::MAX,
            });
            let cells = out.weight.len() + len;
            out.weight.resize(cells, if ok { 1.0 } else { 0.0 });
            fill_colours(&cut, (&evals, &bits), (y, x0, x1), fstart, &mut out);
        }
    }
    out.total_cells = out.weight.len();
    Ok((out, bytes))
}

/// Append the colours of the faces `faces[fstart..]` at every pixel of the run `x0..=x1` of
/// row `y`, their opacities where alpha is a channel, and which pixels compare it (by the
/// `bits` of the cut pixels within reach, see [`contrast`]). Evaluated once for the whole
/// solve.
fn fill_colours(
    cut: &Cut,
    (evals, bits): (&[FillEval], &[u8]),
    (y, x0, x1): (usize, usize, usize),
    fstart: usize,
    out: &mut Band,
) {
    let prob = cut.prob;
    let (w, len) = (prob.w, x1 - x0 + 1);
    let faces = &out.faces[fstart..];
    for x in x0..=x1 {
        for &f in faces {
            let c = if f == OUT {
                prob.rgb[y * w + x]
            } else {
                evals[f as usize].color_at(x as f64, y as f64)
            };
            out.colour.push(c.map(f64::from));
        }
    }
    let from = out.alpha.len();
    out.alpha.resize(from + len, false);
    let Some((image, opacity)) = prob.alpha else {
        return;
    };
    for x in x0..=x1 {
        out.opacity.extend(faces.iter().map(|&f| match f {
            OUT => image[y * w + x] as f64,
            f => opacity.get(f as usize).copied().unwrap_or(1.0) as f64,
        }));
    }
    let reach = REACH as usize;
    let mut near = vec![0u8; len];
    for yy in cut.rows(y) {
        for i in cut.within(yy, x0.saturating_sub(reach)..x1 + reach + 1) {
            let x = prob.touched[i] % w;
            let a = x.saturating_sub(reach).max(x0);
            for f in &mut near[a - x0..(x + reach + 1 - x0).min(len)] {
                *f |= bits[i];
            }
        }
    }
    for (a, f) in out.alpha[from..].iter_mut().zip(near) {
        *a = f == 2;
    }
}

/// Build the band around the boundary at the start: everything but its prefix sums, which
/// [`fill_prefix`] adds where they are wanted. Leaves the pieces of the start in place.
///
/// Returns false, with nothing set up, when the tables would take more than `budget` bytes
/// ([`table_bytes`], summed over the runs as they are found, so building stops at the run
/// that crosses the budget and nothing much larger is ever allocated).
fn build(prob: &mut Problem, budget: u64) -> bool {
    prob.band = None;
    let start = prob.vars.start.clone();
    prob.bucket_band(&start);
    let (band, bytes) = match tables(prob, budget) {
        Ok(built) => built,
        Err(bytes) => {
            let stop = crate::diag::Stop::Cap;
            crate::diag::saturated(
                "bopt",
                "band_table_bytes",
                bytes as f64,
                budget as f64,
                stop,
            );
            crate::diag!(
                "bopt",
                "band over its budget of {budget} bytes: solve skipped"
            );
            return false;
        }
    };
    crate::diag!(
        "bopt",
        "band runs={} cells={} max_nf={} table_bytes={bytes}",
        band.runs.len(),
        band.total_cells,
        band.runs.iter().map(|r| r.nf).max().unwrap_or(0)
    );
    prob.band = Some(band);
    true
}

/// Fill the prefix sums of `runs` (see [`Band::prefix`]): the ones a data term will be
/// summed over. Any other run has none, and summing it panics.
pub(in crate::boundary_opt) fn fill_prefix(prob: &mut Problem, runs: impl Iterator<Item = u32>) {
    let Some(mut band) = prob.band.take() else {
        return;
    };
    let from = band.prefix.len();
    let mut total = from;
    let mut todo: Vec<Run> = Vec::new();
    for r in runs {
        let run = &mut band.runs[r as usize];
        if run.pstart == u32::MAX {
            run.pstart = total as u32;
            total += sums(run);
            todo.push(*run);
        }
    }
    let mut prefix = std::mem::take(&mut band.prefix);
    prefix.resize(total, 0.0);
    prefix_of(prob, &band, &todo, &mut prefix[from..]);
    band.prefix = prefix;
    prob.band = Some(band);
}

/// How many prefix sums a run has.
fn sums(run: &Run) -> usize {
    let nf = run.nf as usize;
    ((run.x1 - run.x0) as usize + 2) * (nf * (nf + 1) / 2 + nf + 1)
}

/// The prefix sums of `runs`, one run after another, into `out` (zeros).
fn prefix_of(prob: &Problem, band: &Band, runs: &[Run], mut out: &mut [f64]) {
    let image = prob.alpha.map(|(a, _)| a);
    for run in runs {
        let nf = run.nf as usize;
        let kk = nf * (nf + 1) / 2 + nf + 1;
        let (own, rest) = std::mem::take(&mut out).split_at_mut(sums(run));
        out = rest;
        for i in 0..(run.x1 - run.x0 + 1) as usize {
            let bi = run.first as usize + i;
            let cell = run.y as usize * prob.w + run.x0 as usize + i;
            let wgt = band.weight[bi];
            let col = &band.colour[run.cstart as usize + i * nf..][..nf];
            let t = prob.rgb[cell].map(f64::from);
            let alpha = image.filter(|_| band.alpha[bi]).map(|a| f64::from(a[cell]));
            let op: &[f64] = match alpha {
                Some(_) => &band.opacity[run.cstart as usize + i * nf..][..nf],
                None => &[],
            };
            let (before, after) = own[i * kk..(i + 2) * kk].split_at_mut(kk);
            let mut sums = after.iter_mut().zip(before);
            let mut add = |v: f64| {
                if let Some((to, from)) = sums.next() {
                    *to = *from + wgt * v;
                }
            };
            for (a, ca) in col.iter().enumerate() {
                for (b, cb) in col.iter().enumerate().skip(a) {
                    let mut v = ca[0] * cb[0] + ca[1] * cb[1] + ca[2] * cb[2];
                    if alpha.is_some() {
                        v += op[a] * op[b];
                    }
                    add(v);
                }
            }
            for (a, ca) in col.iter().enumerate() {
                let mut v = ca[0] * t[0] + ca[1] * t[1] + ca[2] * t[2];
                if let Some(ta) = alpha {
                    v += op[a] * ta;
                }
                add(v);
            }
            let mut v = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
            if let Some(ta) = alpha {
                v += ta * ta;
            }
            add(v);
        }
    }
}

/// Build the band at the start positions and fix everything about it for the boundary solve:
/// its tables, all its prefix sums, and the normalisation (`band_norm`: the starting residual
/// of the pixels the boundary cuts, and of the rest).
///
/// Returns false, with nothing set up, when the band's tables would exceed
/// [`table_budget`]; the caller then skips the solve.
pub(in crate::boundary_opt) fn setup(prob: &mut Problem) -> bool {
    let budget = table_budget(prob.w, prob.h);
    setup_within(prob, budget)
}

/// [`setup`] with the table budget given, so the tests can make it bind on a small map.
pub(in crate::boundary_opt) fn setup_within(prob: &mut Problem, budget: u64) -> bool {
    if !build(prob, budget) {
        return false;
    }
    let runs = prob.band.as_ref().map_or(0, |b| b.runs.len() as u32);
    fill_prefix(prob, 0..runs);
    // The starting residual, split into the pixels the boundary cuts (what the prior
    // weights are scaled to, as before) and the rest.
    let mut bs = std::mem::take(&mut prob.bscratch);
    if let Some(band) = &prob.band {
        let _ = prob.band_data(band, &prob.vars.start, &mut bs, None);
    }
    let cut: f64 = bs.run_cut.iter().sum();
    let rest: f64 = bs.run_e.iter().zip(&bs.run_cut).map(|(e, c)| e - c).sum();
    prob.bscratch = bs;
    prob.band_norm = (cut, rest);
    true
}

/// [`setup`] for a caller that judges pixels ([`Problem::visit_band`],
/// [`Problem::visit_cut`]) and calls [`fill_prefix`] itself where it sums a data term.
pub(in crate::boundary_opt) fn setup_pixels(prob: &mut Problem) -> bool {
    let budget = table_budget(prob.w, prob.h);
    build(prob, budget)
}
